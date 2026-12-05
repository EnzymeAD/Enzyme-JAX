#include "src/enzyme_ad/jax/Passes/Distributed/ExportedModules.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/CostBackend.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/CostCache.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Parser/Parser.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/raw_ostream.h"

#include <set>

namespace mlir::enzyme::distributed {

namespace {

// The first 16 lower-case hex digits of `text`'s SHA-256, as the
// calibration harness writes its hashes.
std::string shortHash(StringRef text) {
  return llvm::toHex(llvm::SHA256::hash(llvm::arrayRefFromStringRef(text)),
                     /*LowerCase=*/true)
      .substr(0, 16);
}

// The module id of a module whose key text, printed without locations, is
// `keyText` (see the header).
std::string moduleId(PhysicalMeshOp mesh, StringRef keyText) {
  std::string text;
  llvm::raw_string_ostream os(text);
  os << mesh.getSymName() << "\n" << mesh.getDeviceTarget() << "\n" << keyText;
  return shortHash(text);
}

// calibration/_kernels.py's text_hash: the hash of `text`'s lines, as
// Python's splitlines gives them, without those starting with `//`.
std::string harnessTextHash(StringRef text) {
  text.consume_back("\n");
  SmallVector<StringRef> lines;
  text.split(lines, '\n', /*MaxSplit=*/-1, /*KeepEmpty=*/true);
  std::string body;
  llvm::raw_string_ostream os(body);
  llvm::interleave(
      llvm::make_filter_range(
          lines, [](StringRef line) { return !line.starts_with("//"); }),
      os, "\n");
  return shortHash(body);
}

// Replaces each schedule-wait barrier of @kernel whose operands are all its
// parameters by those operands (see the header).
void dropStartingBarriers(ModuleOp module) {
  auto kernel = SymbolTable(module).lookup<func::FuncOp>("kernel");
  Block &body = kernel.getBody().front();
  for (auto barrier : llvm::make_early_inc_range(
           body.getOps<stablehlo::OptimizationBarrierOp>())) {
    if (!barrier->hasAttr(kScheduleWaitAttrName) ||
        !llvm::all_of(barrier.getOperands(), [&](Value operand) {
          auto argument = dyn_cast<BlockArgument>(operand);
          return argument && argument.getOwner() == &body;
        }))
      continue;
    barrier.replaceAllUsesWith(barrier.getOperands());
    barrier.erase();
  }
}

// `module` annotated by the setup's backend: from the CostCache's text
// level when it has the module, else annotated in place and cached.
FailureOr<OwningOpRef<ModuleOp>> annotate(OwningOpRef<ModuleOp> module,
                                          const CostSetup &setup) {
  CostCache &cache = getCostCache(module->getContext());
  std::string textKey = kernelTextKey(*setup.backend, setup.target, *module);
  if (std::optional<CostCache::AnnotatedKernel> cached =
          cache.lookupAnnotated(textKey)) {
    OwningOpRef<ModuleOp> annotated = parseSourceString<ModuleOp>(
        cached->moduleText, ParserConfig(module->getContext()));
    assert(annotated && "a cached kernel module was printed from valid IR");
    return annotated;
  }
  if (failed(annotateAndCache(cache, textKey, *setup.backend, setup.target,
                              *module)))
    return failure();
  return module;
}

// calibration/_kernels.py's OP_CLASSES: the op class the harness samples and
// reports a kernel's ops by.
StringRef harnessOpClass(Operation *op) {
  return llvm::StringSwitch<StringRef>(op->getName().getStringRef())
      .Cases({"stablehlo.dot_general", "stablehlo.dot"}, "dot")
      .Case("stablehlo.convolution", "convolution")
      .Case("stablehlo.fft", "fft")
      .Case("stablehlo.sort", "sort")
      .Cases({"stablehlo.gather", "stablehlo.scatter",
              "stablehlo.dynamic_slice", "stablehlo.dynamic_update_slice"},
             "gather_scatter")
      .Cases({"stablehlo.reduce", "stablehlo.reduce_window",
              "stablehlo.select_and_scatter"},
             "reduce")
      .Cases({"stablehlo.transpose", "stablehlo.reshape",
              "stablehlo.broadcast_in_dim", "stablehlo.slice",
              "stablehlo.concatenate", "stablehlo.pad", "stablehlo.reverse",
              "stablehlo.iota", "stablehlo.constant"},
             "movement")
      .Default("elementwise");
}

// calibration/_kernels.py's tensor_bytes: whole bytes per element, at least
// one, and a complex element as two of its parts.
int64_t harnessTensorBytes(ShapedType shaped) {
  Type element = shaped.getElementType();
  int64_t bits = isa<ComplexType>(element) ? 2 * cast<ComplexType>(element)
                                                     .getElementType()
                                                     .getIntOrFloatBitWidth()
                                           : element.getIntOrFloatBitWidth();
  return shaped.getNumElements() * std::max<int64_t>(bits / 8, 1);
}

// One manifest line for `module` (see writeRegionModules): describe_kernel's
// fields, then ours. The op class is the class holding most of the kernel's
// annotated time, then most of its ops, the first such class met on ties.
llvm::json::Object manifestEntry(const RegionModule &module,
                                 const RegionModules &modules,
                                 const RegionCut &cut, PhysicalMeshOp mesh) {
  auto kernel = SymbolTable(*module.module).lookup<func::FuncOp>("kernel");
  struct ClassTotal {
    StringRef name;
    double time = 0;
    int64_t ops = 0;
  };
  SmallVector<ClassTotal> classes;
  for (Operation &op : kernel.getBody().front().without_terminator()) {
    StringRef name = harnessOpClass(&op);
    auto it = llvm::find_if(
        classes, [&](const ClassTotal &total) { return total.name == name; });
    if (it == classes.end())
      it = classes.insert(classes.end(), ClassTotal{name});
    it->time += getLatency(&op).value_or(0);
    ++it->ops;
  }
  StringRef opClass = "movement";
  if (!classes.empty())
    opClass =
        llvm::max_element(classes, [](const ClassTotal &a,
                                      const ClassTotal &b) {
          return std::make_pair(a.time, a.ops) < std::make_pair(b.time, b.ops);
        })->name;

  FunctionType signature = kernel.getFunctionType();
  int64_t boundaryBytes = 0;
  std::set<std::string> elementTypes;
  for (ArrayRef<Type> types : {signature.getInputs(), signature.getResults()})
    for (Type type : types) {
      // A token has no bytes or element type.
      auto shaped = dyn_cast<ShapedType>(type);
      if (!shaped)
        continue;
      boundaryBytes += harnessTensorBytes(shaped);
      std::string name;
      llvm::raw_string_ostream os(name);
      shaped.getElementType().print(os);
      elementTypes.insert(name);
    }
  return llvm::json::Object{
      {"path", module.id + ".mlir"},
      {"text_hash", module.textHash},
      {"op_class", opClass},
      {"bucket", boundaryBytes > 0 ? (int64_t)llvm::Log2_64(boundaryBytes) : 0},
      {"boundary_bytes", boundaryBytes},
      {"element_types", llvm::json::Array(elementTypes)},
      {"module", module.id},
      {"key", toString(modules.key)},
      {"price_ns", cut.regions[module.representative].latency},
      {"regions", (int64_t)module.regions},
      {"representative", (int64_t)module.representative},
      {"mesh", mesh.getSymName()},
      {"device_target", mesh.getDeviceTarget()}};
}

} // namespace

const char *toString(ModuleKey key) {
  switch (key) {
  case ModuleKey::Pricing:
    return "pricing";
  case ModuleKey::Text:
    return "text";
  }
  llvm_unreachable("every module key has a name");
}

FailureOr<RegionModules> collectRegionModules(const RegionCut &cut,
                                              const CostSetup &setup,
                                              ModuleKey key) {
  MLIRContext *context = setup.mesh->getContext();
  KernelModuleSimplifier simplify(context);
  RegionModules result;
  result.key = key;
  result.moduleOf.resize(cut.regions.size());
  // Regions with equal scorer keys have equal modules, so each key's module
  // is built once. Ids are compared too, as the module kept may print alike
  // for keys that differ.
  llvm::StringMap<unsigned> byScorerKey, byId;
  for (auto [index, region] : llvm::enumerate(cut.regions)) {
    StringRef scorerKey =
        key == ModuleKey::Pricing ? region.normalizedKey : region.textKey;
    auto [known, isNew] =
        byScorerKey.try_emplace(scorerKey, result.modules.size());
    if (isNew) {
      OwningOpRef<ModuleOp> module = buildRegionModule(region, context);
      if (failed(simplify(*module)))
        return failure(); // The failing pass already emitted a diagnostic.
      dropStartingBarriers(*module);
      std::string keyText;
      // Under the pricing key the id is computed from a normalized clone;
      // the module kept is the region's own.
      if (key == ModuleKey::Pricing) {
        OwningOpRef<ModuleOp> normalized = module->clone();
        setup.backend->normalizeForPricing(*normalized);
        keyText = printWithoutLocations(*normalized);
      } else {
        keyText = printWithoutLocations(*module);
      }
      std::string id = moduleId(setup.mesh, keyText);
      auto [sameId, firstWithId] = byId.try_emplace(id, result.modules.size());
      if (firstWithId) {
        FailureOr<OwningOpRef<ModuleOp>> annotated =
            annotate(std::move(module), setup);
        if (failed(annotated))
          return failure();
        std::string text = printWithoutLocations(**annotated);
        std::string textHash = harnessTextHash(text);
        result.modules.push_back({id, static_cast<unsigned>(index), 0,
                                  std::move(*annotated), std::move(text),
                                  std::move(textHash)});
      }
      known->second = sameId->second;
    }
    result.moduleOf[index] = known->second;
    ++result.modules[known->second].regions;
  }
  return result;
}

LogicalResult writeRegionModules(const RegionModules &modules,
                                 const RegionCut &cut, PhysicalMeshOp mesh,
                                 StringRef directory, Operation *errorAt) {
  constexpr StringLiteral what = "region modules";
  auto fail = [&](StringRef path, std::error_code error) {
    return errorAt->emitError() << "can't write the " << what << " to " << path
                                << ": " << error.message();
  };
  if (std::error_code error = llvm::sys::fs::create_directories(directory))
    return fail(directory, error);
  auto pathOf = [&](const Twine &name) {
    SmallString<128> path(directory);
    llvm::sys::path::append(path, name);
    return std::string(path);
  };
  std::string manifestPath = pathOf("manifest.jsonl");
  std::error_code error;
  llvm::raw_fd_ostream manifest(manifestPath, error);
  if (error)
    return fail(manifestPath, error);
  for (const RegionModule &module : modules.modules) {
    std::string path = pathOf(module.id + ".mlir");
    llvm::raw_fd_ostream os(path, error);
    if (error)
      return fail(path, error);
    os << module.text;
    if (failed(closeChecked(os, what, path, errorAt)))
      return failure();
    manifest << llvm::json::Value(manifestEntry(module, modules, cut, mesh))
             << "\n";
  }
  return closeChecked(manifest, what, manifestPath, errorAt);
}

LogicalResult closeChecked(llvm::raw_fd_ostream &os, StringRef what,
                           StringRef path, Operation *errorAt) {
  os.close();
  if (!os.has_error())
    return success();
  std::error_code error = os.error();
  os.clear_error();
  return errorAt->emitError() << "can't write the " << what << " to " << path
                              << ": " << error.message();
}

} // namespace mlir::enzyme::distributed
