#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/Transforms/RegionUtils.h"
#include "shardy/dialect/sdy/ir/utils.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/Timer.h"

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/ChunkAxis.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/ComputeCost.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/MeshCostMetadata.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"
#include "src/enzyme_ad/jax/Passes/Distributed/PerDeviceLowering.h"

#include <algorithm>
#include <cmath>

namespace mlir::enzyme::distributed {

using Kind = SlotFactor::Kind;

// Writes `kernelModule`, the simplified module built from `op`, under
// `directory`.
//
// Dumps are written by many kernels, candidates and runs into one directory, so
// a name keyed on an index would collide. createUniqueFile gives each an
// atomically-created, randomly-suffixed name after `stem`; nothing but the stem
// maps a dump back to what produced it.
LogicalResult dumpKernelModule(Operation *op, ModuleOp kernelModule,
                               StringRef directory, StringRef stem) {
  if (auto ec = llvm::sys::fs::create_directories(directory)) {
    return op->emitError() << "failed to create kernel dump directory '"
                           << directory << "': " << ec.message();
  }

  SmallString<128> model(directory);
  llvm::sys::path::append(model, stem + "-%%%%%%.mlir");

  int fd;
  SmallString<128> path;
  if (auto ec = llvm::sys::fs::createUniqueFile(model, fd, path)) {
    return op->emitError()
           << "failed to create a unique kernel dump file under '" << directory
           << "': " << ec.message();
  }
  llvm::raw_fd_ostream os(fd, /*shouldClose=*/true);
  kernelModule.print(os);
  os << "\n";
  return success();
}

FailureOr<CostSetup> resolveCostSetup(ModuleOp module) {
  FailureOr<PhysicalMeshOp> mesh = findUniquePhysicalMesh(module);
  if (failed(mesh))
    return failure(); // Diagnostic already emitted.
  // The marker is how pricing tells a kernel's own chunk mesh copy, which it
  // builds itself, from the program's mesh.
  if ((*mesh)->hasAttr(kChunkAxisAttrName))
    return mesh->emitError()
           << "a program's mesh can't carry " << kChunkAxisAttrName
           << ", which marks a kernel's chunk mesh";
  StringRef deviceTarget = mesh->getDeviceTarget();
  CostBackend *backend = lookupCostBackend(deviceTarget);
  if (!backend)
    return mesh->emitError()
           << "no cost backend registered for device_target '" << deviceTarget
           << "' (registered: "
           << llvm::join(registeredCostBackendNames(), ", ") << ")";
  DictionaryAttr args = mesh->getCostBackendArgsAttr();
  if (!args)
    args = DictionaryAttr::get(mesh->getContext());
  if (failed(backend->checkArguments(args, mesh->getLoc())))
    return failure();
  return CostSetup{*mesh, backend,
                   CostTarget{deviceTarget.str(), args,
                              deviceCostParamsFromPhysicalMesh(*mesh)}};
}

KernelModuleSimplifier::KernelModuleSimplifier(MLIRContext *context)
    : passManager(context, ModuleOp::getOperationName()) {
  GreedyRewriteConfig canonicalizeConfig;
  canonicalizeConfig.setRegionSimplificationLevel(
      GreedySimplifyRegionLevel::Disabled);
  passManager.addPass(createCanonicalizerPass(canonicalizeConfig));
  passManager.addPass(createCSEPass());
}

LogicalResult KernelModuleSimplifier::operator()(ModuleOp kernelModule) {
  return passManager.run(kernelModule);
}

std::string printWithoutLocations(ModuleOp kernelModule) {
  std::string text;
  llvm::raw_string_ostream os(text);
  kernelModule.print(os, OpPrintingFlags().enableDebugInfo(false));
  return text;
}

std::string sha256Hex(StringRef text) {
  return llvm::toHex(llvm::SHA256::hash(llvm::arrayRefFromStringRef(text)));
}

std::string kernelTextKey(const CostBackend &backend, const CostTarget &target,
                          ModuleOp simplifiedKernelModule) {
  // The simplifier's pass manager already verified the module, so printing
  // skips the printer's redundant verification (assumeVerified below).
  assert(succeeded(verify(simplifiedKernelModule)) &&
         "the simplifier verified the kernel module");
  std::string text;
  llvm::raw_string_ostream os(text);
  os << backend.name() << "\n" << target.cacheKey() << "\n";
  simplifiedKernelModule.print(
      os, OpPrintingFlags().enableDebugInfo(false).assumeVerified());
  return sha256Hex(text);
}

// The sum of distributed.latency over @kernel's top-level ops. Fails with an
// error on the first op the backend left unannotated.
static FailureOr<double> sumKernelLatency(ModuleOp kernelModule) {
  auto kernel = SymbolTable(kernelModule).lookup<func::FuncOp>("kernel");
  double total = 0;
  for (Operation &op : kernel.getBody().front().without_terminator()) {
    std::optional<double> latency = getLatency(&op);
    if (!latency)
      return op.emitError()
             << "a cost backend must annotate every top-level op of @kernel "
                "with distributed.latency";
    total += *latency;
  }
  return total;
}

FailureOr<CostCache::AnnotatedKernel> annotateAndCache(CostCache &cache,
                                                       llvm::StringRef textKey,
                                                       CostBackend &backend,
                                                       const CostTarget &target,
                                                       ModuleOp kernelModule) {
  [[maybe_unused]] FunctionType signature = SymbolTable(kernelModule)
                                                .lookup<func::FuncOp>("kernel")
                                                .getFunctionType();
  if (failed(backend.annotate(kernelModule, target)))
    return failure();
  assert(SymbolTable(kernelModule)
                 .lookup<func::FuncOp>("kernel")
                 .getFunctionType() == signature &&
         "a cost backend must keep @kernel's signature");
  FailureOr<double> latency = sumKernelLatency(kernelModule);
  if (failed(latency))
    return failure();
  CostCache::AnnotatedKernel entry{printWithoutLocations(kernelModule),
                                   *latency};
  cache.insertAnnotated(textKey, entry);
  return entry;
}

std::string canonicalSlots(const KernelReading &reading) {
  // Ids of the mesh digits, numbered by first appearance.
  DenseMap<size_t, size_t> digitIds;
  std::string text;
  llvm::raw_string_ostream os(text);
  for (const SlotFactors &slot : reading.slots) {
    SmallVector<std::string> entries;
    for (const SlotFactor &factor : slot) {
      if (factor.extent == 1 || factor.kind == Kind::Replication)
        continue;
      if (factor.kind == Kind::DeviceLocal) {
        entries.push_back("L" + std::to_string(factor.extent));
        continue;
      }
      for (size_t digit : getMeshDigits(reading.mesh, factor)) {
        size_t id = digitIds.try_emplace(digit, digitIds.size()).first->second;
        entries.push_back(
            "d" + std::to_string(id) + ":" +
            std::to_string(reading.mesh.mesh.digits[digit].extent));
      }
    }
    os << "[" << llvm::join(entries, " ") << "]";
  }
  return text;
}

namespace {

// The ops between kernels that pass a buffer on: the ops ProgramOrder's
// producerOf walks through, with a collective taken to alias its input.
bool passesBufferOn(Operation *op) {
  return isa<DistributedCastGlobalToLocalOp, DistributedCastLocalToGlobalOp,
             AnchorPartitioningOp, DistributedAwait, DistributedCollectiveOp>(
      op);
}

// The value whose buffer `value` is, walked back through passesBufferOn ops.
Value bufferSource(Value value) {
  while (Operation *op = value.getDefiningOp()) {
    if (!passesBufferOn(op))
      break;
    value = op->getOperand(0);
  }
  return value;
}

// A buffer a kernel may overwrite through one of its arguments, before the
// rule that the later of two overwriting kernels takes it.
struct OverwriteCandidate {
  Value buffer;
  // The ops of the block, other than the kernel, reading the buffer.
  SmallVector<Operation *> readers;
};

// The buffer `kernel` may overwrite through argument `index`: the body updates
// the argument in place once it is marked, the buffer is another kernel's
// result in the same block, `kernel` reads it through this argument alone,
// and every other reader of the block can run first. None otherwise.
std::optional<OverwriteCandidate> overwriteCandidate(DistributedKernelOp kernel,
                                                     unsigned index) {
  BlockArgument bodyArgument = kernel.getBody().front().getArgument(index);
  bool updated = llvm::any_of(
      bodyArgument.getParentBlock()->getOps<stablehlo::DynamicUpdateSliceOp>(),
      [&](stablehlo::DynamicUpdateSliceOp update) {
        return updatedBuffer(update) == bodyArgument &&
               otherReadersRunFirst(bodyArgument, update);
      });
  if (!updated)
    return std::nullopt;
  Block *block = kernel->getBlock();
  // A kernel outside a function (a module's top level, in tests) has no
  // caller to judge.
  if (!block->mightHaveTerminator())
    return std::nullopt;
  OpOperand &argument = kernel.getArgumentsMutable()[index];
  OverwriteCandidate candidate{bufferSource(argument.get()), {}};
  auto producer = candidate.buffer.getDefiningOp<DistributedKernelOp>();
  if (!producer || producer->getBlock() != block)
    return std::nullopt;
  SmallVector<Value> pending = {candidate.buffer};
  while (!pending.empty()) {
    Value value = pending.pop_back_val();
    for (OpOperand &use : value.getUses()) {
      if (&use == &argument)
        continue;
      Operation *user = use.getOwner();
      if (user->getBlock() == block && passesBufferOn(user)) {
        pending.push_back(user->getResult(0));
        continue;
      }
      Operation *reader = block->findAncestorOpInBlock(*user);
      assert(reader && "a value of the block is read within it");
      if (reader == kernel)
        return std::nullopt;
      candidate.readers.push_back(reader);
    }
  }
  if (!readersCanRunBefore(candidate.readers, kernel))
    return std::nullopt;
  return candidate;
}

// overwritableArguments' rule for one argument. Of the kernels that are
// candidates for one buffer, the last in the block takes it: the others read
// the buffer, so each can run before it.
bool overwritesArgument(DistributedKernelOp kernel, unsigned index) {
  std::optional<OverwriteCandidate> candidate =
      overwriteCandidate(kernel, index);
  if (!candidate)
    return false;
  return llvm::none_of(candidate->readers, [&](Operation *reader) {
    auto later = dyn_cast<DistributedKernelOp>(reader);
    if (!later || !kernel->isBeforeInBlock(later))
      return false;
    return llvm::any_of(llvm::enumerate(later.getArguments()), [&](auto entry) {
      return bufferSource(entry.value()) == candidate->buffer &&
             overwriteCandidate(later, entry.index()).has_value();
    });
  });
}

} // namespace

SmallVector<unsigned> overwritableArguments(DistributedKernelOp kernel) {
  SmallVector<unsigned> overwritable;
  for (unsigned index : llvm::seq(kernel.getArguments().size()))
    if (overwritesArgument(kernel, index))
      overwritable.push_back(index);
  return overwritable;
}

void markOverwritableArguments(DistributedKernelOp kernel,
                               ModuleOp kernelModule) {
  auto function = SymbolTable(kernelModule).lookup<func::FuncOp>("kernel");
  assert(function.getNumArguments() >= kernel.getArguments().size() &&
         "@kernel takes the kernel's arguments first");
  for (unsigned index : overwritableArguments(kernel))
    function.setArgAttr(index, kOverwritableAttrName,
                        UnitAttr::get(kernel.getContext()));
}

FailureOr<std::string> kernelFingerprint(DistributedKernelOp kernel) {
  FailureOr<ModuleOp> body = buildKernelBodyModule(kernel);
  if (failed(body))
    return failure();
  OwningOpRef<ModuleOp> bodyModule(*body);
  std::string text;
  llvm::raw_string_ostream os(text);
  os << printWithoutLocations(*bodyModule) << "\n"
     << kernel.getArgumentShardings() << "\n"
     << kernel.getOutputShardings() << "\n";
  llvm::interleaveComma(kernel.getOperandTypes(), os);
  os << "\n";
  llvm::interleaveComma(kernel.getResultTypes(), os);
  // The line is left out when no argument is overwritable.
  SmallVector<unsigned> overwritable = overwritableArguments(kernel);
  if (!overwritable.empty()) {
    os << "\noverwritable ";
    llvm::interleaveComma(overwritable, os);
  }
  return sha256Hex(text);
}

KernelFingerprint KernelFingerprint::of(DistributedKernelOp kernel) {
  ErrorCollector errors(kernel.getContext(),
                        "the kernel's body module can't be built");
  FailureOr<std::string> digest = kernelFingerprint(kernel);
  if (failed(digest))
    return KernelFingerprint{std::nullopt, errors.str()};
  return KernelFingerprint{std::move(*digest), ""};
}

namespace {

// The product, built at `builder`, of the factors of `slot` that take a digit:
// physical factors of `meshAxes` and device-local factors, each on a new axis.
// Replication factors and factors of extent 1 are left out.
Value buildSlot(OpBuilder &builder, Location loc, const SlotFactors &slot,
                ValueRange meshAxes) {
  SmallVector<TypedValue<axis::AxisFactorType>> factors;
  for (const SlotFactor &factor : slot) {
    if (factor.extent == 1 || factor.kind == Kind::Replication)
      continue;
    Value axisValue;
    int64_t stride = 1;
    if (factor.kind == Kind::Physical) {
      axisValue = meshAxes[factor.axis];
      stride = factor.stride;
    } else {
      axisValue = builder.create<DeviceLocalAxisOp>(loc, factor.extent);
    }
    factors.push_back(builder.create<axis::AxisFactorOp>(
        loc, axisValue, factor.extent, stride));
  }
  return axis::viewFactorsAsProduct(factors, builder, loc);
}

// A scratch module holding a clone of `kernel` and what it needs to be lowered
// alone: see KernelCostQuery.
FailureOr<ScratchKernel> buildScratchKernel(PhysicalMeshOp mesh,
                                            DistributedKernelOp kernel,
                                            const KernelReading &reading) {
  FailureOr<TermAssignment> assignment = assignmentFromIR(kernel, reading);
  if (failed(assignment))
    return failure();

  auto localTypes = [](ValueRange values,
                       ArrayRef<TensorAssignment> assignments) {
    SmallVector<Type> types;
    for (auto [value, tensor] : llvm::zip_equal(values, assignments))
      types.push_back(getLocalType(
          tensor, cast<RankedTensorType>(value.getType()).getElementType()));
    return types;
  };
  SmallVector<Type> operandTypes =
      localTypes(kernel.getArguments(), assignment->inputs);
  SmallVector<Type> resultTypes =
      localTypes(kernel.getResults(), assignment->outputs);

  Location loc = kernel.getLoc();
  OwningOpRef<ModuleOp> module(ModuleOp::create(loc));
  OpBuilder builder = OpBuilder::atBlockBegin(module->getBody());
  auto meshClone = cast<PhysicalMeshOp>(builder.clone(*mesh));
  auto function = builder.create<func::FuncOp>(
      loc, "scratch", builder.getFunctionType(operandTypes, resultTypes));
  builder.setInsertionPointToStart(function.addEntryBlock());
  GetPhysicalMeshAxesOp meshAxes =
      buildGetPhysicalMeshAxes(builder, loc, meshClone);

  IRMapping mapping;
  mapping.map(kernel.getArguments(), function.getArguments());
  for (auto [slot, factors] :
       llvm::zip_equal(kernel.getPartitioningAxes(), reading.slots))
    mapping.map(slot, buildSlot(builder, loc, factors, meshAxes->getResults()));
  // The body need not be isolated from above.
  llvm::SetVector<Value> captured;
  getUsedValuesDefinedAbove(kernel.getBody(), captured);
  for (Value value : captured)
    if (failed(cloneCapturedDefinition(builder, mapping, value, kernel)))
      return failure();

  auto clone = cast<DistributedKernelOp>(builder.clone(*kernel, mapping));
  for (auto [result, type] : llvm::zip_equal(clone.getResults(), resultTypes))
    result.setType(type);
  // The kernel names the program's symbols; the mesh axes and slots built
  // around it name the mesh clone, which may be another mesh of the same name.
  copyReferencedSymbols(*module, {clone}, kernel);
  builder.create<func::ReturnOp>(loc, clone.getResults());
  return ScratchKernel{std::move(module), clone};
}

} // namespace

FailureOr<ScratchKernel>
lowerKernelOnScratch(PhysicalMeshOp mesh, DistributedKernelOp kernel,
                     const KernelReading &reading,
                     const ShardyKernelLoweringOptions &options) {
  FailureOr<ScratchKernel> scratch = buildScratchKernel(mesh, kernel, reading);
  if (failed(scratch))
    return failure();
  DistributedKernelOp clone = scratch->kernel;
  refineKernel(clone);
  if (failed(lowerKernelPerDevice(clone, options)))
    return failure();
  // The lowering is the last reader of these attributes, as in the lowering
  // pipeline.
  dropKernelBodyShardingAttrs(clone);
  sdy::removeShardingRules(clone);
  hoistPartitionId(clone);
  return scratch;
}

bool lns::pricesAgree(double first, double second) {
  if (first == second)
    return true;
  if (std::isinf(first) || std::isinf(second))
    return false;
  return std::abs(first - second) <= 1e-6 * std::max(1.0, std::abs(first));
}

double lns::processSeconds() {
  return llvm::TimeRecord::getCurrentTime(/*Start=*/false).getProcessTime();
}

std::optional<UnitPlans> parseUnitPlans(llvm::StringRef text) {
  if (text == "fixed")
    return UnitPlans::Fixed;
  if (text == "sparse")
    return UnitPlans::Sparse;
  return std::nullopt;
}

KernelCostQuery::KernelCostQuery(CostSetup setup,
                                 llvm::StringRef dumpKernelModulesTo,
                                 UnitPlans unitPlans, bool checkUnitPrices,
                                 SparseUnitOptions sparse)
    : setup(std::move(setup)),
      meshParams(meshCostParamsFromPhysicalMesh(this->setup.mesh)),
      dumpKernelModulesTo(dumpKernelModulesTo.str()), unitPlans(unitPlans),
      checkUnitPrices(checkUnitPrices), sparse(sparse),
      simplifier(this->setup.mesh.getContext()) {}

KernelCostQuery::KernelCostQuery(CostSetup setup, MeshCostParams meshParams,
                                 llvm::StringRef dumpKernelModulesTo,
                                 UnitPlans unitPlans, SparseUnitOptions sparse)
    : setup(std::move(setup)), meshParams(std::move(meshParams)),
      dumpKernelModulesTo(dumpKernelModulesTo.str()), unitPlans(unitPlans),
      checkUnitPrices(false), sparse(sparse),
      simplifier(this->setup.mesh.getContext()) {}

FailureOr<std::string> KernelCostQuery::lower(DistributedKernelOp kernel,
                                              const KernelReading &reading,
                                              PhysicalMeshOp mesh) {
  if (!checkRankedTensors(kernel))
    return failure();
  FailureOr<ScratchKernel> scratch =
      lowerKernelOnScratch(mesh, kernel, reading);
  if (failed(scratch))
    return failure();
  FailureOr<ModuleOp> built = buildKernelBodyModule(scratch->kernel);
  if (failed(built))
    return failure();
  OwningOpRef<ModuleOp> kernelModule(*built);
  // A kernel lowered on a chunk mesh runs as copies, each of which may read
  // the whole argument, so no copy may overwrite it.
  if (mesh == setup.mesh)
    markOverwritableArguments(kernel, *kernelModule);
  if (failed(simplifier(*kernelModule)))
    return failure();
  if (!dumpKernelModulesTo.empty() &&
      failed(dumpKernelModule(kernel, *kernelModule, dumpKernelModulesTo)))
    return failure();

  CostCache &cache = getCostCache(kernel.getContext());
  std::string textKey =
      kernelTextKey(*setup.backend, setup.target, *kernelModule);
  if (!cache.lookupAnnotated(textKey) &&
      failed(annotateAndCache(cache, textKey, *setup.backend, setup.target,
                              *kernelModule)))
    return failure();
  return textKey;
}

FailureOr<std::string>
KernelCostQuery::kernelModuleKey(DistributedKernelOp kernel,
                                 const KernelReading &reading,
                                 PhysicalMeshOp loweringMesh) {
  assert(!kernel->hasAttr(kDerivationUnitAttrName) && !isTermKernel(kernel) &&
         "an ordinary kernel is priced as one module");
  return lower(kernel, reading, loweringMesh ? loweringMesh : setup.mesh);
}

KernelCost KernelCostQuery::price(DistributedKernelOp kernel,
                                  const KernelReading &reading,
                                  const KernelFingerprint *fingerprint,
                                  PhysicalMeshOp loweringMesh) {
  // Checked before the structural cache: a unit and an ordinary kernel with
  // the same text would otherwise share an entry.
  if (kernel->hasAttr(kDerivationUnitAttrName)) {
    assert(!loweringMesh && "a unit's terms are chunked one by one");
    return priceUnit(kernel, reading, fingerprint);
  }
  PhysicalMeshOp mesh = loweringMesh ? loweringMesh : setup.mesh;
  CostCache &cache = getCostCache(kernel.getContext());
  ErrorCollector errors(kernel.getContext(), "the kernel can't be lowered");

  KernelFingerprint built;
  if (!fingerprint) {
    built = KernelFingerprint::of(kernel);
    fingerprint = &built;
  }
  assert((fingerprint->digest || !fingerprint->error.empty()) &&
         "a fingerprint holds a digest or the errors building it raised");
  if (!fingerprint->digest)
    return KernelCost{std::nullopt, fingerprint->error, /*cached=*/false};
  std::string key =
      sha256Hex(*fingerprint->digest + "\n" + canonicalSlots(reading) + "\n" +
                setup.backend->name().str() + "\n" + setup.target.cacheKey());

  std::optional<CostCache::StructuralEntry> entry = cache.lookupStructural(key);
  bool cached = entry.has_value();
  if (!entry) {
    if (std::optional<KernelCost> term = priceTermKernel(kernel, reading, mesh))
      return *term;
    FailureOr<std::string> textKey = lower(kernel, reading, mesh);
    entry = failed(textKey)
                ? CostCache::StructuralEntry{std::nullopt, errors.str()}
                : CostCache::StructuralEntry{std::move(*textKey), ""};
    cache.insertStructural(key, *entry);
  }
  if (!entry->textKey)
    return KernelCost{std::nullopt, entry->rejection, cached};
  std::optional<double> latency = cache.lookupAnnotatedLatency(*entry->textKey);
  assert(latency && "the text level is filled before the structural level");
  return KernelCost{*latency, "", cached};
}

} // namespace mlir::enzyme::distributed
