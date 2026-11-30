#include "src/enzyme_ad/jax/Passes/Distributed/ExportedModules.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/CostBackend.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir::enzyme::distributed {

namespace {

// The module id of a module whose key text, printed without locations, is
// `keyText` (see the header).
std::string moduleId(PhysicalMeshOp mesh, StringRef keyText) {
  std::string text;
  llvm::raw_string_ostream os(text);
  os << mesh.getSymName() << "\n" << mesh.getDeviceTarget() << "\n" << keyText;
  // Lower case, as the calibration harness writes its text_hash.
  return llvm::toHex(llvm::SHA256::hash(llvm::arrayRefFromStringRef(text)),
                     /*LowerCase=*/true)
      .substr(0, 16);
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
      std::string keyText;
      if (key == ModuleKey::Pricing) {
        OwningOpRef<ModuleOp> normalized = module->clone();
        setup.backend->normalizeForPricing(*normalized);
        keyText = printWithoutLocations(*normalized);
      } else {
        keyText = printWithoutLocations(*module);
      }
      std::string id = moduleId(setup.mesh, keyText);
      auto [sameId, firstWithId] = byId.try_emplace(id, result.modules.size());
      if (firstWithId)
        result.modules.push_back(
            {id, static_cast<unsigned>(index), 0, std::move(module)});
      known->second = sameId->second;
    }
    result.moduleOf[index] = known->second;
    ++result.modules[known->second].regions;
  }
  return result;
}

} // namespace mlir::enzyme::distributed
