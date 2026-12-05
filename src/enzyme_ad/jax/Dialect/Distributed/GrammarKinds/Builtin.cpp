#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"

namespace mlir::enzyme::distributed {

void registerBuiltinGrammarEntries(GrammarRegistry &registry) {
  registerDftKind(registry);
  registerTwiddleKind(registry);
  registerRelayoutKind(registry);
  registerSortKinds(registry);
  registerStencilKind(registry);
  registerRotateKind(registry);
  registerScanKinds(registry);
  registerTridiagonalKind(registry);
  registerReshapeKind(registry);
  registerConstantKind(registry);
  registerIotaKind(registry);
  registerDynamicSliceKind(registry);
  registerSliceKind(registry);
  registerGatherKind(registry);
  registerScatterKind(registry);
  registerSolverKind(registry);
}

} // namespace mlir::enzyme::distributed
