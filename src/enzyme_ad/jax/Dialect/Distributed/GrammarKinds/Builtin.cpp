#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"

namespace mlir::enzyme::distributed {

void registerBuiltinGrammarEntries(GrammarRegistry &registry) {
  registerDftKind(registry);
  registerTwiddleKind(registry);
  registerRelayoutKind(registry);
  registerReshapeKind(registry);
}

} // namespace mlir::enzyme::distributed
