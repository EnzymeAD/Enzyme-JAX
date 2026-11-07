#include "DerivationCache.h"

#include "Dialect.h"
#include "GrammarRegistry.h"

namespace mlir::enzyme::distributed {

BottomUpExpander &DerivationCache::ensureCreated() {
  if (!expander) {
    expander.emplace(context);
    engine.emplace(*expander);
    numRulesAtCreation = getGrammarRegistry(context).getNumRules();
  }
  assert(numRulesAtCreation == getGrammarRegistry(context).getNumRules() &&
         "rules were registered after the derivation cache was first used");
  return *expander;
}

DerivationCache &getDerivationCache(MLIRContext *context) {
  auto *dialect = context->getLoadedDialect<DistributedDialect>();
  assert(dialect && "the distributed dialect must be loaded");
  return dialect->getDerivationCache();
}

} // namespace mlir::enzyme::distributed
