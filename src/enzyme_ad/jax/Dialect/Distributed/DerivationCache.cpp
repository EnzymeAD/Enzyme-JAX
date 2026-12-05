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

InternedKey internKey(DerivationCache::Access &derivation, Operation *op,
                      const GrammarDescription &description) {
  auto [keyId, keyAxisMap] = derivation.expander.intern(
      TypedDescription{description, llvm::to_vector(op->getOperandTypes()),
                       llvm::to_vector(op->getResultTypes())});
  SmallVector<uint64_t> extents(
      derivation.expander.key(keyId).getRoles().getAxisExtents());
  return InternedKey{keyId, std::move(keyAxisMap), std::move(extents)};
}

InternedKey internRootKey(DerivationCache::Access &derivation, Operation *op,
                          const GrammarDescription &description) {
  InternedKey key = internKey(derivation, op, description);
  key.id = derivation.expander.decimate(key.id, derivation.decimationThreshold);
  return key;
}

CanonicalString getBaseString(DerivationCache::Access &derivation, KeyId key) {
  return StringDomain::terminal(derivation.expander.key(key));
}

Derivation getBaseDerivation(KeyId key) {
  return Derivation{StepRef{key, 0}, {}};
}

FailureOr<ArrayRef<ParetoEntry>>
lookupFrontier(DerivationCache::Access &derivation, Operation *op, KeyId key) {
  return derivation.engine.set(key, op->getLoc());
}

} // namespace mlir::enzyme::distributed
