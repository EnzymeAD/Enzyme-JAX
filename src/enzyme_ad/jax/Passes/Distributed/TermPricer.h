#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_TERM_PRICER_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_TERM_PRICER_H

#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationCache.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"

namespace mlir::enzyme::distributed {

// Prices the base case of a propagation key's term at an assignment, from the
// key alone. The price is the one a plan containing the term at that assignment
// pays. Relayout terms are priced by the collective memo instead, so they are
// rejected here.
//
// An assignment lays each tensor out over the key's role dimensions in role
// order, then one dimension per batch digit the tensor carries beyond its
// roles (keys peel their batch: a batch digit isn't a key axis, but a mesh
// digit may hold one).
//
// Prices, rejections included, are memoized in the term level of the shared
// CostCache. A KeyId only means something within the context's DerivationCache,
// which lives as long as the CostCache.
//
// Same threading as KernelCostQuery: single-threaded.
class TermPricer {
public:
  explicit TermPricer(CostSetup setup);

  // The latency in nanoseconds of the base case of `key`'s term at
  // `assignment`. Fails, with an error at `loc`, when the kind has no base
  // case, the base case doesn't admit the assignment, or lowering or annotating
  // fails. `key` must be interned in `derivation`'s expander.
  FailureOr<double> price(DerivationCache::Access &derivation, KeyId key,
                          const TermAssignment &assignment,
                          std::optional<Location> loc = std::nullopt);

  const CostSetup &getSetup() const { return query.getSetup(); }

  // The price with no mesh digit holding anything, so one device computes the
  // whole term.
  FailureOr<double> priceAllLocal(DerivationCache::Access &derivation,
                                  KeyId key,
                                  std::optional<Location> loc = std::nullopt);

  // `key`'s tensors laid out with nothing held, on the setup's mesh (one digit
  // per physical axis, whole), with a dimension of each of `batchExtents`
  // appended to every tensor.
  TermAssignment allLocalAssignment(const PropagationKey &key,
                                    ArrayRef<int64_t> batchExtents = {}) const;

  // allLocalAssignment with one batch dimension, as large as the mesh digit
  // `meshDigit`, held by that digit on every tensor.
  TermAssignment holdingBatchDigit(const PropagationKey &key,
                                   size_t meshDigit) const;

  // allLocalAssignment with the mesh digit `meshDigit` holding the first role
  // digit of the same extent, at the same place on every tensor, so it suits
  // kinds whose inputs and outputs are laid out alike (a twiddle). Empty when
  // no role digit has the mesh digit's extent.
  std::optional<TermAssignment> holdingRoleDigit(const PropagationKey &key,
                                                 size_t meshDigit) const;

private:
  KernelCostQuery query;
};

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_TERM_PRICER_H
