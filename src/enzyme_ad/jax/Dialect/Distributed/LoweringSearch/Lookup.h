#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERINGSEARCH_LOOKUP_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERINGSEARCH_LOOKUP_H

#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Explore.h"

namespace mlir::enzyme::distributed {

// A derivation unit at a contract, as a question for explore: the key to
// explore and where to read its frontier.
struct UnitQuery {
  // The canonical explore key of the unit's operator at the contract.
  ExploreKey key;
  // The contract mesh digit each of the key's mesh digits corresponds to.
  SmallVector<size_t> meshDigitOf;
  // The physical axis each of the key's mesh digits sits on, which is that of
  // its contract digit.
  MeshBinding binding;
  // The unit's batch elements per device under the contract: the peeled axes'
  // extents over those of the mesh digits that hold the batch.
  Volume volume;
  // Per dimension of the operator's input and of its output, whether every axis
  // of the dimension is peeled batch, so a digit held there holds batch.
  SmallVector<bool> inputBatchDimension, outputBatchDimension;
  // The contract, printed, for the errors of the lookup.
  std::string contractText;
};

// Reads the unit whose operator is `op` at `contract` as an explore query.
// `contract` is an assignment on a prime mesh (refineToPrimeMesh). `reading`
// is the slots of the kernel `op` is in, which the key's prime opinion is read
// from (opinionOfUnit); null reads the canonical opinion.
//
// Fails, with an error at `op` naming the key and the contract, when:
//
// - the contract does not read as an explore key (exploreKeyOfContract);
// - no derivation of the key admits the contract's ends. The search only
//   builds legal contracts, so this indicates a bug in the caller.
FailureOr<UnitQuery> unitQuery(DerivationCache::Access &derivation,
                               Operation *op, const TermAssignment &contract,
                               const KernelReading *reading);

// Debug check of a unit query's digit map against `contract`, the prime-mesh
// contract the query was read from. The lookup's price does not depend on the
// map being right, so this checks it directly:
//
// - each key digit has the extent of its contract digit, and is held at an end
//   of the key exactly where the contract holds that digit;
// - each contract digit the map leaves out has extent 1 or holds a digit of a
//   batch dimension (past the operator's role dimensions) at both ends.
//
// Emits an error at `op` for the first difference.
LogicalResult checkUnitQueryDigits(const UnitQuery &query,
                                   const TermAssignment &contract,
                                   Operation *op);

// The cheapest plan of a unit's key at its binding and volume.
struct Lookup {
  // U: the plan's price in ns, finite.
  double price;
  // The plan's index in the key's frontier.
  size_t entry;
};

// The frontier plan of `query`'s key with the least priceSummary at its
// binding and volume, the first of equals. Explores the key through `cache`
// and reads the frontier. Fails, with an error at `loc` naming the key, when
// exploring fails, the frontier is empty (explore's proposals missed every
// plan), or no plan can be priced at the binding.
FailureOr<Lookup> lookup(ExploreCache &cache,
                         DerivationCache::Access &derivation,
                         const UnitQuery &query, Location loc);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERINGSEARCH_LOOKUP_H
