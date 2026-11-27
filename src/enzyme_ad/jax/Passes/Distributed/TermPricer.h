#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_TERM_PRICER_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_TERM_PRICER_H

#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationCache.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Charges.h"
#include "src/enzyme_ad/jax/Passes/Distributed/AtomKeys.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"

#include <map>
#include <tuple>
#include <vector>

namespace mlir::enzyme::distributed {

// `mesh`'s digits appended to `key` as integers, (axis, stride, extent) each,
// after their count. The mesh's symbol isn't integral, so callers key on it
// apart.
void appendTermMeshDigits(std::vector<int64_t> &key, const TermMesh &mesh);

// `tensor` appended to `key` as integers: its dims, layout and local order,
// each list after its length, so two different tensors never flatten alike.
// With appendTermMeshDigits and the mesh's symbol it must cover every field
// printTermAssignment prints: TermPricer's memo key relies on it.
void appendTensorAssignment(std::vector<int64_t> &key,
                            const TensorAssignment &tensor);

// `assignment` as integers: its mesh's digits, then its inputs and outputs,
// each list after its length. With the mesh's symbol it tells any two
// assignments apart.
std::vector<int64_t> flattenTermAssignment(const TermAssignment &assignment);

// The checks whose comparisons a test can force to disagree
// (TermPricer::setForcedFault).
enum class PricingCheck {
  TermKey,
  RelayoutKey,
  Tables,
  AtomKey,
  SolveSummary,
  FrontierSummary,
  SparseReprice,
};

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
// Prices, rejections included, are memoized three times:
// - in the pricer, by the assignment's value (PositionalKey), so a repeated
//   price neither prints nor hashes;
// - in the pricer, by the term's canonical key (lns::termAtomKey) under
//   TermKey::On and Check, so the members of an orbit of equally priced
//   assignments (the same local tiles, held by other mesh digits) are lowered
//   once between them (on a mesh that doesn't number its devices densely,
//   lns::termKeysApply, both act as TermKey::Off);
// - in the term level of the shared CostCache, by the printed and hashed
//   assignment, which other pricers of the setup also read.
// The positional memo is consulted first because a hit there is cheap, while
// computing a canonical key reads the kind's roles.
// A KeyId only means something within the context's DerivationCache, which
// lives as long as the CostCache.
//
// Same threading as KernelCostQuery: single-threaded.
class TermPricer {
public:
  // A non-empty `dumpKernelModulesTo` has each term lowered on a cache miss
  // written there (dumpKernelModule).
  explicit TermPricer(CostSetup setup,
                      llvm::StringRef dumpKernelModulesTo = "");

  // The latency in nanoseconds of the base case of `key`'s term at
  // `assignment`, as KernelCostQuery::priceKindTerm prices it, through its
  // lowering or, as `termKey` says, the lowering of another assignment with
  // its canonical key. Only callers given a `term-key` option ask for a mode
  // other than Off. Fails, with an error at `loc`, when the base case
  // doesn't admit the assignment, lowering or annotating fails, or under
  // TermKey::Check the two prices differ. `key` must be interned in
  // `derivation`'s expander.
  FailureOr<double> price(DerivationCache::Access &derivation, KeyId key,
                          const TermAssignment &assignment,
                          std::optional<Location> loc = std::nullopt,
                          TermKey termKey = TermKey::Off);

  const CostSetup &getSetup() const { return query.getSetup(); }

  // Prices a key's base term with every mesh digit local, for the charge
  // frontiers that order applications. Relayout keys cost 0: their collectives
  // are priced apart, by the explore cache. A term that cannot be priced, or
  // prices at infinity or NaN, costs 0 and is recorded in the pricer's failure,
  // since the charges add prices into item amounts, which must stay finite and
  // cannot themselves fail. The pricer refers to this TermPricer, which must
  // outlive it; its identity names the backend, target and mesh.
  Pricer allLocalPricer();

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

  // The canonical keys met at the setup's dense-path misses: this pricer's
  // own, and the relayouts its PathPricings price (DenseKeyCounters). The
  // pricer is the setup's one (getTermPricer), so they count over the life of
  // the context.
  lns::DenseKeyCounters &getKeyCounters() { return keyCounters; }

  // Counts of the terms priced at their own assignment (found in the
  // CostCache's term level or lowered) to answer a price request, and of the
  // own-assignment comparisons TermKey::Check made. A comparison's own price
  // is not counted in ownPrices().
  size_t ownPrices() const { return ownPriceCount; }
  size_t checks() const { return checkCount; }

  // Faults of the setup's pricing, in the order found: failures that say the
  // pricing is wrong rather than the thing priced infeasible. They come from
  //  - the Check modes: TermKey::Check here, RelayoutKey::Check and
  //    TableReuse::Check in the PathPricings sharing this pricer, and
  //    KeyReduction::Check in the atom ledgers of the setup;
  //  - the summary checks of a guide solve and of a mask frontier's member;
  //  - a sparse unit's failures once it has a derivation unit, its re-price
  //    disagreeing with its archived price among them
  //    (KernelCostQuery::sparseUnitOrFault).
  // A fault fails its price like any other pricing failure, and is kept here
  // for the life of the context, so that no caller can lose it by swallowing
  // the failure: a search fails once the count has moved since it started
  // (lns::Evaluator), and a caller that caches rejections compares it around
  // a request so as not to cache a fault's (KernelCostQuery::priceUnit).
  // Each search reads only the first fault after its start, but all are
  // kept: a fault fails the search that meets it, so few accumulate, and the
  // list lets each search find its own first without resetting anything.
  llvm::ArrayRef<std::string> pricingFaults() const { return faults; }
  void notePricingFault(std::string message) {
    faults.push_back(std::move(message));
  }
  // notePricingFault, with `message` also emitted as an error at `loc`.
  LogicalResult emitPricingFault(Location loc, std::string message);

  // Debug only: while a check is forced, every comparison of a price it
  // makes disagrees (TableReuse::Check's comparisons of term layouts and
  // alphabets aren't forced), so a test can follow a fault to the search's
  // failure. A forced check still runs only where its mode or option asks
  // for it.
  bool forcesFault(PricingCheck check) const { return forcedFault == check; }
  void setForcedFault(std::optional<PricingCheck> check) {
    forcedFault = check;
  }

private:
  // A term by value: its key, its mesh's symbol, and its mesh digits, inputs
  // and outputs flattened (appendTermMeshDigits, appendTensorAssignment),
  // which together are everything printTermAssignment prints. The pricer's
  // setup is fixed, so it needs no place in the key.
  using PositionalKey = std::tuple<KeyId, const void *, std::vector<int64_t>>;
  static PositionalKey positionalKeyOf(KeyId key,
                                       const TermAssignment &assignment);
  // The CostCache's text key of `key`'s term at `assignment`.
  std::string textKeyOf(MLIRContext *context, KeyId key,
                        const TermAssignment &assignment) const;

  // A memoized price, whether it was priced at its own assignment rather than
  // taken from its canonical key, whether a TermKey::Check request priced it,
  // and in assertion builds the text key it was priced under, which every hit
  // checks against its own: a PositionalKey that misses a printed field would
  // map two assignments the text tells apart to one entry.
  struct PricedTerm {
    CostCache::TermEntry entry;
    bool own = true;
    bool checked = false;
#ifndef NDEBUG
    std::string textKey;
#endif
  };

  // The termAtomKey of `key`'s term at `assignment`; none for a kind that
  // isn't registered, which can't be priced.
  std::optional<lns::AtomKey> signatureOf(const PropagationKey &key, KeyId id,
                                          const TermAssignment &assignment);

  // `key`'s term priced at `assignment` itself: from the CostCache's term
  // level (textKeyOf), else by lowering, the result stored there. A lowering's
  // kernel texts enter `keyCounters` only with `countKernelTexts`.
  CostCache::TermEntry priceOwn(const PropagationKey &key, KeyId id,
                                const TermAssignment &assignment,
                                bool countKernelTexts);

  KernelCostQuery query;
  // Whether TermKey::On and Check key terms canonically: whether the setup's
  // mesh numbers its devices densely (lns::termKeysApply).
  bool termKeysCanonical;
  std::map<PositionalKey, PricedTerm> pricedTerms;
  std::map<lns::AtomKey, CostCache::TermEntry> pricedSignatures;
  lns::DenseKeyCounters keyCounters;
  size_t ownPriceCount = 0;
  size_t checkCount = 0;
  std::vector<std::string> faults;
  std::optional<PricingCheck> forcedFault;
};

// The values a TermPricer's prices depend on, as the unit cache's key lists
// them: backend, target, mesh shape and bandwidths, id strides and axis
// extents.
std::string termPricerKey(const CostSetup &setup);

// The TermPricer of `setup`'s mesh by value, made on first use and kept for the
// life of the context, so searches that clone their module share one pricer per
// mesh. The memoised pricer prices on a private clone of the mesh op, in a
// module the memo owns and frees with the context, so it never refers to the
// caller's IR, which may be destroyed. `dumpKernelModulesTo` does not affect
// prices, so it is not part of the identity: only the setup that first creates
// the pricer decides whether terms are dumped. The returned pointer keeps the
// pricer and its clone alive.
std::shared_ptr<TermPricer> getTermPricer(const CostSetup &setup,
                                          llvm::StringRef dumpKernelModulesTo);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_TERM_PRICER_H
