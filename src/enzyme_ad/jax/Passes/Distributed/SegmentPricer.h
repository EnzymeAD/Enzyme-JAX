#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_SEGMENT_PRICER_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_SEGMENT_PRICER_H

#include "src/enzyme_ad/jax/Dialect/Distributed/SegmentPlan.h"
#include "src/enzyme_ad/jax/Passes/Distributed/AtomLedger.h"

#include <map>
#include <memory>
#include <tuple>
#include <vector>

namespace mlir::enzyme::distributed::lns {

// The memory a unit's plan may use, as limits on the tensor nodes between its
// ends; unset is no limit. The ends are the contract's and never limited.
struct PathBudget {
  // Bytes one device holds of a tensor node.
  std::optional<int64_t> maxBytes;
  // Mask digits a tensor node leaves unheld.
  std::optional<size_t> maxReplicated;
};

// What SegmentPricer::price records of a plan's terms beside their latencies,
// each level adding to the one before.
enum class PlanDetail {
  // Latencies alone.
  Prices,
  // Each term's assignment, placement and reads, and a relayout's
  // collective's steps.
  Steps,
  // A kind term's pieces, which the rollout's events read
  // (CostCache::UnitEntry::Term::pieces).
  Pieces,
  // A kind term's own cut, which check-lowered-units reads
  // (CostCache::UnitEntry::Term::cut).
  Cuts,
};

// A segment plan priced exactly. Nanoseconds.
struct PricedPlan {
  // Whether a segment is illegal (SegmentPricer::legal), and why; nothing else
  // is set then.
  bool refused = false;
  std::string rejection;
  // One entry per priced item, in this order: input-end relayouts, the
  // derivation's terms in IR order (handoff relayouts included), output-end
  // relayouts. Latencies sum to `cost`. Only terms, not ends, carry
  // assignment text; a placement lists every input and output.
  std::vector<CostCache::UnitEntry::Term> terms;
  double cost = 0;
  // The derivation's terms alone and the ends alone.
  double termsCost = 0, endsCost = 0;
  // The most bytes one device holds of a tensor node, and the most mask
  // digits a tensor node leaves unheld; the contract's own tensors excluded.
  int64_t peakBytes = 0;
  size_t peakReplication = 0;
};

// Min-sum tables of a segment plan over per-segment label domains: a sum of a
// unary vector per segment and a pair matrix per handoff between two
// segments. Entries are SegmentPricer::estimate's items.
struct MinSumTables {
  // [segment][label]: the segment's terms, its ends, any handoff inside it,
  // and the soft budget penalty; inf for an illegal label other than one
  // over budget.
  std::vector<std::vector<double>> unary;
  // (from segment, to segment, row-major [from label][to label]), per handoff
  // between two segments; inf where either label is illegal.
  std::vector<std::tuple<unsigned, unsigned, std::vector<double>>> pair;
  // Entries computed, for the work counters.
  size_t entries = 0;
};

// Nanoseconds per budget of excess (SegmentPricer::excess) a table charges an
// over-budget label: large enough that min-sum prefers any legal plan, finite
// so that a domain with no legal label still has a minimum.
inline constexpr double kSoftBudgetPenalty = 1e12;

// Prices segment plans of derivation units: exactly through an AtomLedger,
// or by a ledger-aware closed-form estimate for search.
//
// The atoms of a plan are its non-relayout terms at the assignments
// assignGeneralTerm gives at the plan's holdings (holdingOf), its handoffs'
// relayouts between the holdings of their two sides, and its ends' relayouts
// (endAssignments).
//
// A term's price is its kernel's, as the manifest builds it for a plan of the
// skeleton, glue included (getUnitTerms, KernelCostQuery::priceUnitTerm), so
// two plans that differ only in the views between their terms differ in
// price. Only a skeleton whose relayouts the manifest can't lower
// (getRelayoutRejection; no registered rule makes one) has no kernels, and
// its terms are priced alone (KernelCostQuery::priceKindTerm).
//
// The estimate of an atom the ledger knows is its price. Otherwise:
// - a term costs its all-local price (the same assignment holding nothing,
//   priced alone, itself a ledger atom, so the only lowering an estimate may
//   do) over the product of the extents of the mesh digits holding any of its
//   tensors, plus, if it holds communicating digits (termDigitRolesOf), one
//   launch and per such digit its axis's round latency and the term's
//   smallest local tile over the axis's bandwidth. The kernel's glue is left
//   out: its transposes add to the price, so an estimate without them leans
//   low;
// - a relayout costs, if it has paying mesh digits (holding a digit on its
//   input that its output doesn't hold there), one launch, plus per paying
//   digit its axis's round latency and half the input's local tile over the
//   axis's bandwidth.
// One launch per atom, not per axis: the collective model can move several
// axes in one step (a permute pays one launch and each axis's round), so a
// launch per axis would overstate it. Transfers are floored to whole
// nanoseconds, below the model's rounding to the nearest one. The exact stop
// of a search relies on estimates being lower bounds, which is not proven;
// `stats.estimateViolations` counts the atoms price() found cheaper.
//
// The pricer keeps per-skeleton state (term keys, legality facts) under the
// skeleton's address, so every skeleton passed in must outlive the pricer and
// not move. The legality facts grow by one entry per (segment, joint layout)
// asked about and are never dropped. Interning a skeleton's term keys takes the
// context's DerivationCache, so callers must not hold it.
//
// Not thread-safe; valid while the query and the ledger live.
class SegmentPricer {
public:
  SegmentPricer(KernelCostQuery &query, AtomLedger &ledger);
  ~SegmentPricer();

  // Whether `joint` is a legal layout of segment `segment`: it names no star
  // twice, every term of the segment admits its assignment (which covers
  // Localize axes and kind conditions such as a stencil's ghost width), and
  // each of the segment's tensor nodes is within `budget` (PathBudget read per
  // tensor node: bytes one device holds, and mask digits it leaves unheld).
  //
  // Like every method taking layouts, it trusts them as parseSegmentPlan
  // checks them (asserted): each names stars of its segment whose extents are
  // their mask digits', and no star of a frozen digit.
  bool legal(const DerivationUnit &unit, const Skeleton &skeleton,
             unsigned segment, const JointLayout &joint,
             const PathBudget &budget);
  // How far `joint`'s tensor nodes exceed `budget`: bytes in budgets beyond
  // the first, plus replicated mask digits beyond the limit. 0 when within.
  double excess(const DerivationUnit &unit, const Skeleton &skeleton,
                unsigned segment, const JointLayout &joint,
                const PathBudget &budget);

  // excess() summed over the tensor nodes rather than taken at the peak. A
  // layout that shrinks an over-budget tensor other than the largest lowers
  // this sum but leaves excess() unchanged.
  double summedExcess(const DerivationUnit &unit, const Skeleton &skeleton,
                      unsigned segment, const JointLayout &joint,
                      const PathBudget &budget);

  // The exact price of `layouts`, one per segment, entering every atom it
  // meets into the ledger. Refused when a segment is illegal. Each term
  // carries what `detail` asks for. Fails, with errors emitted, when an atom
  // can't be priced or a ledger check differs (the difference is the error).
  FailureOr<PricedPlan> price(const DerivationUnit &unit,
                              const Skeleton &skeleton,
                              ArrayRef<JointLayout> layouts,
                              const PathBudget &budget,
                              PlanDetail detail = PlanDetail::Prices);

  // The estimate of `layouts` (see the class comment), ignoring the budget;
  // inf when a segment names a star twice or a term doesn't admit its
  // assignment. Fails as price() when an all-local price fails.
  FailureOr<double> estimate(const DerivationUnit &unit,
                             const Skeleton &skeleton,
                             ArrayRef<JointLayout> layouts);

  // Whether the ledger knows every atom of `layouts`, so that estimate() is
  // the exact price. Prices nothing; true for a plan whose segments don't
  // admit their terms, which has no atoms to price.
  bool allKnown(const DerivationUnit &unit, const Skeleton &skeleton,
                ArrayRef<JointLayout> layouts);

  // The min-sum tables over `domains`, one list of joint layouts per segment,
  // with over-budget labels charged kSoftBudgetPenalty per budget of excess.
  FailureOr<MinSumTables> tables(const DerivationUnit &unit,
                                 const Skeleton &skeleton,
                                 ArrayRef<SmallVector<JointLayout>> domains,
                                 const PathBudget &budget);

  struct Stats {
    size_t plansPriced = 0;
    size_t plansRefused = 0;
    size_t tableEntries = 0;
    // Atoms price() met unknown whose exact price came out below their
    // estimate beyond pricesAgree.
    size_t estimateViolations = 0;
  } stats;

private:
  struct SkeletonState;
  struct SegmentFacts;
  struct Atom;

  // `skeleton`'s state, built on first use from `unit`, any unit the
  // skeleton serves: they share the contract's digits, and with them the
  // unit terms.
  SkeletonState &stateOf(const DerivationUnit &unit, const Skeleton &skeleton);
  // `joint`'s legality facts at `segment`, memoized per skeleton.
  const SegmentFacts &factsOf(const DerivationUnit &unit,
                              const Skeleton &skeleton, unsigned segment,
                              const JointLayout &joint);

  // The atom of non-relayout term `term` of `state`'s skeleton at packed
  // layout `layout` (its slice of a segment's facts), priced through its
  // kernel when it has one.
  Atom termAtom(SkeletonState &state, unsigned term, ArrayRef<uint8_t> layout);
  // The atoms of a plan's items, each laid out at `layouts` (which needs to
  // set only the segments the item's tensors are in).
  Atom handoffAtom(const DerivationUnit &unit, const Skeleton &skeleton,
                   const SegmentGraph::Handoff &handoff,
                   ArrayRef<JointLayout> layouts);
  Atom endAtom(const DerivationUnit &unit, const Skeleton &skeleton,
               const SegmentGraph::End &end, ArrayRef<JointLayout> layouts);
  // Appends every atom of `layouts` to `atoms` in PricedPlan's order, or
  // returns the first segment's reason to refuse it whatever the budget.
  std::optional<std::string> planAtoms(const DerivationUnit &unit,
                                       const Skeleton &skeleton,
                                       ArrayRef<JointLayout> layouts,
                                       SmallVectorImpl<Atom> &atoms);

  // The digits `atom` can be chunked along at its assignment, named on its
  // tensors (CostCache::UnitEntry::TermChunkRecord): a kind term's
  // independent chunks, and a handoff's or an end's unmoved digits. A plan
  // digit names a tensor node's digit, and the contract's place names a
  // digit of a boundary tensor.
  std::vector<CostCache::UnitEntry::TermChunkRecord>
  chunkRecords(const DerivationUnit &unit, const Skeleton &skeleton,
               const Atom &atom);

  // The ledger's price of `atom`, if it knows it.
  std::optional<double> known(const Atom &atom);
  // `atom`'s closed-form estimate (the class comment), ignoring the ledger.
  FailureOr<double> closedForm(const Atom &atom);
  // known(), else closedForm().
  FailureOr<double> estimateAtom(const Atom &atom);
  // The exact price, through the ledger; a check difference is an error at
  // the atom's op.
  FailureOr<double>
  priceAtom(const Atom &atom,
            std::shared_ptr<const std::vector<PrimitiveStep>> *steps);
  // The cut of `atom`, a kind term whose assignment prints as `assignment`,
  // emitted once per skeleton and assignment. The ledger's canonical keys
  // aren't used: a hit may be another placement's term, whose pieces read and
  // hold other values.
  FailureOr<std::shared_ptr<const CostCache::UnitEntry::Cut>>
  cutOf(const Atom &atom, const std::string &assignment);
  // The pieces of `atom`, a kind term, as cutOf: its kernel's
  // (KernelCost::pieces, null for a kernel of one module), or for a term
  // priced alone its own cut.
  FailureOr<std::shared_ptr<const CostCache::UnitEntry::Cut>>
  piecesOf(const Atom &atom, const std::string &assignment);

  KernelCostQuery &query;
  AtomLedger &ledger;
  std::map<const Skeleton *, std::unique_ptr<SkeletonState>> skeletons;
};

// The byte budget `doublings` doublings above a unit's unreplicated tile:
// - per boundary tensor, its tile at the frozen holding with the most mask
//   digits held that its digits allow (matched by extent);
// - the largest of these times 2^doublings;
// - floored at the largest boundary tensor's tile at the contract, since a
//   unit may always hold what it is handed and hands on.
PathBudget tileBudget(const DerivationUnit &unit, int doublings);

// The bytes per device of a unit's largest boundary tensor with no mask digit
// held, the most any of its boundary tensors can take. A budget of this many
// bytes lets every layout of the boundary tensors fit.
int64_t unheldBytes(const DerivationUnit &unit);

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_SEGMENT_PRICER_H
