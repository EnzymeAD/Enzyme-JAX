#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_MASK_FRONTIER_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_MASK_FRONTIER_H

#include "src/enzyme_ad/jax/Dialect/Distributed/FlatPlan.h"
#include "src/enzyme_ad/jax/Passes/Distributed/GuideStore.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"
#include "src/enzyme_ad/jax/Passes/Distributed/PathSolver.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringMap.h"

#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

// A mask's frontier: a few path solves of one unit's mask at different link
// settings, kept with summaries that price each plan at any links without a
// solve.
//
// Units whose contracts differ only in which physical axes carry their digits
// share a frontier key, and one frontier serves them all. Its members are
// solved on the key's first unit (the solving unit) with its mask digits in
// the key's slot order, over its guide alphabet at the median link, within
// the key's replication cap:
// - at the median link;
// - at `samples` draws of the machine's links on the key's anonymous axes,
//   seeded by the key, so the settings are a function of the key.
// A member is kept with its kernel time (link-free), the normal forms of its
// relayouts (link-free) and its peak, so its price at a setting is its kernel
// time plus each form priced there (priceForm).
namespace mlir::enzyme::distributed::lns {

// A unit's contract with its physical axes and mask digits renamed, plus a
// replication cap. Two units have equal keys exactly when one is the other
// with its physical axes renamed, at the same cap.
//
// The text holds the unit's operator (shapeKeyOf of the unit itself, so batch
// extents count) and one line per physical axis of extent 2 or more: its
// digits by stride, each a mask digit with the positions the contract's input
// and output hold on it, or a batch digit with the digit of the contract's
// input it holds. No line names an axis or another line, so sorting the lines
// renames the axes canonically, and axes with equal lines are interchangeable.
struct FrontierKey {
  std::string text;
  size_t cap = 0;
  // Per anonymous axis (in the text's order), the unit's physical axis.
  SmallVector<size_t> axisOf;
  // Per canonical slot, the unit's mask digit (an index into its maskDigits):
  // the mask digits of the anonymous axes in order, each axis's major-first.
  SmallVector<size_t> slotOf;
};

// `unit`'s frontier key at replication cap `cap`.
//
// Takes the context's DerivationCache, so the caller must not hold it.
FrontierKey frontierKeyOf(const FlatPlanUnit &unit, size_t cap);

// `plan` moved from the mask digits of the unit `key` was made from onto the
// key's canonical slots, and back. A plan over the slots means the same on
// every unit of the key.
FlatPlan toCanonicalSlots(const FlatPlan &plan, const FrontierKey &key);
FlatPlan fromCanonicalSlots(const FlatPlan &plan, const FrontierKey &key);

// `unit` with its mask digits and their `lin`/`lout` entries in the order of
// `key`'s canonical slots: mask digit w of the view is the unit's mask digit
// `key.slotOf[w]`. `key` is the unit's own.
FlatPlanUnit onCanonicalSlots(const FlatPlanUnit &unit, const FrontierKey &key);

// A frontier's plan and its summary.
struct FrontierMember {
  // Over the key's canonical slots.
  FlatPlan plan;
  // The setting it was solved at, an index into the frontier's settings.
  size_t setting = 0;
  // Its runs' dft and twiddles, which don't depend on links.
  double kernels = 0;
  // The normal forms of its enter, changes and leave, in that order, on the
  // solving unit's physical axes; relayouts that move nothing are left out.
  std::vector<NormalizedCollective> relayouts;
  PlanPeak peak;
  // The (lattice point, layout) states of its solve.
  size_t states = 0;
};

// `member`'s price at `params`, on the solving unit's axes: its kernels plus
// each relayout priced by priceForm. Fails with an error at `op` when a
// relayout can't be planned.
FailureOr<double> priceMember(const FrontierMember &member,
                              const MeshCostParams &params, Operation *op);

struct MaskFrontier {
  // The solving unit's key.
  FrontierKey key;
  // The distinct link settings solved at, on the solving unit's axes: the
  // median link first, then the draws, repeats by meshParamsKey dropped.
  SmallVector<MeshCostParams> settings;
  // One per distinct plan, the earliest setting's; none when no solve found
  // a plan.
  std::vector<FrontierMember> members;
  // The guide alphabet's layouts within the cap, over the canonical slots:
  // what every member's solve ran over.
  SmallVector<Layout> alphabet;
};

// The defaults are untuned.
struct FrontierOptions {
  // Link draws besides the median link.
  size_t samples = 2;
  // Re-price every answer of `price` term by term on the asking unit, and
  // fail when the two disagree.
  bool check = false;
};

// A unit's price from its key's frontier at one binding.
struct FrontierPrice {
  // Over the asking unit's mask digits; none, with an infinite cost, when the
  // frontier has no member or the budget is below the unit's tile.
  std::optional<FlatPlan> plan;
  double cost = std::numeric_limits<double>::infinity();
  // The member taken, an index into the frontier's members.
  std::optional<size_t> member;
  PlanPeak peak;
  // With FrontierOptions::check, the plan's term-by-term price on the asking
  // unit, which agrees with `cost`.
  std::optional<double> reprice;
};

// The work frontiers have done.
struct FrontierStats {
  size_t frontiers = 0;
  size_t solves = 0;
  // The (lattice point, layout) states over every solve.
  size_t statesSolved = 0;
  // The frontiers' own build time, the guide stores' builds excluded.
  double buildSeconds = 0;
  // Calls of `price`, those answered from its memo, and its re-prices.
  size_t prices = 0;
  size_t memoHits = 0;
  size_t checks = 0;
};

// The frontiers of one cost setup, built on first request per key. One per
// search or print; not thread-safe.
class MaskFrontiers {
public:
  MaskFrontiers(const CostSetup &setup, const StoreOptions &storeOptions,
                const FrontierOptions &options)
      : setup(setup), storeOptions(storeOptions), options(options) {}

  // The frontier of `unit`'s key at `budget`'s cap: replicationCap of its
  // bytes, lowered to its maxReplicated when set. Null when the budget is
  // below the unit's tile, so no plan fits it. The first request for a key
  // builds it on `unit` with its mask digits in the key's slot order: the
  // unit's guide store (GuideStore::get), its guide alphabet at the median
  // link, one table build within the cap, and one solvePath per setting.
  // Fails, with an error at the unit's op, when the build does, or when a
  // member's summary disagrees with its solve's cost; a later request then
  // builds again.
  //
  // Every mask digit has extent 2 (getFlatPlanUnit refuses odd primes), so a
  // layout's bytes depend only on how many mask digits it replicates, and
  // every layout within the cap fits every budget of that cap. A frontier is
  // therefore solved within its cap alone, and every budget of that cap
  // shares it. Its solves break ties over the key's slots, so as long as
  // prices don't depend on which physical axes carry the digits, a frontier
  // is a function of its key, whichever unit solved it.
  //
  // Takes the context's DerivationCache, so the caller must not hold it.
  FailureOr<const MaskFrontier *> get(const FlatPlanUnit &unit,
                                      const PathBudget &budget);

  // `unit`'s price within `budget` at `links` (link parameters per physical
  // axis) from the frontier `get` gives, never a solve once the key is built.
  // Only the bandwidth and round latency of the axes carrying the unit's
  // digits, and the launch latency, are read from `links`; axes outside the
  // key have extent 1.
  //
  // - the links of the key's anonymous axes (the binding) are moved from the
  //   asking unit's axes onto the solving unit's through both keys' axisOf,
  //   and each member is priced there by its summary (priceMember). Equal
  //   keys mean the two units differ only in which physical axes carry their
  //   digits, so the solving unit's relayouts at the moved links are the
  //   asking unit's at its own, renamed;
  // - the cheapest member is taken, ties going to the lower member, and
  //   handed back over `unit`'s mask digits. Every member fits every budget
  //   of the key's cap (see `get`);
  // - answers are memoized per binding: the key and the links of its
  //   anonymous axes, which are all a member's price reads.
  //
  // Fails, with an error at the unit's op, when `get` or a member's price
  // does, or with `check` when the term-by-term re-price on `unit` at `links`
  // disagrees. Takes the context's DerivationCache, so the caller must not
  // hold it.
  FailureOr<FrontierPrice> price(const FlatPlanUnit &unit,
                                 const PathBudget &budget,
                                 const MeshCostParams &links);
  // At the setup's machine's own links.
  FailureOr<FrontierPrice> price(const FlatPlanUnit &unit,
                                 const PathBudget &budget);

  const FrontierStats &stats() const { return statistics; }

private:
  // A unit's key with the frontier built for it: an index into `frontierList`,
  // unset until a build succeeds.
  struct UnitKey {
    FrontierKey key;
    std::optional<size_t> frontier;
  };
  // A binding, the key of `priceMemo`: the frontier, the launch latency and,
  // per anonymous axis in the key's order, the asking unit's bandwidth and
  // round latency there. Two prices with equal bindings move the same links
  // onto the solving unit's axes.
  struct Binding {
    size_t frontier;
    int64_t launchLatency;
    SmallVector<std::pair<double, int64_t>, 4> axes;
    bool operator<(const Binding &other) const {
      return std::tie(frontier, launchLatency, axes) <
             std::tie(other.frontier, other.launchLatency, other.axes);
    }
  };
  // A memoized answer of `price`: no member when the frontier has none.
  struct KeptPrice {
    std::optional<size_t> member;
    double cost = std::numeric_limits<double>::infinity();
  };

  // As `get`, with `unit`'s own key in `unitKey` when the frontier isn't
  // null.
  FailureOr<const MaskFrontier *> find(const FlatPlanUnit &unit,
                                       const PathBudget &budget,
                                       const UnitKey *&unitKey);
  FailureOr<std::unique_ptr<MaskFrontier>> build(const FlatPlanUnit &unit,
                                                 FrontierKey key);

  CostSetup setup;
  StoreOptions storeOptions;
  FrontierOptions options;
  // Each unit's key by (op, cap), and its replication cap by (op, byte
  // budget), so a repeated request derives neither again. A unit is taken to
  // be a function of its op while the frontiers live, and its op not to be
  // erased meanwhile; with `check`, every `price` derives both again and
  // fails when they differ from those kept.
  DenseMap<std::pair<Operation *, size_t>, size_t> unitKeyIndices;
  DenseMap<std::pair<Operation *, int64_t>, std::optional<size_t>>
      replicationCaps;
  std::deque<UnitKey> unitKeys;
  // The built frontiers, and their indices by key text.
  std::vector<std::unique_ptr<MaskFrontier>> frontierList;
  llvm::StringMap<size_t> frontierIndices;
  std::map<Binding, KeptPrice> priceMemo;
  FrontierStats statistics;
};

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_MASK_FRONTIER_H
