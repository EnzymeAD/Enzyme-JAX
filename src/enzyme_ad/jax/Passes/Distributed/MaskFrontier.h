#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_MASK_FRONTIER_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_MASK_FRONTIER_H

#include "src/enzyme_ad/jax/Dialect/Distributed/FlatPlan.h"
#include "src/enzyme_ad/jax/Passes/Distributed/GuideStore.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"
#include "src/enzyme_ad/jax/Passes/Distributed/PathSolver.h"

#include <map>
#include <memory>
#include <string>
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
  // The guide alphabet's layouts within the cap.
  size_t alphabetSize = 0;
};

// The defaults are untuned.
struct FrontierOptions {
  // Link draws besides the median link.
  size_t samples = 2;
};

// The work frontiers have done.
struct FrontierStats {
  size_t frontiers = 0;
  size_t solves = 0;
  // The (lattice point, layout) states over every solve.
  size_t statesSolved = 0;
  // The frontiers' own build time, the guide stores' builds excluded.
  double buildSeconds = 0;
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

  const FrontierStats &stats() const { return statistics; }

private:
  FailureOr<std::unique_ptr<MaskFrontier>> build(const FlatPlanUnit &unit,
                                                 FrontierKey key);

  CostSetup setup;
  StoreOptions storeOptions;
  FrontierOptions options;
  // By key text.
  std::map<std::string, std::unique_ptr<MaskFrontier>> frontiers;
  FrontierStats statistics;
};

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_MASK_FRONTIER_H
