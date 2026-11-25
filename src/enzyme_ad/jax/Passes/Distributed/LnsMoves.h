#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSMOVES_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSMOVES_H

#include "src/enzyme_ad/jax/Passes/Distributed/LnsEvents.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMachine.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsPlan.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsRollout.h"

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <optional>
#include <random>
#include <string>
#include <vector>

// The plan search's moves: the destroys that unshard part of the current plan,
// the repairs that shard digits again, and the credit and blame the aimed
// destroys rank digits by.
//
// - Credit: the compute seconds a sharded digit saves on the critical path.
// - Blame: the delay on the critical path that the communication a digit owns
//   (eventOwners) causes.
// - Net score: credit less blame; a low one marks a digit whose communication
//   costs more than its sharding saves.
namespace mlir::enzyme::distributed::lns {

class Evaluator;
struct Scored;

enum class DestroyKind { Random, Blamed, ColorGroup, OperatorNeighborhood };
enum class RepairKind { Random };

// Every built kind, in the order the options and logs list them. The
// `lns-destroys` default in Passes.td must list every destroy kind.
inline constexpr DestroyKind kDestroyKinds[] = {
    DestroyKind::Random, DestroyKind::Blamed, DestroyKind::ColorGroup,
    DestroyKind::OperatorNeighborhood};
inline constexpr RepairKind kRepairKinds[] = {RepairKind::Random};

// The kind's name in `lns-destroys`/`lns-repairs` and Main/info.json.
llvm::StringRef destroyName(DestroyKind kind);
llvm::StringRef repairName(RepairKind kind);

// The kinds a comma list names, in its order. Nullopt with `error` set on an
// unknown name, an empty list or a repeated name.
std::optional<llvm::SmallVector<DestroyKind>>
parseDestroyKinds(llvm::StringRef text, std::string &error);
std::optional<llvm::SmallVector<RepairKind>>
parseRepairKinds(llvm::StringRef text, std::string &error);

// A destroyed plan and how many digits the destroy unsharded.
struct Draft {
  Plan plan;
  unsigned removed;
};

// A sharded digit to nanoseconds, in shardedDigits' order.
using DigitScores = DelaysByOwner;

// What one kernel step (a kernel or a unit) saves under a plan.
struct StepCredit {
  // Its index in ProgramOrder::steps.
  unsigned step;
  // Its kernel events' seconds under the nothing-sharded plan and under the
  // plan. Without the nothing-sharded plan's events (an infeasible plan),
  // `unsharded` is `sharded`, so the step saves nothing.
  double unsharded;
  double sharded;
  // Whether one of its kernel events is on the rollout's critical path.
  bool critical;
};

// Credit and blame of every sharded digit of one bound plan.
struct Heuristics {
  // Both hold every sharded digit of the plan.
  DigitScores credit;
  DigitScores blame;
};

// Per step of `order`, the seconds of its kernel events in `events`: a
// kernel's one event, or a unit's dft and twiddle terms. An edge has 0, and so
// does `end`, whose kernel event takes no time.
std::vector<double> kernelSecondsByStep(const ProgramOrder &order,
                                        const EventList &events);

// Per kernel step of `order`, in program order, its seconds in the feasible
// `events` (run as `record`) and in the nothing-sharded plan's (`unsharded`,
// kernelSecondsByStep's, or empty when that plan is infeasible), and whether
// it is critical.
std::vector<StepCredit> kernelStepCredits(const ProgramOrder &order,
                                          const EventList &events,
                                          const CostRecord &record,
                                          llvm::ArrayRef<double> unsharded);

// The credit and blame of the digits of the feasible `plan` bound by
// `binding`, whose events `events` (boundEvents' of `order` on `machine`) ran
// as `record`. `axes` is stepAxes(order, program), and `unsharded` is
// kernelSecondsByStep of the nothing-sharded plan's events, or empty when that
// plan is infeasible, which gives no digit any credit.
//
// - Credit, split evenly. A kernel step whose kernel events are all off the
//   critical path earns nothing. One on it saves its unsharded seconds less its
//   seconds under `plan`, split evenly over the sharded digits of its slots'
//   axes. A step slower sharded passes on a negative credit. Steps, not events,
//   are matched: a unit's fixed plan has as many terms as the plan gives it.
// - Blame. Each kernel event on the critical path passes its delay by owner
//   (delaysByOwner) to the owning digits.
Heuristics creditAndBlame(const ProgramOrder &order,
                          llvm::ArrayRef<StepAxes> axes, const Machine &machine,
                          const Plan &plan, llvm::ArrayRef<unsigned> binding,
                          const EventList &events, const CostRecord &record,
                          llvm::ArrayRef<double> unsharded);

// The feasible `scored`'s credit and blame at its record binding, whose events
// are read again through `evaluator` (Scored keeps no events). `unsharded` is
// as in creditAndBlame. Fails, with an error emitted, only on a
// part-cache=check difference.
FailureOr<Heuristics> heuristics(Evaluator &evaluator, const Scored &scored,
                                 llvm::ArrayRef<double> unsharded);

// Credit less blame, per digit.
DigitScores netScores(const Heuristics &heuristics);

// The slots' axes of each distinct kernel op of `order` (units included), in
// order of first occurrence, so that a callee's kernels count once however
// often it is called. `axes` is stepAxes(order, program).
std::vector<llvm::SmallVector<unsigned>>
kernelNeighborhoods(const ProgramOrder &order, llvm::ArrayRef<StepAxes> axes);

// A uniform draw in [low, high].
unsigned uniform(std::mt19937 &rng, unsigned low, unsigned high);

// A position in [0, count), usually near the front: floor(u^power * count)
// for u uniform in [0, 1). `count` must be positive.
unsigned biasedPick(std::mt19937 &rng, unsigned count, double power);

// Destroys. Each unshards some sharded digits of `plan` (drop) and counts them.

// `size` distinct digits drawn uniformly, fewer when fewer exist.
Draft randomDestroy(const Plan &plan, unsigned size, std::mt19937 &rng);
// `size` digits (fewer when fewer exist) taken one at a time by biasedPick
// from the digits not yet taken, ordered by (net score, axis, group) rising,
// so that low net scores usually go first. `net` holds every sharded digit.
Draft blamedDestroy(const Plan &plan, const DigitScores &net, unsigned size,
                    double power, std::mt19937 &rng);
// Every digit of a uniformly drawn group; nothing for a plan without groups.
Draft colorGroupDestroy(const Plan &plan, std::mt19937 &rng);
// Every digit whose axis is among the slots of a uniformly drawn entry of
// `neighborhoods` (kernelNeighborhoods'); nothing when it is empty.
Draft operatorNeighborhoodDestroy(
    const Plan &plan, llvm::ArrayRef<llvm::SmallVector<unsigned>> neighborhoods,
    std::mt19937 &rng);

// Up to a uniform draw in [0, removed + 1] digits added to the legal `draft`
// one at a time, each a uniformly drawn addable digit at a uniformly drawn
// legal group.
Plan randomRepair(const DigitProgram &program, const Plan &draft,
                  unsigned removed, std::mt19937 &rng);

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSMOVES_H
