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
// - Colouring fix: a Kempe exchange between two groups of one prime that the
//   critical-path model expects to gain from, taken apart so that the repair
//   puts each moved digit where the exchange sends it.
namespace mlir::enzyme::distributed::lns {

class Evaluator;
struct EstimateSources;
struct Scored;

enum class DestroyKind {
  Random,
  Blamed,
  Opportunity,
  ColorGroup,
  OperatorNeighborhood,
  Fix
};
enum class RepairKind { Random, Greedy, Regret };

// Every built kind, in the order the options and logs list them. The
// `lns-destroys` default is every kind but fix (kDefaultDestroyKinds), and the
// `lns-repairs` default every kind but random (kDefaultRepairKinds).
inline constexpr DestroyKind kDestroyKinds[] = {
    DestroyKind::Random,
    DestroyKind::Blamed,
    DestroyKind::Opportunity,
    DestroyKind::ColorGroup,
    DestroyKind::OperatorNeighborhood,
    DestroyKind::Fix};
// The `lns-destroys` default: every kind but fix, whose exchanges cost much of
// a search's CPU and rarely gain. It stays available by name.
inline constexpr DestroyKind kDefaultDestroyKinds[] = {
    DestroyKind::Random, DestroyKind::Blamed, DestroyKind::Opportunity,
    DestroyKind::ColorGroup, DestroyKind::OperatorNeighborhood};
inline constexpr RepairKind kRepairKinds[] = {
    RepairKind::Random, RepairKind::Greedy, RepairKind::Regret};
// The `lns-repairs` default: the kinds that use gain estimates. Random can be
// selected by name.
inline constexpr RepairKind kDefaultRepairKinds[] = {RepairKind::Greedy,
                                                     RepairKind::Regret};

// The kind's name in `lns-destroys`/`lns-repairs` and Main/info.json.
llvm::StringRef destroyName(DestroyKind kind);
llvm::StringRef repairName(RepairKind kind);

// Whether a destroy can act on every plan. The draw passes over one that can't
// (opportunity, fix) when it is unavailable, so a destroy list needs at least
// one that always can.
bool destroyAlwaysAvailable(DestroyKind kind);

// The kinds a comma list names, in its order. Nullopt with `error` set on an
// unknown name, an empty list or a repeated name; for destroys, also on a list
// with no destroy that is always available.
std::optional<llvm::SmallVector<DestroyKind>>
parseDestroyKinds(llvm::StringRef text, std::string &error);
std::optional<llvm::SmallVector<RepairKind>>
parseRepairKinds(llvm::StringRef text, std::string &error);

// A digit a destroy wants placed in a particular group of its draft.
struct WantedDigit {
  Digit digit;
  // A group of the draft's plan or, with `newGroup`, a tag naming a group the
  // draft does not hold: the first digit with the tag starts it as a new
  // group, and later digits with the same tag join that group.
  unsigned target;
  bool newGroup;
};

// A destroyed plan, how many digits the destroy unsharded, and the digits it
// wants placed (placeWanted) before the repair adds its own.
struct Draft {
  Plan plan;
  unsigned removed;
  llvm::SmallVector<WantedDigit> wanted = {};
  // Per group of `plan`, the mesh digit its parent bound it to, which the gain
  // estimate assumes it keeps under hinted and median links
  // (GainEstimator::linkOf). There a group at or beyond `hints.size()`, or
  // with no hint, is priced on the median link.
  llvm::SmallVector<std::optional<unsigned>> hints = {};
  // The axes the destroy took a digit from, sorted and distinct, which the
  // pressure repair's first relief may not seat again.
  llvm::SmallVector<unsigned> takenAxes = {};
};

// `plan` without `digits` (drop), bound by `binding`: the draft every destroy
// builds. Its hints are the binding's mesh digits of the groups that keep a
// member, in order; an empty binding, for a plan never bound, gives none. It
// counts `digits` as removed and their axes as taken.
Draft takeOut(const Plan &plan, llvm::ArrayRef<unsigned> binding,
              llvm::ArrayRef<ShardedDigit> digits);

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
  // Per ProgramOrder step, whether it is a kernel step with a kernel event on
  // the rollout's critical path: the steps whose saving the gain estimate
  // counts.
  llvm::SmallVector<bool> criticalSteps;
};

// Per step of `order`, the seconds of its kernel events in `events`: a
// kernel's one event, a unit's dft and twiddle terms, or a communicating term
// kernel's runs and glue kernels. A term kernel's communication pieces are not
// counted; their time goes to blame through eventOwners. An edge has 0, and so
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

// A uniform draw in [0, 1).
double unitUniform(std::mt19937 &rng);

// A position in [0, count), usually near the front: floor(u^power * count)
// for u uniform in [0, 1). `count` must be positive.
unsigned biasedPick(std::mt19937 &rng, unsigned count, double power);

// Destroys. Each unshards some sharded digits of `plan`, bound by `binding`
// (its record binding, which an infeasible plan also has), through takeOut.

// `size` distinct digits drawn uniformly, fewer when fewer exist.
Draft randomDestroy(const Plan &plan, llvm::ArrayRef<unsigned> binding,
                    unsigned size, std::mt19937 &rng);
// `size` digits (fewer when fewer exist) taken one at a time by biasedPick
// from the digits not yet taken, ordered by (net score, axis, group) rising,
// so that low net scores usually go first. `net` holds every sharded digit.
Draft blamedDestroy(const Plan &plan, llvm::ArrayRef<unsigned> binding,
                    const DigitScores &net, unsigned size, double power,
                    std::mt19937 &rng);
// Every digit of a uniformly drawn group; nothing for a plan without groups.
Draft colorGroupDestroy(const Plan &plan, llvm::ArrayRef<unsigned> binding,
                        std::mt19937 &rng);
// Every digit whose axis is among the slots of a uniformly drawn entry of
// `neighborhoods` (kernelNeighborhoods'); nothing when it is empty.
Draft operatorNeighborhoodDestroy(
    const Plan &plan, llvm::ArrayRef<unsigned> binding,
    llvm::ArrayRef<llvm::SmallVector<unsigned>> neighborhoods,
    std::mt19937 &rng);

//===----------------------------------------------------------------------===//
// Colouring fix
//===----------------------------------------------------------------------===//

// A Kempe exchange between group `g` and group `h` of the same prime (or a new
// group): the members of each that a conflict chain links to the seeds change
// places. Within one group no axes conflict, so the swapped plan is legal and
// shards as many digits of each axis as before.
struct KempeMove {
  // The member (axis, g), then, for a two-seed exchange, a member of h.
  llvm::SmallVector<ShardedDigit, 2> seeds;
  unsigned g;
  // Another group of g's prime, or the parent's group count for a new group.
  unsigned h;
  // The axes going from g to h and from h to g, sorted.
  llvm::SmallVector<unsigned> left;
  llvm::SmallVector<unsigned> right;
  // The parent's groups after the exchange, in its order with a new group
  // last; a group the exchange empties has no axes.
  llvm::SmallVector<Group> groups;
  // `groups` without the empty ones.
  Plan plan;

  unsigned chainSize() const { return left.size() + right.size(); }
};

// The Kempe exchange of the member `seed` of the legal `plan` with group `h`
// (`plan.groups.size()` for a new group, which needs a spare mesh digit of the
// prime and takes no second seed), seeded also by `other`, an axis of h, when
// given. The chain grows by DigitProgram::conflict, which holds an axis with
// itself, so an axis in both groups moves both ways or not at all.
KempeMove kempe(const DigitProgram &program, const Plan &plan,
                ShardedDigit seed, unsigned h, std::optional<unsigned> other);

// The Kempe exchanges of the legal `plan` that give another plan:
//  - one seed: each member with each other group of its prime, then a new
//    group while the plan has fewer groups of that prime than mesh digits;
//  - two seeds: each pair of members of two groups of one prime.
// Sorted stably by chain size, and one per candidate key (the changed plan
// with each kept group named by its parent index), since two moves of one key
// get one inherited binding and so one score.
std::vector<KempeMove> fixMoves(const DigitProgram &program, const Plan &plan);

// The events of a plan at a binding, as the search reads them: an infeasible
// list for a refused unit or a bad part. A failure fails the caller.
using PlanEvents =
    function_ref<FailureOr<EventList>(const Plan &, llvm::ArrayRef<unsigned>)>;

// A changed plan's binding inherited from its parent's, with its model time.
struct InheritedBinding {
  // In canonicalBinding form.
  Binding binding;
  // criticalPathModel's time; infinite for an infeasible plan.
  double modelTime;
};

// `move.plan`'s binding inherited from `binding`, its parent's: each kept group
// keeps its mesh digit, and a new group tries the lowest free mesh digit of its
// prime in each swap class and takes the one of least model time (ties: the
// lowest digit). The result is in canonicalBinding form, so a kept group may
// end on another mesh digit of its class, or trade classes with a twin.
FailureOr<InheritedBinding> inheritedBinding(const DigitProgram &program,
                                             const Machine &machine,
                                             llvm::ArrayRef<unsigned> binding,
                                             const KempeMove &move,
                                             PlanEvents events);

// An exchange the model expects to gain from.
struct RankedFix {
  // The parent's model time less the changed plan's at `binding`.
  double score;
  KempeMove move;
  Binding binding;
};

struct FixRanking {
  // The parent's model time at its binding.
  double modelTime;
  // Best first.
  std::vector<RankedFix> fixes;
};

// The exchanges of `plan` bound by `binding` (fixMoves') whose score is above
// 1e-9 of the parent's model time, the best-scored one per changed plan,
// sorted by score falling, then chain size, then fixMoves' order. A changed
// plan that is infeasible scores nothing; so does every exchange of an
// infeasible parent.
FailureOr<FixRanking> rankFixes(const DigitProgram &program,
                                const Machine &machine, const Plan &plan,
                                llvm::ArrayRef<unsigned> binding,
                                PlanEvents events);

// `fix` taken apart from `plan`, its parent: every chain member leaves its
// group and is wanted in the other one. Then up to `extra` more digits of g
// and h that the exchange leaves in place are removed, lowest net score first
// (ties: by axis, then group), keeping at least one in each group so that it
// survives as a target. `net` holds every sharded digit; it may be null when
// `extra` is 0. Wanted targets name the dropped plan's groups; a group the
// draft no longer holds (emptied, or new) is a new-group tag.
Draft fixDestroy(const Plan &plan, llvm::ArrayRef<unsigned> binding,
                 const KempeMove &fix, unsigned extra, const DigitScores *net);

// `draft` with its wanted digits placed in order, each in its target where
// legal, and skipped where not; its `wanted` is then empty and its hints are
// kept, since placing only extends groups or appends new ones. Every repair
// starts from it.
Draft placeWanted(const DigitProgram &program, const Draft &draft);

//===----------------------------------------------------------------------===//
// Repairs
//===----------------------------------------------------------------------===//

// Up to a uniform draw in [0, removed + 1] digits added to the legal `draft`
// one at a time, each a uniformly drawn addable digit at a uniformly drawn
// legal group.
Plan randomRepair(const DigitProgram &program, const Plan &draft,
                  unsigned removed, std::mt19937 &rng);

// What a greedy or regret repair did, step by step, for the print.
struct RepairTrace {
  struct Step {
    Digit digit;
    // A group of the plan before the step, or a new group.
    unsigned group;
    bool newGroup;
    double gain;
    // The digit's regret; 0 for the greedy repair.
    double gap;
  };
  llvm::SmallVector<Step> steps;
  // The best gain when the repair stopped (not above 0); none when nothing
  // was addable.
  std::optional<double> stopBest;
};

// The estimate-driven repairs. Each starts from `draft` with its wanted digits
// already placed (placeWanted) and adds one digit per step, estimated by a new
// GainEstimator over the plan so far, the draft's hints and `criticalSteps`
// (GainEstimator's), until no addable digit has a positive gain. Groups a step
// adds go beyond the hints, so the hints stay valid. Fail only where the
// estimator does, on a part-cache=check difference; `trace`, when given,
// records the steps.

// Each step adds the (digit, group) of highest gain (ties: axis, prime, group
// rising). With probability `skipBest`, when the second pair also gains, the
// second instead, so that the repair does not simply rebuild the parent; the
// uniform draw is made only on a step that adds and only when `skipBest` is
// positive.
FailureOr<Plan> greedyRepair(const EstimateSources &sources, const Draft &draft,
                             llvm::ArrayRef<bool> criticalSteps,
                             double skipBest, std::mt19937 &rng,
                             RepairTrace *trace = nullptr);
// Each step adds, among the digits whose best gain is positive, the one of
// largest (regret gap, best gain, axis, prime) into its best group; it draws
// no random numbers.
FailureOr<Plan> regretRepair(const EstimateSources &sources, const Draft &draft,
                             llvm::ArrayRef<bool> criticalSteps,
                             RepairTrace *trace = nullptr);

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSMOVES_H
