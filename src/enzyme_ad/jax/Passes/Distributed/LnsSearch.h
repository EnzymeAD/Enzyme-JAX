#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSSEARCH_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSSEARCH_H

#include "src/enzyme_ad/jax/Passes/Distributed/AxisDecisions.h"
#include "src/enzyme_ad/jax/Passes/Distributed/CheckParts.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsChunks.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsEstimates.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsEvents.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMachine.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMemory.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMoves.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsPartCache.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsPlan.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsRollout.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsSchedule.h"
#include "src/enzyme_ad/jax/Passes/Distributed/PricingFaults.h"
#include "src/enzyme_ad/jax/Passes/Distributed/SparseDerivation.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/StringRef.h"

#include <chrono>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

// Plan search by large neighbourhood search (LNS).
//
// - Current plan: the search holds one plan and improves it move by move.
// - Move: a destroy unshards some digits of the current plan and a repair
//   shards some digits again, giving a child plan.
// - Memo: a child is priced by rollouts of its events (LnsRollout.h): under
//   its start binding, then along the binding walk from there (LnsWalk.h),
//   its record being the best binding rolled out. A plan met before is
//   answered from the memo and never rolled out again.
// - Memory: under a device memory capacity, a plan's record carries the bytes
//   its account (LnsMemory.h) holds past the capacity, so plans that overflow
//   less rank first, then by time. A child whose account overflows more than
//   the current plan's record would lose to it whatever its time, so it can be
//   screened: answered by a stand-in without a rollout (SearchCore::screen).
//   The start and restart plans are drawn until one fits
//   (SearchCore::entryPlan).
// - Acceptance: the child replaces the current plan when it is not worse.
// - Restarts: after `patience` moves without a new best, the search restarts
//   from a random plan, or under a memory capacity from an entry plan. The
//   best counted is the whole search's, or under PatienceScope::Episode the
//   episode's. Under a capacity a move lowering the episode's overflow also
//   counts as progress (SearchCore::noteEpisodeOverflow).
// - Budget: the search stops after `rollouts` rollouts or `moves` moves. The
//   best plan is the answer: the search's prices are already at the mesh's
//   own links.
namespace mlir::enzyme::distributed::lns {

// Where a new plan's binding starts.
enum class StartBinding {
  // The plan's linear assignment (lns::assign), first-fit where its links are
  // alike or its unbound events can't be read at the median link.
  Assignment,
  FirstFit,
};

// "assignment" or "first-fit"; nullopt for any other text.
std::optional<StartBinding> parseStartBinding(llvm::StringRef text);

// Whose best a new best must beat to restart the patience count
// (Settings::patience).
enum class PatienceScope {
  // The whole search's. An episode that improves on its own start without
  // beating earlier episodes' best is still counted from the search's last new
  // best or its restart, whichever is later.
  Overall,
  // The episode's own, so that an episode ends only once it has stalled.
  Episode,
};

// "overall" or "episode"; nullopt for any other text.
std::optional<PatienceScope> parsePatienceScope(llvm::StringRef text);

// The answer's schedule: each function body's order (bodyOrders), and what
// it does to the answer's list order.
struct WinnerSchedule {
  std::vector<BodyOrder> order;
  // Measured only when asked: the rollout's and the model's times of the
  // list in the schedule's order, its kernels moved and producer-consumer
  // pairs broken (OrderMoves), and its chains held (Schedule::holds).
  double rolloutTime = 0;
  double modelTime = 0;
  unsigned moved = 0;
  unsigned held = 0;
  unsigned pairsBroken = 0;
};

// The order a plan's events are rolled out in.
enum class RolloutOrder {
  // As the program lists them.
  List,
  // Their greedy schedule (LnsSchedule.h), for the bindings rolled out; the
  // walk rates bindings by the model of their list order.
  Greedy,
  // As Greedy, and the walk rates bindings by the model of their schedule.
  GreedyWalk,
};

std::optional<RolloutOrder> parseRolloutOrder(llvm::StringRef text);

// What the greedy rollout order did: the event lists it scheduled and, summed
// over them, model passes, kernels moved, chains held and producer-consumer
// pairs broken; the lists it put in a schedule kept from before; and its CPU
// seconds, which the events, walk and heuristics seconds include.
struct ScheduleCounts {
  unsigned lists = 0;
  // Lists in a binding's kept schedule, scheduled before.
  unsigned reused = 0;
  unsigned passes = 0;
  unsigned moved = 0;
  unsigned held = 0;
  unsigned pairsBroken = 0;
  double cpu = 0;
};

// Which children a search under a memory capacity rolls out.
enum class MemoryScreen {
  // Not a child whose account overflows more than the current plan's record.
  Dominance,
  // Every child.
  Off,
};

// "dominance" or "off"; nullopt for any other text.
std::optional<MemoryScreen> parseMemoryScreen(llvm::StringRef text);

// How a search under a memory capacity picks its start and restart plans.
enum class MemoryEntry {
  // Drawn and relieved until one fits (SearchCore::entryPlan).
  Fit,
  // As without a capacity.
  Off,
};

// "fit" or "off"; nullopt for any other text.
std::optional<MemoryEntry> parseMemoryEntry(llvm::StringRef text);

// Whether a search under a memory capacity draws the pressure repair
// (SearchCore::pressureAim).
enum class MemoryRepair {
  Pressure,
  // Only the repairs of Settings::repairs.
  Off,
};

// "pressure" or "off"; nullopt for any other text.
std::optional<MemoryRepair> parseMemoryRepair(llvm::StringRef text);

// Whether the search ends before its budget once its significant bests stop
// arriving (earlyStopReached) or its moves stop rolling out plans
// (idleMovesReached).
enum class EarlyStopMode {
  On,
  // The search runs its whole budget and doesn't evaluate the rules.
  Off,
  // The search runs its whole budget, and the trace records where On would
  // have stopped (ConvergenceTrace::stop).
  Check,
};

// "on", "off" or "check"; nullopt for any other text.
std::optional<EarlyStopMode> parseEarlyStopMode(llvm::StringRef text);

// Which of the early stop's two rules held.
enum class EarlyStopRule {
  // earlyStopReached: the significant bests stopped arriving.
  Stall,
  // idleMovesReached: the search's moves stopped rolling out plans.
  IdleMoves,
};

// "stall" or "idle-moves".
llvm::StringRef describeEarlyStopRule(EarlyStopRule rule);

// What ended the search's moves.
enum class SearchEnd {
  // Settings::rollouts was spent.
  Rollouts,
  // Settings::moves were made.
  Moves,
  // A rule of the early stop held under EarlyStopMode::On.
  EarlyStop,
};

// "rollouts", "moves" or "early-stop".
llvm::StringRef describeSearchEnd(SearchEnd end);

// The early stop's rules (earlyStopReached, idleMovesReached) and the floor
// on the stall (SearchCore::floorReleased). The numeric defaults other than
// minStall and minSeconds are untuned.
struct EarlyStop {
  EarlyStopMode mode = EarlyStopMode::On;
  // The least relative fall in time from the last significant best that
  // makes a new best significant. In [0, 1).
  double epsilon = 0.005;
  // The restarts that must begin after the last significant best.
  unsigned restarts = 2;
  // The least stall, in rollouts; none for 2 x Settings::patience.
  std::optional<unsigned> minStall = 60;
  // The stall must also reach this multiple of the rollouts spent when the
  // last significant best was found. Finite and non-negative.
  double factor = 1;
  // The least moves since the last rollout for idleMovesReached; none for
  // 2 x Settings::patience.
  std::optional<unsigned> idleMoves;
  // Under a capacity, whether a rule that holds is overridden while the best
  // plan overflows and the episode under way lowered its overflow within the
  // last Settings::patience moves (SearchCore::stopsEarly).
  bool overflowHold = false;
  // The floor: the stall may not end the search before it has run minSeconds
  // of CPU (ConvergenceTrace::Effort::cpuSeconds), or, when minRollouts is
  // set, spent that many rollouts instead. 0 seconds is no floor.
  // Non-negative and finite.
  double minSeconds = 30;
  std::optional<unsigned> minRollouts;
};

// The search's budget and move parameters. The numeric defaults rollouts,
// moves and destroyFraction are untuned.
struct Settings {
  // Rollouts, a plan's walk taking several; a plan met before costs none.
  unsigned rollouts = 2000;
  // The cap on moves, since a search circling among met plans spends no
  // rollouts.
  unsigned moves = 5000;
  unsigned seed = 0;
  // A destroy unshards between 1 and this share of the current plan's sharded
  // digits. In (0, 1].
  double destroyFraction = 0.3;
  // Moves without a new best (the search's or the episode's, as
  // patienceScope says), or under a capacity with patienceOnOverflow without
  // a fall of the episode's overflow, before a restart.
  unsigned patience = 100;
  PatienceScope patienceScope = PatienceScope::Overall;
  // Under a capacity, whether lowering the episode's overflow also restarts
  // the patience count (SearchCore::noteEpisodeOverflow).
  bool patienceOnOverflow = true;
  // Whether a new plan's binding is walked from its start binding; off, a
  // plan is rolled out once, under its start binding.
  bool walk = true;
  // The most moves a step of the walk rates (mcpWalk's movesPerStep); 0 rates
  // every move that passes its filter.
  unsigned walkMoves = 3;
  StartBinding start = StartBinding::Assignment;
  // The destroys and repairs a move draws among, uniformly; neither is empty
  // or repeats a kind.
  llvm::SmallVector<DestroyKind> destroys{std::begin(kDefaultDestroyKinds),
                                          std::end(kDefaultDestroyKinds)};
  llvm::SmallVector<RepairKind> repairs{std::begin(kDefaultRepairKinds),
                                        std::end(kDefaultRepairKinds)};
  // The biasedPick power of the blamed, opportunity and fix destroys.
  // Untuned.
  double biasedPickPower = 3.0;
  // The greedy repair's chance of taking the second-best addition. Untuned.
  double skipBest = 0.05;
  // How the repairs' and the opportunity destroy's gain estimates time
  // communication.
  GainLinks gainLinks = GainLinks::Hinted;
  // Ignored without a memory capacity, as are the two below.
  MemoryScreen memoryScreen = MemoryScreen::Dominance;
  MemoryEntry memoryEntry = MemoryEntry::Fit;
  // The most random plans an entry plan draws while entry plans fit.
  // Positive. Untuned.
  unsigned entryDraws = 4;
  // The most barred repairs that walk an entry plan whose draws all miss the
  // capacity down on the memory account (SearchCore::walkEntry); 0 walks
  // none. Untuned.
  unsigned entryKicks = 8;
  // The chance a walk's kick, or under pressureWalkDestroys a pressure
  // repair's destroy, takes one whole group (colorGroupDestroy) rather than a
  // random sample of digits. In [0, 1]. Untuned.
  double entryGroupShare = 0.75;
  // Whether a move that draws the pressure repair destroys as the entry walk
  // does (SearchCore::walkDestroy), rather than among `destroys`.
  bool pressureWalkDestroys = false;
  // Relief aims at (1 - memoryMargin) of the capacity, a margin under it. In
  // [0, 1). Untuned.
  double memoryMargin = 0.02;
  MemoryRepair memoryRepair = MemoryRepair::Pressure;
  // The chance a move from a plan in the band (it fits the capacity, but its
  // account's peak is above the target) draws the pressure repair. In [0, 1].
  // Untuned.
  double pressureBandShare = 0;
  // The least chance a move from a plan over the capacity draws the pressure
  // repair, once the back-off has halved it (SearchCore::pressureAim). In
  // (0, 1]. Untuned.
  double pressureFloor = 0.125;
  EarlyStop earlyStop;

  // EarlyStop::minStall and idleMoves resolved against patience, in 64 bits
  // since twice the patience may not fit an unsigned.
  uint64_t earlyStopMinStall() const {
    return earlyStop.minStall.value_or(2 * uint64_t(patience));
  }
  uint64_t earlyStopIdleMoves() const {
    return earlyStop.idleMoves.value_or(2 * uint64_t(patience));
  }
};

// A plan as evaluated.
struct Scored {
  // As first met: its group order indexes `binding`.
  Plan plan;
  // The record binding: the best one rolled out, the start binding unless the
  // walk found a better one.
  Binding binding;
  CostRecord record;
  // The sum of the parts' prices at `binding`, for comparison with the
  // rollout's time.
  LeafCost sumOfParts;
  // The plan's number among the plans met for the first time, from 1. A
  // screened plan takes its number when it is screened, so that it has the
  // number it would have without screening.
  unsigned uid;
  // The uid of the plan whose move first met this one; none for the start and
  // restart plans.
  std::optional<unsigned> parentUid;
  // The plan's rollouts: its start binding's and its walk's trials.
  unsigned rollouts = 1;
  // The start binding's rollout time.
  double startTime = 0;
  // Under a capacity, the plan's account overflow (Evaluator::accountOverflow).
  // Unlike the record's, it is held by every plan, infeasible and screened ones
  // included, and doesn't depend on whether the plan was screened.
  std::optional<uint64_t> accountOverflow;
  // A stand-in for a plan screened without a rollout (SearchCore::screen):
  // no binding or parts, and a record holding only its account's overflow.
  // It is neither feasible nor infeasible, and loses to both.
  bool screened = false;
  // Under chunk-refine=check, the estimate of a plan credited mode would not
  // have refined, which it doesn't rank by.
  std::optional<double> skippedEstimate;

  bool feasible() const { return !screened && !record.infeasible; }
};

// What a search did. CPU times are process seconds.
struct Counters {
  // Every rollout, of start bindings and walk trials: what the budget counts.
  unsigned rollouts = 0;
  // Plans evaluated for the first time, infeasible ones included.
  unsigned plans = 0;
  unsigned moves = 0;
  // Evaluations answered from the memo.
  unsigned metPlanHits = 0;
  unsigned restarts = 0;
  // Moves whose child replaced the current plan.
  unsigned accepted = 0;
  // Moves whose child was a new best; restarts are not counted.
  unsigned newBests = 0;
  // Relief's steps and the digits they evicted.
  struct ReliefCounts {
    unsigned steps = 0;
    unsigned evictions = 0;
  };
  // Under a memory capacity or memory-check: the plans memory-check compared
  // with their parts, the rollouts of plans that overflow, and whether the
  // current plan ever overflowed. Under MemoryScreen::Dominance: the distinct
  // plans screened, the times a screened plan was met again and screened
  // again, and the screened plans met again that passed and were rolled out.
  // Under MemoryEntry::Fit: the entry plans that fit and those that didn't,
  // their draws, the walk's kicks and the entry plans it brought to fit, their
  // relief, and the start plan's draws (0 for nothing sharded). Under a
  // capacity: the start plan's violation, 0 when it fits, and the moves made
  // from a feasible current plan over the capacity. Under
  // MemoryRepair::Pressure: the pressure repairs, their relief steps and the
  // digits those evicted, their children whose account fits the capacity, the
  // children that overflow less than their parent and those that are their
  // parent again, and, with a positive pressureBandShare, the moves made from
  // a current plan in the band. Under a capacity: the moves that lowered their
  // episode's least overflow (SearchCore::noteEpisodeOverflow), and the moves
  // at which an early-stop rule held but EarlyStop::overflowHold overrode it.
  struct {
    unsigned checks = 0;
    unsigned overflowingRollouts = 0;
    bool heldOverflow = false;
    unsigned screened = 0;
    unsigned screenedAgain = 0;
    unsigned rolledOutAfterScreening = 0;
    unsigned entryPlans = 0;
    unsigned entryUnfit = 0;
    unsigned entryDraws = 0;
    unsigned entryKicks = 0;
    unsigned entryWalkedFit = 0;
    ReliefCounts entryRelief;
    unsigned startDraws = 0;
    std::optional<uint64_t> startViolation;
    unsigned pressureRepairs = 0;
    ReliefCounts pressureRelief;
    unsigned pressureFit = 0;
    unsigned pressureImproved = 0;
    unsigned pressureParentAgain = 0;
    unsigned movesOver = 0;
    unsigned movesInBand = 0;
    unsigned overflowFalls = 0;
    unsigned earlyStopHeld = 0;
  } memory;
  // Plans whose record is infeasible.
  unsigned infeasible = 0;
  // Bindings the walks priced for the model, and walk trials that beat their
  // walk's record so far.
  unsigned walkRatings = 0;
  unsigned walkKept = 0;
  // What the start bindings' assignments did, under StartBinding::Assignment:
  // each plan is solved, skipped or a fallback, and `moved` counts the solved
  // ones whose binding differs from first-fit.
  struct {
    unsigned solved = 0;
    unsigned skipped = 0;
    unsigned fallbacks = 0;
    unsigned moved = 0;
  } assignment;
  // Per kind, the moves that used it and, for a destroy, the draws that found
  // it unavailable and drew again. Restarts use no counted repair.
  struct DestroyUse {
    unsigned used = 0;
    unsigned unavailable = 0;
  };
  std::map<DestroyKind, DestroyUse> destroys;
  std::map<RepairKind, unsigned> repairs;
  // The gains the greedy and regret repairs and the opportunity destroy
  // estimated.
  EstimateCounts estimates;
  struct {
    // Drawing and applying destroys and repairs, less `heuristics`, `fix`
    // and `estimates`.
    double moves = 0;
    // Credit and blame of the plans the blamed destroy ranks and the fix
    // destroy orders its extra digits by: re-reading their record bindings'
    // events, and the nothing-sharded plan's once.
    double heuristics = 0;
    // Ranking the fix destroy's exchanges (rankFixes): the parts and model
    // of the plan at its record binding and of each changed plan at its
    // inherited binding.
    double fix = 0;
    // The greedy and regret repairs after placeWanted, and the opportunity
    // destroy's opportunity costs: mostly their gain estimates' reads through
    // the median part cache.
    double estimates = 0;
    // Choosing start bindings: under the assignment, the median parts reads
    // (which lower the kernels they meet first, for the bound reads to
    // share), the unbound events, the charges and the solves.
    double binding = 0;
    // Parts and events of start bindings and record bindings.
    double parts = 0;
    double events = 0;
    // Every rollout's simulation, walk trials included.
    double simulation = 0;
    // The walks less their rollouts' simulation: rating reads (parts and
    // events), model passes, and listing and filtering single moves.
    double walk = 0;
    // Writing the candidate logs under a logging root, the parts' JSON
    // included.
    double logging = 0;
    // Building the memory account, each plan's overflow, and memory-check.
    double memory = 0;
  } cpu;
};

// How a search's best plan improved over its effort, so that a run shows
// whether its budget saturated it and a stopping rule can be judged against it
// afterwards. Recording it reads no random number and changes no decision.
struct ConvergenceTrace {
  // What made a plan the best.
  enum class Source { Start, Move, Restart, Finish };
  // A plan's standing, copied out of its Scored, which the evaluator's memo
  // owns.
  struct Standing {
    unsigned uid = 0;
    // The time the search ranks the plan by (CostRecord::rankTime): its
    // rollout time unless chunk runs credit or refine it. None for an
    // infeasible plan.
    std::optional<double> time;
    // Under a capacity, the record's overflow; meaningless when `time` is
    // none.
    uint64_t overflow = 0;
  };
  // The effort spent when an entry was recorded. CPU seconds are the process's
  // since the search began, less Counters::cpu.logging: the candidate logs and
  // the parts read for them, memory-check and check-parts. Elapsed seconds are
  // wall time since the search began.
  struct Effort {
    unsigned moves = 0;
    unsigned rollouts = 0;
    unsigned plans = 0;
    unsigned restarts = 0;
    double cpuSeconds = 0;
    double elapsedSeconds = 0;
    // Under UnitPlans::Sparse, the keys both archives hold, answers and
    // refusals alike, which the search's memory grows with; none otherwise.
    std::optional<size_t> answers;
    // The process's peak resident memory, where the platform reports it.
    std::optional<uint64_t> peakResidentBytes;
  };
  // One change of the best plan, however small. When finalists are judged,
  // a last `Finish` entry gives the answer as judged, so that the trace ends at
  // the answer. It may repeat the last best's uid and carries the effort of
  // the whole budget, so a reader of the effort at the last improvement skips
  // it.
  struct BestChange {
    Standing standing;
    Source source;
    // The relative fall in time from the previous best, when both are
    // feasible with equal overflow; none otherwise, and for the finishing
    // entry, whose judged time is not comparable with the search's.
    std::optional<double> gain;
    // Whether the best is significant to the early stop: the start plan, and
    // each later best whose time falls by at least EarlyStop::epsilon,
    // relatively, from the last significant best's, or whose feasibility or
    // overflow differs from it. The finishing entry is never significant.
    bool significant = false;
    Effort effort;
  };
  // The best plan of one episode: from the start, or a restart, until the
  // next restart or the end of the search. Episode i follows restart i.
  struct EpisodeBest {
    Standing standing;
    // The moves made when the episode's best was found, or when the episode
    // began if its best is its start or restart plan.
    unsigned bestMoves = 0;
    // The moves and rollouts when the episode ended, and whether a restart
    // ended it rather than the end of the search (the budget or the early
    // stop).
    unsigned moves = 0;
    unsigned rollouts = 0;
    bool restarted = false;
  };

  // The moves made and restarts begun when the search last rolled out a
  // plan (idleMovesReached). A restart whose plan was rolled out is counted
  // in `restarts`.
  struct LastRollout {
    unsigned moves = 0;
    unsigned restarts = 0;
  };

  // Where one of the early stop's rules first held, under EarlyStopMode::On
  // or Check: which rule (the stall's when both did), the effort then, the
  // number of entries `bests` held, the last of which was the best then, and
  // the search's last rollout then. Under On the search ended there; under
  // Check the entries after them are what the rest of the budget found.
  struct StopPoint {
    EarlyStopRule rule = EarlyStopRule::Stall;
    Effort effort;
    size_t bests = 0;
    LastRollout lastRollout;
  };

  // How the search's moves ended, and the effort then.
  struct End {
    SearchEnd reason = SearchEnd::Rollouts;
    Effort effort;
  };

  std::vector<BestChange> bests;
  std::vector<EpisodeBest> episodes;
  std::optional<StopPoint> stop;
  // The effort when the early stop's floor was released
  // (SearchCore::floorReleased); none under EarlyStopMode::Off or while it
  // holds.
  std::optional<Effort> floorRelease;
  // Set once the moves end.
  std::optional<End> end;
};

llvm::StringRef describeBestSource(ConvergenceTrace::Source source);

// Whether a new best `found`, made best by `source`, is significant to the
// early stop (ConvergenceTrace::BestChange::significant), against the last
// significant best in `trace`. A change of feasibility or overflow has no
// relative gain, so it counts, which keeps the search running longer.
bool isSignificantBest(const ConvergenceTrace &trace,
                       const ConvergenceTrace::Standing &found,
                       ConvergenceTrace::Source source, double epsilon);

// The early stop's rule: whether the search, having spent `rollouts`
// rollouts and begun `restarts` restarts, may stop. With t the rollouts spent
// when the trace's last significant best was found, it may once
// - the rollouts since, the stall, reach max(minStall, factor x t), and
// - at least `rule.restarts` restarts have begun since.
// Scaling the stall by t keeps a search that improves slowly running longer.
// Only significant bests reset the stall, so a run of tiny gains doesn't
// extend it, and late large gains in this search usually follow a restart
// into a new region, hence the restarts. `minStall` is the rule's resolved
// floor. The trace holds at least the start plan, which is significant.
bool earlyStopReached(const ConvergenceTrace &trace, unsigned rollouts,
                      unsigned restarts, const EarlyStop &rule,
                      uint64_t minStall);

// The early stop's backstop for an exhausted plan space: whether the search,
// having made `moves` moves and begun `restarts` restarts, may stop because
// it has rolled out no plan for long. It may once the moves since
// `lastRollout` reach `idleMoves` and at least `rule.restarts` restarts have
// begun since. A move whose child was met before, or was screened
// (MemoryScreen::Dominance), spends no rollout, so once the search has met
// every plan it reaches, earlyStopReached's stall stops growing and may never
// hold. The restarts give a restart plan the chance to lead to plans the
// moves didn't reach. `idleMoves` is the backstop's resolved threshold.
bool idleMovesReached(unsigned moves, unsigned restarts,
                      const ConvergenceTrace::LastRollout &lastRollout,
                      const EarlyStop &rule, uint64_t idleMoves);

// What the search found after the trace's stop point: the bests it found
// after it, the finishing entry left out, and the relative fall in time from
// the best at the stop to the last of them, when both are feasible with equal
// overflow (so 0 when none came after and the best at the stop is feasible).
struct FoundAfterStop {
  size_t bests = 0;
  std::optional<double> gain;
};
FoundAfterStop foundAfterStop(const ConvergenceTrace &trace);

llvm::StringRef describeEarlyStopMode(EarlyStopMode mode);

// Whether `a` is a better answer than `b`: a feasible plan beats an
// infeasible one, an infeasible one beats a screened stand-in, and anything
// beats nothing (a null `b`); otherwise `better` decides. Two infeasible plans
// tie, as do two stand-ins.
bool searchBetter(const Scored &a, const Scored *b);

// Where the search stands when a plan is evaluated, for its candidate log.
struct SearchProgress {
  std::chrono::steady_clock::time_point start;
  // The best plan before this evaluation; none for the first.
  const Scored *best = nullptr;
};

// The parts of a search that price units, which a forced pricing fault can be
// confined to.
enum class PricingPhase {
  // The start binding's assignment, at the median link.
  Start,
  // Every read through the main part cache: a candidate's parts at its start
  // binding and its walk's, the heuristics' and fix rankings' reads, and the
  // answer's parts.
  Candidate,
  // The gain estimates of the repairs and the opportunity destroy.
  Estimate,
};

// Debug only: a pricing check forced to disagree
// (PricingFaults::setForcedFault) throughout the search, or only while `phase`
// prices. A check confined to a phase reaches only the comparisons first made
// in it: a comparison that agreed in an earlier phase is memoized and not made
// again.
struct ForcedFault {
  PricingCheck check;
  std::optional<PricingPhase> phase;
};

// `force-pricing-fault` option values: a check, "atom-key" or
// "sparse-reprice", optionally followed by "@" and a phase, "start",
// "candidate" or "estimate". Returns nullopt for any other text.
std::optional<ForcedFault> parseForcedFault(llvm::StringRef text);

// How the search prices derivation units: under their fixed plans, or under
// UnitPlans::Sparse from archives of sparse plans within budgetDoublings
// (SparseUnitOptions). The defaults are untuned.
struct UnitPricing {
  UnitPlans plans = UnitPlans::Sparse;
  int budgetDoublings = 1;
  // Under UnitPlans::Sparse: whether each unit the search prices at the
  // mesh's own links is checked against its plan text priced afresh
  // (KernelCostQuery's checkUnitPrices), and the reductions of the derivers'
  // atom keys, whose Check mode compares every canonical-key price with the
  // positional one.
  bool checkUnitPrices = false;
  AtomKeyOptions atomKeys;
  // Debug only: a check forced to disagree, under UnitPlans::Sparse.
  std::optional<ForcedFault> forcedFault;
};

// Why `fault` can never fire in a search that prices units as `units` says,
// starts its plans' bindings as `start` says, and whose moves estimate gains
// when `movesEstimate` (an opportunity destroy, or a greedy or regret repair),
// as the end of a sentence about it; none when it can. Each reason is
// structural: the check is of other unit plans or not in its Check mode, its
// phase never prices units, or that phase's pricers never make its
// comparisons. A check confined to a phase that makes its comparisons can
// still go unmet when earlier phases made them all (ForcedFault).
std::optional<std::string> forcedFaultError(const ForcedFault &fault,
                                            const UnitPricing &units,
                                            StartBinding start,
                                            bool movesEstimate);

// The sparse deriver's work for one of the search's queries under
// UnitPlans::Sparse: its reads (KernelCostQuery::SparseStats), what its
// deriver did, and the keys its archive holds.
struct SparseQueryStats {
  KernelCostQuery::SparseStats reads;
  DeriverWork work;
  size_t archiveKeys = 0;
};

// check-parts in the search: how many plans have their parts compared with
// their IR (checkCandidateParts), and how their clones are bound and lowered.
struct PartsCheck {
  // The first plans evaluated with a feasible record are checked, at their
  // record binding.
  size_t plans = 0;
  PartsCheckOptions options;
};

// The device memory the search accounts for.
struct MemoryOptions {
  // Bytes one device holds, in place of the mesh's device_memory_capacity.
  std::optional<uint64_t> capacity;
  // memory-check: compare the account with every evaluated plan's parts at its
  // record binding (describeMemoryMismatch), failing the search on a
  // difference.
  bool check = false;
};

// What pricing a plan needs, built once per search, and the memo of the plans
// met so far.
class Evaluator {
public:
  // Builds the digit program, the factors bound plans are written with, the
  // prepared program and its cost query (units priced by `units`), the
  // device order, the machine (default MachineOptions), an empty part cache
  // in `partCacheMode`, and the same at the median link for the assignment.
  // Under UnitPlans::Sparse each query reads units from an archive of its own
  // (SparseArchive) over a deriver pricing through it (`units.atomKeys`), so
  // the main archive holds plans priced at the mesh's own links and the
  // median archive at the median link. Fails with the builders'
  // errors. Under the module's distributed.logging_root, every plan evaluated
  // for the first time is logged there, which needs the module's logical axes
  // to carry the distributed.logging_id the logical-axes log stamps.
  //
  // Under `partsCheck`, the first plans evaluated with a feasible record are
  // checked against their IR (checkPlanParts).
  //
  // The machine's capacity is `memory.capacity`, else the mesh's. Under a
  // capacity, memory-check or chunk estimates (below) the memory account is
  // built too, failing with its errors.
  //
  // `partKeyFault` is the part caches' debug-only key fault.
  //
  // Under chunks=search on a mesh whose overlap isn't none, each plan's
  // record binding is estimated with chunk runs once its walk ends
  // (SearchChunks), and the plan ranks by that estimate; under
  // chunk-refine=credited only those whose credited time would beat the best
  // estimated plan's are, and the others rank by their credited time
  // (CostRecord::rankTime). Under chunks other than off on such a mesh,
  // finalists can be judged (judgeFinalist).
  static FailureOr<std::unique_ptr<Evaluator>>
  build(ModuleOp module, llvm::StringRef dumpKernelModulesTo,
        PartCacheMode partCacheMode, const UnitPricing &units = {},
        const PartsCheck &partsCheck = {}, const MemoryOptions &memory = {},
        PartKeyFault partKeyFault = PartKeyFault::None,
        const ChunkSearchOptions &chunks = {},
        RolloutOrder rolloutOrder = RolloutOrder::Greedy);

  // The plan's record: from the memo if the plan was met before (by planId),
  // else bound by `bind` (the start binding), priced part by part and rolled
  // out, then, with `walk`, walked from there by mcpWalk, each step rating at
  // most `walkMoves` moves (0: all that pass). `plan` must be legal.
  //
  // A plan is infeasible only when one of its units or term kernels refuses
  // it:
  // - a term kernel whose base case doesn't admit its layout;
  // - under a fixed unit plan, a unit whose fixed plan refuses its contract;
  // - under UnitPlans::Sparse, a unit whose budget is below its tile, or whose
  //   contract segment plans can't express (getDerivationUnit, or a boundary
  //   no skeleton can cut).
  // Any other part that can't be priced, or a plan whose parts check-parts
  // finds different from its IR (checkPlanParts), is a bad candidate: it fails
  // the evaluation with an error naming the plan's uid. A binding the walk
  // rates is classified the same way.
  //
  // Under a capacity, every feasible record the plan's rollouts give, its
  // walk's included, has the account's overflow, which is the same at every
  // binding: `knownOverflow` when given (accountOverflow's, computed by the
  // caller), else computed here. A new plan takes the next uid (reserveUid),
  // or `reservedUid` when given. Under memory-check, the account and the
  // record binding's parts are compared; a difference fails the evaluation
  // with an error.
  //
  // A rollout whose simulation stops, a part-cache=check read whose cached
  // part differs from a fresh one, or a pricing fault (checkUnitPricing),
  // fails the evaluation with an error.
  //
  // Under a logging root, a plan evaluated for the first time gets
  // Candidates/<uid>/info.json and parts.json once, at its record binding, a
  // bad candidate included before it fails the evaluation; a met plan, and a
  // walk binding that fails the evaluation, get none. A write failure, or a
  // failing `bind` (its error already emitted), fails the evaluation.
  FailureOr<const Scored *>
  evaluate(const Plan &plan, std::optional<unsigned> parentUid,
           function_ref<FailureOr<Binding>(const Plan &)> bind, bool walk,
           unsigned walkMoves, Counters &counters,
           const SearchProgress &progress,
           std::optional<uint64_t> knownOverflow = std::nullopt,
           std::optional<unsigned> reservedUid = std::nullopt);
  // The next plan's uid, for a plan screened before it is evaluated.
  unsigned reserveUid() { return ++uids; }

  // Whether `plan` is in the memo, so that evaluate answers it from there.
  bool met(const Plan &plan) const;
  // The account's overflow of the legal `plan` under the capacity, its CPU in
  // `counters.cpu.memory`. Needs a capacity.
  uint64_t accountOverflow(const Plan &plan, Counters &counters);

  // The binding the legal `plan` starts from under `start`, counting what the
  // assignment did in `counters.assignment`. The assignment is skipped,
  // starting from first-fit, where the plan's links are alike; otherwise it
  // reads the plan's parts through the median part cache. A fallback also
  // starts from first-fit, and the bound pricing at the
  // mesh's own links then classifies the plan as it would any other. Fails,
  // with an error emitted, only on a part-cache=check difference in the
  // median cache or a pricing fault.
  FailureOr<Binding> startBinding(const Plan &plan, StartBinding start,
                                  Counters &counters);

  // The factors `scored` decides for each logical axis, to apply the winner.
  AxisDecisions decisions(const Scored &scored);

  // The parts of the answer `scored` at its record binding, read through the
  // main part cache. Fails, with an error emitted, only on a
  // part-cache=check difference or a pricing fault (checkUnitPricing).
  FailureOr<LeafParts> answerParts(const Scored &scored);
  // Under UnitPlans::Sparse: keeps each unit entry of `parts`, the answer
  // `scored`'s parts as answerParts read them, in the cost cache under the
  // unit's solve-mode key (KernelCostQuery::keepSparseAnswer), so that
  // distributed-manifest-units in the same context lowers the plans the
  // search priced.
  void keepSparseAnswers(const Scored &scored, const LeafParts &parts);
  // The events of the legal `plan` at `binding`, read as evaluate reads them
  // (infeasible for a refused unit or a bad part). Fails, with an error
  // emitted, only on a part-cache=check difference.
  FailureOr<EventList> events(const Plan &plan,
                              llvm::ArrayRef<unsigned> binding);
  // `events` in the rollout order, the order a record at `binding` indexes.
  FailureOr<EventList> recordEvents(const Plan &plan,
                                    llvm::ArrayRef<unsigned> binding);
  // The feasible `scored`'s schedule, whatever the rollout order: the
  // list-order events at its record binding, scheduled, or the schedule its
  // rollouts kept. With `measure`, also rolls the scheduled list out, its
  // simulation timed in `simulationCpu`. Fails where reading the events or
  // the rollout does.
  FailureOr<WinnerSchedule> winnerSchedule(const Scored &scored, bool measure,
                                           double &simulationCpu);

  const DigitProgram &getProgram() const { return program; }
  const ProgramOrder &getOrder() const { return order; }
  // stepAxes(order, program).
  llvm::ArrayRef<StepAxes> getStepAxes() const { return axesOfSteps; }
  const Machine &getMachine() const { return machine; }
  // Built under a capacity or memory-check; none otherwise.
  const std::optional<MemoryAccount> &getMemoryAccount() const {
    return memoryAccount;
  }
  // CPU seconds spent building the memory account.
  double getMemoryBuildSeconds() const { return memoryBuildSeconds; }
  // Whether the search accounts for memory: under a capacity or memory-check.
  // The account may also be built for chunk runs alone.
  bool accountsMemory() const { return machine.capacity || memoryCheck; }
  // What estimating plans with chunk runs cost; none unless they are.
  const ChunkCounters *getChunkCounters() const {
    return chunks ? &chunks->getCounters() : nullptr;
  }
  // The chunk-price study, kept only under a logging root; none otherwise.
  const ChunkStudy *getChunkStudy() const {
    return chunks ? chunks->getStudy() : nullptr;
  }
  // The stalls served in the search's estimates, kept only under a logging
  // root; none otherwise.
  const ServedStalls *getServedStalls() const {
    return chunks && chunks->getServedStalls() ? &*chunks->getServedStalls()
                                               : nullptr;
  }
  // What the greedy rollout order did; none under the list order.
  const ScheduleCounts *getScheduleCounts() const {
    return rolloutOrder == RolloutOrder::List ? nullptr : &scheduleCounts;
  }
  const std::optional<std::string> &getLoggingRoot() const {
    return loggingRoot;
  }
  // The search's chunk options.
  const ChunkSearchOptions &getChunkOptions() const { return chunkOptions; }
  // Whether the search's best plans are judged with chunk runs at its end:
  // under chunks other than off, on a mesh whose overlap isn't none.
  bool judgesFinalists() const { return chunks != nullptr; }
  // The plans judged at the end of the search: the best `count` feasible
  // plans by record (CostRecord::rankTime), then the best refined plan and
  // the best by simulated time (CostRecord::plainTime) when they aren't among
  // them, each ordering less overflow first and ties broken by uid.
  // `plainBest` is that best by simulated time; null when no plan is
  // feasible.
  struct Finalists {
    std::vector<const Scored *> plans;
    const Scored *plainBest = nullptr;
  };
  Finalists finalists(unsigned count) const;
  // Under chunk-refine other than always, the best feasible plan by each
  // ranking, as `{uid, time}` keyed `credited` (by its credited time alone),
  // `mixed` (by rankTime, the search's) and, under check, `estimated` (by
  // its estimate, kept aside or refined); none when no plan is feasible.
  std::optional<llvm::json::Object> creditRankings() const;
  // A finalist judged with chunk runs (SearchChunks::judgeFinalist), on its
  // events re-read at its record binding, which keep their carries, and the
  // stalls of its plain rollout (findStalls).
  struct JudgedFinalist {
    EventList events;
    JudgedRuns judged;
    llvm::SmallVector<Stall> stalls;
  };
  // Judges the feasible `scored`; judgesFinalists must hold. Re-reading its
  // events charges `counters`' parts and events. Fails, with an error
  // emitted, where SearchChunks::judgeFinalist does or the parts can't be
  // read.
  FailureOr<JudgedFinalist> judgeFinalist(const Scored &scored,
                                          Counters &counters);
  // The factors the decisions read, which must outlive them.
  std::shared_ptr<LeafFactors> getFactors() const { return factors; }
  // The infeasibility of the first infeasible plan rolled out, if any.
  const std::optional<std::string> &getFirstInfeasible() const {
    return firstInfeasible;
  }
  const PartCache &getPartCache() const { return partCache; }
  // What a gain estimate reads: the median part cache and its program, so
  // that a plan the estimate read has its median parts read for its
  // assignment.
  EstimateSources estimateSources() {
    return EstimateSources{program,        order,           machine, opAxes,
                           medianPrepared, medianPartCache, *factors};
  }
  const PartCache &getMedianPartCache() const { return medianPartCache; }
  // Emits the check difference an estimate or an assignment failed on: a
  // pricing fault (checkUnitPricing), else the median part cache's.
  LogicalResult emitEstimateCheckFailure();

  // Fails, with an error naming the first fault and `noticedAfter`, the step
  // the search had just taken, once the search's pricing has met a fault:
  // - a fault of the setup's pricing (PricingFaults::pricingFaults) found since
  //   the evaluator was built, by either query;
  // - else, under UnitPlans::Sparse with checkUnitPrices, a failed check of a
  //   unit the main query priced (KernelCostQuery::checkFailure); the median
  //   query doesn't check its units.
  // A fault says the pricing is wrong, so it fails the search outright,
  // wherever it was found: the pricers that meet one may swallow its failure
  // as a rejection or an absent estimate.
  LogicalResult checkUnitPricing(llvm::StringRef noticedAfter);

  // While alive, the search prices in `phase`, which a forced fault confined
  // to it waits for (UnitPricing::forcedFault); the enclosing phase is
  // restored on destruction.
  class PhaseScope {
  public:
    PhaseScope(Evaluator &evaluator, PricingPhase phase);
    ~PhaseScope();
    PhaseScope(const PhaseScope &) = delete;
    PhaseScope &operator=(const PhaseScope &) = delete;

  private:
    Evaluator &evaluator;
    std::optional<PricingPhase> enclosing;
  };

  ~Evaluator();
  // Under UnitPlans::Sparse, the work of the main query's archive and of the
  // median query's; none otherwise.
  std::optional<std::pair<SparseQueryStats, SparseQueryStats>>
  getSparseStats() const;
  // Under UnitPlans::Sparse, the keys the main and median archives hold,
  // answers and refusals alike; none otherwise.
  std::optional<size_t> sparseAnswers() const;

private:
  // Sets the phase the search prices in, and with it whether the forced fault
  // applies.
  void setPhase(std::optional<PricingPhase> phase);

  // A binding priced part by part.
  struct Priced {
    AxisDecisions decisions;
    // None when the parts can't be read; `readError` then says why. Borrows
    // the read cache's entries, except in off mode (PartCache::read).
    std::optional<LeafPartsView> parts;
    std::string readError;
    // A part that can't be priced for a reason other than a refusal.
    std::optional<std::string> badReason;
    // The bound events; infeasible when the plan is refused or bad.
    EventList events;
  };

  // Reads `plan`'s parts at `binding` through `cache` and binds their events,
  // charging the read to `partsCpu` and the events to `eventsCpu`. A bad reason
  // takes precedence over a refusal in `events.infeasible`. Fails, with an
  // error emitted, only on:
  // - a part-cache=check difference;
  // - a pricing fault (checkUnitPricing).
  FailureOr<Priced> price(PartCache &cache, const Plan &plan,
                          llvm::ArrayRef<unsigned> binding, double &partsCpu,
                          double &eventsCpu);
  // The full parts of `priced`, read through `cache` at `binding`
  // (PartCache::detail). Fails, with an error emitted, when a part differs
  // from its core.
  FailureOr<LeafParts> detail(PartCache &cache, const Plan &plan,
                              llvm::ArrayRef<unsigned> binding,
                              const Priced &priced);
  // The bound `events` of `plan` in the rollout order: as listed, or in
  // their greedy schedule's order (`scheduled`).
  EventList inRolloutOrder(const Plan &plan, llvm::ArrayRef<unsigned> binding,
                           EventList events);
  // The feasible bound `events` of `plan` in their greedy schedule's order,
  // counted in scheduleCounts. Under a capacity, the moves keep within the
  // memory account's tiles. `binding` keys the schedule: one kept is reused,
  // and with `keep` a new one is kept, as for every binding rolled out.
  EventList scheduled(const Plan &plan, llvm::ArrayRef<unsigned> binding,
                      EventList events, bool keep = true);
  // The greedy schedule of `plan`'s list-order `events`, read at a capacity
  // as `scheduled` reads it.
  Schedule scheduleOf(const Plan &plan, const EventList &events);

  Evaluator(ModuleOp module, DigitProgram program,
            std::shared_ptr<LeafFactors> factors, PreparedProgram prepared,
            ProgramOrder order, Machine machine,
            llvm::StringRef dumpKernelModulesTo, PartCacheMode partCacheMode,
            const UnitPricing &units, const PartsCheck &partsCheck,
            PartKeyFault partKeyFault);

  // What differs between `parts`, the feasible `scored`'s parts as read at its
  // record binding under `decisions`, and its IR (checkCandidateParts), empty
  // when nothing does. A plan whose units the
  // manifest doesn't lower yet is warned about and counts as agreeing.
  //
  // Under UnitPlans::Sparse the parts' unit plans are first kept for
  // distributed-manifest-units (keepSparseAnswers), so that the clone's units
  // become the plans the search priced. The answer's plans are kept after the
  // search and replace any under the same keys, so the winner's lowering
  // reads the answer's.
  std::string checkPlanParts(const Scored &scored, const LeafParts &parts,
                             const AxisDecisions &decisions);

  ModuleOp module;
  std::optional<std::string> loggingRoot;
  DigitProgram program;
  std::shared_ptr<LeafFactors> factors;
  // `query` is built from `prepared`'s setup, so it is declared after it.
  PreparedProgram prepared;
  KernelCostQuery query;
  // The assignment's program and query, at the median link. The median cache
  // needs a program of its own because PartCache hands its program to
  // readEdgePart, which prices edges at that program's mesh parameters.
  PreparedProgram medianPrepared;
  KernelCostQuery medianQuery;
  ProgramOrder order;
  std::vector<StepAxes> axesOfSteps;
  Machine machine;
  // These hold references to the members above, so they are declared after
  // them. The two caches share `opAxes`, as both programs list the same ops,
  // and their link-free parts (PartCache::shareLinkFreeParts).
  OpAxes opAxes;
  PartCache partCache;
  PartCache medianPartCache;
  // Under UnitPlans::Sparse, the derivers and archives the main and median
  // queries read units from; null otherwise. Each archive refers to its
  // deriver, so it is declared after it and destroyed first.
  std::unique_ptr<SparseDeriver> deriver, medianDeriver;
  std::unique_ptr<SparseArchive> archive, medianArchive;
  UnitPlans unitPlans;
  // `plans` counts the plans still to check.
  PartsCheck partsCheck;
  // A std::map, so that nothing reads the memo in pointer order.
  std::map<PlanId, Scored> memo;
  // The uids given out so far.
  unsigned uids = 0;
  std::optional<std::string> firstInfeasible;
  std::optional<MemoryAccount> memoryAccount;
  double memoryBuildSeconds = 0;
  bool memoryCheck = false;
  // The setup's pricing-fault record, and how many faults it kept before
  // this search; null unless units are priced under UnitPlans::Sparse.
  std::shared_ptr<PricingFaults> faultSource;
  size_t faultsBefore = 0;
  std::optional<ForcedFault> forcedFault;
  std::optional<PricingPhase> phase;
  ChunkSearchOptions chunkOptions;
  // The least overflow and refined time among the feasible plans refined so
  // far, which under chunk-refine=credited or check a plan's credited time
  // must beat for it to be refined; kept only in those modes.
  std::optional<std::pair<uint64_t, double>> bestRefined;
  RolloutOrder rolloutOrder = RolloutOrder::Greedy;
  ScheduleCounts scheduleCounts;
  // The tile of each step and the bytes the device has for tiles, under the
  // plan last scheduled.
  struct PlanTiles {
    PlanId plan;
    llvm::DenseMap<unsigned, double> byStep;
    double capacity;
  };
  std::optional<PlanTiles> planTiles;
  // The decisions of each binding scheduled and kept, by plan and binding,
  // with the length of the list they were made for, checked on reuse.
  struct KeptSchedule {
    size_t events;
    Schedule schedule;
  };
  std::map<std::pair<PlanId, Binding>, KeptSchedule> schedules;
  // Reads the members above, so it is declared last and destroyed first.
  std::unique_ptr<SearchChunks> chunks;
};

// The credit and blame of evaluated plans, read once per plan: a plan's
// Scored, and so its record binding, is fixed once evaluated.
class HeuristicsMemo {
public:
  explicit HeuristicsMemo(Evaluator &evaluator) : evaluator(evaluator) {}

  // The credit and blame of the feasible `scored` (lns::heuristics). The
  // nothing-sharded plan's events are read on first use. The CPU goes to
  // `counters.cpu.heuristics`. Fails, with an error emitted, only on a
  // part-cache=check difference.
  FailureOr<const Heuristics *> of(const Scored &scored, Counters &counters);
  // The steps a gain estimate counts kernel savings on: `scored`'s critical
  // steps, or none, meaning every step, for an infeasible `scored`. Fails as
  // `of` does.
  FailureOr<llvm::ArrayRef<bool>> criticalSteps(const Scored &scored,
                                                Counters &counters);

private:
  Evaluator &evaluator;
  // kernelSecondsByStep of the nothing-sharded plan, read by the first `of`;
  // empty when that plan is infeasible.
  std::optional<std::vector<double>> unshardedSeconds;
  std::map<PlanId, Heuristics> memo;
};

// The answer of a search whose finalists were judged with chunk runs, with
// the events its runs are on, and the finalist best by simulated time.
struct JudgedAnswer {
  // A copy of the answer's Scored whose record holds the judged time and
  // runs.
  Scored scored;
  Evaluator::JudgedFinalist finalist;
  const Scored *plainBest = nullptr;
};

// Judges the evaluator's finalists (Evaluator::finalists) with chunk runs,
// charging the re-read events to `counters`. The answer is the finalist of
// least overflow, then least judged time, ties broken by uid. The plan best
// by simulated time is a finalist, so the answer's judged time is never above
// that plan's simulated time. The evaluator must judge finalists and hold a
// feasible plan. Fails, with an error emitted, where judgeFinalist does.
FailureOr<JudgedAnswer> judgeFinalists(Evaluator &evaluator,
                                       Counters &counters);

// The standing of `scored` in the convergence trace.
ConvergenceTrace::Standing standingOf(const Scored &scored);
// The effort a search that began at `start`, with the process at `startCpu`
// CPU seconds, has spent by `counters` (ConvergenceTrace::Effort).
ConvergenceTrace::Effort
effortSince(std::chrono::steady_clock::time_point start, double startCpu,
            const Counters &counters, const Evaluator &evaluator);
// Appends `found`, the new best, to `trace` with the effort spent so far.
// `previous` is the best it replaced: none for the start plan and the judged
// answer. `epsilon` is EarlyStop::epsilon, which decides whether the best is
// significant.
void appendBest(ConvergenceTrace &trace, const Scored &found,
                ConvergenceTrace::Source source, const Scored *previous,
                double epsilon, const ConvergenceTrace::Effort &effort);

// One search run: a single current plan, and moves drawn uniformly among the
// enabled destroys and repairs (LnsMoves.h).
//
// The hooks are the points where search components can be swapped; each has
// a contract that any replacement must keep.
class SearchCore {
public:
  SearchCore(const Settings &settings, Evaluator &evaluator);

  // The best plan met, infeasible if every plan was. Fails on an engine fault
  // or a bad candidate, with the error emitted.
  //
  // When the evaluator judges finalists and a plan is feasible, the
  // finalists are then judged with chunk runs, and the answer is the one of
  // least overflow, then least judged time, ties broken by uid: a copy of its
  // Scored whose record holds the judged time and runs (getJudged). The plan
  // best by simulated time is a finalist, so the answer's judged time is
  // never above that plan's simulated time.
  FailureOr<const Scored *> run();

  const Counters &getCounters() const { return counters; }

  // The answer as judged; none when no finalists were judged.
  const std::optional<JudgedAnswer> &getJudged() const { return judged; }

  const ConvergenceTrace &getTrace() const { return trace; }

private:
  // Hooks.
  // Chooses the start binding a new plan is rolled out under and its binding
  // walk starts from. Must be a function of the plan's PlanId, independent of
  // its group order, since the memo is keyed by PlanId. Currently
  // Evaluator::startBinding under settings.start; the assignment keeps the
  // contract by solving its rows in planId order. A failure, its error
  // emitted, fails the search.
  FailureOr<Binding> bind(const Plan &plan);
  // Decides whether a move's child gets evaluated, returning its record.
  // Must return a record for every child, since acceptance reads it, and must
  // not change which moves the search makes. Evaluates every child, except
  // under a capacity with MemoryScreen::Dominance, where the bar is the
  // record overflow of `parent` (the current plan) when it is feasible:
  //  - a child in the memo is answered from it;
  //  - a new child whose account overflows more than the bar gets a stand-in
  //    (Scored::screened), kept with the child as first met;
  //  - a screened child met again is checked against the bar of that moment,
  //    and if it passes is evaluated in the group order it was first met in,
  //    since the order indexes its binding and breaks its assignment's ties.
  //    A restart to a screened plan is evaluated the same way.
  // A screened child met when there is no bar is evaluated the same way.
  //
  // Why screening is exact:
  //  - a record's overflow is its account's, so a screened child's record would
  //    overflow more than `parent`'s, and through it more than the best's, and
  //    lose to both;
  //  - the moves are therefore those of a search that screens nothing, for as
  //    long as both run, and a screened plan keeps the uid it would have had;
  //  - the answer is the best plan, and a screened child's record would lose
  //    to it, so the answer is the same too.
  FailureOr<const Scored *> screen(const Plan &child, const Scored &parent);
  // The legal plan the search starts from: nothing sharded, unless under a
  // capacity with MemoryEntry::Fit that overflows, and then an entry plan.
  // Fails, with an error emitted, where entryPlan does.
  FailureOr<Plan> startPlan();
  // The legal plan a restart moves to: a random plan (randomPlan), or under a
  // capacity with MemoryEntry::Fit an entry plan. Fails, with an error
  // emitted, where entryPlan does.
  FailureOr<Plan> restartPlan();
  // Destroys part of `current`; the result must be legal. Fails, with an
  // error emitted, only on a part-cache=check difference. Currently:
  //  - draws a kind uniformly among the enabled destroys; one not available
  //    for `current` is counted, set aside and another drawn, spending nothing;
  //  - draws a size of 1 to destroyFraction of the sharded digits, which the
  //    colour-group and neighbourhood destroys ignore;
  //  - runs the destroy.
  FailureOr<Draft> drawDestroy(const Scored &current);
  // Completes a destroyed plan of `parent` into a legal plan. Fails, with an
  // error emitted, only on a part-cache=check difference. Places the
  // draft's wanted digits (placeWanted), then runs a uniformly drawn
  // enabled repair. The greedy and regret repairs estimate gains on the
  // parent's critical steps (every step for an infeasible parent); the random
  // repair ignores the parent.
  FailureOr<Plan> repair(const Draft &draft, const Scored &parent);
  // The greedy or regret repair of the placed `draft`, on `parent`'s critical
  // steps. Fails as repair does.
  FailureOr<Plan> estimatedRepair(RepairKind kind, const Draft &placed,
                                  const Scored &parent);
  // What the pressure repair aims at on a move from `current`, or none when
  // the move draws among Settings::repairs as without a capacity:
  //  - over the capacity, the target, with chance `pressureShare`: the
  //    back-off. The share starts at 1 and halves, down to pressureFloor,
  //    after each pressure child that overflows no less than its parent. It
  //    returns to 1 once the current plan overflows less than it did at the
  //    last halving, or the search restarts. A barred repair's children
  //    differ from one move to the next, so a miss only lowers the chance.
  //    At a capacity nothing fits, the repair runs on a falling share of
  //    moves;
  //  - in the band, the capacity, with chance pressureBandShare;
  //  - below the band, from an infeasible plan, or under MemoryRepair::Off,
  //    none.
  // It draws a random number only over the capacity with a share below 1, or
  // in the band with a positive share, so a search whose plans never exceed
  // the target makes the same random draws as without a capacity.
  std::optional<uint64_t> pressureAim(const Scored &current);
  // lns::pressureRepair of `draft`, a destroyed plan of `parent`, its wanted
  // digits placed, toward `aim`, filled by the greedy repair on `parent`'s
  // critical steps. Fails as repair does.
  FailureOr<Plan> pressureRepair(const Draft &draft, const Scored &parent,
                                 uint64_t aim);
  // Whether `kind` can destroy part of `current`. The fix destroy can when
  // some exchange of `current` scores (fixesOf), which is ranked only once fix
  // is drawn, and never for an infeasible `current`. The opportunity destroy
  // can when some digit is blocked with a group that could be cleared for it
  // (opportunityDigits), which reads the plan alone, so it can for an
  // infeasible `current` too. Every other destroy always can.
  FailureOr<bool> available(DestroyKind kind, const Scored &current);
  // Runs destroy `kind` on `current`, which `available` allows:
  //  - blamed ranks by current's net scores. An infeasible `current` (a
  //    restart can move to one) has none, so it takes the random destroy's
  //    sample;
  //  - opportunity ranks the blocked digits by opportunityCost's value
  //    falling (ties: axis, prime rising), takes one by biasedPick, and
  //    returns its cleared draft with the digit wanted in the cleared group,
  //    ignoring `size`. An infeasible `current` takes the random destroy's
  //    sample, as for blamed;
  //  - fix takes apart a biasedPick of current's ranked exchanges
  //    (fixDestroy), removing up to `size` less its chain more digits of its
  //    two groups, lowest net score first.
  FailureOr<Draft> destroy(DestroyKind kind, const Scored &current,
                           unsigned size);
  // The ranked exchanges of the feasible `scored` at its record binding,
  // cached per plan id: a plan's Scored, and so its group order and record
  // binding, is fixed once evaluated. Their CPU goes to cpu.fix. Fails, with an
  // error emitted, only on a part-cache=check difference.
  FailureOr<const FixRanking *> fixesOf(const Scored &scored);
  // The opportunity destroy of the feasible `current` (see `destroy`); its
  // opportunity costs' CPU goes to cpu.estimates.
  FailureOr<Draft> opportunityDestroy(const Scored &current);
  // The evaluator's estimate sources, counting gains in `counters.estimates`.
  EstimateSources estimateSources();
  // A random repair from nothing sharded that may add every digit.
  Plan randomPlan();
  // Whether start and restart plans are entry plans.
  bool entersByFit() const;
  // Random plans, each relieved toward the target (relieveDraft): the first
  // that fits the capacity, whether or not it reaches the target. Otherwise,
  // with entryKicks at 0, the draw of least violation against the capacity
  // (the first of equals); else the draw of least overflow, then violation,
  // walked down by walkEntry. It draws up to settings.entryDraws plans, but
  // only one once an earlier entry plan has missed the capacity, until one
  // fits again; while they miss, each walk takes half the kicks of the last,
  // down to one. Its CPU goes to cpu.memory. Fails, with an error emitted,
  // where relieveDraft does.
  FailureOr<Plan> entryPlan();
  // Up to `kicks` barred repairs of `plan` on the memory account alone, until
  // it fits. Each destroys part of the plan (walkDestroy), repairs it by
  // lns::pressureRepair toward the target with no fill, and replaces the plan
  // with the result when it overflows no more. Accepting equal overflow, as the
  // search does for a child that is not worse, lets the walk cross plateaus.
  // No plan is rolled out and no time is estimated beyond relief's tie-breaks,
  // since while plans overflow the search ranks them by overflow alone. Fails
  // where relief does.
  FailureOr<Plan> walkEntry(Plan plan, unsigned kicks);
  // A walk's destroy of `plan` at `binding` (empty for a plan never bound):
  // with chance entryGroupShare one whole group, else a random sample of 1 to
  // destroyFraction of its sharded digits. Emptying a group and barring its
  // axes makes relief fill that mesh digit from other axes, an exchange of
  // several digits at once. Sets `kind`, when given, to the destroy drawn.
  Draft walkDestroy(const Plan &plan, llvm::ArrayRef<unsigned> binding,
                    DestroyKind *kind = nullptr);
  // The gains that break relief's ties (TiedGains): placementGains of each
  // tied placement. Fails, with an error emitted, where a tie's estimate meets
  // a check difference or a pricing fault.
  FailureOr<llvm::SmallVector<double>>
  tiedGains(const Draft &draft, llvm::ArrayRef<MemoryPlacement> tied);
  // lns::relieve of `draft` toward `target`, ties by placementGains, counting
  // its steps and evictions in `counts`. Fails, with an error emitted, only
  // where a tie's estimate meets a check difference or a pricing fault.
  FailureOr<Relief> relieveDraft(Draft draft, uint64_t target,
                                 Counters::ReliefCounts &counts);
  // The aim relief takes under the capacity: (1 - memoryMargin) of it.
  uint64_t reliefTarget() const;

  FailureOr<const Scored *>
  evaluate(const Plan &plan, std::optional<unsigned> parentUid,
           std::optional<uint64_t> knownOverflow = std::nullopt,
           std::optional<unsigned> reservedUid = std::nullopt);
  // The most overflow a child of `parent` may have in its account and still be
  // rolled out; none when every child is (screen).
  std::optional<uint64_t> overflowBar(const Scored &parent) const;
  // Evaluates the screened plan `found` in the group order it was first met
  // in, under the parent it was first met from, as a search that screens
  // nothing would have, and drops its stand-in.
  FailureOr<const Scored *>
  evaluateScreened(std::map<PlanId, Scored>::iterator found);
  // Evaluates a start or restart plan, which enters whatever its overflow. One
  // screened before is evaluateScreened's.
  FailureOr<const Scored *> evaluateEntry(const Plan &plan);
  // A uniform draw in [low, high].
  unsigned uniform(unsigned low, unsigned high);
  // The effort spent so far, for the trace.
  ConvergenceTrace::Effort effortSoFar() const;
  // Appends `found`, the new best, to the trace (appendBest).
  void traceBest(const Scored &found, ConvergenceTrace::Source source,
                 const Scored *previous);
  // Ends the episode whose best is `episodeBest`.
  void endEpisode(bool restarted);
  // Under a capacity, after a move or restart, records whether the current
  // plan's account overflow fell below the episode's least so far
  // (episodeLeastOverflow) and returns true if so. Only feasible plans count.
  // A restart begins a new episode, so its plan, if feasible, sets the least.
  //
  // The search ranks plans by overflow first, so a fall is progress even when
  // it beats no earlier episode's best:
  // - under patienceOnOverflow it restarts the patience count;
  // - under EarlyStop::overflowHold it holds off the early stop for the next
  //   `patience` moves.
  bool noteEpisodeOverflow(bool restarted);
  // Under EarlyStopMode::On or Check, evaluates the early stop's rules and,
  // the first time either holds, records the stop point in the trace. True
  // when the search ends there, under On. The stall holds only once
  // floorReleased has; idle moves, the backstop for an exhausted plan space,
  // aren't held by the floor.
  bool stopsEarly();
  // Whether the early stop's floor (EarlyStop::minSeconds or minRollouts) has
  // been released, recording the effort in the trace the first time.
  //
  // A floor in CPU seconds makes the stop depend on the machine, the build
  // and its load. Its clock is read only at the first loop head of each
  // rollout count, so it is released at the first loop head with some rollout
  // count R, which is where a floor of R rollouts is released too: a run
  // replays exactly under minRollouts = R.
  bool floorReleased();

  Settings settings;
  Evaluator &evaluator;
  std::mt19937 rng;
  // GainLinks::Random's draws, apart from `rng` so that they don't shift the
  // search's other draws.
  std::mt19937 linkDraws;
  // kernelNeighborhoods of the evaluator's order.
  std::vector<llvm::SmallVector<unsigned>> neighborhoods;
  HeuristicsMemo heuristicsMemo;
  std::map<PlanId, FixRanking> fixMemo;
  // The stand-ins of the screened plans not rolled out since; a std::map, so
  // that a stand-in returned by screen stays where it is.
  std::map<PlanId, Scored> screenedPlans;
  // Whether the last entry plan missed the capacity, and how often the walk's
  // kicks have been halved since an entry plan last fit.
  bool entryMissed = false;
  unsigned kickHalvings = 0;
  // Under a capacity, the least account overflow of the feasible plans the
  // episode under way has made current (none before the first), and the move
  // at which it last fell (none before the first fall).
  std::optional<uint64_t> episodeLeastOverflow;
  std::optional<unsigned> overflowFellAt;
  // The back-off (pressureAim): the chance a move over the capacity draws
  // the pressure repair, and while it is below 1, the account overflow of the
  // current plan at its last halving.
  double pressureShare = 1;
  std::optional<uint64_t> backedOffAt;
  // When run() began, for the candidate logs' scored_at_ms and the trace, and
  // the process CPU seconds then.
  std::chrono::steady_clock::time_point startTime;
  double startCpu = 0;
  Counters counters;
  const Scored *current = nullptr;
  const Scored *best = nullptr;
  // The best plan of the episode under way, and the moves made when it was
  // found.
  const Scored *episodeBest = nullptr;
  unsigned episodeBestMoves = 0;
  ConvergenceTrace trace;
  // The start plan is the first rollout, before any move or restart.
  ConvergenceTrace::LastRollout lastRollout;
  // The rollout count at which floorReleased last read its clock.
  std::optional<unsigned> floorAskedAt;
  std::optional<JudgedAnswer> judged;
};

// The winner of a search, ready for createApplyDecisionsInPlacePass.
struct LnsWinner {
  AxisDecisions decisions;
  // Owns the detached factors `decisions` read.
  std::shared_ptr<const void> keepAlive;
  Counters counters;
  ConvergenceTrace trace;
  // The winning plan as evaluated: its uid names its candidate log. Judged
  // with chunk runs, its record holds the judged time and runs.
  Scored scored;
  // The machine's memory capacity, if any.
  std::optional<uint64_t> capacity;
  // The winner's chunk run items, for createApplyDecisionsInPlacePass, and
  // the most chunks any may take. Empty unless the mesh's backend overlaps
  // the chunks the program emits.
  std::vector<ChunkWrite> chunkWrites;
  unsigned maxChunks = 0;
  // The winner's schedule as each function body's order (bodyOrders), to
  // write with applyBodyOrder; empty without scheduleWinner, or when chunk
  // runs planned on list order are written.
  std::vector<BodyOrder> order;
};

struct LnsOptions {
  Settings settings;
  std::string dumpKernelModulesTo;
  PartCacheMode partCache = PartCacheMode::On;
  PartKeyFault partKeyFault = PartKeyFault::None;
  UnitPricing units;
  PartsCheck partsCheck;
  MemoryOptions memory;
  ChunkSearchOptions chunks;
  RolloutOrder rolloutOrder = RolloutOrder::Greedy;
  // Whether the answer's IR takes its schedule's order, whatever the rollout
  // order.
  bool scheduleWinner = true;
};

// Evaluator::build with `options`' pricing, parts check, memory and chunk
// options.
FailureOr<std::unique_ptr<Evaluator>> buildEvaluator(ModuleOp module,
                                                     const LnsOptions &options);

// The steps every search strategy takes once its search has ended with
// `answer`:
// - reads the answer's parts, where its sparse units are kept or its chunk
//   runs written;
// - schedules it, under schedule-winner;
// - under a logging root, writes Main/info.json (runLnsStrategy lists its
//   fields);
// - returns the winner.
// `answer` is a plan of `evaluator`'s memo or, when finalists were judged,
// `judged->scored`. `counters` and `trace` are the search's, and `cpuStart`
// and `wallStart` mark when the strategy began, the evaluator's build
// included. Fails, with an error emitted, on a pricing fault, where the
// answer's parts, schedule or log can't be read or written, or when the
// answer is infeasible, which means every plan the search met was.
FailureOr<LnsWinner>
finishSearch(ModuleOp module, const LnsOptions &options, Evaluator &evaluator,
             const Scored &answer, Counters counters,
             const ConvergenceTrace &trace, const JudgedAnswer *judged,
             double cpuStart, std::chrono::steady_clock::time_point wallStart);

// Searches `module`'s plans and returns the best one's decisions. Fails, with
// an error emitted, where Evaluator::build or SearchCore::run do, or when
// every plan the search met was infeasible.
//
// Under the module's distributed.logging_root, writes Main/info.json once the
// search ends, also when every plan was infeasible:
// - the run's identity and counts: `num_logical_axes`, `input_module_name`,
//   `commit_or_version`, `best_candidate_uid`, `num_candidates_scored` (plans
//   evaluated for the first time);
// - an `lns` object of the counters, the budget, CPU seconds per component
//   and for the whole search, the whole search's wall-clock seconds, and:
//   - how the search's moves ended (`end`: its `reason`, describeSearchEnd,
//     and the effort then);
//   - the part caches' operator lookups (`part_cache` and
//     `median_part_cache`: `hits` and `misses`; `part_cache.hits` includes
//     the heuristics' re-reads of record bindings and of the nothing-sharded
//     plan, and `median_part_cache` the gain estimates' reads);
//   - what the start bindings' assignments did (`assignment`: `solved`,
//     `skipped`, `fallbacks` and `moved`);
//   - the uses of every built destroy and repair kind, enabled or not
//     (`destroys`: `used` and `unavailable`; `repairs`: `used`);
//   - the gains estimated (`estimates`: `gains` and `unpriceable`).
//
// Under chunks other than off on a mesh whose overlap isn't none, `lns` adds
// `chunks`: the chunk price queries run (`queries`), the answers read from
// their cache (`cache_hits`), the units laid out again for them
// (`unit_layouts`), the stalls found insignificant
// (`insignificant_stalls`) and the runs finalists' judging left out because
// they can't be written (`unwritable_runs`); under chunk-estimate=check, the
// estimates' gaps to the first round's simulated time and to the judged time
// (`check`: `first_round` and `judged`, each (T_est - T) / T); with the
// chunk-price study under `prices`: the distinct (kernel, chunk digit) pairs
// queried (`pairs`), the pairs by legal chunk counts (`legal_counts`), the
// queries whose module the cost cache held (`cached_modules`), each priced
// chord's width (`widths`) and the negative ones
// (`negative_widths`), the carries refused at the largest count
// (`refused_at_count`) and the estimates by memory passes (`memory_passes`);
// and
// `cpu_seconds.chunks`, chunking's CPU in disjoint parts (`carries`,
// `stalls`, `choice`, `queries`, `model`, `judge`, `credit`) and their
// `total`. Under chunk-refine other than always, `lns.chunks.refine` gives
// the `mode`, the plans credited (`plans`), those estimated (`triggered`) and
// the rest (`skipped`). Under chunk-refine=check, `cpu_seconds.chunks.check`
// is the CPU of the estimates credited mode would skip, outside the total.
// Under chunk-refine=credited or check, `lns.chunks.credit` gives:
// - `gap`: (T_opt - T_est) / T_est over the plans estimated, as `plans`,
//   `median`, `p95` and `max`, and `estimate_below_credited`, how many had
//   T_est below T_opt; `gap_capped` and `gap_uncapped` split it by whether
//   the reader cap took part of a credit, plans with no credit among the
//   uncapped; `memory_gap` is the gap of T_opt with each credit scaled by
//   1 - rho, over the plans with a credit;
// - `rho` (memoryRho) and `memory_rho`, the memory passes' threshold, with
//   `memory_bound` whether rho reaches it;
// - `lead_loss`: the credit the leads didn't save, in two parts:
//   - `held`: the `chains` whose reader started less than their credit
//     before the chain's end, held by the kernel before it, another input
//     or M_0's timing, and the credit not saved (`seconds`);
//   - `reader_cap`: the `readers` that ended no earlier than their inputs,
//     and the lead they couldn't use (`seconds`);
// - `unlinked`: the side walks' unlinked stops and their kernels' work;
//   `shared`: the pairs of credited chains sharing a kernel and their
//   smaller credits; `held_stall_seconds`, the summed E of stalls whose last
//   input is a held chain;
// - `answer_time`, the answer's time, and `rankings`, the best plan by
//   T_opt alone (`credited`), by the search's ranking (`mixed`) and under
//   check by T_est alone (`estimated`), each `uid` and `time`;
// - under check, `skipped_better`, the skipped plans whose estimate beat the
//   best refined plan's at the same overflow when they were met (`plans`)
//   and the largest and summed relative gaps by which they did, and
//   `best_skipped_estimate`, the least estimate of a skipped plan.
// Each candidate log then has the plan's `credited_time` and `refined`.
//
// Under a memory capacity or memory-check `lns` adds `memory`: the
// `capacity` (null under memory-check alone), the plans memory-check compared
// (`checks`), the rollouts of overflowing plans (`overflowing_rollouts`),
// whether the current plan ever overflowed (`held_overflow`), the answer's
// overflow (`answer_overflow`), the `screen` setting and what it did
// (`screened`, `screened_again`, `rolled_out_after_screening`), the `entry`
// setting and what it did (`entry_plans`, `entry_unfit`, `entry_draws`,
// `entry_kicks`, `entry_walked_fit`, `entry_relief_steps`, `entry_evictions`,
// `start_draws`, `start_violation`),
// the moves from a feasible current plan over the capacity (`moves_over`), the
// `repair` setting and what it did (`pressure_repairs`,
// `pressure_relief_steps`, `pressure_evictions`, `pressure_fit`,
// `pressure_improved`, `pressure_parent_again`, `moves_in_band`), the moves
// that lowered their episode's least overflow (`overflow_falls`) and the moves
// at which the early stop was held off for them (`early_stop_held`), with
// `cpu_seconds.memory`. Each candidate log then has the record's `overflow`,
// null when infeasible.
//
// Under schedule-winner `lns` adds `winner_schedule`, the answer's schedule:
// the rollout's and the model's times of its list in that order
// (`rollout_time`, `model_time`, ns), its kernels moved (`moved`), chains held
// (`held`) and producer-consumer pairs broken (`pairs_broken`), and whether it
// is handed to the IR write (`written`; not for chunk runs planned on list
// order, and a callee whose calls hold collectives differently keeps its own
// order even then).
//
// Under rollout-order=greedy or greedy-walk `lns` adds `schedule`:
// - `lists`: the event lists scheduled, each binding rolled out once and,
//   under greedy-walk, each binding the walk rates;
// - `reused`: the lists put in a schedule kept from before, such as records
//   read again for the walk's answer, judging and heuristics, or a rated
//   binding rolled out under greedy-walk;
// - summed over the lists scheduled: model passes (`passes`), kernels moved
//   (`moved`), chains held (`held`) and producer-consumer pairs broken
//   (`pairs_broken`);
// - `cpu_seconds.schedule`, which the events, walk and heuristics seconds
//   include.
//
// An answer that overflows the capacity is warned about on the module.
//
// Under UnitPlans::Sparse `lns` adds:
// - `units`: the main query's units answered (`answers`) and their budget
//   doublings (`widened`), both per read, part-cache=check re-reads
//   included (KernelCostQuery::SparseStats), its archive's keys
//   (`archive_keys`) and its deriver's work (`work`, DeriverWork's
//   counters); the median query's under `median`.
// - `cpu_seconds.units.sparse`: the CPU seconds of both queries' answers,
//   which the parts, binding and estimates seconds include.
// - `winner_units`: per derivation unit of the answer as the search priced
//   it, its `location` (its body op's), `plan` in formatSegmentPlan's form,
//   `source` (`sparse`) and `cost`.
FailureOr<LnsWinner> runLnsStrategy(ModuleOp module, const LnsOptions &options);

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSSEARCH_H
