#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSSEARCH_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSSEARCH_H

#include "src/enzyme_ad/jax/Passes/Distributed/AxisDecisions.h"
#include "src/enzyme_ad/jax/Passes/Distributed/CheckParts.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsEstimates.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsEvents.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMachine.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMemory.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMoves.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsPartCache.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsPlan.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsRollout.h"
#include "src/enzyme_ad/jax/Passes/Distributed/MaskFrontier.h"
#include "src/enzyme_ad/jax/Passes/Distributed/SparseDerivation.h"
#include "src/enzyme_ad/jax/Passes/Distributed/TermPricer.h"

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
// - Acceptance: the child replaces the current plan when it is not worse.
// - Restarts: after `patience` moves without a new best, the search restarts
//   from a random plan.
// - Budget: the search stops after `rollouts` rollouts or `moves` moves.
// - Finishing: under UnitPlans::Guide, the rollouts held back re-price the
//   best plans with every derivation unit solved at the plan's own links
//   (SearchCore::finish), and the best re-priced plan is the answer. Under
//   UnitPlans::Sparse the search's prices are already at the mesh's own
//   links, so the best plan is the answer, as under fixed plans.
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

// Which children a search under a memory capacity rolls out.
enum class MemoryScreen {
  // Not a child whose account overflows more than the current plan's record.
  Dominance,
  // Every child.
  Off,
};

// "dominance" or "off"; nullopt for any other text.
std::optional<MemoryScreen> parseMemoryScreen(llvm::StringRef text);

// The search's budget and move parameters. The numeric defaults (rollouts,
// moves, destroyFraction, patience, finishFraction) are untuned.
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
  // Moves without a new best before a restart.
  unsigned patience = 30;
  // The share of the rollouts held back for the finishing phase. In [0, 1).
  double finishFraction = 0.15;
  // Finishing stops before a plan whose search record, less this share,
  // exceeds the best re-priced time: a plan that can't overtake. Untuned.
  double finishOptimism = 0.05;
  // Whether a new plan's binding is walked from its start binding; off, a
  // plan is rolled out once, under its start binding.
  bool walk = true;
  StartBinding start = StartBinding::Assignment;
  // The destroys and repairs a move draws among, uniformly; neither is empty
  // or repeats a kind.
  llvm::SmallVector<DestroyKind> destroys{std::begin(kDefaultDestroyKinds),
                                          std::end(kDefaultDestroyKinds)};
  llvm::SmallVector<RepairKind> repairs{std::begin(kRepairKinds),
                                        std::end(kRepairKinds)};
  // The biasedPick power of the blamed, opportunity and fix destroys.
  // Untuned.
  double biasedPickPower = 3.0;
  // The greedy repair's chance of taking the second-best addition. Untuned.
  double skipBest = 0.05;
  // Ignored without a memory capacity.
  MemoryScreen memoryScreen = MemoryScreen::Dominance;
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
  // Under UnitPlans::Guide, once the finishing phase has re-priced the plan:
  // its record binding rolled out with every unit solved at the plan's own
  // links.
  std::optional<CostRecord> finishRecord;
  // A stand-in for a plan screened without a rollout (SearchCore::screen):
  // no binding or parts, and a record holding only its account's overflow.
  // It is neither feasible nor infeasible, and loses to both.
  bool screened = false;

  bool feasible() const { return !screened && !record.infeasible; }
  // The finishing phase's record where there is one, else the search's.
  const CostRecord &finalRecord() const {
    return finishRecord ? *finishRecord : record;
  }
};

// What a search did. CPU times are process seconds.
struct Counters {
  // Every rollout, of start bindings and walk trials: what the budget counts.
  unsigned rollouts = 0;
  // Plans evaluated for the first time, infeasible and failed ones included.
  unsigned plans = 0;
  unsigned moves = 0;
  // Evaluations answered from the memo.
  unsigned metPlanHits = 0;
  unsigned restarts = 0;
  // Moves whose child replaced the current plan.
  unsigned accepted = 0;
  // Moves whose child was a new best; restarts are not counted.
  unsigned newBests = 0;
  // Under a memory capacity or memory-check: the plans memory-check compared
  // with their parts, the rollouts of plans that overflow, and whether the
  // current plan ever overflowed. Under MemoryScreen::Dominance: the distinct
  // plans screened, the times a screened plan was met again and screened
  // again, and the screened plans met again that passed and were rolled out.
  struct {
    unsigned checks = 0;
    unsigned overflowingRollouts = 0;
    bool heldOverflow = false;
    unsigned screened = 0;
    unsigned screenedAgain = 0;
    unsigned rolledOutAfterScreening = 0;
  } memory;
  // Plans whose record is infeasible, failed ones included.
  unsigned infeasible = 0;
  // Bad candidates recorded as infeasible because fail-on-bad-candidate is
  // off.
  unsigned failed = 0;
  // Bindings the walks priced for the model, and walk trials that beat their
  // walk's record so far.
  unsigned walkRatings = 0;
  unsigned walkKept = 0;
  // Walk ratings whose parts couldn't be priced, rated infinite because
  // fail-on-bad-candidate is off.
  unsigned badTrials = 0;
  // What the start bindings' assignments did, under StartBinding::Assignment:
  // each plan is solved, skipped or a fallback, and `moved` counts the solved
  // ones whose binding differs from first-fit.
  struct {
    unsigned solved = 0;
    unsigned skipped = 0;
    unsigned fallbacks = 0;
    unsigned moved = 0;
  } assignment;
  // What the finishing phase did under UnitPlans::Guide: the plans it
  // re-priced, their rollouts, the unit solves the re-prices ran (the rest
  // came from the unit level of the CostCache) and the budget doublings
  // those solves took, the plans kept at their search record because the
  // program has no derivation unit, and per re-priced plan its uid and both
  // records' times, in the order re-priced.
  struct Repriced {
    unsigned uid;
    double searchTime;
    double finishTime;
  };
  struct {
    unsigned plans = 0;
    unsigned rollouts = 0;
    unsigned solves = 0;
    unsigned widened = 0;
    unsigned skipped = 0;
    std::vector<Repriced> repriced;
  } finishing;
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
    // destroy's opportunity costs, less `charges`: mostly their gain
    // estimates' reads through the median part cache.
    double estimates = 0;
    // Under UnitPlans::Guide with UnitEstimates::Charges, the charge store's
    // work during the estimates: its witness builds and its guide-store
    // requests (ChargeStats::buildSeconds and storeSeconds).
    double charges = 0;
    // Of `charges`, the guide-store requests, which Main/info.json also
    // reports under cpu_seconds.units.stores.
    double chargeStores = 0;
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
    // The finishing phase, its rollouts' simulation included.
    double finishing = 0;
    // Writing the candidate logs under a logging root, the parts' JSON
    // included.
    double logging = 0;
    // Building the memory account, each plan's overflow, and memory-check.
    double memory = 0;
  } cpu;
};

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
  // Every read through the main part cache outside the finishing phase: a
  // candidate's parts at its start binding and its walk's, the heuristics'
  // and fix rankings' reads, and the answer's parts in a search that doesn't
  // finish.
  Candidate,
  // The gain estimates of the repairs and the opportunity destroy.
  Estimate,
  // The finishing phase's re-prices.
  Finish,
};

// Debug only: a pricing check forced to disagree (TermPricer::setForcedFault)
// throughout the search, or only while `phase` prices. A check confined to a
// phase reaches only the comparisons first made in it: a comparison that
// agreed in an earlier phase is memoized and not made again.
struct ForcedFault {
  PricingCheck check;
  std::optional<PricingPhase> phase;
};

// `force-pricing-fault` option values: a check, "term-key", "relayout-key",
// "tables", "atom-key", "solve-summary", "frontier-summary" or
// "sparse-reprice", optionally followed by "@" and a phase, "start",
// "candidate", "estimate" or "finish". Returns nullopt for any other text.
std::optional<ForcedFault> parseForcedFault(llvm::StringRef text);

// How the search prices derivation units: under their fixed plans; under
// UnitPlans::Guide from their mask frontiers within budgetDoublings
// (GuideUnitOptions), and in the finishing phase by solves at finishLevel; or
// under UnitPlans::Sparse from archives of sparse plans within
// budgetDoublings (SparseUnitOptions). The defaults are untuned.
struct UnitPricing {
  UnitPlans plans = UnitPlans::Fixed;
  int budgetDoublings = 1;
  unsigned finishLevel = 1;
  // keepUnitKeys is ignored: the search reads one unit op under many
  // contracts.
  FrontierOptions frontier;
  // How the path solves of the guide stores, the frontiers, the charge store
  // and the finishing phase visit previous layouts (StoreOptions::prune).
  PathPrune prune = PathPrune::On;
  // How those solves key the relayouts they price
  // (StoreOptions::relayoutKey).
  RelayoutKey relayoutKey = RelayoutKey::On;
  // Where those solves' tables and rankings take run prices from
  // (StoreOptions::tables).
  TableReuse tables = TableReuse::On;
  // How those run prices find a term priced at another assignment
  // (StoreOptions::termKey).
  TermKey termKey = TermKey::On;
  // How the repairs' gain estimates price units under UnitPlans::Guide.
  UnitEstimates estimates = UnitEstimates::Charges;
  // Under UnitPlans::Sparse: whether each unit the search prices at the
  // mesh's own links is checked against its plan text priced afresh
  // (KernelCostQuery's checkUnitPrices), and the reductions of the derivers'
  // atom keys, whose Check mode compares every canonical-key price with the
  // positional one.
  bool checkUnitPrices = false;
  AtomKeyOptions atomKeys;
  // Debug only: a check forced to disagree, under UnitPlans::Guide or Sparse.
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
  // Under UnitPlans::Guide both queries share one MaskFrontiers (default
  // StoreOptions but for `units.prune`, `relayoutKey`, `tables` and
  // `termKey`), and a third, finishing part cache prices units in solve mode
  // at the mesh's own links (its query checks each solved plan term by term
  // under frontier-check), reusing the main cache's link-free parts. Under
  // UnitPlans::Guide with UnitEstimates::Charges, the gain estimates read units
  // through a UnitChargeCache in `partCacheMode` from a ChargeStore that asks
  // for guide stores with the frontiers' options. Under UnitPlans::Sparse each
  // query reads units from an archive of its own (SparseArchive) over a
  // deriver pricing through it (`units.atomKeys`), so the main archive holds
  // plans priced at the mesh's own links and the median archive at the
  // median link; there is no finishing phase. Fails with the builders'
  // errors. Under the module's distributed.logging_root, every plan evaluated
  // for the first time is logged there, which needs the module's logical axes
  // to carry the distributed.logging_id the logical-axes log stamps.
  //
  // Under `partsCheck`, the first plans evaluated with a feasible record are
  // checked against their IR (checkPlanParts).
  //
  // The machine's capacity is `memory.capacity`, else the mesh's. Under a
  // capacity or memory-check the memory account is built too, failing with
  // its errors.
  static FailureOr<std::unique_ptr<Evaluator>>
  build(ModuleOp module, llvm::StringRef dumpKernelModulesTo,
        bool failOnBadCandidate, PartCacheMode partCacheMode,
        const UnitPricing &units = {}, const PartsCheck &partsCheck = {},
        const MemoryOptions &memory = {});

  // The plan's record: from the memo if the plan was met before (by planId),
  // else bound by `bind` (the start binding), priced part by part and rolled
  // out, then, with `walk`, walked from there by mcpWalk. `plan` must be
  // legal.
  //
  // A plan is infeasible when a unit its fixed plan refuses is part of it, or
  // under UnitPlans::Guide or Sparse a unit whose budget is below its tile.
  // Any other part that can't be priced, a guide unit's or a sparse unit
  // without a derivation unit included, makes a bad candidate:
  // with fail-on-bad-candidate it fails the evaluation with an error, otherwise
  // the plan is infeasible and counted as failed. A plan whose parts
  // check-parts finds differ from its IR (checkPlanParts) is a bad candidate
  // too.
  //
  // A binding the walk rates is classified the same way, except that a bad
  // one with fail-on-bad-candidate off only rates infinite and is counted as a
  // bad trial.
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
  // part differs from a fresh one, a frontier-check price that differs from
  // its unit's term-by-term price, or a pricing fault (checkUnitPricing),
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
           Counters &counters, const SearchProgress &progress,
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

  // Whether the search has a finishing phase: units priced under
  // UnitPlans::Guide.
  bool finishes() const { return finishPartCache != nullptr; }
  // Whether the program has a derivation unit, which finishing re-prices.
  bool hasUnits() const { return programHasUnits; }
  // The feasible plans of the memo, in planId order.
  std::vector<const Scored *> feasiblePlans() const;
  // Re-prices the evaluated `scored` for the finishing phase: its parts at
  // its record binding through the finishing part cache, classified as
  // evaluate classifies them, and rolled out once, which counts toward
  // `counters.rollouts`. Sets the memo entry's finishRecord and returns it. A
  // bad re-price fails with an error under fail-on-bad-candidate, and is
  // otherwise an infeasible finish record counted as failed. Fails, with an
  // error emitted, as evaluate does on a check difference or a stopped
  // simulation. Needs finishes().
  FailureOr<const Scored *> finishPrice(const Scored &scored,
                                        Counters &counters);
  // The parts of the answer `scored` at its record binding as its final
  // record read them: through the finishing part cache under finishes(), else
  // through the main one. Fails, with an error emitted, only on a
  // part-cache=check difference or a pricing fault (checkUnitPricing).
  FailureOr<LeafParts> answerParts(const Scored &scored);
  // Under UnitPlans::Sparse: keeps each unit entry of `parts`, the answer
  // `scored`'s parts as answerParts read them, in the cost cache under the
  // unit's solve-mode key (KernelCostQuery::keepSparseAnswer), so that
  // distributed-manifest-units in the same context lowers the plans the
  // search priced.
  void keepSparseAnswers(const Scored &scored, const LeafParts &parts);
  // What the finishing query's solves have done; all zero without
  // finishing.
  KernelCostQuery::GuideSolveStats finishSolves() const {
    return finishQuery ? finishQuery->getGuideSolveStats()
                       : KernelCostQuery::GuideSolveStats{};
  }

  // The events of the legal `plan` at `binding`, read as evaluate reads them
  // (infeasible for a refused unit or a bad part). Fails, with an error
  // emitted, only on a part-cache=check difference.
  FailureOr<EventList> events(const Plan &plan,
                              llvm::ArrayRef<unsigned> binding);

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
  const std::optional<std::string> &getLoggingRoot() const {
    return loggingRoot;
  }
  // The factors the decisions read, which must outlive them.
  std::shared_ptr<LeafFactors> getFactors() const { return factors; }
  // The infeasibility of the first infeasible plan rolled out, if any.
  const std::optional<std::string> &getFirstInfeasible() const {
    return firstInfeasible;
  }
  const PartCache &getPartCache() const { return partCache; }
  // What a gain estimate reads: the median part cache and its program, so
  // that a plan the estimate read has its median parts read for its
  // assignment, and under UnitPlans::Guide with UnitEstimates::Charges the
  // charge store and its memo.
  EstimateSources estimateSources() {
    EstimateSources sources{program,  order,          machine,
                            opAxes,   medianPrepared, medianPartCache,
                            *factors, unitPlans};
    sources.charges = chargeStore.get();
    sources.unitCharges = unitChargeCache.get();
    return sources;
  }
  const PartCache &getMedianPartCache() const { return medianPartCache; }
  // The charge store and its memo under UnitPlans::Guide with
  // UnitEstimates::Charges; null otherwise.
  const ChargeStore *getChargeStore() const { return chargeStore.get(); }
  const UnitChargeCache *getUnitChargeCache() const {
    return unitChargeCache.get();
  }
  // Emits the check difference an estimate or an assignment failed on: a
  // pricing fault (checkUnitPricing), else the unit charge cache's, else the
  // median part cache's.
  LogicalResult emitEstimateCheckFailure();

  // Fails, with an error naming the first fault and `noticedAfter`, the step
  // the search had just taken, once the search's pricing has met a fault:
  // - a fault of the setup's pricing (TermPricer::pricingFaults) found since
  //   the evaluator was built, by either query, the charge store, a frontier
  //   or the finishing solves;
  // - else, under UnitPlans::Sparse with checkUnitPrices, a failed check of a
  //   unit the main query priced (KernelCostQuery::checkFailure); the median
  //   query doesn't check its units;
  // - else, under frontier-check, a frontier price or a finishing solve that
  //   differs from its term-by-term price (MaskFrontiers::checkFailure, the
  //   finishing query's checkFailure).
  // A fault says the pricing is wrong, so it fails the search outright
  // whatever fail-on-bad-candidate says, wherever it was found: the pricers
  // that meet one may swallow its failure as a rejection or an absent
  // estimate.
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
  // The mask frontiers' work under UnitPlans::Guide; null otherwise.
  std::optional<FrontierStats> getFrontierStats() const {
    if (!frontiers)
      return std::nullopt;
    return frontiers->stats();
  }
  // Under UnitPlans::Sparse, the work of the main query's archive and of the
  // median query's; none otherwise.
  std::optional<std::pair<SparseQueryStats, SparseQueryStats>>
  getSparseStats() const;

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

  // Reads `plan`'s parts at `binding` through `cache` (the main or the
  // finishing part cache) and binds their events, charging the read to
  // `partsCpu` and the events to `eventsCpu`. A bad reason takes precedence
  // over a refusal in `events.infeasible`. Fails, with an error emitted, only
  // on:
  // - a part-cache=check difference;
  // - a pricing fault or a frontier-check difference (checkUnitPricing).
  FailureOr<Priced> price(PartCache &cache, const Plan &plan,
                          llvm::ArrayRef<unsigned> binding, double &partsCpu,
                          double &eventsCpu);

  Evaluator(ModuleOp module, DigitProgram program,
            std::shared_ptr<LeafFactors> factors, PreparedProgram prepared,
            ProgramOrder order, Machine machine,
            llvm::StringRef dumpKernelModulesTo, bool failOnBadCandidate,
            PartCacheMode partCacheMode, const UnitPricing &units,
            const PartsCheck &partsCheck);

  // What differs between `parts`, the feasible `scored`'s parts as read at its
  // record binding under `decisions`, and its IR (checkCandidateParts), empty
  // when nothing does. Not under UnitPlans::Guide. A plan whose units the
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
  // `query` is built from `prepared`'s setup, and reads `frontiers`, so it is
  // declared after them.
  PreparedProgram prepared;
  std::unique_ptr<MaskFrontiers> frontiers;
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
  // The finishing phase's solve-mode query and part cache over `prepared`;
  // null unless units are priced under UnitPlans::Guide.
  std::unique_ptr<KernelCostQuery> finishQuery;
  std::unique_ptr<PartCache> finishPartCache;
  // The gain estimates' unit readings; null unless units are priced under
  // UnitPlans::Guide with UnitEstimates::Charges.
  std::unique_ptr<ChargeStore> chargeStore;
  std::unique_ptr<UnitChargeCache> unitChargeCache;
  // Under UnitPlans::Sparse, the derivers and archives the main and median
  // queries read units from; null otherwise. Each archive refers to its
  // deriver, so it is declared after it and destroyed first.
  std::unique_ptr<SparseDeriver> deriver, medianDeriver;
  std::unique_ptr<SparseArchive> archive, medianArchive;
  bool programHasUnits = false;
  UnitPlans unitPlans;
  bool failOnBadCandidate;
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
  // The setup's TermPricer, which keeps its pricing faults, and how many it
  // kept before this search; null unless units are priced under
  // UnitPlans::Guide or Sparse.
  std::shared_ptr<TermPricer> faultSource;
  size_t faultsBefore = 0;
  std::optional<ForcedFault> forcedFault;
  std::optional<PricingPhase> phase;
};

// One search run: a single current plan, and moves drawn uniformly among the
// enabled destroys and repairs (LnsMoves.h).
//
// The hooks are the points where search components can be swapped; each has
// a contract that any replacement must keep.
class SearchCore {
public:
  SearchCore(const Settings &settings, Evaluator &evaluator);

  // The best plan met, infeasible if every plan was. Fails on an engine fault
  // or a bad candidate under fail-on-bad-candidate, with the error emitted.
  FailureOr<const Scored *> run();

  const Counters &getCounters() const { return counters; }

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
  //  - under UnitPlans::Guide, finishing rolls out a screened plan once it
  //    could be reached (finish), so the answer is the same too.
  FailureOr<const Scored *> screen(const Plan &child, const Scored &parent);
  // The legal plan the search starts from. Currently nothing sharded.
  Plan startPlan();
  // The legal plan a restart moves to. Currently a random repair from nothing
  // sharded.
  Plan restartPlan();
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
  // Picks the search's answer once the search phase ends; it must be a plan
  // already evaluated. Under fixed unit plans, the best plan. Under the
  // guide, the finishing phase:
  //  - takes the feasible plans best first by search record (ties by uid);
  //  - re-prices each at its record binding with every unit solved at the
  //    plan's own links (Evaluator::finishPrice), one rollout each; a
  //    program without units keeps each record, counted as skipped;
  //  - once some re-price is feasible, stops when the rollouts reach the
  //    budget or before a plan that can't overtake (Settings::finishOptimism);
  //  - rolls out a screened plan once it could come next or overtake, so that
  //    it visits the plans a search that screens nothing would;
  //  - answers the best re-priced plan.
  // A last re-price may run past the budget, as the last move may. Fails, its
  // error emitted, where finishPrice does.
  FailureOr<const Scored *> finish();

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
  // `scored`'s credit and blame, cached per plan id: a plan's Scored, and so
  // its record binding, is fixed once evaluated. The nothing-sharded plan's
  // events are read on first use. `scored` must be feasible. Its CPU goes to
  // cpu.heuristics. Fails, with an error emitted, only on a part-cache=check
  // difference.
  FailureOr<const Heuristics *> heuristicsOf(const Scored &scored);
  // The steps a gain estimate counts kernel savings on: `scored`'s critical
  // steps (heuristicsOf), or none, meaning every step, for an infeasible
  // `scored`.
  FailureOr<llvm::ArrayRef<bool>> criticalStepsOf(const Scored &scored);
  // The evaluator's estimate sources, counting gains in `counters.estimates`.
  EstimateSources estimateSources();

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

  Settings settings;
  Evaluator &evaluator;
  std::mt19937 rng;
  // kernelNeighborhoods of the evaluator's order.
  std::vector<llvm::SmallVector<unsigned>> neighborhoods;
  // kernelSecondsByStep of the nothing-sharded plan, read by the first
  // heuristicsOf; empty when that plan is infeasible.
  std::optional<std::vector<double>> unshardedSeconds;
  std::map<PlanId, Heuristics> heuristicsMemo;
  std::map<PlanId, FixRanking> fixMemo;
  // The stand-ins of the screened plans not rolled out since; a std::map, so
  // that a stand-in returned by screen stays where it is.
  std::map<PlanId, Scored> screenedPlans;
  // When run() began, for the candidate logs' scored_at_ms.
  std::chrono::steady_clock::time_point startTime;
  Counters counters;
  const Scored *current = nullptr;
  const Scored *best = nullptr;
};

// The winner of a search, ready for createApplyDecisionsInPlacePass.
// `scored` holds both its search record and, after finishing, its
// re-priced record.
struct LnsWinner {
  AxisDecisions decisions;
  // Owns the detached factors `decisions` read.
  std::shared_ptr<const void> keepAlive;
  Counters counters;
  // The winning plan as evaluated: its uid names its candidate log.
  Scored scored;
  // The machine's memory capacity, if any.
  std::optional<uint64_t> capacity;
};

struct LnsOptions {
  Settings settings;
  std::string dumpKernelModulesTo;
  bool failOnBadCandidate = true;
  PartCacheMode partCache = PartCacheMode::On;
  UnitPricing units;
  PartsCheck partsCheck;
  MemoryOptions memory;
};

// Searches `module`'s plans and returns the best one's decisions. Fails, with
// an error emitted, where Evaluator::build or SearchCore::run do, or when
// every plan the search met was infeasible. The answer is infeasible, and an
// error, when its final record is.
//
// Under the module's distributed.logging_root, writes Main/info.json once the
// search ends, also when every plan was infeasible:
// - the run's identity and counts: `num_logical_axes`, `input_module_name`,
//   `commit_or_version`, `best_candidate_uid`, `num_candidates_scored` (plans
//   evaluated for the first time) and `num_candidates_failed`;
// - an `lns` object of the counters, the budget, CPU seconds per component
//   and for the whole search, the whole search's wall-clock seconds, and:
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
// Under a memory capacity or memory-check `lns` adds `memory`: the
// `capacity` (null under memory-check alone), the plans memory-check compared
// (`checks`), the rollouts of overflowing plans (`overflowing_rollouts`),
// whether the current plan ever overflowed (`held_overflow`), the answer's
// overflow (`answer_overflow`), the `screen` setting and what it did
// (`screened`, `screened_again`, `rolled_out_after_screening`), with
// `cpu_seconds.memory`. Each candidate log
// then has the record's `overflow`, null when infeasible.
//
// Under UnitPlans::Guide `lns` adds:
// - the mask frontiers' work (`units`: `frontiers`, `frontier_solves`,
//   `prices`, `memo_hits`, `checks` and `widened`, the budget doublings of
//   empty frontiers) and their build times (`cpu_seconds.units`: `stores`,
//   the guide-store requests, and `frontiers`, the frontier builds less
//   those);
// - with key-counters, the canonical keys of the dense path's misses (`keys`:
//   `terms`, `term_signatures`, `kernel_texts`, `term_latencies`,
//   `term_conflicts`, `relayout_patterns`, `relayout_forms`,
//   `relayout_atoms`, `relayout_same_axis_patterns`, `relayout_conflicts`,
//   `frontier_keys` and `mask_keys`; see DenseKeyCounters). The term and
//   relayout counts are the setup's over the context's life, every search on
//   the mesh included; the frontier and mask counts are this search's;
// - the finishing phase's counters (`finishing`: `plans`, `rollouts`,
//   `solves`, `widened`, `skipped`, the answer's `search_time` and
//   `finish_time`, and `repriced`, per re-priced plan its `uid`,
//   `search_time` and `finish_time`) and CPU (`cpu_seconds.finishing`);
// - per derivation unit of the answer, as finishing priced it
//   (`winner_units`: `location` (its body op's), `plan` in formatPlan's form,
//   `level` and `cost`);
// - with UnitEstimates::Charges, the charge store's work during the estimates
//   (`charges`: `readings`, `witnesses`, `base_cases`, `solves`, `reads`,
//   `unreadable`, and the unit charge cache's `memo_hits` and
//   `memo_entries`) and its CPU (`cpu_seconds.charges`, out of
//   `cpu_seconds.estimates`), of which its guide-store requests are also
//   counted in `cpu_seconds.units.stores`; neither is written otherwise.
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
