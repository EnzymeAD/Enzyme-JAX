// Unit tests for the LNS search's early stop at its boundaries: each rule
// holds exactly at its first point and not one step before on any term, and
// significance at its edges. The traces are built by hand, with only the
// fields the rules read.

#include "src/enzyme_ad/jax/Passes/Distributed/LnsSearch.h"

#include "gtest/gtest.h"

namespace mlir::enzyme::distributed::lns {
namespace {

using Source = ConvergenceTrace::Source;
using Standing = ConvergenceTrace::Standing;

Standing feasible(double time, uint64_t overflow = 0) {
  return {/*uid=*/0, time, overflow};
}

// A best of `source` found after `rollouts` rollouts and `restarts` restarts.
ConvergenceTrace::BestChange best(Source source, bool significant,
                                  unsigned rollouts, unsigned restarts) {
  ConvergenceTrace::BestChange change{
      feasible(1), source, std::nullopt, significant, {}};
  change.effort.rollouts = rollouts;
  change.effort.restarts = restarts;
  return change;
}

// The start plan, then a significant best at 10 rollouts and 1 restart, then
// a best that isn't significant and so doesn't move the stall's origin.
ConvergenceTrace stallTrace() {
  ConvergenceTrace trace;
  trace.bests.push_back(best(Source::Start, true, 1, 0));
  trace.bests.push_back(best(Source::Move, true, 10, 1));
  trace.bests.push_back(best(Source::Move, false, 25, 2));
  return trace;
}

// With t = 10: the stall needs max(minStall, factor x t) rollouts since t
// and rule.restarts restarts since 1.
TEST(EarlyStopReached, HoldsAtFloorAndNotBefore) {
  ConvergenceTrace trace = stallTrace();
  EarlyStop rule;
  rule.restarts = 2;
  rule.factor = 1;
  // max(30, 10) = 30, so the first point is 40 rollouts with 3 restarts.
  EXPECT_TRUE(earlyStopReached(trace, 40, 3, rule, /*minStall=*/30));
  EXPECT_FALSE(earlyStopReached(trace, 39, 3, rule, /*minStall=*/30));
  EXPECT_FALSE(earlyStopReached(trace, 40, 2, rule, /*minStall=*/30));
}

TEST(EarlyStopReached, HoldsAtFactorAndNotBefore) {
  ConvergenceTrace trace = stallTrace();
  EarlyStop rule;
  rule.restarts = 2;
  rule.factor = 2.5;
  // max(4, 2.5 x 10) = 25, so the first point is 35 rollouts.
  EXPECT_TRUE(earlyStopReached(trace, 35, 3, rule, /*minStall=*/4));
  EXPECT_FALSE(earlyStopReached(trace, 34, 3, rule, /*minStall=*/4));
  EXPECT_FALSE(earlyStopReached(trace, 35, 2, rule, /*minStall=*/4));
}

TEST(EarlyStopReached, ZeroRuleHoldsAtTheStart) {
  ConvergenceTrace trace;
  trace.bests.push_back(best(Source::Start, true, 1, 0));
  EarlyStop rule;
  rule.restarts = 0;
  rule.factor = 0;
  EXPECT_TRUE(earlyStopReached(trace, 1, 0, rule, /*minStall=*/0));
}

// The last rollout came at move 12, after restart 3.
TEST(IdleMovesReached, HoldsAtThresholdAndNotBefore) {
  ConvergenceTrace::LastRollout lastRollout{/*moves=*/12, /*restarts=*/3};
  EarlyStop rule;
  rule.restarts = 2;
  EXPECT_TRUE(idleMovesReached(16, 5, lastRollout, rule, /*idleMoves=*/4));
  EXPECT_FALSE(idleMovesReached(15, 5, lastRollout, rule, /*idleMoves=*/4));
  EXPECT_FALSE(idleMovesReached(16, 4, lastRollout, rule, /*idleMoves=*/4));
}

TEST(IsSignificantBest, StartAlwaysFinishNever) {
  ConvergenceTrace empty;
  EXPECT_TRUE(isSignificantBest(empty, feasible(4), Source::Start, 0.999));
  ConvergenceTrace trace;
  trace.bests.push_back({feasible(4), Source::Start, std::nullopt, true, {}});
  EXPECT_FALSE(isSignificantBest(trace, feasible(1), Source::Finish, 0));
}

// From 4 to 3 is a relative fall of exactly 0.25, representable exactly.
TEST(IsSignificantBest, EpsilonIsInclusive) {
  ConvergenceTrace trace;
  trace.bests.push_back({feasible(4), Source::Start, std::nullopt, true, {}});
  EXPECT_TRUE(isSignificantBest(trace, feasible(3), Source::Move, 0.25));
  EXPECT_FALSE(isSignificantBest(trace, feasible(3), Source::Move, 0.2500001));
  EXPECT_TRUE(isSignificantBest(trace, feasible(3), Source::Restart, 0.25));
}

// Significance is measured against the last significant best, not the last
// best: a run of small gains adds up.
TEST(IsSignificantBest, MeasuredFromLastSignificant) {
  ConvergenceTrace trace;
  trace.bests.push_back({feasible(4), Source::Start, std::nullopt, true, {}});
  trace.bests.push_back({feasible(3.5), Source::Move, 0.125, false, {}});
  EXPECT_TRUE(isSignificantBest(trace, feasible(3), Source::Move, 0.25));
}

TEST(IsSignificantBest, FeasibilityOrOverflowChangeCounts) {
  ConvergenceTrace infeasibleStart;
  infeasibleStart.bests.push_back(
      {Standing{0, std::nullopt, 0}, Source::Start, std::nullopt, true, {}});
  EXPECT_TRUE(
      isSignificantBest(infeasibleStart, feasible(4), Source::Move, 0.999));

  ConvergenceTrace overflowing;
  overflowing.bests.push_back(
      {feasible(4, /*overflow=*/100), Source::Start, std::nullopt, true, {}});
  EXPECT_TRUE(isSignificantBest(overflowing, feasible(4.5, /*overflow=*/50),
                                Source::Move, 0.999));
}

} // namespace
} // namespace mlir::enzyme::distributed::lns
