// Unit tests for choosing an operator's string among its frontier: the
// sandbox score of a candidate against hand-built neighbourhoods, the order of
// its criteria, and the dominance pick. Most neighbourhoods are a few tensors
// of one axis of 4, each bound to a global digit of 4, with the output axis
// bound to nothing so that every candidate puts a local piece on it and none
// dominates what the neighbours say. Breaks are priced against the mesh primes
// {2}, so a broken digit of 4 costs 3/4 of its tensor's bytes. Expectations
// follow from the algebra:
// - a local piece on a global digit localizes it;
// - a class shared by two labels merges the digits bound to them, which is a
//   break when those digits overlap (the second tensor breaks) and a fusion
//   otherwise;
// - an overlap between two classes makes the digits bound to them overlap.

#include "src/enzyme_ad/jax/Passes/Distributed/StringSelection.h"

#include "gtest/gtest.h"

namespace mlir::enzyme::distributed {
namespace {

using axis::AxisSymbol;
using axis::IncrementalAxisConstraints;

StringPiece piece(uint64_t extent, unsigned stringClass) {
  return {extent, stringClass};
}
StringPiece local(uint64_t extent) { return {extent, std::nullopt}; }

// A neighbourhood of one-dimensional operand tensors bound to global digits.
class SelectionTest : public ::testing::Test {
protected:
  SelectionTest() { context.loadDialect<DistributedDialect>(); }

  // Axis `t` of extent 4 is the only axis of operand `t`, except that a tensor
  // in `twoDimensional` has the next axis as a second dimension. The last axis
  // is the only axis of the result.
  struct Scenario {
    GrammarDescription description;
    SmallVector<KeyAxisRef> axisMap;
    SmallVector<NeighbourTensor> tensors;
    Neighbourhood hood() const { return {description, axisMap, tensors}; }
  };

  // Operands over the given axes (one list of axes per dimension), then a
  // result over the last axis.
  Scenario scenario(ArrayRef<SmallVector<SmallVector<int64_t>>> operands,
                    ArrayRef<int64_t> extents) {
    int64_t numAxes = extents.size();
    OperatorAxesAttr axes =
        OperatorAxesAttr::get(&context, extents, operands, {{{numAxes - 1}}});
    Scenario result;
    result.description = GrammarDescription{
        StringAttr::get(&context, "test"), axes, /*params=*/nullptr,
        BaseSignature{
            SmallVector<AxisSignature>(numAxes, AxisSignature::custom())}};
    for (int64_t axis = 0; axis < numAxes; ++axis) {
      result.axisMap.push_back(KeyAxisRef::keyAxis(axis));
    }
    return result;
  }

  AxisSymbol digit(uint64_t extent = 4) { return AxisSymbol::create(extent); }

  // The default mesh's prime atoms.
  static constexpr uint64_t defaultPrimes[] = {2};

  // What the neighbours say, on the key's axes.
  CanonicalString incoming(IncrementalAxisConstraints &solution,
                           const Scenario &scenario) {
    SmallVector<DigitBinding> bindings;
    for (const NeighbourTensor &neighbour : scenario.tensors) {
      auto dims = scenario.description.axes
                      .getMappings(neighbour.isResult)[neighbour.tensor]
                      .getDimMappings();
      for (auto [dim, digits] : llvm::zip_equal(dims, neighbour.digits)) {
        DigitBinding &binding = bindings.emplace_back();
        binding.digits = digits;
        llvm::append_range(binding.labels, dim.getFactorIndices());
      }
    }
    SmallVector<uint64_t> labelExtents(
        scenario.description.axes.getAxisExtents());
    return StringDomain::project(solution, labelExtents, bindings);
  }

  // The frontier of the candidates, in order.
  static std::vector<ParetoEntry>
  frontier(ArrayRef<CanonicalString> candidates) {
    std::vector<ParetoEntry> entries;
    for (const CanonicalString &value : candidates) {
      entries.push_back(ParetoEntry{value, Witness{}});
    }
    return entries;
  }

  MLIRContext context;
};

// The criteria scenario: four operands, each bound to one global digit, where
// the first two digits overlap (so a class spanning both is a break) and the
// last two are unrelated (so it is a fusion).
class CriteriaTest : public SelectionTest {
protected:
  CriteriaTest()
      : state(scenario({{{0}}, {{1}}, {{2}}, {{3}}}, {4, 4, 4, 4, 4})),
        digits{digit(), digit(), digit(), digit()} {
    solution.overlap({digits[0], digits[1]});
    for (int64_t tensor = 0; tensor < 4; ++tensor) {
      state.tensors.push_back({false, tensor, 10.0, {{digits[tensor]}}});
    }
  }

  // Labels 0 to 3 are one piece of 4 in the given classes; label 0 is instead
  // cut into a local 2 and a class piece of 2 if `localOnFirst`. The result
  // label has a local piece.
  CanonicalString candidate(std::array<unsigned, 4> classes,
                            ArrayRef<CanonicalString::Overlap> overlaps = {},
                            bool localOnFirst = false) {
    SmallVector<SmallVector<StringPiece>> pieces;
    for (unsigned label = 0; label < 4; ++label) {
      if (label == 0 && localOnFirst) {
        pieces.push_back({local(2), piece(2, classes[0])});
      } else {
        pieces.push_back({piece(4, classes[label])});
      }
    }
    pieces.push_back({local(2), piece(2, 9)});
    return CanonicalString::get({0, 1, 2, 3, 4}, pieces, overlaps);
  }

  // Labels in `localLabels` are one local piece of 4, the others one piece of
  // 4 in a class of their own. The result label has a local piece.
  CanonicalString localOn(ArrayRef<unsigned> localLabels) {
    SmallVector<SmallVector<StringPiece>> pieces;
    for (unsigned label = 0; label < 4; ++label) {
      pieces.push_back({llvm::is_contained(localLabels, label)
                            ? local(4)
                            : piece(4, label)});
    }
    pieces.push_back({local(2), piece(2, 9)});
    return CanonicalString::get({0, 1, 2, 3, 4}, pieces, {});
  }

  SandboxScore score(const CanonicalString &candidate) {
    return scoreCandidate(solution, state.hood(), candidate, defaultPrimes);
  }

  size_t select(ArrayRef<CanonicalString> candidates) {
    return selectString(solution, frontier(candidates),
                        incoming(solution, state), state.hood(), defaultPrimes);
  }

  IncrementalAxisConstraints solution;
  Scenario state;
  AxisSymbol digits[4];
};

// A candidate that leaves everything alone scores nothing.
TEST_F(CriteriaTest, FreeCandidateScoresNothing) {
  SandboxScore free = score(candidate({0, 1, 2, 3}));
  EXPECT_EQ(free.newLocalExtent, 0u);
  EXPECT_EQ(free.breaks, 0.0);
  EXPECT_EQ(free.fusions, 0u);
  EXPECT_EQ(free.addedOverlaps, 0u);
}

// A local piece on a global digit localizes that much of it.
TEST_F(CriteriaTest, LocalPieceLocalizesGlobalDigit) {
  SandboxScore localized = score(candidate({0, 1, 2, 3}, {}, true));
  EXPECT_EQ(localized.newLocalExtent, 2u);
  EXPECT_EQ(localized.breaks, 0.0);
}

// With local edge breaks, the same local piece breaks the tensor instead:
// the global digit stays global, and the 2 of it the local piece covers is
// gathered, costing half the tensor's 10 bytes.
TEST_F(CriteriaTest, LocalPieceBreaksWithLocalEdgeBreaks) {
  solution.setLocalEdgeBreaks(true);
  SandboxScore broken = score(candidate({0, 1, 2, 3}, {}, true));
  EXPECT_EQ(broken.newLocalExtent, 0u);
  EXPECT_DOUBLE_EQ(broken.breaks, 5.0);
}

// Slicing a tensor out of a local operator digit is free: with local edge
// breaks, the local piece on the result label stays apart from a consumer's
// global digit, and the operator side is the source.
TEST_F(CriteriaTest, SliceOutOfLocalIsFree) {
  solution.setLocalEdgeBreaks(true);
  state.tensors.push_back({true, 0, 10.0, {{digit()}}});
  SandboxScore sliced = score(candidate({0, 1, 2, 3}));
  EXPECT_EQ(sliced.newLocalExtent, 0u);
  EXPECT_EQ(sliced.breaks, 0.0);
}

// Breaks sum, so one broken tensor of 100 bytes (75) beats three of 50
// (3 * 37.5), though the largest broken tensor is the bigger one.
TEST_F(CriteriaTest, OneLargeBreakBeatsThreeSmall) {
  solution.setLocalEdgeBreaks(true);
  state.tensors[0].bytes = 100.0;
  for (int64_t tensor = 1; tensor < 4; ++tensor) {
    state.tensors[tensor].bytes = 50.0;
  }
  CanonicalString large = localOn({0});
  CanonicalString threeSmall = localOn({1, 2, 3});
  EXPECT_DOUBLE_EQ(score(large).breaks, 75.0);
  EXPECT_DOUBLE_EQ(score(threeSmall).breaks, 112.5);
  EXPECT_EQ(select({threeSmall, large}), 1u);
  EXPECT_EQ(select({large, threeSmall}), 0u);
}

// A class over two overlapping digits merges the first and breaks the second's
// tensor.
TEST_F(CriteriaTest, ClassOverOverlappingDigitsBreaksSecondTensor) {
  SandboxScore broken = score(candidate({0, 0, 2, 3}));
  EXPECT_EQ(broken.newLocalExtent, 0u);
  EXPECT_DOUBLE_EQ(broken.breaks, 7.5);
  EXPECT_EQ(broken.fusions, 0u);
}

// A class over two unrelated digits merges them.
TEST_F(CriteriaTest, ClassOverUnrelatedDigitsFuses) {
  SandboxScore fused = score(candidate({0, 1, 2, 2}));
  EXPECT_EQ(fused.breaks, 0.0);
  EXPECT_EQ(fused.fusions, 1u);
  EXPECT_EQ(fused.addedOverlaps, 0u);
}

// An overlap between the classes of two unrelated digits makes them overlap.
TEST_F(CriteriaTest, OverlapBetweenClassesOverlapsDigits) {
  SandboxScore overlapped = score(candidate({0, 1, 2, 3}, {{2, 3}}));
  EXPECT_EQ(overlapped.breaks, 0.0);
  EXPECT_EQ(overlapped.fusions, 0u);
  EXPECT_EQ(overlapped.addedOverlaps, 1u);
}

// Localizing a global digit costs more than any break.
TEST_F(CriteriaTest, NewLocalBeatsBreakCost) {
  CanonicalString localized = candidate({0, 1, 2, 3}, {}, true);
  CanonicalString broken = candidate({0, 0, 2, 3});
  EXPECT_EQ(select({localized, broken}), 1u);
  EXPECT_EQ(select({broken, localized}), 0u);
}

// A break costs more than any fusion.
TEST_F(CriteriaTest, BreakCostBeatsFusions) {
  CanonicalString broken = candidate({0, 0, 2, 3});
  CanonicalString fused = candidate({0, 1, 2, 2});
  EXPECT_EQ(select({broken, fused}), 1u);
  EXPECT_EQ(select({fused, broken}), 0u);
}

// A fusion costs more than any added overlap.
TEST_F(CriteriaTest, FusionsBeatOverlaps) {
  CanonicalString fused = candidate({0, 1, 2, 2});
  CanonicalString overlapped = candidate({0, 1, 2, 3}, {{2, 3}});
  EXPECT_EQ(select({fused, overlapped}), 1u);
  EXPECT_EQ(select({overlapped, fused}), 0u);
}

// Candidates scoring the same go to the earliest.
TEST_F(CriteriaTest, TiesGoToFrontierOrder) {
  CanonicalString free = candidate({0, 1, 2, 3});
  // The same score from a different string: the second digit is cut in two
  // classes.
  SmallVector<SmallVector<StringPiece>> pieces = {{piece(4, 0)},
                                                  {piece(2, 1), piece(2, 2)},
                                                  {piece(4, 3)},
                                                  {piece(4, 4)},
                                                  {local(2), piece(2, 9)}};
  CanonicalString cut = CanonicalString::get({0, 1, 2, 3, 4}, pieces, {});
  ASSERT_NE(free, cut);
  ASSERT_FALSE(score(free) < score(cut));
  ASSERT_FALSE(score(cut) < score(free));
  EXPECT_EQ(select({free, cut}), 0u);
  EXPECT_EQ(select({cut, free}), 0u);
}

// Breaks are weighed by the size of the tensors they break: the scenario has a
// two-dimensional operand of 100 bytes and an operand of 50, with digits
// u, hp, hq, w where u overlaps hp and hq, and hq overlaps w.
class BreakCostTest : public SelectionTest {
protected:
  BreakCostTest()
      : state(scenario({{{0}}, {{1}, {2}}, {{3}}}, {4, 4, 4, 4, 4})),
        u(digit()), hp(digit()), hq(digit()), w(digit()) {
    solution.overlap({u, hp});
    solution.overlap({u, hq});
    solution.overlap({hq, w});
    state.tensors.push_back({false, 0, 10.0, {{u}}});
    state.tensors.push_back({false, 1, 100.0, {{hp}, {hq}}});
    state.tensors.push_back({false, 2, 50.0, {{w}}});
  }

  // Labels 0 to 3 (operand 0, operand 1's two dimensions, operand 2) share
  // the given classes; the result label has a local piece.
  CanonicalString candidate(std::array<unsigned, 4> classes) {
    SmallVector<SmallVector<StringPiece>> pieces;
    for (unsigned label = 0; label < 4; ++label) {
      pieces.push_back({piece(4, classes[label])});
    }
    pieces.push_back({local(2), piece(2, 9)});
    return CanonicalString::get({0, 1, 2, 3, 4}, pieces, {});
  }

  // What each candidate breaks, each a digit of 4 costing 3/4 of its tensor:
  //   small: operand 2.                              50 * 3/4         = 37.5
  //   single: operand 1's first dimension.           100 * 3/4        = 75
  //   extra: both dimensions of operand 1.           2 * 100 * 3/4    = 150
  //   fresh: operand 1's first dimension, operand 2. 75 + 37.5        = 112.5
  CanonicalString small() { return candidate({0, 1, 2, 2}); }
  CanonicalString single() { return candidate({0, 0, 2, 3}); }
  CanonicalString extra() { return candidate({0, 0, 0, 3}); }
  CanonicalString fresh() { return candidate({0, 0, 2, 2}); }

  size_t select(ArrayRef<CanonicalString> candidates) {
    return selectString(solution, frontier(candidates),
                        incoming(solution, state), state.hood(), defaultPrimes);
  }
  SandboxScore score(const CanonicalString &candidate) {
    return scoreCandidate(solution, state.hood(), candidate, defaultPrimes);
  }

  IncrementalAxisConstraints solution;
  Scenario state;
  AxisSymbol u, hp, hq, w;
};

TEST_F(BreakCostTest, BreaksSumOverStretches) {
  EXPECT_DOUBLE_EQ(score(small()).breaks, 37.5);
  EXPECT_DOUBLE_EQ(score(single()).breaks, 75.0);
  EXPECT_DOUBLE_EQ(score(extra()).breaks, 150.0);
  EXPECT_DOUBLE_EQ(score(fresh()).breaks, 112.5);
}

// A bigger broken tensor costs more than a smaller one.
TEST_F(BreakCostTest, BiggerBrokenTensorCostsMore) {
  EXPECT_EQ(select({single(), small()}), 1u);
  EXPECT_EQ(select({small(), single()}), 0u);
}

// More broken digits on one tensor cost more.
TEST_F(BreakCostTest, MoreDigitsOnOneTensorCostMore) {
  EXPECT_EQ(select({extra(), single()}), 1u);
  EXPECT_EQ(select({single(), extra()}), 0u);
}

// Breaking a further dimension of a broken tensor costs as much as breaking
// it alone, so it can cost more than breaking a new, smaller tensor.
TEST_F(BreakCostTest, NewSmallTensorCostsLessThanAnotherDimension) {
  EXPECT_EQ(select({extra(), fresh()}), 1u);
  EXPECT_EQ(select({fresh(), extra()}), 0u);
}

// A gather's potential, from a 100-byte operand whose one dimension a
// producer holds as global digits into an operator that makes all or part of
// it local. Local edge breaks keep the two sides apart, so the operator side
// is the destination and the producer's digits the source.
class GatherPotentialTest : public SelectionTest {
protected:
  GatherPotentialTest() { solution.setLocalEdgeBreaks(true); }

  // The summed break potential of gathering a dimension the producer holds as
  // digits of `held` into the operator's pieces `opPieces` of it, against
  // `meshPrimes`.
  double gather(ArrayRef<uint64_t> held, SmallVector<StringPiece> opPieces,
                ArrayRef<uint64_t> meshPrimes) {
    uint64_t extent = 1;
    SmallVector<AxisSymbol> heldDigits;
    for (uint64_t digitExtent : held) {
      extent *= digitExtent;
      heldDigits.push_back(digit(digitExtent));
    }
    Scenario state = scenario({{{0}}}, {int64_t(extent), 4});
    state.tensors.push_back({false, 0, 100.0, {heldDigits}});
    CanonicalString candidate =
        CanonicalString::get({0, 1}, {opPieces, {piece(4, 9)}}, {});
    SandboxScore score =
        scoreCandidate(solution, state.hood(), candidate, meshPrimes);
    EXPECT_EQ(score.newLocalExtent, 0u);
    return score.breaks;
  }

  IncrementalAxisConstraints solution;
};

// A digit of 65 has no factor of 2, so no mesh of primes {2} can shard it and
// gathering it costs nothing; a digit of 64 can be split 64 ways, so
// gathering it moves 63/64 of the tensor.
TEST_F(GatherPotentialTest, UnshardableDigitIsFree) {
  EXPECT_EQ(gather({65}, {local(65)}, defaultPrimes), 0.0);
  EXPECT_DOUBLE_EQ(gather({64}, {local(64)}, defaultPrimes), 100.0 * 63 / 64);
}

// With 5 and 13 among the mesh primes, the digit of 65 can be sharded, so
// gathering it costs.
TEST_F(GatherPotentialTest, MeshPrimesDecideWhatIsShardable) {
  EXPECT_DOUBLE_EQ(gather({65}, {local(65)}, {2, 5, 13}), 100.0 * 64 / 65);
}

// Gathering two digits of 2 (3/4 of the tensor) costs more than gathering one
// (1/2), but less than twice as much.
TEST_F(GatherPotentialTest, TwoDigitsCostMoreThanOneButLessThanTwice) {
  double two = gather({2, 2}, {local(4)}, defaultPrimes);
  double one = gather({2, 2}, {local(2), piece(2, 0)}, defaultPrimes);
  EXPECT_DOUBLE_EQ(two, 75.0);
  EXPECT_DOUBLE_EQ(one, 50.0);
  EXPECT_GT(two, one);
  EXPECT_LT(two, 2 * one);
}

// A break whose source mixes a local and a global digit: the operator's
// result is a local 2 over a class of 4 that its operand ties to a global
// digit g4, and the result's consumer holds a global digit of 8 that overlaps
// g4. With local edge breaks, the local 2 and the class both conflict with the
// 8 (Local, then Overlap), in one stretch whose source is [L2, g4].
class MixedSourceTest : public SelectionTest {
protected:
  MixedSourceTest()
      : state(scenario({{{0}}}, {4, 8})), held(digit(4)), consumed(digit(8)) {
    solution.setLocalEdgeBreaks(true);
    solution.overlap({held, consumed});
    state.tensors.push_back({false, 0, 10.0, {{held}}});
    state.tensors.push_back({true, 0, 100.0, {{consumed}}});
  }

  IncrementalAxisConstraints solution;
  Scenario state;
  AxisSymbol held, consumed;
};

// Only the source's global digit can hold mesh atoms, so the break moves 3/4
// of the 100-byte result, not 7/8 as if the local 2 were shardable too.
TEST_F(MixedSourceTest, LocalSourceDigitHoldsNoMeshAtoms) {
  CanonicalString candidate = CanonicalString::get(
      {0, 1}, {{piece(4, 0)}, {local(2), piece(4, 0)}}, {});
  SandboxScore score =
      scoreCandidate(solution, state.hood(), candidate, defaultPrimes);
  EXPECT_EQ(score.newLocalExtent, 0u);
  EXPECT_DOUBLE_EQ(score.breaks, 75.0);
}

// A neighbourhood with a string that dominates what the neighbours say: one
// operand bound to a global digit and a result bound to nothing.
class DominanceTest : public SelectionTest {
protected:
  DominanceTest() : state(scenario({{{0}}}, {4, 4})), global(digit()) {
    state.tensors.push_back({false, 0, 10.0, {{global}}});
  }

  IncrementalAxisConstraints solution;
  Scenario state;
  AxisSymbol global;
};

// The first string that dominates is taken without scoring: an earlier string
// that puts a local piece on the unbound result admits less than the
// neighbours do, yet costs nothing in the sandbox, so scoring alone would
// take it.
TEST_F(DominanceTest, FirstDominatingStringIsTakenWithoutScoring) {
  CanonicalString localResult = CanonicalString::get(
      {0, 1}, {{piece(4, 0)}, {local(2), piece(2, 1)}}, {});
  CanonicalString freeResult =
      CanonicalString::get({0, 1}, {{piece(4, 0)}, {piece(4, 1)}}, {});
  CanonicalString what = incoming(solution, state);
  ASSERT_FALSE(StringDomain::dominates(localResult, what));
  ASSERT_TRUE(StringDomain::dominates(freeResult, what));
  SandboxScore localScore =
      scoreCandidate(solution, state.hood(), localResult, defaultPrimes);
  SandboxScore freeScore =
      scoreCandidate(solution, state.hood(), freeResult, defaultPrimes);
  ASSERT_FALSE(freeScore < localScore);
  ASSERT_FALSE(localScore < freeScore);

  std::vector<ParetoEntry> entries = frontier({localResult, freeResult});
  EXPECT_EQ(selectString(solution, entries, what, state.hood(), defaultPrimes),
            1u);
}

// Localizing three digits of 2 (a product of 8) is costlier than localizing one
// digit of 7, though their extents sum to less: the cost is the extent of the
// distinct roots localized, counted once.
class LocalExtentTest : public SelectionTest {
protected:
  LocalExtentTest()
      : state(scenario({{{0}}, {{1}}}, {8, 7, 4})),
        small{digit(2), digit(2), digit(2)}, prime(digit(7)) {
    state.tensors.push_back({false, 0, 10.0, {{small[0], small[1], small[2]}}});
    state.tensors.push_back({false, 1, 10.0, {{prime}}});
  }

  // Labels 0 and 1 are one local piece or one class piece; the result label
  // has a local piece.
  CanonicalString localOn(unsigned label) {
    SmallVector<SmallVector<StringPiece>> pieces = {
        {label == 0 ? local(8) : piece(8, 0)},
        {label == 1 ? local(7) : piece(7, 1)},
        {local(2), piece(2, 9)}};
    return CanonicalString::get({0, 1, 2}, pieces, {});
  }

  IncrementalAxisConstraints solution;
  Scenario state;
  AxisSymbol small[3];
  AxisSymbol prime;
};

TEST_F(LocalExtentTest, ExtentIsTheProductOfDistinctRoots) {
  CanonicalString threeDigits = localOn(0);
  CanonicalString oneDigit = localOn(1);
  EXPECT_EQ(scoreCandidate(solution, state.hood(), threeDigits, defaultPrimes)
                .newLocalExtent,
            8u);
  EXPECT_EQ(scoreCandidate(solution, state.hood(), oneDigit, defaultPrimes)
                .newLocalExtent,
            7u);
  EXPECT_EQ(selectString(solution, frontier({threeDigits, oneDigit}),
                         incoming(solution, state), state.hood(),
                         defaultPrimes),
            1u);
}

// A merge that drops a global class (a neighbour's extent-1 digit meets an
// operator axis with no symbols) also drops the overlaps it had. Overlaps the
// candidate adds are counted against those that held before, so dropping one
// is not a negative count.
class DroppedClassTest : public SelectionTest {
protected:
  DroppedClassTest()
      : state(scenario({{{0}}, {{1}}}, {1, 4, 4})), unit(digit(1)),
        global(digit(4)) {
    solution.overlap({unit, global});
    state.tensors.push_back({false, 0, 10.0, {{unit}}});
    state.tensors.push_back({false, 1, 10.0, {{global}}});
  }

  IncrementalAxisConstraints solution;
  Scenario state;
  AxisSymbol unit, global;
};

TEST_F(DroppedClassTest, DroppedOverlapIsNotNegative) {
  // Label 0 has extent 1, so no pieces.
  SmallVector<SmallVector<StringPiece>> pieces = {
      {}, {piece(4, 0)}, {local(2), piece(2, 1)}};
  CanonicalString candidate = CanonicalString::get({0, 1, 2}, pieces, {});
  SandboxScore score =
      scoreCandidate(solution, state.hood(), candidate, defaultPrimes);
  EXPECT_EQ(score.addedOverlaps, 0u);
}

} // namespace
} // namespace mlir::enzyme::distributed
