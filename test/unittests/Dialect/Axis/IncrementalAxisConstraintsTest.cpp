// Unit tests for IncrementalAxisConstraints: the string meets and their
// no-localize variants, the read-only conflict check, and the digit-level
// factor, merge and overlap operations.

#include "src/enzyme_ad/jax/Dialect/Axis/IncrementalAxisConstraints.h"

#include "llvm/ADT/SmallVectorExtras.h"
#include "gtest/gtest.h"

namespace mlir::enzyme::axis {
namespace {

using MergeConflict = IncrementalAxisConstraints::MergeConflict;
using Symbols = llvm::SmallVector<AxisSymbol>;

bool sameRoots(IncrementalAxisConstraints &constraints,
               llvm::ArrayRef<AxisSymbol> a, llvm::ArrayRef<AxisSymbol> b) {
  return constraints.resolve(a) == constraints.resolve(b);
}

llvm::SmallVector<uint64_t> rootExtents(IncrementalAxisConstraints &constraints,
                                        llvm::ArrayRef<AxisSymbol> symbols) {
  return llvm::map_to_vector(constraints.resolve(symbols),
                             [](AxisSymbol root) { return root.getExtent(); });
}

bool overlaps(IncrementalAxisConstraints &constraints, AxisSymbol a,
              AxisSymbol b) {
  return constraints.overlapping(a).contains(constraints.resolve(b).front());
}

// Overlapping symbols met together stay apart, and both are local.
TEST(IncrementalAxisConstraintsTest, MeetOverlapLocalizesUnmerged) {
  IncrementalAxisConstraints constraints;
  AxisSymbol a = AxisSymbol::create(4), c = AxisSymbol::create(4);
  constraints.overlap({a, c});
  constraints.meet({a}, {c});
  EXPECT_FALSE(sameRoots(constraints, {a}, {c}));
  EXPECT_TRUE(constraints.isLocal(a));
  EXPECT_TRUE(constraints.isLocal(c));
}

// Overlapping digits stay unmerged and local: in [a, b] against [c, d] with
// every symbol overlapping across, all four symbols are left whole.
TEST(IncrementalAxisConstraintsTest, MeetOverlapRunLocalizesUnmerged) {
  IncrementalAxisConstraints constraints;
  AxisSymbol a = AxisSymbol::create(2), b = AxisSymbol::create(3);
  AxisSymbol c = AxisSymbol::create(2), d = AxisSymbol::create(3);
  constraints.overlap({a, b, c, d});
  constraints.meet({a, b}, {c, d});
  for (AxisSymbol sym : {a, b, c, d}) {
    EXPECT_EQ(constraints.resolve(sym), Symbols{sym});
    EXPECT_TRUE(constraints.isLocal(sym));
  }
}

// 2*3 against 3*2 has no common refinement: all four symbols become L.
TEST(IncrementalAxisConstraintsTest, MeetUnalignedLocalizes) {
  IncrementalAxisConstraints constraints;
  AxisSymbol a = AxisSymbol::create(2), b = AxisSymbol::create(3);
  AxisSymbol c = AxisSymbol::create(3), d = AxisSymbol::create(2);
  constraints.meet({a, b}, {c, d});
  for (AxisSymbol sym : {a, b, c, d}) {
    EXPECT_TRUE(constraints.isLocal(sym));
    EXPECT_EQ(constraints.resolve(sym), Symbols{sym});
  }
}

// 4*2 against 2*4 refines to 2*2*2 on both sides, and every piece merges.
TEST(IncrementalAxisConstraintsTest, MeetMergesCommonRefinement) {
  IncrementalAxisConstraints constraints;
  AxisSymbol a = AxisSymbol::create(4), b = AxisSymbol::create(2);
  AxisSymbol c = AxisSymbol::create(2), d = AxisSymbol::create(4);
  constraints.meet({a, b}, {c, d});
  Symbols roots = constraints.resolve({a, b});
  EXPECT_EQ(roots.size(), 3u);
  EXPECT_EQ(roots, constraints.resolve({c, d}));
  for (AxisSymbol root : roots)
    EXPECT_FALSE(constraints.isLocal(root));
}

// conflicts() reports what meet() lowers to L, without splitting anything:
// [4, 2, 3] against [2, 2, 3, 2] aligns 4 with 2*2 and leaves the minor 2*3
// against 3*2 unaligned.
TEST(IncrementalAxisConstraintsTest, ConflictsAgreesWithMeetAndSplitsNothing) {
  IncrementalAxisConstraints constraints;
  AxisSymbol g = AxisSymbol::create(4), a = AxisSymbol::create(2),
             b = AxisSymbol::create(3);
  AxisSymbol h = AxisSymbol::create(2), k = AxisSymbol::create(2),
             c = AxisSymbol::create(3), d = AxisSymbol::create(2);

  auto ranges = constraints.conflicts({g, a, b}, {h, k, c, d});
  ASSERT_EQ(ranges.size(), 1u);
  EXPECT_EQ(ranges[0].stride, 1u);
  EXPECT_EQ(ranges[0].extent, 6u);
  EXPECT_EQ(ranges[0].conflict, MergeConflict::Unaligned);
  for (AxisSymbol sym : {g, a, b, h, k, c, d}) {
    EXPECT_EQ(constraints.resolve(sym), Symbols{sym});
    EXPECT_FALSE(constraints.isLocal(sym));
  }

  constraints.meet({g, a, b}, {h, k, c, d});
  EXPECT_TRUE(sameRoots(constraints, {g}, {h, k}));
  EXPECT_FALSE(constraints.isLocal(g));
  for (AxisSymbol sym : {a, b, c, d})
    EXPECT_TRUE(constraints.isLocal(sym));
}

// A shared symbol at different positions on the two sides is an order
// conflict over the digits it covers on either side.
TEST(IncrementalAxisConstraintsTest, ConflictsReportsOrder) {
  IncrementalAxisConstraints constraints;
  AxisSymbol a = AxisSymbol::create(2), b = AxisSymbol::create(2);
  auto ranges = constraints.conflicts({a, b}, {b, a});
  ASSERT_EQ(ranges.size(), 1u);
  EXPECT_EQ(ranges[0].stride, 1u);
  EXPECT_EQ(ranges[0].extent, 4u);
  EXPECT_EQ(ranges[0].conflict, MergeConflict::Order);

  // Also when the misplaced symbol shares no piece with anything: [s, x]
  // against [y, s] with s of 2, x and y of 3.
  AxisSymbol s = AxisSymbol::create(2), x = AxisSymbol::create(3),
             y = AxisSymbol::create(3);
  ranges = constraints.conflicts({s, x}, {y, s});
  ASSERT_EQ(ranges.size(), 1u);
  EXPECT_EQ(ranges[0].extent, 6u);
  EXPECT_EQ(ranges[0].conflict, MergeConflict::Order);
}

// An order conflict covers only the misplaced symbols: in [g, a, b] against
// [h, b, a], g and h still merge, and a and b become L.
TEST(IncrementalAxisConstraintsTest, OrderConflictLeavesTheRestMerging) {
  IncrementalAxisConstraints constraints;
  AxisSymbol g = AxisSymbol::create(4), h = AxisSymbol::create(4),
             a = AxisSymbol::create(2), b = AxisSymbol::create(2);
  constraints.meet({g, a, b}, {h, b, a});
  EXPECT_TRUE(sameRoots(constraints, {g}, {h}));
  EXPECT_FALSE(constraints.isLocal(g));
  for (AxisSymbol sym : {a, b}) {
    EXPECT_EQ(constraints.resolve(sym), Symbols{sym});
    EXPECT_TRUE(constraints.isLocal(sym));
  }
}

// Extent-1 symbols are no digits, so shared ones in opposite orders conflict
// with nothing.
TEST(IncrementalAxisConstraintsTest, ExtentOneSharedSymbolsOutOfOrder) {
  IncrementalAxisConstraints constraints;
  AxisSymbol a = AxisSymbol::create(2), s = AxisSymbol::create(5),
             u = AxisSymbol::create(1), v = AxisSymbol::create(1),
             b = AxisSymbol::create(3);
  AxisSymbol c = AxisSymbol::create(2), d = AxisSymbol::create(3);
  EXPECT_TRUE(constraints.conflicts({a, s, u, v, b}, {c, s, v, u, d}).empty());

  constraints.partialMeetNoLocalize({a, s, u, v, b}, {c, s, v, u, d});
  EXPECT_TRUE(sameRoots(constraints, {a}, {c}));
  EXPECT_TRUE(sameRoots(constraints, {b}, {d}));
}

// A meet keeps whatever piece a digit of each side contains, however the
// rest aligns: in [2, 2, 3, 3] against [3, 12], the minor 3 merges and only
// the major 12 is L.
TEST(IncrementalAxisConstraintsTest, MeetKeepsSharedPieceInsideUnalignedRest) {
  IncrementalAxisConstraints constraints;
  AxisSymbol p = AxisSymbol::create(2), q = AxisSymbol::create(2),
             r = AxisSymbol::create(3), t = AxisSymbol::create(3);
  AxisSymbol x = AxisSymbol::create(3), y = AxisSymbol::create(12);
  constraints.overlap({p, q});
  constraints.overlap({r, t});
  constraints.meet({p, q, r, t}, {x, y});
  EXPECT_EQ(rootExtents(constraints, {y}), (llvm::SmallVector<uint64_t>{4, 3}));
  Symbols yPieces = constraints.resolve(y);
  EXPECT_EQ(yPieces[1], constraints.resolve(t).front());
  EXPECT_FALSE(constraints.isLocal(t));
  EXPECT_TRUE(constraints.isLocal(yPieces[0]));
  for (AxisSymbol sym : {p, q, r, x})
    EXPECT_TRUE(constraints.isLocal(sym));
}

// A shared piece needs a border on each side: in [2, 6] against [3, 4], only
// the minor 2 is in a digit of each side, and the 6 above it is L.
TEST(IncrementalAxisConstraintsTest, MeetCutsAtBordersBothSidesReach) {
  IncrementalAxisConstraints constraints;
  AxisSymbol a = AxisSymbol::create(2), b = AxisSymbol::create(6);
  AxisSymbol c = AxisSymbol::create(3), d = AxisSymbol::create(4);
  auto ranges = constraints.conflicts({a, b}, {c, d});
  ASSERT_EQ(ranges.size(), 1u);
  EXPECT_EQ(ranges[0].stride, 2u);
  EXPECT_EQ(ranges[0].extent, 6u);
  EXPECT_EQ(ranges[0].conflict, MergeConflict::Unaligned);

  constraints.meet({a, b}, {c, d});
  EXPECT_EQ(rootExtents(constraints, {a, b}),
            (llvm::SmallVector<uint64_t>{2, 3, 2}));
  EXPECT_EQ(rootExtents(constraints, {c, d}),
            (llvm::SmallVector<uint64_t>{3, 2, 2}));
  EXPECT_EQ(constraints.resolve(b).back(), constraints.resolve(d).back());
  EXPECT_FALSE(constraints.isLocal(constraints.resolve(b).back()));
  for (AxisSymbol sym : {a, c})
    EXPECT_TRUE(constraints.isLocal(sym));
  EXPECT_TRUE(constraints.isLocal(constraints.resolve(b).front()));
  EXPECT_TRUE(constraints.isLocal(constraints.resolve(d).front()));
}

// Pieces separated by a stretch that can't merge: 4*9 against 6*6 shares a 2
// at the top and a 3 at the bottom, with 6 L between them.
TEST(IncrementalAxisConstraintsTest, MeetMergesPiecesAroundAnUnalignedMiddle) {
  IncrementalAxisConstraints constraints;
  AxisSymbol g = AxisSymbol::create(4), h = AxisSymbol::create(9);
  AxisSymbol p = AxisSymbol::create(6), q = AxisSymbol::create(6);
  auto ranges = constraints.conflicts({g, h}, {p, q});
  ASSERT_EQ(ranges.size(), 1u);
  EXPECT_EQ(ranges[0].stride, 3u);
  EXPECT_EQ(ranges[0].extent, 6u);

  constraints.meet({g, h}, {p, q});
  Symbols lhs = constraints.resolve({g, h}), rhs = constraints.resolve({p, q});
  EXPECT_EQ(rootExtents(constraints, {g, h}),
            (llvm::SmallVector<uint64_t>{2, 2, 3, 3}));
  EXPECT_EQ(rootExtents(constraints, {p, q}),
            (llvm::SmallVector<uint64_t>{2, 3, 2, 3}));
  EXPECT_EQ(lhs.front(), rhs.front());
  EXPECT_EQ(lhs.back(), rhs.back());
  EXPECT_FALSE(constraints.isLocal(lhs.front()));
  EXPECT_FALSE(constraints.isLocal(lhs.back()));
  for (AxisSymbol middle : {lhs[1], lhs[2], rhs[1], rhs[2]})
    EXPECT_TRUE(constraints.isLocal(middle));
}

// The plan describes the cut without making it: with a overlapping d, [a]
// against [c, d] plans a's major 2 against c and its minor 3, in overlap,
// against d. Applying the plan then cuts a.
TEST(IncrementalAxisConstraintsTest, PlanMeetChangesNothingUntilApplied) {
  IncrementalAxisConstraints constraints;
  AxisSymbol a = AxisSymbol::create(6);
  AxisSymbol c = AxisSymbol::create(2), d = AxisSymbol::create(3);
  constraints.overlap({a, d});
  IncrementalAxisConstraints::MeetPlan plan = constraints.planMeet({a}, {c, d});
  ASSERT_EQ(plan.stretches.size(), 2u);
  EXPECT_EQ(plan.stretches[0].conflict, MergeConflict::None);
  ASSERT_EQ(plan.stretches[0].lhs.size(), 1u);
  EXPECT_EQ(plan.stretches[0].lhs[0].extent, 2u);
  EXPECT_EQ(plan.stretches[0].lhs[0].stride, 3u);
  EXPECT_EQ(plan.stretches[1].conflict, MergeConflict::Overlap);
  EXPECT_EQ(constraints.resolve(a), Symbols{a});

  constraints.applyMeet(plan, /*localizeConflicts=*/true);
  Symbols pieces = constraints.resolve(a);
  ASSERT_EQ(pieces.size(), 2u);
  EXPECT_EQ(pieces[0], constraints.resolve(c).front());
  EXPECT_TRUE(constraints.isLocal(pieces[1]));
  EXPECT_TRUE(constraints.isLocal(d));
}

// Meets of three strings agree in either order. With L marking local digits,
// a = [L3, 3, L2, 2], b = [2, 3, 6] with 6 overlapping the others, and
// c = [L9, 4] leave only the minor 2 shardable, below an L of 18.
TEST(IncrementalAxisConstraintsTest, MeetIsAssociative) {
  auto meetAll = [](bool leftFirst) {
    IncrementalAxisConstraints constraints;
    AxisSymbol a1 = AxisSymbol::create(3), a2 = AxisSymbol::create(3),
               a3 = AxisSymbol::create(2), a4 = AxisSymbol::create(2);
    AxisSymbol b1 = AxisSymbol::create(2), b2 = AxisSymbol::create(3),
               b3 = AxisSymbol::create(6);
    AxisSymbol c1 = AxisSymbol::create(9), c2 = AxisSymbol::create(4);
    constraints.localize({a1, a3, c1});
    constraints.overlap({b1, b3});
    constraints.overlap({b2, b3});
    Symbols a = {a1, a2, a3, a4}, b = {b1, b2, b3}, c = {c1, c2};
    if (leftFirst) {
      constraints.meet(a, b);
      constraints.meet(a, c);
    } else {
      constraints.meet(b, c);
      constraints.meet(a, b);
    }
    uint64_t localExtent = 1;
    Symbols roots = constraints.resolve(a);
    for (AxisSymbol root : llvm::ArrayRef(roots).drop_back()) {
      EXPECT_TRUE(constraints.isLocal(root));
      localExtent *= root.getExtent();
    }
    EXPECT_EQ(localExtent, 18u);
    EXPECT_EQ(roots.back().getExtent(), 2u);
    EXPECT_FALSE(constraints.isLocal(roots.back()));
    EXPECT_EQ(constraints.resolve(c).back(), roots.back());
  };
  meetAll(/*leftFirst=*/true);
  meetAll(/*leftFirst=*/false);
}

// An input's factoring survives the meet, and no cut is added beyond it:
// [12] against [4, 3] is [4, 3], and [2, 6] against [6, 2] is [2, 3, 2].
TEST(IncrementalAxisConstraintsTest, MeetKeepsTheFinerFactoringOnly) {
  IncrementalAxisConstraints constraints;
  AxisSymbol x = AxisSymbol::create(12);
  AxisSymbol p = AxisSymbol::create(4), q = AxisSymbol::create(3);
  constraints.meet({x}, {p, q});
  EXPECT_TRUE(sameRoots(constraints, {x}, {p, q}));

  AxisSymbol a = AxisSymbol::create(2), b = AxisSymbol::create(6);
  AxisSymbol c = AxisSymbol::create(6), d = AxisSymbol::create(2);
  constraints.meet({a, b}, {c, d});
  EXPECT_TRUE(sameRoots(constraints, {a, b}, {c, d}));
  EXPECT_EQ(rootExtents(constraints, {a, b}),
            (llvm::SmallVector<uint64_t>{2, 3, 2}));
  for (AxisSymbol root : constraints.resolve({a, b}))
    EXPECT_FALSE(constraints.isLocal(root));
}

// The partial meet leaves conflicting stretches apart without localizing
// them, and merges the conflict-free ones.
TEST(IncrementalAxisConstraintsTest, PartialMeetSkipsConflicts) {
  IncrementalAxisConstraints constraints;
  AxisSymbol a = AxisSymbol::create(2), b = AxisSymbol::create(3);
  AxisSymbol c = AxisSymbol::create(3), d = AxisSymbol::create(2);
  constraints.partialMeetNoLocalize({a, b}, {c, d});
  for (AxisSymbol sym : {a, b, c, d}) {
    EXPECT_FALSE(constraints.isLocal(sym));
    EXPECT_EQ(constraints.resolve(sym), Symbols{sym});
  }

  AxisSymbol e = AxisSymbol::create(4), f = AxisSymbol::create(4);
  constraints.partialMeetNoLocalize({e}, {f});
  EXPECT_TRUE(sameRoots(constraints, {e}, {f}));
}

// Without local edge breaks, a local digit merges with a global one and the
// whole class becomes local.
TEST(IncrementalAxisConstraintsTest, PartialMeetSpreadsLocalByDefault) {
  IncrementalAxisConstraints constraints;
  AxisSymbol local = AxisSymbol::create(4), global = AxisSymbol::create(4);
  constraints.localize({local});
  constraints.partialMeetNoLocalize({global}, {local});
  EXPECT_TRUE(sameRoots(constraints, {local}, {global}));
  EXPECT_TRUE(constraints.isLocal(global));
}

// With local edge breaks, a local piece against a global one is a Local
// conflict: the partial meet keeps both apart and the global one shardable,
// while the rest of the dimension still merges. In [g] against [l, h] with l
// local, l's 2 digits break and h merges with the minor half of g.
TEST(IncrementalAxisConstraintsTest, LocalEdgeBreakKeepsLocalApart) {
  IncrementalAxisConstraints constraints;
  constraints.setLocalEdgeBreaks(true);
  AxisSymbol g = AxisSymbol::create(4), l = AxisSymbol::create(2),
             h = AxisSymbol::create(2);
  constraints.localize({l});

  auto ranges = constraints.conflicts({g}, {l, h});
  ASSERT_EQ(ranges.size(), 1u);
  EXPECT_EQ(ranges[0].stride, 2u);
  EXPECT_EQ(ranges[0].extent, 2u);
  EXPECT_EQ(ranges[0].conflict, MergeConflict::Local);

  constraints.partialMeetNoLocalize({g}, {l, h});
  Symbols pieces = constraints.resolve(g);
  ASSERT_EQ(pieces.size(), 2u);
  EXPECT_FALSE(sameRoots(constraints, {pieces[0]}, {l}));
  EXPECT_FALSE(constraints.isLocal(pieces[0]));
  EXPECT_TRUE(constraints.isLocal(l));
  EXPECT_TRUE(sameRoots(constraints, {pieces[1]}, {h}));
}

// Local edge breaks only separate a local piece from a global one: two local
// pieces still merge, and a meet that localizes conflicts localizes the
// global side, unmerged.
TEST(IncrementalAxisConstraintsTest, LocalEdgeBreakOnlySeparatesMixedPieces) {
  IncrementalAxisConstraints constraints;
  constraints.setLocalEdgeBreaks(true);
  AxisSymbol a = AxisSymbol::create(4), b = AxisSymbol::create(4);
  constraints.localize({a, b});
  constraints.partialMeetNoLocalize({a}, {b});
  EXPECT_TRUE(sameRoots(constraints, {a}, {b}));

  AxisSymbol local = AxisSymbol::create(4), global = AxisSymbol::create(4);
  constraints.localize({local});
  constraints.meet({global}, {local});
  EXPECT_FALSE(sameRoots(constraints, {local}, {global}));
  EXPECT_TRUE(constraints.isLocal(global));
}

// A meet that opts out of local edge breaks merges a local piece with a
// global one as without them.
TEST(IncrementalAxisConstraintsTest, PartialMeetCanSkipLocalEdgeBreaks) {
  IncrementalAxisConstraints constraints;
  constraints.setLocalEdgeBreaks(true);
  AxisSymbol local = AxisSymbol::create(4), global = AxisSymbol::create(4);
  constraints.localize({local});
  constraints.partialMeetNoLocalize({global}, {local},
                                    /*applyLocalEdgeBreaks=*/false);
  EXPECT_TRUE(sameRoots(constraints, {local}, {global}));
  EXPECT_TRUE(constraints.isLocal(global));
}

// An extent-1 symbol merged with a digitless dimension factors into nothing.
TEST(IncrementalAxisConstraintsTest,
     PartialMeetWithEmptyStringDropsExtentOneSymbol) {
  IncrementalAxisConstraints constraints;
  AxisSymbol j = AxisSymbol::create(1);
  constraints.partialMeetNoLocalize({j}, {});
  EXPECT_TRUE(constraints.resolve(j).empty());
}

// An overlap conflict covers only its own pair: around a shared symbol, a
// overlapping c stays apart while b~d merges.
TEST(IncrementalAxisConstraintsTest, PartialMeetOverlapRejectsOnlyItsPair) {
  IncrementalAxisConstraints constraints;
  AxisSymbol a = AxisSymbol::create(2), s = AxisSymbol::create(3),
             b = AxisSymbol::create(5);
  AxisSymbol c = AxisSymbol::create(2), d = AxisSymbol::create(5);
  constraints.overlap({a, c});
  constraints.partialMeetNoLocalize({a, s, b}, {c, s, d});
  EXPECT_FALSE(sameRoots(constraints, {a}, {c}));
  EXPECT_TRUE(sameRoots(constraints, {b}, {d}));
}

// An overlap between symbols of different shared pieces is no conflict: with
// a overlapping d, the pieces a~c and b~d are each clean and both merge.
TEST(IncrementalAxisConstraintsTest, OverlapOutsideAlignedPiecesMerges) {
  IncrementalAxisConstraints constraints;
  AxisSymbol a = AxisSymbol::create(2), b = AxisSymbol::create(3);
  AxisSymbol c = AxisSymbol::create(2), d = AxisSymbol::create(3);
  constraints.overlap({a, d});
  EXPECT_TRUE(constraints.conflicts({a, b}, {c, d}).empty());
  constraints.partialMeetNoLocalize({a, b}, {c, d});
  EXPECT_TRUE(sameRoots(constraints, {a}, {c}));
  EXPECT_TRUE(sameRoots(constraints, {b}, {d}));
}

// A single symbol against an overlapping counterpart is split so that the
// clean piece still merges: with a overlapping d, a's major piece merges with
// c and only the minor stretch, against d, conflicts.
TEST(IncrementalAxisConstraintsTest, OverlapSplitsOffCleanPieces) {
  IncrementalAxisConstraints constraints;
  AxisSymbol a = AxisSymbol::create(6);
  AxisSymbol c = AxisSymbol::create(2), d = AxisSymbol::create(3);
  constraints.overlap({a, d});
  auto ranges = constraints.conflicts({a}, {c, d});
  ASSERT_EQ(ranges.size(), 1u);
  EXPECT_EQ(ranges[0].stride, 1u);
  EXPECT_EQ(ranges[0].extent, 3u);
  EXPECT_EQ(ranges[0].conflict, MergeConflict::Overlap);

  constraints.partialMeetNoLocalize({a}, {c, d});
  Symbols pieces = constraints.resolve(a);
  ASSERT_EQ(pieces.size(), 2u);
  EXPECT_EQ(pieces[0], constraints.resolve(c).front());
  EXPECT_FALSE(pieces[1] == constraints.resolve(d).front());
  for (AxisSymbol sym : {a, c, d})
    EXPECT_FALSE(constraints.isLocal(sym));
}

// Adjacent conflicting pieces form one stretch: a symbol whose every piece
// conflicts stays whole.
TEST(IncrementalAxisConstraintsTest, ConflictingPiecesCoalesce) {
  IncrementalAxisConstraints constraints;
  AxisSymbol a = AxisSymbol::create(16);
  AxisSymbol c = AxisSymbol::create(4), d = AxisSymbol::create(4);
  constraints.overlap({a, c, d});
  auto ranges = constraints.conflicts({a}, {c, d});
  ASSERT_EQ(ranges.size(), 1u);
  EXPECT_EQ(ranges[0].stride, 1u);
  EXPECT_EQ(ranges[0].extent, 16u);
  EXPECT_EQ(ranges[0].conflict, MergeConflict::Overlap);

  constraints.partialMeetNoLocalize({a}, {c, d});
  EXPECT_EQ(constraints.resolve(a), Symbols{a});
}

// An extent-1 symbol that only one side holds is no digit: it factors into
// nothing and the rest merges.
TEST(IncrementalAxisConstraintsTest, UnsharedExtentOneSymbolDrops) {
  IncrementalAxisConstraints constraints;
  AxisSymbol j = AxisSymbol::create(1), x = AxisSymbol::create(4);
  AxisSymbol y = AxisSymbol::create(4);
  constraints.partialMeetNoLocalize({j, x}, {y});
  EXPECT_TRUE(constraints.resolve(j).empty());
  EXPECT_TRUE(sameRoots(constraints, {x}, {y}));
}

// meetSymbols() on two overlapping roots makes one local class.
TEST(IncrementalAxisConstraintsTest, MeetSymbolsOverlappingIsLocal) {
  IncrementalAxisConstraints constraints;
  AxisSymbol a = AxisSymbol::create(4), b = AxisSymbol::create(4);
  constraints.overlap({a, b});
  constraints.meetSymbols(a, b);
  EXPECT_TRUE(sameRoots(constraints, {a}, {b}));
  EXPECT_TRUE(constraints.isLocal(a));
}

// Pieces of a split symbol overlap each other, so a later merge can't
// identify two digits of one axis.
TEST(IncrementalAxisConstraintsTest, SplitPiecesOverlapSiblings) {
  IncrementalAxisConstraints constraints;
  AxisSymbol a = AxisSymbol::create(4), b = AxisSymbol::create(2);
  AxisSymbol c = AxisSymbol::create(2), d = AxisSymbol::create(4);
  constraints.meet({a, b}, {c, d});
  Symbols pieces = constraints.resolve(a);
  ASSERT_EQ(pieces.size(), 2u);
  EXPECT_TRUE(overlaps(constraints, pieces[0], pieces[1]));
  EXPECT_TRUE(overlaps(constraints, pieces[1], pieces[0]));

  // Factoring a symbol onto existing symbols makes those siblings too.
  AxisSymbol x = AxisSymbol::create(6), p = AxisSymbol::create(2),
             q = AxisSymbol::create(3);
  constraints.meet({x}, {p, q});
  EXPECT_TRUE(overlaps(constraints, p, q));
  EXPECT_TRUE(overlaps(constraints, q, p));
}

// A split symbol's pieces inherit its overlaps, readable from either side.
TEST(IncrementalAxisConstraintsTest, SplitOverlapsReadBackSymmetrically) {
  IncrementalAxisConstraints constraints;
  AxisSymbol a = AxisSymbol::create(4), b = AxisSymbol::create(2);
  AxisSymbol c = AxisSymbol::create(2), d = AxisSymbol::create(4);
  AxisSymbol x = AxisSymbol::create(8);
  constraints.overlap({a, x});
  constraints.meet({a, b}, {c, d});
  for (AxisSymbol piece : constraints.resolve(a)) {
    EXPECT_TRUE(overlaps(constraints, piece, x));
    EXPECT_TRUE(overlaps(constraints, x, piece));
  }
}

// checkMeetNoLocalize succeeds exactly when conflicts() is empty, and splits
// nothing either way.
TEST(IncrementalAxisConstraintsTest, CheckMeetNoLocalizeAgreesWithConflicts) {
  IncrementalAxisConstraints constraints;
  AxisSymbol a = AxisSymbol::create(4), b = AxisSymbol::create(2);
  AxisSymbol c = AxisSymbol::create(2), d = AxisSymbol::create(4);
  EXPECT_TRUE(constraints.conflicts({a, b}, {c, d}).empty());
  EXPECT_TRUE(succeeded(constraints.checkMeetNoLocalize({a, b}, {c, d})));

  AxisSymbol e = AxisSymbol::create(2), f = AxisSymbol::create(3);
  AxisSymbol g = AxisSymbol::create(3), h = AxisSymbol::create(2);
  EXPECT_FALSE(constraints.conflicts({e, f}, {g, h}).empty());
  EXPECT_TRUE(failed(constraints.checkMeetNoLocalize({e, f}, {g, h})));

  for (AxisSymbol sym : {a, b, c, d, e, f, g, h}) {
    EXPECT_EQ(constraints.resolve(sym), Symbols{sym});
    EXPECT_FALSE(constraints.isLocal(sym));
  }
}

// On a conflict the strict meet changes nothing, not even the conflict-free
// stretch that the partial meet would merge.
TEST(IncrementalAxisConstraintsTest, StrictMeetChangesNothingOnConflict) {
  IncrementalAxisConstraints constraints;
  AxisSymbol g = AxisSymbol::create(4), a = AxisSymbol::create(2),
             b = AxisSymbol::create(3);
  AxisSymbol h = AxisSymbol::create(2), k = AxisSymbol::create(2),
             c = AxisSymbol::create(3), d = AxisSymbol::create(2);
  EXPECT_TRUE(
      failed(constraints.strictMeetNoLocalize({g, a, b}, {h, k, c, d})));
  for (AxisSymbol sym : {g, a, b, h, k, c, d}) {
    EXPECT_EQ(constraints.resolve(sym), Symbols{sym});
    EXPECT_FALSE(constraints.isLocal(sym));
  }
}

// Without conflicts the strict meet is the meet: the same symbols met both
// ways resolve to roots of the same extents, shared across the two sides, and
// none is local.
TEST(IncrementalAxisConstraintsTest, StrictMeetEqualsMeetWithoutConflicts) {
  AxisSymbol a = AxisSymbol::create(4), b = AxisSymbol::create(2);
  AxisSymbol c = AxisSymbol::create(2), d = AxisSymbol::create(4);
  IncrementalAxisConstraints viaMeet, viaStrict;
  viaMeet.meet({a, b}, {c, d});
  EXPECT_TRUE(succeeded(viaStrict.strictMeetNoLocalize({a, b}, {c, d})));
  for (IncrementalAxisConstraints *constraints : {&viaMeet, &viaStrict}) {
    EXPECT_TRUE(sameRoots(*constraints, {a, b}, {c, d}));
    for (AxisSymbol root : constraints->resolve({a, b}))
      EXPECT_FALSE(constraints->isLocal(root));
  }
  EXPECT_EQ(rootExtents(viaStrict, {a, b}), rootExtents(viaMeet, {a, b}));
}

// factor() splits a symbol into pieces of the given extents, which inherit
// its overlaps and overlap each other.
TEST(IncrementalAxisConstraintsTest,
     FactorPiecesInheritOverlapsAndOverlapEachOther) {
  IncrementalAxisConstraints constraints;
  AxisSymbol a = AxisSymbol::create(6), x = AxisSymbol::create(6);
  constraints.overlap({a, x});
  Symbols pieces = constraints.factor(a, {2, 3});
  ASSERT_EQ(pieces.size(), 2u);
  EXPECT_EQ(pieces[0].getExtent(), 2u);
  EXPECT_EQ(pieces[1].getExtent(), 3u);
  EXPECT_EQ(constraints.resolve(a), pieces);
  EXPECT_TRUE(overlaps(constraints, pieces[0], pieces[1]));
  EXPECT_TRUE(overlaps(constraints, pieces[1], pieces[0]));
  for (AxisSymbol piece : pieces) {
    EXPECT_TRUE(overlaps(constraints, piece, x));
    EXPECT_TRUE(overlaps(constraints, x, piece));
  }
}

// Pieces of a local symbol are local.
TEST(IncrementalAxisConstraintsTest, FactorOfLocalSymbolStaysLocal) {
  IncrementalAxisConstraints constraints;
  AxisSymbol a = AxisSymbol::create(4);
  constraints.localize({a});
  for (AxisSymbol piece : constraints.factor(a, {2, 2}))
    EXPECT_TRUE(constraints.isLocal(piece));
}

// meetSymbols() makes one class that keeps both sides' overlaps and is local
// if either side was.
TEST(IncrementalAxisConstraintsTest, MeetSymbolsUnionsOverlapsAndLocality) {
  IncrementalAxisConstraints constraints;
  AxisSymbol a = AxisSymbol::create(4), b = AxisSymbol::create(4),
             x = AxisSymbol::create(4);
  constraints.overlap({a, x});
  constraints.localize({b});
  constraints.meetSymbols(a, b);
  EXPECT_TRUE(sameRoots(constraints, {a}, {b}));
  EXPECT_TRUE(overlaps(constraints, b, x));
  EXPECT_TRUE(overlaps(constraints, x, b));
  EXPECT_TRUE(constraints.isLocal(a));
}

// overlap() relates every pair of its symbols, and no symbol to itself.
TEST(IncrementalAxisConstraintsTest, OverlapIsPairwiseAndIrreflexive) {
  IncrementalAxisConstraints constraints;
  AxisSymbol a = AxisSymbol::create(2), b = AxisSymbol::create(3),
             c = AxisSymbol::create(5);
  constraints.overlap({a, b, c});
  IncrementalAxisConstraints::OverlapSet expected = {b, c};
  EXPECT_EQ(constraints.overlapping(a), expected);
}

} // namespace
} // namespace mlir::enzyme::axis
