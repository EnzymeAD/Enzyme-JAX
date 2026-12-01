// Unit tests for the axis utilities that work on extents and strides alone:
// aligning two factorings of one index space, cutting an axis into atoms, and
// finding a common atom basis for several factors.

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"

#include "gtest/gtest.h"

#include <utility>
#include <vector>

namespace mlir::enzyme::axis {
namespace {

using Extents = llvm::SmallVector<uint64_t>;
// (extent, stride) of each atom, major-first.
using AtomList = std::vector<std::pair<uint64_t, uint64_t>>;
// (extentIdx, subExtent, stride) of each slice on one side of a piece.
using SliceList = std::vector<std::tuple<size_t, uint64_t, uint64_t>>;

AtomList atomList(llvm::ArrayRef<AxisAtom> atoms) {
  AtomList list;
  for (const AxisAtom &atom : atoms)
    list.push_back({atom.extent, atom.stride});
  return list;
}

std::pair<size_t, size_t> rangePair(AtomRange range) {
  return {range.first, range.count};
}

SliceList sliceList(llvm::ArrayRef<SplitExtentSlice> slices) {
  SliceList list;
  for (const SplitExtentSlice &slice : slices)
    list.push_back({slice.extentIdx, slice.subExtent, slice.stride});
  return list;
}

Extents pieceExtents(llvm::ArrayRef<ExtentPiece> pieces) {
  Extents extents;
  for (const ExtentPiece &piece : pieces)
    extents.push_back(piece.extent());
  return extents;
}

std::vector<bool> alignedFlags(llvm::ArrayRef<ExtentPiece> pieces) {
  std::vector<bool> flags;
  for (const ExtentPiece &piece : pieces)
    flags.push_back(piece.aligned());
  return flags;
}

//===----------------------------------------------------------------------===//
// alignExtents and digitStrides
//===----------------------------------------------------------------------===//

// Identical factorings align factor by factor.
TEST(AlignExtentsTest, IdenticalFactorings) {
  auto pieces = alignExtents(Extents{4, 8}, Extents{4, 8});
  EXPECT_EQ(pieceExtents(pieces), (Extents{4, 8}));
  EXPECT_EQ(alignedFlags(pieces), (std::vector<bool>{true, true}));
}

// Compatible borders refine both sides: 4*2 against 2*4 is 2*2*2. A factor
// cut in two gives its major piece first, at the minor piece's extent as
// stride.
TEST(AlignExtentsTest, CommonRefinement) {
  auto pieces = alignExtents(Extents{4, 2}, Extents{2, 4});
  EXPECT_EQ(pieceExtents(pieces), (Extents{2, 2, 2}));
  EXPECT_EQ(alignedFlags(pieces), (std::vector<bool>{true, true, true}));
  EXPECT_EQ(sliceList(pieces[0].lhs), (SliceList{{0, 2, 2}}));
  EXPECT_EQ(sliceList(pieces[1].lhs), (SliceList{{0, 2, 1}}));
  EXPECT_EQ(sliceList(pieces[1].rhs), (SliceList{{1, 2, 2}}));
  EXPECT_EQ(sliceList(pieces[2].rhs), (SliceList{{1, 2, 1}}));

  EXPECT_EQ(pieceExtents(alignExtents(Extents{4, 3}, Extents{2, 6})),
            (Extents{2, 2, 3}));
}

// One factor against several splits at the other side's borders.
TEST(AlignExtentsTest, OneAgainstMany) {
  auto pieces = alignExtents(Extents{6}, Extents{2, 3});
  EXPECT_EQ(pieceExtents(pieces), (Extents{2, 3}));
  EXPECT_EQ(alignedFlags(pieces), (std::vector<bool>{true, true}));
  EXPECT_EQ(sliceList(pieces[0].lhs), (SliceList{{0, 2, 3}}));
  EXPECT_EQ(sliceList(pieces[1].lhs), (SliceList{{0, 3, 1}}));
}

// Sides with no common refinement stay one indivisible piece listing every
// factor it spans, and the rest of the lists still aligns.
TEST(AlignExtentsTest, IndivisibleStretch) {
  auto pieces = alignExtents(Extents{2, 3}, Extents{3, 2});
  ASSERT_EQ(pieces.size(), 1u);
  EXPECT_FALSE(pieces[0].aligned());
  EXPECT_EQ(sliceList(pieces[0].lhs), (SliceList{{0, 2, 1}, {1, 3, 1}}));
  EXPECT_EQ(sliceList(pieces[0].rhs), (SliceList{{0, 3, 1}, {1, 2, 1}}));

  auto mixed = alignExtents(Extents{2, 3, 5}, Extents{3, 2, 5});
  EXPECT_EQ(pieceExtents(mixed), (Extents{6, 5}));
  EXPECT_EQ(alignedFlags(mixed), (std::vector<bool>{false, true}));
}

// An indivisible unit ends at the first position both sides can cut at, so a
// digit the sides share after it stays an aligned piece: 3*8 against 2*2*6 is
// 3*4 against 2*2*3, then a shared 2.
TEST(AlignExtentsTest, IndivisibleUnitIsMinimal) {
  auto pieces = alignExtents(Extents{3, 8}, Extents{2, 2, 6});
  EXPECT_EQ(pieceExtents(pieces), (Extents{12, 2}));
  EXPECT_EQ(alignedFlags(pieces), (std::vector<bool>{false, true}));
  EXPECT_EQ(sliceList(pieces[0].lhs), (SliceList{{0, 3, 1}, {1, 4, 2}}));
  EXPECT_EQ(sliceList(pieces[0].rhs),
            (SliceList{{0, 2, 1}, {1, 2, 1}, {2, 3, 2}}));
  EXPECT_EQ(sliceList(pieces[1].lhs), (SliceList{{1, 2, 1}}));
  EXPECT_EQ(sliceList(pieces[1].rhs), (SliceList{{2, 2, 1}}));

  // The same with a shared 4, and with a unit whose rhs 6 is cut as 3*2:
  // 9*2 against 2*3*3, then a shared 2.
  EXPECT_EQ(pieceExtents(alignExtents(Extents{4, 12}, Extents{3, 2, 8})),
            (Extents{12, 4}));
  EXPECT_EQ(pieceExtents(alignExtents(Extents{9, 4}, Extents{2, 3, 6})),
            (Extents{18, 2}));

  // Shared digits on both sides of a unit, and two shared digits in a row that
  // lie in different rhs extents.
  auto between = alignExtents(Extents{2, 4, 6}, Extents{6, 2, 4});
  EXPECT_EQ(pieceExtents(between), (Extents{2, 12, 2}));
  EXPECT_EQ(alignedFlags(between), (std::vector<bool>{true, false, true}));
  auto trailing = alignExtents(Extents{2, 2, 12}, Extents{3, 8, 2});
  EXPECT_EQ(pieceExtents(trailing), (Extents{12, 2, 2}));
  EXPECT_EQ(alignedFlags(trailing), (std::vector<bool>{false, true, true}));
}

// Empty factorings have nothing to align.
TEST(AlignExtentsTest, Empty) {
  EXPECT_TRUE(alignExtents(Extents{}, Extents{}).empty());
}

// Extent-1 entries cover no digits: they appear in no piece, and slices still
// index the original lists.
TEST(AlignExtentsTest, ExtentOneEntriesSkipped) {
  auto pieces = alignExtents(Extents{1, 4, 1}, Extents{2, 2});
  EXPECT_EQ(pieceExtents(pieces), (Extents{2, 2}));
  EXPECT_EQ(sliceList(pieces[0].lhs), (SliceList{{1, 2, 2}}));
  EXPECT_EQ(sliceList(pieces[1].lhs), (SliceList{{1, 2, 1}}));
  EXPECT_EQ(sliceList(pieces[1].rhs), (SliceList{{1, 2, 1}}));
}

// Each digit's stride is the product of the extents minor to it.
TEST(DigitStridesTest, ProductOfMinorExtents) {
  EXPECT_EQ(digitStrides(Extents{4, 2, 3}), (Extents{6, 3, 1}));
  EXPECT_TRUE(digitStrides(Extents{}).empty());
}

//===----------------------------------------------------------------------===//
// applyCutsSorted and getFactorAtomRange
//===----------------------------------------------------------------------===//

// Cuts may be unsorted, repeated or out of range; atoms come out major-first.
TEST(ApplyCutsSortedTest, AtomsMajorFirst) {
  auto atoms = applyCutsSorted(12, {6, 2, 6, 1, 12, 24});
  ASSERT_TRUE(succeeded(atoms));
  EXPECT_EQ(atomList(*atoms), (AtomList{{2, 6}, {3, 2}, {2, 1}}));
}

// An uncut axis is a single atom spanning it.
TEST(ApplyCutsSortedTest, NoCutsIsOneAtom) {
  auto atoms = applyCutsSorted(8, {});
  ASSERT_TRUE(succeeded(atoms));
  EXPECT_EQ(atomList(*atoms), (AtomList{{8, 1}}));
}

// An extent-1 axis still yields one trivial atom.
TEST(ApplyCutsSortedTest, ExtentOneAxis) {
  auto atoms = applyCutsSorted(1, {});
  ASSERT_TRUE(succeeded(atoms));
  EXPECT_EQ(atomList(*atoms), (AtomList{{1, 1}}));
}

// Cuts at 4 and 6 in an axis of 12 are not a divisibility chain.
TEST(ApplyCutsSortedTest, NonChainFails) {
  EXPECT_TRUE(failed(applyCutsSorted(12, {4, 6})));
}

// A factor covers the run of atoms between its two cuts.
TEST(GetFactorAtomRangeTest, RunBetweenCuts) {
  auto atoms = applyCutsSorted(12, {2, 6});
  ASSERT_TRUE(succeeded(atoms));
  // extent 6 at stride 2: the atoms of 2 at stride 6 and 3 at stride 2.
  EXPECT_EQ(rangePair(getFactorAtomRange(*atoms, 6, 2)),
            std::make_pair(size_t(0), size_t(2)));
  EXPECT_EQ(rangePair(getFactorAtomRange(*atoms, 2, 1)),
            std::make_pair(size_t(2), size_t(1)));
  EXPECT_EQ(rangePair(getFactorAtomRange(*atoms, 1, 1)),
            std::make_pair(size_t(0), size_t(0)));
}

//===----------------------------------------------------------------------===//
// computeCommonAtoms
//===----------------------------------------------------------------------===//

// Each axis is cut at the borders of every factor over it; extent-1 factors
// add no cuts.
TEST(ComputeCommonAtomsTest, NestingFactors) {
  auto common =
      computeCommonAtoms({12, 4}, {{0, 6, 2}, {0, 2, 1}, {1, 4, 1}, {1, 1, 4}});
  ASSERT_TRUE(succeeded(common));
  EXPECT_EQ(atomList(common->atomsOf(0)), (AtomList{{6, 2}, {2, 1}}));
  EXPECT_EQ(atomList(common->atomsOf(1)), (AtomList{{4, 1}}));
  EXPECT_EQ(rangePair(common->rangeOf({0, 6, 2})),
            std::make_pair(size_t(0), size_t(1)));
}

// Factors whose borders don't nest (3 at stride 2 and 4 at stride 1, in 12)
// have no common basis.
TEST(ComputeCommonAtomsTest, NonNestingFails) {
  EXPECT_TRUE(failed(computeCommonAtoms({12}, {{0, 3, 2}, {0, 4, 1}})));
}

//===----------------------------------------------------------------------===//
// computeCommonAtomsAndMappingSplits
//===----------------------------------------------------------------------===//

// A pair mapping a whole axis onto a 2*2 axis cuts the whole one to match.
TEST(ComputeCommonAtomsAndMappingSplitsTest, PairForcesCut) {
  AtomFactorPair pair{{{0, 4, 1}}, {{1, 2, 2}, {1, 2, 1}}};
  auto common = computeCommonAtomsAndMappingSplits({4, 4}, {pair});
  ASSERT_TRUE(succeeded(common));
  EXPECT_EQ(atomList(common->atomsOf(0)), (AtomList{{2, 2}, {2, 1}}));
  EXPECT_EQ(atomList(common->atomsOf(1)), (AtomList{{2, 2}, {2, 1}}));
}

// A cut forced by one pair reaches an axis only another pair touches.
TEST(ComputeCommonAtomsAndMappingSplitsTest, CutPropagatesAcrossPairs) {
  AtomFactorPair first{{{0, 4, 1}}, {{1, 2, 2}, {1, 2, 1}}};
  AtomFactorPair second{{{2, 4, 1}}, {{0, 4, 1}}};
  auto common = computeCommonAtomsAndMappingSplits({4, 4, 4}, {first, second});
  ASSERT_TRUE(succeeded(common));
  EXPECT_EQ(atomList(common->atomsOf(2)), (AtomList{{2, 2}, {2, 1}}));
}

// 2*3 against 3*2 has no finer common cut, so the pair succeeds as one
// indivisible piece of 6 covering both atoms on each side.
TEST(ComputeCommonAtomsAndMappingSplitsTest, IndivisiblePairIsOnePiece) {
  AtomFactorPair pair{{{0, 2, 3}, {0, 3, 1}}, {{1, 3, 2}, {1, 2, 1}}};
  llvm::SmallVector<PairAtomPieces> pairPieces;
  auto common =
      computeCommonAtomsAndMappingSplits({6, 6}, {pair},
                                         /*otherFactors=*/{}, &pairPieces);
  ASSERT_TRUE(succeeded(common));
  EXPECT_EQ(atomList(common->atomsOf(0)), (AtomList{{2, 3}, {3, 1}}));
  EXPECT_EQ(atomList(common->atomsOf(1)), (AtomList{{3, 2}, {2, 1}}));
  ASSERT_EQ(pairPieces.size(), 1u);
  ASSERT_EQ(pairPieces[0].size(), 1u);
  const ExtentPiece &piece = pairPieces[0][0];
  EXPECT_EQ(piece.lhs.size(), 2u);
  EXPECT_EQ(piece.rhs.size(), 2u);
  EXPECT_EQ(piece.extent(), 6u);
  EXPECT_FALSE(piece.aligned());
  EXPECT_TRUE(hasIndivisiblePiece(pairPieces));
}

// A pair whose sides line up piece by piece reports only aligned pieces.
TEST(ComputeCommonAtomsAndMappingSplitsTest, AlignedPairHasNoIndivisiblePiece) {
  AtomFactorPair pair{{{0, 4, 1}}, {{1, 2, 2}, {1, 2, 1}}};
  llvm::SmallVector<PairAtomPieces> pairPieces;
  auto common =
      computeCommonAtomsAndMappingSplits({4, 4}, {pair},
                                         /*otherFactors=*/{}, &pairPieces);
  ASSERT_TRUE(succeeded(common));
  ASSERT_EQ(pairPieces.size(), 1u);
  EXPECT_EQ(pairPieces[0].size(), 2u);
  EXPECT_FALSE(hasIndivisiblePiece(pairPieces));
}

// Two pairs cut axis 0 at 3 and at 4 (both extent 12), which do not nest, so
// no common basis exists even though each pair alone is valid.
TEST(ComputeCommonAtomsAndMappingSplitsTest, NonNestingAxisCutsFail) {
  AtomFactorPair first{{{0, 4, 3}, {0, 3, 1}}, {{1, 12, 1}}};
  AtomFactorPair second{{{0, 3, 4}, {0, 4, 1}}, {{1, 12, 1}}};
  EXPECT_TRUE(
      failed(computeCommonAtomsAndMappingSplits({12, 12}, {first, second})));
}

// A pair whose sides cover different index spaces (6 against 4) fails.
TEST(ComputeCommonAtomsAndMappingSplitsTest, UnequalSideProductsFail) {
  AtomFactorPair pair{{{0, 6, 1}}, {{1, 4, 1}}};
  EXPECT_TRUE(failed(computeCommonAtomsAndMappingSplits({6, 4}, {pair})));
}

} // namespace
} // namespace mlir::enzyme::axis
