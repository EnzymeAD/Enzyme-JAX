// Unit tests for derivation strings: canonical form and the StringDomain
// operations a traversal is built from. Every expectation follows from the
// algebra's rules, worked by hand: a meet merges aligned digits, a class that
// overlaps itself is local, unaligned stretches are local, and factoring only
// goes down.

#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationStrings.h"

#include "src/enzyme_ad/jax/Dialect/Axis/IncrementalAxisConstraints.h"

#include "llvm/ADT/Sequence.h"
#include "llvm/Support/raw_ostream.h"
#include "gtest/gtest.h"

#include <functional>

namespace mlir::enzyme::distributed {

// Prints a failed comparison's strings through gtest.
void PrintTo(const CanonicalString &value, std::ostream *os) {
  std::string text;
  llvm::raw_string_ostream stream(text);
  stream << value;
  *os << text;
}

namespace {

using Labels = SmallVector<CanonicalString::Label>;
using Pieces = SmallVector<SmallVector<StringPiece>>;
using Overlaps = SmallVector<CanonicalString::Overlap>;
using Digits = SmallVector<SmallVector<DigitId>>;

StringPiece piece(uint64_t extent, unsigned stringClass) {
  return {extent, stringClass};
}
StringPiece local(uint64_t extent) { return {extent, std::nullopt}; }

CanonicalString string(Labels labels, Pieces pieces, Overlaps overlaps = {}) {
  return CanonicalString::get(std::move(labels), std::move(pieces), overlaps);
}

// Labels are sorted, and classes renumber by first appearance over them.
TEST(CanonicalStringTest, OrdersLabelsAndNumbersClasses) {
  EXPECT_EQ(string({5, 2}, {{piece(4, 3)}, {piece(4, 9)}}, {{3, 9}}),
            string({2, 5}, {{piece(4, 0)}, {piece(4, 1)}}, {{0, 1}}));
}

// Strings differing only in class names are equal.
TEST(CanonicalStringTest, IgnoresClassNames) {
  EXPECT_EQ(string({0, 1}, {{piece(4, 7)}, {piece(4, 7)}}),
            string({0, 1}, {{piece(4, 0)}, {piece(4, 0)}}));
}

// A different mapping shape is a different string.
TEST(CanonicalStringTest, DistinguishesShapes) {
  EXPECT_NE(string({0, 1}, {{piece(4, 0)}, {piece(4, 0)}}),
            string({0, 1}, {{piece(4, 0)}, {piece(4, 1)}}));
}

// Adjacent local pieces coalesce, and extent-1 pieces go.
TEST(CanonicalStringTest, CoalescesLocalPieces) {
  EXPECT_EQ(string({0}, {{local(2), local(3), piece(1, 0), piece(2, 1)}}),
            string({0}, {{local(6), piece(2, 0)}}));
}

// Local pieces separated by a class stay apart: the class keeps its position.
TEST(CanonicalStringTest, KeepsLocalPiecesApartAroundAClass) {
  EXPECT_NE(string({0}, {{local(2), piece(3, 0), local(2)}}),
            string({0}, {{local(4), piece(3, 0)}}));
}

// An overlap with a class that has no piece left has nothing to say.
TEST(CanonicalStringTest, DropsOverlapsOfAbsentClasses) {
  EXPECT_EQ(string({0}, {{piece(4, 0)}}, {{0, 1}}),
            string({0}, {{piece(4, 0)}}));
}

// Merging two classes that overlap leaves only "both local".
TEST(StringCombineTest, UnionOfConflictingClassesIsLocal) {
  CanonicalString merged = string({0, 1}, {{piece(4, 0)}, {piece(4, 0)}});
  CanonicalString conflicting =
      string({0, 1}, {{piece(4, 0)}, {piece(4, 1)}}, {{0, 1}});
  EXPECT_EQ(StringDomain::combine(merged, conflicting),
            string({0, 1}, {{local(4)}, {local(4)}}));
}

// Two factorings with no common refinement are local across the stretch.
TEST(StringCombineTest, UnalignedFactoringsAreLocal) {
  CanonicalString twoThree =
      string({0}, {{piece(2, 0), piece(3, 1)}}, {{0, 1}});
  CanonicalString threeTwo =
      string({0}, {{piece(3, 0), piece(2, 1)}}, {{0, 1}});
  EXPECT_EQ(StringDomain::combine(twoThree, threeTwo),
            string({0}, {{local(6)}}));
}

// A coarse digit factors at the borders of the finer string.
TEST(StringCombineTest, FactorsAtNestingBorders) {
  CanonicalString coarse = string({0}, {{piece(6, 0)}});
  CanonicalString fine = string({0}, {{piece(2, 0), piece(3, 1)}}, {{0, 1}});
  EXPECT_EQ(StringDomain::combine(coarse, fine), fine);
}

// Factoring a class factors all of it, outer to outer, with the pieces of each
// label kept distinct.
TEST(StringCombineTest, FactoringReachesTheWholeClass) {
  CanonicalString merged = string({0, 1}, {{piece(6, 0)}, {piece(6, 0)}});
  CanonicalString factored =
      string({0}, {{piece(2, 0), piece(3, 1)}}, {{0, 1}});
  EXPECT_EQ(StringDomain::combine(merged, factored),
            string({0, 1},
                   {{piece(2, 0), piece(3, 1)}, {piece(2, 0), piece(3, 1)}},
                   {{0, 1}}));
}

// Merging two pieces of one label localizes them without changing any label's
// extent.
TEST(StringCombineTest, UnionOfPiecesOfOneLabelKeepsExtents) {
  CanonicalString merged =
      string({0, 1, 2}, {{piece(2, 0)}, {piece(2, 0)}, {piece(4, 1)}});
  CanonicalString factored = string(
      {0, 1, 2}, {{piece(2, 0)}, {piece(2, 1)}, {piece(2, 0), piece(2, 1)}});
  EXPECT_EQ(StringDomain::combine(merged, factored),
            string({0, 1, 2}, {{local(2)}, {local(2)}, {local(4)}}));
}

// A local piece that meets a class of its own label localizes the class and
// keeps the label's extent.
TEST(StringCombineTest, UnionOfALocalPieceAndItsSiblingKeepsExtents) {
  CanonicalString merged = string({0, 1}, {{piece(2, 0)}, {piece(2, 0)}});
  CanonicalString mixed =
      string({0, 1, 2}, {{local(2)}, {piece(2, 0)}, {local(2), piece(2, 0)}});
  EXPECT_EQ(StringDomain::combine(merged, mixed),
            string({0, 1, 2}, {{local(2)}, {local(2)}, {local(4)}}));
}

// The meet doesn't depend on which string came first.
TEST(StringCombineTest, IsCommutativeOnFactoredLabels) {
  CanonicalString merged =
      string({0, 1, 2}, {{piece(2, 0)}, {piece(2, 0)}, {piece(4, 1)}});
  CanonicalString factored = string(
      {0, 1, 2}, {{piece(2, 0)}, {piece(2, 1)}, {piece(2, 0), piece(2, 1)}});
  EXPECT_EQ(StringDomain::combine(merged, factored),
            StringDomain::combine(factored, merged));
}

// Local spreads through a class.
TEST(StringCombineTest, LocalSpreadsThroughAClass) {
  CanonicalString merged = string({0, 1}, {{piece(4, 0)}, {piece(4, 0)}});
  CanonicalString pinned = string({0}, {{local(4)}});
  EXPECT_EQ(StringDomain::combine(merged, pinned),
            string({0, 1}, {{local(4)}, {local(4)}}));
}

// The result covers both strings' labels, and connects them only through the
// label they share.
TEST(StringCombineTest, ConnectsStringsThroughSharedLabels) {
  CanonicalString first =
      string({0, 1}, {{piece(4, 0)}, {piece(4, 1)}}, {{0, 1}});
  CanonicalString second = string({1, 2}, {{piece(4, 0)}, {piece(4, 0)}});
  EXPECT_EQ(StringDomain::combine(first, second),
            string({0, 1, 2}, {{piece(4, 0)}, {piece(4, 1)}, {piece(4, 1)}},
                   {{0, 1}}));
}

// Hiding one digit of a class keeps the class and its overlaps on the rest.
TEST(StringHideTest, SubstitutesAMergedDigitAndCarriesItsOverlaps) {
  CanonicalString value = string(
      {0, 1, 2}, {{piece(4, 0)}, {piece(4, 0)}, {piece(4, 1)}}, {{0, 1}});
  EXPECT_EQ(StringDomain::hide(value, {0}),
            string({1, 2}, {{piece(4, 0)}, {piece(4, 1)}}, {{0, 1}}));
}

// Hiding a label whose classes both survive keeps the overlap between them.
TEST(StringHideTest, KeepsTheOverlapOfAHiddenLabelsPieces) {
  CanonicalString value = string(
      {0, 1, 2}, {{piece(2, 0), piece(2, 1)}, {piece(2, 0)}, {piece(2, 1)}});
  EXPECT_EQ(StringDomain::hide(value, {0}),
            string({1, 2}, {{piece(2, 0)}, {piece(2, 1)}}, {{0, 1}}));
}

// A hidden digit merged with nothing goes, with its overlaps.
TEST(StringHideTest, DropsADigitMergedWithNothing) {
  CanonicalString value =
      string({0, 1}, {{piece(4, 0)}, {piece(4, 1)}}, {{0, 1}});
  EXPECT_EQ(StringDomain::hide(value, {1}), string({0}, {{piece(4, 0)}}));
}

// External digits land on their key axes major-first, and the rest is hidden.
TEST(StringFinishTest, LaysOutExternalDigitsOnKeyAxes) {
  CanonicalString value =
      string({3, 5, 8}, {{piece(2, 0)}, {piece(3, 1)}, {piece(5, 2)}},
             {{0, 1}, {1, 2}});
  EXPECT_EQ(StringDomain::finish(value, Digits{{5, 3}}),
            string({0}, {{piece(3, 0), piece(2, 1)}}, {{0, 1}}));
}

// A digit keeps its class across key axes.
TEST(StringFinishTest, KeepsAMergeAcrossKeyAxes) {
  CanonicalString value = string({3, 5}, {{piece(4, 0)}, {piece(4, 0)}});
  EXPECT_EQ(StringDomain::finish(value, Digits{{3}, {5}}),
            string({0, 1}, {{piece(4, 0)}, {piece(4, 0)}}));
}

// Local pieces from neighbouring digits coalesce on their key axis.
TEST(StringFinishTest, CoalescesLocalDigits) {
  CanonicalString value = string({3, 5}, {{local(2)}, {local(3)}});
  EXPECT_EQ(StringDomain::finish(value, Digits{{3, 5}}),
            string({0}, {{local(6)}}));
}

// A key axis cut across digits factors its class at their border.
TEST(StringRelabelTest, CutsAPieceAtDigitBorders) {
  SmallVector<uint64_t> extents = {1, 1, 1, 2, 1, 3};
  EXPECT_EQ(StringDomain::relabel(string({0}, {{piece(6, 0)}}), Digits{{3, 5}},
                                  extents),
            string({3, 5}, {{piece(2, 0)}, {piece(3, 1)}}, {{0, 1}}));
}

// Unit digits, and the digits of a unit axis, read back with no pieces.
TEST(StringRelabelTest, UnitDigitsHaveNoPieces) {
  SmallVector<uint64_t> extents = {2, 1, 3, 1};
  CanonicalString value = string({0, 1}, {{piece(6, 0)}, {}});
  EXPECT_EQ(StringDomain::relabel(value, Digits{{0, 1, 2}, {3}}, extents),
            string({0, 1, 2, 3}, {{piece(2, 0)}, {}, {piece(3, 1)}, {}}));
}

// Pieces that don't nest in the digits are local.
TEST(StringRelabelTest, UnalignedDigitsAreLocal) {
  SmallVector<uint64_t> extents = {3, 2};
  CanonicalString value = string({0}, {{piece(2, 0), piece(3, 1)}}, {{0, 1}});
  EXPECT_EQ(StringDomain::relabel(value, Digits{{0, 1}}, extents),
            string({0, 1}, {{local(3)}, {local(2)}}));
}

// A union across key axes stays one class on the digits.
TEST(StringRelabelTest, KeepsAMergeAcrossKeyAxes) {
  SmallVector<uint64_t> extents = {4, 4};
  CanonicalString value = string({0, 1}, {{piece(4, 0)}, {piece(4, 0)}});
  EXPECT_EQ(StringDomain::relabel(value, Digits{{0}, {1}}, extents),
            string({0, 1}, {{piece(4, 0)}, {piece(4, 0)}}));
}

// Axes landing on one digit union its siblings on another axis: those stay
// local, each at its own extent.
TEST(StringRelabelTest, SharedDigitKeepsTheExtentsOfFactoredAxes) {
  SmallVector<uint64_t> extents = {2, 4};
  CanonicalString value = string(
      {0, 1, 2}, {{piece(2, 0)}, {piece(2, 1)}, {piece(2, 0), piece(2, 1)}});
  EXPECT_EQ(StringDomain::relabel(value, Digits{{0}, {0}, {1}}, extents),
            string({0, 1}, {{local(2)}, {local(4)}}));
}

// A digit two conflicting axes both land on identifies them, so it is local.
TEST(StringRelabelTest, SharedDigitOfConflictingAxesIsLocal) {
  SmallVector<uint64_t> extents = {4};
  CanonicalString value =
      string({0, 1}, {{piece(4, 0)}, {piece(4, 1)}}, {{0, 1}});
  EXPECT_EQ(StringDomain::relabel(value, Digits{{0}, {0}}, extents),
            string({0}, {{local(4)}}));
}

// The digits of one tensor stay mutually distinct.
TEST(StringOverlapTest, KeepsDigitsOfATensorDistinct) {
  SmallVector<uint64_t> extents = {2, 3, 5};
  EXPECT_EQ(StringDomain::overlap({0, 2}, extents),
            string({0, 2}, {{piece(2, 0)}, {piece(5, 1)}}, {{0, 1}}));
}

// The tensor rule meets a rule's union at local.
TEST(StringOverlapTest, UnionOfDigitsOnOneTensorIsLocal) {
  SmallVector<uint64_t> extents = {4, 4};
  CanonicalString merged = string({0, 1}, {{piece(4, 0)}, {piece(4, 0)}});
  EXPECT_EQ(
      StringDomain::combine(merged, StringDomain::overlap({0, 1}, extents)),
      string({0, 1}, {{local(4)}, {local(4)}}));
}

// A string that keeps digits free dominates one that fuses them; the reverse
// doesn't hold.
TEST(StringDominatesTest, AFreeStringDominatesAMergedOne) {
  CanonicalString free = string({0, 1}, {{piece(4, 0)}, {piece(4, 1)}});
  CanonicalString merged = string({0, 1}, {{piece(4, 0)}, {piece(4, 0)}});
  EXPECT_TRUE(StringDomain::dominates(free, merged));
  EXPECT_FALSE(StringDomain::dominates(merged, free));
}

// Local admits the fewest assignments.
TEST(StringDominatesTest, AClassDominatesLocal) {
  CanonicalString shardable = string({0}, {{piece(4, 0)}});
  CanonicalString pinned = string({0}, {{local(4)}});
  EXPECT_TRUE(StringDomain::dominates(shardable, pinned));
  EXPECT_FALSE(StringDomain::dominates(pinned, shardable));
}

// An overlap only removes assignments.
TEST(StringDominatesTest, FewerOverlapsDominate) {
  CanonicalString free = string({0, 1}, {{piece(4, 0)}, {piece(4, 1)}});
  CanonicalString apart =
      string({0, 1}, {{piece(4, 0)}, {piece(4, 1)}}, {{0, 1}});
  EXPECT_TRUE(StringDomain::dominates(free, apart));
  EXPECT_FALSE(StringDomain::dominates(apart, free));
}

// A digit admits every sub-factoring; its factored form only those at its
// border.
TEST(StringDominatesTest, AnUnfactoredDigitDominatesItsFactoredForm) {
  CanonicalString whole = string({0}, {{piece(6, 0)}});
  CanonicalString factored =
      string({0}, {{piece(2, 0), piece(3, 1)}}, {{0, 1}});
  EXPECT_TRUE(StringDomain::dominates(whole, factored));
  EXPECT_FALSE(StringDomain::dominates(factored, whole));
}

// A union and an overlap of the same digits each admit something the other
// doesn't, so both stay.
TEST(StringDominatesTest, AMergeAndAnOverlapAreIncomparable) {
  CanonicalString merged = string({0, 1}, {{piece(4, 0)}, {piece(4, 0)}});
  CanonicalString apart =
      string({0, 1}, {{piece(4, 0)}, {piece(4, 1)}}, {{0, 1}});
  EXPECT_FALSE(StringDomain::dominates(merged, apart));
  EXPECT_FALSE(StringDomain::dominates(apart, merged));
}

// Incomparable factorings of one digit are alternatives.
TEST(StringDominatesTest, UnalignedFactoringsAreIncomparable) {
  CanonicalString twoThree =
      string({0}, {{piece(2, 0), piece(3, 1)}}, {{0, 1}});
  CanonicalString threeTwo =
      string({0}, {{piece(3, 0), piece(2, 1)}}, {{0, 1}});
  EXPECT_FALSE(StringDomain::dominates(twoThree, threeTwo));
  EXPECT_FALSE(StringDomain::dominates(threeTwo, twoThree));
}

// Pieces of one label overlap whether or not they say so, so both spellings
// are one string.
TEST(CanonicalStringTest, AddsOverlapsBetweenPiecesOfALabel) {
  EXPECT_EQ(string({0}, {{piece(2, 0), piece(2, 1)}}),
            string({0}, {{piece(2, 0), piece(2, 1)}}, {{0, 1}}));
}

// Classes of coprime extent can't take the same assignment, so an overlap
// between them is dropped; one between classes sharing a factor stays.
TEST(CanonicalStringTest, DropsOverlapsBetweenCoprimeClasses) {
  EXPECT_EQ(string({0, 1}, {{piece(2, 0)}, {piece(3, 1)}}, {{0, 1}}),
            string({0, 1}, {{piece(2, 0)}, {piece(3, 1)}}));
  EXPECT_NE(string({0, 1}, {{piece(4, 0)}, {piece(2, 1)}}, {{0, 1}}),
            string({0, 1}, {{piece(4, 0)}, {piece(2, 1)}}));
}

// A string meets itself unchanged, so a factored string dominates itself.
TEST(StringCombineTest, IsIdempotentOnFactoredLabels) {
  CanonicalString factored = string({0}, {{piece(2, 0), piece(3, 1)}});
  EXPECT_EQ(StringDomain::combine(factored, factored), factored);
  EXPECT_TRUE(StringDomain::dominates(factored, factored));
}

// Three meets agree in either grouping: only the minor 2 stays shardable.
TEST(StringCombineTest, IsAssociative) {
  CanonicalString a =
      string({0}, {{local(3), piece(3, 0), local(2), piece(2, 1)}});
  CanonicalString b = string({0}, {{piece(2, 0), piece(3, 1), piece(6, 2)}});
  CanonicalString c = string({0}, {{local(9), piece(4, 0)}});
  CanonicalString expected = string({0}, {{local(18), piece(2, 0)}});
  EXPECT_EQ(StringDomain::combine(StringDomain::combine(a, b), c), expected);
  EXPECT_EQ(StringDomain::combine(a, StringDomain::combine(b, c)), expected);
}

// The meet keeps every piece both sides admit: of [2 2 3 3] against [3 12],
// only the minor 3 lies inside one digit of each side.
TEST(StringCombineTest, KeepsTheSharedPieceOfMisalignedDigits) {
  CanonicalString fine =
      string({0}, {{piece(2, 0), piece(2, 1), piece(3, 2), piece(3, 3)}});
  CanonicalString coarse = string({0}, {{piece(3, 0), piece(12, 1)}});
  EXPECT_EQ(StringDomain::combine(fine, coarse),
            string({0}, {{local(12), piece(3, 0)}}));
}

// Equal strings dominate each other, so pruning needs a tie-break.
TEST(StringDominatesTest, EqualStringsDominateEachOther) {
  CanonicalString value = string({0}, {{piece(4, 0)}});
  EXPECT_TRUE(StringDomain::dominates(value, value));
}

// The ordered factorings of `extent` into at most `maxPieces` pieces above 1,
// major-first.
SmallVector<SmallVector<uint64_t>> factorings(uint64_t extent,
                                              unsigned maxPieces) {
  SmallVector<SmallVector<uint64_t>> result = {{extent}};
  if (maxPieces == 1)
    return result;
  for (uint64_t major = 2; major < extent; ++major) {
    if (extent % major != 0)
      continue;
    for (SmallVector<uint64_t> rest :
         factorings(extent / major, maxPieces - 1)) {
      rest.insert(rest.begin(), major);
      result.push_back(std::move(rest));
    }
  }
  return result;
}

// Every string on labels 0, 1, ... of `extents` with at most `maxPieces`
// pieces per label: each piece local, a new class, or a class of equal extent
// from an earlier label that isn't on this one yet; then either no overlaps
// or every overlap between classes of different labels (pieces of one label
// overlap anyway). Strings equal after canonicalization appear once.
SmallVector<CanonicalString> allStrings(ArrayRef<uint64_t> extents,
                                        unsigned maxPieces) {
  SmallVector<SmallVector<SmallVector<uint64_t>>> labelFactorings;
  for (uint64_t extent : extents)
    labelFactorings.push_back(factorings(extent, maxPieces));
  Labels labels =
      llvm::to_vector(llvm::seq<CanonicalString::Label>(0, extents.size()));

  SmallVector<CanonicalString> result;
  auto addUnique = [&](CanonicalString value) {
    if (!llvm::is_contained(result, value))
      result.push_back(std::move(value));
  };
  // The classes made so far, by extent and label.
  Pieces pieces(extents.size());
  SmallVector<uint64_t> classExtents;
  SmallVector<size_t> classLabels;
  // Chooses label `label`'s factoring at position 0, then classes its pieces
  // from position 1 on.
  std::function<void(size_t, size_t)> assign = [&](size_t label,
                                                   size_t position) {
    if (label == extents.size()) {
      addUnique(string(labels, pieces));
      Overlaps across;
      for (unsigned first = 0; first < classExtents.size(); ++first)
        for (unsigned second = first + 1; second < classExtents.size();
             ++second)
          if (classLabels[first] != classLabels[second])
            across.push_back({first, second});
      if (!across.empty())
        addUnique(string(labels, pieces, across));
      return;
    }
    if (position == 0) {
      for (const SmallVector<uint64_t> &factoring : labelFactorings[label]) {
        pieces[label].clear();
        for (uint64_t extent : factoring)
          pieces[label].push_back(local(extent));
        assign(label, 1);
      }
      return;
    }
    if (position > pieces[label].size())
      return assign(label + 1, 0);
    StringPiece &current = pieces[label][position - 1];
    assign(label, position + 1);
    // A class appears at most once per label.
    auto onThisLabel = [&](unsigned existing) {
      return llvm::any_of(ArrayRef(pieces[label]).take_front(position - 1),
                          [&](const StringPiece &other) {
                            return other.stringClass == existing;
                          });
    };
    for (unsigned existing = 0; existing < classExtents.size(); ++existing) {
      if (classLabels[existing] == label ||
          classExtents[existing] != current.extent || onThisLabel(existing))
        continue;
      current.stringClass = existing;
      assign(label, position + 1);
    }
    current.stringClass = classExtents.size();
    classExtents.push_back(current.extent);
    classLabels.push_back(label);
    assign(label, position + 1);
    classExtents.pop_back();
    classLabels.pop_back();
    current.stringClass = std::nullopt;
  };
  assign(0, 0);
  return result;
}

// `dominates` settles most pairs from the strings' structure, and must agree
// with its definition, that the meet adds nothing to `rhs`, on every pair of
// small strings. They cover both cut orders of a label (12 as [3 4] and
// [4 3]), factorings that don't align, classes shared across labels, and
// labels of coprime extent, whose cross overlaps canonicalization drops.
TEST(StringDominatesTest, AgreesWithTheMeetOnSmallStrings) {
  SmallVector<SmallVector<uint64_t>> labelExtents = {
      {2}, {3}, {4}, {6}, {8}, {9}, {12}, {4, 4}, {6, 4}, {2, 3}, {4, 3}};
  for (ArrayRef<uint64_t> extents : labelExtents) {
    SmallVector<CanonicalString> strings =
        allStrings(extents, extents.size() == 1 ? 3 : 2);
    for (const CanonicalString &lhs : strings)
      for (const CanonicalString &rhs : strings)
        EXPECT_EQ(StringDomain::dominates(lhs, rhs),
                  StringDomain::combine(lhs, rhs) == rhs)
            << "lhs " << ::testing::PrintToString(lhs) << ", rhs "
            << ::testing::PrintToString(rhs);
  }
}

// Less local extent ranks first, even against merges and overlaps.
TEST(StringRankTest, LocalExtentComesFirst) {
  CanonicalString merged = string(
      {0, 1, 2}, {{piece(4, 0)}, {piece(4, 0)}, {piece(2, 1)}}, {{0, 1}});
  CanonicalString pinned =
      string({0, 1, 2}, {{piece(4, 0)}, {piece(4, 1)}, {local(2)}});
  EXPECT_TRUE(StringDomain::rankLess(merged, pinned));
  EXPECT_FALSE(StringDomain::rankLess(pinned, merged));
}

// With equal local extent, fewer merges rank first, even against overlaps.
TEST(StringRankTest, MergesComeBeforeOverlaps) {
  CanonicalString apart =
      string({0, 1}, {{piece(4, 0)}, {piece(4, 1)}}, {{0, 1}});
  CanonicalString merged = string({0, 1}, {{piece(4, 0)}, {piece(4, 0)}});
  EXPECT_TRUE(StringDomain::rankLess(apart, merged));
  EXPECT_FALSE(StringDomain::rankLess(merged, apart));
}

// With equal merges, fewer overlaps rank first.
TEST(StringRankTest, FewerOverlapsRankFirst) {
  CanonicalString free = string({0, 1}, {{piece(4, 0)}, {piece(4, 1)}});
  CanonicalString apart =
      string({0, 1}, {{piece(4, 0)}, {piece(4, 1)}}, {{0, 1}});
  EXPECT_TRUE(StringDomain::rankLess(free, apart));
  EXPECT_FALSE(StringDomain::rankLess(apart, free));
}

// Strings equal on every criterion still order one way, and a string doesn't
// precede itself.
TEST(StringRankTest, IsTotalOnDistinctStrings) {
  CanonicalString twoThree =
      string({0}, {{piece(2, 0), piece(3, 1)}}, {{0, 1}});
  CanonicalString threeTwo =
      string({0}, {{piece(3, 0), piece(2, 1)}}, {{0, 1}});
  EXPECT_NE(StringDomain::rankLess(twoThree, threeTwo),
            StringDomain::rankLess(threeTwo, twoThree));
  EXPECT_FALSE(StringDomain::rankLess(twoThree, twoThree));
}

// Symbols are bound one dimension per label: the label's own symbols.
SmallVector<DigitBinding>
bindEachLabel(ArrayRef<SmallVector<axis::AxisSymbol>> symbols) {
  SmallVector<DigitBinding> bindings;
  for (auto [label, labelSymbols] : llvm::enumerate(symbols))
    bindings.push_back({labelSymbols, {label}});
  return bindings;
}

// Instantiating a string and projecting it back gives the string: a class
// spanning two labels, a local piece, a factored label and an overlap.
TEST(StringProjectTest, RoundTripsAnInstantiatedString) {
  CanonicalString value = string({0, 1, 2, 3},
                                 {{piece(2, 0)},
                                  {piece(2, 0)},
                                  {local(3), piece(2, 1)},
                                  {piece(2, 2), piece(3, 3)}},
                                 {{0, 1}});
  axis::IncrementalAxisConstraints solution;
  auto symbols = StringDomain::instantiate(solution, value);
  EXPECT_EQ(
      StringDomain::project(solution, {2, 2, 6, 6}, bindEachLabel(symbols)),
      value);
}

// Instantiation gives a class one symbol and a local piece a localized one.
TEST(StringProjectTest, InstantiateSharesClassSymbols) {
  axis::IncrementalAxisConstraints solution;
  auto symbols = StringDomain::instantiate(
      solution, string({0, 1}, {{piece(2, 0), local(3)}, {piece(2, 0)}}));
  ASSERT_EQ(symbols.size(), 2u);
  ASSERT_EQ(symbols[0].size(), 2u);
  EXPECT_EQ(symbols[0][0], symbols[1][0]);
  EXPECT_FALSE(solution.isLocal(symbols[0][0]));
  EXPECT_TRUE(solution.isLocal(symbols[0][1]));
  EXPECT_EQ(symbols[0][1].getExtent(), 3u);
}

// Two global roots that overlap, bound to one label on two dimensions, can't
// be identified: the label is local. The solution is left alone.
TEST(StringProjectTest, OverlappingRootsOfOneLabelAreLocal) {
  axis::IncrementalAxisConstraints solution;
  axis::AxisSymbol lhs = axis::AxisSymbol::create(4);
  axis::AxisSymbol rhs = axis::AxisSymbol::create(4);
  solution.overlap({lhs, rhs});
  EXPECT_EQ(StringDomain::project(solution, {4}, {{{lhs}, {0}}, {{rhs}, {0}}}),
            string({0}, {{local(4)}}));
  EXPECT_FALSE(solution.isLocal(lhs));
  EXPECT_EQ(solution.resolve(lhs).size(), 1u);
  EXPECT_EQ(solution.resolve(rhs).size(), 1u);
}

// A root factored finer than the label cuts the label.
TEST(StringProjectTest, FinerRootCutsTheLabel) {
  axis::IncrementalAxisConstraints solution;
  axis::AxisSymbol root = axis::AxisSymbol::create(4);
  auto digits = solution.factor(root, {2, 2});
  EXPECT_EQ(StringDomain::project(solution, {4}, {{{root}, {0}}}),
            string({0}, {{piece(2, 0), piece(2, 1)}}));
  EXPECT_EQ(StringDomain::project(solution, {4}, {{digits, {0}}}),
            string({0}, {{piece(2, 0), piece(2, 1)}}));
}

// Labels whose digits resolve to one root share a class.
TEST(StringProjectTest, LabelsOnOneRootShareAClass) {
  axis::IncrementalAxisConstraints solution;
  axis::AxisSymbol root = axis::AxisSymbol::create(4);
  EXPECT_EQ(
      StringDomain::project(solution, {4, 4}, {{{root}, {0}}, {{root}, {1}}}),
      string({0, 1}, {{piece(4, 0)}, {piece(4, 0)}}));
}

// Two labels of one dimension that other dimensions identify are local, even
// when that dimension's binding comes after the identifying ones.
TEST(StringProjectTest, IdentifiedLabelsOfOneDimensionAreLocal) {
  axis::IncrementalAxisConstraints solution;
  axis::AxisSymbol root = axis::AxisSymbol::create(2);
  axis::AxisSymbol major = axis::AxisSymbol::create(2);
  axis::AxisSymbol minor = axis::AxisSymbol::create(2);
  solution.overlap({major, minor});
  EXPECT_EQ(StringDomain::project(
                solution, {2, 2},
                {{{root}, {0}}, {{root}, {1}}, {{major, minor}, {0, 1}}}),
            string({0, 1}, {{local(2)}, {local(2)}}));
}

// A local root projects as a local piece.
TEST(StringProjectTest, LocalRootIsLocal) {
  axis::IncrementalAxisConstraints solution;
  axis::AxisSymbol root = axis::AxisSymbol::create(4);
  solution.localize({root});
  EXPECT_EQ(StringDomain::project(solution, {4}, {{{root}, {0}}}),
            string({0}, {{local(4)}}));
}

// A label no binding touches is its own free class.
TEST(StringProjectTest, UntouchedLabelIsFree) {
  axis::IncrementalAxisConstraints solution;
  axis::AxisSymbol root = axis::AxisSymbol::create(4);
  EXPECT_EQ(StringDomain::project(solution, {4, 2}, {{{root}, {0}}}),
            string({0, 1}, {{piece(4, 0)}, {piece(2, 1)}}));
}

// An extent-1 label has no pieces.
TEST(StringProjectTest, UnitLabelHasNoPieces) {
  axis::IncrementalAxisConstraints solution;
  axis::AxisSymbol root = axis::AxisSymbol::create(4);
  EXPECT_EQ(StringDomain::project(solution, {1, 4}, {{{root}, {0, 1}}}),
            string({0, 1}, {{}, {piece(4, 0)}}));
}

// Labels laid on one dimension overlap each other, though their roots don't.
TEST(StringProjectTest, LabelsOfOneDimensionOverlap) {
  axis::IncrementalAxisConstraints solution;
  axis::AxisSymbol major = axis::AxisSymbol::create(2);
  axis::AxisSymbol minor = axis::AxisSymbol::create(2);
  EXPECT_EQ(StringDomain::project(solution, {2, 2}, {{{major, minor}, {0, 1}}}),
            string({0, 1}, {{piece(2, 0)}, {piece(2, 1)}}, {{0, 1}}));
}

// The overlap between roots survives projection.
TEST(StringProjectTest, KeepsOverlapsBetweenRoots) {
  axis::IncrementalAxisConstraints solution;
  axis::AxisSymbol lhs = axis::AxisSymbol::create(4);
  axis::AxisSymbol rhs = axis::AxisSymbol::create(4);
  solution.overlap({lhs, rhs});
  EXPECT_EQ(
      StringDomain::project(solution, {4, 4}, {{{lhs}, {0}}, {{rhs}, {1}}}),
      string({0, 1}, {{piece(4, 0)}, {piece(4, 1)}}, {{0, 1}}));
}

// A mirror shares one symbol per root, keeps locality and the overlaps among
// mirrored roots, and drops overlaps to roots outside the set.
TEST(MirrorTest, CopiesRootsLocalityAndOverlaps) {
  axis::IncrementalAxisConstraints solution;
  axis::AxisSymbol first = axis::AxisSymbol::create(4);
  axis::AxisSymbol second = axis::AxisSymbol::create(4);
  axis::AxisSymbol outside = axis::AxisSymbol::create(4);
  solution.overlap({first, second});
  solution.overlap({first, outside});
  solution.localize({second});
  MirroredConstraints mirrored = mirror(solution, {first, second, first});
  EXPECT_EQ(mirrored.mirrorOf.size(), 2u);
  axis::AxisSymbol firstMirror = mirrored.mirrorOf.at(first);
  axis::AxisSymbol secondMirror = mirrored.mirrorOf.at(second);
  EXPECT_FALSE(firstMirror == first);
  EXPECT_EQ(firstMirror.getExtent(), 4u);
  EXPECT_FALSE(mirrored.constraints.isLocal(firstMirror));
  EXPECT_TRUE(mirrored.constraints.isLocal(secondMirror));
  auto overlapping = mirrored.constraints.overlapping(firstMirror);
  EXPECT_EQ(overlapping.size(), 1u);
  EXPECT_TRUE(overlapping.contains(secondMirror));
}

class StringTerminalTest : public ::testing::Test {
protected:
  StringTerminalTest() { context.loadDialect<DistributedDialect>(); }

  using TensorAxes = SmallVector<SmallVector<int64_t>>;

  // The base string of an unregistered kind's key, which keeps the signature
  // given here and peels nothing.
  CanonicalString terminal(ArrayRef<int64_t> extents,
                           ArrayRef<TensorAxes> operands,
                           ArrayRef<TensorAxes> results,
                           SmallVector<AxisSignature> signature,
                           StringRef kind = "sdy.test") {
    Type f32 = Float32Type::get(&context);
    auto tensorTypes = [&](size_t count) {
      return SmallVector<Type>(count, RankedTensorType::get({1}, f32));
    };
    TypedDescription description{
        GrammarDescription{
            StringAttr::get(&context, kind),
            OperatorAxesAttr::get(&context, extents, operands, results),
            /*params=*/nullptr, BaseSignature{std::move(signature)}},
        tensorTypes(operands.size()), tensorTypes(results.size())};
    return StringDomain::terminal(PropagationKey::from(description).key);
  }

  MLIRContext context;
};

// Every axis of a matmul shards by itself; axes sharing a tensor overlap, so
// all three pairs do.
TEST_F(StringTerminalTest, Matmul) {
  EXPECT_EQ(terminal({2, 4, 8}, {{{0}, {1}}, {{1}, {2}}}, {{{0}, {2}}},
                     {AxisSignature::parallel(),
                      AxisSignature::reduce(stablehlo::ReduceOpKind::Add),
                      AxisSignature::parallel()}),
            string({0, 1, 2}, {{piece(2, 0)}, {piece(4, 1)}, {piece(8, 2)}},
                   {{0, 1}, {0, 2}, {1, 2}}));
}

// Elementwise operands share their axes, which is one class per axis.
TEST_F(StringTerminalTest, Elementwise) {
  EXPECT_EQ(terminal({2, 4}, {{{0}, {1}}, {{0}, {1}}}, {{{0}, {1}}},
                     {AxisSignature::parallel(), AxisSignature::parallel()}),
            string({0, 1}, {{piece(2, 0)}, {piece(4, 1)}}, {{0, 1}}));
}

// A reduced axis is on the operand only and still shards.
TEST_F(StringTerminalTest, Reduce) {
  EXPECT_EQ(terminal({2, 4}, {{{0}, {1}}}, {{{0}}},
                     {AxisSignature::parallel(),
                      AxisSignature::reduce(stablehlo::ReduceOpKind::Add)}),
            string({0, 1}, {{piece(2, 0)}, {piece(4, 1)}}, {{0, 1}}));
}

// Local and custom axes are local in the base case; the overlap between them
// has nothing left to say.
TEST_F(StringTerminalTest, LocalAndCustomAxesAreLocal) {
  EXPECT_EQ(terminal({2, 4, 8}, {{{0}, {1}, {2}}}, {{{0}, {1}, {2}}},
                     {AxisSignature::local(), AxisSignature::custom(),
                      AxisSignature::parallel()}),
            string({0, 1, 2}, {{local(2)}, {local(4)}, {piece(8, 0)}}));
}

// A custom-terminal axis is shardable by itself, such as a relayout's.
TEST_F(StringTerminalTest, CustomTerminalAxisShards) {
  EXPECT_EQ(terminal({4}, {{{0}}}, {{{0}}}, {AxisSignature::customTerminal()}),
            string({0}, {{piece(4, 0)}}));
}

// Shardy base cases constrain all their factors to be distinct, even those
// sharing no tensor.
TEST_F(StringTerminalTest, ShardyAxesOnSeparateTensorsOverlap) {
  EXPECT_EQ(terminal({2, 4}, {{{0}}}, {{{1}}},
                     {AxisSignature::parallel(), AxisSignature::parallel()}),
            string({0, 1}, {{piece(2, 0)}, {piece(4, 1)}}, {{0, 1}}));
}

// Any other kind overlaps only the axes sharing a tensor.
TEST_F(StringTerminalTest, AxesOnSeparateTensorsDontOverlap) {
  EXPECT_EQ(terminal({2, 4}, {{{0}}}, {{{1}}},
                     {AxisSignature::parallel(), AxisSignature::parallel()},
                     "test"),
            string({0, 1}, {{piece(2, 0)}, {piece(4, 1)}}));
}

// A description's terminal overlaps an operand-only axis with a result-only
// axis for a Shardy kind, and not for another kind.
TEST_F(StringTerminalTest, DescriptionOverlapsLikeItsKind) {
  auto describe = [&](StringRef kind) {
    return GrammarDescription{
        StringAttr::get(&context, kind),
        OperatorAxesAttr::get(&context, SmallVector<int64_t>{2, 4, 8},
                              SmallVector<TensorAxes>{{{0}, {1}}},
                              SmallVector<TensorAxes>{{{2}}}),
        /*params=*/nullptr,
        BaseSignature{{AxisSignature::parallel(), AxisSignature::parallel(),
                       AxisSignature::parallel()}}};
  };
  EXPECT_EQ(StringDomain::terminal(describe("sdy.test")),
            string({0, 1, 2}, {{piece(2, 0)}, {piece(4, 1)}, {piece(8, 2)}},
                   {{0, 1}, {0, 2}, {1, 2}}));
  EXPECT_EQ(StringDomain::terminal(describe("test")),
            string({0, 1, 2}, {{piece(2, 0)}, {piece(4, 1)}, {piece(8, 2)}},
                   {{0, 1}}));
}

// Only a base-shardable axis of the description gets a class.
TEST_F(StringTerminalTest, DescriptionLocalAxisIsLocal) {
  GrammarDescription description{
      StringAttr::get(&context, "test"),
      OperatorAxesAttr::get(&context, SmallVector<int64_t>{2, 4},
                            SmallVector<TensorAxes>{{{0}, {1}}},
                            SmallVector<TensorAxes>{{{0}, {1}}}),
      /*params=*/nullptr,
      BaseSignature{{AxisSignature::custom(), AxisSignature::parallel()}}};
  EXPECT_EQ(StringDomain::terminal(description),
            string({0, 1}, {{local(2)}, {piece(4, 0)}}));
}

// An extent-1 axis has no pieces.
TEST_F(StringTerminalTest, UnitAxisHasNoPieces) {
  EXPECT_EQ(terminal({1, 4}, {{{0}, {1}}}, {{{0}, {1}}},
                     {AxisSignature::parallel(), AxisSignature::parallel()}),
            string({0, 1}, {{}, {piece(4, 0)}}));
}

} // namespace
} // namespace mlir::enzyme::distributed
