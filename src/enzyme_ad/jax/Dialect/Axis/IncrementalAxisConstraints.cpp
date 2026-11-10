#include "src/enzyme_ad/jax/Dialect/Axis/IncrementalAxisConstraints.h"

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"

#include <functional>
#include <numeric>
#include <optional>

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVectorExtras.h"

namespace mlir::enzyme::axis {

llvm::SmallVector<AxisSymbol>
IncrementalAxisConstraints::resolve(AxisSymbol symbol) {
  llvm::SmallVector<AxisSymbol> result;
  resolveInto(symbol, result);
  return result;
}

llvm::SmallVector<AxisSymbol>
IncrementalAxisConstraints::resolve(llvm::ArrayRef<AxisSymbol> symbols) {
  llvm::SmallVector<AxisSymbol> result;
  for (AxisSymbol symbol : symbols) {
    resolveInto(symbol, result);
  }
  return result;
}

void IncrementalAxisConstraints::resolveInto(
    AxisSymbol symbol, llvm::SmallVector<AxisSymbol> &result) {
  // symbol may be new to our equivalence class
  AxisSymbol root = symbolUnion.getOrInsertLeaderValue(symbol);
  auto it = factorizations.find(root);
  if (it != factorizations.end()) {
    for (AxisSymbol piece : it->second) {
      resolveInto(piece, result);
    }
  } else {
    result.push_back(root);
  }
}

static uint64_t extentOfList(llvm::ArrayRef<AxisSymbol> symbols) {
  uint64_t extent = 1;
  for (AxisSymbol symbol : symbols) {
    extent *= symbol.getExtent();
  }
  return extent;
}

void IncrementalAxisConstraints::overlap(llvm::ArrayRef<AxisSymbol> symbols) {
  auto roots = resolve(symbols);
  for (AxisSymbol root : roots) {
    auto &overlappingSet = overlappingSymbols[root];
    for (AxisSymbol other : roots) {
      if (!(other == root)) {
        overlappingSet.insert(other);
      }
    }
  }
}

void IncrementalAxisConstraints::localize(llvm::ArrayRef<AxisSymbol> symbols) {
  for (AxisSymbol root : resolve(symbols)) {
    localSymbols.insert(root);
  }
}

bool IncrementalAxisConstraints::isLocal(AxisSymbol symbol) {
  for (AxisSymbol root : resolve(symbol)) {
    if (localSymbols.contains(root)) {
      return true;
    }
  }
  return false;
}

const IncrementalAxisConstraints::OverlapSet &
IncrementalAxisConstraints::overlappingOfRoot(AxisSymbol root) {
  assert(root == resolve(root).front() && "symbol must be a root symbol");
  auto &overlapping = overlappingSymbols[root];
  // The set may name symbols that have since been factored or merged away;
  // replace each with its current roots.
  llvm::SmallVector<AxisSymbol> remove;
  llvm::SmallVector<AxisSymbol> insert;

  for (AxisSymbol other : overlapping) {
    auto resolution = resolve(other);
    if (!(resolution.size() == 1 && resolution.front() == other)) {
      remove.push_back(other);
      insert.append(resolution.begin(), resolution.end());
    }
  }
  for (AxisSymbol r : remove) {
    overlapping.erase(r);
  }
  for (AxisSymbol i : insert) {
    if (!(i == root)) {
      overlapping.insert(i);
    }
  }
  return overlapping;
}

void IncrementalAxisConstraints::appendOverlaps(const OverlapSet &from,
                                                AxisSymbol to) {
  auto &overlaps = overlappingSymbols[to];
  for (AxisSymbol symbol : from) {
    if (!(symbol == to)) {
      overlaps.insert(symbol);
    }
  }
}

IncrementalAxisConstraints::OverlapSet
IncrementalAxisConstraints::overlapping(AxisSymbol symbol) {
  AxisSymbol arr[] = {symbol};
  return overlapping(arr);
}

IncrementalAxisConstraints::OverlapSet
IncrementalAxisConstraints::overlapping(llvm::ArrayRef<AxisSymbol> symbols) {
  llvm::SmallVector<AxisSymbol> roots = resolve(symbols);
  if (roots.size() == 1)
    return overlappingOfRoot(roots.front());
  OverlapSet result;
  for (AxisSymbol root : roots) {
    const OverlapSet &rootOverlaps = overlappingOfRoot(root);
    result.insert(rootOverlaps.begin(), rootOverlaps.end());
  }
  return result;
}

llvm::SmallVector<AxisSymbol>
IncrementalAxisConstraints::factor(AxisSymbol symbol,
                                   llvm::ArrayRef<uint64_t> extents) {
  assert(std::accumulate(extents.begin(), extents.end(), uint64_t{1},
                         std::multiplies<uint64_t>()) == symbol.getExtent() &&
         "pieces must cover the symbol");
  llvm::SmallVector<AxisSymbol> pieces =
      llvm::map_to_vector(extents, AxisSymbol::create);
  factorInto(symbol, pieces);
  return pieces;
}

void IncrementalAxisConstraints::factorInto(AxisSymbol symbol,
                                            llvm::ArrayRef<AxisSymbol> pieces) {
#ifndef NDEBUG
  assert(symbol == resolve(symbol).front() && "symbol must be a root symbol");
  llvm::SmallVector<AxisSymbol> resolvedPieces = resolve(pieces);
  assert(llvm::ArrayRef<AxisSymbol>(resolvedPieces) == pieces &&
         "pieces must be root symbols");
#endif

  // Factoring a local symbol into finer pieces doesn't make those pieces any
  // more shardable: every piece stays local too.
  if (localSymbols.contains(symbol)) {
    localSymbols.erase(symbol);
    for (AxisSymbol piece : pieces) {
      localSymbols.insert(piece);
    }
  }

  // Each piece inherits what `symbol` itself overlapped. The set must be read
  // before the factorization is recorded: afterwards `symbol` resolves to its
  // pieces, and the set would be the union of the pieces' own overlaps,
  // handing every piece its siblings' unrelated conflicts.
  overlappingOfRoot(symbol);
  OverlapSet overlaps = std::move(overlappingSymbols[symbol]);
  overlappingSymbols.erase(symbol);

  factorizations[symbol] =
      llvm::SmallVector<AxisSymbol>(pieces.begin(), pieces.end());
  for (AxisSymbol piece : pieces) {
    appendOverlaps(overlaps, piece);
  }
  overlap(pieces);
}

void IncrementalAxisConstraints::meetSymbols(AxisSymbol a, AxisSymbol b) {
  assert(a == resolve(a).front() && "symbol must be a root symbol");
  assert(b == resolve(b).front() && "symbol must be a root symbol");

  // Two overlapping digits can't be told apart once merged, so the class can
  // only be local.
  bool local = localSymbols.contains(a) || localSymbols.contains(b) ||
               overlappingOfRoot(a).contains(b);
  overlappingOfRoot(b);

  // The leader keeps its own set and takes over the other root's.
  AxisSymbol newLeader = *symbolUnion.unionSets(a, b);
  AxisSymbol merged = newLeader == a ? b : a;
  OverlapSet mergedOverlaps = std::move(overlappingSymbols[merged]);
  overlappingSymbols.erase(merged);
  localSymbols.erase(merged);
  appendOverlaps(mergedOverlaps, newLeader);
  if (local) {
    localSymbols.insert(newLeader);
  }
}

namespace {

using MergeConflict = IncrementalAxisConstraints::MergeConflict;
using SymbolSlice = IncrementalAxisConstraints::SymbolSlice;

// A digit of a resolved string, covering the dimension's strides from `low`
// to `high`.
struct Digit {
  AxisSymbol symbol;
  uint64_t low, high;
};

// A piece of the dimension that a digit of each side contains.
struct SharedPiece {
  size_t lhsDigit, rhsDigit;
  uint64_t low, high;
  MergeConflict conflict;
};

llvm::SmallVector<Digit> digitsOf(llvm::ArrayRef<AxisSymbol> symbols) {
  llvm::SmallVector<uint64_t> extents = llvm::map_to_vector(
      symbols, [](AxisSymbol symbol) { return symbol.getExtent(); });
  llvm::SmallVector<Digit> digits;
  for (auto [symbol, stride] : llvm::zip_equal(symbols, digitStrides(extents)))
    if (symbol.getExtent() != 1)
      digits.push_back({symbol, stride, stride * symbol.getExtent()});
  return digits;
}

// The largest range of strides inside both given ranges, if it isn't empty.
std::optional<std::pair<uint64_t, uint64_t>> sharedRange(uint64_t lhsLow,
                                                         uint64_t lhsHigh,
                                                         uint64_t rhsLow,
                                                         uint64_t rhsHigh) {
  uint64_t low = std::lcm(lhsLow, rhsLow);
  uint64_t high = std::gcd(lhsHigh, rhsHigh);
  if (high <= low || high % low != 0)
    return std::nullopt;
  return std::pair(low, high);
}

// The slice of `digit` between the dimension's strides `low` and `high`, if
// they overlap.
std::optional<SymbolSlice> sliceOf(const Digit &digit, uint64_t low,
                                   uint64_t high) {
  auto range = sharedRange(digit.low, digit.high, low, high);
  if (!range)
    return std::nullopt;
  auto [sliceLow, sliceHigh] = *range;
  return SymbolSlice{digit.symbol, sliceHigh / sliceLow, sliceLow / digit.low};
}

llvm::SmallVector<SymbolSlice> slicesBetween(llvm::ArrayRef<Digit> digits,
                                             uint64_t low, uint64_t high) {
  llvm::SmallVector<SymbolSlice> slices;
  for (const Digit &digit : digits)
    if (std::optional<SymbolSlice> slice = sliceOf(digit, low, high))
      slices.push_back(*slice);
  return slices;
}

// Why a stretch between `low` and `high` that no merge covers can't merge: a
// misplaced symbol in it, an overlapping piece inside it, a piece local on one
// side only, or else no piece at all.
MergeConflict conflictOf(const IncrementalAxisConstraints::MeetStretch &stretch,
                         const llvm::DenseSet<AxisSymbol> &misplaced,
                         llvm::ArrayRef<SharedPiece> pieces, uint64_t low,
                         uint64_t high) {
  auto isMisplaced = [&](const SymbolSlice &slice) {
    return misplaced.contains(slice.symbol);
  };
  if (llvm::any_of(stretch.lhs, isMisplaced) ||
      llvm::any_of(stretch.rhs, isMisplaced))
    return MergeConflict::Order;
  for (MergeConflict kind : {MergeConflict::Overlap, MergeConflict::Local})
    for (const SharedPiece &piece : pieces)
      if (piece.conflict == kind && piece.low % low == 0 &&
          high % piece.high == 0)
        return kind;
  return MergeConflict::Unaligned;
}

} // namespace

IncrementalAxisConstraints::MeetPlan
IncrementalAxisConstraints::planMeet(llvm::ArrayRef<AxisSymbol> a,
                                     llvm::ArrayRef<AxisSymbol> b,
                                     bool applyLocalEdgeBreaks) {
  llvm::SmallVector<AxisSymbol> lhs = resolve(a);
  llvm::SmallVector<AxisSymbol> rhs = resolve(b);
  uint64_t extent = extentOfList(lhs);
  assert(extent == extentOfList(rhs) && "met strings must have equal extent");

  MeetPlan plan;
  for (auto [side, other] : {std::pair(&lhs, &rhs), std::pair(&rhs, &lhs)})
    for (AxisSymbol symbol : *side)
      if (symbol.getExtent() == 1 && !llvm::is_contained(*other, symbol))
        plan.dropped.push_back(symbol);

  llvm::SmallVector<Digit> lhsDigits = digitsOf(lhs);
  llvm::SmallVector<Digit> rhsDigits = digitsOf(rhs);
  llvm::DenseSet<AxisSymbol> misplaced;
  for (const Digit &lhsDigit : lhsDigits)
    for (const Digit &rhsDigit : rhsDigits)
      if (lhsDigit.symbol == rhsDigit.symbol && lhsDigit.low != rhsDigit.low)
        misplaced.insert(lhsDigit.symbol);

  // Every piece some digit of each side contains. The pieces of one digit lie
  // on a chain with its bounds, so they never overlap each other.
  // Refreshing a digit's overlap set may add an entry to overlappingSymbols,
  // so the sets are read by reference only once every digit's is fresh.
  for (const Digit &digit : llvm::concat<const Digit>(lhsDigits, rhsDigits))
    overlappingOfRoot(digit.symbol);
  auto overlapsOf = [&](const Digit &digit) -> const OverlapSet & {
    return overlappingSymbols.find(digit.symbol)->second;
  };
  llvm::SmallVector<SharedPiece> pieces;
  for (auto [lhsIndex, lhsDigit] : llvm::enumerate(lhsDigits)) {
    const OverlapSet &lhsOverlaps = overlapsOf(lhsDigit);
    for (auto [rhsIndex, rhsDigit] : llvm::enumerate(rhsDigits)) {
      auto range =
          sharedRange(lhsDigit.low, lhsDigit.high, rhsDigit.low, rhsDigit.high);
      if (!range)
        continue;
      MergeConflict conflict = MergeConflict::None;
      if (misplaced.contains(lhsDigit.symbol) ||
          misplaced.contains(rhsDigit.symbol))
        conflict = MergeConflict::Order;
      else if (lhsOverlaps.contains(rhsDigit.symbol) ||
               overlapsOf(rhsDigit).contains(lhsDigit.symbol))
        conflict = MergeConflict::Overlap;
      else if (localEdgeBreaks && applyLocalEdgeBreaks &&
               localSymbols.contains(lhsDigit.symbol) !=
                   localSymbols.contains(rhsDigit.symbol))
        conflict = MergeConflict::Local;
      pieces.push_back(
          {lhsIndex, rhsIndex, range->first, range->second, conflict});
    }
  }

  // The conflict-free pieces, major-first, with the stretches between them.
  llvm::SmallVector<SharedPiece> merged =
      llvm::filter_to_vector(pieces, [](const SharedPiece &piece) {
        return piece.conflict == MergeConflict::None;
      });
  llvm::sort(merged, [](const SharedPiece &x, const SharedPiece &y) {
    return x.low > y.low;
  });
  auto addConflict = [&](uint64_t low, uint64_t high) {
    if (low == high)
      return;
    MeetStretch stretch = {slicesBetween(lhsDigits, low, high),
                           slicesBetween(rhsDigits, low, high),
                           MergeConflict::None};
    stretch.conflict = conflictOf(stretch, misplaced, pieces, low, high);
    plan.stretches.push_back(std::move(stretch));
  };
  uint64_t high = extent;
  for (const SharedPiece &piece : merged) {
    addConflict(piece.high, high);
    plan.stretches.push_back(
        {{*sliceOf(lhsDigits[piece.lhsDigit], piece.low, piece.high)},
         {*sliceOf(rhsDigits[piece.rhsDigit], piece.low, piece.high)},
         MergeConflict::None});
    high = piece.low;
  }
  addConflict(1, high);
  return plan;
}

void IncrementalAxisConstraints::applyMeet(const MeetPlan &plan,
                                           bool localizeConflicts) {
  for (AxisSymbol symbol : plan.dropped)
    factorInto(symbol, {});

  // Cut every sliced symbol into its pieces, each side in plan order, which is
  // major-first within each symbol. A symbol on both sides is never cut, so it
  // maps to itself from either side.
  llvm::DenseMap<std::pair<AxisSymbol, uint64_t>, AxisSymbol> pieceAt;
  llvm::DenseMap<AxisSymbol, size_t> lhsSliceCounts;
  for (bool isLhs : {true, false}) {
    llvm::MapVector<AxisSymbol, llvm::SmallVector<SymbolSlice>> slicesOf;
    for (const MeetStretch &stretch : plan.stretches)
      for (const SymbolSlice &slice : isLhs ? stretch.lhs : stretch.rhs)
        slicesOf[slice.symbol].push_back(slice);
    for (auto &[symbol, slices] : slicesOf) {
      if (isLhs)
        lhsSliceCounts[symbol] = slices.size();
      assert((isLhs || !lhsSliceCounts.contains(symbol) ||
              (slices.size() == 1 && lhsSliceCounts.at(symbol) == 1)) &&
             "a symbol on both sides is never cut");
      if (slices.size() == 1) {
        assert(slices.front().extent == symbol.getExtent() &&
               "slices of a symbol cover it");
        pieceAt[{symbol, 1}] = symbol;
        continue;
      }
      llvm::SmallVector<AxisSymbol> pieces;
      for (const SymbolSlice &slice : slices) {
        AxisSymbol piece = AxisSymbol::create(slice.extent);
        pieces.push_back(piece);
        pieceAt[{symbol, slice.stride}] = piece;
      }
      factorInto(symbol, pieces);
    }
  }

  auto piecesOf = [&](llvm::ArrayRef<SymbolSlice> slices) {
    return llvm::map_to_vector(slices, [&](const SymbolSlice &slice) {
      return pieceAt.at({slice.symbol, slice.stride});
    });
  };
  for (const MeetStretch &stretch : plan.stretches) {
    if (stretch.conflict == MergeConflict::None) {
      AxisSymbol lhs =
          pieceAt.at({stretch.lhs.front().symbol, stretch.lhs.front().stride});
      AxisSymbol rhs =
          pieceAt.at({stretch.rhs.front().symbol, stretch.rhs.front().stride});
      if (!(lhs == rhs))
        meetSymbols(lhs, rhs);
    } else if (localizeConflicts) {
      localize(piecesOf(stretch.lhs));
      localize(piecesOf(stretch.rhs));
    }
  }
}

llvm::SmallVector<IncrementalAxisConstraints::ConflictRange>
IncrementalAxisConstraints::conflicts(llvm::ArrayRef<AxisSymbol> a,
                                      llvm::ArrayRef<AxisSymbol> b) {
  MeetPlan plan = planMeet(a, b);
  llvm::SmallVector<ConflictRange> ranges;
  // The stride of everything minor to the stretches visited so far.
  uint64_t stride = extentOfList(resolve(a));
  for (const MeetStretch &stretch : plan.stretches) {
    uint64_t extent = stretch.extent();
    stride /= extent;
    if (stretch.conflict != MergeConflict::None)
      ranges.push_back({stride, extent, stretch.conflict});
  }
  return ranges;
}

void IncrementalAxisConstraints::meet(llvm::ArrayRef<AxisSymbol> a,
                                      llvm::ArrayRef<AxisSymbol> b) {
  applyMeet(planMeet(a, b), /*localizeConflicts=*/true);
}

static bool hasConflict(const IncrementalAxisConstraints::MeetPlan &plan) {
  return llvm::any_of(plan.stretches, [](const auto &stretch) {
    return stretch.conflict != MergeConflict::None;
  });
}

LogicalResult
IncrementalAxisConstraints::checkMeetNoLocalize(llvm::ArrayRef<AxisSymbol> a,
                                                llvm::ArrayRef<AxisSymbol> b) {
  return failure(hasConflict(planMeet(a, b)));
}

IncrementalAxisConstraints::MeetPlan
IncrementalAxisConstraints::partialMeetNoLocalize(llvm::ArrayRef<AxisSymbol> a,
                                                  llvm::ArrayRef<AxisSymbol> b,
                                                  bool applyLocalEdgeBreaks) {
  MeetPlan plan = planMeet(a, b, applyLocalEdgeBreaks);
  applyMeet(plan, /*localizeConflicts=*/false);
  return plan;
}

LogicalResult
IncrementalAxisConstraints::strictMeetNoLocalize(llvm::ArrayRef<AxisSymbol> a,
                                                 llvm::ArrayRef<AxisSymbol> b) {
  MeetPlan plan = planMeet(a, b);
  if (hasConflict(plan))
    return failure();
  applyMeet(plan, /*localizeConflicts=*/true);
  return success();
}

} // namespace mlir::enzyme::axis
