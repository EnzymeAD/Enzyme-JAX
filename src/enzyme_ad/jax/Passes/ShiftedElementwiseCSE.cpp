//===- ShiftedElementwiseCSE.cpp ------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Merge two elementwise computations that evaluate the same function on rows
// that overlap after a shift along one dimension.
//
//===----------------------------------------------------------------------===//

#include "src/enzyme_ad/jax/Passes/ShiftedElementwiseCSE.h"

#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "src/enzyme_ad/jax/Utils.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "shifted-elementwise-cse"

using namespace mlir;
using namespace mlir::enzyme;

namespace {

/// Bounds the number of pieces one leaf is decomposed into.
constexpr unsigned kMaxSegments = 32;

/// A run of rows along the shifted dimension. The rows are either the window
/// [starts, starts + sizes) of `source`, or a splat constant.
struct Segment {
  Value source;
  SmallVector<int64_t, 4> starts;
  SmallVector<int64_t, 4> sizes;
  Attribute splat;
};

using Segments = SmallVector<Segment, 0>;

/// A range of rows, [lo, hi).
struct Range {
  int64_t lo, hi;
  int64_t size() const { return hi - lo; }
};

/// The rows `rowsA` of one computation equal the rows `rowsA + shift` of the
/// other along `dim`.
struct Overlap {
  int64_t dim;
  int64_t shift;
  Range rowsA;
};

RankedTensorType getStaticType(Value v) {
  auto type = dyn_cast<RankedTensorType>(v.getType());
  return type && type.hasStaticShape() ? type : RankedTensorType();
}

/// Returns true if each element of the result depends only on the elements of
/// the operands at the same index.
bool isMergeable(Operation *op) {
  if (op->getNumResults() != 1 || op->getNumOperands() == 0 ||
      op->getNumRegions() != 0 || !isMemoryEffectFree(op) ||
      op->hasAttr("mhlo.sharding"))
    return false;
  if (!isa<stablehlo::SelectOp, stablehlo::ClampOp>(op) &&
      !stablehlo::hasTraitElementwise(op))
    return false;
  RankedTensorType type = getStaticType(op->getResult(0));
  if (!type || type.getRank() == 0)
    return false;
  return llvm::all_of(op->getOperands(), [&](Value operand) {
    RankedTensorType operandType = getStaticType(operand);
    return operandType && operandType.getShape() == type.getShape();
  });
}

bool isCommutative(Operation *op) {
  return op->hasTrait<OpTrait::IsCommutative>() ||
         op->hasTrait<hlo::OpTrait::IsCommutative>();
}

/// Append the rows of `v` inside the window [starts, starts + sizes) to
/// `segments`, looking through slices, concatenations and paddings.
void decompose(Value v, int64_t dim, SmallVector<int64_t, 4> starts,
               SmallVector<int64_t, 4> sizes, Segments &segments) {
  if (sizes[dim] == 0)
    return;

  auto emit = [&]() {
    if (!segments.empty()) {
      Segment &last = segments.back();
      bool contiguous = last.source == v;
      for (int64_t d = 0, e = starts.size(); contiguous && d < e; ++d)
        contiguous =
            d == dim ? last.starts[d] + last.sizes[d] == starts[d]
                     : last.starts[d] == starts[d] && last.sizes[d] == sizes[d];
      if (contiguous) {
        last.sizes[dim] += sizes[dim];
        return;
      }
    }
    segments.push_back({v, starts, sizes, {}});
  };
  auto emitSplat = [&](Attribute splat, int64_t rows) {
    if (rows == 0)
      return;
    if (!segments.empty() && segments.back().splat == splat) {
      segments.back().sizes[dim] += rows;
      return;
    }
    SmallVector<int64_t, 4> splatSizes = sizes;
    splatSizes[dim] = rows;
    segments.push_back({Value(), starts, splatSizes, splat});
  };

  SplatElementsAttr splat;
  if (matchPattern(v, m_Constant(&splat)))
    return emitSplat(splat.getSplatValue<Attribute>(), sizes[dim]);

  if (segments.size() >= kMaxSegments)
    return emit();

  if (auto slice = v.getDefiningOp<stablehlo::SliceOp>()) {
    if (llvm::any_of(slice.getStrides(), [](int64_t s) { return s != 1; }))
      return emit();
    for (auto [start, offset] : llvm::zip(starts, slice.getStartIndices()))
      start += offset;
    return decompose(slice.getOperand(), dim, starts, sizes, segments);
  }

  if (auto concat = v.getDefiningOp<stablehlo::ConcatenateOp>()) {
    int64_t concatDim = concat.getDimension();
    if (concatDim != dim)
      return emit();
    int64_t offset = 0, lo = starts[dim], hi = starts[dim] + sizes[dim];
    for (Value operand : concat.getOperands()) {
      int64_t rows = cast<RankedTensorType>(operand.getType()).getDimSize(dim);
      int64_t from = std::max(lo, offset), to = std::min(hi, offset + rows);
      if (from < to) {
        SmallVector<int64_t, 4> subStarts = starts, subSizes = sizes;
        subStarts[dim] = from - offset;
        subSizes[dim] = to - from;
        decompose(operand, dim, subStarts, subSizes, segments);
      }
      offset += rows;
    }
    return;
  }

  if (auto pad = v.getDefiningOp<stablehlo::PadOp>()) {
    SplatElementsAttr value;
    if (!matchPattern(pad.getPaddingValue(), m_Constant(&value)))
      return emit();
    for (int64_t d = 0, e = starts.size(); d < e; ++d) {
      int64_t low = pad.getEdgePaddingLow()[d];
      int64_t high = pad.getEdgePaddingHigh()[d];
      if (pad.getInteriorPadding()[d] != 0 || low < 0 || high < 0 ||
          (d != dim && (low != 0 || high != 0)))
        return emit();
    }
    int64_t low = pad.getEdgePaddingLow()[dim];
    int64_t rows =
        cast<RankedTensorType>(pad.getOperand().getType()).getDimSize(dim);
    int64_t lo = starts[dim], hi = starts[dim] + sizes[dim];
    Attribute padding = value.getSplatValue<Attribute>();
    emitSplat(padding, std::max<int64_t>(0, std::min(hi, low) - lo));
    int64_t from = std::max(lo, low), to = std::min(hi, low + rows);
    if (from < to) {
      SmallVector<int64_t, 4> subStarts = starts, subSizes = sizes;
      subStarts[dim] = from - low;
      subSizes[dim] = to - from;
      decompose(pad.getOperand(), dim, subStarts, subSizes, segments);
    }
    emitSplat(padding, std::max<int64_t>(0, hi - std::max(lo, low + rows)));
    return;
  }

  emit();
}

Segments decompose(Value v, int64_t dim, Range rows) {
  ArrayRef<int64_t> shape = cast<RankedTensorType>(v.getType()).getShape();
  SmallVector<int64_t, 4> starts(shape.size(), 0), sizes(shape);
  starts[dim] = rows.lo;
  sizes[dim] = rows.size();
  Segments segments;
  decompose(v, dim, starts, sizes, segments);
  return segments;
}

/// Returns true if `a` and `b` read the same source through windows that differ
/// only along `dim`.
bool sameSource(const Segment &a, const Segment &b, int64_t dim) {
  if (!a.source || a.source != b.source)
    return false;
  for (int64_t d = 0, e = a.starts.size(); d < e; ++d)
    if (d != dim && (a.starts[d] != b.starts[d] || a.sizes[d] != b.sizes[d]))
      return false;
  return true;
}

/// Returns the longest run of rows r such that row r of `a` equals row
/// r + shift of `b`.
Range findEqualRows(const Segments &a, const Segments &b, int64_t dim,
                    int64_t shift) {
  Range best{0, 0}, current{0, 0};
  int64_t beginA = 0;
  for (const Segment &segA : a) {
    int64_t endA = beginA + segA.sizes[dim];
    int64_t beginB = -shift;
    for (const Segment &segB : b) {
      int64_t endB = beginB + segB.sizes[dim];
      Range rows{std::max(beginA, beginB), std::min(endA, endB)};
      bool equal = segA.splat ? segA.splat == segB.splat
                              : sameSource(segA, segB, dim) &&
                                    segA.starts[dim] - beginA ==
                                        segB.starts[dim] - beginB;
      if (rows.lo < rows.hi && equal) {
        if (current.hi == rows.lo && current.size() > 0)
          current.hi = rows.hi;
        else
          current = rows;
        if (current.size() > best.size())
          best = current;
      }
      beginB = endB;
    }
    beginA = endA;
  }
  return best;
}

/// Two structurally equal computations, as pairs of corresponding values.
struct Match {
  struct Pair {
    Operation *other;
    /// The operands of `other`, in the order matching the first operation.
    SmallVector<Value, 3> operands;
  };
  llvm::MapVector<Operation *, Pair> ops;
  llvm::SmallSetVector<std::pair<Value, Value>, 16> leaves;
};

class Merger {
public:
  Merger(Block &block, int64_t minOps, PatternRewriter &rewriter,
         BlockOpOrder *blockOrder)
      : block(block), minOps(minOps), rewriter(rewriter),
        blockOrder(blockOrder) {}

  bool tryMerge(Operation *a, Operation *b);

private:
  bool isBefore(Operation *a, Operation *b) const {
    return blockOrder ? blockOrder->isBeforeInBlock(a, b)
                      : a->isBeforeInBlock(b);
  }

  Operation *getInterior(Value v) const {
    Operation *op = v.getDefiningOp();
    return op && op->getBlock() == &block && isMergeable(op) ? op : nullptr;
  }

  /// Pair the operations computing `a` and `b`. Fails if the computations
  /// differ.
  bool match(Value a, Value b, Match &result) {
    if (a.getType() != b.getType())
      return false;
    Operation *opA = getInterior(a), *opB = getInterior(b);
    if (!opA || !opB) {
      result.leaves.insert({a, b});
      return true;
    }
    auto it = result.ops.find(opA);
    if (it != result.ops.end())
      return it->second.other == opB;
    if (opA == opB || opA->getName() != opB->getName() ||
        !opA->getName().compareOpProperties(opA->getPropertiesStorage(),
                                            opB->getPropertiesStorage()))
      return false;

    Match::Pair pair{opB, SmallVector<Value, 3>(opB->getOperands())};
    if (isCommutative(opA) && pair.operands.size() == 2 &&
        shouldSwap(opA->getOperand(0), opA->getOperand(1), pair.operands[0],
                   pair.operands[1]))
      std::swap(pair.operands[0], pair.operands[1]);
    for (auto [operandA, operandB] :
         llvm::zip(opA->getOperands(), pair.operands))
      if (!match(operandA, operandB, result))
        return false;
    // Inserted after its operands, so `ops` is in topological order.
    result.ops.insert({opA, std::move(pair)});
    return true;
  }

  /// Returns true if the operands (a0, a1) of a commutative operation
  /// correspond to (b1, b0) rather than to (b0, b1).
  bool shouldSwap(Value a0, Value a1, Value b0, Value b1) {
    if (!haveSameKind(a0, b0))
      return true;
    if (getInterior(a0) || getInterior(a1) || getInterior(b0) ||
        getInterior(b1))
      return false;
    // The average u[i] + u[i + 1] may be written u[i] + u[i - 1] at the other
    // face. Only one of the two orders has the same shift for both operands.
    ArrayRef<int64_t> shape = cast<RankedTensorType>(a0.getType()).getShape();
    return !findOverlap({{a0, b0}, {a1, b1}}, shape) &&
           findOverlap({{a0, b1}, {a1, b0}}, shape);
  }

  /// Returns true if `a` and `b` can correspond, judging by the operations that
  /// define them.
  bool haveSameKind(Value a, Value b) const {
    Operation *opA = getInterior(a), *opB = getInterior(b);
    if (opA && opB)
      return opA->getName() == opB->getName();
    return !opA && !opB &&
           matchPattern(a, m_Constant()) == matchPattern(b, m_Constant());
  }

  /// Find the shift with the longest run of rows on which every pair of leaves
  /// agrees.
  std::optional<Overlap>
  findOverlap(ArrayRef<std::pair<Value, Value>> leafPairs,
              ArrayRef<int64_t> shape) {
    std::optional<Overlap> best;
    for (int64_t dim = 0, rank = shape.size(); dim < rank; ++dim) {
      int64_t rows = shape[dim];
      SmallVector<std::pair<Segments, Segments>> leaves;
      for (auto [a, b] : leafPairs)
        leaves.push_back({decompose(a, dim, Range{0, rows}),
                          decompose(b, dim, Range{0, rows})});

      // A shift must align some common source of a pair of leaves, so the first
      // pair that is not constant lists every possibility.
      llvm::SmallSetVector<int64_t, 8> shifts;
      for (auto &[segsA, segsB] : leaves) {
        if (llvm::all_of(segsA, [](const Segment &s) { return !!s.splat; }))
          continue;
        int64_t beginA = 0;
        for (const Segment &a : segsA) {
          int64_t beginB = 0;
          for (const Segment &b : segsB) {
            if (sameSource(a, b, dim)) {
              int64_t shift =
                  (a.starts[dim] - beginA) - (b.starts[dim] - beginB);
              if (shift != 0 && std::abs(shift) < rows)
                shifts.insert(shift);
            }
            beginB += b.sizes[dim];
          }
          beginA += a.sizes[dim];
        }
        break;
      }

      for (int64_t shift : shifts) {
        Range common{0, rows};
        for (auto &[segsA, segsB] : leaves) {
          Range equal = findEqualRows(segsA, segsB, dim, shift);
          common.lo = std::max(common.lo, equal.lo);
          common.hi = std::min(common.hi, equal.hi);
          if (common.lo >= common.hi)
            break;
        }
        if (common.lo < common.hi &&
            (!best ||
             common.size() * shape[best->dim] > best->rowsA.size() * rows))
          best = Overlap{dim, shift, common};
      }
    }
    return best;
  }

  /// Build the rows described by `segments`.
  Value materialize(Location loc, const Segments &segments, int64_t dim,
                    Type elementType) {
    SmallVector<Value> pieces;
    for (const Segment &segment : segments) {
      if (segment.splat) {
        auto type = RankedTensorType::get(segment.sizes, elementType);
        pieces.push_back(stablehlo::ConstantOp::create(
            rewriter, loc, SplatElementsAttr::get(type, segment.splat)));
        continue;
      }
      if (segment.sizes ==
          cast<RankedTensorType>(segment.source.getType()).getShape()) {
        pieces.push_back(segment.source);
        continue;
      }
      SmallVector<int64_t> limits, strides(segment.sizes.size(), 1);
      for (auto [start, size] : llvm::zip(segment.starts, segment.sizes))
        limits.push_back(start + size);
      pieces.push_back(stablehlo::SliceOp::create(
          rewriter, loc, segment.source, segment.starts, limits, strides));
    }
    if (pieces.size() == 1)
      return pieces.front();
    return stablehlo::ConcatenateOp::create(rewriter, loc, pieces, dim);
  }

  Block &block;
  int64_t minOps;
  PatternRewriter &rewriter;
  BlockOpOrder *blockOrder;
};

bool Merger::tryMerge(Operation *a, Operation *b) {
  Match m;
  if (!match(a->getResult(0), b->getResult(0), m) ||
      static_cast<int64_t>(m.ops.size()) < minOps)
    return false;

  // An operation on both sides would have to be computed at two shifts.
  llvm::SmallPtrSet<Operation *, 32> cone;
  for (auto &[opA, pair] : m.ops)
    cone.insert(opA);
  for (auto &[opA, pair] : m.ops)
    if (!cone.insert(pair.other).second)
      return false;

  auto type = cast<RankedTensorType>(a->getResult(0).getType());
  std::optional<Overlap> overlap =
      findOverlap(m.leaves.getArrayRef(), type.getShape());
  if (!overlap)
    return false;
  int64_t dim = overlap->dim, rows = type.getDimSize(dim);
  Range common = overlap->rowsA;
  // The merged computation has 2 * rows - common rows. Require it to save at
  // least half of one copy.
  if (2 * common.size() < rows)
    return false;

  // The rows of `b` before and after the common rows surround those of `a`,
  // so that inputs read from one array stay contiguous.
  Range lowB{0, common.lo + overlap->shift};
  Range highB{common.hi + overlap->shift, rows};
  int64_t mergedRows = lowB.size() + rows + highB.size();

  SmallVector<Segments> leafSegments;
  llvm::SetVector<Operation *> dependencies;
  BackwardSliceOptions options;
  options.inclusive = true;
  options.omitBlockArguments = true;
  options.omitUsesFromAbove = false;
  options.filter = [&](Operation *op) { return op->getBlock() == &block; };
  for (auto [leafA, leafB] : m.leaves) {
    Segments segments;
    auto append = [&](Value leaf, Range range) {
      SmallVector<int64_t, 4> starts(type.getRank(), 0), sizes(type.getShape());
      starts[dim] = range.lo;
      sizes[dim] = range.size();
      decompose(leaf, dim, starts, sizes, segments);
    };
    append(leafB, lowB);
    append(leafA, Range{0, rows});
    append(leafB, highB);
    for (const Segment &segment : segments) {
      Operation *def =
          segment.source ? segment.source.getDefiningOp() : nullptr;
      if (def && def->getBlock() == &block &&
          failed(getBackwardSlice(def, &dependencies, options)))
        return false;
    }
    leafSegments.push_back(std::move(segments));
  }
  if (llvm::any_of(dependencies,
                   [&](Operation *op) { return cone.contains(op); }))
    return false;

  // Insert before the first user outside the two computations, and move the
  // inputs defined after that point above it.
  Operation *insertionPoint = nullptr;
  for (Operation *op : cone)
    for (Operation *user : op->getUsers()) {
      Operation *ancestor = block.findAncestorOpInBlock(*user);
      if (!ancestor || cone.contains(ancestor))
        continue;
      if (!insertionPoint || isBefore(ancestor, insertionPoint))
        insertionPoint = ancestor;
    }
  if (!insertionPoint)
    return false;
  SmallVector<Operation *> toMove;
  for (Operation *op : dependencies) {
    if (isBefore(op, insertionPoint))
      continue;
    if (!isMemoryEffectFree(op))
      return false;
    toMove.push_back(op);
  }
  llvm::sort(toMove,
             [&](Operation *x, Operation *y) { return isBefore(x, y); });
  for (Operation *op : toMove)
    rewriter.moveOpBefore(op, insertionPoint);

  LLVM_DEBUG(llvm::dbgs() << "merging " << m.ops.size() << " ops along dim "
                          << dim << " with shift " << overlap->shift << ": 2 x "
                          << rows << " rows -> " << mergedRows << "\n");

  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(insertionPoint);
  auto elementTypeOf = [](Value v) {
    return cast<RankedTensorType>(v.getType()).getElementType();
  };
  llvm::DenseMap<std::pair<Value, Value>, Value> leafValues;
  for (auto [leaf, segments] : llvm::zip(m.leaves, leafSegments))
    leafValues[leaf] =
        materialize(a->getLoc(), segments, dim, elementTypeOf(leaf.first));

  SmallVector<int64_t> mergedShape(type.getShape());
  mergedShape[dim] = mergedRows;
  IRMapping mapping;
  for (auto &[opA, pair] : m.ops) {
    OperationState state(opA->getLoc(), opA->getName());
    for (auto [operandA, operandB] :
         llvm::zip(opA->getOperands(), pair.operands))
      state.operands.push_back(mapping.contains(operandA)
                                   ? mapping.lookup(operandA)
                                   : leafValues.lookup({operandA, operandB}));
    state.addTypes(
        RankedTensorType::get(mergedShape, elementTypeOf(opA->getResult(0))));
    // Discardable attributes may state facts that hold only for `opA`.
    for (NamedAttribute attr : opA->getAttrs())
      if (!opA->getDiscardableAttr(attr.getName()))
        state.attributes.append(attr.getName(), attr.getValue());
    mapping.map(opA->getResult(0), rewriter.create(state)->getResult(0));
  }

  auto extract = [&](Value all, ArrayRef<Range> ranges) {
    Segments segments;
    for (Range range : ranges) {
      SmallVector<int64_t, 4> starts(type.getRank(), 0), sizes(type.getShape());
      starts[dim] = range.lo;
      sizes[dim] = range.size();
      decompose(all, dim, starts, sizes, segments);
    }
    return materialize(all.getLoc(), segments, dim, elementTypeOf(all));
  };
  auto replace = [&](Operation *op, Value all, ArrayRef<Range> ranges) {
    auto isOutside = [&](Operation *user) { return !cone.contains(user); };
    if (llvm::none_of(op->getUsers(), isOutside))
      return;
    rewriter.replaceUsesWithIf(
        op->getResult(0), extract(all, ranges),
        [&](OpOperand &use) { return isOutside(use.getOwner()); });
  };
  int64_t beginA = lowB.size(), endA = beginA + rows;
  for (auto &[opA, pair] : m.ops) {
    Value all = mapping.lookup(opA->getResult(0));
    replace(opA, all, Range{beginA, endA});
    replace(pair.other, all,
            {Range{0, beginA}, Range{beginA + common.lo, beginA + common.hi},
             Range{endA, mergedRows}});
  }
  // Users come after their operands in `ops`.
  for (auto &[opA, pair] : llvm::reverse(m.ops)) {
    rewriter.eraseOp(opA);
    rewriter.eraseOp(pair.other);
  }
  return true;
}

} // namespace

LogicalResult mlir::enzyme::mergeShiftedElementwise(Value a, Value b,
                                                    int64_t minOps,
                                                    PatternRewriter &rewriter,
                                                    BlockOpOrder *blockOrder) {
  Operation *opA = a.getDefiningOp(), *opB = b.getDefiningOp();
  if (!opA || !opB || opA == opB || opA->getName() != opB->getName() ||
      opA->getBlock() != opB->getBlock() || !isMergeable(opA) ||
      !isMergeable(opB))
    return failure();
  Merger merger(*opA->getBlock(), minOps, rewriter, blockOrder);
  return success(merger.tryMerge(opA, opB));
}
