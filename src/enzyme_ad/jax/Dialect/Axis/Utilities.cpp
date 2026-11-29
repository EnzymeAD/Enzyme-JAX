#include "Utilities.h"

#include <algorithm>
#include <cstdint>
#include <numeric>

#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"

#define DEBUG_TYPE "enzyme-axis-utilities"

namespace mlir::enzyme::axis {

ParseResult parseVariadicWithTypes(
    OpAsmParser &parser,
    SmallVectorImpl<OpAsmParser::UnresolvedOperand> &operands,
    SmallVectorImpl<Type> &types) {
  if (parser.parseLParen()) {
    return failure();
  }

  if (succeeded(parser.parseOptionalRParen())) {
    return success();
  }

  while (true) {
    OpAsmParser::UnresolvedOperand operand;
    if (parser.parseOperand(operand)) {
      return failure();
    }
    operands.push_back(operand);
    Type type;
    if (parser.parseColonType(type)) {
      return failure();
    }
    types.push_back(type);

    if (succeeded(parser.parseOptionalComma())) {
      continue;
    }
    if (parser.parseRParen()) {
      return failure();
    }
    break;
  }

  return success();
}

void printVariadicWithTypes(OpAsmPrinter &printer, Operation *op,
                            OperandRange operands, TypeRange types) {
  printer << '(';
  llvm::interleaveComma(llvm::zip(operands, types), printer, [&](auto pair) {
    auto [operand, type] = pair;
    printer << operand << " : " << type;
  });
  printer << ')';
}

// Refreshes one operation in-place and reports whether any result type changed.
// Uses InferTypeOpInterface so result types stay driven by op attributes.
static FailureOr<bool> refreshResultTypesInPlace(Operation *op) {
  auto inferIface = dyn_cast<InferTypeOpInterface>(op);
  if (!inferIface) {
    return false;
  }

  SmallVector<Type> inferredResultTypes;
  if (failed(inferIface.inferReturnTypes(
          op->getContext(), op->getLoc(), op->getOperands(),
          op->getAttrDictionary(), op->getPropertiesStorage(), op->getRegions(),
          inferredResultTypes))) {
    return op->emitOpError()
           << "failed to infer return types during type propagation";
  }

  bool changed = false;
  for (auto [result, inferredType] :
       llvm::zip_equal(op->getResults(), inferredResultTypes)) {
    if (result.getType() == inferredType) {
      continue;
    }
    result.setType(inferredType);
    changed = true;
  }
  return changed;
}

// Uses type-specific semantics
bool areAxesEquivalent(TypedValue<AxisTypeInterface> lhs,
                       TypedValue<AxisTypeInterface> rhs) {
  if (lhs.getType() != rhs.getType()) {
    return false;
  }
  auto lhsAxisIface = lhs.getType();
  return lhsAxisIface.equivalent(lhs, rhs);
}

bool areAxesDisjoint(TypedValue<AxisTypeInterface> lhs,
                     TypedValue<AxisTypeInterface> rhs) {
  if (lhs.getType() != rhs.getType()) {
    return true;
  }
  auto lhsAxisIface = lhs.getType();
  return lhsAxisIface.disjoint(lhs, rhs);
}

// Tests if two axis factors are disjoint members of some valid factorization
// of a shared source axis, or are from disjoint axes. Returns false
// when factors share non-equivalent but non-disjoint axes.
bool arePairwiseFactorsDisjoint(
    TypedValue<AxisFactorType> lhsFactor, TypedValue<AxisFactorType> rhsFactor,
    TypedValue<AxisTypeInterface> lhsProvenanceAxis,
    TypedValue<AxisTypeInterface> rhsProvenanceAxis) {
  auto lhsType = lhsFactor.getType();
  auto rhsType = rhsFactor.getType();

  TypedValue<AxisTypeInterface> lhsAxis;
  if (lhsProvenanceAxis) {
    lhsAxis = lhsProvenanceAxis;
  } else {
    auto lhsProvenance = getFactorProvenanceAxis(lhsFactor);
    assert(succeeded(lhsProvenance) && "factor must have a provenance axis");
    if (failed(lhsProvenance)) {
      return false;
    }
    lhsAxis = *lhsProvenance;
  }

  TypedValue<AxisTypeInterface> rhsAxis;
  if (rhsProvenanceAxis) {
    rhsAxis = rhsProvenanceAxis;
  } else {
    auto rhsProvenance = getFactorProvenanceAxis(rhsFactor);
    assert(succeeded(rhsProvenance) && "factor must have a provenance axis");
    if (failed(rhsProvenance)) {
      return false;
    }
    rhsAxis = *rhsProvenance;
  }

  // Factors from non-interfering axes are disjoint by definition
  if (areAxesDisjoint(lhsAxis, rhsAxis)) {
    return true;
  }
  // If axes are interfering but not equivalent we don't
  // know how their interference works, and cannot
  // prove disjointness.
  if (!areAxesEquivalent(lhsAxis, rhsAxis)) {
    return false;
  }

  AxisStrideT majorStride = lhsType.getStride();
  AxisExtentT majorExtent = lhsType.getExtent();
  AxisStrideT minorStride = rhsType.getStride();
  AxisExtentT minorExtent = rhsType.getExtent();
  if (majorStride < minorStride) {
    std::swap(majorStride, minorStride);
    std::swap(majorExtent, minorExtent);
  }

  (void)majorExtent;
  AxisExtentT minorSpan = minorStride * minorExtent;
  if (majorStride < minorSpan) {
    return false;
  }
  if ((majorStride % minorSpan) != 0) {
    return false;
  }
  return true;
}

// Asserts an axis (not factor) type and gets the extent.
int64_t getAxisExtent(TypedValue<AxisTypeInterface> axis) {
  return static_cast<int64_t>(axis.getType().extent());
}

int getAxisDimIndex(TypedValue<ShapeAxisType> axis) {
  return static_cast<int>(axis.getType().getAxisIndex());
}

// Asserts a factor type and gets the extent.
int64_t getFactorExtent(TypedValue<AxisFactorType> factor) {
  return static_cast<int64_t>(factor.getType().getExtent());
}

// Asserts a factor type and gets the stride.
int64_t getFactorStride(TypedValue<AxisFactorType> factor) {
  return static_cast<int64_t>(factor.getType().getStride());
}

// Asserts a segment type and gets the extent.
// Returns the defining op for a canonical axis SSA value.
FailureOr<Operation *> getAxisProvenanceOp(Value axis) {
  auto result = dyn_cast<OpResult>(axis);
  if (!result) {
    return failure();
  }
  return result.getOwner();
}

// Returns the defining source axis for a factor value.
FailureOr<TypedValue<AxisTypeInterface>>
getFactorProvenanceAxis(TypedValue<AxisFactorType> factor) {
  if (auto axisFactor = factor.getDefiningOp<AxisFactorOp>()) {
    auto axisValue = axisFactor.getAxis();
    return castTypedValue<AxisTypeInterface>(axisValue, "AxisTypeInterface");
  }
  return failure();
}

// Returns the factor list used to build a factor-product SSA value.
FailureOr<llvm::SmallVector<::mlir::TypedValue<AxisFactorType>>>
getProductProvenanceFactors(TypedValue<FactorGroupType> factorProduct) {
  auto productOp = factorProduct.getDefiningOp<AxisProductOp>();
  if (!productOp) {
    return failure();
  }
  return castTypedValueList<AxisFactorType>(ValueRange(productOp.getFactors()),
                                            "AxisFactorType");
}

// Returns the product of extents for a factor-product SSA value.
FailureOr<uint64_t>
getFactorGroupExtent(TypedValue<FactorGroupType> factorProduct) {
  auto factors = getProductProvenanceFactors(factorProduct);
  if (failed(factors)) {
    return failure();
  }

  uint64_t extent = 1;
  for (Value factor : *factors) {
    auto factorType = dyn_cast<AxisFactorType>(factor.getType());
    if (!factorType) {
      return failure();
    }
    extent *= factorType.getExtent();
  }

  return extent;
}

// Checks factor compatibility and pairwise non-overlap metadata.
bool areFactorsDisjoint(
    llvm::ArrayRef<::mlir::TypedValue<AxisFactorType>> factors) {
  if (factors.empty()) {
    return true;
  }

  assert(factors.size() < 100 &&
         "factor disjointness uses quadratic pairwise checks");

  // Cache provenance once so pairwise checks remain pure and cheap.
  SmallVector<TypedValue<AxisTypeInterface>> cachedProvenances;
  cachedProvenances.reserve(factors.size());
  for (auto factor : factors) {
    assert(getFactorExtent(factor) > 0 && "factor extent must be positive");
    assert(getFactorStride(factor) > 0 && "factor stride must be positive");

    auto provenance = getFactorProvenanceAxis(factor);
    assert(succeeded(provenance) && "factor must have a provenance axis");
    cachedProvenances.push_back(*provenance);
  }

  for (size_t i = 0; i < cachedProvenances.size(); ++i) {
    for (size_t j = i + 1; j < cachedProvenances.size(); ++j) {
      if (areAxesDisjoint(cachedProvenances[i], cachedProvenances[j])) {
        continue;
      }
      if (!arePairwiseFactorsDisjoint(factors[i], factors[j],
                                      cachedProvenances[i],
                                      cachedProvenances[j])) {
        return false;
      }
    }
  }

  return true;
}

// From a list of factors known to be from the same axis,
// creates a list of pairs indicating the maximum factor ranges.
// Ranges are gauranteed to be return in major-first order.
llvm::SmallVector<std::pair<int64_t, int64_t>>
build_max_factors(TypedValueArrayRef<AxisFactorType> factors) {
  if (factors.empty()) {
    return {};
  }
  // convert into intervals
  llvm::SmallVector<std::pair<int64_t, int64_t>> factor_pairs;
  for (TypedValue<AxisFactorType> factor : factors) {
    auto factorType = factor.getType();
    int64_t extent = static_cast<int64_t>(factorType.getExtent());
    int64_t stride = static_cast<int64_t>(factorType.getStride());
    factor_pairs.push_back({extent, stride});
  }
  // sort intervals by stride
  std::sort(
      factor_pairs.begin(), factor_pairs.end(),
      [](const auto &lhs, const auto &rhs) { return lhs.second > rhs.second; });

  llvm::SmallVector<std::pair<int64_t, int64_t>> max_factors;
  std::pair<int64_t, int64_t> current_factor = factor_pairs[0];
  for (size_t i = 1; i < factor_pairs.size(); ++i) {
    // if the stride of the current factor = stride * extent of the next factor,
    // they can be combined.
    const auto &next_factor = factor_pairs[i];
    if (current_factor.second == next_factor.first * next_factor.second) {
      current_factor.first *= next_factor.first;
      current_factor.second = next_factor.second;
    } else {
      max_factors.push_back(current_factor);
      current_factor = next_factor;
    }
  }
  max_factors.push_back(current_factor);
  return max_factors;
}

llvm::SmallVector<std::pair<int64_t, int64_t>>
build_max_factors(ValueRange factors) {
  if (factors.empty()) {
    return {};
  }
  llvm::SmallVector<TypedValue<AxisFactorType>> typedFactors;
  typedFactors.reserve(factors.size());
  for (Value factor : factors) {
    typedFactors.push_back(
        castTypedValue<AxisFactorType>(factor, "AxisFactorType"));
  }
  return build_max_factors(TypedValueArrayRef<AxisFactorType>(typedFactors));
}

// Compares two factor lists as index-space descriptors, ignoring ordering.
// This is multiset equality over (extent, stride, provenance-axis
// equivalence) and is intentionally permutation-invariant.
bool areFactorIndexSpacesEqual(TypedValueArrayRef<AxisFactorType> lhsFactors,
                               TypedValueArrayRef<AxisFactorType> rhsFactors) {
  // Extent-1 factors are multiplicatively neutral: they never affect which
  // real index space a list of factors covers, so whether one is present on
  // either side (or on neither) is irrelevant here. This is what lets
  // dropUnitFactors physically omit them from one side without the other
  // side (e.g. DistributedCollectiveOp::verify()'s own always-present,
  // one-factor-per-tensor-dimension expectation) being considered a
  // mismatch.
  SmallVector<TypedValue<AxisFactorType>> lhsNoUnit, rhsNoUnit;
  llvm::copy_if(lhsFactors, std::back_inserter(lhsNoUnit),
                [](TypedValue<AxisFactorType> factor) {
                  return getFactorExtent(factor) != 1;
                });
  llvm::copy_if(rhsFactors, std::back_inserter(rhsNoUnit),
                [](TypedValue<AxisFactorType> factor) {
                  return getFactorExtent(factor) != 1;
                });
  lhsFactors = lhsNoUnit;
  rhsFactors = rhsNoUnit;

  struct AxisFactors {
    TypedValue<AxisTypeInterface> provenance;
    SmallVector<Value> lhsFactors;
    SmallVector<Value> rhsFactors;
  };

  auto addFactorsToBuckets = [](TypedValueArrayRef<AxisFactorType> factors,
                                bool isLhs,
                                SmallVectorImpl<AxisFactors> &grouped) {
    for (TypedValue<AxisFactorType> factor : factors) {
      auto provenance = getFactorProvenanceAxis(factor);
      if (failed(provenance)) {
        return false;
      }

      bool inserted = false;
      for (AxisFactors &bucket : grouped) {
        if (areAxesEquivalent(bucket.provenance, *provenance)) {
          if (isLhs) {
            bucket.lhsFactors.push_back(factor);
          } else {
            bucket.rhsFactors.push_back(factor);
          }
          inserted = true;
          break;
        }
      }
      if (!inserted) {
        AxisFactors bucket;
        bucket.provenance = *provenance;
        if (isLhs) {
          bucket.lhsFactors.push_back(factor);
        } else {
          bucket.rhsFactors.push_back(factor);
        }
        grouped.push_back(std::move(bucket));
      }
    }
    return true;
  };

  SmallVector<AxisFactors> grouped;
  if (!addFactorsToBuckets(lhsFactors, /*isLhs=*/true, grouped) ||
      !addFactorsToBuckets(rhsFactors, /*isLhs=*/false, grouped)) {
    return false;
  }

  for (AxisFactors &bucket : grouped) {
    auto lhsMaxFactors = build_max_factors(ValueRange(bucket.lhsFactors));
    auto rhsMaxFactors = build_max_factors(ValueRange(bucket.rhsFactors));
    if (lhsMaxFactors != rhsMaxFactors) {
      return false;
    }
  }

  return true;
}

// Compares two factor lists structurally, preserving list order.
// This requires matching length and pairwise equality of
// (provenance-axis equivalence, extent, stride).
bool areFactorListsStructurallyEqual(
    TypedValueArrayRef<AxisFactorType> lhsFactors,
    TypedValueArrayRef<AxisFactorType> rhsFactors, bool respectShapeTypes) {
  if (lhsFactors.size() != rhsFactors.size()) {
    return false;
  }

  for (auto [lhsFactor, rhsFactor] : llvm::zip(lhsFactors, rhsFactors)) {
    auto lhsProvenance = getFactorProvenanceAxis(lhsFactor);
    auto rhsProvenance = getFactorProvenanceAxis(rhsFactor);
    if (failed(lhsProvenance) || failed(rhsProvenance)) {
      return false;
    }
    bool axes_ok = areAxesEquivalent(*lhsProvenance, *rhsProvenance);

    if (!respectShapeTypes) {
      // if we are two shape axes, then they are OK if they have the same
      // axis index
      ShapeAxisType lhsShape =
          dyn_cast<ShapeAxisType>((*lhsProvenance).getType());
      ShapeAxisType rhsShape =
          dyn_cast<ShapeAxisType>((*rhsProvenance).getType());
      if (lhsShape && rhsShape) {
        axes_ok = lhsShape.getAxisIndex() == rhsShape.getAxisIndex();
      }
    }
    if (!axes_ok) {
      return false;
    }

    if (getFactorExtent(lhsFactor) != getFactorExtent(rhsFactor)) {
      return false;
    }
    if (getFactorStride(lhsFactor) != getFactorStride(rhsFactor)) {
      return false;
    }
  }

  return true;
}

// Checks that factors reconstruct the full source axis extent.
bool areFactorsComplete(TypedValue<AxisTypeInterface> axis,
                        TypedValueArrayRef<AxisFactorType> factors) {
  if (factors.empty() || !areFactorsDisjoint(factors)) {
    return false;
  }

  // Given disjointness, we are complete iff all factors belong to the target
  // axis and their extents cover the whole source-axis extent.
  uint64_t product = 1;
  for (TypedValue<AxisFactorType> factor : factors) {
    auto provenance = getFactorProvenanceAxis(factor);
    assert(succeeded(provenance) && "factor must have a provenance axis");
    assert(*provenance == axis && "factor must belong to the target axis");
    if (*provenance != axis)
      return false; // for non-debug builds

    product *= static_cast<uint64_t>(getFactorExtent(factor));
  }

  return product == static_cast<uint64_t>(getAxisExtent(axis));
}

FailureOr<llvm::SmallVector<::mlir::TypedValue<AxisFactorType>>>
flattenGroupsToFactors(TypedValueArrayRef<FactorGroupType> factorGroups) {
  llvm::SmallVector<::mlir::TypedValue<AxisFactorType>> flattenedFactors;
  for (auto group : factorGroups) {
    auto factors = getProductProvenanceFactors(group);
    if (failed(factors)) {
      return failure();
    }
    flattenedFactors.append(factors->begin(), factors->end());
  }
  return flattenedFactors;
}

FailureOr<bool>
areFactorGroupsDisjoint(TypedValueArrayRef<FactorGroupType> factorGroups) {
  auto flattenedFactors = flattenGroupsToFactors(factorGroups);
  if (failed(flattenedFactors)) {
    return failure();
  }
  return areFactorsDisjoint(*flattenedFactors);
}

llvm::SmallVector<::mlir::TypedValue<AxisTypeInterface>>
createAxesForRankedShape(::mlir::Type shapeType, ::mlir::OpBuilder &builder,
                         ::mlir::Location loc) {
  auto rankedShapeType = cast<ShapedType>(shapeType);
  auto type_attr = TypeAttr::get(rankedShapeType);
  int rank = rankedShapeType.getRank();
  llvm::SmallVector<::mlir::TypedValue<AxisTypeInterface>> axes;
  axes.reserve(rank);
  for (int i = 0; i < rank; ++i) {
    auto rank_attr = builder.getI32IntegerAttr(i);
    auto axis = builder.create<AxisGetAxisOp>(loc, type_attr, rank_attr);
    axes.push_back(castTypedValue<AxisTypeInterface>(axis.getResult(),
                                                     "AxisTypeInterface"));
  }
  return axes;
}

llvm::SmallVector<::mlir::TypedValue<AxisFactorType>>
viewAxesAsFactors(::mlir::ValueRange axes, ::mlir::OpBuilder &builder,
                  ::mlir::Location loc) {
  auto typedAxes =
      castTypedValueList<AxisTypeInterface>(axes, "AxisTypeInterface");
  return viewAxesAsFactors(typedAxes, builder, loc);
}

llvm::SmallVector<::mlir::TypedValue<AxisFactorType>>
viewAxesAsFactors(TypedValueArrayRef<AxisTypeInterface> axes,
                  ::mlir::OpBuilder &builder, ::mlir::Location loc) {
  llvm::SmallVector<::mlir::TypedValue<AxisFactorType>> factors;
  factors.reserve(axes.size());
  for (auto axis : axes) {
    factors.push_back(viewAxisAsFactor(axis, builder, loc));
  }
  return factors;
}

TypedValue<AxisFactorType> viewAxisAsFactor(::mlir::Value axis,
                                            ::mlir::OpBuilder &builder,
                                            ::mlir::Location loc) {
  int64_t extent = getAxisExtent(
      castTypedValue<AxisTypeInterface>(axis, "AxisTypeInterface"));
  auto factor = builder.create<AxisFactorOp>(loc, axis, extent, 1);
  return castTypedValue<AxisFactorType>(factor.getResult(), "AxisFactorType");
}

::mlir::TypedValue<FactorGroupType>
viewFactorsAsProduct(::mlir::ValueRange factors, ::mlir::OpBuilder &builder,
                     ::mlir::Location loc) {
  auto typedFactors =
      castTypedValueList<AxisFactorType>(factors, "AxisFactorType");
  return viewFactorsAsProduct(TypedValueArrayRef<AxisFactorType>(typedFactors),
                              builder, loc);
}

::mlir::TypedValue<FactorGroupType>
viewFactorsAsProduct(TypedValueArrayRef<AxisFactorType> factors,
                     ::mlir::OpBuilder &builder, ::mlir::Location loc) {
  SmallVector<Value> factorValues;
  factorValues.reserve(factors.size());
  for (TypedValue<AxisFactorType> factor : factors) {
    factorValues.push_back(factor);
  }
  auto product = builder.create<AxisProductOp>(loc, ValueRange(factorValues));
  return product.getProduct();
}

::mlir::TypedValue<FactorGroupType>
viewFactorsAsProduct(::mlir::TypedValue<AxisFactorType> factor,
                     ::mlir::OpBuilder &builder, ::mlir::Location loc) {
  return viewFactorsAsProduct(ValueRange{Value(factor)}, builder, loc);
}

::mlir::TypedValue<FactorGroupType>
dropUnitFactors(::mlir::TypedValue<FactorGroupType> group,
                ::mlir::OpBuilder &builder) {
  auto factors = getProductProvenanceFactors(group);
  assert(succeeded(factors) && "group must be produced by axis.product");

  SmallVector<Value> kept;
  bool anyDropped = false;
  for (TypedValue<AxisFactorType> factor : *factors) {
    if (getFactorExtent(factor) == 1) {
      anyDropped = true;
      continue;
    }
    kept.push_back(factor);
  }
  if (!anyDropped) {
    return group;
  }

  auto product =
      builder.create<AxisProductOp>(group.getLoc(), ValueRange(kept));
  return product.getProduct();
}

llvm::SmallVector<::mlir::TypedValue<AxisFactorType>>
factorAxisByExtents(::mlir::Value axis, llvm::ArrayRef<int64_t> extents,
                    ::mlir::OpBuilder &builder, ::mlir::Location loc) {
  auto typedAxis = castTypedValue<AxisTypeInterface>(axis, "AxisTypeInterface");
  (void)typedAxis;

  llvm::SmallVector<int64_t> strides(extents.size());
  int64_t runningStride = 1;
  for (int idx = static_cast<int>(extents.size()) - 1; idx >= 0; --idx) {
    assert(extents[idx] > 0 && "factor extent must be positive");
    strides[idx] = runningStride;
    runningStride *= extents[idx];
  }

  llvm::SmallVector<::mlir::TypedValue<AxisFactorType>> factors;
  factors.reserve(extents.size());
  for (auto [extent, stride] : llvm::zip_equal(extents, strides)) {
    auto factor = builder.create<AxisFactorOp>(loc, axis, extent, stride);
    factors.push_back(
        castTypedValue<AxisFactorType>(factor.getResult(), "AxisFactorType"));
  }
  return factors;
}

// The extents of alignExtents' pieces, for extents all > 1: each piece is a
// maximal one-to-one piece or a minimal indivisible unit.
static llvm::SmallVector<uint64_t>
computeMappingSplits(ArrayRef<uint64_t> lhsExtents,
                     ArrayRef<uint64_t> rhsExtents) {
  llvm::SmallVector<uint64_t> splits;
  if (lhsExtents.empty() || rhsExtents.empty()) {
    assert(lhsExtents.empty() == rhsExtents.empty() &&
           "split inputs must both be empty or both be non-empty");
    return splits;
  }

#ifndef NDEBUG
  auto assertValidExtents = [](ArrayRef<uint64_t> extents) {
    for (uint64_t extent : extents) {
      assert(extent > 1 && "split extents must be greater than 1");
    }
  };

  assertValidExtents(lhsExtents);
  assertValidExtents(rhsExtents);
#endif

  struct cursor {
    size_t pos;         // current subfactor we are working on.
    uint64_t subfactor; // extent already taken from the current factor
  };
  cursor leftCursor = {0, 1};
  cursor rightCursor = {0, 1};
  // when we "take" a subfactor of given extent, this steps the cursor to
  // the next
  auto advanceCursor = [](cursor &c, ArrayRef<uint64_t> extents,
                          uint64_t size) {
    if (size == 1)
      return;
    c.subfactor *= size;
    uint64_t factorSize = extents[c.pos];
    assert(!(c.subfactor > factorSize) && "Subfactor exceeds factor size");
    assert(factorSize % c.subfactor == 0 &&
           "Subfactor does not divide factor size");
    if (c.subfactor == factorSize) {
      c.pos++;
      c.subfactor = 1;
    }
  };
  // An exhausted side offers extent 1.
  auto getNextExtent = [](cursor &c, ArrayRef<uint64_t> extents) -> uint64_t {
    if (c.pos == extents.size())
      return 1;
    uint64_t factorSize = extents[c.pos];
    uint64_t remaining = factorSize / c.subfactor;
    assert(remaining > 1 && "Remaining extent must be greater than 1");
    return remaining;
  };

  uint64_t lhsResidual = 1;
  uint64_t rhsResidual = 1;
  // Runs until both sides are exhausted: growing an open residual can take
  // one side's last factor while the other still owes the factor that closes
  // it, as in 2*3*4 against 4*2*3.
  while (leftCursor.pos < lhsExtents.size() ||
         rightCursor.pos < rhsExtents.size()) {
    uint64_t newRhs = getNextExtent(rightCursor, rhsExtents);
    uint64_t newLhs = getNextExtent(leftCursor, lhsExtents);

    if (lhsResidual == 1 && rhsResidual == 1) {
      // No residual axis parts from previously,
      // so we are aiming for the maximal one-to-one
      // split
      uint64_t common = std::gcd(newRhs * rhsResidual, newLhs * lhsResidual);
      if (common != 1) {
        splits.push_back(common);
        advanceCursor(leftCursor, lhsExtents, common);
        advanceCursor(rightCursor, rhsExtents, common);
      } else {
        lhsResidual = newLhs;
        rhsResidual = newRhs;
        advanceCursor(leftCursor, lhsExtents, newLhs);
        advanceCursor(rightCursor, rhsExtents, newRhs);
      }
    } else {
      // residual axis parts from previously,
      // so we are aiming for the smallest correct split
      uint64_t lcm = std::lcm(rhsResidual, lhsResidual);
      uint64_t needFromLhs = lcm / lhsResidual;
      uint64_t needFromRhs = lcm / rhsResidual;
      if (newLhs % needFromLhs == 0 && newRhs % needFromRhs == 0) {
        splits.push_back(lcm);
        lhsResidual = 1;
        rhsResidual = 1;
        advanceCursor(leftCursor, lhsExtents, needFromLhs);
        advanceCursor(rightCursor, rhsExtents, needFromRhs);
      } else {
        // Still cannot find a factor, need to add whole axis
        // and move on
        lhsResidual *= newLhs;
        rhsResidual *= newRhs;
        advanceCursor(leftCursor, lhsExtents, newLhs);
        advanceCursor(rightCursor, rhsExtents, newRhs);
      }
    }
  }

  assert(leftCursor.pos == lhsExtents.size() &&
         "Left cursor did not reach end");
  assert(rightCursor.pos == rhsExtents.size() &&
         "Right cursor did not reach end");
  assert(lhsResidual == 1 && "Left residual not fully reduced");
  assert(rhsResidual == 1 && "Right residual not fully reduced");
  return splits;
}

// One side of a split plan: for each cut, the slices of `extents` it covers.
static llvm::SmallVector<llvm::SmallVector<SplitExtentSlice>>
computeSplitExtentSlices(ArrayRef<uint64_t> extents, ArrayRef<uint64_t> cuts) {
  llvm::SmallVector<llvm::SmallVector<SplitExtentSlice>> splitSlices;
  splitSlices.reserve(cuts.size());
  if (extents.empty() || cuts.empty()) {
    assert(extents.empty() == cuts.empty() &&
           "split slices require extents and cuts to be simultaneously empty");
    return splitSlices;
  }

  size_t extentIdx = 0;
  uint64_t extentTaken = 1;
  for (uint64_t cut : cuts) {
    assert(cut > 0 && "split cuts must be positive");
    llvm::SmallVector<SplitExtentSlice> currentCut;
    uint64_t cutTaken = 1;
    while (cutTaken < cut) {
      assert(extentIdx < extents.size() &&
             "split slices exhausted extents before cuts");
      uint64_t extent = extents[extentIdx];
      uint64_t extentRemaining = extent / extentTaken;
      uint64_t cutRemaining = cut / cutTaken;
      assert(extentRemaining % cutRemaining == 0 ||
             cutRemaining % extentRemaining == 0);

      uint64_t take = std::min(extentRemaining, cutRemaining);
      currentCut.push_back({extentIdx, take, extentRemaining / take});

      cutTaken *= take;
      extentTaken *= take;
      if (extentTaken == extent) {
        ++extentIdx;
        extentTaken = 1;
      }
    }
    assert(cutTaken == cut && "split cut was not fully materialized");
    splitSlices.push_back(std::move(currentCut));
  }

  assert(extentIdx == extents.size() && "Did not finish slicing extents");
  assert(extentTaken == 1 && "Extent slicing left a trailing partial extent");
  return splitSlices;
}

uint64_t ExtentPiece::extent() const {
  uint64_t product = 1;
  for (const SplitExtentSlice &slice : lhs)
    product *= slice.subExtent;
  return product;
}

llvm::SmallVector<ExtentPiece> alignExtents(ArrayRef<uint64_t> lhs,
                                            ArrayRef<uint64_t> rhs) {
  // The split plan works on extents > 1; slices index back into the inputs.
  auto withoutUnitExtents = [](ArrayRef<uint64_t> extents,
                               llvm::SmallVector<size_t> &indices) {
    llvm::SmallVector<uint64_t> kept;
    for (auto [idx, extent] : llvm::enumerate(extents)) {
      if (extent == 1)
        continue;
      kept.push_back(extent);
      indices.push_back(idx);
    }
    return kept;
  };
  llvm::SmallVector<size_t> lhsIndices, rhsIndices;
  llvm::SmallVector<uint64_t> lhsKept = withoutUnitExtents(lhs, lhsIndices);
  llvm::SmallVector<uint64_t> rhsKept = withoutUnitExtents(rhs, rhsIndices);
  llvm::SmallVector<uint64_t> cuts = computeMappingSplits(lhsKept, rhsKept);

  auto sliceSide = [&](ArrayRef<uint64_t> kept, ArrayRef<size_t> indices) {
    auto slices = computeSplitExtentSlices(kept, cuts);
    for (llvm::SmallVector<SplitExtentSlice> &cut : slices)
      for (SplitExtentSlice &slice : cut)
        slice.extentIdx = indices[slice.extentIdx];
    return slices;
  };
  llvm::SmallVector<ExtentPiece> pieces;
  for (auto [lhsSlices, rhsSlices] : llvm::zip_equal(
           sliceSide(lhsKept, lhsIndices), sliceSide(rhsKept, rhsIndices)))
    pieces.push_back({std::move(lhsSlices), std::move(rhsSlices)});
  return pieces;
}

llvm::SmallVector<uint64_t> digitStrides(ArrayRef<uint64_t> extents) {
  llvm::SmallVector<uint64_t> strides(extents.size());
  uint64_t stride = 1;
  for (size_t i = extents.size(); i-- > 0;) {
    strides[i] = stride;
    stride *= extents[i];
  }
  return strides;
}

llvm::SmallVector<llvm::SmallVector<uint64_t>>
groupIndicesByDigits(uint64_t extent, ArrayRef<AxisAtom> digits) {
  llvm::SmallVector<uint64_t> digitExtents = llvm::to_vector(
      llvm::map_range(digits, [](AxisAtom digit) { return digit.extent; }));
  llvm::SmallVector<uint64_t> positionStrides = digitStrides(digitExtents);
  uint64_t groupSize = 1;
  for (uint64_t digitExtent : digitExtents)
    groupSize *= digitExtent;
  auto digitOf = [](uint64_t index, AxisAtom digit) {
    return (index / digit.stride) % digit.extent;
  };

  llvm::SmallVector<llvm::SmallVector<uint64_t>> groups;
  for (uint64_t base = 0; base < extent; ++base) {
    // Each group is built once, from its member whose `digits` are all zero.
    if (llvm::any_of(digits,
                     [&](AxisAtom digit) { return digitOf(base, digit) != 0; }))
      continue;
    llvm::SmallVector<uint64_t> &group = groups.emplace_back();
    for (uint64_t position = 0; position < groupSize; ++position) {
      uint64_t index = base;
      for (auto [digit, positionStride] :
           llvm::zip_equal(digits, positionStrides))
        index += (position / positionStride) % digit.extent * digit.stride;
      group.push_back(index);
    }
  }
  assert(groups.size() * groupSize == extent &&
         "expected distinct digits of the index space");
  return groups;
}

// Attempts to split a mapping of factor products into one-to-one
// factor mappings. For instance, (8) -> (2 * 4) will be split into
// 2->2 and 4->4. This may not always be possible, as in (3 * 2) --> (2 * 3).
// In this case this function will split as much as possible,
// such as (3 * 6) -> (2 * 9) will go to (3 * 2) -> (2 * 3) and (3) -> (3).
// Returns true if split was possible, false if at least one mapping
// could not be split.
// Will attempt to find "maximal" splits but will not merge any factors
// kept separate in the input.
// As always, use the recursive insert strategy if any returned factor
// products are added to the IR.
bool splitDivisibleMappings(
    ArrayRef<TypedValue<FactorGroupType>> lhs,
    ArrayRef<TypedValue<FactorGroupType>> rhs,
    llvm::SmallVector<TypedValue<FactorGroupType>> &lhs_out,
    llvm::SmallVector<TypedValue<FactorGroupType>> &rhs_out,
    mlir::OpBuilder &builder) {
  lhs_out.clear();
  rhs_out.clear();

  bool success = true;
  for (auto [g1, g2] : llvm::zip_equal(lhs, rhs)) {
    auto g1_factors = getProductProvenanceFactors(g1);
    assert(succeeded(g1_factors));
    auto g2_factors = getProductProvenanceFactors(g2);
    assert(succeeded(g2_factors));
    Location groupLoc = g1.getLoc();
    if (g1_factors->size() == 1 && g2_factors->size() == 1) {
      lhs_out.push_back(g1);
      rhs_out.push_back(g2);
      continue;
    }

    // Nonatomic product group
    auto extentsOf = [](ArrayRef<TypedValue<AxisFactorType>> factors) {
      return llvm::map_to_vector(factors, [](TypedValue<AxisFactorType> f) {
        return static_cast<uint64_t>(getFactorExtent(f));
      });
    };
    llvm::SmallVector<ExtentPiece> pieces =
        alignExtents(extentsOf(*g1_factors), extentsOf(*g2_factors));
    for (const ExtentPiece &piece : pieces)
      success = success && piece.aligned();
    // All lhs groups are built before any rhs group.
    auto construct_splits =
        [&](ArrayRef<TypedValue<AxisFactorType>> factors, bool isLhs,
            llvm::SmallVector<TypedValue<FactorGroupType>> &out) {
          for (const ExtentPiece &piece : pieces) {
            llvm::SmallVector<Value> currentGroup;
            for (const SplitExtentSlice &slice :
                 isLhs ? piece.lhs : piece.rhs) {
              TypedValue<AxisFactorType> sourceFactor =
                  factors[slice.extentIdx];
              auto factor_axis = getFactorProvenanceAxis(sourceFactor);
              assert(succeeded(factor_axis) &&
                     "factor must have a provenance axis");
              int64_t new_factor_extent = static_cast<int64_t>(slice.subExtent);
              int64_t new_factor_stride = getFactorStride(sourceFactor) *
                                          static_cast<int64_t>(slice.stride);
              auto splitFactor = builder.create<AxisFactorOp>(
                  groupLoc, *factor_axis, new_factor_extent, new_factor_stride);
              currentGroup.push_back(splitFactor.getResult());
            }

            auto product = builder.create<AxisProductOp>(
                groupLoc, ValueRange(currentGroup));
            out.push_back(castTypedValue<FactorGroupType>(product.getResult(),
                                                          "FactorGroupType"));
          }
        };

    construct_splits(*g1_factors, /*isLhs=*/true, lhs_out);
    construct_splits(*g2_factors, /*isLhs=*/false, rhs_out);
  }

  return success;
}

// Subtract one factor from one factor. Returns major-first remainder factors.
static FailureOr<llvm::SmallVector<TypedValue<AxisFactorType>>>
subtractFactorFromFactor(TypedValue<AxisFactorType> minuend,
                         TypedValue<AxisFactorType> subtrahend,
                         OpBuilder &builder, Location loc) {
  if (arePairwiseFactorsDisjoint(minuend, subtrahend)) {
    return llvm::SmallVector<TypedValue<AxisFactorType>>{minuend};
  }

  auto minuendAxis = getFactorProvenanceAxis(minuend);
  auto subAxis = getFactorProvenanceAxis(subtrahend);
  if (failed(minuendAxis) || failed(subAxis)) {
    return failure();
  }
  if (!areAxesEquivalent(*minuendAxis, *subAxis)) {
    return failure();
  }

  int64_t aExtent = getFactorExtent(minuend);
  int64_t aStride = getFactorStride(minuend);
  int64_t bExtent = getFactorExtent(subtrahend);
  int64_t bStride = getFactorStride(subtrahend);
  assert(aExtent > 1 || aStride >= 1 || bExtent > 1 || bStride >= 1);

  int64_t aSpan = aExtent * aStride;
  int64_t bSpan = bExtent * bStride;

  llvm::SmallVector<TypedValue<AxisFactorType>> remainder;

  // Upper remainder: larger covered range than the removed factor.
  if (aSpan > bSpan) {
    if ((aSpan % bSpan) != 0) {
      // Cannot factor out co-prime factors.
      return failure();
    }
    int64_t upperExtent = aSpan / bSpan;
    if (upperExtent > 1) {
      auto upperFactor =
          builder.create<AxisFactorOp>(loc, *minuendAxis, upperExtent, bSpan);
      remainder.push_back(castTypedValue<AxisFactorType>(
          upperFactor.getResult(), "AxisFactorType"));
    }
  }

  // Lower remainder: retained minor regions below the removed factor stride.
  if (aStride < bStride) {
    if ((bStride % aStride) != 0) {
      // Cannot factor out co-prime factors.
      return failure();
    }
    int64_t lowerExtent = bStride / aStride;
    if (lowerExtent > 1) {
      auto lowerFactor =
          builder.create<AxisFactorOp>(loc, *minuendAxis, lowerExtent, aStride);
      remainder.push_back(castTypedValue<AxisFactorType>(
          lowerFactor.getResult(), "AxisFactorType"));
    }
  }

  // Neither condition means minuend is eclipsed by subtrahend under this
  // factor-space subtraction model.
  return remainder;
}

FailureOr<llvm::SmallVector<TypedValue<AxisFactorType>>>
subtractSpaceImpl(llvm::ArrayRef<TypedValue<AxisFactorType>> minuend,
                  llvm::ArrayRef<TypedValue<AxisFactorType>> subtrahend,
                  OpBuilder &builder, Location loc) {
  // Every intermediate split created below lives in this guard's scratch
  // block until explicitly kept; on any return (success or one of the
  // failure paths above/below) whatever wasn't kept is erased automatically.
  TemporaryOpGuard guard(builder);
  llvm::SmallVector<TypedValue<AxisFactorType>> remainder(minuend.begin(),
                                                          minuend.end());

  for (TypedValue<AxisFactorType> removedFactor : subtrahend) {
    llvm::SmallVector<TypedValue<AxisFactorType>> nextRemainder;
    nextRemainder.reserve(remainder.size());

    bool hadAliasOverlap = false;
    for (TypedValue<AxisFactorType> candidate : remainder) {
      auto candidateAxis = getFactorProvenanceAxis(candidate);
      auto removedAxis = getFactorProvenanceAxis(removedFactor);
      if (failed(candidateAxis) || failed(removedAxis)) {
        return failure();
      }
      hadAliasOverlap =
          hadAliasOverlap || areAxesEquivalent(*candidateAxis, *removedAxis);

      auto partialRemainder =
          subtractFactorFromFactor(candidate, removedFactor, builder, loc);
      if (failed(partialRemainder)) {
        return failure();
      }
      nextRemainder.append(partialRemainder->begin(), partialRemainder->end());
    }

    remainder = std::move(nextRemainder);
  }

  for (TypedValue<AxisFactorType> &value : remainder)
    value = guard.keep(value);
  return remainder;
}

FailureOr<llvm::SmallVector<TypedValue<AxisFactorType>>>
subtractSpace(TypedValue<FactorGroupType> minuend,
              llvm::ArrayRef<TypedValue<AxisFactorType>> subtrahend,
              OpBuilder &builder) {
  auto minuendFactors = getProductProvenanceFactors(minuend);
  if (failed(minuendFactors)) {
    return failure();
  }
  return subtractSpaceImpl(*minuendFactors, subtrahend, builder,
                           minuend.getLoc());
}

FailureOr<llvm::SmallVector<TypedValue<AxisFactorType>>>
subtractSpace(llvm::ArrayRef<TypedValue<AxisFactorType>> minuend,
              llvm::ArrayRef<TypedValue<AxisFactorType>> subtrahend,
              OpBuilder &builder) {
  Location loc =
      minuend.empty() ? builder.getUnknownLoc() : minuend[0].getLoc();
  return subtractSpaceImpl(minuend, subtrahend, builder, loc);
}

// Shared by coalesceFactorSpace and unionFactorSpaces. With `mayOverlap`
// false, `factors` must hold no digit twice.
static llvm::SmallVector<TypedValue<AxisFactorType>>
coalesceFactors(llvm::ArrayRef<TypedValue<AxisFactorType>> factors,
                bool mayOverlap, OpBuilder &builder, Location loc) {
  // Factors per root, roots in order of first appearance.
  llvm::SmallVector<TypedValue<AxisTypeInterface>> roots;
  llvm::SmallVector<llvm::SmallVector<TypedValue<AxisFactorType>>> perRoot;
  for (TypedValue<AxisFactorType> factor : factors) {
    if (getFactorExtent(factor) == 1)
      continue;
    TypedValue<AxisTypeInterface> root = *getFactorProvenanceAxis(factor);
    auto *known =
        llvm::find_if(roots, [&](TypedValue<AxisTypeInterface> other) {
          return areAxesEquivalent(other, root);
        });
    size_t index = known - roots.begin();
    if (known == roots.end()) {
      roots.push_back(root);
      perRoot.emplace_back();
    }
    perRoot[index].push_back(factor);
  }

  auto cutsOf = [](TypedValue<AxisFactorType> factor) {
    return getFactorCuts(getFactorExtent(factor), getFactorStride(factor));
  };
  llvm::SmallVector<TypedValue<AxisFactorType>> result;
  for (auto [root, group] : llvm::zip_equal(roots, perRoot)) {
    // Sweep from the minor end: a run grows while the next factor touches or
    // overlaps it. The sort is stable so ties keep their given order.
    llvm::stable_sort(group, [&](TypedValue<AxisFactorType> lhs,
                                 TypedValue<AxisFactorType> rhs) {
      return cutsOf(lhs).low < cutsOf(rhs).low;
    });
    llvm::SmallVector<TypedValue<AxisFactorType>> runs;
    for (size_t first = 0, next; first < group.size(); first = next) {
      FactorCuts run = cutsOf(group[first]);
      for (next = first + 1; next < group.size(); ++next) {
        FactorCuts cuts = cutsOf(group[next]);
        if (cuts.low > run.high)
          break;
        assert((mayOverlap || cuts.low == run.high) &&
               "a factor space holds no digit twice");
        run.high = std::max(run.high, cuts.high);
      }
      // A run some given factor already spans is that factor, preferring
      // one already placed in a block over a detached one.
      llvm::ArrayRef<TypedValue<AxisFactorType>> members(group.begin() + first,
                                                         group.begin() + next);
      auto spansRun = [&](TypedValue<AxisFactorType> member) {
        FactorCuts cuts = cutsOf(member);
        return cuts.low == run.low && cuts.high == run.high;
      };
      auto *spanning =
          llvm::find_if(members, [&](TypedValue<AxisFactorType> member) {
            Operation *op = member.getDefiningOp();
            return spansRun(member) && (!op || op->getBlock());
          });
      if (spanning == members.end())
        spanning = llvm::find_if(members, spansRun);
      if (spanning != members.end()) {
        runs.push_back(*spanning);
        continue;
      }
      assert(run.high % run.low == 0 &&
             "the cuts on a root form a divisibility chain");
      runs.push_back(builder.create<AxisFactorOp>(
          loc, root, static_cast<int64_t>(run.high / run.low),
          static_cast<int64_t>(run.low)));
    }
    result.append(runs.rbegin(), runs.rend());
  }
  return result;
}

llvm::SmallVector<TypedValue<AxisFactorType>>
coalesceFactorSpace(TypedValueArrayRef<AxisFactorType> space,
                    OpBuilder &builder, Location loc) {
  return coalesceFactors(space, /*mayOverlap=*/false, builder, loc);
}

llvm::SmallVector<TypedValue<AxisFactorType>>
unionFactorSpaces(llvm::ArrayRef<TypedValueArrayRef<AxisFactorType>> spaces,
                  OpBuilder &builder, Location loc) {
  llvm::SmallVector<TypedValue<AxisFactorType>> factors;
  for (TypedValueArrayRef<AxisFactorType> space : spaces)
    llvm::append_range(factors, space);
  return coalesceFactors(factors, /*mayOverlap=*/true, builder, loc);
}

LogicalResult propagateResultTypeChanges(ArrayRef<Operation *> initialUsers) {
  // Use a set-backed worklist so each op is refreshed at most once per wave.
  llvm::SmallSetVector<Operation *, 32> worklist;
  for (Operation *user : initialUsers) {
    if (user) {
      worklist.insert(user);
    }
  }

  while (!worklist.empty()) {
    Operation *op = worklist.pop_back_val();
    if (!op || !op->getBlock()) {
      continue;
    }

    auto changed = refreshResultTypesInPlace(op);
    if (failed(changed)) {
      return failure();
    }
    if (!*changed) {
      continue;
    }

    // A result-type change can require all downstream users to refresh too.
    for (Value result : op->getResults()) {
      for (Operation *user : result.getUsers()) {
        worklist.insert(user);
      }
    }
  }

  return success();
}

LogicalResult replaceAndTypePropagate(Value from, Value to) {
  if (from == to) {
    return success();
  }

  // Snapshot current users because RAUW invalidates use iteration.
  SmallVector<Operation *> affectedUsers;
  for (Operation *user : from.getUsers()) {
    affectedUsers.push_back(user);
  }

  from.replaceAllUsesWith(to);
  if (from.getType() == to.getType()) {
    return success();
  }
  return propagateResultTypeChanges(affectedUsers);
}

FailureOr<SmallVector<AxisFactorOp>>
findAxisFactors(TypedValue<AxisTypeInterface> axis) {
  SmallVector<AxisFactorOp> factors;
  for (Operation *user : axis.getUsers()) {
    if (auto factorOp = dyn_cast<AxisFactorOp>(user)) {
      factors.push_back(factorOp);
    }
  }
  if (factors.empty()) {
    return axis.getDefiningOp()->emitError(
        "axis has no factor representation to replace");
  }
  return factors;
}

LogicalResult replaceAxisFactors(TypedValueArrayRef<AxisFactorType> oldFactors,
                                 TypedValueArrayRef<AxisFactorType> newFactors,
                                 OpBuilder &builder) {
  assert(!oldFactors.empty() && !newFactors.empty() &&
         "replaceAxisFactors requires non-empty factor lists");

  SmallVector<uint64_t> oldExtents, newExtents;
  oldExtents.reserve(oldFactors.size());
  for (TypedValue<AxisFactorType> factor : oldFactors) {
    oldExtents.push_back(static_cast<uint64_t>(getFactorExtent(factor)));
  }
  newExtents.reserve(newFactors.size());
  for (TypedValue<AxisFactorType> factor : newFactors) {
    newExtents.push_back(static_cast<uint64_t>(getFactorExtent(factor)));
  }

  // The common refinement of the old and new factorings of the axis, as
  // splitDivisibleMappings aligns two tensors' factor groups.
  SmallVector<ExtentPiece> pieces = alignExtents(oldExtents, newExtents);

  Location loc = newFactors.front().getLoc();

  // Materialize each piece's new-side sub-factor(s) once, up front.
  SmallVector<SmallVector<Value>> newPiecesPerCut(pieces.size());
  for (auto [cutIdx, piece] : llvm::enumerate(pieces)) {
    for (const SplitExtentSlice &slice : piece.rhs) {
      TypedValue<AxisFactorType> src = newFactors[slice.extentIdx];
      auto provenance = getFactorProvenanceAxis(src);
      if (failed(provenance)) {
        return src.getDefiningOp()->emitError(
            "failed to resolve provenance axis for a replacement factor");
      }
      auto subFactor = builder.create<AxisFactorOp>(
          loc, *provenance, static_cast<int64_t>(slice.subExtent),
          getFactorStride(src) * static_cast<int64_t>(slice.stride));
      newPiecesPerCut[cutIdx].push_back(subFactor.getResult());
    }
  }

  // Attribute each piece's new factors to exactly one old factor: a piece
  // spanning more than one old factor would mean two old factors need to be
  // merged to align with the new basis, which splicing-in-place can't express.
  SmallVector<SmallVector<Value>> replacementPerOldFactor(oldFactors.size());
  for (auto [cutIdx, piece] : llvm::enumerate(pieces)) {
    if (piece.lhs.size() != 1) {
      return mlir::emitError(
          loc, "cannot reproject axis factors: an old factor's extent "
               "does not align with the requested new basis without "
               "merging it with another old factor");
    }
    llvm::append_range(replacementPerOldFactor[piece.lhs.front().extentIdx],
                       newPiecesPerCut[cutIdx]);
  }

  for (auto [oldFactor, replacement] :
       llvm::zip_equal(oldFactors, replacementPerOldFactor)) {
    // Copied up front because each rewritten product is erased in the loop.
    llvm::SetVector<Operation *> users(oldFactor.getUsers().begin(),
                                       oldFactor.getUsers().end());
    bool foundUse = false;
    for (Operation *user : users) {
      auto productOp = dyn_cast<AxisProductOp>(user);
      if (!productOp) {
        return user->emitError(
            "expected an axis factor being replaced to be consumed only by "
            "axis.product");
      }
      foundUse = true;

      SmallVector<Value> newOperands;
      bool spliced = false;
      for (Value operand : productOp->getOperands()) {
        if (operand == oldFactor) {
          llvm::append_range(newOperands, replacement);
          spliced = true;
        } else {
          newOperands.push_back(operand);
        }
      }
      if (!spliced) {
        return productOp.emitError(
            "old factor must be an operand of its own product");
      }

      auto newProductOp =
          builder.create<AxisProductOp>(productOp.getLoc(), newOperands);
      if (failed(replaceAndTypePropagate(productOp.getProduct(),
                                         newProductOp.getProduct()))) {
        return failure();
      }
      // Erased so the product's remaining uses of the axis's other old factors
      // are not rebuilt by later replacements. A builder inserting right
      // before the product is first moved past it.
      assert(productOp->getBlock() &&
             "replaceAxisFactors replaces products in a block");
      Block::iterator position(productOp);
      if (builder.getInsertionBlock() == productOp->getBlock() &&
          builder.getInsertionPoint() == position)
        builder.setInsertionPoint(productOp->getBlock(), std::next(position));
      productOp.erase();
    }
    if (!foundUse) {
      return oldFactor.getDefiningOp()->emitError(
          "old factor has no axis.product use to replace");
    }
  }
  return success();
}

Predicate<std::pair<::mlir::TypedValue<FactorGroupType>,
                    ::mlir::TypedValue<FactorGroupType>>>
predGroupPairIsIdentity(bool respectShapeTypes) {
  return [respectShapeTypes](std::pair<::mlir::TypedValue<FactorGroupType>,
                                       ::mlir::TypedValue<FactorGroupType>>
                                 groupPair) {
    auto lhsFactors = getProductProvenanceFactors(groupPair.first);
    auto rhsFactors = getProductProvenanceFactors(groupPair.second);
    if (failed(lhsFactors) || failed(rhsFactors)) {
      llvm_unreachable(
          "predGroupPairIsIdentity failed to get factors from FactorGroupType");
    }

    return areFactorListsStructurallyEqual(*lhsFactors, *rhsFactors,
                                           respectShapeTypes);
  };
}

::mlir::TypedValue<AxisFactorType>
createSubfactor(::mlir::TypedValue<AxisFactorType> factor, int64_t extent,
                int64_t strideWithinFactor, ::mlir::OpBuilder &builder,
                ::mlir::Location loc) {
  auto axis = getFactorProvenanceAxis(factor);
  int64_t totalStride = getFactorStride(factor) * strideWithinFactor;
  assert(succeeded(axis) && "Failed to get provenance axis");
  return builder.create<AxisFactorOp>(loc, *axis, extent, totalStride);
}

::mlir::FailureOr<llvm::SmallVector<AxisAtom>>
applyCutsSorted(uint64_t axisExtent, llvm::ArrayRef<uint64_t> cuts) {
  llvm::SmallVector<uint64_t> sorted;
  sorted.push_back(1);
  for (uint64_t cut : cuts)
    if (cut > 1 && cut < axisExtent)
      sorted.push_back(cut);
  sorted.push_back(axisExtent);
  llvm::sort(sorted);
  sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());

  llvm::SmallVector<AxisAtom> atoms;
  for (size_t i = 0; i + 1 < sorted.size(); ++i) {
    if (sorted[i + 1] % sorted[i] != 0)
      return failure();
    atoms.push_back({sorted[i + 1] / sorted[i], sorted[i]});
  }
  if (atoms.empty()) // axisExtent == 1
    atoms.push_back({1, 1});
  std::reverse(atoms.begin(), atoms.end());
  return atoms;
}

AtomRange getFactorAtomRange(llvm::ArrayRef<AxisAtom> atoms, uint64_t extent,
                             uint64_t stride) {
  if (extent == 1)
    return {0, 0};
  uint64_t majorBoundary = stride * extent;
  size_t first = 0;
  while (first < atoms.size() &&
         atoms[first].stride * atoms[first].extent != majorBoundary)
    ++first;
  assert(first < atoms.size() && "factor's cuts were not given to atoms");
  size_t last = first;
  while (last < atoms.size() && atoms[last].stride != stride)
    ++last;
  assert(last < atoms.size() && "factor's cuts were not given to atoms");
  return {first, last - first + 1};
}

llvm::SmallVector<uint64_t>
CommonAtoms::extentsOf(const AtomFactorGroup &group) const {
  llvm::SmallVector<uint64_t> extents;
  for (const AtomFactor &factor : group) {
    auto [first, count] = rangeOf(factor);
    for (size_t i = first; i < first + count; ++i)
      extents.push_back(perAxis[factor.axis][i].extent);
  }
  return extents;
}

namespace {
using AxisCuts = llvm::SmallVector<llvm::SmallVector<uint64_t>>;

void addFactorCuts(AxisCuts &cuts, const AtomFactor &factor) {
  if (factor.extent == 1)
    return;
  auto [low, high] = getFactorCuts(factor.extent, factor.stride);
  cuts[factor.axis].push_back(low);
  cuts[factor.axis].push_back(high);
}

FailureOr<CommonAtoms> applyCuts(ArrayRef<uint64_t> axisExtents,
                                 const AxisCuts &cuts) {
  llvm::SmallVector<llvm::SmallVector<AxisAtom>> perAxis;
  for (auto [extent, axisCuts] : llvm::zip_equal(axisExtents, cuts)) {
    auto atoms = applyCutsSorted(extent, axisCuts);
    if (failed(atoms))
      return failure();
    perAxis.push_back(std::move(*atoms));
  }
  return CommonAtoms(std::move(perAxis));
}

// Cuts the axes under `group` wherever one of `bounds` (digit borders of the
// group's index space, as strides) falls strictly inside one of its atoms.
// Returns whether a cut was added, or fails if a boundary cannot be expressed
// as a digit of that atom.
FailureOr<bool> cutGroupAt(const CommonAtoms &atoms,
                           const AtomFactorGroup &group,
                           ArrayRef<uint64_t> bounds, AxisCuts &cuts) {
  llvm::SmallVector<std::pair<size_t, AxisAtom>> minorFirst;
  for (const AtomFactor &factor : llvm::reverse(group)) {
    auto [first, count] = atoms.rangeOf(factor);
    for (size_t i = first + count; i-- > first;)
      minorFirst.push_back({factor.axis, atoms.atomsOf(factor.axis)[i]});
  }
  bool added = false;
  for (uint64_t bound : bounds) {
    uint64_t below = 1;
    for (const auto &[axis, atom] : minorFirst) {
      uint64_t above = below * atom.extent;
      if (below < bound && bound < above) {
        uint64_t sub = bound / below;
        if (bound % below != 0 || atom.extent % sub != 0)
          return failure();
        cuts[axis].push_back(atom.stride * sub);
        added = true;
        break;
      }
      below = above;
    }
  }
  return added;
}

// The pieces of `pair` over its sides' atoms at the fixpoint, where every
// piece border is already an atom border on both sides.
PairAtomPieces pairPiecesAtFixpoint(const CommonAtoms &atoms,
                                    const AtomFactorPair &pair) {
  auto lhsExtents = atoms.extentsOf(pair.lhs);
  auto rhsExtents = atoms.extentsOf(pair.rhs);
  PairAtomPieces pieces = alignExtents(lhsExtents, rhsExtents);
#ifndef NDEBUG
  auto wholeAtoms = [](ArrayRef<SplitExtentSlice> slices,
                       ArrayRef<uint64_t> extents) {
    return llvm::all_of(slices, [&](const SplitExtentSlice &slice) {
      return slice.stride == 1 && slice.subExtent == extents[slice.extentIdx];
    });
  };
  for (const ExtentPiece &piece : pieces)
    assert(wholeAtoms(piece.lhs, lhsExtents) &&
           wholeAtoms(piece.rhs, rhsExtents) &&
           "a piece border is not an atom border at the fixpoint");
#endif
  return pieces;
}
} // namespace

FailureOr<CommonAtoms> computeCommonAtoms(ArrayRef<uint64_t> axisExtents,
                                          ArrayRef<AtomFactor> factors) {
  AxisCuts cuts(axisExtents.size());
  for (const AtomFactor &factor : factors)
    addFactorCuts(cuts, factor);
  return applyCuts(axisExtents, cuts);
}

FailureOr<CommonAtoms> computeCommonAtomsAndMappingSplits(
    ArrayRef<uint64_t> axisExtents, ArrayRef<AtomFactorPair> pairs,
    ArrayRef<AtomFactor> otherFactors,
    llvm::SmallVector<PairAtomPieces> *pairPieces) {
  AxisCuts cuts(axisExtents.size());
  for (const AtomFactor &factor : otherFactors)
    addFactorCuts(cuts, factor);
  for (const auto &[lhs, rhs] : pairs)
    for (const AtomFactorGroup *group : {&lhs, &rhs})
      for (const AtomFactor &factor : *group)
        addFactorCuts(cuts, factor);

  while (true) {
    FailureOr<CommonAtoms> atoms = applyCuts(axisExtents, cuts);
    if (failed(atoms))
      return failure();
    bool changed = false;
    for (const auto &[lhs, rhs] : pairs) {
      auto lhsExtents = atoms->extentsOf(lhs);
      auto rhsExtents = atoms->extentsOf(rhs);
      if (lhsExtents == rhsExtents)
        continue;
      if (llvm::product_of(lhsExtents) != llvm::product_of(rhsExtents))
        return failure();
      // The pieces of the pair's index space that both sides must break at.
      // Their borders, as strides, are where each side needs a cut. Nothing
      // is cut inside a piece, so once every border is an atom border the
      // pair adds no cuts even if a piece is indivisible.
      auto pieceExtents = llvm::map_to_vector(
          alignExtents(lhsExtents, rhsExtents),
          [](const ExtentPiece &piece) { return piece.extent(); });
      llvm::SmallVector<uint64_t> bounds = digitStrides(pieceExtents);
      for (const AtomFactorGroup *group : {&lhs, &rhs}) {
        FailureOr<bool> groupAdded = cutGroupAt(*atoms, *group, bounds, cuts);
        if (failed(groupAdded))
          return failure();
        changed |= *groupAdded;
      }
    }
    if (changed)
      continue;
    if (pairPieces) {
      pairPieces->clear();
      for (const AtomFactorPair &pair : pairs)
        pairPieces->push_back(pairPiecesAtFixpoint(*atoms, pair));
    }
    return atoms;
  }
}

FailureOr<CollectedAtoms> collectAtoms(ArrayRef<ValueRange> factorLists) {
  SmallVector<TypedValue<AxisTypeInterface>> roots;
  SmallVector<uint64_t> rootExtents;
  auto rootNumber = [&](TypedValue<AxisTypeInterface> root) -> size_t {
    for (auto [number, known] : llvm::enumerate(roots))
      if (areAxesEquivalent(known, root))
        return number;
    roots.push_back(root);
    rootExtents.push_back(getAxisExtent(root));
    return roots.size() - 1;
  };

  SmallVector<SmallVector<AtomFactor>> listFactors;
  SmallVector<AtomFactor> allFactors;
  for (ValueRange factors : factorLists) {
    SmallVector<AtomFactor> &list = listFactors.emplace_back();
    for (Value value : factors) {
      auto factor = cast<TypedValue<AxisFactorType>>(value);
      FailureOr<TypedValue<AxisTypeInterface>> root =
          getFactorProvenanceAxis(factor);
      assert(succeeded(root) && "atoms are collected for axis.factor results");
      list.push_back({rootNumber(*root), factor.getType().getExtent(),
                      factor.getType().getStride()});
      allFactors.push_back(list.back());
    }
  }

  FailureOr<CommonAtoms> common = computeCommonAtoms(rootExtents, allFactors);
  if (failed(common))
    return failure();
  CollectedAtoms collected;
  SmallVector<size_t> firstAtomOfRoot;
  for (size_t root = 0; root < roots.size(); ++root) {
    firstAtomOfRoot.push_back(collected.extents.size());
    for (const AxisAtom &atom : common->atomsOf(root))
      collected.extents.push_back(atom.extent);
  }

  for (ArrayRef<AtomFactor> list : listFactors) {
    AtomSet &set = collected.sets.emplace_back();
    for (const AtomFactor &factor : list) {
      auto [first, count] = common->rangeOf(factor);
      for (size_t atom = first; atom < first + count; ++atom)
        set.push_back(firstAtomOfRoot[factor.axis] + atom);
    }
    llvm::sort(set);
    set.erase(std::unique(set.begin(), set.end()), set.end());
  }
  return collected;
}

bool atomSetContains(const AtomSet &set, const AtomSet &subset) {
  return std::includes(set.begin(), set.end(), subset.begin(), subset.end());
}

bool areAtomSetsDisjoint(const AtomSet &lhs, const AtomSet &rhs) {
  auto lhsIt = lhs.begin(), rhsIt = rhs.begin();
  while (lhsIt != lhs.end() && rhsIt != rhs.end()) {
    if (*lhsIt == *rhsIt)
      return false;
    if (*lhsIt < *rhsIt)
      ++lhsIt;
    else
      ++rhsIt;
  }
  return true;
}

AtomSet atomSetMinus(const AtomSet &lhs, const AtomSet &rhs) {
  AtomSet difference;
  std::set_difference(lhs.begin(), lhs.end(), rhs.begin(), rhs.end(),
                      std::back_inserter(difference));
  return difference;
}

AtomSet atomSetUnion(const AtomSet &lhs, const AtomSet &rhs) {
  AtomSet result;
  std::set_union(lhs.begin(), lhs.end(), rhs.begin(), rhs.end(),
                 std::back_inserter(result));
  return result;
}

} // namespace mlir::enzyme::axis
