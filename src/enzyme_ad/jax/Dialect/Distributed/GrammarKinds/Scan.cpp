#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/LocalTile.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/RuleBuilding.h"

#include "mlir/Dialect/Utils/IndexingUtils.h"

#include <cmath>

namespace mlir::enzyme::distributed {

// The scan family: `scan`, `scan_total` and `scan_combine`, the kinds of the
// scan `block` rule. They share `params` {monoid = "add" | "affine"}:
// - `add` scans by addition.
// - `affine` scans the composition of affine maps x -> a x + b, each element
//   a pair (a, b) along a pair dimension of extent 2, which follows the
//   kind's scanned dimensions in the roles: (a1, b1) then (a2, b2) is
//   (a1 a2, a2 b1 + b2).
//
// The kinds, each with the pair dimension last among its own when affine and
// batch dimensions after, the same axes on both sides:
// - scan <([s], [p]?)->([s], [p]?)>, `exclusive` optional: the inclusive (or
//   exclusive) scan along dimension 0, whose axes are local.
// - scan_total <([l], [p]?)->([p]?)>: each row's last element along l, the
//   total of an inclusive scan over l; l is local and the output drops it.
// - scan_combine <([e], [p]?), ([h], [l], [p]?)->([h], [l], [p]?)>: the scan
//   y (input 1) prefixed by the exclusive scan of the earlier blocks' totals
//   E (input 0), which is broadcast over l. E's dimension 0 pairs with y's
//   dimension 0 (the same elements, on distinct digits), and every axis is
//   parallel.

namespace {

constexpr llvm::StringLiteral kMonoid = "monoid";
constexpr llvm::StringLiteral kExclusive = "exclusive";

bool isAffine(DictionaryAttr params) {
  auto monoid = params ? params.getAs<StringAttr>(kMonoid) : StringAttr();
  return monoid && monoid.getValue() == "affine";
}

bool isExclusive(DictionaryAttr params) {
  auto exclusive = params ? params.getAs<BoolAttr>(kExclusive) : BoolAttr();
  return exclusive && exclusive.getValue();
}

DictionaryAttr getScanParams(MLIRContext *context, bool affine,
                             bool exclusive) {
  Builder builder(context);
  SmallVector<NamedAttribute> params{builder.getNamedAttr(
      kMonoid, builder.getStringAttr(affine ? "affine" : "add"))};
  if (exclusive)
    params.push_back(
        builder.getNamedAttr(kExclusive, builder.getBoolAttr(true)));
  return builder.getDictionaryAttr(params);
}

ArrayRef<sdy::DimMappingAttr> getDims(OperatorAxesAttr roles, bool isOutput,
                                      int64_t position) {
  return roles.getMappings(isOutput)[position].getDimMappings();
}

enum class ScanKind { Scan, Total, Combine };

// The number of the kind's own dimensions on each tensor position (inputs,
// then outputs): its scanned dimensions and its pair dimension.
SmallVector<int64_t> ownDimensions(ScanKind kind, bool affine) {
  int64_t pair = affine ? 1 : 0;
  switch (kind) {
  case ScanKind::Scan:
    return {1 + pair, 1 + pair};
  case ScanKind::Total:
    return {1 + pair, pair};
  case ScanKind::Combine:
    return {1 + pair, 2 + pair, 2 + pair};
  }
  llvm_unreachable("unknown scan kind");
}

// The axes of the kind's own dimensions are `local` when scanned (dimension
// 0 of a scan or scan_total, and an affine pair, which a combine of two
// elements reads whole) and parallel otherwise. Total on any roles.
BaseSignature scanSignature(ScanKind kind, OperatorAxesAttr roles,
                            DictionaryAttr params) {
  BaseSignature signature{SmallVector<AxisSignature>(
      roles.getNumAxes(), AxisSignature::parallel())};
  bool affine = isAffine(params);
  SmallVector<int64_t> own = ownDimensions(kind, affine);
  auto setLocal = [&](bool isOutput, int64_t position, int64_t dimension) {
    if (position >= static_cast<int64_t>(roles.getMappings(isOutput).size()))
      return;
    ArrayRef<sdy::DimMappingAttr> dims = getDims(roles, isOutput, position);
    if (dimension >= 0 && dimension < static_cast<int64_t>(dims.size()))
      for (int64_t axis : dims[dimension].getFactorIndices())
        signature.axes[axis] = AxisSignature::local();
  };
  if (kind != ScanKind::Combine)
    setLocal(false, 0, 0);
  if (kind == ScanKind::Scan)
    setLocal(true, 0, 0);
  if (affine) {
    int64_t numInputs = roles.getMappings(false).size();
    for (int64_t position = 0; position < numInputs; ++position)
      setLocal(false, position, own[position] - 1);
    setLocal(true, 0, own.back() - 1);
  }
  return signature;
}

// Trailing batch dimensions after each position's own ones are peeled. An
// axis that also occurs in an own dimension stays, so this is total.
PeeledBatch scanPeelBatch(ScanKind kind, OperatorAxesAttr roles,
                          DictionaryAttr params) {
  SmallVector<int64_t> own = ownDimensions(kind, isAffine(params));
  llvm::BitVector kept(roles.getNumAxes());
  int64_t index = 0;
  for (bool isOutput : {false, true})
    for (sdy::TensorMappingAttr mapping : roles.getMappings(isOutput)) {
      int64_t limit = index < static_cast<int64_t>(own.size()) ? own[index] : 0;
      ++index;
      for (auto [dimension, dim] : llvm::enumerate(mapping.getDimMappings()))
        if (static_cast<int64_t>(dimension) < limit)
          for (int64_t axis : dim.getFactorIndices())
            kept.set(axis);
    }
  PeeledBatch peeled;
  peeled.innerParams = params;
  SmallVector<int64_t> innerAxisOf(roles.getNumAxes());
  SmallVector<int64_t> innerExtents;
  for (int64_t axis = 0; axis < roles.getNumAxes(); ++axis) {
    if (!kept.test(axis)) {
      peeled.batchAxes.push_back(axis);
      continue;
    }
    innerAxisOf[axis] = peeled.innerAxes.size();
    peeled.innerAxes.push_back(axis);
    innerExtents.push_back(roles.getAxisExtent(axis));
  }
  auto innerDims = [&](bool isOutput) {
    SmallVector<SmallVector<SmallVector<int64_t>>> positions;
    for (sdy::TensorMappingAttr mapping : roles.getMappings(isOutput)) {
      SmallVector<SmallVector<int64_t>> &dims = positions.emplace_back();
      for (sdy::DimMappingAttr dim : mapping.getDimMappings()) {
        SmallVector<int64_t> axes;
        for (int64_t axis : dim.getFactorIndices())
          if (kept.test(axis))
            axes.push_back(innerAxisOf[axis]);
        if (!axes.empty() || dim.getFactorIndices().empty())
          dims.push_back(std::move(axes));
      }
    }
    return positions;
  };
  peeled.innerRoles = OperatorAxesAttr::get(roles.getContext(), innerExtents,
                                            innerDims(false), innerDims(true));
  return peeled;
}

// The element types whose identities the lowering can build (buildSplat).
// Neither monoid compares elements, so complex ones scan as well.
bool isScannable(Type type) {
  if (auto complex = dyn_cast<ComplexType>(type))
    return isa<FloatType>(complex.getElementType());
  return isa<IntegerType, FloatType>(type);
}

// Checks shared by the family: params, positions, element types, and that
// the trailing dimensions after `fromDimension[p]` of every position p list
// the same axes (the pair, when affine, and batch).
LogicalResult verifyScanFamily(const GrammarVerifyInput &input, StringRef kind,
                               ScanKind scanKind) {
  OperatorAxesAttr roles = input.roles;
  int64_t numInputs = scanKind == ScanKind::Combine ? 2 : 1;
  if (static_cast<int64_t>(roles.getMappings(false).size()) != numInputs ||
      roles.getMappings(true).size() != 1)
    return input.emitError()
           << "a " << kind << " has " << numInputs
           << (numInputs == 1 ? " input" : " inputs") << " and one output";
  for (Type type : llvm::concat<const Type>(input.inputElementTypes,
                                            input.outputElementTypes))
    if (type != input.outputElementTypes.front())
      return input.emitError()
             << "a " << kind << "'s tensors have one element type";
  if (!isScannable(input.outputElementTypes.front()))
    return input.emitError()
           << "a " << kind << "'s elements are integers, floats or complex "
           << "floats, found " << input.outputElementTypes.front();
  if (!input.params)
    return input.emitError() << "a " << kind << " has a `monoid`";
  for (NamedAttribute param : input.params) {
    StringRef name = param.getName().getValue();
    if (name == kMonoid) {
      auto monoid = dyn_cast<StringAttr>(param.getValue());
      if (!monoid ||
          (monoid.getValue() != "add" && monoid.getValue() != "affine"))
        return input.emitError()
               << "a " << kind << "'s `monoid` is \"add\" or \"affine\"";
      continue;
    }
    if (name == kExclusive && scanKind == ScanKind::Scan &&
        isa<BoolAttr>(param.getValue()))
      continue;
    return input.emitError()
           << "a " << kind << " has no parameter `" << name << "` of that type";
  }
  if (!input.params.get(kMonoid))
    return input.emitError() << "a " << kind << " has a `monoid`";

  // Each position's own dimensions: the scanned or paired ones, then the
  // pair. What follows them is the same on every position.
  SmallVector<int64_t> own = ownDimensions(scanKind, isAffine(input.params));
  int64_t pair = isAffine(input.params) ? 1 : 0;
  SmallVector<ArrayRef<sdy::DimMappingAttr>> positions;
  for (bool isOutput : {false, true})
    for (sdy::TensorMappingAttr mapping : roles.getMappings(isOutput))
      positions.push_back(mapping.getDimMappings());
  // The dimensions from the pair on: the pair, then batch.
  auto tail = [&](size_t position) {
    return positions[position].drop_front(own[position] - pair);
  };
  for (auto [position, dims] : llvm::enumerate(positions)) {
    if (static_cast<int64_t>(dims.size()) < own[position])
      return input.emitError()
             << "a " << kind << "'s tensor position " << position
             << " needs at least " << own[position] << " dimensions";
    if (tail(position) != tail(0))
      return input.emitError()
             << "a " << kind
             << "'s pair and batch dimensions have the same axes on every "
                "tensor";
  }
  if (pair) {
    ArrayRef<int64_t> axes = tail(0).front().getFactorIndices();
    if (axes.size() != 1 || roles.getAxisExtent(axes.front()) != 2)
      return input.emitError()
             << "an affine " << kind << "'s pair dimension is one axis of "
             << "extent 2";
  }
  switch (scanKind) {
  case ScanKind::Scan:
    if (positions[0].front() != positions[1].front())
      return input.emitError()
             << "a scan's scanned dimension has the same axes on both sides";
    break;
  case ScanKind::Total:
    break;
  case ScanKind::Combine:
    if (positions[1].take_front(2) != positions[2].take_front(2))
      return input.emitError() << "a scan_combine's output has the scan's "
                                  "dimensions";
    if (roles.getDimExtent(false, 0, 0) != roles.getDimExtent(false, 1, 0))
      return input.emitError() << "a scan_combine's totals have the extent "
                                  "of the scan's blocks";
    break;
  }
  return success();
}

// Whether `from`'s digit at each place (d, j) with d >= `fromDimension` is
// held as `to`'s digit at (d + `shift`, j), and the two agree on those
// dimensions' digits: the shared dimensions of two positions are laid out
// alike. `from` holds nothing else.
bool heldAlike(const TensorAssignment &from, int64_t fromDimension,
               const TensorAssignment &to, int64_t shift) {
  for (int64_t dimension = fromDimension,
               count = static_cast<int64_t>(from.dims.size());
       dimension < count; ++dimension)
    if (dimension + shift >= static_cast<int64_t>(to.dims.size()) ||
        from.dims[dimension] != to.dims[dimension + shift])
      return false;
  for (auto [fromPlace, toPlace] : llvm::zip_equal(from.layout, to.layout)) {
    if (!fromPlace) {
      if (toPlace && toPlace->dimension - shift >= fromDimension)
        return false;
      continue;
    }
    if (fromPlace->dimension < fromDimension || !toPlace ||
        *toPlace != DigitPlace{fromPlace->dimension + shift, fromPlace->digit})
      return false;
  }
  return true;
}

bool holdsDimension(const TensorAssignment &tensor, int64_t dimension) {
  return llvm::any_of(tensor.layout, [&](std::optional<DigitPlace> place) {
    return place && place->dimension == dimension;
  });
}

// Whether `tensor`'s local tile is in natural order (getNaturalLocalOrder),
// one local dimension per dimension, as totalLower and combineLower read it.
bool inNaturalOrder(const TensorAssignment &tensor) {
  return tensor.localOrder == getNaturalLocalOrder(tensor.dims, tensor.layout);
}

bool scanAdmits(Operation *op, const TermAssignment &assignment) {
  auto [roles, params] = getRolesAndParams(op);
  const TensorAssignment &tensor = assignment.inputs[0];
  return sameTensorAssignment(tensor, assignment.outputs[0]) &&
         !holdsDimension(tensor, 0) &&
         (!isAffine(params) || !holdsDimension(tensor, 1));
}

bool totalAdmits(Operation *op, const TermAssignment &assignment) {
  auto [roles, params] = getRolesAndParams(op);
  const TensorAssignment &input = assignment.inputs[0];
  return inNaturalOrder(input) && inNaturalOrder(assignment.outputs[0]) &&
         !holdsDimension(input, 0) &&
         (!isAffine(params) || !holdsDimension(input, 1)) &&
         heldAlike(input, 1, assignment.outputs[0], -1);
}

bool combineAdmits(Operation *op, const TermAssignment &assignment) {
  auto [roles, params] = getRolesAndParams(op);
  const TensorAssignment &totals = assignment.inputs[0];
  const TensorAssignment &scan = assignment.inputs[1];
  if (!inNaturalOrder(totals) || !inNaturalOrder(scan) ||
      !sameTensorAssignment(scan, assignment.outputs[0]) ||
      (isAffine(params) && holdsDimension(scan, 2)))
    return false;
  // The totals' dimension 0 is held as the scan's dimension 0, and the rest
  // as the scan's after its l.
  TensorAssignment head = totals, rest = totals;
  for (std::optional<DigitPlace> &place : head.layout)
    if (place && place->dimension != 0)
      place = std::nullopt;
  for (std::optional<DigitPlace> &place : rest.layout)
    if (place && place->dimension == 0)
      place = std::nullopt;
  TensorAssignment scanHead = scan;
  for (std::optional<DigitPlace> &place : scanHead.layout)
    if (place && place->dimension != 0)
      place = std::nullopt;
  return totals.dims[0] == scan.dims[0] && head.layout == scanHead.layout &&
         heldAlike(rest, 1, scan, 1);
}

// Fills `body` with the scan's monoid on `numOperands` operands of
// `elementType`: a sum for one, and for two the composition of affine maps,
// (a1, b1) then (a2, b2) is (a1 a2, a2 b1 + b2). The block's arguments are
// the left operands, then the right ones.
void buildMonoidBody(OpBuilder &builder, Location loc, Region &body,
                     int64_t numOperands, Type elementType) {
  OpBuilder::InsertionGuard guard(builder);
  auto scalarType = RankedTensorType::get({}, elementType);
  SmallVector<Type> argumentTypes(2 * numOperands, scalarType);
  Block *block = builder.createBlock(
      &body, {}, argumentTypes, SmallVector<Location>(2 * numOperands, loc));
  if (numOperands == 1) {
    Value sum = builder.create<stablehlo::AddOp>(loc, block->getArgument(0),
                                                 block->getArgument(1));
    builder.create<stablehlo::ReturnOp>(loc, sum);
    return;
  }
  Value a1 = block->getArgument(0), b1 = block->getArgument(1);
  Value a2 = block->getArgument(2), b2 = block->getArgument(3);
  Value a = builder.create<stablehlo::MulOp>(loc, a1, a2);
  Value scaled = builder.create<stablehlo::MulOp>(loc, a2, b1);
  Value b = builder.create<stablehlo::AddOp>(loc, scaled, b2);
  builder.create<stablehlo::ReturnOp>(loc, ValueRange{a, b});
}

// The local program of a scan: the tile moved to [other digits..., N] with
// the scanned digits last (as a local sort does), and a reduce_window along
// the last dimension whose window covers each element's prefix. An affine
// scan slices its pair into the a and b halves and reduces the two together.
// An exclusive scan shifts the result by one with a pad of the identity. The
// steps then run back.
FailureOr<SmallVector<Value>> scanLower(LoweringContext &context, Operation *op,
                                        const TermAssignment &assignment,
                                        ValueRange localInputs) {
  OpBuilder &builder = context.builder;
  Location loc = context.loc;
  DictionaryAttr params = getRolesAndParams(op).params;
  const TensorAssignment &tensor = assignment.inputs[0];
  auto localType = cast<RankedTensorType>(localInputs[0].getType());
  Type elementType = localType.getElementType();

  SmallVector<DigitPlace> localDigits = getLocalDigits(tensor);
  SmallVector<int64_t> permutation, operandShape;
  std::optional<int64_t> pairPosition;
  for (auto [index, place] : llvm::enumerate(localDigits)) {
    if (place.dimension == 0)
      continue;
    if (isAffine(params) && place.dimension == 1)
      pairPosition = operandShape.size();
    permutation.push_back(index);
    operandShape.push_back(getDigitExtent(tensor, place));
  }
  for (int64_t digit = 0, count = tensor.dims[0].size(); digit < count; ++digit)
    permutation.push_back(llvm::find(localDigits, DigitPlace{0, digit}) -
                          localDigits.begin());
  int64_t length = getDimensionSize(tensor.dims[0]);
  operandShape.push_back(length);
  int64_t rank = operandShape.size();

  LocalTile tile(context, localInputs[0]);
  tile.reshape(getLocalDigitShape(tensor));
  tile.transpose(permutation);
  SmallVector<int64_t> permutedShape(tile.getShape());
  tile.reshape(operandShape);

  // The operands the window reduces together: the whole tile, or the affine
  // pair's a and b halves.
  SmallVector<Value, 2> operands;
  if (pairPosition)
    for (int64_t half : {0, 1})
      operands.push_back(
          buildUnitSlice(builder, loc, tile.get(), *pairPosition, half));
  else
    operands.push_back(tile.get());
  int64_t numOperands = operands.size();
  auto scannedType = cast<RankedTensorType>(operands.front().getType());
  RankedTensorType scalarType = RankedTensorType::get({}, elementType);
  // The identities: 0 for add, (1, 0) for affine.
  auto identityOf = [&](int64_t operand) -> int64_t {
    return numOperands == 2 && operand == 0 ? 1 : 0;
  };
  SmallVector<Value, 2> identities;
  for (int64_t operand = 0; operand < numOperands; ++operand)
    identities.push_back(
        buildSplat(builder, loc, scalarType, identityOf(operand)));

  SmallVector<int64_t> window(rank, 1), padding(2 * rank, 0);
  window.back() = length;
  padding[2 * (rank - 1)] = length - 1;
  auto reduce = builder.create<stablehlo::ReduceWindowOp>(
      loc, SmallVector<Type>(numOperands, scannedType), operands, identities,
      builder.getDenseI64ArrayAttr(window), DenseI64ArrayAttr(),
      DenseI64ArrayAttr(), DenseI64ArrayAttr(),
      DenseIntElementsAttr::get(
          RankedTensorType::get({rank, 2}, builder.getI64Type()), padding));
  buildMonoidBody(builder, loc, reduce.getBody(), numOperands, elementType);
  SmallVector<Value, 2> scanned(reduce.getResults());

  if (isExclusive(params)) {
    SmallVector<int64_t> low(rank, 0), high(rank, 0), interior(rank, 0);
    low.back() = 1;
    high.back() = -1;
    for (auto [operand, value] : llvm::enumerate(scanned))
      value = builder.create<stablehlo::PadOp>(
          loc, value, buildSplat(builder, loc, scalarType, identityOf(operand)),
          builder.getDenseI64ArrayAttr(low), builder.getDenseI64ArrayAttr(high),
          builder.getDenseI64ArrayAttr(interior));
  }
  if (pairPosition)
    tile.set(
        builder.create<stablehlo::ConcatenateOp>(loc, scanned, *pairPosition));
  else
    tile.set(scanned.front());
  tile.reshape(permutedShape);
  tile.transpose(invertPermutationVector(permutation));
  tile.reshape(localType.getShape());
  return SmallVector<Value>{tile.get()};
}

// The last element of each row along l: the tile as one dimension per local
// digit, sliced at the last value of every digit of l, then reshaped to the
// output's tile.
FailureOr<SmallVector<Value>> totalLower(LoweringContext &context,
                                         Operation *op,
                                         const TermAssignment &assignment,
                                         ValueRange localInputs) {
  OpBuilder &builder = context.builder;
  const TensorAssignment &tensor = assignment.inputs[0];
  Type elementType = getElementTypes(op).second.front();
  LocalTile tile(context, localInputs[0]);
  tile.reshape(getLocalDigitShape(tensor));
  SmallVector<int64_t> start, limit(tile.getShape());
  for (DigitPlace place : getLocalDigits(tensor))
    start.push_back(place.dimension == 0 ? getDigitExtent(tensor, place) - 1
                                         : 0);
  Value last = builder.create<stablehlo::SliceOp>(
      context.loc, tile.get(), builder.getDenseI64ArrayAttr(start),
      builder.getDenseI64ArrayAttr(limit),
      builder.getDenseI64ArrayAttr(SmallVector<int64_t>(start.size(), 1)));
  tile.set(last);
  tile.reshape(getLocalType(assignment.outputs[0], elementType).getShape());
  return SmallVector<Value>{tile.get()};
}

// The totals broadcast over l onto the scan's tile, then combined with it,
// the totals first: an add, or for affine (aE, bE) then (a, b), which is
// (aE a, a bE + b) on the pair's halves.
FailureOr<SmallVector<Value>> combineLower(LoweringContext &context,
                                           Operation *op,
                                           const TermAssignment &assignment,
                                           ValueRange localInputs) {
  OpBuilder &builder = context.builder;
  Location loc = context.loc;
  DictionaryAttr params = getRolesAndParams(op).params;
  Value scan = localInputs[1];
  auto scanType = cast<RankedTensorType>(scan.getType());
  SmallVector<int64_t> broadcastDimensions;
  for (int64_t dimension = 0; dimension < scanType.getRank(); ++dimension)
    if (dimension != 1)
      broadcastDimensions.push_back(dimension);
  Value totals = builder.create<stablehlo::BroadcastInDimOp>(
      loc, scanType, localInputs[0],
      builder.getDenseI64ArrayAttr(broadcastDimensions));
  if (!isAffine(params))
    return SmallVector<Value>{
        builder.create<stablehlo::AddOp>(loc, totals, scan)};

  // combineAdmits keeps the pair local, and the tile is in natural order, so
  // the pair is local dimension 2.
  constexpr int64_t pairDimension = 2;
  Value totalA = buildUnitSlice(builder, loc, totals, pairDimension, 0);
  Value totalB = buildUnitSlice(builder, loc, totals, pairDimension, 1);
  Value scanA = buildUnitSlice(builder, loc, scan, pairDimension, 0);
  Value scanB = buildUnitSlice(builder, loc, scan, pairDimension, 1);
  Value a = builder.create<stablehlo::MulOp>(loc, totalA, scanA);
  Value scaled = builder.create<stablehlo::MulOp>(loc, scanA, totalB);
  Value b = builder.create<stablehlo::AddOp>(loc, scaled, scanB);
  return SmallVector<Value>{builder.create<stablehlo::ConcatenateOp>(
      loc, ValueRange{a, b}, pairDimension)};
}

// The factors of a scan key's scanned dimension and, when affine, its pair.
struct ScanKeyDims {
  SmallVector<AxisFactor> scanned, pair;
  bool affine;
  Type elementType;
};

ScanKeyDims readScanKey(GrammarTermOp term) {
  OperatorAxesAttr roles = term.getRoles();
  SmallVector<SmallVector<Value>> axisFactors = term.getOperatorAxisFactors();
  auto factorsOf = [&](int64_t dimension) {
    SmallVector<AxisFactor> factors;
    for (int64_t axis : getDims(roles, false, 0)[dimension].getFactorIndices())
      for (Value factor : axisFactors[axis])
        factors.push_back(cast<AxisFactor>(factor));
    return factors;
  };
  ScanKeyDims dims;
  dims.affine = isAffine(term.getParams().value_or(nullptr));
  dims.scanned = factorsOf(0);
  if (dims.affine)
    dims.pair = factorsOf(1);
  dims.elementType = term.getTensor(/*isOutput=*/true, 0)
                         .getTensor()
                         .getType()
                         .getElementType();
  return dims;
}

SmallVector<Attribute> blockSplits(GrammarTermOp term) {
  if (isExclusive(term.getParams().value_or(nullptr)))
    return {};
  ScanKeyDims dims = readScanKey(term);
  SmallVector<int64_t> extents = extentsOf(dims.scanned);
  int64_t length = llvm::product_of(extents);
  SmallVector<int64_t> tops;
  for (int64_t top = 2; top * 2 <= length; ++top)
    if (length % top == 0 && findCut(extents, top))
      tops.push_back(top);
  auto imbalance = [&](int64_t top) {
    return std::abs(std::log2(double(top)) - std::log2(double(length / top)));
  };
  llvm::stable_sort(tops, [&](int64_t lhs, int64_t rhs) {
    return imbalance(lhs) < imbalance(rhs);
  });
  return llvm::map_to_vector(tops, [&](int64_t top) -> Attribute {
    return IntegerAttr::get(IntegerType::get(term.getContext(), 64), top);
  });
}

// Builds a term of `kind` whose positions have the given dimensions, each a
// list of operator axes (one axis per dimension).
DerivationTensor buildTerm(DerivationBuilder &builder, StringRef kind,
                           ValueRange inputs,
                           ArrayRef<SmallVector<OperatorAxis>> inputDims,
                           ArrayRef<OperatorAxis> outputDims,
                           DictionaryAttr params, Type elementType) {
  SmallVector<OperatorAxis> axes;
  auto indexOf = [&](OperatorAxis axis) -> int64_t {
    auto *found = llvm::find(axes, axis);
    if (found != axes.end())
      return found - axes.begin();
    axes.push_back(axis);
    return axes.size() - 1;
  };
  auto dimsOf = [&](ArrayRef<OperatorAxis> position) {
    SmallVector<SmallVector<int64_t>> dims;
    for (OperatorAxis axis : position)
      dims.push_back({indexOf(axis)});
    return dims;
  };
  SmallVector<SmallVector<SmallVector<int64_t>>> inputRoles;
  for (ArrayRef<OperatorAxis> position : inputDims)
    inputRoles.push_back(dimsOf(position));
  SmallVector<SmallVector<int64_t>> outputRoles = dimsOf(outputDims);
  SmallVector<int64_t> extents =
      llvm::map_to_vector(axes, [](OperatorAxis axis) {
        return static_cast<int64_t>(axis.getType().getExtent());
      });
  OperatorAxesAttr roles = OperatorAxesAttr::get(
      elementType.getContext(), extents, inputRoles, {outputRoles});
  return builder.term(kind, inputs, axes, roles, params, {elementType})[0];
}

// The scan `block` rule, on an inclusive scan of extent N, cut into a top h
// and a bottom l (the choice is h):
//   y = scan over l, batched over h;
//   R = scan_total of y over l, a total per block;
//   a relayout of R onto a fresh h1, so that the scan over h can be local
//   whatever holds h in y;
//   E = exclusive scan over h1;
//   a relayout of E onto a fresh h2, which scan_combine pairs with y's h, so
//   that E can be held as y holds h;
//   S = scan_combine(E, y), the key's output.
// Choices are every h that both cuts the dimension and leaves both parts at
// least 2, most balanced first.
SmallVector<DerivationTensor> applyBlock(DerivationBuilder &builder,
                                         GrammarTermOp term, Attribute choice) {
  ScanKeyDims dims = readScanKey(term);
  MLIRContext *context = term.getContext();
  int64_t top = cast<IntegerAttr>(choice).getInt();
  auto [topFactors, bottomFactors] = cutFactors(builder, dims.scanned, top);
  OperatorAxis h = builder.product(topFactors);
  OperatorAxis l = builder.product(bottomFactors);
  SmallVector<OperatorAxis> pair;
  if (dims.affine)
    pair.push_back(builder.product(dims.pair));
  auto withPair = [&](SmallVector<OperatorAxis> position) {
    llvm::append_range(position, pair);
    return position;
  };
  DictionaryAttr inclusive = getScanParams(context, dims.affine, false);
  DictionaryAttr exclusive = getScanParams(context, dims.affine, true);
  DictionaryAttr monoid = inclusive;

  DerivationTensor y =
      buildTerm(builder, "scan", term.getInputs()[0], {withPair({l})},
                withPair({l}), inclusive, dims.elementType);
  DerivationTensor totals =
      buildTerm(builder, "scan_total", ValueRange(y), {withPair({l})},
                withPair({}), monoid, dims.elementType);
  AxisFactor fresh = builder.newAxis(top);
  OperatorAxis h1 = builder.product({fresh});
  DerivationTensor movedTotals =
      buildTerm(builder, "relayout", ValueRange(totals), {{h}}, {h1},
                /*params=*/nullptr, dims.elementType);
  DerivationTensor exclusiveTotals =
      buildTerm(builder, "scan", ValueRange(movedTotals), {withPair({h1})},
                withPair({h1}), exclusive, dims.elementType);
  AxisFactor freshAgain = builder.newAxis(top);
  OperatorAxis h2 = builder.product({freshAgain});
  DerivationTensor placedTotals =
      buildTerm(builder, "relayout", ValueRange(exclusiveTotals), {{h1}}, {h2},
                /*params=*/nullptr, dims.elementType);
  return {buildTerm(builder, "scan_combine", ValueRange{placedTotals, y},
                    {withPair({h2}), withPair({h, l})}, withPair({h, l}),
                    monoid, dims.elementType)};
}

void registerScanFamilyKind(GrammarRegistry &registry, StringRef name,
                            ScanKind kind) {
  GrammarKindEntry entry{
      [kind](OperatorAxesAttr roles, DictionaryAttr params) {
        return scanSignature(kind, roles, params);
      },
      [kind](OperatorAxesAttr roles, DictionaryAttr params) {
        return scanPeelBatch(kind, roles, params);
      },
      [name = name.str(), kind](const GrammarVerifyInput &input) {
        return verifyScanFamily(input, name, kind);
      }};
  switch (kind) {
  case ScanKind::Scan:
    entry.admits = scanAdmits;
    entry.lower = scanLower;
    break;
  case ScanKind::Total:
    entry.admits = totalAdmits;
    entry.lower = totalLower;
    break;
  case ScanKind::Combine:
    entry.admits = combineAdmits;
    entry.lower = combineLower;
    break;
  }
  registry.registerEntry(name, std::move(entry));
}

} // namespace

void registerScanKinds(GrammarRegistry &registry) {
  registerScanFamilyKind(registry, "scan", ScanKind::Scan);
  registerScanFamilyKind(registry, "scan_total", ScanKind::Total);
  registerScanFamilyKind(registry, "scan_combine", ScanKind::Combine);
  registry.registerRule("scan", {"block", blockSplits, applyBlock});
}

} // namespace mlir::enzyme::distributed
