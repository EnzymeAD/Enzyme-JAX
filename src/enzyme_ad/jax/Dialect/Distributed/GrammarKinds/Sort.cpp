#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/LocalTile.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OperatorImport.h"

#include "mlir/Dialect/Utils/IndexingUtils.h"

#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::enzyme::distributed {

// The bitonic sort family: `sort`, `merge_bitonic` and `srt_swap`, the kinds
// of the bitonic rules (SortRules.cpp). They share their roles and params:
//
// - Roles are <([o...], [f_1], ..., [f_k], [b]...)->(...)>, one input and one
//   output of one element type, the same logical dimensions on both sides.
//   - Dimension 0 is the ordered dimension, sorted (sort), merged as a bitonic
//     sequence (merge_bitonic) or compare-exchanged across its two halves
//     (srt_swap, extent 2). Its axes are the same on both sides, or none of
//     them is: a rule writes the key's output through fresh axes after a
//     relayout this way (one-sided, as a dft's transformed dimensions are).
//   - Dimensions 1 to k are the flip dimensions, each one axis of extent 2 on
//     both sides. An element is ordered against `descending` when the sum of
//     its flip indices is odd: the direction tuple of the bitonic rules,
//     indexed by the XOR of its digits.
//   - Later dimensions are batch, the same axes on both sides. A program-form
//     term spells its batch this way; derivation IR may too.
// - `params` holds `descending` (default false) and `flip_dimensions` (k,
//   default 0). Neither names an axis, so renumbering the axes keeps them.
//
// Every axis outside dimension 0 is parallel. The base cases of sort and
// merge_bitonic are a local sort, so their ordered axes are local. srt_swap's
// ordered axis is custom-terminal: its base case communicates when a mesh
// digit holds it.

namespace {

constexpr llvm::StringLiteral kDescending = "descending";
constexpr llvm::StringLiteral kFlipDimensions = "flip_dimensions";

int64_t getRank(OperatorAxesAttr roles, bool isOutput) {
  return roles.getMappings(isOutput).front().getDimMappings().size();
}

ArrayRef<int64_t> getDimAxes(OperatorAxesAttr roles, bool isOutput,
                             int64_t dimension) {
  return roles.getMappings(isOutput)
      .front()
      .getDimMappings()[dimension]
      .getFactorIndices();
}

// The signature every kind of the family has, with `ordered` on the axes of
// dimension 0. Total on any roles, as the term verifier asks before `verify`.
BaseSignature sortFamilySignature(OperatorAxesAttr roles,
                                  AxisSignature ordered) {
  BaseSignature signature{SmallVector<AxisSignature>(
      roles.getNumAxes(), AxisSignature::parallel())};
  for (bool isOutput : {false, true})
    for (sdy::TensorMappingAttr mapping : roles.getMappings(isOutput)) {
      ArrayRef<sdy::DimMappingAttr> dims = mapping.getDimMappings();
      if (dims.empty())
        continue;
      for (int64_t axis : dims.front().getFactorIndices())
        signature.axes[axis] = ordered;
    }
  return signature;
}

// The batch dimensions after the flip dimensions are peeled whole. An axis
// that also occurs in a kept dimension, which `verify` rejects, stays, so
// this is total on any roles.
PeeledBatch sortFamilyPeelBatch(OperatorAxesAttr roles, DictionaryAttr params) {
  // The ordered dimension 0 and the `flips` flip dimensions after it are kept;
  // the rest are batch.
  int64_t flips = getSortFlipCount(params);
  llvm::BitVector inKept(roles.getNumAxes());
  for (bool isOutput : {false, true})
    for (sdy::TensorMappingAttr mapping : roles.getMappings(isOutput))
      for (auto [dimension, dim] : llvm::enumerate(mapping.getDimMappings()))
        if (static_cast<int64_t>(dimension) <= flips)
          for (int64_t axis : dim.getFactorIndices())
            inKept.set(axis);

  PeeledBatch peeled;
  peeled.innerParams = params;
  SmallVector<int64_t> innerAxisOf(roles.getNumAxes());
  SmallVector<int64_t> innerExtents;
  for (int64_t axis = 0; axis < roles.getNumAxes(); ++axis) {
    if (!inKept.test(axis)) {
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
      for (auto [dimension, dim] : llvm::enumerate(mapping.getDimMappings())) {
        SmallVector<int64_t> axes;
        for (int64_t axis : dim.getFactorIndices())
          if (inKept.test(axis))
            axes.push_back(innerAxisOf[axis]);
        if (static_cast<int64_t>(dimension) > flips && axes.empty())
          continue;
        dims.push_back(std::move(axes));
      }
    }
    return positions;
  };
  peeled.innerRoles = OperatorAxesAttr::get(roles.getContext(), innerExtents,
                                            innerDims(false), innerDims(true));
  return peeled;
}

bool isOrderable(Type elementType) {
  return isa<IntegerType, FloatType>(elementType);
}

// The checks the family shares. `kind` names the kind in diagnostics, and
// `isSwap` additionally requires the ordered dimension to have extent 2.
LogicalResult verifySortFamily(const GrammarVerifyInput &input, StringRef kind,
                               bool isSwap) {
  OperatorAxesAttr roles = input.roles;
  if (roles.getMappings(false).size() != 1 ||
      roles.getMappings(true).size() != 1)
    return input.emitError() << "a " << kind << " has one input and one output";
  if (input.inputElementTypes.front() != input.outputElementTypes.front())
    return input.emitError()
           << "a " << kind << "'s input and output have different element "
           << "types, " << input.inputElementTypes.front() << " and "
           << input.outputElementTypes.front();
  if (!isOrderable(input.inputElementTypes.front()))
    return input.emitError() << "a " << kind
                             << "'s elements are ordered, so they are integers "
                                "or floats, found "
                             << input.inputElementTypes.front();
  if (input.params)
    for (NamedAttribute param : input.params) {
      if (param.getName() == kDescending) {
        if (!isa<BoolAttr>(param.getValue()))
          return input.emitError()
                 << "a " << kind << "'s `descending` must be a bool";
        continue;
      }
      if (param.getName() == kFlipDimensions) {
        auto count = dyn_cast<IntegerAttr>(param.getValue());
        if (!count || count.getInt() < 0)
          return input.emitError() << "a " << kind
                                   << "'s `flip_dimensions` must be an "
                                      "integer of at least 0";
        continue;
      }
      return input.emitError()
             << "a " << kind << " has no parameter `"
             << param.getName().getValue()
             << "`: its parameters are `descending` and `flip_dimensions`";
    }

  int64_t flips = getSortFlipCount(input.params);
  int64_t rank = getRank(roles, false);
  if (rank != getRank(roles, true) || flips >= rank)
    return input.emitError()
           << "a " << kind << " with " << flips
           << " flip dimensions has the same number of dimensions on both "
              "sides, more than its flip dimensions";

  ArrayRef<int64_t> inputOrdered = getDimAxes(roles, false, 0);
  ArrayRef<int64_t> outputOrdered = getDimAxes(roles, true, 0);
  int64_t extent = roles.getDimExtent(false, 0, 0);
  if (extent != roles.getDimExtent(true, 0, 0))
    return input.emitError()
           << "a " << kind
           << "'s dimension 0 has different extents on its input and output";
  if (inputOrdered != outputOrdered &&
      llvm::any_of(inputOrdered, [&](int64_t axis) {
        return llvm::is_contained(outputOrdered, axis);
      }))
    return input.emitError() << "a " << kind
                             << "'s dimension 0 has the same axes on both "
                                "sides or shares none";
  if (isSwap && extent != 2)
    return input.emitError()
           << "a srt_swap's dimension 0 has extent 2, found " << extent;

  for (int64_t dimension = 1; dimension < rank; ++dimension) {
    ArrayRef<int64_t> axes = getDimAxes(roles, false, dimension);
    if (axes != getDimAxes(roles, true, dimension))
      return input.emitError() << "a " << kind << "'s dimension " << dimension
                               << " has the same axes on both sides";
    if (dimension <= flips &&
        (axes.size() != 1 || roles.getAxisExtent(axes.front()) != 2))
      return input.emitError() << "a " << kind << "'s flip dimension "
                               << dimension << " is one axis of extent 2";
  }
  return success();
}

// Every kind of the family keeps its layout, so its output is laid out as its
// input; the ordered dimension's digits are then held alike on both sides.
bool keepsLayout(const TermAssignment &assignment) {
  return sameTensorAssignment(assignment.inputs[0], assignment.outputs[0]);
}

// A local sort needs every digit of the ordered dimension on the device.
bool localSortAdmits(Operation *op, const TermAssignment &assignment) {
  if (!keepsLayout(assignment))
    return false;
  const TensorAssignment &tensor = assignment.inputs[0];
  return llvm::all_of(tensor.layout, [](std::optional<DigitPlace> place) {
    return !place || place->dimension != 0;
  });
}

// srt_swap's ordered dimension is one digit, local or held.
bool swapAdmits(Operation *op, const TermAssignment &assignment) {
  ArrayRef<int64_t> ordered = assignment.inputs[0].dims[0];
  return keepsLayout(assignment) && ordered.size() == 1 && ordered.front() == 2;
}

// Whether `place` is a digit of a flip dimension.
auto isFlipDigit(int64_t flips) {
  return [flips](DigitPlace place) {
    return place.dimension >= 1 && place.dimension <= flips;
  };
}

// A stablehlo.sort of `value` along `dimension`, ascending, or descending when
// `descending`.
Value buildSort(OpBuilder &builder, Location loc, Value value,
                int64_t dimension, bool descending) {
  auto sort = builder.create<stablehlo::SortOp>(
      loc, ValueRange(value), builder.getI64IntegerAttr(dimension),
      builder.getBoolAttr(false));
  OpBuilder::InsertionGuard guard(builder);
  auto scalarType = RankedTensorType::get(
      {}, cast<RankedTensorType>(value.getType()).getElementType());
  Block *comparator = builder.createBlock(&sort.getComparator(), {},
                                          {scalarType, scalarType}, {loc, loc});
  Value ordered = builder.create<stablehlo::CompareOp>(
      loc, comparator->getArgument(0), comparator->getArgument(1),
      descending ? stablehlo::ComparisonDirection::GT
                 : stablehlo::ComparisonDirection::LT);
  builder.create<stablehlo::ReturnOp>(loc, ordered);
  return sort.getResult(0);
}

// The base case of sort and merge_bitonic: a local stablehlo.sort.
//
// The local tile is reshaped to one dimension per local digit, transposed so
// that the other digits come first and the ordered digits last, major to
// minor, and reshaped to [other digits..., N], which is sorted along its last
// dimension in the term's direction. Where the term has flip dimensions, the
// rows whose flip parity is odd take the sorted row reversed (a reverse and a
// select on the parity of the flip digits, held ones read off the device
// coordinate). The steps then run back to the local tile.
FailureOr<SmallVector<Value>> localSortLower(LoweringContext &context,
                                             Operation *op,
                                             const TermAssignment &assignment,
                                             ValueRange localInputs) {
  OpBuilder &builder = context.builder;
  Location loc = context.loc;
  DictionaryAttr params = getRolesAndParams(op).params;
  int64_t flips = getSortFlipCount(params);
  const TensorAssignment &tensor = assignment.inputs[0];
  ArrayRef<int64_t> localShape =
      cast<RankedTensorType>(localInputs[0].getType()).getShape();

  SmallVector<DigitPlace> localDigits = getLocalDigits(tensor);
  SmallVector<int64_t> permutation, operandShape;
  SmallVector<DigitPlace> otherDigits;
  for (auto [index, place] : llvm::enumerate(localDigits)) {
    if (place.dimension == 0)
      continue;
    otherDigits.push_back(place);
    permutation.push_back(index);
    operandShape.push_back(getDigitExtent(tensor, place));
  }
  SmallVector<DigitPlace> orderedDigits;
  for (int64_t digit = 0, count = tensor.dims[0].size(); digit < count;
       ++digit) {
    orderedDigits.push_back({0, digit});
    permutation.push_back(llvm::find(localDigits, orderedDigits.back()) -
                          localDigits.begin());
  }
  operandShape.push_back(getDimensionSize(tensor.dims[0]));
  int64_t sortedDimension = operandShape.size() - 1;

  LocalTile tile(context, localInputs[0]);
  tile.reshape(getLocalDigitShape(tensor));
  tile.transpose(permutation);
  SmallVector<int64_t> permutedShape(tile.getShape());
  tile.reshape(operandShape);
  Value sorted = buildSort(builder, loc, tile.get(), sortedDimension,
                           isSortDescending(params));
  tile.set(sorted);
  if (flips > 0) {
    // The parity of each row's flip digits, on [other digits..., N].
    TensorAssignment rows{tensor.dims, tensor.layout, {}};
    for (DigitPlace place : otherDigits)
      rows.localOrder.push_back({place});
    rows.localOrder.push_back(orderedDigits);
    auto countsInParity = [isFlip = isFlipDigit(flips)](DigitPlace place) {
      return isFlip(place) ? int64_t(1) : int64_t(0);
    };
    Value parity = buildIndexFromDigits(
        context, rows, tile.typeOf(builder.getI64Type()), countsInParity);
    Value odd = buildParityPredicate(builder, loc, parity, 1);
    Value reversed = builder.create<stablehlo::ReverseOp>(
        loc, sorted, builder.getDenseI64ArrayAttr(sortedDimension));
    tile.set(builder.create<stablehlo::SelectOp>(loc, odd, reversed, sorted));
  }
  tile.reshape(permutedShape);
  tile.transpose(invertPermutationVector(permutation));
  tile.reshape(localShape);
  return SmallVector<Value>{tile.get()};
}

// The base case of srt_swap: a compare-exchange across the two halves of its
// ordered digit m. The half at m = 0 keeps the minimum and the half at m = 1
// the maximum, the other way round for a descending term or where the flip
// parity is odd; together, the position keeps the minimum when
// m + flip parity + descending is even.
//
// - m local: the tile is reshaped to one dimension per local digit and
//   reversed along m, which gives each element its partner. Minimum and
//   maximum, then a select on the parity, keep each position's value.
// - m held by a mesh digit: each device holds one half, so the pair of
//   devices on that mesh digit all-gather their halves (the relayout
//   collective from the term's layout to one with m local, as a last local
//   dimension). Each device then slices the two halves out of the gathered
//   tile, and minimum, maximum and a select on the parity, with m read off
//   the device coordinate, keep its own half's value.
FailureOr<SmallVector<Value>> swapLower(LoweringContext &context, Operation *op,
                                        const TermAssignment &assignment,
                                        ValueRange localInputs) {
  OpBuilder &builder = context.builder;
  Location loc = context.loc;
  DictionaryAttr params = getRolesAndParams(op).params;
  int64_t flips = getSortFlipCount(params);
  int64_t keepLowParity = isSortDescending(params) ? 1 : 0;
  const TensorAssignment &tensor = assignment.inputs[0];
  auto localType = cast<RankedTensorType>(localInputs[0].getType());
  DigitPlace swapped{0, 0};
  // 1 for the digits whose sum, with `keepLowParity`, says whether a position
  // keeps the minimum: m and the flip digits.
  auto countsInParity = [swapped,
                         isFlip = isFlipDigit(flips)](DigitPlace place) {
    return place == swapped || isFlip(place) ? int64_t(1) : int64_t(0);
  };
  // Keeps the minimum or the maximum of each position and its partner.
  auto exchange = [&](const TensorAssignment &layout, Value own,
                      Value partner) -> Value {
    Value minimum = builder.create<stablehlo::MinOp>(loc, own, partner);
    Value maximum = builder.create<stablehlo::MaxOp>(loc, own, partner);
    auto type = cast<RankedTensorType>(own.getType());
    Value parity = buildIndexFromDigits(
        context, layout, type.clone(builder.getI64Type()), countsInParity);
    Value keepsMinimum =
        buildParityPredicate(builder, loc, parity, keepLowParity);
    return builder.create<stablehlo::SelectOp>(loc, keepsMinimum, minimum,
                                               maximum);
  };

  std::optional<size_t> holder = getHoldingMeshDigit(tensor, swapped);
  if (!holder) {
    TensorAssignment digits = withDigitPerLocalDimension(tensor);
    SmallVector<DigitPlace> localDigits = getLocalDigits(tensor);
    int64_t swappedDimension =
        llvm::find(localDigits, swapped) - localDigits.begin();
    LocalTile tile(context, localInputs[0]);
    tile.reshape(getLocalDigitShape(tensor));
    Value partner = builder.create<stablehlo::ReverseOp>(
        loc, tile.get(), builder.getDenseI64ArrayAttr(swappedDimension));
    tile.set(exchange(digits, tile.get(), partner));
    tile.reshape(localType.getShape());
    return SmallVector<Value>{tile.get()};
  }

  // The term's layout with m local, as the last local dimension.
  TensorAssignment gathered = tensor;
  gathered.layout[*holder] = std::nullopt;
  gathered.localOrder.push_back({swapped});
  RankedTensorType gatheredType =
      getLocalType(gathered, localType.getElementType());
  FailureOr<Value> pair =
      buildRelayoutCollective(builder, loc, context.mesh, assignment.mesh,
                              tensor, gathered, localInputs[0], gatheredType);
  if (failed(pair))
    return failure();
  int64_t last = gatheredType.getRank() - 1;
  SmallVector<Value, 2> halves;
  for (int64_t half : {0, 1}) {
    Value slice = buildUnitSlice(builder, loc, *pair, last, half);
    halves.push_back(
        builder.create<stablehlo::ReshapeOp>(loc, localType, slice));
  }
  // Which half is this device's own doesn't matter: minimum and maximum are
  // symmetric, and the parity reads m off the device coordinate.
  return SmallVector<Value>{exchange(tensor, halves[0], halves[1])};
}

GrammarKindEntry makeSortFamilyEntry(StringRef kind, bool isSwap) {
  AxisSignature ordered =
      isSwap ? AxisSignature::customTerminal() : AxisSignature::local();
  GrammarKindEntry entry{
      [ordered](OperatorAxesAttr roles, DictionaryAttr) {
        return sortFamilySignature(roles, ordered);
      },
      sortFamilyPeelBatch,
      [kind = kind.str(), isSwap](const GrammarVerifyInput &input) {
        return verifySortFamily(input, kind, isSwap);
      }};
  entry.admits = isSwap ? swapAdmits : localSortAdmits;
  entry.lower = isSwap ? swapLower : localSortLower;
  return entry;
}

//===----------------------------------------------------------------------===//
// Import: the sort tag, and stablehlo.sort matched as `sort`
//===----------------------------------------------------------------------===//

// Why a sort's elements of `element` type aren't imported, or none.
std::optional<std::string> checkSortElements(Type element) {
  if (isa<IntegerType>(element))
    return std::nullopt;
  if (isa<FloatType>(element))
    return std::string("float sorts are not imported until the sort base "
                       "cases order NaNs and signed zeros as JAX does");
  return "the sort kind orders integers, found " + printType(element);
}

Reading readSortTag(stablehlo::CompositeOp op) {
  if (std::optional<std::string> problem = checkTensors(op, 1))
    return decline(*problem);
  TagAttributes attributes{op.getCompositeAttributes()};
  attributes.rejectOthers("sort", {"dimension", "descending"});
  std::optional<int64_t> dimension =
      attributes.readInteger("dimension", /*required=*/true);
  bool descending = attributes.readBool("descending");
  if (attributes.problem)
    return decline(*attributes.problem);

  Value data = op.getOperand(0);
  auto dataType = cast<RankedTensorType>(data.getType());
  if (std::optional<std::string> problem =
          checkDimensions(*dimension, dataType.getRank(), "dimension"))
    return decline(*problem);
  if (std::optional<std::string> problem =
          checkSortElements(dataType.getElementType()))
    return decline(*problem);
  if (std::optional<std::string> problem = checkSameShape(
          dataType, cast<RankedTensorType>(op.getResult(0).getType()),
          *dimension))
    return decline(*problem);
  return take({"sort",
               data,
               Value(),
               {*dimension},
               getSortParams(op.getContext(), descending, /*flipCount=*/0)});
}

// The compare type stablehlo.compare uses for integers of `type` when none is
// given: unsigned for unsigned integers and booleans, signed otherwise.
stablehlo::ComparisonType getNaturalCompareType(IntegerType type) {
  return type.isUnsigned() || type.getWidth() == 1
             ? stablehlo::ComparisonType::UNSIGNED
             : stablehlo::ComparisonType::SIGNED;
}

// The direction of `op`'s comparator: true for descending (GT), false for
// ascending (LT).
//
// Returns nullopt unless the comparator is exactly one LT or GT compare of
// its two arguments in order, returned as the result, with no compare type
// or `element`'s natural one.
std::optional<bool> readSortDirection(stablehlo::SortOp op,
                                      IntegerType element) {
  Block &block = op.getComparator().front();
  if (!llvm::hasNItems(block, 2))
    return std::nullopt;
  auto compare = dyn_cast<stablehlo::CompareOp>(block.front());
  Operation *terminator = block.getTerminator();
  if (!compare || terminator->getNumOperands() != 1 ||
      terminator->getOperand(0) != compare.getResult())
    return std::nullopt;
  if (compare.getLhs() != block.getArgument(0) ||
      compare.getRhs() != block.getArgument(1))
    return std::nullopt;
  if (std::optional<stablehlo::ComparisonType> type = compare.getCompareType();
      type && *type != getNaturalCompareType(element))
    return std::nullopt;
  switch (compare.getComparisonDirection()) {
  case stablehlo::ComparisonDirection::LT:
    return false;
  case stablehlo::ComparisonDirection::GT:
    return true;
  default:
    return std::nullopt;
  }
}

// A stablehlo.sort as the sort kind: one operand of integers, ordered by
// readSortDirection's comparator. Every sort resembles the kind, so any other
// is a near-miss. `is_stable` is moot for one operand.
std::optional<Reading> matchSort(stablehlo::SortOp op) {
  if (op.getInputs().size() != 1)
    return decline(Twine("it sorts ") + Twine(op.getInputs().size()) +
                   " operands, as a key/value sort does, and the sort kind "
                   "has one");
  if (std::optional<std::string> problem = checkTensors(op, 1))
    return decline(*problem);
  Value data = op.getInputs().front();
  auto dataType = cast<RankedTensorType>(data.getType());
  if (std::optional<std::string> problem =
          checkSortElements(dataType.getElementType()))
    return decline(*problem);
  std::optional<bool> descending =
      readSortDirection(op, cast<IntegerType>(dataType.getElementType()));
  if (!descending)
    return decline("its comparator is not one LT or GT compare of its two "
                   "arguments in order");
  int64_t dimension = op.getDimension();
  if (dimension < 0)
    dimension += dataType.getRank();
  return take({"sort",
               data,
               Value(),
               {dimension},
               getSortParams(op.getContext(), *descending, /*flipCount=*/0)});
}

std::optional<Reading> matchSortOperation(Operation *op) {
  if (auto sort = dyn_cast<stablehlo::SortOp>(op))
    return matchSort(sort);
  return std::nullopt;
}

} // namespace

int64_t getSortFlipCount(DictionaryAttr params) {
  if (!params)
    return 0;
  auto count = params.getAs<IntegerAttr>(kFlipDimensions);
  return count ? count.getInt() : 0;
}

bool isSortDescending(DictionaryAttr params) {
  if (!params)
    return false;
  auto descending = params.getAs<BoolAttr>(kDescending);
  return descending && descending.getValue();
}

DictionaryAttr getSortParams(MLIRContext *context, bool descending,
                             int64_t flipCount) {
  Builder builder(context);
  SmallVector<NamedAttribute> params;
  if (descending)
    params.push_back(
        builder.getNamedAttr(kDescending, builder.getBoolAttr(true)));
  if (flipCount > 0)
    params.push_back(builder.getNamedAttr(
        kFlipDimensions, builder.getI64IntegerAttr(flipCount)));
  if (params.empty())
    return nullptr;
  return builder.getDictionaryAttr(params);
}

void registerSortKinds(GrammarRegistry &registry) {
  GrammarKindEntry sort = makeSortFamilyEntry("sort", /*isSwap=*/false);
  sort.readTag = readSortTag;
  sort.matchOperation = matchSortOperation;
  registry.registerEntry("sort", std::move(sort));
  registry.registerEntry(
      "merge_bitonic", makeSortFamilyEntry("merge_bitonic", /*isSwap=*/false));
  registry.registerEntry("srt_swap",
                         makeSortFamilyEntry("srt_swap", /*isSwap=*/true));
  registerSortRules(registry);
}

} // namespace mlir::enzyme::distributed
