#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/BlockedTile.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/LocalTile.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/RuleBuilding.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OperatorImport.h"

#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::enzyme::distributed {

// The `stencil` kind: `steps` applications of a stencil of `radius` to a data
// tensor u, each a convolution with a kernel tensor k of extent 2 r + 1 in
// every dimension, with a zero boundary. Its roles are
// <([a], [b], ..., [n]...), ([ka], [kb], ...)->([a], [b], ..., [n]...)>:
// - the data's spatial dimensions, one per kernel dimension and in the
//   kernel's order, the same axes on both sides;
// - then the data's batch dimensions [n]..., the same axes on both sides,
//   which the kernel doesn't have;
// - the kernel's own axes, which nothing else has.
// `params` is {radius = r, steps = s}. A step is, for each batch index n,
//
//   u'[x, n] = sum over o in [-r, r]^d of k[o + r] u[x + o, n],
//
// with u zero outside the tensor (stablehlo.convolution's cross-correlation).
//
// The spatial axes are custom-terminal: where a mesh digit holds a dimension's
// digits, the base case exchanges halos itself, by shifts over the digits
// holding the dimension. The batch axes are parallel.
// The kernel's axes are local, so every device has the whole kernel.

namespace {

constexpr llvm::StringLiteral kRadius = "radius";
constexpr llvm::StringLiteral kSteps = "steps";

int64_t getIntParam(DictionaryAttr params, StringRef name) {
  if (!params)
    return 0;
  auto value = params.getAs<IntegerAttr>(name);
  return value ? value.getInt() : 0;
}

// The number of spatial dimensions: the kernel's rank, or with no kernel
// (roles that `verify` rejects) the data's.
int64_t getSpatialRank(OperatorAxesAttr roles) {
  ArrayRef<sdy::TensorMappingAttr> inputs = roles.getMappings(false);
  if (inputs.size() > 1)
    return inputs[1].getDimMappings().size();
  return inputs.empty() ? 0 : inputs[0].getDimMappings().size();
}

// Total on any roles, as the term verifier asks before `verify`.
BaseSignature stencilSignature(OperatorAxesAttr roles, DictionaryAttr) {
  BaseSignature signature{SmallVector<AxisSignature>(
      roles.getNumAxes(), AxisSignature::customTerminal())};
  int64_t spatialRank = getSpatialRank(roles);
  for (bool isOutput : {false, true}) {
    ArrayRef<sdy::TensorMappingAttr> mappings = roles.getMappings(isOutput);
    if (mappings.empty())
      continue;
    ArrayRef<sdy::DimMappingAttr> dims = mappings[0].getDimMappings();
    for (sdy::DimMappingAttr dim :
         dims.drop_front(std::min<size_t>(spatialRank, dims.size())))
      for (int64_t axis : dim.getFactorIndices())
        signature.axes[axis] = AxisSignature::parallel();
  }
  ArrayRef<sdy::TensorMappingAttr> inputs = roles.getMappings(false);
  if (inputs.size() > 1)
    for (sdy::DimMappingAttr dim : inputs[1].getDimMappings())
      for (int64_t axis : dim.getFactorIndices())
        signature.axes[axis] = AxisSignature::local();
  return signature;
}

// The batch dimensions after the data's and output's spatial ones are peeled.
PeeledBatch stencilPeelBatch(OperatorAxesAttr roles, DictionaryAttr params) {
  int64_t spatialRank = getSpatialRank(roles);
  return peelTrailingBatch(roles, params,
                           {spatialRank, spatialRank, spatialRank});
}

LogicalResult stencilVerify(const GrammarVerifyInput &input) {
  OperatorAxesAttr roles = input.roles;
  if (roles.getMappings(false).size() != 2 ||
      roles.getMappings(true).size() != 1)
    return input.emitError()
           << "a stencil has two inputs, its data and its kernel, and one "
              "output";
  Type element = input.outputElementTypes.front();
  if (llvm::any_of(input.inputElementTypes,
                   [&](Type type) { return type != element; }))
    return input.emitError()
           << "a stencil's data, kernel and output have one element type";
  if (!isStencilElementType(element))
    return input.emitError() << "a stencil's elements are integers, floats or "
                                "complex floats, found "
                             << element;
  if (roles.getMappings(false)[0] != roles.getMappings(true)[0])
    return input.emitError()
           << "a stencil's data and output have the same axes in the same "
              "dimensions";
  for (StringRef name : {kRadius, kSteps}) {
    auto value =
        input.params ? input.params.getAs<IntegerAttr>(name) : IntegerAttr();
    if (!value || value.getInt() < 1)
      return input.emitError()
             << "a stencil's `" << name << "` is an integer of at least 1";
  }
  if (input.params.size() != 2)
    return input.emitError()
           << "a stencil's parameters are `radius` and `steps` only";
  // The halo of all the steps together spans 2 * radius * steps + 1 elements
  // along each held dimension.
  int64_t radius = getIntParam(input.params, kRadius);
  int64_t steps = getIntParam(input.params, kSteps);
  int64_t reach, window;
  if (llvm::MulOverflow(radius, steps, reach) ||
      llvm::MulOverflow(reach, int64_t(2), window) ||
      llvm::AddOverflow(window, int64_t(1), window))
    return input.emitError() << "a stencil's window of all its steps, 2 * "
                                "radius * steps + 1, overflows int64";

  ArrayRef<sdy::DimMappingAttr> dataDims =
      roles.getMappings(false)[0].getDimMappings();
  ArrayRef<sdy::DimMappingAttr> kernelDims =
      roles.getMappings(false)[1].getDimMappings();
  if (kernelDims.empty())
    return input.emitError() << "a stencil's kernel has at least one dimension";
  if (kernelDims.size() > dataDims.size())
    return input.emitError()
           << "a stencil's data has a spatial dimension per kernel dimension, "
              "so at least "
           << kernelDims.size() << " dimensions, found " << dataDims.size();
  for (int64_t dimension = 0, count = kernelDims.size(); dimension < count;
       ++dimension)
    if (roles.getDimExtent(false, 1, dimension) != 2 * radius + 1)
      return input.emitError()
             << "a stencil's kernel has extent 2 * radius + 1 = "
             << 2 * radius + 1 << " in every dimension, found "
             << roles.getDimExtent(false, 1, dimension) << " in dimension "
             << dimension;
  if (llvm::any_of(kernelDims, [&](sdy::DimMappingAttr kernelDim) {
        return llvm::any_of(kernelDim.getFactorIndices(), [&](int64_t axis) {
          return llvm::any_of(dataDims, [&](sdy::DimMappingAttr dataDim) {
            return llvm::is_contained(dataDim.getFactorIndices(), axis);
          });
        });
      }))
    return input.emitError()
           << "a stencil's kernel has axes of its own, which neither its data "
              "nor its output has";
  return success();
}

// The data's tile is laid out as the output's, the kernel is whole on every
// device, and each held dimension's run holds a halo of all the steps, so
// that a block's neighbour has the elements it needs.
bool stencilAdmits(Operation *op, const TermAssignment &assignment) {
  if (!sameTensorAssignment(assignment.inputs[0], assignment.outputs[0]))
    return false;
  if (llvm::any_of(assignment.inputs[1].layout,
                   [](std::optional<DigitPlace> place) { return place; }))
    return false;
  DictionaryAttr params = getRolesAndParams(op).params;
  int64_t halo = getIntParam(params, kRadius) * getIntParam(params, kSteps);
  return llvm::all_of(getBlockedDimensions(assignment.inputs[0],
                                           assignment.inputs[1].dims.size()),
                      [&](const BlockedDimension &dimension) {
                        return !dimension.held || dimension.runLength >= halo;
                      });
}

// The base case of a stencil on one device. The data tile is moved to the
// blocked form (BlockedTile) [batch, blocks_0, ..., blocks_d-1, run_0, ...,
// run_d-1], its spatial dimensions the own ones. Batch rides along with the
// blocks: its mesh digits take no part in the halo exchange, and the
// convolutions see batch and blocks as one batch dimension.
//
// 1. Halos, one held dimension after another. Each local block takes its left
//    halo from the last h = r s elements along the dimension (a slab) of the
//    block before it and its right halo from the first slab of the block
//    after it, zeros past the tensor's ends, and its run grows by 2 h. A
//    later dimension's slabs include the earlier dimensions' halos, which
//    fills the corners. The slabs move by shifts over the mesh digits holding
//    the dimension, with a zero boundary (BlockedTile::neighbourStrips): one
//    each way when its held digits number consecutive blocks, and one each
//    way per run of held digits when local digits sit between them.
// 2. The steps: s convolutions over [batch x local blocks, runs..., 1], each
//    padded by r with zeros along the dimensions no mesh digit holds and
//    unpadded along held ones, whose halos they consume r per side. Between
//    steps, the elements of a held dimension's halo that lie past the tensor's
//    ends are set back to zero, which keeps the boundary zero for the next
//    step.
// 3. The tile moves back from the blocked form.
class StencilLowering {
public:
  StencilLowering(LoweringContext &context, Operation *op,
                  const TermAssignment &assignment)
      : context(context), builder(context.builder), loc(context.loc), op(op),
        assignment(assignment), tensor(assignment.inputs[0]),
        rank(assignment.inputs[1].dims.size()),
        blockedTile(context, assignment, tensor, rank),
        batchAxes(blockedTile.getBatchAxes()),
        dimensions(blockedTile.getDimensions()) {
    DictionaryAttr params = getRolesAndParams(op).params;
    radius = getIntParam(params, kRadius);
    steps = getIntParam(params, kSteps);
    halo = radius * steps;
  }

  Value lower(Value data, Value kernel) {
    LocalTile tile(context, blockedTile.toBlocked(data));

    for (int64_t dimension = 0; dimension < rank; ++dimension)
      if (dimensions[dimension].held)
        tile.set(addHalos(tile.get(), dimension));

    // [batch x local blocks, runs..., 1], the convolutions' layout.
    SmallVector<int64_t> blockedShape(tile.getShape());
    SmallVector<int64_t> convolutionShape{blockedTile.getLocalBatch() *
                                          blockedTile.getLocalBlockCount()};
    llvm::append_range(convolutionShape,
                       ArrayRef(blockedShape).drop_front(batchAxes + rank));
    convolutionShape.push_back(1);
    tile.reshape(convolutionShape);
    Value filter = buildFilter(kernel);
    bool hasHeldDimension =
        llvm::any_of(dimensions, [](const BlockedDimension &dimension) {
          return dimension.held;
        });
    // Built once and read by every step's zeroing.
    SmallVector<EndBlocks> ends(rank);
    if (hasHeldDimension && steps > 1)
      for (int64_t dimension = 0; dimension < rank; ++dimension)
        if (dimensions[dimension].held)
          ends[dimension] = buildEndBlocks(dimension);
    for (int64_t step = 1; step <= steps; ++step) {
      tile.set(buildStep(tile.get(), filter));
      if (step < steps && hasHeldDimension)
        tile.set(zeroPastEnds(tile.get(), halo - step * radius, ends));
    }

    return blockedTile.fromBlocked(tile.get());
  }

private:
  LoweringContext &context;
  OpBuilder &builder;
  Location loc;
  Operation *op;
  const TermAssignment &assignment;
  const TensorAssignment &tensor;
  // The number of spatial dimensions.
  int64_t rank;
  BlockedTile blockedTile;
  // The number of batch axes leading the blocked form: 1 when the stencil has
  // batch dimensions, else 0.
  int64_t batchAxes;
  ArrayRef<BlockedDimension> dimensions;
  int64_t radius, steps, halo;

  // `value` (in blocked form) with the halos of held `dimension` concatenated
  // on both sides of its run (see the class comment).
  Value addHalos(Value value, int64_t dimension) {
    auto [left, right] =
        blockedTile.neighbourStrips(value, dimension, halo, Boundary::Zero);
    return builder.create<stablehlo::ConcatenateOp>(
        loc, ValueRange{left, value, right}, blockedTile.getRunAxis(dimension));
  }

  // The kernel as a convolution's [2r + 1, ..., 1, 1] filter.
  Value buildFilter(Value kernel) {
    const TensorAssignment &kernelTensor = assignment.inputs[1];
    SmallVector<DigitPlace> localDigits = getLocalDigits(kernelTensor);
    SmallVector<int64_t> permutation;
    for (auto [dimension, extents] : llvm::enumerate(kernelTensor.dims))
      for (int64_t digit = 0, count = extents.size(); digit < count; ++digit)
        permutation.push_back(
            llvm::find(localDigits,
                       DigitPlace{static_cast<int64_t>(dimension), digit}) -
            localDigits.begin());
    SmallVector<int64_t> filterShape(rank, 2 * radius + 1);
    filterShape.append({1, 1});
    LocalTile filter(context, kernel);
    filter.reshape(getLocalDigitShape(kernelTensor));
    filter.transpose(permutation);
    filter.reshape(filterShape);
    return filter.get();
  }

  // One step on [batch x local blocks, runs..., 1].
  Value buildStep(Value value, Value filter) {
    auto type = cast<RankedTensorType>(value.getType());
    SmallVector<int64_t> spatialDimensions, kernelSpatial, padding;
    SmallVector<int64_t> resultShape(type.getShape());
    for (auto [index, dimension] : llvm::enumerate(dimensions)) {
      spatialDimensions.push_back(index + 1);
      kernelSpatial.push_back(index);
      int64_t pad = dimension.held ? 0 : radius;
      padding.append({pad, pad});
      if (dimension.held)
        resultShape[index + 1] -= 2 * radius;
    }
    auto dimensionNumbers = stablehlo::ConvDimensionNumbersAttr::get(
        builder.getContext(), /*inputBatchDimension=*/0,
        /*inputFeatureDimension=*/rank + 1, spatialDimensions,
        /*kernelInputFeatureDimension=*/rank,
        /*kernelOutputFeatureDimension=*/rank + 1, kernelSpatial,
        /*outputBatchDimension=*/0, /*outputFeatureDimension=*/rank + 1,
        spatialDimensions);
    auto paddingAttr = DenseIntElementsAttr::get(
        RankedTensorType::get({rank, 2}, builder.getI64Type()), padding);
    return builder.create<stablehlo::ConvolutionOp>(
        loc, type.clone(resultShape), value, filter,
        /*window_strides=*/nullptr, paddingAttr, /*lhs_dilation=*/nullptr,
        /*rhs_dilation=*/nullptr, /*window_reversal=*/nullptr, dimensionNumbers,
        builder.getI64IntegerAttr(1), builder.getI64IntegerAttr(1),
        /*precision_config=*/nullptr);
  }

  // Per held dimension, whether this device holds its first block and
  // whether it holds its last, as i1 scalars.
  struct EndBlocks {
    Value holdsFirst, holdsLast;
  };

  // The end-block predicates of held `dimension`. The first block has every
  // block digit at 0 and the last every block digit at its last value, so
  // they can only be local block 0 and the last local block.
  EndBlocks buildEndBlocks(int64_t dimension) {
    const BlockedDimension &blocked = dimensions[dimension];
    Value numbers = blockedTile.getBlockNumbers(dimension);
    auto scalarType = RankedTensorType::get({}, builder.getI64Type());
    auto numberOf = [&](int64_t localBlock) -> Value {
      Value slice = buildUnitSlice(builder, loc, numbers, 0, localBlock);
      return builder.create<stablehlo::ReshapeOp>(loc, scalarType, slice);
    };
    auto isBlock = [&](Value number, int64_t block) -> Value {
      Value expected = buildSplat(builder, loc, scalarType, block);
      return builder.create<stablehlo::CompareOp>(
          loc, number, expected, stablehlo::ComparisonDirection::EQ);
    };
    Value firstNumber = numberOf(0);
    Value holdsFirst = isBlock(firstNumber, 0);
    Value lastNumber = blocked.localBlocks == 1
                           ? firstNumber
                           : numberOf(blocked.localBlocks - 1);
    Value holdsLast = isBlock(lastNumber, blocked.blocks - 1);
    return {holdsFirst, holdsLast};
  }

  // `value` [batch x local blocks, runs..., 1], whose held runs still carry
  // `left` halo elements per side, with the elements past the tensor's ends
  // zeroed. Only the outer `left` elements of the first and the last block of
  // a held dimension can lie past its ends: a run is at least as long as the
  // halo (stencilAdmits). So per held dimension only those two strips are
  // zeroed (zeroStrip), each on the devices holding its end block (`ends`, per
  // dimension). A strip spans every element along the other axes, which covers
  // the corners past two dimensions' ends.
  Value zeroPastEnds(Value value, int64_t left, ArrayRef<EndBlocks> ends) {
    auto type = cast<RankedTensorType>(value.getType());
    SmallVector<int64_t> blocked;
    if (batchAxes)
      blocked.push_back(blockedTile.getLocalBatch());
    for (const BlockedDimension &dimension : dimensions)
      blocked.push_back(dimension.localBlocks);
    llvm::append_range(blocked, type.getShape().drop_front().drop_back());
    LocalTile tile(context, value);
    tile.reshape(blocked);
    for (auto [index, dimension] : llvm::enumerate(dimensions)) {
      if (!dimension.held)
        continue;
      int64_t blockAxis = batchAxes + index;
      int64_t runAxis = batchAxes + rank + index;
      int64_t length = blocked[runAxis];
      assert(ends[index].holdsFirst && ends[index].holdsLast &&
             "end-block predicates are built for every held dimension");
      tile.set(zeroStrip(tile.get(), blockAxis, 0, runAxis, 0, left,
                         ends[index].holdsFirst));
      tile.set(zeroStrip(tile.get(), blockAxis, dimension.localBlocks - 1,
                         runAxis, length - left, left, ends[index].holdsLast));
    }
    tile.reshape(type.getShape());
    return tile.get();
  }

  // `tile` with the strip of local block `block` along `blockAxis` and
  // [start, start + width) along `runAxis`, whole along every other axis, set
  // to zero where `predicate` holds. The strip is sliced, selected against
  // zeros and written back by a dynamic_update_slice, which updates the tile
  // in place.
  Value zeroStrip(Value tile, int64_t blockAxis, int64_t block, int64_t runAxis,
                  int64_t start, int64_t width, Value predicate) {
    auto type = cast<RankedTensorType>(tile.getType());
    int64_t tileRank = type.getRank();
    SmallVector<int64_t> starts(tileRank, 0), limits(type.getShape());
    starts[blockAxis] = block;
    limits[blockAxis] = block + 1;
    starts[runAxis] = start;
    limits[runAxis] = start + width;
    Value strip = builder.create<stablehlo::SliceOp>(
        loc, tile, builder.getDenseI64ArrayAttr(starts),
        builder.getDenseI64ArrayAttr(limits),
        builder.getDenseI64ArrayAttr(SmallVector<int64_t>(tileRank, 1)));
    Value zeros =
        buildSplat(builder, loc, cast<RankedTensorType>(strip.getType()), 0);
    Value zeroed =
        builder.create<stablehlo::SelectOp>(loc, predicate, zeros, strip);
    auto indexType = RankedTensorType::get({}, builder.getI64Type());
    SmallVector<Value> indices;
    for (int64_t index : starts)
      indices.push_back(buildSplat(builder, loc, indexType, index));
    return builder.create<stablehlo::DynamicUpdateSliceOp>(loc, tile, zeroed,
                                                           indices);
  }
};

FailureOr<SmallVector<Value>> stencilLower(LoweringContext &context,
                                           Operation *op,
                                           const TermAssignment &assignment,
                                           ValueRange localInputs) {
  return SmallVector<Value>{StencilLowering(context, op, assignment)
                                .lower(localInputs[0], localInputs[1])};
}

// `tblock`: a stencil of S steps as S / s stencils of s steps each, all with
// the term's kernel; the choice is s, a proper divisor of S, largest first.
SmallVector<Attribute> tblockSplits(GrammarTermOp term) {
  int64_t steps = getIntParam(term.getParams().value_or(nullptr), kSteps);
  SmallVector<Attribute> choices;
  for (int64_t block = steps - 1; block >= 1; --block)
    if (steps % block == 0)
      choices.push_back(
          IntegerAttr::get(IntegerType::get(term.getContext(), 64), block));
  return choices;
}

// A tblock choice's decimation level: the block of s steps is a cut of the
// step count in log scale, at s's digit count (cutLevel). The finest and
// coarsest blocks, one step and the step count's largest proper divisors, are
// level 0, so every key keeps a choice at every stride.
unsigned tblockLevel(GrammarTermOp term, Attribute choice) {
  int64_t steps = getIntParam(term.getParams().value_or(nullptr), kSteps);
  unsigned digits = countPrimeDigits(cast<IntegerAttr>(choice).getInt());
  if (digits == 0 || digits + 1 == countPrimeDigits(steps))
    return 0;
  return cutLevel(digits);
}

SmallVector<DerivationTensor>
applyTblock(DerivationBuilder &builder, GrammarTermOp term, Attribute choice) {
  DictionaryAttr params = term.getParams().value_or(nullptr);
  int64_t block = cast<IntegerAttr>(choice).getInt();
  int64_t steps = getIntParam(params, kSteps);
  OperatorAxesAttr roles = term.getRoles();
  SmallVector<SmallVector<Value>> axisFactors = term.getOperatorAxisFactors();
  Type elementType = term.getTensor(/*isOutput=*/true, 0)
                         .getTensor()
                         .getType()
                         .getElementType();
  DictionaryAttr blockParams =
      getStencilParams(term.getContext(), getIntParam(params, kRadius), block);
  // Each position's dimensions as operator axes, one per dimension.
  auto axesOf = [&](int64_t position) {
    SmallVector<OperatorAxis> axes;
    for (sdy::DimMappingAttr dim :
         roles.getMappings(false)[position].getDimMappings()) {
      SmallVector<AxisFactor> factors;
      for (int64_t axis : dim.getFactorIndices())
        for (Value factor : axisFactors[axis])
          factors.push_back(cast<AxisFactor>(factor));
      axes.push_back(builder.product(factors));
    }
    return axes;
  };
  SmallVector<OperatorAxis> dataAxes = axesOf(0);
  SmallVector<OperatorAxis> kernelAxes = axesOf(1);
  Value kernel = term.getInputs()[1];
  DerivationTensor tensor = cast<DerivationTensor>(term.getInputs()[0]);
  for (int64_t index = 0; index < steps / block; ++index)
    tensor = buildTermOfAxes(builder, "stencil", ValueRange{tensor, kernel},
                             {dataAxes, kernelAxes}, dataAxes, blockParams,
                             elementType);
  return {tensor};
}

// The blocks are one stencil of `block` steps repeated, so they share one
// derivation and one layout.
SmallVector<SmallVector<unsigned>> tblockTies(GrammarTermOp term,
                                              Attribute choice) {
  int64_t steps = getIntParam(term.getParams().value_or(nullptr), kSteps);
  int64_t block = cast<IntegerAttr>(choice).getInt();
  return {llvm::to_vector(llvm::seq<unsigned>(0, steps / block))};
}

//===----------------------------------------------------------------------===//
// Import: the stencil tag
//===----------------------------------------------------------------------===//

Reading readStencilTag(stablehlo::CompositeOp op) {
  if (std::optional<std::string> problem = checkTensors(op, 2))
    return decline(*problem);
  TagAttributes attributes{op.getCompositeAttributes()};
  attributes.rejectOthers("stencil", {"dimensions", "steps"});
  std::optional<SmallVector<int64_t>> dimensions =
      attributes.readIntegers("dimensions");
  std::optional<int64_t> steps =
      attributes.readInteger("steps", /*required=*/true);
  if (attributes.problem)
    return decline(*attributes.problem);

  Value data = op.getOperand(0);
  Value kernel = op.getOperand(1);
  auto dataType = cast<RankedTensorType>(data.getType());
  auto kernelType = cast<RankedTensorType>(kernel.getType());
  if (dimensions->empty())
    return decline("`dimensions` names at least one dimension");
  if (std::optional<std::string> problem =
          checkDimensions(*dimensions, dataType.getRank(), "dimensions"))
    return decline(*problem);
  if (kernelType.getRank() != static_cast<int64_t>(dimensions->size()))
    return decline(Twine("the kernel has rank ") + Twine(kernelType.getRank()) +
                   ", expected one dimension per spatial dimension, " +
                   Twine(dimensions->size()));
  int64_t extent = kernelType.getDimSize(0);
  if (extent < 3 || extent % 2 == 0 ||
      llvm::any_of(kernelType.getShape(),
                   [&](int64_t size) { return size != extent; })) {
    std::string shape;
    llvm::raw_string_ostream os(shape);
    llvm::interleave(kernelType.getShape(), os, "x");
    return decline(Twine("the kernel has extent 2 r + 1, for a radius r of at "
                         "least 1, in every dimension, found ") +
                   shape);
  }
  if (!isStencilElementType(dataType.getElementType()))
    return decline(Twine("its elements are integers, floats or complex "
                         "floats, found ") +
                   printType(dataType.getElementType()));
  int64_t radius = (extent - 1) / 2;
  if (*steps < 1)
    return decline(Twine("`steps` is ") + Twine(*steps) +
                   ", expected at least 1");
  // The halo of all the steps, 2 * radius * steps + 1 elements, must fit in
  // an int64.
  int64_t reach;
  if (llvm::MulOverflow(radius, *steps, reach) || reach > INT64_MAX / 2)
    return decline("the halo of all the steps, 2 * radius * steps + 1 "
                   "elements, overflows int64");
  if (std::optional<std::string> problem = checkSameShape(
          dataType, cast<RankedTensorType>(op.getResult(0).getType()),
          *dimensions))
    return decline(*problem);
  return take({"stencil", data, kernel, *dimensions,
               getStencilParams(op.getContext(), radius, *steps)});
}

} // namespace

// The element types a convolution takes: integers, floats and complex
// floats.
bool isStencilElementType(Type element) {
  if (auto complex = dyn_cast<ComplexType>(element))
    return isa<FloatType>(complex.getElementType());
  return isa<IntegerType, FloatType>(element);
}

DictionaryAttr getStencilParams(MLIRContext *context, int64_t radius,
                                int64_t steps) {
  Builder builder(context);
  return builder.getDictionaryAttr(
      {builder.getNamedAttr(kRadius, builder.getI64IntegerAttr(radius)),
       builder.getNamedAttr(kSteps, builder.getI64IntegerAttr(steps))});
}

void registerStencilKind(GrammarRegistry &registry) {
  GrammarKindEntry entry{stencilSignature, stencilPeelBatch, stencilVerify};
  entry.admits = stencilAdmits;
  entry.lower = stencilLower;
  entry.readTag = readStencilTag;
  registry.registerEntry("stencil", std::move(entry));
  registry.registerRule("stencil", {"tblock", tblockSplits, applyTblock,
                                    tblockTies, tblockLevel});
}

} // namespace mlir::enzyme::distributed
