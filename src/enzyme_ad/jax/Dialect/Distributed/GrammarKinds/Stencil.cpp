#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/LocalTile.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/RuleBuilding.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweredCommunication.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OperatorImport.h"

#include "mlir/Dialect/Utils/IndexingUtils.h"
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
// digits, the base case exchanges halos itself, by neighbour shifts over the
// digits holding the dimension, or by gathering every block's halo where a
// local digit sits between two held ones. The batch axes are parallel.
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

// One spatial dimension of a stencil's local data tile, cut where its least
// significant held digit is (if any):
// - its run, the local digits below that digit, contiguous elements of length
//   `runLength` (the whole local dimension when none is held);
// - its blocks, numbered by the digits from that digit up, held or local, in
//   digit order. A device holds `localBlocks` of them, which its local digits
//   above the cut tell apart.
struct StencilDimension {
  bool held = false;
  // The digits from the least significant held one up.
  int64_t blockDigits = 0;
  int64_t runLength = 1;
  int64_t localBlocks = 1;
  int64_t blocks = 1;
};

// The first `spatialRank` dimensions of `tensor`, the spatial ones.
SmallVector<StencilDimension>
getStencilDimensions(const TensorAssignment &tensor, int64_t spatialRank) {
  SmallVector<StencilDimension> dimensions;
  for (auto [dimension, extents] :
       llvm::enumerate(ArrayRef(tensor.dims).take_front(spatialRank))) {
    StencilDimension &result = dimensions.emplace_back();
    for (int64_t digit = 0, count = extents.size(); digit < count; ++digit)
      if (getHoldingMeshDigit(tensor, {static_cast<int64_t>(dimension), digit}))
        result.blockDigits = digit + 1;
    result.held = result.blockDigits > 0;
    for (auto [digit, extent] : llvm::enumerate(extents)) {
      bool local =
          !getHoldingMeshDigit(tensor, {static_cast<int64_t>(dimension),
                                        static_cast<int64_t>(digit)});
      if (static_cast<int64_t>(digit) >= result.blockDigits)
        result.runLength *= extent;
      else if (local)
        result.localBlocks *= extent;
      if (static_cast<int64_t>(digit) < result.blockDigits)
        result.blocks *= extent;
    }
  }
  return dimensions;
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
  return llvm::all_of(getStencilDimensions(assignment.inputs[0],
                                           assignment.inputs[1].dims.size()),
                      [&](const StencilDimension &dimension) {
                        return !dimension.held || dimension.runLength >= halo;
                      });
}

// The base case of a stencil on one device. The data tile is moved to the
// blocked form [batch, blocks_0, ..., blocks_d-1, run_0, ..., run_d-1]: the
// local batch digits (a leading axis only when the stencil has batch
// dimensions), then each spatial dimension's local block digits, then each
// spatial dimension's run digits. Batch rides along with the blocks: its mesh
// digits take no part in the halo exchange, and the convolutions see batch
// and blocks as one batch dimension.
//
// 1. Halos, one held dimension after another. Each local block takes its left
//    halo from the last h = r s elements along the dimension (a slab) of the
//    block before it and its right halo from the first slab of the block
//    after it, zeros past the tensor's ends, and its run grows by 2 h. A
//    later dimension's slabs include the earlier dimensions' halos, which
//    fills the corners. The slabs move one of two ways (addHalos):
//    - when the dimension's local block digits all sit above its held ones,
//      the held digits number consecutive blocks, so the neighbours of a
//      device's blocks are on the devices next to it in the group of digits
//      holding the dimension: each side's slabs are shifted by one over that
//      group (buildShiftPermute). At the group's two ends the neighbour is a
//      local block further, so the device at either end moves what it
//      received one local block along, a zero slab entering at the tensor's
//      ends. With a single local block, an end device's halo is a zero
//      slab and nothing else;
//    - otherwise every block's slabs are all-gathered over the mesh digits
//      holding the dimension, into an array of every block's slabs in block
//      order (a relayout collective), from which each block picks its
//      neighbours'.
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
        batchAxes(static_cast<int64_t>(tensor.dims.size()) > rank ? 1 : 0),
        dimensions(getStencilDimensions(tensor, rank)) {
    DictionaryAttr params = getRolesAndParams(op).params;
    radius = getIntParam(params, kRadius);
    steps = getIntParam(params, kSteps);
    halo = radius * steps;
  }

  FailureOr<Value> lower(Value data, Value kernel) {
    auto localType = cast<RankedTensorType>(data.getType());
    SmallVector<int64_t> permutation = getBlockedPermutation();
    LocalTile tile(context, data);
    tile.reshape(getLocalDigitShape(tensor));
    tile.transpose(permutation);
    SmallVector<int64_t> permutedShape(tile.getShape());
    tile.reshape(getBlockedShape());

    for (int64_t dimension = 0; dimension < rank; ++dimension) {
      if (!dimensions[dimension].held)
        continue;
      FailureOr<Value> extended = addHalos(tile.get(), dimension);
      if (failed(extended))
        return failure();
      tile.set(*extended);
    }

    // [batch x local blocks, runs..., 1], the convolutions' layout.
    SmallVector<int64_t> blockedShape(tile.getShape());
    SmallVector<int64_t> convolutionShape{getLocalBatch() *
                                          getLocalBlockCount()};
    llvm::append_range(convolutionShape,
                       ArrayRef(blockedShape).drop_front(batchAxes + rank));
    convolutionShape.push_back(1);
    tile.reshape(convolutionShape);
    Value filter = buildFilter(kernel);
    bool hasHeldDimension =
        llvm::any_of(dimensions, [](const StencilDimension &dimension) {
          return dimension.held;
        });
    for (int64_t step = 1; step <= steps; ++step) {
      tile.set(buildStep(tile.get(), filter));
      if (step < steps && hasHeldDimension)
        tile.set(zeroPastEnds(tile.get(), halo - step * radius));
    }

    tile.reshape(permutedShape);
    tile.transpose(invertPermutationVector(permutation));
    tile.reshape(localType.getShape());
    return tile.get();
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
  // The number of batch axes leading the blocked form: 1 when the stencil has
  // batch dimensions, else 0.
  int64_t batchAxes;
  SmallVector<StencilDimension> dimensions;
  int64_t radius, steps, halo;
  llvm::DenseMap<int64_t, Value> blockNumbers;

  bool isBlockDigit(DigitPlace place) const {
    return place.digit < dimensions[place.dimension].blockDigits;
  }

  bool isBatchDimension(int64_t dimension) const { return dimension >= rank; }

  // The local digits in blocked order: the batch digits, then every spatial
  // dimension's block digits, then every spatial dimension's run digits, each
  // in dimension and digit order.
  SmallVector<int64_t> getBlockedPermutation() const {
    SmallVector<DigitPlace> localDigits = getLocalDigits(tensor);
    SmallVector<int64_t> permutation;
    for (int64_t dimension = rank, count = tensor.dims.size();
         dimension < count; ++dimension)
      for (int64_t digit = 0, digits = tensor.dims[dimension].size();
           digit < digits; ++digit) {
        auto found = llvm::find(localDigits, DigitPlace{dimension, digit});
        if (found != localDigits.end())
          permutation.push_back(found - localDigits.begin());
      }
    for (bool blocks : {true, false})
      for (int64_t dimension = 0; dimension < rank; ++dimension)
        for (int64_t digit = 0, count = tensor.dims[dimension].size();
             digit < count; ++digit) {
          DigitPlace place{dimension, digit};
          auto found = llvm::find(localDigits, place);
          if (found != localDigits.end() && isBlockDigit(place) == blocks)
            permutation.push_back(found - localDigits.begin());
        }
    return permutation;
  }

  SmallVector<int64_t> getBlockedShape() const {
    SmallVector<int64_t> shape;
    if (batchAxes)
      shape.push_back(getLocalBatch());
    for (const StencilDimension &dimension : dimensions)
      shape.push_back(dimension.localBlocks);
    for (const StencilDimension &dimension : dimensions)
      shape.push_back(dimension.runLength);
    return shape;
  }

  // The number of batch elements a device holds: the product of its local
  // batch digits.
  int64_t getLocalBatch() const {
    int64_t count = 1;
    for (DigitPlace place : getLocalDigits(tensor))
      if (isBatchDimension(place.dimension))
        count *= getDigitExtent(tensor, place);
    return count;
  }

  int64_t getLocalBlockCount() const {
    int64_t count = 1;
    for (const StencilDimension &dimension : dimensions)
      count *= dimension.localBlocks;
    return count;
  }

  // The number of each of `dimension`'s local blocks, as an i64 tensor of
  // shape [local blocks]: its block digits at their strides among them, held
  // ones read off the device coordinates. Built once per dimension.
  Value getBlockNumbers(int64_t dimension) {
    Value &numbers = blockNumbers[dimension];
    if (!numbers)
      numbers = buildBlockNumbers(dimension);
    return numbers;
  }

  Value buildBlockNumbers(int64_t dimension) {
    const StencilDimension &stencilDimension = dimensions[dimension];
    TensorAssignment blocks{tensor.dims, tensor.layout, {{}}};
    for (int64_t digit = 0; digit < stencilDimension.blockDigits; ++digit) {
      DigitPlace place{dimension, digit};
      if (!getHoldingMeshDigit(tensor, place))
        blocks.localOrder.front().push_back(place);
    }
    auto indexType = RankedTensorType::get({stencilDimension.localBlocks},
                                           builder.getI64Type());
    return buildIndexFromDigits(
        context, blocks, indexType, [&](DigitPlace place) -> int64_t {
          if (place.dimension != dimension || !isBlockDigit(place))
            return 0;
          return getDigitWeight(tensor, place) / stencilDimension.runLength;
        });
  }

  // `value` (in blocked form) with the halos of held `dimension` concatenated
  // on both sides of its run (see the class comment).
  FailureOr<Value> addHalos(Value value, int64_t dimension) {
    if (holdsConsecutiveBlocks(dimension))
      return addHalosByShifts(value, dimension);
    return addHalosByGather(value, dimension);
  }

  // Whether `dimension`'s local block digits all sit above its held ones, so
  // that its held digits number consecutive blocks.
  bool holdsConsecutiveBlocks(int64_t dimension) const {
    bool held = false;
    for (int64_t digit = 0; digit < dimensions[dimension].blockDigits;
         ++digit) {
      bool isHeld = getHoldingMeshDigit(tensor, {dimension, digit}).has_value();
      if (held && !isHeld)
        return false;
      held |= isHeld;
    }
    return true;
  }

  // The slab of `value`'s run along `dimension` from `start`, h long, as
  // [local blocks, h, rest]; `rest` holds the batch and the other spatial
  // dimensions. `slabShape` receives the slab's shape before that reshape,
  // for fromSlabArray.
  Value toSlabArray(Value value, int64_t dimension, int64_t start,
                    SmallVector<int64_t> &slabShape) {
    auto type = cast<RankedTensorType>(value.getType());
    int64_t blockedRank = type.getRank();
    int64_t runAxis = batchAxes + rank + dimension;
    SmallVector<int64_t> starts(blockedRank, 0), limits(type.getShape());
    starts[runAxis] = start;
    limits[runAxis] = start + halo;
    Value slab = builder.create<stablehlo::SliceOp>(
        loc, value, builder.getDenseI64ArrayAttr(starts),
        builder.getDenseI64ArrayAttr(limits),
        builder.getDenseI64ArrayAttr(SmallVector<int64_t>(blockedRank, 1)));
    LocalTile tile(context, slab);
    tile.transpose(getSlabPermutation(dimension, blockedRank));
    slabShape.assign(tile.getShape().begin(), tile.getShape().end());
    int64_t rest = 1;
    for (int64_t extent : ArrayRef(slabShape).drop_front(2))
      rest *= extent;
    tile.reshape({dimensions[dimension].localBlocks, halo, rest});
    return tile.get();
  }

  // The inverse of toSlabArray: `array` [local blocks, h, rest] back in
  // blocked form, h along the run.
  Value fromSlabArray(Value array, int64_t dimension,
                      ArrayRef<int64_t> slabShape) {
    LocalTile tile(context, array);
    tile.reshape(slabShape);
    tile.transpose(invertPermutationVector(
        getSlabPermutation(dimension, slabShape.size())));
    return tile.get();
  }

  // The blocked form's axes with `dimension`'s block and run axes first.
  SmallVector<int64_t> getSlabPermutation(int64_t dimension,
                                          int64_t blockedRank) const {
    int64_t blockAxis = batchAxes + dimension;
    int64_t runAxis = batchAxes + rank + dimension;
    SmallVector<int64_t> permutation{blockAxis, runAxis};
    for (int64_t axis = 0; axis < blockedRank; ++axis)
      if (axis != blockAxis && axis != runAxis)
        permutation.push_back(axis);
    return permutation;
  }

  // `array` [local blocks, h, rest] with its local blocks moved one along,
  // later (`offset` 1) or earlier (-1), a zero slab entering.
  Value moveLocalBlocks(Value array, int64_t offset) {
    auto type = cast<RankedTensorType>(array.getType());
    Value zero = buildSplat(
        builder, loc, RankedTensorType::get({}, type.getElementType()), 0);
    int64_t blocks = type.getDimSize(0);
    Value padded = builder.create<stablehlo::PadOp>(
        loc, array, zero,
        builder.getDenseI64ArrayAttr({offset > 0 ? 1 : 0, 0, 0}),
        builder.getDenseI64ArrayAttr({offset > 0 ? 0 : 1, 0, 0}),
        builder.getDenseI64ArrayAttr({0, 0, 0}));
    int64_t start = offset > 0 ? 0 : 1;
    return builder.create<stablehlo::SliceOp>(
        loc, padded, builder.getDenseI64ArrayAttr({start, 0, 0}),
        builder.getDenseI64ArrayAttr(
            {start + blocks, type.getDimSize(1), type.getDimSize(2)}),
        builder.getDenseI64ArrayAttr({1, 1, 1}));
  }

  // On a group of two devices a shift by one either way is the same swap, so
  // the slab arrays `first` and `last` travel in one permute, stacked. Returns
  // the other device's last slabs and its first slabs.
  std::pair<Value, Value> shiftBothWaysOnPair(Value first, Value last,
                                              ArrayRef<MeshDigit> group) {
    auto type = cast<RankedTensorType>(first.getType());
    int64_t blocks = type.getDimSize(0);
    Value stacked = builder.create<stablehlo::ConcatenateOp>(
        loc, ValueRange{first, last}, 0);
    Value received = buildShiftPermute(context, stacked, group, 1);
    auto rows = [&](int64_t start) -> Value {
      return builder.create<stablehlo::SliceOp>(
          loc, received, builder.getDenseI64ArrayAttr({start, 0, 0}),
          builder.getDenseI64ArrayAttr(
              {start + blocks, type.getDimSize(1), type.getDimSize(2)}),
          builder.getDenseI64ArrayAttr({1, 1, 1}));
    };
    Value otherFirst = rows(0);
    Value otherLast = rows(blocks);
    return {otherLast, otherFirst};
  }

  // Halos by shifts over the mesh digits holding `dimension`'s block digits,
  // for a dimension whose held digits number consecutive blocks
  // (holdsConsecutiveBlocks).
  FailureOr<Value> addHalosByShifts(Value value, int64_t dimension) {
    auto type = cast<RankedTensorType>(value.getType());
    int64_t runAxis = batchAxes + rank + dimension;
    int64_t runLength = type.getDimSize(runAxis);

    // The group, major first, and this device's position in it.
    SmallVector<MeshDigit> group;
    Value position;
    auto scalarType = RankedTensorType::get({}, builder.getI64Type());
    for (int64_t digit = 0; digit < dimensions[dimension].blockDigits;
         ++digit) {
      std::optional<size_t> holder =
          getHoldingMeshDigit(tensor, {dimension, digit});
      if (!holder)
        continue;
      const MeshDigit &meshDigit = assignment.mesh.digits[*holder];
      group.push_back(meshDigit);
      Value coordinate = context.deviceCoordinates[*holder];
      position =
          position
              ? builder.create<stablehlo::AddOp>(
                    loc,
                    builder.create<stablehlo::MulOp>(
                        loc, position,
                        buildSplat(builder, loc, scalarType, meshDigit.extent)),
                    coordinate)
              : coordinate;
    }
    int64_t groupSize = 1;
    for (const MeshDigit &digit : group)
      groupSize *= digit.extent;
    auto atEnd = [&](int64_t end) -> Value {
      return builder.create<stablehlo::CompareOp>(
          loc, position, buildSplat(builder, loc, scalarType, end),
          stablehlo::ComparisonDirection::EQ);
    };

    SmallVector<int64_t> slabShape;
    Value first = toSlabArray(value, dimension, 0, slabShape);
    Value last = toSlabArray(value, dimension, runLength - halo, slabShape);
    // The left halos are the last slabs of the device before in the group,
    // the right ones the first slabs of the device after it. The first device
    // takes its blocks' left halos from the last device's previous local
    // blocks, and the last its right ones from the first's next.
    Value fromBefore, fromAfter;
    if (groupSize == 2) {
      std::tie(fromBefore, fromAfter) = shiftBothWaysOnPair(first, last, group);
    } else {
      fromBefore = buildShiftPermute(context, last, group, 1);
      fromAfter = buildShiftPermute(context, first, group, -1);
    }
    Value atStart = atEnd(0);
    Value movedBefore = moveLocalBlocks(fromBefore, 1);
    Value left = builder.create<stablehlo::SelectOp>(loc, atStart, movedBefore,
                                                     fromBefore);
    Value atLast = atEnd(groupSize - 1);
    Value movedAfter = moveLocalBlocks(fromAfter, -1);
    Value right =
        builder.create<stablehlo::SelectOp>(loc, atLast, movedAfter, fromAfter);
    return Value(builder.create<stablehlo::ConcatenateOp>(
        loc,
        ValueRange{fromSlabArray(left, dimension, slabShape), value,
                   fromSlabArray(right, dimension, slabShape)},
        runAxis));
  }

  // Halos by gathering every block's slabs over the mesh digits holding
  // `dimension`, for a dimension with a local block digit between two held
  // ones.
  FailureOr<Value> addHalosByGather(Value value, int64_t dimension) {
    const StencilDimension &stencilDimension = dimensions[dimension];
    auto type = cast<RankedTensorType>(value.getType());
    int64_t blockedRank = type.getRank();
    int64_t blockAxis = batchAxes + dimension;
    int64_t runAxis = batchAxes + rank + dimension;
    int64_t runLength = type.getDimSize(runAxis);

    // Each local block's two slabs, as [local blocks, 2 h, rest], where rest
    // holds the batch and the other spatial dimensions.
    auto sliceRun = [&](Value from, int64_t start, int64_t length) {
      SmallVector<int64_t> starts(blockedRank, 0), limits(type.getShape());
      starts[runAxis] = start;
      limits[runAxis] = start + length;
      return builder.create<stablehlo::SliceOp>(
          loc, from, builder.getDenseI64ArrayAttr(starts),
          builder.getDenseI64ArrayAttr(limits),
          builder.getDenseI64ArrayAttr(SmallVector<int64_t>(blockedRank, 1)));
    };
    Value first = sliceRun(value, 0, halo);
    Value last = sliceRun(value, runLength - halo, halo);
    Value slabs = builder.create<stablehlo::ConcatenateOp>(
        loc, ValueRange{first, last}, runAxis);
    SmallVector<int64_t> slabPermutation{blockAxis, runAxis};
    for (int64_t axis = 0; axis < blockedRank; ++axis)
      if (axis != blockAxis && axis != runAxis)
        slabPermutation.push_back(axis);
    LocalTile slabTile(context, slabs);
    slabTile.transpose(slabPermutation);
    SmallVector<int64_t> slabShape(slabTile.getShape());
    int64_t rest = 1;
    for (int64_t extent : ArrayRef(slabShape).drop_front(2))
      rest *= extent;
    slabTile.reshape({stencilDimension.localBlocks, 2 * halo, rest});

    // The slabs of every block, in block order: the block digits gathered.
    TensorAssignment held, gathered;
    held.dims = {
        SmallVector<int64_t>(ArrayRef(tensor.dims[dimension])
                                 .take_front(stencilDimension.blockDigits)),
        {2 * halo},
        {}};
    if (rest > 1)
      held.dims.back().push_back(rest);
    held.layout.assign(assignment.mesh.digits.size(), std::nullopt);
    held.localOrder.assign(3, {});
    for (int64_t digit = 0; digit < stencilDimension.blockDigits; ++digit) {
      DigitPlace place{dimension, digit};
      if (std::optional<size_t> holder = getHoldingMeshDigit(tensor, place))
        held.layout[*holder] = DigitPlace{0, digit};
      else
        held.localOrder[0].push_back({0, digit});
    }
    held.localOrder[1].push_back({1, 0});
    if (rest > 1)
      held.localOrder[2].push_back({2, 0});
    gathered = held;
    gathered.layout.assign(gathered.layout.size(), std::nullopt);
    gathered.localOrder = getNaturalLocalOrder(gathered.dims, gathered.layout);
    RankedTensorType gatheredType =
        getLocalType(gathered, type.getElementType());
    FailureOr<Value> everyBlock =
        buildRelayoutCollective(builder, loc, context.mesh, assignment.mesh,
                                held, gathered, slabTile.get(), gatheredType);
    if (failed(everyBlock))
      return failure();

    // A zero block on each side stands for the blocks past the tensor's ends,
    // so that block b's neighbours are rows b and b + 2.
    Value zero = buildSplat(
        builder, loc, RankedTensorType::get({}, type.getElementType()), 0);
    Value padded = builder.create<stablehlo::PadOp>(
        loc, *everyBlock, zero, builder.getDenseI64ArrayAttr({1, 0, 0}),
        builder.getDenseI64ArrayAttr({1, 0, 0}),
        builder.getDenseI64ArrayAttr({0, 0, 0}));
    Value numbers = getBlockNumbers(dimension);
    auto indexType = cast<RankedTensorType>(numbers.getType());
    Value two = buildSplat(builder, loc, indexType, 2);
    Value nextRows = builder.create<stablehlo::AddOp>(loc, numbers, two);
    Value before = buildRows(padded, numbers);
    Value after = buildRows(padded, nextRows);
    auto sliceSlab = [&](Value rows, int64_t start) -> Value {
      auto rowsType = cast<RankedTensorType>(rows.getType());
      SmallVector<int64_t> starts{0, start, 0}, limits(rowsType.getShape());
      limits[1] = start + halo;
      Value slab = builder.create<stablehlo::SliceOp>(
          loc, rows, builder.getDenseI64ArrayAttr(starts),
          builder.getDenseI64ArrayAttr(limits),
          builder.getDenseI64ArrayAttr({1, 1, 1}));
      // Back to the blocked form, with h along the run.
      SmallVector<int64_t> haloShape(slabShape);
      haloShape[1] = halo;
      LocalTile haloTile(context, slab);
      haloTile.reshape(haloShape);
      haloTile.transpose(invertPermutationVector(slabPermutation));
      return haloTile.get();
    };
    Value left = sliceSlab(before, halo);
    Value right = sliceSlab(after, 0);
    return Value(builder.create<stablehlo::ConcatenateOp>(
        loc, ValueRange{left, value, right}, runAxis));
  }

  // The rows `indices` (an i64 tensor of shape [n]) of `table` [rows, ...].
  Value buildRows(Value table, Value indices) {
    auto tableType = cast<RankedTensorType>(table.getType());
    auto indexType = cast<RankedTensorType>(indices.getType());
    SmallVector<int64_t> sliceSizes(tableType.getShape());
    sliceSizes[0] = 1;
    SmallVector<int64_t> resultShape{indexType.getDimSize(0)};
    llvm::append_range(resultShape, tableType.getShape().drop_front());
    SmallVector<int64_t> offsetDimensions;
    for (int64_t axis = 1; axis < tableType.getRank(); ++axis)
      offsetDimensions.push_back(axis);
    auto dimensionNumbers = stablehlo::GatherDimensionNumbersAttr::get(
        builder.getContext(), offsetDimensions,
        /*collapsedSliceDims=*/{0}, /*operandBatchingDims=*/{},
        /*startIndicesBatchingDims=*/{}, /*startIndexMap=*/{0},
        /*indexVectorDim=*/1);
    Value starts = builder.create<stablehlo::ReshapeOp>(
        loc, indexType.clone({indexType.getDimSize(0), 1}), indices);
    return builder.create<stablehlo::GatherOp>(
        loc, tableType.clone(resultShape), table, starts, dimensionNumbers,
        builder.getDenseI64ArrayAttr(sliceSizes),
        /*indicesAreSorted=*/false);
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

  // `value` [batch x local blocks, runs..., 1], whose held runs still carry
  // `left` halo elements per side, with the elements past the tensor's ends
  // zeroed. Only the outer `left` elements of the first and the last block of
  // a held dimension can lie past its ends: a run is at least as long as the
  // halo (stencilAdmits). So the mask is built from a predicate per local
  // block and one per run position, broadcast to the tile.
  Value zeroPastEnds(Value value, int64_t left) {
    auto type = cast<RankedTensorType>(value.getType());
    SmallVector<int64_t> blocked;
    if (batchAxes)
      blocked.push_back(getLocalBatch());
    for (const StencilDimension &dimension : dimensions)
      blocked.push_back(dimension.localBlocks);
    llvm::append_range(blocked, type.getShape().drop_front().drop_back());
    auto maskType = RankedTensorType::get(blocked, builder.getI1Type());
    auto spread = [&](Value predicate, int64_t axis) -> Value {
      return builder.create<stablehlo::BroadcastInDimOp>(
          loc, maskType, predicate, builder.getDenseI64ArrayAttr({axis}));
    };
    Value past;
    for (auto [index, dimension] : llvm::enumerate(dimensions)) {
      if (!dimension.held)
        continue;
      int64_t blockAxis = batchAxes + index;
      int64_t runAxis = batchAxes + rank + index;
      int64_t length = blocked[runAxis];
      Value numbers = getBlockNumbers(index);
      auto numbersType = cast<RankedTensorType>(numbers.getType());
      auto isBlock = [&](int64_t block) -> Value {
        Value number = buildSplat(builder, loc, numbersType, block);
        return builder.create<stablehlo::CompareOp>(
            loc, numbers, number, stablehlo::ComparisonDirection::EQ);
      };
      auto offsetType = RankedTensorType::get({length}, builder.getI32Type());
      Value offsets = builder.create<stablehlo::IotaOp>(
          loc, offsetType, builder.getI64IntegerAttr(0));
      auto offsetsBelow = [&](int64_t bound,
                              stablehlo::ComparisonDirection direction) {
        Value splat = buildSplat(builder, loc, offsetType, bound);
        return builder.create<stablehlo::CompareOp>(loc, offsets, splat,
                                                    direction);
      };
      Value firstBlock = spread(isBlock(0), blockAxis);
      Value leftStrip = spread(
          offsetsBelow(left, stablehlo::ComparisonDirection::LT), runAxis);
      Value pastStart =
          builder.create<stablehlo::AndOp>(loc, firstBlock, leftStrip);
      Value lastBlock = spread(isBlock(dimension.blocks - 1), blockAxis);
      Value rightStrip = spread(
          offsetsBelow(length - left, stablehlo::ComparisonDirection::GE),
          runAxis);
      Value pastEnd =
          builder.create<stablehlo::AndOp>(loc, lastBlock, rightStrip);
      Value pastDimension =
          builder.create<stablehlo::OrOp>(loc, pastStart, pastEnd);
      past = past ? builder.create<stablehlo::OrOp>(loc, past, pastDimension)
                  : pastDimension;
    }
    assert(past && "only a stencil with a held dimension has a halo");
    Value predicate = builder.create<stablehlo::ReshapeOp>(
        loc, type.clone(builder.getI1Type()), past);
    Value zeros = buildSplat(builder, loc, type, 0);
    return builder.create<stablehlo::SelectOp>(loc, predicate, zeros, value);
  }
};

FailureOr<SmallVector<Value>> stencilLower(LoweringContext &context,
                                           Operation *op,
                                           const TermAssignment &assignment,
                                           ValueRange localInputs) {
  FailureOr<Value> output = StencilLowering(context, op, assignment)
                                .lower(localInputs[0], localInputs[1]);
  if (failed(output))
    return failure();
  return SmallVector<Value>{*output};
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
  registry.registerRule("stencil",
                        {"tblock", tblockSplits, applyTblock, tblockTies});
}

} // namespace mlir::enzyme::distributed
