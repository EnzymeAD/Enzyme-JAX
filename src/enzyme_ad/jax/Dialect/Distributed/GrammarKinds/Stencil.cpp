#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/RuleBuilding.h"

#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::enzyme::distributed {

// The `stencil` kind: `steps` applications of a stencil of `radius` along
// every dimension of one tensor, <([a], [b], ...)->([a], [b], ...)> with the
// same axes on both sides and `params` {radius = r, steps = s}.
//
// Every axis is custom-terminal: where a mesh digit holds a dimension's
// digits, the base case exchanges halos itself. Its parts are, per dimension
// with held digits, the halo exchange and the halos' concatenation, then one
// convolution per step.
//
// - A dimension with held digits is local in chunks: the local digits below
//   its least significant held digit form one contiguous run of B elements,
//   and the local digits above it repeat that run C times. Each chunk needs
//   s * r elements from its neighbours on each side (`admits` requires
//   B >= s * r, so the neighbour's chunk holds them).
// - The collective forms have no shift, so a halo exchange is priced as an
//   all-gather of each device's boundary slabs (2 s r per chunk, times the
//   other dimensions' extents) over the mesh digits holding the dimension's
//   digits. That moves every device's slabs to every other device of those
//   groups, which over-prices a nearest-neighbour exchange.
// - The local kernel is priced as one stablehlo.convolution per step over
//   [chunks, spatial..., 1] with a (2r + 1)^d window: valid along held
//   dimensions, whose halos it consumes r per side per step, and padded by r
//   along local ones. Regrouping the tile into chunks is priced as a reshape.

namespace {

constexpr llvm::StringLiteral kRadius = "radius";
constexpr llvm::StringLiteral kSteps = "steps";

int64_t getIntParam(DictionaryAttr params, StringRef name) {
  if (!params)
    return 0;
  auto value = params.getAs<IntegerAttr>(name);
  return value ? value.getInt() : 0;
}

DictionaryAttr getStencilParams(MLIRContext *context, int64_t radius,
                                int64_t steps) {
  Builder builder(context);
  return builder.getDictionaryAttr(
      {builder.getNamedAttr(kRadius, builder.getI64IntegerAttr(radius)),
       builder.getNamedAttr(kSteps, builder.getI64IntegerAttr(steps))});
}

BaseSignature stencilSignature(OperatorAxesAttr roles, DictionaryAttr) {
  return BaseSignature{SmallVector<AxisSignature>(
      roles.getNumAxes(), AxisSignature::customTerminal())};
}

LogicalResult stencilVerify(const GrammarVerifyInput &input) {
  OperatorAxesAttr roles = input.roles;
  if (roles.getMappings(false).size() != 1 ||
      roles.getMappings(true).size() != 1)
    return input.emitError() << "a stencil has one input and one output";
  if (input.inputElementTypes.front() != input.outputElementTypes.front())
    return input.emitError()
           << "a stencil's input and output have different element types";
  // The element types a convolution takes: integers, floats and complex
  // floats.
  Type element = input.inputElementTypes.front();
  auto complex = dyn_cast<ComplexType>(element);
  if (complex ? !isa<FloatType>(complex.getElementType())
              : !isa<IntegerType, FloatType>(element))
    return input.emitError() << "a stencil's elements are integers, floats or "
                                "complex floats, found "
                             << element;
  if (roles.getMappings(false)[0] != roles.getMappings(true)[0])
    return input.emitError()
           << "a stencil's input and output have the same axes in the same "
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
  // The parts span the window of every step together, 2 * radius * steps + 1
  // elements, along each dimension.
  int64_t radius = getIntParam(input.params, kRadius);
  int64_t steps = getIntParam(input.params, kSteps);
  int64_t reach, window;
  if (llvm::MulOverflow(radius, steps, reach) ||
      llvm::MulOverflow(reach, int64_t(2), window) ||
      llvm::AddOverflow(window, int64_t(1), window))
    return input.emitError() << "a stencil's window of all its steps, 2 * "
                                "radius * steps + 1, overflows int64";
  return success();
}

// One dimension of a stencil's local tile: its chunks of contiguous elements
// and whether a mesh digit holds any of its digits.
struct StencilDimension {
  bool held = false;
  int64_t chunks = 1;
  int64_t chunkLength = 1;
  // The mesh digits holding the dimension's digits, major-first.
  SmallVector<size_t> meshDigits;
};

SmallVector<StencilDimension>
getStencilDimensions(const TensorAssignment &tensor) {
  SmallVector<StencilDimension> dimensions;
  for (auto [dimension, extents] : llvm::enumerate(tensor.dims)) {
    StencilDimension &result = dimensions.emplace_back();
    int64_t local = 1;
    std::optional<size_t> leastHeld;
    for (auto [digit, extent] : llvm::enumerate(extents)) {
      std::optional<size_t> holder = getHoldingMeshDigit(
          tensor, DigitPlace{static_cast<int64_t>(dimension),
                             static_cast<int64_t>(digit)});
      if (holder) {
        result.meshDigits.push_back(*holder);
        leastHeld = digit;
      } else {
        local *= extent;
      }
    }
    result.held = leastHeld.has_value();
    result.chunkLength = 1;
    if (result.held)
      for (int64_t extent : ArrayRef(extents).drop_front(*leastHeld + 1))
        result.chunkLength *= extent;
    else
      result.chunkLength = local;
    result.chunks = local / result.chunkLength;
  }
  return dimensions;
}

bool stencilAdmits(Operation *op, const TermAssignment &assignment) {
  if (!sameTensorAssignment(assignment.inputs[0], assignment.outputs[0]))
    return false;
  DictionaryAttr params = getRolesAndParams(op).params;
  int64_t halo = getIntParam(params, kRadius) * getIntParam(params, kSteps);
  return llvm::all_of(getStencilDimensions(assignment.inputs[0]),
                      [&](const StencilDimension &dimension) {
                        return !dimension.held || dimension.chunkLength >= halo;
                      });
}

FailureOr<SmallVector<Part, 4>> stencilParts(Operation *op,
                                             const TermAssignment &assignment) {
  MLIRContext *context = op->getContext();
  OpBuilder builder(context);
  DictionaryAttr params = getRolesAndParams(op).params;
  int64_t radius = getIntParam(params, kRadius);
  int64_t steps = getIntParam(params, kSteps);
  int64_t halo = radius * steps;
  const TensorAssignment &tensor = assignment.inputs[0];
  Type elementType = getElementTypes(op).first.front();
  SmallVector<StencilDimension> dimensions = getStencilDimensions(tensor);
  int64_t rank = dimensions.size();

  SmallVector<Part, 4> parts;
  auto add = [&](StringRef kind, ArrayRef<Type> operands, Type result,
                 ArrayRef<NamedAttribute> attributes = {}) {
    parts.push_back(Part{makeKernel(kind, operands, ArrayRef<Type>(result),
                                    builder.getDictionaryAttr(attributes))});
  };
  // [chunks, spatial..., 1], the convolution's layout.
  int64_t chunks = 1;
  SmallVector<int64_t> spatial;
  for (const StencilDimension &dimension : dimensions) {
    chunks *= dimension.chunks;
    spatial.push_back(dimension.chunkLength);
  }
  auto convolutionType = [&](ArrayRef<int64_t> extents) {
    SmallVector<int64_t> shape{chunks};
    llvm::append_range(shape, extents);
    shape.push_back(1);
    return RankedTensorType::get(shape, elementType);
  };
  RankedTensorType localType = getLocalType(tensor, elementType);
  add("stablehlo.reshape", {localType}, convolutionType(spatial));

  // Each held dimension's halos: gathered, then concatenated on both sides.
  PhysicalMeshOp mesh = getAssignmentMesh(op, assignment);
  for (auto [index, dimension] : llvm::enumerate(dimensions)) {
    if (!dimension.held)
      continue;
    int64_t slab = chunks * 2 * halo;
    for (auto [other, extent] : llvm::enumerate(spatial))
      if (other != index)
        slab *= extent;
    TensorAssignment slabs;
    SmallVector<int64_t> &extents = slabs.dims.emplace_back();
    slabs.layout.assign(assignment.mesh.digits.size(), std::nullopt);
    for (size_t meshDigit : dimension.meshDigits) {
      slabs.layout[meshDigit] =
          DigitPlace{0, static_cast<int64_t>(extents.size())};
      extents.push_back(assignment.mesh.digits[meshDigit].extent);
    }
    extents.push_back(slab);
    slabs.localOrder = getNaturalLocalOrder(slabs.dims, slabs.layout);
    TensorAssignment gathered = slabs;
    gathered.layout.assign(gathered.layout.size(), std::nullopt);
    gathered.localOrder = getNaturalLocalOrder(gathered.dims, gathered.layout);
    FailureOr<std::optional<NormalizedCollective>> allGather =
        collectiveFromLayouts(mesh, assignment.mesh, slabs, gathered,
                              elementType, op->getLoc());
    if (failed(allGather))
      return failure();
    assert(*allGather && "gathering held slabs moves data");
    parts.push_back(Part{**allGather});

    SmallVector<int64_t> haloExtents(spatial);
    haloExtents[index] = halo;
    RankedTensorType haloType = convolutionType(haloExtents);
    RankedTensorType tileType = convolutionType(spatial);
    spatial[index] += 2 * halo;
    add("stablehlo.concatenate", {haloType, tileType, haloType},
        convolutionType(spatial),
        {builder.getNamedAttr("dimension",
                              builder.getI64IntegerAttr(index + 1))});
  }

  // One convolution per step.
  SmallVector<int64_t> spatialDimensions, kernelSpatial, kernelShape;
  SmallVector<int64_t> padding;
  for (auto [index, dimension] : llvm::enumerate(dimensions)) {
    spatialDimensions.push_back(index + 1);
    kernelSpatial.push_back(index);
    kernelShape.push_back(2 * radius + 1);
    int64_t pad = dimension.held ? 0 : radius;
    padding.append({pad, pad});
  }
  kernelShape.append({1, 1});
  auto dimensionNumbers = stablehlo::ConvDimensionNumbersAttr::get(
      context, /*inputBatchDimension=*/0,
      /*inputFeatureDimension=*/rank + 1, spatialDimensions,
      /*kernelInputFeatureDimension=*/rank,
      /*kernelOutputFeatureDimension=*/rank + 1, kernelSpatial,
      /*outputBatchDimension=*/0, /*outputFeatureDimension=*/rank + 1,
      spatialDimensions);
  auto paddingAttr = DenseIntElementsAttr::get(
      RankedTensorType::get({rank, 2}, builder.getI64Type()), padding);
  RankedTensorType kernelType = RankedTensorType::get(kernelShape, elementType);
  for (int64_t step = 0; step < steps; ++step) {
    RankedTensorType operandType = convolutionType(spatial);
    for (auto [index, dimension] : llvm::enumerate(dimensions))
      if (dimension.held)
        spatial[index] -= 2 * radius;
    add("stablehlo.convolution", {operandType, kernelType},
        convolutionType(spatial),
        {builder.getNamedAttr("dimension_numbers", dimensionNumbers),
         builder.getNamedAttr("padding", paddingAttr),
         builder.getNamedAttr("feature_group_count",
                              builder.getI64IntegerAttr(1)),
         builder.getNamedAttr("batch_group_count",
                              builder.getI64IntegerAttr(1))});
  }
  add("stablehlo.reshape", {convolutionType(spatial)}, localType);
  return parts;
}

// `tblock`: a stencil of S steps as S / s stencils of s steps each; the choice
// is s, a proper divisor of S, largest first.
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
  Value tensor = term.getInputs()[0];
  for (int64_t index = 0; index < steps / block; ++index) {
    TermAxes axes;
    for (sdy::DimMappingAttr dim :
         roles.getMappings(false)[0].getDimMappings()) {
      SmallVector<AxisFactor> factors;
      for (int64_t axis : dim.getFactorIndices())
        for (Value factor : axisFactors[axis])
          factors.push_back(cast<AxisFactor>(factor));
      axes.addCarried(builder.product(factors));
    }
    tensor = axes.build(builder, "stencil", tensor, blockParams, elementType);
  }
  return {cast<DerivationTensor>(tensor)};
}

} // namespace

void registerStencilKind(GrammarRegistry &registry) {
  GrammarKindEntry entry{stencilSignature, /*peelBatch=*/nullptr,
                         stencilVerify};
  entry.admits = stencilAdmits;
  entry.parts = stencilParts;
  registry.registerEntry("stencil", std::move(entry));
  registry.registerRule("stencil", {"tblock", tblockSplits, applyTblock});
}

} // namespace mlir::enzyme::distributed
