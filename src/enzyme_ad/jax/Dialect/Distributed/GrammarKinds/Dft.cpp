#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/LocalTile.h"

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::enzyme::distributed {

namespace {

// Whether `axes` holds some axis of `set` and some axis outside it.
bool mixes(ArrayRef<int64_t> axes, const llvm::BitVector &set) {
  return llvm::any_of(axes, [&](int64_t axis) { return set.test(axis); }) &&
         !llvm::all_of(axes, [&](int64_t axis) { return set.test(axis); });
}

// A DFT computes each output digit from every input digit, so its
// transformed digits occur on one side only and must be local. An axis on
// both sides is a batch axis carried through.
BaseSignature dftSignature(OperatorAxesAttr axes, DictionaryAttr) {
  llvm::BitVector bothSided = getBothSidedAxes(axes);
  BaseSignature signature;
  for (int64_t axis = 0; axis < axes.getNumAxes(); ++axis)
    signature.axes.push_back(bothSided.test(axis) ? AxisSignature::parallel()
                                                  : AxisSignature::local());
  return signature;
}

// A DFT's both-sided axes are pure batch, and their logical dimensions are
// dropped whole, along with dimensions that have no axes. dftVerify keeps
// each dimension either all both-sided or all one-sided, which makes that
// exact. On any other roles this stays total: a both-sided axis sharing a
// dimension with an axis that isn't peeled stays in the inner roles, so a
// dimension is either dropped or kept with all its axes.
PeeledBatch dftPeelBatch(OperatorAxesAttr roles, DictionaryAttr params) {
  auto forEachDim = [&](auto function) {
    for (bool isResult : {false, true})
      for (sdy::TensorMappingAttr mapping : roles.getMappings(isResult))
        for (sdy::DimMappingAttr dim : mapping.getDimMappings())
          function(dim.getFactorIndices());
  };
  // Unpeeling a mixed dimension's axes can mix another dimension, so this
  // repeats until no dimension mixes peeled and kept axes.
  llvm::BitVector peel = getBothSidedAxes(roles);
  bool changed = true;
  while (changed) {
    changed = false;
    forEachDim([&](ArrayRef<int64_t> axes) {
      if (!mixes(axes, peel))
        return;
      for (int64_t axis : axes)
        peel.reset(axis);
      changed = true;
    });
  }

  PeeledBatch peeled;
  peeled.innerParams = params;
  SmallVector<int64_t> innerAxisOf(roles.getNumAxes());
  SmallVector<int64_t> innerExtents;
  for (int64_t axis = 0; axis < roles.getNumAxes(); ++axis) {
    if (peel.test(axis)) {
      peeled.batchAxes.push_back(axis);
      continue;
    }
    innerAxisOf[axis] = peeled.innerAxes.size();
    peeled.innerAxes.push_back(axis);
    innerExtents.push_back(roles.getAxisExtent(axis));
  }

  using PositionDims = SmallVector<SmallVector<int64_t>>;
  auto innerPositionDims = [&](bool isResult) {
    SmallVector<PositionDims> positions;
    for (sdy::TensorMappingAttr mapping : roles.getMappings(isResult)) {
      PositionDims &dims = positions.emplace_back();
      for (sdy::DimMappingAttr dim : mapping.getDimMappings()) {
        ArrayRef<int64_t> axes = dim.getFactorIndices();
        if (llvm::all_of(axes, [&](int64_t axis) { return peel.test(axis); }))
          continue;
        SmallVector<int64_t> &innerDim = dims.emplace_back();
        for (int64_t axis : axes)
          innerDim.push_back(innerAxisOf[axis]);
      }
    }
    return positions;
  };
  SmallVector<PositionDims> inputs = innerPositionDims(/*isResult=*/false);
  SmallVector<PositionDims> outputs = innerPositionDims(/*isResult=*/true);
  peeled.innerRoles =
      OperatorAxesAttr::get(roles.getContext(), innerExtents, inputs, outputs);
  return peeled;
}

// A DFT dimension is either batch or transformed as a whole: a dimension
// mixing both-sided and one-sided axes has no meaning as a DFT. The
// transformed dimensions pair up in order, the i-th on the input with the
// i-th on the output, so both sides have as many and paired ones agree in
// extent.
LogicalResult dftVerify(const GrammarVerifyInput &input) {
  OperatorAxesAttr roles = input.roles;
  llvm::BitVector bothSided = getBothSidedAxes(roles);
  SmallVector<int64_t> transformedExtents[2];
  for (bool isResult : {false, true}) {
    for (auto [position, mapping] :
         llvm::enumerate(roles.getMappings(isResult))) {
      for (auto [dim, dimMapping] : llvm::enumerate(mapping.getDimMappings())) {
        ArrayRef<int64_t> axes = dimMapping.getFactorIndices();
        if (mixes(axes, bothSided))
          return input.emitError()
                 << getTensorPositionName(isResult, position) << " dimension "
                 << dim
                 << " mixes axes on both sides with axes on one side, which "
                    "a dft doesn't allow";
        if (!axes.empty() && !bothSided.test(axes.front()))
          transformedExtents[isResult].push_back(
              roles.getDimExtent(isResult, position, dim));
      }
    }
  }
  if (transformedExtents[0] != transformedExtents[1])
    return input.emitError()
           << "a dft's transformed input and output dimensions must pair up "
              "in order with equal extents";
  return success();
}

// A complex FFT or IFFT over its minor k dimensions is a k-dimensional DFT.
// Each transformed dimension becomes an input axis and an output axis of the
// same extent, input dimension i paired with output dimension i; the other
// dimensions are batch axes shared by both sides. IFFT carries
// `inverse = true`.
std::optional<GrammarDescription> recognizeComplexFft(Operation *op) {
  auto fft = dyn_cast<stablehlo::FftOp>(op);
  if (!fft)
    return std::nullopt;
  bool inverse = fft.getFftType() == stablehlo::FftType::IFFT;
  if (!inverse && fft.getFftType() != stablehlo::FftType::FFT)
    return std::nullopt;
  auto type = cast<RankedTensorType>(fft.getOperand().getType());
  // Operator axes have extent at least 1.
  if (!type.hasStaticShape() || type.getNumElements() == 0)
    return std::nullopt;

  int64_t rank = type.getRank();
  int64_t firstTransformed = rank - fft.getFftLength().size();
  SmallVector<int64_t> extents(type.getShape());
  SmallVector<SmallVector<int64_t>> operandDims, resultDims;
  for (int64_t dim = 0; dim < rank; ++dim) {
    operandDims.push_back({dim});
    if (dim < firstTransformed) {
      resultDims.push_back({dim});
      continue;
    }
    resultDims.push_back({static_cast<int64_t>(extents.size())});
    extents.push_back(type.getShape()[dim]);
  }

  MLIRContext *context = op->getContext();
  DictionaryAttr params;
  if (inverse)
    params = DictionaryAttr::get(
        context, {NamedAttribute(StringAttr::get(context, "inverse"),
                                 BoolAttr::get(context, true))});
  return GrammarDescription{
      StringAttr::get(context, "dft"),
      OperatorAxesAttr::get(context, extents, {operandDims}, {resultDims}),
      params, /*signature=*/{}};
}

// A dft's logical dimensions by role. A dimension with no axis has extent 1
// and takes no part.
struct DftDimensions {
  // The batch dimensions carried through, as (input, output) dimension pairs.
  SmallVector<std::pair<int64_t, int64_t>> batch;
  // The transformed dimensions on each side, which pair up in order.
  SmallVector<int64_t> inputTransformed, outputTransformed;

  // The output dimension paired with batch input dimension `inputDimension`,
  // or nullopt if it isn't a batch dimension.
  std::optional<int64_t> outputOf(int64_t inputDimension) const {
    for (auto [input, output] : batch)
      if (input == inputDimension)
        return output;
    return std::nullopt;
  }
};

// The dimensions of a dft term at `assignment`. Its batch dimensions are
// - those of its roles: the both-sided axes, paired by axis; and
// - every dimension of `assignment` beyond the roles' own. A derivation term's
//   roles leave its batch out, and its assignment lists it after the role
//   dimensions, the same batch on both sides in the same order
//   (assignGeneralTerm, assignTerm), so these pair up in order.
// Nullopt when a role batch dimension of one side has no counterpart on the
// other.
std::optional<DftDimensions>
getDftDimensions(OperatorAxesAttr roles, const TermAssignment &assignment) {
  llvm::BitVector bothSided = getBothSidedAxes(roles);
  SmallVector<int64_t> batch[2];
  DftDimensions dimensions;
  for (bool isResult : {false, true}) {
    ArrayRef<sdy::DimMappingAttr> dims =
        roles.getMappings(isResult)[0].getDimMappings();
    for (auto [dimension, mapping] : llvm::enumerate(dims)) {
      ArrayRef<int64_t> axes = mapping.getFactorIndices();
      if (axes.empty())
        continue;
      if (bothSided.test(axes.front()))
        batch[isResult].push_back(dimension);
      else
        (isResult ? dimensions.outputTransformed : dimensions.inputTransformed)
            .push_back(dimension);
    }
  }
  if (batch[0].size() != batch[1].size())
    return std::nullopt;
  auto axesOf = [&](bool isResult, int64_t dimension) {
    return roles.getMappings(isResult)[0]
        .getDimMappings()[dimension]
        .getFactorIndices();
  };
  for (int64_t input : batch[0]) {
    auto *output = llvm::find_if(batch[1], [&](int64_t candidate) {
      return axesOf(true, candidate) == axesOf(false, input);
    });
    if (output == batch[1].end())
      return std::nullopt;
    dimensions.batch.emplace_back(input, *output);
  }
  int64_t ranks[2];
  int64_t extra[2];
  for (bool isResult : {false, true}) {
    ranks[isResult] = roles.getMappings(isResult)[0].getDimMappings().size();
    const TensorAssignment &tensor =
        isResult ? assignment.outputs[0] : assignment.inputs[0];
    extra[isResult] =
        static_cast<int64_t>(tensor.dims.size()) - ranks[isResult];
    assert(extra[isResult] >= 0 &&
           "an assignment has at least its term's role dimensions");
  }
  assert(extra[0] == extra[1] &&
         "an assignment lists the same batch after the roles on both sides");
  for (int64_t index = 0; index < extra[0]; ++index)
    dimensions.batch.emplace_back(ranks[0] + index, ranks[1] + index);
  return dimensions;
}

// The local program of a dft, as the sequence of steps it takes.
//
// Input side: the local input is reshaped to one dimension per local digit and
// transposed so that the batch digits come first, then each transformed
// dimension's digits major to minor. Merging each transformed dimension's
// digits gives the fft's [batch..., N_0, N_1, ...] operand.
//
// Output side: the output's digits may be split and ordered differently, so the
// steps are a reshape to [batch digits..., output transformed digits...], a
// transpose to the output's local digit order, and a reshape to its local
// shape.
//
// A reshape or transpose that would do nothing is left out.
struct DftStep {
  enum class Kind { Reshape, Transpose, Fft };
  Kind kind;
  SmallVector<int64_t, 4> operandShape, resultShape;
  // Transpose only: result dimension i is operand dimension permutation[i].
  SmallVector<int64_t, 4> permutation;
  // Fft only.
  SmallVector<int64_t, 4> fftLength;
};

struct DftPlan {
  bool inverse;
  SmallVector<DftStep> steps;
};

DftPlan planDft(Operation *op, const TermAssignment &assignment) {
  auto [roles, params] = getRolesAndParams(op);
  std::optional<DftDimensions> dimensions = getDftDimensions(roles, assignment);
  assert(dimensions && "admits checks the batch dimensions pair up");
  const TensorAssignment &input = assignment.inputs[0];
  const TensorAssignment &output = assignment.outputs[0];

  DftPlan plan{isInverse(params), {}};
  Type elementType = getElementTypes(op).first.front();
  SmallVector<int64_t, 4> shape(getLocalType(input, elementType).getShape());
  auto reshape = [&](ArrayRef<int64_t> target) {
    if (shape == target)
      return;
    plan.steps.push_back({DftStep::Kind::Reshape,
                          shape,
                          SmallVector<int64_t, 4>(target),
                          {},
                          {}});
    shape.assign(target.begin(), target.end());
  };
  auto transpose = [&](ArrayRef<int64_t> permutation) {
    if (llvm::is_sorted(permutation))
      return;
    SmallVector<int64_t, 4> result;
    for (int64_t source : permutation)
      result.push_back(shape[source]);
    plan.steps.push_back({DftStep::Kind::Transpose,
                          shape,
                          result,
                          SmallVector<int64_t, 4>(permutation),
                          {}});
    shape = result;
  };

  // Input side: local digits, then the batch digits and the transformed ones.
  SmallVector<DigitPlace> inputDigits = getLocalDigits(input);
  auto inputIndexOf = [&](DigitPlace place) -> int64_t {
    return llvm::find(inputDigits, place) - inputDigits.begin();
  };
  SmallVector<int64_t> digitShape;
  for (DigitPlace place : inputDigits)
    digitShape.push_back(getDigitExtent(input, place));
  reshape(digitShape);

  SmallVector<DigitPlace> batchDigits;
  SmallVector<int64_t> inputPermutation, operandShape;
  for (DigitPlace place : inputDigits)
    if (dimensions->outputOf(place.dimension)) {
      batchDigits.push_back(place);
      inputPermutation.push_back(inputIndexOf(place));
      operandShape.push_back(getDigitExtent(input, place));
    }
  SmallVector<int64_t> fftLength;
  for (int64_t dimension : dimensions->inputTransformed) {
    for (int64_t digit = 0, count = input.dims[dimension].size(); digit < count;
         ++digit)
      inputPermutation.push_back(inputIndexOf({dimension, digit}));
    fftLength.push_back(getDimensionSize(input.dims[dimension]));
  }
  operandShape.append(fftLength);
  transpose(inputPermutation);
  reshape(operandShape);

  // The fft keeps the operand's shape.
  plan.steps.push_back({DftStep::Kind::Fft,
                        shape,
                        shape,
                        {},
                        SmallVector<int64_t, 4>(ArrayRef<int64_t>(fftLength))});

  // Output side: [batch digits..., output transformed digits...], back to the
  // output's local digit order.
  SmallVector<int64_t> resultDigitShape;
  for (DigitPlace place : batchDigits)
    resultDigitShape.push_back(getDigitExtent(input, place));
  SmallVector<int64_t> transformedStart;
  for (int64_t dimension : dimensions->outputTransformed) {
    transformedStart.push_back(resultDigitShape.size());
    llvm::append_range(resultDigitShape, output.dims[dimension]);
  }
  reshape(resultDigitShape);

  SmallVector<int64_t> outputPermutation;
  for (DigitPlace place : getLocalDigits(output)) {
    if (auto position =
            llvm::find(dimensions->outputTransformed, place.dimension);
        position != dimensions->outputTransformed.end()) {
      outputPermutation.push_back(
          transformedStart[position - dimensions->outputTransformed.begin()] +
          place.digit);
      continue;
    }
    // A batch digit: the input's digit of the paired dimension.
    // dftAdmits paired every output batch dimension that has digits.
    auto pair = llvm::find_if(dimensions->batch, [&](auto candidate) {
      return candidate.second == place.dimension;
    });
    assert(pair != dimensions->batch.end() &&
           "an output batch digit's dimension must pair with an input's");
    auto *inputDigit =
        llvm::find(batchDigits, DigitPlace{pair->first, place.digit});
    assert(inputDigit != batchDigits.end() &&
           "a paired output batch digit must have the input's digit local");
    outputPermutation.push_back(inputDigit - batchDigits.begin());
  }
  transpose(outputPermutation);
  reshape(getLocalType(output, elementType).getShape());
  return plan;
}

bool dftAdmits(Operation *op, const TermAssignment &assignment) {
  auto [roles, params] = getRolesAndParams(op);
  if (roles.getMappings(false).size() != 1 ||
      roles.getMappings(true).size() != 1)
    return false;
  auto [inputTypes, outputTypes] = getElementTypes(op);
  if (!isa<ComplexType>(inputTypes.front()) ||
      inputTypes.front() != outputTypes.front())
    return false;
  std::optional<DftDimensions> dimensions = getDftDimensions(roles, assignment);
  if (!dimensions || dimensions->inputTransformed.empty() ||
      dimensions->inputTransformed.size() > 3)
    return false;

  const TensorAssignment &input = assignment.inputs[0];
  const TensorAssignment &output = assignment.outputs[0];
  for (auto [inputDimension, outputDimension] : dimensions->batch)
    if (input.dims[inputDimension] != output.dims[outputDimension])
      return false;
  // A mesh digit is unheld on both sides or holds the same digit of paired
  // batch dimensions; in particular no digit of a transformed dimension is
  // held.
  for (auto [heldInput, heldOutput] :
       llvm::zip_equal(input.layout, output.layout)) {
    if (!heldInput && !heldOutput)
      continue;
    if (!heldInput || !heldOutput)
      return false;
    std::optional<int64_t> paired = dimensions->outputOf(heldInput->dimension);
    if (!paired || DigitPlace{*paired, heldInput->digit} != *heldOutput)
      return false;
  }
  return true;
}

FailureOr<SmallVector<Value>> dftLower(LoweringContext &context, Operation *op,
                                       const TermAssignment &assignment,
                                       ValueRange localInputs) {
  OpBuilder &builder = context.builder;
  DftPlan plan = planDft(op, assignment);
  // Transposes go through the tile, so the plan's input transpose composes
  // with a glue transpose emitted before the term. Reshapes are emitted one
  // per step, as the plan lists them.
  LocalTile tile(context, localInputs[0]);
  for (const DftStep &step : plan.steps) {
    RankedTensorType type = tile.type().clone(step.resultShape);
    switch (step.kind) {
    case DftStep::Kind::Reshape:
      tile.set(
          builder.create<stablehlo::ReshapeOp>(context.loc, type, tile.get()));
      break;
    case DftStep::Kind::Transpose:
      tile.transpose(step.permutation);
      break;
    case DftStep::Kind::Fft:
      tile.set(builder.create<stablehlo::FftOp>(
          context.loc, type, tile.get(),
          plan.inverse ? stablehlo::FftType::IFFT : stablehlo::FftType::FFT,
          step.fftLength));
      break;
    }
  }
  return SmallVector<Value>{tile.get()};
}

FailureOr<SmallVector<Part, 4>> dftParts(Operation *op,
                                         const TermAssignment &assignment) {
  MLIRContext *context = op->getContext();
  OpBuilder builder(context);
  DftPlan plan = planDft(op, assignment);
  Type elementType = getElementTypes(op).first.front();
  SmallVector<Part, 4> parts;
  for (const DftStep &step : plan.steps) {
    StringRef kind;
    SmallVector<NamedAttribute> attributes;
    switch (step.kind) {
    case DftStep::Kind::Reshape:
      kind = "stablehlo.reshape";
      break;
    case DftStep::Kind::Transpose:
      kind = "stablehlo.transpose";
      attributes.push_back(builder.getNamedAttr(
          "permutation", builder.getDenseI64ArrayAttr(step.permutation)));
      break;
    case DftStep::Kind::Fft:
      kind = "stablehlo.fft";
      attributes.push_back(builder.getNamedAttr(
          "fft_type", stablehlo::FftTypeAttr::get(
                          context, plan.inverse ? stablehlo::FftType::IFFT
                                                : stablehlo::FftType::FFT)));
      attributes.push_back(builder.getNamedAttr(
          "fft_length", builder.getDenseI64ArrayAttr(step.fftLength)));
      break;
    }
    Type operandType = RankedTensorType::get(step.operandShape, elementType);
    Type resultType = RankedTensorType::get(step.resultShape, elementType);
    parts.push_back(Part{makeKernel(kind, ArrayRef<Type>(operandType),
                                    ArrayRef<Type>(resultType),
                                    builder.getDictionaryAttr(attributes))});
  }
  return parts;
}

// A dft's input dimension i and output dimension i hold the same digits,
// batch or transformed in place.
SmallVector<std::pair<int64_t, int64_t>>
dftAlignedDimensions(OperatorAxesAttr roles) {
  int64_t rank = roles.getMappings(false).front().getDimMappings().size();
  return llvm::map_to_vector(llvm::seq<int64_t>(0, rank), [](int64_t dim) {
    return std::pair<int64_t, int64_t>(dim, dim);
  });
}

} // namespace

void registerDftKind(GrammarRegistry &registry) {
  GrammarKindEntry entry{dftSignature, dftPeelBatch, dftVerify};
  entry.admits = dftAdmits;
  entry.lower = dftLower;
  entry.parts = dftParts;
  entry.alignedDimensions = dftAlignedDimensions;
  entry.derivationParams = withoutInverse;
  registry.registerEntry("dft", std::move(entry));
  registry.registerRecognizer(recognizeComplexFft);
  registerDftRules(registry);
}

} // namespace mlir::enzyme::distributed
