#include "GrammarRegistry.h"

#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/BitVector.h"

namespace mlir::enzyme::distributed {

namespace {

// The axes that occur on both an input and an output. For a DFT such an axis
// is a batch axis carried through; any other axis is transformed.
llvm::BitVector getBothSidedAxes(OperatorAxesAttr roles) {
  llvm::BitVector onInput(roles.getNumAxes()), onOutput(roles.getNumAxes());
  for (bool isResult : {false, true})
    for (sdy::TensorMappingAttr mapping : roles.getMappings(isResult))
      for (sdy::DimMappingAttr dim : mapping.getDimMappings())
        for (int64_t axis : dim.getFactorIndices())
          (isResult ? onOutput : onInput).set(axis);
  onInput &= onOutput;
  return onInput;
}

// Whether `axes` holds some axis of `set` and some axis outside it.
bool mixes(ArrayRef<int64_t> axes, const llvm::BitVector &set) {
  return llvm::any_of(axes, [&](int64_t axis) { return set.test(axis); }) &&
         !llvm::all_of(axes, [&](int64_t axis) { return set.test(axis); });
}

// The extent of a logical dimension: the product of its axes' extents.
int64_t getDimExtent(OperatorAxesAttr roles, sdy::DimMappingAttr dim) {
  int64_t extent = 1;
  for (int64_t axis : dim.getFactorIndices())
    extent *= roles.getAxisExtent(axis);
  return extent;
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
LogicalResult dftVerify(GrammarTermOp term) {
  OperatorAxesAttr roles = term.getRoles();
  llvm::BitVector bothSided = getBothSidedAxes(roles);
  SmallVector<int64_t> transformedExtents[2];
  for (bool isResult : {false, true}) {
    for (auto [position, mapping] :
         llvm::enumerate(roles.getMappings(isResult))) {
      for (auto [dim, dimMapping] : llvm::enumerate(mapping.getDimMappings())) {
        ArrayRef<int64_t> axes = dimMapping.getFactorIndices();
        if (mixes(axes, bothSided))
          return term.emitOpError()
                 << getTensorPositionName(isResult, position) << " dimension "
                 << dim
                 << " mixes axes on both sides with axes on one side, which "
                    "a dft doesn't allow";
        if (!axes.empty() && !bothSided.test(axes.front()))
          transformedExtents[isResult].push_back(
              getDimExtent(roles, dimMapping));
      }
    }
  }
  if (transformedExtents[0] != transformedExtents[1])
    return term.emitOpError()
           << "a dft's transformed input and output dimensions must pair up "
              "in order with equal extents";
  return success();
}

// Twiddles scale each element by a constant of its global index, so every
// axis shards without communication.
BaseSignature twiddleSignature(OperatorAxesAttr axes, DictionaryAttr) {
  return BaseSignature{
      SmallVector<AxisSignature>(axes.getNumAxes(), AxisSignature::parallel())};
}

// A twiddle is <([a, b])->([a, b])>: it multiplies the element at (a, b) by
// w^(a·b), where w is the primitive N-th root of unity for N = |a|·|b|
// (conjugated when `inverse`). The roles alone determine N and which digits
// are paired, so they must have exactly this form.
LogicalResult twiddleVerify(GrammarTermOp term) {
  OperatorAxesAttr roles = term.getRoles();
  auto isPair = [](sdy::TensorMappingAttr mapping) {
    ArrayRef<sdy::DimMappingAttr> dims = mapping.getDimMappings();
    return dims.size() == 2 && dims[0].getFactorIndices().size() == 1 &&
           dims[1].getFactorIndices().size() == 1;
  };
  ArrayRef<sdy::TensorMappingAttr> inputs = roles.getMappings(false);
  ArrayRef<sdy::TensorMappingAttr> outputs = roles.getMappings(true);
  if (inputs.size() != 1 || outputs.size() != 1 || !isPair(inputs[0]) ||
      inputs[0] != outputs[0])
    return term.emitOpError()
           << "a twiddle's roles must be <([a, b])->([a, b])>";
  return success();
}

// A relayout moves its input onto fresh axes: input logical dimension i holds
// the same elements as output dimension i, in another layout. Its sides share
// no axis, so under the tensor rule nothing ties them, and every axis is
// sharded by whatever collective lowers it.
BaseSignature relayoutSignature(OperatorAxesAttr axes, DictionaryAttr) {
  return BaseSignature{SmallVector<AxisSignature>(
      axes.getNumAxes(), AxisSignature::customTerminal())};
}

// One input and one output, the same number of logical dimensions, paired
// dimensions of equal extent, and no axis on both sides.
LogicalResult relayoutVerify(GrammarTermOp term) {
  OperatorAxesAttr roles = term.getRoles();
  ArrayRef<sdy::TensorMappingAttr> inputs = roles.getMappings(false);
  ArrayRef<sdy::TensorMappingAttr> outputs = roles.getMappings(true);
  if (inputs.size() != 1 || outputs.size() != 1)
    return term.emitOpError() << "a relayout has one input and one output";
  ArrayRef<sdy::DimMappingAttr> inputDims = inputs[0].getDimMappings();
  ArrayRef<sdy::DimMappingAttr> outputDims = outputs[0].getDimMappings();
  if (inputDims.size() != outputDims.size())
    return term.emitOpError()
           << "a relayout's input and output have different ranks";
  if (getBothSidedAxes(roles).any())
    return term.emitOpError() << "a relayout's input and output share an axis";
  for (auto [dim, inputDim, outputDim] : llvm::enumerate(inputDims, outputDims))
    if (getDimExtent(roles, inputDim) != getDimExtent(roles, outputDim))
      return term.emitOpError()
             << "a relayout's dimension " << dim
             << " has different extents on its input and output";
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

} // namespace

void registerBuiltinGrammarEntries(GrammarRegistry &registry) {
  registry.registerEntry("dft", {dftSignature, dftPeelBatch, dftVerify});
  registry.registerEntry(
      "twiddle", {twiddleSignature, /*peelBatch=*/nullptr, twiddleVerify});
  registry.registerEntry(
      "relayout", {relayoutSignature, /*peelBatch=*/nullptr, relayoutVerify});
  registry.registerRecognizer(recognizeComplexFft);
  registerDftRules(registry);
}

} // namespace mlir::enzyme::distributed
