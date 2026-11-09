#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"

#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/Support/MathExtras.h"

#include <cmath>

namespace mlir::enzyme::distributed {

namespace {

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

// The weights that make buildIndexFromDigits give a tensor's index along
// `dimension`: each digit of the dimension at its stride within it, all others
// at zero.
auto dimensionWeights(const TensorAssignment &tensor, int64_t dimension) {
  return [&tensor, dimension](DigitPlace place) -> int64_t {
    return place.dimension == dimension ? getDigitWeight(tensor, place) : 0;
  };
}

// The angle step of a twiddle: w^(a*b) is cos and sin of a*b times this.
double getTwiddleAngleStep(Operation *op, const TensorAssignment &tensor) {
  int64_t extent =
      getDimensionSize(tensor.dims[0]) * getDimensionSize(tensor.dims[1]);
  double sign = isInverse(getRolesAndParams(op).params) ? 1.0 : -1.0;
  return sign * 2.0 * llvm::numbers::pi / extent;
}

bool twiddleAdmits(Operation *op, const TermAssignment &assignment) {
  auto [inputTypes, outputTypes] = getElementTypes(op);
  return isa<ComplexType>(inputTypes.front()) &&
         inputTypes.front() == outputTypes.front() &&
         sameTensorAssignment(assignment.inputs[0], assignment.outputs[0]);
}

// Multiplies each element by w^(a*b) for the element's global indices a, b
// along dimensions 0 and 1. a*b is exact as an integer and below N, so the
// angle is one product of a small integer and a constant.
FailureOr<SmallVector<Value>> twiddleLower(LoweringContext &context,
                                           Operation *op,
                                           const TermAssignment &assignment,
                                           ValueRange localInputs) {
  OpBuilder &builder = context.builder;
  Location loc = context.loc;
  const TensorAssignment &tensor = assignment.inputs[0];
  auto type = cast<RankedTensorType>(localInputs[0].getType());
  Type realElement = cast<ComplexType>(type.getElementType()).getElementType();
  RankedTensorType indexType = type.clone(builder.getI64Type());
  RankedTensorType realType = type.clone(realElement);

  Value rowIndex = buildIndexFromDigits(context, tensor, indexType,
                                        dimensionWeights(tensor, 0));
  Value columnIndex = buildIndexFromDigits(context, tensor, indexType,
                                           dimensionWeights(tensor, 1));
  Value product = builder.create<stablehlo::MulOp>(loc, rowIndex, columnIndex);
  Value realProduct =
      builder.create<stablehlo::ConvertOp>(loc, realType, product);
  Value step = builder.create<stablehlo::ConstantOp>(
      loc, DenseElementsAttr::get(
               realType, builder.getFloatAttr(
                             realElement, getTwiddleAngleStep(op, tensor))));
  Value angle = builder.create<stablehlo::MulOp>(loc, realProduct, step);
  Value cosine = builder.create<stablehlo::CosineOp>(loc, angle);
  Value sine = builder.create<stablehlo::SineOp>(loc, angle);
  Value factor = builder.create<stablehlo::ComplexOp>(loc, type, cosine, sine);
  Value scaled = builder.create<stablehlo::MulOp>(loc, localInputs[0], factor);
  return SmallVector<Value>{scaled};
}

// Emits the same ops as twiddleLower, in the same order, so that comparing the
// two catches drift between them.
FailureOr<SmallVector<Part, 4>> twiddleParts(Operation *op,
                                             const TermAssignment &assignment) {
  MLIRContext *context = op->getContext();
  OpBuilder builder(context);
  const TensorAssignment &tensor = assignment.inputs[0];
  auto complexType = cast<ComplexType>(getElementTypes(op).first.front());
  RankedTensorType type = getLocalType(tensor, complexType);
  Type realElement = complexType.getElementType();
  RankedTensorType indexType = type.clone(builder.getI64Type());
  RankedTensorType realType = type.clone(realElement);

  SmallVector<Part, 4> parts;
  appendIndexParts(context, tensor, indexType, dimensionWeights(tensor, 0),
                   parts);
  appendIndexParts(context, tensor, indexType, dimensionWeights(tensor, 1),
                   parts);
  auto add = [&](StringRef kind, ArrayRef<Type> operands, Type result,
                 ArrayRef<NamedAttribute> attributes = {}) {
    parts.push_back(Part{makeKernel(kind, operands, ArrayRef<Type>(result),
                                    builder.getDictionaryAttr(attributes))});
  };
  add("stablehlo.multiply", {indexType, indexType}, indexType);
  add("stablehlo.convert", {indexType}, realType);
  add("stablehlo.constant", {}, realType,
      {builder.getNamedAttr(
          "value",
          DenseElementsAttr::get(
              realType, builder.getFloatAttr(
                            realElement, getTwiddleAngleStep(op, tensor))))});
  add("stablehlo.multiply", {realType, realType}, realType);
  add("stablehlo.cosine", {realType}, realType);
  add("stablehlo.sine", {realType}, realType);
  add("stablehlo.complex", {realType, realType}, type);
  add("stablehlo.multiply", {type, type}, type);
  return parts;
}

} // namespace

void registerTwiddleKind(GrammarRegistry &registry) {
  GrammarKindEntry entry{twiddleSignature, /*peelBatch=*/nullptr,
                         twiddleVerify};
  entry.admits = twiddleAdmits;
  entry.lower = twiddleLower;
  entry.parts = twiddleParts;
  registry.registerEntry("twiddle", std::move(entry));
}

} // namespace mlir::enzyme::distributed
