#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"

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

} // namespace

void registerTwiddleKind(GrammarRegistry &registry) {
  registry.registerEntry(
      "twiddle", {twiddleSignature, /*peelBatch=*/nullptr, twiddleVerify});
}

} // namespace mlir::enzyme::distributed
