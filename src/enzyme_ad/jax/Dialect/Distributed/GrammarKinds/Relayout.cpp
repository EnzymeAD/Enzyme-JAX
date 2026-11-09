#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"

namespace mlir::enzyme::distributed {

namespace {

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
  for (int64_t dim = 0; dim < static_cast<int64_t>(inputDims.size()); ++dim)
    if (roles.getDimExtent(/*isResult=*/false, 0, dim) !=
        roles.getDimExtent(/*isResult=*/true, 0, dim))
      return term.emitOpError()
             << "a relayout's dimension " << dim
             << " has different extents on its input and output";
  return success();
}

} // namespace

void registerRelayoutKind(GrammarRegistry &registry) {
  registry.registerEntry(
      "relayout", {relayoutSignature, /*peelBatch=*/nullptr, relayoutVerify});
}

} // namespace mlir::enzyme::distributed
