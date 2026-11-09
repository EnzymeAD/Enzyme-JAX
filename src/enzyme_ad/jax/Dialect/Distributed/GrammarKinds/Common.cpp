#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"

namespace mlir::enzyme::distributed {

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

RolesAndParams getRolesAndParams(Operation *op) {
  if (auto term = dyn_cast<GrammarTermOp>(op))
    return {term.getRoles(), term.getParams().value_or(nullptr)};
  FailureOr<GrammarDescription> description = recognize(op);
  assert(succeeded(description) && "a base case is lowered for a described op");
  return {description->axes, description->params};
}

bool isInverse(DictionaryAttr params) {
  if (!params)
    return false;
  auto inverse = params.getAs<BoolAttr>("inverse");
  return inverse && inverse.getValue();
}

} // namespace mlir::enzyme::distributed
