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

} // namespace mlir::enzyme::distributed
