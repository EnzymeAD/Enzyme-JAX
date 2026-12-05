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

PeeledBatch peelTrailingBatch(OperatorAxesAttr roles, DictionaryAttr params,
                              ArrayRef<int64_t> ownDimensions) {
  llvm::BitVector kept(roles.getNumAxes());
  int64_t index = 0;
  for (bool isOutput : {false, true})
    for (sdy::TensorMappingAttr mapping : roles.getMappings(isOutput)) {
      int64_t limit = index < static_cast<int64_t>(ownDimensions.size())
                          ? ownDimensions[index]
                          : 0;
      ++index;
      for (auto [dimension, dim] : llvm::enumerate(mapping.getDimMappings()))
        if (static_cast<int64_t>(dimension) < limit)
          for (int64_t axis : dim.getFactorIndices())
            kept.set(axis);
    }
  return peelAllBut(roles, params, kept);
}

PeeledBatch peelAllBut(OperatorAxesAttr roles, DictionaryAttr params,
                       const llvm::BitVector &kept) {
  PeeledBatch peeled;
  peeled.innerParams = params;
  SmallVector<int64_t> innerAxisOf(roles.getNumAxes());
  SmallVector<int64_t> innerExtents;
  for (int64_t axis = 0; axis < roles.getNumAxes(); ++axis) {
    if (!kept.test(axis)) {
      peeled.batchAxes.push_back(axis);
      continue;
    }
    innerAxisOf[axis] = peeled.innerAxes.size();
    peeled.innerAxes.push_back(axis);
    innerExtents.push_back(roles.getAxisExtent(axis));
  }
  auto innerDims = [&](bool isOutput) {
    SmallVector<SmallVector<SmallVector<int64_t>>> positions;
    for (sdy::TensorMappingAttr mapping : roles.getMappings(isOutput)) {
      SmallVector<SmallVector<int64_t>> &dims = positions.emplace_back();
      for (sdy::DimMappingAttr dim : mapping.getDimMappings()) {
        SmallVector<int64_t> axes;
        for (int64_t axis : dim.getFactorIndices())
          if (kept.test(axis))
            axes.push_back(innerAxisOf[axis]);
        if (!axes.empty() || dim.getFactorIndices().empty())
          dims.push_back(std::move(axes));
      }
    }
    return positions;
  };
  peeled.innerRoles = OperatorAxesAttr::get(roles.getContext(), innerExtents,
                                            innerDims(false), innerDims(true));
  return peeled;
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

DictionaryAttr withoutInverse(DictionaryAttr params) {
  if (!params || !params.contains("inverse"))
    return params;
  NamedAttrList remaining(params);
  remaining.erase("inverse");
  if (remaining.empty())
    return nullptr;
  return remaining.getDictionary(params.getContext());
}

} // namespace mlir::enzyme::distributed
