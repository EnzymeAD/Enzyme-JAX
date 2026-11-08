#include "src/enzyme_ad/jax/Passes/Distributed/OperatorInstantiation.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationIR.h"

namespace mlir::enzyme::distributed {

llvm::SmallVector<llvm::SmallVector<axis::AxisSymbol>>
getDimSymbols(const GrammarDescription &description,
              llvm::ArrayRef<llvm::SmallVector<axis::AxisSymbol>> axisSymbols,
              bool isResult, int64_t tensor) {
  llvm::SmallVector<llvm::SmallVector<axis::AxisSymbol>> dims;
  for (sdy::DimMappingAttr dimMapping :
       description.axes.getMappings(isResult)[tensor].getDimMappings()) {
    llvm::SmallVector<axis::AxisSymbol> &dimSymbols = dims.emplace_back();
    for (int64_t axis : dimMapping.getFactorIndices()) {
      llvm::append_range(dimSymbols, axisSymbols[axis]);
    }
  }
  return dims;
}

llvm::SmallVector<llvm::SmallVector<axis::AxisSymbol>>
instantiateAxes(axis::IncrementalAxisConstraints &solution,
                const GrammarDescription &description,
                llvm::ArrayRef<KeyAxisRef> axisMap,
                const CanonicalString &chosen) {
  auto keySymbols = StringDomain::instantiate(solution, chosen);
  assert(
      keySymbols.size() ==
          llvm::count_if(axisMap, [](KeyAxisRef ref) { return !ref.peeled; }) &&
      "a string has a label per key axis");
  llvm::ArrayRef<int64_t> extents = description.axes.getAxisExtents();
  llvm::SmallVector<llvm::SmallVector<axis::AxisSymbol>> axisSymbols(
      axisMap.size());
  for (auto [axis, ref] : llvm::enumerate(axisMap)) {
    if (!ref.peeled) {
      axisSymbols[axis] = keySymbols[ref.index];
      continue;
    }
    if (extents[axis] == 1) {
      continue;
    }
    // Each peeled axis has a number of its own, shared by all the tensors it
    // is on, so it needs one symbol.
    axisSymbols[axis].push_back(
        axis::AxisSymbol::create(static_cast<uint64_t>(extents[axis])));
  }
  return axisSymbols;
}

void addTensorOverlaps(
    axis::IncrementalAxisConstraints &solution,
    const GrammarDescription &description,
    llvm::ArrayRef<llvm::SmallVector<axis::AxisSymbol>> axisSymbols) {
  for (bool isResult : {false, true}) {
    for (int64_t tensor = 0,
                 count = description.axes.getMappings(isResult).size();
         tensor < count; ++tensor) {
      solution.overlap(
          getRoleFactors(description.axes, axisSymbols, isResult, tensor));
    }
  }
}

} // namespace mlir::enzyme::distributed
