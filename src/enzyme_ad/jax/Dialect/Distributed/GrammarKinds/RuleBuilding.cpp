#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/RuleBuilding.h"

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"

namespace mlir::enzyme::distributed {

std::optional<std::pair<size_t, int64_t>> findCut(ArrayRef<int64_t> extents,
                                                  int64_t top) {
  int64_t above = 1;
  for (auto [index, extent] : llvm::enumerate(extents)) {
    if (above == top)
      return std::make_pair(index, int64_t(1));
    if (top % above != 0)
      return std::nullopt;
    int64_t part = top / above;
    if (part < extent)
      return extent % part == 0 ? std::optional(std::make_pair(index, part))
                                : std::nullopt;
    above *= extent;
  }
  return above == top
             ? std::optional(std::make_pair(extents.size(), int64_t(1)))
             : std::nullopt;
}

SmallVector<int64_t> extentsOf(ArrayRef<AxisFactor> factors) {
  return llvm::map_to_vector(
      factors, [](AxisFactor factor) { return axis::getFactorExtent(factor); });
}

unsigned countPrimeDigits(int64_t extent) {
  return getPrimeFactors(extent).size();
}

unsigned cutLevel(unsigned digits) {
  assert(digits > 0 && "a cut at the major end has no lattice level");
  return digits & -digits;
}

std::pair<SmallVector<AxisFactor>, SmallVector<AxisFactor>>
cutFactors(DerivationBuilder &builder, ArrayRef<AxisFactor> factors,
           int64_t top) {
  auto [index, part] = *findCut(extentsOf(factors), top);
  SmallVector<AxisFactor> major(factors.take_front(index));
  SmallVector<AxisFactor> minor;
  if (part != 1) {
    AxisFactor cut = factors[index];
    SmallVector<AxisFactor> pieces =
        builder.split(cut, {part, axis::getFactorExtent(cut) / part});
    major.push_back(pieces[0]);
    minor.push_back(pieces[1]);
    ++index;
  }
  llvm::append_range(minor, factors.drop_front(index));
  return {major, minor};
}

DerivationTensor TermAxes::build(DerivationBuilder &builder, StringRef kind,
                                 Value input, DictionaryAttr params,
                                 Type elementType) const {
  SmallVector<int64_t> extents =
      llvm::map_to_vector(axes, [](OperatorAxis axis) {
        return static_cast<int64_t>(axis.getType().getExtent());
      });
  auto dimsOf = [](ArrayRef<int64_t> indices) {
    return llvm::map_to_vector(
        indices, [](int64_t index) { return SmallVector<int64_t>{index}; });
  };
  OperatorAxesAttr roles = OperatorAxesAttr::get(
      input.getContext(), extents, {dimsOf(inputDims)}, {dimsOf(outputDims)});
  return builder.term(kind, {input}, axes, roles, params, {elementType})[0];
}

DerivationTensor buildTermOfAxes(DerivationBuilder &builder, StringRef kind,
                                 ValueRange inputs,
                                 ArrayRef<SmallVector<OperatorAxis>> inputDims,
                                 ArrayRef<OperatorAxis> outputDims,
                                 DictionaryAttr params, Type elementType) {
  SmallVector<OperatorAxis> axes;
  auto indexOf = [&](OperatorAxis axis) -> int64_t {
    auto *found = llvm::find(axes, axis);
    if (found != axes.end())
      return found - axes.begin();
    axes.push_back(axis);
    return axes.size() - 1;
  };
  auto dimsOf = [&](ArrayRef<OperatorAxis> position) {
    SmallVector<SmallVector<int64_t>> dims;
    for (OperatorAxis axis : position)
      dims.push_back({indexOf(axis)});
    return dims;
  };
  SmallVector<SmallVector<SmallVector<int64_t>>> inputRoles;
  for (ArrayRef<OperatorAxis> position : inputDims)
    inputRoles.push_back(dimsOf(position));
  SmallVector<SmallVector<int64_t>> outputRoles = dimsOf(outputDims);
  SmallVector<int64_t> extents =
      llvm::map_to_vector(axes, [](OperatorAxis axis) {
        return static_cast<int64_t>(axis.getType().getExtent());
      });
  OperatorAxesAttr roles = OperatorAxesAttr::get(
      elementType.getContext(), extents, inputRoles, {outputRoles});
  return builder.term(kind, inputs, axes, roles, params, {elementType})[0];
}

} // namespace mlir::enzyme::distributed
