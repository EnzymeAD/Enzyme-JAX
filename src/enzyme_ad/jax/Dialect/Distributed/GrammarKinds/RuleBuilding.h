// Pieces the built-in rules share for reading a key's digits and building the
// terms that replace it (DftRules.cpp, SortRules.cpp, Scan.cpp, Stencil.cpp).

#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_GRAMMARKINDS_RULEBUILDING_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_GRAMMARKINDS_RULEBUILDING_H

#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationIR.h"

#include <optional>
#include <utility>

namespace mlir::enzyme::distributed {

// Where the major `top` extent of the digit string `extents` (major-first)
// ends: the number of whole digits above the cut, and how much of the next
// digit lies above it (1 when the cut is at a digit border). None when the
// cut would split a digit at an extent that doesn't divide it.
std::optional<std::pair<size_t, int64_t>> findCut(ArrayRef<int64_t> extents,
                                                  int64_t top);

// The extents of `factors`, in order.
SmallVector<int64_t> extentsOf(ArrayRef<AxisFactor> factors);

// `factors` cut into the major digits of extent `top` and the rest. The cut
// must exist (findCut).
std::pair<SmallVector<AxisFactor>, SmallVector<AxisFactor>>
cutFactors(DerivationBuilder &builder, ArrayRef<AxisFactor> factors,
           int64_t top);

// Collects the operator axes of a one-input, one-output term whose every
// logical dimension is a single axis, and builds the term. The i-th input
// dimension pairs with the i-th output dimension.
class TermAxes {
public:
  // `input` as the next input dimension, and `output` as the output dimension
  // at the same position.
  void addPair(OperatorAxis input, OperatorAxis output) {
    inputDims.push_back(add(input));
    outputDims.push_back(add(output));
  }
  // `axis` as the next dimension on both the input and the output.
  void addCarried(OperatorAxis axis) {
    int64_t index = add(axis);
    inputDims.push_back(index);
    outputDims.push_back(index);
  }

  DerivationTensor build(DerivationBuilder &builder, StringRef kind,
                         Value input, DictionaryAttr params,
                         Type elementType) const;

private:
  int64_t add(OperatorAxis axis) {
    axes.push_back(axis);
    return axes.size() - 1;
  }

  SmallVector<OperatorAxis> axes;
  SmallVector<int64_t> inputDims, outputDims;
};

// Builds a term of `kind` on `inputs` whose positions have the given
// dimensions, each one operator axis; an axis listed on several positions is
// the same operator axis on each.
DerivationTensor buildTermOfAxes(DerivationBuilder &builder, StringRef kind,
                                 ValueRange inputs,
                                 ArrayRef<SmallVector<OperatorAxis>> inputDims,
                                 ArrayRef<OperatorAxis> outputDims,
                                 DictionaryAttr params, Type elementType);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_GRAMMARKINDS_RULEBUILDING_H
