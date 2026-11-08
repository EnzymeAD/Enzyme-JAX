#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_OPERATORINSTANTIATION_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_OPERATORINSTANTIATION_H

#include "src/enzyme_ad/jax/Dialect/Axis/IncrementalAxisConstraints.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationStrings.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

// Applying an operator's chosen string to a solution: the symbols it is
// instantiated on. The analysis does this for real and the selection does it
// in a sandbox, through these same steps. Both then merge with a neighbour
// through IncrementalAxisConstraints::partialMeetNoLocalize.

namespace mlir::enzyme::distributed {

// Per dimension of one tensor of `description`, the symbols of the operator
// axes laid on it, majormost first, given each operator axis's symbols.
llvm::SmallVector<llvm::SmallVector<axis::AxisSymbol>>
getDimSymbols(const GrammarDescription &description,
              llvm::ArrayRef<llvm::SmallVector<axis::AxisSymbol>> axisSymbols,
              bool isResult, int64_t tensor);

// Instantiates `chosen`, a string on the key axes `axisMap` maps the axes of
// `description` to, in `solution`: each axis takes the symbols of its key
// axis, and each peeled axis, which the string doesn't see, one fresh symbol.
// Returns the symbols per axis of `description`, majormost first; an extent-1
// axis has none.
llvm::SmallVector<llvm::SmallVector<axis::AxisSymbol>>
instantiateAxes(axis::IncrementalAxisConstraints &solution,
                const GrammarDescription &description,
                llvm::ArrayRef<KeyAxisRef> axisMap,
                const CanonicalString &chosen);

// The tensor rule: the axes of one tensor are distinct. This also covers the
// local axes, which a string leaves unrelated to the other axes.
void addTensorOverlaps(
    axis::IncrementalAxisConstraints &solution,
    const GrammarDescription &description,
    llvm::ArrayRef<llvm::SmallVector<axis::AxisSymbol>> axisSymbols);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_OPERATORINSTANTIATION_H
