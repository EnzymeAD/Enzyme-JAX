#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_AXISDECISIONS_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_AXISDECISIONS_H

#include "src/enzyme_ad/jax/Dialect/Axis/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"

#include "llvm/ADT/SmallVector.h"

#include <utility>

namespace mlir::enzyme::distributed {

// The factors decided for each logical axis, major-first, in a fixed axis
// order. The order is a list's rather than a map's because it is the order in
// which the bound axis.factor ops are created.
using AxisDecisions = llvm::SmallVector<
    std::pair<TypedValue<LogicalMeshAxisType>,
              llvm::SmallVector<TypedValue<axis::AxisFactorType>>>>;

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_AXISDECISIONS_H
