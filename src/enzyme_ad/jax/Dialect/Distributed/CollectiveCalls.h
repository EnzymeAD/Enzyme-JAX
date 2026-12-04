#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_COLLECTIVE_CALLS_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_COLLECTIVE_CALLS_H

#include "CollectiveCost.h"
#include "NormalizedCollective.h"

#include "mlir/Support/LLVM.h"

#include <cstddef>
#include <vector>

namespace mlir::enzyme::distributed {

// Cuts a planned chain (CollectivePlan::chain, CollectiveDecomposer.h) into
// calls: the StableHLO collectives the lowering emits for it. A call covers a
// window, a run of consecutive steps that one library collective performs over
// the product group of the steps' atoms (the devices that differ only in those
// atoms' digits), so the written program holds one collective where the plan
// lists one step per atom. Every step is in exactly one call.
//
// The plan and its prices are not changed: the search and the scorer price a
// call as the steps of its window. Plain data, with no MLIR ops.
//
// Windows:
//   - reduce: a run of all-reduce steps and whole peels (a peel's
//     reduce-scatter and the all-gather that closes it), emitted as one
//     all-reduce. Peeling only changes how the sum is computed, so the window
//     sums over all of its atoms. A peel that also encloses a step of another
//     kind is not whole, and stays outside reduce windows.
//   - local slices: a run of consecutive local slices, one dynamic_slice.
//   - single: any other step on its own, as planned.
// Without `merge`, only local slices are merged.

struct ChainCall {
  // The window [first, last] of the chain.
  size_t first, last;
  // What the lowering emits for the window. A one-step window's step is the
  // chain's own. A merged window's step has the window's kind (AllReduce for
  // a reduce window), its distinct atoms in order of first appearance, the
  // first step's payloadIn and the last step's payloadOut. Its footprint
  // fields are not set: a merged step is never priced.
  PrimitiveStep step;
};

// The calls of `chain`, a chain planned for `collective`, in chain order.
std::vector<ChainCall> chainCalls(const NormalizedCollective &collective,
                                  ArrayRef<PrimitiveStep> chain, bool merge);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_COLLECTIVE_CALLS_H
