#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_COLLECTIVE_CALLS_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_COLLECTIVE_CALLS_H

#include "CollectiveCost.h"
#include "NormalizedCollective.h"

#include "mlir/Support/LLVM.h"

#include <cstddef>
#include <optional>
#include <vector>

namespace mlir::enzyme::distributed {

class ChainDigitModel;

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
//   - gather: a run of all-gathers that bring digits into the tile, emitted
//     as one all-gather when those digits land as one block of adjacent
//     dimensions once the run is applied (gatherDestination). The block's
//     dimension grows in place, so no transpose is needed; a run that would
//     need one is cut short. A gather that completes a piece relabel is not
//     merged with the gathers before it.
//   - scatter: a run of reduce-scatters that place digits of the tile on
//     their atoms, emitted as one reduce-scatter when those digits are one
//     block of adjacent dimensions before the run. The block is the scatter
//     dimension as it stands, so no transpose is needed; the window is the
//     longest run from its first scatter that needs none.
//   - local slices: a run of consecutive local slices, one dynamic_slice.
//   - single: any other step on its own, as planned.
// Without `merge`, only local slices are merged. A window is also cut back to
// its first step when one of its steps is realized other than directly
// (Realization, CollectiveCost.h) or the mesh's group rule (`params`) does not
// run its product group, since its collective must run as written.

struct ChainCall {
  // The window [first, last] of the chain.
  size_t first, last;
  // What the lowering emits for the window. A one-step window's step is the
  // chain's own. A merged window's step has the window's kind (AllReduce for
  // a reduce window), its distinct atoms, the first step's payloadIn and the
  // last step's payloadOut. Its footprint fields are not set: a merged step is
  // never priced.
  //
  // The atoms are in order of first appearance, except for a gather or
  // scatter whose digits are one block (for a gather, where they land:
  // gatherDestination), merged or not. Its atoms are in the order their
  // digits take in the block, major first, which is the order the collective
  // lists its members in.
  PrimitiveStep step;
};

// Where an all-gather of the digits `gathered` grows one dimension in place:
// the first position those digits take in `after`, the model with the gather
// applied. This needs them adjacent in local() and still local, which a relabel
// the gather completes breaks. Their order within the block does not matter, as
// the gather's atoms can be listed to match it. nullopt when either condition
// fails.
std::optional<size_t> gatherDestination(const ChainDigitModel &after,
                                        ArrayRef<int> gathered);

// The calls of `chain`, a chain planned for `collective`, in chain order.
std::vector<ChainCall> chainCalls(const NormalizedCollective &collective,
                                  ArrayRef<PrimitiveStep> chain, bool merge,
                                  const MeshCostParams &params);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_COLLECTIVE_CALLS_H
