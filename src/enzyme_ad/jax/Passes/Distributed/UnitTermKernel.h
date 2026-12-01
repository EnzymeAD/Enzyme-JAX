#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_UNIT_TERM_KERNEL_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_UNIT_TERM_KERNEL_H

// The kernel of one term of a unit's plan: the term in program form between
// the reshapes and transposes (its glue) that convert its operands' and its
// results' views to the term's own. distributed-manifest-units builds these
// kernels into the program, and pricing builds the same kernel in a scratch
// module to price a unit's term (KernelCostQuery::priceUnitTerm), so the glue
// priced is the glue emitted.

#include "src/enzyme_ad/jax/Dialect/Distributed/ChunkAxis.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/UnitPlan.h"

namespace mlir::enzyme::distributed {

// The type of a value between kernels whose kernel gives every digit of
// `view` a slot: its global type divided by every factor.
RankedTensorType getSlottedType(const PlanView &view, Type elementType);

// Where each plan digit of one tensor sits among its kernel's slots.
using SlotOfDigit = DenseMap<size_t, int64_t>;

// The sharding of a tensor of `view` whose digits sit in `slotOf`.
IndexedTensorShardingAttr getViewSharding(MLIRContext *context,
                                          const PlanView &view,
                                          const SlotOfDigit &slotOf);

// The slots of one term's kernel (assignmentToIR), and per tensor position of
// the term (inputs, then outputs) where its digits sit among them.
struct TermSlots {
  AssignmentSlots slots;
  SmallVector<SlotOfDigit> slotOfDigit;
};

// The slots of the kernel of a term with `views` (per tensor position) at
// `assignment`, built at `builder` over `meshAxes`, the results of a
// GetPhysicalMeshAxes of the assignment's mesh.
TermSlots buildTermSlots(OpBuilder &builder, Location loc, ValueRange meshAxes,
                         const TermAssignment &assignment,
                         ArrayRef<PlanView> views);

// The kernel of `term` over `slots`, reading `operands`, one per input, each in
// the term's argument view of it. The body converts each argument to the
// term's view of that input, applies the term in program form and converts
// each output to the term's result view of it.
DistributedKernelOp buildTermKernel(OpBuilder &builder, Location loc,
                                    const UnitTerm &term,
                                    const TermSlots &slots,
                                    ValueRange operands);

// A term's kernel alone in a module of its own.
struct ScratchTermKernel {
  OwningOpRef<ModuleOp> module;
  DistributedKernelOp kernel;
};

// The kernel of `term` at `assignment` as the manifest builds it, in a scratch
// module holding a copy of `mesh`, the assignment's mesh: a function that
// reads the kernel's operands as its arguments and returns its results.
ScratchTermKernel buildScratchTermKernel(PhysicalMeshOp mesh,
                                         const UnitTerm &term,
                                         const TermAssignment &assignment);

// One chunk of `count` of the kernel buildScratchTermKernel builds for `term`
// at `assignment`, along `chunk`'s digit, on `chunkMesh` (withChunkAxis of the
// assignment's mesh at `count`): the glue and the term as the manifest builds
// them, with the digit's major part of extent `count` held on the chunk axis
// on every tensor that has it.
//
// The chunk digit is one plan digit, named alike on the term's input and
// output (asserted). It is split into its major part and the rest in every
// view of the term, so the glue's reshapes and transposes move the rest as
// they moved the whole digit, and the assignment is split the same way
// (chunkTermAssignmentAt). One plan digit then holds one slot, the chunk
// axis's, on both sides of the term.
ScratchTermKernel buildScratchTermChunk(PhysicalMeshOp chunkMesh,
                                        const UnitTerm &term,
                                        const TermAssignment &assignment,
                                        const TermChunk &chunk, int64_t count);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_UNIT_TERM_KERNEL_H
