#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_UNIT_TERM_KERNEL_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_UNIT_TERM_KERNEL_H

// The kernel of one term of a unit's plan: the term in program form between
// the reshapes and transposes (its glue) that convert its operand's and its
// result's views to the term's own. distributed-manifest-units builds these
// kernels into the program, and pricing builds the same kernel in a scratch
// module to price a unit's term (KernelCostQuery::priceUnitTerm), so the glue
// priced is the glue emitted.

#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/UnitPlan.h"

#include <array>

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

// The slots of one term's kernel (assignmentToIR), and where the digits of
// the term's input and output sit among them.
struct TermSlots {
  AssignmentSlots slots;
  std::array<SlotOfDigit, 2> slotOfDigit;
};

// The slots of the kernel of a term with `views` at `assignment`, built at
// `builder` over `meshAxes`, the results of a GetPhysicalMeshAxes of the
// assignment's mesh.
TermSlots buildTermSlots(OpBuilder &builder, Location loc, ValueRange meshAxes,
                         const TermAssignment &assignment,
                         const std::array<PlanView, 2> &views);

// The kernel of `term` over `slots`, reading `operand`, which arrives in the
// term's argument view. The body converts the argument to the term's input
// view, applies the term in program form and converts its output to the
// term's result view.
DistributedKernelOp buildTermKernel(OpBuilder &builder, Location loc,
                                    const UnitTerm &term,
                                    const TermSlots &slots, Value operand);

// A term's kernel alone in a module of its own.
struct ScratchTermKernel {
  OwningOpRef<ModuleOp> module;
  DistributedKernelOp kernel;
};

// The kernel of `term` at `assignment` as the manifest builds it, in a scratch
// module holding a copy of `mesh`, the assignment's mesh: a function that
// reads the kernel's operand as its argument and returns its result.
ScratchTermKernel buildScratchTermKernel(PhysicalMeshOp mesh,
                                         const UnitTerm &term,
                                         const TermAssignment &assignment);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_UNIT_TERM_KERNEL_H
