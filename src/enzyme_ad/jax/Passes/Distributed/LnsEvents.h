#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSEVENTS_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSEVENTS_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallVector.h"

#include <optional>

// The program as the plan search's rollout runs it on one device.
namespace mlir::enzyme::distributed::lns {

// A step's input comes from an earlier step, or is a program input: a value
// no step produces (main's arguments, constants), whose events may start at
// time 0.
struct Producer {
  // The producing step's index in ProgramOrder::steps; empty for a program
  // input.
  std::optional<unsigned> step;

  bool isProgramInput() const { return !step; }
  bool operator==(const Producer &other) const { return step == other.step; }
};

// The kernels and edge collectives in the order one device runs them, with
// call sites unrolled: main's body in IR order, with each callee's body in
// place of its call. A callee called twice contributes its steps twice, so
// each kernel and edge occurs as many times as PreparedProgram's multiplicity
// counts it.
struct ProgramOrder {
  struct Step {
    enum class Kind { Kernel, Edge, End };
    Kind kind;
    // The DistributedKernelOp or DistributedCollectiveOp, or main's
    // terminator for the `end` step.
    Operation *op;
    // The call instance the step runs in: 0 is main, and each
    // DistributedCallOp met by the walk opens the next.
    unsigned call;
    // The producers of the step's operands (a kernel's operands, a
    // collective's input object, the values main returns), deduplicated and
    // in operand order.
    llvm::SmallVector<Producer> inputs;
  };

  // In device order. The last step is `end`, which reads main's returned
  // values, so communication into the program's results is part of the order.
  llvm::SmallVector<Step> steps;

  // Fails, with an error emitted, when main is missing or not yet a
  // distributed function, or where PreparedProgram::build does (no unique mesh
  // or backend, or a call cycle).
  static FailureOr<ProgramOrder> build(ModuleOp module);
};

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSEVENTS_H
