#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "llvm/Support/raw_ostream.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_PRINTOPASSIGNMENTSPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

struct PrintOpAssignmentsPass
    : public impl::PrintOpAssignmentsPassBase<PrintOpAssignmentsPass> {
  using PrintOpAssignmentsPassBase::PrintOpAssignmentsPassBase;

  // Reports `assignment` on `op` as a remark, after checking that
  // parseTermAssignment reads the printed form back unchanged. Returns false,
  // after emitting an error, if that reading fails.
  bool report(Operation *op, StringRef label, const TermAssignment &assignment,
              StringRef suffix = "") {
    DictionaryAttr printed = printTermAssignment(op->getContext(), assignment);
    FailureOr<TermAssignment> parsed = parseTermAssignment(op, printed);
    if (failed(parsed))
      return false;
    assert(sameTermAssignment(assignment, *parsed) &&
           "printTermAssignment and parseTermAssignment must be inverses");
    op->emitRemark() << label << " " << printed << suffix;
    return true;
  }

  bool reportKernel(DistributedKernelOp kernel) {
    FailureOr<KernelReading> reading = meshFromKernel(kernel);
    if (failed(reading))
      return false;
    FailureOr<TermAssignment> assignment = assignmentFromIR(kernel, *reading);
    if (failed(assignment) || !report(kernel, "kernel assignment", *assignment))
      return false;
    // RefinePartitioningSlots annotates ops nested in the body's regions too.
    bool ok = true;
    kernel.getBody().walk([&](Operation *op) {
      if (!ok || !op->hasAttr("distributed.argument_shardings"))
        return;
      assignment = assignmentFromIR(op, *reading);
      ok = succeeded(assignment) && report(op, "assignment", *assignment);
    });
    return ok;
  }

  bool reportCollective(DistributedCollectiveOp collective) {
    FailureOr<CollectiveLayouts> layouts = collectiveLayouts(collective);
    if (failed(layouts))
      return false;
    TermAssignment assignment{
        layouts->mesh, {layouts->input}, {layouts->output}};
    std::string reduced;
    llvm::raw_string_ostream os(reduced);
    os << " reduced [";
    llvm::interleaveComma(layouts->reducedDigits, os);
    os << "]";
    return report(collective, "collective assignment", assignment, reduced);
  }

  void runOnOperation() override {
    bool ok = true;
    getOperation()->walk([&](Operation *op) {
      if (auto kernel = dyn_cast<DistributedKernelOp>(op))
        ok &= reportKernel(kernel);
      else if (auto collective = dyn_cast<DistributedCollectiveOp>(op))
        ok &= reportCollective(collective);
    });
    if (!ok)
      signalPassFailure();
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
