#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "llvm/Support/raw_ostream.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Legality.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/UnitPlan.h"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_PRINTEXPLOREPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

constexpr StringLiteral kAssignmentAttrName = "distributed.term_assignment";

struct PrintExplorePass : public impl::PrintExplorePassBase<PrintExplorePass> {
  using PrintExplorePassBase::PrintExplorePassBase;

  void runOnOperation() override {
    // The op to describe and its assignment: a derivation unit's body op at
    // its kernel's contract, or an op carrying the assignment itself.
    std::vector<std::pair<Operation *, TermAssignment>> subjects;
    bool ok = true;
    getOperation()->walk([&](Operation *op) {
      if (auto kernel = dyn_cast<DistributedKernelOp>(op)) {
        if (!kernel->hasAttr(kDerivationUnitAttrName))
          return;
        FailureOr<KernelReading> reading = meshFromKernel(kernel);
        Operation *body = &kernel.getBody().front().front();
        FailureOr<TermAssignment> contract =
            succeeded(reading) ? assignmentFromIR(body, *reading)
                               : FailureOr<TermAssignment>(failure());
        if (failed(contract)) {
          ok = false;
          return;
        }
        subjects.emplace_back(body, std::move(*contract));
        return;
      }
      auto attribute =
          dyn_cast_or_null<DictionaryAttr>(op->getAttr(kAssignmentAttrName));
      if (!attribute)
        return;
      FailureOr<TermAssignment> assignment = parseTermAssignment(op, attribute);
      if (failed(assignment)) {
        ok = false;
        return;
      }
      subjects.emplace_back(op, std::move(*assignment));
    });
    for (auto &[op, assignment] : subjects)
      ok &= succeeded(printKey(op, refineToPrimeMesh(assignment)));
    if (!ok)
      signalPassFailure();
  }

  LogicalResult printKey(Operation *op, const TermAssignment &contract) {
    FailureOr<TypedDescription> described = describe(op);
    if (failed(described))
      return failure();
    DerivationCache::Access derivation =
        getDerivationCache(&getContext()).use();
    auto [key, axisMap] = derivation.expander.intern(*described);
    FailureOr<ExploreKey> explore = exploreKeyOfContract(
        op, described->description, key, axisMap, contract);
    if (failed(explore))
      return failure();
    FailureOr<bool> admitted =
        getLegality(&getContext())
            .admits(derivation, key, explore->in, explore->out, op->getLoc());
    if (failed(admitted))
      return failure();
    SmallVector<MeshBinding> bindings =
        samples(*explore, getPhysicalAxes(getAssignmentMesh(op, contract)));

    std::string text;
    llvm::raw_string_ostream os(text);
    os << "explore key of ";
    derivation.expander.key(key).print(os);
    if (explore->numMeshDigits() != 0)
      os << "\n";
    explore->print(os);
    os << "\nlegality: " << (*admitted ? "admitted" : "not admitted");
    os << "\nsamples " << bindings.size();
    for (auto [index, binding] : llvm::enumerate(bindings)) {
      os << "\n  sample " << index << ": axes [";
      llvm::interleave(
          binding, os, [&](size_t axis) { os << axis; }, " ");
      os << "]";
    }
    op->emitRemark() << text;
    return success();
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
