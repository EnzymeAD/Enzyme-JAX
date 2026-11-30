#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/LoweredCommunication.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/MeshCostMetadata.h"
#include "src/enzyme_ad/jax/Passes/Distributed/HloCollectiveDecoding.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_PRINTHLOCOLLECTIVESPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

// The primitive kind a lowered StableHLO collective of `kind` runs: the
// lowering emits each plan step as one op of its own kind.
std::optional<PrimitiveKind> stepKindOf(StringRef kind) {
  return llvm::StringSwitch<std::optional<PrimitiveKind>>(kind)
      .Case("all_reduce", PrimitiveKind::AllReduce)
      .Case("reduce_scatter", PrimitiveKind::ReduceScatter)
      .Case("all_gather", PrimitiveKind::AllGather)
      .Case("all_to_all", PrimitiveKind::AllToAll)
      .Default(std::nullopt);
}

std::string describe(const DecodedCommunication &decoded) {
  std::string text;
  llvm::raw_string_ostream os(text);
  os << decoded.kind << " groups " << decoded.groups.size() << " digits [";
  llvm::interleaveComma(decoded.digits, os, [&](const MeshDigit &digit) {
    os << "(" << digit.axis << ", " << digit.stride << ", " << digit.extent
       << ")";
  });
  os << "]" << (decoded.irregular ? " irregular" : "") << " bytes "
     << decoded.bytes << " latency " << decoded.latency << " steps [";
  llvm::interleaveComma(decoded.steps, os, [&](const PrimitiveStep &step) {
    os << toString(step.kind);
    for (const StepAtom &atom : step.atoms)
      os << " axis" << atom.axis << ".x" << atom.extent;
    os << " " << step.isolatedDuration();
  });
  os << "]";
  return text;
}

struct PrintHloCollectivesPass
    : public impl::PrintHloCollectivesPassBase<PrintHloCollectivesPass> {
  using PrintHloCollectivesPassBase::PrintHloCollectivesPassBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    FailureOr<CostSetup> setup = resolveCostSetup(module);
    if (failed(setup))
      return signalPassFailure(); // Diagnostic already emitted.
    MeshCostParams params = meshCostParamsFromPhysicalMesh(setup->mesh);

    size_t permutes = 0, collectives = 0;
    WalkResult walk = module.walk([&](Operation *op) {
      if (!isHloCommunication(op))
        return WalkResult::advance();
      FailureOr<DecodedCommunication> decoded =
          decodeHloCommunication(op, setup->mesh, params);
      if (failed(decoded))
        return WalkResult::interrupt();
      if (!checkSummaries) {
        // At the location alone: emitting on the op would print it, and
        // printing verifies it, per remark.
        emitRemark(op->getLoc()) << describe(*decoded);
        return WalkResult::advance();
      }
      if (decoded->summary) {
        std::optional<CommunicationSummary> declared =
            readCommunicationSummary(op);
        if (!declared)
          return WalkResult::advance();
        int64_t expected =
            priceCommunication(*declared, params).isolatedDuration();
        if (expected != decoded->latency) {
          op->emitError() << "check-summaries: the permute decodes to "
                          << decoded->latency << " ns, its summary to "
                          << expected << " ns";
          return WalkResult::interrupt();
        }
        ++permutes;
        return WalkResult::advance();
      }
      std::optional<PrimitiveKind> kind = stepKindOf(decoded->kind);
      bool oneStep = decoded->steps.size() == 1 &&
                     decoded->steps.front().kind == kind && !decoded->irregular;
      bool oneAxis =
          oneStep && llvm::all_equal(llvm::map_range(
                         decoded->steps.front().atoms,
                         [](const StepAtom &atom) { return atom.axis; }));
      if (!oneAxis) {
        op->emitError() << "check-summaries: a lowered collective decodes to "
                           "something other than one step of its kind on one "
                           "axis: "
                        << describe(*decoded);
        return WalkResult::interrupt();
      }
      ++collectives;
      return WalkResult::advance();
    });
    if (walk.wasInterrupted())
      return signalPassFailure();
    if (checkSummaries)
      module.emitRemark() << "check-summaries: " << permutes
                          << " permutes agree with their summaries, "
                          << collectives
                          << " collectives decode to one step of their kind";
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
