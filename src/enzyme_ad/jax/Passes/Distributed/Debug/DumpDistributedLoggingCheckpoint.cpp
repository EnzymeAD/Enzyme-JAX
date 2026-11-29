#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_DUMPDISTRIBUTEDLOGGINGCHECKPOINTPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

struct DumpDistributedLoggingCheckpointPass
    : public impl::DumpDistributedLoggingCheckpointPassBase<
          DumpDistributedLoggingCheckpointPass> {
  using DumpDistributedLoggingCheckpointPassBase::
      DumpDistributedLoggingCheckpointPassBase;

  void runOnOperation() override {
    ModuleOp moduleOp = getOperation();

    // Logging needs the log root plus a candidate identity:
    // - distributed.logging_root: set by --set-distributed-logging.
    // - distributed.logging_candidate_uid: set by SearchStrategies.cpp on the
    //   original module once the winner's decisions are applied in place, so
    //   the winner's lowering writes under Candidates/<uid>/ir.
    //
    // A module with the root but no identity is not a candidate's lowering, so
    // it is a no-op, the same as logging being off. Preserving all analyses
    // lets the pass manager skip re-verifying the unchanged module.
    auto loggingRoot =
        moduleOp->getAttrOfType<StringAttr>("distributed.logging_root");
    auto candidateUid = moduleOp->getAttrOfType<IntegerAttr>(
        "distributed.logging_candidate_uid");
    if (!loggingRoot || !candidateUid) {
      markAllAnalysesPreserved();
      return;
    }

    llvm::SmallString<128> irDir(loggingRoot.getValue());
    llvm::sys::path::append(irDir, "Candidates",
                            llvm::Twine(candidateUid.getInt()), "ir");
    if (auto ec = llvm::sys::fs::create_directories(irDir)) {
      moduleOp.emitError()
          << "dump-distributed-logging-checkpoint: failed to create '" << irDir
          << "': " << ec.message();
      return signalPassFailure();
    }

    llvm::SmallString<128> irPath(irDir);
    llvm::sys::path::append(irPath, checkpointName.getValue() + ".mlir");
    // Only one writer ever produces a given
    // Candidates/<uid>/ir/<checkpoint-name>.mlir, so a plain
    // overwrite is enough; no tmp-then-rename as in writeJsonAtomically.
    std::error_code ec;
    llvm::raw_fd_ostream os(irPath, ec, llvm::sys::fs::OF_None);
    if (ec) {
      moduleOp.emitError()
          << "dump-distributed-logging-checkpoint: failed to open '" << irPath
          << "' for writing: " << ec.message();
      return signalPassFailure();
    }
    moduleOp.print(os);
    os << "\n";

    if (countCollectivesAs.empty())
      return;

    // Counts a collective at either level of the pipeline: an abstract
    // distributed.Collective before lowering, or one of the stablehlo
    // primitives distributed-lower-collectives emits for it afterward. A
    // collective decomposes into one or more primitives, so the count can grow
    // across lowering; it is zero only when nothing communicates.
    int64_t numCollectives = 0;
    moduleOp.walk([&](Operation *op) {
      if (isa<DistributedCollectiveOp, stablehlo::AllReduceOp,
              stablehlo::ReduceScatterOp, stablehlo::AllGatherOp,
              stablehlo::AllToAllOp, stablehlo::CollectivePermuteOp>(op))
        ++numCollectives;
    });
    Builder builder(moduleOp.getContext());
    moduleOp->setAttr(countCollectivesAs.getValue(),
                      builder.getI64IntegerAttr(numCollectives));
  }
};

} // namespace
} // namespace mlir::enzyme::distributed
