#include "src/enzyme_ad/jax/Passes/Distributed/CheckParts.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/CollectiveDecomposer.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/CostBackend.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/MeshCostMetadata.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ApplyDecisions.h"

#include "mlir/IR/Diagnostics.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

#include <cassert>
#include <limits>

namespace mlir::enzyme::distributed {

namespace {

// The prices of a lowered candidate's parts: kernels from the
// distributed.latency each op carries, collectives from planCollective.
struct LoweredSums {
  double kernels = 0;
  int64_t collectives = 0;
};

// The mesh a lowered candidate's collectives are planned on.
struct LoweredMesh {
  SmallVector<PhysicalCommAxisType> axisTypes;
  MeshCostParams params;
};

// Adds the prices of the ops in `block` to `sums`, entering each call's callee
// once per call, as a call path runs it. An op carrying distributed.latency is
// one priced unit (an annotated call is not entered); an abstract collective
// is planned and its steps' isolated durations summed. Returns why the block
// can't be priced, empty on success.
std::string sumLoweredBlock(Block &block, const LoweredMesh &mesh,
                            LoweredSums &sums) {
  for (Operation &op : block) {
    if (auto collective = dyn_cast<DistributedCollectiveOp>(op)) {
      std::string failureReason;
      std::optional<CollectivePlan> plan = planCollective(
          collective, mesh.axisTypes, mesh.params, failureReason);
      if (!plan)
        return "a collective of the lowered candidate can't be planned (" +
               failureReason + ")";
      sums.collectives += plan->totalDuration();
    } else if (std::optional<double> latency = getLatency(&op)) {
      sums.kernels += *latency;
    } else if (auto call = dyn_cast<CallOpInterface>(op)) {
      auto callee =
          dyn_cast_or_null<FunctionOpInterface>(call.resolveCallable());
      if (!callee || !callee.getCallableRegion() ||
          !callee.getCallableRegion()->hasOneBlock())
        return "a call of the lowered candidate has no single-block callee";
      std::string failure =
          sumLoweredBlock(callee.getCallableRegion()->front(), mesh, sums);
      if (!failure.empty())
        return failure;
    }
  }
  return "";
}

// Adds the prices of the parts of `lowered`, reached from its main function,
// to `sums`. Returns why they can't be priced, empty on success. `lowered` is
// a candidate lowered up to but not through collective lowering
// (cloneAndApplyDecisions).
//
// The walk covers the top-level ops of main and of the functions it calls.
// PreparedProgram::build (the leaf's reading) also counts module-scope and
// nested ops, so those appear as a delta in the check-parts remark.
std::string sumLoweredModule(ModuleOp lowered, LoweredSums &sums) {
  FailureOr<PhysicalMeshOp> physicalMesh = findUniquePhysicalMesh(lowered);
  assert(succeeded(physicalMesh) && "the search pipeline keeps the mesh");
  LoweredMesh mesh{getPhysicalAxes(*physicalMesh),
                   meshCostParamsFromPhysicalMesh(*physicalMesh)};
  auto main = lowered.lookupSymbol<FunctionOpInterface>(kEntryFunctionName);
  assert(main && "the search pipeline keeps the entry function");
  return sumLoweredBlock(main.getFunctionBody().front(), mesh, sums);
}

// What differs between `parts` and the parts read from the candidate's IR
// with its decisions applied and its units manifested (PartsCheckOutcome).
PartsCheckOutcome compareWithBoundParts(ModuleOp originalModule,
                                        const AxisDecisions &decisions,
                                        std::shared_ptr<const void> keepAlive,
                                        const LeafParts &parts,
                                        KernelCostQuery &query,
                                        const PartsCheckOptions &options) {
  OwningOpRef<ModuleOp> bound;
  std::string bindErrors;
  {
    ErrorCollector errors(originalModule.getContext(),
                          "applying the decisions to a clone or manifesting "
                          "its units failed");
    bound = cloneAndBindDecisions(originalModule, decisions,
                                  std::move(keepAlive), options.disableVerifier,
                                  options.units, /*manifestUnits=*/true);
    bindErrors = errors.str();
  }
  if (!bound) {
    if (llvm::StringRef(bindErrors).contains("not yet implemented"))
      return {"", bindErrors};
    return {bindErrors, std::nullopt};
  }
  ErrorCollector errors(originalModule.getContext(),
                        "the bound program's parts can't be read");
  FailureOr<PreparedProgram> boundProgram = PreparedProgram::build(*bound);
  if (failed(boundProgram))
    return {errors.str(), std::nullopt};
  FailureOr<LeafParts> boundParts =
      leafParts(*boundProgram, query, readSlotFactors);
  if (failed(boundParts))
    return {errors.str(), std::nullopt};
  return {llvm::join(describePartsMismatch(parts, *boundParts), "; "),
          std::nullopt};
}

// Lowers the candidate by the winner's pipeline, up to collective lowering,
// and sums the prices of its kernels and collectives into `sums`. Returns why
// it can't, empty on success.
std::string sumLoweredParts(ModuleOp originalModule,
                            const AxisDecisions &decisions,
                            std::shared_ptr<const void> keepAlive,
                            const PartsCheckOptions &options,
                            LoweredSums &sums) {
  bool pipelineOk;
  OwningOpRef<ModuleOp> lowered = cloneAndApplyDecisions(
      originalModule, decisions, std::move(keepAlive), options.disableVerifier,
      options.units, pipelineOk, /*lowerCollectives=*/false);
  if (!pipelineOk)
    return "the winner's lowering of the candidate failed";
  return sumLoweredModule(*lowered, sums);
}

// Remarks how the leaf's cost differs from the sums of the candidate lowered
// by the winner's pipeline. The difference is informational: the lowering
// legitimately changes the program the leaf prices.
// - FuseCollectives and MergeAdjacentTrivialKernels, which the leaf's cost
//   doesn't model, and sinking a kernel's boundary chain into its consumer.
// - The leaf prices a term's fused transposes free (getFusedTransposes) and
//   the lowered kernels don't, so the lowered kernel sum is the larger by
//   them.
void remarkLoweredSums(ModuleOp originalModule, uint64_t uid,
                       const LeafCost &leaf, const LoweredSums &sums) {
  auto scientific = [](double value) {
    std::string text;
    llvm::raw_string_ostream(text) << llvm::format("%.6e", value);
    return text;
  };
  mlir::emitRemark(originalModule.getLoc())
      << "distributed-search-strategies: check-parts lowered sums for "
         "search candidate uid="
      << uid << ": kernels: leaf " << scientific(leaf.kernels) << ", lowered "
      << scientific(sums.kernels) << ", delta "
      << scientific(sums.kernels - leaf.kernels) << "; collectives: leaf "
      << scientific(leaf.collectives) << ", lowered " << sums.collectives
      << ", delta " << sums.collectives - leaf.collectives;
}

} // namespace

std::optional<size_t> parsePartsToCheck(llvm::StringRef text) {
  if (text.empty())
    return 0;
  if (text == "all")
    return std::numeric_limits<size_t>::max();
  size_t count;
  if (text.getAsInteger(10, count))
    return std::nullopt;
  return count;
}

PartsCheckOutcome
checkCandidateParts(ModuleOp originalModule, const AxisDecisions &decisions,
                    std::shared_ptr<const void> keepAlive,
                    const LeafParts &parts, KernelCostQuery &query,
                    const PartsCheckOptions &options, uint64_t uid) {
  PartsCheckOutcome outcome = compareWithBoundParts(
      originalModule, decisions, keepAlive, parts, query, options);
  if (!outcome.mismatch.empty() || outcome.unchecked)
    return outcome;
  LoweredSums sums;
  outcome.mismatch = sumLoweredParts(originalModule, decisions,
                                     std::move(keepAlive), options, sums);
  if (outcome.mismatch.empty())
    remarkLoweredSums(originalModule, uid, sumLeafCost(parts), sums);
  return outcome;
}

} // namespace mlir::enzyme::distributed
