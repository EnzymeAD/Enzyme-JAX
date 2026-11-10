#include "mlir/Parser/Parser.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"

#include <optional>
#include <string>

#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_ANNOTATEKERNELLATENCYPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

// Writes `kernelModule`, the simplified module buildKernelBodyModule built
// from `kernelOp`, under `directory`.
//
// This pass runs once per search candidate (it sits at the end of
// buildDistributedSearchLoweringPipeline's kernel cleanup), so a naming
// scheme keyed only on a per-invocation kernel index would collide and
// overwrite dumps across candidates, across sibling kernels in the same
// walk, and across separate enzymexlamlir-opt runs sharing a directory.
// createUniqueFile sidesteps all of that with an atomically-created,
// randomly-suffixed name; nothing here needs to map a dump back to the
// candidate or kernel that produced it.
static LogicalResult dumpKernelModule(DistributedKernelOp kernelOp,
                                      ModuleOp kernelModule,
                                      StringRef directory) {
  if (auto ec = llvm::sys::fs::create_directories(directory)) {
    return kernelOp.emitError() << "failed to create kernel dump directory '"
                                << directory << "': " << ec.message();
  }

  SmallString<128> model(directory);
  llvm::sys::path::append(model, "kernel-%%%%%%.mlir");

  int fd;
  SmallString<128> path;
  if (auto ec = llvm::sys::fs::createUniqueFile(model, fd, path)) {
    return kernelOp.emitError()
           << "failed to create a unique kernel dump file under '" << directory
           << "': " << ec.message();
  }
  llvm::raw_fd_ostream os(fd, /*shouldClose=*/true);
  kernelModule.print(os);
  os << "\n";
  return success();
}

// Gives `annotated`, parsed from the cache, the locations of `simplified`,
// the module it was looked up with. The two walk as the same op sequence
// whenever the backend only attached attributes; when it restructured
// @kernel instead (grouping ops into calls), every op takes `fallback`, the
// kernel's own location.
void restoreLocations(ModuleOp annotated, ModuleOp simplified,
                      Location fallback) {
  SmallVector<Operation *> from, to;
  simplified.walk([&](Operation *op) { from.push_back(op); });
  annotated.walk([&](Operation *op) { to.push_back(op); });
  bool aligned =
      from.size() == to.size() &&
      llvm::all_of(llvm::zip(from, to), [](auto pair) {
        return std::get<0>(pair)->getName() == std::get<1>(pair)->getName();
      });
  for (auto [index, op] : llvm::enumerate(to))
    op->setLoc(aligned ? from[index]->getLoc() : fallback);
}

struct AnnotateKernelLatencyPass
    : public impl::AnnotateKernelLatencyPassBase<AnnotateKernelLatencyPass> {
  using AnnotateKernelLatencyPassBase::AnnotateKernelLatencyPassBase;

  void runOnOperation() override {
    SmallVector<DistributedKernelOp> kernels;
    getOperation()->walk(
        [&](DistributedKernelOp kernel) { kernels.push_back(kernel); });
    // Nothing is costed without a kernel, so a kernel-free module needs no
    // mesh and no backend.
    if (kernels.empty())
      return;

    // The mesh is user input, so an unregistered device_target is diagnosed
    // here rather than asserted.
    FailureOr<CostSetup> setup = resolveCostSetup(getOperation());
    if (failed(setup))
      return signalPassFailure(); // Diagnostic already emitted.

    KernelModuleSimplifier simplify(&getContext());

    for (DistributedKernelOp kernel : kernels)
      if (failed(annotateKernel(kernel, *setup, simplify)))
        return signalPassFailure();
  }

private:
  // Builds `kernel`'s standalone module and simplifies it, takes the
  // annotated module from the cache or has the backend annotate it, and splices
  // the result back into `kernel`.
  LogicalResult annotateKernel(DistributedKernelOp kernel,
                               const CostSetup &setup,
                               KernelModuleSimplifier &simplify) {
    FailureOr<ModuleOp> built = buildKernelBodyModule(kernel);
    if (failed(built))
      return failure(); // buildKernelBodyModule already emitted a diagnostic.
    OwningOpRef<ModuleOp> kernelModule(*built);
    if (failed(simplify(*kernelModule)))
      return failure(); // The failing pass already emitted a diagnostic.

    if (!dumpKernelModulesTo.empty() &&
        failed(dumpKernelModule(kernel, *kernelModule, dumpKernelModulesTo)))
      return failure();

    CostCache &cache = getCostCache(&getContext());
    std::string key =
        kernelTextKey(*setup.backend, setup.target, *kernelModule);
    if (std::optional<CostCache::AnnotatedKernel> cached =
            cache.lookupAnnotated(key)) {
      OwningOpRef<ModuleOp> annotated = parseSourceString<ModuleOp>(
          cached->moduleText, ParserConfig(&getContext()));
      assert(annotated && "a cached kernel module was printed from valid IR");
      restoreLocations(*annotated, *kernelModule, kernel.getLoc());
      return spliceKernelBodyModule(kernel, *annotated);
    }

    if (failed(annotateAndCache(cache, key, *setup.backend, setup.target,
                                *kernelModule)))
      return failure();
    ++numBackendAnnotateCalls;

    return spliceKernelBodyModule(kernel, *kernelModule);
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
