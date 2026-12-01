#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/raw_ostream.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/ChunkAxis.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ChunkClasses.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"
#include "src/enzyme_ad/jax/Passes/Distributed/PricingFaults.h"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_PRINTKERNELCOSTSPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

constexpr StringLiteral kKernelChunkAttrName = "distributed.kernel_chunk";

// A kernel's reading and mesh copy for one chunk (ChunkAxis.h), from the
// `distributed.kernel_chunk = {slot = s, factor = f}` attribute on it: the
// chunk digit is factor `f` (major-first) of slot `s`, a device-local factor,
// and the chunk count is its extent.
struct KernelChunk {
  KernelReading reading;
  OwningOpRef<PhysicalMeshOp> mesh;
};

FailureOr<KernelChunk> readKernelChunk(DistributedKernelOp kernel,
                                       Attribute attribute,
                                       const KernelReading &reading,
                                       PhysicalMeshOp mesh) {
  if (kernel->hasAttr(kDerivationUnitAttrName))
    return kernel.emitError() << "a derivation unit is chunked by its terms, "
                                 "not as a kernel";
  auto dictionary = dyn_cast<DictionaryAttr>(attribute);
  auto slot = dictionary ? dictionary.getAs<IntegerAttr>("slot") : nullptr;
  auto factor = dictionary ? dictionary.getAs<IntegerAttr>("factor") : nullptr;
  if (!slot || !factor)
    return kernel.emitError() << kKernelChunkAttrName
                              << " must be a dictionary with integer `slot` "
                                 "and `factor`";
  if (slot.getInt() < 0 || slot.getInt() >= (int64_t)reading.slots.size() ||
      factor.getInt() < 0 ||
      factor.getInt() >= (int64_t)reading.slots[slot.getInt()].size())
    return kernel.emitError()
           << "the chunk names factor " << factor.getInt() << " of slot "
           << slot.getInt() << ", which the kernel doesn't have";
  const SlotFactor &chunked = reading.slots[slot.getInt()][factor.getInt()];
  if (chunked.kind != SlotFactor::Kind::DeviceLocal || chunked.extent < 2)
    return kernel.emitError()
           << "the chunk's factor must be device-local, of extent at least 2";
  FailureOr<OwningOpRef<PhysicalMeshOp>> copy =
      withChunkAxis(mesh, chunked.extent);
  if (failed(copy))
    return failure();
  KernelReading onChunkAxis =
      readingOnChunkAxis(reading, slot.getInt(), factor.getInt(), **copy);
  if (std::optional<std::string> rejection =
          lns::kernelChunkRejection(reading, onChunkAxis))
    return kernel.emitError() << "the chunk is not independent: " << *rejection;
  return KernelChunk{std::move(onChunkAxis), std::move(*copy)};
}

// How the cost remark names a unit's plan.
std::string planText(const CostCache::UnitEntry &unit) {
  switch (unit.source) {
  case CostCache::UnitEntry::Source::Fixed:
    return " plan fixed";
  case CostCache::UnitEntry::Source::Sparse:
    return " plan sparse " + *unit.segmentPlan;
  }
  llvm_unreachable("unknown unit plan source");
}

struct PrintKernelCostsPass
    : public impl::PrintKernelCostsPassBase<PrintKernelCostsPass> {
  using PrintKernelCostsPassBase::PrintKernelCostsPassBase;

  void runOnOperation() override {
    std::optional<UnitPlans> source = parseUnitPlans(unitPlans);
    if (!source) {
      getOperation().emitError()
          << "unknown unit-plans '" << unitPlans << "' (known: fixed, sparse)";
      return signalPassFailure();
    }
    // Solve mode: no archive.
    SparseUnitOptions sparse{unitBudgetDoublings};
    std::optional<std::string> optionsError =
        *source == UnitPlans::Sparse ? sparseUnitOptionsError(sparse)
                                     : std::nullopt;
    if (optionsError) {
      getOperation().emitError() << *optionsError;
      return signalPassFailure();
    }
    if (!forcePricingFault.empty() && (forcePricingFault != "sparse-reprice" ||
                                       *source != UnitPlans::Sparse)) {
      getOperation().emitError()
          << "force-pricing-fault='" << forcePricingFault
          << "': expected 'sparse-reprice', under unit-plans=sparse";
      return signalPassFailure();
    }
    SmallVector<DistributedKernelOp> kernels;
    getOperation()->walk(
        [&](DistributedKernelOp kernel) { kernels.push_back(kernel); });
    if (kernels.empty())
      return;
    FailureOr<CostSetup> setup = resolveCostSetup(getOperation());
    if (failed(setup))
      return signalPassFailure();

    KernelCostQuery query(*setup, dumpKernelModulesTo, *source, checkUnitPrices,
                          sparse);
    // The setup's fault record outlives the pass, so the forced check is
    // cleared on the way out.
    std::shared_ptr<PricingFaults> faults;
    if (!forcePricingFault.empty()) {
      faults = getPricingFaults(*setup);
      faults->setForcedFault(PricingCheck::SparseReprice);
    }
    llvm::scope_exit unforce([&] {
      if (faults)
        faults->setForcedFault(std::nullopt);
    });
    bool ok = true;
    for (DistributedKernelOp kernel : kernels) {
      FailureOr<KernelReading> reading = meshFromKernel(kernel);
      if (failed(reading)) {
        ok = false;
        continue;
      }
      std::optional<KernelChunk> chunk;
      if (Attribute attribute = kernel->getAttr(kKernelChunkAttrName)) {
        FailureOr<KernelChunk> read =
            readKernelChunk(kernel, attribute, *reading, setup->mesh);
        if (failed(read)) {
          ok = false;
          continue;
        }
        chunk = std::move(*read);
        *reading = chunk->reading;
      }
      KernelCost cost = query.price(kernel, *reading, /*fingerprint=*/nullptr,
                                    chunk ? *chunk->mesh : PhysicalMeshOp());
      ++(cost.cached ? numKernelQueryHits : numKernelQueryMisses);
      if (!cost.latency) {
        kernel.emitError() << "kernel can't be priced: " << cost.rejection;
        ok = false;
        continue;
      }
      kernel.emitRemark() << "kernel cost "
                          << llvm::formatv("{0:f3}", *cost.latency).str()
                          << " slots " << canonicalSlots(*reading)
                          << (cost.unit ? planText(*cost.unit) : "")
                          << (cost.cached ? " cached" : "");
    }
    if (!ok)
      signalPassFailure();
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
