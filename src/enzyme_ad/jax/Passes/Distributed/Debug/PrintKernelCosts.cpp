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
// and the chunk count is its extent. With `extents = array<i64: ...>` as well,
// the count is their product, and the chunk takes the digits that count
// reaches on output 0's tile from that factor on (chunkDigitsFrom), each a
// factor of a slot.
struct KernelChunk {
  KernelReading reading;
  OwningOpRef<PhysicalMeshOp> mesh;
};

// The slot factors a chunk of `count` takes on output 0 of `kernel`, from
// `start` on, or failure with an error on `kernel`.
FailureOr<SmallVector<KernelSlotFactor>>
readChunkFactors(DistributedKernelOp kernel, const KernelReading &reading,
                 KernelSlotFactor start, int64_t count) {
  auto shardings = kernel.getOutputShardings().getShardings();
  std::optional<DigitPlace> place;
  if (!shardings.empty())
    place = getFactorDigit(reading, shardings.front(), start);
  if (!place)
    return kernel.emitError() << "with `extents`, the chunk's factor must be "
                                 "a digit of output 0, where its digits are "
                                 "read";
  IndexedTensorShardingAttr sharding = shardings.front();
  FailureOr<TermAssignment> boundary = assignmentFromIR(kernel, reading);
  assert(succeeded(boundary) && "a kernel whose reading was built reads");
  std::variant<SmallVector<ChunkDigit>, std::string> digits =
      chunkDigitsFrom(boundary->outputs.front(), *place, count);
  if (auto *reason = std::get_if<std::string>(&digits))
    return kernel.emitError() << "the chunk doesn't reach " << count
                              << " chunks on output 0: " << *reason;
  SmallVector<KernelSlotFactor> factors;
  for (const ChunkDigit &digit : std::get<SmallVector<ChunkDigit>>(digits)) {
    std::optional<KernelSlotFactor> factor =
        getDigitFactor(reading, sharding, digit.place);
    if (!factor)
      return kernel.emitError()
             << "the chunk reaches a dimension's remainder on output 0, "
                "which no slot of the kernel holds";
    factors.push_back(*factor);
  }
  return factors;
}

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
  // Without `extents`, the chunk is the factor whole.
  Attribute extentsAttr = dictionary.get("extents");
  std::optional<int64_t> extentsCount;
  if (extentsAttr) {
    auto extents = dyn_cast<DenseI64ArrayAttr>(extentsAttr);
    std::variant<int64_t, std::string> count =
        chunkCountOf(extents ? extents.asArrayRef() : ArrayRef<int64_t>());
    if (auto *reason = std::get_if<std::string>(&count))
      return kernel.emitError() << "the chunk's `extents` " << *reason;
    extentsCount = std::get<int64_t>(count);
  }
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
  KernelSlotFactor start{(size_t)slot.getInt(), (size_t)factor.getInt()};
  int64_t count = chunked.extent;
  SmallVector<KernelSlotFactor> factors{start};
  if (extentsCount) {
    count = *extentsCount;
    FailureOr<SmallVector<KernelSlotFactor>> read =
        readChunkFactors(kernel, reading, start, count);
    if (failed(read))
      return failure();
    factors = std::move(*read);
  }
  FailureOr<OwningOpRef<PhysicalMeshOp>> copy = withChunkAxis(mesh, count);
  if (failed(copy))
    return failure();
  KernelReading onChunkAxis = readingOnChunkAxis(reading, factors, **copy);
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
