// The pricing of derivation units: KernelCostQuery::priceUnit, the pricing of
// a plan's terms through their kernels (KernelCostQuery::priceUnitTerm), and
// the scratch lowering of a term and of a term kernel
// (KernelCostQuery::priceTermKernel).

#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Support/DebugStringHelper.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/FormatVariadic.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/ChunkAxis.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/ComputeCost.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationCache.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweredCommunication.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/TermLowering.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/UnitPlan.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ChunkClasses.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"
#include "src/enzyme_ad/jax/Passes/Distributed/PerDeviceLowering.h"
#include "src/enzyme_ad/jax/Passes/Distributed/PricingFaults.h"
#include "src/enzyme_ad/jax/Passes/Distributed/SparseDerivation.h"
#include "src/enzyme_ad/jax/Passes/Distributed/UnitTermKernel.h"

#include <algorithm>
#include <array>
#include <limits>

namespace mlir::enzyme::distributed {

std::string meshStridesKey(const CostSetup &setup) {
  std::string strides = "id strides ";
  for (PhysicalCommAxisType axis : getPhysicalAxes(setup.mesh))
    strides += std::to_string(axis.getIdStride()) + ",";
  return strides;
}

namespace {

// Why `doublings` is out of range for unit-budget-doublings, or none when it is
// in range. The range is tile-doublings': every shift of an int64 tile by it
// stays defined.
std::optional<std::string> budgetDoublingsError(int doublings) {
  if (doublings < -62 || doublings > 62)
    return "unit-budget-doublings " + std::to_string(doublings) +
           " is outside -62 to 62";
  return std::nullopt;
}

} // namespace

std::optional<std::string>
sparseUnitOptionsError(const SparseUnitOptions &options) {
  return budgetDoublingsError(options.budgetDoublings);
}

namespace {

// `unitPlans` as unitCacheKey's text names it.
std::string unitPlansKey(UnitPlans unitPlans, const SparseUnitOptions &sparse) {
  switch (unitPlans) {
  case UnitPlans::Fixed:
    return "fixed";
  case UnitPlans::Sparse:
    return "sparse budget doublings " + std::to_string(sparse.budgetDoublings);
  }
  llvm_unreachable("unknown unit plans");
}

// `archive`'s answer for `unit` within `budget`, the byte budget doubled while
// none fits, which leaves `budget` at the one that found it and counts each
// doubling in `widenings`. Fails, with an error at the unit's op, when a
// budget that holds every boundary tensor with no mask digit held
// (lns::unheldBytes) has no plan: a plan that holds no mask digit fits there,
// so that is a fault.
FailureOr<const lns::ArchiveEntry *> widenedAnswer(lns::SparseArchive &archive,
                                                   const DerivationUnit &unit,
                                                   lns::PathBudget &budget,
                                                   size_t &widenings) {
  assert(*budget.maxBytes > 0 && "a widened budget starts above zero bytes");
  constexpr int64_t most = std::numeric_limits<int64_t>::max();
  int64_t unheld = lns::unheldBytes(unit);
  while (true) {
    FailureOr<const lns::ArchiveEntry *> found = archive.answer(unit, budget);
    if (failed(found) || *found)
      return found;
    if (*budget.maxBytes >= unheld)
      return unit.op->emitError()
             << "the unit has no sparse plan even within a budget of "
             << *budget.maxBytes
             << " bytes per device, where every mask digit can be unheld";
    budget.maxBytes = *budget.maxBytes > most / 2 ? most : *budget.maxBytes * 2;
    ++widenings;
  }
}

// The entry of a sparse unit whose derivation unit getDerivationUnit failed to
// build, with `errors`' text. When the contract is what it can't express
// (`unexpressible`, such as a held digit that straddles two operator axes),
// the unit can't plan at that contract, so it refuses it, as it refuses a
// budget below its tile. An operator with no derivation unit at any contract
// is a plain rejection: a bad part to the search.
CostCache::UnitEntry noDerivationUnit(const ErrorCollector &errors,
                                      bool unexpressible) {
  CostCache::UnitEntry entry;
  entry.source = CostCache::UnitEntry::Source::Sparse;
  entry.refusal = unexpressible ? CostCache::UnitEntry::Refusal::Contract
                                : CostCache::UnitEntry::Refusal::None;
  entry.rejection = errors.str();
  return entry;
}

// The boundary digit of a fixed plan's plan digit `digit` on the unit's input
// (or output) tensor: its dimension there and its stride within it, the
// product of the extents of the plan digits minor to it. A fixed plan's unit
// has one operand, so its output is boundary position 1.
CostCache::UnitEntry::BoundaryDigit
fixedBoundaryDigit(const MaterializedPlan &plan, bool isOutput, size_t digit) {
  for (auto [dimension, digits] :
       llvm::enumerate(plan.boundaryViews[isOutput])) {
    uint64_t stride = 1;
    for (size_t other : llvm::reverse(digits)) {
      if (other == digit)
        return {isOutput ? 1u : 0u, (unsigned)dimension, stride};
      stride *= plan.digitExtents[other];
    }
  }
  llvm_unreachable("a boundary term's digit is a digit of the unit's "
                   "boundary tensor");
}

} // namespace

FailureOr<std::string>
unitCacheKey(DistributedKernelOp unit, const TermAssignment &contract,
             const CostSetup &setup, const MeshCostParams &meshParams,
             UnitPlans unitPlans, const SparseUnitOptions &sparse,
             const std::string *fingerprint) {
  FailureOr<std::string> built = failure();
  if (!fingerprint) {
    built = kernelFingerprint(unit);
    if (failed(built))
      return failure();
    fingerprint = &*built;
  }
  return sha256Hex(
      *fingerprint + "\n" +
      mlir::debugString(printTermAssignment(unit.getContext(), contract)) +
      "\n" + setup.backend->name().str() + "\n" + setup.target.cacheKey() +
      "\n" + meshParamsKey(meshParams) + "\n" + meshStridesKey(setup) +
      "\nunit plans " + unitPlansKey(unitPlans, sparse) +
      "\ndecimation threshold " + std::to_string(getDecimationThreshold(unit)));
}

KernelCost KernelCostQuery::priceUnit(DistributedKernelOp kernel,
                                      const KernelReading &reading,
                                      const KernelFingerprint *fingerprint) {
  assert((!fingerprint || fingerprint->digest || !fingerprint->error.empty()) &&
         "a fingerprint holds a digest or the errors building it raised");
  MLIRContext *context = kernel.getContext();
  CostCache &cache = getCostCache(context);
  ErrorCollector errors(context, "the derivation unit can't be priced");
  auto rejected = [&]() {
    CostCache::UnitEntry entry;
    entry.rejection = errors.str();
    return entry;
  };

  // A unit is a singleton kernel: its body is the one op and the yield.
  Operation *op = &kernel.getBody().front().front();
  FailureOr<TermAssignment> contract = assignmentFromIR(op, reading);
  if (succeeded(contract) && fingerprint && !fingerprint->digest) {
    KernelCost cost{std::nullopt, fingerprint->error, /*cached=*/false};
    cost.unit = CostCache::UnitEntry();
    cost.unit->rejection = fingerprint->error;
    return cost;
  }
  bool searchMode = unitPlans == UnitPlans::Sparse && sparse.archive;
  if (succeeded(contract) && searchMode) {
    // A unit with no derivation unit is rejected, or refused when its
    // contract is the cause (noDerivationUnit). Once it has one, every
    // failure of sparseUnit is a fault of the pricing (sparseUnitOrFault), as
    // is a failed check under `checkUnitPrices`; the search fails on either
    // (PricingFaults::pricingFaults, checkFailure), and the entry is rejected,
    // never cached.
    bool unexpressible = false;
    FailureOr<DerivationUnit> unit =
        getDerivationUnit(op, *contract, &unexpressible);
    FailureOr<CostCache::UnitEntry> priced =
        succeeded(unit) ? sparseUnitOrFault(op, *unit, sparse.archive, errors)
                        : FailureOr<CostCache::UnitEntry>(
                              noDerivationUnit(errors, unexpressible));
    bool checkFailed = succeeded(priced) && checkUnitPrices &&
                       priced->segmentPlan &&
                       failed(checkSparseUnit(op, *contract, *priced));
    if (checkFailed && !firstCheckFailure)
      firstCheckFailure = errors.str();
    CostCache::UnitEntry entry =
        succeeded(priced) && !checkFailed ? std::move(*priced) : rejected();
    KernelCost cost{entry.latency, entry.rejection, /*cached=*/false};
    cost.unit = std::move(entry);
    return cost;
  }
  FailureOr<std::string> key = failure();
  if (succeeded(contract))
    key = unitCacheKey(kernel, *contract, setup, meshParams, unitPlans, sparse,
                       fingerprint ? &*fingerprint->digest : nullptr);
  if (failed(contract) || failed(key)) {
    KernelCost cost{std::nullopt, errors.str(), /*cached=*/false};
    cost.unit = rejected();
    return cost;
  }

  std::optional<CostCache::UnitEntry> entry = cache.lookupUnit(*key);
  bool cached = entry.has_value();
  if (!entry) {
    // A pricing fault met while solving the unit (PricingFaults::pricingFaults)
    // is the pricing's rather than the unit's, so its rejection isn't
    // cached; the setup keeps the fault for the search to fail on.
    size_t faultsBefore = pricingFaultCount();
    FailureOr<CostCache::UnitEntry> planned =
        unitPlans == UnitPlans::Sparse ? solveSparseUnit(op, *contract, errors)
                                       : planUnit(op, *contract);
    entry = succeeded(planned) ? std::move(*planned) : rejected();
    if (pricingFaultCount() == faultsBefore)
      cache.insertUnit(*key, *entry);
  }
  // The check runs on every sparse unit priced in solve mode that has a
  // segment plan, cache hits included. A failure is reported without being
  // cached, since it indicates a bug in the pricing rather than a property of
  // the unit, and is also kept (checkFailure).
  bool checkFailed = false;
  if (checkUnitPrices && entry->segmentPlan &&
      failed(checkSparseUnit(op, *contract, *entry))) {
    checkFailed = true;
    if (!firstCheckFailure)
      firstCheckFailure = errors.str();
  }
  if (checkFailed) {
    CostCache::UnitEntry failedCheck;
    failedCheck.rejection = errors.str();
    KernelCost cost{std::nullopt, failedCheck.rejection, cached};
    cost.unit = std::move(failedCheck);
    return cost;
  }
  KernelCost cost{entry->latency, entry->rejection, cached};
  cost.unit = std::move(*entry);
  return cost;
}

PricingFaults &KernelCostQuery::getFaultSource() {
  if (!faultSource)
    faultSource = getPricingFaults(setup);
  return *faultSource;
}

bool KernelCostQuery::pricingChecked() const {
  return unitPlans == UnitPlans::Sparse;
}

size_t KernelCostQuery::pricingFaultCount() {
  if (!pricingChecked())
    return 0;
  return getFaultSource().pricingFaults().size();
}

void KernelCostQuery::setSparseArchive(lns::SparseArchive &archive) {
  assert(unitPlans == UnitPlans::Sparse && "only sparse units read an archive");
  assert(&archive.getDeriver().getQuery() == this &&
         "the archive's deriver prices at this query's links");
  sparse.archive = &archive;
}

void KernelCostQuery::keepSparseAnswer(DistributedKernelOp kernel,
                                       const KernelReading &reading,
                                       const CostCache::UnitEntry &entry) {
  assert(unitPlans == UnitPlans::Sparse && sparse.archive &&
         "only a search's sparse answers are kept");
  assert(entry.source == CostCache::UnitEntry::Source::Sparse &&
         entry.segmentPlan && "a kept answer has a segment plan");
  // The search priced the unit at this reading, so its contract and
  // fingerprint were built then. The archive isn't part of the key, so a
  // solve-mode query, which has none, reads the entry at the same key.
  Operation *op = &kernel.getBody().front().front();
  FailureOr<TermAssignment> contract = assignmentFromIR(op, reading);
  assert(succeeded(contract) && "a priced unit has a contract");
  FailureOr<std::string> key =
      unitCacheKey(kernel, *contract, setup, meshParams, unitPlans, sparse);
  assert(succeeded(key) && "a priced unit has a fingerprint");
  getCostCache(kernel.getContext()).keepSearchAnswer(*key, entry);
}

FailureOr<CostCache::UnitEntry>
KernelCostQuery::solveSparseUnit(Operation *op, const TermAssignment &contract,
                                 const ErrorCollector &errors) {
  bool unexpressible = false;
  FailureOr<DerivationUnit> unit =
      getDerivationUnit(op, contract, &unexpressible);
  if (failed(unit))
    return noDerivationUnit(errors, unexpressible);
  return sparseUnitOrFault(op, *unit, /*archive=*/nullptr, errors);
}

FailureOr<CostCache::UnitEntry>
KernelCostQuery::sparseUnitOrFault(Operation *op, const DerivationUnit &unit,
                                   lns::SparseArchive *archive,
                                   const ErrorCollector &errors) {
  size_t faultsBefore = pricingFaultCount();
  FailureOr<CostCache::UnitEntry> priced = sparseUnit(op, unit, archive);
  if (failed(priced) && pricingFaultCount() == faultsBefore)
    getFaultSource().notePricingFault(errors.str());
  return priced;
}

FailureOr<CostCache::UnitEntry>
KernelCostQuery::sparseUnit(Operation *op, const DerivationUnit &unit,
                            lns::SparseArchive *archive) {
  CostCache::UnitEntry entry;
  entry.source = CostCache::UnitEntry::Source::Sparse;
  // Below the unit's unreplicated tile no layout fits.
  if (sparse.budgetDoublings < 0) {
    entry.refusal = CostCache::UnitEntry::Refusal::Budget;
    entry.rejection = "the unit's budget of 2^" +
                      std::to_string(sparse.budgetDoublings) +
                      " times its unreplicated tile fits no layout";
    return entry;
  }
  double start = lns::processSeconds();
  llvm::scope_exit countSeconds(
      [&] { sparseStats.seconds += lns::processSeconds() - start; });
  // Solve mode's deriver and archive are the unit's alone, so its first
  // answer reads no ledger or skeleton another unit filled.
  std::unique_ptr<lns::SparseDeriver> ownDeriver;
  std::unique_ptr<lns::SparseArchive> ownArchive;
  if (!archive) {
    ownDeriver = std::make_unique<lns::SparseDeriver>(*this);
    ownArchive = std::make_unique<lns::SparseArchive>(*ownDeriver);
    archive = ownArchive.get();
  }
  lns::PathBudget budget = lns::tileBudget(unit, sparse.budgetDoublings);
  FailureOr<const lns::ArchiveEntry *> answer =
      widenedAnswer(*archive, unit, budget, sparseStats.widenings);
  if (failed(answer)) {
    // A contract no skeleton can cut fails the answer, but it is the unit's
    // refusal, as a budget below its tile is.
    if (std::optional<std::string> refusal =
            archive->getDeriver().refusal(unit)) {
      entry.refusal = CostCache::UnitEntry::Refusal::Contract;
      entry.rejection = std::move(*refusal);
      return entry;
    }
    return failure();
  }
  ++sparseStats.answers;

  // The archived entry keeps the price alone; the terms, with their
  // relayouts' steps and kind terms' pieces, which the rollout times, come
  // from pricing its plan again through the deriver's ledger, which knows
  // every atom.
  lns::SparseDeriver &deriver = archive->getDeriver();
  const Skeleton &skeleton = deriver.skeleton(unit, (*answer)->skeleton);
  SegmentPlan plan = archive->planFor(unit, **answer);
  FailureOr<lns::PricedPlan> priced = deriver.pricer().price(
      unit, skeleton, plan.layouts, budget, lns::PlanDetail::Pieces);
  if (failed(priced))
    return failure();
  std::string planText = formatSegmentPlan(skeleton, plan);
  assert(!priced->refused && "an archived plan is legal within its budget");
  // The re-price prices the archived plan through the same ledger, so a
  // difference is a fault of the pricing.
  if (!lns::pricesAgree(priced->cost, (*answer)->cost) ||
      getFaultSource().forcesFault(PricingCheck::SparseReprice)) {
    std::string message;
    llvm::raw_string_ostream(message)
        << "the unit's sparse plan " << planText << " is archived at "
        << llvm::formatv("{0:f6}", (*answer)->cost) << " but costs "
        << llvm::formatv("{0:f6}", priced->cost) << " term by term";
    return getFaultSource().emitPricingFault(op->getLoc(), std::move(message));
  }
  entry.terms = std::move(priced->terms);
  entry.segmentPlan = std::make_shared<const std::string>(std::move(planText));
  entry.peakReplication = priced->peakReplication;
  entry.peakBytes = priced->peakBytes;
  entry.latency = priced->cost;
  return entry;
}

LogicalResult
KernelCostQuery::checkSparseUnit(Operation *op, const TermAssignment &contract,
                                 const CostCache::UnitEntry &entry) {
  FailureOr<DerivationUnit> unit = getDerivationUnit(op, contract);
  if (failed(unit))
    return failure();
  // The plan was legal within the budget it was found at; the check is of
  // its price, so no budget limits it here. Atoms are keyed positionally, so
  // two atoms the deriver's canonical keys wrongly merged are priced apart.
  FailureOr<lns::PricedPlan> reprice = lns::priceSegmentPlanAfresh(
      *this, *unit, *entry.segmentPlan, lns::PathBudget{},
      lns::AtomKeyOptions::positional());
  if (failed(reprice))
    return failure();
  if (reprice->refused)
    return op->emitError() << "the unit's sparse plan " << *entry.segmentPlan
                           << " is refused when priced afresh: "
                           << reprice->rejection;
  if (!lns::pricesAgree(*entry.latency, reprice->cost))
    return op->emitError() << "the unit's sparse plan " << *entry.segmentPlan
                           << " costs "
                           << llvm::formatv("{0:f6}", *entry.latency) << " but "
                           << llvm::formatv("{0:f6}", reprice->cost)
                           << " priced afresh";
  return success();
}

FailureOr<CostCache::UnitEntry>
KernelCostQuery::planUnit(Operation *op, const TermAssignment &contract) {
  FailureOr<MaterializedPlan> plan = choosePlan(op, contract);
  if (failed(plan))
    return failure();

  CostCache::UnitEntry entry;
  entry.key = plan->plan.key;
  entry.frontierIndex = plan->plan.frontierIndex;
  FailureOr<std::vector<CostCache::UnitEntry::Term>> terms =
      priceTerms(op, *plan);
  if (failed(terms))
    return failure();
  entry.terms = std::move(*terms);
  double total = 0;
  for (const CostCache::UnitEntry::Term &term : entry.terms)
    total += term.latency;
  entry.latency = total;
  return entry;
}

FailureOr<std::vector<CostCache::UnitEntry::Term>>
KernelCostQuery::priceTerms(Operation *op,
                            const MaterializedPlan &materialized) {
  const GrammarRegistry &registry = getGrammarRegistry(op->getContext());
  PlacedPlan placed = placeChain(materialized);
  UnitTerms unitTerms = getUnitTerms(placed);
  std::vector<CostCache::UnitEntry::Term> terms;
  size_t count = materialized.terms.size();
  for (auto [index, kind, assignment, planTerm, unitTerm] :
       llvm::enumerate(materialized.plan.kinds, materialized.plan.assignments,
                       materialized.terms, unitTerms)) {
    CostCache::UnitEntry::Term term{
        kind,
        mlir::debugString(printTermAssignment(op->getContext(), assignment)),
        describeTensorPlacement(assignment.inputs.front()) + " -> " +
            describeTensorPlacement(assignment.outputs.front()),
        0};
    if (isRelayout(kind)) {
      Type elementType = getElementTypes(planTerm).first.front();
      FailureOr<double> latency =
          priceRelayout(assignment.inputs.front(), assignment.outputs.front(),
                        assignment.mesh, elementType, op, &term.steps);
      if (failed(latency))
        return failure();
      term.latency = *latency;
    } else {
      const GrammarKindEntry *kindEntry = registry.lookup(kind);
      assert(kindEntry && "a plan's terms are of registered kinds");
      FailureOr<KernelCost> cost = priceUnitTerm(*unitTerm, assignment);
      if (failed(cost))
        return failure();
      term.latency = *cost->latency;
      term.pieces = std::move(cost->pieces);
      auto cut = termCut(*kindEntry, planTerm, assignment);
      if (failed(cut))
        return failure();
      term.cut = std::move(*cut);
    }
    // A fixed plan is a chain: its first term reads the unit's operand and
    // its last yields the unit's result, so their digits there are the
    // boundary tensors'; every other tensor is the plan's own.
    auto nameOf = [&, index = index](bool isOutput, unsigned,
                                     DigitPlace place) -> lns::TensorDigit {
      size_t digit =
          materialized.termViews[index][isOutput][place.dimension][place.digit];
      if (isOutput ? index + 1 == count : index == 0)
        return fixedBoundaryDigit(materialized, isOutput, digit);
      return CostCache::UnitEntry::InnerDigit{digit};
    };
    std::vector<lns::TermChunkRecord> chunks =
        isRelayout(kind)
            ? lns::recordTermChunks(
                  lns::unmovedLocalChunks(assignment.inputs.front(),
                                          assignment.outputs.front()),
                  nameOf)
            : lns::recordTermChunks(
                  lns::independentTermChunks(*registry.lookup(kind), planTerm,
                                             assignment, setup.mesh),
                  nameOf);
    term.chunks = std::make_shared<const std::vector<lns::TermChunkRecord>>(
        std::move(chunks));
    terms.push_back(std::move(term));
  }
  SmallVector<std::optional<unsigned>> producers{std::nullopt};
  for (unsigned index = 1; index < count; ++index)
    producers.push_back(index - 1);
  lns::nameAcrossStillRelayouts(terms, producers);
  return terms;
}

FailureOr<KernelCost>
KernelCostQuery::priceUnitTerm(const UnitTerm &term,
                               const TermAssignment &assignment) {
  ScratchTermKernel scratch =
      buildScratchTermKernel(setup.mesh, term, assignment);
  // The manifest builds the same kernel and verifies it with its term's kind
  // (the scan family, for one, wants the same batch axes on every position),
  // so no price goes to a kernel the lowering would refuse.
  assert(succeeded(mlir::verify(*scratch.module)) &&
         "a unit term's kernel verifies");
  FailureOr<KernelReading> reading = meshFromKernel(scratch.kernel);
  assert(succeeded(reading) && "slots built from an assignment read back");
  KernelCost cost = price(scratch.kernel, *reading);
  if (!cost.latency) {
    GrammarTermOp op = term.term;
    return op.emitError() << "the " << op.getKind()
                          << " term's kernel can't be priced: "
                          << cost.rejection;
  }
  return cost;
}

KernelCost KernelCostQuery::priceUnitTermChunk(const UnitTerm &term,
                                               const TermAssignment &assignment,
                                               const TermChunk &chunk,
                                               unsigned count) {
  FailureOr<OwningOpRef<PhysicalMeshOp>> chunkMesh =
      withChunkAxis(setup.mesh, count);
  assert(succeeded(chunkMesh) && "the chunk mesh fits the device bound");
  ScratchTermKernel scratch =
      buildScratchTermChunk(**chunkMesh, term, assignment, chunk, count);
  FailureOr<KernelReading> reading = meshFromKernel(scratch.kernel);
  assert(succeeded(reading) && "slots built from an assignment read back");
  return price(scratch.kernel, *reading, /*fingerprint=*/nullptr, **chunkMesh);
}

UnitLayout::UnitLayout() = default;
UnitLayout::UnitLayout(UnitLayout &&) = default;
UnitLayout::~UnitLayout() = default;

const PlacedPlan &UnitLayout::plan() const {
  return fixed ? placedFixed : placed->placed;
}

namespace {

// The element type of `plan`'s tensor node `node`, as a term reading or
// writing it declares it.
Type nodeElementType(const PlacedPlan &plan, unsigned node) {
  for (const PlacedPlan::Term &term : plan.terms)
    for (auto [position, termNode] : llvm::enumerate(term.nodes)) {
      if (termNode != node)
        continue;
      auto [inputs, outputs] = getElementTypes(term.term);
      return position < term.numInputs() ? inputs[position]
                                         : outputs[position - term.numInputs()];
    }
  llvm_unreachable("every tensor node is read or written by a term");
}

} // namespace

std::pair<TermAssignment, Type>
UnitLayout::relayoutAt(unsigned entryTerm) const {
  const PlacedPlan &laidOut = plan();
  unsigned count = laidOut.terms.size();
  // A sparse entry lists the plan's input ends, its terms, then its output
  // ends, as the placed plan lists its ends.
  std::optional<size_t> endIndex;
  if (entryTerm < entryOffset)
    endIndex = entryTerm;
  else if (entryTerm - entryOffset >= count)
    endIndex = entryTerm - count;
  if (endIndex) {
    assert(placed && "only a sparse plan has ends");
    const PlacedPlan::End &end = laidOut.ends[*endIndex];
    const TensorAssignment &from = end.isOutput ? end.held : end.contract;
    const TensorAssignment &to = end.isOutput ? end.contract : end.held;
    return {TermAssignment{laidOut.terms.front().assignment.mesh, {from}, {to}},
            nodeElementType(laidOut, end.node)};
  }
  const PlacedPlan::Term &term = laidOut.terms[entryTerm - entryOffset];
  assert(isRelayout(term.term) && "the term is a relayout");
  return {term.assignment, getElementTypes(term.term).first.front()};
}

UnitLayout layOutUnitAgain(DistributedKernelOp kernel,
                           const KernelReading &reading,
                           const CostCache::UnitEntry &entry) {
  Operation *op = &kernel.getBody().front().front();
  FailureOr<TermAssignment> contract = assignmentFromIR(op, reading);
  assert(succeeded(contract) && "a priced unit's contract reads");
  UnitLayout layout;
  if (entry.source == CostCache::UnitEntry::Source::Fixed) {
    FailureOr<MaterializedPlan> chosen = choosePlan(op, *contract);
    assert(succeeded(chosen) && "a priced unit's fixed plan is chosen again");
    layout.fixed = std::make_unique<MaterializedPlan>(std::move(*chosen));
    layout.placedFixed = placeChain(*layout.fixed);
  } else {
    // As the manifest places the sparse source's plan: a skeleton of the
    // plan's derivation, with no imposed ties, and its layouts placed on it.
    assert(entry.segmentPlan && "a priced sparse unit keeps its plan's text");
    StringRef text = *entry.segmentPlan;
    auto emitError = [&] { return op->emitError(); };
    FailureOr<DerivationUnit> unit = getDerivationUnit(op, *contract);
    assert(succeeded(unit) && "a priced sparse unit has a derivation unit");
    layout.unit = std::make_unique<DerivationUnit>(std::move(*unit));
    FailureOr<SegmentPlan> derivation =
        parseSegmentPlan(text, nullptr, emitError);
    assert(succeeded(derivation) && "a priced plan's text parses");
    FailureOr<Skeleton> skeleton = buildSkeleton(
        *layout.unit, getAssignmentMesh(layout.unit->op, layout.unit->contract),
        derivation->choices);
    assert(succeeded(skeleton) && "a priced plan's skeleton is built again");
    layout.skeleton = std::make_unique<Skeleton>(std::move(*skeleton));
    FailureOr<SegmentPlan> plan =
        parseSegmentPlan(text, layout.skeleton.get(), emitError);
    assert(succeeded(plan) && "a priced plan's text parses on its skeleton");
    FailureOr<PlacedSegmentPlan> placed =
        placeSegmentPlan(*layout.unit, *layout.skeleton, *plan);
    assert(succeeded(placed) && "a priced sparse plan is placed again");
    layout.placed = std::make_unique<PlacedSegmentPlan>(std::move(*placed));
    layout.entryOffset = layout.skeleton->graph.numInputEnds();
  }
  layout.terms = getUnitTerms(layout.plan());
#ifndef NDEBUG
  const PlacedPlan &laidOut = layout.plan();
  // A fixed plan's entry lists its terms alone; a sparse plan's lists its
  // input ends before them and its output ends after.
  if (layout.fixed)
    assert(layout.fixed->plan.key == entry.key &&
           layout.fixed->plan.frontierIndex == entry.frontierIndex &&
           entry.terms.size() == laidOut.terms.size() &&
           "the fixed plan chosen again is the one the unit was priced by");
  else
    assert(entry.terms.size() == laidOut.ends.size() + laidOut.terms.size() &&
           "a sparse entry lists the plan's ends and terms");
  for (auto [index, term] : llvm::enumerate(laidOut.terms)) {
    const CostCache::UnitEntry::Term &priced =
        entry.terms[layout.entryIndex(index)];
    assert(priced.kind == GrammarTermOp(term.term).getKind() &&
           priced.assignment == mlir::debugString(printTermAssignment(
                                    op->getContext(), term.assignment)) &&
           "the plan laid out again is the one the unit was priced by");
  }
#endif
  return layout;
}

FailureOr<double> KernelCostQuery::priceRelayout(
    const TensorAssignment &from, const TensorAssignment &to,
    const TermMesh &termMesh, Type elementType, Operation *op,
    std::shared_ptr<const std::vector<PrimitiveStep>> *steps) {
  FailureOr<std::optional<NormalizedCollective>> form =
      relayoutForm(from, to, termMesh, elementType, op);
  if (failed(form))
    return failure();
  if (!*form)
    return 0.0;
  return priceForm(**form, meshParams, op, steps);
}

FailureOr<std::optional<NormalizedCollective>> KernelCostQuery::relayoutForm(
    const TensorAssignment &from, const TensorAssignment &to,
    const TermMesh &termMesh, Type elementType, Operation *op) {
  return collectiveFromLayouts(setup.mesh, termMesh, from, to, elementType,
                               op->getLoc());
}

FailureOr<double>
priceForm(const NormalizedCollective &form, const MeshCostParams &params,
          Operation *op,
          std::shared_ptr<const std::vector<PrimitiveStep>> *steps) {
  bool collectiveCached;
  CostCache::CollectiveEntry priced =
      priceNormalized(form, params, op->getContext(), collectiveCached);
  if (!priced.cost)
    return op->emitError() << "a relayout of the unit's plan can't be planned: "
                           << priced.unplannable;
  if (steps)
    *steps = std::move(priced.steps);
  return *priced.cost;
}

double minimumMovePrice(const MeshCostParams &params) {
  return params.launchLatency;
}

FailureOr<double>
KernelCostQuery::priceKindTerm(const GrammarKindEntry &entry, Operation *op,
                               const TermAssignment &assignment,
                               llvm::StringRef dumpStem,
                               SmallVector<Part, 4> *parts) {
  if (parts && entry.parts) {
    FailureOr<SmallVector<Part, 4>> handWritten = entry.parts(op, assignment);
    if (failed(handWritten))
      return failure();
    *parts = std::move(*handWritten);
    parts = nullptr;
  }
  return lowerTerm(entry, op, assignment, dumpStem, parts);
}

FailureOr<double>
KernelCostQuery::annotatedLatency(ModuleOp simplifiedKernelModule,
                                  SmallVectorImpl<std::string> *textKeys) {
  CostCache &cache = getCostCache(simplifiedKernelModule.getContext());
  std::string textKey =
      kernelTextKey(*setup.backend, setup.target, simplifiedKernelModule);
  if (textKeys)
    textKeys->push_back(textKey);
  if (std::optional<double> latency = cache.lookupAnnotatedLatency(textKey))
    return *latency;
  FailureOr<CostCache::AnnotatedKernel> annotated = annotateAndCache(
      cache, textKey, *setup.backend, setup.target, simplifiedKernelModule);
  if (failed(annotated))
    return failure();
  return annotated->latency;
}

namespace {

// The grammar kind `op` is a term of, or for a program op a recognizer
// describes, its op name.
std::string getKindName(Operation *op) {
  if (auto term = dyn_cast<GrammarTermOp>(op))
    return term.getKind().str();
  if (auto term = dyn_cast<TermOp>(op))
    return term.getKind().str();
  return op->getName().getStringRef().str();
}

// The per-device bytes of `kernel`'s @kernel arguments and results, a run's
// local tensors, the partition id among them.
double runTouchedBytes(ModuleOp kernel) {
  auto function = kernel.lookupSymbol<func::FuncOp>("kernel");
  FunctionType type = function.getFunctionType();
  double bytes = 0;
  for (Type value :
       llvm::concat<const Type>(type.getInputs(), type.getResults())) {
    std::optional<double> tensorBytes = staticTensorBytes(value);
    assert(tensorBytes && "a run's local types are static and sized");
    bytes += *tensorBytes;
  }
  return bytes;
}

// A communicating term kernel's pieces as the per-device lowering emits them
// (KernelCost::pieces): the glue kernel `before`, the term's cut `termCut`
// (priceCut's record of `pieces.termCut`), then the glue kernel `after`, each
// glue kernel present when `pieces` has it. Reads and outputs are translated
// from the term's values to the kernel's through `pieces`:
// - a term input reads the kernel argument or glue result it reads in
//   `pieces.termOperands`;
// - a term piece's index moves past the glue piece before it.
std::shared_ptr<const CostCache::UnitEntry::Cut>
recordTermKernelPieces(const CostCache::UnitEntry::Cut &termCut,
                       const TermKernelPieces &pieces,
                       std::optional<CostCache::UnitEntry::Piece> before,
                       std::optional<CostCache::UnitEntry::Piece> after) {
  using Piece = CostCache::UnitEntry::Piece;
  using Read = Piece::Read;
  using Kind = TermKernelValue::Kind;
  assert(before.has_value() == bool(pieces.before) &&
         after.has_value() == bool(pieces.after) &&
         "one glue piece per glue kernel");
  unsigned shift = before ? 1 : 0;
  unsigned afterPiece = shift + termCut.pieces.size();
  auto argumentOrGlueBefore = [](TermKernelValue value) -> Read {
    if (value.kind == Kind::Argument)
      return {Read::Kind::TermInput, value.index};
    assert(value.kind == Kind::GlueBefore &&
           "a term operand is a kernel argument or glue before the term");
    return {Read::Kind::PieceOutput, 0, value.index};
  };
  // A read of one of the term's pieces, or of its outputs.
  auto ofTermRead = [&](Read read) -> Read {
    switch (read.kind) {
    case Read::Kind::TermInput:
      return argumentOrGlueBefore(pieces.termOperands[read.index]);
    case Read::Kind::PieceOutput:
      read.index += shift;
      return read;
    case Read::Kind::PartitionId:
    case Read::Kind::CopiedOp:
      return read;
    }
    llvm_unreachable("unknown read kind");
  };
  auto ofValue = [&](TermKernelValue value) -> Read {
    switch (value.kind) {
    case Kind::Argument:
    case Kind::GlueBefore:
      return argumentOrGlueBefore(value);
    case Kind::TermResult:
      return ofTermRead(termCut.outputs[value.index]);
    case Kind::GlueAfter:
      return {Read::Kind::PieceOutput, afterPiece, value.index};
    }
    llvm_unreachable("unknown value kind");
  };

  auto cut = std::make_shared<CostCache::UnitEntry::Cut>();
  if (before) {
    llvm::transform(pieces.beforeReads, std::back_inserter(before->reads),
                    ofValue);
    cut->pieces.push_back(std::move(*before));
  }
  for (const Piece &piece : termCut.pieces) {
    Piece &translated = cut->pieces.emplace_back(piece);
    for (Read &read : translated.reads)
      read = ofTermRead(read);
  }
  if (after) {
    llvm::transform(pieces.afterReads, std::back_inserter(after->reads),
                    ofValue);
    cut->pieces.push_back(std::move(*after));
  }
  llvm::transform(pieces.results, std::back_inserter(cut->outputs), ofValue);
  return cut;
}

} // namespace

FailureOr<double> KernelCostQuery::lowerTerm(
    const GrammarKindEntry &entry, Operation *op,
    const TermAssignment &assignment, llvm::StringRef dumpStem,
    SmallVector<Part, 4> *parts,
    std::shared_ptr<const CostCache::UnitEntry::Cut> *recordedCut,
    PhysicalMeshOp loweringMesh) {
  assert(!(loweringMesh && parts) && "a chunk's lowering reads no parts");
  PhysicalMeshOp mesh = loweringMesh ? loweringMesh : setup.mesh;
  FailureOr<LoweredTerm> lowered =
      lowerTermPerDevice(entry, op, assignment, mesh);
  if (failed(lowered))
    return failure();
  if (parts) {
    FailureOr<SmallVector<Part, 4>> emitted = readParts(
        lowered->getEmittedOps(), getPhysicalAxes(setup.mesh), op->getLoc());
    if (failed(emitted))
      return failure();
    *parts = std::move(*emitted);
  }
  TermPieces cut = cutAtCollectives(std::move(*lowered));
  return priceCut(cut, op, mesh, dumpStem, recordedCut);
}

FailureOr<double> KernelCostQuery::priceCut(
    TermPieces &cut, Operation *op, PhysicalMeshOp mesh,
    llvm::StringRef dumpStem,
    std::shared_ptr<const CostCache::UnitEntry::Cut> *recordedCut) {
  using Piece = CostCache::UnitEntry::Piece;
  SmallVector<PhysicalCommAxisType> physicalAxes = getPhysicalAxes(mesh);
  std::optional<size_t> chunkAxis = getChunkAxis(mesh);
  // Filled per piece as it is priced, kinds and reads last.
  std::vector<Piece> recorded(recordedCut ? cut.pieces.size() : 0);
  // The annotated latency of `kernel` simplified, with its text key in `key`.
  auto priceRun = [&](ModuleOp kernel, std::string &key) -> FailureOr<double> {
    if (failed(simplifier(kernel)))
      return failure();
    if (!dumpStem.empty() && !dumpKernelModulesTo.empty() &&
        failed(dumpKernelModule(op, kernel, dumpKernelModulesTo, dumpStem)))
      return failure();
    SmallVector<std::string, 1> keys;
    FailureOr<double> latency = annotatedLatency(kernel, &keys);
    key = std::move(keys.back());
    return latency;
  };

  // A local term is one kernel. A term that communicates pays each of its
  // collectives through its normal form, each communication op through its
  // summary alone (priceCommunication), and each local run between them as a
  // kernel of its own, as a kernel and the collectives around it would be.
  // Collectives and communication ops are summed before runs, not in piece
  // order:
  // - floating-point addition depends on order, and a term's price is defined
  //   as its collectives' and communication ops' costs, then its runs', each in
  //   emission order;
  // - a collective that can't be planned fails the term before any run is
  //   simplified, dumped or recorded.
  double total = 0;
  for (auto [index, piece] : llvm::enumerate(cut.pieces)) {
    if (auto *communication =
            std::get_if<TermPiece::Communication>(&piece.content)) {
      assert(!hasDeviceIds(communication->op) &&
             "pricing lowerings build no ids");
      PrimitiveStep step = priceCommunication(
          *readCommunicationSummary(communication->op), meshParams);
      double latency = step.isolatedDuration();
      total += latency;
      if (recordedCut) {
        recorded[index].form = describeCommunication(communication->op);
        recorded[index].latency = latency;
        recorded[index].steps =
            std::make_shared<const std::vector<PrimitiveStep>>(1,
                                                               std::move(step));
      }
      continue;
    }
    auto *collective = std::get_if<TermPiece::Collective>(&piece.content);
    if (!collective)
      continue;
    std::string reason;
    std::optional<NormalizedCollective> form =
        normalizeCollective(collective->op, physicalAxes, reason);
    assert(form && "a lowering emits atomic collectives, which normalize");
    if (chunkAxis)
      form = withoutChunkAxis(std::move(*form), *chunkAxis);
    bool cached;
    CostCache::CollectiveEntry priced =
        priceNormalized(*form, meshParams, op->getContext(), cached);
    if (!priced.cost)
      return op->emitError()
             << "the " << getKindName(op)
             << " term's collective can't be planned: " << priced.unplannable;
    total += *priced.cost;
    if (recordedCut) {
      recorded[index].form = describeNormalizedCollective(*form);
      recorded[index].latency = *priced.cost;
      recorded[index].steps = std::move(priced.steps);
    }
  }
  for (auto [index, piece] : llvm::enumerate(cut.pieces)) {
    auto *run = std::get_if<TermPiece::Run>(&piece.content);
    if (!run)
      continue;
    std::string key;
    FailureOr<double> latency = priceRun(*run->kernel, key);
    if (failed(latency))
      return failure();
    total += *latency;
    if (recordedCut) {
      recorded[index].form = std::move(key);
      recorded[index].latency = *latency;
      recorded[index].touchedBytes = runTouchedBytes(*run->kernel);
    }
  }
  if (!recordedCut)
    return total;
  for (auto [piece, record] : llvm::zip_equal(cut.pieces, recorded)) {
    record.kind = std::holds_alternative<TermPiece::Run>(piece.content)
                      ? Piece::Kind::Run
                  : std::holds_alternative<TermPiece::Collective>(piece.content)
                      ? Piece::Kind::Collective
                      : Piece::Kind::Communication;
    llvm::transform(piece.reads, std::back_inserter(record.reads),
                    recordSource);
  }
  auto cutRecord = std::make_shared<CostCache::UnitEntry::Cut>();
  cutRecord->pieces = std::move(recorded);
  llvm::transform(cut.outputs, std::back_inserter(cutRecord->outputs),
                  recordSource);
  *recordedCut = std::move(cutRecord);
  return total;
}

FailureOr<std::shared_ptr<const CostCache::UnitEntry::Cut>>
KernelCostQuery::termCut(const GrammarKindEntry &entry, Operation *op,
                         const TermAssignment &assignment) {
  FailureOr<LoweredTerm> lowered =
      lowerTermPerDevice(entry, op, assignment, setup.mesh);
  if (failed(lowered))
    return failure();
  TermPieces cut = cutAtCollectives(std::move(*lowered));
  std::shared_ptr<const CostCache::UnitEntry::Cut> recordedCut;
  if (failed(priceCut(cut, op, setup.mesh, /*dumpStem=*/"", &recordedCut)))
    return failure();
  return recordedCut;
}

std::optional<KernelCost>
KernelCostQuery::priceTermKernel(DistributedKernelOp kernel,
                                 const KernelReading &reading,
                                 PhysicalMeshOp mesh) {
  if (!isTermKernel(kernel))
    return std::nullopt;
  auto term = *kernel.getBody().front().getOps<TermOp>().begin();
  // A kind without a base case is `lower`'s to reject.
  const GrammarKindEntry *entry = getRegisteredBaseCase(term);
  if (!entry)
    return std::nullopt;
  ErrorCollector errors(kernel.getContext(),
                        "the term kernel can't be lowered");
  auto rejected = [&] {
    return KernelCost{std::nullopt, errors.str(), /*cached=*/false};
  };
  FailureOr<TermAssignment> assignment = assignmentFromIR(term, reading);
  if (failed(assignment))
    return rejected();
  // The plan lays the term out without asking its base case: a layout the
  // base case doesn't admit makes the plan infeasible.
  if (failed(checkBaseCaseAdmits(*entry, term, *assignment))) {
    KernelCost refusal = rejected();
    refusal.refused = true;
    return refusal;
  }
  FailureOr<LoweredTerm> lowered =
      lowerTermPerDevice(*entry, term, *assignment, mesh);
  if (failed(lowered))
    return rejected();
  TermPieces cut = cutAtCollectives(std::move(*lowered));
  // A term without cut points (collectives and communication ops) is one run,
  // which the carrier lowers with its glue in one kernel that `lower` prices.
  if (!cut.source)
    return std::nullopt;
  // Priced as the lowering emits it: the term's cut with the glue that folds
  // inside its runs, then each glue kernel holding the glue that doesn't.
  FailureOr<TermKernelPieces> pieces =
      buildTermKernelPieces(kernel, reading, mesh, std::move(cut));
  if (failed(pieces))
    return rejected();
  std::shared_ptr<const CostCache::UnitEntry::Cut> termCut;
  FailureOr<double> latency = priceCut(pieces->termCut, term, mesh,
                                       /*dumpStem=*/"term-kernel", &termCut);
  if (failed(latency))
    return rejected();
  // Each glue kernel as a run piece, in emission order; none for a side
  // without one.
  std::optional<CostCache::UnitEntry::Piece> gluePieces[2];
  for (auto [side, module] :
       llvm::enumerate(std::array<OwningOpRef<ModuleOp> *, 2>{
           &pieces->before, &pieces->after})) {
    if (!*module)
      continue;
    if (failed(simplifier(**module)))
      return rejected();
    if (!dumpKernelModulesTo.empty() &&
        failed(dumpKernelModule(term, **module, dumpKernelModulesTo,
                                "term-kernel-glue")))
      return rejected();
    SmallVector<std::string, 1> keys;
    FailureOr<double> glueLatency = annotatedLatency(**module, &keys);
    if (failed(glueLatency))
      return rejected();
    *latency += *glueLatency;
    CostCache::UnitEntry::Piece &piece = gluePieces[side].emplace();
    piece.kind = CostCache::UnitEntry::Piece::Kind::Run;
    piece.form = std::move(keys.back());
    piece.latency = *glueLatency;
    piece.touchedBytes = runTouchedBytes(**module);
  }
  KernelCost cost{*latency, "", /*cached=*/false};
  cost.pieces = recordTermKernelPieces(
      *termCut, *pieces, std::move(gluePieces[0]), std::move(gluePieces[1]));
  return cost;
}

} // namespace mlir::enzyme::distributed
