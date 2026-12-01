// Checks that each `distributed.chunk` item carries the digit it names; the
// checks are listed in ChunkItems.h and the attribute's form in
// ChunkAttribute.h.

#include "src/enzyme_ad/jax/Passes/Distributed/ChunkItems.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/ChunkAxis.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/UnitPlan.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ChunkClasses.h"
#include "src/enzyme_ad/jax/Passes/Distributed/PerDeviceLowering.h"

#include "llvm/Support/raw_ostream.h"

#include <variant>

namespace mlir::enzyme::distributed {

namespace {

// Why `item` names no digit of `output`, the item's first output, that its
// chunks can take the major part of on a chunk axis of `mesh`, or none when
// it names one.
std::optional<std::string> digitRejection(const TensorAssignment &output,
                                          const ChunkItem &item,
                                          PhysicalMeshOp mesh) {
  DigitPlace place = item.place;
  std::string reason;
  llvm::raw_string_ostream os(reason);
  if (place.dimension >= (int64_t)output.dims.size()) {
    os << "the first output has no dimension " << place.dimension;
    return reason;
  }
  if (place.digit >= (int64_t)output.dims[place.dimension].size()) {
    os << "dimension " << place.dimension
       << " of the first output has no digit " << place.digit;
    return reason;
  }
  os << "digit " << place.digit << " of dimension " << place.dimension
     << " of the first output ";
  if (std::optional<size_t> holder = getHoldingMeshDigit(output, place)) {
    os << "is held by mesh digit " << *holder;
    return reason;
  }
  int64_t extent = getDigitExtent(output, place);
  if (extent % item.count() != 0) {
    os << "has extent " << extent << ", which the chunk count " << item.count()
       << " doesn't divide";
    return reason;
  }
  if (!fitsChunkAxis(mesh, item.count())) {
    os << "in " << item.count()
       << " chunks needs a chunk axis too large for the mesh's devices";
    return reason;
  }
  return std::nullopt;
}

// Why the base case of `entry`, the kind of the term `op` at `assignment`,
// doesn't admit `chunk`'s major part in `count` chunks on a chunk axis of
// `mesh`, or none when it does. termChunkAt tests the chunk whole; the item
// holds only its major part.
std::optional<std::string>
countRejection(const GrammarKindEntry &entry, Operation *op,
               const TermAssignment &assignment, PhysicalMeshOp mesh,
               const TermChunk &chunk, int64_t count) {
  if (!entry.admits ||
      entry.admits(op, chunkTermAssignmentAt(assignment, chunk, count,
                                             getPhysicalAxes(mesh).size())))
    return std::nullopt;
  return "its base case doesn't admit the chunk's major part in " +
         std::to_string(count) + " chunks";
}

// Why a collective from layout `input` to layout `output` doesn't leave the
// digit at `place` of its output where it is, or none when it does.
std::optional<std::string> collectiveRejection(const TensorAssignment &input,
                                               const TensorAssignment &output,
                                               DigitPlace place) {
  for (const TermChunk &chunk : lns::unmovedLocalChunks(input, output))
    if (chunk.outputs.front() == place)
      return std::nullopt;
  return std::string("the input doesn't hold the digit unheld at the same "
                     "place, so the collective moves it");
}

// Why the ordinary kernel of `reading` isn't an independent chunk along the
// device-local factor that forms the digit of `item` on its first output, or
// none when it is.
std::optional<std::string> ordinaryKernelRejection(const KernelReading &reading,
                                                   PhysicalMeshOp mesh,
                                                   const ChunkItem &item) {
  DistributedKernelOp kernel = reading.kernel;
  std::optional<KernelSlotFactor> factor = getDigitFactor(
      reading, kernel.getOutputShardings().getShardings().front(), item.place);
  if (!factor)
    return std::string("the digit is the dimension's remainder, which no "
                       "slot of the kernel holds");
  FailureOr<OwningOpRef<PhysicalMeshOp>> chunkMesh =
      withChunkAxis(mesh, item.count());
  assert(succeeded(chunkMesh) && "digitRejection checks the device bound");
  return lns::kernelChunkRejection(
      reading,
      readingOnChunkAxis(reading, factor->slot, factor->factor, **chunkMesh));
}

// Why the term kernel of `reading` isn't an independent chunk along the digit
// of `item` on its first output, or none when it is: its term's rule, at the
// term's own place of the digit, which shares the digit's slot.
std::optional<std::string> termKernelRejection(const KernelReading &reading,
                                               PhysicalMeshOp mesh,
                                               const ChunkItem &item) {
  DistributedKernelOp kernel = reading.kernel;
  auto term = *kernel.getBody().front().getOps<TermOp>().begin();
  if (std::optional<std::string> rejection =
          lns::bodyOpShardingsRejection(*term, reading.slots))
    return rejection;
  std::optional<KernelSlotFactor> factor = getDigitFactor(
      reading, kernel.getOutputShardings().getShardings().front(), item.place);
  auto termOutput = term->getAttrOfType<IndexedTensorShardingPerValueAttr>(
      "distributed.output_shardings");
  std::optional<DigitPlace> termPlace =
      factor
          ? getFactorDigit(reading, termOutput.getShardings().front(), *factor)
          : std::nullopt;
  if (!termPlace)
    return std::string("the kernel's term doesn't output the digit");
  FailureOr<TermAssignment> assignment = assignmentFromIR(term, reading);
  assert(succeeded(assignment) && "a kernel whose reading was built reads");
  const GrammarKindEntry *entry =
      getGrammarRegistry(kernel.getContext()).lookup(term.getKind());
  std::variant<TermChunk, std::string> chunk =
      lns::termChunkAt(*entry, term, term.getRoles(), term.getParamsAttr(),
                       *assignment, mesh, *termPlace);
  std::optional<std::string> rejection =
      std::holds_alternative<std::string>(chunk)
          ? std::get<std::string>(chunk)
          : countRejection(*entry, term, *assignment, mesh,
                           std::get<TermChunk>(chunk), item.count());
  if (rejection)
    return "`" + term.getKind().str() + "`: " + *rejection;
  return std::nullopt;
}

LogicalResult verifyKernelChunkItem(DistributedKernelOp kernel,
                                    const ChunkItem &item) {
  FailureOr<KernelReading> reading = meshFromKernel(kernel);
  if (failed(reading))
    return failure();
  FailureOr<TermAssignment> assignment = assignmentFromIR(kernel, *reading);
  assert(succeeded(assignment) && "a kernel whose reading was built reads");
  FailureOr<PhysicalMeshOp> mesh = resolveSymbolOpFromAttr<PhysicalMeshOp>(
      kernel, reading->mesh.mesh.symbol);
  assert(succeeded(mesh) && "a kernel's reading names its PhysicalMesh");
  if (std::optional<std::string> rejection =
          digitRejection(assignment->outputs.front(), item, *mesh))
    return emitChunkError(kernel) << *rejection;
  std::optional<std::string> rejection =
      isTermKernel(kernel) ? termKernelRejection(*reading, *mesh, item)
                           : ordinaryKernelRejection(*reading, *mesh, item);
  if (rejection)
    return emitChunkError(kernel)
           << "the kernel isn't an independent chunk along the digit: "
           << *rejection;
  return success();
}

LogicalResult verifyEdgeChunkItem(DistributedAwait await,
                                  const ChunkItem &item) {
  auto collective = dyn_cast_or_null<DistributedCollectiveOp>(
      await.getAsyncHandle().getDefiningOp());
  if (!collective)
    return emitChunkError(await)
           << "the Await awaits no distributed.Collective";
  FailureOr<CollectiveLayouts> layouts = collectiveLayouts(collective);
  if (failed(layouts))
    return failure();
  FailureOr<PhysicalMeshOp> mesh =
      resolveSymbolOpFromAttr<PhysicalMeshOp>(await, layouts->mesh.symbol);
  assert(succeeded(mesh) && "a collective's layouts name its PhysicalMesh");
  if (std::optional<std::string> rejection =
          digitRejection(layouts->output, item, *mesh))
    return emitChunkError(await) << *rejection;
  if (std::optional<std::string> rejection =
          collectiveRejection(layouts->input, layouts->output, item.place))
    return emitChunkError(await) << *rejection;
  return success();
}

} // namespace

LogicalResult verifyChunkItem(Operation *op, const ChunkItem &item) {
  if (auto kernel = dyn_cast<DistributedKernelOp>(op))
    return verifyKernelChunkItem(kernel, item);
  return verifyEdgeChunkItem(cast<DistributedAwait>(op), item);
}

LogicalResult verifyChunkItems(ModuleOp module) {
  bool ok = true;
  module->walk([&](Operation *op) {
    if (!op->hasAttr(kChunkAttrName) || op->hasAttr(kDerivationUnitAttrName))
      return;
    ok &= succeeded(verifyChunkItem(op, *getChunkItem(op)));
  });
  return success(ok);
}

LogicalResult verifyUnitChunkItem(DistributedKernelOp unit,
                                  const MaterializedPlan &plan, int64_t term,
                                  const ChunkItem &item) {
  auto emitTermError = [&] {
    return emitChunkError(unit) << "term " << term << ": ";
  };
  int64_t numTerms = plan.plan.kinds.size();
  if (term >= numTerms)
    return emitTermError() << "the unit's plan has " << numTerms << " terms";
  const TermAssignment &assignment = plan.plan.assignments[term];
  FailureOr<PhysicalMeshOp> mesh =
      resolveSymbolOpFromAttr<PhysicalMeshOp>(unit, assignment.mesh.symbol);
  assert(succeeded(mesh) && "a unit's plan names its PhysicalMesh");
  if (std::optional<std::string> rejection =
          digitRejection(assignment.outputs.front(), item, *mesh))
    return emitTermError() << *rejection;

  StringRef kind = plan.plan.kinds[term];
  std::optional<std::string> rejection;
  if (isRelayout(kind)) {
    // Such a relayout lowers to no edge and has no rollout event, so an item
    // on it means the item's writer and the plan disagree.
    if (sameTensorAssignment(assignment.inputs.front(),
                             assignment.outputs.front()))
      return emitTermError() << "the relayout moves nothing, so it lowers to "
                                "no edge that could be chunked";
    rejection = collectiveRejection(assignment.inputs.front(),
                                    assignment.outputs.front(), item.place);
  } else {
    GrammarTermOp planTerm = plan.terms[term];
    const GrammarKindEntry &entry =
        *getGrammarRegistry(unit.getContext()).lookup(kind);
    std::variant<TermChunk, std::string> chunk = lns::termChunkAt(
        entry, planTerm, planTerm.getRoles(), planTerm.getParamsAttr(),
        assignment, *mesh, item.place);
    if (auto *reason = std::get_if<std::string>(&chunk))
      rejection = *reason;
    else
      rejection = countRejection(entry, planTerm, assignment, *mesh,
                                 std::get<TermChunk>(chunk), item.count());
  }
  if (rejection)
    return emitTermError() << "the `" << kind
                           << "` term isn't an independent chunk along the "
                              "digit: "
                           << *rejection;
  return success();
}

} // namespace mlir::enzyme::distributed
