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

// How errors name the item's place on its first output.
std::string describePlace(DigitPlace place) {
  return "digit " + std::to_string(place.digit) + " of dimension " +
         std::to_string(place.dimension) + " of the first output ";
}

// Why `item`'s place names no unheld digit of `output`, the item's first
// output, that holds an index, or none when it names one.
std::optional<std::string> placeRejection(const TensorAssignment &output,
                                          const ChunkItem &item) {
  DigitPlace place = item.place;
  if (place.dimension >= (int64_t)output.dims.size())
    return "the first output has no dimension " +
           std::to_string(place.dimension);
  if (place.digit >= (int64_t)output.dims[place.dimension].size())
    return "dimension " + std::to_string(place.dimension) +
           " of the first output has no digit " + std::to_string(place.digit);
  if (std::optional<size_t> holder = getHoldingMeshDigit(output, place))
    return describePlace(place) + "is held by mesh digit " +
           std::to_string(*holder);
  assert(getDigitExtent(output, place) > 1 &&
         "an assignment lists only digits of extent above 1");
  return std::nullopt;
}

// The chunk digits of `item` read on `tile` from `start`, the item's place
// there (chunkDigitsFrom), on a chunk axis of `mesh`. The reason instead when
// they don't reach its count exactly or the chunk axis is too large for the
// mesh. `tile` is the first output's tile; it is laid out other than the
// output itself only for a unit's term, whose kernel yields the output in its
// node's view.
std::variant<SmallVector<ChunkDigit>, std::string>
walkChunkDigits(const TensorAssignment &tile, DigitPlace start,
                const ChunkItem &item, PhysicalMeshOp mesh) {
  std::variant<SmallVector<ChunkDigit>, std::string> digits =
      chunkDigitsFrom(tile, start, item.count());
  if (auto *walked = std::get_if<std::string>(&digits))
    return describePlace(item.place) + "doesn't start " +
           std::to_string(item.count()) + " chunks: " + *walked;
  if (!fitsChunkAxis(mesh, item.count()))
    return describePlace(item.place) + "in " + std::to_string(item.count()) +
           " chunks needs a chunk axis too large for the mesh's devices";
  return digits;
}

// The chunk digits of `item` on `output`, the item's first output, read from
// its place (placeRejection, walkChunkDigits).
std::variant<SmallVector<ChunkDigit>, std::string>
readChunkDigits(const TensorAssignment &output, const ChunkItem &item,
                PhysicalMeshOp mesh) {
  if (std::optional<std::string> rejection = placeRejection(output, item))
    return *rejection;
  return walkChunkDigits(output, item.place, item, mesh);
}

// chunkAdjacencyRejection on each tensor of `tensors`, `isOutput` naming them,
// with `placesOf(position)` giving the chunk digits' places on the tensor at
// `position`.
std::optional<std::string> adjacencyRejection(
    ArrayRef<TensorAssignment> tensors, bool isOutput,
    function_ref<SmallVector<std::optional<DigitPlace>>(size_t)> placesOf,
    ArrayRef<ChunkDigit> digits) {
  for (auto [position, tensor] : llvm::enumerate(tensors))
    if (std::optional<std::string> rejection =
            chunkAdjacencyRejection(tensor, placesOf(position), digits))
      return (isOutput ? "output " : "input ") + std::to_string(position) +
             " " + *rejection;
  return std::nullopt;
}

// Whether the base case of `entry`, the kind of the term `op` at
// `assignment`, admits `members` held together, each on its own digit of a
// chunk axis of `mesh` (takeChunkDigits, chunkTermAssignment). termChunkAt
// tests each member's digit alone and whole. Every base case checks each held
// digit on its own, so a kind admitting each member alone admits them
// together, the last perhaps only in part.
[[maybe_unused]] bool admitsMembersTogether(const GrammarKindEntry &entry,
                                            Operation *op,
                                            const TermAssignment &assignment,
                                            PhysicalMeshOp mesh,
                                            ArrayRef<TermChunk> members) {
  if (!entry.admits)
    return true;
  TermAssignment taken = assignment;
  SmallVector<TermChunk> placed = takeChunkDigits(taken, members);
  return entry.admits(
      op, chunkTermAssignment(taken, placed, getPhysicalAxes(mesh).size()));
}

// The place of plan digit `digit` in `view`.
DigitPlace placeInView(const PlanView &view, size_t digit) {
  for (auto [dimension, digits] : llvm::enumerate(view))
    if (auto *found = llvm::find(digits, digit); found != digits.end())
      return {(int64_t)dimension, found - digits.begin()};
  llvm_unreachable("two views of a tensor list its digits");
}

// `tensor`, a plan term's tensor laid out by the term's view `from`, laid out
// by `to`, another view of the same plan digits: each digit keeps its extent
// and its holder, and each local dimension lists its unheld digits in `to`'s
// order. That is the tile of a kernel yielding or taking the tensor in `to`,
// whose sharding lists each dimension's slots in view order
// (getViewSharding).
TensorAssignment inView(const TensorAssignment &tensor, const PlanView &from,
                        const PlanView &to) {
  TensorAssignment moved;
  moved.layout.assign(tensor.layout.size(), std::nullopt);
  for (auto [dimension, digits] : llvm::enumerate(to)) {
    SmallVector<int64_t> &extents = moved.dims.emplace_back();
    SmallVector<DigitPlace> &local = moved.localOrder.emplace_back();
    for (auto [index, digit] : llvm::enumerate(digits)) {
      DigitPlace source = placeInView(from, digit);
      DigitPlace target{(int64_t)dimension, (int64_t)index};
      extents.push_back(getDigitExtent(tensor, source));
      if (std::optional<size_t> holder = getHoldingMeshDigit(tensor, source))
        moved.layout[*holder] = target;
      else
        local.push_back(target);
    }
  }
  return moved;
}

// Why a collective from layout `input` to layout `output` doesn't leave the
// chunk digits `digits` of its output where they are, or none when it does.
std::optional<std::string> collectiveRejection(const TensorAssignment &input,
                                               const TensorAssignment &output,
                                               ArrayRef<ChunkDigit> digits) {
  std::optional<SmallVector<TermChunk>> members =
      getEdgeChunkMembers(input, output, digits);
  if (!members)
    return std::string("the input doesn't hold every chunk digit unheld at "
                       "the same place, so the collective moves it");
  SmallVector<std::optional<DigitPlace>> inputPlaces = llvm::map_to_vector(
      *members, [](const TermChunk &member) { return member.inputs.front(); });
  if (std::optional<std::string> rejection =
          chunkAdjacencyRejection(input, inputPlaces, digits))
    return "the input " + *rejection;
  return std::nullopt;
}

// Why the ordinary kernel of `reading` isn't an independent chunk along the
// device-local factors that form the chunk digits `digits` on its first
// output, or none when it is.
std::optional<std::string>
ordinaryKernelRejection(const KernelReading &reading, PhysicalMeshOp mesh,
                        const ChunkItem &item, ArrayRef<ChunkDigit> digits) {
  DistributedKernelOp kernel = reading.kernel;
  std::optional<SmallVector<KernelSlotFactor>> factors = getChunkFactors(
      reading, kernel.getOutputShardings().getShardings().front(), digits);
  if (!factors)
    return std::string("a chunk digit is the dimension's remainder, which no "
                       "slot of the kernel holds");
  auto placesOn = [&](ArrayRef<IndexedTensorShardingAttr> shardings) {
    return [&, shardings](size_t position) {
      return llvm::map_to_vector(*factors, [&](KernelSlotFactor factor) {
        return getFactorDigit(reading, shardings[position], factor);
      });
    };
  };
  FailureOr<TermAssignment> assignment = assignmentFromIR(kernel, reading);
  assert(succeeded(assignment) && "a kernel whose reading was built reads");
  if (std::optional<std::string> rejection = adjacencyRejection(
          assignment->inputs, /*isOutput=*/false,
          placesOn(kernel.getArgumentShardings().getShardings()), digits))
    return rejection;
  if (std::optional<std::string> rejection = adjacencyRejection(
          assignment->outputs, /*isOutput=*/true,
          placesOn(kernel.getOutputShardings().getShardings()), digits))
    return rejection;
  FailureOr<OwningOpRef<PhysicalMeshOp>> chunkMesh =
      withChunkAxis(mesh, item.count());
  assert(succeeded(chunkMesh) && "readChunkDigits checks the device bound");
  return lns::kernelChunkRejection(
      reading, readingOnChunkAxis(reading, *factors, **chunkMesh));
}

// Why the term kernel of `reading` isn't an independent chunk along the chunk
// digits `digits` on its first output, or none when it is: its term's rule
// (getTermChunkMembers), at the term's own places of the digits, which share
// the digits' slots.
std::optional<std::string> termKernelRejection(const KernelReading &reading,
                                               PhysicalMeshOp mesh,
                                               ArrayRef<ChunkDigit> digits) {
  DistributedKernelOp kernel = reading.kernel;
  auto term = dyn_cast<TermOp>(getKernelTerm(kernel));
  if (!term)
    return std::string(lns::kPlainTermKernelChunkRejection);
  if (std::optional<std::string> rejection =
          lns::bodyOpShardingsRejection(*term, reading.slots))
    return rejection;
  std::optional<SmallVector<KernelSlotFactor>> factors = getChunkFactors(
      reading, kernel.getOutputShardings().getShardings().front(), digits);
  auto termOutput = term->getAttrOfType<IndexedTensorShardingPerValueAttr>(
      "distributed.output_shardings");
  SmallVector<DigitPlace> termPlaces;
  for (KernelSlotFactor factor :
       factors ? *factors : SmallVector<KernelSlotFactor>()) {
    std::optional<DigitPlace> place =
        getFactorDigit(reading, termOutput.getShardings().front(), factor);
    if (!place)
      break;
    termPlaces.push_back(*place);
  }
  if (termPlaces.size() != digits.size())
    return std::string("the kernel's term doesn't output every chunk digit");
  FailureOr<TermAssignment> assignment = assignmentFromIR(term, reading);
  assert(succeeded(assignment) && "a kernel whose reading was built reads");
  const GrammarKindEntry *entry =
      getGrammarRegistry(kernel.getContext()).lookup(term.getKind());
  std::variant<SmallVector<TermChunk>, std::string> members =
      getTermChunkMembers(*entry, term, term.getRoles(), term.getParamsAttr(),
                          *assignment, mesh, termPlaces, digits);
  if (auto *reason = std::get_if<std::string>(&members))
    return "`" + term.getKind().str() + "`: " + *reason;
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
  std::variant<SmallVector<ChunkDigit>, std::string> digits =
      readChunkDigits(assignment->outputs.front(), item, *mesh);
  if (auto *reason = std::get_if<std::string>(&digits))
    return emitChunkError(kernel) << *reason;
  ArrayRef<ChunkDigit> read = std::get<SmallVector<ChunkDigit>>(digits);
  std::optional<std::string> rejection =
      isTermKernel(kernel)
          ? termKernelRejection(*reading, *mesh, read)
          : ordinaryKernelRejection(*reading, *mesh, item, read);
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
  std::variant<SmallVector<ChunkDigit>, std::string> digits =
      readChunkDigits(layouts->output, item, *mesh);
  if (auto *reason = std::get_if<std::string>(&digits))
    return emitChunkError(await) << *reason;
  if (std::optional<std::string> rejection =
          collectiveRejection(layouts->input, layouts->output,
                              std::get<SmallVector<ChunkDigit>>(digits)))
    return emitChunkError(await) << *rejection;
  return success();
}

} // namespace

std::optional<std::string>
chunkAdjacencyRejection(const TensorAssignment &tensor,
                        ArrayRef<std::optional<DigitPlace>> places,
                        ArrayRef<ChunkDigit> digits) {
  if (llvm::none_of(places, [](auto place) { return place.has_value(); }))
    return std::nullopt;
  if (llvm::is_contained(places, std::nullopt))
    return std::string("has only some of the chunk digits");
  int64_t count = 1;
  for (const ChunkDigit &digit : digits)
    count *= digit.extent;
  std::variant<SmallVector<ChunkDigit>, std::string> walked =
      chunkDigitsFrom(tensor, *places.front(), count);
  auto *found = std::get_if<SmallVector<ChunkDigit>>(&walked);
  if (!found || found->size() != digits.size() ||
      !llvm::all_of(llvm::zip_equal(*found, places, digits), [](auto tuple) {
        auto [walkedDigit, place, digit] = tuple;
        return walkedDigit.place == *place &&
               walkedDigit.extent == digit.extent;
      }))
    return std::string("doesn't hold the chunk digits one after another in "
                       "its tile, as the first output does");
  return std::nullopt;
}

std::variant<SmallVector<TermChunk>, std::string>
getTermChunkMembers(const GrammarKindEntry &entry, Operation *op,
                    OperatorAxesAttr roles, DictionaryAttr params,
                    const TermAssignment &assignment, PhysicalMeshOp mesh,
                    ArrayRef<DigitPlace> places, ArrayRef<ChunkDigit> digits) {
  SmallVector<TermChunk> members;
  for (auto [place, digit] : llvm::zip_equal(places, digits)) {
    std::variant<TermChunk, std::string> chunk =
        lns::termChunkAt(entry, op, roles, params, assignment, mesh, place);
    if (auto *reason = std::get_if<std::string>(&chunk))
      return *reason;
    TermChunk &member = members.emplace_back(std::get<TermChunk>(chunk));
    member.extent = digit.extent;
  }
  assert(admitsMembersTogether(entry, op, assignment, mesh, members) &&
         "a kind admitting each member alone admits them together");
  return members;
}

SmallVector<ChunkDigit> getChunkDigits(const TensorAssignment &output,
                                       const ChunkItem &item) {
  std::variant<SmallVector<ChunkDigit>, std::string> digits =
      chunkDigitsFrom(output, item.place, item.count());
  assert(std::holds_alternative<SmallVector<ChunkDigit>>(digits) &&
         "the item's check walked its chunk digits");
  return std::get<SmallVector<ChunkDigit>>(digits);
}

std::optional<SmallVector<KernelSlotFactor>>
getChunkFactors(const KernelReading &reading,
                IndexedTensorShardingAttr sharding,
                ArrayRef<ChunkDigit> digits) {
  SmallVector<KernelSlotFactor> factors;
  for (const ChunkDigit &digit : digits) {
    std::optional<KernelSlotFactor> factor =
        getDigitFactor(reading, sharding, digit.place);
    if (!factor)
      return std::nullopt;
    factors.push_back(*factor);
  }
  return factors;
}

std::optional<SmallVector<TermChunk>>
getEdgeChunkMembers(const TensorAssignment &input,
                    const TensorAssignment &output,
                    ArrayRef<ChunkDigit> digits) {
  SmallVector<TermChunk> unmoved = lns::unmovedLocalChunks(input, output);
  SmallVector<TermChunk> members;
  for (const ChunkDigit &digit : digits) {
    const TermChunk *found = llvm::find_if(unmoved, [&](const TermChunk &c) {
      return c.outputs.front() == digit.place;
    });
    if (found == unmoved.end())
      return std::nullopt;
    TermChunk &member = members.emplace_back(*found);
    member.extent = digit.extent;
  }
  return members;
}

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
                                  const PlacedPlan &plan, int64_t term,
                                  const ChunkItem &item) {
  auto emitTermError = [&] {
    return emitChunkError(unit) << "term " << term << ": ";
  };
  int64_t numTerms = plan.terms.size();
  if (term >= numTerms)
    return emitTermError() << "the unit's plan has " << numTerms << " terms";
  const PlacedPlan::Term &placed = plan.terms[term];
  GrammarTermOp planTerm = placed.term;
  const TermAssignment &assignment = placed.assignment;
  FailureOr<PhysicalMeshOp> mesh =
      resolveSymbolOpFromAttr<PhysicalMeshOp>(unit, assignment.mesh.symbol);
  assert(succeeded(mesh) && "a unit's plan names its PhysicalMesh");
  if (std::optional<std::string> rejection =
          placeRejection(assignment.outputs.front(), item))
    return emitTermError() << *rejection;

  // The item names its place in the term's view of its output, but its chunk
  // digits are read where they are sliced: on the tile of the output's node,
  // in the node's view, as the kernel or edge the term becomes yields it.
  // Each tensor position's term view and node view list the same plan digits.
  auto viewsOf = [&](size_t position) {
    return std::pair<const PlanView &, const PlanView &>(
        placed.views[position], plan.nodes[placed.nodes[position]].view);
  };
  size_t output = placed.numInputs();
  auto [outputView, outputNodeView] = viewsOf(output);
  auto toNode = [&](size_t position, DigitPlace place) {
    auto [view, nodeView] = viewsOf(position);
    return placeInView(nodeView, view[place.dimension][place.digit]);
  };
  std::variant<SmallVector<ChunkDigit>, std::string> walked = walkChunkDigits(
      inView(assignment.outputs.front(), outputView, outputNodeView),
      toNode(output, item.place), item, *mesh);
  if (auto *reason = std::get_if<std::string>(&walked))
    return emitTermError() << *reason;
  ArrayRef<ChunkDigit> digits = std::get<SmallVector<ChunkDigit>>(walked);
  // The digits' places in the term's own view, where its kind's rules read
  // them.
  SmallVector<DigitPlace> termPlaces;
  SmallVector<ChunkDigit> termDigits;
  for (const ChunkDigit &digit : digits) {
    DigitPlace place = placeInView(
        outputView, outputNodeView[digit.place.dimension][digit.place.digit]);
    termPlaces.push_back(place);
    termDigits.push_back({place, digit.extent});
  }

  StringRef kind = planTerm.getKind();
  std::optional<std::string> rejection;
  if (isRelayout(kind)) {
    // Such a relayout lowers to no edge and has no rollout event, so an item
    // on it means the item's writer and the plan disagree.
    if (sameTensorAssignment(assignment.inputs.front(),
                             assignment.outputs.front()))
      return emitTermError() << "the relayout moves nothing, so it lowers to "
                                "no edge that could be chunked";
    // The digits were walked in the output node's view but are checked here
    // on the term's layouts. The two agree because a lowered plan's relayout
    // has its nodes' views (getRelayoutRejection): neither node is a boundary
    // tensor or another relayout's output, so wireNodes gives its output node
    // the relayout's output view, and it reads its input in its node's view.
    assert(outputView == outputNodeView &&
           viewsOf(0).first == viewsOf(0).second &&
           "a relayout's views are its nodes' views");
    rejection = collectiveRejection(assignment.inputs.front(),
                                    assignment.outputs.front(), termDigits);
  } else {
    const GrammarKindEntry &entry =
        *getGrammarRegistry(unit.getContext()).lookup(kind);
    std::variant<SmallVector<TermChunk>, std::string> members =
        getTermChunkMembers(entry, planTerm, planTerm.getRoles(),
                            planTerm.getParamsAttr(), assignment, *mesh,
                            termPlaces, digits);
    if (auto *reason = std::get_if<std::string>(&members))
      rejection = *reason;
    // The kernel takes each input in its node's view, where the expansion
    // slices it.
    for (size_t position = 0; !rejection && position < output; ++position) {
      auto [view, nodeView] = viewsOf(position);
      SmallVector<std::optional<DigitPlace>> places;
      for (const TermChunk &member : std::get<SmallVector<TermChunk>>(members))
        places.push_back(member.inputs[position]
                             ? std::optional<DigitPlace>(
                                   toNode(position, *member.inputs[position]))
                             : std::nullopt);
      if (std::optional<std::string> adjacency = chunkAdjacencyRejection(
              inView(assignment.inputs[position], view, nodeView), places,
              digits))
        rejection = "input " + std::to_string(position) + " " + *adjacency;
    }
  }
  if (rejection)
    return emitTermError() << "the `" << kind
                           << "` term isn't an independent chunk along the "
                              "digit: "
                           << *rejection;
  return success();
}

} // namespace mlir::enzyme::distributed
