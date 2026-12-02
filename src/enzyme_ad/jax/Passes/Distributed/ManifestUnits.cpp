// Replaces each derivation unit by its plan in program form: one kernel per
// term other than a relayout, one edge collective per run of relayouts and one
// per end relayout that moves something.

#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Support/DebugStringHelper.h"
#include "stablehlo/dialect/StablehloOps.h"

#include <algorithm>
#include <map>

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/ChunkAttribute.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/SegmentPlan.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/UnitPlan.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ChunkItems.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"
#include "src/enzyme_ad/jax/Passes/Distributed/SegmentPricer.h"
#include "src/enzyme_ad/jax/Passes/Distributed/UnitTermKernel.h"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_MANIFESTUNITSPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

// `item` with its place, a digit of view `from`, moved to view `to` of the
// same digits: the place of the same plan digit.
ChunkItem moveChunkPlace(ChunkItem item, const PlanView &from,
                         const PlanView &to) {
  size_t digit = from[item.place.dimension][item.place.digit];
  for (auto [dimension, digits] : llvm::enumerate(to)) {
    auto found = llvm::find(digits, digit);
    if (found != digits.end()) {
      item.place = {(int64_t)dimension, found - digits.begin()};
      return item;
    }
  }
  llvm_unreachable("two views of a tensor list its digits");
}

//===----------------------------------------------------------------------===//
// Kernels and edges
//===----------------------------------------------------------------------===//

// The factors of the slots a dimension of `sharding` lists, major-first.
SmallVector<Value> getDimensionFactors(IndexedTensorShardingAttr sharding,
                                       ValueRange slots, int64_t dimension) {
  SmallVector<Value> factors;
  for (int64_t slot :
       sharding.getDimPartitioningAxes()[dimension].asArrayRef()) {
    auto group = cast<TypedValue<axis::FactorGroupType>>(slots[slot]);
    FailureOr<SmallVector<TypedValue<axis::AxisFactorType>>> slotFactors =
        axis::getProductProvenanceFactors(group);
    assert(succeeded(slotFactors) && "a kernel's slots are axis products");
    llvm::append_range(factors, *slotFactors);
  }
  return factors;
}

// The edge collective moving `input`, declared by `inputSharding` over
// `inputSlots`, to the layout that `outputSharding` declares over
// `outputSlots` at the same global shape; returns its Await. Its meshes are
// the factors each side's declaration lists, and each dimension maps to itself
// together with its local axis. The two declarations must be those of the
// edge's neighbours, the op producing `input` and the consumers of the Await:
// collectiveLayouts, and with it the per-device lowering, reads the layouts
// from them, not from the edge's meshes.
DistributedAwait buildEdge(OpBuilder &builder, Location loc, Value input,
                           IndexedTensorShardingAttr inputSharding,
                           ValueRange inputSlots,
                           IndexedTensorShardingAttr outputSharding,
                           ValueRange outputSlots) {
  auto type = cast<RankedTensorType>(input.getType());
  std::array<SmallVector<Value>, 2> meshFactors, pairs;
  for (int64_t dimension = 0; dimension < type.getRank(); ++dimension) {
    for (bool isOutput : {false, true}) {
      SmallVector<Value> factors =
          getDimensionFactors(isOutput ? outputSharding : inputSharding,
                              isOutput ? outputSlots : inputSlots, dimension);
      llvm::append_range(meshFactors[isOutput], factors);
      auto localAxis = builder.create<axis::AxisGetAxisOp>(
          loc, type, static_cast<int32_t>(dimension));
      factors.push_back(
          axis::viewAxisAsFactor(localAxis.getAxis(), builder, loc));
      pairs[isOutput].push_back(
          axis::viewFactorsAsProduct(factors, builder, loc));
    }
  }
  Value inputMesh = axis::viewFactorsAsProduct(meshFactors[0], builder, loc);
  Value outputMesh = axis::viewFactorsAsProduct(meshFactors[1], builder, loc);
  Value mapping = builder
                      .create<axis::AxisMapOp>(loc, ValueRange(pairs[0]),
                                               ValueRange(pairs[1]))
                      .getMap();
  return createCollectiveAndAwait(builder, loc, input, inputMesh, outputMesh,
                                  ValueRange(), mapping, type)
      .await;
}

// How a value between kernels is declared: by the op producing it, whose
// sharding of it lists slots among the op's partitioning axes. An edge reads
// its layouts from its neighbours' declarations (buildEdge).
struct Declaration {
  IndexedTensorShardingAttr sharding;
  ValueRange slots;
};

// How `kernel` declares its argument `position`.
Declaration declareArgument(DistributedKernelOp kernel, size_t position) {
  return {kernel.getArgumentShardings().getShardings()[position],
          kernel.getPartitioningAxes()};
}

// How `kernel` declares its result `position`.
Declaration declareResult(DistributedKernelOp kernel, size_t position) {
  return {kernel.getOutputShardings().getShardings()[position],
          kernel.getPartitioningAxes()};
}

//===----------------------------------------------------------------------===//
// Units
//===----------------------------------------------------------------------===//

// Whether `plan` is the plan `entry`, a priced unit, records: choosePlan is
// deterministic, so at the contract the search priced a unit at it gives the
// same plan again.
bool matchesCachedEntry(MLIRContext *context, const MaterializedPlan &plan,
                        const CostCache::UnitEntry &entry) {
  if (entry.key != plan.plan.key ||
      entry.frontierIndex != plan.plan.frontierIndex ||
      entry.terms.size() != plan.plan.kinds.size())
    return false;
  for (auto [term, kind, assignment] :
       llvm::zip_equal(entry.terms, plan.plan.kinds, plan.plan.assignments))
    if (term.kind != kind ||
        term.assignment !=
            mlir::debugString(printTermAssignment(context, assignment)))
      return false;
  return true;
}

// Replaces `unit`, the unit numbered `ordinal`, by `plan`, whose slots are
// built on `mesh`. Emits in the order lns::PricedPlan lists the plan's items:
// input ends, terms in IR order, output ends. Each tensor node is one value,
// a global tensor in its node view (PlacedPlan).
//
// - Each term other than a relayout becomes a kernel over slots built from its
//   assignment (assignmentToIR), holding the term as a distributed.Term
//   (buildTermKernel). It reads its input nodes' values, converts each to its
//   term's view of that input in its prologue, and converts its output to its
//   node's view in its epilogue.
// - A relayout becomes an edge collective from its input node's value, as the
//   value's producer declares it, to the layout its output's readers declare;
//   none when the relayout moves nothing, whose output is then its input's
//   value. A run of relayouts, each reading the one before as its only
//   reader, merges into one edge from the first one's input layout to the
//   last one's output layout. A relayout keeps each dimension's extent, so its
//   output view has the shape of its input view.
// - Each end that moves something becomes an edge at the boundary view,
//   between the unit's own declaration of the operand or result (its sharding
//   over its slots) and the boundary node's.
// An edge into a kernel is declared over its first reader's slots, so that
// reader's slots are built before the edge.
//
// Each kernel and each edge's Await is tagged with the unit's ordinal and its
// term's index (the first relayout's for an edge), so check-parts can line
// them up with the unit's priced terms. Ends stand for no term: input end `k`
// is tagged with the number of terms plus `k`, and output end `r` with the
// number of terms plus the number of inputs plus `r`.
//
// A term the unit's chunk attribute names (ChunkAttribute.h) passes its item
// to its kernel, or to its relayout's edge, with the item's place moved from
// the term's output view to its output node's. Fails, with an error at
// `unit`, when an item names a digit its term can't be chunked along, or a
// relayout that moves nothing and so builds no edge (verifyUnitChunkItem),
// and for any item on a plan that isn't a chain, which chunking reads as one.
LogicalResult lowerPlan(DistributedKernelOp unit, int64_t ordinal,
                        PhysicalMeshOp mesh, const PlacedPlan &plan) {
  MLIRContext *context = unit.getContext();
  Location loc = unit.getLoc();
  size_t numTerms = plan.terms.size();
  size_t numInputEnds = plan.numInputEnds();
  assert(unit.getArguments().size() == numInputEnds &&
         unit.getNumResults() == plan.ends.size() - numInputEnds &&
         "a unit's plan has an end per operand and per result");
  for (const PlacedPlan::End &end : plan.ends) {
    Value value = end.isOutput ? unit.getResult(end.position - numInputEnds)
                               : unit.getArguments()[end.position];
    Type elementType = cast<RankedTensorType>(value.getType()).getElementType();
    if (value.getType() !=
        getSlottedType(plan.nodes[end.node].view, elementType))
      return unit.emitError()
             << "not yet implemented: manifesting a unit whose slots leave "
                "part of a dimension of type "
             << value.getType() << " uncovered";
  }

  auto isRelayoutTerm = [&](size_t term) {
    return isRelayout(plan.terms[term].term);
  };
  std::map<int64_t, ChunkItem> chunks;
  auto unitChunkItems = getUnitChunkItems(unit);
  if (!unitChunkItems.empty() && !plan.isChain())
    return unit.emitError() << "not yet implemented: chunking a unit whose "
                               "derivation isn't a chain of one-input, "
                               "one-output terms";
  for (auto &[term, item] : unitChunkItems) {
    if (failed(verifyUnitChunkItem(unit, plan, term, item)))
      return failure();
    assert(!(isRelayoutTerm(term) && term + 1 < (int64_t)numTerms &&
             isRelayoutTerm(term + 1)) &&
           "not yet implemented: a chunk on a relayout of a run of several, "
           "which lowers to one edge (no rule emits such a run)");
    chunks.emplace(term, std::move(item));
  }

  OpBuilder builder(unit);
  GetPhysicalMeshAxesOp meshAxes = buildGetPhysicalMeshAxes(builder, loc, mesh);
  auto tag = [&](Operation *built, size_t term) {
    built->setAttr(
        kDerivationTermAttrName,
        builder.getDenseI64ArrayAttr({ordinal, static_cast<int64_t>(term)}));
  };
  // Passes term `term`'s chunk item, if any, to `built`, which yields the
  // term's output in its node's view.
  auto passChunk = [&](Operation *built, size_t term) {
    auto found = chunks.find(term);
    if (found == chunks.end())
      return;
    const PlacedPlan::Term &placedTerm = plan.terms[term];
    size_t output = placedTerm.numInputs();
    built->setAttr(
        kChunkAttrName,
        buildChunkAttribute(
            context,
            moveChunkPlace(found->second, placedTerm.views[output],
                           plan.nodes[placedTerm.nodes[output]].view)));
  };

  UnitTerms unitTerms = getUnitTerms(plan);
  // Per term, the slots of its kernel once built.
  SmallVector<std::optional<TermSlots>> termSlots(numTerms);
  auto slotsOf = [&](size_t term) -> const TermSlots & {
    std::optional<TermSlots> &slots = termSlots[term];
    if (!slots)
      slots =
          buildTermSlots(builder, loc, meshAxes.getResults(),
                         plan.terms[term].assignment, unitTerms[term]->views);
    return *slots;
  };
  // Per node, its value once built, and how its producer declares it; none
  // for an edge's Await, which declares nothing.
  SmallVector<Value> values(plan.nodes.size());
  SmallVector<std::optional<Declaration>> declarations(plan.nodes.size());
  // The edge moving node `from`'s value to the layout `output` declares. An
  // edge reads its input's layout from the op producing it, so `from`'s value
  // is no edge's: plans put no two edges back to back (getRelayoutRejection).
  auto buildEdgeFrom = [&](unsigned from, const Declaration &output) {
    const std::optional<Declaration> &input = declarations[from];
    assert(input && "an edge reads no other edge's result");
    return buildEdge(builder, loc, values[from], input->sharding, input->slots,
                     output.sharding, output.slots);
  };
  // How node `node`'s first reader, a kernel, declares it. An edge into the
  // node is declared over that reader's slots, so they are built here.
  auto declareForReader = [&](unsigned node) {
    const PlacedPlan::Node &placedNode = plan.nodes[node];
    assert(!placedNode.readers.empty() &&
           !isRelayoutTerm(placedNode.readers.front().first) &&
           "a kernel reads an edge's result first");
    auto [reader, position] = placedNode.readers.front();
    const TermSlots &slots = slotsOf(reader);
    return Declaration{
        getViewSharding(context, placedNode.view, slots.slotOfDigit[position]),
        slots.slots.slots};
  };

  for (const PlacedPlan::End &end : plan.ends) {
    if (end.isOutput)
      continue;
    values[end.node] = unit.getArguments()[end.position];
    declarations[end.node] = declareArgument(unit, end.position);
    if (!end.moves())
      continue;
    DistributedAwait moved =
        buildEdgeFrom(end.node, declareForReader(end.node));
    tag(moved, numTerms + end.position);
    values[end.node] = moved.getValue();
    declarations[end.node].reset();
  }

  for (size_t index = 0; index < numTerms;) {
    const PlacedPlan::Term &term = plan.terms[index];
    if (const std::optional<UnitTerm> &unitTerm = unitTerms[index]) {
      SmallVector<Value> operands =
          llvm::map_to_vector(ArrayRef(term.nodes).take_front(term.numInputs()),
                              [&](unsigned node) { return values[node]; });
      DistributedKernelOp kernel =
          buildTermKernel(builder, loc, *unitTerm, slotsOf(index), operands);
      tag(kernel, index);
      passChunk(kernel, index);
      for (size_t position = term.numInputs(); position < term.nodes.size();
           ++position) {
        size_t result = position - term.numInputs();
        values[term.nodes[position]] = kernel.getResult(result);
        declarations[term.nodes[position]] = declareResult(kernel, result);
      }
      ++index;
      continue;
    }

    // A run of relayouts, each the only reader of the one before, merges
    // into one edge. No registered rule makes one, and a segment plan with
    // one is refused (getRelayoutRejection).
    size_t first = index;
    size_t last = index;
    auto readsOnly = [&](size_t next) {
      ArrayRef<std::pair<unsigned, unsigned>> readers =
          plan.nodes[plan.terms[last].nodes[1]].readers;
      return readers.size() == 1 && readers.front().first == next;
    };
    while (last + 1 < numTerms && isRelayoutTerm(last + 1) &&
           readsOnly(last + 1))
      ++last;
    unsigned input = plan.terms[first].nodes[0];
    unsigned output = plan.terms[last].nodes[1];
    index = last + 1;
    if (sameTensorAssignment(plan.terms[first].assignment.inputs.front(),
                             plan.terms[last].assignment.outputs.front())) {
      values[output] = values[input];
      declarations[output] = declarations[input];
      continue;
    }
    DistributedAwait moved = buildEdgeFrom(input, declareForReader(output));
    tag(moved, first);
    passChunk(moved, first);
    values[output] = moved.getValue();
  }

  for (const PlacedPlan::End &end : plan.ends) {
    if (!end.isOutput)
      continue;
    size_t result = end.position - numInputEnds;
    Value value = values[end.node];
    if (end.moves()) {
      DistributedAwait moved =
          buildEdgeFrom(end.node, declareResult(unit, result));
      tag(moved, numTerms + end.position);
      value = moved.getValue();
    }
    unit.getResult(result).replaceAllUsesWith(value);
  }
  unit.erase();
  return success();
}

// The fixed source: choosePlan's plan at `contract`, the contract of `unit`'s
// body op `op`. When the search priced the unit, the plan must be the one it
// cached (asserted), and `priced` receives that entry.
FailureOr<MaterializedPlan>
getFixedPlan(DistributedKernelOp unit, Operation *op,
             const TermAssignment &contract, const CostSetup &setup,
             const MeshCostParams &meshParams,
             std::optional<CostCache::UnitEntry> &priced) {
  FailureOr<MaterializedPlan> plan = choosePlan(op, contract);
  if (failed(plan))
    return failure();
  FailureOr<std::string> key =
      unitCacheKey(unit, contract, setup, meshParams, UnitPlans::Fixed);
  if (failed(key))
    return failure();
  // A rejected entry records no plan to compare with, so only a priced one is
  // checked.
  std::optional<CostCache::UnitEntry> entry =
      getCostCache(unit.getContext()).lookupUnit(*key);
  if (entry && entry->latency) {
    bool matches = matchesCachedEntry(unit.getContext(), *plan, *entry);
    (void)matches;
    assert(matches && "the manifested plan is the one the search priced");
    priced = std::move(entry);
  }
  return plan;
}

// ManifestedUnits::Unit::pricedTerms of a plan whose term `index`, other than
// a relayout, was priced as the entry's term `index + offset`.
std::map<int64_t, unsigned> offsetPricedTerms(const PlacedPlan &plan,
                                              unsigned offset) {
  std::map<int64_t, unsigned> priced;
  for (auto [index, term] : llvm::enumerate(plan.terms))
    if (!isRelayout(term.term))
      priced[index] = index + offset;
  return priced;
}

// A segment plan to lower: the segment-plan option's or the sparse source's.
// Its text (formatSegmentPlan's form) and the tie classes its skeleton is
// built with beside the rules' (impose-ties; none for the sparse source).
struct GivenSegmentPlan {
  StringRef text;
  SmallVector<SmallVector<unsigned>> imposedTies;
};

// `priced`, the pricing of `plan` of `skeleton`, as a sparse unit entry.
CostCache::UnitEntry sparseEntry(const Skeleton &skeleton,
                                 const SegmentPlan &plan,
                                 lns::PricedPlan priced) {
  CostCache::UnitEntry entry;
  entry.source = CostCache::UnitEntry::Source::Sparse;
  entry.terms = std::move(priced.terms);
  entry.segmentPlan =
      std::make_shared<const std::string>(formatSegmentPlan(skeleton, plan));
  entry.peakReplication = priced.peakReplication;
  entry.peakBytes = priced.peakBytes;
  entry.latency = priced.cost;
  return entry;
}

// Gives each term of `entry`, a sparse unit's entry, its cut from `priced`,
// the same plan priced again by the manifest with cuts. Fails, with an error
// at `op`, when the two pricings differ in price, term count or a term's kind
// or assignment. Both price the same plan, so a difference is a pricing fault
// (for example a canonical atom key that prices differently under another
// ledger's history), and the cuts would not belong to the plan the search
// priced.
LogicalResult addCuts(Operation *op, CostCache::UnitEntry &entry,
                      const lns::PricedPlan &priced) {
  assert(entry.source == CostCache::UnitEntry::Source::Sparse &&
         entry.segmentPlan && "the sparse source's entry has a segment plan");
  auto disagree = [&] {
    return op->emitError() << "distributed-manifest-units: the unit's sparse "
                              "plan "
                           << *entry.segmentPlan << " ";
  };
  if (!lns::pricesAgree(*entry.latency, priced.cost))
    return disagree() << "is priced at " << *entry.latency
                      << " ns by its source but " << priced.cost
                      << " ns by the manifest";
  if (entry.terms.size() != priced.terms.size())
    return disagree() << "has " << entry.terms.size()
                      << " terms by its source but " << priced.terms.size()
                      << " by the manifest";
  for (auto [index, term, repriced] :
       llvm::enumerate(entry.terms, priced.terms))
    if (term.kind != repriced.kind || term.assignment != repriced.assignment)
      return disagree() << "prices its term " << index << " as " << term.kind
                        << " at `" << term.assignment << "` by its source but "
                        << repriced.kind << " at `" << repriced.assignment
                        << "` by the manifest";
  for (auto [term, repriced] : llvm::zip_equal(entry.terms, priced.terms))
    term.cut = repriced.cut;
  return success();
}

// Replaces `unit` as lowerPlan does, by the segment plan `given` at
// `contract`, the contract of the unit's body op `op`, with the end relayouts
// that move something. The plan is placed and lowered inside this function
// because its terms live in its skeleton's derivation IR (PlacedSegmentPlan),
// which dies on return. Fails, with an error at `op`, when the plan doesn't
// fit the unit or has a relayout the manifest can't lower
// (getRelayoutRejection), or when `record`'s entry prices the plan otherwise
// (addCuts).
//
// A non-null `record` receives the plan priced with its pieces, as a sparse
// entry, so that check-lowered-units can compare the unit's lowering with it.
// The price is the segment pricer's, at no budget, through a ledger of the
// unit's own. When `record` already holds the sparse source's entry for the
// plan, that entry is kept and its terms take the pieces of this pricing, so
// the check compares the lowering with the plan the search priced.
LogicalResult manifestSegmentPlan(DistributedKernelOp unit, int64_t ordinal,
                                  Operation *op, const TermAssignment &contract,
                                  PhysicalMeshOp mesh,
                                  const GivenSegmentPlan &given,
                                  const CostSetup &setup,
                                  const MeshCostParams &meshParams,
                                  CostCache::ManifestedUnits::Unit *record) {
  StringRef text = given.text;
  FailureOr<DerivationUnit> derivationUnit = getDerivationUnit(op, contract);
  if (failed(derivationUnit))
    return failure();
  auto emitError = [&] { return op->emitError(); };
  FailureOr<SegmentPlan> derivation =
      parseSegmentPlan(text, nullptr, emitError);
  if (failed(derivation))
    return failure();
  FailureOr<Skeleton> skeleton = buildSkeleton(
      *derivationUnit, mesh, derivation->choices, given.imposedTies);
  if (failed(skeleton))
    return failure();
  FailureOr<SegmentPlan> plan = parseSegmentPlan(text, &*skeleton, emitError);
  if (failed(plan))
    return failure();
  FailureOr<PlacedSegmentPlan> placed =
      placeSegmentPlan(*derivationUnit, *skeleton, *plan);
  if (failed(placed))
    return failure();
  if (record) {
    KernelCostQuery query(setup, meshParams);
    lns::AtomLedger ledger(query);
    lns::SegmentPricer pricer(query, ledger);
    FailureOr<lns::PricedPlan> priced =
        pricer.price(*derivationUnit, *skeleton, plan->layouts,
                     lns::PathBudget{}, lns::PlanDetail::Cuts);
    if (failed(priced))
      return failure();
    assert(!priced->refused && "a placed plan's segments are legal");
    if (record->entry) {
      if (failed(addCuts(op, *record->entry, *priced)))
        return failure();
    } else
      record->entry = sparseEntry(*skeleton, *plan, std::move(*priced));
    // The pricer lists the input ends before the derivation's terms.
    record->pricedTerms =
        offsetPricedTerms(placed->placed, skeleton->graph.numInputEnds());
  }
  return lowerPlan(unit, ordinal, mesh, placed->placed);
}

// The sparse source: the segment plan text that `query`, in solve mode,
// prices `unit` at, its slots read as `reading`. After a plan search in this
// context it is the search's answer, which the search keeps under the unit's
// key; otherwise it is the unit's first answer, which the query caches.
// `cached` says which. Fails, with an error at the unit, when the unit can't
// be priced or refuses its contract; a refusal for a budget below its tile
// (`budgetDoublings` below 0) names the budget doublings. `priced` receives
// the entry.
FailureOr<std::string>
getSparsePlan(DistributedKernelOp unit, const KernelReading &reading,
              KernelCostQuery &query, int budgetDoublings, bool &cached,
              std::optional<CostCache::UnitEntry> &priced) {
  KernelCost cost = query.price(unit, reading);
  assert(cost.unit && "a derivation unit's price carries its entry");
  if (cost.unit->refused()) {
    InFlightDiagnostic error =
        unit.emitError() << "distributed-manifest-units: " << cost.rejection;
    if (cost.unit->refusal == CostCache::UnitEntry::Refusal::Budget)
      error << " (unit-budget-doublings=" << budgetDoublings << ")";
    return error;
  }
  if (!cost.latency)
    return unit.emitError()
           << "distributed-manifest-units: the unit's sparse plan can't be "
              "derived: "
           << cost.rejection;
  assert(cost.unit->source == CostCache::UnitEntry::Source::Sparse &&
         cost.unit->segmentPlan && "a priced sparse unit has a segment plan");
  cached = cost.cached;
  std::string plan = *cost.unit->segmentPlan;
  priced = std::move(cost.unit);
  return plan;
}

// Replaces `unit`, the unit numbered `ordinal`, by its plan in program
// form: `segmentPlan` when set (given, or the sparse source's), otherwise the
// fixed plan. `reading` gives the unit's slots (meshFromKernel).
//
// A non-null `record` receives the unit's priced entry and which of its terms
// each manifested term was priced as: the fixed plan's entry when one was
// cached, the sparse source's (already in `record`), or the given segment
// plan's, priced here.
LogicalResult manifestUnit(DistributedKernelOp unit, int64_t ordinal,
                           const KernelReading &reading, const CostSetup &setup,
                           const MeshCostParams &meshParams,
                           const std::optional<GivenSegmentPlan> &segmentPlan,
                           CostCache::ManifestedUnits::Unit *record) {
  Operation *op = &unit.getBody().front().front();
  FailureOr<TermAssignment> contract = assignmentFromIR(op, reading);
  if (failed(contract))
    return failure();
  auto mesh =
      resolveSymbolOpFromAttr<PhysicalMeshOp>(unit, contract->mesh.symbol);
  assert(succeeded(mesh) && "the contract's mesh symbol names a PhysicalMesh");

  if (segmentPlan)
    return manifestSegmentPlan(unit, ordinal, op, *contract, *mesh,
                               *segmentPlan, setup, meshParams, record);
  std::optional<CostCache::UnitEntry> priced;
  FailureOr<MaterializedPlan> plan =
      getFixedPlan(unit, op, *contract, setup, meshParams, priced);
  if (failed(plan))
    return failure();
  PlacedPlan placed = placeChain(*plan);
  if (record && priced) {
    record->entry = std::move(priced);
    record->pricedTerms = offsetPricedTerms(placed, 0);
  }
  return lowerPlan(unit, ordinal, *mesh, placed);
}

struct ManifestUnitsPass
    : public impl::ManifestUnitsPassBase<ManifestUnitsPass> {
  using ManifestUnitsPassBase::ManifestUnitsPassBase;

  void runOnOperation() override {
    // Replaced or removed before anything can fail, so that no record of an
    // earlier module at this address survives.
    CostCache &cache = getCostCache(&getContext());
    if (recordUnitEntries)
      cache.setManifestedUnits(getOperation(), {});
    else
      cache.takeManifestedUnits(getOperation());
    SmallVector<DistributedKernelOp> units;
    getOperation()->walk([&](DistributedKernelOp kernel) {
      if (kernel->hasAttr(kDerivationUnitAttrName))
        units.push_back(kernel);
    });
    std::optional<UnitPlans> source = parseUnitPlans(unitPlans);
    if (!source) {
      emitError(getOperation().getLoc())
          << "distributed-manifest-units: unknown unit-plans '" << unitPlans
          << "' (known: fixed, sparse)";
      return signalPassFailure();
    }
    std::optional<GivenSegmentPlan> givenSegmentPlan;
    if (!imposeTies.empty() && segmentPlan.empty()) {
      emitError(getOperation().getLoc())
          << "distributed-manifest-units: impose-ties goes only with "
             "segment-plan, whose skeleton it ties";
      return signalPassFailure();
    }
    if (!segmentPlan.empty()) {
      // The given plan replaces the units' plan source, so unit-plans isn't
      // read.
      source = UnitPlans::Fixed;
      // The layouts are read per unit, against its skeleton; the derivation
      // is read here, so that a malformed one fails on any input.
      auto emitModuleError = [&] {
        return emitError(getOperation().getLoc())
               << "distributed-manifest-units: malformed segment-plan '"
               << segmentPlan << "': ";
      };
      if (failed(parseSegmentPlan(segmentPlan, nullptr, emitModuleError)))
        return signalPassFailure();
      FailureOr<SmallVector<SmallVector<unsigned>>> ties =
          parseImposedTies(imposeTies, [&] {
            return emitError(getOperation().getLoc())
                   << "distributed-manifest-units: malformed impose-ties '"
                   << imposeTies << "': ";
          });
      if (failed(ties))
        return signalPassFailure();
      givenSegmentPlan = GivenSegmentPlan{segmentPlan, std::move(*ties)};
    }
    // Even without units, so that a pipeline given bad options fails on any
    // input.
    std::optional<std::string> optionsError =
        *source == UnitPlans::Sparse
            ? sparseUnitOptionsError(SparseUnitOptions{unitBudgetDoublings})
            : std::nullopt;
    if (optionsError) {
      emitError(getOperation().getLoc())
          << "distributed-manifest-units: " << *optionsError;
      return signalPassFailure();
    }
    // This pass is the first to read the chunks of kernels and edges, so they
    // are checked here, before any unit is lowered. A unit's chunks are
    // checked against its plan in lowerPlan.
    if (failed(verifyChunkItems(getOperation())))
      return signalPassFailure();
    if (units.empty())
      return;
    FailureOr<CostSetup> setup = resolveCostSetup(getOperation());
    if (failed(setup))
      return signalPassFailure();
    MeshCostParams meshParams = meshCostParamsFromPhysicalMesh(setup->mesh);
    // One query for every unit. Through the context, a sparse query reads the
    // unit entries the search kept.
    std::optional<KernelCostQuery> sparseQuery;
    if (*source == UnitPlans::Sparse)
      sparseQuery.emplace(*setup, meshParams, "", UnitPlans::Sparse,
                          SparseUnitOptions{unitBudgetDoublings});
    // Units an earlier run manifested keep their tags, so this run numbers
    // its units after them; a shared number would have check-lowered-units
    // compare an earlier unit's terms with this run's entry. The earlier
    // units get no entry in the record.
    int64_t firstOrdinal = 0;
    getOperation()->walk([&](Operation *op) {
      if (auto tag =
              op->getAttrOfType<DenseI64ArrayAttr>(kDerivationTermAttrName))
        firstOrdinal = std::max(firstOrdinal, tag[0] + 1);
    });
    CostCache::ManifestedUnits record;
    record.units.resize(firstOrdinal);
    for (auto [index, unit] : llvm::enumerate(units)) {
      int64_t ordinal = firstOrdinal + static_cast<int64_t>(index);
      FailureOr<KernelReading> reading = meshFromKernel(unit);
      if (failed(reading))
        return signalPassFailure();
      CostCache::ManifestedUnits::Unit &unitRecord =
          record.units.emplace_back();
      // Owns the text the sparse source's plan reads.
      std::string sparseText;
      std::optional<GivenSegmentPlan> unitSegmentPlan = givenSegmentPlan;
      if (sparseQuery) {
        bool cached = false;
        FailureOr<std::string> derived =
            getSparsePlan(unit, *reading, *sparseQuery, unitBudgetDoublings,
                          cached, unitRecord.entry);
        if (failed(derived))
          return signalPassFailure();
        ++(cached ? numUnitsCached : numUnitsSolved);
        size_t kept = getCostCache(&getContext()).numSearchAnswersKept();
        if (kept && !unitRecord.entry->keptBySearch)
          unit.emitRemark()
              << "distributed-manifest-units: a plan search in this context "
                 "kept "
              << kept
              << " unit plans, but none under this unit's key, so it lowers "
                 "a first answer";
        sparseText = std::move(*derived);
        unitSegmentPlan = GivenSegmentPlan{sparseText, {}};
      }
      if (failed(manifestUnit(unit, ordinal, *reading, *setup, meshParams,
                              unitSegmentPlan,
                              recordUnitEntries ? &unitRecord : nullptr)))
        return signalPassFailure();
    }
    if (recordUnitEntries)
      cache.setManifestedUnits(getOperation(), std::move(record));
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
