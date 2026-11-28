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
#include "src/enzyme_ad/jax/Dialect/Distributed/FlatPlan.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/SegmentPlan.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/UnitPlan.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ChunkItems.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"
#include "src/enzyme_ad/jax/Passes/Distributed/PathSolver.h"
#include "src/enzyme_ad/jax/Passes/Distributed/SegmentPricer.h"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_MANIFESTUNITSPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

constexpr StringLiteral kArgumentShardings = "distributed.argument_shardings";
constexpr StringLiteral kOutputShardings = "distributed.output_shardings";

//===----------------------------------------------------------------------===//
// Views
//===----------------------------------------------------------------------===//

SmallVector<size_t> flatten(const PlanView &view) {
  SmallVector<size_t> digits;
  for (ArrayRef<size_t> dimension : view)
    llvm::append_range(digits, dimension);
  return digits;
}

// The global type of a tensor of `view`.
RankedTensorType getViewType(const PlanView &view, ArrayRef<uint64_t> extents,
                             Type elementType) {
  SmallVector<int64_t> shape;
  for (ArrayRef<size_t> dimension : view) {
    int64_t size = 1;
    for (size_t digit : dimension)
      size *= extents[digit];
    shape.push_back(size);
  }
  return RankedTensorType::get(shape, elementType);
}

// The type of a value between kernels whose kernel gives every digit of
// `view` a slot: its global type divided by every factor.
RankedTensorType getSlottedType(const PlanView &view, Type elementType) {
  return RankedTensorType::get(SmallVector<int64_t>(view.size(), 1),
                               elementType);
}

// Where each plan digit of one tensor sits among its kernel's slots.
using SlotOfDigit = DenseMap<size_t, int64_t>;

// The sharding of a tensor of `view` whose digits sit in `slotOf`.
IndexedTensorShardingAttr getViewSharding(MLIRContext *context,
                                          const PlanView &view,
                                          const SlotOfDigit &slotOf) {
  SmallVector<DenseI64ArrayAttr> dimensions;
  for (ArrayRef<size_t> dimension : view) {
    SmallVector<int64_t> slots;
    for (size_t digit : dimension) {
      auto found = slotOf.find(digit);
      assert(found != slotOf.end() && "two views of a tensor list its digits");
      slots.push_back(found->second);
    }
    dimensions.push_back(DenseI64ArrayAttr::get(context, slots));
  }
  return IndexedTensorShardingAttr::get(context, dimensions,
                                        DenseI64ArrayAttr::get(context, {}));
}

IndexedTensorShardingPerValueAttr
getPerValue(IndexedTensorShardingAttr sharding) {
  return IndexedTensorShardingPerValueAttr::get(sharding.getContext(),
                                                {sharding});
}

// Converts `value`, a global tensor of view `from`, to view `to` of the same
// digits: a reshape to one dimension per digit, a transpose into `to`'s digit
// order and a reshape to `to`'s dimensions, each left out when it changes
// nothing. Each op declares its tensors over the kernel's slots `slotOf`, as a
// clustered body op does.
Value convertView(OpBuilder &builder, Location loc, Value value,
                  const PlanView &from, const PlanView &to,
                  ArrayRef<uint64_t> extents, const SlotOfDigit &slotOf) {
  if (from == to)
    return value;
  MLIRContext *context = builder.getContext();
  Type elementType = cast<RankedTensorType>(value.getType()).getElementType();
  SmallVector<size_t> fromDigits = flatten(from);
  SmallVector<size_t> toDigits = flatten(to);
  assert(std::is_permutation(fromDigits.begin(), fromDigits.end(),
                             toDigits.begin(), toDigits.end()) &&
         "two views of a tensor list its digits");

  PlanView current = from;
  auto declare = [&](Operation *op, const PlanView &input,
                     const PlanView &output) {
    op->setAttr(kArgumentShardings,
                getPerValue(getViewSharding(context, input, slotOf)));
    op->setAttr(kOutputShardings,
                getPerValue(getViewSharding(context, output, slotOf)));
  };
  auto reshapeTo = [&](const PlanView &view) {
    auto reshape = builder.create<stablehlo::ReshapeOp>(
        loc, getViewType(view, extents, elementType), value);
    declare(reshape, current, view);
    value = reshape.getResult();
    current = view;
  };
  auto atoms = [](ArrayRef<size_t> digits) {
    return llvm::map_to_vector(
        digits, [](size_t digit) { return SmallVector<size_t>{digit}; });
  };

  if (current != atoms(fromDigits))
    reshapeTo(atoms(fromDigits));
  SmallVector<int64_t> permutation;
  for (size_t digit : toDigits)
    permutation.push_back(llvm::find(fromDigits, digit) - fromDigits.begin());
  if (!llvm::equal(permutation, llvm::seq<int64_t>(0, permutation.size()))) {
    PlanView permuted = atoms(toDigits);
    auto transpose = builder.create<stablehlo::TransposeOp>(
        loc, getViewType(permuted, extents, elementType), value,
        builder.getDenseI64ArrayAttr(permutation));
    declare(transpose, current, permuted);
    value = transpose.getResult();
    current = permuted;
  }
  if (current != to)
    reshapeTo(to);
  return value;
}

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

// The slots of one term's kernel (assignmentToIR), and where the digits of
// the term's input and output sit among them.
struct TermSlots {
  AssignmentSlots slots;
  std::array<SlotOfDigit, 2> slotOfDigit;
};

TermSlots buildTermSlots(OpBuilder &builder, Location loc, ValueRange meshAxes,
                         const TermAssignment &assignment,
                         const std::array<PlanView, 2> &views) {
  TermSlots result;
  result.slots = assignmentToIR(builder, loc, meshAxes, assignment);
  for (bool isOutput : {false, true}) {
    IndexedTensorShardingAttr sharding =
        (isOutput ? result.slots.outputs : result.slots.inputs)
            .getShardings()
            .front();
    for (auto [dimension, digits] : llvm::enumerate(views[isOutput])) {
      ArrayRef<int64_t> slots =
          sharding.getDimPartitioningAxes()[dimension].asArrayRef();
      assert(slots.size() == digits.size() &&
             "a term's view has one digit per slot of its dimension");
      for (auto [digit, slot] : llvm::zip_equal(digits, slots))
        result.slotOfDigit[isOutput][digit] = slot;
    }
  }
  return result;
}

// The kernel of term `index` of `plan`, which isn't a relayout, over `slots`.
// Its operand `operand` arrives in view `argumentView` and it yields view
// `resultView`. The body converts the argument to the term's input view,
// applies the term in program form and converts its output to `resultView`.
DistributedKernelOp buildTermKernel(OpBuilder &builder, Location loc,
                                    const MaterializedPlan &plan, size_t index,
                                    const TermSlots &slots, Value operand,
                                    const PlanView &argumentView,
                                    const PlanView &resultView) {
  MLIRContext *context = builder.getContext();
  GrammarTermOp term = plan.terms[index];
  const std::array<PlanView, 2> &views = plan.termViews[index];
  auto [inputElementTypes, outputElementTypes] = getElementTypes(term);
  Type inputElementType = inputElementTypes.front();
  Type outputElementType = outputElementTypes.front();

  auto kernel = builder.create<DistributedKernelOp>(
      loc, TypeRange{getSlottedType(resultView, outputElementType)},
      ValueRange{operand}, ValueRange(slots.slots.slots),
      getPerValue(getViewSharding(context, argumentView, slots.slotOfDigit[0])),
      getPerValue(getViewSharding(context, resultView, slots.slotOfDigit[1])));

  OpBuilder::InsertionGuard guard(builder);
  Type argumentType =
      getViewType(argumentView, plan.digitExtents, inputElementType);
  Block *body =
      builder.createBlock(&kernel.getBody(), {}, {argumentType}, {loc});
  Value input = convertView(builder, loc, body->getArgument(0), argumentView,
                            views[0], plan.digitExtents, slots.slotOfDigit[0]);
  auto termOp = builder.create<TermOp>(
      loc,
      TypeRange{getViewType(views[1], plan.digitExtents, outputElementType)},
      ValueRange{input}, term.getKindAttr(),
      getBatchedRoles(term.getRoles(), plan.batchExtents[index]),
      term.getParamsAttr());
  termOp->setAttr(kArgumentShardings, slots.slots.inputs);
  termOp->setAttr(kOutputShardings, slots.slots.outputs);
  Value output =
      convertView(builder, loc, termOp.getOutputs().front(), views[1],
                  resultView, plan.digitExtents, slots.slotOfDigit[1]);
  builder.create<DistributedYieldOp>(loc, TypeRange{}, ValueRange{output});
  return kernel;
}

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

// The sharding a kernel declares on its one argument.
IndexedTensorShardingAttr getArgumentSharding(DistributedKernelOp kernel) {
  return kernel.getArgumentShardings().getShardings().front();
}

// The sharding a kernel declares on its one result.
IndexedTensorShardingAttr getResultSharding(DistributedKernelOp kernel) {
  return kernel.getOutputShardings().getShardings().front();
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

bool isRelayout(StringRef kind) { return kind == "relayout"; }

// Which of a plan's end relayouts move something: from the unit's operand to
// its first term's argument layout, and from its last term's result layout to
// the unit's result. A free slice moves something. A flat or segment plan's
// first and last layouts may differ from the contract's; a fixed plan's
// derivation starts and ends at the contract, so it has neither.
struct EndEdges {
  bool enter = false;
  bool leave = false;
};

// The end edges of a plan whose end relayouts are `enter` and `leave`, each a
// (from, to) pair.
EndEdges
getEndEdges(const std::pair<TensorAssignment, TensorAssignment> &enter,
            const std::pair<TensorAssignment, TensorAssignment> &leave) {
  return {!sameTensorAssignment(enter.first, enter.second),
          !sameTensorAssignment(leave.first, leave.second)};
}

// Replaces `unit`, the unit numbered `ordinal`, by `plan`, whose slots are
// built on `mesh`.
//
// - Each term other than a relayout becomes a kernel over slots built from its
//   assignment (assignmentToIR), holding the term as a distributed.Term.
// - Values between kernels are global tensors in their producer's view. Each
//   kernel converts its operand to its term's input view in its prologue
//   (convertView), and its output in its epilogue where the next step needs
//   another view: the last kernel's to the contract's output view, and a
//   kernel's before a relayout run to the run's input view, which can group a
//   dimension's atoms differently from the kernel's term's output. The first
//   kernel takes the unit's operand in the contract's input view.
// - A run of consecutive relayouts becomes one edge collective between the
//   kernels around it, at the run's input view, from the first relayout's input
//   layout to the last one's output layout; none when the two agree. A
//   relayout keeps each dimension's extent, so its output view has the shape
//   of its input view, and regrouping the output is the next kernel's
//   prologue.
// - Each end relayout that `ends` marks becomes an edge at the unit's
//   boundary view, between the unit's own declaration (its sharding over its
//   slots) and the first kernel's argument or the last kernel's result.
//
// Each kernel and each edge's Await is tagged with the unit's ordinal and its
// term's index (the first relayout's for an edge), so check-parts can line
// them up with the unit's priced terms. The enter edge is tagged with the
// number of terms and the leave edge with one more: they stand for no term.
//
// A term the unit's chunk attribute names (ChunkAttribute.h) passes its item
// to its kernel, or to its relayout's edge, with the item's place moved from
// the term's output view to the view the kernel yields or the edge's output
// is in. Fails, with an error at `unit`, when an item names a digit its term
// can't be chunked along, or a relayout that moves nothing and so builds no
// edge (verifyUnitChunkItem).
LogicalResult lowerPlan(DistributedKernelOp unit, int64_t ordinal,
                        PhysicalMeshOp mesh, const MaterializedPlan &plan,
                        EndEdges ends) {
  MLIRContext *context = unit.getContext();
  Location loc = unit.getLoc();
  ArrayRef<std::string> kinds = plan.plan.kinds;
  size_t numTerms = kinds.size();
  // Every plan source places a relayout only between two other terms: the
  // registered rules put one there, and placeSegmentPlan refuses any other
  // chain. The end edges stand in for relayouts at the ends.
  assert(!isRelayout(kinds.front()) && !isRelayout(kinds.back()) &&
         "a plan starts and ends with a term other than a relayout");
  assert(unit.getArguments().size() == 1 && unit.getNumResults() == 1 &&
         "a unit's plan is a chain from one input to one output");
  const std::array<PlanView, 2> &boundary = plan.boundaryViews;
  // Named so the zipped range outlives the range-for's init statement.
  const std::array<Value, 2> boundaryValues = {unit.getArguments().front(),
                                               unit.getResult(0)};
  for (auto [view, value] : llvm::zip_equal(boundary, boundaryValues)) {
    Type elementType = cast<RankedTensorType>(value.getType()).getElementType();
    if (value.getType() != getSlottedType(view, elementType))
      return unit.emitError()
             << "not yet implemented: manifesting a unit whose slots leave "
                "part of a dimension of type "
             << value.getType() << " uncovered";
  }

  std::map<int64_t, ChunkItem> chunks;
  for (auto &[term, item] : getUnitChunkItems(unit)) {
    if (failed(verifyUnitChunkItem(unit, plan, term, item)))
      return failure();
    // A relayout is always between two other terms (asserted above), so
    // only its successor can be a relayout.
    assert(!(isRelayout(kinds[term]) && isRelayout(kinds[term + 1])) &&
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
  // term's output in view `view`.
  auto passChunk = [&](Operation *built, size_t term, const PlanView &view) {
    auto found = chunks.find(term);
    if (found == chunks.end())
      return;
    built->setAttr(kChunkAttrName,
                   buildChunkAttribute(
                       context, moveChunkPlace(found->second,
                                               plan.termViews[term][1], view)));
  };

  Value current = unit.getArguments().front();
  PlanView currentView = boundary[0];
  DistributedKernelOp producer;
  // The slots of the next kernel, when an edge into it needed them first.
  std::optional<TermSlots> nextSlots;
  if (ends.enter) {
    nextSlots = buildTermSlots(builder, loc, meshAxes.getResults(),
                               plan.plan.assignments[0], plan.termViews[0]);
    DistributedAwait await = buildEdge(
        builder, loc, current, getArgumentSharding(unit),
        unit.getPartitioningAxes(),
        getViewSharding(context, boundary[0], nextSlots->slotOfDigit[0]),
        nextSlots->slots.slots);
    tag(await, numTerms);
    current = await.getValue();
  }
  for (size_t index = 0; index < numTerms;) {
    if (!isRelayout(kinds[index])) {
      const std::array<PlanView, 2> &views = plan.termViews[index];
      TermSlots slots =
          nextSlots ? std::move(*nextSlots)
                    : buildTermSlots(builder, loc, meshAxes.getResults(),
                                     plan.plan.assignments[index], views);
      nextSlots.reset();
      // A kernel before a relayout run yields the run's input view, at which
      // the run's edge runs.
      const PlanView &resultView = index + 1 == numTerms ? boundary[1]
                                   : isRelayout(kinds[index + 1])
                                       ? plan.termViews[index + 1][0]
                                       : views[1];
      producer = buildTermKernel(builder, loc, plan, index, slots, current,
                                 currentView, resultView);
      tag(producer, index);
      passChunk(producer, index, resultView);
      current = producer.getResult(0);
      currentView = resultView;
      ++index;
      continue;
    }

    // No registered rule emits two relayouts in a row today; a run of them
    // merges into one edge.
    size_t first = index;
    size_t end = index;
    for (; end < numTerms && isRelayout(kinds[end]); ++end)
      assert(plan.termViews[end][0] ==
                 (end == first ? currentView : plan.termViews[end - 1][1]) &&
             "a relayout's input is in its producer's view");
    assert(end < numTerms && "a relayout run ends before the plan does");
    const TensorAssignment &from = plan.plan.assignments[first].inputs.front();
    const TensorAssignment &to = plan.plan.assignments[end - 1].outputs.front();
    const PlanView &edgeView = plan.termViews[end - 1][1];
    nextSlots = buildTermSlots(builder, loc, meshAxes.getResults(),
                               plan.plan.assignments[end], plan.termViews[end]);
    if (!sameTensorAssignment(from, to)) {
      DistributedAwait await = buildEdge(
          builder, loc, current, getResultSharding(producer),
          producer.getPartitioningAxes(),
          getViewSharding(context, edgeView, nextSlots->slotOfDigit[0]),
          nextSlots->slots.slots);
      tag(await, first);
      passChunk(await, first, edgeView);
      current = await.getValue();
    }
    currentView = edgeView;
    index = end;
  }
  if (ends.leave) {
    DistributedAwait await =
        buildEdge(builder, loc, current, getResultSharding(producer),
                  producer.getPartitioningAxes(), getResultSharding(unit),
                  unit.getPartitioningAxes());
    tag(await, numTerms + 1);
    current = await.getValue();
  }

  unit.getResult(0).replaceAllUsesWith(current);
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
  // A rejected entry may record no plan to compare with; one reaches here
  // when the search scores a candidate it couldn't price (fail-on-bad-candidate
  // off).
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

// The flat plan `given` (the flat-plan option's, or the guide source's)
// materialized at `contract`, the contract of a unit's body op `op`. Fails,
// with an error at `op`, when `given` doesn't fit the unit.
FailureOr<PlacedFlatPlan> getFlatPlan(Operation *op,
                                      const TermAssignment &contract,
                                      const FlatPlan &given) {
  FailureOr<FlatPlanUnit> flatUnit = getFlatPlanUnit(op, contract);
  if (failed(flatUnit))
    return failure();
  return materializeFlatPlan(*flatUnit, given);
}

// ManifestedUnits::Unit::pricedTerms of a plan whose term `index`, other than
// a relayout, was priced as the entry's term `index + offset`.
std::map<int64_t, unsigned> offsetPricedTerms(const MaterializedPlan &plan,
                                              unsigned offset) {
  std::map<int64_t, unsigned> priced;
  for (auto [index, kind] : llvm::enumerate(plan.plan.kinds))
    if (!isRelayout(kind))
      priced[index] = index + offset;
  return priced;
}

// ManifestedUnits::Unit::pricedTerms of the guide plan `placed`, priced as
// `entry`: each term of a run maps to the entry's term for that run. The entry
// lists a run term per run, in order, with relayout terms between them.
std::map<int64_t, unsigned>
guidePricedTerms(const PlacedFlatPlan &placed,
                 const CostCache::UnitEntry &entry) {
  std::map<int64_t, unsigned> priced;
  size_t run = 0;
  for (auto [index, term] : llvm::enumerate(entry.terms)) {
    if (term.kind != "run")
      continue;
    assert(run < placed.runTerms.size() && "one run term per run of the plan");
    for (size_t planTerm : placed.runTerms[run])
      priced[planTerm] = index;
    ++run;
  }
  assert(run == placed.runTerms.size() && "one run term per run of the plan");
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

// Gives each term of `entry`, a sparse unit's entry, the cut of its term in
// `priced`, its plan priced again with pieces by the manifest. Fails, with an
// error at `op`, when the two pricings differ in price, term count or a
// term's kind or assignment. Both price the same plan, so a difference is a
// pricing fault (for example a canonical atom key that prices differently
// under another ledger's history). Without the agreement, the pieces would
// not belong to the price the search chose the plan at.
LogicalResult addPieces(Operation *op, CostCache::UnitEntry &entry,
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
// fit the unit or its derivation isn't a chain, or when `record`'s entry
// prices the plan otherwise (addPieces).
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
                     lns::PathBudget{}, /*withSteps=*/true,
                     /*withPieces=*/true);
    if (failed(priced))
      return failure();
    assert(!priced->refused && "a placed plan's segments are legal");
    if (record->entry) {
      if (failed(addPieces(op, *record->entry, *priced)))
        return failure();
    } else
      record->entry = sparseEntry(*skeleton, *plan, std::move(*priced));
    // The pricer lists the input ends before the derivation's terms.
    record->pricedTerms =
        offsetPricedTerms(placed->materialized, skeleton->graph.numInputEnds());
  }
  return lowerPlan(unit, ordinal, mesh, placed->materialized,
                   getEndEdges(placed->enter, placed->leave));
}

// The guide source: the flat plan that `query`, in solve mode, prices `unit`
// at, its slots read as `reading`. After a plan search in this context at the
// same key that is the finishing phase's entry; otherwise it is a fresh solve,
// which the query caches. `cached` says which. Fails, with an error at the
// unit, when the unit can't be priced or its budget (`budgetDoublings` below 0)
// is below its tile. `priced` receives the solve's entry.
FailureOr<FlatPlan> getGuidePlan(DistributedKernelOp unit,
                                 const KernelReading &reading,
                                 KernelCostQuery &query, int budgetDoublings,
                                 bool &cached,
                                 std::optional<CostCache::UnitEntry> &priced) {
  KernelCost cost = query.price(unit, reading);
  assert(cost.unit && "a derivation unit's price carries its entry");
  if (cost.unit->refused)
    return unit.emitError()
           << "distributed-manifest-units: " << cost.rejection
           << " (unit-budget-doublings=" << budgetDoublings << ")";
  if (!cost.latency)
    return unit.emitError()
           << "distributed-manifest-units: the unit's guide plan can't be "
              "solved: "
           << cost.rejection;
  assert(cost.unit->source == CostCache::UnitEntry::Source::Guide &&
         cost.unit->flatPlan && "a priced solve-mode unit has a flat plan");
  cached = cost.cached;
  FlatPlan plan = *cost.unit->flatPlan;
  priced = std::move(cost.unit);
  return plan;
}

// The sparse source: the segment plan text that `query`, in solve mode,
// prices `unit` at, its slots read as `reading`. After a plan search in this
// context it is the search's answer, which the search keeps under the unit's
// key; otherwise it is the unit's first answer, which the query caches.
// `cached` says which. Fails, with an error at the unit, when the unit can't
// be priced or its budget (`budgetDoublings` below 0) is below its tile.
// `priced` receives the entry.
FailureOr<std::string>
getSparsePlan(DistributedKernelOp unit, const KernelReading &reading,
              KernelCostQuery &query, int budgetDoublings, bool &cached,
              std::optional<CostCache::UnitEntry> &priced) {
  KernelCost cost = query.price(unit, reading);
  assert(cost.unit && "a derivation unit's price carries its entry");
  if (cost.unit->refused)
    return unit.emitError()
           << "distributed-manifest-units: " << cost.rejection
           << " (unit-budget-doublings=" << budgetDoublings << ")";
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
// form: `flatPlan` when set (given, or the guide source's), otherwise
// `segmentPlan` when set (given, or the sparse source's), otherwise the fixed
// plan. `reading` gives the unit's slots (meshFromKernel).
//
// A non-null `record` receives the unit's priced entry and which of its terms
// each manifested term was priced as: the fixed plan's entry when one was
// cached, the guide or sparse source's (already in `record`), or the given
// segment plan's, priced here. A given flat plan has none.
LogicalResult manifestUnit(DistributedKernelOp unit, int64_t ordinal,
                           const KernelReading &reading, const CostSetup &setup,
                           const MeshCostParams &meshParams,
                           const std::optional<FlatPlan> &flatPlan,
                           const std::optional<GivenSegmentPlan> &segmentPlan,
                           CostCache::ManifestedUnits::Unit *record) {
  Operation *op = &unit.getBody().front().front();
  FailureOr<TermAssignment> contract = assignmentFromIR(op, reading);
  if (failed(contract))
    return failure();
  auto mesh =
      resolveSymbolOpFromAttr<PhysicalMeshOp>(unit, contract->mesh.symbol);
  assert(succeeded(mesh) && "the contract's mesh symbol names a PhysicalMesh");

  if (flatPlan) {
    FailureOr<PlacedFlatPlan> placed = getFlatPlan(op, *contract, *flatPlan);
    if (failed(placed))
      return failure();
    if (record && record->entry)
      record->pricedTerms = guidePricedTerms(*placed, *record->entry);
    return lowerPlan(unit, ordinal, *mesh, placed->materialized,
                     getEndEdges(placed->enter, placed->leave));
  }
  if (segmentPlan)
    return manifestSegmentPlan(unit, ordinal, op, *contract, *mesh,
                               *segmentPlan, setup, meshParams, record);
  std::optional<CostCache::UnitEntry> priced;
  FailureOr<MaterializedPlan> plan =
      getFixedPlan(unit, op, *contract, setup, meshParams, priced);
  if (failed(plan))
    return failure();
  if (record && priced) {
    record->entry = std::move(priced);
    record->pricedTerms = offsetPricedTerms(*plan, 0);
  }
  return lowerPlan(unit, ordinal, *mesh, *plan, EndEdges{});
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
          << "' (known: fixed, explored, guide, sparse)";
      return signalPassFailure();
    }
    std::optional<FlatPlan> given;
    if (!flatPlan.empty()) {
      FailureOr<FlatPlan> parsed = lns::parsePlan(StringRef(flatPlan));
      if (failed(parsed)) {
        emitError(getOperation().getLoc())
            << "distributed-manifest-units: malformed flat-plan '" << flatPlan
            << "': expected " << lns::kPlanFormHint;
        return signalPassFailure();
      }
      if (*source != UnitPlans::Fixed) {
        emitError(getOperation().getLoc())
            << "distributed-manifest-units: flat-plan replaces the units' "
               "plan source, so it doesn't go with unit-plans="
            << unitPlans;
        return signalPassFailure();
      }
      given = std::move(*parsed);
    }
    std::optional<GivenSegmentPlan> givenSegmentPlan;
    if (!imposeTies.empty() && segmentPlan.empty()) {
      emitError(getOperation().getLoc())
          << "distributed-manifest-units: impose-ties goes only with "
             "segment-plan, whose skeleton it ties";
      return signalPassFailure();
    }
    if (!segmentPlan.empty()) {
      if (given) {
        emitError(getOperation().getLoc())
            << "distributed-manifest-units: flat-plan and segment-plan each "
               "give the units' plan: give at most one";
        return signalPassFailure();
      }
      if (*source != UnitPlans::Fixed) {
        emitError(getOperation().getLoc())
            << "distributed-manifest-units: segment-plan replaces the units' "
               "plan source, so it doesn't go with unit-plans="
            << unitPlans;
        return signalPassFailure();
      }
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
    // Solve mode: no frontiers.
    GuideUnitOptions guide{unitBudgetDoublings, finishLevel};
    // Even without units, so that a pipeline given bad options fails on any
    // input.
    std::optional<std::string> optionsError =
        *source == UnitPlans::Guide ? guideUnitOptionsError(guide)
        : *source == UnitPlans::Sparse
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
    if (*source == UnitPlans::Explored) {
      emitError(units.front().getLoc())
          << "distributed-manifest-units: the units were priced from explored "
             "plans, which this pass cannot lower yet";
      return signalPassFailure();
    }
    FailureOr<CostSetup> setup = resolveCostSetup(getOperation());
    if (failed(setup))
      return signalPassFailure();
    MeshCostParams meshParams = meshCostParamsFromPhysicalMesh(setup->mesh);
    // One query for every unit. Through the context, a guide query's solves
    // share guide stores and path pricings with the plan search's, and a
    // sparse query reads the unit entries the search kept.
    std::optional<KernelCostQuery> guideQuery, sparseQuery;
    if (*source == UnitPlans::Guide)
      guideQuery.emplace(*setup, meshParams, "", UnitPlans::Guide, guide);
    if (*source == UnitPlans::Sparse)
      sparseQuery.emplace(*setup, meshParams, "", UnitPlans::Sparse,
                          GuideUnitOptions{},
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
      std::optional<FlatPlan> unitPlan = given;
      CostCache::ManifestedUnits::Unit &unitRecord =
          record.units.emplace_back();
      if (guideQuery) {
        bool cached = false;
        FailureOr<FlatPlan> solved =
            getGuidePlan(unit, *reading, *guideQuery, unitBudgetDoublings,
                         cached, unitRecord.entry);
        if (failed(solved))
          return signalPassFailure();
        ++(cached ? numUnitsCached : numUnitsSolved);
        unitPlan = std::move(*solved);
      }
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
                              unitPlan, unitSegmentPlan,
                              recordUnitEntries ? &unitRecord : nullptr)))
        return signalPassFailure();
    }
    if (recordUnitEntries)
      cache.setManifestedUnits(getOperation(), std::move(record));
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
