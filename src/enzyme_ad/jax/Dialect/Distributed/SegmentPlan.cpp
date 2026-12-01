#include "SegmentPlan.h"

#include "Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"

#include "llvm/ADT/StringExtras.h"

#include <limits>
#include <numeric>

namespace mlir::enzyme::distributed {

namespace {

// Disjoint sets over 0..n-1 whose representative is the lowest member.
class DisjointSets {
public:
  explicit DisjointSets(size_t size) : parents(size) {
    std::iota(parents.begin(), parents.end(), size_t(0));
  }

  size_t find(size_t member) {
    while (parents[member] != member)
      member = parents[member] = parents[parents[member]];
    return member;
  }

  void merge(size_t lhs, size_t rhs) {
    size_t lhsRoot = find(lhs), rhsRoot = find(rhs);
    if (lhsRoot > rhsRoot)
      std::swap(lhsRoot, rhsRoot);
    parents[rhsRoot] = lhsRoot;
  }

private:
  SmallVector<size_t> parents;
};

size_t getNumBoundaries(const TermAssignment &assignment) {
  return assignment.inputs.size() + assignment.outputs.size();
}

// The tensor at boundary `position`: the inputs, then the outputs.
const TensorAssignment &getBoundary(const TermAssignment &assignment,
                                    size_t position) {
  size_t numInputs = assignment.inputs.size();
  return position < numInputs ? assignment.inputs[position]
                              : assignment.outputs[position - numInputs];
}

std::string getBoundaryName(size_t numInputs, size_t position) {
  bool isOutput = position >= numInputs;
  return getTensorPositionName(isOutput,
                               isOutput ? position - numInputs : position);
}

// The operator axes of boundary `position`'s dimension `dimension`,
// major-first.
ArrayRef<int64_t> getDimensionAxes(OperatorAxesAttr roles, size_t numInputs,
                                   size_t position, int64_t dimension) {
  bool isOutput = position >= numInputs;
  return roles.getMappings(isOutput)[isOutput ? position - numInputs : position]
      .getDimMappings()[dimension]
      .getFactorIndices();
}

bool carriesAxis(OperatorAxesAttr roles, size_t numInputs, size_t position,
                 int64_t axis) {
  bool isOutput = position >= numInputs;
  return llvm::any_of(
      roles.getMappings(isOutput)[isOutput ? position - numInputs : position]
          .getDimMappings(),
      [&](sdy::DimMappingAttr dimension) {
        return llvm::is_contained(dimension.getFactorIndices(), axis);
      });
}

// A digit of an operator axis: its stride within the axis and its extent.
struct AxisDigit {
  int64_t axis, stride, extent;

  bool operator==(const AxisDigit &other) const {
    return axis == other.axis && stride == other.stride &&
           extent == other.extent;
  }
};

// The operator axis digit that `tensor`'s digit at `place` is, on boundary
// `position`: the axis of its dimension it starts in, when its borders cut
// that axis into digits (applyCutsSorted). None when it straddles two axes or
// cuts its axis off a divisibility chain.
std::optional<AxisDigit> getAxisDigit(OperatorAxesAttr roles, size_t numInputs,
                                      size_t position,
                                      const TensorAssignment &tensor,
                                      DigitPlace place) {
  int64_t stride = getDigitWeight(tensor, place);
  int64_t extent = getDigitExtent(tensor, place);
  int64_t axisStride = 1;
  for (int64_t axis : llvm::reverse(
           getDimensionAxes(roles, numInputs, position, place.dimension))) {
    int64_t axisExtent = roles.getAxisExtent(axis);
    if (stride < axisStride * axisExtent) {
      if (stride % axisStride != 0)
        return std::nullopt;
      axis::FactorCuts cuts = axis::getFactorCuts(extent, stride / axisStride);
      if (cuts.high > static_cast<uint64_t>(axisExtent) ||
          failed(axis::applyCutsSorted(axisExtent, {cuts.low, cuts.high})))
        return std::nullopt;
      return AxisDigit{axis, stride / axisStride, extent};
    }
    axisStride *= axisExtent;
  }
  return std::nullopt;
}

} // namespace

FailureOr<DerivationUnit> getDerivationUnit(Operation *op,
                                            const TermAssignment &contract,
                                            bool *unexpressible) {
  FailureOr<TypedDescription> described = describe(op);
  if (failed(described))
    return failure();
  const GrammarDescription &description = described->description;
  const GrammarKindEntry *entry =
      getGrammarRegistry(op->getContext()).lookup(description.kind.getValue());
  if (!entry)
    return op->emitError()
           << "segment plans are for operators of registered grammar kinds, "
              "not "
           << description.kind.getValue();
  SmallVector<int64_t> batchAxes;
  if (entry->peelBatch)
    batchAxes =
        entry->peelBatch(description.axes, description.params).batchAxes;

  DerivationUnit unit;
  unit.op = op;
  unit.contract = refineToPrimeDigits(refineToPrimeMesh(contract));
  OperatorAxesAttr roles = description.axes;
  size_t numInputs = unit.contract.inputs.size();
  size_t numBoundaries = getNumBoundaries(unit.contract);
  unit.cells.resize(numBoundaries);
  unit.frozen.assign(unit.contract.mesh.digits.size(), std::nullopt);
  for (auto [meshDigit, digit] : llvm::enumerate(unit.contract.mesh.digits)) {
    if (digit.extent < 2)
      continue;
    // What the mesh digit holds on each boundary, and the first batch digit.
    SmallVector<std::optional<AxisDigit>> held(numBoundaries);
    std::optional<size_t> batchPosition;
    for (size_t position = 0; position < numBoundaries; ++position) {
      const TensorAssignment &tensor = getBoundary(unit.contract, position);
      std::optional<DigitPlace> place = tensor.layout[meshDigit];
      if (!place)
        continue;
      held[position] = getAxisDigit(roles, numInputs, position, tensor, *place);
      if (!held[position]) {
        if (unexpressible)
          *unexpressible = true;
        return op->emitError()
               << "not yet implemented: a segment plan over a unit whose mesh "
                  "digit "
               << meshDigit << " holds a digit of "
               << getBoundaryName(numInputs, position)
               << " that isn't a digit of one operator axis";
      }
      if (!batchPosition && llvm::is_contained(batchAxes, held[position]->axis))
        batchPosition = position;
    }
    if (!batchPosition) {
      unit.maskDigits.push_back(meshDigit);
      for (size_t position = 0; position < numBoundaries; ++position)
        unit.cells[position].push_back(
            getBoundary(unit.contract, position).layout[meshDigit]);
      continue;
    }
    // A batch digit stays where the contract holds it, so every boundary
    // that carries its axis must hold it there.
    const AxisDigit &batch = *held[*batchPosition];
    for (size_t position = 0; position < numBoundaries; ++position) {
      bool consistent =
          held[position] ? *held[position] == batch
                         : !carriesAxis(roles, numInputs, position, batch.axis);
      if (!consistent) {
        if (unexpressible)
          *unexpressible = true;
        return op->emitError()
               << "not yet implemented: a segment plan over a unit whose mesh "
                  "digit "
               << meshDigit << " holds a batch digit on "
               << getBoundaryName(numInputs, *batchPosition)
               << " but not the same digit on "
               << getBoundaryName(numInputs, position);
      }
    }
    unit.frozen[meshDigit] = BoundaryPlace{
        *batchPosition,
        *getBoundary(unit.contract, *batchPosition).layout[meshDigit]};
  }
  return unit;
}

namespace {

// The digits of `tensor`'s dimension `dimension`, recut to `planExtents` (its
// plan digits, major-first) on each stretch the two cut in different orders
// that no unit of the skeleton's shape can hold, as 5*3 against 3*5. Such a
// stretch indexes the same local block whichever order cuts it.
//
// A digit can be held only by a mesh digit of its own extent, so a stretch
// with no digit of a mask digit's extent (`maskExtents`) and no held digit
// (a frozen one) is unheld in every unit that shares the skeleton: the recut
// depends only on what the shape fixes. Both sides are cut to primes, so a
// stretch has as many digits on each side, every digit keeps its index, and
// the digits outside a stretch keep their strides.
SmallVector<int64_t> recutUnheldStretches(const TensorAssignment &tensor,
                                          int64_t dimension,
                                          ArrayRef<uint64_t> planExtents,
                                          ArrayRef<int64_t> maskExtents) {
  SmallVector<int64_t> extents = tensor.dims[dimension];
  SmallVector<uint64_t> contractExtents(extents.begin(), extents.end());
  auto mayBeHeld = [&](const axis::SplitExtentSlice &slice) {
    int64_t index = slice.extentIdx;
    return llvm::is_contained(maskExtents, extents[index]) ||
           getHoldingMeshDigit(tensor, DigitPlace{dimension, index});
  };
  for (const axis::ExtentPiece &piece :
       axis::alignExtents(contractExtents, planExtents)) {
    if (piece.aligned() || llvm::any_of(piece.lhs, mayBeHeld))
      continue;
    assert(piece.lhs.size() == piece.rhs.size() &&
           "a stretch of primes has as many digits on both sides");
    for (auto [contractSlice, planSlice] :
         llvm::zip_equal(piece.lhs, piece.rhs))
      extents[contractSlice.extentIdx] = planExtents[planSlice.extentIdx];
  }
  return extents;
}

// Fills `skeleton.boundaryDims` and `skeleton.boundaryPlaces`: each boundary
// dimension's contract digits, recut where no unit can hold them
// (recutUnheldStretches), line up one to one with its plan digits, the atoms
// of its operator axes' roots (both are cut to primes, major-first). Fails,
// with an error, where a dimension cuts the two in different orders on a
// stretch a unit may hold.
LogicalResult readBoundaryPlaces(const DerivationUnit &unit,
                                 Skeleton &skeleton) {
  const GeneralPlan &plan = skeleton.plan;
  size_t numInputs = unit.contract.inputs.size();
  SmallVector<int64_t> maskExtents =
      llvm::map_to_vector(unit.maskDigits, [&](size_t meshDigit) {
        return unit.contract.mesh.digits[meshDigit].extent;
      });
  for (size_t position = 0, count = getNumBoundaries(unit.contract);
       position < count; ++position) {
    const TensorAssignment &tensor = getBoundary(unit.contract, position);
    assert(tensor.localOrder ==
               getNaturalLocalOrder(tensor.dims, tensor.layout) &&
           "a unit's unheld digits of a dimension are one local run");
    SmallVector<SmallVector<int64_t>> &dims =
        skeleton.boundaryDims.emplace_back();
    DenseMap<PlanDigit, DigitPlace> &places =
        skeleton.boundaryPlaces.emplace_back();
    for (int64_t dimension = 0, rank = tensor.dims.size(); dimension < rank;
         ++dimension) {
      SmallVector<PlanDigit> digits;
      for (int64_t axis :
           getDimensionAxes(plan.operatorRoles, numInputs, position, dimension))
        llvm::append_range(digits, plan.digits.rootAtoms[axis]);
      SmallVector<uint64_t> digitExtents = llvm::map_to_vector(
          digits, [&](PlanDigit digit) { return plan.digits.extents[digit]; });
      SmallVector<int64_t> &extents = dims.emplace_back(
          recutUnheldStretches(tensor, dimension, digitExtents, maskExtents));
      SmallVector<uint64_t> contractExtents(extents.begin(), extents.end());
      for (const axis::ExtentPiece &piece :
           axis::alignExtents(contractExtents, digitExtents)) {
        if (!piece.aligned() ||
            piece.lhs.front().subExtent !=
                contractExtents[piece.lhs.front().extentIdx])
          return unit.op->emitError()
                 << "not yet implemented: a segment plan whose "
                 << getBoundaryName(numInputs, position) << " dimension "
                 << dimension
                 << " cuts its contract digits and its plan digits in "
                    "different orders";
        places[digits[piece.rhs.front().extentIdx]] = DigitPlace{
            dimension, static_cast<int64_t>(piece.lhs.front().extentIdx)};
      }
    }
  }
  return success();
}

bool sameDerivation(const Derivation &lhs, const Derivation &rhs) {
  return lhs.step.key == rhs.step.key && lhs.step.index == rhs.step.index &&
         llvm::equal(lhs.children, rhs.children, sameDerivation);
}

// Checks that each rule step of `derivation` gives the occurrences it ties
// one derivation, numbering the steps in pre-order from `nextStep`. Fails,
// with an error at `loc`, at the first step whose tied occurrences differ.
// Ties only restrict which plans the search proposes, so materializing an
// untied derivation is fine; a segment plan needs them equal to tie them.
LogicalResult checkTiedDerivations(BottomUpExpander &expander,
                                   const Derivation &derivation,
                                   size_t &nextStep, Location loc) {
  size_t index = nextStep++;
  if (derivation.children.empty())
    return success();
  for (const Derivation &child : derivation.children)
    if (failed(checkTiedDerivations(expander, child, nextStep, loc)))
      return failure();
  for (ArrayRef<unsigned> tied : getStepTies(expander, derivation.step)) {
    unsigned first = tied.front();
    for (unsigned other : tied.drop_front()) {
      if (sameDerivation(derivation.children[first],
                         derivation.children[other]))
        continue;
      std::string step;
      llvm::raw_string_ostream os(step);
      printStep(os, expander, derivation.step);
      return emitError(loc)
             << "derivation step " << index << " (" << step << ") ties its "
             << "terms " << first << " and " << other
             << ", but their derivations differ";
    }
  }
  return success();
}

// Appends to `ties` the tie classes of `derivation`'s leaves, numbered from
// `firstLeaf` in pre-order (the IR order of the terms). A rule tie between
// two occurrences ties their derivations' leaves one to one, which their
// equal derivations (checkTiedDerivations) make well defined. Returns the
// number of leaves.
unsigned addLeafTies(BottomUpExpander &expander, const Derivation &derivation,
                     unsigned firstLeaf,
                     SmallVector<SmallVector<unsigned>> &ties) {
  if (derivation.children.empty())
    return 1;
  SmallVector<unsigned> offsets, widths;
  unsigned count = 0;
  for (const Derivation &child : derivation.children) {
    offsets.push_back(firstLeaf + count);
    widths.push_back(addLeafTies(expander, child, firstLeaf + count, ties));
    count += widths.back();
  }
  for (ArrayRef<unsigned> tied : getStepTies(expander, derivation.step))
    for (unsigned leaf = 0; leaf < widths[tied.front()]; ++leaf)
      ties.push_back(llvm::map_to_vector(tied, [&](unsigned occurrence) {
        return offsets[occurrence] + leaf;
      }));
  return count;
}

// The tie classes of the plan's terms: the rules' (addLeafTies) and
// `imposedTies`, with classes sharing a term merged. Fails, with an error at
// `op`, for tied occurrences with different derivations, and for an imposed
// tie naming a term out of range, a relayout, or terms of different keys.
FailureOr<SmallVector<SmallVector<unsigned>>>
collectTies(Operation *op, const GeneralPlan &plan,
            ArrayRef<StepChoice> choices,
            ArrayRef<SmallVector<unsigned>> imposedTies) {
  SmallVector<SmallVector<unsigned>> ties;
  {
    DerivationCache::Access access = getDerivationCache(op->getContext()).use();
    FailureOr<TypedDescription> described = describe(op);
    assert(succeeded(described) && "the plan's operator is described");
    KeyId key = internKey(access, op, described->description).id;
    FailureOr<Derivation> derivation =
        buildDerivation(access.expander, key, choices, op->getLoc());
    assert(succeeded(derivation) &&
           "the plan was materialized from the same choices");
    size_t nextStep = 0;
    if (failed(checkTiedDerivations(access.expander, *derivation, nextStep,
                                    op->getLoc())))
      return failure();
    [[maybe_unused]] unsigned leaves =
        addLeafTies(access.expander, *derivation, 0, ties);
    assert(leaves == plan.terms.size() && "each leaf is one term");
  }
  assert(llvm::all_of(ties,
                      [&](ArrayRef<unsigned> tied) {
                        return llvm::none_of(tied, [&](unsigned term) {
                          return isRelayout(plan.terms[term]);
                        });
                      }) &&
         "a rule ties no relayout, which has no layout to share");
  for (ArrayRef<unsigned> tied : imposedTies) {
    for (unsigned term : tied) {
      if (term >= plan.terms.size())
        return op->emitError()
               << "an imposed tie names term " << term
               << ", but the derivation has " << plan.terms.size() << " terms";
      if (isRelayout(plan.terms[term]))
        return op->emitError() << "an imposed tie names term " << term
                               << ", a relayout, which has no layout to share";
      if (plan.keys[term] != plan.keys[tied.front()])
        return op->emitError()
               << "an imposed tie joins terms " << tied.front() << " and "
               << term << " of different keys: " << plan.keys[tied.front()]
               << " and " << plan.keys[term];
    }
    ties.push_back(SmallVector<unsigned>(tied));
  }

  DisjointSets terms(plan.terms.size());
  for (ArrayRef<unsigned> tied : ties)
    for (unsigned term : tied)
      terms.merge(tied.front(), term);
  SmallVector<SmallVector<unsigned>> classes;
  DenseMap<size_t, size_t> classOfRoot;
  for (unsigned term = 0; term < plan.terms.size(); ++term) {
    auto [found, inserted] =
        classOfRoot.try_emplace(terms.find(term), classes.size());
    if (inserted)
      classes.emplace_back();
    classes[found->second].push_back(term);
  }
  llvm::erase_if(classes,
                 [](ArrayRef<unsigned> tied) { return tied.size() < 2; });
  return classes;
}

// The tensor positions of `term`, inputs then outputs, as tensor indices.
SmallVector<unsigned>
getTermTensors(GrammarTermOp term,
               const DenseMap<Operation *, unsigned> &tensorIndex) {
  SmallVector<unsigned> tensors;
  for (bool isOutput : {false, true})
    for (int64_t position = 0, count = isOutput ? term.getOutputs().size()
                                                : term.getInputs().size();
         position < count; ++position)
      tensors.push_back(tensorIndex.lookup(term.getTensor(isOutput, position)));
  return tensors;
}

// Joins the digits of the terms of each tie class of `segment` into stars:
// role digits by tensor position, dimension and digit index, batch digits by
// their order on input 0. A pair is left unjoined when the digits have
// different extents, when the join would put two digits of one tensor in one
// star, or when either digit's star holds a frozen digit (`frozenDigits`).
void pairTiedDigits(const GeneralPlan &plan,
                    const SegmentGraph::Segment &segment,
                    ArrayRef<unsigned> tied,
                    ArrayRef<std::optional<PlanDigit>> frozenDigits,
                    DisjointSets &stars) {
  auto tensorDigits =
      llvm::map_to_vector(segment.tensors, [&](unsigned tensor) {
        return plan.digits.tensorAtoms.lookup(plan.tensors[tensor]);
      });
  auto pair = [&](PlanDigit lhs, PlanDigit rhs) {
    if (plan.digits.extents[lhs] != plan.digits.extents[rhs])
      return;
    size_t lhsRoot = stars.find(lhs), rhsRoot = stars.find(rhs);
    if (lhsRoot == rhsRoot)
      return;
    // A frozen digit's star is never held by a layout, so joining it would
    // take the other digit out of every layout too.
    if (llvm::any_of(frozenDigits, [&](std::optional<PlanDigit> frozen) {
          return frozen && (stars.find(*frozen) == lhsRoot ||
                            stars.find(*frozen) == rhsRoot);
        }))
      return;
    for (ArrayRef<PlanDigit> digits : tensorDigits)
      if (llvm::count_if(digits, [&](PlanDigit digit) {
            size_t root = stars.find(digit);
            return root == lhsRoot || root == rhsRoot;
          }) > 1)
        return;
    stars.merge(lhs, rhs);
  };
  GrammarTermOp first = plan.terms[tied.front()];
  const auto &firstRoles = plan.digits.roleDims.find(first)->second;
  for (unsigned index : tied.drop_front()) {
    GrammarTermOp other = plan.terms[index];
    const auto &otherRoles = plan.digits.roleDims.find(other)->second;
    for (auto [firstPosition, otherPosition] :
         llvm::zip_equal(firstRoles, otherRoles))
      for (auto [firstDimension, otherDimension] :
           llvm::zip_equal(firstPosition, otherPosition))
        for (auto [lhs, rhs] : llvm::zip_equal(firstDimension, otherDimension))
          pair(lhs, rhs);
    if (!first.getInputs().empty())
      for (auto [lhs, rhs] :
           llvm::zip_equal(getInputBatchDigits(plan, first, 0),
                           getInputBatchDigits(plan, other, 0)))
        pair(lhs, rhs);
  }
}

// Plan digits a term aligns, each with the lowest of its class: a relayout's
// dimensions in order, any other term's aligned dimensions
// (alignedDimensionsOf). Two aligned dimensions join their digits where
// alignExtents cuts them one to one.
//
// Known limit: this reads Alignment::MinimalUnits, while collective
// atomization falls back to Alignment::Greedy for a collective whose minimal
// units cut a mesh axis at borders that don't nest. The lineage can then join
// a digit that the emitted collective keeps inside an indivisible piece, so
// the search prices that digit as free when it isn't. The IR stays correct.
SmallVector<PlanDigit> readLineage(const GeneralPlan &plan) {
  const PlanDigits &digits = plan.digits;
  DisjointSets lineage(digits.extents.size());
  const GrammarRegistry &registry =
      getGrammarRegistry(plan.derivationIR->getContext());
  auto join = [&](ArrayRef<PlanDigit> input, ArrayRef<PlanDigit> output) {
    auto extentsOf = [&](ArrayRef<PlanDigit> list) {
      return llvm::map_to_vector(
          list, [&](PlanDigit digit) { return digits.extents[digit]; });
    };
    for (const axis::ExtentPiece &piece :
         axis::alignExtents(extentsOf(input), extentsOf(output)))
      if (piece.aligned())
        lineage.merge(input[piece.lhs.front().extentIdx],
                      output[piece.rhs.front().extentIdx]);
  };
  for (GrammarTermOp term : plan.terms) {
    if (term.getInputs().size() != 1 || term.getOutputs().size() != 1)
      continue;
    const auto &roleDims = digits.roleDims.find(term)->second;
    if (isRelayout(term)) {
      for (auto [input, output] : llvm::zip_equal(roleDims[0], roleDims[1]))
        join(input, output);
      continue;
    }
    const GrammarKindEntry *entry = registry.lookup(term.getKind());
    if (!entry)
      continue;
    for (auto [input, output] : alignedDimensionsOf(*entry, term.getRoles()))
      join(roleDims[0][input], roleDims[1][output]);
  }
  return llvm::map_to_vector(llvm::seq<size_t>(0, digits.extents.size()),
                             [&](size_t digit) { return lineage.find(digit); });
}

// The segment graph of `plan` with `tieClasses` merged (see SegmentGraph).
// Ties join no star of a digit in `frozenDigits`.
SegmentGraph readSegmentGraph(const GeneralPlan &plan,
                              ArrayRef<SmallVector<unsigned>> tieClasses,
                              ArrayRef<std::optional<PlanDigit>> frozenDigits) {
  SegmentGraph graph;
  graph.tieClasses = llvm::to_vector(tieClasses);
  DenseMap<Operation *, unsigned> tensorIndex;
  for (auto [index, tensor] : llvm::enumerate(plan.tensors))
    tensorIndex[tensor] = index;

  // Tensors joined through non-relayout terms, then through ties.
  DisjointSets tensors(plan.tensors.size());
  for (GrammarTermOp term : plan.terms) {
    if (isRelayout(term))
      continue;
    SmallVector<unsigned> termTensors = getTermTensors(term, tensorIndex);
    for (unsigned tensor : termTensors)
      tensors.merge(termTensors.front(), tensor);
  }
#ifndef NDEBUG
  for (GrammarTermOp term : plan.terms)
    if (isRelayout(term)) {
      SmallVector<unsigned> termTensors = getTermTensors(term, tensorIndex);
      assert(tensors.find(termTensors[0]) != tensors.find(termTensors[1]) &&
             "a rule puts a relayout only between two segments");
    }
#endif
  for (ArrayRef<unsigned> tied : tieClasses)
    for (unsigned term : tied)
      tensors.merge(getTermTensors(plan.terms[tied.front()], tensorIndex)[0],
                    getTermTensors(plan.terms[term], tensorIndex)[0]);

  // Representatives are the lowest tensor, so segments come in the order of
  // their first tensor.
  DenseMap<size_t, unsigned> segmentOfRoot;
  for (unsigned tensor = 0; tensor < plan.tensors.size(); ++tensor) {
    auto [found, inserted] =
        segmentOfRoot.try_emplace(tensors.find(tensor), graph.segments.size());
    if (inserted)
      graph.segments.emplace_back();
    graph.segmentOfTensor.push_back(found->second);
    graph.segments[found->second].tensors.push_back(tensor);
  }
  for (auto [index, term] : llvm::enumerate(plan.terms)) {
    SmallVector<unsigned> termTensors = getTermTensors(term, tensorIndex);
    if (isRelayout(term)) {
      graph.handoffs.push_back(SegmentGraph::Handoff{
          static_cast<unsigned>(index), graph.segmentOfTensor[termTensors[0]],
          graph.segmentOfTensor[termTensors[1]]});
      continue;
    }
    graph.segments[graph.segmentOfTensor[termTensors.front()]].terms.push_back(
        index);
  }
  for (bool isOutput : {false, true})
    for (auto [position, tensor] :
         llvm::enumerate(isOutput ? plan.outputs : plan.inputs)) {
      unsigned index = tensorIndex.lookup(tensor);
      graph.ends.push_back(
          SegmentGraph::End{isOutput, static_cast<unsigned>(position), index,
                            graph.segmentOfTensor[index]});
    }

  // Stars: each segment's digits, joined by its ties.
  for (auto [segmentIndex, segment] : llvm::enumerate(graph.segments)) {
    DisjointSets stars(plan.digits.extents.size());
    for (ArrayRef<unsigned> tied : tieClasses) {
      unsigned firstTensor =
          getTermTensors(plan.terms[tied.front()], tensorIndex).front();
      if (graph.segmentOfTensor[firstTensor] == segmentIndex)
        pairTiedDigits(plan, segment, tied, frozenDigits, stars);
    }
    SmallVector<PlanDigit> digits;
    for (unsigned tensor : segment.tensors)
      llvm::append_range(digits,
                         plan.digits.tensorAtoms.lookup(plan.tensors[tensor]));
    llvm::sort(digits);
    digits.erase(llvm::unique(digits), digits.end());
    DenseMap<size_t, Star> starOfRoot;
    for (PlanDigit digit : digits) {
      auto [found, inserted] =
          starOfRoot.try_emplace(stars.find(digit), segment.stars.size());
      if (inserted)
        segment.stars.emplace_back(segment.tensors.size(), std::nullopt);
      for (auto [index, tensor] : llvm::enumerate(segment.tensors))
        if (llvm::is_contained(
                plan.digits.tensorAtoms.lookup(plan.tensors[tensor]), digit))
          segment.stars[found->second][index] = digit;
    }
  }
  graph.lineage = readLineage(plan);
  return graph;
}

// The plan digit of the contract digit at `place` of boundary `position`.
PlanDigit getBoundaryDigit(const Skeleton &skeleton, size_t position,
                           DigitPlace place) {
  for (auto [digit, digitPlace] : skeleton.boundaryPlaces[position])
    if (digitPlace == place)
      return digit;
  llvm_unreachable("a held contract digit is one plan digit");
}

// The lowest plan digit of a star.
PlanDigit getStarName(ArrayRef<std::optional<PlanDigit>> star) {
  PlanDigit lowest = std::numeric_limits<PlanDigit>::max();
  for (std::optional<PlanDigit> digit : star)
    if (digit)
      lowest = std::min(lowest, *digit);
  return lowest;
}

} // namespace

TermAssignment getReplicatedContract(Operation *op, PhysicalMeshOp mesh) {
  TermAssignment contract;
  contract.mesh.symbol = FlatSymbolRefAttr::get(mesh.getSymNameAttr());
  for (auto [axis, type] : llvm::enumerate(getPhysicalAxes(mesh)))
    contract.mesh.digits.push_back(
        {axis, 1, static_cast<int64_t>(type.getExtent())});
  auto replicated = [&](Type type) {
    TensorAssignment tensor;
    for (int64_t size : cast<ShapedType>(type).getShape())
      tensor.dims.push_back({size});
    tensor.layout.assign(contract.mesh.digits.size(), std::nullopt);
    tensor.localOrder = getNaturalLocalOrder(tensor.dims, tensor.layout);
    return tensor;
  };
  for (Type type : op->getOperandTypes())
    contract.inputs.push_back(replicated(type));
  for (Type type : op->getResultTypes())
    contract.outputs.push_back(replicated(type));
  return contract;
}

FailureOr<Skeleton> buildSkeleton(const DerivationUnit &unit,
                                  PhysicalMeshOp mesh,
                                  ArrayRef<StepChoice> choices,
                                  ArrayRef<SmallVector<unsigned>> imposedTies,
                                  bool *unexpressible) {
  FailureOr<GeneralPlan> plan = materializeGeneralPlan(unit.op, mesh, choices);
  if (failed(plan))
    return failure();
  Skeleton skeleton;
  skeleton.choices = llvm::to_vector(choices);
  skeleton.plan = std::move(*plan);
  skeleton.maskDigits = unit.maskDigits;
  // The terms are laid out on the contract's mesh, which the ends use.
  // materializeGeneralPlan lays them out on the physical mesh's primes.
  GeneralPlan &general = skeleton.plan;
  assert(general.mesh.symbol == unit.contract.mesh.symbol &&
         "the unit's contract is on `mesh`");
  general.mesh = unit.contract.mesh;
  general.maskDigits.clear();
  for (auto [index, digit] : llvm::enumerate(general.mesh.digits))
    if (digit.extent >= 2)
      general.maskDigits.push_back(index);
  if (failed(readBoundaryPlaces(unit, skeleton))) {
    if (unexpressible)
      *unexpressible = true;
    return failure();
  }
  skeleton.frozenDigits = llvm::map_to_vector(
      unit.frozen,
      [&](const std::optional<BoundaryPlace> &frozen)
          -> std::optional<PlanDigit> {
        if (!frozen)
          return std::nullopt;
        return getBoundaryDigit(skeleton, frozen->position, frozen->place);
      });
  FailureOr<SmallVector<SmallVector<unsigned>>> ties =
      collectTies(unit.op, general, choices, imposedTies);
  if (failed(ties))
    return failure();
  skeleton.graph = readSegmentGraph(general, *ties, skeleton.frozenDigits);
  return skeleton;
}

FailureOr<SmallVector<SmallVector<unsigned>>>
parseImposedTies(StringRef text, function_ref<InFlightDiagnostic()> emitError) {
  SmallVector<SmallVector<unsigned>> classes;
  if (text.empty())
    return classes;
  SmallVector<StringRef> pieces;
  text.split(pieces, ';');
  for (StringRef piece : pieces) {
    SmallVector<StringRef> terms;
    piece.split(terms, ',');
    SmallVector<unsigned> &tied = classes.emplace_back();
    for (StringRef term : terms)
      if (term.trim().getAsInteger(10, tied.emplace_back()))
        return emitError() << "expected classes separated by `;`, each term "
                              "indices separated by `,`";
  }
  return classes;
}

bool SegmentPlan::operator==(const SegmentPlan &other) const {
  return layouts == other.layouts &&
         llvm::equal(choices, other.choices,
                     [](const StepChoice &lhs, const StepChoice &rhs) {
                       return lhs.rule == rhs.rule && lhs.choice == rhs.choice;
                     });
}

Holding holdingOf(const DerivationUnit &unit, const Skeleton &skeleton,
                  unsigned tensor, ArrayRef<JointLayout> layouts) {
  const GeneralPlan &plan = skeleton.plan;
  Holding holding(plan.digits.extents.size(), std::nullopt);
  unsigned segmentIndex = skeleton.graph.segmentOfTensor[tensor];
  const SegmentGraph::Segment &segment = skeleton.graph.segments[segmentIndex];
  size_t index = llvm::find(segment.tensors, tensor) - segment.tensors.begin();
  auto hold = [&](PlanDigit digit, size_t meshDigit) {
    assert(!holding[digit] && "a layout holds no star twice, nor a frozen "
                              "digit's");
    holding[digit] = meshDigit;
  };
  for (auto [meshDigit, star] :
       llvm::zip_equal(unit.maskDigits, layouts[segmentIndex]))
    if (star)
      if (std::optional<PlanDigit> digit = segment.stars[*star][index])
        hold(*digit, meshDigit);
  SmallVector<PlanDigit> carried =
      plan.digits.tensorAtoms.lookup(plan.tensors[tensor]);
  for (auto [meshDigit, digit] : llvm::enumerate(skeleton.frozenDigits))
    if (digit && llvm::is_contained(carried, *digit))
      hold(*digit, meshDigit);
  return holding;
}

std::pair<TensorAssignment, TensorAssignment>
endAssignments(const DerivationUnit &unit, const Skeleton &skeleton,
               const SegmentGraph::End &end, ArrayRef<JointLayout> layouts) {
  size_t position =
      end.isOutput ? unit.contract.inputs.size() + end.position : end.position;
  TensorAssignment contract = getBoundary(unit.contract, position);
  contract.dims = skeleton.boundaryDims[position];
  TensorAssignment held = contract;
  for (size_t meshDigit : unit.maskDigits)
    held.layout[meshDigit] = std::nullopt;
  Holding holding = holdingOf(unit, skeleton, end.tensor, layouts);
  for (auto [digit, meshDigit] : llvm::enumerate(holding)) {
    if (!meshDigit || !llvm::is_contained(unit.maskDigits, *meshDigit))
      continue;
    auto place = skeleton.boundaryPlaces[position].find(digit);
    assert(place != skeleton.boundaryPlaces[position].end() &&
           "every plan digit of a boundary tensor is a contract digit");
    held.layout[*meshDigit] = place->second;
  }
#ifndef NDEBUG
  for (auto [meshDigit, digit] : llvm::enumerate(skeleton.frozenDigits)) {
    if (!digit || !skeleton.boundaryPlaces[position].count(*digit))
      continue;
    assert(holding[*digit] == meshDigit &&
           held.layout[meshDigit] ==
               skeleton.boundaryPlaces[position].lookup(*digit) &&
           "a frozen mesh digit holds its batch digit on both sides");
  }
#endif
  held.localOrder = getNaturalLocalOrder(held.dims, held.layout);
  return {contract, held};
}

namespace {

std::string formatStepChoices(ArrayRef<StepChoice> choices) {
  return llvm::join(llvm::map_range(choices,
                                    [](const StepChoice &choice) {
                                      if (choice.rule.empty())
                                        return std::string("base");
                                      if (choice.choice == 0)
                                        return choice.rule;
                                      return choice.rule + ":" +
                                             std::to_string(choice.choice);
                                    }),
                    ",");
}

} // namespace

std::string formatSegmentPlan(const Skeleton &skeleton,
                              const SegmentPlan &plan) {
  std::string text = formatStepChoices(plan.choices) + "|";
  for (auto [index, layout] : llvm::enumerate(plan.layouts)) {
    if (index)
      text += ";";
    const SegmentGraph::Segment &segment = skeleton.graph.segments[index];
    text += llvm::join(llvm::map_range(layout,
                                       [&](std::optional<Star> star) {
                                         if (!star)
                                           return std::string("-");
                                         return std::to_string(
                                             getStarName(segment.stars[*star]));
                                       }),
                       ",");
  }
  return text;
}

FailureOr<SegmentPlan>
parseSegmentPlan(StringRef text, const Skeleton *skeleton,
                 function_ref<InFlightDiagnostic()> emitError) {
  auto [derivationText, layoutsText] = text.split('|');
  SegmentPlan plan;
  FailureOr<SmallVector<StepChoice>> choices =
      parseStepChoices(derivationText, emitError);
  if (failed(choices))
    return failure();
  plan.choices = std::move(*choices);
  if (!skeleton)
    return plan;

  if (formatStepChoices(plan.choices) != formatStepChoices(skeleton->choices))
    return emitError() << "the segment plan's derivation '" << derivationText
                       << "' isn't its skeleton's, '"
                       << formatStepChoices(skeleton->choices) << "'";
  const SegmentGraph &graph = skeleton->graph;
  SmallVector<StringRef> layoutTexts;
  layoutsText.split(layoutTexts, ';');
  if (!text.contains('|') || layoutTexts.size() != graph.segments.size())
    return emitError() << "the segment plan has "
                       << (text.contains('|') ? layoutTexts.size() : 0)
                       << " layouts, but its derivation has "
                       << graph.segments.size() << " segments";
  const GeneralPlan &general = skeleton->plan;
  for (auto [segmentIndex, layoutText] : llvm::enumerate(layoutTexts)) {
    const SegmentGraph::Segment &segment = graph.segments[segmentIndex];
    SmallVector<StringRef> entries;
    if (!layoutText.trim().empty())
      layoutText.split(entries, ',');
    if (entries.size() != skeleton->maskDigits.size())
      return emitError() << "layout " << segmentIndex << " has "
                         << entries.size() << " entries, but the unit has "
                         << skeleton->maskDigits.size() << " mask digits";
    JointLayout &layout = plan.layouts.emplace_back();
    for (auto [entry, meshDigit] :
         llvm::zip_equal(entries, skeleton->maskDigits)) {
      entry = entry.trim();
      if (entry == "-") {
        layout.push_back(std::nullopt);
        continue;
      }
      PlanDigit digit;
      if (entry.getAsInteger(10, digit))
        return emitError() << "layout " << segmentIndex << " has entry '"
                           << entry << "': expected a plan digit or `-`";
      const auto *star = llvm::find_if(
          segment.stars, [&](ArrayRef<std::optional<PlanDigit>> members) {
            return llvm::is_contained(members, digit);
          });
      if (star == segment.stars.end())
        return emitError() << "layout " << segmentIndex << " names plan digit "
                           << digit << ", which no tensor of segment "
                           << segmentIndex << " carries";
      for (auto [frozenMeshDigit, frozen] :
           llvm::enumerate(skeleton->frozenDigits))
        if (frozen && llvm::is_contained(*star, *frozen))
          return emitError()
                 << "layout " << segmentIndex << " names plan digit " << digit
                 << ", whose star has plan digit " << *frozen
                 << ", the batch digit frozen on mesh digit "
                 << frozenMeshDigit;
      int64_t meshExtent = general.mesh.digits[meshDigit].extent;
      if (general.digits.extents[digit] != static_cast<uint64_t>(meshExtent))
        return emitError() << "layout " << segmentIndex << " holds plan digit "
                           << digit << " of extent "
                           << general.digits.extents[digit] << " on mesh digit "
                           << meshDigit << " of extent " << meshExtent;
      Star index = star - segment.stars.begin();
      if (llvm::is_contained(layout, index))
        return emitError() << "layout " << segmentIndex << " holds the star of "
                           << "plan digit " << digit << " twice";
      layout.push_back(index);
    }
  }
  return plan;
}

namespace {

// The view of the contract's tensor at boundary `position` as the skeleton
// cuts it (Skeleton::boundaryDims): each digit as the plan digit it is
// (Skeleton::boundaryPlaces), none for a digit of extent 1.
PlanView getBoundaryView(const Skeleton &skeleton, size_t position) {
  ArrayRef<SmallVector<int64_t>> dims = skeleton.boundaryDims[position];
  SmallVector<SmallVector<std::optional<PlanDigit>>> byPlace;
  for (ArrayRef<int64_t> extents : dims)
    byPlace.emplace_back(extents.size(), std::nullopt);
  for (auto [digit, place] : skeleton.boundaryPlaces[position])
    byPlace[place.dimension][place.digit] = digit;
  PlanView view;
  for (auto [extents, digits] : llvm::zip_equal(dims, byPlace)) {
    SmallVector<size_t> &dimension = view.emplace_back();
    for (auto [extent, digit] : llvm::zip_equal(extents, digits)) {
      assert((digit || extent == 1) &&
             "every contract digit above 1 is a plan digit");
      if (digit)
        dimension.push_back(*digit);
    }
  }
  return view;
}

// Why the manifest lowers no plan of `general`'s derivation, or none when it
// lowers them: MaterializedPlan and the manifest's lowering assume a chain of
// one-input, one-output terms with a kernel at each end.
std::optional<std::string> getChainRejection(const GeneralPlan &general) {
  std::string rejection;
  llvm::raw_string_ostream os(rejection);
  os << "not yet implemented: lowering a segment plan whose derivation "
     << general.derivationText;
  for (auto [index, constTerm] : llvm::enumerate(general.terms)) {
    GrammarTermOp term = constTerm;
    if (term.getInputs().size() != 1 || term.getOutputs().size() != 1) {
      os << " isn't a chain of one-input, one-output terms: term " << index
         << " (" << term.getKind() << ") has " << term.getInputs().size()
         << " inputs and " << term.getOutputs().size() << " outputs";
      return rejection;
    }
  }
  // The manifest lowers the end relayouts as edges at the unit's boundary and
  // relayout terms as edges between kernels, so it needs a kernel at each end
  // of the chain. No registered rule puts a relayout first or last today.
  for (GrammarTermOp term : {general.terms.front(), general.terms.back()})
    if (isRelayout(term)) {
      os << " starts or ends with a relayout term";
      return rejection;
    }
  return std::nullopt;
}

// The views and wiring of every plan of `skeleton`: a placed plan without
// assignments, whose node `index` is the skeleton's tensor node `index`.
PlacedPlan wireSkeleton(const DerivationUnit &unit, const Skeleton &skeleton) {
  const GeneralPlan &general = skeleton.plan;
  DenseMap<Operation *, unsigned> tensorIndex;
  for (auto [index, tensor] : llvm::enumerate(general.tensors))
    tensorIndex[tensor] = index;
  PlacedPlan placed;
  placed.digitExtents = general.digits.extents;
  placed.nodes.resize(general.tensors.size());
  for (GrammarTermOp term : general.terms) {
    std::array<PlanView, 2> views = getTermViews(general.digits, term);
    PlacedPlan::Term &placedTerm = placed.terms.emplace_back();
    placedTerm.term = term;
    placedTerm.views = {views[0], views[1]};
    placedTerm.nodes = getTermTensors(term, tensorIndex);
  }
  SmallVector<PlanView> boundaryViews;
  for (const SegmentGraph::End &end : skeleton.graph.ends) {
    size_t position = end.isOutput ? unit.contract.inputs.size() + end.position
                                   : end.position;
    placed.ends.push_back(
        PlacedPlan::End{position, end.isOutput, end.tensor, {}, {}});
    boundaryViews.push_back(getBoundaryView(skeleton, position));
  }
  wireNodes(placed, boundaryViews);
  return placed;
}

} // namespace

std::optional<UnitTerms> getUnitTerms(const DerivationUnit &unit,
                                      const Skeleton &skeleton) {
  if (getChainRejection(skeleton.plan))
    return std::nullopt;
  return getUnitTerms(wireSkeleton(unit, skeleton));
}

FailureOr<PlacedSegmentPlan> placeSegmentPlan(const DerivationUnit &unit,
                                              const Skeleton &skeleton,
                                              const SegmentPlan &plan) {
  const GeneralPlan &general = skeleton.plan;
  assert(plan.layouts.size() == skeleton.graph.segments.size() &&
         "the plan is one of the skeleton's");
  if (std::optional<std::string> rejection = getChainRejection(general))
    return unit.op->emitError() << *rejection;

  PlacedSegmentPlan placedSegmentPlan{unit.op, wireSkeleton(unit, skeleton)};
  PlacedPlan &placed = placedSegmentPlan.placed;
  SmallVector<Holding> holdings = llvm::map_to_vector(
      llvm::seq<unsigned>(0, general.tensors.size()), [&](unsigned tensor) {
        return holdingOf(unit, skeleton, tensor, plan.layouts);
      });
  for (PlacedPlan::Term &term : placed.terms) {
    term.assignment.mesh = general.mesh;
    for (auto [position, view, node] :
         llvm::enumerate(term.views, term.nodes)) {
      SmallVector<TensorAssignment> &tensors = position < term.numInputs()
                                                   ? term.assignment.inputs
                                                   : term.assignment.outputs;
      tensors.push_back(
          layOutTensor(general.digits, view, holdings[node], general.mesh));
    }
    if (failed(checkTermAdmits(term.term, term.assignment, unit.op->getLoc())))
      return failure();
  }
  for (auto [end, graphEnd] : llvm::zip_equal(placed.ends, skeleton.graph.ends))
    std::tie(end.contract, end.held) =
        endAssignments(unit, skeleton, graphEnd, plan.layouts);
  return placedSegmentPlan;
}

} // namespace mlir::enzyme::distributed
