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
                                            const TermAssignment &contract) {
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
      if (!held[position])
        return op->emitError()
               << "not yet implemented: a segment plan over a unit whose mesh "
                  "digit "
               << meshDigit << " holds a digit of "
               << getBoundaryName(numInputs, position)
               << " that isn't a digit of one operator axis";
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
      if (!consistent)
        return op->emitError()
               << "not yet implemented: a segment plan over a unit whose mesh "
                  "digit "
               << meshDigit << " holds a batch digit on "
               << getBoundaryName(numInputs, *batchPosition)
               << " but not the same digit on "
               << getBoundaryName(numInputs, position);
    }
    unit.frozen[meshDigit] = BoundaryPlace{
        *batchPosition,
        *getBoundary(unit.contract, *batchPosition).layout[meshDigit]};
  }
  return unit;
}

namespace {

// Fills `skeleton.boundaryPlaces`: each boundary dimension's contract digits
// line up one to one with its plan digits, the atoms of its operator axes'
// roots (both are cut to primes, major-first).
LogicalResult readBoundaryPlaces(const DerivationUnit &unit,
                                 Skeleton &skeleton) {
  const GeneralPlan &plan = skeleton.plan;
  size_t numInputs = unit.contract.inputs.size();
  for (size_t position = 0, count = getNumBoundaries(unit.contract);
       position < count; ++position) {
    const TensorAssignment &tensor = getBoundary(unit.contract, position);
    DenseMap<PlanDigit, DigitPlace> &places =
        skeleton.boundaryPlaces.emplace_back();
    for (auto [dimension, extents] : llvm::enumerate(tensor.dims)) {
      SmallVector<PlanDigit> digits;
      for (int64_t axis :
           getDimensionAxes(plan.operatorRoles, numInputs, position, dimension))
        llvm::append_range(digits, plan.digits.rootAtoms[axis]);
      SmallVector<uint64_t> contractExtents(extents.begin(), extents.end());
      SmallVector<uint64_t> digitExtents = llvm::map_to_vector(
          digits, [&](PlanDigit digit) { return plan.digits.extents[digit]; });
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
        places[digits[piece.rhs.front().extentIdx]] =
            DigitPlace{static_cast<int64_t>(dimension),
                       static_cast<int64_t>(piece.lhs.front().extentIdx)};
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

// Plan digits a term pairs, each with the lowest of its class: a relayout's
// dimensions in order, any other term's pairedDimensions. Two paired
// dimensions join their digits where alignExtents cuts them one to one.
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
    if (!entry || !entry->pairedDimensions)
      continue;
    for (auto [input, output] : entry->pairedDimensions(term.getRoles()))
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

FailureOr<Skeleton> buildSkeleton(const DerivationUnit &unit,
                                  PhysicalMeshOp mesh,
                                  ArrayRef<StepChoice> choices,
                                  ArrayRef<SmallVector<unsigned>> imposedTies) {
  FailureOr<GeneralPlan> plan = materializeGeneralPlan(unit.op, mesh, choices);
  if (failed(plan))
    return failure();
  Skeleton skeleton;
  skeleton.choices = llvm::to_vector(choices);
  skeleton.plan = std::move(*plan);
  skeleton.maskDigits = unit.maskDigits;
  // The terms are laid out on the contract's mesh, which the ends and flat
  // plans use. materializeGeneralPlan lays them out on the physical mesh's
  // primes.
  GeneralPlan &general = skeleton.plan;
  assert(general.mesh.symbol == unit.contract.mesh.symbol &&
         "the unit's contract is on `mesh`");
  general.mesh = unit.contract.mesh;
  general.maskDigits.clear();
  for (auto [index, digit] : llvm::enumerate(general.mesh.digits))
    if (digit.extent >= 2)
      general.maskDigits.push_back(index);
  if (failed(readBoundaryPlaces(unit, skeleton)))
    return failure();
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
  const TensorAssignment &contract = getBoundary(unit.contract, position);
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

// The view of the contract's tensor at boundary `position`: each contract
// digit as the plan digit it is (Skeleton::boundaryPlaces), none for a digit
// of extent 1.
PlanView getBoundaryView(const DerivationUnit &unit, const Skeleton &skeleton,
                         size_t position) {
  const TensorAssignment &tensor = getBoundary(unit.contract, position);
  SmallVector<SmallVector<std::optional<PlanDigit>>> byPlace;
  for (ArrayRef<int64_t> extents : tensor.dims)
    byPlace.emplace_back(extents.size(), std::nullopt);
  for (auto [digit, place] : skeleton.boundaryPlaces[position])
    byPlace[place.dimension][place.digit] = digit;
  PlanView view;
  for (auto [extents, digits] : llvm::zip_equal(tensor.dims, byPlace)) {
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

} // namespace

FailureOr<PlacedSegmentPlan> placeSegmentPlan(const DerivationUnit &unit,
                                              const Skeleton &skeleton,
                                              const SegmentPlan &plan) {
  const GeneralPlan &general = skeleton.plan;
  const SegmentGraph &graph = skeleton.graph;
  assert(plan.layouts.size() == graph.segments.size() &&
         "the plan is one of the skeleton's");
  for (auto [index, constTerm] : llvm::enumerate(general.terms)) {
    GrammarTermOp term = constTerm;
    if (term.getInputs().size() != 1 || term.getOutputs().size() != 1)
      return unit.op->emitError()
             << "not yet implemented: lowering a segment plan whose derivation "
             << general.derivationText
             << " isn't a chain of one-input, one-output terms: term " << index
             << " (" << term.getKind() << ") has " << term.getInputs().size()
             << " inputs and " << term.getOutputs().size() << " outputs";
  }
  // With every term one-input, one-output, the derivation is a chain from
  // the unit's one input to its one output.
  assert(general.inputs.size() == 1 && general.outputs.size() == 1 &&
         graph.ends.size() == 2 && "a chain has one input and one output");
  // The manifest lowers the end relayouts as edges at the unit's boundary and
  // relayout terms as edges between kernels, so it needs a kernel at each end
  // of the chain. No registered rule puts a relayout first or last today.
  for (GrammarTermOp term : {general.terms.front(), general.terms.back()})
    if (isRelayout(term))
      return unit.op->emitError()
             << "not yet implemented: lowering a segment plan whose derivation "
             << general.derivationText
             << " starts or ends with a relayout term";

  PlacedSegmentPlan placed;
  placed.op = unit.op;
  MaterializedPlan &materialized = placed.materialized;
  materialized.derivationText = general.derivationText;
  DenseMap<Operation *, unsigned> tensorIndex;
  for (auto [index, tensor] : llvm::enumerate(general.tensors))
    tensorIndex[tensor] = index;
  auto heldAs = [&](DerivationTensorOp tensor) {
    return holdingOf(unit, skeleton, tensorIndex.lookup(tensor), plan.layouts);
  };
  OpBuilder batchedBuilder = startBatchedTerms(unit.op, materialized);
  for (GrammarTermOp term : general.terms)
    if (failed(assignTerm(unit.op, materialized, general.digits, term,
                          heldAs(term.getTensor(/*isOutput=*/false, 0)),
                          heldAs(term.getTensor(/*isOutput=*/true, 0)),
                          general.mesh, batchedBuilder)))
      return failure();

  materialized.digitExtents.assign(general.digits.extents.begin(),
                                   general.digits.extents.end());
  materialized.boundaryViews = {
      getBoundaryView(unit, skeleton, /*position=*/0),
      getBoundaryView(unit, skeleton, unit.contract.inputs.size())};
  placed.enter = endAssignments(unit, skeleton, graph.ends[0], plan.layouts);
  auto [contract, held] =
      endAssignments(unit, skeleton, graph.ends[1], plan.layouts);
  placed.leave = {std::move(held), std::move(contract)};
  return placed;
}

namespace {

// Appends the steps of `flatDerivation`, a derivation of the flat unit's key,
// to `choices` as steps of `key`, the general unit's key: each rule step the
// step of `key` with the same rule and choice. Fails when `key` has none.
LogicalResult translateDerivation(BottomUpExpander &expander,
                                  const Derivation &flatDerivation, KeyId key,
                                  SmallVector<StepChoice> &choices) {
  if (flatDerivation.children.empty()) {
    choices.emplace_back();
    return success();
  }
  const Step &flatStep = expander.step(flatDerivation.step);
  ArrayRef<Step> steps = expander.steps(key);
  unsigned ruleChoice = 0;
  std::optional<unsigned> found;
  for (auto [index, step] : llvm::enumerate(steps)) {
    if (step.rule != flatStep.rule)
      continue;
    if (step.choice == flatStep.choice) {
      found = index;
      break;
    }
    ++ruleChoice;
  }
  if (!found)
    return failure();
  const GrammarRegistry &registry =
      getGrammarRegistry(expander.key(key).getKind().getContext());
  choices.push_back(
      StepChoice{registry.getRule(*flatStep.rule).name, ruleChoice});
  SmallVector<KeyId> childKeys = llvm::map_to_vector(
      expander.graph(StepRef{key, *found}).occurrences,
      [](const StepGraph::Occurrence &occurrence) { return occurrence.key; });
  if (childKeys.size() != flatDerivation.children.size())
    return failure();
  for (auto [child, childKey] :
       llvm::zip_equal(flatDerivation.children, childKeys))
    if (failed(translateDerivation(expander, child, childKey, choices)))
      return failure();
  return success();
}

} // namespace

FailureOr<FlatPlanConversion> fromFlatPlan(const FlatPlanUnit &flatUnit,
                                           const FlatPlan &plan) {
  Operation *op = flatUnit.op;
  FlatPlanConversion converted;
  FailureOr<DerivationUnit> unit = getDerivationUnit(op, flatUnit.contract);
  if (failed(unit))
    return failure();
  converted.unit = std::move(*unit);
  assert(converted.unit.maskDigits == flatUnit.maskDigits &&
         "the general unit has the flat unit's mask digits");

  SmallVector<Point> ends = llvm::map_to_vector(
      plan.runs, [](const FlatPlan::Run &run) { return run.end; });
  FlatPlanShape shape = buildFlatPlanShape(flatUnit, ends);
  FailureOr<TypedDescription> described = describe(op);
  assert(succeeded(described) && "a flat unit's op is described");
  SmallVector<StepChoice> choices;
  {
    DerivationCache::Access access = getDerivationCache(op->getContext()).use();
    KeyId key = internKey(access, op, described->description).id;
    if (failed(translateDerivation(access.expander, shape.derivation, key,
                                   choices)))
      return op->emitError()
             << "not yet implemented: the flat plan's derivation "
             << shape.derivationText << " has no step-for-step counterpart on "
             << "the operator's own key";
  }
  FailureOr<Skeleton> skeleton = buildSkeleton(
      converted.unit, getAssignmentMesh(op, flatUnit.contract), choices);
  if (failed(skeleton))
    return failure();
  converted.skeleton = std::move(*skeleton);
  const GeneralPlan &general = converted.skeleton.plan;
  const SegmentGraph &graph = converted.skeleton.graph;

  // Both derivation IRs are the same derivation materialized, so their tensor
  // nodes match in IR order, and each node's digits match in order once the
  // general plan's batch atoms (which the flat key peels) are left out.
  SmallVector<DerivationTensorOp> shapeTensors = llvm::to_vector(
      shape.derivationIR->getBody().front().getOps<DerivationTensorOp>());
  assert(shapeTensors.size() == general.tensors.size() &&
         "one derivation materializes to the same tensor nodes");
  SmallVector<PlanDigit> batchDigits;
  if (const GrammarKindEntry *entry =
          getGrammarRegistry(op->getContext())
              .lookup(described->description.kind.getValue());
      entry->peelBatch)
    for (int64_t axis :
         entry->peelBatch(general.operatorRoles, described->description.params)
             .batchAxes)
      llvm::append_range(batchDigits, general.digits.rootAtoms[axis]);
  // Per tensor node, the general plan digit of each position on it, and the
  // flat plan digit of each general one.
  SmallVector<SmallVector<std::optional<PlanDigit>>> positionDigits;
  SmallVector<DenseMap<PlanDigit, PlanDigit>> flatDigits;
  for (auto [index, shapeTensor, tensor] :
       llvm::enumerate(shapeTensors, general.tensors)) {
    SmallVector<PlanDigit> digits = llvm::to_vector(llvm::make_filter_range(
        general.digits.tensorAtoms.lookup(tensor), [&](PlanDigit digit) {
          return !llvm::is_contained(batchDigits, digit);
        }));
    SmallVector<PlanDigit> shapeDigits =
        shape.digits.tensorAtoms.lookup(shapeTensor);
    auto extentsOf = [](const PlanDigits &owner, ArrayRef<PlanDigit> list) {
      return llvm::map_to_vector(
          list, [&](PlanDigit digit) { return owner.extents[digit]; });
    };
    if (extentsOf(general.digits, digits) !=
        extentsOf(shape.digits, shapeDigits))
      return op->emitError()
             << "not yet implemented: tensor node " << index
             << " carries different digits in the flat plan's derivation IR "
                "and the general plan's";
    DenseMap<PlanDigit, PlanDigit> &toFlat = flatDigits.emplace_back();
    for (auto [digit, shapeDigit] : llvm::zip_equal(digits, shapeDigits))
      toFlat[digit] = shapeDigit;
    // The flat key peels the batch, so a batch digit is the flat plan's batch
    // digit of the same contract input digit.
    for (PlanDigit digit : general.digits.tensorAtoms.lookup(tensor)) {
      if (!llvm::is_contained(batchDigits, digit))
        continue;
      SmallVector<PlanDigit> flat = digitsOfContractPlace(
          shape.digits, flatUnit.aligned, flatUnit.key.axisMap, /*position=*/0,
          converted.skeleton.boundaryPlaces[0].lookup(digit));
      assert(flat.size() == 1 && "a prime batch digit is one flat digit");
      toFlat[digit] = flat.front();
    }
    SmallVector<std::optional<PlanDigit>> &onTensor =
        positionDigits.emplace_back();
    for (auto [position, atom] :
         llvm::enumerate(shape.positionAtoms.find(shapeTensor)->second)) {
      if (!atom) {
        onTensor.push_back(std::nullopt);
        continue;
      }
      PlanDigit digit =
          digits[llvm::find(shapeDigits, *atom) - shapeDigits.begin()];
      onTensor.push_back(digit);
      [[maybe_unused]] auto [found, inserted] =
          converted.positionOf.try_emplace(digit, position);
      assert(found->second == position && "a plan digit is one position");
    }
  }

  // Each run is a segment, laid out at the stars of its positions on its
  // dft's input.
  assert(graph.segments.size() == plan.runs.size() &&
         "each run of a flat plan is one segment");
  converted.plan.choices = converted.skeleton.choices;
  converted.plan.layouts.resize(graph.segments.size());
  SmallVector<size_t> runOfSegment(graph.segments.size());
  for (auto [run, runPlan] : llvm::enumerate(plan.runs)) {
    GrammarTermOp dft = general.terms[shape.runTerms[run].front()];
    unsigned tensor =
        llvm::find(general.tensors, dft.getTensor(/*isOutput=*/false, 0)) -
        general.tensors.begin();
    const SegmentGraph::Segment &segment =
        graph.segments[graph.segmentOfTensor[tensor]];
    size_t index =
        llvm::find(segment.tensors, tensor) - segment.tensors.begin();
    runOfSegment[graph.segmentOfTensor[tensor]] = run;
    JointLayout &layout = converted.plan.layouts[graph.segmentOfTensor[tensor]];
    for (std::optional<Position> position : runPlan.layout) {
      if (!position) {
        layout.push_back(std::nullopt);
        continue;
      }
      std::optional<PlanDigit> digit = positionDigits[tensor][*position];
      assert(digit && "a run's dft input carries every position");
      const auto *star = llvm::find_if(
          segment.stars, [&](ArrayRef<std::optional<PlanDigit>> members) {
            return members[index] == digit;
          });
      assert(star != segment.stars.end() && "every digit is on a star");
      layout.push_back(star - segment.stars.begin());
    }
  }

  // Each tensor node as the flat plan holds it, at its segment's run's layout.
  for (auto [index, shapeTensor] : llvm::enumerate(shapeTensors)) {
    const Layout &layout =
        plan.runs[runOfSegment[graph.segmentOfTensor[index]]].layout;
    Holding flat = holdingAt(shape, shapeTensor, layout);
    Holding &held = converted.flatHoldings.emplace_back(
        general.digits.extents.size(), std::nullopt);
    for (auto [digit, flatDigit] : flatDigits[index])
      held[digit] = flat[flatDigit];
    assert(llvm::all_of(llvm::seq<PlanDigit>(0, flat.size()),
                        [&](PlanDigit flatDigit) {
                          return !flat[flatDigit] ||
                                 llvm::any_of(flatDigits[index],
                                              [&](auto pair) {
                                                return pair.second == flatDigit;
                                              });
                        }) &&
           "every digit the flat plan holds has a general counterpart");
  }
  return converted;
}

namespace {

// `[d<digit>@<mesh digit> ...]`, the held plan digits of `holding`.
std::string describeHolding(const Holding &holding) {
  std::string text = "[";
  for (auto [digit, meshDigit] : llvm::enumerate(holding))
    if (meshDigit)
      text += (text.size() > 1 ? " d" : "d") + std::to_string(digit) + "@" +
              std::to_string(*meshDigit);
  return text + "]";
}

} // namespace

LogicalResult checkFlatPlanAgreement(const FlatPlanConversion &converted,
                                     const PlacedFlatPlan &placed) {
  const DerivationUnit &unit = converted.unit;
  const Skeleton &skeleton = converted.skeleton;
  ArrayRef<JointLayout> layouts = converted.plan.layouts;
  assert(placed.materialized.plan.assignments.size() ==
             skeleton.plan.terms.size() &&
         "the flat plan places the same terms");
  for (auto [index, flat] : llvm::enumerate(converted.flatHoldings)) {
    Holding held = holdingOf(unit, skeleton, index, layouts);
    if (held != flat)
      return unit.op->emitError()
             << "the segment plan holds tensor node " << index << " at "
             << describeHolding(held) << ", but the flat plan at "
             << describeHolding(flat);
  }
  for (const SegmentGraph::End &end : skeleton.graph.ends) {
    auto [contract, held] = endAssignments(unit, skeleton, end, layouts);
    const auto &[flatContract, flatHeld] =
        end.isOutput ? std::make_pair(placed.leave.second, placed.leave.first)
                     : placed.enter;
    if (!sameTensorAssignment(contract, flatContract) ||
        !sameTensorAssignment(held, flatHeld))
      return unit.op->emitError()
             << "the segment plan's " << (end.isOutput ? "output" : "input")
             << " end relays " << describeTensorPlacement(contract) << " and "
             << describeTensorPlacement(held) << ", but the flat plan's "
             << describeTensorPlacement(flatContract) << " and "
             << describeTensorPlacement(flatHeld);
  }
  return success();
}

} // namespace mlir::enzyme::distributed
