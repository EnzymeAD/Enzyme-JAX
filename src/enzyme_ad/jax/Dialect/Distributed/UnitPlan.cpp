#include "UnitPlanPlacement.h"

#include "DerivationIR.h"
#include "Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"

#include "mlir/Support/DebugStringHelper.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::enzyme::distributed {

namespace {

const TensorAssignment &getContractTensor(const TermAssignment &contract,
                                          size_t position) {
  return position < contract.inputs.size()
             ? contract.inputs[position]
             : contract.outputs[position - contract.inputs.size()];
}

} // namespace

FailureOr<ContractAxes> alignContractAxes(Operation *op,
                                          const GrammarDescription &refined,
                                          const TermAssignment &contract) {
  ContractAxes aligned;
  for (bool isResult : {false, true}) {
    for (auto [position, mapping] :
         llvm::enumerate(refined.axes.getMappings(isResult))) {
      const TensorAssignment &tensor =
          isResult ? contract.outputs[position] : contract.inputs[position];
      auto &dimensions = aligned.emplace_back();
      for (auto [dimension, dimMapping] :
           llvm::enumerate(mapping.getDimMappings())) {
        SmallVector<int64_t> axes = llvm::to_vector(llvm::make_filter_range(
            dimMapping.getFactorIndices(), [&](int64_t axis) {
              return refined.axes.getAxisExtent(axis) != 1;
            }));
        auto &digits = dimensions.emplace_back();
        size_t next = 0;
        for (int64_t extent : tensor.dims[dimension]) {
          if (extent == 1) {
            digits.push_back(std::nullopt);
            continue;
          }
          if (next == axes.size() ||
              refined.axes.getAxisExtent(axes[next]) != extent)
            return op->emitError()
                   << "the unit's contract digits don't line up with its "
                      "operator's refined axes";
          digits.push_back(axes[next++]);
        }
        if (next != axes.size())
          return op->emitError() << "the unit's contract digits don't line up "
                                    "with its operator's refined axes";
      }
    }
  }
  return aligned;
}

namespace {

FailureOr<CanonicalString> contractStringOfAligned(
    Operation *op, const GrammarDescription &refined,
    const ContractAxes &aligned, ArrayRef<KeyAxisRef> axisMap,
    ArrayRef<uint64_t> keyExtents, const TermAssignment &contract) {
  size_t numKeyAxes = keyExtents.size();
  // Per key axis: seen yet, and the mesh digit holding it (nullopt: local).
  SmallVector<bool> seen(numKeyAxes, false);
  SmallVector<std::optional<size_t>> holder(numKeyAxes);
  for (auto [position, dimensions] : llvm::enumerate(aligned)) {
    const TensorAssignment &tensor = getContractTensor(contract, position);
    for (auto [dimension, digits] : llvm::enumerate(dimensions)) {
      for (auto [digit, axis] : llvm::enumerate(digits)) {
        if (!axis || axisMap[*axis].peeled)
          continue;
        int64_t keyAxis = axisMap[*axis].index;
        std::optional<size_t> held = getHoldingMeshDigit(
            tensor, DigitPlace{static_cast<int64_t>(dimension),
                               static_cast<int64_t>(digit)});
        if (seen[keyAxis] && holder[keyAxis] != held)
          return op->emitError() << "the unit's contract holds one operator "
                                    "axis by different mesh digits";
        seen[keyAxis] = true;
        holder[keyAxis] = held;
        assert(keyExtents[keyAxis] == refined.axes.getAxisExtent(*axis) &&
               "a key axis has the extent of the refined axis it stands for");
      }
    }
  }

  SmallVector<CanonicalString::Label> labels;
  SmallVector<SmallVector<StringPiece>> pieces;
  SmallVector<unsigned> classes;
  for (size_t keyAxis = 0; keyAxis < numKeyAxes; ++keyAxis) {
    labels.push_back(keyAxis);
    std::optional<unsigned> stringClass;
    if (holder[keyAxis]) {
      stringClass = *holder[keyAxis];
      if (!llvm::is_contained(classes, *stringClass))
        classes.push_back(*stringClass);
    }
    pieces.push_back({StringPiece{keyExtents[keyAxis], stringClass}});
  }
  SmallVector<CanonicalString::Overlap> overlaps;
  for (auto [index, lhs] : llvm::enumerate(classes))
    for (unsigned rhs : ArrayRef(classes).drop_front(index + 1))
      overlaps.push_back({std::min(lhs, rhs), std::max(lhs, rhs)});
  return CanonicalString::get(std::move(labels), std::move(pieces), overlaps);
}

} // namespace

void printDerivation(raw_ostream &os, BottomUpExpander &expander,
                     const Derivation &derivation) {
  printStep(os, expander, derivation.step);
  if (derivation.children.empty())
    return;
  os << "[";
  llvm::interleaveComma(derivation.children, os, [&](const Derivation &child) {
    printDerivation(os, expander, child);
  });
  os << "]";
}

MaterializedDerivation materializeDerivation(BottomUpExpander &expander,
                                             KeyId key,
                                             const Derivation &derivation) {
  Instance instance = buildInstance(expander.key(key).getSpec());
  MaterializedDerivation result;
  for (AxisFactor root : instance.roots)
    result.rootAxes.push_back(*axis::getFactorProvenanceAxis(root));
  materialize(expander, derivation, instance.term);
  result.func = std::move(instance.func);
  return result;
}

//===----------------------------------------------------------------------===//
// Placement
//===----------------------------------------------------------------------===//

// The placement rule: which mesh digit holds each digit on each tensor.
//
// The plan is a chain of single-input, single-output terms (dft, twiddle,
// relayout) from the unit's input to its output. A tensor's placement is a
// Holding, the mesh digit (or local) of every plan digit. The contract fixes
// the two ends and the rule below determines the tensors between:
//
// - Boundary tensors (the unit's input and output). Each mesh digit the
//   contract places at some digit of a tensor holds the plan digit that
//   contract digit stands for. That must be a single atom of the derivation
//   or a digit of the unit's peeled batch; a contract digit that the
//   derivation cuts into several atoms isn't supported.
// - A dft or twiddle output. Every mesh digit of the input stays on the same
//   plan digit, so batch digits and digits the term only passes through keep
//   their holder. A mesh digit on a digit the term transforms (an atom that
//   its output lacks) can't be carried, which fails the plan. The unit's last
//   output must then match the contract output's holding.
// - A relayout output (placeRelayoutOutput). If no later relayout exists, the
//   later terms carry the holding to the unit's output unchanged, so the
//   relayout produces the contract output's holding on the digits it shares
//   with it. Otherwise it keeps the input's mesh digits where they fit: each
//   one, in the order it sits on the input, moves to the major-most still
//   free atom of the same extent that the terms up to the next relayout keep.
//   A mesh digit with no atom of its extent but a free composite atom it
//   divides takes the major part of that atom: the atom is cut in every
//   tensor of the plan that carries it and the plan is placed again on the
//   finer digits. A mesh digit with neither is dropped, which makes the
//   relayout gather it. Batch digits keep their holder either way.
//
// Each term position gets the canonical local tile of that term's own
// dimensions: its global dimensions in order, with the held digits elided
// (getNaturalLocalOrder). The producer and consumer of one derivation tensor
// may view it through different groupings of its digits; free reshape and
// transpose glue reconciles them at lowering.

void PlanDigits::splitAtom(PlanDigit atom, uint64_t topExtent) {
  PlanDigit minor = numAtoms;
  extents.insert(extents.begin() + minor, extents[atom] / topExtent);
  extents[atom] = topExtent;
  ++numAtoms;
  auto split = [&](SmallVectorImpl<PlanDigit> &list) {
    auto *found = llvm::find(list, atom);
    if (found != list.end())
      list.insert(found + 1, minor);
  };
  for (auto &list : rootAtoms)
    split(list);
  for (auto &entry : tensorAtoms)
    split(entry.second);
  for (auto &entry : roleDims)
    for (auto &position : entry.second)
      for (auto &dimension : position)
        split(dimension);
  for (auto &dimension : unitBatchDims)
    for (PlanDigit &digit : dimension)
      if (digit >= minor)
        ++digit;
}

SmallVector<PlanDigit> PlanDigits::unitBatchDigits() const {
  SmallVector<PlanDigit> digits;
  for (ArrayRef<PlanDigit> dimension : unitBatchDims)
    llvm::append_range(digits, dimension);
  return digits;
}

SmallVector<PlanDigit> PlanDigits::naturalOrder(Operation *tensor) const {
  SmallVector<PlanDigit> digits = unitBatchDigits();
  llvm::append_range(digits, tensorAtoms.lookup(tensor));
  return digits;
}

PlanDigits readPlanDigits(func::FuncOp func, ArrayRef<Value> rootAxes,
                          const GrammarDescription &refined,
                          ArrayRef<KeyAxisRef> axisMap,
                          const ContractAxes &aligned) {
  Block &body = func.getBody().front();
  OpBuilder builder = OpBuilder::atBlockTerminator(&body);
  // Whole factors of the roots, built only to be read: the derivation may have
  // erased the instance's own.
  SmallVector<AxisFactor> rootFactors;
  for (Value rootAxis : rootAxes)
    rootFactors.push_back(
        axis::viewAxisAsFactor(rootAxis, builder, func.getLoc()));

  // One list per factor, so each list's atoms come out major-first.
  SmallVector<SmallVector<Value>> lists;
  for (AxisFactor root : rootFactors)
    lists.push_back({root});
  SmallVector<DerivationTensorOp> tensors =
      llvm::to_vector(body.getOps<DerivationTensorOp>());
  for (DerivationTensorOp tensor : tensors)
    for (Value factor : tensor.getAxes())
      lists.push_back({factor});
  SmallVector<GrammarTermOp> terms =
      llvm::to_vector(body.getOps<GrammarTermOp>());
  SmallVector<SmallVector<SmallVector<Value>>> termFactors;
  for (GrammarTermOp term : terms) {
    termFactors.push_back(term.getOperatorAxisFactors());
    for (ArrayRef<Value> factors : termFactors.back())
      for (Value factor : factors)
        lists.push_back({factor});
  }
  SmallVector<ValueRange> ranges(lists.begin(), lists.end());
  FailureOr<axis::CollectedAtoms> atoms = axis::collectAtoms(ranges);
  assert(succeeded(atoms) && "a materialized derivation's cuts nest");
  for (AxisFactor root : rootFactors)
    root.getDefiningOp()->erase();

  PlanDigits digits;
  digits.extents = atoms->extents;
  digits.numAtoms = atoms->extents.size();
  auto dropUnit = [&](const axis::AtomSet &set) {
    return llvm::to_vector(llvm::make_filter_range(
        set, [&](size_t atom) { return digits.extents[atom] != 1; }));
  };
  auto nextSet = atoms->sets.begin();
  for (size_t root = 0; root < rootAxes.size(); ++root)
    digits.rootAtoms.push_back(dropUnit(*nextSet++));
  for (DerivationTensorOp tensor : tensors) {
    SmallVector<PlanDigit> &order = digits.tensorAtoms[tensor];
    for (size_t factor = 0; factor < tensor.getAxes().size(); ++factor)
      llvm::append_range(order, dropUnit(*nextSet++));
  }
  for (auto [term, factors] : llvm::zip_equal(terms, termFactors)) {
    SmallVector<SmallVector<PlanDigit>> axisAtoms;
    for (ArrayRef<Value> axisFactors : factors) {
      SmallVector<PlanDigit> &axisDigits = axisAtoms.emplace_back();
      for (size_t factor = 0; factor < axisFactors.size(); ++factor)
        llvm::append_range(axisDigits, dropUnit(*nextSet++));
    }
    auto &positions = digits.roleDims[term];
    OperatorAxesAttr roles = term.getRoles();
    for (bool isOutput : {false, true})
      for (sdy::TensorMappingAttr mapping : roles.getMappings(isOutput)) {
        auto &dimensions = positions.emplace_back();
        for (sdy::DimMappingAttr dimension : mapping.getDimMappings()) {
          SmallVector<PlanDigit> &dimensionDigits = dimensions.emplace_back();
          for (int64_t axis : dimension.getFactorIndices())
            llvm::append_range(dimensionDigits, axisAtoms[axis]);
        }
      }
  }

  // The unit's batch: the contract input's dimensions of peeled axes.
  size_t numPeeled = 0;
  for (KeyAxisRef ref : axisMap)
    if (ref.peeled)
      numPeeled = std::max<size_t>(numPeeled, ref.index + 1);
  digits.extents.resize(digits.numAtoms + numPeeled, 1);
  for (auto [axis, ref] : llvm::enumerate(axisMap))
    if (ref.peeled)
      digits.extents[digits.numAtoms + ref.index] =
          refined.axes.getAxisExtent(axis);
  for (ArrayRef<std::optional<int64_t>> dimension : aligned.front()) {
    SmallVector<PlanDigit> batch;
    bool peeled = false;
    for (std::optional<int64_t> axis : dimension)
      if (axis && axisMap[*axis].peeled) {
        peeled = true;
        batch.push_back(digits.numAtoms + axisMap[*axis].index);
      }
    if (peeled)
      digits.unitBatchDims.push_back(std::move(batch));
  }
  return digits;
}

SmallVector<PlanDigit> digitsOfContractPlace(const PlanDigits &digits,
                                             const ContractAxes &aligned,
                                             ArrayRef<KeyAxisRef> axisMap,
                                             size_t position,
                                             DigitPlace place) {
  std::optional<int64_t> axis = aligned[position][place.dimension][place.digit];
  if (!axis)
    return {};
  KeyAxisRef ref = axisMap[*axis];
  if (ref.peeled)
    return {digits.numAtoms + ref.index};
  return digits.rootAtoms[ref.index];
}

FailureOr<Holding> placeBoundary(Operation *op, const PlanDigits &digits,
                                 const ContractAxes &aligned,
                                 ArrayRef<KeyAxisRef> axisMap, size_t position,
                                 const TensorAssignment &tensor) {
  Holding holding(digits.extents.size(), std::nullopt);
  for (auto [meshDigit, place] : llvm::enumerate(tensor.layout)) {
    if (!place)
      continue;
    SmallVector<PlanDigit> held =
        digitsOfContractPlace(digits, aligned, axisMap, position, *place);
    if (held.size() != 1)
      return op->emitError() << "not yet implemented: a plan whose derivation "
                                "cuts a digit the contract holds";
    holding[held.front()] = meshDigit;
  }
  return holding;
}

FailureOr<TermChain> readChain(Operation *op, func::FuncOp func) {
  Block &body = func.getBody().front();
  TermChain chain;
  chain.terms = llvm::to_vector(body.getOps<GrammarTermOp>());
  for (GrammarTermOp term : chain.terms) {
    if (term.getInputs().size() != 1 || term.getOutputs().size() != 1)
      return op->emitError() << "not yet implemented: a plan whose terms "
                                "don't each have one input and one output";
    chain.consumer[term.getTensor(/*isOutput=*/false, 0)] = term;
  }
  SmallVector<DerivationTensorOp> inputs =
      llvm::to_vector(llvm::make_filter_range(
          body.getOps<DerivationTensorOp>(),
          [](DerivationTensorOp tensor) { return !tensor.getDefinition(); }));
  Operation *terminator = body.getTerminator();
  if (inputs.size() != 1 || terminator->getNumOperands() != 1)
    return op->emitError()
           << "not yet implemented: a unit with several inputs or outputs";
  chain.input = inputs.front();
  chain.output = terminator->getOperand(0).getDefiningOp<DerivationTensorOp>();
  return chain;
}

bool isRelayout(GrammarTermOp term) { return isRelayout(term.getKind()); }

namespace {

// Whether the terms consuming `tensor`, followed to the unit's output, are all
// dft or twiddle terms: nothing relays the tensor out again.
bool reachesOutputUnrelaid(const TermChain &chain, DerivationTensorOp tensor) {
  while (GrammarTermOp term = chain.consumer.lookup(tensor)) {
    if (isRelayout(term))
      return false;
    tensor = term.getTensor(/*isOutput=*/true, 0);
  }
  return true;
}

// The atoms of `tensor` that every tensor after it keeps up to the input of
// the next relayout, in `tensor`'s natural order: where a relayout's output can
// hold a mesh digit that the terms after it carry.
SmallVector<PlanDigit> carriedToNextRelayout(const TermChain &chain,
                                             const PlanDigits &digits,
                                             DerivationTensorOp tensor) {
  SmallVector<PlanDigit> kept = digits.tensorAtoms.lookup(tensor);
  while (GrammarTermOp term = chain.consumer.lookup(tensor)) {
    if (isRelayout(term))
      break;
    tensor = term.getTensor(/*isOutput=*/true, 0);
    SmallVector<PlanDigit> next = digits.tensorAtoms.lookup(tensor);
    llvm::erase_if(kept, [&](PlanDigit digit) {
      return !llvm::is_contained(next, digit);
    });
  }
  return kept;
}

// A mesh digit a relayout of the plan gathers for lack of any atom to carry it.
struct DroppedDigit {
  size_t meshDigit;
  int64_t extent;
};

// Whether the search's debugging output is on (--set-distributed-logging).
bool isDebugLoggingOn(Operation *op) {
  ModuleOp module = op->getParentOfType<ModuleOp>();
  return module && module->hasAttr("distributed.logging_root");
}

// The holding of a relayout's output.
// - When the terms after it reach the unit's output with no other relayout,
//   it is the contract output's holding on the digits it shares with the
//   output: those terms carry it there unchanged.
// - Otherwise the mesh digits its input holds on atoms are carried over, in
//   the order they sit on the input, each onto the major-most free atom of the
//   output of the same extent that the following terms keep (top-aligned).
//   - A mesh digit with no such atom but a free composite atom it divides cuts
//     that atom into a major part of the digit's extent and a minor rest, in
//     every tensor of `digits`, and sets `didSplit`; the returned holding is
//     then unfinished and the caller places the plan again.
//   - A mesh digit with neither is dropped, so the relayout gathers it, and is
//     appended to `drops`.
// The unit's batch digits keep their holding either way.
Holding
placeRelayoutOutput(const TermChain &chain, PlanDigits &digits, bool &didSplit,
                    SmallVectorImpl<DroppedDigit> &drops,
                    DerivationTensorOp input, const Holding &inputHolding,
                    DerivationTensorOp output, const Holding &outputHolding,
                    const TermMesh &mesh) {
  Holding holding(digits.extents.size(), std::nullopt);
  if (reachesOutputUnrelaid(chain, output)) {
    for (PlanDigit digit : digits.naturalOrder(output))
      holding[digit] = outputHolding[digit];
    return holding;
  }
  for (PlanDigit digit : digits.unitBatchDigits())
    holding[digit] = inputHolding[digit];
  SmallVector<PlanDigit> free = carriedToNextRelayout(chain, digits, output);
  for (PlanDigit digit : digits.tensorAtoms.lookup(input)) {
    std::optional<size_t> meshDigit = inputHolding[digit];
    if (!meshDigit)
      continue;
    auto *target = llvm::find_if(free, [&](PlanDigit candidate) {
      return static_cast<int64_t>(digits.extents[candidate]) ==
             mesh.digits[*meshDigit].extent;
    });
    if (target == free.end()) {
      // No atom of the digit's extent: cut a free atom it divides, which the
      // caller places again on the finer plan digits.
      const MeshDigit &meshExtent = mesh.digits[*meshDigit];
      assert(meshExtent.extent >= 2 &&
             "a held mesh digit has extent at least 2");
      auto *composite = llvm::find_if(free, [&](PlanDigit candidate) {
        return digits.extents[candidate] % meshExtent.extent == 0;
      });
      if (composite != free.end()) {
        digits.splitAtom(*composite, meshExtent.extent);
        didSplit = true;
        return holding;
      }
      drops.push_back({*meshDigit, mesh.digits[*meshDigit].extent});
      continue;
    }
    holding[*target] = meshDigit;
    free.erase(target);
  }
  return holding;
}

} // namespace

PlanView termDimensions(const PlanDigits &digits,
                        ArrayRef<SmallVector<PlanDigit>> roleDims,
                        ArrayRef<PlanDigit> batchAtoms) {
  PlanView dimensions(roleDims.begin(), roleDims.end());
  for (PlanDigit atom : batchAtoms)
    dimensions.push_back({atom});
  llvm::append_range(dimensions, digits.unitBatchDims);
  return dimensions;
}

std::array<PlanView, 2> getTermViews(const PlanDigits &digits,
                                     GrammarTermOp term) {
  DerivationTensorOp input = term.getTensor(/*isOutput=*/false, 0);
  // Batch atoms in the input's order, so that paired dimensions line up.
  const auto &roleDims = digits.roleDims.find(term)->second;
  SmallVector<PlanDigit> roleAtoms;
  for (ArrayRef<PlanDigit> dimension : roleDims.front())
    llvm::append_range(roleAtoms, dimension);
  SmallVector<PlanDigit> batchAtoms = llvm::to_vector(llvm::make_filter_range(
      digits.tensorAtoms.lookup(input),
      [&](PlanDigit digit) { return !llvm::is_contained(roleAtoms, digit); }));

  return {termDimensions(digits, roleDims[0], batchAtoms),
          termDimensions(digits, roleDims[1], batchAtoms)};
}

TensorAssignment layOutTensor(const PlanDigits &digits,
                              const PlanView &dimensions,
                              const Holding &holding, const TermMesh &mesh) {
  TensorAssignment tensor;
  DenseMap<PlanDigit, DigitPlace> places;
  for (auto [dimension, dimensionDigits] : llvm::enumerate(dimensions)) {
    SmallVector<int64_t> &extents = tensor.dims.emplace_back();
    for (auto [index, digit] : llvm::enumerate(dimensionDigits)) {
      extents.push_back(digits.extents[digit]);
      places[digit] = DigitPlace{static_cast<int64_t>(dimension),
                                 static_cast<int64_t>(index)};
    }
  }
  tensor.layout.assign(mesh.digits.size(), std::nullopt);
  for (auto [digit, place] : places)
    if (std::optional<size_t> meshDigit = holding[digit])
      tensor.layout[*meshDigit] = place;
  tensor.localOrder = getNaturalLocalOrder(tensor.dims, tensor.layout);
  return tensor;
}

LogicalResult assignTerm(Operation *op, MaterializedPlan &materialized,
                         const PlanDigits &digits, GrammarTermOp term,
                         const Holding &inputHolding,
                         const Holding &outputHolding, const TermMesh &mesh) {
  std::array<PlanView, 2> views = getTermViews(digits, term);
  TermAssignment assignment;
  assignment.mesh = mesh;
  assignment.inputs.push_back(
      layOutTensor(digits, views[0], inputHolding, mesh));
  assignment.outputs.push_back(
      layOutTensor(digits, views[1], outputHolding, mesh));
  if (failed(checkTermAdmits(term, assignment, op->getLoc())))
    return failure();

  materialized.plan.kinds.push_back(term.getKind().str());
  materialized.plan.assignments.push_back(std::move(assignment));
  materialized.terms.push_back(term);
  materialized.termViews.push_back(std::move(views));
  return success();
}

void wireNodes(PlacedPlan &plan, ArrayRef<PlanView> boundaryViews) {
  assert(llvm::all_of(plan.terms,
                      [](const PlacedPlan::Term &term) {
                        return term.views.size() == term.nodes.size();
                      }) &&
         "a term has a view per tensor position");
  for (auto [index, term] : llvm::enumerate(plan.terms))
    for (size_t position = 0; position < term.numInputs(); ++position)
      plan.nodes[term.nodes[position]].readers.emplace_back(index, position);

  // The rules of PlacedPlan's node view, in order: a node keeps the view of
  // the first rule that applies to it.
  SmallVector<bool> hasView(plan.nodes.size(), false);
  auto setView = [&](unsigned node, const PlanView &view) {
    if (hasView[node])
      return;
    plan.nodes[node].view = view;
    hasView[node] = true;
  };
  for (auto [end, view] : llvm::zip_equal(plan.ends, boundaryViews))
    setView(end.node, view);
  for (bool relayoutOutputs : {true, false})
    for (const PlacedPlan::Term &term : plan.terms)
      if (isRelayout(term.term))
        setView(term.nodes[relayoutOutputs], term.views[relayoutOutputs]);
  for (const PlacedPlan::Term &term : plan.terms)
    for (size_t position = term.numInputs(); position < term.nodes.size();
         ++position)
      setView(term.nodes[position], term.views[position]);
  assert(llvm::all_of(hasView, [](bool has) { return has; }) &&
         "every tensor node is a boundary tensor or a term's output");

#ifndef NDEBUG
  // lowerPlan declares an input end's edge and a relayout's edge over the
  // first reader of its tensor, and builds an output end's edge after every
  // term, so such tensors are read and no tensor is both a unit operand and
  // a unit result.
  SmallVector<bool> isInput(plan.nodes.size(), false);
  for (const PlacedPlan::End &end : plan.ends) {
    if (!end.isOutput) {
      isInput[end.node] = true;
      assert(!plan.nodes[end.node].readers.empty() && "a unit operand is read");
    }
  }
  for (const PlacedPlan::End &end : plan.ends)
    assert(!(end.isOutput && isInput[end.node]) &&
           "no tensor is both a unit operand and a unit result");
  for (const PlacedPlan::Term &term : plan.terms)
    assert((!isRelayout(term.term) ||
            !plan.nodes[term.nodes[1]].readers.empty() ||
            llvm::any_of(plan.ends,
                         [&](const PlacedPlan::End &end) {
                           return end.isOutput && end.node == term.nodes[1];
                         })) &&
           "a relayout's output is read or is a unit result");
#endif
}

bool PlacedPlan::End::moves() const {
  return !sameTensorAssignment(contract, held);
}

size_t PlacedPlan::numInputEnds() const {
  return llvm::count_if(ends, [](const End &end) { return !end.isOutput; });
}

bool PlacedPlan::isChain() const {
  if (ends.size() != 2 || numInputEnds() != 1)
    return false;
  unsigned current = ends.front().node;
  for (const Term &term : terms) {
    if (term.nodes.size() != 2 || term.nodes[0] != current)
      return false;
    current = term.nodes[1];
  }
  return current == ends.back().node;
}

PlacedPlan placeChain(const MaterializedPlan &plan) {
  size_t numTerms = plan.terms.size();
  PlacedPlan placed;
  placed.digitExtents = plan.digitExtents;
  assert(!isRelayout(plan.terms.front()) && !isRelayout(plan.terms.back()) &&
         "a plan starts and ends with a term other than a relayout");
  // Node 0 is the unit's operand and node `index + 1` term `index`'s output.
  placed.nodes.resize(numTerms + 1);
  for (size_t index = 0; index < numTerms; ++index) {
    const std::array<PlanView, 2> &views = plan.termViews[index];
    placed.terms.push_back(PlacedPlan::Term{
        plan.terms[index],
        plan.plan.assignments[index],
        {views[0], views[1]},
        {static_cast<unsigned>(index), static_cast<unsigned>(index + 1)}});
  }
  const TensorAssignment &input = plan.plan.assignments.front().inputs.front();
  const TensorAssignment &output = plan.plan.assignments.back().outputs.front();
  placed.ends = {PlacedPlan::End{0, false, 0, input, input},
                 PlacedPlan::End{1, true, static_cast<unsigned>(numTerms),
                                 output, output}};
  wireNodes(placed, plan.boundaryViews);
  return placed;
}

std::optional<std::string> getRelayoutRejection(const PlacedPlan &plan) {
  SmallVector<bool> isBoundary(plan.nodes.size(), false);
  for (const PlacedPlan::End &end : plan.ends)
    isBoundary[end.node] = true;
  auto isRelayoutTerm = [&](size_t index) {
    return isRelayout(plan.terms[index].term);
  };
  for (auto [index, term] : llvm::enumerate(plan.terms)) {
    if (!isRelayout(term.term))
      continue;
    auto reject = [&, index = index](StringRef what) {
      return (Twine("not yet implemented: relayout term ") + Twine(index) +
              " " + what)
          .str();
    };
    unsigned input = term.nodes[0];
    unsigned output = term.nodes[1];
    // Two edges back to back. No current rule puts a relayout next to an end
    // or another relayout; lowering one needs an anchor between the edges,
    // or, for a run, a price of the merged edge from the segment pricer.
    if (isBoundary[input] || isBoundary[output])
      return reject("reads or writes a boundary tensor, whose end's edge it "
                    "would meet");
    if (llvm::any_of(plan.terms, [&](const PlacedPlan::Term &other) {
          return isRelayout(other.term) && other.nodes[1] == input;
        }))
      return reject("reads another relayout's output, whose edge it would "
                    "meet");
    if (isRelayoutTerm(plan.nodes[output].readers.front().first))
      return reject("is read first by another relayout, whose edge it would "
                    "meet");
    if (plan.nodes[input].view != term.views[0])
      return reject("reads its input in another view than its input node's, "
                    "which needs a kernel holding only glue");
  }
  return std::nullopt;
}

UnitTerms getUnitTerms(const PlacedPlan &plan) {
  assert(!getRelayoutRejection(plan) &&
         "every relayout reads and writes its nodes in their views");
  UnitTerms unitTerms;
  for (const PlacedPlan::Term &term : plan.terms) {
    if (isRelayout(term.term)) {
      unitTerms.push_back(std::nullopt);
      continue;
    }
    UnitTerm unitTerm{term.term, term.views, {}, {}, plan.digitExtents};
    for (auto [position, node] : llvm::enumerate(term.nodes))
      (position < term.numInputs() ? unitTerm.argumentViews
                                   : unitTerm.resultViews)
          .push_back(plan.nodes[node].view);
    unitTerms.push_back(std::move(unitTerm));
  }
  return unitTerms;
}

void finishPlacement(MaterializedPlan &materialized, const PlanDigits &digits,
                     const ContractAxes &aligned, ArrayRef<KeyAxisRef> axisMap,
                     const TermAssignment &contract) {
  materialized.digitExtents.assign(digits.extents.begin(),
                                   digits.extents.end());
  for (bool isOutput : {false, true}) {
    size_t position = isOutput ? contract.inputs.size() : 0;
    const TensorAssignment &tensor =
        isOutput ? contract.outputs.front() : contract.inputs.front();
    PlanView &view = materialized.boundaryViews[isOutput];
    for (auto [dimension, extents] : llvm::enumerate(tensor.dims)) {
      SmallVector<PlanDigit> &dimensionDigits = view.emplace_back();
      for (size_t digit = 0; digit < extents.size(); ++digit)
        llvm::append_range(
            dimensionDigits,
            digitsOfContractPlace(digits, aligned, axisMap, position,
                                  DigitPlace{static_cast<int64_t>(dimension),
                                             static_cast<int64_t>(digit)}));
    }
  }
}

namespace {

// Places the contract's mesh digits on every tensor of the materialized plan
// by the rule above, and gives each term its assignment: its role dimensions,
// then one dimension per batch atom, then the unit's batch dimensions.
// Fails, with an error at `op`, when a term transforms a held digit, the last
// term's output doesn't match the contract, or a term doesn't admit its
// assignment.
//
// When a relayout would gather a held mesh digit for lack of an atom of its
// extent but a free composite atom is divisible by it, placeRelayoutOutput cuts
// that atom in `digits` (every tensor of the plan then lists the finer digits)
// and sets `didSplit`; the caller places the whole plan again. The mesh digits
// the round's relayouts gather are left in `drops`.
LogicalResult placeTermsOnce(Operation *op, MaterializedPlan &materialized,
                             PlanDigits &digits, bool &didSplit,
                             SmallVectorImpl<DroppedDigit> &drops,
                             const TermChain &chain,
                             const ContractAxes &aligned,
                             ArrayRef<KeyAxisRef> axisMap,
                             const TermAssignment &contract) {
  materialized.plan.kinds.clear();
  materialized.plan.assignments.clear();
  materialized.terms.clear();
  materialized.termViews.clear();
  drops.clear();
  const TermMesh &mesh = contract.mesh;
  size_t outputPosition = contract.inputs.size();
  FailureOr<Holding> inputHolding = placeBoundary(
      op, digits, aligned, axisMap, /*position=*/0, contract.inputs.front());
  FailureOr<Holding> outputHolding = placeBoundary(
      op, digits, aligned, axisMap, outputPosition, contract.outputs.front());
  if (failed(inputHolding) || failed(outputHolding))
    return failure();

  DenseMap<Operation *, Holding> holdings;
  holdings[chain.input] = *inputHolding;

  for (size_t index = 0; index < chain.terms.size(); ++index) {
    GrammarTermOp term = chain.terms[index];
    DerivationTensorOp input = term.getTensor(/*isOutput=*/false, 0);
    DerivationTensorOp output = term.getTensor(/*isOutput=*/true, 0);
    auto found = holdings.find(input);
    if (found == holdings.end())
      return op->emitError()
             << "not yet implemented: a plan whose terms don't form a chain";
    const Holding &inputSide = found->second;

    Holding outputSide;
    if (isRelayout(term)) {
      outputSide = placeRelayoutOutput(chain, digits, didSplit, drops, input,
                                       inputSide, output, *outputHolding, mesh);
      if (didSplit)
        return success();
    } else {
      outputSide.assign(digits.extents.size(), std::nullopt);
      SmallVector<PlanDigit> outputAtoms = digits.tensorAtoms.lookup(output);
      for (PlanDigit digit : digits.naturalOrder(input)) {
        if (!inputSide[digit])
          continue;
        if (digit < digits.numAtoms && !llvm::is_contained(outputAtoms, digit))
          return op->emitError()
                 << "the plan's " << term.getKind() << " term " << index
                 << " transforms a digit held by mesh digit "
                 << *inputSide[digit];
        outputSide[digit] = inputSide[digit];
      }
    }
    if (output == chain.output) {
      if (outputSide != *outputHolding)
        return op->emitError()
               << "the plan's last term doesn't produce the contract's output "
                  "layout";
    }

    if (failed(assignTerm(op, materialized, digits, term, inputSide, outputSide,
                          mesh)))
      return failure();
    holdings[output] = std::move(outputSide);
  }
  finishPlacement(materialized, digits, aligned, axisMap, contract);
  return success();
}

// Places the plan's terms, repeating placeTermsOnce on the finer digits for as
// long as it cuts an atom. When logging is on, a placed plan reports the mesh
// digits its relayouts gather.
LogicalResult placeTerms(Operation *op, MaterializedPlan &materialized,
                         PlanDigits &digits, const TermChain &chain,
                         const ContractAxes &aligned,
                         ArrayRef<KeyAxisRef> axisMap,
                         const TermAssignment &contract) {
  // Each round cuts one more atom, so the rounds end.
  while (true) {
    bool didSplit = false;
    SmallVector<DroppedDigit> drops;
    LogicalResult placed =
        placeTermsOnce(op, materialized, digits, didSplit, drops, chain,
                       aligned, axisMap, contract);
    if (didSplit)
      continue;
    if (succeeded(placed) && isDebugLoggingOn(op))
      for (const DroppedDigit &drop : drops)
        op->emitRemark() << "the plan's relayout gathers mesh digit "
                         << drop.meshDigit << ": no free atom of extent "
                         << drop.extent;
    return placed;
  }
}

} // namespace

FailureOr<CanonicalString> contractString(Operation *op,
                                          const GrammarDescription &refined,
                                          ArrayRef<KeyAxisRef> axisMap,
                                          ArrayRef<uint64_t> keyExtents,
                                          const TermAssignment &contract) {
  FailureOr<ContractAxes> aligned = alignContractAxes(op, refined, contract);
  if (failed(aligned))
    return failure();
  return contractStringOfAligned(op, refined, *aligned, axisMap, keyExtents,
                                 contract);
}

namespace {

// What choosePlan fixes before trying a frontier string: the contract on the
// refined key.
struct ContractOnKey {
  const TermAssignment &contract;
  const GrammarDescription &refined;
  const ContractAxes &aligned;
  const InternedKey &key;
};

// The plan of the string `chosen`, the frontier string `frontierIndex` or,
// with none, the key's base string: its witness derivation materialized and
// the contract placed on it. The base string's witness is the base step, so
// its plan is the single base-case term. Fails, with an error at `op`, when
// the derivation can't carry the contract.
FailureOr<MaterializedPlan> planOnString(Operation *op,
                                         const ContractOnKey &onKey,
                                         std::optional<unsigned> frontierIndex,
                                         const CanonicalString &chosen) {
  MaterializedPlan materialized;
  SmallVector<Value> rootAxes;
  {
    DerivationCache::Access derivation =
        getDerivationCache(op->getContext()).use();
    Plan &plan = materialized.plan;
    plan.key = onKey.key.id;
    plan.frontierIndex = frontierIndex;
    plan.derivation =
        frontierIndex
            ? derivation.engine.derivation(onKey.key.id, *frontierIndex)
            : getBaseDerivation(onKey.key.id);
    materialized.chosen = chosen;
    llvm::raw_string_ostream os(materialized.derivationText);
    printDerivation(os, derivation.expander, plan.derivation);

    MaterializedDerivation instance = materializeDerivation(
        derivation.expander, onKey.key.id, plan.derivation);
    rootAxes = std::move(instance.rootAxes);
    materialized.derivationIR = std::move(instance.func);
  }

  func::FuncOp func = *materialized.derivationIR;
  FailureOr<TermChain> chain = readChain(op, func);
  if (failed(chain))
    return failure();
  PlanDigits digits = readPlanDigits(func, rootAxes, onKey.refined,
                                     onKey.key.axisMap, onKey.aligned);
  if (failed(placeTerms(op, materialized, digits, *chain, onKey.aligned,
                        onKey.key.axisMap, onKey.contract)))
    return failure();
  return materialized;
}

} // namespace

TensorAssignment splitTensorDigits(const TensorAssignment &tensor,
                                   size_t numMeshDigits,
                                   DigitSplitter piecesOf) {
  // Per digit, the indices of its pieces within its dimension.
  SmallVector<SmallVector<SmallVector<int64_t>>> newIndices;
  TensorAssignment result;
  result.layout.assign(numMeshDigits, std::nullopt);
  for (auto [dimension, extents] : llvm::enumerate(tensor.dims)) {
    auto &dimensionIndices = newIndices.emplace_back();
    SmallVector<int64_t> &dimensionExtents = result.dims.emplace_back();
    for (auto [digit, extent] : llvm::enumerate(extents)) {
      std::optional<size_t> held = getHoldingMeshDigit(
          tensor, DigitPlace{static_cast<int64_t>(dimension),
                             static_cast<int64_t>(digit)});
      auto &indices = dimensionIndices.emplace_back();
      for (DigitPiece piece : piecesOf(extent, held)) {
        int64_t index = dimensionExtents.size();
        indices.push_back(index);
        dimensionExtents.push_back(piece.extent);
        if (piece.meshDigit)
          result.layout[*piece.meshDigit] =
              DigitPlace{static_cast<int64_t>(dimension), index};
      }
    }
  }
  for (ArrayRef<DigitPlace> dimension : tensor.localOrder) {
    auto &places = result.localOrder.emplace_back();
    for (DigitPlace place : dimension)
      for (int64_t index : newIndices[place.dimension][place.digit])
        places.push_back(DigitPlace{place.dimension, index});
  }
  return result;
}

TermAssignment refineToPrimeMesh(const TermAssignment &contract) {
  TermAssignment refined;
  refined.mesh.symbol = contract.mesh.symbol;
  // primeDigits[old mesh digit] = the new mesh digits, major-first.
  SmallVector<SmallVector<size_t>> primeDigits;
  for (const MeshDigit &digit : contract.mesh.digits) {
    SmallVector<int64_t> primes(
        llvm::map_to_vector(getPrimeFactors(digit.extent), [](uint64_t prime) {
          return static_cast<int64_t>(prime);
        }));
    if (primes.empty())
      primes.push_back(1);
    SmallVector<MeshDigit> pieces(primes.size());
    int64_t stride = digit.stride;
    for (size_t index = primes.size(); index-- > 0;) {
      pieces[index] = MeshDigit{digit.axis, stride, primes[index]};
      stride *= primes[index];
    }
    auto &indices = primeDigits.emplace_back();
    for (const MeshDigit &piece : pieces) {
      indices.push_back(refined.mesh.digits.size());
      refined.mesh.digits.push_back(piece);
    }
  }

  auto refineTensor = [&](const TensorAssignment &tensor) {
    return splitTensorDigits(
        tensor, refined.mesh.digits.size(),
        [&](int64_t extent,
            std::optional<size_t> held) -> SmallVector<DigitPiece> {
          assert((!held || contract.mesh.digits[*held].extent >= 2) &&
                 "a held mesh digit has extent at least 2");
          if (!held)
            return SmallVector<DigitPiece>{{extent, std::nullopt}};
          ArrayRef<size_t> pieces = primeDigits[*held];
          assert((pieces.size() == 1 ||
                  extent == contract.mesh.digits[*held].extent) &&
                 "a held digit has its mesh digit's extent");
          if (pieces.size() == 1)
            return SmallVector<DigitPiece>{{extent, pieces.front()}};
          SmallVector<DigitPiece> split;
          for (size_t piece : pieces)
            split.push_back({refined.mesh.digits[piece].extent, piece});
          return split;
        });
  };
  for (const TensorAssignment &tensor : contract.inputs)
    refined.inputs.push_back(refineTensor(tensor));
  for (const TensorAssignment &tensor : contract.outputs)
    refined.outputs.push_back(refineTensor(tensor));
  return refined;
}

TermAssignment refineToPrimeDigits(const TermAssignment &contract) {
  TermAssignment refined;
  refined.mesh = contract.mesh;
  auto refineTensor = [&](const TensorAssignment &tensor) {
    return splitTensorDigits(
        tensor, contract.mesh.digits.size(),
        [](int64_t extent,
           std::optional<size_t> held) -> SmallVector<DigitPiece> {
          if (held || extent == 1)
            return {{extent, held}};
          SmallVector<DigitPiece> pieces;
          for (uint64_t prime : getPrimeFactors(extent))
            pieces.push_back({static_cast<int64_t>(prime), std::nullopt});
          return pieces;
        });
  };
  for (const TensorAssignment &tensor : contract.inputs)
    refined.inputs.push_back(refineTensor(tensor));
  for (const TensorAssignment &tensor : contract.outputs)
    refined.outputs.push_back(refineTensor(tensor));
  return refined;
}

FailureOr<RefinedAxes>
refineToContractDigits(const GrammarDescription &description,
                       const TermAssignment &contract) {
  auto dimsOf = [](ArrayRef<TensorAssignment> tensors) {
    return llvm::map_to_vector(
        tensors, [](const TensorAssignment &tensor) { return tensor.dims; });
  };
  return refineAxes(description, dimsOf(contract.inputs),
                    dimsOf(contract.outputs));
}

namespace {

// The string of `contract` on the key its own digits refine `description` to.
// choosePlan uses it for the contract as read, which the unit's boundary keeps,
// while its plan is placed on the prime refinement and so on another key.
FailureOr<CanonicalString> stringOnOwnKey(Operation *op,
                                          const GrammarDescription &description,
                                          const TermAssignment &contract) {
  FailureOr<RefinedAxes> refined =
      refineToContractDigits(description, contract);
  if (failed(refined))
    return op->emitError()
           << "the unit's contract doesn't refine its operator's axes";
  InternedKey key;
  {
    DerivationCache::Access derivation =
        getDerivationCache(op->getContext()).use();
    key = internKey(derivation, op, refined->description);
  }
  return contractString(op, refined->description, key.axisMap, key.extents,
                        contract);
}

} // namespace

void warnNonPowerOfTwoDigits(Operation *op, const TermAssignment &contract) {
  for (const MeshDigit &digit : contract.mesh.digits)
    if (!llvm::isPowerOf2_64(digit.extent) &&
        getDerivationCache(op->getContext())
            .markWarned(op, digit.axis, digit.stride, digit.extent))
      op->emitWarning() << "a unit's mesh digit of extent " << digit.extent
                        << " (axis " << digit.axis << ", stride "
                        << digit.stride
                        << ") is not a power of two: mixed radices are not "
                           "supported, and the plan splits it into "
                           "nondecreasing primes";
}

FailureOr<MaterializedPlan> choosePlan(Operation *op,
                                       const TermAssignment &readContract) {
  warnNonPowerOfTwoDigits(op, readContract);
  const TermAssignment contract = refineToPrimeMesh(readContract);
  FailureOr<TypedDescription> described = describe(op);
  if (failed(described))
    return failure();
  StringRef kind = described->description.kind.getValue();
  if (getGrammarRegistry(op->getContext()).getRules(kind).empty())
    return op->emitError() << "a derivation unit's operator (" << kind
                           << ") has no derivation rules";

  FailureOr<RefinedAxes> refined =
      refineToContractDigits(described->description, contract);
  if (failed(refined))
    return op->emitError()
           << "the unit's contract doesn't refine its operator's axes";
  FailureOr<CanonicalString> readOnItsKey =
      stringOnOwnKey(op, described->description, readContract);
  if (failed(readOnItsKey))
    return failure();
  const CanonicalString readString = std::move(*readOnItsKey);
  FailureOr<ContractAxes> aligned =
      alignContractAxes(op, refined->description, contract);
  if (failed(aligned))
    return failure();

  // The strings dominating the contract's, in the order they are tried: the
  // base string, then the frontier's in frontier order, each with its frontier
  // index (none for the base string).
  InternedKey key;
  std::optional<CanonicalString> string;
  SmallVector<std::pair<std::optional<unsigned>, CanonicalString>> dominating;
  {
    DerivationCache::Access derivation =
        getDerivationCache(op->getContext()).use();
    key = internKey(derivation, op, refined->description);
    FailureOr<CanonicalString> found = contractStringOfAligned(
        op, refined->description, *aligned, key.axisMap, key.extents, contract);
    if (failed(found))
      return failure();
    string = std::move(*found);
    FailureOr<ArrayRef<ParetoEntry>> frontier =
        lookupFrontier(derivation, op, key.id);
    if (failed(frontier))
      return failure();
    // The frontier holds the strings no other string dominates, so a key
    // with derived strings usually has dropped its base string from it; the
    // base string is tried directly so that a contract it admits is lowered as
    // the operator itself. A base string that is on the frontier is tried once.
    CanonicalString base = getBaseString(derivation, key.id);
    bool baseDominates = StringDomain::dominates(base, *string);
    if (baseDominates)
      dominating.emplace_back(std::nullopt, base);
    for (auto [index, entry] : llvm::enumerate(*frontier))
      if (StringDomain::dominates(entry.value, *string) &&
          !(baseDominates && entry.value == base))
        dominating.emplace_back(index, entry.value);
  }
  if (dominating.empty())
    return op->emitError() << "no derivation of " << kind
                           << " admits this contract: "
                           << mlir::debugString(readString);

  // Dominance is on the key's strings alone: it ignores the unit's peeled
  // batch axes and where placement puts the contract's mesh digits, so a
  // dominating string's derivation can still fail to place. Each is tried in
  // order and the first that places is the plan.
  ContractOnKey onKey{contract, refined->description, *aligned, key};
  std::string failures;
  for (auto &[frontierIndex, chosen] : dominating) {
    std::string message;
    FailureOr<MaterializedPlan> placed;
    {
      ScopedDiagnosticHandler handler(
          op->getContext(), [&](Diagnostic &diagnostic) {
            if (diagnostic.getSeverity() != DiagnosticSeverity::Error)
              return failure();
            message += (message.empty() ? "" : "; ") + diagnostic.str();
            return success();
          });
      placed = planOnString(op, onKey, frontierIndex, chosen);
    }
    if (succeeded(placed)) {
      placed->contract = readString;
      return placed;
    }
    failures += (frontierIndex ? "\n  string " + std::to_string(*frontierIndex)
                               : std::string("\n  base string")) +
                ": " + message;
  }
  return op->emitError() << "no derivation of " << kind
                         << " places this contract: "
                         << mlir::debugString(readString)
                         << "; every dominating string fails:" << failures;
}

OperatorAxesAttr getBatchedRoles(OperatorAxesAttr roles,
                                 ArrayRef<PlanView> views,
                                 ArrayRef<uint64_t> digitExtents) {
  SmallVector<int64_t> extents(roles.getAxisExtents());
  // The batch dimensions seen so far, each the digits of one batch axis.
  SmallVector<ArrayRef<size_t>> batchAxes;
  std::array<SmallVector<SmallVector<SmallVector<int64_t>>>, 2> dimensions;
  size_t numInputs = roles.getMappings(/*isOutput=*/false).size();
  for (auto [position, view] : llvm::enumerate(views)) {
    bool isOutput = position >= numInputs;
    sdy::TensorMappingAttr mapping =
        roles.getMappings(isOutput)[isOutput ? position - numInputs : position];
    SmallVector<SmallVector<int64_t>> &tensor =
        dimensions[isOutput].emplace_back();
    for (sdy::DimMappingAttr dimension : mapping.getDimMappings())
      tensor.emplace_back(dimension.getFactorIndices());
    for (ArrayRef<size_t> batch : ArrayRef(view).drop_front(tensor.size())) {
      auto *found = llvm::find(batchAxes, batch);
      if (found == batchAxes.end()) {
        int64_t extent = 1;
        for (size_t digit : batch)
          extent *= digitExtents[digit];
        extents.push_back(extent);
        batchAxes.push_back(batch);
        found = std::prev(batchAxes.end());
      }
      tensor.push_back({roles.getNumAxes() +
                        static_cast<int64_t>(found - batchAxes.begin())});
    }
  }
  return OperatorAxesAttr::get(roles.getContext(), extents, dimensions[0],
                               dimensions[1]);
}

LogicalResult checkTermAdmits(GrammarTermOp term,
                              const TermAssignment &assignment,
                              Location errorLocation) {
  const GrammarKindEntry *entry =
      getGrammarRegistry(term.getContext()).lookup(term.getKind());
  assert(entry && "a derivation's terms are of registered kinds");
  if (entry->admits && !entry->admits(term, assignment))
    return emitError(errorLocation)
           << "the " << term.getKind() << " term doesn't admit its assignment: "
           << describeTensorPlacement(assignment.inputs.front()) << " -> "
           << describeTensorPlacement(assignment.outputs.front());
  return success();
}

std::string describeTensorPlacement(const TensorAssignment &tensor) {
  std::string text;
  llvm::raw_string_ostream os(text);
  for (auto [dimension, extents] : llvm::enumerate(tensor.dims)) {
    os << "(";
    for (auto [digit, extent] : llvm::enumerate(extents)) {
      if (digit)
        os << " ";
      os << extent;
      if (std::optional<size_t> meshDigit = getHoldingMeshDigit(
              tensor, DigitPlace{static_cast<int64_t>(dimension),
                                 static_cast<int64_t>(digit)}))
        os << "@" << *meshDigit;
    }
    os << ")";
  }
  return text;
}

} // namespace mlir::enzyme::distributed
