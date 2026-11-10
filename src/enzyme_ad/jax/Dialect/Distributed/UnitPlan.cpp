#include "UnitPlan.h"

#include "DerivationIR.h"
#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"

#include "mlir/Support/DebugStringHelper.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir::enzyme::distributed {

namespace {

// Per tensor position (inputs, then outputs), per dimension, per digit of the
// contract: the axis of the refined description it is, or nullopt for a digit
// of extent 1, which no axis stands for.
using ContractAxes =
    SmallVector<SmallVector<SmallVector<std::optional<int64_t>>>>;

const TensorAssignment &getContractTensor(const TermAssignment &contract,
                                          size_t position) {
  return position < contract.inputs.size()
             ? contract.inputs[position]
             : contract.outputs[position - contract.inputs.size()];
}

// Lines each contract digit up with the axis of `refined` it is: refined to
// the contract's digits, each dimension's axes of extent above 1 are its
// digits of extent above 1, in order.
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

//===----------------------------------------------------------------------===//
// Placement
//===----------------------------------------------------------------------===//

// The placement rule: which mesh digit holds each digit on each tensor.
//
// The plan is a chain of single-input, single-output terms (dft, twiddle,
// relayout) from the unit's input to its output. A tensor's placement is a
// Holding, the mesh digit (or local) of every plan digit, plus how its local
// digits are stored. The contract fixes the two ends and the rule below
// determines the tensors between:
//
// - Boundary tensors (the unit's input and output). Each mesh digit the
//   contract places at some digit of a tensor holds the plan digit that
//   contract digit stands for. That must be a single atom of the derivation
//   or a digit of the unit's peeled batch; a contract digit that the
//   derivation cuts into several atoms isn't supported. The contract's local
//   order gives the storage.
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
//   A mesh digit with no such atom is dropped, which makes the relayout
//   gather it. Batch digits keep their holder either way.
// - Storage of an intermediate tensor's local digits. They form one local
//   dimension in the tensor's natural order (the unit's batch digits, then its
//   atoms), except that a twiddle that changes neither digits nor holding
//   keeps its input's storage.

// A digit of a plan: an atom of its derivation IR (ids 0 to numAtoms - 1), or a
// digit of the unit's own batch, which its key peels and the derivation IR
// doesn't see (numAtoms + its peeled number).
using PlanDigit = size_t;

// Which mesh digit holds each plan digit on one tensor; nullopt for local.
using Holding = SmallVector<std::optional<size_t>>;

// The plan's derivation IR read as digits.
struct PlanDigits {
  SmallVector<uint64_t> extents;
  size_t numAtoms = 0;
  // Per key axis, the atoms of its instance root, major-first.
  SmallVector<SmallVector<PlanDigit>> rootAtoms;
  // The unit's batch dimensions as the contract's input lays them out, each
  // its peeled digits major-first. Every tensor of the plan carries them.
  SmallVector<SmallVector<PlanDigit>> unitBatchDims;
  // Per tensor node, its atoms in its natural order: its factors' atoms in
  // factor order, major-first.
  DenseMap<Operation *, SmallVector<PlanDigit>> tensorAtoms;
  // Per term and tensor position (inputs, then outputs), the atoms of each of
  // its role dimensions, major-first.
  DenseMap<Operation *, SmallVector<SmallVector<SmallVector<PlanDigit>>>>
      roleDims;

  SmallVector<PlanDigit> unitBatchDigits() const {
    SmallVector<PlanDigit> digits;
    for (ArrayRef<PlanDigit> dimension : unitBatchDims)
      llvm::append_range(digits, dimension);
    return digits;
  }
  // Every digit `tensor` holds: the unit's batch, then its atoms.
  SmallVector<PlanDigit> naturalOrder(Operation *tensor) const {
    SmallVector<PlanDigit> digits = unitBatchDigits();
    llvm::append_range(digits, tensorAtoms.lookup(tensor));
    return digits;
  }
};

// Reads `func`, the derivation IR the plan was materialized into, whose
// instance roots are the axes `rootAxes` (one per key axis). Atoms of extent 1
// are left out.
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

// The plan digits of the contract's digit at `place` of tensor position
// `position`: the atoms of its key axis's root, or its peeled batch digit.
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

// Where one tensor of the plan sits: which mesh digit holds each of its
// digits, and its local digits as local dimensions, major to minor.
struct TensorPlacement {
  Holding holding;
  SmallVector<SmallVector<PlanDigit>> storage;
};

// The placement of a boundary tensor, from the contract.
FailureOr<TensorPlacement>
placeBoundary(Operation *op, const PlanDigits &digits,
              const ContractAxes &aligned, ArrayRef<KeyAxisRef> axisMap,
              size_t position, const TensorAssignment &tensor) {
  TensorPlacement placement;
  placement.holding.assign(digits.extents.size(), std::nullopt);
  for (auto [meshDigit, place] : llvm::enumerate(tensor.layout)) {
    if (!place)
      continue;
    SmallVector<PlanDigit> held =
        digitsOfContractPlace(digits, aligned, axisMap, position, *place);
    if (held.size() != 1)
      return op->emitError() << "not yet implemented: a plan whose derivation "
                                "cuts a digit the contract holds";
    placement.holding[held.front()] = meshDigit;
  }
  for (ArrayRef<DigitPlace> localDimension : tensor.localOrder) {
    SmallVector<PlanDigit> &stored = placement.storage.emplace_back();
    for (DigitPlace place : localDimension)
      llvm::append_range(stored, digitsOfContractPlace(digits, aligned, axisMap,
                                                       position, place));
  }
  return placement;
}

// One local dimension of the unheld digits of `order`.
SmallVector<SmallVector<PlanDigit>> storeLocally(ArrayRef<PlanDigit> order,
                                                 const Holding &holding) {
  SmallVector<SmallVector<PlanDigit>> storage(1);
  for (PlanDigit digit : order)
    if (!holding[digit])
      storage.front().push_back(digit);
  return storage;
}

// The derivation as a chain of single-input, single-output terms, with each
// tensor node's consumer.
struct TermChain {
  SmallVector<GrammarTermOp> terms;
  DenseMap<Operation *, GrammarTermOp> consumer;
  DerivationTensorOp input, output;
};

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

bool isRelayout(GrammarTermOp term) { return term.getKind() == "relayout"; }

// Whether two tensors hold the same atoms, in any order.
bool sameDigits(const PlanDigits &digits, DerivationTensorOp lhs,
                DerivationTensorOp rhs) {
  SmallVector<PlanDigit> lhsAtoms = digits.tensorAtoms.lookup(lhs);
  SmallVector<PlanDigit> rhsAtoms = digits.tensorAtoms.lookup(rhs);
  llvm::sort(lhsAtoms);
  llvm::sort(rhsAtoms);
  return lhsAtoms == rhsAtoms;
}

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

// The holding of a relayout's output.
// - When the terms after it reach the unit's output with no other relayout,
//   it is the contract output's holding on the digits it shares with the
//   output: those terms carry it there unchanged.
// - Otherwise the mesh digits its input holds on atoms are carried over, in
//   the order they sit on the input, each onto the major-most free atom of the
//   output of the same extent that the following terms keep (top-aligned). A
//   mesh digit with no such atom is dropped, so the relayout gathers it.
// The unit's batch digits keep their holding either way.
Holding placeRelayoutOutput(const TermChain &chain, const PlanDigits &digits,
                            DerivationTensorOp input,
                            const Holding &inputHolding,
                            DerivationTensorOp output,
                            const Holding &outputContract,
                            const TermMesh &mesh) {
  Holding holding(digits.extents.size(), std::nullopt);
  if (reachesOutputUnrelaid(chain, output)) {
    for (PlanDigit digit : digits.naturalOrder(output))
      holding[digit] = outputContract[digit];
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
    if (target == free.end())
      continue;
    holding[*target] = meshDigit;
    free.erase(target);
  }
  return holding;
}

// The assignment of one tensor position of a term: its role dimensions, one
// dimension per batch atom in `batchAtoms` order, the unit's batch dimensions.
TensorAssignment layOutTensor(const PlanDigits &digits,
                              ArrayRef<SmallVector<PlanDigit>> roleDims,
                              ArrayRef<PlanDigit> batchAtoms,
                              const TensorPlacement &placement,
                              const TermMesh &mesh) {
  SmallVector<SmallVector<PlanDigit>> dimensions(roleDims.begin(),
                                                 roleDims.end());
  for (PlanDigit atom : batchAtoms)
    dimensions.push_back({atom});
  llvm::append_range(dimensions, digits.unitBatchDims);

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
    if (std::optional<size_t> meshDigit = placement.holding[digit])
      tensor.layout[*meshDigit] = place;
  for (ArrayRef<PlanDigit> localDimension : placement.storage)
    tensor.localOrder.push_back(
        llvm::map_to_vector(localDimension, [&](PlanDigit digit) {
          assert(places.count(digit) && "a tensor stores only its own digits");
          return places.lookup(digit);
        }));
  return tensor;
}

// A copy of the dft `term` whose roles also list `batchExtents` as both-sided
// axes, appended as dimensions after its own, built at `builder`.
GrammarTermOp buildBatchedDft(OpBuilder &builder, GrammarTermOp term,
                              ArrayRef<int64_t> batchExtents) {
  OperatorAxesAttr roles = term.getRoles();
  SmallVector<int64_t> extents(roles.getAxisExtents());
  auto withBatch = [&](bool isOutput) {
    SmallVector<SmallVector<int64_t>> dimensions;
    for (sdy::DimMappingAttr dimension :
         roles.getMappings(isOutput)[0].getDimMappings())
      dimensions.emplace_back(dimension.getFactorIndices());
    for (size_t batch = 0; batch < batchExtents.size(); ++batch)
      dimensions.push_back({roles.getNumAxes() + static_cast<int64_t>(batch)});
    return dimensions;
  };
  SmallVector<SmallVector<int64_t>> inputDims = withBatch(false);
  SmallVector<SmallVector<int64_t>> outputDims = withBatch(true);
  llvm::append_range(extents, batchExtents);
  auto batchedRoles = OperatorAxesAttr::get(term.getContext(), extents,
                                            {inputDims}, {outputDims});

  DerivationBuilder derivation(builder, term.getLoc());
  SmallVector<AxisFactor> factors;
  SmallVector<OperatorAxis> operatorAxes;
  for (int64_t extent : extents) {
    factors.push_back(derivation.newAxis(extent));
    operatorAxes.push_back(derivation.product({factors.back()}));
  }
  SmallVector<AxisFactor> inputFactors;
  for (ArrayRef<int64_t> dimension : inputDims)
    for (int64_t axis : dimension)
      inputFactors.push_back(factors[axis]);
  Type elementType = getElementTypes(term).first.front();
  DerivationTensor input = derivation.input(elementType, inputFactors);
  DerivationTensor output =
      derivation.term("dft", {input}, operatorAxes, batchedRoles,
                      term.getParams().value_or(nullptr), {elementType})[0];
  return cast<GrammarTermOp>(cast<DerivationTensorOp>(output.getDefiningOp())
                                 .getDefinition()
                                 .getDefiningOp());
}

// Places the contract's mesh digits on every tensor of the materialized plan
// by the rule above, and gives each term its assignment: its role dimensions,
// then one dimension per batch atom, then the unit's batch dimensions.
// Fails, with an error at `op`, when a term transforms a held digit, the last
// term's output doesn't match the contract, or a term doesn't admit its
// assignment.
LogicalResult placeTerms(Operation *op, MaterializedPlan &materialized,
                         const PlanDigits &digits, const TermChain &chain,
                         const ContractAxes &aligned,
                         ArrayRef<KeyAxisRef> axisMap,
                         const TermAssignment &contract) {
  const TermMesh &mesh = contract.mesh;
  size_t outputPosition = contract.inputs.size();
  FailureOr<TensorPlacement> inputPlacement = placeBoundary(
      op, digits, aligned, axisMap, /*position=*/0, contract.inputs.front());
  FailureOr<TensorPlacement> outputPlacement = placeBoundary(
      op, digits, aligned, axisMap, outputPosition, contract.outputs.front());
  if (failed(inputPlacement) || failed(outputPlacement))
    return failure();

  DenseMap<Operation *, TensorPlacement> placements;
  placements[chain.input] = *inputPlacement;

  OpBuilder batchedBuilder(op->getContext());
  // Detached: the builder has no insertion point yet.
  materialized.batchedTerms = batchedBuilder.create<func::FuncOp>(
      op->getLoc(), "batched_terms", batchedBuilder.getFunctionType({}, {}));
  batchedBuilder.setInsertionPointToStart(
      materialized.batchedTerms->addEntryBlock());

  const GrammarRegistry &registry = getGrammarRegistry(op->getContext());
  for (size_t index = 0; index < chain.terms.size(); ++index) {
    GrammarTermOp term = chain.terms[index];
    DerivationTensorOp input = term.getTensor(/*isOutput=*/false, 0);
    DerivationTensorOp output = term.getTensor(/*isOutput=*/true, 0);
    auto found = placements.find(input);
    if (found == placements.end())
      return op->emitError()
             << "not yet implemented: a plan whose terms don't form a chain";
    const TensorPlacement &inputSide = found->second;

    TensorPlacement outputSide;
    if (isRelayout(term)) {
      outputSide.holding =
          placeRelayoutOutput(chain, digits, input, inputSide.holding, output,
                              outputPlacement->holding, mesh);
    } else {
      outputSide.holding.assign(digits.extents.size(), std::nullopt);
      SmallVector<PlanDigit> outputAtoms = digits.tensorAtoms.lookup(output);
      for (PlanDigit digit : digits.naturalOrder(input)) {
        if (!inputSide.holding[digit])
          continue;
        if (digit < digits.numAtoms && !llvm::is_contained(outputAtoms, digit))
          return op->emitError()
                 << "the plan's " << term.getKind() << " term " << index
                 << " transforms a digit held by mesh digit "
                 << *inputSide.holding[digit];
        outputSide.holding[digit] = inputSide.holding[digit];
      }
    }
    if (output == chain.output) {
      if (outputSide.holding != outputPlacement->holding)
        return op->emitError()
               << "the plan's last term doesn't produce the contract's output "
                  "layout";
      outputSide = *outputPlacement;
    } else if (!isRelayout(term) && sameDigits(digits, input, output) &&
               outputSide.holding == inputSide.holding) {
      // An elementwise term (a twiddle) keeps its input's layout.
      outputSide.storage = inputSide.storage;
    } else {
      outputSide.storage =
          storeLocally(digits.naturalOrder(output), outputSide.holding);
    }

    // Batch atoms in the input's order, so that paired dimensions line up.
    const auto &roleDims = digits.roleDims.find(term)->second;
    SmallVector<PlanDigit> roleAtoms;
    for (ArrayRef<PlanDigit> dimension : roleDims.front())
      llvm::append_range(roleAtoms, dimension);
    SmallVector<PlanDigit> batchAtoms = llvm::to_vector(llvm::make_filter_range(
        digits.tensorAtoms.lookup(input), [&](PlanDigit digit) {
          return !llvm::is_contained(roleAtoms, digit);
        }));

    TermAssignment assignment;
    assignment.mesh = mesh;
    assignment.inputs.push_back(
        layOutTensor(digits, roleDims[0], batchAtoms, inputSide, mesh));
    assignment.outputs.push_back(
        layOutTensor(digits, roleDims[1], batchAtoms, outputSide, mesh));

    Operation *loweringOp = term;
    if (term.getKind() == "dft") {
      SmallVector<int64_t> batchExtents;
      for (PlanDigit atom : batchAtoms)
        batchExtents.push_back(digits.extents[atom]);
      for (ArrayRef<PlanDigit> dimension : digits.unitBatchDims) {
        int64_t extent = 1;
        for (PlanDigit digit : dimension)
          extent *= digits.extents[digit];
        batchExtents.push_back(extent);
      }
      loweringOp = buildBatchedDft(batchedBuilder, term, batchExtents);
    }
    const GrammarKindEntry *entry = registry.lookup(term.getKind());
    assert(entry && "a derivation's terms are of registered kinds");
    if (entry->admits && !entry->admits(loweringOp, assignment))
      return op->emitError()
             << "the plan's " << term.getKind() << " term " << index
             << " doesn't admit its assignment: "
             << describeTensorPlacement(assignment.inputs.front()) << " -> "
             << describeTensorPlacement(assignment.outputs.front());

    materialized.plan.kinds.push_back(term.getKind().str());
    materialized.plan.assignments.push_back(std::move(assignment));
    materialized.loweringOps.push_back(loweringOp);
    placements[output] = std::move(outputSide);
  }
  return success();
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
  const CanonicalString &string;
};

// The plan of the frontier string `frontierIndex` (whose value is `chosen`):
// its witness derivation materialized and the contract placed on it. Fails,
// with an error at `op`, when the derivation can't carry the contract.
FailureOr<MaterializedPlan> planOnString(Operation *op,
                                         const ContractOnKey &onKey,
                                         unsigned frontierIndex,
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
        derivation.engine.derivation(onKey.key.id, plan.frontierIndex);
    materialized.contract = onKey.string;
    materialized.chosen = chosen;
    llvm::raw_string_ostream os(materialized.derivationText);
    printDerivation(os, derivation.expander, plan.derivation);

    Instance instance =
        buildInstance(derivation.expander.key(onKey.key.id).getSpec());
    for (AxisFactor root : instance.roots)
      rootAxes.push_back(*axis::getFactorProvenanceAxis(root));
    materialize(derivation.expander, plan.derivation, instance.term);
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

FailureOr<MaterializedPlan> choosePlan(Operation *op,
                                       const TermAssignment &contract) {
  FailureOr<TypedDescription> described = describe(op);
  if (failed(described))
    return failure();
  StringRef kind = described->description.kind.getValue();
  if (getGrammarRegistry(op->getContext()).getRules(kind).empty())
    return op->emitError() << "a derivation unit's operator (" << kind
                           << ") has no derivation rules";

  auto dimsOf = [](ArrayRef<TensorAssignment> tensors) {
    return llvm::map_to_vector(
        tensors, [](const TensorAssignment &tensor) { return tensor.dims; });
  };
  FailureOr<RefinedAxes> refined =
      refineAxes(described->description, dimsOf(contract.inputs),
                 dimsOf(contract.outputs));
  if (failed(refined))
    return op->emitError()
           << "the unit's contract doesn't refine its operator's axes";
  FailureOr<ContractAxes> aligned =
      alignContractAxes(op, refined->description, contract);
  if (failed(aligned))
    return failure();

  // The frontier strings dominating the contract's, in frontier order, each
  // with its index.
  InternedKey key;
  std::optional<CanonicalString> string;
  SmallVector<std::pair<unsigned, CanonicalString>> dominating;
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
    for (auto [index, entry] : llvm::enumerate(*frontier))
      if (StringDomain::dominates(entry.value, *string))
        dominating.emplace_back(index, entry.value);
  }
  if (dominating.empty())
    return op->emitError() << "no derivation of " << kind
                           << " admits this contract: "
                           << mlir::debugString(*string);

  // Dominance is on the key's strings alone: it ignores the unit's peeled
  // batch axes and where placement puts the contract's mesh digits, so a
  // dominating string's derivation can still fail to place. Each is tried in
  // frontier order and the first that places is the plan.
  ContractOnKey onKey{contract, refined->description, *aligned, key, *string};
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
    if (succeeded(placed))
      return placed;
    failures += "\n  string " + std::to_string(frontierIndex) + ": " + message;
  }
  return op->emitError() << "no derivation of " << kind
                         << " places this contract: "
                         << mlir::debugString(*string)
                         << "; every dominating string fails:" << failures;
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
