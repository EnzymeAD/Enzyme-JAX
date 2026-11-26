#include "FlatPlan.h"

#include "DerivationIR.h"
#include "NormalizedCollective.h"
#include "Utilities.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"

namespace mlir::enzyme::distributed {

SmallVector<Position> FlatPlanUnit::getRunPositions(const Point &from,
                                                    const Point &to) const {
  SmallVector<Position> positions;
  size_t offset = 0;
  for (auto [dimension, count] : llvm::enumerate(numPositions)) {
    for (size_t index = from[dimension]; index < to[dimension]; ++index)
      positions.push_back(offset + index);
    offset += count;
  }
  return positions;
}

namespace {

bool isPowerOfTwoPrimes(uint64_t extent) {
  return llvm::all_of(getPrimeFactors(extent),
                      [](uint64_t prime) { return prime == 2; });
}

// `contract` with every digit cut into its primes, major-first. The mesh is
// prime already (refineToPrimeMesh), so held digits stay whole.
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

// The peeled number of the unit batch digit that `meshDigit` holds on the
// contract tensor at `position`, if it holds one.
std::optional<int64_t> heldBatchDigit(const FlatPlanUnit &unit, size_t position,
                                      const TensorAssignment &tensor,
                                      size_t meshDigit) {
  std::optional<DigitPlace> place = tensor.layout[meshDigit];
  if (!place)
    return std::nullopt;
  std::optional<int64_t> axis =
      unit.aligned[position][place->dimension][place->digit];
  if (!axis || !unit.key.axisMap[*axis].peeled)
    return std::nullopt;
  return unit.key.axisMap[*axis].index;
}

} // namespace

FailureOr<FlatPlanUnit> getFlatPlanUnit(Operation *op,
                                        const TermAssignment &contract) {
  FailureOr<TypedDescription> described = describe(op);
  if (failed(described))
    return failure();
  StringRef kind = described->description.kind.getValue();
  if (kind != "dft")
    return op->emitError() << "flat plans are only for dft units, not " << kind;
  // Odd primes are refused on the mesh and on the transformed dimensions (see
  // the positions below); the batch may have any extents.
  auto refuseOddPrimes = [&] {
    return op->emitError() << "not yet implemented: flat plans over odd primes "
                              "on the mesh or a transformed dimension";
  };
  if (llvm::any_of(contract.mesh.digits, [](const MeshDigit &digit) {
        return !isPowerOfTwoPrimes(digit.extent);
      }))
    return refuseOddPrimes();

  FlatPlanUnit unit;
  unit.op = op;
  unit.contract = refineToPrimeDigits(refineToPrimeMesh(contract));
  FailureOr<RefinedAxes> refined =
      refineToContractDigits(described->description, unit.contract);
  if (failed(refined))
    return op->emitError()
           << "the unit's contract doesn't refine its operator's axes";
  unit.refined = refined->description;
  FailureOr<ContractAxes> aligned =
      alignContractAxes(op, unit.refined, unit.contract);
  if (failed(aligned))
    return failure();
  unit.aligned = std::move(*aligned);

  // Positions from the key's roles: each transformed dimension's input key
  // axes major-first, and its output key axes, whose digit j is the mirror of
  // position n-1-j. Every one is a prime power of two, so of extent 2.
  {
    DerivationCache::Access derivation =
        getDerivationCache(op->getContext()).use();
    unit.key = internKey(derivation, op, unit.refined);
    OperatorAxesAttr roles =
        derivation.expander.key(unit.key.id).getSpec().getRoles();
    auto keyAxesOf = [&](sdy::DimMappingAttr dimension) {
      return llvm::to_vector(llvm::make_filter_range(
          dimension.getFactorIndices(),
          [&](int64_t axis) { return unit.key.extents[axis] != 1; }));
    };
    auto inputs = roles.getMappings(/*isResult=*/false)[0].getDimMappings();
    auto outputs = roles.getMappings(/*isResult=*/true)[0].getDimMappings();
    for (auto [input, output] : llvm::zip_equal(inputs, outputs)) {
      SmallVector<int64_t> inputAxes = keyAxesOf(input);
      SmallVector<int64_t> outputAxes = keyAxesOf(output);
      if (!llvm::all_of(
              llvm::concat<const int64_t>(inputAxes, outputAxes),
              [&](int64_t keyAxis) { return unit.key.extents[keyAxis] == 2; }))
        return refuseOddPrimes();
      assert(inputAxes.size() == outputAxes.size() &&
             "a dft dimension has as many prime input as output digits");
      unit.numPositions.push_back(inputAxes.size());
      llvm::append_range(unit.inputKeyAxes, inputAxes);
      unit.outputKeyAxes.append(outputAxes.rbegin(), outputAxes.rend());
    }
  }
  size_t numPositions = unit.getNumPositions();

  // Where each position is on the contract's two tensors.
  size_t outputPosition = unit.contract.inputs.size();
  auto placesOf = [&](size_t tensorPosition, ArrayRef<int64_t> keyAxes) {
    SmallVector<DigitPlace> places(numPositions);
    for (auto [dimension, digits] :
         llvm::enumerate(unit.aligned[tensorPosition]))
      for (auto [digit, axis] : llvm::enumerate(digits)) {
        if (!axis || unit.key.axisMap[*axis].peeled)
          continue;
        const auto *found = llvm::find(keyAxes, unit.key.axisMap[*axis].index);
        assert(found != keyAxes.end() &&
               "every key axis on a contract tensor is a position");
        places[found - keyAxes.begin()] = DigitPlace{
            static_cast<int64_t>(dimension), static_cast<int64_t>(digit)};
      }
    return places;
  };
  unit.inputPlaces = placesOf(0, unit.inputKeyAxes);
  unit.outputPlaces = placesOf(outputPosition, unit.outputKeyAxes);

  const TensorAssignment &input = unit.contract.inputs.front();
  const TensorAssignment &output = unit.contract.outputs.front();
  auto positionAt =
      [&](ArrayRef<DigitPlace> places,
          std::optional<DigitPlace> place) -> std::optional<Position> {
    if (!place)
      return std::nullopt;
    const auto *found = llvm::find(places, *place);
    assert(found != places.end() &&
           "a mask digit holds a position where it holds a digit");
    return found - places.begin();
  };
  for (auto [meshDigit, digit] : llvm::enumerate(unit.contract.mesh.digits)) {
    std::optional<int64_t> inputBatch =
        heldBatchDigit(unit, 0, input, meshDigit);
    std::optional<int64_t> outputBatch =
        heldBatchDigit(unit, outputPosition, output, meshDigit);
    if ((inputBatch || outputBatch) && inputBatch != outputBatch)
      return op->emitError()
             << "not yet implemented: a flat plan over a unit whose mesh digit "
             << meshDigit << " doesn't hold the same batch digit on both ends";
    if (digit.extent < 2 || inputBatch)
      continue;
    unit.maskDigits.push_back(meshDigit);
    unit.lin.push_back(positionAt(unit.inputPlaces, input.layout[meshDigit]));
    unit.lout.push_back(
        positionAt(unit.outputPlaces, output.layout[meshDigit]));
  }
  return unit;
}

namespace {

// Per tensor node of `shape`, where each position is: see
// FlatPlanShape::positionAtoms. Also records each run's terms and each
// change's relayout.
//
// A position starts on its input root atom. A dft or twiddle carries the
// atoms it keeps, and a dft drops exactly its run's positions. A relayout
// pairs its input and output role dimensions atom by atom: positions not yet
// consumed follow `inputBottom -> fresh`, and the run's positions arrive at
// their mirrored output root atoms, which its `middle -> outputBottom` pairs
// must produce. Earlier runs' positions are batch to it and carried.
void mapPositions(const FlatPlanUnit &unit, ArrayRef<Point> ends,
                  FlatPlanShape &shape) {
  const PlanDigits &digits = shape.digits;
  size_t numPositions = unit.getNumPositions();
  auto rootAtom = [&](int64_t keyAxis) {
    ArrayRef<PlanDigit> atoms = digits.rootAtoms[keyAxis];
    assert(atoms.size() == 1 && "a prime key axis is one atom");
    return atoms.front();
  };

  SmallVector<std::optional<PlanDigit>> &start =
      shape.positionAtoms[shape.chain.input];
  for (int64_t keyAxis : unit.inputKeyAxes)
    start.push_back(rootAtom(keyAxis));

  Point from(unit.numPositions.size(), 0);
  size_t run = 0;
  SmallVector<Position> consumed = unit.getRunPositions(from, ends[run]);
  for (auto [index, term] : llvm::enumerate(shape.chain.terms)) {
    DerivationTensorOp input = term.getTensor(/*isOutput=*/false, 0);
    DerivationTensorOp output = term.getTensor(/*isOutput=*/true, 0);
    SmallVector<std::optional<PlanDigit>> atoms =
        shape.positionAtoms.lookup(input);
    assert(atoms.size() == numPositions && "terms are visited in chain order");
    SmallVector<PlanDigit> outputAtoms = digits.tensorAtoms.lookup(output);
    SmallVector<std::optional<PlanDigit>> next(numPositions, std::nullopt);

    if (!isRelayout(term)) {
      bool isDft = term.getKind() == "dft";
      if (isDft)
        shape.runTerms.emplace_back();
      shape.runTerms.back().push_back(index);
      for (Position position = 0; position < numPositions; ++position) {
        std::optional<PlanDigit> atom = atoms[position];
        [[maybe_unused]] bool isConsumed =
            llvm::is_contained(consumed, position);
        if (atom && llvm::is_contained(outputAtoms, *atom)) {
          assert(!(isDft && isConsumed) && "a dft transforms its run");
          next[position] = atom;
          continue;
        }
        assert(isConsumed && (isDft || !atom) &&
               "only a dft drops a position, and only its run's");
      }
    } else {
      shape.changeTerms.push_back(index);
      const auto &roleDims = digits.roleDims.find(term)->second;
      DenseMap<PlanDigit, PlanDigit> paired;
      for (auto [inputDimension, outputDimension] :
           llvm::zip_equal(roleDims[0], roleDims[1])) {
        assert(inputDimension.size() == outputDimension.size() &&
               "a relayout's paired dimensions have their atoms cut alike");
        for (auto [source, target] :
             llvm::zip_equal(inputDimension, outputDimension))
          paired[source] = target;
      }
      DenseSet<PlanDigit> arriving;
      for (auto [source, target] : paired)
        arriving.insert(target);
      for (Position position = 0; position < numPositions; ++position) {
        if (llvm::is_contained(consumed, position)) {
          PlanDigit mirror = rootAtom(unit.outputKeyAxes[position]);
          assert(!atoms[position] && "the run's positions left at its dft");
          next[position] = mirror;
          continue;
        }
        PlanDigit atom = *atoms[position];
        auto found = paired.find(atom);
        if (found == paired.end()) {
          assert(llvm::is_contained(outputAtoms, atom) &&
                 "a relayout carries its batch");
          next[position] = atom;
          continue;
        }
        arriving.erase(found->second);
        next[position] = found->second;
      }
      // What `middle -> outputBottom` produces: the run's mirrored positions.
      for (Position position : consumed) {
        bool erased = arriving.erase(*next[position]);
        (void)erased;
        assert(erased && "a run's positions arrive at their mirrored output "
                         "atoms through the relayout's pairing");
      }
      assert(arriving.empty() && "the relayout's pairing moves only positions");
      from = ends[run];
      consumed = unit.getRunPositions(from, ends[++run]);
    }
    shape.positionAtoms[output] = std::move(next);
  }
  assert(run + 1 == ends.size() && "the chain has one relayout per change");
}

} // namespace

FlatPlanShape buildFlatPlanShape(const FlatPlanUnit &unit,
                                 ArrayRef<Point> ends) {
  MLIRContext *context = unit.op->getContext();
  FlatPlanShape shape;
  shape.maskDigits = unit.maskDigits;
  SmallVector<Value> rootAxes;
  {
    DerivationCache::Access access = getDerivationCache(context).use();
    BottomUpExpander &expander = access.expander;

    // Each level's block step and the keys of its children but the last,
    // which is the next level.
    struct Level {
      StepRef step;
      SmallVector<KeyId> baseChildren;
    };
    SmallVector<Level> levels;
    KeyId key = unit.key.id;
    SmallVector<size_t> remaining =
        llvm::to_vector(llvm::seq<size_t>(0, unit.numPositions.size()));
    Point from(unit.numPositions.size(), 0);
    for (const Point &to : ends.drop_back()) {
      // Per dimension still in the key: the extent the run consumes (each
      // position is of extent 2), 1 for none.
      SmallVector<int64_t> tops =
          llvm::map_to_vector(remaining, [&](size_t dimension) -> int64_t {
            return int64_t(1) << (to[dimension] - from[dimension]);
          });
      Attribute choice = DenseI64ArrayAttr::get(context, tops);
      ArrayRef<Step> steps = expander.steps(key);
      const Step *step = llvm::find_if(steps, [&](const Step &candidate) {
        return !candidate.isBase() && candidate.choice == choice;
      });
      assert(step != steps.end() && "every lattice move is a block choice");
      StepRef ref{key, static_cast<unsigned>(step - steps.begin())};
      const StepGraph &graph = expander.graph(ref);
      Level &level = levels.emplace_back();
      level.step = ref;
      for (const StepGraph::Occurrence &occurrence :
           ArrayRef(graph.occurrences).drop_back())
        level.baseChildren.push_back(occurrence.key);
      key = graph.occurrences.back().key;
      // Block 2 keeps the dimensions not yet consumed whole.
      llvm::erase_if(remaining, [&](size_t dimension) {
        return to[dimension] == unit.numPositions[dimension];
      });
      assert(static_cast<size_t>(expander.key(key)
                                     .getSpec()
                                     .getRoles()
                                     .getMappings(/*isResult=*/false)[0]
                                     .getDimMappings()
                                     .size()) == remaining.size() &&
             "block 2's dft has the dimensions not yet consumed");
      from = to;
    }

    Derivation derivation = getBaseDerivation(key);
    for (Level &level : llvm::reverse(levels)) {
      Derivation outer{level.step, {}};
      for (KeyId child : level.baseChildren)
        outer.children.push_back(getBaseDerivation(child));
      outer.children.push_back(std::move(derivation));
      derivation = std::move(outer);
    }
    shape.derivation = derivation;
    llvm::raw_string_ostream os(shape.derivationText);
    printDerivation(os, expander, shape.derivation);

    MaterializedDerivation instance =
        materializeDerivation(expander, unit.key.id, shape.derivation);
    rootAxes = std::move(instance.rootAxes);
    shape.derivationIR = std::move(instance.func);
  }

  func::FuncOp func = *shape.derivationIR;
  FailureOr<TermChain> chain = readChain(unit.op, func);
  assert(succeeded(chain) && "a block derivation of a dft is a chain");
  shape.chain = std::move(*chain);
  shape.digits = readPlanDigits(func, rootAxes, unit.refined, unit.key.axisMap,
                                unit.aligned);
  // Composite atoms (block 1's `middle` and the relayout's `fresh` axes) are
  // cut into prime atoms, so every position is one atom.
  for (PlanDigit atom = 0; atom < shape.digits.numAtoms; ++atom) {
    uint64_t extent = shape.digits.extents[atom];
    if (extent < 2)
      continue;
    uint64_t prime = getPrimeFactors(extent).front();
    if (prime != extent)
      shape.digits.splitAtom(atom, prime);
  }
  mapPositions(unit, ends, shape);

  shape.unitBatchHolding.assign(shape.digits.extents.size(), std::nullopt);
  for (auto [meshDigit, place] :
       llvm::enumerate(unit.contract.inputs.front().layout)) {
    if (!place)
      continue;
    SmallVector<PlanDigit> held = digitsOfContractPlace(
        shape.digits, unit.aligned, unit.key.axisMap, /*position=*/0, *place);
    if (held.size() == 1 && held.front() >= shape.digits.numAtoms)
      shape.unitBatchHolding[held.front()] = meshDigit;
  }
  return shape;
}

Holding holdingAt(const FlatPlanShape &shape, DerivationTensorOp tensor,
                  const Layout &layout) {
  Holding holding = shape.unitBatchHolding;
  ArrayRef<std::optional<PlanDigit>> atoms =
      shape.positionAtoms.find(tensor)->second;
  for (auto [maskDigit, position] : llvm::zip_equal(shape.maskDigits, layout)) {
    if (!position)
      continue;
    assert(atoms[*position] && "a layout holds only positions on the tensor");
    holding[*atoms[*position]] = maskDigit;
  }
  return holding;
}

TensorAssignment boundaryAt(const FlatPlanUnit &unit, bool isOutput,
                            const Layout &layout) {
  TensorAssignment tensor =
      isOutput ? unit.contract.outputs.front() : unit.contract.inputs.front();
  ArrayRef<DigitPlace> places = isOutput ? unit.outputPlaces : unit.inputPlaces;
  for (auto [maskDigit, position] : llvm::zip_equal(unit.maskDigits, layout))
    tensor.layout[maskDigit] =
        position ? std::optional<DigitPlace>(places[*position]) : std::nullopt;
  tensor.localOrder = getNaturalLocalOrder(tensor.dims, tensor.layout);
  return tensor;
}

size_t replicatedCount(const Layout &layout) {
  return llvm::count(layout, std::nullopt);
}

int64_t layoutBytes(const FlatPlanUnit &unit, const Layout &layout) {
  Type elementType =
      cast<ShapedType>(unit.op->getOperand(0).getType()).getElementType();
  RankedTensorType local =
      getLocalType(boundaryAt(unit, /*isOutput=*/false, layout), elementType);
  return local.getNumElements() * elementBytesOf(elementType);
}

std::string formatPoint(const Point &point) {
  return llvm::join(
      llvm::map_range(point,
                      [](size_t count) { return std::to_string(count); }),
      ".");
}

std::string formatLayout(const Layout &layout) {
  return "[" +
         llvm::join(llvm::map_range(layout,
                                    [](std::optional<Position> position) {
                                      return position
                                                 ? std::to_string(*position)
                                                 : std::string("-");
                                    }),
                    " ") +
         "]";
}

namespace {

// Checks `plan` against `unit` (see materializeFlatPlan), with an error at the
// unit's op for the first problem.
LogicalResult verifyFlatPlan(const FlatPlanUnit &unit, const FlatPlan &plan) {
  Operation *op = unit.op;
  size_t numDimensions = unit.numPositions.size();
  assert(!plan.runs.empty() && "a flat plan has a run");
  Point from(numDimensions, 0);
  for (auto [index, run] : llvm::enumerate(plan.runs)) {
    if (run.end.size() != numDimensions)
      return op->emitError()
             << "the flat plan's run " << index << " ends at a point of "
             << run.end.size() << " dimensions; the unit's dft has "
             << numDimensions;
    bool grows = false;
    for (auto [dimension, count] : llvm::enumerate(run.end)) {
      if (count < from[dimension] || count > unit.numPositions[dimension])
        return op->emitError()
               << "the flat plan's run " << index << " ends at "
               << formatPoint(run.end) << ", which doesn't grow from "
               << formatPoint(from) << " within "
               << formatPoint(unit.numPositions);
      grows |= count > from[dimension];
    }
    if (!grows)
      return op->emitError()
             << "the flat plan's run " << index
             << " consumes nothing: it ends at " << formatPoint(run.end);
    if (run.layout.size() != unit.maskDigits.size())
      return op->emitError()
             << "the flat plan's run " << index << " has a layout of length "
             << run.layout.size() << "; the unit has " << unit.maskDigits.size()
             << " mask digits";
    SmallVector<Position> consumed = unit.getRunPositions(from, run.end);
    for (auto [maskIndex, position] : llvm::enumerate(run.layout)) {
      if (!position)
        continue;
      if (*position >= unit.getNumPositions())
        return op->emitError()
               << "the flat plan's run " << index << " places mask digit "
               << maskIndex << " on position " << *position
               << ", past the unit's " << unit.getNumPositions();
      if (llvm::is_contained(ArrayRef(run.layout).take_front(maskIndex),
                             position))
        return op->emitError() << "the flat plan's run " << index
                               << " holds position " << *position << " twice";
      if (llvm::is_contained(consumed, *position))
        return op->emitError()
               << "the flat plan's run " << index << " holds position "
               << *position << ", which it consumes";
    }
    from = run.end;
  }
  if (from != unit.numPositions)
    return op->emitError() << "the flat plan ends at " << formatPoint(from)
                           << ", not at the full point "
                           << formatPoint(unit.numPositions);
  return success();
}

} // namespace

namespace {

// A builder inserting into a fresh `materialized.batchedTerms`, as placeTerm
// requires.
OpBuilder startBatchedTerms(const FlatPlanUnit &unit,
                            MaterializedPlan &materialized) {
  OpBuilder builder(unit.op->getContext());
  // Detached: the builder has no insertion point yet.
  materialized.batchedTerms = builder.create<func::FuncOp>(
      unit.op->getLoc(), "batched_terms", builder.getFunctionType({}, {}));
  builder.setInsertionPointToStart(materialized.batchedTerms->addEntryBlock());
  return builder;
}

} // namespace

LogicalResult placeTerm(const FlatPlanUnit &unit, const FlatPlanShape &shape,
                        size_t index, const Layout &inputLayout,
                        const Layout &outputLayout,
                        MaterializedPlan &materialized,
                        OpBuilder &batchedBuilder,
                        BatchedDftMemo *batchedDfts) {
  GrammarTermOp term = shape.chain.terms[index];
  Holding inputHolding =
      holdingAt(shape, term.getTensor(/*isOutput=*/false, 0), inputLayout);
  Holding outputHolding =
      holdingAt(shape, term.getTensor(/*isOutput=*/true, 0), outputLayout);
  assert((isRelayout(term) || inputHolding == outputHolding) &&
         "a dft or twiddle carries its run's holding");
  return assignTerm(unit.op, materialized, shape.digits, term, inputHolding,
                    outputHolding, unit.contract.mesh, batchedBuilder,
                    batchedDfts);
}

FailureOr<std::vector<TermAssignment>> layOutRun(const FlatPlanUnit &unit,
                                                 const FlatPlanShape &shape,
                                                 size_t run,
                                                 const Layout &layout) {
  // A scratch plan: placeTerm appends each term's assignment to it. Only the
  // assignments are kept, so the dfts' lowering ops come from the shape's
  // memo and the scratch plan builds none of its own.
  MaterializedPlan scratch;
  OpBuilder unusedBuilder(unit.op->getContext());
  for (size_t term : shape.runTerms[run])
    if (failed(placeTerm(unit, shape, term, layout, layout, scratch,
                         unusedBuilder, &shape.batchedDfts)))
      return failure();
  return std::move(scratch.plan.assignments);
}

FailureOr<PlacedFlatPlan> materializeFlatPlan(const FlatPlanUnit &unit,
                                              const FlatPlan &plan) {
  if (failed(verifyFlatPlan(unit, plan)))
    return failure();
  SmallVector<Point> ends = llvm::map_to_vector(
      plan.runs, [](const FlatPlan::Run &run) { return run.end; });
  FlatPlanShape shape = buildFlatPlanShape(unit, ends);

  PlacedFlatPlan placed;
  placed.op = unit.op;
  MaterializedPlan &materialized = placed.materialized;
  materialized.plan.key = unit.key.id;
  materialized.plan.derivation = shape.derivation;
  materialized.derivationText = shape.derivationText;

  // Per term, the run whose layout its input holds: a relayout's output holds
  // the next run's.
  SmallVector<size_t> runOfTerm(shape.chain.terms.size());
  for (auto [run, terms] : llvm::enumerate(shape.runTerms))
    for (size_t term : terms)
      runOfTerm[term] = run;
  for (auto [run, term] : llvm::enumerate(shape.changeTerms))
    runOfTerm[term] = run;

  OpBuilder batchedBuilder = startBatchedTerms(unit, materialized);
  for (auto [index, term] : llvm::enumerate(shape.chain.terms)) {
    size_t run = runOfTerm[index];
    const Layout &inputLayout = plan.runs[run].layout;
    const Layout &outputLayout =
        isRelayout(term) ? plan.runs[run + 1].layout : inputLayout;
    if (failed(placeTerm(unit, shape, index, inputLayout, outputLayout,
                         materialized, batchedBuilder)))
      return failure();
  }
  finishPlacement(materialized, shape.digits, unit.aligned, unit.key.axisMap,
                  unit.contract);
  materialized.derivationIR = std::move(shape.derivationIR);
  placed.runTerms = std::move(shape.runTerms);
  placed.changeTerms = std::move(shape.changeTerms);
  placed.enter = {
      unit.contract.inputs.front(),
      boundaryAt(unit, /*isOutput=*/false, plan.runs.front().layout)};
  placed.leave = {boundaryAt(unit, /*isOutput=*/true, plan.runs.back().layout),
                  unit.contract.outputs.front()};
  return placed;
}

} // namespace mlir::enzyme::distributed
