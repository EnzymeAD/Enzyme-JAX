#include "GeneralPlan.h"

#include "Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"

namespace mlir::enzyme::distributed {

FailureOr<SmallVector<StepChoice>>
parseStepChoices(StringRef text, function_ref<InFlightDiagnostic()> emitError) {
  SmallVector<StringRef> pieces;
  text.split(pieces, ',');
  SmallVector<StepChoice> choices;
  for (StringRef piece : pieces) {
    piece = piece.trim();
    if (piece.empty())
      return emitError() << "the derivation '" << text
                         << "' has an empty step: expected `base`, `<rule>` "
                            "or `<rule>:<choice>`";
    if (piece == "base") {
      choices.emplace_back();
      continue;
    }
    auto [rule, choiceText] = piece.split(':');
    // An empty rule means base (StepChoice), which a choice can't follow.
    if (rule.empty())
      return emitError() << "the derivation step '" << piece
                         << "' has a choice but no rule";
    if (rule == "base")
      return emitError() << "the derivation step '" << piece
                         << "' gives a choice to `base`, which takes none";
    StepChoice &choice = choices.emplace_back();
    choice.rule = rule.str();
    if (piece.contains(':') && choiceText.getAsInteger(10, choice.choice))
      return emitError() << "the derivation step '" << piece
                         << "' has a choice that isn't a number";
  }
  return choices;
}

namespace {

// Builds a derivation from its steps in pre-order, one key at a time.
class DerivationReader {
public:
  DerivationReader(BottomUpExpander &expander, ArrayRef<StepChoice> choices,
                   Location loc)
      : expander(expander), choices(choices), loc(loc),
        registry(getGrammarRegistry(loc.getContext())) {}

  FailureOr<Derivation> read(KeyId key) {
    if (next == choices.size())
      return emitError(loc) << "the derivation ends before choosing a step of "
                            << keyText(key);
    size_t index = next++;
    const StepChoice &choice = choices[index];
    ArrayRef<Step> steps = expander.steps(key);
    assert(steps.front().isBase() && "a key's first step is its base step");
    if (choice.rule.empty())
      return getBaseDerivation(key);

    StringRef kind = expander.key(key).getKind().getValue();
    SmallVector<unsigned> ruleSteps;
    for (auto [stepIndex, step] : llvm::enumerate(steps))
      if (step.rule && registry.getRule(*step.rule).name == choice.rule)
        ruleSteps.push_back(stepIndex);
    bool known = llvm::any_of(registry.getRules(kind), [&](RuleId rule) {
      return registry.getRule(rule).name == choice.rule;
    });
    if (!known) {
      InFlightDiagnostic error = emitError(loc);
      error << "derivation step " << index << " names rule `" << choice.rule
            << "`, which " << keyText(key) << " doesn't have; its rules are [";
      llvm::interleaveComma(registry.getRules(kind), error, [&](RuleId rule) {
        error << registry.getRule(rule).name;
      });
      return error << "]";
    }
    // Choices are named by their ordinal in the rule's own order, which a
    // decimated key's kept steps carry.
    const unsigned *found = llvm::find_if(ruleSteps, [&](unsigned stepIndex) {
      return steps[stepIndex].ordinal == choice.choice;
    });
    if (found == ruleSteps.end())
      return emitError(loc)
             << "derivation step " << index << " takes choice " << choice.choice
             << " of rule `" << choice.rule << "`, which has "
             << ruleSteps.size() << " choices on " << keyText(key);

    Derivation derivation{StepRef{key, *found}, {}};
    for (const StepGraph::Occurrence &occurrence :
         expander.graph(derivation.step).occurrences) {
      FailureOr<Derivation> child = read(occurrence.key);
      if (failed(child))
        return failure();
      derivation.children.push_back(std::move(*child));
    }
    return derivation;
  }

  bool readAll() const { return next == choices.size(); }

private:
  std::string keyText(KeyId key) {
    std::string text;
    llvm::raw_string_ostream os(text);
    expander.key(key).print(os);
    if (unsigned stride = expander.stride(key); stride != 1)
      os << " at stride " << stride;
    return text;
  }

  BottomUpExpander &expander;
  ArrayRef<StepChoice> choices;
  Location loc;
  const GrammarRegistry &registry;
  size_t next = 0;
};

// Records, for each leaf of `derivation` (a base step, which materialization
// leaves as a term) in pre-order, which is the order of the terms in the
// materialized IR: the printed rule step above it (`parent`) and its key.
void collectLeaves(BottomUpExpander &expander, const Derivation &derivation,
                   const std::string &parent, GeneralPlan &plan) {
  if (derivation.children.empty()) {
    plan.producers.push_back(parent);
    std::string key;
    llvm::raw_string_ostream os(key);
    expander.key(derivation.step.key).print(os);
    plan.keys.push_back(std::move(key));
    return;
  }
  std::string step;
  llvm::raw_string_ostream os(step);
  printStep(os, expander, derivation.step);
  for (const Derivation &child : derivation.children)
    collectLeaves(expander, child, step, plan);
}

// Each physical axis of `mesh` as its primes, nondecreasing major-first.
TermMesh primeMesh(PhysicalMeshOp mesh) {
  TermMesh termMesh{FlatSymbolRefAttr::get(mesh.getSymNameAttr()), {}};
  for (auto [axis, type] : llvm::enumerate(getPhysicalAxes(mesh))) {
    SmallVector<uint64_t> primes = getPrimeFactors(type.getExtent());
    if (primes.empty()) {
      termMesh.digits.push_back({axis, 1, 1});
      continue;
    }
    int64_t stride = type.getExtent();
    for (uint64_t prime : primes) {
      stride /= prime;
      termMesh.digits.push_back({axis, stride, static_cast<int64_t>(prime)});
    }
  }
  return termMesh;
}

SmallVector<PlanDigit> withoutDigits(ArrayRef<PlanDigit> digits,
                                     ArrayRef<SmallVector<PlanDigit>> remove) {
  return llvm::to_vector(llvm::make_filter_range(digits, [&](PlanDigit digit) {
    return llvm::none_of(remove, [&](ArrayRef<PlanDigit> dimension) {
      return llvm::is_contained(dimension, digit);
    });
  }));
}

} // namespace

SmallVector<SmallVector<unsigned>> getStepTies(BottomUpExpander &expander,
                                               StepRef step) {
  const Step &ruleStep = expander.step(step);
  assert(!ruleStep.isBase() && "only a rule step builds terms to tie");
  const DerivationRule &rule =
      getGrammarRegistry(expander.key(step.key).getKind().getContext())
          .getRule(*ruleStep.rule);
  if (!rule.ties)
    return {};
  // The rule's IR is built on an instance of the key, as the step's graph is.
  Instance instance = buildInstance(expander.key(step.key).getSpec());
  return rule.ties(instance.term, ruleStep.choice);
}

FailureOr<Derivation> buildDerivation(BottomUpExpander &expander, KeyId key,
                                      ArrayRef<StepChoice> choices,
                                      Location loc) {
  DerivationReader reader(expander, choices, loc);
  FailureOr<Derivation> derivation = reader.read(key);
  if (failed(derivation))
    return failure();
  if (!reader.readAll())
    return emitError(loc) << "the derivation has " << choices.size()
                          << " steps, more than the derivation it spells "
                             "takes";
  return derivation;
}

LogicalResult translateDerivation(BottomUpExpander &expander,
                                  const Derivation &derivation, KeyId key,
                                  SmallVector<StepChoice> &choices) {
  if (derivation.children.empty()) {
    choices.emplace_back();
    return success();
  }
  const Step &otherStep = expander.step(derivation.step);
  ArrayRef<Step> steps = expander.steps(key);
  const Step *found = llvm::find_if(steps, [&](const Step &step) {
    return step.rule == otherStep.rule && step.choice == otherStep.choice;
  });
  if (found == steps.end())
    return failure();
  const GrammarRegistry &registry =
      getGrammarRegistry(expander.key(key).getKind().getContext());
  choices.push_back(
      StepChoice{registry.getRule(*otherStep.rule).name, found->ordinal});
  unsigned foundIndex = found - steps.begin();
  SmallVector<KeyId> childKeys = llvm::map_to_vector(
      expander.graph(StepRef{key, foundIndex}).occurrences,
      [](const StepGraph::Occurrence &occurrence) { return occurrence.key; });
  if (childKeys.size() != derivation.children.size())
    return failure();
  for (auto [child, childKey] : llvm::zip_equal(derivation.children, childKeys))
    if (failed(translateDerivation(expander, child, childKey, choices)))
      return failure();
  return success();
}

FailureOr<GeneralPlan> materializeGeneralPlan(Operation *op,
                                              PhysicalMeshOp mesh,
                                              ArrayRef<StepChoice> choices) {
  FailureOr<TypedDescription> typed = describe(op);
  assert(succeeded(typed) && "the operator is described");
  auto elementTypes = [](ArrayRef<Type> types) {
    return llvm::map_to_vector(types, [](Type type) {
      return cast<ShapedType>(type).getElementType();
    });
  };
  const GrammarDescription &description = typed->description;
  Instance instance = buildInstance(getOperatorSpec(
      description.kind, description.axes, description.params,
      elementTypes(typed->operandTypes), elementTypes(typed->resultTypes)));
  SmallVector<Value> rootAxes;
  for (AxisFactor root : instance.roots)
    rootAxes.push_back(*axis::getFactorProvenanceAxis(root));

  GeneralPlan plan;
  {
    DerivationCache::Access access = getDerivationCache(op->getContext()).use();
    BottomUpExpander &expander = access.expander;
    FailureOr<KeyId> key = expander.intern(instance.term);
    assert(succeeded(key) && "a registered kind's term has a key");
    FailureOr<Derivation> derivation =
        buildDerivation(expander, *key, choices, op->getLoc());
    if (failed(derivation))
      return failure();
    llvm::raw_string_ostream os(plan.derivationText);
    printDerivation(os, expander, *derivation);
    collectLeaves(expander, *derivation, "operator", plan);
    materialize(expander, *derivation, instance.term);
  }

  OpBuilder builder(op->getContext());
  plan.module = ModuleOp::create(op->getLoc());
  builder.setInsertionPointToStart(plan.module->getBody());
  builder.clone(*mesh);
  plan.derivationIR = instance.func.release();
  plan.module->push_back(plan.derivationIR);

  // Nothing is peeled at the instance, so there is no unit batch to align.
  plan.digits = readPlanDigits(plan.derivationIR, rootAxes, description,
                               /*axisMap=*/{}, ContractAxes(1));
  for (PlanDigit atom = 0; atom < plan.digits.numAtoms; ++atom) {
    uint64_t extent = plan.digits.extents[atom];
    if (extent < 2)
      continue;
    uint64_t prime = getPrimeFactors(extent).front();
    if (prime != extent)
      plan.digits.splitAtom(atom, prime);
  }
  Block &body = plan.derivationIR.getBody().front();
  plan.terms = llvm::to_vector(body.getOps<GrammarTermOp>());
  plan.tensors = llvm::to_vector(body.getOps<DerivationTensorOp>());
  plan.operatorRoles = description.axes;
  for (DerivationTensorOp tensor : plan.tensors)
    if (!tensor.getDefinition())
      plan.inputs.push_back(tensor);
  for (Value output : body.getTerminator()->getOperands())
    plan.outputs.push_back(output.getDefiningOp<DerivationTensorOp>());
  assert(plan.terms.size() == plan.producers.size() &&
         "each base step of the derivation is one term");
  plan.mesh = primeMesh(mesh);
  for (auto [index, digit] : llvm::enumerate(plan.mesh.digits))
    if (digit.extent >= 2)
      plan.maskDigits.push_back(index);
  return plan;
}

SmallVector<PlanDigit> getInputBatchDigits(const GeneralPlan &plan,
                                           GrammarTermOp term,
                                           int64_t position) {
  const auto &roleDims = plan.digits.roleDims.find(term)->second;
  return withoutDigits(plan.digits.tensorAtoms.lookup(
                           term.getTensor(/*isOutput=*/false, position)),
                       roleDims[position]);
}

SmallVector<PlanView> getGeneralTermViews(const GeneralPlan &plan,
                                          GrammarTermOp term) {
  const PlanDigits &digits = plan.digits;
  const auto &roleDims = digits.roleDims.find(term)->second;
  int64_t numInputs = term.getInputs().size();
  SmallVector<PlanView> views;
  SmallVector<SmallVector<PlanDigit>> inputBatches;
  for (int64_t position = 0; position < numInputs; ++position) {
    SmallVector<PlanDigit> &batch =
        inputBatches.emplace_back(getInputBatchDigits(plan, term, position));
    views.push_back(termDimensions(digits, roleDims[position], batch));
  }
  for (int64_t position = 0, count = term.getOutputs().size(); position < count;
       ++position) {
    DerivationTensorOp tensor = term.getTensor(/*isOutput=*/true, position);
    ArrayRef<SmallVector<PlanDigit>> roles = roleDims[numInputs + position];
    SmallVector<PlanDigit> own =
        withoutDigits(digits.tensorAtoms.lookup(tensor), roles);
    SmallVector<PlanDigit> batch;
    for (ArrayRef<PlanDigit> inputBatch : inputBatches)
      for (PlanDigit digit : inputBatch)
        if (llvm::is_contained(own, digit) && !llvm::is_contained(batch, digit))
          batch.push_back(digit);
    for (PlanDigit digit : own)
      if (!llvm::is_contained(batch, digit))
        batch.push_back(digit);
    views.push_back(termDimensions(digits, roles, batch));
  }
  return views;
}

TermAssignment
assignGeneralTerm(const GeneralPlan &plan, GrammarTermOp term,
                  function_ref<const Holding &(DerivationTensorOp)> holdingOf) {
  int64_t numInputs = term.getInputs().size();
  TermAssignment assignment;
  assignment.mesh = plan.mesh;
  for (auto [position, view] :
       llvm::enumerate(getGeneralTermViews(plan, term))) {
    bool isOutput = static_cast<int64_t>(position) >= numInputs;
    DerivationTensorOp tensor =
        term.getTensor(isOutput, isOutput ? position - numInputs : position);
    (isOutput ? assignment.outputs : assignment.inputs)
        .push_back(
            layOutTensor(plan.digits, view, holdingOf(tensor), plan.mesh));
  }
  return assignment;
}

} // namespace mlir::enzyme::distributed
