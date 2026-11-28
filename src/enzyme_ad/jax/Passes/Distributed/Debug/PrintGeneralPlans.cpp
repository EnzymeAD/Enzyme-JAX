#include "src/enzyme_ad/jax/Dialect/Distributed/GeneralPlan.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/Support/FormatVariadic.h"

#include <cmath>

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_PRINTGENERALPLANSPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

std::string formatLatency(double latency) {
  if (std::isinf(latency))
    return "inf";
  return llvm::formatv("{0:f3}", latency).str();
}

// `text` with every line after the first indented by `indent`.
std::string indentLines(StringRef text, StringRef indent) {
  std::string result;
  SmallVector<StringRef> lines;
  text.rtrim('\n').split(lines, '\n');
  for (auto [index, line] : llvm::enumerate(lines)) {
    if (index)
      result += "\n" + indent.str();
    result += line.str();
  }
  return result;
}

// The tensor position a tensor node is read at in describe's listing: the
// output of the term that defines it, or for a boundary input the input of
// the first term that reads it.
struct TensorHome {
  GrammarTermOp term;
  bool isOutput;
  int64_t position;
};

TensorHome findHome(const GeneralPlan &plan, DerivationTensorOp tensor) {
  for (GrammarTermOp term : SmallVector<GrammarTermOp>(plan.terms)) {
    for (int64_t position = 0, count = term.getOutputs().size();
         position < count; ++position)
      if (term.getTensor(/*isOutput=*/true, position) == tensor)
        return {term, true, position};
    for (int64_t position = 0, count = term.getInputs().size();
         position < count; ++position)
      if (term.getTensor(/*isOutput=*/false, position) == tensor)
        return {term, false, position};
  }
  llvm_unreachable("every tensor node of a derivation is a term's tensor");
}

struct PrintGeneralPlansPass
    : public impl::PrintGeneralPlansPassBase<PrintGeneralPlansPass> {
  using PrintGeneralPlansPassBase::PrintGeneralPlansPassBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (mode != "describe" && mode != "price") {
      module.emitError() << "unknown `mode` '" << mode
                         << "': expected `describe` or `price`";
      return signalPassFailure();
    }
    SmallVector<Operation *> operators;
    module.walk([&](Operation *op) {
      if (recognizeRegistered(op))
        operators.push_back(op);
    });
    if (operators.size() != 1) {
      module.emitError() << "expected exactly one operator of a registered "
                            "grammar kind, found "
                         << operators.size();
      return signalPassFailure();
    }
    Operation *op = operators.front();
    FailureOr<PhysicalMeshOp> mesh = findUniquePhysicalMesh(module);
    if (failed(mesh))
      return signalPassFailure();
    FailureOr<SmallVector<StepChoice>> choices =
        parseStepChoices(derivation, [&] { return op->emitError(); });
    if (failed(choices))
      return signalPassFailure();
    FailureOr<GeneralPlan> plan = materializeGeneralPlan(op, *mesh, *choices);
    if (failed(plan))
      return signalPassFailure();

    if (mode == "describe") {
      describePlan(op, *plan);
      return;
    }
    if (holdings.empty()) {
      op->emitError() << "`mode=price` needs `holdings`: one holding per "
                         "tensor node";
      return signalPassFailure();
    }
    // Several plans, separated by `|`, share one materialization and one
    // pricing setup.
    SmallVector<StringRef> planTexts;
    StringRef(holdings).split(planTexts, '|');
    SmallVector<DenseMap<Operation *, Holding>> plans;
    for (StringRef text : planTexts) {
      FailureOr<DenseMap<Operation *, Holding>> held =
          parseHoldings(op, *plan, text);
      if (failed(held)) {
        if (planTexts.size() > 1)
          op->emitError() << "in plan " << plans.size() << " of `holdings`";
        return signalPassFailure();
      }
      plans.push_back(std::move(*held));
    }
    FailureOr<CostSetup> setup = resolveCostSetup(module);
    if (failed(setup) || failed(pricePlans(op, *plan, plans, *setup)))
      return signalPassFailure();
  }

  void describePlan(Operation *op, const GeneralPlan &plan) {
    InFlightDiagnostic remark = op->emitRemark();
    remark << "general plan: derivation " << plan.derivationText;
    remark << "\n  mesh digits:";
    for (auto [index, digit] : llvm::enumerate(plan.mesh.digits))
      remark << " " << index << " = axis " << digit.axis << " stride "
             << digit.stride << " extent " << digit.extent << ";";
    remark << " held: ["
           << llvm::join(llvm::map_range(plan.maskDigits,
                                         [](size_t digit) {
                                           return std::to_string(digit);
                                         }),
                         " ")
           << "]";
    auto tensorIndex = [&](DerivationTensorOp tensor) {
      return llvm::find(plan.tensors, tensor) - plan.tensors.begin();
    };
    for (size_t index = 0; index < plan.terms.size(); ++index) {
      GrammarTermOp term = plan.terms[index];
      remark << "\n  term " << index << " " << term.getKind() << " from "
             << plan.producers[index] << ": inputs [";
      llvm::interleaveComma(
          llvm::seq<int64_t>(0, term.getInputs().size()), remark,
          [&](int64_t position) {
            remark << "tensor " << tensorIndex(term.getTensor(false, position));
          });
      remark << "] outputs [";
      llvm::interleaveComma(
          llvm::seq<int64_t>(0, term.getOutputs().size()), remark,
          [&](int64_t position) {
            remark << "tensor " << tensorIndex(term.getTensor(true, position));
          });
      remark << "] key " << plan.keys[index];
    }
    for (auto [index, tensor] : llvm::enumerate(plan.tensors))
      remark << "\n  " << describeTensor(plan, index, tensor);
    describeBoundary(remark, plan, tensorIndex);
    describeRelayouts(remark, plan);
  }

  // `boundary input <p> = tensor <n>: dim 0 [d0 d6 ...] ...`, per input and
  // output of the operator: each of its logical dimensions, in the operator's
  // own order, as the plan digits of its axes, major-first. A digit's
  // significance within its dimension is then read off its place.
  void describeBoundary(InFlightDiagnostic &remark, const GeneralPlan &plan,
                        function_ref<int64_t(DerivationTensorOp)> tensorIndex) {
    for (bool isOutput : {false, true}) {
      ArrayRef<DerivationTensorOp> tensors =
          isOutput ? plan.outputs : plan.inputs;
      for (auto [position, mapping] :
           llvm::enumerate(plan.operatorRoles.getMappings(isOutput))) {
        remark << "\n  boundary " << (isOutput ? "output " : "input ")
               << position << " = tensor " << tensorIndex(tensors[position])
               << ":";
        for (auto [dimension, dim] :
             llvm::enumerate(mapping.getDimMappings())) {
          remark << " dim " << dimension << " [";
          SmallVector<PlanDigit> digits;
          for (int64_t axis : dim.getFactorIndices())
            llvm::append_range(digits, plan.digits.rootAtoms[axis]);
          llvm::interleave(
              digits, remark, [&](PlanDigit digit) { remark << "d" << digit; },
              " ");
          remark << "]";
        }
      }
    }
  }

  // `relayout term <t>: d4->d3 d10->d9 ...`: which output plan digit each
  // input plan digit of a relayout becomes. A relayout pairs its input and
  // output dimensions in order; a dimension whose two sides cut into the same
  // extents pairs digit by digit, and any other is printed whole as
  // `[<input digits>]->[<output digits>]`.
  void describeRelayouts(InFlightDiagnostic &remark, const GeneralPlan &plan) {
    for (size_t index = 0; index < plan.terms.size(); ++index) {
      GrammarTermOp term = plan.terms[index];
      if (!isRelayout(term))
        continue;
      const auto &roleDims = plan.digits.roleDims.find(term)->second;
      remark << "\n  relayout term " << index << ":";
      for (auto [input, output] : llvm::zip_equal(roleDims[0], roleDims[1])) {
        auto extents = [&](ArrayRef<PlanDigit> digits) {
          return llvm::map_to_vector(digits, [&](PlanDigit digit) {
            return plan.digits.extents[digit];
          });
        };
        if (extents(input) == extents(output)) {
          for (auto [from, to] : llvm::zip_equal(input, output))
            remark << " d" << from << "->d" << to;
          continue;
        }
        auto list = [&](ArrayRef<PlanDigit> digits) {
          remark << "[";
          llvm::interleave(
              digits, remark, [&](PlanDigit digit) { remark << "d" << digit; },
              " ");
          remark << "]";
        };
        remark << " ";
        list(input);
        remark << "->";
        list(output);
      }
    }
  }

  // `tensor <i> = term <t> output <p>: dim 0 [d0(2, axis 0) ...] ...
  // batch [d5(2)]`: the node's plan digits as the term position it is read
  // at lays them out, each role digit with the term's operator axis it is a
  // digit of.
  std::string describeTensor(const GeneralPlan &plan, size_t index,
                             DerivationTensorOp tensor) {
    TensorHome home = findHome(plan, tensor);
    GrammarTermOp homeTerm = home.term;
    const PlanDigits &digits = plan.digits;
    std::string text;
    llvm::raw_string_ostream os(text);
    os << "tensor " << index << " = term "
       << (llvm::find(plan.terms, homeTerm) - plan.terms.begin())
       << (home.isOutput ? " output " : " input ") << home.position << ":";
    OperatorAxesAttr roles = homeTerm.getRoles();
    int64_t position = home.isOutput
                           ? homeTerm.getInputs().size() + home.position
                           : home.position;
    const auto &roleDims = digits.roleDims.find(homeTerm)->second[position];
    ArrayRef<sdy::DimMappingAttr> dimMappings =
        roles.getMappings(home.isOutput)[home.position].getDimMappings();
    SmallVector<PlanDigit> roleAtoms;
    for (auto [dimension, dimensionDigits] : llvm::enumerate(roleDims)) {
      os << " dim " << dimension << " [";
      // The dimension's digits are its axes' atoms, axis by axis major-first,
      // so each axis takes the digits that multiply to its extent.
      ArrayRef<int64_t> axes = dimMappings[dimension].getFactorIndices();
      size_t axisIndex = 0;
      int64_t consumed = 1;
      llvm::interleave(
          dimensionDigits, os,
          [&](PlanDigit digit) {
            while (consumed == roles.getAxisExtent(axes[axisIndex])) {
              ++axisIndex;
              consumed = 1;
            }
            consumed *= digits.extents[digit];
            os << "d" << digit << "(" << digits.extents[digit] << ", axis "
               << axes[axisIndex] << ")";
          },
          " ");
      os << "]";
      llvm::append_range(roleAtoms, dimensionDigits);
    }
    os << " batch [";
    SmallVector<PlanDigit> tensorDigits = digits.tensorAtoms.lookup(tensor);
    llvm::interleave(
        llvm::make_filter_range(tensorDigits,
                                [&](PlanDigit digit) {
                                  return !llvm::is_contained(roleAtoms, digit);
                                }),
        os,
        [&](PlanDigit digit) {
          os << "d" << digit << "(" << digits.extents[digit] << ")";
        },
        " ");
    os << "]";
    return text;
  }

  // The `holdings` option: one holding per tensor node, in IR order,
  // separated by `;`; each lists, per held mesh digit (a mask digit), the
  // plan digit it holds or `-` for none, separated by `,`.
  FailureOr<DenseMap<Operation *, Holding>>
  parseHoldings(Operation *op, const GeneralPlan &plan, StringRef text) {
    SmallVector<StringRef> nodes;
    text.split(nodes, ';');
    if (nodes.size() != plan.tensors.size())
      return op->emitError()
             << "`holdings` has " << nodes.size()
             << " tensor nodes, but the derivation has " << plan.tensors.size();
    DenseMap<Operation *, Holding> held;
    for (auto [index, node, tensor] : llvm::enumerate(nodes, plan.tensors)) {
      SmallVector<StringRef> entries;
      node.split(entries, ',');
      if (entries.size() != plan.maskDigits.size())
        return op->emitError()
               << "the holding of tensor " << index << " has " << entries.size()
               << " entries, but the mesh has " << plan.maskDigits.size()
               << " digits of extent at least 2";
      Holding holding(plan.digits.extents.size(), std::nullopt);
      SmallVector<PlanDigit> onTensor = plan.digits.tensorAtoms.lookup(tensor);
      for (auto [entry, meshDigit] :
           llvm::zip_equal(entries, plan.maskDigits)) {
        entry = entry.trim();
        if (entry == "-")
          continue;
        PlanDigit digit;
        if (entry.getAsInteger(10, digit))
          return op->emitError()
                 << "the holding of tensor " << index << " has entry '" << entry
                 << "': expected a plan digit or `-`";
        if (!llvm::is_contained(onTensor, digit))
          return op->emitError()
                 << "the holding of tensor " << index << " holds plan digit "
                 << digit << ", which the tensor doesn't carry";
        if (plan.digits.extents[digit] !=
            static_cast<uint64_t>(plan.mesh.digits[meshDigit].extent))
          return op->emitError()
                 << "the holding of tensor " << index << " holds plan digit "
                 << digit << " of extent " << plan.digits.extents[digit]
                 << " on mesh digit " << meshDigit << " of extent "
                 << plan.mesh.digits[meshDigit].extent;
        if (holding[digit])
          return op->emitError() << "the holding of tensor " << index
                                 << " holds plan digit " << digit << " twice";
        holding[digit] = meshDigit;
      }
      held[tensor] = std::move(holding);
    }
    return held;
  }

  // One remark for all of `plans`: the derivation, then each plan's terms
  // and total, under a `plan <i>` line when there are several. It is emitted
  // only once every plan is priced, so a failure leaves just its error.
  LogicalResult pricePlans(Operation *op, const GeneralPlan &plan,
                           ArrayRef<DenseMap<Operation *, Holding>> plans,
                           const CostSetup &setup) {
    KernelCostQuery query(setup, dumpKernelModulesTo);
    // A dft term's batched copy depends only on the plan digits, which every
    // plan shares, so one copy per term serves them all.
    BatchedDftMemo batchedDfts;
    std::string text;
    llvm::raw_string_ostream remark(text);
    remark << "general plan: derivation " << plan.derivationText;
    for (auto [index, held] : llvm::enumerate(plans)) {
      if (plans.size() > 1)
        remark << "\n  plan " << index;
      if (failed(pricePlan(remark, plan, held, setup, query, batchedDfts)))
        return failure();
    }
    op->emitRemark() << text;
    return success();
  }

  LogicalResult pricePlan(llvm::raw_ostream &remark, const GeneralPlan &plan,
                          const DenseMap<Operation *, Holding> &held,
                          const CostSetup &setup, KernelCostQuery &query,
                          BatchedDftMemo &batchedDfts) {
    PhysicalMeshOp mesh = setup.mesh;
    const GrammarRegistry &registry = getGrammarRegistry(mesh->getContext());
    double total = 0;
    size_t refused = 0;
    for (size_t index = 0; index < plan.terms.size(); ++index) {
      GrammarTermOp term = plan.terms[index];
      TermAssignment assignment = assignGeneralTerm(
          plan, term, [&](DerivationTensorOp tensor) -> const Holding & {
            return held.find(tensor)->second;
          });
      remark << "\n  term " << index << " " << term.getKind();
      const GrammarKindEntry *entry = registry.lookup(term.getKind());
      assert(entry && "a derivation's terms are of registered kinds");
      // A dft's base case reads its batch from its roles (buildBatchedDft).
      Operation *loweringOp = term;
      if (term.getKind() == "dft") {
        SmallVector<int64_t> batchExtents;
        for (PlanDigit digit : getInputBatchDigits(plan, term, 0))
          batchExtents.push_back(plan.digits.extents[digit]);
        loweringOp = batchedDfts.get(term, batchExtents);
      }
      if (entry->admits && !entry->admits(loweringOp, assignment)) {
        ++refused;
        remark << " refused: its base case does not admit ";
        llvm::interleaveComma(assignment.inputs, remark,
                              [&](const TensorAssignment &tensor) {
                                remark << describeTensorPlacement(tensor);
                              });
        remark << " -> ";
        llvm::interleaveComma(assignment.outputs, remark,
                              [&](const TensorAssignment &tensor) {
                                remark << describeTensorPlacement(tensor);
                              });
        continue;
      }
      size_t fusedBefore = query.getFusedTransposeCount();
      FailureOr<std::pair<double, SmallVector<Part, 4>>> priced =
          priceTerm(query, *entry, term, loweringOp, assignment, index);
      if (failed(priced))
        return failure();
      total += priced->first;
      remark << " cost " << formatLatency(priced->first);
      if (size_t fused = query.getFusedTransposeCount() - fusedBefore)
        remark << " fused transposes " << fused;
      for (const Part &part : priced->second)
        remark << "\n    " << indentLines(printPart(part), "      ");
    }
    if (refused)
      remark << "\n  total inf: " << refused << " terms refused";
    else
      remark << "\n  total " << formatLatency(total);
    return success();
  }

  // The price of one term and the parts it is priced from, as
  // KernelCostQuery::priceTerms prices it: a relayout by its collective
  // (relayoutForm, priceForm), its one part; any other term by priceKindTerm,
  // the parts listed being the kind's own when it has them.
  FailureOr<std::pair<double, SmallVector<Part, 4>>>
  priceTerm(KernelCostQuery &query, const GrammarKindEntry &entry,
            GrammarTermOp term, Operation *loweringOp,
            const TermAssignment &assignment, size_t index) {
    std::pair<double, SmallVector<Part, 4>> priced{0.0, {}};
    if (isRelayout(term)) {
      Type elementType = getElementTypes(term).first.front();
      FailureOr<std::optional<NormalizedCollective>> form = query.relayoutForm(
          assignment.inputs.front(), assignment.outputs.front(),
          assignment.mesh, elementType, term);
      if (failed(form))
        return failure();
      if (*form) {
        FailureOr<double> latency =
            priceForm(**form, query.getMeshParams(), term);
        if (failed(latency))
          return failure();
        priced.first = *latency;
        priced.second.push_back(Part{**form});
      }
      return priced;
    }
    FailureOr<double> latency = query.priceKindTerm(
        entry, loweringOp, assignment,
        "general-plan-term" + std::to_string(index), &priced.second);
    if (failed(latency))
      return failure();
    priced.first = *latency;
    return priced;
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
