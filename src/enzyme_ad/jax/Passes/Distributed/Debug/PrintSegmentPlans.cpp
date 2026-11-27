#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/SegmentPlan.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"
#include "src/enzyme_ad/jax/Passes/Distributed/PathSolver.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_PRINTSEGMENTPLANSPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

// The operator a print is about, and its contract.
struct PrintedOperator {
  Operation *op;
  TermAssignment contract;
};

// A contract that holds nothing, on `mesh`'s axes: each tensor of `op` with
// one digit per dimension.
TermAssignment replicatedContract(Operation *op, PhysicalMeshOp mesh) {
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

std::string formatDigits(ArrayRef<std::optional<PlanDigit>> digits) {
  return "[" +
         llvm::join(llvm::map_range(digits,
                                    [](std::optional<PlanDigit> digit) {
                                      return digit
                                                 ? "d" + std::to_string(*digit)
                                                 : std::string("-");
                                    }),
                    " ") +
         "]";
}

// Whether a star has two different plan digits on its tensors.
bool joinsDigits(ArrayRef<std::optional<PlanDigit>> star) {
  std::optional<PlanDigit> first;
  for (std::optional<PlanDigit> digit : star) {
    if (!digit)
      continue;
    if (first && *first != *digit)
      return true;
    first = digit;
  }
  return false;
}

template <typename Range> std::string formatIndices(const Range &indices) {
  return "[" +
         llvm::join(
             llvm::map_range(indices,
                             [](auto index) { return std::to_string(index); }),
             " ") +
         "]";
}

struct PrintSegmentPlansPass
    : public impl::PrintSegmentPlansPassBase<PrintSegmentPlansPass> {
  using PrintSegmentPlansPassBase::PrintSegmentPlansPassBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (!plan.empty() + !flatPlan.empty() + derivation.hasValue() > 1) {
      module.emitError() << "`derivation`, `plan` and `flat-plan` each give "
                            "the derivation: give at most one";
      return signalPassFailure();
    }
    FailureOr<PhysicalMeshOp> mesh = findUniquePhysicalMesh(module);
    if (failed(mesh))
      return signalPassFailure();
    FailureOr<PrintedOperator> printed = findOperator(module, *mesh);
    if (failed(printed))
      return signalPassFailure();
    Operation *op = printed->op;
    FailureOr<SmallVector<SmallVector<unsigned>>> ties = parseTies(op);
    if (failed(ties))
      return signalPassFailure();
    if (!flatPlan.empty()) {
      if (!ties->empty()) {
        op->emitError() << "`impose-ties` doesn't go with `flat-plan`, whose "
                           "conversion has no ties";
        return signalPassFailure();
      }
      if (failed(printFlatPlan(*printed)))
        return signalPassFailure();
      return;
    }

    FailureOr<DerivationUnit> unit = getDerivationUnit(op, printed->contract);
    if (failed(unit))
      return signalPassFailure();
    auto emitError = [&] { return op->emitError(); };
    FailureOr<SegmentPlan> derivationOnly =
        parseSegmentPlan(plan.empty() ? StringRef(derivation) : StringRef(plan),
                         nullptr, emitError);
    if (failed(derivationOnly))
      return signalPassFailure();
    FailureOr<Skeleton> skeleton =
        buildSkeleton(*unit, *mesh, derivationOnly->choices, *ties);
    if (failed(skeleton))
      return signalPassFailure();
    std::string text;
    llvm::raw_string_ostream remark(text);
    describeGraph(remark, *unit, *skeleton);
    if (!plan.empty()) {
      FailureOr<SegmentPlan> parsed =
          parseSegmentPlan(plan, &*skeleton, emitError);
      if (failed(parsed))
        return signalPassFailure();
      describePlan(remark, *unit, *skeleton, *parsed);
    }
    op->emitRemark() << text;
  }

  // The body op of the module's one derivation unit at its contract, or
  // without units the module's one operator of a registered kind at a
  // contract that holds nothing.
  FailureOr<PrintedOperator> findOperator(ModuleOp module,
                                          PhysicalMeshOp mesh) {
    SmallVector<DistributedKernelOp> units;
    module.walk([&](DistributedKernelOp kernel) {
      if (kernel->hasAttr(kDerivationUnitAttrName))
        units.push_back(kernel);
    });
    if (units.size() > 1)
      return module.emitError()
             << "expected at most one derivation unit, found " << units.size();
    if (units.size() == 1) {
      FailureOr<KernelReading> reading = meshFromKernel(units.front());
      if (failed(reading))
        return failure();
      Operation *op = &units.front().getBody().front().front();
      FailureOr<TermAssignment> contract = assignmentFromIR(op, *reading);
      if (failed(contract))
        return failure();
      return PrintedOperator{op, std::move(*contract)};
    }
    SmallVector<Operation *> operators;
    module.walk([&](Operation *op) {
      if (recognizeRegistered(op))
        operators.push_back(op);
    });
    if (operators.size() != 1)
      return module.emitError()
             << "expected a derivation unit or exactly one operator of a "
                "registered grammar kind, found "
             << operators.size() << " operators";
    return PrintedOperator{operators.front(),
                           replicatedContract(operators.front(), mesh)};
  }

  // The `impose-ties` option: classes separated by `;`, each its term indices
  // separated by `,`.
  FailureOr<SmallVector<SmallVector<unsigned>>> parseTies(Operation *op) {
    SmallVector<SmallVector<unsigned>> classes;
    if (imposeTies.empty())
      return classes;
    SmallVector<StringRef> pieces;
    StringRef(imposeTies).split(pieces, ';');
    for (StringRef piece : pieces) {
      SmallVector<StringRef> terms;
      piece.split(terms, ',');
      SmallVector<unsigned> &tied = classes.emplace_back();
      for (StringRef term : terms)
        if (term.trim().getAsInteger(10, tied.emplace_back()))
          return op->emitError()
                 << "malformed `impose-ties` '" << imposeTies
                 << "': expected classes separated by `;`, each term indices "
                    "separated by `,`";
    }
    return classes;
  }

  // `segment graph: ...`: the mask and frozen digits, each segment with its
  // terms, tensors and the stars that join several digits, the handoffs, the
  // ends, the tie classes, and the lineage classes of several digits.
  void describeGraph(raw_ostream &remark, const DerivationUnit &unit,
                     const Skeleton &skeleton) {
    const SegmentGraph &graph = skeleton.graph;
    remark << "segment graph: derivation " << skeleton.plan.derivationText;
    remark << "\n  mask digits " << formatIndices(unit.maskDigits) << " frozen "
           << formatIndices(llvm::make_filter_range(
                  llvm::seq<size_t>(0, unit.frozen.size()), [&](size_t digit) {
                    return unit.frozen[digit].has_value();
                  }));
    for (auto [index, segment] : llvm::enumerate(graph.segments)) {
      remark << "\n  segment " << index << ": terms "
             << formatIndices(segment.terms) << " tensors "
             << formatIndices(segment.tensors) << " stars "
             << segment.stars.size();
      for (ArrayRef<std::optional<PlanDigit>> star : segment.stars)
        if (joinsDigits(star))
          remark << "\n    star " << formatDigits(star);
    }
    for (const SegmentGraph::Handoff &handoff : graph.handoffs)
      remark << "\n  handoff term " << handoff.term << ": segment "
             << handoff.from << " -> segment " << handoff.to;
    for (const SegmentGraph::End &end : graph.ends) {
      remark << "\n  end " << (end.isOutput ? "output " : "input ")
             << end.position << " = tensor " << end.tensor << ": segment "
             << end.segment << " contract [";
      size_t position = end.isOutput
                            ? unit.contract.inputs.size() + end.position
                            : end.position;
      llvm::interleave(
          unit.cells[position], remark,
          [&](std::optional<DigitPlace> place) {
            if (place)
              remark << place->dimension << "." << place->digit;
            else
              remark << "-";
          },
          " ");
      remark << "]";
    }
    for (ArrayRef<unsigned> tied : graph.tieClasses)
      remark << "\n  tie " << formatIndices(tied);
    DenseMap<PlanDigit, SmallVector<PlanDigit>> lineage;
    for (auto [digit, root] : llvm::enumerate(graph.lineage))
      lineage[root].push_back(digit);
    for (PlanDigit root = 0; root < graph.lineage.size(); ++root) {
      auto found = lineage.find(root);
      if (found == lineage.end() || found->second.size() < 2)
        continue;
      remark << "\n  lineage [";
      llvm::interleave(
          found->second, remark,
          [&](PlanDigit digit) { remark << "d" << digit; }, " ");
      remark << "]";
    }
  }

  // `segment plan: <text>`, then per segment its layout, per tensor node the
  // plan digit each mask digit holds, and per end its relayout.
  void describePlan(raw_ostream &remark, const DerivationUnit &unit,
                    const Skeleton &skeleton, const SegmentPlan &segmentPlan) {
    const SegmentGraph &graph = skeleton.graph;
    remark << "\nsegment plan: " << formatSegmentPlan(skeleton, segmentPlan);
    for (auto [index, layout] : llvm::enumerate(segmentPlan.layouts)) {
      remark << "\n  layout " << index << ": [";
      llvm::interleave(
          layout, remark,
          [&](std::optional<Star> star) {
            if (star)
              remark << "star " << *star;
            else
              remark << "-";
          },
          ", ");
      remark << "]";
    }
    for (unsigned tensor = 0; tensor < skeleton.plan.tensors.size(); ++tensor) {
      Holding holding = holdingOf(unit, skeleton, tensor, segmentPlan.layouts);
      SmallVector<std::optional<PlanDigit>> held;
      for (size_t meshDigit : unit.maskDigits) {
        const auto *found = llvm::find(holding, meshDigit);
        held.push_back(found == holding.end()
                           ? std::nullopt
                           : std::optional<PlanDigit>(found - holding.begin()));
      }
      remark << "\n  tensor " << tensor << " holds " << formatDigits(held);
    }
    for (const SegmentGraph::End &end : graph.ends) {
      auto [contract, held] =
          endAssignments(unit, skeleton, end, segmentPlan.layouts);
      remark << "\n  end " << (end.isOutput ? "output " : "input ")
             << end.position << ": contract "
             << describeTensorPlacement(contract) << " tensor "
             << describeTensorPlacement(held);
    }
  }

  // Converts `flat-plan` on the unit's flat-plan view, describes the result
  // as a segment plan with each digit's position, and checks it against the
  // flat plan as materializeFlatPlan places it.
  LogicalResult printFlatPlan(const PrintedOperator &printed) {
    Operation *op = printed.op;
    FailureOr<FlatPlan> parsed = lns::parsePlan(StringRef(flatPlan));
    if (failed(parsed))
      return op->emitError() << "malformed `flat-plan` '" << flatPlan
                             << "': expected " << lns::kPlanFormHint;
    FailureOr<FlatPlanUnit> flatUnit = getFlatPlanUnit(op, printed.contract);
    if (failed(flatUnit))
      return failure();
    FailureOr<PlacedFlatPlan> placed = materializeFlatPlan(*flatUnit, *parsed);
    if (failed(placed))
      return failure();
    FailureOr<FlatPlanConversion> converted = fromFlatPlan(*flatUnit, *parsed);
    if (failed(converted))
      return failure();
    std::string text;
    llvm::raw_string_ostream remark(text);
    describeGraph(remark, converted->unit, converted->skeleton);
    describePlan(remark, converted->unit, converted->skeleton, converted->plan);
    remark << "\n  positions:";
    for (PlanDigit digit = 0;
         digit < converted->skeleton.plan.digits.extents.size(); ++digit) {
      auto found = converted->positionOf.find(digit);
      if (found != converted->positionOf.end())
        remark << " d" << digit << "=" << found->second;
    }
    if (failed(checkFlatPlanAgreement(*converted, *placed)))
      return failure();
    remark << "\nsegment plan agrees with flat plan";
    op->emitRemark() << text;
    return success();
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
