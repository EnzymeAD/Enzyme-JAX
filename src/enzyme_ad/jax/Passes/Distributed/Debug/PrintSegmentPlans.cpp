#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/SegmentPlan.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/MinSum.h"
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"
#include "src/enzyme_ad/jax/Passes/Distributed/SegmentPricer.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/Support/FormatVariadic.h"

#include <cmath>
#include <limits>

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_PRINTSEGMENTPLANSPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

// The operator a print is about, and its contract.
struct PrintedOperator {
  Operation *op;
  TermAssignment contract;
};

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

std::string formatLatency(double latency) {
  if (std::isinf(latency))
    return "inf";
  return llvm::formatv("{0:f3}", latency).str();
}

size_t firstTimeAtoms(const lns::AtomLedger::Stats &stats) {
  return stats.termMisses + stats.relayoutFormMisses + stats.relayoutSizeMisses;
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
    if (!plan.empty() && derivation.hasValue()) {
      module.emitError() << "`derivation` and `plan` each give the "
                            "derivation: give at most one";
      return signalPassFailure();
    }
    if (mode != "describe" && mode != "price") {
      module.emitError() << "unknown `mode` '" << mode
                         << "': expected `describe` or `price`";
      return signalPassFailure();
    }
    if (atomKey != "on" && atomKey != "off" && atomKey != "check") {
      module.emitError() << "unknown `atom-key` '" << atomKey
                         << "': expected `on`, `off` or `check`";
      return signalPassFailure();
    }
    if (mode != "price" && (maxBytes.hasValue() || maxReplicated.hasValue() ||
                            tileDoublings.hasValue() || atomKey.hasValue())) {
      module.emitError() << "`max-bytes`, `max-replicated`, `tile-doublings` "
                            "and `atom-key` go only with `mode=price`";
      return signalPassFailure();
    }
    if (maxBytes.hasValue() && maxBytes.getValue() <= 0) {
      module.emitError() << "`max-bytes` is " << maxBytes.getValue()
                         << ": give a byte count of at least 1";
      return signalPassFailure();
    }
    if (maxBytes.hasValue() && tileDoublings.hasValue()) {
      module.emitError() << "`max-bytes` and `tile-doublings` each set the "
                            "byte budget: give at most one";
      return signalPassFailure();
    }
    if (tileDoublings.hasValue() &&
        (tileDoublings.getValue() < -62 || tileDoublings.getValue() > 62)) {
      module.emitError() << "`tile-doublings` is " << tileDoublings.getValue()
                         << ": give at most 62 doublings either way";
      return signalPassFailure();
    }
    if (mode == "price" && plan.empty()) {
      module.emitError() << "`mode=price` prices a plan: give `plan`";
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
    describeFanOut(remark, *skeleton);
    if (!plan.empty()) {
      FailureOr<SegmentPlan> parsed =
          parseSegmentPlan(plan, &*skeleton, emitError);
      if (failed(parsed))
        return signalPassFailure();
      describePlan(remark, *unit, *skeleton, *parsed);
      if (mode == "price" &&
          failed(pricePlan(remark, *unit, *skeleton, parsed->layouts)))
        return signalPassFailure();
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
                           getReplicatedContract(operators.front(), mesh)};
  }

  // The `impose-ties` option: classes separated by `;`, each its term indices
  // separated by `,`.
  FailureOr<SmallVector<SmallVector<unsigned>>> parseTies(Operation *op) {
    return parseImposedTies(imposeTies, [&] {
      return op->emitError()
             << "malformed `impose-ties` '" << imposeTies << "': ";
    });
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

  // `fan-out tensor ...`: per tensor node that two terms other than relayouts
  // read, the plan digits their base cases disagree on, one reader able to
  // hold the digit's dimension and another reading it whole. The node has one
  // holding, so both readers take the stricter: a rule that wants them to
  // differ puts a relayout on the stricter read, and a line here shows a
  // fan-out with no such break. A role dimension can be held when every
  // operator axis it maps to is base-shardable; a batch digit can be held by
  // every reader.
  void describeFanOut(raw_ostream &remark, const Skeleton &skeleton) {
    const GeneralPlan &plan = skeleton.plan;
    const GrammarRegistry &registry = getGrammarRegistry(&getContext());
    DenseMap<Operation *, unsigned> tensorIndex;
    for (auto [index, tensor] : llvm::enumerate(plan.tensors))
      tensorIndex[tensor] = index;
    // Per tensor node, its readers other than relayouts, and per plan digit
    // of a reader's role dimensions whether it can hold it; a reader can hold
    // any other digit, a batch digit.
    struct Reader {
      unsigned term;
      DenseMap<PlanDigit, bool> canHold;
    };
    SmallVector<SmallVector<Reader>> readers(plan.tensors.size());
    for (auto [index, planTerm] : llvm::enumerate(plan.terms)) {
      GrammarTermOp term = planTerm;
      if (isRelayout(term.getKind()))
        continue;
      OperatorAxesAttr roles = term.getRoles();
      BaseSignature signature =
          registry.lookup(term.getKind())
              ->getBaseSignature(roles, term.getParamsAttr());
      const auto &roleDims = plan.digits.roleDims.find(term)->second;
      for (auto [position, input] : llvm::enumerate(term.getInputs())) {
        // A term reading the tensor at several inputs is one reader, which
        // can hold a digit only where every one of those reads can.
        SmallVector<Reader> &tensorReaders =
            readers[tensorIndex.lookup(input.getDefiningOp())];
        if (tensorReaders.empty() || tensorReaders.back().term != index)
          tensorReaders.push_back(Reader{static_cast<unsigned>(index), {}});
        Reader &reader = tensorReaders.back();
        for (auto [dimension, mapping] :
             llvm::enumerate(roles.getMappings(/*isResult=*/false)[position]
                                 .getDimMappings())) {
          bool canHold =
              llvm::all_of(mapping.getFactorIndices(), [&](int64_t axis) {
                return signature.axes[axis].isBaseShardable();
              });
          for (PlanDigit digit : roleDims[position][dimension]) {
            auto [found, inserted] = reader.canHold.try_emplace(digit, canHold);
            if (!inserted)
              found->second &= canHold;
          }
        }
      }
    }
    for (auto [tensor, tensorReaders] : llvm::enumerate(readers)) {
      if (tensorReaders.size() < 2)
        continue;
      SmallVector<PlanDigit> disagreed;
      for (PlanDigit digit :
           plan.digits.tensorAtoms.lookup(plan.tensors[tensor]))
        if (llvm::any_of(tensorReaders,
                         [&](const Reader &reader) {
                           auto found = reader.canHold.find(digit);
                           return found == reader.canHold.end() ||
                                  found->second;
                         }) &&
            llvm::any_of(tensorReaders, [&](const Reader &reader) {
              auto found = reader.canHold.find(digit);
              return found != reader.canHold.end() && !found->second;
            }))
          disagreed.push_back(digit);
      if (disagreed.empty())
        continue;
      remark << "\n  fan-out tensor " << tensor << ": terms "
             << formatIndices(llvm::map_range(
                    tensorReaders,
                    [](const Reader &reader) { return reader.term; }))
             << " disagree on [";
      llvm::interleave(
          disagreed, remark, [&](PlanDigit digit) { remark << "d" << digit; },
          " ");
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

  // Appends `segment price: ...` for `layouts`, using a fresh ledger on the
  // module's cost setup: estimate, price, estimate again (which must now be
  // the price), check the min-sum tables and their minimization, then price
  // again to show that no atom is new.
  LogicalResult pricePlan(raw_ostream &remark, const DerivationUnit &unit,
                          const Skeleton &skeleton,
                          ArrayRef<JointLayout> layouts) {
    FailureOr<CostSetup> setup = resolveCostSetup(getOperation());
    if (failed(setup))
      return failure();
    lns::KeyReduction reduction = atomKey == "off" ? lns::KeyReduction::Off
                                  : atomKey == "check"
                                      ? lns::KeyReduction::Check
                                      : lns::KeyReduction::On;
    lns::AtomKeyOptions options{reduction, reduction, reduction, reduction};
    KernelCostQuery query(*setup);
    lns::AtomLedger ledger(query, options);
    lns::SegmentPricer pricer(query, ledger);
    lns::PathBudget budget;
    if (maxBytes.hasValue())
      budget.maxBytes = maxBytes.getValue();
    if (tileDoublings.hasValue()) {
      budget = lns::tileBudget(unit, tileDoublings.getValue());
      remark << "\nbudget: max bytes " << *budget.maxBytes;
    }
    if (maxReplicated.hasValue())
      budget.maxReplicated = maxReplicated.getValue();

    FailureOr<double> before = pricer.estimate(unit, skeleton, layouts);
    if (failed(before))
      return failure();
    FailureOr<lns::PricedPlan> priced =
        pricer.price(unit, skeleton, layouts, budget);
    if (failed(priced))
      return failure();
    if (priced->refused) {
      remark << "\nsegment price: refused: " << priced->rejection;
      return success();
    }
    remark << "\nsegment price: total " << formatLatency(priced->cost)
           << " terms " << formatLatency(priced->termsCost) << " ends "
           << formatLatency(priced->endsCost);
    // The ends are listed first and last, around the terms in IR order.
    const SegmentGraph &graph = skeleton.graph;
    size_t numInputEnds = llvm::count_if(
        graph.ends, [](const SegmentGraph::End &end) { return !end.isOutput; });
    for (auto [index, term] : llvm::enumerate(priced->terms)) {
      size_t termIndex = index - numInputEnds;
      if (index < numInputEnds)
        remark << "\n  end input " << graph.ends[index].position;
      else if (termIndex < skeleton.plan.terms.size())
        remark << "\n  term " << termIndex << " " << term.kind;
      else
        remark << "\n  end output "
               << graph.ends[index - skeleton.plan.terms.size()].position;
      remark << " cost " << formatLatency(term.latency);
    }
    remark << "\n  peak: replication " << priced->peakReplication << " bytes "
           << priced->peakBytes;
    const lns::AtomLedger::Stats &stats = ledger.stats;
    remark << "\n  first-time atoms: terms " << stats.termMisses
           << " relayout forms " << stats.relayoutFormMisses
           << " relayout sizes " << stats.relayoutSizeMisses;
    FailureOr<double> after = pricer.estimate(unit, skeleton, layouts);
    if (failed(after))
      return failure();
    remark << "\n  estimate before " << formatLatency(*before) << " after "
           << formatLatency(*after);
    remark << "\n  estimate violations " << pricer.stats.estimateViolations;
    if (failed(checkTables(remark, pricer, unit, skeleton, layouts, budget,
                           *after)))
      return failure();

    size_t atomsAgain = firstTimeAtoms(ledger.stats);
    FailureOr<lns::PricedPlan> again =
        pricer.price(unit, skeleton, layouts, budget);
    if (failed(again))
      return failure();
    remark << "\n  again: total " << formatLatency(again->cost)
           << " first-time atoms " << firstTimeAtoms(ledger.stats) - atomsAgain;
    return success();
  }

  // Appends `tables at the plan <ns>`: min-sum tables read at the plan's
  // labels, which must agree with `estimate` (the plan's estimate under the
  // same ledger).
  //
  // Segment `s`'s domain is `s` layouts holding nothing, the plan's layout,
  // then one more holding nothing. The padding puts the plan at label `s` of
  // `s + 2`, so a pair matrix read with the wrong index order lands on a
  // different cell.
  LogicalResult checkTables(raw_ostream &remark, lns::SegmentPricer &pricer,
                            const DerivationUnit &unit,
                            const Skeleton &skeleton,
                            ArrayRef<JointLayout> layouts,
                            const lns::PathBudget &budget, double estimate) {
    SmallVector<SmallVector<JointLayout>> domains;
    for (auto [segment, layout] : llvm::enumerate(layouts)) {
      SmallVector<JointLayout> &domain = domains.emplace_back(
          segment, JointLayout(layout.size(), std::nullopt));
      domain.push_back(layout);
      domain.push_back(JointLayout(layout.size(), std::nullopt));
    }
    FailureOr<lns::MinSumTables> tables =
        pricer.tables(unit, skeleton, domains, budget);
    if (failed(tables))
      return failure();
    double read = 0;
    for (auto [segment, unary] : llvm::enumerate(tables->unary))
      read += unary[segment];
    for (const auto &[from, to, cells] : tables->pair)
      read += cells[from * domains[to].size() + to];
    remark << "\n  tables at the plan " << formatLatency(read);
    // Only a tables indexing bug reaches this error, so it has no diagnostic
    // test; the padding above is what would expose one.
    if (!lns::pricesAgree(read, estimate))
      return unit.op->emitError()
             << "min-sum tables read " << formatLatency(read)
             << " at the plan's labels, but its estimate is "
             << formatLatency(estimate);
    return checkMinSum(remark, pricer, unit, skeleton, layouts, budget);
  }

  // Appends `min-sum <ns> enumeration <ns>`: the minimum of min-sum tables by
  // variable elimination and by enumerating every labeling, which must agree,
  // with elimination's labels giving its own minimum.
  //
  // Segment `s`'s domain is the layout holding nothing, the plan's layout,
  // and the plan's layout with each one of its held mask digits cleared, so
  // that labels differ in price and the pair tables matter.
  LogicalResult checkMinSum(raw_ostream &remark, lns::SegmentPricer &pricer,
                            const DerivationUnit &unit,
                            const Skeleton &skeleton,
                            ArrayRef<JointLayout> layouts,
                            const lns::PathBudget &budget) {
    SmallVector<SmallVector<JointLayout>> domains;
    for (const JointLayout &layout : layouts) {
      SmallVector<JointLayout> &domain = domains.emplace_back();
      domain.push_back(JointLayout(layout.size(), std::nullopt));
      domain.push_back(layout);
      for (auto [index, star] : llvm::enumerate(layout)) {
        if (!star)
          continue;
        domain.push_back(layout);
        domain.back()[index] = std::nullopt;
      }
    }
    FailureOr<lns::MinSumTables> tables =
        pricer.tables(unit, skeleton, domains, budget);
    if (failed(tables))
      return failure();
    constexpr size_t kMostLabelings = 50'000;
    if (lns::numLabelings(tables->unary) >= kMostLabelings) {
      remark << "\n  min-sum skipped";
      return success();
    }
    std::optional<lns::MinSumSolution> eliminated = lns::minSum(
        tables->unary, tables->pair, std::numeric_limits<size_t>::max());
    assert(eliminated && "an unbounded table guard never trips");
    lns::MinSumSolution enumerated =
        lns::bruteForceMinSum(tables->unary, tables->pair);
    remark << "\n  min-sum " << formatLatency(eliminated->value)
           << " enumeration " << formatLatency(enumerated.value);
    double atLabels =
        lns::minSumValue(tables->unary, tables->pair, eliminated->labels);
    // Only a min-sum bug reaches these errors, so they have no diagnostic
    // test; a mutation of minSum's indexing is what they catch.
    if (!lns::pricesAgree(eliminated->value, enumerated.value))
      return unit.op->emitError() << "min-sum by elimination gives "
                                  << formatLatency(eliminated->value)
                                  << " but enumerating every labeling gives "
                                  << formatLatency(enumerated.value);
    if (!lns::pricesAgree(eliminated->value, atLabels))
      return unit.op->emitError() << "min-sum by elimination gives "
                                  << formatLatency(eliminated->value)
                                  << " but the tables at its labels sum to "
                                  << formatLatency(atLabels);
    return success();
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
