#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "llvm/Support/raw_ostream.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationCache.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationPareto.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Charges.h"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_PRINTCHARGESPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

void printNumber(raw_ostream &os, double value) {
  if (std::isinf(value))
    os << "inf";
  else
    os << llvm::format("%g", value);
}

// The entries as `<axis>:<extent>@<stride>=<entry>` per sub-digit.
void printEntries(raw_ostream &os, StringRef label,
                  ArrayRef<SubDigit> subDigits, ArrayRef<MoveCount> entries) {
  os << "\n    " << label << ":";
  for (auto [subDigit, entry] : llvm::zip_equal(subDigits, entries)) {
    os << " ";
    subDigit.print(os);
    os << "=";
    printNumber(os, entry);
  }
}

void printSummary(raw_ostream &os, BottomUpExpander &expander,
                  const ChargeFrontier &frontier, const ChargeSummary &summary,
                  StringRef label) {
  os << "\n  " << label << " local ";
  printNumber(os, summary.local);
  os << " from ";
  llvm::interleaveComma(summary.origin, os, [&](const auto &origin) {
    printStep(os, expander, origin.first);
    if (origin.second != 1)
      os << "*" << llvm::format("%g", origin.second);
  });
  printEntries(os, "input", frontier.inputs, summary.input);
  printEntries(os, "output", frontier.outputs, summary.output);
}

struct PrintChargesPass : public impl::PrintChargesPassBase<PrintChargesPass> {
  using PrintChargesPassBase::PrintChargesPassBase;

  void runOnOperation() override {
    ChargeDepth chargeDepth;
    if (depth == "recursive") {
      chargeDepth = ChargeDepth::Recursive;
    } else if (depth == "root") {
      chargeDepth = ChargeDepth::Root;
    } else {
      getOperation()->emitError("unknown depth '")
          << depth << "'; expected recursive or root";
      return signalPassFailure();
    }
    const FrontierPolicy *frontierPolicy = lookupFrontierPolicy(policy);
    if (!frontierPolicy) {
      InFlightDiagnostic error = getOperation()->emitError("unknown policy '");
      error << policy << "'; expected one of";
      for (StringRef name : frontierPolicyNames())
        error << " " << name;
      return signalPassFailure();
    }
    if (frontierSize == 0) {
      getOperation()->emitError("frontier-size must be at least 1");
      return signalPassFailure();
    }

    DerivationCache::Access derivation =
        getDerivationCache(&getContext()).use();
    BottomUpExpander &expander = derivation.expander;
    ChargeCache &cache = getChargeCache(&getContext());
    Pricer pricer = countPricer(expander);
    getOperation()->walk([&](Operation *op) {
      KeyId key;
      if (auto term = dyn_cast<GrammarTermOp>(op)) {
        FailureOr<KeyId> termKey = expander.intern(term);
        if (failed(termKey))
          return;
        key = *termKey;
      } else {
        FailureOr<TypedDescription> description = describe(op);
        if (failed(description))
          return;
        key = expander.intern(*description).first;
      }
      StringAttr kind = expander.key(key).getKind();
      if (!getGrammarRegistry(kind.getContext()).lookup(kind.getValue()) ||
          expander.steps(key).size() == 1)
        return;

      const ChargeFrontier &frontier = cache.frontier(
          derivation, key, chargeDepth, *frontierPolicy, frontierSize, pricer);
      std::string text;
      llvm::raw_string_ostream os(text);
      os << (candidates ? "candidates of " : "charges of ");
      expander.key(key).print(os);
      os << ": best local ";
      printNumber(os, frontier.bestLocal);
      for (const ChargeSummary &summary : frontier.summaries)
        printSummary(os, expander, frontier, summary, "summary");
      if (candidates)
        for (const ChargeSummary &candidate :
             cache.candidates(derivation, key, chargeDepth, *frontierPolicy,
                              frontierSize, pricer))
          printSummary(os, expander, frontier, candidate, "candidate");
      if (estimates) {
        // The estimate and the application order at each single held
        // sub-digit.
        auto printAt = [&](StringRef side, SubDigit subDigit,
                           ArrayRef<SubDigit> inputs,
                           ArrayRef<SubDigit> outputs) {
          std::string held;
          llvm::raw_string_ostream heldOs(held);
          heldOs << side << " ";
          subDigit.print(heldOs);
          os << "\n  estimate " << held << ": ";
          printNumber(os, estimate(frontier, inputs, outputs, movePrice));
          for (auto [step, cost] : cache.orderApplications(
                   derivation, key, chargeDepth, *frontierPolicy, frontierSize,
                   pricer, inputs, outputs, movePrice)) {
            os << "\n  order " << held << " step ";
            printStep(os, expander, step);
            os << " cost ";
            printNumber(os, cost);
          }
        };
        for (SubDigit subDigit : frontier.inputs)
          printAt("input", subDigit, subDigit, {});
        for (SubDigit subDigit : frontier.outputs)
          printAt("output", subDigit, {}, subDigit);
      }
      op->emitRemark() << text;
    });
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
