#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "llvm/Support/raw_ostream.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationCache.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationPareto.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Charges.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Legality.h"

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

// The sub-digit of bit `bit` of the frontier's masks, as `in/...` or `out/...`.
void printBit(raw_ostream &os, const ChargeFrontier &frontier, unsigned bit) {
  bool isOutput = bit >= frontier.inputs.size();
  os << (isOutput ? "out/" : "in/");
  (isOutput ? frontier.outputs[bit - frontier.inputs.size()]
            : frontier.inputs[bit])
      .print(os);
}

void printMask(raw_ostream &os, const ChargeFrontier &frontier,
               const SubDigitMask &mask) {
  for (unsigned bit : mask.set_bits()) {
    os << " ";
    printBit(os, frontier, bit);
  }
}

void printItems(raw_ostream &os, const ChargeFrontier &frontier,
                StringRef label, ArrayRef<BlameItem> items) {
  for (const BlameItem &item : items) {
    os << "\n    " << label << " ";
    printNumber(os, item.amount);
    os << " over:";
    printMask(os, frontier, item.mask);
  }
}

// The overhead of each sub-digit held alone, or `unsupported`, then of each
// pair of supported sub-digits held together.
void printBlame(raw_ostream &os, const ChargeFrontier &frontier,
                const BlameSummary &candidate) {
  unsigned numBits = candidate.support.size();
  auto holdOf = [&](ArrayRef<unsigned> bits) {
    SubDigitMask held(numBits);
    for (unsigned bit : bits)
      held.set(bit);
    return blameOf(candidate, held, frontier.linkPrice);
  };
  for (unsigned bit = 0; bit < numBits; ++bit) {
    os << "\n    blame ";
    printBit(os, frontier, bit);
    os << " ";
    if (candidate.support[bit])
      printNumber(os, holdOf({bit}));
    else
      os << "unsupported";
  }
  for (unsigned first : candidate.support.set_bits())
    for (unsigned second : candidate.support.set_bits()) {
      if (second <= first)
        continue;
      os << "\n    held ";
      printBit(os, frontier, first);
      os << " ";
      printBit(os, frontier, second);
      os << " ";
      printNumber(os, holdOf({first, second}));
    }
}

void printCandidate(raw_ostream &os, BottomUpExpander &expander,
                    const ChargeFrontier &frontier,
                    const BlameSummary &candidate, unsigned index, bool blame) {
  os << "\n  candidate " << index << " from ";
  printStep(os, expander, candidate.origin);
  os << "\n    support:";
  printMask(os, frontier, candidate.support);
  printItems(os, frontier, "compute", candidate.compute);
  printItems(os, frontier, "communication", candidate.communication);
  if (blame)
    printBlame(os, frontier, candidate);
}

void printEstimate(raw_ostream &os, const ChargeEstimate &estimate) {
  os << "unsupported " << estimate.unsupported << " cost ";
  printNumber(os, estimate.cost);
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
    if (!(linkPrice >= 0)) {
      getOperation()->emitError("link-price must not be negative");
      return signalPassFailure();
    }

    DerivationCache::Access derivation =
        getDerivationCache(&getContext()).use();
    BottomUpExpander &expander = derivation.expander;
    ChargeCache &cache = getChargeCache(&getContext());
    Pricer pricer = elementPricer(expander);
    WalkResult walked = getOperation()->walk([&](Operation *op) {
      KeyId key;
      if (auto term = dyn_cast<GrammarTermOp>(op)) {
        FailureOr<KeyId> termKey = expander.intern(term);
        if (failed(termKey))
          return WalkResult::advance();
        key = *termKey;
      } else {
        FailureOr<TypedDescription> description = describe(op);
        if (failed(description))
          return WalkResult::advance();
        key = expander.intern(*description).first;
      }
      StringAttr kind = expander.key(key).getKind();
      if (!getGrammarRegistry(kind.getContext()).lookup(kind.getValue()) ||
          expander.steps(key).size() == 1)
        return WalkResult::advance();

      const ChargeFrontier &frontier =
          cache.frontier(derivation, key, chargeDepth, *frontierPolicy,
                         frontierSize, linkPrice, pricer);
      std::string text;
      llvm::raw_string_ostream os(text);
      os << "charges of ";
      expander.key(key).print(os);
      os << ": local ";
      printNumber(os, frontier.local);
      os << " candidates " << frontier.candidates.size();
      os << "\n  seats:";
      for (unsigned seat : frontier.seats)
        os << " " << seat;

      // The sub-digits some candidate supports, and the ones none does.
      SubDigitMask supported(frontier.inputs.size() + frontier.outputs.size());
      for (const BlameSummary &candidate : frontier.candidates)
        supported |= candidate.support;
      SubDigitMask unsupported = supported;
      unsupported.flip();
      os << "\n  supported:";
      printMask(os, frontier, supported);
      os << "\n  unsupported:";
      printMask(os, frontier, unsupported);

      if (candidates || blame)
        for (auto [index, candidate] : llvm::enumerate(frontier.candidates))
          printCandidate(os, expander, frontier, candidate, index, blame);

      if (estimates) {
        // The estimate and the application order at each single held
        // sub-digit.
        auto printAt = [&](StringRef side, SubDigit subDigit,
                           ArrayRef<SubDigit> inputs,
                           ArrayRef<SubDigit> outputs) {
          std::string held;
          llvm::raw_string_ostream heldOs(held);
          heldOs << side << "/";
          subDigit.print(heldOs);
          os << "\n  estimate " << held << ": ";
          printEstimate(os, estimate(frontier, inputs, outputs));
          for (auto [step, cost] : cache.orderApplications(
                   derivation, key, chargeDepth, *frontierPolicy, frontierSize,
                   linkPrice, pricer, inputs, outputs)) {
            os << "\n  order " << held << " step ";
            printStep(os, expander, step);
            os << " ";
            printEstimate(os, cost);
          }
        };
        for (SubDigit subDigit : frontier.inputs)
          printAt("in", subDigit, subDigit, {});
        for (SubDigit subDigit : frontier.outputs)
          printAt("out", subDigit, {}, subDigit);
      }

      if (checkLegality) {
        FailureOr<unsigned> checked =
            checkAgainstLegality(os, op, derivation, key, frontier, supported);
        if (failed(checked))
          return WalkResult::interrupt();
        os << "\n  check-legality: checked " << *checked;
      }
      op->emitRemark() << text;
      return WalkResult::advance();
    });
    if (walked.wasInterrupted())
      signalPassFailure();
  }

  // Compares, for each sub-digit of extent 2, whether some candidate supports
  // it with whether the key admits it held alone at its end. Only extent-2
  // sub-digits are ever held, so other extents are skipped. Each disagreement
  // is an error that fails the pass; the key's remark is still emitted. Returns
  // how many sub-digits were compared. Valid grammars never disagree, so the
  // error has no lit.
  FailureOr<unsigned> checkAgainstLegality(raw_ostream &os, Operation *op,
                                           DerivationCache::Access &derivation,
                                           KeyId key,
                                           const ChargeFrontier &frontier,
                                           const SubDigitMask &supported) {
    unsigned checked = 0;
    unsigned numInputs = frontier.inputs.size();
    for (unsigned bit = 0; bit < numInputs + frontier.outputs.size(); ++bit) {
      bool isOutput = bit >= numInputs;
      SubDigit subDigit =
          isOutput ? frontier.outputs[bit - numInputs] : frontier.inputs[bit];
      if (subDigit.extent != 2)
        continue;
      EndLayout in{isOutput ? std::nullopt : std::optional(subDigit)};
      EndLayout out{isOutput ? std::optional(subDigit) : std::nullopt};
      FailureOr<bool> admitted =
          getLegality(&getContext())
              .admits(derivation, key, in, out, op->getLoc());
      if (failed(admitted))
        return failure();
      ++checked;
      os << "\n  legality ";
      printBit(os, frontier, bit);
      os << ": supported " << supported[bit] << " admits " << *admitted;
      if (*admitted != supported[bit]) {
        std::string name;
        llvm::raw_string_ostream nameOs(name);
        printBit(nameOs, frontier, bit);
        op->emitError("the support and legality disagree at ") << name;
        signalPassFailure();
      }
    }
    return checked;
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
