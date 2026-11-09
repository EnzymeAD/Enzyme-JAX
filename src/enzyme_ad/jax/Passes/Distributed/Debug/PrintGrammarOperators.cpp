#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "llvm/Support/raw_ostream.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_PRINTGRAMMAROPERATORSPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

void printAxesAndSignature(llvm::raw_ostream &os,
                           const GrammarDescription &description) {
  os << "axes " << description.axes << " signature [";
  llvm::interleaveComma(description.signature.axes, os);
  os << "]";
}

struct PrintGrammarOperatorsPass
    : public impl::PrintGrammarOperatorsPassBase<PrintGrammarOperatorsPass> {
  using PrintGrammarOperatorsPassBase::PrintGrammarOperatorsPassBase;

  void runOnOperation() override {
    getOperation()->walk([&](Operation *op) {
      // Grammar terms of derivation IR aren't program ops; they have events
      // only.
      if (auto term = dyn_cast<GrammarTermOp>(op)) {
        const GrammarKindEntry *entry =
            getGrammarRegistry(op->getContext()).lookup(term.getKind());
        if (events && entry) {
          std::string text;
          llvm::raw_string_ostream os(text);
          os << "term " << term.getKind() << " events: [";
          llvm::interleaveComma(eventsOf(*entry, term.getRoles(),
                                         term.getParams().value_or(nullptr)),
                                os);
          os << "]";
          op->emitRemark() << text;
        }
        return;
      }
      FailureOr<GrammarDescription> description = recognize(op);
      if (failed(description))
        return;

      std::string text;
      llvm::raw_string_ostream os(text);
      os << "grammar " << description->kind.getValue() << " ";
      printAxesAndSignature(os, *description);
      if (description->params)
        os << " params " << description->params;
      if (canonical) {
        os << "\ncanonical: ";
        printAxesAndSignature(os, canonicalizeAxes(*description).description);
      }

      if (events) {
        const GrammarKindEntry *entry =
            getGrammarRegistry(op->getContext()).lookup(description->kind);
        // Ops described through their Shardy rule have no entry.
        SmallVector<AxisEvent> axisEvents =
            entry ? eventsOf(*entry, description->axes, description->params)
                  : deriveEvents(description->signature);
        os << "\nevents: [";
        llvm::interleaveComma(axisEvents, os);
        os << "]";
      }

      warnIfCustomRuleReductionsAreAdditions(op);
      op->emitRemark() << text;
    });
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
