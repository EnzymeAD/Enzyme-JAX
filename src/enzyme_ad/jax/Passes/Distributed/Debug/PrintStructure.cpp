#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/raw_ostream.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationCache.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationPareto.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Chains.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Structure.h"
#include "src/enzyme_ad/jax/Passes/Distributed/TermPricer.h"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_PRINTSTRUCTUREPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

StringRef signatureKindName(AxisSignature::Kind kind) {
  switch (kind) {
  case AxisSignature::Kind::Local:
    return "local";
  case AxisSignature::Kind::Parallel:
    return "parallel";
  case AxisSignature::Kind::Reduce:
    return "reduce";
  case AxisSignature::Kind::Custom:
    return "custom";
  case AxisSignature::Kind::CustomTerminal:
    return "custom-terminal";
  }
  llvm_unreachable("covered switch");
}

void printRole(raw_ostream &os, const OccurrenceRole &role) {
  switch (role.kind) {
  case OccurrenceRole::Kind::Idle:
    os << "idle";
    return;
  case OccurrenceRole::Kind::Batch:
    os << "batch";
    return;
  case OccurrenceRole::Kind::Used:
    break;
  }
  os << role.uses << ":";
  bool first = true;
  for (unsigned bit = 0; bit < 8 * sizeof(unsigned); ++bit) {
    if (!(role.signatureKinds & (1u << bit)))
      continue;
    os << (first ? "" : "+")
       << signatureKindName(static_cast<AxisSignature::Kind>(bit));
    first = false;
  }
}

void printApplication(raw_ostream &os, BottomUpExpander &expander,
                      const Application &application, StringRef label) {
  os << "\n  " << label << " ";
  printStep(os, expander, application.step);
  os << " breaks [";
  llvm::interleaveComma(application.breaks, os);
  os << "]";
  for (auto [index, cls] : llvm::enumerate(application.classes)) {
    os << "\n    class " << index << " roles [";
    llvm::interleaveComma(
        cls.role, os, [&](const OccurrenceRole &role) { printRole(os, role); });
    os << "]";
    for (auto [axis, runs] : llvm::enumerate(cls.members)) {
      if (runs.empty())
        continue;
      os << "\n      axis " << axis << ":";
      for (const Run &run : runs) {
        os << " [";
        llvm::interleave(
            run, os,
            [&](SubDigit digit) { os << digit.extent << "@" << digit.stride; },
            " ");
        os << "]";
      }
    }
  }
}

// The table's rows, one per input sub-digit and then none, each listing the
// events to every output sub-digit and then none; `x` is impossible.
void printTable(raw_ostream &os, const Table &table) {
  os << "\n  columns [";
  llvm::interleave(
      table.outputs, os, [&](SubDigit digit) { digit.print(os); }, " ");
  os << (table.outputs.empty() ? "" : " ") << "none]";
  auto printRow = [&](size_t row) {
    for (size_t column = 0; column <= table.noneOutput(); ++column) {
      unsigned events = table.at(row, column);
      os << " ";
      if (events == Table::kImpossible)
        os << "x";
      else
        os << events;
    }
  };
  for (size_t row = 0; row < table.inputs.size(); ++row) {
    os << "\n  row ";
    table.inputs[row].print(os);
    os << ":";
    printRow(row);
  }
  os << "\n  row none:";
  printRow(table.noneInput());
}

struct PrintStructurePass
    : public impl::PrintStructurePassBase<PrintStructurePass> {
  using PrintStructurePassBase::PrintStructurePassBase;

  void runOnOperation() override {
    DerivationCache::Access derivation =
        getDerivationCache(&getContext()).use();
    BottomUpExpander &expander = derivation.expander;
    StructureCache &cache = getStructureCache(&getContext());
    std::optional<TermPricer> pricer;
    if (priceTerms) {
      FailureOr<CostSetup> setup = resolveCostSetup(getOperation());
      if (failed(setup))
        return signalPassFailure();
      pricer.emplace(*setup);
    }
    bool priced = true;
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
      // The structure is read canonically: there is no unit to read an opinion
      // from.
      Opinion opinion =
          canonicalOpinion(expander.key(key).getRoles().getAxisExtents());
      const Structure &structure = cache.structure(derivation, key, opinion);
      if (structure.applicationCount != 0) {
        std::string text;
        llvm::raw_string_ostream os(text);
        os << "structure of ";
        expander.key(key).print(os);
        os << ": " << structure.applicationCount << " applications";
        if (allApplications) {
          for (const Application &application :
               ::mlir::enzyme::distributed::allApplications(expander, key,
                                                            opinion))
            printApplication(os, expander, application, "application");
        } else {
          for (const Application &application : structure.selected)
            printApplication(os, expander, application, "selected");
        }
        op->emitRemark() << text;
      }
      if (showChains && !ruleStepIndexesOf(expander, key).empty()) {
        std::string text;
        llvm::raw_string_ostream os(text);
        os << "chains of ";
        expander.key(key).print(os);
        printChains(os, expander, key, opinion, showConstraints);
        op->emitRemark() << text;
      }
      // Only registered kinds have a table.
      StringAttr kind = expander.key(key).getKind();
      if (tables &&
          getGrammarRegistry(kind.getContext()).lookup(kind.getValue())) {
        std::string text;
        llvm::raw_string_ostream os(text);
        os << "table of ";
        expander.key(key).print(os);
        printTable(os, cache.table(derivation, key, opinion));
        op->emitRemark() << text;
      }
      if (pricer && !printTermPrices(*pricer, derivation, key, op))
        priced = false;
    });
    if (!priced)
      signalPassFailure();
  }

  // The price of `key`'s base term with nothing held, with the first mesh
  // digit holding a batch digit, and, for a twiddle, holding a role digit, as a
  // remark on `op`. Only registered kinds other than relayout have a base term
  // priced here. Returns false when a price fails.
  static bool printTermPrices(TermPricer &pricer,
                              DerivationCache::Access &derivation, KeyId key,
                              Operation *op) {
    const PropagationKey &propagationKey = derivation.expander.key(key);
    StringAttr kind = propagationKey.getKind();
    if (kind == kRelayoutKind ||
        !getGrammarRegistry(kind.getContext()).lookup(kind.getValue()))
      return true;
    std::string text;
    llvm::raw_string_ostream os(text);
    os << "term price of ";
    propagationKey.print(os);
    bool ok = true;
    auto print = [&](StringRef label, FailureOr<double> price) {
      if (failed(price)) {
        ok = false;
        return;
      }
      os << "\n  " << label << " " << llvm::formatv("{0:f3}", *price).str();
    };
    print("all-local", pricer.priceAllLocal(derivation, key, op->getLoc()));
    if (!getPhysicalAxes(pricer.getSetup().mesh).empty()) {
      print("one held batch digit",
            pricer.price(derivation, key,
                         pricer.holdingBatchDigit(propagationKey, 0),
                         op->getLoc()));
      if (kind == "twiddle")
        if (std::optional<TermAssignment> held =
                pricer.holdingRoleDigit(propagationKey, 0))
          print("one held role digit",
                pricer.price(derivation, key, *held, op->getLoc()));
    }
    op->emitRemark() << text;
    return ok;
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
