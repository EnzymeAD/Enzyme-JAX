#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "llvm/Support/raw_ostream.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationCache.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationPareto.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Structure.h"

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

void printSubDigit(raw_ostream &os, SubDigit digit) {
  os << digit.axis << ":" << digit.extent << "@" << digit.stride;
}

// The table's rows, one per input sub-digit and then none, each listing the
// events to every output sub-digit and then none; `x` is impossible.
void printTable(raw_ostream &os, const Table &table) {
  os << "\n  columns [";
  llvm::interleave(
      table.outputs, os, [&](SubDigit digit) { printSubDigit(os, digit); },
      " ");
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
    printSubDigit(os, table.inputs[row]);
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
      const Structure &structure = cache.structure(derivation, key);
      if (structure.applicationCount != 0) {
        std::string text;
        llvm::raw_string_ostream os(text);
        os << "structure of ";
        expander.key(key).print(os);
        os << ": " << structure.applicationCount << " applications";
        if (allApplications) {
          for (const Application &application :
               ::mlir::enzyme::distributed::allApplications(expander, key))
            printApplication(os, expander, application, "application");
        } else {
          for (const Application &application : structure.selected)
            printApplication(os, expander, application, "selected");
        }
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
        printTable(os, cache.table(derivation, key));
        op->emitRemark() << text;
      }
    });
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
