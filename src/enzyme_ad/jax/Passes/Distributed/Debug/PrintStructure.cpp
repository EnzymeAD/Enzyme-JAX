#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "llvm/Support/raw_ostream.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationCache.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationPareto.h"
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
                      const Application &application) {
  os << "\n  selected ";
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

struct PrintStructurePass
    : public impl::PrintStructurePassBase<PrintStructurePass> {
  using PrintStructurePassBase::PrintStructurePassBase;

  void runOnOperation() override {
    DerivationCache::Access derivation =
        getDerivationCache(&getContext()).use();
    BottomUpExpander &expander = derivation.expander;
    StructureCache &cache = getStructureCache(&getContext());
    getOperation()->walk([&](Operation *op) {
      FailureOr<TypedDescription> description = describe(op);
      if (failed(description))
        return;
      KeyId key = expander.intern(*description).first;
      const Structure &structure = cache.structure(derivation, key);
      if (structure.applicationCount == 0)
        return;

      std::string text;
      llvm::raw_string_ostream os(text);
      os << "structure of ";
      expander.key(key).print(os);
      os << ": " << structure.applicationCount << " applications";
      for (const Application &application : structure.selected)
        printApplication(os, expander, application);
      op->emitRemark() << text;
    });
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
