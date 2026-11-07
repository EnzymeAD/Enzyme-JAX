#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "llvm/Support/raw_ostream.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationCache.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationPareto.h"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_PRINTDERIVATIONSPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

struct PrintDerivationsPass
    : public impl::PrintDerivationsPassBase<PrintDerivationsPass> {
  using PrintDerivationsPassBase::PrintDerivationsPassBase;

  void runOnOperation() override {
    // The expander is shared with the context. At the default set size the
    // engine is too, so keys derived by earlier passes are reused; any other
    // size needs its own engine over the same expander.
    DerivationCache::Access shared = getDerivationCache(&getContext()).use();
    BottomUpExpander &expander = shared.expander;
    std::optional<ParetoDerivationEngine> privateEngine;
    if (maxSetSize != ParetoOptions().maxSetSize)
      privateEngine.emplace(expander, ParetoOptions{maxSetSize});
    ParetoDerivationEngine &engine =
        privateEngine ? *privateEngine : shared.engine;
    bool failedAny = false;
    getOperation()->walk([&](Operation *op) {
      FailureOr<TypedDescription> description = describe(op);
      if (failed(description))
        return;
      KeyId id = expander.intern(*description).first;
      bool cached = engine.isDerived(id);
      FailureOr<ArrayRef<ParetoEntry>> set = engine.set(id, op->getLoc());
      if (failed(set)) {
        failedAny = true;
        return;
      }

      std::string text;
      llvm::raw_string_ostream os(text);
      os << "derivations of ";
      expander.key(id).print(os);
      if (cached)
        os << " (cached)";
      if (engine.evictions(id) != 0)
        os << " (truncated)";
      for (auto [index, entry] : llvm::enumerate(*set)) {
        os << "\n  " << index << ": " << entry.value << " by ";
        printStep(os, expander, entry.witness.step);
      }
      op->emitRemark() << text;
    });
    if (failedAny)
      signalPassFailure();
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
