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
    unsigned threshold = decimationThreshold.hasValue()
                             ? unsigned(decimationThreshold)
                             : getDecimationThreshold(getOperation());
    uint64_t lookupsBefore = engine.setLookups(), hitsBefore = engine.setHits();
    size_t keysBefore = engine.derivedKeys().size();
    bool failedAny = false;
    getOperation()->walk([&](Operation *op) {
      FailureOr<TypedDescription> description = describe(op);
      if (failed(description))
        return;
      KeyId id =
          expander.decimate(expander.intern(*description).first, threshold);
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
      if (unsigned stride = expander.stride(id); stride != 1)
        os << " (stride " << stride << ": " << expander.steps(id).size() - 1
           << " of " << expander.steps(expander.atStride(id, 1)).size() - 1
           << " choices)";
      if (cached)
        os << " (cached)";
      if (engine.evictions(id) != 0)
        os << " (truncated)";
      for (auto [index, entry] : llvm::enumerate(*set)) {
        os << "\n  " << index << ": " << entry.value << " by ";
        printStep(os, expander, entry.witness.step);
      }
      if (listChoices)
        printChoices(os, expander, id);
      op->emitRemark() << text;
    });
    if (statistics != 0)
      reportStatistics(
          engine, expander, engine.derivedKeys().drop_front(keysBefore),
          engine.setLookups() - lookupsBefore, engine.setHits() - hitsBefore);
    if (failedAny)
      signalPassFailure();
  }

  // A line per rule step of `id`: its rule, ordinal, level and choice.
  static void printChoices(raw_ostream &os, BottomUpExpander &expander,
                           KeyId id) {
    const GrammarRegistry &registry =
        getGrammarRegistry(expander.key(id).getKind().getContext());
    for (const Step &step : expander.steps(id).drop_front())
      os << "\n  choice " << registry.getRule(*step.rule).name << ":"
         << step.ordinal << " level " << step.level << " " << step.choice;
  }

  // One remark on the module for the work behind `derived`, the keys this
  // pass derived, with a line per key at statistics level 2.
  void reportStatistics(const ParetoDerivationEngine &engine,
                        BottomUpExpander &expander, ArrayRef<KeyId> derived,
                        uint64_t lookups, uint64_t hits) {
    auto print = [](raw_ostream &os, const DerivationStatistics &counts) {
      os << counts.steps << " steps, " << counts.products << " products of "
         << counts.productStrings << " strings, " << counts.dominanceChecks
         << " dominance checks";
    };
    DerivationStatistics total;
    for (KeyId id : derived)
      total += engine.statistics(id);

    std::string text;
    llvm::raw_string_ostream os(text);
    os << "derivation statistics: " << derived.size() << " keys derived, "
       << lookups << " set lookups (" << hits << " hits, " << lookups - hits
       << " misses), ";
    print(os, total);
    if (statistics >= 2)
      for (KeyId id : derived) {
        os << "\n  ";
        expander.key(id).print(os);
        if (unsigned stride = expander.stride(id); stride != 1)
          os << " at stride " << stride;
        os << ": ";
        print(os, engine.statistics(id));
      }
    getOperation()->emitRemark() << text;
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
