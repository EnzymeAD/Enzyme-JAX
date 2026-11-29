#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_CHECKPARTS_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_CHECKPARTS_H

#include "src/enzyme_ad/jax/Passes/Distributed/AxisDecisions.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

// check-parts, the search's debug check of its leaf pricing: the parts a
// candidate was priced from are compared with the candidate's IR.

namespace mlir::enzyme::distributed {

// How check-parts binds and lowers a candidate's clone.
struct PartsCheckOptions {
  bool disableVerifier = true;
  // What the clones' units are manifested with: the search's own unit
  // options, which the winner's lowering is also given, so that the units
  // become the plans the search priced.
  UnitLoweringOptions units;
};

// How many candidates the check-parts option `text` asks for: none when
// empty, every one for 'all', else a count. None when `text` is neither.
std::optional<size_t> parsePartsToCheck(llvm::StringRef text);

// Checks `parts`, the parts the search read for candidate `uid` of
// `originalModule` under `decisions` (whose factors `keepAlive` owns), against
// the candidate's IR. Returns what differs as `mismatch`, empty when nothing
// does.
//
// - The hard check: the IR with the decisions applied and its units
//   manifested is read again through `query`, which priced `parts`, and the
//   two readings are compared (describePartsMismatch). Both price through the
//   same cache, so prices are not checked independently.
// - A remark only: when the readings agree, the candidate is lowered up to
//   collective lowering, its kernels' distributed.latency and its collectives'
//   planCollective durations are summed, and the sums are remarked beside the
//   parts' own (sumLeafCost). The lowering can legitimately change the
//   program the parts price (see remarkLoweredSums), so the sums can differ.
//
// A candidate whose units the manifest doesn't lower yet (its error says "not
// yet implemented", as for a sparse plan that isn't a chain) can't be checked:
// `unchecked` then says why, and nothing was compared.
struct PartsCheckOutcome {
  std::string mismatch;
  std::optional<std::string> unchecked;
};
PartsCheckOutcome
checkCandidateParts(ModuleOp originalModule, const AxisDecisions &decisions,
                    std::shared_ptr<const void> keepAlive,
                    const LeafParts &parts, KernelCostQuery &query,
                    const PartsCheckOptions &options, uint64_t uid);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_CHECKPARTS_H
