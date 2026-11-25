#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_SEARCHLOGGING_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_SEARCHLOGGING_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/JSON.h"

#include <cstdint>
#include <optional>

// Helpers the search strategies share to write their logs under
// distributed.logging_root and to dump candidates on stderr.
namespace mlir::enzyme::distributed {

// Prints a debug dump of `module`, the cloned/partially-rewritten IR for one
// search candidate, distinguishing what kind of dump this is (`header`) and,
// when available, its search score and a one-line `note` on how the score
// was computed. `uid`/`parentUid` identify the candidate and the one it came
// from (an MCTS node or an LNS plan), so a chain of dumps reassembles into the
// search that produced them.
void dumpSearchModule(llvm::StringRef header, ModuleOp module, bool pipelineOk,
                      uint64_t uid, std::optional<uint64_t> parentUid,
                      std::optional<double> score = std::nullopt,
                      llvm::StringRef note = "");

// Serializes `value` to `path` so a concurrent reader never observes a
// partially-written file. Errors are reported on `diagnosticModule`.
LogicalResult writeJsonAtomically(ModuleOp diagnosticModule,
                                  llvm::StringRef path,
                                  const llvm::json::Value &value);

// JSON `null` for a non-finite double (an unscored/infeasible MCTS
// candidate's heuristic_score is -infinity, an infeasible LNS plan's rollout
// time +infinity): JSON has no infinity literal, and llvm::json's own
// serializer (OStream::value) prints a non-finite double via a plain "%g",
// yielding literal "-inf" text that is not valid JSON.
llvm::json::Value jsonDoubleOrNull(double value);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_SEARCHLOGGING_H
