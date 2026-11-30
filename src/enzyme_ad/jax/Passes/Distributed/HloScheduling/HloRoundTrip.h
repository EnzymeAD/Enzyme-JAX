#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_HLOSCHEDULING_HLOROUNDTRIP_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_HLOSCHEDULING_HLOROUNDTRIP_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"

#include <memory>
#include <optional>

// The round trip of an exported per-device entry through XLA HLO, so that an
// HLO pass can order it and the order can be written back as StableHLO.
//
// Tags
// ----
// XLA's importer rebuilds a function in post order, so an HLO schedule can't
// be read back by importing. Instead each op of the entry gets a NameLoc tag
// holding its index among the entry's ops (taggedOps) before conversion. The
// exporter writes the tag to each of the op's instructions'
// metadata.op_name, and AsyncCollectiveCreator copies it to a collective's
// start and done, so every instruction is traced back to its op by its tag.
// Untagged instructions are constants, which the exporter emits without
// metadata, and plumbing: parameters and the root tuple.
//
// Write-back
// ----------
// The entry's ops are reordered by an HLO sequence: each op at its first
// instruction (a collective's is its start), constants first. A collective's
// done is marked when the op after it doesn't read the collective; see
// writeBackOrder.
namespace mlir::enzyme::distributed {

// The entry's ops, without its terminator: the op of tag `i` is the `i`th.
llvm::SmallVector<Operation *> taggedOps(func::FuncOp entry);

// The entry as an HLO module whose collectives are async start/done pairs,
// each instruction tagged with its op's index. Emits an error on `entry` and
// fails when XLA can't convert it.
FailureOr<std::unique_ptr<xla::HloModule>> convertToAsyncHlo(func::FuncOp entry,
                                                             unsigned devices);

// Whether `op` is a constant or partition_id. Neither is a member of the
// scorer's regions (ExportedRegions.h), so neither costs anything, receives
// a collective, or counts as the op after a done.
bool isProgramLeaf(Operation *op);

// The tag of `instruction`, if it carries one.
std::optional<unsigned> tagOf(const xla::HloInstruction *instruction);

// Where the base sequence puts each collective's done.
enum class DonePlacement {
  // Just before the collective's first reader: the program as given.
  BeforeFirstReader,
  // Right after its start: every collective waited for where it is issued.
  AfterStart,
};

// The program's own order as a sequence of the entry computation: every op's
// instructions where the op is, each start where its collective is and each
// done placed by `dones`. Instructions are taken in that order whenever their
// operands allow, so that exactly the program's order comes out.
std::vector<xla::HloInstruction *> baseSequence(const xla::HloModule &module,
                                                DonePlacement dones);

// Gives `module` a schedule: `entrySequence` for its entry computation and
// post order for every other computation. Emits an error on `errorAt` and
// fails when XLA rejects it.
LogicalResult setSchedule(xla::HloModule &module,
                          llvm::ArrayRef<xla::HloInstruction *> entrySequence,
                          Operation *errorAt);

// Reorders the block of `ops` (taggedOps of an entry) by `sequence`, a
// sequence of the entry computation of the entry's HLO, and writes a
// stablehlo.optimization_barrier on each collective's results at its done
// when the next op after the done is not one of its readers. Dones,
// constants, partition_id and instructions of ops placed earlier don't count
// as that next op. Later uses read the barrier. Returns the number of
// barriers written.
//
// The barrier makes the scorer's first receive (ExportedRegions.h) fall where
// the schedule waits for the collective. Without it the first reader, which
// may come long after, would be, and the scorer would overlap more than the
// schedule allows.
FailureOr<unsigned>
writeBackOrder(llvm::ArrayRef<Operation *> ops,
               llvm::ArrayRef<xla::HloInstruction *> sequence);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_HLOSCHEDULING_HLOROUNDTRIP_H
