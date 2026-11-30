#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_HLOSCHEDULING_HLOROUNDTRIP_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_HLOSCHEDULING_HLOROUNDTRIP_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"

#include <memory>
#include <optional>
#include <vector>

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
// The entry's ops are reordered by an HLO sequence: each op at its
// representative instruction (representativeInstructions), constants first.
// A collective's done gets a barrier when the op after it doesn't read the
// collective; see writeBackOrder.
namespace mlir::enzyme::distributed {

// The entry's ops, without its terminator: the op of tag `i` is the `i`th.
llvm::SmallVector<Operation *> taggedOps(func::FuncOp entry);

// The entry as an HLO module whose collectives are async start/done pairs,
// each instruction tagged with its op's index. Emits an error on `entry` and
// fails when XLA's exporter can't convert it.
FailureOr<std::unique_ptr<xla::HloModule>> convertToAsyncHlo(func::FuncOp entry,
                                                             unsigned devices);

// Whether `op` is a constant or partition_id. Neither is a member of the
// scorer's regions (ExportedRegions.h), so neither costs anything, receives
// a collective, or counts as the op after a done.
bool isProgramLeaf(Operation *op);

// The tag of `instruction`, if it carries one.
std::optional<unsigned> tagOf(const xla::HloInstruction *instruction);

// Whether `instruction` only passes values on: a tuple or a tuple's element.
bool isPlumbing(const xla::HloInstruction *instruction);

// Per tag below `tagCount`, the index in `sequence` of the instruction that
// stands for the op, both as its position and as where its price goes:
//  - a collective's async start;
//  - else the op's last instruction in `sequence` that isn't plumbing, the
//    one producing its result (an op may export as several instructions,
//    e.g. a clamp with scalar bounds as two broadcasts and the clamp);
//  - else its last instruction.
// Constants have none, as the exporter doesn't tag them.
std::vector<std::optional<size_t>>
representativeInstructions(size_t tagCount,
                           llvm::ArrayRef<xla::HloInstruction *> sequence);

// Where the base sequence puts each collective's done.
enum class DonePlacement {
  // Just before the collective's first reader: the program as given.
  BeforeFirstReader,
  // Right after its start: every collective waited for where it is issued.
  AfterStart,
};

// The program's own order as a sequence of the entry computation: every op's
// instructions where the op is, each start where its collective is and each
// done placed by `dones`.
std::vector<xla::HloInstruction *> baseSequence(const xla::HloModule &module,
                                                DonePlacement dones);

// Gives `module` a schedule: `entrySequence` for its entry computation and
// post order for every other computation. `entrySequence` must be a schedule
// of the entry computation; XLA rejecting it is an internal error.
void setSchedule(xla::HloModule &module,
                 llvm::ArrayRef<xla::HloInstruction *> entrySequence);

// Reorders the block of `ops` (taggedOps of an entry) to follow `sequence`,
// a sequence of the entry computation of the entry's HLO. `ops` must not be
// empty. Returns the number of barriers written.
//
// Where the schedule waits for a collective (its done) and the op right
// after the done does not read it, a stablehlo.optimization_barrier on the
// collective's results is written at the done and later uses read the
// barrier. The scorer takes a collective's first receive (ExportedRegions.h)
// to be its first reader, which may come long after the done; the barrier
// makes the receive fall where the schedule waits, so the scorer does not
// overlap more than the schedule allows.
unsigned writeBackOrder(llvm::ArrayRef<Operation *> ops,
                        llvm::ArrayRef<xla::HloInstruction *> sequence);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_HLOSCHEDULING_HLOROUNDTRIP_H
