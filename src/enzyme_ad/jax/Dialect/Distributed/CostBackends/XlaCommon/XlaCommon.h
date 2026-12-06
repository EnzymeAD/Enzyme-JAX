// What the cost backends built on XLA's own compilers share. Each runs one of
// XLA's HLO pipelines on a whole kernel and prices the top-level instructions
// it leaves: fusions, library calls and lone ops. XLA owns the fusion; the
// time of an item XLA has no timing model for is a roofline of ours.

#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_COST_BACKENDS_XLA_COMMON_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_COST_BACKENDS_XLA_COMMON_H

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"
#include "llvm/ADT/StringRef.h"

#include <memory>
#include <mutex>
#include <optional>

namespace mlir::enzyme::distributed::xla_cost {

// XLA's default debug options, never read from XLA_FLAGS, so that nothing in
// the environment can change a price.
xla::DebugOptions defaultDebugOptions();

// @kernel of `kernelModule` (CostBackend's input) as an HLO module for one
// device: StableHLO converted to HLO directly, @kernel the entry computation,
// one replica and one partition, under `debugOptions`. The kernel module is
// left as it was.
absl::StatusOr<std::unique_ptr<xla::HloModule>>
toHloModule(ModuleOp kernelModule, const xla::DebugOptions &debugOptions);

// Whether a top-level instruction of a compiled entry computation runs no
// work of its own: a parameter, a constant, a tuple, a get-tuple-element or a
// bitcast.
bool isFree(const xla::HloInstruction &instruction);

// The real flops of a multiply-add of `type` over a real multiply-add's: 4
// for a complex type, whose multiply-add is 8 real flops against 2, else 1.
// HloCostAnalysis counts a complex multiply-add as a real one; ComputeCost
// (costOp) counts it as 4.
double complexFlopFactor(xla::PrimitiveType type);

// The real type of a complex type's parts, or `type` itself.
xla::PrimitiveType componentType(xla::PrimitiveType type);

// The flops of a triangular solve of `b` by the triangular matrices `a`: m^2
// per right-hand side of length m, in real flops.
double triangularSolveFlops(const xla::Shape &a, const xla::Shape &b);

// The flops of an fft, sort or triangular-solve instruction by costOp's
// counts, nullopt for any other instruction. HloCostAnalysis multiplies an
// fft's log factors across axes and sorts a tensor as one row, so its counts
// don't agree with the in-house model's.
std::optional<double> inHouseFlops(const xla::HloInstruction &instruction);

// The bytes a top-level item moves across its boundary: HloCostAnalysis's,
// with two corrections for items priced by a roofline of ours:
//   - a fusion operand read only by gathers is charged what the gathers
//     return. HloCostAnalysis charges such an operand whole, up to 125 times
//     too much for an embedding lookup;
//   - an item HloCostAnalysis has no counts for (a custom call it doesn't
//     know, for which it reports -1) is charged its operands and results by
//     shape. With `returnsWorkspace`, the item is a library call whose last
//     result is its workspace, which isn't charged.
double itemBytes(const xla::HloInstruction &item,
                 const xla::HloCostAnalysis &analysis, bool returnsWorkspace);

// Keeps the host's LLVM command-line options across a call into XLA.
//
// XLA resets every registered llvm::cl option to its default before parsing
// its own (LLVMCommandLineOptionsLock, on its first use in a process and
// whenever its options change); the GPU pipeline does so whenever it compiles
// a GEMM's candidate configs. Options the host reads after that call would
// read defaults: enzymexlamlir-opt's pass pipeline, read anew for each
// --split-input-file chunk, would come back empty. A guard notices a reset by
// an option of its own, set before the call, and parses the process's command
// line again after it.
//
// Guards hold one process-wide lock, so calls into XLA under them run one at
// a time: a parse never meets another guarded call's reset or its reads.
class HostCommandLineGuard {
public:
  HostCommandLineGuard();
  ~HostCommandLineGuard();
  HostCommandLineGuard(const HostCommandLineGuard &) = delete;
  HostCommandLineGuard &operator=(const HostCommandLineGuard &) = delete;

private:
  std::unique_lock<std::mutex> lock;
};

// Emits "cost backend '<backend>': <what>: <status>" at `loc`.
InFlightDiagnostic emitXlaError(Location loc, llvm::StringRef backend,
                                llvm::StringRef what,
                                const absl::Status &status);

} // namespace mlir::enzyme::distributed::xla_cost

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_COST_BACKENDS_XLA_COMMON_H
