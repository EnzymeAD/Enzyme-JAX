#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_COMPUTE_COST_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_COMPUTE_COST_H

#include "MeshCostMetadata.h"

#include "mlir/IR/BuiltinOps.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/StringRef.h"

#include <cstddef>
#include <optional>

namespace mlir::enzyme::distributed {

// Per-device compute cost of a lowered module: a roofline time for each
// stablehlo op inside a distributed.DistributedKernel body, summed.
//
// Compute model
// -------------
// The model can be altered assumption by assumption.
//   R1  Per-op roofline: an op takes max(flops / F, bytes / M), where F and M
//       are the device's peak FLOP and memory bytes per time unit
//       (DeviceCostParams). Its flops depend on the op kind (table below).
//   R2  Kernel bodies are at per-device local shapes, which the lowering
//       pipeline establishes (kernels have no partitioning axes). The program
//       is SPMD, so the time of one device is the time of all, and each
//       kernel runs once.
//   R3  bytes = bytes of all operands + bytes of all results of the op. Each
//       value is read once per use and written once; intermediate values are
//       never assumed to stay on chip. The exceptions read or write only part
//       of a buffer:
//         - slice, dynamic_slice and real_dynamic_slice read only the
//           elements they keep: bytes = 2 * result;
//         - gather reads at most what it returns: 2 * result + indices;
//         - dynamic_update_slice writes in place when an op in the kernel
//           materializes its operand (looking through free reshapes and
//           the like), or the operand is an argument its caller marks
//           overwritable (kOverwritableAttrName), and every other reader of
//           that buffer can run before it, as XLA's copy insertion orders
//           them: 2 * update. Otherwise, on an unmarked kernel argument, a
//           constant, a value the kernel returns, a value read by an op that
//           depends on the update, or a value a later update overwrites in
//           place, it copies the operand and pays the default.
//   R4  No fusion: every op is costed alone everywhere, so a chain of
//       elementwise ops pays for each intermediate's memory traffic and every
//       transpose pays for its copy.
//   R5  Compute and communication do not overlap: the compute total is added
//       to the collective total.
//   R6  Shapes are static. An op with a non-static-shaped or non-tensor
//       operand or result is skipped and counted.
//   R7  An element occupies ceil(bit width / 8) bytes (complex: twice its
//       component). Types without a bit width (opaque, tokens) are skipped
//       and counted like dynamic shapes.
//   R8  Only the top-level ops of a kernel body, other than its terminator,
//       are costed. An op's regions (reduction bodies, control flow) are not
//       entered.
//
// Flops per op (result and operand sizes are element counts; T is
// kTranscendentalWeight):
//   dot_general               2 * numel(result) * prod(contracting dims)
//   dot                       2 * numel(result) * the lhs's last dim, the
//                             one it contracts
//   convolution               2 * numel(result) * numel(kernel) / C_out,
//                             i.e. prod(kernel spatial) * C_in / groups per
//                             output element (batch_group_count is ignored)
//   sort                      numel(operand 0) * log2(n), n the extent of
//                             the sorted dimension: n log2(n) compares per
//                             row (the comparator body is not entered)
//   reduce, reduce_window     sum of operand numels (the combiner is one flop
//                             per input element; init values are scalars)
//   elementwise arithmetic    numel(result): add, subtract, multiply, divide,
//     and comparison          remainder, negate, abs, sign, floor, ceil,
//                             round_*, maximum, minimum, and, or, xor, not,
//                             shifts, popcnt, compare, select, clamp,
//                             is_finite, real, imag, complex
//   transcendental            T * numel(result): exponential,
//                             exponential_minus_one, log, log_plus_one, tanh,
//                             logistic, sqrt, rsqrt, cbrt, power, sine, cosine,
//                             tan, atan2
//   data movement, 0 flops    transpose, broadcast_in_dim, slice,
//                             dynamic_slice, real_dynamic_slice,
//                             dynamic_update_slice,
//                             concatenate, pad, gather, scatter, convert,
//                             reverse, copy
//   free (0 flops, 0 bytes)   reshape, bitcast_convert, constant, iota, tuple,
//                             get_tuple_element, optimization_barrier
//   solver custom calls       per problem of the batch (Solver.h); sources
//                             are in solverFlops (ComputeCost.cpp). n is the
//                             order of the matrix, p and q the larger and
//                             smaller side of an m x n one:
//     syevd, heevd, Eigh        4 n^3 with eigenvectors, 4 n^3 / 3 without
//                               (divide and conquer); an underestimate for
//                               Jacobi solvers (TPU Eigh, and cuSolver's
//                               syevj for small n)
//     potrf, Cholesky           n^3 / 3
//     getrf                     p q^2 - q^3 / 3
//     geqrf                     2 p q^2 - 2 q^3 / 3
//     orgqr, ungqr              4 m n k - 2 (m + n) k^2 + 4 k^3 / 3, k the
//                               number of reflectors
//     trsm                      numel(B) * k over the whole batch, k the
//                               order of the triangular matrix
//     gtsv, gtsv2, and          8 * numel(right-hand sides) over the batch
//     enzymexla.linalg.
//     tridiagonal_solve
//   other batched custom calls  bytes only, like an unknown op
//   collectives               all_reduce, all_gather, reduce_scatter,
//                             all_to_all, collective_permute,
//                             collective_broadcast: communication that the
//                             collective model does not see. Costed like an
//                             unknown op and counted separately.
//   anything else             unknown: bytes only, and counted.
//
// Flops count real operations. An op with a complex operand or result costs
// more per element than the table says:
//   dot_general, dot, convolution,  4x (a complex multiply-add is 8 flops)
//   solver custom calls
//   multiply, divide                6 and 11 per element
//   other elementwise arithmetic    2 per element, also for ops that only
//                                   move or compare components (real, imag,
//                                   select, compare) and for abs
//   transcendental                  4x
//   reduce, reduce_window           2 per input element
//   fft                             unchanged: 5 n log2(n) already counts the
//                                   real flops of a complex transform
// Only flops change, so a memory-bound complex op keeps its time.
//
// The weights are meant to be coarse. Only the relative size of compute,
// memory traffic and communication is meaningful.

// Flops of one transcendental element relative to one arithmetic flop.
constexpr double kTranscendentalWeight = 1.0;

// Cost of one op.
struct OpCost {
  double flops = 0;
  double bytes = 0;
  // The op's kind was not in the table: only its bytes are costed.
  bool unknown = false;
  // A stablehlo collective inside a kernel body. Also `unknown`.
  bool collective = false;

  double time(const DeviceCostParams &device) const;
};

// The op classes of the calibration harness (calibration/_kernels.py's
// OP_CLASSES), by which it samples and reports a kernel's ops.
inline constexpr llvm::StringLiteral kHarnessOpClasses[] = {
    "dot",    "convolution", "fft",     "sort", "gather_scatter",
    "reduce", "elementwise", "movement"};

// The harness's op class of `op`, elementwise for any op it doesn't name.
llvm::StringRef harnessOpClass(Operation *op);

// Costs `op`, or returns nullopt if it has a dynamic shape or a type without a
// static size (R6, R7).
std::optional<OpCost> costOp(Operation *op);

// Byte size of a value of `type` under the same convention as costOp's bytes
// term (R6, R7): nullopt if `type` is not a static-shape tensor of a sized
// element type.
std::optional<double> staticTensorBytes(Type type);

// Whether every op in `readers`, ops of `update`'s block, can be ordered
// before `update`, so that `update` may overwrite the buffer they read. A
// reader can't when it is the block's terminator or uses `update`'s result
// (directly, through other ops, or inside its regions).
//
// Each update is judged alone: two updates, each of whose buffers is read
// after the other update, can both pass, though their orders form a cycle and
// XLA would copy one of the buffers.
bool readersCanRunBefore(ArrayRef<Operation *> readers, Operation *update);

// When a dynamic_update_slice may overwrite its operand rather than copy it,
// as XLA's copy insertion would decide (R3). The runtime pricing and both
// memory peaks (the plan search's account and the exported-program scorer)
// share these.
//
// The buffer `update` writes: its operand, walked back through the free ops
// that pass a buffer on (optimization_barrier and one-operand ops such as
// reshape). Either an op result or an argument of `update`'s block; null when
// a free op makes it (a constant or an iota, never charged for writing it) or
// it is captured from outside the block.
Value updatedBuffer(stablehlo::DynamicUpdateSliceOp update);

// Whether every other op of `update`'s block reading `buffer` (through the free
// ops that pass it on) can run before `update` (readersCanRunBefore), and no
// later update overwrites `buffer` in place by updatesInPlace: of two updates
// of one buffer, one must copy it, and the later one is taken to write in place
// when it can. When `buffer` is an unmarked argument of the block, its other
// updates count as plain readers, so the caller decides between them.
bool otherReadersRunFirst(Value buffer, stablehlo::DynamicUpdateSliceOp update);

// A unit attribute on an argument of a priced function (the func.func @kernel
// of a kernel or region module): the caller reads the argument's value nowhere
// after the call, so the function may overwrite its buffer. The pricing
// drivers set it, since only they see the caller (KernelCostQuery.h,
// ExportedRegions.h).
inline constexpr llvm::StringLiteral kOverwritableAttrName =
    "distributed.overwritable";

// Whether `update` writes in place within its block: an op of the block makes
// its buffer, or the buffer is an argument of a function marked
// kOverwritableAttrName, and otherReadersRunFirst holds. An unmarked argument
// of the block (a kernel's operand) can't be overwritten without donation, so
// its first update copies it; updates of that copy are then in place under the
// same rule.
bool updatesInPlace(stablehlo::DynamicUpdateSliceOp update);

struct ComputeCostSummary {
  // Sum of the per-op roofline times.
  double total = 0;
  size_t numKernels = 0;
  // Ops costed, including unknown ones.
  size_t numOps = 0;
  // Ops costed by bytes alone.
  size_t numUnknownOps = 0;
  // Stablehlo collectives inside kernel bodies (a subset of the unknown ops).
  size_t numCollectiveOps = 0;
  // Ops skipped for a dynamic shape or unsized type.
  size_t numSkippedOps = 0;
};

// Sums the roofline time of every op in every distributed.DistributedKernel
// body of `module`. If `visitor` is given it is called for each costed op with
// its cost, in walk order.
ComputeCostSummary summarizeKernelCompute(
    ModuleOp module, const DeviceCostParams &device,
    llvm::function_ref<void(Operation *, const OpCost &)> visitor = nullptr);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_COMPUTE_COST_H
