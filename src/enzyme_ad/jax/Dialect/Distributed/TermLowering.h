#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_TERM_LOWERING_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_TERM_LOWERING_H

// One term's per-device code and its cut at its collectives. Term pricing, the
// parts read off a lowering and the single-term test pass all build on these,
// so that what is priced is what is lowered.

#include "CostCache.h"
#include "GrammarRegistry.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"
#include "stablehlo/dialect/StablehloOps.h"

#include <variant>

namespace mlir::enzyme::distributed {

// Scratch IR holding one per-device emission: a module with a copy of the mesh,
// so that the axis values a collective names resolve, and a @kernel function
// whose body decodes the device coordinates and then holds what the emission
// built.
struct LoweredTerm {
  OwningOpRef<ModuleOp> module;
  PhysicalMeshOp meshCopy;
  func::FuncOp function;
  // The first op the emission built (the terminator when it built none). The
  // ops before it decode the device coordinates.
  Operation *firstEmitted;
  // The function's leading arguments are the local inputs. For a lowered term
  // (lowerTermPerDevice) one more argument follows: the hoisted partition id.
  unsigned numInputs;

  // The ops the emission built, in order, up to the terminator.
  iterator_range<Block::iterator> getEmittedOps();
};

// Emits `emit`'s per-device code on local inputs of `localInputTypes` into
// scratch IR, returning its outputs from @kernel. `emit` follows the emission
// rules of GrammarKindEntry::lower; builds with assertions check them after
// `emit` returns, all but the output types, which only lowerTermPerDevice
// knows.
// - `mesh` is the mesh the emission names (LoweringContext::mesh); the module
//   holds a copy of it.
// - `digits` are the mesh digits the device coordinates are decoded for.
// - `loc` is the location of every scratch op and error.
// - `emitDeviceIds` is LoweringContext::emitDeviceIds: true only for a
//   lowering that runs.
FailureOr<LoweredTerm> emitOnScratch(
    PhysicalMeshOp mesh, ArrayRef<MeshDigit> digits, TypeRange localInputTypes,
    Location loc,
    function_ref<FailureOr<SmallVector<Value>>(LoweringContext &, ValueRange)>
        emit,
    bool emitDeviceIds = false);

// Local code emitted in the same function as a term, before or after it: the
// glue of a term kernel. Sharing the function lets a LocalTile continue
// across the boundary, so a glue transpose composes with the term's own.
struct TermGlue {
  using Emit = function_ref<FailureOr<SmallVector<Value>>(LoweringContext &,
                                                          ValueRange)>;
  // The local types the function takes, which `before` reads.
  SmallVector<Type> inputTypes;
  // From the function's inputs to the term's local inputs.
  Emit before;
  // From the term's local outputs to the function's outputs.
  Emit after;
};

// Lowers `entry`'s base case of `op` at `assignment` into scratch IR:
// @kernel(local inputs..., partition id) -> local outputs, with the device
// coordinates decoded from the partition id argument, as hoistPartitionId
// leaves a lowered kernel.
// - `mesh` is the assignment's mesh.
// - With `glue`, the function takes `glue->inputTypes` and returns what
//   `glue->after` returns, the term emitted between the two.
// - `emitDeviceIds` is as for emitOnScratch.
// - Fails, with errors emitted, when `lower` or the glue does.
FailureOr<LoweredTerm>
lowerTermPerDevice(const GrammarKindEntry &entry, Operation *op,
                   const TermAssignment &assignment, PhysicalMeshOp mesh,
                   const TermGlue *glue = nullptr, bool emitDeviceIds = false);

// Where a value a piece reads, or a term output, comes from.
struct TermInputSource {
  unsigned index;
  bool operator==(const TermInputSource &other) const {
    return index == other.index;
  }
};
struct PartitionIdSource {
  bool operator==(const PartitionIdSource &) const { return true; }
};
struct PieceOutputSource {
  unsigned piece;
  unsigned result;
  bool operator==(const PieceOutputSource &other) const {
    return piece == other.piece && result == other.result;
  }
};
// A result of an op without operands (a constant, an iota) in
// TermPieces::source, which a reader clones rather than reads from a piece.
// Valid only while TermPieces::source lives.
struct CopiedOpSource {
  OpResult value;
  bool operator==(const CopiedOpSource &other) const {
    return value == other.value;
  }
};
using Source = std::variant<TermInputSource, PartitionIdSource,
                            PieceOutputSource, CopiedOpSource>;

// One piece of a cut term, with what it reads.
struct TermPiece {
  // Local StableHLO ops: a module holding @kernel from `reads` to the values
  // later pieces or the term's outputs read.
  struct Run {
    OwningOpRef<ModuleOp> kernel;
  };
  // A collective in TermPieces::source, and its one await, whose result is
  // the piece's one output. It reads its input object. The pointers, and the
  // axis operands and reduction bodies they lead to, are valid only while
  // TermPieces::source lives.
  struct Collective {
    DistributedCollectiveOp op;
    DistributedAwait await;
  };
  // A StableHLO communication op in TermPieces::source, which carries a
  // summary (LoweredCommunication.h). It reads its operands, and its results
  // are the piece's outputs. The pointer is valid only while
  // TermPieces::source lives.
  struct Communication {
    Operation *op;
  };
  std::variant<Run, Collective, Communication> content;
  // Where each value the piece reads comes from; for a run, in the order of
  // its kernel's arguments, the partition id last.
  SmallVector<Source> reads;
};

// A term cut at its cut points, its collectives and its communication ops: a
// graph of pieces, each reading term inputs, the partition id, earlier pieces'
// outputs or copied ops.
struct TermPieces {
  // The lowered term, which holds the cut points. Null for a term without
  // any, whose one run is the lowered function itself.
  OwningOpRef<ModuleOp> source;
  // Runs and cut points in emission order. A run holds part of the StableHLO
  // ops between two adjacent cut points, or before the first or after the
  // last (see cutAtCollectives); empty runs are left out.
  SmallVector<TermPiece> pieces;
  // Per term output, where it comes from.
  SmallVector<Source> outputs;
};

// Cuts `term` (from lowerTermPerDevice) at its cut points: its collectives
// and its communication ops (those carrying a summary, LoweredCommunication.h),
// each a piece of its own.
// - A term without cut points is one run: the lowered function, mesh copy
//   removed, reading every input and the partition id.
// - Otherwise ops nothing reads are erased first, since a run of their own
//   would cost a launch. Each other StableHLO op with operands goes in the
//   latest run its users allow, except that the ops which read no cut point's
//   result, all of them after the last cut point, go in a run of their own
//   ahead of the rest of the last run. That run doesn't wait on the last cut
//   point, so the rollout can overlap the two.
// - Ops without operands (constants, iotas) are copied into each run that
//   reads them, and a cut point or term output that reads one directly has a
//   CopiedOpSource.
//
// Pricing, lowering and the rollout's events all use this one cut, so that
// they see the same pieces.
TermPieces cutAtCollectives(LoweredTerm term);

// The transposes of `cut`'s run `piece` that term pricing prices free, assuming
// a backend fuses each into a neighbour. A transpose, looking through
// reshapes, is fused when
// - every use of its result is an elementwise op, or a run result that only
//   collectives and term outputs read (a communication op absorbs nothing);
//   or
// - its operand comes from an elementwise op that nothing else reads.
// Any other transpose stays priced, notably one between a collective or term
// input and a compute op (fft, sort, reduce_window, convolution, gather): it
// is the copy that lays out that op's operand.
//
// Assumptions, which XLA CPU bears out for some neighbours only:
// - A collective absorbs a transpose it reads. XLA folds one into an
//   all-to-all's packing copies; an all-gather, all-reduce or permute may not.
// - A term output absorbs one, since whatever reads it either fuses the
//   transpose or composes it with a transpose of its own. This under-prices
//   a term whose output nothing downstream absorbs: the program's last term,
//   or a consumer with no transpose of its own.
//
// Every term kernel is priced with the rule (KernelCostQuery::priceCut and
// priceTermKernel); glue and kernels that aren't terms pay for every op. The
// lowered program's kernels are annotated op by op, so their latencies
// exceed the priced ones by the fused transposes.
SmallVector<stablehlo::TransposeOp> getFusedTransposes(const TermPieces &cut,
                                                       unsigned piece);

// How a unit entry records what a piece reads (CostCache::UnitEntry::Piece),
// and how the lowered IR's reads are compared with it.
using RecordedRead = CostCache::UnitEntry::Piece::Read;

// `op`, an op without operands that pieces copy (a constant, an iota), printed
// without locations or result names.
std::string describeCopiedOp(Operation *op);

// `source` as a unit entry records it.
RecordedRead recordSource(const Source &source);

// `reads` as a mismatch message names them, comma separated.
std::string describeRecordedReads(ArrayRef<RecordedRead> reads);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_TERM_LOWERING_H
