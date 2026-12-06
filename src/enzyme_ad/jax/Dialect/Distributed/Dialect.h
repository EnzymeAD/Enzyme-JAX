#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_DIALECT_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_DIALECT_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Dialect/Quant/IR/QuantTypes.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Types.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/Base.h"

#include "shardy/dialect/sdy/ir/dialect.h"
#include "src/enzyme_ad/jax/Dialect/Axis/Dialect.h"

// Need to declare the TypedOpResult struct before including the generated
// interface declarations
namespace mlir::enzyme::distributed {
template <typename TypeTy> struct TypedOpResult {
  ::mlir::OpResult value;
  TypedOpResult(mlir::Value value) : value(llvm::cast<mlir::OpResult>(value)) {
    assert(isa<TypeTy>(value.getType()) && "value must have the correct type");
  }
  TypedOpResult(::mlir::OpResult value) : value(value) {
    assert(isa<TypeTy>(value.getType()) && "value must have the correct type");
  }
  operator mlir::OpResult() const { return value; }

  mlir::OpResult asOpResult() const { return value; }
};

// Defined in GrammarRegistry.h, which itself needs this header's attributes.
class GrammarRegistry;
// Defined in DerivationCache.h.
class DerivationCache;
// Defined in CostCache.h.
class CostCache;
// Defined in SetupStates.h.
class SetupStates;
} // namespace mlir::enzyme::distributed

// Include the dialect
#include "src/enzyme_ad/jax/Dialect/Distributed/DistributedDialect.h.inc"
// Traits
#include "Traits.h"
// Types
#define GET_TYPEDEF_CLASSES
#include "src/enzyme_ad/jax/Dialect/Distributed/DistributedTypes.h.inc"
// Attributes
#define GET_ATTRDEF_CLASSES
#include "src/enzyme_ad/jax/Dialect/Distributed/DistributedAttrDefs.h.inc"
// Interfaces
#include "src/enzyme_ad/jax/Dialect/Distributed/DistributedInterfaces.h.inc"
// Operations
#define GET_OP_CLASSES
#include "src/enzyme_ad/jax/Dialect/Distributed/DistributedOps.h.inc"

namespace mlir::enzyme::distributed {
// The module attribute holding the decimation threshold of every derivation
// tree rooted in the module (getDecimationThreshold): the most rule choices a
// tree's root may keep before the tree is derived at a coarser stride, a
// non-negative i64 that fits 32 bits. 0 never decimates, and so does a module
// without the attribute. Set by convert-main-to-distributed-function, so that
// propagation and every later pass, in any process, derive each root at the
// same stride.
inline constexpr llvm::StringLiteral kDecimationThresholdAttr =
    "distributed.decimation_threshold";
// The default of convert-main-to-distributed-function's threshold.
inline constexpr unsigned kDefaultDecimationThreshold = 256;
// The module attribute that makes the axis analysis take each operator's
// string from its derivation frontier instead of its base case. Set by
// convert-main-to-distributed-function.
inline constexpr llvm::StringLiteral kDeriveOperatorsAttr =
    "distributed.derive_operators";
// The module attribute that makes the axis analysis keep a local operator
// digit apart from the non-local digit it meets at an edge (see
// IncrementalAxisConstraints::setLocalEdgeBreaks). Set by
// convert-main-to-distributed-function.
inline constexpr llvm::StringLiteral kLocalEdgeBreaksAttr =
    "distributed.local_edge_breaks";
// The discardable op attribute holding a ShardingChoiceAttr.
inline constexpr llvm::StringLiteral kShardingChoiceAttrName =
    "distributed.sharding_choice";
// Discardable unit attribute marking a singleton DistributedKernelOp that holds
// an operator whose chosen string differs from its base string (a derived
// operator). Set by cluster-distributed-kernels.
inline constexpr llvm::StringLiteral kDerivationUnitAttrName =
    "distributed.derivation_unit";
// Discardable attribute on a derivation unit's or an optimization barrier's
// kernel listing the pairs of its partitioning-axis slots that may not share a
// physical mesh factor, as an array of 2-element i64 arrays [i, j] with i < j.
// A kernel without it conflicts on every pair of slots. Set by
// cluster-distributed-kernels, from the unit's chosen string and its tensors,
// or from the barrier's tensors alone. On a unit it lives only as long as the
// unit, since distributed-manifest-units erases units before any pass
// renumbers slots. On a barrier it is renumbered with the slots
// (refine-partitioning-slots) and dropped with them
// (drop-trivial-kernel-sharding).
inline constexpr llvm::StringLiteral kSlotConflictsAttrName =
    "distributed.slot_conflicts";
// Discardable attribute marking a kernel, or the Await of an edge collective,
// that distributed-manifest-units built from a derivation unit's plan, as
// array<i64: unit, term>: the unit's number and the index in its plan of the
// term the part stands for (a change edge's first relayout). The end edges
// stand for no term: the enter edge carries the plan's number of terms and the
// leave edge one more. The Await carries it because a Collective prints its
// attributes after its reduction bodies, where a collective without reductions
// doesn't parse them back. A manifest run numbers its units by their position
// among the module's units, after any unit an earlier run tagged.
inline constexpr llvm::StringLiteral kDerivationTermAttrName =
    "distributed.derivation_term";

// The place of a kernel, or of a collective (on its Await, as above), in its
// function body's order as distributed-search-strategies wrote it with
// tag-order; distributed-check-order checks that the lowering kept it.
inline constexpr llvm::StringLiteral kOrderAttrName = "distributed.order";

// Discardable unit attribute marking a stablehlo.optimization_barrier that
// distributed-schedule-exported-program wrote where its schedule waits for a
// collective, to tell it from the program's own barriers (jax.checkpoint's).
inline constexpr llvm::StringLiteral kScheduleWaitAttrName =
    "distributed.schedule_wait";
} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_DIALECT_H
