#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_SHARDYLOGICALAXISANALYSIS_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_SHARDYLOGICALAXISANALYSIS_H

#include <cassert>
#include <cstdint>
#include <optional>

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Pass/AnalysisManager.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "src/enzyme_ad/jax/Dialect/Axis/IncrementalAxisConstraints.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationStrings.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/MainFunctionAnalysis.h"
#include "src/enzyme_ad/jax/Passes/Distributed/StringSelection.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir::enzyme::distributed {

// The callee's argument that operand `operandNumber` of `call` binds, and the
// value that result `resultNumber` of `call` takes from the callee's
// terminator.
BlockArgument getCalleeArgument(CallOpInterface call, unsigned operandNumber);
Value getCalleeReturnedValue(CallOpInterface call, unsigned resultNumber);

/**
 * Attempts to find a basis of logical axes where no operands / values
 * use the same logical partitioning axis unless there is a true dependency
 * between them- either directly (eventual producer sharding --> consumer
 * sharding) relation or indirectly (i.e. both eventually are consumed by an op
 * that shards both inputs along an axis). Respects any existing reshardings
 * rules that "break" a propagation dependency.
 *
 * The analysis covers the function it is constructed on plus every function
 * reachable from it through func.call. All of them share one symbol space, and
 * a call is transparent: its operand k is consumed with the callee's argument-k
 * symbols, and its result k is produced with the callee's return-operand-k
 * symbols. Every call site of one callee therefore unifies on the callee's
 * argument and result axes, so repeated structure factored into a function
 * contributes one set of degrees of freedom rather than one per call site.
 * The call graph must be acyclic (recursive calls are not supported).
 * A stablehlo.optimization_barrier is transparent too: each result takes its
 * operand's symbols, so the barrier moves nothing and keeps its values
 * together.
 *
 * Results in a mapping from the following IR items to logical axes:
 *  - ops to logical axes: for each op, provides logical axes for each of its
 * operator axes (see GrammarDescription).
 *  - op result to logical axes: the sharding that the producer op would have,
 * based on its own sharding. Maps tensor axes to partitioning axes.
 *  - op use / operand to logical axes: the sharding that the consuming op would
 * have, based on its own sharding. If this differs from the producer's
 * sharding, then a resharding is needed.
 *  - block args to logical axes: this will attempt to unify the logical axes of
 * the block args to the consumer partitioning. TBD: what happens when more than
 * one consumer has a different partitioning?
 */
class ShardyLogicalAxisAnalysis {
public:
  ShardyLogicalAxisAnalysis(Operation *sdy_func);
  ShardyLogicalAxisAnalysis() = default;

  bool isValid() const { return valid; }

  // Records on each op the choice this build selected for it, as
  // #distributed.sharding_choice, so that later builds replay it. The analysis
  // never edits IR itself; passes get theirs through withRecordedChoices. Ops
  // that carry a record already are left as they are.
  void writeChoices() const;

  // Whether `op`'s chosen string differs from the base string of its
  // refined key, which only happens for an operator derived under
  // kDeriveOperatorsAttr. False for an op without a record.
  bool choosesDerivedString(Operation *op) const;

  // The classes of an operator's chosen string, as the symbols they sit on.
  struct ChosenStringClasses {
    // Per class of the chosen string, the roots its pieces resolve to. Local
    // pieces belong to no class and are left out.
    llvm::SmallVector<llvm::SmallVector<axis::AxisSymbol>> classSymbols;
    // The chosen string's overlapping class pairs.
    llvm::SmallVector<CanonicalString::Overlap> overlaps;
  };
  // The classes of `op`'s chosen string, which say which of its symbols may
  // not share a mesh factor. The roots are those getTensorPartitionDims
  // reports for the op's tensors. Returns nullopt for an op without a record. A
  // peeled axis (one outside the string's key) is in no class.
  std::optional<ChosenStringClasses> getChosenStringClasses(Operation *op);

  using SymbolsPerPartitioningAxis =
      llvm::SmallVector<llvm::SmallVector<axis::AxisSymbol>>;
  using TensorAxesToPartitionAxes =
      llvm::SmallVector<llvm::SmallVector<axis::AxisSymbol>>;
  using BlockArgumentToPartitionAxes =
      llvm::DenseMap<BlockArgument, TensorAxesToPartitionAxes>;

  /**
   * Returns the set of symbols we have assigned to each operator axis of the
   * op. Within an axis, symbols are given majormost first.
   */
  SymbolsPerPartitioningAxis getPartitioningAxes(Operation *op);
  /**
   * Returns the set of dimensions that each tensor axis is
   * sharded over, from the perspective of the producer.
   * (This will not match the consumer only in cases needing
   * a reshard or collective)
   */
  std::optional<TensorAxesToPartitionAxes>
  getTensorPartitionDims(OpResult result);
  /**
   * Returns the set of dimensions that each tensor axis is
   * sharded over, from the perspective of the consumer.
   * (This will not match the producer only in cases needing
   * a reshard or collective)
   */
  std::optional<TensorAxesToPartitionAxes>
  getTensorPartitionDims(OpOperand &use);
  std::optional<TensorAxesToPartitionAxes>
  getTensorPartitionDims(BlockArgument arg);
  // The producer's view of a value: a block argument's own axes, or an op
  // result's as its producer sees them.
  std::optional<TensorAxesToPartitionAxes>
  getProducerTensorPartitionDims(Value value);
  // Associates a resolved logical axis with its canonical serialized factor.
  // Distinct factors may not be assigned to the same resolved logical axis,
  // unless they are equivalent or the axis is local and both are device-local.
  LogicalResult assignLogicalAxis(axis::AxisSymbol symbol, Value factor);
  // Whether `lhs` and `rhs` may both anchor the resolved logical axis `symbol`.
  bool areCompatibleAnchors(axis::AxisSymbol symbol, Value lhs, Value rhs);
  // Returns the factor previously assigned to a resolved logical axis.
  Value getLogicalAxis(axis::AxisSymbol symbol) const;
  // Debug check of the choose-then-merge safety condition, run once the
  // analysis is built. Every operator's chosen string must admit the final
  // state of the operator's own symbols. This holds by construction, since
  // every step after the choice only adds constraints, so a failure is a bug
  // and gets an error. An operator whose choice admitted less than the state
  // it saw at its visit (OperatorChoice::tightens) gets a remark.
  //
  // The test is the sufficient `dominates(chosen, state)` for the one chosen
  // string; coverage by the union of the operator's frontier strings is not
  // checked. Fails if any operator gets an error.
  LogicalResult verifyCoverage();
  // Debug report of every break the analysis leaves: each stretch of a
  // tensor dimension whose producer and consumer digits stay distinct, one
  // line per stretch under a header naming the analyzed function.
  //
  // Breaks are read off the final solution:
  // - Edge: the stretches a meet of the edge's two sides would still find in
  //   conflict, with that conflict as the reason.
  // - Reshard point: the dimensions whose two sides got their own symbols and
  //   were not joined by a later merge.
  //
  // Walks the analyzed IR, so it must run before any rewrite.
  void printBreakReport(llvm::raw_ostream &os);
  // Redirects analysis bookkeeping from one op to another after a rewrite.
  void markRewrite(Operation *from, Operation *to);

  // The analyzed function-like ops: sdy_func first, then its transitive
  // callees.
  llvm::ArrayRef<Operation *> getAnalyzedFunctions() const {
    return analyzedFuncs;
  }
  /**
   * Returns the set of symbols that an op result
   * needs to be reduced over to produce the correct
   * global result.
   */
  llvm::SmallVector<axis::AxisSymbol> getReductionAxes(OpResult result);
  // Whether a symbol is materialized as a device-local axis, so it never needs
  // communication: one of its resolved roots is local (see
  // IncrementalAxisConstraints::localize).
  bool isUnshardable(axis::AxisSymbol symbol);
  /**
   * Returns a copy of a tensor's per-dimension partitioning-axis lists with
   * every unshardable symbol dropped. Unshardable symbols stay in the axes a
   * tensor is materialized with, as device-local axes, so this is only for
   * deciding whether communication is needed: unshardable axes never need a
   * collective, so they must not count as a sharding conflict or a reduction.
   */
  TensorAxesToPartitionAxes
  excludeUnshardable(const TensorAxesToPartitionAxes &axes);
  // Flat-list overload for callers like getReductionAxes's result that
  // aren't shaped per-dimension.
  llvm::SmallVector<axis::AxisSymbol>
  excludeUnshardable(llvm::ArrayRef<axis::AxisSymbol> symbols);

private:
  using DimToSymbol = llvm::SmallVector<axis::AxisSymbol, 4>;

  // The outcome of choosing an operator's string.
  struct OperatorChoice {
    // The op's description, its axes refined by the incoming digits when the
    // op's string was derived.
    GrammarDescription description;
    // Where each axis of `description` went in the key of the chosen string.
    llvm::SmallVector<KeyAxisRef> axisMap;
    // The chosen string, on key axes.
    CanonicalString chosen;
    // Whether `chosen` admits less than the incoming state at its visit: its
    // settled neighbours' constraints projected onto its key axes.
    bool tightens;
    // The choice as writeChoices records it on the op: set for a string
    // selected from a frontier, null when the choice was read from the op or
    // is the base string.
    ShardingChoiceAttr record;
  };
  // What the analysis knows about one describable op: its choice, and the
  // symbols the chosen string was instantiated on. The symbols of an op, and
  // of each tensor it touches, are all read from here.
  struct OperatorRecord {
    OperatorChoice choice;
    // Per operator axis of the choice's description, its symbols major-first.
    // Empty for an extent-1 axis, which a string has no piece for.
    llvm::SmallVector<llvm::SmallVector<axis::AxisSymbol>> axisSymbols;
  };
  // Build-time state of the choose-then-merge propagation (see propagate).
  struct PropagationEdge;
  struct PropagationState;
  llvm::DenseMap<Operation *, OperatorRecord> records;
  BlockArgumentToPartitionAxes argToPartitioningAxes;
  // Input (LHS) and result (RHS) symbols of each reshard point, one per
  // dimension. A dimension the point breaks gets distinct symbols on its two
  // sides; any other shares one.
  llvm::DenseMap<Operation *, DimToSymbol> reshardLHSSymbols;
  llvm::DenseMap<Operation *, DimToSymbol> reshardRHSSymbols;
  // Per optimization barrier of an analyzed function, per operand, the axes
  // its operand had when the analysis ended (see snapshotBarrierAxes).
  llvm::DenseMap<Operation *,
                 llvm::SmallVector<std::optional<TensorAxesToPartitionAxes>>>
      barrierAxes;
  // Explicit view casts assign logical axes to serialized SSA factors.
  // These maps must agree after all symbol factoring and unification.
  llvm::DenseMap<Value, axis::AxisSymbol> factorToLogicalAxis;
  llvm::MapVector<axis::AxisSymbol, Value> logicalAxisToFactor;
  axis::IncrementalAxisConstraints axisConstraints;
  Operation *sdy_func = nullptr;
  bool valid = true;
  // Whether operator strings come from derivation frontiers (see
  // kDeriveOperatorsAttr).
  bool deriveOperators = false;
  // The primes of the module's PhysicalMesh, against which selection prices
  // breaks (see potential in StringSelection.h).
  llvm::SmallVector<uint64_t> meshPrimes;

#ifndef NDEBUG
  // getReductionAxes's debug-only informational remark, emitted only once: an
  // unrolled model repeats the same local-axis classification across many ops,
  // and a single remark says everything the per-occurrence spam would.
  bool emittedLocalAxisRemark = false;
#endif

  // Functions whose bodies participate in the analysis: sdy_func first, then
  // its transitive callees.
  llvm::SmallVector<Operation *> analyzedFuncs;
  void collectAnalyzedFunctions();
  // Instantiates the choice's string on fresh symbols and records them.
  void buildRecord(Operation *op, OperatorChoice choice);
  // Settles the pre-settled endpoints of `func` (arguments, reshards, casts,
  // anchors) and describes its other ops in `state`, whose records are built
  // when the op is visited.
  void buildInitialSymbolsFor(Operation *func, PropagationState &state);
  // The symbol anchored to a frozen SSA axis factor, created on first use.
  std::optional<axis::AxisSymbol>
  getOrCreateSymbolForFactor(mlir::TypedValue<axis::AxisFactorType> factor);
  // The frozen axes an argument starts from, if any: a converted function's
  // argument takes them from the function's sharding metadata, and an
  // unconverted function's argument whose only use is an AnchorPartitioning
  // takes them from that anchor. Empty for any other argument.
  std::optional<TensorAxesToPartitionAxes>
  getFrozenArgumentAxes(Operation *func, mlir::BlockArgument arg);
  // Builds every described op's record and merges every edge, visiting
  // operators heaviest first (see the definition).
  void propagate(PropagationState &state);
  // The described ops in visit order (see propagate), and the call counts
  // that weight them.
  llvm::SmallVector<Operation *> getVisitOrder(const PropagationState &state);
  llvm::DenseMap<Operation *, uint64_t> getCallCounts();
  void visitOperator(PropagationState &state, Operation *op);
  // The ready edges' neighbour tensors of `op`, in edge order.
  llvm::SmallVector<NeighbourTensor>
  getNeighbourTensors(const PropagationState &state,
                      llvm::ArrayRef<unsigned> edgeIndices, Operation *op);
  // Chooses the string `op` is instantiated from, by one of three paths: the
  // base string (a kind without rules, or without `derive-operators`), the
  // choice recorded on the op (replayChoice), or a selection from the op's
  // derivation frontier (selectChoice). Fails, after a diagnostic, with
  // `valid` cleared.
  std::optional<OperatorChoice>
  chooseString(PropagationState &state, Operation *op,
               llvm::ArrayRef<NeighbourTensor> neighbours);
  // The choice of `chosen` on `description`, whose `tightens` is read off the
  // neighbours' state `incoming` on the key's axes.
  static OperatorChoice makeChoice(GrammarDescription description,
                                   llvm::SmallVector<KeyAxisRef> axisMap,
                                   CanonicalString chosen,
                                   const CanonicalString &incoming,
                                   ShardingChoiceAttr record);
  OperatorChoice baseChoice(const GrammarDescription &description,
                            llvm::ArrayRef<NeighbourTensor> neighbours);
  // The recorded choice, with no selection. The description is refined to the
  // recorded extents instead of by the neighbours.
  std::optional<OperatorChoice>
  replayChoice(Operation *op, const GrammarDescription &description,
               ShardingChoiceAttr recorded,
               llvm::ArrayRef<NeighbourTensor> neighbours);
  // The description refined by its neighbours' digits, its key's frontier
  // derived, and selectString's pick from it.
  std::optional<OperatorChoice>
  selectChoice(Operation *op, const GrammarDescription &description,
               llvm::ArrayRef<NeighbourTensor> neighbours);
  void mergeEdge(PropagationEdge &edge);
  // The operator whose record a produced value reads, looking through calls to
  // the callee's returned value and through barriers to their operand,
  // together with that value. The operator is null when the value is settled
  // up front (a block argument, a reshard, a cast or an anchor). Empty when
  // the value has no mapping.
  std::optional<std::pair<Operation *, Value>>
  resolveProducer(Value value, const PropagationState &state);
  // The same for a use: the consuming operator, null when settled up front
  // (including the callee's argument for a call), empty without a mapping.
  std::optional<Operation *> resolveConsumer(OpOperand &use,
                                             const PropagationState &state);
  // Anchors the reduced symbols of each materialized reduction to the factors
  // its collective reduces over (see the definition).
  void anchorReductionCollectives();
  void validateLogicalAxisAssignments();
  // Records each barrier's operand axes, so a barrier's mapping no longer
  // depends on what produces its operands once clustering rewires them.
  void snapshotBarrierAxes();
  // Internal implementation for either a producer (lhs) or consumer (rhs) of a
  // tensor. The generic-op overload below dispatches to these, for an operator
  // record and for a reshard point, depending on the op.
  TensorAxesToPartitionAxes getTensorPartitionDims(const OperatorRecord &record,
                                                   bool isLHS, int valueIdx);
  std::optional<TensorAxesToPartitionAxes>
  getReshardPointPartitionDims(Operation *reshard, bool isLHS);
  // Mapping for a view cast or anchor `op`, read from its explicit
  // partitioning_axes operands.
  std::optional<TensorAxesToPartitionAxes>
  getTensorPartitionDimsFromPartitioningAxes(Operation *op);
  std::optional<TensorAxesToPartitionAxes>
  getTensorPartitionDims(Operation *op, bool isLHS, int valueIdx);
  // Callee-side view of a func.call: the argument (consumer) or return operand
  // (producer) whose symbols the call boundary shares.
  std::optional<TensorAxesToPartitionAxes>
  getTensorPartitionDimsForCall(CallOpInterface call, bool isLHS, int valueIdx);
};

// Module-scoped wrapper that materializes ShardyLogicalAxisAnalysis for
// func.func @main when available. Essentially a wrapper allowing
// for getAnalysis<>() to be called on a module.
class MainFunctionShardyLogicalAxisAnalysis {
public:
  MainFunctionShardyLogicalAxisAnalysis(ModuleOp module,
                                        AnalysisManager &analysisManager);

  bool isValid() const { return valid; }

  ShardyLogicalAxisAnalysis &getAnalysis() {
    assert(isValid() && "main function axis analysis unavailable");
    return *analysis;
  }
  const ShardyLogicalAxisAnalysis &getAnalysis() const {
    assert(isValid() && "main function axis analysis unavailable");
    return *analysis;
  }

private:
  bool valid = true;
  ShardyLogicalAxisAnalysis *analysis = nullptr;
};

// Records the choices the analysis selected (see
// ShardyLogicalAxisAnalysis::writeChoices) and returns it. A pass wraps its
// getAnalysis<MainFunctionShardyLogicalAxisAnalysis>() in this, so that the
// next analysis build replays what this one chose. The analyses themselves
// stay read-only.
const MainFunctionShardyLogicalAxisAnalysis &
withRecordedChoices(const MainFunctionShardyLogicalAxisAnalysis &mainAnalysis);

// Shared debug-dump helpers, usable from any pass in the distributed
// pipeline. Both walk `block` linearly (no recursion into nested regions)
// and print even when the analysis or surrounding IR is only partially
// valid, since their whole purpose is diagnosing broken invariants.
//
// Prints, for every block argument and op result in `block`, its producer-side
// logical partitioning axes as one bracketed list per tensor dimension, e.g.
// `%val : [%ax1, %ax2] [%ax3] [%ax4]`. Values with no tracked sharding (e.g.
// non-tensor values) are skipped.
void dumpValueAxes(llvm::raw_ostream &os, Block *block,
                   ShardyLogicalAxisAnalysis &axisAnalysis);

// Prints, for every op in `block`, the symbols of its operator axes as one
// bracketed list per axis, e.g. `some.op : [%ax1] [%ax2, %ax3]`.
void dumpOperationAxes(llvm::raw_ostream &os, Block *block,
                       ShardyLogicalAxisAnalysis &axisAnalysis);

// The per-device type of a global tensor: each dimension divided by the
// product of its partitioning axes' extents.
mlir::RankedTensorType getLocalTensorType(
    mlir::RankedTensorType globalType,
    llvm::ArrayRef<llvm::SmallVector<axis::AxisSymbol>> partitioningAxes);

// Creates a new axis for `symbol` and returns it viewed as a factor: a
// DeviceLocalAxisOp if `axisAnalysis` says the symbol must never be sharded
// across the mesh, otherwise a LogicalMeshAxesOp. Device-local axes stay in a
// tensor's axes so every factor keeps its position within its dimension.
//
// Always creates a new op. Most callers want getOrCreateLogicalAxisFactor,
// which reuses existing factors.
mlir::TypedValue<mlir::enzyme::axis::AxisFactorType>
createLogicalAxisFactor(axis::AxisSymbol symbol,
                        ShardyLogicalAxisAnalysis &axisAnalysis,
                        mlir::OpBuilder &builder, mlir::Location loc);

// Returns the one axis factor for `symbol`, creating it on first request.
// `symbolToFactor` is the caller's cache and is updated on a miss. The factor
// is the SSA value an anchor bound the symbol to in `axisAnalysis` if there is
// one, otherwise a new factor from createLogicalAxisFactor.
mlir::TypedValue<mlir::enzyme::axis::AxisFactorType>
getOrCreateLogicalAxisFactor(
    axis::AxisSymbol symbol, ShardyLogicalAxisAnalysis &axisAnalysis,
    mlir::OpBuilder &builder, mlir::Location loc,
    llvm::DenseMap<axis::AxisSymbol,
                   mlir::TypedValue<mlir::enzyme::axis::AxisFactorType>>
        &symbolToFactor);

} // namespace mlir::enzyme::distributed

#endif
