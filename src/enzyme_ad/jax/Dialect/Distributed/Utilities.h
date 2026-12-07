#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_UTILITIES_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_UTILITIES_H

#include "Dialect.h"
#include "mlir/IR/IRMapping.h"
#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "src/enzyme_ad/jax/Utils.h"

#include "llvm/ADT/SetVector.h"

#include <memory>
#include <optional>

namespace mlir::enzyme::distributed {

using ::mlir::enzyme::axis::castTypedValue;
using ::mlir::enzyme::axis::castTypedValueList;
using ::mlir::enzyme::axis::TypedValueArrayRef;

template <typename T>
::llvm::SmallVector<T>
flattenNested(const ::llvm::SmallVector<::llvm::SmallVector<T>> &nested) {
  ::llvm::SmallVector<T> flat;
  for (const auto &inner : nested) {
    flat.append(inner.begin(), inner.end());
  }
  return flat;
}

// Walks parent operations and checks each symbol table scope for a flat symbol.
::mlir::Operation *
lookupSymbolInEnclosingScopes(::mlir::Operation *from,
                              ::mlir::FlatSymbolRefAttr symRef);

// The first axis, in order of id stride, at which `physicalAxes` stop
// numbering their devices densely: its position in `physicalAxes` and the id
// stride a dense numbering would give it.
struct DenseNumberingFault {
  size_t axisIndex;
  uint64_t expectedIdStride;
};

// Where `physicalAxes` fail to number their devices densely as 0..count-1, if
// anywhere.
//
// The numbering is dense when, in order of id stride, each axis's id stride is
// the product of the extents of the axes before it; this holds exactly when
// every id in 0..count-1 names one device.
// - Extent-1 axes hold no digit and don't count.
// - Axes of equal id stride are walked in declaration order, so of two that
//   share an id stride the later one is the fault.
// - The product of the extents must fit in 64 bits; the PhysicalMesh verifier
//   bounds it before calling this.
std::optional<DenseNumberingFault>
findDenseNumberingFault(::llvm::ArrayRef<PhysicalCommAxisType> physicalAxes);

// Whether `physicalAxes` number their devices densely
// (findDenseNumberingFault). The PhysicalMesh verifier requires it.
bool numbersDevicesDensely(::llvm::ArrayRef<PhysicalCommAxisType> physicalAxes);

// The number of devices on `physicalAxes`. Device-id arithmetic (explicit
// replica groups, permute pairs, HloSharding device lists) assumes dense
// numbering (numbersDevicesDensely), so this asserts it.
uint64_t
getDenseDeviceCount(::llvm::ArrayRef<PhysicalCommAxisType> physicalAxes);

// Emits, on `op`, the error for a dimension that lists a device-local factor
// major to a physical one. Such a layout gives each device strided elements,
// which neither a tiled HloSharding nor Shardy's contiguous tiling expresses.
::mlir::LogicalResult emitInterleavedLayoutError(::mlir::Operation *op);

// Detects, over the factors of one dimension listed major-first, a
// device-local factor major to a physical one. Factors of extent 1 hold no
// digit and don't count; replication factors are not reported to it.
class InterleavingScan {
public:
  void visitDeviceLocal(uint64_t extent) { afterDeviceLocal |= extent > 1; }
  void visitPhysical(uint64_t extent) {
    interleaved |= afterDeviceLocal && extent > 1;
  }
  bool isInterleaved() const { return interleaved; }

private:
  bool afterDeviceLocal = false;
  bool interleaved = false;
};

// Whether `op` is axis algebra: an axis-dialect op, GetPhysicalMeshAxes or
// ReplicationAxis. These are pure metadata, so one without uses can go.
bool isAxisAlgebraOp(::mlir::Operation *op);

// Erases the axis-algebra ops among `candidates` that have no uses. Erasing one
// can leave its operands' defining ops unused, so those are erased in turn.
// The order of `candidates` doesn't matter. Every candidate must not have been
// erased yet.
void eraseUnusedAxisOps(::llvm::ArrayRef<::mlir::Operation *> candidates);

// Whether `op` is local computation a base case may emit: a StableHLO op, or
// enzymexla.linalg.tridiagonal_solve, which the program keeps until
// lower-enzymexla-linalg and lower-enzymexla-lapack give it each backend's
// form (a library call or loops). Pricing, the cut into runs and kernels treat
// both alike.
bool isLocalComputeOp(::mlir::Operation *op);

// Ops that can move from an entry function's body into the global scope:
// StableHLO ops without regions or memory effects whose results don't depend on
// the device, so global scope computes the same global values. Partition and
// replica ids, collectives, custom calls and rng ops are never hoisted. The
// export hoists ops around the entry's boundary casts (DistributedToStablehlo).
bool isHoistable(::mlir::Operation *op);

// The hoistable ops at the top level of a block that a value is computed from.
struct HoistableSlice {
  // Hoistable ops with operands, in program order. They move to global scope.
  ::llvm::SmallVector<::mlir::Operation *> ops;
  // Hoistable ops without operands, in program order. They are cloned into
  // global scope, since per-device code may also read them.
  ::llvm::SmallVector<::mlir::Operation *> clonedOps;
  // The values outside the slice that it reads.
  ::llvm::SmallSetVector<::mlir::Value, 2> sources;
};

// The slice of the hoistable ops in `body` that `root` is computed from.
HoistableSlice getHoistableSlice(::mlir::Value root, ::mlir::Block &body);

// The name of the entry function, which is entered from outside the
// distributed program.
constexpr ::llvm::StringLiteral kEntryFunctionName = "main";

// The attribute on an entry argument naming the result that reuses its buffer,
// as JAX writes donate_argnums. XLA aliases the two only when their per-device
// shapes match.
constexpr ::llvm::StringLiteral kAliasingOutputAttrName = "tf.aliasing_output";

// Per result of `function`, the argument donated to it: the one whose
// kAliasingOutputAttrName names the result, if any. Fails, with an error
// emitted, where the attribute is not an integer naming a result, or two
// arguments name one result.
::mlir::FailureOr<::llvm::SmallVector<std::optional<unsigned>>>
getDonatedArguments(::mlir::FunctionOpInterface function);

// The one function argument that `slice` computes its root from, or null when
// it reads anything else or several arguments. This is how the export finds the
// argument a prologue starts from.
::mlir::BlockArgument getSoleArgumentSource(const HoistableSlice &slice);

// The ops downstream of a CastLocalToGlobal's `castOutput` that the export
// moves into global scope ahead of the entry's `yield`.
struct HoistableEpilogue {
  // The hoistable ops reached from the cast's output, in discovery order.
  ::llvm::SetVector<::mlir::Operation *> ops;
  // The uses by `yield` of values the walk reaches.
  ::llvm::SmallVector<::mlir::OpOperand *> returns;
  // Whether some reached value is used by anything else.
  bool escapes = false;
};
HoistableEpilogue getHoistableEpilogue(::mlir::Value castOutput,
                                       ::mlir::Operation *yield);

// Whether `op` is a boundary cast of the entry function. Such a cast sits at
// the top of the entry's body and is one of:
// - a CastGlobalToLocal whose input is an argument, or is computed from one
//   argument by hoistable ops;
// - a CastLocalToGlobal whose output reaches the entry's yield, directly or
//   through hoistable ops.
bool isEntryBoundaryCast(::mlir::Operation *op);

// How one tensor dimension's factors are reordered. The dimension is split into
// its factors, in the order `extents` lists, followed by a local remainder that
// stays the minor part. The factors then take the order `newPositions` gives.
struct DimReorder {
  // The tensor dimension.
  int64_t dim;
  // The factor extents, in source order.
  ::llvm::SmallVector<int64_t> extents;
  // The extent of the local remainder, which stays minor.
  int64_t remainder;
  // The new order: the source index of each factor, in the order it takes.
  ::llvm::SmallVector<int64_t> newPositions;
};

// Splits each reordered dimension of a tensor of type `type` into
// [factors..., remainder]. Returns the shape of that split view and the
// permutation that takes it to the reordered view. `forward` goes from the
// order `extents` lists to `newPositions`, and false goes back. Used by
// buildRelayout and by code that permutes constant data directly.
void computeRelayoutPermutation(::mlir::RankedTensorType type,
                                ::llvm::ArrayRef<DimReorder> reorders,
                                bool forward,
                                ::llvm::SmallVectorImpl<int64_t> &splitShape,
                                ::llvm::SmallVectorImpl<int64_t> &permutation);

// Reorders the factors of a tensor's dimensions: reshapes every reordered
// dimension into its factors, transposes them from the source order to the
// order of `newPositions` (or back when `forward` is false), and reshapes to
// the original type. It acts on the global tensor, so it implies no device
// placement.
::mlir::Value buildRelayout(::mlir::OpBuilder &builder, ::mlir::Location loc,
                            ::mlir::Value tensor,
                            ::llvm::ArrayRef<DimReorder> reorders,
                            bool forward);

// Finds the unique distributed physical mesh in the module.
::mlir::FailureOr<::mlir::enzyme::distributed::PhysicalMeshOp>
findUniquePhysicalMesh(::mlir::ModuleOp moduleOp);

// The module's only top-level PhysicalMesh (the program's mesh), for
// resolvePhysicalMesh. Null when the module has none or several.
PhysicalMeshOp getProgramMesh(::mlir::ModuleOp moduleOp);

// Builds a GetPhysicalMeshAxes exposing every axis of `physicalMesh`.
GetPhysicalMeshAxesOp buildGetPhysicalMeshAxes(::mlir::OpBuilder &builder,
                                               ::mlir::Location loc,
                                               PhysicalMeshOp physicalMesh);

// The prime factors of `extent` with multiplicity, in nondecreasing order
// (empty for 1).
::llvm::SmallVector<uint64_t> getPrimeFactors(uint64_t extent);

// The strides of the prime digits of an axis of `extent`, one per entry of
// getPrimeFactors(extent) and major first. These are the axis's finest
// digits: the cost model prices every coarser digit as a run of them.
::llvm::SmallVector<uint64_t> getPrimeDigitStrides(uint64_t extent);

// The distinct primes dividing the extents of `physicalMesh`'s axes, in
// increasing order: the mesh atoms a binding can put on a tensor digit.
::llvm::SmallVector<uint64_t> getMeshPrimes(PhysicalMeshOp physicalMesh);

template <typename OpTy>
::mlir::FailureOr<OpTy> resolveSymbolOpFromAttr(::mlir::Operation *from,
                                                ::mlir::Attribute opAttr) {
  auto symRef = ::mlir::dyn_cast_or_null<::mlir::FlatSymbolRefAttr>(opAttr);
  if (!symRef) {
    return ::mlir::failure();
  }

  if (auto *op = lookupSymbolInEnclosingScopes(from, symRef)) {
    if (auto typedOp = llvm::dyn_cast<OpTy>(op)) {
      return typedOp;
    }
    return ::mlir::failure();
  }

  return ::mlir::failure();
}

// The PhysicalMesh `symbol` names from `from`, with the same result as
// resolveSymbolOpFromAttr.
//
// `programMesh` (from getProgramMesh, or null) is a shortcut for callers
// resolving many ops of one program: a symbol naming it, from its own module's
// scope, resolves to it without a symbol-table scan. Any other symbol, such as
// a chunk mesh's in a kernel's lowering module, and a null `programMesh` use
// the full lookup.
::mlir::FailureOr<PhysicalMeshOp>
resolvePhysicalMesh(::mlir::Operation *from, ::mlir::FlatSymbolRefAttr symbol,
                    PhysicalMeshOp programMesh);

// Creates a new range with all replication axes removed from the input range.
::llvm::SmallVector<TypedValue<::mlir::enzyme::axis::AxisFactorType>>
filterOutReplicationFactors(
    TypedValueArrayRef<::mlir::enzyme::axis::AxisFactorType> factors);

// An op's sharding rule in Shardy's form, with the kind of reduction its
// reduction factors perform. The rule is a custom rule on the op, else the one
// its lowering-only base case builds, else Shardy's. Ops none of these covers
// get a synthetic rule.
struct OpShardingRuleAndReductionKind {
  OpShardingRuleAndReductionKind() = default;
  OpShardingRuleAndReductionKind(
      ::mlir::sdy::OpShardingRuleAttr rule,
      ::mlir::stablehlo::ReduceOpKind reductionKind,
      std::shared_ptr<::mlir::Region> reductionBody = nullptr)
      : rule(rule), reductionKind(reductionKind),
        reductionBody(std::move(reductionBody)) {}

  ::mlir::sdy::OpShardingRuleAttr rule;
  ::mlir::stablehlo::ReduceOpKind reductionKind =
      ::mlir::stablehlo::ReduceOpKind::Add;
  // The factors of `rule` that the op's lowering-only base case reduces over
  // itself (GrammarKindEntry::terminalFactors), which `rule` lists as
  // pass-through and recognize() describes as CustomTerminal.
  ::llvm::SmallVector<int64_t> terminalFactors;

  ::mlir::Region *getReductionBody(::mlir::Type elementType) const;

private:
  mutable std::shared_ptr<::mlir::Region> reductionBody;
};

OpShardingRuleAndReductionKind
getOrSynthesizeOpShardingRule(::mlir::Operation *op);

// A region holding a block that combines two scalar tensors of `elementType`
// by `kind`, as a collective's reduction body; null for an unknown kind.
std::shared_ptr<::mlir::Region>
buildReductionBody(::mlir::stablehlo::ReduceOpKind kind,
                   ::mlir::Type elementType);

// Whether `op`'s rule has terminal factors, which its base case reduces over
// itself by communicating (OpShardingRuleAndReductionKind::terminalFactors).
bool hasTerminalFactors(::mlir::Operation *op);

// Custom-call target of a user-placed reshard point:
//
//   %y = stablehlo.custom_call @enzymexla_reshard_point(%x)
//        {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, k]) {...},
//                                                   custom>}
//
// Numerically an identity on its single tensor operand, it marks a place
// where a resharding collective may sit. Its Shardy rule states which
// dimensions it breaks:
//   - a dimension whose operand and result factors differ (j vs. k above) is
//     broken: its two sides get independent logical axes, so a collective can
//     change that dimension's sharding here;
//   - a dimension sharing one factor (i) passes its sharding through.
// Keeping the tags in the rule alone means Shardy propagation and our axis
// analysis read the same source of truth. The rule must be marked `custom`,
// or Shardy's propagation pipeline drops it on export.
inline constexpr ::llvm::StringLiteral kReshardPointTarget =
    "enzymexla_reshard_point";

bool isReshardPoint(::mlir::Operation *op);

// Builds a reshard point on `input` (a statically shaped tensor) that breaks
// the dimensions set in `brokenDims` (one entry per dimension) and passes the
// others through.
::mlir::Value buildReshardPoint(::mlir::OpBuilder &builder,
                                ::mlir::Location loc, ::mlir::Value input,
                                ::llvm::ArrayRef<bool> brokenDims);

// Builds a reshard point on `input` (a statically shaped tensor) that breaks
// every dimension.
::mlir::Value buildReshardPointBreakingEveryDimension(
    ::mlir::OpBuilder &builder, ::mlir::Location loc, ::mlir::Value input);

// Per dimension of `op`'s tensor, whether the reshard point breaks it. Emits
// an error and fails when the op is malformed, since it comes straight from
// a user frontend and nothing upstream checks its shape.
::mlir::FailureOr<::llvm::SmallVector<bool>>
getReshardPointBrokenDims(::mlir::Operation *op);

struct CollectiveAndAwait {
  ::mlir::enzyme::distributed::DistributedCollectiveOp collective;
  ::mlir::enzyme::distributed::DistributedAwait await;
};

CollectiveAndAwait
createCollectiveAndAwait(::mlir::OpBuilder &builder, ::mlir::Location loc,
                         ::mlir::Value inputObject, ::mlir::Value inputMesh,
                         ::mlir::Value outputMesh,
                         ::mlir::ValueRange reductionGroups,
                         ::mlir::Value mapping, ::mlir::Type outputType);

// A kernel is "trivially local" if it has no sharding attributes- aka,
// it has been lowered into its single-device form.
bool isTriviallyLocalKernel(DistributedKernelOp kernelOp);

// A sharding attribute declaring no axis assigned to any dimension
IndexedTensorShardingAttr buildEmptyShardingForType(::mlir::MLIRContext *ctx,
                                                    ::mlir::Type type);

// The values of `block` that `op` reads: its operands and its nested ops'
// operands that are arguments of `block` or results of ops in it. A nested op
// may capture such a value implicitly, so it is as much a dependency as a
// direct operand (as in mlir::sortTopologically). The op's own operands come
// first; a value may be listed more than once.
::llvm::SmallVector<::mlir::Value> blockValuesReadBy(::mlir::Operation *op,
                                                     ::mlir::Block &block);

// The ops of `block` that read a result of `op`, directly or from a nested op:
// the inverse of blockValuesReadBy. They are in the order of the results' use
// lists, listed once per use.
::llvm::SmallVector<::mlir::Operation *> blockReadersOf(::mlir::Operation *op,
                                                        ::mlir::Block &block);

// Makes `value` available to the ops that `builder` is about to clone with
// `mapping`, when it is defined outside the region being cloned: clones its
// defining op, recursively, before the insertion point and records the clone in
// `mapping`. A value already in `mapping` is left alone. Captures are expected
// to be side-effect-free ops such as constants. Fails, with an error emitted on
// `errorAnchor`, for a value with no defining op (an outer block argument).
//
// Recursion over defining ops, rather than a region-ancestor utility, is what
// makes this work when the clone target is a disconnected module: a check
// relying on the two sharing a region tree would vacuously find no capture.
::mlir::LogicalResult cloneCapturedDefinition(::mlir::OpBuilder &builder,
                                              ::mlir::IRMapping &mapping,
                                              ::mlir::Value value,
                                              ::mlir::Operation *errorAnchor);

// Makes `module`, which holds ops cut from a larger program, self-contained:
// copies into it the symbols that `roots` name, such as a composite's
// decomposition, a custom_call's called_computations or a mesh, and then the
// symbols those copies name. Names are resolved in the nearest symbol table of
// `source`, an op of the program.
//
// Every name in `roots` means the program's symbol, never one `module` holds
// already, such as a generated @kernel or @main. A copy whose name is taken is
// renamed, and the references to it in `roots` and in the copies follow.
void copyReferencedSymbols(::mlir::ModuleOp module,
                           ::mlir::ArrayRef<::mlir::Operation *> roots,
                           ::mlir::Operation *source);

// Builds a standalone module containing one func.func ("kernel") whose
// signature and body mirror kernelOp's body block: argument types from the
// block's own arguments, result types from its DistributedYield operands,
// and each body op cloned in verbatim (attributes included) so per-op
// metadata like distributed.argument_shardings/output_shardings survives
// unchanged. kernelOp itself is left untouched. Two stages need exactly this
// kernel-body-as-a-function view for different reasons: the per-device
// lowering hands it to Shardy after layering on sdy sharding attributes, while
// AnnotateKernelLatency hands it to a cost backend as-is and
// must NOT expect or add any sharding attributes of its own. The shape of the
// module is shared here and each caller only adds what's specific to its own
// destination.
//
// A kernel body need not be isolated from above (e.g. CSE can common up a
// constant used by several sibling kernels and hoist the single copy just
// outside all of them), so any such captured value is pulled in by cloning
// its defining op, recursively, making the returned module self-contained.
// Fails (with a diagnostic already emitted on kernelOp) if a capture has no
// defining op to clone, which happens for an outer block argument and should
// not occur for a well-formed kernel body.
//
// With copySymbols, the module also holds copies of the symbols the body
// names (copyReferencedSymbols), so it verifies on its own. Without it the
// body's references name the program's symbols: Shardy's passes expect a
// module whose only function is the entry, or one with a @main.
//
// On success the caller owns the returned module and is responsible for
// erasing it.
::mlir::FailureOr<::mlir::ModuleOp>
buildKernelBodyModule(DistributedKernelOp kernelOp, bool copySymbols = true);

// The inverse of buildKernelBodyModule: splices a rewritten kernel module
// back into kernelOp. patchedModule is expected to follow the same "kernel"
// ABI buildKernelBodyModule produces (a func.func named "kernel" with the
// same signature) but with its body rewritten, plus any number of sibling
// func.func's the rewritten body calls into. Concretely:
//   1. kernelOp's region is replaced with "kernel"'s body: the patched
//      function's own block arguments are remapped 1:1 (by position) onto
//      kernelOp's existing block arguments, and its func.return becomes a
//      DistributedYieldOp with the same (remapped) operands.
//   2. Every other top-level function in patchedModule is copied into the
//      module containing kernelOp, as a new top-level sibling, except one
//      equal to the containing module's function of its name, such as a copy
//      buildKernelBodyModule made: it binds to that function instead, unless
//      it names a sibling that is copied.
//
// Since a rewriter names its helper functions the same way for every kernel
// it rewrites, splicing more than one kernel into the same module collides on
// those names; each sibling is inserted through the containing module's
// SymbolTable, which renames on conflict, and every reference to it within
// the body spliced in step 1 and within the inserted siblings is rewritten to
// match. An unrelated pre-existing symbol of the same name elsewhere in the
// module is never touched.
//
// patchedModule is untouched by this call (its functions are cloned, not
// moved) -- the caller still owns it and is responsible for erasing it.
//
// patchedModule is a boundary input that MLIR's own verifier does not shape-
// check against this ABI, so this validates it and fails cleanly (with a
// diagnostic already emitted on kernelOp) if there is no defined "kernel"
// function or its signature does not match kernelOp's body.
::mlir::LogicalResult spliceKernelBodyModule(DistributedKernelOp kernelOp,
                                             ::mlir::ModuleOp patchedModule);

// Transposes `value` so that result dimension i is its dimension
// permutation[i]; returns `value` itself for the identity permutation.
::mlir::Value transposeBy(::mlir::OpBuilder &builder, ::mlir::Location loc,
                          ::mlir::Value value,
                          ::llvm::ArrayRef<int64_t> permutation);

// Reshapes `value` to `shape`; returns `value` itself when it already has
// that shape.
::mlir::Value reshapeTo(::mlir::OpBuilder &builder, ::mlir::Location loc,
                        ::mlir::Value value, ::llvm::ArrayRef<int64_t> shape);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_UTILITIES_H
