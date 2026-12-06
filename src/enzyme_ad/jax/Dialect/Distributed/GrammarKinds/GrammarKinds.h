// The built-in grammar kinds. Each kind has a file holding its signature,
// checks and recognizer, and its base case where it has one; a kind's rules
// may have a file of their own (DftRules.cpp). Builtin.cpp registers them all.

#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_GRAMMARKINDS_GRAMMARKINDS_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_GRAMMARKINDS_GRAMMARKINDS_H

#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"

#include "llvm/ADT/BitVector.h"

namespace mlir::enzyme::distributed {

// Registers the kinds, recognizers and rules the distributed compiler itself
// defines.
void registerBuiltinGrammarEntries(GrammarRegistry &registry);

// Registers the `dft` kind, the recognizer of complex FFT and IFFT ops as
// `dft`, and the rules on it (Dft.cpp).
void registerDftKind(GrammarRegistry &registry);

// Registers the rules on `dft`; the kind must be registered (DftRules.cpp).
void registerDftRules(GrammarRegistry &registry);

// Registers the `twiddle` kind (Twiddle.cpp).
void registerTwiddleKind(GrammarRegistry &registry);

// Registers the bitonic sort family, `sort`, `merge_bitonic` and `srt_swap`,
// and the rules on them (Sort.cpp).
void registerSortKinds(GrammarRegistry &registry);

// Registers the bitonic rules; the sort family must be registered
// (SortRules.cpp).
void registerSortRules(GrammarRegistry &registry);

// The params of the sort family (Sort.cpp): the number of flip dimensions
// after the ordered one, whether the base direction is descending, and the
// params with those values, null when both are the defaults so that equal
// operators have equal params.
int64_t getSortFlipCount(DictionaryAttr params);
bool isSortDescending(DictionaryAttr params);
DictionaryAttr getSortParams(MLIRContext *context, bool descending,
                             int64_t flipCount);

// Registers the `stencil` kind and its `tblock` rule (Stencil.cpp).
void registerStencilKind(GrammarRegistry &registry);

// The params of a stencil of `radius` applied `steps` times (Stencil.cpp).
DictionaryAttr getStencilParams(MLIRContext *context, int64_t radius,
                                int64_t steps);

// Whether a stencil computes on elements of `element` type (Stencil.cpp).
bool isStencilElementType(Type element);

// Registers the `rotate` kind, a cyclic shift along one dimension
// (Rotate.cpp).
void registerRotateKind(GrammarRegistry &registry);

// The params of a rotate by `amount` along `dimension` (Rotate.cpp).
DictionaryAttr getRotateParams(MLIRContext *context, int64_t amount,
                               int64_t dimension);

// Registers the scan family, `scan`, `scan_total` and `scan_combine`, and
// the scan `block` rule (Scan.cpp).
void registerScanKinds(GrammarRegistry &registry);

// The params of the scan family over the add or affine monoid; `exclusive`
// applies to `scan` only (Scan.cpp).
DictionaryAttr getScanParams(MLIRContext *context, bool affine, bool exclusive);

// Whether the scan family computes on elements of `type` (Scan.cpp).
bool isScannable(Type type);

// Registers the `tridiagonal` kind, an unpivoted tridiagonal solve
// (Tridiagonal.cpp).
void registerTridiagonalKind(GrammarRegistry &registry);

// Registers the `relayout` kind (Relayout.cpp).
void registerRelayoutKind(GrammarRegistry &registry);

// Registers the per-device base case of `stablehlo.reshape` (Reshape.cpp). The
// search describes reshapes through their Shardy rule, not through this kind.
void registerReshapeKind(GrammarRegistry &registry);

// Registers the base cases of non-splat `stablehlo.constant` and
// `stablehlo.iota` with the per-device lowering only (Constant.cpp, Iota.cpp).
void registerConstantKind(GrammarRegistry &registry);
void registerIotaKind(GrammarRegistry &registry);

// Registers the per-device base case of `stablehlo.dynamic_slice`
// (DynamicSlice.cpp), which Shardy's lowering leaves at its global slice
// sizes.
void registerDynamicSliceKind(GrammarRegistry &registry);

// Registers the per-device base case of `stablehlo.slice` (Slice.cpp), which
// lowers a slice that reduces over the mesh digits holding a narrow sliced
// dimension: each device slices its own tile and masks what it doesn't own.
// Its sharding rule (GrammarKindEntry::shardingRule) offers those dimensions
// for holding.
void registerSliceKind(GrammarRegistry &registry);

// Registers the per-device base case of `stablehlo.gather` (Gather.cpp), which
// lowers a gather that holds an indexed collapsed dimension on the mesh, its
// terminal factor: over the digits the indices share it all-gathers the table,
// or the indices and reduce-scatters the result, whichever moves fewer bytes,
// and over the others it masks and all-reduces, reading each index's owning
// device from the layout.
void registerGatherKind(GrammarRegistry &registry);

// Registers the per-device base case of `stablehlo.scatter` (Scatter.cpp),
// which lowers a scatter that holds an indexed inserted dimension or holds its
// index batch dimension, its terminal factor, on the mesh: it reads each
// index's owner from the layout, where Shardy's lowering assumes a contiguous
// layout on a mesh numbered row-major, and over the digits holding the index
// batch dimension it scatters into the combiner's identity, combines the
// devices' contributions with one collective and combines the input in after.
// Over digits holding both it may instead all-gather the indices and updates,
// when they are fewer bytes than the table.
void registerScatterKind(GrammarRegistry &registry);

// Registers the per-device base case of the batched custom calls that
// isBatchedCustomCall recognizes (Solver.h). It also makes their non-batch
// dimensions need-replication (GrammarKindEntry::wholeFactors), since each
// problem is computed whole on one device.
void registerSolverKind(GrammarRegistry &registry);

// Whether an iota is held along its own dimension, which needs an offset per
// device. `heldDimensions` are the held dimensions of its result. Used by the
// per-device lowering's choice of base case and by the check on iotas that
// reach Shardy.
bool isIotaDimensionHeld(Operation *op, ArrayRef<int64_t> heldDimensions);

// A reduction a relayout's collective carries: the mesh digits it reduces over
// (indices into TermMesh::digits, ascending and unique) and the body that
// combines two scalars, which the collective's reduction bodies are cloned
// from. It borrows both, so it is only valid for the call it is passed to.
struct RelayoutReduction {
  RelayoutReduction(ArrayRef<size_t> digits, Region &body)
      : digits(digits), body(body) {}

  ArrayRef<size_t> digits;
  Region &body;
};

// The normal form of the collective a relayout of a tensor from layout `input`
// to layout `output` costs on `termMesh`, or nullopt when the layouts are
// identical and nothing moves. It needs no term op: it builds the collective
// in scratch IR (see partsOfScratchEmission) at `loc` and normalizes it, so a
// caller with two layouts gets the same collective that relayout's `lower`
// emits (Relayout.cpp).
// With `reduction`, the collective also reduces over its digits (see
// buildRelayoutCollective), so the layouts may agree and it is still emitted.
// The normal form records only the body's reduction kind.
// Fails, with an error at `loc`, if the layouts' cuts don't nest into common
// atoms, or if the emitted collective can't be normalized.
FailureOr<std::optional<NormalizedCollective>> collectiveFromLayouts(
    PhysicalMeshOp mesh, const TermMesh &termMesh,
    const TensorAssignment &input, const TensorAssignment &output,
    Type elementType, Location loc,
    std::optional<RelayoutReduction> reduction = std::nullopt);

// Emits, at `builder`'s insertion point, the one atomic collective that moves
// `localInput` from layout `input` to layout `output` on `termMesh`, and
// returns its result, of type `outputType`. Fails, with an error at `loc`, if
// the layouts' cuts don't nest into common atoms.
//
// The collective is built over common atoms, so it is priced as one normalized
// collective.
//
// With `reduction`, the collective also reduces over the given digits of
// `termMesh`, which `input` must not hold, with the given body instead of
// replicating them on the input. The output may hold a reduced digit (a
// reduce-scatter) or replicate over it (an all-reduce).
FailureOr<Value> buildRelayoutCollective(
    OpBuilder &builder, Location loc, PhysicalMeshOp mesh,
    const TermMesh &termMesh, const TensorAssignment &input,
    const TensorAssignment &output, Value localInput,
    RankedTensorType outputType,
    std::optional<RelayoutReduction> reduction = std::nullopt);

// The operator axes that occur on both an input and an output of `roles`
// (Common.cpp).
llvm::BitVector getBothSidedAxes(OperatorAxesAttr roles);

// Peels the axes that occur only in trailing batch dimensions: those after the
// first ownDimensions[p] dimensions of each tensor position p (inputs, then
// outputs; a position past the list has none of its own). An axis that also
// occurs in an own dimension stays, so this is total on any roles
// (Common.cpp).
PeeledBatch peelTrailingBatch(OperatorAxesAttr roles, DictionaryAttr params,
                              ArrayRef<int64_t> ownDimensions);

// Peels every axis not in `kept`. The inner roles drop the dimensions left
// with no axis, keeping those that had none (Common.cpp).
PeeledBatch peelAllBut(OperatorAxesAttr roles, DictionaryAttr params,
                       const llvm::BitVector &kept);

// The roles and params of a base case's op.
struct RolesAndParams {
  OperatorAxesAttr roles;
  DictionaryAttr params;
};

// The roles and params of `op`, a GrammarTermOp or a program op that
// recognize() describes (Common.cpp).
RolesAndParams getRolesAndParams(Operation *op);

// Whether `params` marks the inverse of a dft or twiddle (Common.cpp).
bool isInverse(DictionaryAttr params);

// `params` without the inverse mark, null when nothing else is left: the
// derivationParams of the dft and twiddle kinds, whose direction only changes
// the sign of their lowered twiddles (Common.cpp).
DictionaryAttr withoutInverse(DictionaryAttr params);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_GRAMMARKINDS_GRAMMARKINDS_H
