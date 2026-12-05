#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_OP_ASSIGNMENTS_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_OP_ASSIGNMENTS_H

#include "GrammarRegistry.h"

#include "llvm/ADT/STLFunctionalExtras.h"

namespace mlir::enzyme::distributed {

// Reads the TermAssignment of an op from the IR it sits in, after
// RefinePartitioningSlots. The device-local digits are still in the slots, so a
// tensor sharded as `s1 L1 s2 s3 L2 s4 L3` is read with its held digits s1..s4
// and local digits L1 L2 L3, in global order; a dimension's remainder (its size
// over the product of its non-replication factors) is one more local digit, at
// the dimension's minor end.
//
// The reading uses an op's own axis operands and the provenance of their
// factors. A collective's layouts come from the partitioning anchors that
// neighbour it (the casts around it), and a kernel with no physical factor
// uses the module's only PhysicalMesh.

// One factor of a partitioning slot, with the provenance that matters for an
// assignment.
struct SlotFactor {
  // - Physical: a digit run of a physical mesh axis; held by the tensor.
  // - DeviceLocal: a digit that stays in the per-device tensor.
  // - Replication: the tensor is replicated over it; it takes no digit.
  enum class Kind { Physical, DeviceLocal, Replication };

  Kind kind;
  int64_t extent;
  // Physical only: the PhysicalMesh symbol, the physical axis index, and the
  // factor's stride within that axis.
  FlatSymbolRefAttr mesh = {};
  size_t axis = 0;
  int64_t stride = 1;

  bool operator==(const SlotFactor &other) const {
    return kind == other.kind && extent == other.extent && mesh == other.mesh &&
           axis == other.axis && stride == other.stride;
  }
};

// The factors of a slot, major-first.
using SlotFactors = SmallVector<SlotFactor>;

// The classification of one factor by its provenance axis. Emits an error and
// fails on a logical mesh axis (logical axes must be bound to physical ones
// first) and on a shape axis, which a partitioning slot can't hold. A resolver
// that rebinds only some factors can use it for the rest.
FailureOr<SlotFactor> readFactor(TypedValue<axis::AxisFactorType> factor);

// Gives the factors of a slot value, so the reading doesn't depend on where
// they come from. readSlotFactors reads them from the IR; a search leaf can
// supply them from its own axis map instead. A resolver emits its own error
// before failing.
using SlotResolver = llvm::function_ref<FailureOr<SlotFactors>(Value slot)>;

// The IR-reading resolver: the factors of the axis.product `slot`, each
// through readFactor.
FailureOr<SlotFactors> readSlotFactors(Value slot);

// The per-dimension factor groups an anchor op declares for one of its values.
using Binding = SmallVector<SmallVector<Value>>;

// The factors of each dimension of `binding`, major-first: the factors of its
// groups, concatenated, each read through `resolve`.
FailureOr<SmallVector<SlotFactors>>
resolveBinding(const Binding &binding, SlotResolver resolve = readSlotFactors);

// Whether some dimension lists a device-local factor of extent above 1 before a
// physical factor of extent above 1: a device's elements are then not one
// contiguous block of the dimension.
bool hasInterleavedDimension(ArrayRef<SlotFactors> dimensionFactors);

// Whether a dimension with these factors has a device-local factor of extent
// above 1 before a physical factor of extent above 1.
bool isInterleaved(const SlotFactors &factors);

// Whether a dimension with these factors is held by a mesh digit: it has a
// physical factor of extent above 1.
bool holdsDigit(const SlotFactors &factors);

// The slots that `op`, a body op of a kernel with slots `slots`, reduces over
// a mesh digit of: slots holding a mesh digit that some operand dimension
// lists and no result dimension lists. This is how the search leaves a held
// reduction (Shardy's computeReductionAxes reads it the same way). A missing
// sharding attribute counts as listing nothing.
SmallVector<int64_t> getReducedSlots(Operation *op,
                                     ArrayRef<SlotFactors> slots);

// Whether the results of `op`, a body op of a kernel with slots `slots`, are
// partial: a result declares an unreduced axis, or the op reduces over a slot
// (getReducedSlots).
bool hasPartialResults(Operation *op, ArrayRef<SlotFactors> slots);

// Whether `entry`, the lowering-only base case of `op`, a body op that holds a
// mesh digit, lowers it in place of Shardy:
// - always, for an entry without needsBaseCase;
// - for an entry that creates partials, when the op reduces over a mesh digit
//   (getReducedSlots), or when a result declares an unreduced axis that no
//   operand does, which recordRewritten rejects. A partial it only carries
//   from an operand is lowered by Shardy, as for any linear op, even nested in
//   a region;
// - for any other entry, when any result is partial (hasPartialResults),
//   which the entry can only carry through (recordRewritten);
// - when needsBaseCase says Shardy can't lower the held result dimensions
//   `heldResultDimensions` of the op.
bool selectsLoweringOnlyBaseCase(const GrammarKindEntry &entry, Operation *op,
                                 ArrayRef<SlotFactors> slots,
                                 ArrayRef<int64_t> heldResultDimensions);

// Re-lays out a global tensor between its declared view and its physical-major
// view, in which each dimension lists its physical factors before its
// device-local ones, each group keeping its relative order. `toPhysicalMajor`
// converts from the declared view, and false converts back.
//
// `dimensionFactors` lists the factors of each dimension of the declared view,
// with no replication factor above 1. In the physical-major view a device's
// tile is one contiguous block, which a cast that keeps only physical factors
// reads. Returns `value` itself when no dimension is interleaved. Otherwise the
// conversion is a reshape, a transpose, and a reshape back to the global type.
Value buildPhysicalMajorView(OpBuilder &builder, Location loc, Value value,
                             ArrayRef<SlotFactors> dimensionFactors,
                             bool toPhysicalMajor);

// The mesh together with the cut basis of its physical axes (`atoms`), which
// maps each factor to the digits it covers.
struct MeshBasis {
  TermMesh mesh;
  axis::CommonAtoms atoms;
  // Per physical axis and atom of `atoms`, the index of the atom's digit in
  // mesh.digits, or -1 for an atom of extent 1, which has no digit.
  SmallVector<SmallVector<int64_t>> digitOfAtom;
};

// A kernel's slots, resolved once, and the mesh they live on. Every
// assignmentFromIR of the kernel or of an op in its body takes it.
struct KernelReading {
  DistributedKernelOp kernel;
  // The factors of each of kernel.getPartitioningAxes(). Factor extents of 1
  // are kept.
  SmallVector<SlotFactors> slots;
  // The mesh of the slots' physical factors, cut at every factor border. The
  // physical factors of extent above 1 must name one PhysicalMesh (otherwise
  // meshFromKernel fails). A kernel with no physical factor uses the module's
  // only PhysicalMesh.
  MeshBasis mesh;
};

// The indices into basis.mesh.digits of the digits the physical `factor`
// covers, major-first. `basis` must have been cut at the factor's borders,
// which meshFromKernel does for every factor of the kernel's slots.
SmallVector<size_t> getMeshDigits(const MeshBasis &basis,
                                  const SlotFactor &factor);

// The factors of each dimension of a tensor that `sharding` partitions over the
// kernel's slots, major-first.
SmallVector<SlotFactors> getShardingFactors(const KernelReading &reading,
                                            IndexedTensorShardingAttr sharding);

// A device-local factor of one of a kernel's slots: the slot's index and the
// factor's index within the slot.
struct KernelSlotFactor {
  size_t slot;
  size_t factor;

  bool operator==(const KernelSlotFactor &other) const {
    return slot == other.slot && factor == other.factor;
  }
};

// The device-local factor that forms the digit at `place` of a tensor that
// `sharding` partitions over the kernel's slots, with the tensor's digits as
// assignmentFromIR reads them; none when the place is no digit, or a digit
// that a physical factor or the dimension's remainder forms.
std::optional<KernelSlotFactor>
getDigitFactor(const KernelReading &reading, IndexedTensorShardingAttr sharding,
               DigitPlace place);

// The place of the digit that the device-local factor `factor` forms in a
// tensor that `sharding` partitions over the kernel's slots, the inverse of
// getDigitFactor; none when the tensor doesn't list it or it has extent 1.
std::optional<DigitPlace> getFactorDigit(const KernelReading &reading,
                                         IndexedTensorShardingAttr sharding,
                                         KernelSlotFactor factor);

// The kernel's slots, read through `resolve`, and their mesh (KernelReading).
// `programMesh`, when given, is the module's only PhysicalMesh, which every
// factor must name. It saves looking the mesh up per kernel for callers that
// read many kernels of one program.
FailureOr<KernelReading>
meshFromKernel(DistributedKernelOp kernel,
               SlotResolver resolve = readSlotFactors,
               PhysicalMeshOp programMesh = PhysicalMeshOp());

// `reading` with the device-local factors `factors` held by the chunk axis of
// `chunkMesh` instead: the reading a chunk of the kernel is lowered at (see
// ChunkAxis.h). `chunkMesh` is withChunkAxis of the reading's mesh at a chunk
// count the factors reach in order (takeChunkExtents): each whole but the
// last, which may give only its major part, the rest staying device-local as
// the next factor of its slot. The factors cut the chunk axis major-first. The
// result's mesh basis is cut on the copy, so its mesh digits are the copy's,
// the chunk axis's last.
KernelReading readingOnChunkAxis(const KernelReading &reading,
                                 ArrayRef<KernelSlotFactor> factors,
                                 PhysicalMeshOp chunkMesh);

// The assignment of `op`, the kernel of `reading` or an op in its body.
// - The kernel itself: inputs are its arguments and outputs its yielded values,
//   at the shape of the body's block arguments and yield (the global shape),
//   from the kernel's argument and output shardings.
// - A body op: inputs and outputs are its operands and results, from its own
//   distributed.argument_shardings and output_shardings.
//
// Per tensor, a dimension has one digit for each non-replication factor of its
// slots (major to minor, each slot's factors major to minor), then one
// device-local digit for the remainder. Physical factors are held. A mesh digit
// that the tensor doesn't place is unheld: the tensor is replicated or reduced
// over it. The local order is natural.
//
// unreduced_axes isn't read, so a partial-sum output reads like a replicated
// one; the reduction it still owes is recorded where it happens, as a
// collective's reducedDigits.
FailureOr<TermAssignment> assignmentFromIR(Operation *op,
                                           const KernelReading &reading);

// The partitioning slots and shardings that bind `assignment` by SSA: the
// inverse of assignmentFromIR for a body op.
struct AssignmentSlots {
  // A kernel's partitioning axes.
  SmallVector<Value> slots;
  // The body op's distributed.argument_shardings and output_shardings over
  // `slots`.
  IndexedTensorShardingPerValueAttr inputs, outputs;
};

// Builds, at `builder`, one slot per mesh digit of `assignment` (a factor of
// `meshAxes`, the results of a GetPhysicalMeshAxes of its mesh), whether or
// not a tensor holds it, then one slot per local digit of each tensor (a
// factor of a new DeviceLocalAxis). Each dimension lists its digits' slots
// major to minor.
//
// assignmentFromIR on a body op carrying these shardings, in a kernel with
// these slots, gives `assignment` back, provided:
// - each tensor's local order is natural and its digits have extent above 1;
// - the mesh digits are the ones the reading builds: those of each physical
//   axis of extent above 1, in axis order, major-first within an axis, with
//   extents multiplying to the axis's.
// Every digit is its own factor, so adjacent local digits stay apart, and
// every mesh digit has a slot, so the reading's mesh keeps the unheld ones.
AssignmentSlots assignmentToIR(OpBuilder &builder, Location loc,
                               ValueRange meshAxes,
                               const TermAssignment &assignment);

// Whether `lhs` and `rhs`, the per-dimension factors that two ops declare for
// one value of type `type`, describe the same layout. They are compared as
// layouts on a mesh cut at every border of either, since the same layout may
// be spelled with different factors, and adjacent device-local factors are
// one local digit however they are split. Emits an error at `at` and fails
// when the factors don't live on one mesh or don't nest.
FailureOr<bool> haveSameLayout(Operation *at, ArrayRef<SlotFactors> lhs,
                               ArrayRef<SlotFactors> rhs,
                               RankedTensorType type);

// The two layouts of a distributed.Collective, on one mesh.
struct CollectiveLayouts {
  // Covers every physical factor of both layouts and of the reduction.
  TermMesh mesh;
  // The layout of the input tensor and of the output tensor.
  TensorAssignment input, output;
  // The mesh digits (indices into mesh.digits, ascending and unique) the
  // collective reduces over. The input holds partial sums over them, so its
  // layout doesn't hold them; the output may.
  SmallVector<size_t> reducedDigits;
};

// The per-dimension factor groups that `collective`'s neighbours declare for
// its input and output, as collectiveLayouts reads them; the output's are its
// first consumer's. Fails with an error where collectiveLayouts does for a
// neighbour that declares no partitioning.
FailureOr<std::pair<Binding, Binding>>
getCollectiveBindings(DistributedCollectiveOp collective);

// Reads the two layouts of `collective` from its neighbours, as
// MaterializeDistributedCollectives builds them: the input from the op that
// produces its operand and the output from the ops consuming its Await, each
// declaring per-dimension partitioning (PartitioningAnchorOpInterface: a cast,
// an anchor or a kernel). A dimension's digits are the factors of its groups,
// then a remainder digit of the collective's local extent. Reduced digits are
// the physical factors of the reduction groups. A device-local factor of a
// reduction group has no digit, since the kernel producing the operand
// (possibly behind anchors and identity casts) has already reduced over it.
//
// Fails with an error when
// - the operand isn't produced by such an op, or the result isn't consumed
//   only by such ops through its Await (a collective fed straight from another
//   collective's Await, say);
// - the consumers of the result declare different layouts;
// - a reduction group has a replication factor, or a device-local factor
//   while no kernel produced the operand;
// - the input layout is partitioned by a digit the collective reduces over;
// - the factors aren't readable (see readFactor) or don't nest on a physical
//   axis.
//
// `programMesh` is as for meshFromKernel.
FailureOr<CollectiveLayouts>
collectiveLayouts(DistributedCollectiveOp collective,
                  SlotResolver resolve = readSlotFactors,
                  PhysicalMeshOp programMesh = PhysicalMeshOp());

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_OP_ASSIGNMENTS_H
