#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_COLLECTIVE_PRIMITIVE_BUILDERS_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_COLLECTIVE_PRIMITIVE_BUILDERS_H

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/CollectiveCost.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/NormalizedCollective.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::enzyme::distributed {

// Per-PrimitiveKind StableHLO op builders for LowerCollectivesPass
// (LowerCollectives.cpp), which replaces an already-decomposed
// distributed.Collective's CollectivePlan (CollectiveDecomposer.h) with the
// real op chain it calls for: one builder below per call of the chain
// (CollectiveCalls.h), threading each one's result into the next one's
// operand.
//
// The chain's tensor is in digit shape: one dimension per local digit of the
// chain's ChainDigitModel (CollectiveDecomposer.h), in its order, with
// extent-1 dimensions inserted or dropped by free reshapes (reshapeToDigits).
// Each builder takes that operand and the dimension(s) its step acts on, so a
// step slices, scatters, gathers or exchanges exactly the digit the
// collective's map names:
//   - a local slice, a reduce-scatter and the split half of an all-to-all
//     shrink the dimension of the digit they place by the atom's extent;
//   - an all-gather and the concat half of an all-to-all grow an extent-1
//     dimension the caller inserted where the gathered digit belongs;
//   - a step over several atoms of one axis (D1, D8) does the same on one
//     dimension that merges the atoms' digits, by the product of the extents;
//     the caller merges the placed digits into that dimension beforehand and
//     splits the grown one afterwards;
//   - an all-reduce and a permute keep the operand's shape;
//   - a peel (CollectiveDecomposer.h's D17) scatters and later gathers one
//     dimension that the caller merged from factors of digits that stay
//     local in between, shrinking it to the device's shard and growing it
//     back. When those digits cannot supply the atom's extent, the peel is
//     an all-reduce and its gather emits nothing.
// Group members are ordered by the atom's coordinate
// (createReplicaGroupsFromStepAtoms), so a grown dimension's index is the
// coordinate of the device the data came from, and of a shrunk dimension each
// device keeps the piece at its own coordinate.
//
// Every builder emits its step as one plain StableHLO op. A merged call's step
// spans its window's atoms, possibly on several physical axes; its replica
// groups are their product groups, formed like any step's. The ops are
// synchronous in the IR: a backend schedules the asynchrony itself.

// Builds explicit stablehlo replica groups of global device ids for a
// decomposed PrimitiveStep: one group per assignment of the device-id digits
// outside `atoms`, its members enumerating the atoms with the first most
// significant. For example, on one physical axis <4, 1>, the atom of extent 2
// and stride 2 gives [[0, 2], [1, 3]].
//
// Each atom's stride (StepAtom's field comment, CollectiveCost.h) places it
// within its physical axis's coordinate, so an atom that is a sub-portion of
// its axis is a device-id digit like a whole-axis atom.
DenseIntElementsAttr
createReplicaGroupsFromStepAtoms(ArrayRef<StepAtom> atoms,
                                 ArrayRef<PhysicalCommAxisType> meshAxisTypes,
                                 OpBuilder &builder);

// Reshapes `tensor` to `shape`, which regroups the same row-major elements
// (a no-op if the type already has that shape).
Value reshapeToDigits(OpBuilder &builder, Location loc, Value tensor,
                      ArrayRef<int64_t> shape);

// One chain-materialization builder per PrimitiveKind that moves data, on a
// digit-shaped operand (see the file comment). The result is the step op's
// result, ready to feed the next step.

Value buildAllReduceStep(OpBuilder &builder, Location loc, Value operand,
                         const PrimitiveStep &step,
                         ArrayRef<PhysicalCommAxisType> meshAxisTypes,
                         Region &reductionBody);

// Divides `dimension` by the product of the step's atoms' extents.
Value buildReduceScatterStep(OpBuilder &builder, Location loc, Value operand,
                             const PrimitiveStep &step, int64_t dimension,
                             ArrayRef<PhysicalCommAxisType> meshAxisTypes,
                             Region &reductionBody);

// Multiplies `dimension` by the product of the step's atoms' extents. The
// group's members are ordered by their atoms' coordinates, the first atom
// most significant, so a step over several atoms leaves that dimension as the
// atoms' digits merged in step-atom order.
Value buildAllGatherStep(OpBuilder &builder, Location loc, Value operand,
                         const PrimitiveStep &step, int64_t dimension,
                         ArrayRef<PhysicalCommAxisType> meshAxisTypes);

// Divides `splitDimension` and multiplies `concatDimension` by the product of
// the step's atoms' extents. Both dimensions merge the atoms' digits in
// step-atom order, as for buildAllGatherStep.
Value buildAllToAllStep(OpBuilder &builder, Location loc, Value operand,
                        const PrimitiveStep &step, int64_t splitDimension,
                        int64_t concatDimension,
                        ArrayRef<PhysicalCommAxisType> meshAxisTypes);

// Builds any permute shape planCollective can produce: a two-atom swap
// (D16's conjugation), or a longer cycle / path closure (D5, D15). A
// PrimitiveStep's `atoms` alone don't say which atom's digit flows to which;
// for a step with more than two atoms that wiring is read from the
// collective's normal form (MeshAtom::in/out). Each atom must take the digit
// of an atom of its own extent (asserted); the step's cycles may differ in
// extent. A permute realized as exchanges is emitted as its parts'
// all-to-alls through a scratch split of the payload instead.
Value buildPermuteStep(OpBuilder &builder, Location loc, Value operand,
                       const PrimitiveStep &step,
                       ArrayRef<PhysicalCommAxisType> meshAxisTypes,
                       const NormalizedCollective &normalized);

// The same, with the wiring given: atom i takes the digit atom source[i]
// held. Unused for a permute realized as exchanges, whose parts carry it.
Value buildPermuteStep(OpBuilder &builder, Location loc, Value operand,
                       const PrimitiveStep &step, ArrayRef<size_t> source,
                       ArrayRef<PhysicalCommAxisType> meshAxisTypes);

// Device-local slices: no StableHLO collective, just one
// stablehlo.dynamic_slice for all of `steps`, consecutive local slices of one
// atom each. Each step divides its own entry of `dimensions` by its atom's
// extent, at a per-device offset computed by decoding the atom's own digit out
// of stablehlo.partition_id (StepAtom's stride locates it within its physical
// axis, same as createReplicaGroupsFromStepAtoms). Local slices are modeled as
// free (CollectiveCost.h's localSliceFootprint); emitting a run as one op
// materializes a single copy of the final result, which keeps that model
// accurate.
Value buildLocalSliceSteps(OpBuilder &builder, Location loc, Value operand,
                           ArrayRef<PrimitiveStep> steps,
                           ArrayRef<int64_t> dimensions,
                           ArrayRef<PhysicalCommAxisType> meshAxisTypes);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_COLLECTIVE_PRIMITIVE_BUILDERS_H
