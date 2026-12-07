#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERED_COMMUNICATION_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERED_COMMUNICATION_H

// StableHLO communication that a base case emits directly, for movement that a
// relayout collective can't express (a halo shift, say).
//
// - The helper that builds such an op writes a summary on it (the
//   `distributed.communication` attribute): the pattern, the mesh digits it
//   crosses with their shares, and the bytes. The helper computes it from its
//   own arguments, without enumerating devices.
// - Pricing reads only the summary. Pricing lowerings build no device ids
//   (LoweringContext::emitDeviceIds), so the op there has an empty table.
// - The ids exist only in a lowering that runs. checkCommunicationIds decodes
//   them there against the summary, which is the one check that ties the two
//   statements together.

#include "GrammarRegistry.h"
#include "mlir/IR/Operation.h"
#include "stablehlo/dialect/StablehloOps.h"

#include <optional>
#include <string>

namespace mlir::enzyme::distributed {

// The discardable attribute holding an op's CommunicationSummary:
//
//   {pattern = "permute", digits = [array<i64: axis, stride, extent>, ...],
//    shares = [f64, ...], bytes_in = i64, bytes_out = i64}
//
// with one share in (0, 1] per digit.
constexpr StringLiteral kCommunicationAttrName = "distributed.communication";

void writeCommunicationSummary(Operation *op,
                               const CommunicationSummary &summary);

// The summary on `op`, or nullopt when it has none. The dialect's attribute
// verifier has checked its form.
std::optional<CommunicationSummary> readCommunicationSummary(Operation *op);

// Fails, with an error on `op`, unless `value` has the form above and `op` is a
// stablehlo.collective_permute, the one op the helpers emit, on static ranked
// tensors. Called by DistributedDialect::verifyOperationAttribute.
LogicalResult verifyCommunicationAttribute(Operation *op, Attribute value);

// Whether `op` is a StableHLO op that moves data between devices.
bool isHloCommunication(Operation *op);

// The value of `digit` within `coordinate`, a device's coordinate on the
// digit's physical axis.
int64_t digitValue(int64_t coordinate, const MeshDigit &digit);

// Per physical axis of `axes`, the coordinate of `device` on it.
SmallVector<int64_t> decodeAxes(int64_t device,
                                ArrayRef<PhysicalCommAxisType> axes);

// The source-target pairs of a shift by `offset` over `group` (major first)
// on the mesh with axes `axes`, one per device whose shift carries out of the
// group's `carried` minor digits (every device when `carried` is 0). These are
// the pairs buildShiftPermute emits.
SmallVector<int64_t> buildShiftPairs(ArrayRef<MeshDigit> group, int64_t offset,
                                     size_t carried,
                                     ArrayRef<PhysicalCommAxisType> axes);

// `pairs` (source, target, ...) as a collective_permute's source_target_pairs.
DenseIntElementsAttr makePairs(MLIRContext *context, ArrayRef<int64_t> pairs);

// What a communication op costs, as one line: its op name, operand and result
// types, and summary. Device ids and the channel are left out, so a priced
// op (without ids) and its lowering (with them) describe alike.
std::string describeCommunication(Operation *op);
std::string describeCommunication(const Part::Communication &part);

// Whether `op`, which carries a summary, has device ids: only a lowering that
// runs builds them (LoweringContext::emitDeviceIds).
bool hasDeviceIds(Operation *op);

// The part of `op`, which carries a summary.
Part::Communication makeCommunicationPart(Operation *op);

// The price of an op with `summary`, as one step on the mesh of `params`. The
// summary says what moves and the target's line how: each pattern's line is
// the footprint of CollectiveCost.h, and only Permute has one.
PrimitiveStep priceCommunication(const CommunicationSummary &summary,
                                 const MeshCostParams &params);

// The first way the device ids of `op`, a communication op carrying a summary,
// disagree with the summary on `realMesh` (a mesh without a chunk axis), or
// nullopt:
// - each declared digit lies within an axis of the mesh;
// - each pair's devices differ exactly on declared digits;
// - each declared digit is crossed by its share of the mesh's devices;
// - no device is a source twice or a target twice;
// - the operand and result bytes are the declared ones;
// - the op has a channel handle.
std::optional<std::string> checkCommunicationIds(Operation *op,
                                                 PhysicalMeshOp realMesh);

// For the mutation tests: retargets `op`'s first pair to the device that
// differs from its source only in the first of `candidates` of extent at
// least 2 that its summary doesn't name, so the pair crosses an undeclared
// digit. Fails when `op` has no pair or there is no such candidate.
LogicalResult retargetFirstPairOffSummary(Operation *op,
                                          PhysicalMeshOp realMesh,
                                          ArrayRef<MeshDigit> candidates);

// A channel handle this function has returned to no earlier caller in this
// process. It may still equal a handle the input program already holds.
stablehlo::ChannelHandleAttr createUniqueStablehloChannelHandle(MLIRContext *);

// Gives `op`, a communication op carrying a summary, a channel handle from
// createUniqueStablehloChannelHandle. A helper leaves the channel unset, and
// whoever places the op in the program that runs gives it one, so that each
// copy of an op has its own.
void assignFreshChannel(Operation *op);

// Emits a cyclic shift of `value` by `offset` (±1) over the mesh digits
// `group`, major first: the device at group coordinate c receives the value of
// the device at c - offset (mod the group's size), its other digits unchanged.
// Every device crosses the minor digit; a more major digit only on a carry.
// With `carried` > 0, only the devices whose shift carries out of the group's
// `carried` minor digits send (those at their last values for offset 1, at 0
// for -1), and the others receive zeros.
// With context.emitDeviceIds the op has literal pairs, numbered on the real
// mesh (getRealAxes) also when context.mesh is a chunk mesh, and otherwise an
// empty table. Either way it has no channel (assignFreshChannel).
Value buildShiftPermute(LoweringContext &context, Value value,
                        ArrayRef<MeshDigit> group, int64_t offset,
                        size_t carried = 0);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERED_COMMUNICATION_H
