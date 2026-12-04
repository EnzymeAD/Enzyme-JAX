#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_HLOCOLLECTIVEDECODING_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_HLOCOLLECTIVEDECODING_H

#include "src/enzyme_ad/jax/Dialect/Distributed/CollectiveCost.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"

#include "mlir/IR/Operation.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <optional>
#include <vector>

// Prices any partitioner's StableHLO collectives on a physical mesh by reading
// their device ids as mesh digits, so every exported program's communication
// goes through the same planner as the search's own.
//
// Device numbering
// ----------------
// The programs have one replica, so every id is a partition id, and a
// partition id is a device id of the physical mesh: row-major over its axes,
// read through each axis's id stride (decodeAxes). The replica-group modes
// then read as:
//  - use_global_device_ids: each group lists device ids;
//  - a channel without global ids (cross-replica-and-partition): each group of
//    replicas spans every partition, so any group is the whole mesh;
//  - no channel (cross-replica): each partition communicates only with itself.
//    A collective_permute's pairs read the same way: with a channel they pair
//    devices, and without one nothing moves.
// An empty group list is one group of every device. A group list is a dense
// table or a #stablehlo.replica_group_mesh_axes (as Shardy exports it), which
// reads as the table StableHLO expands it to.
//
// Decoding a group
// ----------------
// A group is regular when it is a product of mesh digits: on each axis its
// devices' coordinates are base + sum_i k_i * s_i for k_i < e_i, where the
// digits (s_i, e_i) are nested digits of the axis and base is 0 on each of
// them. An axis may hold several digits, as a collective over a product group
// of split axes has.
//  - Each digit starts and ends at prime-digit boundaries of the axis
//    (getPrimeDigitStrides), since the scorer's events place each step atom
//    on whole prime digits. On an axis of 12, cut at strides 1, 3 and 6, the
//    digit of stride 1 and extent 2 is no such digit.
//  - Each axis takes its coarsest factoring: digits that touch are one digit,
//    so a group over strides 1 and 2 of an axis reads as one digit of stride
//    1. The digits of a group are therefore unique, and a whole axis is
//    always one digit.
//  - Digits are listed by axis, and major first within an axis, the order
//    NormalizedCollective's mesh atoms take.
// Member order is ignored, as it changes no price on a fully connected axis
// (CollectiveCost.h, N1). Each group of an op is decoded on its own, since
// some partitioners mix digit sets in one op.
//
// Pricing
// -------
//  - A regular group's collective is built as a normal form over its digits
//    and planned by priceNormalized, the planner the search's own collectives
//    go through. Its roles: all_reduce (Reduced, Replicate), reduce_scatter
//    (Reduced, Tile), all_gather (Tile, Replicate), all_to_all (Tile, Tile).
//  - An irregular group is one footprint of its size on the slowest axis it
//    varies on, and is reported as irregular.
//  - An op with several digit sets takes its slowest group's chain.
//  - A collective_permute becomes a CommunicationSummary: each physical axis
//    whose coordinate changes for some pair, as a whole-axis digit with the
//    share of devices whose coordinate changes, priced by priceCommunication.
//  - Variadic ops move the sum of their operands' bytes.
namespace mlir::enzyme::distributed {

// One replica group as mesh digits.
struct DecodedGroup {
  llvm::SmallVector<int64_t> devices;
  // The digits a regular group varies on, in axis order and major first
  // within an axis (see "Decoding a group"); empty for a group of one device.
  llvm::SmallVector<MeshDigit> digits;
  bool regular = true;
  // The physical axes the group's devices vary on, rising.
  llvm::SmallVector<size_t> axes;
};

// A StableHLO communication op priced on a mesh.
struct DecodedCommunication {
  // The op's name without its dialect prefix.
  std::string kind;
  // The op's groups; empty for a permute.
  llvm::SmallVector<DecodedGroup> groups;
  // The priced group's digits (a permute's crossed axes as whole-axis digits).
  llvm::SmallVector<MeshDigit> digits;
  // The priced group is irregular.
  bool irregular = false;
  // Per-device bytes of the operands.
  int64_t bytes = 0;
  // The planner's chain for the priced group, in order; empty when nothing
  // moves.
  std::vector<PrimitiveStep> steps;
  // Nanoseconds: the sum of the steps' isolated durations.
  int64_t latency = 0;
  // A permute's summary of its pairs.
  std::optional<CommunicationSummary> summary;
};

// Decodes `group`, a list of device ids, on the mesh with `axes`.
DecodedGroup decodeGroup(llvm::ArrayRef<int64_t> group,
                         llvm::ArrayRef<PhysicalCommAxisType> axes);

// Decodes and prices `op`, a StableHLO communication op
// (isHloCommunication), on `mesh` with `params`. Fails, with an error on
// `op`, for a kind without a normal form here (collective_broadcast, send,
// recv), for a module of more than one replica or of a partition count other
// than the mesh's device count, for a device id outside the mesh, or for mesh
// axes whose mesh isn't found or that StableHLO can't expand.
FailureOr<DecodedCommunication>
decodeHloCommunication(Operation *op, PhysicalMeshOp mesh,
                       const MeshCostParams &params);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_HLOCOLLECTIVEDECODING_H
