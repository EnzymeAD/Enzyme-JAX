#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_MESH_COST_METADATA_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_MESH_COST_METADATA_H

#include "CollectiveCost.h"
#include "Dialect.h"

#include <optional>
#include <string>
#include <vector>

namespace mlir::enzyme::distributed {

// Cost parameters read from the optional performance attributes of a
// PhysicalMeshOp. Every attribute that is absent falls back to an SI-derived
// default.
//
// The IR-level attributes (Ops.td) stay plain SI doubles (bytes, seconds,
// FLOP/s, bytes/s) for readability in a mesh string; meshCostParams/
// deviceCostParamsFromPhysicalMesh convert them once, here, into the integer
// nanosecond/bytes-per-nanosecond representation CollectiveCost.h's footprint
// math uses throughout.

// The mesh's own attributes are plain SI seconds/Hz, while everything past
// reading them works in nanoseconds. Each seconds-denominated attribute is
// converted once, where it is read.
inline constexpr double kNsPerSecond = 1.0e9;

// Per-axis bandwidth, round latency and topology and the launch latency of
// `mesh`, with axis extents taken from its axes. Defaults are the
// MeshCostParams constants.
MeshCostParams meshCostParamsFromPhysicalMesh(PhysicalMeshOp mesh);

// The topology an axis_topologies entry names: "switch", "ring" or "line".
// Returns nullopt for any other text.
std::optional<AxisTopology> parseAxisTopology(StringRef name);

// The rule a collective_groups dictionary states. Returns nullopt and sets
// `why` when a key is not one of the rule's or its value is not a boolean.
std::optional<CollectiveGroupRule>
parseCollectiveGroupRule(DictionaryAttr groups, std::string &why);

// Peak throughput of one device.
//
// Defaults describe an H100 class accelerator at FP32/TF32 precision: about
// 100 TFLOP/s and 3 TB/s of HBM bandwidth (a balance point of about 33 FLOP
// per byte). Against the default 50 GB/s network port this is 2000 FLOP per
// network byte.
struct DeviceCostParams {
  // Peak FLOP per nanosecond.
  double flops;
  // Peak local memory bytes per nanosecond.
  double memBandwidth;

  static constexpr double kDefaultFlops = 1.0e5;
  static constexpr double kDefaultMemBandwidth = 3.0e3;

  DeviceCostParams(double flops = kDefaultFlops,
                   double memBandwidth = kDefaultMemBandwidth)
      : flops(flops), memBandwidth(memBandwidth) {}
};

DeviceCostParams deviceCostParamsFromPhysicalMesh(PhysicalMeshOp mesh);

// The most collectives in flight on one axis when the mesh does not say: two,
// for a backend whose collectives are emitted as separate ops, so that the
// next collective's latency runs under the current one's transfer. A backend
// that streams by itself states its own count on its mesh.
inline constexpr std::optional<unsigned> kDefaultCollectivesInFlight = 2;

// Per physical axis of `mesh`, the most collectives the backend keeps in
// flight on one device's port (axis_collectives_in_flight), none for no limit.
// Every axis takes kDefaultCollectivesInFlight when the attribute is absent.
std::vector<std::optional<unsigned>>
collectivesInFlightFromPhysicalMesh(PhysicalMeshOp mesh);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_MESH_COST_METADATA_H
