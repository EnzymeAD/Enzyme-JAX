#include "MeshCostMetadata.h"

#include "llvm/ADT/StringSwitch.h"

#include <algorithm>
#include <cassert>
#include <limits>

namespace mlir::enzyme::distributed {

namespace {
// The mesh's own attributes are plain SI seconds/Hz, while everything past
// this point works in nanoseconds. Each seconds-denominated attribute is
// converted here, once.
constexpr double kNsPerSecond = 1.0e9;
} // namespace

MeshCostParams meshCostParamsFromPhysicalMesh(PhysicalMeshOp mesh) {
  std::vector<uint64_t> extents;
  for (Attribute axisAttr : mesh.getAxesAttr())
    extents.push_back(
        cast<PhysicalCommAxisType>(cast<TypeAttr>(axisAttr).getValue())
            .getExtent());

  // The verifier guarantees present arrays have one entry per axis.
  auto toBandwidths = [](ArrayAttr values) {
    std::vector<double> result;
    for (const llvm::APFloat &value : values.getAsValueRange<FloatAttr>())
      result.push_back(value.convertToDouble() / kNsPerSecond);
    return result;
  };
  auto toRoundLatenciesNs = [](ArrayAttr values) {
    std::vector<int64_t> result;
    for (const llvm::APFloat &value : values.getAsValueRange<FloatAttr>())
      result.push_back(std::llround(value.convertToDouble() * kNsPerSecond));
    return result;
  };
  MeshCostParams params(extents);
  if (ArrayAttr bandwidths = mesh.getAxisBandwidthsAttr())
    params.bandwidth = toBandwidths(bandwidths);
  if (ArrayAttr latencies = mesh.getAxisLatenciesAttr())
    params.roundLatency = toRoundLatenciesNs(latencies);
  if (FloatAttr launch = mesh.getLaunchLatencyAttr())
    params.launchLatency =
        std::llround(launch.getValueAsDouble() * kNsPerSecond);
  if (ArrayAttr topologies = mesh.getAxisTopologiesAttr()) {
    params.topology.clear();
    for (StringRef name : topologies.getAsValueRange<StringAttr>()) {
      std::optional<AxisTopology> topology = parseAxisTopology(name);
      assert(topology && "the mesh's verifier admits only known topologies");
      params.topology.push_back(*topology);
    }
  }
  return params;
}

std::optional<AxisTopology> parseAxisTopology(StringRef name) {
  return llvm::StringSwitch<std::optional<AxisTopology>>(name)
      .Case("switch", AxisTopology::Switch)
      .Case("ring", AxisTopology::Ring)
      .Case("line", AxisTopology::Line)
      .Default(std::nullopt);
}

DeviceCostParams deviceCostParamsFromPhysicalMesh(PhysicalMeshOp mesh) {
  DeviceCostParams params;
  if (FloatAttr flops = mesh.getDeviceFlopsAttr())
    params.flops = flops.getValueAsDouble() / kNsPerSecond;
  if (FloatAttr memBandwidth = mesh.getDeviceMemBandwidthAttr())
    params.memBandwidth = memBandwidth.getValueAsDouble() / kNsPerSecond;
  return params;
}

std::vector<std::optional<unsigned>>
collectivesInFlightFromPhysicalMesh(PhysicalMeshOp mesh) {
  ArrayAttr counts = mesh.getAxisCollectivesInFlightAttr();
  if (!counts)
    return std::vector<std::optional<unsigned>>(mesh.getAxesAttr().size(),
                                                kDefaultCollectivesInFlight);
  // The verifier guarantees one non-negative entry per axis; 0 sets no limit.
  std::vector<std::optional<unsigned>> result;
  for (const llvm::APInt &count : counts.getAsValueRange<IntegerAttr>()) {
    if (count.isZero())
      result.push_back(std::nullopt);
    else
      result.push_back(unsigned(std::min<uint64_t>(
          count.getZExtValue(), std::numeric_limits<unsigned>::max())));
  }
  return result;
}

} // namespace mlir::enzyme::distributed
