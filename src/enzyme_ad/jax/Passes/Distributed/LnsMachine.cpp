#include "src/enzyme_ad/jax/Passes/Distributed/LnsMachine.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/MeshCostMetadata.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/StringSwitch.h"

#include <cassert>
#include <cmath>

namespace mlir::enzyme::distributed::lns {

namespace {

// The median of `values`, the mean of the middle two for an even count.
double median(llvm::SmallVector<double> values) {
  assert(!values.empty() && "median of no values");
  llvm::sort(values);
  size_t middle = values.size() / 2;
  if (values.size() % 2 == 1)
    return values[middle];
  return (values[middle - 1] + values[middle]) / 2;
}

// The medians of `links`' bandwidths and round latencies.
Link medianOf(llvm::ArrayRef<Link> links) {
  llvm::SmallVector<double> bandwidths, latencies;
  for (const Link &link : links) {
    bandwidths.push_back(link.bandwidth);
    latencies.push_back(link.roundLatency);
  }
  return {median(std::move(bandwidths)), median(std::move(latencies))};
}

} // namespace

Link loneStepLink(const MeshCostParams &params, size_t axis, uint64_t stride,
                  uint64_t prime) {
  Link port{params.bandwidth[axis],
            static_cast<double>(params.roundLatency[axis])};
  if (params.topology[axis] == AxisTopology::Switch)
    return port;
  std::vector<StepAtom> atoms{{axis, 0, prime, stride}};
  MeshCostParams asSwitch = params;
  llvm::fill(asSwitch.topology, AxisTopology::Switch);
  // Volumes and latencies are linear in the payload and the round latency, so
  // any payload gives the same ratios.
  PrimitiveStep priced = allGatherFootprint(atoms, 1, params);
  PrimitiveStep switched = allGatherFootprint(atoms, 1, asSwitch);
  Link link = port;
  link.bandwidth *= switched.volume[axis] / priced.volume[axis];
  // A zero round latency leaves no rounds to read.
  if (params.roundLatency[axis] != 0)
    link.roundLatency *=
        static_cast<double>(priced.latency - params.launchLatency) /
        static_cast<double>(switched.latency - params.launchLatency);
  return link;
}

Machine Machine::build(PhysicalMeshOp mesh, const DigitProgram &program,
                       const MachineOptions &options) {
  assert(options.vectorWidth > 0 && "vector width must be positive");
  assert(std::isfinite(options.eventMemoryFactor) &&
         options.eventMemoryFactor >= 0 &&
         "event memory factor must be finite and non-negative");
  MeshCostParams params = meshCostParamsFromPhysicalMesh(mesh);
  DeviceCostParams device = deviceCostParamsFromPhysicalMesh(mesh);

  Machine machine;
  for (double bandwidth : params.bandwidth) {
    machine.axisLink.push_back(machine.channels.size());
    machine.channels.push_back({Channel::Kind::Link, bandwidth});
  }
  machine.memory = machine.channels.size();
  machine.channels.push_back({Channel::Kind::Memory, device.memBandwidth});

  for (const MeshDigit &digit : program.meshDigits) {
    machine.digitLevel.push_back(digit.physicalAxis);
    machine.digitStride.push_back(digit.stride);
    machine.digitPrime.push_back(digit.prime);
    machine.digitShared.emplace_back();
    machine.digitLoneLink.push_back(
        loneStepLink(params, digit.physicalAxis, digit.stride, digit.prime));
  }
  machine.roundLatency.assign(params.roundLatency.begin(),
                              params.roundLatency.end());
  machine.topology.assign(params.topology.begin(), params.topology.end());
  llvm::append_range(machine.inFlight,
                     collectivesInFlightFromPhysicalMesh(mesh));
  machine.launchLatency = params.launchLatency;
  machine.flops = device.flops;
  machine.eventMemoryFactor = options.eventMemoryFactor;
  machine.vectorWidth = options.vectorWidth;
  machine.capacity = options.capacity;
  if (!machine.capacity)
    if (std::optional<uint64_t> capacity = mesh.getDeviceMemoryCapacity())
      machine.capacity = capacity;
  // An absent overlap is emit: every backend we target overlaps independent
  // work but doesn't stream a collective's dependent tiles by itself, so
  // chunking supplies the overlap.
  llvm::StringRef overlap = mesh.getOverlap().value_or("emit");
  assert((overlap == "none" || overlap == "emit" || overlap == "backend") &&
         "the mesh's verifier admits only none, emit and backend");
  machine.overlap = llvm::StringSwitch<Overlap>(overlap)
                        .Case("none", Overlap::None)
                        .Case("backend", Overlap::Backend)
                        .Default(Overlap::Emit);
  return machine;
}

Machine Machine::build(PhysicalMeshOp mesh, const MachineOptions &options) {
  DigitProgram program;
  program.meshDigits = primeMeshDigits(mesh);
  return build(mesh, program, options);
}

Link Machine::medianLink() const {
  if (digitLevel.empty())
    return {channels[axisLink[0]].capacity,
            static_cast<double>(roundLatency[0])};
  return medianOf(digitLoneLink);
}

Link medianLink(const MeshCostParams &params) {
  llvm::SmallVector<Link> links;
  for (size_t axis : llvm::seq<size_t>(params.numAxes())) {
    uint64_t extent = params.axisExtents[axis];
    for (auto [prime, stride] :
         llvm::zip_equal(getPrimeFactors(extent), getPrimeDigitStrides(extent)))
      links.push_back(loneStepLink(params, axis, stride, prime));
  }
  if (links.empty())
    return {params.bandwidth[0], static_cast<double>(params.roundLatency[0])};
  return medianOf(links);
}

MeshCostParams atMedianLink(const MeshCostParams &params) {
  Link median = medianLink(params);
  MeshCostParams atMedian = params;
  llvm::fill(atMedian.bandwidth, median.bandwidth);
  llvm::fill(atMedian.roundLatency, std::llround(median.roundLatency));
  llvm::fill(atMedian.topology, AxisTopology::Switch);
  return atMedian;
}

} // namespace mlir::enzyme::distributed::lns
