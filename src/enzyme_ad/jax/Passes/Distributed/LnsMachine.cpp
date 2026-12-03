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

} // namespace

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
  }
  machine.roundLatency.assign(params.roundLatency.begin(),
                              params.roundLatency.end());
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
  llvm::SmallVector<double> bandwidths, latencies;
  for (unsigned meshDigit : llvm::seq<unsigned>(digitLevel.size())) {
    Link digit = link(meshDigit);
    bandwidths.push_back(digit.bandwidth);
    latencies.push_back(digit.roundLatency);
  }
  return {median(std::move(bandwidths)), median(std::move(latencies))};
}

Link medianLink(const MeshCostParams &params) {
  llvm::SmallVector<double> bandwidths, latencies;
  for (size_t axis : llvm::seq<size_t>(params.numAxes()))
    for ([[maybe_unused]] uint64_t prime :
         getPrimeFactors(params.axisExtents[axis])) {
      bandwidths.push_back(params.bandwidth[axis]);
      latencies.push_back(params.roundLatency[axis]);
    }
  if (bandwidths.empty())
    return {params.bandwidth[0], static_cast<double>(params.roundLatency[0])};
  return {median(std::move(bandwidths)), median(std::move(latencies))};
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
