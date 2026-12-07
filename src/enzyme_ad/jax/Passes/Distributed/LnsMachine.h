#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSMACHINE_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSMACHINE_H

#include "src/enzyme_ad/jax/Dialect/Distributed/CollectiveCost.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsPlan.h"

#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <optional>

// The machine the plan search's rollout shares out and its binding compares
// links on, read from the physical mesh. Units are nanoseconds and bytes per
// nanosecond.
//
// The mesh declares no channel hierarchy, so the machine has:
//  - one link channel per physical axis, shared by all the axis's mesh
//    digits, since the collective decomposer gives each device one port per
//    physical axis (CollectiveCost.h, N1 and N3);
//  - one level per physical axis and no shared channels;
//  - the device's memory capacity, if the mesh or the options give one.
//
// Two links describe a mesh digit:
//  - its port link, the axis's port bandwidth and round latency. A bound
//    event's volume and latency already hold its topology's cost, so the
//    readers of bound events (the rollout's shares) time them on it;
//  - its lone-step link, what a group alone on the digit sees once its
//    topology is priced (loneStepLink). Estimates that time raw bytes and
//    switch round counts, priced at the median link where every axis is a
//    switch (atMedianLink), read it, so a ring digit's stride and closure
//    reach the binding. On a switch axis the two are equal.
namespace mlir::enzyme::distributed::lns {

struct Channel {
  enum class Kind { Link, Shared, Memory };
  Kind kind;
  // Bytes per nanosecond.
  double capacity;
};

// The machine's parameters. All defaults are untuned.
struct MachineOptions {
  // A communication event's memory traffic per byte of its largest volume.
  double eventMemoryFactor = 2.0;
  // Elements per block of a pipelined transfer.
  uint64_t vectorWidth = 1024;
  // Bytes one device holds, in place of the mesh's device_memory_capacity;
  // unset keeps the mesh's.
  std::optional<uint64_t> capacity;
};

struct Link {
  // Bytes per nanosecond.
  double bandwidth;
  // Nanoseconds.
  double roundLatency;
};

// How the backend overlaps a collective with the work beside it (the mesh's
// `overlap`).
enum class Overlap {
  // It doesn't: no chunk runs.
  None,
  // It overlaps the chunks the program emits.
  Emit,
  // It streams by itself; the program emits no chunk.
  Backend,
};

struct Machine {
  // The link of each physical axis in axis order, then memory. Shared
  // channels are not modelled, as the mesh declares none.
  llvm::SmallVector<Channel> channels;
  // Per physical axis, the index of its link channel. The decomposer's steps
  // name physical axes, so their volumes are charged through this.
  llvm::SmallVector<unsigned> axisLink;
  // Per mesh digit (DigitProgram::meshDigits), its level: its physical axis.
  llvm::SmallVector<unsigned> digitLevel;
  // Per mesh digit, its stride within its physical axis and its prime, which
  // name the mesh digits a decomposer step's atoms cover.
  llvm::SmallVector<uint64_t> digitStride;
  llvm::SmallVector<uint64_t> digitPrime;
  // Per mesh digit, the shared channels its traffic also crosses; empty, as
  // the mesh declares no shared channels.
  llvm::SmallVector<llvm::SmallVector<unsigned>> digitShared;
  // Per mesh digit, its lone-step link (loneStepLink).
  llvm::SmallVector<Link> digitLoneLink;
  // Per physical axis, nanoseconds of one communication round.
  llvm::SmallVector<int64_t> roundLatency;
  // Per physical axis, how its devices are connected.
  llvm::SmallVector<AxisTopology> topology;
  // Per physical axis, the most collectives in flight on its link (none for
  // no limit), which the rollout admits in release order and serves in
  // admission order (LnsSimulation.h).
  llvm::SmallVector<std::optional<unsigned>> inFlight;
  // Nanoseconds to launch a collective that moves data.
  int64_t launchLatency;
  // Peak FLOP per nanosecond of one device.
  double flops;
  // The index of the memory channel.
  unsigned memory;
  double eventMemoryFactor;
  uint64_t vectorWidth;
  // Bytes one device holds: MachineOptions::capacity, else the mesh's
  // device_memory_capacity; unset when neither gives one.
  std::optional<uint64_t> capacity;
  // The mesh's overlap; build reads an absent one as Emit. A Machine filled in
  // by hand keeps None.
  Overlap overlap = Overlap::None;

  // `program` is DigitProgram::build's for the module holding `mesh`.
  static Machine build(PhysicalMeshOp mesh, const DigitProgram &program,
                       const MachineOptions &options);
  // The machine of `mesh` alone, for a program with no logical axes (an
  // exported per-device program). The machine depends on the program only
  // through its mesh digits, which primeMeshDigits reads from the mesh.
  static Machine build(PhysicalMeshOp mesh, const MachineOptions &options);

  // The link channel of a mesh digit: its level's, as each level is one
  // physical axis.
  unsigned digitLink(unsigned meshDigit) const {
    return axisLink[digitLevel[meshDigit]];
  }

  // The port bandwidth and round latency of a mesh digit's physical axis. A
  // bound event's volume and rounds already hold its topology's cost, so its
  // readers take this.
  Link portLink(unsigned meshDigit) const {
    return {channels[digitLink(meshDigit)].capacity,
            static_cast<double>(roundLatency[digitLevel[meshDigit]])};
  }

  // The link a group alone on `meshDigit` sees, its lone-step link: what
  // estimates that time raw bytes take.
  Link link(unsigned meshDigit) const { return digitLoneLink[meshDigit]; }

  // Whether physical axis `axis` is a switch.
  bool isSwitch(unsigned axis) const {
    return topology[axis] == AxisTopology::Switch;
  }

  // The link an estimate assumes for a group not yet bound to a mesh digit:
  // the medians, over mesh digits, of their lone-step links' bandwidths and
  // round latencies, so an axis with more digits counts for more. An even count
  // takes the mean of the middle two. A mesh without mesh digits (one device)
  // gives its first physical axis's link: nothing crosses a link there, so
  // any link serves.
  Link medianLink() const;
};

// The lone-step link of the prime digit (`axis`, `stride`, `prime`) of
// `params`'s mesh: the link a switch-priced estimate times a group alone on
// the digit with, so that it pays what the footprints charge there. It is
// read off the footprint of an all-gather over the digit alone
// (CollectiveCost.h):
//  - bandwidth: the port's, times the switch volume over the priced volume,
//    so raw bytes take the priced transfer time;
//  - round latency: the latency past the launch over the switch round count,
//    so switch rounds take the priced hops.
// Every kind but a shift has one gamma on a pair (R3), so on a pair the
// all-gather stands for them all; on a wider prime's digit it approximates
// the others. A group the mesh's CollectiveGroupRule rejects is priced as its
// enclosing ring's realization, here as in the footprints. On a switch axis
// it is the port link.
Link loneStepLink(const MeshCostParams &params, size_t axis, uint64_t stride,
                  uint64_t prime);

// Machine::medianLink's rule on mesh cost parameters: the medians over the
// lone-step links of the mesh's prime digits, each physical axis contributing
// one digit per prime factor of its extent. Equals Machine::medianLink of a
// machine built from the same mesh, a one-device mesh included.
Link medianLink(const MeshCostParams &params);

// `params` with every physical axis a switch at medianLink(params), its round
// latency rounded to whole nanoseconds. Launch latency and extents are kept.
// The switch keeps the median stack free of binding: a ring's price depends
// on which of its digits a group is bound to.
MeshCostParams atMedianLink(const MeshCostParams &params);

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSMACHINE_H
