#include "CollectiveCost.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <optional>
#include <utility>

namespace mlir::enzyme::distributed {

MeshCostParams::MeshCostParams(std::vector<uint64_t> extents)
    : axisExtents(std::move(extents)),
      bandwidth(axisExtents.size(), kDefaultBandwidth),
      roundLatency(axisExtents.size(), kDefaultRoundLatency),
      launchLatency(kDefaultLaunchLatency),
      topology(axisExtents.size(), AxisTopology::Switch) {}

MeshCostParams::MeshCostParams(std::vector<uint64_t> extents,
                               std::vector<double> bw,
                               std::vector<int64_t> latency, int64_t launch)
    : axisExtents(std::move(extents)), bandwidth(std::move(bw)),
      roundLatency(std::move(latency)), launchLatency(launch),
      topology(axisExtents.size(), AxisTopology::Switch) {
  assert(bandwidth.size() == axisExtents.size() &&
         roundLatency.size() == axisExtents.size());
}

const char *toString(AxisTopology topology) {
  switch (topology) {
  case AxisTopology::Switch:
    return "switch";
  case AxisTopology::Ring:
    return "ring";
  case AxisTopology::Line:
    return "line";
  }
  llvm_unreachable("unknown axis topology");
}

const char *toString(PrimitiveKind kind) {
  switch (kind) {
  case PrimitiveKind::AllReduce:
    return "all-reduce";
  case PrimitiveKind::ReduceScatter:
    return "reduce-scatter";
  case PrimitiveKind::AllGather:
    return "all-gather";
  case PrimitiveKind::AllToAll:
    return "all-to-all";
  case PrimitiveKind::Permute:
    return "permute";
  case PrimitiveKind::LocalSlice:
    return "local-slice";
  }
  llvm_unreachable("unknown PrimitiveKind");
}

const char *toString(FootprintAlgorithm algorithm) {
  switch (algorithm) {
  case FootprintAlgorithm::HalvingDoubling:
    return "halving-doubling";
  case FootprintAlgorithm::RecursiveDoubling:
    return "recursive-doubling";
  case FootprintAlgorithm::RecursiveHalving:
    return "recursive-halving";
  case FootprintAlgorithm::PairwiseExchange:
    return "pairwise-exchange";
  case FootprintAlgorithm::Bruck:
    return "bruck";
  case FootprintAlgorithm::DirectSend:
    return "direct-send";
  case FootprintAlgorithm::Local:
    return "local";
  }
  llvm_unreachable("unknown FootprintAlgorithm");
}

const char *toString(Realization realization) {
  switch (realization) {
  case Realization::Direct:
    return "direct";
  case Realization::EnclosingGather:
    return "enclosing-gather";
  case Realization::EnclosingSlots:
    return "enclosing-slots";
  case Realization::Exchanges:
    return "exchanges";
  }
  llvm_unreachable("unknown Realization");
}

bool isContiguousRun(const std::vector<StepAtom> &atoms) {
  std::vector<StepAtom> sorted = atoms;
  std::sort(
      sorted.begin(), sorted.end(),
      [](const StepAtom &a, const StepAtom &b) { return a.stride < b.stride; });
  for (size_t i = 1; i < sorted.size(); ++i) {
    assert(sorted[i].axis == sorted.front().axis && "atoms on one axis");
    if (sorted[i].stride != sorted[i - 1].stride * sorted[i - 1].extent)
      return false;
  }
  return true;
}

namespace {

// How a group's coordinates on one Ring or Line axis read (admitsGroup).
enum class AxisSpan { Single, Run, WholeRing, Strided };

// The span of `digits`, all on `axis`, and the number of coordinates it
// covers.
std::pair<AxisSpan, uint64_t> axisSpanOf(const std::vector<StepAtom> &digits,
                                         size_t axis,
                                         const MeshCostParams &params) {
  std::vector<StepAtom> sorted = digits;
  std::sort(
      sorted.begin(), sorted.end(),
      [](const StepAtom &a, const StepAtom &b) { return a.stride < b.stride; });
  uint64_t extent = 1;
  for (const StepAtom &digit : sorted) {
    if (digit.extent == 1)
      continue;
    if (digit.stride != extent)
      return {AxisSpan::Strided, 0};
    extent *= digit.extent;
  }
  if (extent == 1)
    return {AxisSpan::Single, 1};
  if (params.topology[axis] == AxisTopology::Ring &&
      extent == params.axisExtents[axis])
    return {AxisSpan::WholeRing, extent};
  return {AxisSpan::Run, extent};
}

} // namespace

bool admitsGroup(const std::vector<StepAtom> &digits,
                 const MeshCostParams &params) {
  if (!params.groupRule)
    return true;
  const CollectiveGroupRule &rule = *params.groupRule;
  size_t spanned = 0;
  bool anyWholeRing = false;
  uint64_t chips = 1;
  std::pair<AxisSpan, uint64_t> only{AxisSpan::Single, 1};
  for (size_t axis = 0; axis < params.numAxes(); ++axis) {
    if (params.topology[axis] == AxisTopology::Switch)
      continue;
    std::vector<StepAtom> onAxis;
    for (const StepAtom &digit : digits)
      if (digit.axis == axis)
        onAxis.push_back(digit);
    std::pair<AxisSpan, uint64_t> span = axisSpanOf(onAxis, axis, params);
    if (span.first == AxisSpan::Strided)
      return false;
    if (span.first == AxisSpan::Single)
      continue;
    ++spanned;
    only = span;
    anyWholeRing |= span.first == AxisSpan::WholeRing;
    chips *= span.second;
  }
  if (spanned == 0)
    return true;
  if (spanned == 1)
    return only.first == AxisSpan::WholeRing ||
           (only.second == 2 && rule.linkedPairs);
  return rule.multiAxisGroups && (anyWholeRing || chips % 2 == 0);
}

RingCosets ringCosetsOf(const std::vector<StepAtom> &atoms,
                        uint64_t axisExtent) {
  assert(isContiguousRun(atoms) && "a step on a ring is a contiguous run");
  RingCosets cosets{atoms.front().axis, axisExtent, atoms.front().stride, 1, 1};
  for (const StepAtom &atom : atoms) {
    cosets.stride = std::min(cosets.stride, atom.stride);
    cosets.extent *= atom.extent;
  }
  assert(axisExtent % (cosets.stride * cosets.extent) == 0 &&
         "a step's atoms are digits of its axis");
  cosets.highExtent = axisExtent / (cosets.stride * cosets.extent);
  return cosets;
}

namespace {

uint64_t groupSize(const std::vector<StepAtom> &atoms) {
  uint64_t n = 1;
  for (const StepAtom &atom : atoms)
    n *= atom.extent;
  return n;
}

// Fills the derived fields (N1: BW[a] is the port bandwidth; N4: axes are
// independent, so the slowest axis sets the transfer time) (transferTime, rho)
// from `step.volume`.
void finishStep(PrimitiveStep &step, const MeshCostParams &params) {
  step.rho.assign(params.numAxes(), 0.0);
  step.transferTime = 0;
  for (size_t a = 0; a < params.numAxes(); ++a)
    step.transferTime =
        std::max(step.transferTime, step.volume[a] / params.bandwidth[a]);
  if (step.transferTime > 0)
    for (size_t a = 0; a < params.numAxes(); ++a)
      step.rho[a] = (step.volume[a] / params.bandwidth[a]) / step.transferTime;
}

uint64_t ceilLog2(uint64_t n) {
  uint64_t k = 0;
  while ((uint64_t{1} << k) < n)
    ++k;
  return k;
}

bool isSwitch(size_t axis, const MeshCostParams &params) {
  return params.topology[axis] == AxisTopology::Switch;
}

// The progression a step's atoms form on a ring or line axis (R2).
struct RingGroup {
  // Least atom stride: the links between neighbouring members.
  uint64_t stride;
  // Number of members.
  uint64_t extent;
  // Whether the members close into a ring of their own.
  bool closed;
};

RingGroup ringGroupOf(const std::vector<StepAtom> &atoms,
                      const MeshCostParams &params) {
  assert(isContiguousRun(atoms) && "a ring or line group is a contiguous run");
  size_t axis = atoms.front().axis;
  uint64_t stride = atoms.front().stride;
  for (const StepAtom &atom : atoms)
    stride = std::min(stride, atom.stride);
  uint64_t extent = groupSize(atoms);
  bool closed = params.topology[axis] == AxisTopology::Ring &&
                stride * extent == params.axisExtents[axis];
  return {stride, extent, closed};
}

// R3's factors for one algorithm on a ring or line group.
struct RingFactors {
  // Multiplies the switch volume.
  double gamma;
  // Replaces the switch round count.
  uint64_t hops;
};

// The relay (all-gather, reduce-scatter): each member forwards what it
// receives, both ways round when the group is closed.
RingFactors relayFactors(const RingGroup &group) {
  double s = static_cast<double>(group.stride);
  return group.closed ? RingFactors{s, group.stride * (group.extent / 2)}
                      : RingFactors{2 * s, group.stride * (group.extent - 1)};
}

// Pairwise exchange: in round j each member sends to the member j positions
// on, so the busiest link carries the bisection's share and round j crosses
// the longer way on an open group.
RingFactors pairwiseFactors(const RingGroup &group) {
  double s = static_cast<double>(group.stride);
  double e = static_cast<double>(group.extent);
  uint64_t hops = 0;
  for (uint64_t j = 1; j < group.extent; ++j)
    hops += group.stride * (group.closed ? std::min(j, group.extent - j)
                                         : std::max(j, group.extent - j));
  double gamma = s * e * e / ((group.closed ? 4 : 2) * (e - 1));
  return {gamma, hops};
}

// Whether recursive doubling (all-reduce) and Bruck (all-to-all) are offered
// on `atoms`: everywhere on a switch axis, on a ring or line axis only for a
// pair or a closed group of 4 (R3).
bool offersLogRounds(const std::vector<StepAtom> &atoms,
                     const MeshCostParams &params) {
  if (isSwitch(atoms.front().axis, params))
    return true;
  RingGroup group = ringGroupOf(atoms, params);
  return group.extent == 2 || (group.closed && group.extent == 4);
}

RingFactors ringFactors(PrimitiveKind kind, FootprintAlgorithm algorithm,
                        const RingGroup &group) {
  switch (algorithm) {
  case FootprintAlgorithm::RecursiveHalving:
    return relayFactors(group);
  case FootprintAlgorithm::HalvingDoubling: {
    RingFactors relay = relayFactors(group);
    return {relay.gamma, 2 * relay.hops};
  }
  case FootprintAlgorithm::PairwiseExchange:
    return pairwiseFactors(group);
  case FootprintAlgorithm::RecursiveDoubling:
    // The all-gather's recursive doubling is priced as the relay.
    if (kind == PrimitiveKind::AllGather)
      return relayFactors(group);
    [[fallthrough]];
  case FootprintAlgorithm::Bruck: {
    if (group.extent == 2)
      return relayFactors(group);
    assert(group.closed && group.extent == 4 &&
           "log-round forms are offered on a ring only for a pair or a "
           "closed 4");
    double twice = 2.0 * static_cast<double>(group.stride);
    uint64_t hops =
        (algorithm == FootprintAlgorithm::Bruck ? 3 : 2) * group.stride;
    return {twice, hops};
  }
  case FootprintAlgorithm::DirectSend:
  case FootprintAlgorithm::Local:
    break;
  }
  llvm_unreachable("permutes and local slices are not single-axis steps");
}

// A step over one physical axis moving `volume` bytes per port (N3) in
// `rounds` rounds (N6), both as on a switch; a ring or line axis scales them
// by R3. A step that moves nothing (rounds == 0) has no latency.
PrimitiveStep singleAxisStep(PrimitiveKind kind, FootprintAlgorithm algorithm,
                             const std::vector<StepAtom> &atoms,
                             int64_t payloadIn, int64_t payloadOut,
                             double volume, uint64_t rounds,
                             const MeshCostParams &params) {
  assert(!atoms.empty() && "step without atoms");
  size_t axis = atoms.front().axis;
  assert(axis < params.numAxes() && "atom outside the mesh");
  for (const StepAtom &atom : atoms) {
    assert(atom.axis == axis && "step atoms must share one physical axis");
    (void)atom;
  }
  if (rounds != 0 && !isSwitch(axis, params)) {
    RingFactors factors =
        ringFactors(kind, algorithm, ringGroupOf(atoms, params));
    volume *= factors.gamma;
    rounds = factors.hops;
  }
  PrimitiveStep step;
  step.kind = kind;
  step.algorithm = algorithm;
  step.atoms = atoms;
  step.payloadIn = payloadIn;
  step.payloadOut = payloadOut;
  step.volume.assign(params.numAxes(), 0.0);
  step.volume[axis] = volume;
  // minimumMovePrice (KernelCostQuery.h) assumes every data-moving step pays
  // this launch.
  step.latency = rounds == 0
                     ? 0
                     : params.launchLatency + params.roundLatency[axis] *
                                                  static_cast<int64_t>(rounds);
  finishStep(step, params);
  return step;
}

// The whole ring `atoms` lie on, as one atom, when the mesh's group rule
// rejects their group and runs the ring's; nullopt when the step runs as it
// is. Only a footprint over a group wider than its axis (an irregular group's
// stand-in, HloCollectiveDecoding.h) has atoms that are no digits of the ring,
// and it runs as it is too.
std::optional<std::vector<StepAtom>>
enclosingRing(const std::vector<StepAtom> &atoms,
              const MeshCostParams &params) {
  if (admitsGroup(atoms, params))
    return std::nullopt;
  size_t axis = atoms.front().axis;
  uint64_t n = params.axisExtents[axis];
  RingGroup group = ringGroupOf(atoms, params);
  if (params.topology[axis] != AxisTopology::Ring ||
      n % (group.stride * group.extent) != 0)
    return std::nullopt;
  std::vector<StepAtom> ring{{axis, atoms.front().atom, n, 1}};
  if (!admitsGroup(ring, params))
    return std::nullopt;
  return ring;
}

// `carrier`, the footprint of what a realization emits, as the step over
// `atoms` it realizes.
PrimitiveStep asRealization(PrimitiveStep carrier,
                            const std::vector<StepAtom> &atoms,
                            int64_t payloadIn, int64_t payloadOut,
                            Realization realization) {
  carrier.atoms = atoms;
  carrier.payloadIn = payloadIn;
  carrier.payloadOut = payloadOut;
  carrier.realization = realization;
  return carrier;
}

// Ties go to `bandwidthOptimal`.
PrimitiveStep cheaper(PrimitiveStep bandwidthOptimal, PrimitiveStep other) {
  return other.isolatedDuration() < bandwidthOptimal.isolatedDuration()
             ? other
             : bandwidthOptimal;
}

} // namespace

PrimitiveStep allReduceFootprint(const std::vector<StepAtom> &atoms,
                                 int64_t payload,
                                 const MeshCostParams &params) {
  uint64_t n = groupSize(atoms);
  if (std::optional<std::vector<StepAtom>> ring = enclosingRing(atoms, params))
    return asRealization(
        allReduceFootprint(*ring, payload * (ring->front().extent / n), params),
        atoms, payload, payload, Realization::EnclosingSlots);
  uint64_t k = ceilLog2(n);
  PrimitiveStep halvingDoubling = singleAxisStep(
      PrimitiveKind::AllReduce, FootprintAlgorithm::HalvingDoubling, atoms,
      payload, payload, 2.0 * payload * (n - 1) / n, 2 * k, params);
  if (!offersLogRounds(atoms, params))
    return halvingDoubling;
  PrimitiveStep recursiveDoubling = singleAxisStep(
      PrimitiveKind::AllReduce, FootprintAlgorithm::RecursiveDoubling, atoms,
      payload, payload, 1.0 * payload * k, k, params);
  return cheaper(halvingDoubling, recursiveDoubling);
}

PrimitiveStep reduceScatterFootprint(const std::vector<StepAtom> &atoms,
                                     int64_t payload,
                                     const MeshCostParams &params) {
  uint64_t n = groupSize(atoms);
  assert(payload % n == 0 && "reduce-scatter payload must divide by n");
  if (std::optional<std::vector<StepAtom>> ring = enclosingRing(atoms, params))
    return asRealization(
        reduceScatterFootprint(*ring, payload * (ring->front().extent / n),
                               params),
        atoms, payload, payload / n, Realization::EnclosingSlots);
  return singleAxisStep(
      PrimitiveKind::ReduceScatter, FootprintAlgorithm::RecursiveHalving, atoms,
      payload, payload / n, 1.0 * payload * (n - 1) / n, ceilLog2(n), params);
}

PrimitiveStep allGatherFootprint(const std::vector<StepAtom> &atoms,
                                 int64_t payload,
                                 const MeshCostParams &params) {
  uint64_t n = groupSize(atoms);
  if (std::optional<std::vector<StepAtom>> ring = enclosingRing(atoms, params))
    return asRealization(allGatherFootprint(*ring, payload, params), atoms,
                         payload, payload * n, Realization::EnclosingGather);
  return singleAxisStep(
      PrimitiveKind::AllGather, FootprintAlgorithm::RecursiveDoubling, atoms,
      payload, payload * n, 1.0 * payload * (n - 1), ceilLog2(n), params);
}

PrimitiveStep allToAllFootprint(const std::vector<StepAtom> &atoms,
                                int64_t payload, const MeshCostParams &params) {
  uint64_t n = groupSize(atoms);
  if (std::optional<std::vector<StepAtom>> ring = enclosingRing(atoms, params))
    return asRealization(
        allToAllFootprint(*ring, payload * (ring->front().extent / n), params),
        atoms, payload, payload, Realization::EnclosingSlots);
  uint64_t k = ceilLog2(n);
  PrimitiveStep pairwise = singleAxisStep(
      PrimitiveKind::AllToAll, FootprintAlgorithm::PairwiseExchange, atoms,
      payload, payload, 1.0 * payload * (n - 1) / n, n - 1, params);
  if (!offersLogRounds(atoms, params))
    return pairwise;
  PrimitiveStep bruck =
      singleAxisStep(PrimitiveKind::AllToAll, FootprintAlgorithm::Bruck, atoms,
                     payload, payload, 0.5 * payload * k, k, params);
  return cheaper(pairwise, bruck);
}

namespace {

// permuteFootprint's step, with each atom's volume scaled by gamma[i] and its
// axis's round latency paid hops[i] times (the most of the axis's crossing
// atoms).
PrimitiveStep scaledPermute(const std::vector<StepAtom> &atoms,
                            const std::vector<double> &changeFraction,
                            const std::vector<double> &gamma,
                            const std::vector<int64_t> &hops, int64_t payload,
                            const MeshCostParams &params) {
  assert(changeFraction.size() == atoms.size());
  PrimitiveStep step;
  step.kind = PrimitiveKind::Permute;
  step.algorithm = FootprintAlgorithm::DirectSend;
  step.atoms = atoms;
  step.payloadIn = payload;
  step.payloadOut = payload;
  step.volume.assign(params.numAxes(), 0.0);
  // N5: the round latency of an axis is paid once however many atoms of the
  // step lie on it, and only by axes a message actually crosses. axisHops is
  // the hops each axis's round crosses, zero for an axis no message crosses.
  std::vector<int64_t> axisHops(params.numAxes(), 0);
  for (size_t i = 0; i < atoms.size(); ++i) {
    assert(atoms[i].axis < params.numAxes() && "atom outside the mesh");
    // A device whose digit changes sends its whole payload; the step ends
    // when the slowest such device finishes, so V is the full payload
    // whenever any device on the axis moves. changeFraction only says how
    // many devices move, which is average load, not per-port bytes (N3).
    double v =
        changeFraction[i] > 0 ? static_cast<double>(payload) * gamma[i] : 0.0;
    if (v == 0)
      continue;
    size_t axis = atoms[i].axis;
    step.volume[axis] = std::max(step.volume[axis], v);
    axisHops[axis] = std::max(axisHops[axis], hops[i]);
  }
  int64_t roundLatencySum = 0;
  bool moves = false;
  for (size_t a = 0; a < params.numAxes(); ++a)
    if (axisHops[a] > 0) {
      moves = true;
      roundLatencySum += params.roundLatency[a] * axisHops[a];
    }
  // minimumMovePrice (KernelCostQuery.h) assumes every data-moving step pays
  // this launch.
  step.latency = moves ? params.launchLatency + roundLatencySum : 0;
  finishStep(step, params);
  return step;
}

} // namespace

PrimitiveStep permuteFootprint(const std::vector<StepAtom> &atoms,
                               const std::vector<double> &changeFraction,
                               int64_t payload, const MeshCostParams &params) {
  return scaledPermute(atoms, changeFraction,
                       std::vector<double>(atoms.size(), 1.0),
                       std::vector<int64_t>(atoms.size(), 1), payload, params);
}

double permuteSwapChangeFraction(uint64_t e) { return 1.0 - 1.0 / e; }

bool admitsPermuteMove(const std::vector<int64_t> &move,
                       const MeshCostParams &params) {
  if (!params.groupRule || !params.groupRule->linkedPermutes)
    return true;
  size_t crossed = 0;
  for (size_t axis = 0; axis < params.numAxes(); ++axis) {
    if (move[axis] == 0 || isSwitch(axis, params))
      continue;
    ++crossed;
    int64_t distance = std::abs(move[axis]);
    bool wraps = params.topology[axis] == AxisTopology::Ring &&
                 params.groupRule->wraparoundPairs &&
                 distance == static_cast<int64_t>(params.axisExtents[axis]) - 1;
    if (distance != 1 && !wraps)
      return false;
  }
  return crossed <= 1;
}

bool admitsPermute(const std::vector<StepAtom> &atoms,
                   const std::vector<size_t> &sources,
                   const MeshCostParams &params) {
  if (!params.groupRule || !params.groupRule->linkedPermutes)
    return true;
  // Every assignment of the atoms' digits, as an odometer. A device's move on
  // an axis depends on its digits of the step's atoms only.
  std::vector<uint64_t> digits(atoms.size(), 0);
  while (true) {
    std::vector<int64_t> move(params.numAxes(), 0);
    for (size_t i = 0; i < atoms.size(); ++i)
      move[atoms[i].axis] += (static_cast<int64_t>(digits[sources[i]]) -
                              static_cast<int64_t>(digits[i])) *
                             static_cast<int64_t>(atoms[i].stride);
    if (!admitsPermuteMove(move, params))
      return false;
    size_t i = 0;
    while (i < atoms.size() && ++digits[i] == atoms[i].extent)
      digits[i++] = 0;
    if (i == atoms.size())
      return true;
  }
}

namespace {

// The atoms a permute's exchanges run over, in order (swapFootprint): per
// cycle i1 <- i2 <- ... <- ik of `sources`, i1, ik, ..., i2, i1. Any atom of
// a cycle can be its i1, the one exchanged twice, so it is the atom whose
// exchange costs least.
std::vector<size_t> exchangeOrder(const std::vector<size_t> &sources,
                                  const std::vector<int64_t> &cost) {
  std::vector<size_t> order;
  std::vector<bool> seen(sources.size(), false);
  for (size_t start = 0; start < sources.size(); ++start) {
    if (seen[start] || sources[start] == start)
      continue;
    std::vector<size_t> cycle;
    for (size_t i = start; !seen[i]; i = sources[i]) {
      seen[i] = true;
      cycle.push_back(i);
    }
    std::rotate(
        cycle.begin(),
        llvm::min_element(
            cycle, [&](size_t a, size_t b) { return cost[a] < cost[b]; }),
        cycle.end());
    order.push_back(cycle.front());
    for (size_t k = cycle.size() - 1; k >= 1; --k)
      order.push_back(cycle[k]);
    order.push_back(cycle.front());
  }
  return order;
}

} // namespace

PrimitiveStep swapFootprint(const std::vector<StepAtom> &atoms, int64_t payload,
                            const MeshCostParams &params,
                            const std::vector<size_t> &sources) {
  std::vector<size_t> shift(atoms.size());
  for (size_t i = 0; i < atoms.size(); ++i)
    shift[i] = (i + 1) % atoms.size();
  const std::vector<size_t> &from = sources.empty() ? shift : sources;
  assert(from.size() == atoms.size() && "one source per atom");
  if (!admitsPermute(atoms, from, params)) {
    PrimitiveStep step;
    step.kind = PrimitiveKind::Permute;
    step.algorithm = FootprintAlgorithm::PairwiseExchange;
    step.realization = Realization::Exchanges;
    step.atoms = atoms;
    step.payloadIn = payload;
    step.payloadOut = payload;
    step.volume.assign(params.numAxes(), 0.0);
    std::vector<double> busy(params.numAxes(), 0.0);
    std::vector<PrimitiveStep> exchanges;
    std::vector<int64_t> cost;
    for (const StepAtom &atom : atoms) {
      exchanges.push_back(allToAllFootprint({atom}, payload, params));
      cost.push_back(exchanges.back().isolatedDuration());
    }
    for (size_t i : exchangeOrder(from, cost)) {
      const PrimitiveStep &part = exchanges[i];
      step.latency += part.latency;
      step.transferTime += part.transferTime;
      for (size_t a = 0; a < params.numAxes(); ++a) {
        step.volume[a] += part.volume[a];
        busy[a] += part.volume[a] / params.bandwidth[a];
      }
      step.parts.push_back(part);
    }
    // The parts run one after another, so each axis is busy for the sum of
    // its parts' transfers out of the sum of their transfer times.
    step.rho.assign(params.numAxes(), 0.0);
    if (step.transferTime > 0)
      for (size_t a = 0; a < params.numAxes(); ++a)
        step.rho[a] = busy[a] / step.transferTime;
    return step;
  }
  std::vector<double> changeFraction, gamma;
  std::vector<int64_t> hops;
  for (const StepAtom &atom : atoms) {
    changeFraction.push_back(permuteSwapChangeFraction(atom.extent));
    if (atom.extent != 2 || isSwitch(atom.axis, params)) {
      gamma.push_back(1.0);
      hops.push_back(1);
      continue;
    }
    // A pair swap is the relay of a group of 2 (R3's swap row).
    RingFactors factors = relayFactors(ringGroupOf({atom}, params));
    gamma.push_back(factors.gamma);
    hops.push_back(static_cast<int64_t>(factors.hops));
  }
  return scaledPermute(atoms, changeFraction, gamma, hops, payload, params);
}

PrimitiveStep localSliceFootprint(const std::vector<StepAtom> &atoms,
                                  int64_t payloadIn, int64_t payloadOut,
                                  const MeshCostParams &params) {
  PrimitiveStep step;
  step.kind = PrimitiveKind::LocalSlice;
  step.algorithm = FootprintAlgorithm::Local;
  step.atoms = atoms;
  step.payloadIn = payloadIn;
  step.payloadOut = payloadOut;
  step.volume.assign(params.numAxes(), 0.0);
  finishStep(step, params);
  return step;
}

namespace {

void printNumbers(llvm::raw_ostream &os, const std::vector<double> &values) {
  os << "[";
  for (size_t i = 0; i < values.size(); ++i)
    os << (i ? ", " : "") << llvm::format("%g", values[i]);
  os << "]";
}

} // namespace

std::string describeStep(const PrimitiveStep &step) {
  std::string message;
  llvm::raw_string_ostream os(message);
  os << toString(step.kind) << "\n";
  if (step.realization != Realization::Direct)
    os << "realization: " << toString(step.realization) << "\n";
  auto printAtoms = [&](const PrimitiveStep &printed) {
    for (const StepAtom &atom : printed.atoms)
      os << " axis" << atom.axis << "." << atom.atom << "(x" << atom.extent
         << ")";
  };
  os << "atoms:";
  printAtoms(step);
  if (!step.parts.empty()) {
    os << "\nparts:";
    for (const PrimitiveStep &part : step.parts) {
      os << " " << toString(part.kind);
      if (part.realization != Realization::Direct)
        os << " " << toString(part.realization);
      printAtoms(part);
      os << ";";
    }
  }
  os << "\npayload: " << step.payloadIn << " -> " << step.payloadOut << "\n";
  os << "latency: " << step.latency << "\n";
  os << "V: ";
  printNumbers(os, step.volume);
  os << "\nrho: ";
  printNumbers(os, step.rho);
  os << "\nduration: " << step.isolatedDuration() << "\n";
  return message;
}

} // namespace mlir::enzyme::distributed
