#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_COLLECTIVE_COST_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_COLLECTIVE_COST_H

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace mlir::enzyme::distributed {

// Closed-form cost footprints of the primitive collectives a decomposed
// distributed.Collective is made of.
//
// Everything here is a plain value type with no MLIR values, operations or
// types. PrimitiveStep in particular is consumed by cost models outside this
// file, so its field names are stable.
//
// Units
// -----
// Latency is an integer count of nanoseconds. Bandwidth is bytes per
// nanosecond, kept as a float since real ports rarely land on an exact
// integer byte rate.
//   - latency is exact: it is built entirely from integer round/launch
//     latencies.
//   - transfer time is bandwidth-derived and stays a float until
//     isolatedDuration() rounds the sum to the nearest nanosecond, once.
//   - the sub-nanosecond precision this loses is immaterial next to the
//     model's other approximations, as long as the values involved are at
//     least in the hundreds of nanoseconds.
//
// Network model
// -------------
// Every footprint formula rests on the assumptions below. Each formula's
// comment names the labels it depends on and what would change if one of them
// were replaced, so the model can be altered assumption by assumption.
//   N1  A switch axis is fully connected: any two devices on it communicate
//       at equal cost through a port of bandwidth BW[a] per device. Ring and
//       line axes follow R1..R3 below instead.
//   N2  Log-round algorithms (recursive halving and doubling, Bruck) are
//       available on every switch axis and take ceil(log2 n) rounds, also for
//       group sizes that are not powers of two.
//   N3  V[a] is the bytes one device sends (and receives) through its port on
//       axis a. Steps do not contend or share ports with each other; sharing
//       is a matter for whatever composes steps.
//   N4  A device's traffic on different axes is independent, with no shared
//       injection limit.
//   N5  Multi-axis routing is dimension ordered: a message that changes
//       several axes' digits crosses each of those axes, using that axis's
//       port and paying that axis's round latency. Only a permute spans axes.
//   N6  One launch latency per collective and one round latency per axis.
//       They come from the physical mesh's optional metadata, with uniform
//       constants as defaults.
//   N7  Payload bytes are the only size input: no message-size-dependent
//       bandwidth, protocol switch or minimum message size.
//   N8  Combining values in a reduction is free; compute is not modelled.
//   N9  Where an algorithm is chosen inside a footprint (all-reduce,
//       all-to-all), the criterion is the isolated duration
//       L + max_a V[a] / BW[a], ties going to the bandwidth-optimal form.
//
// Quantities
// ----------
//   V[a]   per-port bytes on axis a during the step (N3).
//   L      latency: launch latency plus round latency times rounds (N6).
//   The isolated duration of a step is L + max_a V[a] / BW[a]. Its relative
//   demand rho[a] = (V[a] / BW[a]) / max_b (V[b] / BW[b]) says what fraction
//   of the step's slowest-axis time each axis is busy, which is what a
//   contention model needs to overlap other work into the unused headroom.
//
// All-reduce, reduce-scatter, all-gather and all-to-all steps run over one
// physical axis. A collective spanning several axes is a chain of such steps.
//
// Ring and line axes
// ------------------
// On a Ring or Line axis each device links only to its neighbours in axis
// order. The formulas below are the switch ones (N1, N2) scaled per algorithm.
//   R1  A device's port is its two outgoing links, each of bandwidth BW[a] / 2,
//       so BW[a] means the same on every topology. Traffic with two shortest
//       routes splits evenly over both.
//   R2  A step's atoms on the axis, sorted by stride, form a contiguous run
//       (isContiguousRun): a progression of e members at stride s, the least
//       atom stride, e the product of the extents. The group is closed when
//       the axis is a Ring and s * e is the axis extent, so its members form a
//       ring of their own; otherwise it is open, a line whose end links carry
//       its traffic one way.
//   R3  The switch volume is multiplied by gamma, giving port-equivalent
//       bytes: the busiest link's load as if spread over the whole port, so
//       V[a] / BW[a] stays the transfer time. Hops replace the switch round
//       count: an axis's round latency is paid per link a round crosses.
//
//   Per algorithm, gamma and hops:
//   - relay (all-gather, reduce-scatter): gamma s closed, 2 s open; hops
//     s floor(e / 2) closed, s (e - 1) open.
//   - halving-doubling all-reduce: the relay's gamma and twice its hops.
//   - pairwise all-to-all: gamma s e^2 / (4 (e - 1)) closed and
//     s e^2 / (2 (e - 1)) open, the bisection's share; hops summed over
//     rounds j = 1..e-1, s min(j, e - j) closed and s max(j, e - j) open.
//   - recursive-doubling all-reduce and Bruck all-to-all, e = 2: as the
//     relay.
//   - recursive-doubling all-reduce, closed e = 4: gamma 2 s, 2 s hops (a
//     2-cube, each round on one link of the port, pairing by Gray code).
//   - Bruck all-to-all, closed e = 4: gamma 2 s, 3 s hops.
//   - swapFootprint's extent-2 atom: gamma s closed, 2 s open; s hops.
//     Several swapped atoms on one axis take the largest gamma and the most
//     hops over them, an upper bound: the exact distance is that between
//     their strides (mod n on a ring).
//
// Recursive doubling and Bruck are offered on no other ring or line group, so
// small collectives on rings of 8 or more pay the relay's or pairwise
// exchange's hops. The printed algorithm keeps the switch name (an all-gather
// on a ring prints recursive-doubling but is priced as the relay). A ring of 2
// at stride 1 is closed with gamma 1 and prices as a switch.
//
// Groups the runtime does not run
// -------------------------------
// When the mesh has a CollectiveGroupRule, a single-axis step whose group the
// rule rejects (admitsGroup) is realized over the whole Ring axis it lies on,
// the enclosing ring, as long as the rule runs that ring:
//   - The step's group is a contiguous run of e members at stride s (R2), so
//     the ring of n devices holds k = n / e such groups, its cosets: device
//     coordinate h s e + q s + c, with q the step's digit, c < s the digit
//     below it and h < n / (s e) the digit above (RingCosets). All cosets
//     ride one enclosing collective, each in its own place.
//   - all-gather: gather over the ring and keep the device's own coset
//     (Realization::EnclosingGather), payload S.
//   - all-reduce, reduce-scatter, all-to-all: the payload in the device's own
//     coset's slot of k, the reduction's identity (or, for an all-to-all, any
//     value) in the others, the collective over the ring, then the own slot
//     kept (Realization::EnclosingSlots), payload k S.
// A realization costs the plain footprint of the collective it emits, which
// is what the exported-program scorer charges when it decodes that op, so the
// search and the scorer price the same program. The step keeps its kind,
// atoms and payloads, so the decomposer's search and its chain model see the
// step they asked for. A rejected group with no enclosing ring that the rule
// runs (a Line axis) keeps the plain step.

// How the devices of one physical mesh axis are connected (PhysicalMeshOp's
// axis_topologies). The footprints price a Switch axis by N1 and N2 and a Ring
// or Line axis by R1..R3.
enum class AxisTopology {
  // Every pair of devices is one hop apart.
  Switch,
  // Each device links to its two neighbours in axis order, the last to the
  // first.
  Ring,
  // A ring without the link between the last device and the first.
  Line,
};

const char *toString(AxisTopology topology);

// Which collective groups the runtime runs (PhysicalMeshOp's
// collective_groups): those whose chips one cycle of direct links visits, as
// on Trainium2's NeuronLink torus. A chip is a device's coordinates on the
// Ring and Line axes; Switch axes never restrict a group. One chip, and two
// chips one link apart, also count. The fields below relax or tighten the rule
// where hardware behavior differs from the default.
struct CollectiveGroupRule {
  // A group of two linked chips that is not a whole ring is run.
  bool linkedPairs = true;
  // Two chips joined only by a ring's wraparound link are linked.
  bool wraparoundPairs = true;
  // A group spanning several Ring or Line axes is run when a cycle of links
  // visits its chips; otherwise only single-axis groups are.
  bool multiAxisGroups = true;
  // A permute is run only when each of its pairs joins linked chips or two
  // devices of one chip; otherwise every permute is.
  bool linkedPermutes = true;
};

// Bandwidth and latency of a physical mesh, indexed by physical axis.
//
// The vectors are public so a caller can build parameters from any source.
// meshCostParamsFromPhysicalMesh (MeshCostMetadata.h) reads them from a
// physical mesh; the extents-only constructor gives uniform parameters that
// make hand computation easy.
//
// Latency model (N6): a collective takes some number of rounds (see the
// footprint functions), each costing the per-round latency of its axis, on top
// of one launch latency. A group of size 1 launches nothing and has zero
// latency.
struct MeshCostParams {
  // Extent of each physical mesh axis. The closed forms read it only to tell
  // whether a group on a Ring axis is closed (R2).
  std::vector<uint64_t> axisExtents;
  // Bytes per nanosecond of one device's port on each axis (N1, R1).
  std::vector<double> bandwidth;
  // Nanoseconds of one communication round on each axis.
  std::vector<int64_t> roundLatency;
  // Nanoseconds of fixed cost to launch any collective that moves data.
  int64_t launchLatency;
  // How each axis's devices are connected; both constructors make every axis
  // a Switch.
  std::vector<AxisTopology> topology;
  // The groups the runtime runs; unset (both constructors) runs every group.
  std::optional<CollectiveGroupRule> groupRule;

  // SI-derived defaults: an InfiniBand NDR class port (400 Gb/s, i.e. 50 GB/s
  // per direction), a 1 us hop and a 5 us collective launch, so an
  // unannotated mesh models a uniform scale-out cluster.
  static constexpr double kDefaultBandwidth = 50.0;
  static constexpr int64_t kDefaultRoundLatency = 1000;
  static constexpr int64_t kDefaultLaunchLatency = 5000;

  // Uniform parameters: every axis has the default bandwidth and round
  // latency, and a launch costs the default launch latency.
  explicit MeshCostParams(std::vector<uint64_t> axisExtents);

  // Explicit per-axis parameters; the three vectors have one entry per axis.
  MeshCostParams(std::vector<uint64_t> axisExtents,
                 std::vector<double> bandwidth,
                 std::vector<int64_t> roundLatency, int64_t launchLatency);

  size_t numAxes() const { return axisExtents.size(); }
};

enum class PrimitiveKind {
  AllReduce,
  ReduceScatter,
  AllGather,
  AllToAll,
  Permute,
  // A device-local slice of a replicated dimension. It communicates nothing,
  // so chain assembly can treat every stage of a decomposition uniformly.
  LocalSlice,
};

const char *toString(PrimitiveKind kind);

// The algorithm a footprint prices its step with. Kinds that choose between
// algorithms (N9) record the one chosen; the others have a fixed algorithm.
enum class FootprintAlgorithm {
  // All-reduce as recursive-halving reduce-scatter then recursive-doubling
  // all-gather.
  HalvingDoubling,
  // Used by all-reduce, which exchanges the whole payload each round, and by
  // all-gather.
  RecursiveDoubling,
  // Used by reduce-scatter.
  RecursiveHalving,
  // All-to-all, one peer per round.
  PairwiseExchange,
  // All-to-all in log rounds.
  Bruck,
  // Permute: one round of direct sends.
  DirectSend,
  // Local slice: nothing moves.
  Local,
};

const char *toString(FootprintAlgorithm algorithm);

// How a step is carried out when the runtime does not run its group (see
// "Groups the runtime does not run").
enum class Realization {
  // As the step's own collective over its own group.
  Direct,
  // An all-gather over the enclosing ring, keeping the device's own coset.
  EnclosingGather,
  // The step's collective over the enclosing ring on one slot per coset.
  EnclosingSlots,
  // A permute as all-to-alls through a scratch split of the payload, each
  // exchanging one atom's digit with the scratch digit (PrimitiveStep::parts).
  Exchanges,
};

const char *toString(Realization realization);

// A mesh atom a step communicates over. `atom` indexes the axis's atoms as in
// AtomLabel, so consumers can relate a step to a NormalizedCollective.
//
// `stride` is the atom's own stride within its physical axis's mixed-radix
// coordinate (matching MeshAtom::stride, NormalizedCollective.h): axis
// coordinate c = sum_i digit_i * atoms[i].stride over the axis's atoms, atoms
// stored major-first (index 0 has the largest stride). A device's flat id
// contribution from this atom is `stride * axisIdStride` (PhysicalCommAxisType
// idStride), so a consumer building a replica group or a device-id-dependent
// offset from a StepAtom that is a genuine sub-portion of its physical axis
// (several atoms sharing one axis) needs this field, not just `extent`, to
// know which devices the atom actually names.
struct StepAtom {
  size_t axis;
  size_t atom;
  uint64_t extent;
  uint64_t stride;
};

// One primitive collective with its footprint.
struct PrimitiveStep {
  PrimitiveKind kind;
  FootprintAlgorithm algorithm = FootprintAlgorithm::Local;
  // How the step is carried out. The other fields describe the step itself;
  // only the price (latency, volume, rho, transferTime) and `algorithm` are
  // those of what the realization emits.
  Realization realization = Realization::Direct;
  // The atoms the step communicates over. Atoms sharing a physical axis
  // count once toward that axis's volume.
  std::vector<StepAtom> atoms;
  // For Realization::Exchanges, the all-to-alls it emits in order, each over
  // one atom of the step; empty otherwise.
  std::vector<PrimitiveStep> parts;
  // Per-device bytes before and after the step.
  int64_t payloadIn = 0;
  int64_t payloadOut = 0;
  // Launch plus per-round latency, in nanoseconds. Built entirely from the
  // mesh's integer round/launch latencies, so this is always exact.
  int64_t latency = 0;
  // Per-port bytes on each physical axis (N3), indexed by axis; zero for axes
  // the step does not touch.
  std::vector<double> volume;
  // Relative demand per axis, in [0, 1]; all zero when the step moves no data.
  std::vector<double> rho;
  // max_a V[a] / BW[a], in nanoseconds: the time the slowest axis is busy.
  // Kept as a float since it is bandwidth-derived; isolatedDuration() is the
  // one place it gets rounded.
  double transferTime = 0;

  // L + max_a V[a] / BW[a], rounded to the nearest nanosecond.
  int64_t isolatedDuration() const {
    return latency + std::llround(transferTime);
  }
};

// Whether `atoms`, sorted by stride, form one contiguous run: each atom's
// stride is the previous one's times its extent. The atoms must lie on one
// physical axis.
bool isContiguousRun(const std::vector<StepAtom> &atoms);

// Whether the runtime runs a collective over the product group of `digits`,
// read as device digits (axis, stride, extent; `atom` is ignored) that may lie
// on several axes, under the mesh's CollectiveGroupRule. Without a rule every
// group is run. With one, per Ring or Line axis the group's coordinates are a
// single one, a run of consecutive ones, the whole ring, or strided (anything
// else). The group is run when no axis is strided and:
//   - on at most one axis it is not a single coordinate, and there it is the
//     whole ring, or a run of two that linkedPairs allows; or
//   - it spans several axes, multiAxisGroups allows that, and one of them is
//     a whole ring or the group's chip count is even (a cylinder and a grid of
//     even size have a Hamiltonian cycle).
bool admitsGroup(const std::vector<StepAtom> &digits,
                 const MeshCostParams &params);

// The cosets that share an enclosing ring with a step over `atoms`, one
// contiguous run on an axis of extent `axisExtent` (see "Groups the runtime
// does not run"). A device's ring coordinate is
// high * (stride * extent) + q * stride + low.
struct RingCosets {
  size_t axis;
  // n, the ring's extent.
  uint64_t axisExtent;
  // s: the least stride of the step's atoms, and the extent of the digit
  // below them.
  uint64_t stride;
  // e: the number of members of the step's group.
  uint64_t extent;
  // The extent of the digit above the step's atoms, n / (s e).
  uint64_t highExtent;

  // k = n / e: how many groups share the ring.
  uint64_t count() const { return stride * highExtent; }
};

RingCosets ringCosetsOf(const std::vector<StepAtom> &atoms,
                        uint64_t axisExtent);

// Footprints. `atoms` lists the mesh atoms of the communicating group, and the
// group size n is the product of their extents. For every kind but permute all
// atoms must lie on one physical axis (asserted). Atom strides do not matter
// on a switch axis, so there the atoms need not be contiguous; on a ring or
// line axis they must be (R2, asserted). `payload` is the per-device input
// bytes of the step, S. For n = 1 every footprint has zero volume and latency.
// The formulas are a switch axis's; a ring or line axis scales them by R3.
// All-reduce, reduce-scatter, all-gather and all-to-all over a group the
// mesh's CollectiveGroupRule rejects are realized over the enclosing ring and
// priced as what that emits (see "Groups the runtime does not run").
// With k = ceil(log2 n):

// All-reduce: the cheaper of two algorithms (N9, ties to the first).
// Depends on N1 (any pair can exchange directly, so halving and doubling need
// no multi-hop), N2 (round counts), N3, N6, N7 and N8.
//   halving + doubling (reduce-scatter then all-gather): 2k rounds,
//     V = 2 S (n - 1) / n
//   recursive doubling (exchange the whole payload each round): k rounds,
//     V = S k
// Output payload S. On a ring or line axis recursive doubling is offered only
// where R3's table has a row.
PrimitiveStep allReduceFootprint(const std::vector<StepAtom> &atoms,
                                 int64_t payload, const MeshCostParams &params);

// Reduce-scatter (recursive halving): k rounds, V = S (n - 1) / n, S the input
// payload. Output payload S / n (S must be divisible by n). Depends on N1, N2,
// N3, N6, N7, N8.
PrimitiveStep reduceScatterFootprint(const std::vector<StepAtom> &atoms,
                                     int64_t payload,
                                     const MeshCostParams &params);

// All-gather (recursive doubling): k rounds. Each device receives (n - 1)
// shards, so V = payloadIn (n - 1) = payloadOut (n - 1) / n. Output payload
// n * payloadIn. The (n - 1) / n factor applies to the larger output side;
// `payload` here is the small input shard. Depends on N1, N2, N3, N6, N7.
PrimitiveStep allGatherFootprint(const std::vector<StepAtom> &atoms,
                                 int64_t payload, const MeshCostParams &params);

// All-to-all: the cheaper of two algorithms (N9, ties to the first). Depends
// on N1 (pairwise exchange needs a direct path to every peer), N2 (Bruck
// rounds), N3, N6, N7.
//   pairwise exchange: n - 1 rounds, V = S (n - 1) / n
//   Bruck: k rounds, V = (S / 2) k
// Output payload S. S is the input payload. Bruck trades volume for rounds; a
// model with size-dependent protocols (replacing N7) could shift the
// crossover. On a ring or line axis Bruck is offered only where R3's table has
// a row.
PrimitiveStep allToAllFootprint(const std::vector<StepAtom> &atoms,
                                int64_t payload, const MeshCostParams &params);

// Permute: one round in which a fraction of devices send their whole payload.
// Depends on N1, N3, N4, N5, N6. A message may cross several axes, so the
// round costs the launch latency plus the SUM of the round latencies of the
// axes with a nonzero change fraction (N5); with a non-dimension-ordered
// route it would be a max instead.
// V[a] = S on every axis with a nonzero changeFraction[a], the fraction of
// devices whose digit on the step's atom over axis a changes: a moving device
// sends its whole payload, and the step lasts as long as its slowest device.
// The caller supplies the fraction per atom (parallel to `atoms`); for two
// atoms of equal extent e swapping digits it is permuteSwapChangeFraction(e)
// on both. Ring and line axes are priced as switch axes here: a declared
// permute's fractions carry no distance.
PrimitiveStep permuteFootprint(const std::vector<StepAtom> &atoms,
                               const std::vector<double> &changeFraction,
                               int64_t payload, const MeshCostParams &params);

// Fraction of devices whose digit changes when two digits of extent `e` swap
// values: those whose two digits differ, 1 - 1 / e.
double permuteSwapChangeFraction(uint64_t e);

// A permute that moves digits between atoms of one extent (a swap, a cycle or
// a path's shift, as the collective decomposer builds them): permuteFootprint
// with permuteSwapChangeFraction(extent) on every atom. An extent-2 atom on a
// ring or line axis takes R3's swap row: its volume scaled by gamma, and the
// axis's round latency paid per hop. Several swapped atoms on one axis are
// priced as an upper bound, the largest gamma and the most hops over them;
// the exact distance is that between their strides, mod n on a ring. Wider
// atoms move devices different distances and keep the switch price.
//
// `sources` says which atom's digit each atom takes (atom i takes the digit
// atom sources[i] held); empty means each atom takes the next one's digit,
// the last the first's, which for two atoms is a swap.
//
// When the mesh's CollectiveGroupRule rejects the permute (admitsPermute), it
// is realized as exchanges (Realization::Exchanges): with a scratch digit D
// splitting the payload by the atoms' extent, an all-to-all over atom x with
// D swaps the digits of x and D, and a cycle i1 <- i2 <- ... <- ik of
// `sources` is the k + 1 exchanges with i1, ik, ..., i2, i1, its i1 the atom
// whose exchange costs least. Each exchange is a single-axis all-to-all over
// one atom, itself realized if its group is rejected, and the step costs
// their sum: their latencies and transfer times added.
PrimitiveStep swapFootprint(const std::vector<StepAtom> &atoms, int64_t payload,
                            const MeshCostParams &params,
                            const std::vector<size_t> &sources = {});

// Whether the runtime runs a permute that moves, on every device, atom
// sources[i]'s digit to atom i (see swapFootprint), under the mesh's
// CollectiveGroupRule: with linkedPermutes, each device's target must differ
// from it on at most one Ring or Line axis, by one link (the wraparound link
// counting when wraparoundPairs allows). Without a rule, or without
// linkedPermutes, every permute is run.
bool admitsPermute(const std::vector<StepAtom> &atoms,
                   const std::vector<size_t> &sources,
                   const MeshCostParams &params);

// Whether the runtime runs a permute pair whose devices' coordinates differ by
// `move`, one entry per physical axis, under the rule of admitsPermute.
bool admitsPermuteMove(const std::vector<int64_t> &move,
                       const MeshCostParams &params);

// Device-local slice: zero cost, payload shrinks from `payloadIn` to
// `payloadOut`.
PrimitiveStep localSliceFootprint(const std::vector<StepAtom> &atoms,
                                  int64_t payloadIn, int64_t payloadOut,
                                  const MeshCostParams &params);

// Multi-line text report of a step: kind, atoms, payloads, latency, per-axis
// volume and demand, and isolated duration. The format used by the debug
// passes that print footprints.
std::string describeStep(const PrimitiveStep &step);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_COLLECTIVE_COST_H
