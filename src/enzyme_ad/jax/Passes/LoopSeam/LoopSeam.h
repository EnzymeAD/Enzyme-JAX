//===- LoopSeam.h - Cross-iteration transformations of kernel loops -------===//
//===----------------------------------------------------------------------===//
//
// Rewrites host loops that launch fixed affine `enzymexla.gpu_wrapper` kernel
// sequences and swap two state buffers, after checking and costing plans.
//
//   LoopSeamAnalysis.cpp  accesses, dependences and host facts (LoopInfo)
//   Carry.cpp             producers, uses and host events (SourceModel)
//   RegionLaunch.cpp      launches over the domain or slabs (G, L2)
//   TemporalBlocking.cpp  temporal kernels (R, RL2)
//   Speculation.cpp       speculation across an exit decision
//   Legality.cpp          checks on bodies, schedules and control
//   Realize.cpp           model of the emitted run (Realization)
//   Obligations.cpp       checks on the realization and emitter templates
//   CostModel.cpp         estimated time
//   LoopSeamPass.cpp      candidate selection and guarded rewriting
//
//===----------------------------------------------------------------------===//

#ifndef ENZYMEXLA_PASSES_LOOPSEAM_LOOPSEAM_H
#define ENZYMEXLA_PASSES_LOOPSEAM_LOOPSEAM_H

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "src/enzyme_ad/jax/Dialect/Ops.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

#include <memory>
#include <array>
#include <optional>
#include <string>
#include <variant>

namespace mlir {
namespace enzyme {
namespace loopseam {

//===----------------------------------------------------------------------===//
// Recovered facts
//===----------------------------------------------------------------------===//

enum class BaseRole {
  /// One of the two exchanged state buffers.
  State,
  /// Read by some kernel and written by none.
  Invariant,
  /// Written by a kernel and outside the exchanged state.
  Other,
};

struct Access {
  Operation *op = nullptr; // affine.load or affine.store in the kernel
  bool write = false;
  unsigned base = 0; // index into LoopInfo::bases
  /// State access: iteration t uses LoopInfo::state[(t + parity) % 2].
  unsigned parity = 0;
  Type elemType;
  int64_t elemBytes = 0;
  /// Byte offset sum(coeff[d] * iv[d]) + cst if `linear`, outermost IV first.
  SmallVector<int64_t> coeff;
  int64_t cst = 0;
  bool linear = false;
  /// Nested below the outermost affine.parallel body.
  bool conditional = false;
  /// Under control flow other than affine loops and affine.if.
  bool dataConditional = false;
  /// Polymer cannot show it writes all its domain (affine.if guards included).
  bool mayWrite = false;
  /// Estimates only. Runs per instance, the product of enclosing loopSteps.
  double runs = 1;
  /// Estimates only. An offset linear in the parallel and nested-loop IVs
  /// (`linear` false) is nestedCoeff and nestedCst over the parallel IVs plus
  /// (byte coefficient, loopSteps) per nested IV in `nested`, else empty.
  SmallVector<int64_t, 0> nestedCoeff;
  int64_t nestedCst = 0;
  SmallVector<std::pair<int64_t, double>, 0> nested;
};

/// Producer instance = consumer instance + offset, in parallel IV space.
struct Translation {
  SmallVector<int64_t> offset;
  bool operator==(const Translation &o) const { return offset == o.offset; }
};

struct Kernel {
  enzymexla::GPUWrapperOp launch; // the launch in the source loop body
  affine::AffineParallelOp par;   // its outermost parallel loop
  /// Ranges of the parallel IVs, outermost first (lower bounds are 0).
  SmallVector<int64_t> extents;
  /// Grid x, y, z and block x, y, z when all are constants, else empty.
  SmallVector<int64_t> launchDims;
  SmallVector<Access> accesses;
  /// Only affine accesses, views, scf.if and regionless effect-free ops.
  bool pointwise = true;
  std::string notPointwise;
  /// grid.x if the outer extent is grid.x * grid.y, grid.y > 1, grid.z == 1,
  /// else 0. Tiling splits a flat row into (row in plane, plane).
  int64_t planeRows = 0;
  /// Estimates only. Operations per instance, nested ones times loopSteps.
  double ops = 0;
};

/// A dependence between kernel launches. Offset recovery needs equal IV ranks.
struct Dependence {
  enum Kind { Flow, Anti, Output } kind;
  unsigned producerKernel = 0, consumerKernel = 0;
  /// Logical iterations from the producer to the consumer (0 within one).
  unsigned distance = 0;
  /// Bounds of producer minus consumer outer IV over dependent instance pairs.
  int64_t minOuter = 0, maxOuter = 0;
  /// If translationsExact, the dependence is the union of these translations.
  SmallVector<Translation> translations;
  bool translationsExact = false;
  /// The bases it passes through (of the producer's accesses).
  SmallVector<unsigned, 2> bases;
};

/// The source of a state read in a single-kernel update. `write` is empty
/// and `ambiguous` false for a slot no iteration writes.
struct ReadSource {
  unsigned access = 0;           // the read, an access of kernel 0
  std::optional<unsigned> write; // access index of the producing write
  Translation offset;            // producer = consumer + offset
  /// Neither one previous-iteration write at a fixed offset nor unwritten.
  bool ambiguous = false;
};

/// A synchronous copy `op` of the first `bytes` bytes of the updated state
/// buffer to the host after every `period` updates.
struct CarryReadback {
  Operation *op = nullptr;
  int64_t period = 1;
  int64_t bytes = 0;
};

/// Device reads and the host readback of the exchanged state.
struct StateCarry {
  SmallVector<ReadSource, 4> reads;
  std::optional<CarryReadback> readback;
};

//===----------------------------------------------------------------------===//
// The source model: what every realization of the loop must supply
//===----------------------------------------------------------------------===//

/// A host event, ids in source order. AfterLoop observes the final state.
struct HostEvent {
  enum Kind { Readback, Decision, Output, ErrorQuery, AfterLoop } kind;
  Operation *op = nullptr; // the host operation (the loop for AfterLoop)
  /// The event follows logical iteration t if t % period == phase (period - 1
  /// for a readback), or if `conditional` where a host condition holds.
  /// `order` is its preorder position in the loop's regions.
  int64_t period = 1;
  int64_t phase = 0;
  bool conditional = false;
  unsigned order = 0;
  /// Uses of carries the event reads, by operand position.
  SmallVector<unsigned, 2> operands;
};

enum class UseKind { Compute, Control, Observe, Bind };

/// A necessary use of a carry. It reads F^(t + delta) for the logical
/// iteration t of the reading instance (Compute) or the one an event follows
/// (Observe, Control, delta 1), or F^(T + delta) after the loop (Bind).
struct Use {
  UseKind kind = UseKind::Compute;
  unsigned carry = 0;
  int64_t delta = 0;
  /// Compute, one kernel: the read `access`, its `producer` at `offset`, or
  /// `unwritten` (initial contents of the source's buffer of the version), or
  /// `ambiguous`. Several kernels: the consumer `kernel` and its `dependence`.
  unsigned kernel = 0, access = 0;
  std::optional<unsigned> producer;
  Translation offset;
  bool unwritten = false, ambiguous = false;
  /// Nonzero offset, so at the domain edge the read sees unwritten slots.
  bool edge = false;
  std::optional<unsigned> dependence;
  /// Observe, Control, Bind: the event and the operand position in it.
  unsigned event = 0, operand = 0;
  /// Observe, Control: the bytes read, from the start of the buffer.
  int64_t bytes = 0;
  /// Bind: 0 for the buffer of version T, 1 for the other state buffer.
  unsigned role = 0;
  /// Bind of a written non-state base, which ends with the last value written
  /// to each byte and its entry contents elsewhere.
  std::optional<unsigned> base;
};

/// A kernel write to a carry (iteration t produces F^(t + 1)) or the initial
/// contents of a state buffer (at entry, buffers 0 and 1 hold F^0, F^-1).
struct Producer {
  enum Kind { Write, Initial } kind = Write;
  unsigned kernel = 0, access = 0; // Write
  unsigned buffer = 0;             // Initial: state buffer 0 or 1
};

/// Carry(F) = (P_F, U_F), ids of the producers and uses of logical array F.
struct Carry {
  std::string array;
  SmallVector<unsigned, 4> producers, uses;
};

/// The source loop's requirements, with stable ids (buildSourceModel).
struct SourceModel {
  SmallVector<Producer, 4> producers;
  SmallVector<Use, 8> uses;
  SmallVector<HostEvent, 4> events;
  SmallVector<Carry, 1> carries;
  /// The recovered facts the uses rest on, as "<fact> (<recovery step>)".
  /// `stated` lists what is assumed, not checked.
  SmallVector<std::string, 8> facts, stated;

  std::optional<unsigned> firstUse(UseKind kind) const;
};

enum class LoopForm {
  /// scf.while, the body in the before-region, the do-region forwarding.
  DoWhile,
  /// A unit-step scf.for or affine.for, possibly guarded by an exit flag.
  For,
};

/// A host read of device state during or after the loop.
struct Observation {
  std::string what;
  unsigned buffer = 0; // state buffer index
  /// Logical version it reads, relative to the end of the loop (0 = last).
  int64_t version = 0;
};

struct LoopInfo {
  Operation *loop = nullptr;
  Operation *func = nullptr;
  unsigned indexInFunc = 0;
  LoopForm form = LoopForm::For;

  /// Host trip count (null for For loops) times logical iterations per host
  /// iteration is T. The rewrite runs only if the host trip count is >= 1.
  Value tripCount;
  int64_t unroll = 1;

  /// Base pointers, defined outside the loop.
  SmallVector<Value> bases;
  SmallVector<BaseRole> roles;
  /// The state buffers. state[t % 2] holds version t when iteration t starts.
  unsigned state[2] = {0, 0};
  bool hasState = false;
  /// The iterator arguments the state pointers rotate through, if they do.
  std::optional<unsigned> stateArg[2];
  /// State pointers of iteration 0's kernels (bases or rotating arguments).
  Value stateValue[2];

  /// Kernels of logical iteration 0 of the body, in launch order.
  SmallVector<Kernel, 1> kernels;

  /// Launch error queries, which the rewrite defers to one after its launches.
  SmallVector<Operation *> errorQueries;

  /// printf, puts and putchar of values from the loop counter and arguments
  /// alone, printed by a launch-free rerun of the loop afterwards. Not with
  /// error queries, whose deferred check changes what prints before a failure.
  SmallVector<Operation *> hostOutputs;
  /// When each output runs, as for HostEvent.
  struct OutputWhen {
    int64_t period = 1, phase = 0;
    bool conditional = false;
  };
  SmallVector<OutputWhen> hostOutputWhen;

  /// An active flag guards a counted loop with a device-decided exit, read
  /// back each active iteration. Only speculation may run ahead of it.
  bool guarded = false;
  unsigned activeArg = 0;        // iterator argument of the flag
  Operation *readback = nullptr; // the device-to-host copy of the value
  unsigned readbackBase = 0;     // base the value is copied from
  int64_t readbackBytes = 0;

  /// Dependences between kernel instances up to two logical iterations apart.
  SmallVector<Dependence, 4> deps;
  StateCarry carry;
  /// What realizations must supply (buildSourceModel, supported loops only).
  SourceModel source;
  /// Single-kernel update: largest |offset| of a forwardable state read per IV.
  SmallVector<int64_t> radius;

  /// State writes are direct modeled stores, disjoint within each launch.
  bool writesInjective = false;

  /// All stores are Polymer must-writes, so iterations write the same bytes.
  bool writesFixed = false;

  /// Restoring version t allows replay. Apart from invariants and version t,
  /// kernel reads and the decision readback see only same-iteration writes.
  bool replayable = false;

  /// Data-conditional accesses touch only bytes unconditional ones touch in
  /// the same iteration (state buffers as one). Past the exit, iterations then
  /// stay in source memory once both parities ran, so after the first band.
  bool extraIterationsSafe = false;
  /// Later iterations, data-conditional accesses of iteration 0 and the
  /// checkpoint copy of buffer 0 touch only bytes iteration 0 touches
  /// unconditionally on each physical base (else StateChoices::firstAlone).
  bool extraFirstSafe = false;

  /// The decision lands in a host stack slot no kernel can address, so
  /// speculative bands may defer the copy's writes.
  bool readbackPrivate = false;

  SmallVector<Observation> observations;

  /// Speculation over slabs. Sinks, kernels from sinkBegin on (the kernel
  /// count if none), run over the whole domain after each iteration's slabs,
  /// touch no state, and write only scratch earlier kernels do not touch.
  /// Bands copy it and the decision base per iteration (privateBases).
  /// sinksWhyNot says why kernels not sharing kernel 0's slabs are not sinks.
  unsigned sinkBegin = 0;
  SmallVector<unsigned> privateBases;
  std::string sinksWhyNot;

  bool disjointProven = false; // bases proven not to overlap
  /// Accessed bytes [lo, hi) per base, for run-time disjointness checks.
  SmallVector<std::pair<int64_t, int64_t>> byteRange;
  /// hi - lo of byteRange[base]. 0 if no kernel touches the base, none if
  /// the bounds are unknown or hi - lo overflows int64_t.
  std::optional<int64_t> rangeBytes(unsigned base) const;

  SmallVector<std::string> rejections;

  bool supported() const { return rejections.empty(); }
  void reject(const Twine &why) { rejections.push_back(why.str()); }
};

/// A host loop of kernel launches and its index among the function's loops.
struct LoopSite {
  Operation *loop = nullptr;
  Operation *func = nullptr;
  unsigned indexInFunc = 0;
};

/// Host loops ordered by the first GPU wrapper in each loop.
SmallVector<LoopSite> findLoops(ModuleOp module);

/// Recovers the loop at `site` from the current IR. Call it right before
/// rewriting the loop, as an earlier rewrite may change the values it uses.
std::unique_ptr<LoopInfo> recoverLoop(const LoopSite &site);

SmallVector<std::unique_ptr<LoopInfo>> recoverLoops(ModuleOp module);

/// Cell dims are the parallel IVs innermost first, a flat outer IV as (row,
/// plane), offsets dy + planeRows * dz with -planeRows/2 < dy <= planeRows/2.
SmallVector<int64_t> cellExtents(const Kernel &k);
SmallVector<int64_t> cellOffset(const Kernel &k, ArrayRef<int64_t> ivOffset);

/// Estimated trip count of a nested loop dimension, averaged over the parallel
/// IV box corners, or 1 if a bound depends on another value.
double loopSteps(Operation *loop, unsigned dim, const Kernel &k);

/// Prints the recovered facts of `loop` (the test pass output).
void printLoopInfo(const LoopInfo &loop, raw_ostream &os);

// Carry.cpp
/// Builds loop.source from the recovered facts of a supported loop.
void buildSourceModel(LoopInfo &loop);
/// A use, producer or event in words, with its id.
std::string describeUse(const LoopInfo &loop, unsigned use);
std::string describeProducer(const LoopInfo &loop, unsigned producer);
std::string describeEvent(const LoopInfo &loop, unsigned event);
/// Prints loop.source (the test pass option `carries`).
void printSourceModel(const LoopInfo &loop, raw_ostream &os);

//===----------------------------------------------------------------------===//
// Candidates and plans
//===----------------------------------------------------------------------===//

/// G runs the source kernels in source order and L2 in skewed slab bands. R
/// runs a whole-domain temporal kernel and RL2 nests R in L2 (TileLayers).
enum class Construction { G, L2, R, RL2 };

/// How launches of an L2 schedule are ordered at run time.
enum class Protocol {
  /// Plain launches on one stream in the skewed order.
  Stream,
  /// Capture a reusable graph for full bands. Its edges encode the required
  /// dependences and any slab order or capacity constraints.
  Graph,
};

/// The target properties the plans are checked and ranked against.
struct Target {
  std::string name; // e.g. sm_120
  int64_t l2Bytes = 0;
  double l2Fraction = 0.7; // eta
  int64_t maxSharedBytes = 0;
  int64_t maxThreads = 1024;
  int64_t sms = 0;
  double dramBytesPerUs = 0; // effective DRAM bandwidth
  double l2BytesPerUs = 0;   // effective L2 bandwidth
  double launchUs = 0;       // stream launch overhead
  /// Gap between stream kernels when the host launches ahead, 0 if unmeasured.
  double launchGapUs = 0;
  double graphNodeUs = 0;    // per node of a replayed graph
  /// One-time graph costs, fixed (stream creation and synchronization), per
  /// launch (capture, record and upload) and per edge (instantiation).
  double graphFixedUs = 0;
  double graphLaunchSetupUs = 0;
  double graphEdgeSetupUs = 0;
  double crossingUs = 0;     // a small device-to-host copy and host test
  bool graphs = false;       // the backend can capture graphs
  bool deviceMemory = false; // the backend can allocate device memory
  /// Host alloc plus free time. Smaller buffers share allocChunkBytes chunks
  /// at allocChunkUs each, larger ones allocChunkUs + bytes / allocBytesPerUs.
  int64_t allocChunkBytes = 0;
  double allocChunkUs = 0;
  double allocBytesPerUs = 0;

  /// Per-SM resources, bounding co-resident blocks of a kernel with barriers.
  int64_t threadsPerSM = 0;
  int64_t sharedBytesPerSM = 0;
  int64_t sharedBytesReservedPerBlock = 0;
  int64_t blocksPerSM = 0;
  /// SM registers, per thread in multiples of registerGranule. A band kernel
  /// thread takes bandRegisters + bandRegistersPerLoad per loaded value +
  /// bandRegistersPerLevel per level beyond two, capped so one block fits.
  int64_t registersPerSM = 0, registerGranule = 1;
  double bandRegisters = 0, bandRegistersPerLoad = 0, bandRegistersPerLevel = 0;
  /// L2 traffic is counted in sectors. For L2 and DRAM times hi >= lo, the
  /// estimate is hi + memOverlap * lo * (lo / hi)^memOverlapExponent.
  int64_t sectorBytes = 32;
  /// DRAM moves dramFewStreamsBytesPerUs with one or two regions at once, down
  /// to dramManyStreamsBytesPerUs with dozens. DRAM and L2 need their latency's
  /// worth of bytes in flight. A block takes blockUs of the device to schedule,
  /// an SM issues issuePerUs warp instructions per us, and an instance takes
  /// instrPerOp instructions per operation plus instrPerThread.
  double dramLatencyUs = 0, l2LatencyUs = 0;
  double dramFewStreamsBytesPerUs = 0, dramManyStreamsBytesPerUs = 0;
  double blockUs = 0, issuePerUs = 0, instrPerOp = 0, instrPerThread = 0;
  /// Threads per block the lowering cuts larger blocks to, 0 if it keeps them.
  int64_t flatBlockThreads = 0;
  double memOverlap = 0, memOverlapExponent = 0;
  /// A band kernel block pass takes syncUs, plus sharedReadUs per shared read
  /// of each resident warp, plus its instructions at issuePerUs. An L2 load's
  /// value is usable after l2LoadUs. A graph node starts graphNodeLatencyUs,
  /// plus graphEdgeLatencyUs per node it waits for, after the last ends.
  double syncUs = 0, sharedReadUs = 0, l2LoadUs = 0, graphNodeLatencyUs = 0;
  double graphEdgeLatencyUs = 0;
  /// A band's kept values miss from missStart (some) to missFull (all) of L2.
  double missStart = 0, missFull = 0, missExponent = 1;
  /// One instruction of a dependent chain, whose latency nothing hides.
  double serialInstrUs = 0;
  /// Max slabs a phase runs ahead of the next, for source and band kernels.
  double sourceLag = 0, bandKernelLag = 0;
  /// Source and band kernel slowdowns at capacity distance <= 2 (lockstep).
  double narrowWindow = 1, narrowWindowBandKernel = 1;
  /// A launch in stream order runs alone and slows by (share of its waves of
  /// resident blocks that its blocks fill)^-fillExponentStream.
  double fillExponentStream = 0;
  /// Gap between stream-order launches, and their slowdown over traffic alone.
  double streamGapUs = 0, streamScale = 1;
  /// Auto selection needs a plan to beat the original by selectMargin, and one
  /// with one-time costs to also beat the best plan without by that margin per
  /// iteration and, for a constant trip count, over the run. Within tieBand
  /// of the lowest estimate, the smaller working set (or one-time cost) wins.
  double selectMargin = 0, tieBand = 0;
};

/// A construction with its geometry, depth, launch order and speculation.
struct Candidate {
  Construction iota = Construction::G;
  /// Slab rows (0 for the whole domain) for G, L2 and RL2, and tile dimensions
  /// innermost first for R and RL2.
  int64_t slabRows = 0;
  SmallVector<int64_t> tile;
  int64_t threads = 0;
  /// k: logical iterations per thread block (R, RL2), 1 otherwise.
  int64_t k = 1;
  /// Band length in logical iterations (L2) or band kernels (RL2), capacity
  /// distance, and protocol, the only one whole-domain speculation uses.
  int64_t band = 1;
  int64_t backpressure = 0;
  Protocol protocol = Protocol::Stream;
  /// Graph: each launch also waits for the prior slab's in its phase step.
  /// Without it steps run up to their capacity edges and L2 holds more slabs.
  bool slabOrder = true;
  /// The options ask for a graph without capacity edges. Slab graphs with zero
  /// backpressure (unbounded lead) need it. Whole-domain speculative graphs
  /// without it compete only when no speculation over slabs does.
  bool unboundedAsked = false;
  /// Bands of `horizon` logical iterations run past unresolved exit decisions.
  bool speculative = false;
  int64_t horizon = 0;

  std::string describe() const;
  /// The options of the loop-seam pass that build this candidate.
  std::string options() const;
};

/// A launch schedule. Slab s begins at row s * slabRows.
struct LaunchPlan {
  int64_t slabRows = 0; // 0: the whole domain
  int64_t slabs = 1;
  int64_t tailRows = 0; // rows of the last slab
  bool skewed = false;
  int64_t band = 1;
  Protocol protocol = Protocol::Stream;
  int64_t backpressure = 0;
  /// Candidate::slabOrder. With sinks, the sinkWaits phases keep it anyway so
  /// the first sink waits only for their last slabs.
  bool slabOrder = true;
  /// Graph predecessors by consumer phase, as (phase distance, slab offset).
  SmallVector<SmallVector<std::pair<int64_t, int64_t>>> edges;
  /// Bytes the skewed order keeps live, for the cost model.
  double liveBytes = 0;
  /// Speculation over slabs: kernels before slabKernels run over slabs, the
  /// rest as sinks (LoopInfo::sinkBegin). 0: all kernels over slabs.
  unsigned slabKernels = 0;
  /// Graph with sinks: the slab kernels, ascending, whose last slab in a step
  /// the first sink waits for, the last one and every writer of a sink input.
  SmallVector<unsigned, 2> sinkWaits;
};

/// R_k tile geometry and shared storage, innermost dimension first. Level j
/// computes the core grown by halo[j] per side, the last level the core only.
/// A write w's box at level j < k feeds level j + 1 and starts at
/// readLo[w] - halo[j + 1] from the tile origin. A band writes each core cell
/// once, to the buffer opposite its input, so no block overwrites another's
/// input. A level-j read of parity p finds unwritten slots in the buffer of
/// version t0 + j - 1 + p. Only parity-1 state writes are supported.
struct TemporalPlan {
  SmallVector<int64_t> tile;
  int64_t threads = 0;
  int64_t k = 2;
  SmallVector<int64_t> cellExt;
  SmallVector<int64_t> radius;
  SmallVector<SmallVector<int64_t>> halo; // [level][dim], level 0 unused
  /// By access index, a feeding write's min and max read offset per dimension.
  SmallVector<SmallVector<int64_t>> readLo, readHi;
  SmallVector<bool> feeds;
  SmallVector<int64_t> slotsPerWrite; // largest box over the levels
  int64_t sharedBytes = 0;

  SmallVector<int64_t> boxLo(unsigned w, int64_t j) const;
  SmallVector<int64_t> boxSize(unsigned w, int64_t j) const;
};

/// One source kernel per launch, over the rows chosen by the arrangement.
struct SourceNode {};

/// What one launch computes, the source kernels or a temporal kernel.
using Node = std::variant<SourceNode, TemporalPlan>;

/// RL2 runs one R_k band kernel per slab of whole tile layers in each phase.
/// A phase advances k logical iterations and swaps buffers. Band lengths and
/// edge distances count phases. A band kernel reads up to reachRows rows from
/// its tiles (halo plus one producer offset) and writes only its tiles.
/// Adjacent phases depend (flow, anti) over that reach, which also orders
/// distance-two output dependences. Graph bands need an even phase count to
/// reuse the entry buffer. Leftover iterations run source kernels.
struct TileLayers {
  int64_t layers = 0;        // tile layers of the cell space
  int64_t layerRows = 0;     // rows of the outer launch dimension per layer
  int64_t layersPerSlab = 0; // 0 if the slab is not whole layers
  int64_t lastLayers = 0;    // layers of the last slab
  int64_t reachRows = 0;
};

/// Source control, the host code runs after every logical iteration.
struct SyncControl {};

/// Bands of `horizon` (even) logical iterations record each decision on
/// device and read the records once per band. On exit, replay through the
/// first exit decision, then run any remaining inactive host iterations.
struct SpeculationPlan {
  int64_t horizon = 0;
  int64_t checkpointLo = 0, checkpointBytes = 0;
  int64_t recordBytes = 0;
  /// Bands run as plain launches before graph capture (graphCaptureBands).
  int64_t captureAfter = 0;
  /// Uncaptured bands run skewed over slabs with per-iteration copies, else in
  /// whole-domain source order, as band 0 always does with firstAlone.
  bool plainOverSlabs = false;
  /// Capture full whole-domain bands in source order on one stream, one graph
  /// per entry buffer. It holds launches only, so it needs recordsInPlace.
  bool wholeGraph = false;
};

struct Plan;

/// First iteration eligible for graph capture, captureAfter bands (at least
/// one with firstAlone) of `horizon`, saturated at INT64_MAX.
int64_t captureStart(const Plan &plan);

/// Speculation memory, records, checkpoint, or per-iteration copies of `base`.
struct SpeculationBuffer {
  enum Kind { Records, Checkpoint, Copies } kind;
  unsigned base = 0;
  int64_t bytes = 0;
};

/// The buffers of a speculative plan in the order the emitter allocates
/// them (LoopEmitter::acquire). The estimates price the same list.
SmallVector<SpeculationBuffer> speculationBuffers(const LoopInfo &L,
                                                  const Plan &plan);

/// How the loop decides to go on after its iterations.
using Control = std::variant<SyncControl, SpeculationPlan>;

/// Storage and publication choices for chooseState, realize and the emitters.
/// Near-miss values exist only for validation tests.
struct StateChoices {
  /// Source kernels: the Observe period between host points, 0 for none.
  int64_t hostEvery = 0;
  /// Temporal node: publish observed versions from the band's output buffer
  /// (near misses: the source's buffer, or publishDelay bands later).
  enum class Publish {
    BandOutput,
    VersionBuffer
  } publish = Publish::BandOutput;
  int64_t publishDelay = 0;
  /// Temporal node: read unwritten slots from the buffer the source reads
  /// them from (near miss: the band's input buffer).
  enum class Unwritten {
    BufferOfVersion,
    BandInput
  } unwritten = Unwritten::BufferOfVersion;
  /// Temporal node: a band writes the other buffer (near miss: in place).
  bool outputToOther = true;
  /// Temporal node: bands leave at least tailSteps source iterations (one
  /// leaves both buffers as in the source) and, with k even, an even number
  /// of bands (evenBands).
  int64_t tailSteps = 1;
  bool evenBands = true;
  /// If k of a whole-domain temporal node does not divide the observation
  /// period, each cycle of `cycle` logical iterations runs cycleBands bands,
  /// then source iterations and a publication. Zero means one band sequence.
  int64_t cycle = 0, cycleBands = 0;
  /// Speculation: the checkpoint's memory takes turns with the buffer of
  /// even versions (near miss: even versions stay in that buffer).
  bool checkpointRotation = true;
  /// Without extraFirstSafe, speculation runs iteration 0 alone and checks
  /// its decision before copying the checkpoint or speculating past it. The
  /// rest of band 0 uses the whole domain (near miss: band 0 runs ahead).
  bool firstAlone = false;
  /// Slab speculation: per-iteration copies other than records start as the
  /// base, so unwritten bytes go back unchanged (near miss: unfilled).
  bool fillCopies = true;
  /// If the readback base is just the decision, whole-domain bands, including
  /// band 0 under firstAlone and slab plans' plain bands, write per-iteration
  /// records and copy the last back. Slab bands always use records as copies.
  bool recordsInPlace = false;
  /// Near miss: each pair of observed versions publishes in reverse order.
  bool reversePublish = false;
};

/// Realization storage, the two state buffers (A, B) and the checkpoint (C).
enum class Buf : uint8_t { A, B, C };

enum class Origin : uint8_t { Initial, Produce, Checkpoint };

/// A version a segment needs in a storage, at entry (Produce), as the initial
/// contents of unwritten slots (Initial), or kept until it ends (Checkpoint).
struct Need {
  Origin origin = Origin::Produce;
  Buf buf = Buf::A;
  int64_t version = 0;
  std::optional<unsigned> use; // the source use it serves
  std::string via;             // where in the segment it is read
};

/// A host point after a segment that publishes a version to an event.
struct Publication {
  unsigned event = 0, use = 0;
  int64_t version = 0;
  Buf buf = Buf::A;
  /// False if the emitter cannot provide this required publication (`why`).
  bool emitted = true;
  std::string why;
  /// Where the host receives it among the publications of the run.
  int64_t rank = 0;
};

/// How copyOf builds copy i of a run, the segment of the i-th equal launch.
struct RunOf {
  enum Kind : uint8_t {
    None,
    SourceSteps,      // source iteration first + i, named `what`
    SkewedBands,      // skewed band of n iterations from first + i * n
    Replays,          // replay index + i of a captured band of n phase steps
                      // of k logical iterations
    TemporalBands,    // band kernel index + i of the bands from `first`
    KernelBands,      // RL2 band of n band kernels from (index + i) * n
    SpeculativeBands, // speculative band index + i of n iterations, the
                      // first reading its entry from `buf`
  } kind = None;
  int64_t first = 0, n = 1, k = 1, index = 0;
  const char *what = "";
  Buf buf = Buf::A;
};

/// Logical iterations [t0, t1) of one launch kind, or a copy (t0 == t1).
struct Segment {
  enum Kind {
    Source,       // one logical iteration of the source kernels
    SkewedBand,   // logical iterations in skewed bands on a stream
    Replay,       // a replay of a captured band
    TemporalBand, // a band kernel of k logical iterations
    Speculative,  // a speculative band
    CopyBack,     // a copy of a whole buffer
  } kind = Source;
  int64_t t0 = 0, t1 = 0;
  std::string name;
  SmallVector<Need, 4> needs;
  /// The versions it leaves, in the order it writes them.
  SmallVector<std::pair<Buf, int64_t>, 4> writes;
  /// CopyBack: (to, from), the initial contents included.
  Buf to = Buf::A, from = Buf::A;
  /// A temporal band that writes the buffer it reads its entry from.
  bool inPlace = false;
  /// A band past the exit whose committed iterations a replay supplies.
  bool discarded = false;
  SmallVector<Publication, 1> publishes;
  /// Names a launch schedule transition. `needs` gives the state it requires.
  std::string boundary;
  /// Copy 0 of `count` launches of `stride` logical iterations each. Copies i
  /// and i + 2 share storages, versions 2 * stride apart, and two consecutive
  /// copies write every storage the run writes. A run keeps no checkpoint past
  /// a copy, copies no storage, and publishes after its last copy.
  int64_t count = 1, stride = 0;
  RunOf run;
};

struct Plan;

/// A modeled run of T committed logical iterations as segments. With
/// speculation, `exits` says an exit decision ended it. copyOf reads `plan`.
struct Realization {
  SmallVector<Segment, 0> segments;
  int64_t T = 0;
  bool exits = false;
  const Plan *plan = nullptr;
};

/// Obligation classes: L1 coverage and correspondence of operations, L2
/// versions, L3 storage, aliasing and overwrites, L4 context and resources,
/// L5 visibility, order and progress, L6 observation and control.
enum class Duty : uint8_t { L1, L2, L3, L4, L5, L6 };

/// Why a plan is rejected. ResourceInfeasible includes backend limits.
enum class Verdict : uint8_t {
  RequirementUnsupplied,
  ConstructionUnsupported,
  LegalityFailure,
  ResourceInfeasible,
};

/// A plan obligation, named by key and use (L5.reach, L6.observe#u3), with its
/// evidence or failure witness. StringRefs point to static or SourceModel text.
struct Obligation {
  Duty duty = Duty::L1;
  StringRef key;
  std::optional<unsigned> use;
  const char *what = "";
  enum Status : uint8_t { Open, Discharged, Failed } status = Open;
  Verdict verdict = Verdict::LegalityFailure;
  /// Validators, facts, guards. Discharges add them if CheckResult::evidence.
  SmallVector<StringRef, 0> by;
  SmallVector<StringRef, 0> facts, guards;
  std::string witness;
  /// Later failures by other validators, as "<verdict>: <name>: <witness>".
  SmallVector<std::string, 0> also;
  /// CheckResult index chain, the previous obligation in its bucket or -1.
  int16_t earlierInBucket = -1;

  std::string name() const;
};

/// Accepted when all obligations are discharged. planCandidates drops those.
struct CheckResult {
  SmallVector<Obligation, 0> obligations;
  /// Whether discharges record their evidence, for reports and tests.
  bool evidence = true;
  CheckResult() { latest.fill(-1); }
  bool accepted() const;
  const Obligation *firstFailure() const;
  Obligation *find(StringRef key, std::optional<unsigned> use = std::nullopt);
  /// Appends an open obligation indexed for find, the only way to add one.
  Obligation &add(StringRef key, std::optional<unsigned> use);
  void dropDischarged();
  /// Clear obligations, retaining storage, and set evidence collection.
  void clear(bool withEvidence = true);

private:
  /// Index each hash bucket by its newest obligation, or -1 if empty.
  std::array<int16_t, 64> latest;
};

/// A checked and costed candidate, with a node (what a launch computes), an
/// arrangement (launch schedule) and control. Speculation controls only
/// whole-domain or skewed source-kernel schedules.
struct Plan {
  Candidate sigma;
  Node node;
  LaunchPlan arrangement;
  TileLayers layers; // a temporal node in skewed bands
  Control control;
  // A host use that the plan publishes from its global state representation.
  std::optional<CarryReadback> readback;
  /// Storage and publication choices, set with readback by chooseState.
  StateChoices state;
  SmallVector<std::string> violations;
  /// Checked obligations and the checked plan's hash (planKey, 0 unless
  /// legal). Emission requires the current plan to match that hash.
  CheckResult check;
  uint64_t checkedKey = 0;
  double costUs = 0; // per logical iteration
  bool original = false;

  bool legal() const { return violations.empty() && check.accepted(); }
  std::string describe() const { return sigma.describe(); }
  /// Pass options for this plan, the candidate's plus a graph capture point.
  std::string options() const;
  const TemporalPlan *temporal() const {
    return std::get_if<TemporalPlan>(&node);
  }
  const SpeculationPlan *speculation() const {
    return std::get_if<SpeculationPlan>(&control);
  }
};

/// at(T) = fixedUs + (q > 0 ? setupUs : 0) + bandUs * n + restUs * (T - n),
/// with n = q * bandIters and q = max(0, floor((T - lead) / bandIters)).
struct RunCost {
  double fixedUs = 0, setupUs = 0;
  int64_t lead = 0, bandIters = 1;
  double bandUs = 0, restUs = 0;

  /// Costs that do not grow with T make the plan's worth depend on T.
  bool hasOneTimeCost() const { return fixedUs > 0 || setupUs > 0; }
  double at(int64_t T) const;
};

/// For a plan with one-time costs and a run-time trip count, `other` (the
/// best plan without them, else the original) runs when estimated shorter.
struct RunTimeChoice {
  const Plan *other = nullptr;
  RunCost planRun, otherRun;
};

struct Options {
  std::string backend = "cuda";
  std::string construction = "auto";
  int64_t slabRows = 0, band = 0, backpressure = 0, depth = 0, threads = 0;
  /// Candidate::slabOrder 1 or 0, or -1 for keepsSlabOrder to choose.
  int64_t slabOrder = -1;
  SmallVector<int64_t> tile;
  std::string protocol = "auto";
  int64_t l2Bytes = 0, maxSharedBytes = 0;
  double l2Fraction = 0.7;
  bool speculate = true;
  int64_t horizon = 0;
  /// Target::flatBlockThreads.
  int64_t flatBlockThreads = 0;
  /// SpeculationPlan::captureAfter, or -1 to take graphCaptureBands.
  int64_t captureAfter = -1;
  /// plainOverSlabs: "whole", "slabs", or "auto" for plainBandsOverSlabs.
  std::string plainBands = "auto";
};

// CostModel.cpp
Target getTarget(const LoopInfo &loop, const Options &options);
/// Touched bytes per state buffer, and bytes read plus written per iteration.
int64_t stateBytes(const LoopInfo &loop);
int64_t bytesPerIteration(const LoopInfo &loop);
/// Whether the bases' accessed byte ranges sum to at most l2Fraction * l2Bytes.
bool stateFitsInL2(const LoopInfo &loop, const Target &target);
/// Whether a graph band of `c` keeps slab order when the options leave it open.
bool keepsSlabOrder(const LoopInfo &loop, const Target &target,
                    const Candidate &c);
/// Estimated cost per logical iteration, in microseconds.
double estimateCost(const LoopInfo &loop, const Target &target,
                    const Plan &plan);
/// Plain speculative bands whose graph savings would pay for one capture per
/// entry buffer, 0 without a graph, 2^40 if the graph saves nothing.
int64_t graphCaptureBands(const LoopInfo &loop, const Target &target,
                          const Plan &plan);
/// Whether uncaptured slab-graph bands run faster over slabs than whole-domain.
bool plainBandsOverSlabs(const LoopInfo &loop, const Target &target,
                         const Plan &plan);
/// Estimate the full run time, using `original` to price source iterations.
RunCost estimateRun(const LoopInfo &loop, const Target &target,
                    const Plan &plan, const Plan &original);

// RegionLaunch.cpp
/// The slab kernels before sinkBegin and their dependences, excluding
/// cross-iteration edges carried only by privatized bases.
LoopInfo slabView(const LoopInfo &L);
/// Phase steps from the producer to the consumer of a dependence, and the
/// slab offsets (producer slab minus consumer slab) it can have.
int64_t phaseDistance(const LoopInfo &loop, const Dependence &d);
std::pair<int64_t, int64_t> slabOffsets(const Dependence &d, int64_t rows);
Plan buildLaunchPlan(const LoopInfo &loop, const Candidate &c,
                     const Target &target);
/// Launch and edge counts of the graph captured for one full band.
std::pair<int64_t, int64_t> capturedGraphSize(const LoopInfo &loop,
                                              const LaunchPlan &p);

// TemporalBlocking.cpp
Plan buildTemporalPlan(const LoopInfo &loop, const Candidate &c,
                       const Target &target);
Plan buildTemporalRegionPlan(const LoopInfo &loop, const Candidate &c,
                             const Target &target);

// Speculation.cpp
Plan buildSpeculationPlan(const LoopInfo &loop, const Candidate &c,
                          const Target &target);

// Realize.cpp
/// Sets plan.state and plan.readback from carry uses. Every builder calls it.
void chooseState(const LoopInfo &loop, Plan &plan);
/// Models the emitted segments of T committed iterations (Realization).
Realization realize(const LoopInfo &loop, const Plan &plan, int64_t T,
                    bool exits = false);
/// Copy i of the run `seg` of realization `r` (Segment::count).
Segment copyOf(const LoopInfo &loop, const Realization &r, const Segment &seg,
               int64_t i);
inline constexpr int64_t maxCheckCounts = int64_t(1) << 16;

/// Representative counts T, ascending, or nullopt on int64_t overflow or past
/// maxCheckCounts. `needed` gets the pre-deduplication count, -1 if unknown.
std::optional<SmallVector<int64_t, 0>>
checkCounts(const LoopInfo &loop, const Plan &plan, int64_t *needed = nullptr);
/// Prints one segment per line, a long run as its first and last copies.
void printRealization(const LoopInfo &loop, const Realization &r,
                      raw_ostream &os);
/// A hash of everything in `plan` the checks and the emitters read.
uint64_t planKey(const Plan &plan);

// Obligations.cpp
/// Obligation keys. Observe and Bind names of one use append "#u<id>".
namespace keys {
inline constexpr llvm::StringLiteral Iterations = "L1.iterations";
inline constexpr llvm::StringLiteral SourceBody = "L1.source-body";
inline constexpr llvm::StringLiteral Slabs = "L1.slabs";
inline constexpr llvm::StringLiteral TemporalBody = "L1.temporal-body";
inline constexpr llvm::StringLiteral Tiles = "L1.tiles";
inline constexpr llvm::StringLiteral Layers = "L1.layers";
inline constexpr llvm::StringLiteral Effects = "L1.effects";
inline constexpr llvm::StringLiteral Entry = "L2.entry";
inline constexpr llvm::StringLiteral Unwritten = "L2.unwritten";
inline constexpr llvm::StringLiteral Forward = "L2.forward";
inline constexpr llvm::StringLiteral Halo = "L2.halo";
inline constexpr llvm::StringLiteral Box = "L2.box";
inline constexpr llvm::StringLiteral Alias = "L3.alias";
inline constexpr llvm::StringLiteral BlockOutput = "L3.block-output";
inline constexpr llvm::StringLiteral SharedLevels = "L3.shared-levels";
inline constexpr llvm::StringLiteral Published = "L3.published";
inline constexpr llvm::StringLiteral Resources = "L4.resources";
inline constexpr llvm::StringLiteral Backend = "L4.backend";
inline constexpr llvm::StringLiteral Count = "L4.count";
inline constexpr llvm::StringLiteral Template = "L4.template";
inline constexpr llvm::StringLiteral SourceOrder = "L5.source-order";
inline constexpr llvm::StringLiteral Reach = "L5.reach";
inline constexpr llvm::StringLiteral Edges = "L5.edges";
inline constexpr llvm::StringLiteral Capture = "L5.capture";
inline constexpr llvm::StringLiteral Barriers = "L5.barriers";
inline constexpr llvm::StringLiteral Progress = "L5.progress";
inline constexpr llvm::StringLiteral Observe = "L6.observe";
inline constexpr llvm::StringLiteral Bind = "L6.bind";
inline constexpr llvm::StringLiteral Results = "L6.results";
inline constexpr llvm::StringLiteral Errors = "L6.errors";
inline constexpr llvm::StringLiteral Output = "L6.output";
inline constexpr llvm::StringLiteral Control = "L6.control";
inline constexpr llvm::StringLiteral Records = "L6.C1-records";
inline constexpr llvm::StringLiteral TemporalRecords = "L6.C1-records-temporal";
inline constexpr llvm::StringLiteral Reduction = "L6.C2-reduction";
inline constexpr llvm::StringLiteral Exit = "L6.C3-exit";
inline constexpr llvm::StringLiteral Commit = "L6.C4-commit";
inline constexpr llvm::StringLiteral Restore = "L6.C5-restore";
inline constexpr llvm::StringLiteral Extra = "L6.C6-extra-iterations";
} // namespace keys

/// Realization check outcomes, shared by a loop's plans that differ only in
/// what realizations ignore (tiles, slab sizes, threads).
struct SupplyCache {
  struct Failure {
    StringRef key;
    std::optional<unsigned> use;
    Verdict verdict;
    std::string witness;
  };
  struct Outcome {
    SmallVector<Failure, 2> failures;
    /// False if checkCounts gave no counts. Simulation obligations stay open.
    bool simulated = false;
  };
  DenseMap<uint64_t, Outcome> outcomes;
  /// Uses a band kernel forwards from a producer at an offset (in cells).
  std::optional<SmallVector<std::pair<unsigned, SmallVector<int64_t>>>>
      forwarded;
};

/// Reset `r` and add open obligations for the plan and its carry uses.
void obligationsFor(const LoopInfo &loop, const Plan &plan, CheckResult &r);
/// Record a failure witness, adding an obligation if no match exists.
void failObligation(CheckResult &r, StringRef key, Verdict verdict,
                    StringRef by, const Twine &witness,
                    std::optional<unsigned> use = std::nullopt);
/// Discharge a matching obligation if no validator has failed it.
void dischargeObligation(CheckResult &r, StringRef key, StringRef by,
                         ArrayRef<StringRef> facts = {},
                         ArrayRef<StringRef> guards = {},
                         std::optional<unsigned> use = std::nullopt);
/// Validates realizations, halos, shared boxes, graph edges, templates and
/// run-time guards. With no failure, open obligations are reported unsupported.
void checkSupplies(const LoopInfo &loop, const Target &target, const Plan &plan,
                   CheckResult &r, SupplyCache *cache = nullptr);
/// Applies a named near-miss mutation, false if unknown or inapplicable.
bool applyNearMiss(const LoopInfo &loop, Plan &plan, StringRef name);
std::string describeObligation(const LoopInfo &loop, const Obligation &o);
StringRef verdictName(Verdict v);

// Legality.cpp
/// Validates a plan, appending to plan.violations and recording plan.check.
void checkPlan(const LoopInfo &loop, const Target &target, Plan &plan,
               SupplyCache *cache = nullptr,
               bool evidence = true);

// LoopSeamPass.cpp
/// The candidates `options` allows, the original program first.
SmallVector<Candidate, 0> enumerateCandidates(const LoopInfo &loop,
                                              const Target &target,
                                              const Options &options);
/// Builds, checks and costs every candidate.
SmallVector<Plan, 0> planCandidates(const LoopInfo &loop, const Target &target,
                                    const Options &options);
/// Emits plan under a guard, the original loop as fallback, and `choice` if
/// given. Failure leaves the IR intact. `emitted` gets the generated branches.
LogicalResult emitAndReplace(LoopInfo &loop, const Plan &plan,
                             const Target &target,
                             const RunTimeChoice *choice = nullptr,
                             SmallVectorImpl<std::string> *emitted = nullptr);

} // namespace loopseam
} // namespace enzyme
} // namespace mlir

#endif // ENZYMEXLA_PASSES_LOOPSEAM_LOOPSEAM_H
