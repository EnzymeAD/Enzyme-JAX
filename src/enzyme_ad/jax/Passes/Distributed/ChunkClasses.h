#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_CHUNK_CLASSES_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_CHUNK_CLASSES_H

// Which digits a term, a kernel or an event can be chunked along
// (ChunkAxis.h), and what one chunk of an event costs.
//
// A chunk is independent of the others: chunk `j` of a term is computed from
// chunk `j` of its inputs alone. A scan along the digit, a window across it or
// a reduction over it breaks that, and so does communicating over it, so a
// chunk digit is one no mesh digit holds, on which the term is free:
// - for most kinds, a digit whose operator axes are all Free or pure batch,
//   or a digit of a batch dimension past the kind's own;
// - for a kind whose input and output elements coincide along paired
//   dimensions (a relayout, which is a collective), a digit that stays local
//   at the same range of a paired dimension on both sides, whatever its axes'
//   sharding types, since the collective then pairs that tile digit with
//   itself.
// The chunk holds the same digit of its class on every tensor that carries
// it, and every tensor that has that digit carries it.

#include "src/enzyme_ad/jax/Dialect/Distributed/ChunkAxis.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsEvents.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsPlan.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLFunctionalExtras.h"

#include <cassert>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

namespace mlir::enzyme::distributed::lns {

// Why `chunk` is not an independent chunk of the term of `entry` with `roles`
// and `params` at `assignment`, or none when it is. `chunk` has one entry per
// tensor of the assignment, each naming a digit of its tensor or none.
std::optional<std::string> termChunkRejection(const GrammarKindEntry &entry,
                                              OperatorAxesAttr roles,
                                              DictionaryAttr params,
                                              const TermAssignment &assignment,
                                              const TermChunk &chunk);

// Why a term kernel whose term is a program op rather than a distributed.Term
// carries no chunk. Its chunk would repeat the whole term per chunk, the
// collectives of its base case included, and the chunk rules read a term's
// roles, which only a distributed.Term states.
inline constexpr llvm::StringLiteral kPlainTermKernelChunkRejection =
    "the kernel's term is a program op whose base case may communicate, "
    "which isn't chunked";

// Why the chunk `onChunkAxis` holds (readingOnChunkAxis of `reading`, the
// kernel's own reading) is not an independent chunk of the kernel, or none
// when it is. The rule above applies, along each digit the chunk axis holds,
// to every body op that carries that digit, described by recognize(): a
// term's kind, or a Shardy rule, under which a chunk on a reduction factor,
// or on a factor an op needs whole (an order-dependent op: a slice, reverse
// or sort along it), is refused. An op that a lowering-only base case lowers
// at the chunk's placement (an iota along the chunked dimension) is free
// along it: that base case reads the position from the decoded coordinates.
//
// A kernel holding a stateful op carries no chunk at all, whatever the op's
// shardings: a random number generator (stablehlo.rng, rng_bit_generator),
// whose chunks would each draw from the same state, or an op that isn't
// known to be free of memory effects (infeed, outfeed, send, recv, a custom
// call with side effects, a composite, a collective), which repeating per
// chunk could reorder or duplicate. Nor does a term kernel whose term is a
// program op (kPlainTermKernelChunkRejection).
std::optional<std::string>
kernelChunkRejection(const KernelReading &reading,
                     const KernelReading &onChunkAxis);

// The chunks along which the term `term` (of kind `entry`) at `assignment`,
// on the physical mesh `mesh`, is independent, each with its digit's place on
// every tensor that has it.
//
// The candidates are the class digits of the tensors' unheld digits of extent
// at least 2. One is kept when termChunkRejection accepts it and the kind's
// base case admits its placement (GrammarKindEntry::admits). They are ordered
// by the first tensor that has them, inputs first, then by place.
SmallVector<TermChunk> independentTermChunks(const GrammarKindEntry &entry,
                                             GrammarTermOp term,
                                             const TermAssignment &assignment,
                                             PhysicalMeshOp mesh);

// Why the chunk's reading can't read `op`, a body op of a kernel whose slots
// have the factors `slots`, or none when it can: it lacks
// distributed.argument_shardings or distributed.output_shardings, or they
// don't give each of its operands and results one entry per dimension over
// the kernel's slots, each slot listed once per value and the slots'
// non-replication extents dividing the dimension's size.
std::optional<std::string>
bodyOpShardingsRejection(Operation &op, ArrayRef<SlotFactors> slots);

// The chunks along `input`'s unheld digits of extent at least 2 that `output`
// also leaves unheld at the same place of the tensor: the same dimension,
// stride and extent. A collective between the two layouts leaves each such
// digit where it is on every device. Each chunk names the digit's place on
// both layouts, which may differ in index when their cuts differ elsewhere.
SmallVector<TermChunk> unmovedLocalChunks(const TensorAssignment &input,
                                          const TensorAssignment &output);

// The chunk of the term `op` (of kind `entry`, with `roles` and `params`) at
// `assignment` on the physical mesh `mesh` along the digit at `place` on its
// first output, with that digit's place on every tensor that has it. When the
// term isn't an independent chunk along it, the reason instead, from the same
// tests by which independentTermChunks keeps a chunk:
// - the digit belongs to no class of the term;
// - termChunkRejection rejects the chunk;
// - the kind's base case doesn't admit the chunk's placement.
std::variant<TermChunk, std::string>
termChunkAt(const GrammarKindEntry &entry, Operation *op,
            OperatorAxesAttr roles, DictionaryAttr params,
            const TermAssignment &assignment, PhysicalMeshOp mesh,
            DigitPlace place);

using TermChunkRecord = CostCache::UnitEntry::TermChunkRecord;
using TensorDigit = CostCache::UnitEntry::TensorDigit;

// `chunks`, a term's chunks at its assignment, as the term's cache entry
// records them, each place named by `nameOf` (by whether it is an output, its
// position, and its place).
std::vector<TermChunkRecord>
recordTermChunks(ArrayRef<TermChunk> chunks,
                 function_ref<TensorDigit(bool isOutput, unsigned position,
                                          DigitPlace place)>
                     nameOf);

// Renames the recorded chunks of a chain-shaped plan's `terms` across the
// relayouts that move nothing. Such a relayout (or a sparse plan's end or
// handoff) emits no event, so its reader reads its producer's events
// directly, and the names on the two sides of the relayout must meet:
// - a term reading one takes the relayout's read name in place of the name
//   the relayout writes;
// - for an output end that moves nothing, the nearest term before it that
//   emits events (through any relayouts that move nothing between them)
//   takes the end's written name, a boundary digit, in place of the name the
//   end reads.
// `producers` gives, per term, the term it reads, none for one reading the
// unit's operand. A name the relayout doesn't carry stays as it is.
void nameAcrossStillRelayouts(std::vector<CostCache::UnitEntry::Term> &terms,
                              ArrayRef<std::optional<unsigned>> producers);

// Whether `term` is a relayout that moves nothing, and so emits no event.
bool movesNothing(const CostCache::UnitEntry::Term &term);

// A digit an event carries, with where the chunk sits in what the event's
// price is read from:
// - an ordinary kernel's: a device-local factor of one of its slots, which
//   readingOnChunkAxis holds on the chunk axis;
// - a unit term's or an edge collective's: the digit's places on the term's
//   tensors at its assignment, or on the collective's two layouts.
struct CarriedChunk {
  struct KernelFactor {
    size_t slot;
    size_t factor;
  };
  CarriedDigit digit;
  std::variant<KernelFactor, TermChunk> source;
};

// What each part of a program carries, read once per op:
// - an ordinary kernel: for each partitioning slot that is one logical axis
//   whole, each of its device-local factors along which the kernel is an
//   independent chunk (kernelChunkRejection), named by that axis and the
//   factor's stride within it;
// - an edge collective: each digit both layouts leave unheld at the same
//   place of the tensor (unmovedLocalChunks), when both sides name it by the
//   same logical axis at the same stride;
// - a unit's term: the chunks its cache entry records (TermChunkRecord), an
//   inner digit named by the unit's step and its id, a boundary digit by the
//   logical axis of the kernel's binding that holds it, or by its place on
//   the boundary tensor when no logical axis does. A record with no digit on
//   the term's inputs or on its outputs carries nothing, and a digit the
//   bindings name twice is carried once.
//
// Independence and the chunk mesh are tested at the largest count the digit
// may be run in within `maxChunks` (chunkCounts), with the digit's major part
// on the chunk axis, so a long factor is carried when that many chunks fit
// the device bound. A digit no count divides is tested whole.
//
// Ordinary kernels and edges are read from the whole parts `parts`, which
// hold their slots and layouts, or from one op's own part; a unit's term reads
// only its core's entry.
class PartCarries {
public:
  PartCarries(const LeafParts &parts, const DigitProgram &program,
              unsigned maxChunks);
  // With no whole parts: ordinary kernels and edges are read only from their
  // own parts.
  PartCarries(const DigitProgram &program, unsigned maxChunks);

  SmallVector<CarriedChunk> kernelChunks(Operation *kernel);
  SmallVector<CarriedChunk> edgeChunks(Operation *collective);
  // The same, read from the op's part `part`, which is the op's only part
  // this reads.
  SmallVector<CarriedChunk> kernelChunks(const KernelPart &part);
  SmallVector<CarriedChunk> edgeChunks(const CollectivePart &part);
  // The chunks of term `term` of the unit whose core is `core`, at step
  // `step`.
  SmallVector<CarriedChunk> unitTermChunks(const KernelCore &core,
                                           unsigned term, unsigned step);

  // Where `chunk`, one of the op `op`'s chunks, sits on each of the op's
  // outputs: an ordinary kernel's slot factor at its place on each result,
  // none on a result that doesn't list it, or a term's or collective's place
  // on each output. A `distributed.chunk` item names the first
  // (ChunkAttribute.h), so a kernel whose result 0 doesn't list the factor
  // can't be named.
  SmallVector<std::optional<DigitPlace>>
  outputPlaces(Operation *op, const CarriedChunk &chunk) const;
  // Where `chunk`, a chunk of term `term` of the unit `unit` whose plan is
  // `entry`, sits on each of the unit kernel's results, as an edge reading
  // that result lays it out: the digit of the result's dimension and stride
  // that the term's record names on that boundary tensor (BoundaryDigit),
  // none on a result it names no digit of.
  SmallVector<std::optional<DigitPlace>>
  unitResultPlaces(Operation *unit, const CostCache::UnitEntry &entry,
                   unsigned term, const CarriedChunk &chunk) const;

  const KernelPart &kernelPart(Operation *op) const {
    assert(hasParts && "an ordinary kernel is read from the whole parts");
    return *kernels.at(op);
  }
  const CollectivePart &collectivePart(Operation *op) const {
    assert(hasParts && "an edge is read from the whole parts");
    return *collectives.at(op);
  }

private:
  SmallVector<CarriedChunk> readKernelChunks(const KernelPart &part);
  SmallVector<CarriedChunk> readEdgeChunks(const CollectivePart &part);
  SmallVector<CarriedChunk> readUnitTermChunks(const KernelCore &core,
                                               unsigned term, unsigned step);
  std::optional<DigitName>
  nameBoundaryDigit(DistributedKernelOp kernel,
                    const CostCache::UnitEntry::BoundaryDigit &digit,
                    uint64_t extent) const;

  unsigned maxChunks;
  bool hasParts = false;
  // The program's mesh, which unit terms' chunk meshes are tested on; read
  // on first need.
  PhysicalMeshOp mesh;
  llvm::DenseMap<Operation *, const KernelPart *> kernels;
  llvm::DenseMap<Operation *, const CollectivePart *> collectives;
  llvm::DenseMap<Value, unsigned> axisIndex;
  llvm::DenseMap<Operation *, SmallVector<CarriedChunk>> kernelMemo, edgeMemo;
  std::map<std::tuple<const KernelCore *, unsigned, unsigned>,
           SmallVector<CarriedChunk>>
      unitMemo;
};

// The chunks `event`, of a list built by boundEvents from `order` and `parts`,
// carries (PartCarries). A piece of a communicating term carries nothing, as
// do the `end` event and a unit's closing event of no time.
SmallVector<CarriedChunk> chunksOf(const Event &event,
                                   const ProgramOrder &order,
                                   const LeafPartsView &parts,
                                   PartCarries &carries);

// Fills each event's `carries`: the digits along which it can be lowered and
// priced one chunk at a time, chunk `j` of the event reading and writing chunk
// `j` of the digit alone (CarriedDigit), each named on the tensor the event
// reads it on and on the one it writes it on (chunksOf).
//
// `events` are boundEvents' of `order` and `parts`, and `carries` reads the
// whole parts of the same leaf.
//
// Known limits:
// - a unit's term is tested for independence at the digit's whole extent,
//   as its entry records it;
// - a term with several inputs is named by the first input that has the
//   digit.
void assignCarries(EventList &events, const ProgramOrder &order,
                   const LeafPartsView &parts, PartCarries &carries);

// `digit` as distributed-print-plan-digits prints it: `<name>x<extent>` when
// its two names are equal, else `<read>><written>x<extent>`, a name being
// `<axis>@<stride>` on a logical axis, `s<step>.d<id>` on a unit's tensor and
// `s<step>.b<position>.<dimension>@<stride>` on a unit's boundary tensor that
// no logical axis names.
std::string describeCarriedDigit(const CarriedDigit &digit);

// The error, at the event's op `op`, that a chunk was asked for along
// `digit`, which the event doesn't carry; it carries `carried`.
InFlightDiagnostic emitNotCarried(Operation *op, const CarriedDigit &digit,
                                  ArrayRef<CarriedDigit> carried);

// One chunk of a kernel event in `count` chunks, along a digit it carries.
struct KernelChunkPrice {
  // The cost query at the chunk's placement: the kernel lowered on its chunk
  // mesh (ChunkAxis.h) with the digit's major part of extent `count` on the
  // chunk axis. A unit term's is the term's kernel with its glue, as the
  // manifest builds it (KernelCostQuery::priceUnitTermChunk), so it and the
  // term's whole price are prices of one kernel. An ordinary kernel's chunk
  // shares its structural key with the kernel holding that digit on a mesh
  // digit, so a search that priced that placement already holds it.
  KernelCost queried;
  unsigned count;
  // Whether the kind's base case refuses a unit term's chunk at `count`. A
  // term's chunks are recorded where its base case admits the whole digit on
  // the chunk axis; one that refuses its major part isn't priced, and the
  // event doesn't carry that digit for planning. A digit admitted at `count`
  // but not whole is never carried at all.
  bool refusedAtCount = false;
};

// One chunk of a communication event's collective, along a digit it carries:
// the whole collective (the chain every step of it belongs to) re-planned at
// the chunk's payload.
struct CollectiveChunkPrice {
  double latency;
  std::shared_ptr<const std::vector<PrimitiveStep>> steps;
};

using ChunkPrice = std::variant<KernelChunkPrice, CollectiveChunkPrice>;

// The prices of one chunk of a bound plan's events, each along a digit the
// event carries (assignCarries), in a given count of chunks. They are the
// input for choosing how many chunks to run an event in; the rollout doesn't
// read them.
//
// Prices are cached per part (a kernel, a unit's term or an edge), digit and
// count, so every step of a collective's chain shares one price.
//
// The events asked about were built by boundEvents from `order` and `parts`,
// which `query` priced, and `program` is DigitProgram::build's of the same
// module. `resolve` reads the slots the parts were read at; edges' reduction
// bodies are found through it. A collective's chunk is planned at the link
// parameters its whole was: an edge's at `edgeParams`, those leafParts priced
// edges at (PreparedProgram::meshParams), and a unit's relayout term's at
// `query`'s. Carries are read as PartCarries reads them, within `maxChunks`.
class ChunkPricer {
public:
  ChunkPricer(KernelCostQuery &query, const ProgramOrder &order,
              const LeafParts &parts, const DigitProgram &program,
              std::function<FailureOr<SlotFactors>(Value)> resolve,
              MeshCostParams edgeParams, unsigned maxChunks);
  ~ChunkPricer();

  // Whether a price of `event` reads its unit's plan laid out again: a unit's
  // term or relayout.
  bool readsUnitLayout(const Event &event) const;
  // The plan of `event`'s unit laid out again (layOutUnitAgain), for a caller
  // that keeps layouts longer than this pricer (by part key, across
  // rollouts).
  std::unique_ptr<UnitLayout> layOutUnit(const Event &event) const;

  // The price of one chunk of `event` along `digit` in `count` chunks, which
  // must divide the digit's extent and be at most the count carries were
  // tested at:
  // - a kernel event: the cost query at the chunk's placement;
  // - a communication event: its collective's layouts with the digit's major
  //   part held on a chunk axis, the collective built between them and priced
  //   without its chunk-axis atoms (withoutChunkAxis), which is the
  //   collective at the chunk's payload on the real mesh.
  //
  // A unit's term or relayout reads its plan from `layout`
  // (readsUnitLayout), or, when it is null, from a layout this pricer makes
  // and keeps by the unit's op.
  //
  // Fails, with an error emitted, when the event doesn't carry `digit`, or
  // when the chunk's collective can't be built. A chunk of a planned
  // collective is always planned.
  FailureOr<ChunkPrice> perChunk(const Event &event, const CarriedDigit &digit,
                                 unsigned count,
                                 const UnitLayout *layout = nullptr);

private:
  KernelChunkPrice queryKernelChunk(const Event &event,
                                    const CarriedChunk &chunk, unsigned count,
                                    const UnitLayout *layout);
  FailureOr<CollectiveChunkPrice>
  replanCollectiveChunk(const Event &event, const CarriedChunk &chunk,
                        unsigned count, const UnitLayout *layout);
  // `given`, or the layout of `event`'s unit this pricer keeps.
  const UnitLayout &layoutOf(const Event &event, const UnitLayout *given);

  KernelCostQuery &query;
  const ProgramOrder &order;
  std::function<FailureOr<SlotFactors>(Value)> resolve;
  MeshCostParams edgeParams;
  // The parts' view, built once for every event asked about.
  LeafPartsView parts;
  PartCarries carries;
  // Layouts by the unit kernel, for callers that keep none.
  std::map<Operation *, std::unique_ptr<UnitLayout>> unitLayouts;
  // By the part's op, its term (-1 for none), the digit and the count.
  using Key = std::tuple<Operation *, int64_t, CarriedDigit::Key, unsigned>;
  std::map<Key, ChunkPrice> prices;
};

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_CHUNK_CLASSES_H
