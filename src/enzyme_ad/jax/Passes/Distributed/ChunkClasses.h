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

#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

namespace mlir::enzyme::distributed {
struct MaterializedPlan;
} // namespace mlir::enzyme::distributed

namespace mlir::enzyme::distributed::lns {

// Why `chunk` is not an independent chunk of the term of `entry` with `roles`
// and `params` at `assignment`, or none when it is. `chunk` has one entry per
// tensor of the assignment, each naming a digit of its tensor or none.
std::optional<std::string> termChunkRejection(const GrammarKindEntry &entry,
                                              OperatorAxesAttr roles,
                                              DictionaryAttr params,
                                              const TermAssignment &assignment,
                                              const TermChunk &chunk);

// Why the chunk `onChunkAxis` holds (readingOnChunkAxis of `reading`, the
// kernel's own reading) is not an independent chunk of the kernel, or none
// when it is. The rule above applies to every body op that carries the chunk,
// described by recognize(): a term's kind, or a Shardy rule, under which a
// chunk on a reduction factor, or on a factor an op needs whole (an
// order-dependent op: a slice, reverse or sort along it), is refused. An op
// that a lowering-only base case lowers at the chunk's placement (an iota
// along the chunked dimension) is free along it: that base case reads the
// position from the decoded coordinates.
//
// A kernel holding a stateful op carries no chunk at all, whatever the op's
// shardings: a random number generator (stablehlo.rng, rng_bit_generator),
// whose chunks would each draw from the same state, or an op that isn't
// known to be free of memory effects (infeed, outfeed, send, recv, a custom
// call with side effects, a composite, a collective), which repeating per
// chunk could reorder or duplicate.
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

// A digit a unit's term can be chunked along, named within the unit alone. It
// stands for its lineage class (fixedPlanCarries). assignCarries names the
// class by the boundary digit it reaches, or keeps it private to the unit when
// it reaches none or another class shares that name.
struct UnitChunkDigit {
  // The lowest plan digit of the class.
  unsigned lineage;
  uint64_t extent;
  // Where the digit sits on each of the term's tensors, at the term's
  // assignment.
  TermChunk chunk;
};

// Per term of the fixed plan `plan`, chosen at `contract` (choosePlan) on the
// physical mesh `mesh`, the digits it can be chunked along, each named by its
// lineage class:
// - a relayout term: each digit unheld on both its sides at the same place of
//   the tensor, which its collective leaves where it is;
// - any other term: for each of its independentTermChunks, the digit on the
//   first tensor that has it.
//
// A lineage class is one digit of the data followed through the plan: the
// plan digits that a relayout's dimensions, or another term's paired
// dimensions, place at the same stride with the same extent. A batch digit is
// the same plan digit on both sides of a term, so its class runs through the
// plan.
//
// Lineage breaks at a relayout that cuts a digit differently on its two
// sides: the pieces start classes of their own, and a piece that reaches
// neither end of the unit is private to it.
std::vector<std::vector<UnitChunkDigit>>
fixedPlanCarries(const MaterializedPlan &plan, const TermAssignment &contract,
                 PhysicalMeshOp mesh);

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

// Fills each event's `carries`: the digits along which it can be lowered and
// priced one chunk at a time, chunk `j` of the event reading and writing chunk
// `j` of the digit alone (CarriedDigit).
//
// A digit is named by its chunk class (ChunkClass): between steps a logical
// axis, at a stride within it; inside a unit, a lineage class of the unit's
// plan (fixedPlanCarries), which takes the logical axis of the boundary digit
// it reaches, or is private to the unit when it reaches none.
//
// `events` are boundEvents' of `order` and `parts`, and `program` is
// DigitProgram::build's of the same module. Per event:
// - an ordinary kernel: for each partitioning slot that is one logical axis
//   whole, each of its device-local factors along which the kernel is an
//   independent chunk (kernelChunkRejection);
// - a unit's term under a fixed plan: the term's fixedPlanCarries, from the
//   unit's plan chosen again at its contract (nothing the search keeps holds
//   them), a boundary digit named by the logical axis of the kernel's binding
//   that holds it, else private to the unit. A name the bindings give to the
//   boundary digits of two classes (an add of the unit's output with its
//   input ties them) is no class's, and those classes are private too;
// - an edge collective's step: each digit both layouts leave unheld at the
//   same place of the tensor, which the collective's normal form pairs tile
//   atom to tile atom, when both sides name it by the same logical axis at
//   the same stride. Every step of one collective's chain carries what the
//   collective does;
// - the `end` event and a unit's closing event of no time: nothing.
//
// Known limits:
// - terms of guide and sparse plans carry nothing;
// - lineage breaks at a relayout that cuts digits differently on its two
//   sides (fixedPlanCarries), so a digit can lose its logical axis inside a
//   unit and be carried there as private.
void assignCarries(EventList &events, const ProgramOrder &order,
                   const LeafParts &parts, const DigitProgram &program);

// `digit` as distributed-print-plan-digits prints it:
// `<axis>@<stride>x<extent>` for a digit of a logical axis,
// `u<lineage>@s<step>x<extent>` for a class private to the unit at step <step>.
std::string describeCarriedDigit(const CarriedDigit &digit);

// One chunk of a kernel event, along a digit it carries.
struct KernelChunkPrice {
  // The event's time over the chunk count, k (ChunkPricer::perChunk says
  // when it is exact).
  double overChunks;
  // On request, the cost query at the chunk's placement: the kernel lowered
  // on its chunk mesh (ChunkAxis.h). For an ordinary kernel it shares its
  // structural key with the kernel holding that digit on a mesh digit, so a
  // search that priced that placement already holds it.
  std::optional<KernelCost> queried;
};

// One chunk of a communication event's collective, along a digit it carries:
// the whole collective (the chain every step of it belongs to) re-planned at
// the chunk's payload.
struct CollectiveChunkPrice {
  double latency;
  std::shared_ptr<const std::vector<PrimitiveStep>> steps;
};

using ChunkPrice = std::variant<KernelChunkPrice, CollectiveChunkPrice>;

class CarriesReader;

// The prices of one chunk of a bound plan's events, each along a digit the
// event carries (assignCarries). They are the input for choosing how many
// chunks to run an event in; the rollout doesn't read them.
//
// Prices are cached per part (a kernel, a unit's term or an edge), class and
// extent, so every step of a collective's chain shares one price.
//
// The events asked about were built by boundEvents from `order` and `parts`,
// which `query` priced, and `program` is DigitProgram::build's of the same
// module. `resolve` reads the slots the parts were read at; edges' reduction
// bodies are found through it. A collective's chunk is planned at the link
// parameters its whole was: an edge's at `edgeParams`, those leafParts priced
// edges at (PreparedProgram::meshParams), and a unit's relayout term's at
// `query`'s.
class ChunkPricer {
public:
  ChunkPricer(KernelCostQuery &query, const ProgramOrder &order,
              const LeafParts &parts, const DigitProgram &program,
              std::function<FailureOr<SlotFactors>(Value)> resolve,
              MeshCostParams edgeParams);
  ~ChunkPricer();

  // The price of one chunk of `event` along `digit`, of extent k:
  // - a kernel event: its time over k, and with `withQuery` the cost query at
  //   the chunk's placement;
  // - a communication event: its collective's layouts with the digit held on
  //   a chunk axis, the collective built between them and priced without its
  //   chunk-axis atoms (withoutChunkAxis), which is the collective at the
  //   chunk's payload on the real mesh.
  //
  // A kernel's time over k is exact only when every op's cost falls by k at
  // the chunk tile. Otherwise it is
  // - too cheap when an op is paid whole by every chunk: an init value every
  //   chunk reads, or the latency of a term kernel's collective;
  // - too dear when an op shrinks or vanishes at the chunk tile: the chunk
  //   digit's per-element index decode becomes scalar arithmetic, and a
  //   transpose of the tile becomes a reshape.
  // The query is the reference: it prices the chunk as lowered, under any
  // backend.
  //
  // Fails, with an error emitted, when the event doesn't carry `digit` or the
  // chunk's collective can't be built. A carried digit's chunk mesh always
  // fits the device bound (withChunkAxis), and a chunk of a planned
  // collective is always planned.
  FailureOr<ChunkPrice> perChunk(const Event &event, const CarriedDigit &digit,
                                 bool withQuery = false);

private:
  FailureOr<KernelCost> queryKernelChunk(const Event &event,
                                         const CarriedChunk &chunk);
  FailureOr<CollectiveChunkPrice>
  replanCollectiveChunk(const Event &event, const CarriedChunk &chunk);

  KernelCostQuery &query;
  const ProgramOrder &order;
  std::function<FailureOr<SlotFactors>(Value)> resolve;
  MeshCostParams edgeParams;
  std::unique_ptr<CarriesReader> reader;
  // By the part's op, its term (-1 for none), and the digit's class kind,
  // index and step, stride and extent.
  using Key = std::tuple<Operation *, int64_t, int, unsigned, unsigned,
                         uint64_t, uint64_t>;
  std::map<Key, ChunkPrice> prices;
};

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_CHUNK_CLASSES_H
