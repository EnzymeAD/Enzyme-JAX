// A test harness for the grammar kinds' base cases: lowers one GrammarTerm
// under a given TermAssignment to a per-device program, and wraps it in a
// global-shaped entry that XLA compiles with SPMD partitioning, so the result
// can be run on virtual devices and compared with the global operator.
//
// A term carrying a `distributed.term_chunk` attribute is lowered as one chunk
// (ChunkAxis.h): on a copy of its mesh with a chunk axis, the per-device
// program reading the partition id `id·k + j`, behind an entry whose global
// tensors are chunk `j`'s.
//
// The export is built here rather than through distributed-to-stablehlo, which
// takes a lowered DistributedFunction whose boundary is described by factor
// groups and must not interleave a held digit under a local one. A term's
// assignment has arbitrary digit order, so the entry instead rearranges each
// global tensor into a tile-major boundary tensor (one tile dimension per
// logical dimension, tiled by the held digits, then the local dimensions),
// which any assignment tiles evenly. The arguments and results of @main are
// replicated, leaving the slicing and gathering to XLA.

#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/ChunkAxis.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweredCommunication.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/TermLowering.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ChunkClasses.h"
#include "src/enzyme_ad/jax/Passes/Distributed/DistributedToStablehlo.h"
#include "src/enzyme_ad/jax/Utils.h"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_LOWERGRAMMARTERMPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

constexpr StringLiteral kAssignmentAttrName = "distributed.term_assignment";
constexpr StringLiteral kChunkAttrName = "distributed.term_chunk";
constexpr StringLiteral kPerDeviceEntryName = "main_per_device";

// A splat of one in `type`, whatever its element type.
Value createOnes(OpBuilder &builder, Location loc, RankedTensorType type) {
  return builder.create<stablehlo::ConstantOp>(
      loc, cast<ElementsAttr>(makeAttr(type, 1)));
}

//===----------------------------------------------------------------------===//
// Parts check
//===----------------------------------------------------------------------===//

// The first way `actual` differs from `expected`, or nullopt. Collectives are
// compared by their printed normal form and element width, which together cover
// every field, and communication ops by describeCommunication.
std::optional<std::string> describePartDifference(const Part &actual,
                                                  const Part &expected) {
  if (actual.content.index() != expected.content.index())
    return std::string("parts of different kinds");
  if (auto *communication = std::get_if<Part::Communication>(&actual.content)) {
    std::string actualText = describeCommunication(*communication);
    std::string expectedText =
        describeCommunication(std::get<Part::Communication>(expected.content));
    if (actualText != expectedText)
      return "communication " + actualText + " against " + expectedText;
    return std::nullopt;
  }
  auto *actualKernel = std::get_if<Part::Kernel>(&actual.content);
  auto *expectedKernel = std::get_if<Part::Kernel>(&expected.content);
  if (!actualKernel) {
    auto &a = std::get<NormalizedCollective>(actual.content);
    auto &b = std::get<NormalizedCollective>(expected.content);
    if (a.elementBytes != b.elementBytes)
      return "collectives of element bytes " + std::to_string(a.elementBytes) +
             " against " + std::to_string(b.elementBytes);
    std::string actualText = describeNormalizedCollective(a);
    std::string expectedText = describeNormalizedCollective(b);
    if (actualText != expectedText)
      return "collective\n" + actualText + "against\n" + expectedText;
    return std::nullopt;
  }
  if (actualKernel->kind != expectedKernel->kind)
    return "kernel " + actualKernel->kind + " against " + expectedKernel->kind;
  if (actualKernel->operandShapes != expectedKernel->operandShapes ||
      actualKernel->resultShapes != expectedKernel->resultShapes)
    return "kernel " + actualKernel->kind + " with different shapes";
  if (actualKernel->operandElementTypes !=
          expectedKernel->operandElementTypes ||
      actualKernel->resultElementTypes != expectedKernel->resultElementTypes)
    return "kernel " + actualKernel->kind + " with different element types";
  if (actualKernel->attributes != expectedKernel->attributes)
    return "kernel " + actualKernel->kind + " with different attributes";
  return std::nullopt;
}

// Fails with an error on `term` unless the kind's parts are what lowering
// emits. `mutate` optionally breaks the kind's parts first, to see that the
// check catches it.
LogicalResult verifyParts(const GrammarKindEntry &entry, GrammarTermOp term,
                          const TermAssignment &assignment, StringRef mutate) {
  if (!entry.parts)
    return term.emitError() << "the kind has no parts to check";
  FailureOr<SmallVector<Part, 4>> parts = entry.parts(term, assignment);
  if (failed(parts))
    return term.emitError() << "computing the kind's parts failed";
  FailureOr<SmallVector<Part, 4>> lowered =
      partsByLowering(entry, term, assignment);
  if (failed(lowered))
    return term.emitError() << "lowering the term to read off its parts failed";
  if (mutate == "part") {
    // Alters the first part that can change: a kernel with results gets another
    // result dimension, and a collective or communication op a payload size
    // that always differs.
    bool altered = false;
    for (Part &part : *parts) {
      if (auto *kernel = std::get_if<Part::Kernel>(&part.content)) {
        if (kernel->resultShapes.empty())
          continue;
        kernel->resultShapes.front().push_back(1);
      } else if (auto *communication =
                     std::get_if<Part::Communication>(&part.content)) {
        communication->summary.bytesIn = communication->summary.bytesIn * 2 + 1;
      } else {
        NormalizedCollective &collective =
            std::get<NormalizedCollective>(part.content);
        collective.payloadBytes = collective.payloadBytes * 2 + 1;
      }
      altered = true;
      break;
    }
    if (!altered)
      return term.emitError() << "mutate=part found no part to alter";
  } else if (mutate == "drop-part") {
    if (parts->empty())
      return term.emitError() << "mutate=drop-part found no part to drop";
    parts->pop_back();
  }
  if (parts->size() != lowered->size())
    return term.emitError()
           << "parts has " << parts->size() << " entries, but lowering emits "
           << lowered->size();
  for (auto [index, pair] : llvm::enumerate(llvm::zip(*parts, *lowered)))
    if (std::optional<std::string> difference =
            describePartDifference(std::get<0>(pair), std::get<1>(pair)))
      return term.emitError() << "part " << index
                              << " differs from the lowering: " << *difference;
  return success();
}

//===----------------------------------------------------------------------===//
// The chunk
//===----------------------------------------------------------------------===//

// Which chunk of the term to lower, and along which digits.
struct ChunkRequest {
  // The chunk count, the product of the attribute's `extents`.
  int64_t count;
  // The chunk coordinate `j`, below the count.
  int64_t index;
  // The digits the chunk takes, major-first, at the extents they give
  // (chunkDigitsFrom), on the assignment before any is split.
  SmallVector<TermChunk> members;
};

// Reads the `distributed.term_chunk` attribute on `term`, whose assignment is
// `assignment`:
//
//   {extents = array<i64: ...>, index = j,
//    inputs = [array<i64: dimension, digit> | array<i64>, ...],
//    outputs = [...]}
//
// with one entry per tensor of the assignment: the place of the chunk's major
// end, or empty for a tensor that doesn't carry it. The chunk count is the
// product of `extents`, and on each tensor that carries the chunk, it takes
// the digits that count reaches from the major end (chunkDigitsFrom), which
// must give the same extents on every such tensor. Only the product of
// `extents` is read: the tile fixes the cut, so `[2, 3]` on a tile cut 3·2
// lowers as [3, 2]. termChunkRejection checks that the chunk is independent
// along each digit taken.
FailureOr<ChunkRequest> parseChunk(GrammarTermOp term, Attribute attribute,
                                   const TermAssignment &assignment) {
  auto dictionary = dyn_cast<DictionaryAttr>(attribute);
  if (!dictionary)
    return term.emitError() << kChunkAttrName << " must be a dictionary";
  ChunkRequest request;
  auto extents = dictionary.getAs<DenseI64ArrayAttr>("extents");
  std::variant<int64_t, std::string> count =
      chunkCountOf(extents ? extents.asArrayRef() : ArrayRef<int64_t>());
  if (auto *reason = std::get_if<std::string>(&count))
    return term.emitError() << "the chunk's `extents` " << *reason;
  request.count = std::get<int64_t>(count);
  auto index = dictionary.getAs<IntegerAttr>("index");
  if (!index || index.getInt() < 0 || index.getInt() >= request.count)
    return term.emitError()
           << "the chunk needs an integer `index` below its count";
  request.index = index.getInt();

  // Per tensor, the digits the chunk takes from its major end, if it has one.
  SmallVector<std::optional<SmallVector<ChunkDigit>>> inputDigits, outputDigits;
  // The first tensor that carries the chunk: its name and digits.
  std::optional<std::pair<std::string, SmallVector<ChunkDigit>>> first;
  for (bool isOutput : {false, true}) {
    ArrayRef<TensorAssignment> tensors =
        isOutput ? assignment.outputs : assignment.inputs;
    StringRef name = isOutput ? "outputs" : "inputs";
    auto entries = dictionary.getAs<ArrayAttr>(name);
    if (!entries || entries.size() != tensors.size())
      return term.emitError()
             << "the chunk needs `" << name << "`, one entry per tensor";
    SmallVector<std::optional<SmallVector<ChunkDigit>>> &digits =
        isOutput ? outputDigits : inputDigits;
    for (auto [position, entry, tensor] : llvm::enumerate(entries, tensors)) {
      std::string tensorName = getTensorPositionName(isOutput, position);
      auto pair = dyn_cast<DenseI64ArrayAttr>(entry);
      if (pair && pair.empty()) {
        digits.push_back(std::nullopt);
        continue;
      }
      if (!pair || pair.size() != 2 || pair[0] < 0 ||
          pair[0] >= (int64_t)tensor.dims.size() || pair[1] < 0 ||
          pair[1] >= (int64_t)tensor.dims[pair[0]].size())
        return term.emitError()
               << "the chunk's entry for " << tensorName
               << " must be empty or (dimension, digit) naming a digit of "
                  "its tensor";
      DigitPlace place{pair[0], pair[1]};
      if (getHoldingMeshDigit(tensor, place) ||
          getDigitExtent(tensor, place) < 2)
        return term.emitError() << "the chunk's entry for " << tensorName
                                << " must name an unheld digit of extent at "
                                   "least 2";
      std::variant<SmallVector<ChunkDigit>, std::string> taken =
          chunkDigitsFrom(tensor, place, request.count);
      if (auto *reason = std::get_if<std::string>(&taken))
        return term.emitError()
               << "the chunk doesn't reach " << request.count << " chunks on "
               << tensorName << ": " << *reason;
      auto &tensorDigits = std::get<SmallVector<ChunkDigit>>(taken);
      auto extentsOf = [](ArrayRef<ChunkDigit> chunkDigits) {
        return llvm::map_to_vector(
            chunkDigits, [](const ChunkDigit &digit) { return digit.extent; });
      };
      if (!first)
        first.emplace(tensorName, tensorDigits);
      else if (extentsOf(first->second) != extentsOf(tensorDigits))
        return term.emitError()
               << first->first << " and " << tensorName
               << " take the chunk in digits of different extents";
      digits.push_back(std::move(tensorDigits));
    }
  }
  if (!first)
    return term.emitError()
           << "the chunk is not independent: no tensor carries the chunk";

  for (auto [member, digit] : llvm::enumerate(first->second)) {
    TermChunk &chunk = request.members.emplace_back();
    chunk.extent = digit.extent;
    auto placeAt = [&, member = member](
                       const std::optional<SmallVector<ChunkDigit>> &taken)
        -> std::optional<DigitPlace> {
      if (!taken)
        return std::nullopt;
      return (*taken)[member].place;
    };
    chunk.inputs = llvm::map_to_vector(inputDigits, placeAt);
    chunk.outputs = llvm::map_to_vector(outputDigits, placeAt);
  }
  return request;
}

// `assignment` with each chunk digit of `members` at extent 1: the tensors
// one chunk reads and writes, on the real mesh. The members are whole digits
// of `assignment` (takeChunkDigits).
TermAssignment chunkTensors(const TermAssignment &assignment,
                            ArrayRef<TermChunk> members) {
  TermAssignment tensors = assignment;
  auto shrink = [](TensorAssignment &tensor, std::optional<DigitPlace> place) {
    if (place)
      tensor.dims[place->dimension][place->digit] = 1;
  };
  for (const TermChunk &member : members) {
    for (auto [tensor, place] : llvm::zip_equal(tensors.inputs, member.inputs))
      shrink(tensor, place);
    for (auto [tensor, place] :
         llvm::zip_equal(tensors.outputs, member.outputs))
      shrink(tensor, place);
  }
  return tensors;
}

//===----------------------------------------------------------------------===//
// The global entry
//===----------------------------------------------------------------------===//

// How one tensor crosses between its global form and the per-device program:
// the global tensor's digits are reshaped, transposed so that each logical
// dimension's held digits come first, then the local dimensions' digits, and
// reshaped into the boundary tensor, whose tile dimensions XLA shards.
//
// With replicas exposed, the tensor has one more leading dimension, tiled over
// the mesh digits the tensor doesn't hold. XLA takes a replicated result from
// one device of each replica group, so this is how every copy is returned to
// be compared.
struct Boundary {
  // The extent of the leading replica dimension, 1 when there is none.
  int64_t replicas = 1;
  // The global tensor reshaped to one dimension per digit.
  SmallVector<int64_t> digitShape;
  // The transpose to boundary order: result dimension t is digit
  // permutation[t].
  SmallVector<int64_t> permutation;
  // The extents of the digits in boundary order.
  SmallVector<int64_t> orderedShape;
  // The boundary tensor: a tile dimension per logical dimension, then the
  // local dimensions.
  SmallVector<int64_t> boundaryShape;
  // What one device holds of the boundary tensor: the tile dimensions are 1.
  SmallVector<int64_t> manualShape;
  std::string sharding;
};

Boundary getBoundary(const TensorAssignment &tensor, const TermMesh &mesh,
                     ArrayRef<PhysicalCommAxisType> physicalAxes,
                     uint64_t deviceCount, bool exposeReplicas) {
  Boundary boundary;
  DimensionDigits shardedDigits;
  auto getDeviceAtom = [&](const MeshDigit &meshDigit) {
    return axis::AxisAtom{(uint64_t)meshDigit.extent,
                          (uint64_t)meshDigit.stride *
                              physicalAxes[meshDigit.axis].getIdStride()};
  };
  if (exposeReplicas) {
    SmallVector<axis::AxisAtom> replicated;
    for (auto [held, meshDigit] : llvm::zip_equal(tensor.layout, mesh.digits))
      if (!held) {
        boundary.replicas *= meshDigit.extent;
        replicated.push_back(getDeviceAtom(meshDigit));
      }
    if (boundary.replicas > 1) {
      boundary.digitShape.push_back(boundary.replicas);
      boundary.permutation.push_back(0);
      boundary.orderedShape.push_back(boundary.replicas);
      boundary.boundaryShape.push_back(boundary.replicas);
      boundary.manualShape.push_back(1);
      shardedDigits.push_back(std::move(replicated));
    }
  }
  // Flat position of each digit in the digit shape.
  SmallVector<SmallVector<int64_t>> flat;
  for (ArrayRef<int64_t> digits : tensor.dims) {
    flat.emplace_back();
    for (int64_t extent : digits) {
      flat.back().push_back(boundary.digitShape.size());
      boundary.digitShape.push_back(extent);
    }
  }

  auto place = [&](DigitPlace at) {
    boundary.permutation.push_back(flat[at.dimension][at.digit]);
    boundary.orderedShape.push_back(tensor.dims[at.dimension][at.digit]);
  };
  for (auto [dimension, digits] : llvm::enumerate(tensor.dims)) {
    int64_t tile = 1;
    SmallVector<axis::AxisAtom> &sharded = shardedDigits.emplace_back();
    for (int64_t digit = 0, count = digits.size(); digit < count; ++digit)
      for (auto [held, meshDigit] :
           llvm::zip_equal(tensor.layout, mesh.digits)) {
        if (!held || *held != DigitPlace{(int64_t)dimension, digit})
          continue;
        place(*held);
        tile *= meshDigit.extent;
        sharded.push_back(getDeviceAtom(meshDigit));
      }
    boundary.boundaryShape.push_back(tile);
    boundary.manualShape.push_back(1);
  }
  for (ArrayRef<DigitPlace> dimension : tensor.localOrder) {
    int64_t size = 1;
    for (DigitPlace at : dimension) {
      place(at);
      size *= tensor.dims[at.dimension][at.digit];
    }
    shardedDigits.emplace_back();
    boundary.boundaryShape.push_back(size);
    boundary.manualShape.push_back(size);
  }
  boundary.sharding = formatHloSharding(shardedDigits, deviceCount);
  return boundary;
}

// Turns the partition id argument at `position` of a lowered term
// (lowerTermPerDevice) back into a stablehlo.partition_id at the start of its
// body: @main passes the per-device entry only the local tiles, and each
// device reads its own id. Lowering chunk `j` of `k`, the argument is
// `id·k + j`, as ChunkAxis.h numbers the chunk mesh.
void readPartitionIdInBody(func::FuncOp function, unsigned position,
                           const ChunkRequest *chunk) {
  Block &body = function.getBody().front();
  OpBuilder builder = OpBuilder::atBlockBegin(&body);
  Location loc = function.getLoc();
  Value partitionId = builder.create<stablehlo::PartitionIdOp>(loc);
  if (chunk)
    partitionId = buildChunkPartitionId(builder, loc, partitionId, chunk->count,
                                        chunk->index);
  body.getArgument(position).replaceAllUsesWith(partitionId);
  body.eraseArgument(position);
  function.setType(builder.getFunctionType(body.getArgumentTypes(),
                                           function.getResultTypes()));
}

struct LowerGrammarTermPass
    : public impl::LowerGrammarTermPassBase<LowerGrammarTermPass> {
  using LowerGrammarTermPassBase::LowerGrammarTermPassBase;

  void runOnOperation() override {
    if (failed(run()))
      signalPassFailure();
  }

  // Fails, with an error on the first communication op of `term` whose device
  // ids disagree with its summary on `mesh`. With mutate=communication-ids,
  // first retargets the first op's first pair across one of `digits` that it
  // doesn't declare.
  LogicalResult checkCommunication(LoweredTerm &term, PhysicalMeshOp mesh,
                                   ArrayRef<MeshDigit> digits) {
    SmallVector<Operation *> communication;
    for (Operation &op : term.getEmittedOps())
      if (op.hasAttr(kCommunicationAttrName))
        communication.push_back(&op);
    if (mutate == "communication-ids" &&
        (communication.empty() || failed(retargetFirstPairOffSummary(
                                      communication.front(), mesh, digits))))
      return term.function.emitError()
             << "mutate=communication-ids found no pair to retarget across an "
                "undeclared digit";
    for (Operation *op : communication)
      if (std::optional<std::string> mismatch = checkCommunicationIds(op, mesh))
        return op->emitError()
               << "the device ids disagree with the communication summary: "
               << *mismatch;
    return success();
  }

  LogicalResult run() {
    ModuleOp module = getOperation();
    MLIRContext *context = &getContext();
    if (!mutate.empty() && mutate != "lowering" && mutate != "part" &&
        mutate != "drop-part" && mutate != "communication-ids")
      return module.emitError() << "mutate must be `lowering`, `part`, "
                                   "`drop-part` or `communication-ids`, found `"
                                << mutate << "`";
    if ((mutate == "part" || mutate == "drop-part") && !checkParts)
      return module.emitError() << "mutate=" << mutate << " needs check-parts";

    SmallVector<GrammarTermOp> terms;
    module.walk([&](GrammarTermOp term) {
      if (term->hasAttr(kAssignmentAttrName))
        terms.push_back(term);
    });
    if (terms.size() != 1)
      return module.emitError()
             << "expected exactly one grammar term with a "
             << kAssignmentAttrName << " attribute, found " << terms.size();
    GrammarTermOp term = terms.front();

    auto attribute =
        dyn_cast<DictionaryAttr>(term->getAttr(kAssignmentAttrName));
    if (!attribute)
      return term.emitError() << kAssignmentAttrName << " must be a dictionary";
    FailureOr<TermAssignment> assignment = parseTermAssignment(term, attribute);
    if (failed(assignment))
      return failure();
    if (assignment->inputs.size() != term.getInputs().size() ||
        assignment->outputs.size() != term.getOutputs().size())
      return term.emitError()
             << "the assignment has " << assignment->inputs.size()
             << " inputs and " << assignment->outputs.size()
             << " outputs, but the term has " << term.getInputs().size()
             << " and " << term.getOutputs().size();
    // Each assigned tensor must have the shape of the term's.
    OperatorAxesAttr roles = term.getRoles();
    for (bool isOutput : {false, true}) {
      ArrayRef<TensorAssignment> tensors =
          isOutput ? assignment->outputs : assignment->inputs;
      for (auto [position, tensor] : llvm::enumerate(tensors)) {
        std::string name = getTensorPositionName(isOutput, position);
        int64_t rank = roles.getMappings(isOutput)[position].getRank();
        if ((int64_t)tensor.dims.size() != rank)
          return term.emitError()
                 << name << " of the assignment has " << tensor.dims.size()
                 << " dimensions, but the term's has " << rank;
        for (auto [dimension, digits] : llvm::enumerate(tensor.dims)) {
          int64_t size = getDimensionSize(digits);
          int64_t expected = roles.getDimExtent(isOutput, position, dimension);
          if (size != expected)
            return term.emitError() << name << " of the assignment has size "
                                    << size << " in dimension " << dimension
                                    << ", but the term's has " << expected;
        }
      }
    }

    const GrammarKindEntry *entry =
        getGrammarRegistry(context).lookup(term.getKind());
    if (!entry)
      return term.emitError()
             << "the kind " << term.getKind() << " is not registered";
    if (entry->verify && failed(verifyGrammarKind(term, *entry)))
      return failure();

    PhysicalMeshOp mesh = getAssignmentMesh(term, *assignment);
    if (mesh->hasAttr(kChunkAxisAttrName))
      return mesh.emitError()
             << "a program's mesh can't carry " << kChunkAxisAttrName
             << ", which marks a kernel's chunk mesh";
    // What is lowered: the term's assignment on its mesh, or one chunk's on a
    // chunk mesh. `global` holds the global tensors @main takes and returns,
    // on the real mesh: the term's, or one chunk's.
    std::optional<ChunkRequest> chunk;
    OwningOpRef<PhysicalMeshOp> chunkMesh;
    TermAssignment lowered = *assignment;
    TermAssignment global = *assignment;
    if (Attribute attribute = term->getAttr(kChunkAttrName)) {
      FailureOr<ChunkRequest> parsed = parseChunk(term, attribute, *assignment);
      if (failed(parsed))
        return failure();
      chunk = std::move(*parsed);
      // Parts are read on the mesh the assignment names, which a chunk's
      // assignment doesn't match, and lowered collectives would form groups
      // over the chunk axis's devices, which don't exist.
      if (printParts || checkParts)
        return term.emitError()
               << "print-parts and check-parts don't read a chunk's parts";
      if (lowerCollectives)
        return term.emitError() << "lowering a chunk's collectives is not "
                                   "implemented: they name the chunk axis";
      TermAssignment taken = *assignment;
      SmallVector<TermChunk> members = takeChunkDigits(taken, chunk->members);
      for (const TermChunk &member : members)
        if (std::optional<std::string> rejection = lns::termChunkRejection(
                *entry, term.getRoles(), term.getParamsAttr(), taken, member))
          return term.emitError()
                 << "the chunk is not independent: " << *rejection;
      FailureOr<OwningOpRef<PhysicalMeshOp>> copy =
          withChunkAxis(mesh, chunk->count);
      if (failed(copy))
        return failure();
      chunkMesh = std::move(*copy);
      lowered = chunkTermAssignment(taken, members, *getChunkAxis(*chunkMesh));
      global = chunkTensors(taken, members);
    }
    if (entry->admits && !entry->admits(term, lowered))
      return term.emitError() << "the kind's base case does not admit this "
                                 "assignment";
    if (printParts) {
      FailureOr<SmallVector<Part, 4>> parts =
          partsOf(*entry, term, *assignment);
      if (failed(parts))
        return term.emitError() << "computing the kind's parts failed";
      for (const Part &part : *parts)
        llvm::errs() << printPart(part) << "\n";
    }
    if (checkParts && failed(verifyParts(*entry, term, *assignment, mutate)))
      return failure();

    SmallVector<PhysicalCommAxisType> physicalAxes = getPhysicalAxes(mesh);
    uint64_t deviceCount = getDenseDeviceCount(physicalAxes);

    auto [inputElementTypes, outputElementTypes] = getElementTypes(term);
    SmallVector<Boundary, 2> inputBoundaries, outputBoundaries;
    for (const TensorAssignment &tensor : global.inputs)
      inputBoundaries.push_back(
          getBoundary(tensor, global.mesh, physicalAxes, deviceCount, false));
    for (const TensorAssignment &tensor : global.outputs)
      outputBoundaries.push_back(getBoundary(tensor, global.mesh, physicalAxes,
                                             deviceCount, exposeReplicas));

    // Everything the module held but the mesh, for erasing once lowered.
    SmallVector<Operation *> previous;
    for (Operation &op : *module.getBody())
      if (&op != mesh.getOperation())
        previous.push_back(&op);

    OpBuilder builder(context);
    builder.setInsertionPointToEnd(module.getBody());
    Location loc = term.getLoc();
    FailureOr<LoweredTerm> loweredTerm =
        lowerTermPerDevice(*entry, term, lowered, chunkMesh ? *chunkMesh : mesh,
                           /*glue=*/nullptr, /*emitDeviceIds=*/true);
    if (failed(loweredTerm))
      return term.emitError() << "lowering the term failed";
    // The per-device program runs, so its communication needs channels, as
    // the per-device lowering gives each spliced op one.
    for (Operation &op : loweredTerm->getEmittedOps())
      if (op.hasAttr(kCommunicationAttrName))
        assignFreshChannel(&op);
    if (failed(checkCommunication(*loweredTerm, mesh, assignment->mesh.digits)))
      return failure();
    func::FuncOp perDevice = loweredTerm->function;
    perDevice->remove();
    module.getBody()->push_back(perDevice);
    perDevice.setSymName(kPerDeviceEntryName);
    perDevice.setPrivate();
    readPartitionIdInBody(perDevice, loweredTerm->numInputs,
                          chunk ? &*chunk : nullptr);
    if (mutate == "lowering") {
      Operation *returnOp = perDevice.getBody().front().getTerminator();
      OpBuilder mutation(returnOp);
      for (OpOperand &output : returnOp->getOpOperands()) {
        Value one = createOnes(mutation, loc,
                               cast<RankedTensorType>(output.get().getType()));
        output.set(mutation.create<stablehlo::AddOp>(loc, output.get(), one));
      }
    }

    SmallVector<Type> globalInputs, globalOutputs;
    for (auto [tensor, element] :
         llvm::zip_equal(global.inputs, inputElementTypes))
      globalInputs.push_back(getGlobalType(tensor, element));
    for (auto [tensor, element, boundary] : llvm::zip_equal(
             global.outputs, outputElementTypes, outputBoundaries)) {
      RankedTensorType type = getGlobalType(tensor, element);
      if (boundary.replicas > 1) {
        SmallVector<int64_t> shape{boundary.replicas};
        shape.append(type.getShape().begin(), type.getShape().end());
        type = type.clone(shape);
      }
      globalOutputs.push_back(type);
    }
    auto entryFunction = builder.create<func::FuncOp>(
        loc, kEntryFunctionName,
        builder.getFunctionType(globalInputs, globalOutputs));
    Attribute replicated = builder.getDictionaryAttr({builder.getNamedAttr(
        kShardingAttrName, builder.getStringAttr(kReplicatedSharding))});
    entryFunction.setAllArgAttrs(
        SmallVector<Attribute>(globalInputs.size(), replicated));
    entryFunction.setAllResultAttrs(
        SmallVector<Attribute>(globalOutputs.size(), replicated));
    builder.setInsertionPointToStart(entryFunction.addEntryBlock());

    SmallVector<Value> arguments;
    for (auto [argument, boundary, localType] :
         llvm::zip_equal(entryFunction.getArguments(), inputBoundaries,
                         perDevice.getArgumentTypes())) {
      Value value = reshapeTo(builder, loc, argument, boundary.digitShape);
      value = transposeBy(builder, loc, value, boundary.permutation);
      value = reshapeTo(builder, loc, value, boundary.boundaryShape);
      value = createShardingCustomCall(builder, loc, "Sharding", value,
                                       value.getType(), boundary.sharding);
      value = createShardingCustomCall(
          builder, loc, "SPMDFullToShardShape", value,
          cast<RankedTensorType>(value.getType()).clone(boundary.manualShape),
          kManualSharding);
      arguments.push_back(reshapeTo(
          builder, loc, value, cast<RankedTensorType>(localType).getShape()));
    }
    auto call = builder.create<func::CallOp>(loc, perDevice, arguments);
    SmallVector<Value> results;
    for (auto [local, boundary, globalType] :
         llvm::zip_equal(call.getResults(), outputBoundaries, globalOutputs)) {
      Value value = reshapeTo(builder, loc, local, boundary.manualShape);
      value = createShardingCustomCall(builder, loc, "Sharding", value,
                                       value.getType(), kManualSharding);
      value = createShardingCustomCall(
          builder, loc, "SPMDShardToFullShape", value,
          cast<RankedTensorType>(value.getType()).clone(boundary.boundaryShape),
          boundary.sharding);
      value = reshapeTo(builder, loc, value, boundary.orderedShape);
      value = transposeBy(builder, loc, value,
                          invertPermutationVector(boundary.permutation));
      results.push_back(reshapeTo(
          builder, loc, value, cast<RankedTensorType>(globalType).getShape()));
    }
    builder.create<func::ReturnOp>(loc, results);

    // The term and the module's other contents are no longer needed, and the
    // mesh stays only if the lowering left ops that still refer to it.
    for (Operation *op : previous)
      op->dropAllReferences();
    for (Operation *op : previous)
      op->erase();
    if (lowerCollectives) {
      OpPassManager lowering(ModuleOp::getOperationName());
      lowering.addPass(createLowerCollectivesPass());
      if (failed(runPipeline(lowering, module)))
        return failure();
      SmallVector<Operation *> axisOps;
      module.walk([&](Operation *op) {
        if (isAxisAlgebraOp(op))
          axisOps.push_back(op);
      });
      eraseUnusedAxisOps(axisOps);
    }
    bool meshInUse = false;
    module.walk([&](Operation *op) {
      meshInUse |=
          isa<DistributedDialect>(op->getDialect()) && !isa<PhysicalMeshOp>(op);
    });
    // The collectives a chunk's lowering left name the chunk mesh, which takes
    // the mesh's place under the same symbol.
    if (meshInUse && chunkMesh) {
      OpBuilder(mesh).clone(**chunkMesh);
      mesh->erase();
    } else if (!meshInUse) {
      mesh->erase();
    }
    module->setAttr("mhlo.num_partitions",
                    builder.getI32IntegerAttr(deviceCount));
    module->setAttr("mhlo.num_replicas", builder.getI32IntegerAttr(1));
    return success();
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
