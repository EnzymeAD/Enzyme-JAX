#include "src/enzyme_ad/jax/Passes/Distributed/ChunkClasses.h"

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/UnitPlan.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/UnitPlanPlacement.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/AtomKeys.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LogicalAxisOverlap.h"
#include "src/enzyme_ad/jax/Passes/Distributed/PerDeviceLowering.h"

#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/DebugStringHelper.h"
#include "mlir/Transforms/RegionUtils.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/raw_ostream.h"

#include <numeric>
#include <variant>

#define DEBUG_TYPE "distributed-chunk-classes"

namespace mlir::enzyme::distributed::lns {

namespace {

// The digit of a chunk's class as one tensor holds it, which is the same on
// every tensor that carries the chunk.
struct ClassDigit {
  enum class Kind {
    // An operator axis of the roles.
    OperatorAxis,
    // A dimension past the roles' own, by its index past them.
    BatchDimension,
    // For a kind with paired dimensions: an input dimension, which stands for
    // the output dimension paired with it too.
    PairedDimension,
  };
  Kind kind;
  int64_t index;
  // The digit's stride within its axis or dimension.
  uint64_t stride;

  bool operator==(const ClassDigit &other) const {
    return kind == other.kind && index == other.index && stride == other.stride;
  }
};

llvm::raw_ostream &operator<<(llvm::raw_ostream &os, const ClassDigit &digit) {
  switch (digit.kind) {
  case ClassDigit::Kind::OperatorAxis:
    os << "operator axis ";
    break;
  case ClassDigit::Kind::BatchDimension:
    os << "batch dimension ";
    break;
  case ClassDigit::Kind::PairedDimension:
    os << "paired dimension ";
    break;
  }
  return os << digit.index << " at stride " << digit.stride;
}

// termChunkRejection's view of one term: its roles and how its kind treats
// each axis.
struct ChunkedTerm {
  OperatorAxesAttr roles;
  // Set for a kind whose input and output elements coincide along paired
  // dimensions: (input dimension, output dimension) pairs.
  std::optional<SmallVector<std::pair<int64_t, int64_t>>> pairs;
  SmallVector<AxisShardingType> shardingTypes;
  SmallVector<int64_t> batchAxes;

  int64_t numRoleDimensions(bool isOutput, int64_t position) const {
    return roles.getMappings(isOutput)[position].getDimMappings().size();
  }

  // The class digit `tensor`, at `position` among the inputs or outputs,
  // holds at `place`, or why the term isn't free along it.
  std::variant<ClassDigit, std::string>
  classDigitOf(bool isOutput, int64_t position, const TensorAssignment &tensor,
               DigitPlace place) const {
    auto stride = (uint64_t)getDigitWeight(tensor, place);
    int64_t roleDimensions = numRoleDimensions(isOutput, position);
    if (place.dimension >= roleDimensions)
      return ClassDigit{ClassDigit::Kind::BatchDimension,
                        place.dimension - roleDimensions, stride};
    if (pairs) {
      if (!isOutput)
        return ClassDigit{ClassDigit::Kind::PairedDimension, place.dimension,
                          stride};
      auto pair = llvm::find_if(*pairs, [&](auto inputAndOutput) {
        return inputAndOutput.second == place.dimension;
      });
      assert(pair != pairs->end() &&
             "the one kind with paired dimensions, the relayout, pairs every "
             "dimension");
      return ClassDigit{ClassDigit::Kind::PairedDimension, pair->first, stride};
    }

    DigitOnAxes onAxes = digitAxesOf(roles, isOutput, position,
                                     tensor)[place.dimension][place.digit];
    std::string reason;
    llvm::raw_string_ostream os(reason);
    for (int64_t axis : onAxes.axes)
      if (!llvm::is_contained(batchAxes, axis) &&
          shardingTypes[axis].kind != AxisShardingType::Kind::Free) {
        os << "lies on operator axis " << axis << ", which is "
           << shardingTypes[axis];
        return reason;
      }
    if (onAxes.axes.size() != 1) {
      os << "lies across operator axes ";
      llvm::interleave(onAxes.axes, os, " and ");
      return reason;
    }
    if (!onAxes.strideInAxis) {
      os << "doesn't nest in operator axis " << onAxes.axes.front();
      return reason;
    }
    return ClassDigit{ClassDigit::Kind::OperatorAxis, onAxes.axes.front(),
                      *onAxes.strideInAxis};
  }

  // Whether `tensor`, at `position` among the inputs or outputs, has the
  // axis or dimension of `digit` at all, so that it must carry the chunk.
  bool has(bool isOutput, int64_t position, const TensorAssignment &tensor,
           const ClassDigit &digit) const {
    switch (digit.kind) {
    case ClassDigit::Kind::OperatorAxis:
      return llvm::any_of(
          roles.getMappings(isOutput)[position].getDimMappings(),
          [&](sdy::DimMappingAttr dimension) {
            return llvm::is_contained(dimension.getFactorIndices(),
                                      digit.index);
          });
    case ClassDigit::Kind::BatchDimension:
      return (int64_t)tensor.dims.size() >
             numRoleDimensions(isOutput, position) + digit.index;
    case ClassDigit::Kind::PairedDimension:
      return !isOutput || llvm::any_of(*pairs, [&](auto inputAndOutput) {
        return inputAndOutput.first == digit.index;
      });
    }
    llvm_unreachable("unknown class digit kind");
  }
};

// Whether `pairs` pair every dimension of the one input and the one output of
// `roles`, each once.
[[maybe_unused]] bool
pairsEveryDimension(OperatorAxesAttr roles,
                    ArrayRef<std::pair<int64_t, int64_t>> pairs) {
  if (roles.getMappings(false).size() != 1 ||
      roles.getMappings(true).size() != 1)
    return false;
  size_t inputRank = roles.getMappings(false)[0].getDimMappings().size();
  size_t outputRank = roles.getMappings(true)[0].getDimMappings().size();
  llvm::SmallDenseSet<int64_t> inputs, outputs;
  for (auto [input, output] : pairs)
    if (!inputs.insert(input).second || !outputs.insert(output).second)
      return false;
  return inputs.size() == inputRank && outputs.size() == outputRank;
}

// The rule's view of a term of `entry` with `roles` and `params`.
ChunkedTerm describeTerm(const GrammarKindEntry &entry, OperatorAxesAttr roles,
                         DictionaryAttr params) {
  ChunkedTerm term{
      roles, std::nullopt, shardingTypesOf(entry, roles, params), {}};
  if (entry.pairedDimensions) {
    term.pairs = entry.pairedDimensions(roles);
    assert(pairsEveryDimension(roles, *term.pairs) &&
           "a kind whose elements coincide along paired dimensions (the "
           "relayout) pairs every dimension of its input and output");
  }
  if (entry.peelBatch)
    term.batchAxes = entry.peelBatch(roles, params).batchAxes;
  return term;
}

// The dimensions of the first of `outputs` that hold a mesh digit, as a
// lowering-only base case's needsBaseCase reads them; empty without outputs.
SmallVector<int64_t> heldDimensions(ArrayRef<TensorAssignment> outputs) {
  SmallVector<int64_t> held;
  if (outputs.empty())
    return held;
  for (const std::optional<DigitPlace> &place : outputs.front().layout)
    if (place && !llvm::is_contained(held, place->dimension))
      held.push_back(place->dimension);
  llvm::sort(held);
  return held;
}

// termChunkRejection for the term `term` describes.
std::optional<std::string> chunkRejection(const ChunkedTerm &term,
                                          const TermAssignment &assignment,
                                          const TermChunk &chunk) {
  // The class digit of the first tensor that carries the chunk, and its name.
  std::optional<std::pair<ClassDigit, std::string>> first;
  for (bool isOutput : {false, true}) {
    ArrayRef<TensorAssignment> tensors =
        isOutput ? assignment.outputs : assignment.inputs;
    ArrayRef<std::optional<DigitPlace>> places =
        isOutput ? chunk.outputs : chunk.inputs;
    for (auto [position, tensor, place] : llvm::enumerate(tensors, places)) {
      if (!place)
        continue;
      std::string name = getTensorPositionName(isOutput, position);
      std::string reason;
      llvm::raw_string_ostream os(reason);
      os << "the chunk digit of " << name << " ";
      int64_t extent = getDigitExtent(tensor, *place);
      if (extent != chunk.extent) {
        os << "has extent " << extent << ", not the chunk's " << chunk.extent;
        return reason;
      }
      if (std::optional<size_t> holder = getHoldingMeshDigit(tensor, *place)) {
        os << "is held by mesh digit " << *holder;
        return reason;
      }
      std::variant<ClassDigit, std::string> digit =
          term.classDigitOf(isOutput, position, tensor, *place);
      if (auto *rejection = std::get_if<std::string>(&digit)) {
        os << *rejection;
        return reason;
      }
      ClassDigit classDigit = std::get<ClassDigit>(digit);
      if (!first) {
        first.emplace(classDigit, name);
        continue;
      }
      if (!(classDigit == first->first)) {
        std::string different;
        llvm::raw_string_ostream(different)
            << first->second << " and " << name
            << " hold different digits: " << first->first << " against "
            << classDigit;
        return different;
      }
    }
  }
  if (!first)
    return std::string("no tensor carries the chunk");

  for (bool isOutput : {false, true}) {
    ArrayRef<TensorAssignment> tensors =
        isOutput ? assignment.outputs : assignment.inputs;
    ArrayRef<std::optional<DigitPlace>> places =
        isOutput ? chunk.outputs : chunk.inputs;
    for (auto [position, tensor, place] : llvm::enumerate(tensors, places))
      if (!place && term.has(isOutput, position, tensor, first->first)) {
        std::string reason;
        llvm::raw_string_ostream os(reason);
        os << getTensorPositionName(isOutput, position) << " has "
           << first->first << " but doesn't carry the chunk";
        return reason;
      }
  }
  return std::nullopt;
}

// The chunk of `term` along `digit`, of extent `extent`: on each tensor, the
// first place whose class digit `digit` is, or none.
TermChunk chunkAlong(const ChunkedTerm &term, const TermAssignment &assignment,
                     const ClassDigit &digit, int64_t extent) {
  TermChunk chunk{extent, {}, {}};
  for (bool isOutput : {false, true}) {
    ArrayRef<TensorAssignment> tensors =
        isOutput ? assignment.outputs : assignment.inputs;
    SmallVector<std::optional<DigitPlace>> &places =
        isOutput ? chunk.outputs : chunk.inputs;
    for (auto [position, tensor] : llvm::enumerate(tensors)) {
      std::optional<DigitPlace> &found = places.emplace_back();
      for (auto [dimension, extents] : llvm::enumerate(tensor.dims)) {
        for (int64_t index = 0, count = extents.size(); index < count && !found;
             ++index) {
          DigitPlace place{(int64_t)dimension, index};
          std::variant<ClassDigit, std::string> other =
              term.classDigitOf(isOutput, position, tensor, place);
          if (auto *otherDigit = std::get_if<ClassDigit>(&other);
              otherDigit && *otherDigit == digit)
            found = place;
        }
        if (found)
          break;
      }
    }
  }
  return chunk;
}

// The index the chunk axis takes on the chunk mesh withChunkAxis builds from
// `mesh`: one past its last axis.
size_t chunkAxisOf(PhysicalMeshOp mesh) { return getPhysicalAxes(mesh).size(); }

// Why `chunk` is not an independent chunk of the term `op` of `entry`, which
// `term` describes, at `assignment` on `mesh`, or none when it is: the rule
// (chunkRejection), then the kind's base case at the chunk's placement.
std::optional<std::string>
admittedChunkRejection(const ChunkedTerm &term, const GrammarKindEntry &entry,
                       Operation *op, const TermAssignment &assignment,
                       PhysicalMeshOp mesh, const TermChunk &chunk) {
  if (std::optional<std::string> rejection =
          chunkRejection(term, assignment, chunk))
    return rejection;
  if (entry.admits && !entry.admits(op, chunkTermAssignment(assignment, chunk,
                                                            chunkAxisOf(mesh))))
    return std::string("its base case doesn't admit the chunk");
  return std::nullopt;
}

// One factor of a tensor's binding whose provenance is a logical axis: where
// it lies in its dimension, and which part of the axis it is.
struct LogicalSpan {
  // An index into DigitProgram::axes.
  unsigned axis;
  // The factor's stride within the tensor's dimension.
  uint64_t dimensionStride;
  uint64_t extent;
  // The factor's stride within the logical axis.
  uint64_t axisStride;
};

// Per dimension of a tensor bound by `binding`, the spans of its factors on
// logical axes that `axisIndex` indexes; other factors have none.
// `remainders` gives each dimension's extent past its factors, at its minor
// end, as the tensor's assignment lays it out.
SmallVector<SmallVector<LogicalSpan>>
logicalSpans(const distributed::Binding &binding, ArrayRef<int64_t> remainders,
             const llvm::DenseMap<Value, unsigned> &axisIndex) {
  SmallVector<SmallVector<LogicalSpan>> spans;
  for (auto [groups, remainder] : llvm::zip_equal(binding, remainders)) {
    SmallVector<TypedValue<axis::AxisFactorType>> factors;
    for (Value group : groups) {
      FailureOr<SmallVector<TypedValue<axis::AxisFactorType>>> groupFactors =
          axis::getProductProvenanceFactors(
              cast<TypedValue<axis::FactorGroupType>>(group));
      assert(succeeded(groupFactors) &&
             "a binding the parts were read from names factor products");
      llvm::append_range(factors, *groupFactors);
    }
    SmallVector<LogicalSpan> &dimension = spans.emplace_back();
    uint64_t stride = remainder;
    for (TypedValue<axis::AxisFactorType> factor : llvm::reverse(factors)) {
      uint64_t extent = axis::getFactorExtent(factor);
      FailureOr<TypedValue<axis::AxisTypeInterface>> provenance =
          axis::getFactorProvenanceAxis(factor);
      if (succeeded(provenance))
        if (auto found = axisIndex.find(Value(*provenance));
            found != axisIndex.end())
          dimension.push_back({found->second, stride, extent,
                               (uint64_t)axis::getFactorStride(factor)});
      stride *= extent;
    }
  }
  return spans;
}

// The logical axis, and the stride within it, of the digit of `spans`'
// dimension at `stride` and `extent`, when one span holds the digit whole.
std::optional<std::pair<unsigned, uint64_t>>
nameDigit(ArrayRef<LogicalSpan> spans, uint64_t stride, uint64_t extent) {
  for (const LogicalSpan &span : spans)
    if (stride >= span.dimensionStride && stride % span.dimensionStride == 0 &&
        stride * extent <= span.dimensionStride * span.extent)
      return std::make_pair(span.axis,
                            span.axisStride * (stride / span.dimensionStride));
  return std::nullopt;
}

// The remainders of a kernel's tensor of global shape `shape` bound by
// `binding`: each dimension's size over its factors' extents.
SmallVector<int64_t> kernelRemainders(const distributed::Binding &binding,
                                      ArrayRef<int64_t> shape) {
  SmallVector<int64_t> remainders;
  for (auto [groups, size] : llvm::zip_equal(binding, shape)) {
    int64_t covered = 1;
    for (Value group : groups) {
      FailureOr<uint64_t> extent = axis::getFactorGroupExtent(
          cast<TypedValue<axis::FactorGroupType>>(group));
      assert(succeeded(extent) && "a kernel's slots are factor products");
      covered *= *extent;
    }
    remainders.push_back(size / covered);
  }
  return remainders;
}

// The logical axis (by `axisIndex`) that the factor group `slot` is whole:
// one factor, the axis at its full extent. None for any other slot.
std::optional<unsigned>
wholeLogicalAxis(Value slot, const llvm::DenseMap<Value, unsigned> &axisIndex) {
  FailureOr<SmallVector<TypedValue<axis::AxisFactorType>>> factors =
      axis::getProductProvenanceFactors(
          cast<TypedValue<axis::FactorGroupType>>(slot));
  assert(succeeded(factors) && "a slot a part was read from is a product of "
                               "factors");
  if (factors->size() != 1)
    return std::nullopt;
  TypedValue<axis::AxisFactorType> factor = factors->front();
  FailureOr<TypedValue<axis::AxisTypeInterface>> provenance =
      axis::getFactorProvenanceAxis(factor);
  assert(succeeded(provenance) &&
         "a factor a part was read from has a provenance axis");
  auto found = axisIndex.find(Value(*provenance));
  if (found == axisIndex.end() || axis::getFactorStride(factor) != 1 ||
      axis::getFactorExtent(factor) != axis::getAxisExtent(*provenance))
    return std::nullopt;
  return found->second;
}

// Why `kernel` holds a stateful op, at any depth, or none: a random number
// generator, or an op not known to be free of memory effects. Running it once
// per chunk would draw every chunk from the same state, or repeat its effects.
std::optional<std::string> statefulOpOf(DistributedKernelOp kernel) {
  std::optional<std::string> found;
  kernel.getBody().walk([&](Operation *op) {
    if (isa<stablehlo::RngOp, stablehlo::RngBitGeneratorOp>(op))
      found = "`" + op->getName().getStringRef().str() +
              "` generates random numbers from a state every chunk would "
              "share";
    // An op that doesn't declare its effects (a composite whose decomposition
    // has some, a collective) may have any. Terminators are exempt.
    else if (!op->hasTrait<OpTrait::IsTerminator>() && !isMemoryEffectFree(op))
      found = "`" + op->getName().getStringRef().str() +
              "` may have memory effects that every chunk would repeat";
    return found ? WalkResult::interrupt() : WalkResult::advance();
  });
  return found;
}

// The count a digit of `extent` is tested at for independence and for the
// chunk mesh: the largest it may be run in within `maxChunks`, or the whole
// extent when no count divides it, since no run takes it then.
int64_t testedCount(int64_t extent, unsigned maxChunks) {
  SmallVector<unsigned> counts = chunkCounts(extent, maxChunks);
  return counts.empty() ? extent : counts.back();
}

// The kernel's reading at the part's slots.
KernelReading readingOf(const KernelPart &part) {
  DistributedKernelOp kernel = part.kernel;
  SmallVector<Value> slots(kernel.getPartitioningAxes());
  auto resolve = [&](Value slot) -> FailureOr<SlotFactors> {
    return part.slots[llvm::find(slots, slot) - slots.begin()];
  };
  FailureOr<KernelReading> reading = meshFromKernel(kernel, resolve);
  assert(succeeded(reading) && "a kernel whose part was read reads");
  return std::move(*reading);
}

// The PhysicalMesh `symbol` names from `op`.
PhysicalMeshOp meshNamed(Operation *op, FlatSymbolRefAttr symbol) {
  FailureOr<PhysicalMeshOp> mesh =
      resolveSymbolOpFromAttr<PhysicalMeshOp>(op, symbol);
  assert(succeeded(mesh) && "a part's assignment names its PhysicalMesh");
  return *mesh;
}

// The first of `places` that holds the chunk, or null.
const TermChunkRecord::Place *
firstPlace(ArrayRef<std::optional<TermChunkRecord::Place>> places) {
  for (const std::optional<TermChunkRecord::Place> &place : places)
    if (place)
      return &*place;
  return nullptr;
}

// The places of `record` as a TermChunk.
TermChunk chunkOfRecord(const TermChunkRecord &record) {
  auto placesOf = [](ArrayRef<std::optional<TermChunkRecord::Place>> places) {
    return llvm::map_to_vector(
        places,
        [](const std::optional<TermChunkRecord::Place> &place)
            -> std::optional<DigitPlace> {
          if (!place)
            return std::nullopt;
          return DigitPlace{place->dimension, place->digit};
        });
  };
  return TermChunk{record.extent, placesOf(record.inputs),
                   placesOf(record.outputs)};
}

// A name as describeCarriedDigit prints it.
std::string describeName(const DigitName &name) {
  switch (name.cls.kind) {
  case ChunkClass::Kind::LogicalAxis:
    return std::to_string(name.cls.index) + "@" + std::to_string(name.stride);
  case ChunkClass::Kind::UnitTensor:
    return "s" + std::to_string(name.cls.step) + ".d" +
           std::to_string(name.cls.index);
  case ChunkClass::Kind::UnitBoundary:
    return "s" + std::to_string(name.cls.step) + ".b" +
           std::to_string(name.cls.index) + "." +
           std::to_string(name.cls.dimension) + "@" +
           std::to_string(name.stride);
  }
  llvm_unreachable("unknown name kind");
}

} // namespace

bool movesNothing(const CostCache::UnitEntry::Term &term) {
  return isRelayout(term.kind) && (!term.steps || term.steps->empty());
}

std::optional<std::string>
bodyOpShardingsRejection(Operation &op, ArrayRef<SlotFactors> slots) {
  std::string name = "`" + op.getName().getStringRef().str() + "`";
  auto argumentShardings = op.getAttrOfType<IndexedTensorShardingPerValueAttr>(
      "distributed.argument_shardings");
  auto outputShardings = op.getAttrOfType<IndexedTensorShardingPerValueAttr>(
      "distributed.output_shardings");
  // Hand-written kernels may lack the shardings a body op is read from,
  // which the per-device lowering reports too.
  if (!argumentShardings || !outputShardings)
    return name + " has no distributed.argument_shardings and "
                  "distributed.output_shardings to read the chunk from";
  // Nothing verifies a body op's shardings against its values, and reading a
  // mismatched one asserts.
  auto matches = [&](IndexedTensorShardingPerValueAttr shardings,
                     TypeRange types) {
    if (shardings.getShardings().size() != types.size())
      return false;
    for (auto [sharding, type] :
         llvm::zip_equal(shardings.getShardings(), types)) {
      auto tensor = dyn_cast<RankedTensorType>(type);
      if (!tensor ||
          (int64_t)sharding.getDimPartitioningAxes().size() != tensor.getRank())
        return false;
      llvm::SmallDenseSet<int64_t> listed;
      for (auto [dimension, dimensionSlots] :
           llvm::enumerate(sharding.getDimPartitioningAxes())) {
        int64_t partitioned = 1;
        for (int64_t slot : dimensionSlots.asArrayRef()) {
          if (slot < 0 || (size_t)slot >= slots.size() ||
              !listed.insert(slot).second)
            return false;
          for (const SlotFactor &factor : slots[slot])
            if (factor.kind != SlotFactor::Kind::Replication)
              partitioned *= factor.extent;
        }
        if (tensor.getDimSize(dimension) % partitioned != 0)
          return false;
      }
    }
    return true;
  };
  if (!matches(argumentShardings, op.getOperandTypes()) ||
      !matches(outputShardings, op.getResultTypes()))
    return name + "'s shardings don't give each operand and result one "
                  "entry per dimension over the kernel's slots, each slot "
                  "once, dividing the dimension";
  return std::nullopt;
}

SmallVector<TermChunk> unmovedLocalChunks(const TensorAssignment &input,
                                          const TensorAssignment &output) {
  SmallVector<TermChunk> unmoved;
  for (auto [dimension, extents] : llvm::enumerate(input.dims)) {
    for (auto [index, extent] : llvm::enumerate(extents)) {
      DigitPlace place{(int64_t)dimension, (int64_t)index};
      if (extent < 2 || getHoldingMeshDigit(input, place))
        continue;
      int64_t stride = getDigitWeight(input, place);
      for (int64_t other = 0, count = output.dims[dimension].size();
           other < count; ++other) {
        DigitPlace outputPlace{(int64_t)dimension, other};
        if (output.dims[dimension][other] == extent &&
            getDigitWeight(output, outputPlace) == stride &&
            !getHoldingMeshDigit(output, outputPlace)) {
          unmoved.push_back(TermChunk{extent, {place}, {outputPlace}});
          break;
        }
      }
    }
  }
  return unmoved;
}

std::optional<std::string> termChunkRejection(const GrammarKindEntry &entry,
                                              OperatorAxesAttr roles,
                                              DictionaryAttr params,
                                              const TermAssignment &assignment,
                                              const TermChunk &chunk) {
  return chunkRejection(describeTerm(entry, roles, params), assignment, chunk);
}

namespace {

// kernelChunkRejection along one chunk digit, the mesh digit `chunkDigit` of
// `onChunkAxis`, whose chunk digits are `chunkDigits`.
std::optional<std::string>
kernelChunkDigitRejection(const KernelReading &reading,
                          const KernelReading &onChunkAxis,
                          ArrayRef<size_t> chunkDigits, size_t chunkDigit) {
  DistributedKernelOp kernel = reading.kernel;
  GrammarRegistry &registry = getGrammarRegistry(kernel.getContext());
  auto chunkPlaces = [&](ArrayRef<TensorAssignment> tensors) {
    return llvm::map_to_vector(tensors, [&](const TensorAssignment &tensor) {
      return tensor.layout[chunkDigit];
    });
  };

  // Which values of the body carry the chunk: the kernel's arguments, then
  // each body op's results, as their shardings place them.
  FailureOr<TermAssignment> boundary = assignmentFromIR(kernel, onChunkAxis);
  assert(succeeded(boundary) && "a kernel whose reading was built reads");
  llvm::DenseSet<Value> carrying;
  Block &body = kernel.getBody().front();
  for (auto [argument, place] :
       llvm::zip_equal(body.getArguments(), chunkPlaces(boundary->inputs)))
    if (place)
      carrying.insert(argument);

  for (Operation &op : body.without_terminator()) {
    std::string name = op.getName().getStringRef().str();
    if (std::optional<std::string> rejection =
            bodyOpShardingsRejection(op, reading.slots))
      return rejection;
    // An op's regions can read values defined outside them (a reduction
    // inside a stablehlo.if). Neither the op's shardings nor its rule
    // describe such a read, so the op can't be shown free along a chunk the
    // captured value carries. Regions that capture nothing, such as a
    // reduction's or a sort's body, are covered by the op's rule.
    llvm::SetVector<Value> captured;
    getUsedValuesDefinedAbove(op.getRegions(), captured);
    if (llvm::any_of(captured,
                     [&](Value value) { return carrying.contains(value); }))
      return "`" + name +
             "` reads a value that carries the chunk inside its regions";

    FailureOr<TermAssignment> chunked = assignmentFromIR(&op, onChunkAxis);
    assert(succeeded(chunked) &&
           "a kernel whose reading was built reads its body ops");
    TermChunk chunk{onChunkAxis.mesh.mesh.digits[chunkDigit].extent,
                    chunkPlaces(chunked->inputs),
                    chunkPlaces(chunked->outputs)};
    for (auto [result, place] : llvm::zip_equal(op.getResults(), chunk.outputs))
      if (place)
        carrying.insert(result);
    if (llvm::none_of(llvm::concat<const std::optional<DigitPlace>>(
                          chunk.inputs, chunk.outputs),
                      [](const auto &place) { return place.has_value(); }))
      continue;

    // An op with a lowering-only base case (an iota, a non-splat constant, a
    // reshape, a dynamic_slice, a slice, a gather, a scatter) builds what it
    // reads of its position from the decoded coordinates. Wherever that base
    // case lowers it (the choice selectBaseCase makes), the chunk digit is as
    // good as any held digit, whatever the op's Shardy rule says, provided:
    // - the base case admits the chunk's placement;
    // - some result keeps the chunk, since a chunk can't sum the partial
    //   results of an op that reduces over it.
    // The op holds the chunk digit, a mesh digit of the chunk copy, so
    // selectBaseCase's holdsDigit gate passes.
    if (const GrammarKindEntry *base = registry.lookupLoweringOnlyEntry(&op);
        base && selectsLoweringOnlyBaseCase(*base, &op, onChunkAxis.slots,
                                            heldDimensions(chunked->outputs))) {
      if (base->admits && !base->admits(&op, *chunked))
        return "`" + name + "`: its base case doesn't admit the chunk";
      auto carries = [](const std::optional<DigitPlace> &place) {
        return place.has_value();
      };
      if (llvm::any_of(chunk.inputs, carries) &&
          llvm::none_of(chunk.outputs, carries))
        return "`" + name + "` keeps the chunk on no result";
      continue;
    }

    FailureOr<GrammarDescription> description = recognize(&op);
    if (failed(description))
      return "`" + name + "` has no grammar description";
    StringRef kind = description->kind.getValue();
    ChunkedTerm term =
        isShardyKind(kind)
            ? ChunkedTerm{description->axes,
                          std::nullopt,
                          deriveShardingTypes(description->signature),
                          {}}
            : describeTerm(*registry.lookup(kind), description->axes,
                           description->params);
    // The rule reads the op with the chunk digits cut as on the chunk axis
    // (the last one's major part, when the count leaves part of its factor)
    // but held by no mesh digit, as digits of the op itself.
    TermAssignment unheld = *chunked;
    for (TensorAssignment &tensor :
         llvm::concat<TensorAssignment>(unheld.inputs, unheld.outputs))
      for (size_t digit : chunkDigits)
        tensor.layout[digit] = std::nullopt;
    if (std::optional<std::string> rejection =
            chunkRejection(term, unheld, chunk))
      return "`" + name + "`: " + *rejection;
  }

  // A kernel output that drops the chunk its value carries would join the
  // chunks, which no chunk can do alone.
  for (auto [index, value, place] : llvm::enumerate(
           body.getTerminator()->getOperands(), chunkPlaces(boundary->outputs)))
    if (!place && carrying.contains(value))
      return "output " + std::to_string(index) +
             " of the kernel doesn't carry the chunk its value carries";
  return std::nullopt;
}

} // namespace

std::optional<std::string>
kernelChunkRejection(const KernelReading &reading,
                     const KernelReading &onChunkAxis) {
  if (std::optional<std::string> stateful = statefulOpOf(reading.kernel))
    return *stateful;
  if (isTermKernel(reading.kernel) &&
      !isa<TermOp>(getKernelTerm(reading.kernel)))
    return std::string(kPlainTermKernelChunkRejection);
  // readingOnChunkAxis cuts the chunk axis, the last, into the last digits.
  ArrayRef<distributed::MeshDigit> digits = onChunkAxis.mesh.mesh.digits;
  size_t chunkAxis = digits.back().axis;
  SmallVector<size_t> chunkDigits;
  for (auto [index, digit] : llvm::enumerate(digits))
    if (digit.axis == chunkAxis)
      chunkDigits.push_back(index);
  for (size_t chunkDigit : chunkDigits)
    if (std::optional<std::string> rejection = kernelChunkDigitRejection(
            reading, onChunkAxis, chunkDigits, chunkDigit))
      return rejection;
  return std::nullopt;
}

SmallVector<TermChunk> independentTermChunks(const GrammarKindEntry &entry,
                                             GrammarTermOp term,
                                             const TermAssignment &assignment,
                                             PhysicalMeshOp mesh) {
  ChunkedTerm described =
      describeTerm(entry, term.getRoles(), term.getParamsAttr());
  SmallVector<ClassDigit> tried;
  SmallVector<TermChunk> chunks;
  for (bool isOutput : {false, true}) {
    ArrayRef<TensorAssignment> tensors =
        isOutput ? assignment.outputs : assignment.inputs;
    for (auto [position, tensor] : llvm::enumerate(tensors)) {
      for (auto [dimension, extents] : llvm::enumerate(tensor.dims)) {
        for (auto [index, extent] : llvm::enumerate(extents)) {
          DigitPlace place{(int64_t)dimension, (int64_t)index};
          if (extent < 2 || getHoldingMeshDigit(tensor, place))
            continue;
          std::variant<ClassDigit, std::string> digit =
              described.classDigitOf(isOutput, position, tensor, place);
          auto *classDigit = std::get_if<ClassDigit>(&digit);
          if (!classDigit || llvm::is_contained(tried, *classDigit))
            continue;
          tried.push_back(*classDigit);
          TermChunk chunk =
              chunkAlong(described, assignment, *classDigit, extent);
          if (!admittedChunkRejection(described, entry, term, assignment, mesh,
                                      chunk))
            chunks.push_back(std::move(chunk));
        }
      }
    }
  }
  return chunks;
}

std::variant<TermChunk, std::string>
termChunkAt(const GrammarKindEntry &entry, Operation *op,
            OperatorAxesAttr roles, DictionaryAttr params,
            const TermAssignment &assignment, PhysicalMeshOp mesh,
            DigitPlace place) {
  ChunkedTerm described = describeTerm(entry, roles, params);
  const TensorAssignment &output = assignment.outputs.front();
  std::variant<ClassDigit, std::string> digit =
      described.classDigitOf(/*isOutput=*/true, 0, output, place);
  if (auto *rejection = std::get_if<std::string>(&digit))
    return "the chunk digit of " + getTensorPositionName(/*isOutput=*/true, 0) +
           " " + *rejection;
  TermChunk chunk =
      chunkAlong(described, assignment, std::get<ClassDigit>(digit),
                 getDigitExtent(output, place));
  assert(chunk.outputs.front() == place &&
         "a tensor holds a class digit at one place");
  if (std::optional<std::string> rejection =
          admittedChunkRejection(described, entry, op, assignment, mesh, chunk))
    return *rejection;
  return chunk;
}

std::vector<TermChunkRecord>
recordTermChunks(ArrayRef<TermChunk> chunks,
                 function_ref<TensorDigit(bool isOutput, unsigned position,
                                          DigitPlace place)>
                     nameOf) {
  std::vector<TermChunkRecord> records;
  for (const TermChunk &chunk : chunks) {
    TermChunkRecord &record = records.emplace_back();
    record.extent = chunk.extent;
    for (bool isOutput : {false, true}) {
      ArrayRef<std::optional<DigitPlace>> places =
          isOutput ? chunk.outputs : chunk.inputs;
      std::vector<std::optional<TermChunkRecord::Place>> &recorded =
          isOutput ? record.outputs : record.inputs;
      for (auto [position, place] : llvm::enumerate(places)) {
        if (!place) {
          recorded.emplace_back();
          continue;
        }
        recorded.push_back(TermChunkRecord::Place{
            place->dimension, place->digit,
            nameOf(isOutput, (unsigned)position, *place)});
      }
    }
  }
  return records;
}

void nameAcrossStillRelayouts(std::vector<CostCache::UnitEntry::Term> &terms,
                              ArrayRef<std::optional<unsigned>> producers) {
  using Term = CostCache::UnitEntry::Term;
  assert(producers.size() == terms.size() && "a producer entry per term");
  assert(llvm::all_of(terms, [](const Term &term) { return term.chunks; }) &&
         "every term of the plan recorded its chunks");
  // The name `relayout` gives a digit on its other side, for `name` on its
  // output (or input). A relayout's records have one input and one output.
  auto across = [](const Term &relayout, const TensorDigit &name,
                   bool fromOutput) -> std::optional<TensorDigit> {
    for (const TermChunkRecord &record : *relayout.chunks) {
      const std::optional<TermChunkRecord::Place> &from =
          (fromOutput ? record.outputs : record.inputs).front();
      const std::optional<TermChunkRecord::Place> &to =
          (fromOutput ? record.inputs : record.outputs).front();
      if (from && to && from->name == name)
        return to->name;
    }
    return std::nullopt;
  };
  // Renames the names on `term`'s outputs (or inputs) across `relayout`.
  auto rename = [&](Term &term, bool outputs, const Term &relayout) {
    std::vector<TermChunkRecord> records = *term.chunks;
    for (TermChunkRecord &record : records)
      for (std::optional<TermChunkRecord::Place> &place :
           outputs ? record.outputs : record.inputs)
        if (place)
          if (std::optional<TensorDigit> renamed =
                  across(relayout, place->name, /*fromOutput=*/!outputs))
            place->name = *renamed;
    term.chunks = std::make_shared<const std::vector<TermChunkRecord>>(
        std::move(records));
  };

  SmallVector<bool> isRead(terms.size(), false);
  for (std::optional<unsigned> producer : producers)
    if (producer)
      isRead[*producer] = true;
  // In plan order, so that a relayout reading another still one has taken
  // its read names before its own reader takes them.
  for (auto [index, producer] : llvm::enumerate(producers))
    if (producer && movesNothing(terms[*producer]))
      rename(terms[index], /*outputs=*/false, terms[*producer]);
  // A still output end reads names the first pass already carried back
  // through any still relayouts before it, so they are those of the nearest
  // term that emits events, which takes the end's written names.
  for (auto [index, producer] : llvm::enumerate(producers)) {
    if (!producer || isRead[index] || !movesNothing(terms[index]))
      continue;
    std::optional<unsigned> emitter = producer;
    while (emitter && movesNothing(terms[*emitter]))
      emitter = producers[*emitter];
    if (emitter)
      rename(terms[*emitter], /*outputs=*/true, terms[index]);
  }
}

PartCarries::PartCarries(const LeafParts &parts, const DigitProgram &program,
                         unsigned maxChunks)
    : PartCarries(program, maxChunks) {
  hasParts = true;
  for (const KernelPart &part : parts.kernels)
    kernels[part.kernel] = &part;
  for (const CollectivePart &part : parts.collectives)
    collectives[part.collective] = &part;
}

PartCarries::PartCarries(const DigitProgram &program, unsigned maxChunks)
    : maxChunks(maxChunks) {
  for (auto [index, axis] : llvm::enumerate(program.axes))
    axisIndex[axis.value] = index;
}

SmallVector<CarriedChunk> PartCarries::kernelChunks(Operation *kernel) {
  return kernelChunks(kernelPart(kernel));
}

SmallVector<CarriedChunk> PartCarries::edgeChunks(Operation *collective) {
  return edgeChunks(collectivePart(collective));
}

SmallVector<CarriedChunk> PartCarries::kernelChunks(const KernelPart &part) {
  auto found = kernelMemo.find(part.kernel);
  if (found == kernelMemo.end())
    found = kernelMemo.try_emplace(part.kernel, readKernelChunks(part)).first;
  return found->second;
}

SmallVector<CarriedChunk> PartCarries::edgeChunks(const CollectivePart &part) {
  auto found = edgeMemo.find(part.collective);
  if (found == edgeMemo.end())
    found = edgeMemo.try_emplace(part.collective, readEdgeChunks(part)).first;
  return found->second;
}

// Each slot's device-local factor along which the kernel is an independent
// chunk, for a slot that is one logical axis whole. Its stride within the
// axis is that of the factors after it, which are minor to it in the slot.
SmallVector<CarriedChunk>
PartCarries::readKernelChunks(const KernelPart &part) {
  DistributedKernelOp kernel = part.kernel;
  SmallVector<Value> slots(kernel.getPartitioningAxes());
  KernelReading reading = readingOf(part);
  PhysicalMeshOp kernelMesh = meshNamed(kernel, reading.mesh.mesh.symbol);

  SmallVector<CarriedChunk> chunks;
  for (auto [slot, value] : llvm::enumerate(slots)) {
    std::optional<unsigned> axis = wholeLogicalAxis(value, axisIndex);
    if (!axis)
      continue;
    const SlotFactors &factors = part.slots[slot];
    uint64_t stride = 1;
    SmallVector<CarriedChunk> slotChunks;
    for (size_t factor = factors.size(); factor-- > 0;) {
      int64_t extent = factors[factor].extent;
      int64_t count = testedCount(extent, maxChunks);
      if (factors[factor].kind == SlotFactor::Kind::DeviceLocal &&
          extent >= 2 && fitsChunkAxis(kernelMesh, count)) {
        FailureOr<OwningOpRef<PhysicalMeshOp>> copy =
            withChunkAxis(kernelMesh, count);
        assert(succeeded(copy) && "the chunk mesh's device count fits");
        KernelReading onChunkAxis =
            readingOnChunkAxis(reading, KernelSlotFactor{slot, factor}, **copy);
        if (!kernelChunkRejection(reading, onChunkAxis)) {
          DigitName name{{ChunkClass::Kind::LogicalAxis, *axis}, stride};
          slotChunks.push_back({{name, name, (uint64_t)extent},
                                CarriedChunk::KernelFactor{slot, factor}});
        }
      }
      stride *= extent;
    }
    llvm::append_range(chunks, llvm::reverse(slotChunks));
  }
  return chunks;
}

// Each digit both layouts leave unheld at the same place, named by the same
// logical axis at the same stride on both sides.
SmallVector<CarriedChunk>
PartCarries::readEdgeChunks(const CollectivePart &part) {
  DistributedCollectiveOp collective = part.collective;
  FailureOr<std::pair<distributed::Binding, distributed::Binding>> bindings =
      getCollectiveBindings(collective);
  assert(succeeded(bindings) &&
         "a collective whose layouts were read has bindings");
  // A collective's types are local, so their extents are the dimensions'
  // remainders past their factors, as collectiveLayouts reads them.
  auto shapeOf = [](Type type) {
    return cast<RankedTensorType>(type).getShape();
  };
  SmallVector<SmallVector<LogicalSpan>> inputSpans =
      logicalSpans(bindings->first,
                   shapeOf(collective.getInputObject().getType()), axisIndex);
  SmallVector<SmallVector<LogicalSpan>> outputSpans = logicalSpans(
      bindings->second, shapeOf(collective.getOutputType()), axisIndex);
#ifndef NDEBUG
  // A reduction group's axis was contracted by the kernel before it, so it is
  // no digit of the tensor and never names a carried digit.
  llvm::SmallDenseSet<unsigned> reduced;
  for (TypedValue<LogicalMeshAxisType> axis :
       resolveLogicalAxes(collective.getReductionGroups()))
    if (auto found = axisIndex.find(axis); found != axisIndex.end())
      reduced.insert(found->second);
#endif

  const TensorAssignment &input = part.layouts.input;
  PhysicalMeshOp edgeMesh = meshNamed(collective, part.layouts.mesh.symbol);
  SmallVector<CarriedChunk> chunks;
  for (TermChunk &chunk : unmovedLocalChunks(input, part.layouts.output)) {
    if (!fitsChunkAxis(edgeMesh, testedCount(chunk.extent, maxChunks)))
      continue;
    DigitPlace place = *chunk.inputs.front();
    uint64_t stride = getDigitWeight(input, place);
    uint64_t extent = getDigitExtent(input, place);
    std::optional<std::pair<unsigned, uint64_t>> named =
        nameDigit(inputSpans[place.dimension], stride, extent);
    if (!named ||
        named != nameDigit(outputSpans[place.dimension], stride, extent))
      continue;
    assert(!reduced.contains(named->first) &&
           "no tensor digit lies on an axis the collective reduces over");
    DigitName name{{ChunkClass::Kind::LogicalAxis, named->first},
                   named->second};
    chunks.push_back({{name, name, extent}, std::move(chunk)});
  }
  return chunks;
}

SmallVector<CarriedChunk> PartCarries::unitTermChunks(const KernelCore &core,
                                                      unsigned term,
                                                      unsigned step) {
  auto found = unitMemo.find({&core, term, step});
  if (found == unitMemo.end())
    found = unitMemo
                .try_emplace({&core, term, step},
                             readUnitTermChunks(core, term, step))
                .first;
  return found->second;
}

SmallVector<CarriedChunk>
PartCarries::readUnitTermChunks(const KernelCore &core, unsigned term,
                                unsigned step) {
  const CostCache::UnitEntry::Term &entry = core.cost.unit->terms[term];
  if (!entry.chunks)
    return {};
  DistributedKernelOp kernel = core.kernel;
  if (!mesh) {
    FailureOr<PhysicalMeshOp> unique =
        findUniquePhysicalMesh(kernel->getParentOfType<ModuleOp>());
    assert(succeeded(unique) && "a program whose order was built has a mesh");
    mesh = *unique;
  }
  // A boundary digit no logical axis of the binding holds is named by its
  // place on the boundary tensor, which nothing outside the unit matches but
  // its other terms and ends name alike.
  auto nameOf = [&](const TensorDigit &digit, uint64_t extent) {
    if (const auto *inner =
            std::get_if<CostCache::UnitEntry::InnerDigit>(&digit))
      return DigitName{
          {ChunkClass::Kind::UnitTensor, (unsigned)inner->id, step}, 1};
    const auto &boundary = std::get<CostCache::UnitEntry::BoundaryDigit>(digit);
    if (std::optional<DigitName> named =
            nameBoundaryDigit(kernel, boundary, extent))
      return *named;
    return DigitName{{ChunkClass::Kind::UnitBoundary, boundary.position, step,
                      boundary.dimension},
                     boundary.stride};
  };

  SmallVector<CarriedChunk> chunks;
  for (const TermChunkRecord &record : *entry.chunks) {
    if (!fitsChunkAxis(mesh, testedCount(record.extent, maxChunks)))
      continue;
    const TermChunkRecord::Place *readPlace = firstPlace(record.inputs);
    const TermChunkRecord::Place *writtenPlace = firstPlace(record.outputs);
    if (!readPlace || !writtenPlace)
      continue;
    CarriedDigit digit{nameOf(readPlace->name, record.extent),
                       nameOf(writtenPlace->name, record.extent),
                       (uint64_t)record.extent};
    // The bindings can give two boundary places one name; the event carries
    // that digit once, at the first place.
    if (llvm::any_of(chunks, [&](const CarriedChunk &chunk) {
          return chunk.digit == digit;
        }))
      continue;
    chunks.push_back({digit, chunkOfRecord(record)});
  }
  return chunks;
}

// The logical axis and stride of the unit's boundary digit `digit`, of
// `extent`, through the kernel's binding of the boundary tensor; none when no
// logical axis of the binding holds it.
std::optional<DigitName>
PartCarries::nameBoundaryDigit(DistributedKernelOp kernel,
                               const CostCache::UnitEntry::BoundaryDigit &digit,
                               uint64_t extent) const {
  Block &body = kernel.getBody().front();
  Operation *op = &body.front();
  FailureOr<distributed::Binding> binding;
  RankedTensorType type;
  if (digit.position < op->getNumOperands()) {
    auto argument = cast<BlockArgument>(op->getOperand(digit.position));
    binding = kernel.getBindingInfoForOperand(
        kernel.getArgumentsMutable()[argument.getArgNumber()]);
    type = cast<RankedTensorType>(argument.getType());
  } else {
    Value result = op->getResult(digit.position - op->getNumOperands());
    auto yielded = llvm::find(body.getTerminator()->getOperands(), result);
    assert(yielded != body.getTerminator()->operand_end() &&
           "a unit kernel yields its op's results");
    binding = kernel.getBindingInfoForResult(
        kernel->getResult(yielded - body.getTerminator()->operand_begin()));
    type = cast<RankedTensorType>(result.getType());
  }
  assert(succeeded(binding) && "a kernel binds its arguments and results");
  SmallVector<SmallVector<LogicalSpan>> spans = logicalSpans(
      *binding, kernelRemainders(*binding, type.getShape()), axisIndex);
  std::optional<std::pair<unsigned, uint64_t>> named =
      nameDigit(spans[digit.dimension], digit.stride, extent);
  if (!named)
    return std::nullopt;
  return DigitName{{ChunkClass::Kind::LogicalAxis, named->first},
                   named->second};
}

SmallVector<CarriedChunk> chunksOf(const Event &event,
                                   const ProgramOrder &order,
                                   const LeafPartsView &parts,
                                   PartCarries &carries) {
  const ProgramOrder::Step &step = order.steps[event.step];
  switch (step.kind) {
  case ProgramOrder::Step::Kind::Kernel: {
    // A piece of a communicating term, a unit's or a term kernel's, is not
    // chunked alone: ChunkPricer prices a chunk by op and term, which can't
    // tell its pieces apart.
    if (event.piece)
      return {};
    const KernelCore &core = *parts.kernels()[step.part].core;
    if (!core.cost.unit)
      return carries.kernelChunks(step.op);
    if (!event.term)
      return {};
    return carries.unitTermChunks(core, *event.term, event.step);
  }
  case ProgramOrder::Step::Kind::Edge:
    return carries.edgeChunks(step.op);
  case ProgramOrder::Step::Kind::End:
    return {};
  }
  llvm_unreachable("unknown step kind");
}

void assignCarries(EventList &events, const ProgramOrder &order,
                   const LeafPartsView &parts, PartCarries &carries) {
  for (Event &event : events.events)
    event.carries = llvm::map_to_vector(
        chunksOf(event, order, parts, carries),
        [](const CarriedChunk &chunk) { return chunk.digit; });
}

InFlightDiagnostic emitNotCarried(Operation *op, const CarriedDigit &digit,
                                  ArrayRef<CarriedDigit> carried) {
  return op->emitError() << "the event doesn't carry "
                         << describeCarriedDigit(digit) << "; it carries ["
                         << llvm::join(
                                llvm::map_range(carried, describeCarriedDigit),
                                " ")
                         << "]";
}

std::string describeCarriedDigit(const CarriedDigit &digit) {
  std::string names = describeName(digit.read);
  if (digit.written != digit.read)
    names += ">" + describeName(digit.written);
  return names + "x" + std::to_string(digit.extent);
}

SmallVector<std::optional<DigitPlace>>
PartCarries::outputPlaces(Operation *op, const CarriedChunk &chunk) const {
  if (const auto *factor =
          std::get_if<CarriedChunk::KernelFactor>(&chunk.source)) {
    const KernelPart &part = kernelPart(op);
    KernelReading reading = readingOf(part);
    DistributedKernelOp kernel = part.kernel;
    return llvm::map_to_vector(
        kernel.getOutputShardings().getShardings(),
        [&](IndexedTensorShardingAttr sharding) {
          return getFactorDigit(reading, sharding,
                                KernelSlotFactor{factor->slot, factor->factor});
        });
  }
  return std::get<TermChunk>(chunk.source).outputs;
}

SmallVector<std::optional<DigitPlace>>
PartCarries::unitResultPlaces(Operation *unit,
                              const CostCache::UnitEntry &entry, unsigned term,
                              const CarriedChunk &chunk) const {
  const KernelPart &part = kernelPart(unit);
  DistributedKernelOp kernel = part.kernel;
  FailureOr<TermAssignment> assignment =
      assignmentFromIR(kernel, readingOf(part));
  assert(succeeded(assignment) && "a kernel whose part was read reads");
  // The record the chunk was read from (readUnitTermChunks).
  const TermChunk &placed = std::get<TermChunk>(chunk.source);
  const TermChunkRecord *record = nullptr;
  for (const TermChunkRecord &candidate : *entry.terms[term].chunks) {
    TermChunk other = chunkOfRecord(candidate);
    if (other.extent == placed.extent && other.inputs == placed.inputs &&
        other.outputs == placed.outputs)
      record = &candidate;
  }
  assert(record && "a unit term's chunk is one of its records");
  // Boundary positions count the unit op's operands, then its results.
  unsigned numOperands = kernel.getBody().front().front().getNumOperands();
  SmallVector<std::optional<DigitPlace>> places(assignment->outputs.size());
  for (const std::optional<TermChunkRecord::Place> &place : record->outputs) {
    if (!place)
      continue;
    const auto *boundary =
        std::get_if<CostCache::UnitEntry::BoundaryDigit>(&place->name);
    if (!boundary || boundary->position < numOperands)
      continue;
    unsigned result = boundary->position - numOperands;
    const TensorAssignment &tensor = assignment->outputs[result];
    for (auto [index, extent] :
         llvm::enumerate(tensor.dims[boundary->dimension])) {
      DigitPlace candidate{(int64_t)boundary->dimension, (int64_t)index};
      if (extent == record->extent &&
          (uint64_t)getDigitWeight(tensor, candidate) == boundary->stride)
        places[result] = candidate;
    }
  }
  return places;
}

ChunkPricer::ChunkPricer(KernelCostQuery &query, const ProgramOrder &order,
                         const LeafParts &parts, const DigitProgram &program,
                         std::function<FailureOr<SlotFactors>(Value)> resolve,
                         MeshCostParams edgeParams, unsigned maxChunks)
    : query(query), order(order), resolve(std::move(resolve)),
      edgeParams(std::move(edgeParams)), parts(parts),
      carries(parts, program, maxChunks) {}

ChunkPricer::~ChunkPricer() = default;

bool ChunkPricer::readsUnitLayout(const Event &event) const {
  return event.term.has_value();
}

std::unique_ptr<UnitLayout> ChunkPricer::layOutUnit(const Event &event) const {
  const KernelPart &part = carries.kernelPart(order.steps[event.step].op);
  return std::make_unique<UnitLayout>(
      layOutUnitAgain(part.kernel, readingOf(part), *part.cost.unit));
}

const UnitLayout &ChunkPricer::layoutOf(const Event &event,
                                        const UnitLayout *given) {
  if (given)
    return *given;
  std::unique_ptr<UnitLayout> &layout = unitLayouts[order.steps[event.step].op];
  if (!layout)
    layout = layOutUnit(event);
  return *layout;
}

FailureOr<ChunkPrice> ChunkPricer::perChunk(const Event &event,
                                            const CarriedDigit &digit,
                                            unsigned count,
                                            const UnitLayout *layout) {
  LLVM_DEBUG(llvm::dbgs() << "perChunk: an event of step " << event.step
                          << " along " << describeCarriedDigit(digit) << " in "
                          << count << "\n");
  assert(digit.extent % count == 0 && "a chunk count divides its digit");
  const ProgramOrder::Step &step = order.steps[event.step];
  SmallVector<CarriedChunk> chunks = chunksOf(event, order, parts, carries);
  auto isDigit = [&](const CarriedChunk &carried) {
    return carried.digit == digit;
  };
  // Carried digits are distinct: a kernel names each slot factor's digit by
  // its own stride, and a unit's or a collective's digits sit at distinct
  // places of their tensors.
  assert(llvm::count_if(chunks, isDigit) <= 1 &&
         "an event carries a digit once");
  const CarriedChunk *chunk = llvm::find_if(chunks, isDigit);
  if (chunk == chunks.end())
    return emitNotCarried(
        step.op, digit,
        llvm::map_to_vector(
            chunks, [](const CarriedChunk &carried) { return carried.digit; }));

  Key key{step.op, event.term ? (int64_t)*event.term : -1, digit.key(), count};
  auto found = prices.find(key);
  if (found != prices.end())
    return found->second;
  ChunkPrice price;
  if (std::holds_alternative<KernelEvent>(event.body)) {
    price = queryKernelChunk(event, *chunk, count, layout);
  } else {
    FailureOr<CollectiveChunkPrice> replanned =
        replanCollectiveChunk(event, *chunk, count, layout);
    if (failed(replanned))
      return failure();
    price = std::move(*replanned);
  }
  return prices.emplace(key, std::move(price)).first->second;
}

KernelChunkPrice ChunkPricer::queryKernelChunk(const Event &event,
                                               const CarriedChunk &chunk,
                                               unsigned count,
                                               const UnitLayout *layout) {
  // Carries were tested on a chunk mesh at the largest count, which is at
  // least `count`.
  PhysicalMeshOp mesh = query.getSetup().mesh;
  assert(fitsChunkAxis(mesh, count) && "a carried digit's chunk mesh fits");
  if (const auto *factor =
          std::get_if<CarriedChunk::KernelFactor>(&chunk.source)) {
    FailureOr<OwningOpRef<PhysicalMeshOp>> chunkMesh =
        withChunkAxis(mesh, count);
    assert(succeeded(chunkMesh) && "a chunk mesh within the bound is built");
    const KernelPart &part = carries.kernelPart(order.steps[event.step].op);
    KernelReading onChunkAxis = readingOnChunkAxis(
        readingOf(part), KernelSlotFactor{factor->slot, factor->factor},
        **chunkMesh);
    return {query.price(part.kernel, onChunkAxis, /*fingerprint=*/nullptr,
                        **chunkMesh),
            count};
  }

  const UnitLayout &laidOut = layoutOf(event, layout);
  unsigned index = *event.term - laidOut.entryOffset;
  const UnitTerm &term = *laidOut.terms[index];
  const TermAssignment &assignment = laidOut.plan().terms[index].assignment;
  const TermChunk &termChunk = std::get<TermChunk>(chunk.source);
  const GrammarKindEntry *entry =
      getGrammarRegistry(term.term->getContext())
          .lookup(GrammarTermOp(term.term).getKind());
  assert(entry && "a plan's terms are of registered kinds");
  if (entry->admits && !entry->admits(term.term, chunkTermAssignmentAt(
                                                     assignment, termChunk,
                                                     count, chunkAxisOf(mesh))))
    return {KernelCost{std::nullopt,
                       "its base case doesn't admit the chunk's major part",
                       /*cached=*/false},
            count, /*refusedAtCount=*/true};
  return {query.priceUnitTermChunk(term, assignment, termChunk, count), count};
}

FailureOr<CollectiveChunkPrice>
ChunkPricer::replanCollectiveChunk(const Event &event,
                                   const CarriedChunk &chunk, unsigned count,
                                   const UnitLayout *layout) {
  Operation *op = order.steps[event.step].op;
  // The collective's two layouts and link parameters, as its whole price
  // built them: a unit's relayout (a plan relayout, or a sparse plan's end)
  // at its plan's assignment and the query's parameters, an edge at its
  // part's layouts, with the reduction it carries, and the program's
  // parameters.
  TermAssignment whole;
  Type elementType;
  std::optional<RelayoutReduction> reduction;
  const MeshCostParams *params = &query.getMeshParams();
  if (event.term) {
    std::tie(whole, elementType) =
        layoutOf(event, layout).relayoutAt(*event.term);
  } else {
    const CollectivePart &part = carries.collectivePart(op);
    params = &edgeParams;
    whole = TermAssignment{
        part.layouts.mesh, {part.layouts.input}, {part.layouts.output}};
    DistributedCollectiveOp collective = part.collective;
    elementType = cast<RankedTensorType>(collective.getInputObject().getType())
                      .getElementType();
    if (!part.layouts.reducedDigits.empty()) {
      Region *body = getCarriedReductionBody(collective, resolve);
      assert(body && "a planned collective's reduction is carried");
      reduction.emplace(part.layouts.reducedDigits, *body);
    }
  }

  FailureOr<OwningOpRef<PhysicalMeshOp>> chunkMesh =
      withChunkAxis(query.getSetup().mesh, count);
  assert(succeeded(chunkMesh) && "a carried digit's chunk mesh fits");
  size_t chunkAxis = *getChunkAxis(**chunkMesh);
  // The chunk digit is appended as the last mesh digit, so the reduction's
  // digit indices stay valid.
  TermAssignment chunked = chunkTermAssignmentAt(
      whole, std::get<TermChunk>(chunk.source), count, chunkAxis);
  FailureOr<std::optional<NormalizedCollective>> form = collectiveFromLayouts(
      **chunkMesh, chunked.mesh, chunked.inputs.front(),
      chunked.outputs.front(), elementType, op->getLoc(), reduction);
  if (failed(form))
    return failure();
  assert(*form && "a collective that moves data moves it at a chunk too");

  bool cached;
  CostCache::CollectiveEntry priced =
      priceNormalized(withoutChunkAxis(std::move(**form), chunkAxis), *params,
                      op->getContext(), cached);
  // The decomposer refuses a collective only for its reduction kind, a tile
  // atom it can't relabel, or too many units of work. A chunk adds none of
  // these: it has the whole collective's mesh atoms and reduction, and its
  // tile atoms less the chunk digit's, and the whole was planned.
  assert(priced.cost && "a chunk of a planned collective is planned");
  return CollectiveChunkPrice{(double)*priced.cost, std::move(priced.steps)};
}

} // namespace mlir::enzyme::distributed::lns
