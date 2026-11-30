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

// Per plan digit of a fixed plan, the lowest plan digit of its lineage
// class: the digits that a relayout's dimensions, or another term's paired
// dimensions, place at the same stride with the same extent. Only paired
// dimensions are used (not alignedDimensions), so a chunk class never follows
// a digit through a dft's transform, which mixes its elements.
SmallVector<unsigned> fixedPlanLineage(const MaterializedPlan &plan) {
  SmallVector<unsigned> parent(plan.digitExtents.size());
  std::iota(parent.begin(), parent.end(), 0);
  auto find = [&](unsigned digit) {
    while (parent[digit] != digit)
      digit = parent[digit] = parent[parent[digit]];
    return digit;
  };
  // Joins the digits of two dimensions whose elements coincide when they sit
  // at the same stride with the same extent, which makes them the same digit
  // of the data.
  auto join = [&](ArrayRef<size_t> input, ArrayRef<size_t> output) {
    auto extentsOf = [&](ArrayRef<size_t> digits) {
      return llvm::map_to_vector(
          digits, [&](size_t digit) { return plan.digitExtents[digit]; });
    };
    SmallVector<uint64_t> inputStrides = axis::digitStrides(extentsOf(input));
    SmallVector<uint64_t> outputStrides = axis::digitStrides(extentsOf(output));
    for (auto [inputDigit, inputStride] : llvm::zip_equal(input, inputStrides))
      for (auto [outputDigit, outputStride] :
           llvm::zip_equal(output, outputStrides))
        if (inputStride == outputStride &&
            plan.digitExtents[inputDigit] == plan.digitExtents[outputDigit]) {
          unsigned lhs = find(inputDigit);
          unsigned rhs = find(outputDigit);
          parent[std::max(lhs, rhs)] = std::min(lhs, rhs);
        }
  };
  const GrammarRegistry &registry =
      getGrammarRegistry(plan.terms.front()->getContext());
  for (auto [planTerm, views] : llvm::zip_equal(plan.terms, plan.termViews)) {
    GrammarTermOp term = planTerm;
    if (isRelayout(term)) {
      for (auto [input, output] : llvm::zip_equal(views[0], views[1]))
        join(input, output);
      continue;
    }
    const GrammarKindEntry *entry = registry.lookup(term.getKind());
    if (!entry->pairedDimensions)
      continue;
    for (auto [input, output] : entry->pairedDimensions(term.getRoles()))
      join(views[0][input], views[1][output]);
  }
  return llvm::map_to_vector(llvm::seq<unsigned>(0, parent.size()), find);
}

// One digit of a fixed plan's boundary views.
struct BoundaryDigit {
  // A digit of a boundary tensor: its position among the unit op's inputs,
  // then outputs, its dimension, and its stride within that dimension.
  struct Place {
    unsigned position;
    unsigned dimension;
    uint64_t stride;
  };
  // The plan digit.
  size_t digit;
  Place place;
};

// Every digit of `plan`'s boundary views, the input's first, each at its
// place on the unit's boundary tensors. A fixed plan is a chain from the
// contract's one input to its one output, which follows the inputs.
SmallVector<BoundaryDigit> boundaryDigits(const MaterializedPlan &plan) {
  SmallVector<BoundaryDigit> digits;
  for (auto [isOutput, view] : llvm::enumerate(plan.boundaryViews))
    for (auto [dimension, dimensionDigits] : llvm::enumerate(view)) {
      unsigned position = isOutput ? 1 : 0;
      uint64_t stride = 1;
      for (size_t digit : llvm::reverse(dimensionDigits)) {
        digits.push_back({digit, {position, (unsigned)dimension, stride}});
        stride *= plan.digitExtents[digit];
      }
    }
  return digits;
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

} // namespace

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

std::optional<std::string>
kernelChunkRejection(const KernelReading &reading,
                     const KernelReading &onChunkAxis) {
  // readingOnChunkAxis puts the chunk digit last.
  size_t chunkDigit = onChunkAxis.mesh.mesh.digits.size() - 1;
  DistributedKernelOp kernel = reading.kernel;
  MLIRContext *context = kernel.getContext();
  GrammarRegistry &registry = getGrammarRegistry(context);
  auto chunkPlaces = [&](ArrayRef<TensorAssignment> tensors) {
    return llvm::map_to_vector(tensors, [&](const TensorAssignment &tensor) {
      return tensor.layout[chunkDigit];
    });
  };

  if (std::optional<std::string> stateful = statefulOpOf(kernel))
    return *stateful;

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

    FailureOr<TermAssignment> whole = assignmentFromIR(&op, reading);
    FailureOr<TermAssignment> chunked = assignmentFromIR(&op, onChunkAxis);
    assert(succeeded(whole) && succeeded(chunked) &&
           "a kernel whose reading was built reads its body ops");
    TermChunk chunk{onChunkAxis.mesh.mesh.digits.back().extent,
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
    // reshape, a dynamic_slice) builds what it reads of its position from the
    // decoded coordinates, so wherever that base case lowers it, the chunk
    // digit is as good as any held digit, whatever the op's Shardy rule says,
    // provided the base case admits the chunk's placement.
    if (const GrammarKindEntry *base = registry.lookupLoweringOnlyEntry(&op);
        base && (!base->needsBaseCase ||
                 base->needsBaseCase(&op, heldDimensions(chunked->outputs)))) {
      if (base->admits && !base->admits(&op, *chunked))
        return "`" + name + "`: its base case doesn't admit the chunk";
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
    if (std::optional<std::string> rejection =
            chunkRejection(term, *whole, chunk))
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

std::vector<std::vector<UnitChunkDigit>>
fixedPlanCarries(const MaterializedPlan &plan, const TermAssignment &contract,
                 PhysicalMeshOp mesh) {
  LLVM_DEBUG(llvm::dbgs() << "fixedPlanCarries: a plan of " << plan.terms.size()
                          << " terms\n");
  SmallVector<unsigned> lineage = fixedPlanLineage(plan);

  // A fixed plan is a chain from the contract's one input to its one output.
  assert(contract.inputs.size() == 1 && contract.outputs.size() == 1 &&
         "a fixed plan's boundary views are its contract's one input and one "
         "output");
  auto chunkDigitOf = [&](size_t digit, TermChunk chunk) {
    return UnitChunkDigit{lineage[digit], plan.digitExtents[digit],
                          std::move(chunk)};
  };

  const GrammarRegistry &registry =
      getGrammarRegistry(plan.terms.front()->getContext());
  std::vector<std::vector<UnitChunkDigit>> carries;
  for (auto [planTerm, termViews, assignment] :
       llvm::zip_equal(plan.terms, plan.termViews, plan.plan.assignments)) {
    GrammarTermOp term = planTerm;
    const std::array<PlanView, 2> &views = termViews;
    std::vector<UnitChunkDigit> &termCarries = carries.emplace_back();
    auto digitAt = [&](bool isOutput, DigitPlace place) {
      return views[isOutput][place.dimension][place.digit];
    };
    if (isRelayout(term)) {
      for (TermChunk &chunk : unmovedLocalChunks(assignment.inputs.front(),
                                                 assignment.outputs.front())) {
        size_t digit = digitAt(false, *chunk.inputs.front());
        termCarries.push_back(chunkDigitOf(digit, std::move(chunk)));
      }
      continue;
    }
    const GrammarKindEntry *entry = registry.lookup(term.getKind());
    for (const TermChunk &chunk :
         independentTermChunks(*entry, term, assignment, mesh)) {
      // A fixed plan's terms have one input and one output, and an
      // independent chunk is carried by one of them.
      bool isOutput = !chunk.inputs.front();
      DigitPlace place =
          isOutput ? *chunk.outputs.front() : *chunk.inputs.front();
      termCarries.push_back(chunkDigitOf(digitAt(isOutput, place), chunk));
    }
  }
  return carries;
}

// assignCarries' and ChunkPricer's reading of one event list: the parts by op,
// the program's logical axes, and the chunks each kernel, unit and edge
// carries, read once.
class CarriesReader {
public:
  // A fixed-plan unit's plan, chosen again at its contract, with its terms'
  // carries (fixedPlanCarries); a unit of another plan source carries nothing
  // and has no plan here.
  struct UnitPlanChunks {
    std::optional<MaterializedPlan> plan;
    std::vector<std::vector<UnitChunkDigit>> carries;
    // Per lineage class, the logical axis and stride it is named by, when
    // its boundary digit names one that no other class of the unit claims
    // (nameUnitClasses).
    std::map<unsigned, std::pair<unsigned, uint64_t>> names;
  };

  CarriesReader(const LeafParts &parts, const DigitProgram &program) {
    for (const KernelPart &part : parts.kernels)
      kernels[part.kernel] = &part;
    for (const CollectivePart &part : parts.collectives)
      collectives[part.collective] = &part;
    for (auto [index, axis] : llvm::enumerate(program.axes))
      axisIndex[axis.value] = index;
  }

  SmallVector<CarriedChunk> chunksOf(const Event &event,
                                     const ProgramOrder::Step &step) {
    switch (step.kind) {
    case ProgramOrder::Step::Kind::Kernel: {
      // A piece of a communicating term, a unit's or a term kernel's, is not
      // chunked alone: ChunkPricer prices a chunk by op and term, which can't
      // tell its pieces apart.
      if (event.piece)
        return {};
      const KernelPart &part = kernelPart(step.op);
      if (!part.cost.unit)
        return memoized(kernelChunks, step.op,
                        [&] { return ordinaryKernelChunks(part); });
      if (!event.term)
        return {};
      return unitTermChunks(part, *event.term, event.step);
    }
    case ProgramOrder::Step::Kind::Edge:
      return memoized(edgeChunks, step.op, [&] {
        return collectiveChunks(collectivePart(step.op));
      });
    case ProgramOrder::Step::Kind::End:
      return {};
    }
    llvm_unreachable("unknown step kind");
  }

  const KernelPart &kernelPart(Operation *op) const { return *kernels.at(op); }
  const CollectivePart &collectivePart(Operation *op) const {
    return *collectives.at(op);
  }

  // The kernel's reading at the part's slots.
  static KernelReading readingOf(const KernelPart &part) {
    DistributedKernelOp kernel = part.kernel;
    SmallVector<Value> slots(kernel.getPartitioningAxes());
    auto resolve = [&](Value slot) -> FailureOr<SlotFactors> {
      return part.slots[llvm::find(slots, slot) - slots.begin()];
    };
    FailureOr<KernelReading> reading = meshFromKernel(kernel, resolve);
    assert(succeeded(reading) && "a kernel whose part was read reads");
    return std::move(*reading);
  }

  // The plan and carries of the unit `part`, read once.
  const UnitPlanChunks &unitPlan(const KernelPart &part) {
    auto found = unitPlans.find(part.kernel);
    if (found == unitPlans.end()) {
      found = unitPlans.try_emplace(part.kernel, readUnitPlan(part)).first;
      nameUnitClasses(part, found->second);
    }
    return found->second;
  }

private:
  template <typename Compute>
  static SmallVector<CarriedChunk>
  memoized(llvm::DenseMap<Operation *, SmallVector<CarriedChunk>> &memo,
           Operation *op, Compute compute) {
    auto found = memo.find(op);
    if (found == memo.end())
      found = memo.try_emplace(op, compute()).first;
    return found->second;
  }

  // Each slot's device-local factor along which the kernel is an
  // independent chunk, for a slot that is one logical axis whole. Its
  // stride within the axis is that of the factors after it, which are minor
  // to it in the slot.
  SmallVector<CarriedChunk> ordinaryKernelChunks(const KernelPart &part) {
    DistributedKernelOp kernel = part.kernel;
    SmallVector<Value> slots(kernel.getPartitioningAxes());
    KernelReading reading = readingOf(part);
    FailureOr<PhysicalMeshOp> mesh = resolveSymbolOpFromAttr<PhysicalMeshOp>(
        kernel, reading.mesh.mesh.symbol);
    assert(succeeded(mesh) && "a kernel's reading names its PhysicalMesh");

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
        if (factors[factor].kind == SlotFactor::Kind::DeviceLocal &&
            extent >= 2 && fitsChunkAxis(*mesh, extent)) {
          FailureOr<OwningOpRef<PhysicalMeshOp>> copy =
              withChunkAxis(*mesh, extent);
          assert(succeeded(copy) && "the chunk mesh's device count fits");
          KernelReading onChunkAxis =
              readingOnChunkAxis(reading, slot, factor, **copy);
          if (!kernelChunkRejection(reading, onChunkAxis))
            slotChunks.push_back({{{ChunkClass::Kind::LogicalAxis, *axis},
                                   stride,
                                   (uint64_t)extent},
                                  CarriedChunk::KernelFactor{slot, factor}});
        }
        stride *= extent;
      }
      llvm::append_range(chunks, llvm::reverse(slotChunks));
    }
    return chunks;
  }

  // The fixed plan of the unit `part`, chosen again at the unit's contract as
  // the part's price chose it, with its carries: the price keeps only its
  // terms, and the search never reads carries.
  static UnitPlanChunks readUnitPlan(const KernelPart &part) {
    const CostCache::UnitEntry &unit = *part.cost.unit;
    if (unit.source != CostCache::UnitEntry::Source::Fixed)
      return {std::nullopt,
              std::vector<std::vector<UnitChunkDigit>>(unit.terms.size())};
    DistributedKernelOp kernel = part.kernel;
    Operation *op = &kernel.getBody().front().front();
    FailureOr<TermAssignment> contract = assignmentFromIR(op, readingOf(part));
    assert(succeeded(contract) && "a priced unit's contract reads");
    FailureOr<MaterializedPlan> plan = choosePlan(op, *contract);
    assert(succeeded(plan) && "a priced unit's fixed plan is chosen again");
    assert(isPricedPlan(*plan, unit, op->getContext()) &&
           "the plan chosen again is the one the unit was priced by");
    std::vector<std::vector<UnitChunkDigit>> carries = fixedPlanCarries(
        *plan, *contract, meshNamed(kernel, contract->mesh.symbol));
    return {std::move(*plan), std::move(carries)};
  }

#ifndef NDEBUG
  // Whether `plan` is the fixed plan `unit` records: the same refined key and
  // frontier string, and term by term the same kind and printed assignment,
  // as KernelCostQuery::priceTerms records them.
  static bool isPricedPlan(const MaterializedPlan &plan,
                           const CostCache::UnitEntry &unit,
                           MLIRContext *context) {
    if (plan.plan.key != unit.key ||
        plan.plan.frontierIndex != unit.frontierIndex ||
        plan.plan.kinds.size() != unit.terms.size())
      return false;
    return llvm::all_of(
        llvm::zip_equal(unit.terms, plan.plan.kinds, plan.plan.assignments),
        [&](auto entry) {
          auto [term, kind, assignment] = entry;
          return term.kind == kind &&
                 term.assignment == mlir::debugString(printTermAssignment(
                                        context, assignment));
        });
  }
#endif

  // The PhysicalMesh `symbol` names from `op`.
  static PhysicalMeshOp meshNamed(Operation *op, FlatSymbolRefAttr symbol) {
    FailureOr<PhysicalMeshOp> mesh =
        resolveSymbolOpFromAttr<PhysicalMeshOp>(op, symbol);
    assert(succeeded(mesh) && "a part's assignment names its PhysicalMesh");
    return *mesh;
  }

  // Term `term`'s chunks, at step `step`: each boundary digit named through
  // the unit kernel's binding of that boundary tensor, and the rest private
  // to the unit at `step`.
  SmallVector<CarriedChunk> unitTermChunks(const KernelPart &part,
                                           unsigned term, unsigned step) {
    PhysicalMeshOp mesh = meshNamed(part.kernel, part.assignment.mesh.symbol);
    const UnitPlanChunks &plan = unitPlan(part);
    SmallVector<CarriedChunk> chunks;
    for (const UnitChunkDigit &digit : plan.carries[term]) {
      if (!fitsChunkAxis(mesh, digit.extent))
        continue;
      std::optional<std::pair<unsigned, uint64_t>> named;
      if (auto found = plan.names.find(digit.lineage);
          found != plan.names.end())
        named = found->second;
      CarriedDigit carried =
          named ? CarriedDigit{{ChunkClass::Kind::LogicalAxis, named->first},
                               named->second,
                               digit.extent}
                : CarriedDigit{
                      {ChunkClass::Kind::UnitPrivate, digit.lineage, step},
                      1,
                      digit.extent};
      chunks.push_back({carried, digit.chunk});
    }
    return chunks;
  }

  // Names each lineage class of the unit `part`, whose plan and carries are
  // `plan`, by the logical axis and stride of its boundary digit
  // (nameBoundaryDigit). Two classes can reach boundary digits that the
  // kernel's bindings give one name: an add of the unit's output with its
  // input ties the output binding to the input's axes, though the plan moved
  // different data digits there. Such a name would join different data into
  // one class, so every class claiming it stays private to the unit.
  void nameUnitClasses(const KernelPart &part, UnitPlanChunks &plan) {
    if (!plan.plan)
      return;
    DistributedKernelOp kernel = part.kernel;
    Operation *op = &kernel.getBody().front().front();
    const MaterializedPlan &materialized = *plan.plan;
    SmallVector<unsigned> lineage = fixedPlanLineage(materialized);
    // A class is named at its first boundary place, but claims the name of
    // every boundary place it reaches, carried or not.
    std::map<std::pair<unsigned, uint64_t>, llvm::SmallSetVector<unsigned, 2>>
        claims;
    llvm::SmallDenseSet<unsigned> placed;
    for (const BoundaryDigit &boundary : boundaryDigits(materialized)) {
      unsigned root = lineage[boundary.digit];
      std::optional<std::pair<unsigned, uint64_t>> named =
          nameBoundaryDigit(kernel, op, boundary.place,
                            materialized.digitExtents[boundary.digit]);
      bool first = placed.insert(root).second;
      if (!named)
        continue;
      if (first)
        plan.names.emplace(root, *named);
      claims[*named].insert(root);
    }
    // Names are compared exactly, by (axis, stride): two classes naming
    // overlapping bit ranges of one axis, like 1@1x8 and 1@2x8, both stay
    // public. That is sound only while every comparison downstream is exact
    // equality on (class, stride, extent); run forming that matched
    // sub-ranges or prefixes of digits would have to treat overlaps as
    // collisions too.
    for (const auto &[name, roots] : claims)
      if (roots.size() > 1)
        for (unsigned root : roots)
          plan.names.erase(root);
  }

  // The logical axis and stride of the unit's boundary digit at `place`, of
  // `extent`, through the kernel's binding of the boundary tensor; none when
  // no logical axis of the binding holds it.
  std::optional<std::pair<unsigned, uint64_t>>
  nameBoundaryDigit(DistributedKernelOp kernel, Operation *op,
                    const BoundaryDigit::Place &place, uint64_t extent) {
    Block &body = kernel.getBody().front();
    FailureOr<distributed::Binding> binding;
    RankedTensorType type;
    if (place.position < op->getNumOperands()) {
      auto argument = cast<BlockArgument>(op->getOperand(place.position));
      binding = kernel.getBindingInfoForOperand(
          kernel.getArgumentsMutable()[argument.getArgNumber()]);
      type = cast<RankedTensorType>(argument.getType());
    } else {
      Value result = op->getResult(place.position - op->getNumOperands());
      auto yielded = llvm::find(body.getTerminator()->getOperands(), result);
      // A fixed plan is a chain to the unit's one output, which a unit
      // kernel yields.
      assert(yielded != body.getTerminator()->operand_end() &&
             "a unit kernel yields its op's output");
      binding = kernel.getBindingInfoForResult(
          kernel->getResult(yielded - body.getTerminator()->operand_begin()));
      type = cast<RankedTensorType>(result.getType());
    }
    assert(succeeded(binding) && "a kernel binds its arguments and results");
    SmallVector<SmallVector<LogicalSpan>> spans = logicalSpans(
        *binding, kernelRemainders(*binding, type.getShape()), axisIndex);
    return nameDigit(spans[place.dimension], place.stride, extent);
  }

  // Each digit both layouts leave unheld at the same place, named by the same
  // logical axis at the same stride on both sides.
  SmallVector<CarriedChunk> collectiveChunks(const CollectivePart &part) {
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
    // A reduction group's axis was contracted by the kernel before it, so it
    // is no digit of the tensor and never names a carried digit.
    llvm::SmallDenseSet<unsigned> reduced;
    for (TypedValue<LogicalMeshAxisType> axis :
         resolveLogicalAxes(collective.getReductionGroups()))
      if (auto found = axisIndex.find(axis); found != axisIndex.end())
        reduced.insert(found->second);
#endif

    const TensorAssignment &input = part.layouts.input;
    PhysicalMeshOp mesh = meshNamed(collective, part.layouts.mesh.symbol);
    SmallVector<CarriedChunk> chunks;
    for (TermChunk &chunk : unmovedLocalChunks(input, part.layouts.output)) {
      if (!fitsChunkAxis(mesh, chunk.extent))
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
      chunks.push_back({{{ChunkClass::Kind::LogicalAxis, named->first},
                         named->second,
                         extent},
                        std::move(chunk)});
    }
    return chunks;
  }

  llvm::DenseMap<Operation *, const KernelPart *> kernels;
  llvm::DenseMap<Operation *, const CollectivePart *> collectives;
  llvm::DenseMap<Value, unsigned> axisIndex;
  llvm::DenseMap<Operation *, SmallVector<CarriedChunk>> kernelChunks;
  llvm::DenseMap<Operation *, SmallVector<CarriedChunk>> edgeChunks;
  std::map<Operation *, UnitPlanChunks> unitPlans;
};

void assignCarries(EventList &events, const ProgramOrder &order,
                   const LeafParts &parts, const DigitProgram &program) {
  CarriesReader reader(parts, program);
  for (Event &event : events.events)
    event.carries = llvm::map_to_vector(
        reader.chunksOf(event, order.steps[event.step]),
        [](const CarriedChunk &chunk) { return chunk.digit; });
}

std::string describeCarriedDigit(const CarriedDigit &digit) {
  std::string extent = "x" + std::to_string(digit.extent);
  if (digit.cls.kind == ChunkClass::Kind::UnitPrivate)
    return "u" + std::to_string(digit.cls.index) + "@s" +
           std::to_string(digit.cls.step) + extent;
  return std::to_string(digit.cls.index) + "@" + std::to_string(digit.stride) +
         extent;
}

ChunkPricer::ChunkPricer(KernelCostQuery &query, const ProgramOrder &order,
                         const LeafParts &parts, const DigitProgram &program,
                         std::function<FailureOr<SlotFactors>(Value)> resolve,
                         MeshCostParams edgeParams)
    : query(query), order(order), resolve(std::move(resolve)),
      edgeParams(std::move(edgeParams)),
      reader(std::make_unique<CarriesReader>(parts, program)) {}

ChunkPricer::~ChunkPricer() = default;

FailureOr<ChunkPrice> ChunkPricer::perChunk(const Event &event,
                                            const CarriedDigit &digit,
                                            bool withQuery) {
  LLVM_DEBUG(llvm::dbgs() << "perChunk: an event of step " << event.step
                          << " along " << describeCarriedDigit(digit) << "\n");
  const ProgramOrder::Step &step = order.steps[event.step];
  SmallVector<CarriedChunk> chunks = reader->chunksOf(event, step);
  auto isDigit = [&](const CarriedChunk &carried) {
    return carried.digit.cls == digit.cls &&
           carried.digit.stride == digit.stride &&
           carried.digit.extent == digit.extent;
  };
  // Carried digits are distinct: a kernel names each slot factor's digit by
  // its own stride, and a unit's or a collective's digits sit at distinct
  // places of their tensors.
  assert(llvm::count_if(chunks, isDigit) <= 1 &&
         "an event carries a digit once");
  const CarriedChunk *chunk = llvm::find_if(chunks, isDigit);
  if (chunk == chunks.end())
    return step.op->emitError()
           << "the event doesn't carry " << describeCarriedDigit(digit)
           << "; it carries ["
           << llvm::join(llvm::map_range(chunks,
                                         [](const CarriedChunk &carried) {
                                           return describeCarriedDigit(
                                               carried.digit);
                                         }),
                         " ")
           << "]";

  Key key{step.op,
          event.term ? (int64_t)*event.term : -1,
          (int)digit.cls.kind,
          digit.cls.index,
          digit.cls.step,
          digit.stride,
          digit.extent};
  auto found = prices.find(key);
  if (found == prices.end()) {
    std::optional<ChunkPrice> price;
    if (const auto *kernel = std::get_if<KernelEvent>(&event.body)) {
      price = KernelChunkPrice{kernel->seconds / (double)digit.extent,
                               std::nullopt};
    } else {
      FailureOr<CollectiveChunkPrice> replanned =
          replanCollectiveChunk(event, *chunk);
      if (failed(replanned))
        return failure();
      price = std::move(*replanned);
    }
    found = prices.emplace(key, std::move(*price)).first;
  }
  auto *kernel = std::get_if<KernelChunkPrice>(&found->second);
  if (kernel && withQuery && !kernel->queried) {
    FailureOr<KernelCost> queried = queryKernelChunk(event, *chunk);
    if (failed(queried))
      return failure();
    kernel->queried = std::move(*queried);
  }
  return found->second;
}

FailureOr<KernelCost> ChunkPricer::queryKernelChunk(const Event &event,
                                                    const CarriedChunk &chunk) {
  const KernelPart &part = reader->kernelPart(order.steps[event.step].op);
  FailureOr<OwningOpRef<PhysicalMeshOp>> chunkMesh =
      withChunkAxis(query.getSetup().mesh, chunk.digit.extent);
  assert(succeeded(chunkMesh) && "a carried digit's chunk mesh fits");

  if (const auto *factor =
          std::get_if<CarriedChunk::KernelFactor>(&chunk.source)) {
    KernelReading onChunkAxis =
        readingOnChunkAxis(CarriesReader::readingOf(part), factor->slot,
                           factor->factor, **chunkMesh);
    return query.price(part.kernel, onChunkAxis, /*fingerprint=*/nullptr,
                       **chunkMesh);
  }

  // A unit's chunked term is priced without its kernel's glue: the term is
  // lowered alone at its plan's assignment with the chunk digit held on the
  // chunk axis, which is what the per-device lowering records as the
  // sub-event of a chunked term kernel (check-lowered-units). The term's whole
  // price is its kernel's with the glue, so a chunked term's chunks don't sum
  // to it: they leave the glue out. Only a fixed-plan unit's terms carry
  // digits, so the unit has a plan here.
  const MaterializedPlan &plan = *reader->unitPlan(part).plan;
  unsigned term = *event.term;
  MLIRContext *context = part.kernel->getContext();
  const GrammarKindEntry *entry =
      getGrammarRegistry(context).lookup(plan.plan.kinds[term]);
  TermAssignment chunked = chunkTermAssignment(
      plan.plan.assignments[term], std::get<TermChunk>(chunk.source),
      *getChunkAxis(**chunkMesh));
  ErrorCollector errors(context, "the term's chunk can't be lowered");
  FailureOr<double> latency = query.lowerTerm(
      *entry, plan.terms[term], chunked, /*dumpStem=*/"chunk-term",
      /*parts=*/nullptr, /*recordedCut=*/nullptr, **chunkMesh);
  if (failed(latency))
    return KernelCost{std::nullopt, errors.str(), /*cached=*/false};
  return KernelCost{*latency, "", /*cached=*/false};
}

FailureOr<CollectiveChunkPrice>
ChunkPricer::replanCollectiveChunk(const Event &event,
                                   const CarriedChunk &chunk) {
  Operation *op = order.steps[event.step].op;
  // The collective's two layouts and link parameters, as its whole price
  // built them: a unit's relayout term at its (fixed) plan's assignment and
  // the query's parameters, an edge at its part's layouts, with the reduction
  // it carries, and the program's parameters.
  TermAssignment whole;
  Type elementType;
  std::optional<RelayoutReduction> reduction;
  const MeshCostParams *params = &query.getMeshParams();
  if (event.term) {
    const MaterializedPlan &plan =
        *reader->unitPlan(reader->kernelPart(op)).plan;
    whole = plan.plan.assignments[*event.term];
    elementType = getElementTypes(plan.terms[*event.term]).first.front();
  } else {
    const CollectivePart &part = reader->collectivePart(op);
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
      withChunkAxis(query.getSetup().mesh, chunk.digit.extent);
  assert(succeeded(chunkMesh) && "a carried digit's chunk mesh fits");
  size_t chunkAxis = *getChunkAxis(**chunkMesh);
  // The chunk digit is appended as the last mesh digit, so the reduction's
  // digit indices stay valid.
  TermAssignment chunked =
      chunkTermAssignment(whole, std::get<TermChunk>(chunk.source), chunkAxis);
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
