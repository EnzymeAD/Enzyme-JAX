#include "src/enzyme_ad/jax/Passes/Distributed/ChunkClasses.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"
#include "src/enzyme_ad/jax/Passes/Distributed/AtomKeys.h"

#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/raw_ostream.h"

#include <variant>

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

} // namespace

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
    // Hand-written kernels may lack the shardings a body op is read from,
    // which the per-device lowering reports too.
    if (!op.hasAttr("distributed.argument_shardings") ||
        !op.hasAttr("distributed.output_shardings"))
      return "`" + name +
             "` has no distributed.argument_shardings and "
             "distributed.output_shardings to read the chunk from";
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
    // reshape) builds what it reads of its position from the decoded
    // coordinates, so wherever that base case lowers it, the chunk digit is
    // as good as any held digit, whatever the op's Shardy rule says,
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

} // namespace mlir::enzyme::distributed::lns
