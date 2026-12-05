// Imports the operators a frontend tags as grammar kinds, and the HLO ops
// matched directly as one, into distributed.Term ops; see
// ImportDistributedOperatorsPass in Passes.td.
//
// The kind's own tag reader or matcher (GrammarKindEntry::readTag,
// matchOperation) reads each op into a TermRequest (its kind, the data and
// the kind's dimensions on it, and params) or declines it with the condition
// it fails. This pass finds the ops, builds the terms and reports the
// declines: buildTerm lays the data out as the kind spells it, with the
// kind's dimensions first and batch after, except that a kind whose own
// dimension is a param (TermRequest::ownDimensionParam, a rotate) keeps the
// data's dimension order.
//
// Frontends transpose an operand into an op's interface order, and its result
// back, though the program's own layout may already suit the kind. The term
// therefore reads its data through the transposes and pure layout broadcasts
// in front of it, and its output is restored straight into the layout of a
// single transpose after the op, so that the two layout changes compose
// rather than stack.

#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/SymbolTable.h"
#include "stablehlo/dialect/ChloOps.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/SetVector.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/LocalTile.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"

#include <map>
#include <optional>
#include <string>

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_IMPORTDISTRIBUTEDOPERATORSPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

constexpr llvm::StringLiteral kTagPrefix = "enzyme.distributed.";

//===----------------------------------------------------------------------===//
// Tags
//===----------------------------------------------------------------------===//

// The kinds a frontend may tag, those with a tag reader, sorted and listed as
// "a, b and c".
std::string listTaggedKinds(const GrammarRegistry &registry) {
  SmallVector<StringRef> tagged;
  for (StringRef kind : registry.getKinds())
    if (registry.lookup(kind)->readTag)
      tagged.push_back(kind);
  std::string list;
  llvm::raw_string_ostream os(list);
  for (auto [index, kind] : llvm::enumerate(tagged)) {
    if (index > 0)
      os << (index + 1 == tagged.size() ? " and " : ", ");
    os << kind;
  }
  return list;
}

// Reads a tag with the reader of the kind it names, after checking its
// version, or declines it.
Reading readTag(stablehlo::CompositeOp op) {
  StringRef kind = op.getName().drop_front(kTagPrefix.size());
  const GrammarRegistry &registry = getGrammarRegistry(op.getContext());
  const GrammarKindEntry *entry = registry.lookup(kind);
  if (!entry || !entry->readTag)
    return decline(Twine("unknown kind '") + kind + "'; the tagged kinds are " +
                   listTaggedKinds(registry));
  if (int32_t version = op.getVersion(); version != 0)
    return decline(Twine("version ") + Twine(version) + ", expected 0");
  return entry->readTag(op);
}

//===----------------------------------------------------------------------===//
// Building terms
//===----------------------------------------------------------------------===//

Value reverseFirstDimension(OpBuilder &builder, Location loc, Value value) {
  return builder.create<stablehlo::ReverseOp>(
      loc, value.getType(), value, builder.getDenseI64ArrayAttr({0}));
}

// A value read through the layout ops a frontend wraps an operator's operands
// in to meet its interface: `source` holds the value's elements, and the
// value's dimension d is source dimension sourceOf[d], or -1 for an inserted
// dimension of extent 1.
struct LayoutView {
  Value source;
  SmallVector<int64_t> sourceOf;
};

LayoutView readThroughLayout(Value value,
                             function_ref<bool(const LayoutView &)> keeps,
                             SmallVectorImpl<Operation *> &readOps);

// The view through `value`'s defining op when that op only moves elements:
// a transpose; a broadcast_in_dim that keeps its operand's element count, so
// it only permutes and inserts dimensions of extent 1; or the complex of the
// real and imaginary parts of one value, each read through the same layout
// ops. Appends the ops read through to `readOps`, each before the ops it
// reads.
std::optional<LayoutView> readLayoutOp(Value value,
                                       SmallVectorImpl<Operation *> &readOps) {
  Operation *op = value.getDefiningOp();
  if (!op)
    return std::nullopt;
  if (auto transpose = dyn_cast<stablehlo::TransposeOp>(op)) {
    readOps.push_back(op);
    return LayoutView{transpose.getOperand(),
                      llvm::to_vector(transpose.getPermutation())};
  }
  if (auto broadcast = dyn_cast<stablehlo::BroadcastInDimOp>(op)) {
    auto operandType = cast<RankedTensorType>(broadcast.getOperand().getType());
    auto resultType = cast<RankedTensorType>(broadcast.getType());
    if (!operandType.hasStaticShape() || !resultType.hasStaticShape() ||
        operandType.getNumElements() != resultType.getNumElements())
      return std::nullopt;
    SmallVector<int64_t> sourceOf(resultType.getRank(), -1);
    for (auto [source, dimension] :
         llvm::enumerate(broadcast.getBroadcastDimensions()))
      sourceOf[dimension] = source;
    readOps.push_back(op);
    return LayoutView{broadcast.getOperand(), std::move(sourceOf)};
  }
  if (auto complex = dyn_cast<stablehlo::ComplexOp>(op)) {
    // Each part may sit behind the same layout ops, as when a frontend lays
    // out the real and imaginary parts apart.
    SmallVector<Operation *> realOps, imaginaryOps;
    LayoutView realView = readThroughLayout(
        complex.getLhs(), [](const LayoutView &) { return true; }, realOps);
    LayoutView imaginaryView = readThroughLayout(
        complex.getRhs(), [](const LayoutView &) { return true; },
        imaginaryOps);
    auto real = realView.source.getDefiningOp<stablehlo::RealOp>();
    auto imaginary = imaginaryView.source.getDefiningOp<stablehlo::ImagOp>();
    // real and imag also take a float tensor, whose complex isn't a layout of
    // it, so the source must itself be complex.
    if (!real || !imaginary || real.getOperand() != imaginary.getOperand() ||
        realView.sourceOf != imaginaryView.sourceOf ||
        getElementTypeOrSelf(real.getOperand()) !=
            getElementTypeOrSelf(complex.getType()))
      return std::nullopt;
    readOps.push_back(op);
    llvm::append_range(readOps, realOps);
    readOps.push_back(real);
    llvm::append_range(readOps, imaginaryOps);
    readOps.push_back(imaginary);
    return LayoutView{real.getOperand(), std::move(realView.sourceOf)};
  }
  return std::nullopt;
}

// `value` read through layout ops (readLayoutOp) for as long as `keeps`
// accepts the view, which must keep every dimension `value` needs whole.
// Appends the ops read through to `readOps`, nearest first.
LayoutView readThroughLayout(Value value,
                             function_ref<bool(const LayoutView &)> keeps,
                             SmallVectorImpl<Operation *> &readOps) {
  int64_t rank = cast<RankedTensorType>(value.getType()).getRank();
  LayoutView view{value, llvm::to_vector(llvm::seq<int64_t>(0, rank))};
  while (true) {
    SmallVector<Operation *> stepOps;
    std::optional<LayoutView> step = readLayoutOp(view.source, stepOps);
    if (!step)
      return view;
    LayoutView composed{step->source, {}};
    for (int64_t source : view.sourceOf)
      composed.sourceOf.push_back(source < 0 ? -1 : step->sourceOf[source]);
    if (!keeps(composed))
      return view;
    view = std::move(composed);
    llvm::append_range(readOps, stepOps);
  }
}

// The order a tensor is arranged in, around a term, when its dimension d
// carries term dimension labels[d], or none (-1) for a dimension of extent 1:
// the kind's own dimensions (labels below `numOwn`) first, in label order,
// then the batch dimensions in label order. An unlabeled dimension stays
// right after the batch dimension it follows in the tensor, or before every
// batch dimension when it follows none. When a tensor's batch labels rise
// along it, this keeps its batch dimensions in their order.
SmallVector<int64_t> arrangeByLabels(ArrayRef<int64_t> labels, int64_t numOwn) {
  SmallVector<int64_t> own;
  // Groups of a batch dimension and the unlabeled ones after it, keyed by
  // its label; the group keyed -1 holds those before any batch dimension.
  std::map<int64_t, SmallVector<int64_t>> groups;
  int64_t group = -1;
  for (auto [dimension, label] : llvm::enumerate(labels)) {
    if (label >= 0 && label < numOwn) {
      own.push_back(dimension);
      continue;
    }
    if (label >= 0)
      group = label;
    groups[group].push_back(dimension);
  }
  llvm::sort(
      own, [&](int64_t lhs, int64_t rhs) { return labels[lhs] < labels[rhs]; });
  SmallVector<int64_t> order(own);
  for (auto &[key, dimensions] : groups)
    llvm::append_range(order, dimensions);
  return order;
}

// `value` transposed by `permutation` and then reshaped to `shape`, as one
// reshape when the transpose moves only dimensions of extent 1.
Value transposeThenReshape(OpBuilder &builder, Location loc, Value value,
                           ArrayRef<int64_t> permutation,
                           ArrayRef<int64_t> shape) {
  auto type = cast<RankedTensorType>(value.getType());
  if (!movesOnlyUnitDimensions(type.getShape(), permutation))
    value = transposeBy(builder, loc, value, permutation);
  return reshapeTo(builder, loc, value, shape);
}

// `value`, whose dimensions carry `labels`, laid out as the term reads it: its
// labeled dimensions in arrangeByLabels's order, without the unlabeled ones.
Value layOutForTerm(OpBuilder &builder, Location loc, Value value,
                    ArrayRef<int64_t> labels, int64_t numOwn) {
  auto type = cast<RankedTensorType>(value.getType());
  SmallVector<int64_t> order = arrangeByLabels(labels, numOwn);
  SmallVector<int64_t> shape;
  for (int64_t dimension : order)
    if (labels[dimension] >= 0)
      shape.push_back(type.getDimSize(dimension));
  return transposeThenReshape(builder, loc, value, order, shape);
}

// The inverse of layOutForTerm: `value`, the term's layout of a tensor of
// type `type` whose dimensions carry `labels`, restored to that type.
Value restoreFromTerm(OpBuilder &builder, Location loc, Value value,
                      RankedTensorType type, ArrayRef<int64_t> labels,
                      int64_t numOwn) {
  SmallVector<int64_t> order = arrangeByLabels(labels, numOwn);
  SmallVector<int64_t> arranged = applyPermutation(type.getShape(), order);
  SmallVector<int64_t> inverse = invertPermutationVector(order);
  if (movesOnlyUnitDimensions(arranged, inverse))
    return reshapeTo(builder, loc, value, type.getShape());
  value = reshapeTo(builder, loc, value, arranged);
  return transposeBy(builder, loc, value, inverse);
}

// A term built for a request: its output in the term's layout, and the term
// dimension each of the request data's dimensions carries (labels, as for
// arrangeByLabels).
struct BuiltTerm {
  Value output;
  SmallVector<int64_t> dataLabels;
  int64_t numOwn;
};

// Builds the term `request` describes, before `op`. The term's data has the
// kind's dimensions first and then the batch dimensions, without those of
// extent 1, which carry nothing to distribute; a kind that names its own
// dimension by a param (TermRequest::ownDimensionParam) keeps it among the
// batch dimensions instead. The data is read through the
// layout ops around it (readThroughLayout) as long as they keep the kind's
// dimensions, and its batch dimensions take the order they have in what it
// reads. Each of the data's dimensions is one operator axis, shared with the
// output. An aligned input takes the axes of the data's dimensions it lies
// along, in the data's order, and is read through its own layout ops; the
// kernel's dimensions are axes of their own. Appends the ops it read through
// to `readOps`.
BuiltTerm buildTerm(OpBuilder &builder, Location loc,
                    const TermRequest &request,
                    SmallVectorImpl<Operation *> &readOps) {
  auto dataType = cast<RankedTensorType>(request.data.getType());
  bool inPlace = !request.ownDimensionParam.empty();
  int64_t numOwn = inPlace ? 0 : request.ownDimensions.size();
  LayoutView view = readThroughLayout(
      request.data,
      [&](const LayoutView &view) {
        return llvm::all_of(request.ownDimensions, [&](int64_t dimension) {
          return view.sourceOf[dimension] >= 0;
        });
      },
      readOps);

  // Labels: the kind's dimensions first, then the batch dimensions of
  // extent above 1 in the order of their source dimensions. In place, the
  // kind's dimension is labeled with the batch dimensions.
  SmallVector<int64_t> dataLabels(dataType.getRank(), -1);
  if (!inPlace)
    for (auto [index, dimension] : llvm::enumerate(request.ownDimensions))
      dataLabels[dimension] = index;
  SmallVector<int64_t> batch;
  for (int64_t dimension = 0; dimension < dataType.getRank(); ++dimension)
    if (dataLabels[dimension] < 0 &&
        (dataType.getDimSize(dimension) != 1 ||
         llvm::is_contained(request.ownDimensions, dimension)))
      batch.push_back(dimension);
  llvm::stable_sort(batch, [&](int64_t lhs, int64_t rhs) {
    return view.sourceOf[lhs] < view.sourceOf[rhs];
  });
  for (auto [index, dimension] : llvm::enumerate(batch))
    dataLabels[dimension] = numOwn + index;
  auto sourceType = cast<RankedTensorType>(view.source.getType());
  SmallVector<int64_t> sourceLabels(sourceType.getRank(), -1);
  for (auto [dimension, source] : llvm::enumerate(view.sourceOf))
    if (source >= 0)
      sourceLabels[source] = dataLabels[dimension];

  Value data = layOutForTerm(builder, loc, view.source, sourceLabels, numOwn);
  if (request.reverse)
    data = reverseFirstDimension(builder, loc, data);

  ArrayRef<int64_t> termShape =
      cast<RankedTensorType>(data.getType()).getShape();
  SmallVector<int64_t> extents(termShape);
  SmallVector<SmallVector<int64_t>> dataDims;
  for (int64_t axis = 0; axis < static_cast<int64_t>(termShape.size()); ++axis)
    dataDims.push_back({axis});
  SmallVector<SmallVector<SmallVector<int64_t>>> inputDims{dataDims};
  SmallVector<Value> inputs{data};
  // An aligned input's dimensions carry the labels of the data's dimensions
  // they lie along, and it is read through its own layout ops.
  for (const AlignedInput &aligned : request.aligned) {
    SmallVector<int64_t> labels;
    for (int64_t dimension : aligned.dataDimensions)
      labels.push_back(dataLabels[dimension]);
    LayoutView alignedView = readThroughLayout(
        aligned.value,
        [&](const LayoutView &view) {
          return llvm::all_of(llvm::enumerate(labels), [&](auto label) {
            return label.value() < 0 || view.sourceOf[label.index()] >= 0;
          });
        },
        readOps);
    auto alignedType = cast<RankedTensorType>(alignedView.source.getType());
    SmallVector<int64_t> alignedLabels(alignedType.getRank(), -1);
    for (auto [dimension, source] : llvm::enumerate(alignedView.sourceOf))
      if (source >= 0)
        alignedLabels[source] = labels[dimension];
    SmallVector<SmallVector<int64_t>> &dims = inputDims.emplace_back();
    for (int64_t label : llvm::to_vector(llvm::make_filter_range(
             labels, [](int64_t label) { return label >= 0; })))
      dims.push_back({label});
    llvm::sort(dims);
    inputs.push_back(
        layOutForTerm(builder, loc, alignedView.source, alignedLabels, numOwn));
  }
  if (request.kernel) {
    SmallVector<SmallVector<int64_t>> &kernelDims = inputDims.emplace_back();
    for (int64_t size :
         cast<RankedTensorType>(request.kernel.getType()).getShape()) {
      kernelDims.push_back({static_cast<int64_t>(extents.size())});
      extents.push_back(size);
    }
    inputs.push_back(request.kernel);
  }
  auto roles = OperatorAxesAttr::get(builder.getContext(), extents, inputDims,
                                     {dataDims});
  DictionaryAttr params = request.params;
  if (inPlace) {
    NamedAttrList attributes(params);
    attributes.set(
        request.ownDimensionParam,
        builder.getI64IntegerAttr(dataLabels[request.ownDimensions.front()]));
    params = attributes.getDictionary(builder.getContext());
  }
  auto term = builder.create<TermOp>(loc, TypeRange{data.getType()}, inputs,
                                     builder.getStringAttr(request.kind), roles,
                                     params);

  Value output = term.getOutputs().front();
  if (request.reverse)
    output = reverseFirstDimension(builder, loc, output);
  return {output, std::move(dataLabels), numOwn};
}

// The status `status` describes, of type `type`, from the term's output:
// whether every element along the reduced dimensions is finite, negated and
// converted to the status's element type, in the status's layout.
Value buildNonFiniteStatus(OpBuilder &builder, Location loc,
                           const BuiltTerm &built,
                           const NonFiniteStatus &status,
                           RankedTensorType type) {
  Value output = built.output;
  auto outputType = cast<RankedTensorType>(output.getType());
  Value finite;
  if (isa<ComplexType>(outputType.getElementType())) {
    Value real = builder.create<stablehlo::RealOp>(loc, output);
    Value imaginary = builder.create<stablehlo::ImagOp>(loc, output);
    Value realFinite = builder.create<stablehlo::IsFiniteOp>(loc, real);
    Value imaginaryFinite =
        builder.create<stablehlo::IsFiniteOp>(loc, imaginary);
    finite = builder.create<stablehlo::AndOp>(loc, realFinite, imaginaryFinite);
  } else {
    finite = builder.create<stablehlo::IsFiniteOp>(loc, output);
  }

  // The term's dimensions are its labels in order; reduce those of the
  // reduced data dimensions, and label the status's by the rest.
  SmallVector<int64_t> reduced;
  for (int64_t dimension : status.reducedDimensions)
    if (int64_t label = built.dataLabels[dimension]; label >= 0)
      reduced.push_back(label);
  llvm::sort(reduced);
  SmallVector<int64_t> statusLabels;
  for (auto [dimension, label] : llvm::enumerate(built.dataLabels))
    if (!llvm::is_contained(status.reducedDimensions,
                            static_cast<int64_t>(dimension)))
      statusLabels.push_back(label);

  auto scalarType = RankedTensorType::get({}, builder.getI1Type());
  Value initial = builder.create<stablehlo::ConstantOp>(
      loc, DenseElementsAttr::get(scalarType, true));
  auto reduce = builder.create<stablehlo::ReduceOp>(
      loc, ValueRange{finite}, ValueRange{initial},
      builder.getDenseI64ArrayAttr(reduced));
  {
    OpBuilder::InsertionGuard guard(builder);
    Block *body = builder.createBlock(&reduce.getBody(), {},
                                      {scalarType, scalarType}, {loc, loc});
    Value both = builder.create<stablehlo::AndOp>(loc, body->getArgument(0),
                                                  body->getArgument(1));
    builder.create<stablehlo::ReturnOp>(loc, both);
  }
  Value failed = builder.create<stablehlo::NotOp>(loc, reduce.getResult(0));
  auto failedType = cast<RankedTensorType>(failed.getType());
  Value converted = builder.create<stablehlo::ConvertOp>(
      loc, failedType.clone(type.getElementType()), failed);
  return restoreFromTerm(builder, loc, converted, type, statusLabels,
                         built.numOwn);
}

// Replaces `op` with the term `request` describes. When the op's result has a
// single transpose user, the restoring transpose is composed with it and
// replaces that user. Ops read through, and the request's spelling ops, that
// are left unused are erased. Appends every erased op to `erased`.
void replaceWithTerm(Operation *op, const TermRequest &request,
                     SmallVectorImpl<Operation *> &erased) {
  OpBuilder builder(op);
  Location loc = op->getLoc();
  SmallVector<Operation *> readOps;
  BuiltTerm built = buildTerm(builder, loc, request, readOps);
  llvm::append_range(readOps, request.spellingOps);

  Value result = op->getResult(0);
  auto transpose =
      result.hasOneUse()
          ? dyn_cast<stablehlo::TransposeOp>(*result.getUsers().begin())
          : stablehlo::TransposeOp();
  if (transpose) {
    SmallVector<int64_t> labels;
    for (int64_t dimension : transpose.getPermutation())
      labels.push_back(built.dataLabels[dimension]);
    Value restored = restoreFromTerm(builder, loc, built.output,
                                     transpose.getType(), labels, built.numOwn);
    transpose.replaceAllUsesWith(restored);
    erased.push_back(transpose);
    transpose.erase();
  } else {
    result.replaceAllUsesWith(restoreFromTerm(
        builder, loc, built.output, cast<RankedTensorType>(result.getType()),
        built.dataLabels, built.numOwn));
  }
  if (request.status) {
    Value status = op->getResult(request.status->result);
    if (!status.use_empty())
      status.replaceAllUsesWith(
          buildNonFiniteStatus(builder, loc, built, *request.status,
                               cast<RankedTensorType>(status.getType())));
  }
  erased.push_back(op);
  op->erase();
  // Inputs' read-through chains can share ops, as when two operands sit
  // behind one transpose, so each op is visited once. A chain lists users
  // before their operands, but another input's chain may list a shared op
  // ahead of its users, so sweep until no op is left unused.
  llvm::SetVector<Operation *> pending(readOps.begin(), readOps.end());
  bool erasedAny = true;
  while (erasedAny) {
    erasedAny = false;
    for (Operation *read : pending.takeVector()) {
      if (!read->use_empty()) {
        pending.insert(read);
        continue;
      }
      erased.push_back(read);
      read->erase();
      erasedAny = true;
    }
  }
}

//===----------------------------------------------------------------------===//
// The pass
//===----------------------------------------------------------------------===//

bool isTag(stablehlo::CompositeOp op) {
  return op.getName().starts_with(kTagPrefix);
}

// Clones `decomposition`'s body in place of `op` and erases `op`. Appends the
// tags among the cloned ops to `tags`.
LogicalResult
inlineDecomposition(stablehlo::CompositeOp op, func::FuncOp decomposition,
                    SmallVectorImpl<stablehlo::CompositeOp> &tags) {
  Region &body = decomposition.getBody();
  if (!llvm::hasSingleElement(body))
    return op.emitError() << "can't inline the decomposition @"
                          << decomposition.getSymName()
                          << " of a declined tag: it has no body or more "
                             "than one block";
  Block &entry = body.front();
  IRMapping mapping;
  mapping.map(entry.getArguments(), op->getOperands());
  OpBuilder builder(op);
  for (Operation &bodyOp : entry.without_terminator()) {
    Operation *clone = builder.clone(bodyOp, mapping);
    clone->walk([&](stablehlo::CompositeOp nested) {
      if (isTag(nested))
        tags.push_back(nested);
    });
  }
  for (auto [result, returned] :
       llvm::zip_equal(op->getResults(), entry.getTerminator()->getOperands()))
    result.replaceAllUsesWith(mapping.lookupOrDefault(returned));
  op.erase();
  return success();
}

// Imports or declines every tag in `module`, then erases the decompositions
// left unused.
LogicalResult importTags(ModuleOp module) {
  SmallVector<stablehlo::CompositeOp> tags;
  module.walk([&](stablehlo::CompositeOp op) {
    if (isTag(op))
      tags.push_back(op);
  });
  llvm::SetVector<func::FuncOp> decompositions;
  while (!tags.empty()) {
    stablehlo::CompositeOp op = tags.pop_back_val();
    // The composite's verifier checks that its decomposition is a function
    // of its signature.
    auto decomposition = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
        op, op.getDecompositionAttr());
    decompositions.insert(decomposition);
    Reading reading = readTag(op);
    if (reading.request) {
      SmallVector<Operation *> erased;
      replaceWithTerm(op, *reading.request, erased);
      continue;
    }
    op.emitWarning() << "declined the " << op.getName()
                     << " tag, so its decomposition is inlined: "
                     << reading.declineReason;
    if (failed(inlineDecomposition(op, decomposition, tags)))
      return failure();
  }
  // Erasing one decomposition can leave another, which it called, unused.
  bool erased = true;
  while (erased) {
    erased = false;
    for (func::FuncOp decomposition : decompositions.takeVector()) {
      if (decomposition.isPrivate() &&
          SymbolTable::symbolKnownUseEmpty(decomposition, module)) {
        decomposition.erase();
        erased = true;
        continue;
      }
      decompositions.insert(decomposition);
    }
  }
  return success();
}

// Imports every op a kind's matcher takes, and warns about each near-miss,
// naming the kind whose matcher declined it. Runs after importTags, so it also
// sees the decompositions of declined tags (inlined in place) but not those of
// imported tags (erased).
void importMatches(ModuleOp module) {
  const GrammarRegistry &registry = getGrammarRegistry(module.getContext());
  SmallVector<std::pair<StringRef, const GrammarKindEntry *>> matchers;
  for (StringRef kind : registry.getKinds())
    if (const GrammarKindEntry *entry = registry.lookup(kind);
        entry->matchOperation)
      matchers.push_back({kind, entry});
  // Every op is collected, in post-order, before any is replaced. Replacing an
  // op can also erase the transpose after it, which is still a candidate, and
  // the layout ops before it, so erased candidates are skipped.
  SmallVector<Operation *> candidates;
  module.walk([&](Operation *op) { candidates.push_back(op); });
  llvm::SmallPtrSet<Operation *, 8> erased;
  for (Operation *op : candidates) {
    if (erased.contains(op))
      continue;
    for (auto [index, matcher] : llvm::enumerate(matchers)) {
      auto [kind, entry] = matcher;
      std::optional<Reading> reading = entry->matchOperation(op);
      if (!reading)
        continue;
      assert(llvm::none_of(ArrayRef(matchers).drop_front(index + 1),
                           [&](const auto &other) {
                             return other.second->matchOperation(op);
                           }) &&
             "two kinds' matchers answer for one op");
      if (reading->request) {
        SmallVector<Operation *> replaced;
        replaceWithTerm(op, *reading->request, replaced);
        erased.insert(replaced.begin(), replaced.end());
      } else
        op->emitWarning() << "not imported as a distributed " << kind << ": "
                          << reading->declineReason;
      break;
    }
  }
}

struct ImportDistributedOperatorsPass
    : public impl::ImportDistributedOperatorsPassBase<
          ImportDistributedOperatorsPass> {
  using ImportDistributedOperatorsPassBase::ImportDistributedOperatorsPassBase;

  void runOnOperation() override {
    if (failed(importTags(getOperation())))
      return signalPassFailure();
    importMatches(getOperation());
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
