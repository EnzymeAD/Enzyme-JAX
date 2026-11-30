// Imports the operators a frontend tags as grammar kinds, and the HLO ops
// matched directly as one, into distributed.Term ops; see
// ImportDistributedOperatorsPass in Passes.td.
//
// The kind's own tag reader or matcher (GrammarKindEntry::readTag,
// matchOperation) reads each op into a TermRequest (its kind, the data and
// the kind's dimensions on it, and params) or declines it with the condition
// it fails. This pass finds the ops, builds the terms and reports the
// declines: buildTerm lays the data out as the kind spells it, with the
// kind's dimensions first and batch after.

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

#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"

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

// Builds the term `request` describes, before `op`, and returns its output in
// the layout of `request.data`. The term's data has the kind's dimensions
// first and then the batch dimensions in their original order, without those
// of extent 1, which carry nothing to distribute. Each of its dimensions is
// one operator axis, shared with the output; the kernel's dimensions are
// axes of their own.
Value buildTerm(OpBuilder &builder, Location loc, const TermRequest &request) {
  auto dataType = cast<RankedTensorType>(request.data.getType());
  SmallVector<int64_t> permutation(request.ownDimensions);
  for (int64_t dimension = 0; dimension < dataType.getRank(); ++dimension)
    if (!llvm::is_contained(request.ownDimensions, dimension))
      permutation.push_back(dimension);
  SmallVector<int64_t> transposedShape =
      applyPermutation(dataType.getShape(), permutation);
  int64_t numOwn = request.ownDimensions.size();
  SmallVector<int64_t> termShape(ArrayRef(transposedShape).take_front(numOwn));
  for (int64_t size : ArrayRef(transposedShape).drop_front(numOwn))
    if (size != 1)
      termShape.push_back(size);

  Value data = transposeBy(builder, loc, request.data, permutation);
  data = reshapeTo(builder, loc, data, termShape);
  if (request.reverse)
    data = reverseFirstDimension(builder, loc, data);

  SmallVector<int64_t> extents(termShape);
  SmallVector<SmallVector<int64_t>> dataDims;
  for (int64_t axis = 0; axis < static_cast<int64_t>(termShape.size()); ++axis)
    dataDims.push_back({axis});
  SmallVector<SmallVector<SmallVector<int64_t>>> inputDims{dataDims};
  SmallVector<Value> inputs{data};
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
  auto term = builder.create<TermOp>(loc, TypeRange{data.getType()}, inputs,
                                     builder.getStringAttr(request.kind), roles,
                                     request.params);

  Value output = term.getOutputs().front();
  if (request.reverse)
    output = reverseFirstDimension(builder, loc, output);
  output = reshapeTo(builder, loc, output, transposedShape);
  return transposeBy(builder, loc, output,
                     invertPermutationVector(permutation));
}

void replaceWithTerm(Operation *op, const TermRequest &request) {
  OpBuilder builder(op);
  Value output = buildTerm(builder, op->getLoc(), request);
  op->getResult(0).replaceAllUsesWith(output);
  op->erase();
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
      replaceWithTerm(op, *reading.request);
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
  // Every op is collected before any is replaced: the walk is post-order, so
  // replacing an op never erases one still to be matched.
  SmallVector<Operation *> candidates;
  module.walk([&](Operation *op) { candidates.push_back(op); });
  for (Operation *op : candidates) {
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
      if (reading->request)
        replaceWithTerm(op, *reading->request);
      else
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
