#include "src/enzyme_ad/jax/Passes/Distributed/UnitTermKernel.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "stablehlo/dialect/StablehloOps.h"

#include <algorithm>

#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"

namespace mlir::enzyme::distributed {

namespace {

constexpr StringLiteral kArgumentShardings = "distributed.argument_shardings";
constexpr StringLiteral kOutputShardings = "distributed.output_shardings";

SmallVector<size_t> flatten(const PlanView &view) {
  SmallVector<size_t> digits;
  for (ArrayRef<size_t> dimension : view)
    llvm::append_range(digits, dimension);
  return digits;
}

// The global type of a tensor of `view`.
RankedTensorType getViewType(const PlanView &view, ArrayRef<uint64_t> extents,
                             Type elementType) {
  SmallVector<int64_t> shape;
  for (ArrayRef<size_t> dimension : view) {
    int64_t size = 1;
    for (size_t digit : dimension)
      size *= extents[digit];
    shape.push_back(size);
  }
  return RankedTensorType::get(shape, elementType);
}

} // namespace

RankedTensorType getSlottedType(const PlanView &view, Type elementType) {
  return RankedTensorType::get(SmallVector<int64_t>(view.size(), 1),
                               elementType);
}

IndexedTensorShardingAttr getViewSharding(MLIRContext *context,
                                          const PlanView &view,
                                          const SlotOfDigit &slotOf) {
  SmallVector<DenseI64ArrayAttr> dimensions;
  for (ArrayRef<size_t> dimension : view) {
    SmallVector<int64_t> slots;
    for (size_t digit : dimension) {
      auto found = slotOf.find(digit);
      assert(found != slotOf.end() && "two views of a tensor list its digits");
      slots.push_back(found->second);
    }
    dimensions.push_back(DenseI64ArrayAttr::get(context, slots));
  }
  return IndexedTensorShardingAttr::get(context, dimensions,
                                        DenseI64ArrayAttr::get(context, {}));
}

namespace {

IndexedTensorShardingPerValueAttr
getPerValue(IndexedTensorShardingAttr sharding) {
  return IndexedTensorShardingPerValueAttr::get(sharding.getContext(),
                                                {sharding});
}

// Converts `value`, a global tensor of view `from`, to view `to` of the same
// digits: a reshape to one dimension per digit, a transpose into `to`'s digit
// order and a reshape to `to`'s dimensions, each left out when it changes
// nothing. Each op declares its tensors over the kernel's slots `slotOf`, as a
// clustered body op does.
Value convertView(OpBuilder &builder, Location loc, Value value,
                  const PlanView &from, const PlanView &to,
                  ArrayRef<uint64_t> extents, const SlotOfDigit &slotOf) {
  if (from == to)
    return value;
  MLIRContext *context = builder.getContext();
  Type elementType = cast<RankedTensorType>(value.getType()).getElementType();
  SmallVector<size_t> fromDigits = flatten(from);
  SmallVector<size_t> toDigits = flatten(to);
  assert(std::is_permutation(fromDigits.begin(), fromDigits.end(),
                             toDigits.begin(), toDigits.end()) &&
         "two views of a tensor list its digits");

  PlanView current = from;
  auto declare = [&](Operation *op, const PlanView &input,
                     const PlanView &output) {
    op->setAttr(kArgumentShardings,
                getPerValue(getViewSharding(context, input, slotOf)));
    op->setAttr(kOutputShardings,
                getPerValue(getViewSharding(context, output, slotOf)));
  };
  auto reshapeTo = [&](const PlanView &view) {
    auto reshape = stablehlo::ReshapeOp::create(
        builder, loc, getViewType(view, extents, elementType), value);
    declare(reshape, current, view);
    value = reshape.getResult();
    current = view;
  };
  auto atoms = [](ArrayRef<size_t> digits) {
    return llvm::map_to_vector(
        digits, [](size_t digit) { return SmallVector<size_t>{digit}; });
  };

  if (current != atoms(fromDigits))
    reshapeTo(atoms(fromDigits));
  SmallVector<int64_t> permutation;
  for (size_t digit : toDigits)
    permutation.push_back(llvm::find(fromDigits, digit) - fromDigits.begin());
  if (!llvm::equal(permutation, llvm::seq<int64_t>(0, permutation.size()))) {
    PlanView permuted = atoms(toDigits);
    auto transpose = stablehlo::TransposeOp::create(
        builder, loc, getViewType(permuted, extents, elementType), value,
        builder.getDenseI64ArrayAttr(permutation));
    declare(transpose, current, permuted);
    value = transpose.getResult();
    current = permuted;
  }
  if (current != to)
    reshapeTo(to);
  return value;
}

} // namespace

TermSlots buildTermSlots(OpBuilder &builder, Location loc, ValueRange meshAxes,
                         const TermAssignment &assignment,
                         ArrayRef<PlanView> views) {
  TermSlots result;
  result.slots = assignmentToIR(builder, loc, meshAxes, assignment);
  ArrayRef<IndexedTensorShardingAttr> inputs =
      result.slots.inputs.getShardings();
  ArrayRef<IndexedTensorShardingAttr> outputs =
      result.slots.outputs.getShardings();
  assert(views.size() == inputs.size() + outputs.size() &&
         "a term has a view per tensor position");
  for (auto [sharding, view] : llvm::zip_equal(
           llvm::concat<const IndexedTensorShardingAttr>(inputs, outputs),
           views)) {
    SlotOfDigit &slotOf = result.slotOfDigit.emplace_back();
    for (auto [dimension, digits] : llvm::enumerate(view)) {
      ArrayRef<int64_t> slots =
          sharding.getDimPartitioningAxes()[dimension].asArrayRef();
      assert(slots.size() == digits.size() &&
             "a term's view has one digit per slot of its dimension");
      for (auto [digit, slot] : llvm::zip_equal(digits, slots))
        slotOf[digit] = slot;
    }
  }
  return result;
}

DistributedKernelOp buildTermKernel(OpBuilder &builder, Location loc,
                                    const UnitTerm &unitTerm,
                                    const TermSlots &slots,
                                    ValueRange operands) {
  MLIRContext *context = builder.getContext();
  GrammarTermOp term = unitTerm.term;
  ArrayRef<PlanView> views = unitTerm.views;
  ArrayRef<uint64_t> digitExtents = unitTerm.digitExtents;
  size_t numInputs = unitTerm.numInputs();
  auto [inputElementTypes, outputElementTypes] = getElementTypes(term);
  auto elementTypeOf = [&](size_t position) {
    return position < numInputs ? inputElementTypes[position]
                                : outputElementTypes[position - numInputs];
  };
  // Per tensor position, the sharding of its kernel view, and the global
  // types of the kernel's arguments and of the term's outputs.
  SmallVector<IndexedTensorShardingAttr> argumentShardings, resultShardings;
  SmallVector<Type> resultTypes, argumentTypes, termOutputTypes;
  for (size_t position = 0; position < views.size(); ++position) {
    const PlanView &kernelView = unitTerm.kernelView(position);
    IndexedTensorShardingAttr sharding =
        getViewSharding(context, kernelView, slots.slotOfDigit[position]);
    Type elementType = elementTypeOf(position);
    if (position < numInputs) {
      argumentShardings.push_back(sharding);
      argumentTypes.push_back(
          getViewType(kernelView, digitExtents, elementType));
      continue;
    }
    resultShardings.push_back(sharding);
    resultTypes.push_back(getSlottedType(kernelView, elementType));
    termOutputTypes.push_back(
        getViewType(views[position], digitExtents, elementType));
  }

  auto kernel = DistributedKernelOp::create(
      builder, loc, resultTypes, operands, ValueRange(slots.slots.slots),
      IndexedTensorShardingPerValueAttr::get(context, argumentShardings),
      IndexedTensorShardingPerValueAttr::get(context, resultShardings));

  OpBuilder::InsertionGuard guard(builder);
  Block *body =
      builder.createBlock(&kernel.getBody(), {}, argumentTypes,
                          SmallVector<Location>(argumentTypes.size(), loc));
  SmallVector<Value> inputs;
  for (auto [position, argument] : llvm::enumerate(body->getArguments()))
    inputs.push_back(convertView(
        builder, loc, argument, unitTerm.argumentViews[position],
        views[position], digitExtents, slots.slotOfDigit[position]));
  auto termOp =
      TermOp::create(builder, loc, termOutputTypes, inputs, term.getKindAttr(),
                     getBatchedRoles(term.getRoles(), views, digitExtents),
                     term.getParamsAttr());
  termOp->setAttr(kArgumentShardings, slots.slots.inputs);
  termOp->setAttr(kOutputShardings, slots.slots.outputs);
  SmallVector<Value> outputs;
  for (auto [index, output] : llvm::enumerate(termOp.getOutputs())) {
    size_t position = numInputs + index;
    outputs.push_back(convertView(builder, loc, output, views[position],
                                  unitTerm.resultViews[index], digitExtents,
                                  slots.slotOfDigit[position]));
  }
  DistributedYieldOp::create(builder, loc, TypeRange{}, outputs);
  return kernel;
}

ScratchTermKernel buildScratchTermKernel(PhysicalMeshOp mesh,
                                         const UnitTerm &term,
                                         const TermAssignment &assignment) {
  Location loc = term.term->getLoc();
  auto [inputElementTypes, outputElementTypes] = getElementTypes(term.term);
  SmallVector<Type> argumentTypes, resultTypes;
  for (auto [view, elementType] :
       llvm::zip_equal(term.argumentViews, inputElementTypes))
    argumentTypes.push_back(getSlottedType(view, elementType));
  for (auto [view, elementType] :
       llvm::zip_equal(term.resultViews, outputElementTypes))
    resultTypes.push_back(getSlottedType(view, elementType));

  OwningOpRef<ModuleOp> module(ModuleOp::create(loc));
  OpBuilder builder = OpBuilder::atBlockBegin(module->getBody());
  auto meshCopy = cast<PhysicalMeshOp>(builder.clone(*mesh));
  auto function =
      func::FuncOp::create(builder, loc, "scratch",
                           builder.getFunctionType(argumentTypes, resultTypes));
  builder.setInsertionPointToStart(function.addEntryBlock());
  GetPhysicalMeshAxesOp meshAxes =
      buildGetPhysicalMeshAxes(builder, loc, meshCopy);
  TermSlots slots = buildTermSlots(builder, loc, meshAxes.getResults(),
                                   assignment, term.views);
  DistributedKernelOp kernel =
      buildTermKernel(builder, loc, term, slots, function.getArguments());
  func::ReturnOp::create(builder, loc, kernel.getResults());
  return ScratchTermKernel{std::move(module), kernel};
}

ScratchTermKernel buildScratchTermChunk(PhysicalMeshOp chunkMesh,
                                        const UnitTerm &term,
                                        const TermAssignment &assignment,
                                        const TermChunk &chunk, int64_t count) {
  // The plan digit the chunk holds, read through the term's own views.
  std::optional<size_t> digit;
  auto readDigit = [&](const PlanView &view,
                       ArrayRef<std::optional<DigitPlace>> places) {
    for (const std::optional<DigitPlace> &place : places) {
      if (!place)
        continue;
      size_t named = view[place->dimension][place->digit];
      assert((!digit || *digit == named) &&
             "a term's chunk is one plan digit on every tensor");
      digit = named;
    }
  };
  assert(term.numInputs() == 1 && term.resultViews.size() == 1 &&
         "a chunked term has one input and one output");
  readDigit(term.views[0], chunk.inputs);
  readDigit(term.views[1], chunk.outputs);
  assert(digit && "a term's chunk has a place");
  assert((int64_t)term.digitExtents[*digit] == chunk.extent &&
         "the chunk is its digit whole");

  UnitTerm split = term;
  SmallVector<uint64_t> extents(term.digitExtents);
  if (count != chunk.extent) {
    // The rest follows the major part in its dimension, as splitChunkDigits
    // places it.
    size_t rest = extents.size();
    extents[*digit] = count;
    extents.push_back(chunk.extent / count);
    for (SmallVector<PlanView> *views :
         {&split.views, &split.argumentViews, &split.resultViews})
      for (PlanView &view : *views)
        for (SmallVector<size_t> &dimension : view)
          if (auto found = llvm::find(dimension, *digit);
              found != dimension.end())
            dimension.insert(std::next(found), rest);
  }
  split.digitExtents = extents;
  return buildScratchTermKernel(
      chunkMesh, split,
      chunkTermAssignmentAt(assignment, chunk, count,
                            *getChunkAxis(chunkMesh)));
}

} // namespace mlir::enzyme::distributed
