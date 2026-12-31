#include "src/enzyme_ad/jax/Passes/JITCallOpBuilder.h"

#include "Enzyme/MLIR/Dialect/Dialect.h"
#include "Enzyme/MLIR/Dialect/Ops.h"
#include "Enzyme/MLIR/Passes/EnzymeBatchPass.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/IR/Matchers.h"
#include "src/enzyme_ad/jax/Dialect/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Ops.h"
#include "src/enzyme_ad/jax/Utils.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
using namespace mlir::enzyme;

//===----------------------------------------------------------------------===//
// JITCallOpBodyBuilder
//===----------------------------------------------------------------------===//

JITCallOpBodyBuilder::JITCallOpBodyBuilder(LLVM::LLVMFuncOp wrapper,
                                           const JITCallOpBuilder &callBuilder)
    : ImplicitLocOpBuilder(wrapper.getLoc(), wrapper.getContext()),
      wrapper(wrapper), callBuilder(callBuilder) {
  setInsertionPointToEnd(&wrapper.getBody().back());
}

Value JITCallOpBodyBuilder::arg(JITOperand operand) {
  assert(operand.index && *operand.index < callBuilder.operands.size() &&
         "operand was not declared on this builder");
  return wrapper.getArgument(*operand.index);
}

Value JITCallOpBodyBuilder::load(JITOperand operand, Type type) {
  Value address = arg(operand);
  RankedTensorType operandType = callBuilder.operandTypes[*operand.index];
  assert(operandType.getRank() == 0 && "only scalar operands can be loaded");
  if (!type)
    type = LLVMTypeConverter(getContext())
               .convertType(operandType.getElementType());
  return LLVM::LoadOp::create(*this, type, address);
}

Value JITCallOpBodyBuilder::imm(Type type, int64_t value, StringRef name) {
  if (!name.empty()) {
    assert(llvm::none_of(
               specializations,
               [&](const auto &previous) { return previous.first == name; }) &&
           "name is already used by another constant");
    specializations.emplace_back(name.str(), value);
  }
  return LLVM::ConstantOp::create(*this, type, getIntegerAttr(type, value));
}

SmallVector<Value> JITCallOpBodyBuilder::specializeOrFetch(
    ArrayRef<std::tuple<std::string, JITOperand, Type>> operands,
    function_ref<SmallVector<Value>(ArrayRef<std::pair<JITOperand, Type>>)>
        fetch) {
  SmallVector<Value> values;
  SmallVector<std::pair<JITOperand, Type>> runtimeOperands;
  for (const auto &[name, operand, type] : operands) {
    unsigned index = cast<BlockArgument>(arg(operand)).getArgNumber();
    assert(callBuilder.operandTypes[index].getRank() == 0 &&
           "only scalar operands can be specialized");

    const JITCallOpBuilder::Operand &declared = callBuilder.operands[index];
    APInt constant;
    if (declared.kind != JITCallOpBuilder::OperandKind::In ||
        !matchPattern(declared.value, m_ConstantInt(&constant)) ||
        !constant.isSignedIntN(64)) {
      runtimeOperands.push_back({operand, type});
      values.push_back(Value());
      continue;
    }

    bool isPointer = isa<LLVM::LLVMPointerType>(type);
    Value value =
        imm(isPointer ? getI64Type() : type, constant.getSExtValue(), name);
    if (isPointer)
      value = LLVM::IntToPtrOp::create(*this, type, value);
    values.push_back(value);
  }

  if (runtimeOperands.empty())
    return values;

  SmallVector<Value> fetchedValues = fetch(runtimeOperands);
  assert(fetchedValues.size() == runtimeOperands.size() &&
         "expected one value per operand");
  auto fetched = fetchedValues.begin();
  for (Value &value : values) {
    if (!value)
      value = *fetched++;
  }
  return values;
}

Value JITCallOpBodyBuilder::stackSlot(Type type, int64_t value) {
  Value address =
      LLVM::AllocaOp::create(*this, LLVM::LLVMPointerType::get(getContext()),
                             type, imm(getI64Type(), 1));
  LLVM::StoreOp::create(*this, imm(type, value), address);
  return address;
}

Value JITCallOpBodyBuilder::call(StringRef callee, ArrayRef<JITCallArg> args,
                                 Type resultType) {
  SmallVector<Value> operands;
  for (const JITCallArg &callArg : args) {
    if (auto *operand = std::get_if<JITOperand>(&callArg))
      operands.push_back(arg(*operand));
    else
      operands.push_back(std::get<Value>(callArg));
  }

  SmallVector<Type> resultTypes;
  if (resultType)
    resultTypes.push_back(resultType);

  auto callOp = LLVM::CallOp::create(*this, TypeRange(resultTypes),
                                     SymbolRefAttr::get(getContext(), callee),
                                     ValueRange(operands));
  return resultType ? callOp->getResult(0) : Value();
}

void JITCallOpBodyBuilder::setArgAttr(JITOperand operand, StringRef name,
                                      Attribute attr) {
  unsigned index = cast<BlockArgument>(arg(operand)).getArgNumber();
  if (attr)
    wrapper.setArgAttr(index, name, attr);
  else
    wrapper.removeArgAttr(index, name);
}

void JITCallOpBodyBuilder::setWrapperAttr(StringRef name, Attribute attr) {
  wrapper->setAttr(name, attr);
}

//===----------------------------------------------------------------------===//
// JITCallOpBuilder
//===----------------------------------------------------------------------===//

JITCallOpBuilder::JITCallOpBuilder(PatternRewriter &rewriter, Location loc,
                                   StringRef wrapperName, bool sideEffectFree,
                                   ArrayRef<int64_t> batchShape)
    : rewriter(rewriter), loc(loc), moduleOp(rewriter.getInsertionBlock()
                                                 ->getParent()
                                                 ->getParentOfType<ModuleOp>()),
      wrapperName(FlatSymbolRefAttr::get(rewriter.getContext(), wrapperName)),
      sideEffectFree(sideEffectFree), batchShape(batchShape) {
  assert(moduleOp && "jit_call must be created inside a module");
}

RankedTensorType
JITCallOpBuilder::removeBatchDims(RankedTensorType type) const {
  ArrayRef<int64_t> shape = type.getShape();
  assert(shape.size() >= batchShape.size() &&
         shape.take_front(batchShape.size()) == ArrayRef(batchShape) &&
         "operand type must start with the batch shape");
  return type.clone(shape.drop_front(batchShape.size()));
}

JITOperand JITCallOpBuilder::addOperand(Operand operand,
                                        RankedTensorType type) {
  assert(!hasBody && "operands must be declared before the body");
  assert(type.hasStaticShape() && "dynamic shapes are not supported");
  assert((operand.layout.empty() ||
          (static_cast<int64_t>(operand.layout.size()) == type.getRank() &&
           isPermutationVector(operand.layout))) &&
         "layout must be a permutation of the dimensions of the operand");
  operands.push_back(std::move(operand));
  operandTypes.push_back(type);
  return JITOperand(operands.size() - 1);
}

JITOperand JITCallOpBuilder::in(Value value, ArrayRef<int64_t> layout,
                                bool batch) {
  auto type = cast<RankedTensorType>(value.getType());
  return addOperand({OperandKind::In, value, ElementsAttr(),
                     SmallVector<int64_t>(layout),
                     /*hasBatchDims=*/batch},
                    batch ? removeBatchDims(type) : type);
}

JITOperand JITCallOpBuilder::inout(Value value, ArrayRef<int64_t> layout) {
  auto type = cast<RankedTensorType>(value.getType());
  return addOperand({OperandKind::InOut, value, ElementsAttr(),
                     SmallVector<int64_t>(layout), /*hasBatchDims=*/true},
                    removeBatchDims(type));
}

JITOperand JITCallOpBuilder::out(RankedTensorType type, int64_t init,
                                 ArrayRef<int64_t> layout) {
  RankedTensorType unbatchedType = removeBatchDims(type);
  return addOperand({OperandKind::Out, Value(),
                     cast<ElementsAttr>(makeAttr(unbatchedType, init)),
                     SmallVector<int64_t>(layout), /*hasBatchDims=*/false},
                    unbatchedType);
}

void JITCallOpBuilder::body(function_ref<void(JITCallOpBodyBuilder &)> build) {
  assert(!hasBody && "the body can only be described once");
  hasBody = true;

  MLIRContext *context = rewriter.getContext();
  SmallVector<Type> argTypes(operands.size(),
                             LLVM::LLVMPointerType::get(context));
  auto wrapperType = LLVM::LLVMFunctionType::get(
      LLVM::LLVMVoidType::get(context), argTypes, /*isVarArg=*/false);

  OpBuilder detachedBuilder(context);
  newWrapper =
      LLVM::LLVMFuncOp::create(detachedBuilder, loc, wrapperName.getValue(),
                               wrapperType, LLVM::Linkage::Private);
  newWrapper->addEntryBlock(detachedBuilder);

  UnitAttr unit = rewriter.getUnitAttr();
  for (auto [i, operand] : llvm::enumerate(operands)) {
    newWrapper->setArgAttr(i, LLVM::LLVMDialect::getNoFreeAttrName(), unit);
    if (!operand.isWritten())
      newWrapper->setArgAttr(i, LLVM::LLVMDialect::getReadonlyAttrName(), unit);
    else if (operand.kind == OperandKind::Out)
      newWrapper->setArgAttr(i, LLVM::LLVMDialect::getWriteOnlyAttrName(),
                             unit);
  }

  JITCallOpBodyBuilder bodyBuilder(*newWrapper, *this);
  build(bodyBuilder);
  bodyBuilder.setInsertionPointToEnd(&newWrapper->getBody().back());
  LLVM::ReturnOp::create(bodyBuilder, ValueRange{});

  if (!bodyBuilder.specializations.empty()) {
    std::string name;
    llvm::raw_string_ostream os(name);
    os << wrapperName.getValue() << "[";
    llvm::interleave(
        bodyBuilder.specializations, os,
        [&](const auto &entry) { os << entry.first << "=" << entry.second; },
        ",");
    os << "]";
    wrapperName = FlatSymbolRefAttr::get(context, os.str());
    newWrapper->setSymName(wrapperName.getValue());
  }

  if (Operation *existing = moduleOp.lookupSymbol(wrapperName)) {
    auto wrapper = dyn_cast<LLVM::LLVMFuncOp>(existing);
    (void)wrapper;
    assert(wrapper && wrapper.getNumArguments() == operands.size() &&
           "existing wrapper has a different signature");
    newWrapper = nullptr;
  }
}

void JITCallOpBuilder::setAttr(StringRef name, Attribute attr) {
  attributes.set(name, attr);
}

void JITCallOpBuilder::insertWrapper() {
  assert(!moduleOp.lookupSymbol(wrapperName) &&
         "a function with this name was added after describing the body");

  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToStart(moduleOp.getBody());

  LLVM::LLVMFuncOp wrapper = newWrapper.release();
  rewriter.insert(wrapper);

  rewriter.setInsertionPointToStart(moduleOp.getBody());
  wrapper.walk([&](LLVM::CallOp call) {
    std::optional<StringRef> callee = call.getCallee();
    if (!callee)
      return;

    LLVM::LLVMFunctionType calleeType = call.getCalleeFunctionType();
    if (Operation *existing = moduleOp.lookupSymbol(*callee)) {
      auto function = dyn_cast<LLVM::LLVMFuncOp>(existing);
      (void)function;
      assert(function && function.getFunctionType() == calleeType &&
             "callee is already declared with a different signature");
      return;
    }
    LLVM::LLVMFuncOp::create(rewriter, call.getLoc(), *callee, calleeType,
                             LLVM::Linkage::External);
  });
}

SmallVector<Value> JITCallOpBuilder::createCall(ValueRange inputs) {
  MLIRContext *context = rewriter.getContext();

  SmallVector<int64_t> writtenOperands;
  SmallVector<Type> resultTypes;
  for (auto [i, operand] : llvm::enumerate(operands)) {
    if (!operand.isWritten())
      continue;
    writtenOperands.push_back(i);
    resultTypes.push_back(operandTypes[i]);
  }

  SmallVector<Attribute> aliases;
  for (auto [i, operandIndex] : llvm::enumerate(writtenOperands)) {
    // the output of a call with a single result is not a tuple
    SmallVector<int64_t> outputTupleIndices;
    if (writtenOperands.size() > 1)
      outputTupleIndices.push_back(i);
    aliases.push_back(stablehlo::OutputOperandAliasAttr::get(
        context, outputTupleIndices, operandIndex,
        /*operandTupleIndices=*/ArrayRef<int64_t>{}));
  }

  ArrayAttr operandLayouts;
  if (llvm::any_of(operands, [](const Operand &operand) {
        return !operand.layout.empty();
      })) {
    SmallVector<Attribute> layouts;
    for (auto [operand, type] : llvm::zip_equal(operands, operandTypes)) {
      SmallVector<int64_t> layout = operand.layout;
      if (layout.empty())
        layout = llvm::to_vector(
            llvm::reverse(llvm::seq<int64_t>(0, type.getRank())));
      layouts.push_back(rewriter.getIndexTensorAttr(layout));
    }
    operandLayouts = rewriter.getArrayAttr(layouts);
  }

  auto call = enzymexla::JITCallOp::create(
      rewriter, loc, TypeRange(resultTypes), wrapperName, inputs,
      rewriter.getStringAttr(""),
      /*operand_layouts=*/operandLayouts,
      /*arg_attrs=*/nullptr,
      /*res_attrs=*/nullptr,
      /*output_operand_aliases=*/rewriter.getArrayAttr(aliases),
      /*xla_side_effect_free=*/
      sideEffectFree ? rewriter.getUnitAttr() : UnitAttr());
  for (NamedAttribute attr : attributes)
    call->setAttr(attr.getName(), attr.getValue());
  return llvm::to_vector_of<Value>(call->getResults());
}

SmallVector<Value> JITCallOpBuilder::createBatchedCall() {
  // `enzyme.batch` needs a function working on a single batch element, and
  // batches all of its arguments
  SmallVector<Value> batchedInputs;
  SmallVector<Type> argTypes;
  for (auto [operand, type] : llvm::zip_equal(operands, operandTypes)) {
    Value input = operand.value;
    if (!input)
      continue;
    if (!operand.hasBatchDims) {
      SmallVector<int64_t> shape(batchShape);
      llvm::append_range(shape, type.getShape());
      input = stablehlo::BroadcastInDimOp::create(
          rewriter, loc, type.clone(shape), input,
          rewriter.getDenseI64ArrayAttr(llvm::to_vector(llvm::seq<int64_t>(
              batchShape.size(), batchShape.size() + type.getRank()))));
    }
    batchedInputs.push_back(input);
    argTypes.push_back(type);
  }

  SmallVector<Type> resultTypes, batchedResultTypes;
  for (auto [operand, type] : llvm::zip_equal(operands, operandTypes)) {
    if (!operand.isWritten())
      continue;
    SmallVector<int64_t> shape(batchShape);
    llvm::append_range(shape, type.getShape());
    resultTypes.push_back(type);
    batchedResultTypes.push_back(type.clone(shape));
  }

  // inlining leaves the insertion point at the erased `enzyme.batch`
  OpBuilder::InsertionGuard guard(rewriter);

  func::FuncOp function;
  {
    OpBuilder::InsertionGuard functionGuard(rewriter);
    rewriter.setInsertionPointToStart(moduleOp.getBody());
    function = func::FuncOp::create(
        rewriter, loc, (wrapperName.getValue() + "_unbatched").str(),
        rewriter.getFunctionType(argTypes, resultTypes));
    function.setPrivate();
    Block *entry = function.addEntryBlock();
    rewriter.setInsertionPointToStart(entry);

    SmallVector<Value> inputs;
    unsigned argIndex = 0;
    for (const Operand &operand : operands) {
      if (operand.value)
        inputs.push_back(entry->getArgument(argIndex++));
      else
        inputs.push_back(
            stablehlo::ConstantOp::create(rewriter, loc, operand.contents));
    }
    func::ReturnOp::create(rewriter, loc, createCall(inputs));
  }

  auto batchOp = enzyme::BatchOp::create(
      rewriter, loc, TypeRange(batchedResultTypes),
      FlatSymbolRefAttr::get(function.getNameAttr()), ValueRange(batchedInputs),
      rewriter.getDenseI64ArrayAttr(batchShape));
  if (batchedResultTypes.empty()) {
    batchutils::batchOperationInline(
        rewriter, batchOp, cast<FunctionOpInterface>(function.getOperation()));
    return {};
  }

  // inlining replaces the uses of the results without returning the new values,
  // which are then read from the operands of this op
  auto resultUser = UnrealizedConversionCastOp::create(
      rewriter, loc, TypeRange(batchedResultTypes), batchOp->getResults());
  batchutils::batchOperationInline(
      rewriter, batchOp, cast<FunctionOpInterface>(function.getOperation()));
  SmallVector<Value> results =
      llvm::to_vector_of<Value>(resultUser->getOperands());
  rewriter.eraseOp(resultUser);
  return results;
}

SmallVector<Value> JITCallOpBuilder::create() {
  assert(hasBody && "the body must be described before creating the call");
  assert(!isCreated && "the call can only be created once");
  isCreated = true;

  // the `jit_call` looks up its callee, so the wrapper has to be inserted first
  if (newWrapper)
    insertWrapper();

  if (!batchShape.empty())
    return createBatchedCall();

  SmallVector<Value> inputs;
  for (const Operand &operand : operands) {
    if (operand.value)
      inputs.push_back(operand.value);
    else
      inputs.push_back(
          stablehlo::ConstantOp::create(rewriter, loc, operand.contents));
  }
  return createCall(inputs);
}

SmallVector<Value> JITCallOpBuilder::create(ArrayRef<JITOperand> requested) {
  SmallVector<Value> results = create();

  SmallVector<Value> requestedResults;
  for (JITOperand operand : requested) {
    assert(operand.index && *operand.index < operands.size() &&
           operands[*operand.index].isWritten() &&
           "only inout and out operands have a result");
    unsigned resultIndex = llvm::count_if(
        ArrayRef(operands).take_front(*operand.index),
        [](const Operand &previous) { return previous.isWritten(); });
    requestedResults.push_back(results[resultIndex]);
  }
  return requestedResults;
}
