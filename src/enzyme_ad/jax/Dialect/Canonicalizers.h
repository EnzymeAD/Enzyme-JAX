#pragma once

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/PatternMatch.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir {
namespace enzymexla {

/// Verifies the entries of `outputOperandAliases`, and that they give every
/// result of `op` an aliased operand unless `allowUnaliasedResults` is set.
inline LogicalResult
verifyResultsAliasOperands(Operation *op, ArrayAttr outputOperandAliases,
                           unsigned numInputs,
                           bool allowUnaliasedResults = false) {
  unsigned numResults = op->getNumResults();
  if (numResults == 0)
    return success();
  SmallVector<bool> aliased(numResults, false);
  for (auto attr : outputOperandAliases) {
    auto alias = dyn_cast<stablehlo::OutputOperandAliasAttr>(attr);
    if (!alias)
      return op->emitOpError("output_operand_aliases must contain "
                             "#stablehlo.output_operand_alias attributes");
    if (!alias.getOperandTupleIndices().empty())
      return op->emitOpError() << "operand tuple indices are not supported in "
                                  "output_operand_aliases";
    if (alias.getOperandIndex() < 0 ||
        alias.getOperandIndex() >= (int64_t)numInputs)
      return op->emitOpError("output_operand_alias refers to operand ")
             << alias.getOperandIndex() << ", but there are only " << numInputs
             << " inputs";
    auto outIdxs = alias.getOutputTupleIndices();
    if (numResults == 1 ? !outIdxs.empty() : outIdxs.size() != 1)
      return op->emitOpError("output_operand_alias must index the result "
                             "with `output_tuple_indices = [<result>]` "
                             "(empty only for a single result)");
    int64_t idx = numResults == 1 ? 0 : outIdxs[0];
    if (idx < 0 || idx >= (int64_t)numResults)
      return op->emitOpError("output_operand_alias refers to result ")
             << idx << ", but there are only " << numResults << " results";
    if (allowUnaliasedResults && aliased[idx])
      return op->emitOpError("result #")
             << idx << " aliases more than one operand";
    aliased[idx] = true;
  }
  if (allowUnaliasedResults)
    return success();
  for (unsigned i = 0; i < numResults; i++)
    if (!aliased[i])
      return op->emitOpError("result #")
             << i << " has no matching operand in output_operand_aliases";
  return success();
}

/// Returns, for each of the `numResults` results of an op with the verified
/// `outputOperandAliases`, the index of the input it aliases, or -1 if it
/// aliases none.
inline SmallVector<int64_t>
getAliasedInputIndices(ArrayAttr outputOperandAliases, unsigned numResults) {
  SmallVector<int64_t> indices(numResults, -1);
  if (numResults == 0)
    return indices;
  for (auto alias :
       outputOperandAliases.getAsRange<stablehlo::OutputOperandAliasAttr>()) {
    ArrayRef<int64_t> outIdxs = alias.getOutputTupleIndices();
    indices[outIdxs.empty() ? 0 : outIdxs[0]] = alias.getOperandIndex();
  }
  return indices;
}

/// Returns, for each input of `call`, the index of the callee argument it is
/// passed as, or -1 for token inputs, which only order the call and have no
/// callee argument.
template <typename OpTy>
static SmallVector<int64_t> getCalleeArgIndices(OpTy call) {
  SmallVector<int64_t> indices;
  int64_t next = 0;
  for (Value input : call.getInputs())
    indices.push_back(isa<stablehlo::TokenType>(input.getType()) ? -1 : next++);
  return indices;
}

/// Replace cast(subindex(x, InterimType), FinalType) with subindex(x,
/// FinalType)
template <typename OpTy>
class ReadOnlyArg final : public OpRewritePattern<OpTy> {
public:
  using OpRewritePattern<OpTy>::OpRewritePattern;

  OpTy create(PatternRewriter &rewriter, OpTy launchOp, ArrayRef<Type> resTys,
              ArrayAttr outputAliases) const;

  // Whether each operand of `launchOp` is never written by it.
  BitVector getReadOnlyOperands(OpTy launchOp) const {
    SymbolTableCollection symbolTable;
    symbolTable.getSymbolTable(
        ((Operation *)launchOp)->getParentOfType<ModuleOp>());
    auto fn = cast<FunctionOpInterface>(
        symbolTable.lookupNearestSymbolFrom(launchOp, launchOp.getFnAttr()));
    BitVector readonly(launchOp.getInputs().size(), false);
    SmallVector<int64_t> argIndices = getCalleeArgIndices(launchOp);
    for (unsigned i = 0, e = readonly.size(); i < e; ++i) {
      // Tokens are threaded through the call and so are never read only.
      if (argIndices[i] < 0)
        continue;
      unsigned arg = argIndices[i];
      readonly[i] =
          fn.front().getArgument(arg).use_empty() ||
          fn.getArgAttr(arg, LLVM::LLVMDialect::getReadonlyAttrName()) ||
          fn.getArgAttr(arg, LLVM::LLVMDialect::getReadnoneAttrName());
    }
    return readonly;
  }

  LogicalResult matchAndRewrite(OpTy launchOp,
                                PatternRewriter &rewriter) const override {
    BitVector readonly = getReadOnlyOperands(launchOp);

    SmallVector<int64_t> aliasedInputs = getAliasedInputIndices(
        launchOp.getOutputOperandAliases(), launchOp.getNumResults());
    // A result aliasing an input which is never written is that input.
    auto isInput = [&](int64_t input) { return input >= 0 && readonly[input]; };
    size_t outputs = llvm::count_if(
        aliasedInputs, [&](int64_t input) { return !isInput(input); });
    if (outputs == launchOp.getNumResults())
      return failure();

    SmallVector<Attribute> outputAliases;
    SmallVector<unsigned> keptResults;
    SmallVector<Type> resTys;
    for (auto [idx, input] : llvm::enumerate(aliasedInputs)) {
      if (isInput(input))
        continue;
      if (input >= 0) {
        assert(launchOp.getInputs()[input].getType() ==
               launchOp.getResultTypes()[idx]);
        SmallVector<int64_t> outputIndices;
        if (outputs != 1)
          outputIndices.push_back(resTys.size());
        outputAliases.push_back(stablehlo::OutputOperandAliasAttr::get(
            launchOp->getContext(), outputIndices, input, {}));
      }
      keptResults.push_back(idx);
      resTys.push_back(launchOp.getResultTypes()[idx]);
    }

    auto newOp = create(rewriter, launchOp, resTys,
                        ArrayAttr::get(launchOp->getContext(), outputAliases));
    for (StringRef name : {"result_layouts", "result_attrs", "res_attrs"}) {
      auto attrs = launchOp->template getAttrOfType<ArrayAttr>(name);
      if (!attrs || attrs.size() != launchOp.getNumResults())
        continue;
      newOp->setAttr(name, rewriter.getArrayAttr(llvm::map_to_vector(
                               keptResults, [&](unsigned idx) -> Attribute {
                                 return attrs[idx];
                               })));
    }

    SmallVector<Value> replacements;
    size_t out_idx = 0;
    for (int64_t input : aliasedInputs)
      replacements.push_back(isInput(input)
                                 ? Value(launchOp.getInputs()[input])
                                 : Value(newOp.getResult(out_idx++)));
    rewriter.replaceOp(launchOp, replacements);
    return success();
  }
};

template <typename T>
static std::optional<SmallVector<T>> getSymbolUsers(FunctionOpInterface fn,
                                                    Operation *op) {
  SmallVector<T> users;
  SmallVector<Region *, 1> todo;
  for (auto &reg : op->getRegions())
    todo.push_back(&reg);
  while (!todo.empty()) {
    for (Operation &op : todo.pop_back_val()->getOps()) {
      if (auto elem = dyn_cast<CallOpInterface>(&op)) {
        auto callable = elem.getCallableForCallee();
        if (auto sym = callable.dyn_cast<SymbolRefAttr>()) {

          if (sym == FlatSymbolRefAttr::get(op.getContext(), fn.getName())) {
            if (auto ET = dyn_cast<T>(&op)) {
              users.push_back(ET);
              continue;
            }
            return {};
          } else {
            continue;
          }
        }
        return {};
      }
      // jitcall and kernelcall ops are only allowed in stablehlo-compatible
      // func ops
      if (isa<LLVM::LLVMFuncOp>(&op))
        continue;
      if (op.hasTrait<OpTrait::SymbolTable>())
        continue;
      for (auto &reg : op.getRegions())
        todo.push_back(&reg);
    }
  }
  return std::move(users);
}

template <typename OpTy>
class ReadNoneArg final : public OpRewritePattern<OpTy> {
public:
  using OpRewritePattern<OpTy>::OpRewritePattern;

  void updateOperandSegmentSizes(OpTy call, int32_t numLiveOperands,
                                 PatternRewriter &rewriter) const;

  // The name of the attribute of `call` holding one dictionary per input.
  StringAttr getInputAttrsName(OpTy call) const {
    return call.getArgAttrsAttrName();
  }

  // Erases the inputs `deadArgs` of `call`, which no result is read from.
  void eraseInputs(OpTy call, const BitVector &deadArgs,
                   PatternRewriter &rewriter) const {
    BitVector nonLiveCallOperands(call.getNumOperands(), false);
    for (int index : deadArgs.set_bits())
      nonLiveCallOperands.set(call.getInputs().getBeginOperandIndex() + index);

    int32_t numLiveOperands = 0;
    for (int32_t idx = call.getInputs().getBeginOperandIndex();
         idx < nonLiveCallOperands.size(); idx++) {
      if (nonLiveCallOperands[idx])
        continue;
      numLiveOperands++;
    }

    SmallVector<Attribute> outputAliases;
    auto operand_aliases = call.getOutputOperandAliases();

    for (auto alias_attr : operand_aliases) {
      auto alias = cast<stablehlo::OutputOperandAliasAttr>(alias_attr);
      auto operandIndex = alias.getOperandIndex();
      size_t nextIndex = operandIndex;
      for (int index : deadArgs.set_bits()) {
        if (index <= operandIndex)
          nextIndex--;
      }
      outputAliases.push_back(stablehlo::OutputOperandAliasAttr::get(
          call->getContext(), alias.getOutputTupleIndices(), nextIndex,
          alias.getOperandTupleIndices()));
    }

    rewriter.modifyOpInPlace(call, [&]() {
      call->eraseOperands(nonLiveCallOperands);
      updateOperandSegmentSizes(call, numLiveOperands, rewriter);
      auto filterLive = [&](ArrayAttr attrs) -> ArrayAttr {
        if (!attrs || attrs.size() != deadArgs.size())
          return attrs;
        SmallVector<Attribute> live;
        for (auto [i, a] : llvm::enumerate(attrs))
          if (!deadArgs[i])
            live.push_back(a);
        return ArrayAttr::get(call->getContext(), live);
      };
      if (auto layouts =
              dyn_cast_or_null<ArrayAttr>(call.getOperandLayoutsAttr()))
        call.setOperandLayoutsAttr(filterLive(layouts));
      StringAttr inputAttrsName = getInputAttrsName(call);
      if (auto inputAttrs =
              call->template getAttrOfType<ArrayAttr>(inputAttrsName))
        call->setAttr(inputAttrsName, filterLive(inputAttrs));
      call.setOutputOperandAliasesAttr(
          ArrayAttr::get(call->getContext(), outputAliases));
    });
  }

  // The input index of each callee argument of `call`, skipping token inputs.
  static SmallVector<int64_t> getInputIndicesOfArgs(OpTy call) {
    SmallVector<int64_t> inputs;
    for (auto [i, arg] : llvm::enumerate(getCalleeArgIndices(call)))
      if (arg >= 0)
        inputs.push_back(i);
    return inputs;
  }

  // The number of callee arguments of `call` which are buffers of results.
  static unsigned getNumResultArgs(OpTy call) {
    SmallVector<int64_t> aliasedInputs = getAliasedInputIndices(
        call.getOutputOperandAliases(), call.getNumResults());
    return llvm::count_if(
        llvm::zip_equal(aliasedInputs, call.getResultTypes()), [](auto it) {
          auto [input, type] = it;
          return input < 0 && !isa<stablehlo::TokenType>(type);
        });
  }

  LogicalResult matchAndRewrite(OpTy launchOp,
                                PatternRewriter &rewriter) const override {
    SymbolTableCollection symbolTable;
    auto mod = ((Operation *)launchOp)->getParentOfType<ModuleOp>();
    symbolTable.getSymbolTable(mod);
    auto fn = cast<FunctionOpInterface>(
        symbolTable.lookupNearestSymbolFrom(launchOp, launchOp.getFnAttr()));

    // Early error if no arg is read none
    {
      bool potentialReadNone = false;
      for (auto arg : fn.front().getArguments()) {
        bool readnone = arg.use_empty();
        if (!readnone)
          continue;
        potentialReadNone = true;
        break;
      }
      if (!potentialReadNone)
        return failure();
    }

    // Do it first on the current launch to avoid costly collection of all
    // symbol users if already we can early prove there are no changes.
    {
      SmallVector<int64_t> inputOfArg = getInputIndicesOfArgs(launchOp);
      if (inputOfArg.size() + getNumResultArgs(launchOp) !=
          fn.front().getNumArguments())
        return failure();
      bool potentialChanged = false;
      for (auto arg : fn.front().getArguments().take_front(inputOfArg.size())) {
        auto operandIndex = inputOfArg[arg.getArgNumber()];
        bool readnone = arg.use_empty();
        if (!readnone)
          continue;

        auto operand_aliases = launchOp.getOutputOperandAliases();
        for (auto alias_attr : operand_aliases) {
          auto alias = cast<stablehlo::OutputOperandAliasAttr>(alias_attr);
          auto aliasOperandIndex = alias.getOperandIndex();
          if (aliasOperandIndex == operandIndex) {
            goto notlegal0;
          }
        }
        potentialChanged = true;
        break;
      notlegal0:;
      }
      if (!potentialChanged)
        return failure();
    }

    bool changed = false;

    SmallVector<OpTy> calls;
    auto use_opt = getSymbolUsers<OpTy>(fn, mod);
    if (!use_opt)
      return failure();
    calls = std::move(*use_opt);
    // For each call, the input index of every callee argument.
    SmallVector<SmallVector<int64_t>> inputOfArgPerCall;
    for (auto launchOp : calls) {
      inputOfArgPerCall.push_back(getInputIndicesOfArgs(launchOp));
      // The calls must agree on which arguments are the buffers of inputs.
      if (inputOfArgPerCall.back().size() != inputOfArgPerCall.front().size() ||
          inputOfArgPerCall.back().size() + getNumResultArgs(launchOp) !=
              fn.front().getNumArguments())
        return failure();
    }

    BitVector deadArgs(fn.front().getNumArguments(), false);
    for (auto arg : fn.front().getArguments().take_front(
             inputOfArgPerCall.front().size())) {
      auto operandIndex = arg.getArgNumber();
      bool readnone = arg.use_empty();
      if (!readnone)
        continue;

      for (auto [call, inputOfArg] : llvm::zip(calls, inputOfArgPerCall)) {
        auto operand_aliases = call.getOutputOperandAliases();
        for (auto alias_attr : operand_aliases) {
          auto alias = cast<stablehlo::OutputOperandAliasAttr>(alias_attr);
          auto aliasOperandIndex = alias.getOperandIndex();
          if (aliasOperandIndex == inputOfArg[operandIndex]) {
            goto notlegal;
          }
        }
      }
      changed = true;
      deadArgs[operandIndex] = true;
    notlegal:;
    }

    if (!changed)
      return failure();

    rewriter.modifyOpInPlace(fn, [&]() {
      // fn.eraseArguments(deadArgs);
      if (auto T = dyn_cast<LLVM::LLVMFunctionType>(fn.getFunctionType())) {
        SmallVector<Type> argStorage;
        mlir::filterTypesOut(fn.getArgumentTypes(), deadArgs, argStorage);
        auto fty2 = LLVM::LLVMFunctionType::get(T.getReturnType(), argStorage,
                                                T.getVarArg());
        mlir::function_interface_impl::eraseFunctionArguments(fn, deadArgs,
                                                              fty2);
      } else {
        (void)fn.eraseArguments(deadArgs);
      }
    });

    for (auto [call, inputOfArg] : llvm::zip(calls, inputOfArgPerCall)) {
      BitVector deadInputs(call.getInputs().size(), false);
      for (int arg : deadArgs.set_bits())
        deadInputs.set(inputOfArg[arg]);
      eraseInputs(call, deadInputs, rewriter);
    }
    return success();
  }
};

} // namespace enzymexla
} // namespace mlir
