#include "src/enzyme_ad/jax/Passes/JITCallOrdering.h"

#include "Enzyme/MLIR/Dialect/Ops.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Transforms/Mem2Reg.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/MapVector.h"

using namespace llvm;
using namespace mlir;

enzymexla::JITCallOp createTokenThreadedJITCall(OpBuilder &builder,
                                                enzymexla::JITCallOp call,
                                                Value token) {
  SmallVector<Value> operands(call.getOperands());
  SmallVector<Type> resultTypes(call.getResultTypes());
  operands.push_back(token);
  resultTypes.push_back(token.getType());

  // A single result is aliased with empty output_tuple_indices; once the
  // token is appended it must be named by its index.
  SmallVector<Attribute> aliases;
  for (Attribute attr : call.getOutputOperandAliases()) {
    auto alias = cast<stablehlo::OutputOperandAliasAttr>(attr);
    if (call.getNumResults() == 1 && alias.getOutputTupleIndices().empty())
      alias = stablehlo::OutputOperandAliasAttr::get(
          builder.getContext(), {0}, alias.getOperandIndex(),
          alias.getOperandTupleIndices());
    aliases.push_back(alias);
  }

  SmallVector<int64_t> tokenResultIndices;
  if (resultTypes.size() != 1)
    tokenResultIndices.push_back(call.getNumResults());
  aliases.push_back(stablehlo::OutputOperandAliasAttr::get(
      builder.getContext(), tokenResultIndices, call.getNumOperands(),
      /*operandTupleIndices=*/{}));

  auto appendAttribute = [&](ArrayAttr attrs, Attribute attr) -> ArrayAttr {
    if (!attrs)
      return nullptr;
    SmallVector<Attribute> extended(attrs.getValue());
    extended.push_back(attr);
    return builder.getArrayAttr(extended);
  };

  Attribute operandLayouts = call.getOperandLayoutsAttr();
  if (operandLayouts)
    operandLayouts = appendAttribute(cast<ArrayAttr>(operandLayouts),
                                     builder.getIndexTensorAttr({}));

  return enzymexla::JITCallOp::create(
      builder, call.getLoc(), resultTypes, call.getFnAttr(), operands,
      call.getBackendConfigAttr(), operandLayouts,
      appendAttribute(call.getArgAttrsAttr(), builder.getDictionaryAttr({})),
      appendAttribute(call.getResAttrsAttr(), builder.getDictionaryAttr({})),
      builder.getArrayAttr(aliases), call.getXlaSideEffectFreeAttr());
}

enzymexla::CallOrderedOp wrapInCallOrdered(OpBuilder &builder,
                                           enzymexla::JITCallOp call) {
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPoint(call);
  auto ordered = enzymexla::CallOrderedOp::create(builder, call.getLoc(),
                                                  call.getResultTypes());

  auto tokenType = stablehlo::TokenType::get(builder.getContext());
  Block *body =
      builder.createBlock(&ordered.getBody(), {}, {tokenType}, {call.getLoc()});
  auto newCall =
      createTokenThreadedJITCall(builder, call, body->getArgument(0));
  enzymexla::CallOrderedYieldOp::create(builder, call.getLoc(),
                                        newCall.getResults().back(),
                                        newCall.getResults().drop_back());

  call->replaceAllUsesWith(ordered);
  call->erase();
  return ordered;
}

LogicalResult lowerCallOrderedOps(ArrayRef<enzymexla::CallOrderedOp> ops) {
  if (ops.empty())
    return success();

  IRRewriter rewriter(ops.front()->getContext());
  auto tokenType = stablehlo::TokenType::get(rewriter.getContext());
  auto slotType = enzyme::GradientType::get(rewriter.getContext(), tokenType);

  // One slot per function holds the token of the last call_ordered run.
  llvm::MapVector<Operation *, enzyme::InitOp> funcToSlot;
  for (enzymexla::CallOrderedOp ordered : ops) {
    auto func = ordered->getParentOfType<FunctionOpInterface>();
    if (!func)
      return ordered.emitError("call_ordered is not in a function");

    enzyme::InitOp &slot = funcToSlot[func];
    if (!slot) {
      rewriter.setInsertionPointToStart(&func.getFunctionBody().front());
      slot = enzyme::InitOp::create(rewriter, func.getLoc(), slotType);
    }

    rewriter.setInsertionPoint(ordered);
    auto token =
        enzyme::GetOp::create(rewriter, ordered.getLoc(), tokenType, slot);

    auto yield = ordered.getYield();
    rewriter.inlineBlockBefore(ordered.getBodyBlock(), ordered,
                               ValueRange{token});
    rewriter.setInsertionPoint(ordered);
    enzyme::SetOp::create(rewriter, ordered.getLoc(), slot, yield.getToken());
    rewriter.replaceOp(ordered, yield.getResults());
    rewriter.eraseOp(yield);
  }

  SmallVector<PromotableAllocationOpInterface> allocators;
  for (auto &entry : funcToSlot)
    allocators.push_back(
        cast<PromotableAllocationOpInterface>(entry.second.getOperation()));

  DataLayout dataLayout = DataLayout::closest(allocators.front());
  DominanceInfo dominance;
  if (failed(
          tryToPromoteMemorySlots(allocators, rewriter, dataLayout, dominance)))
    return funcToSlot.begin()->first->emitError(
        "failed to promote call_ordered token slots");

  return success();
}
