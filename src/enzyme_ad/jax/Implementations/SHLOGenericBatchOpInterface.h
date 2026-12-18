#pragma once

#include "Enzyme/MLIR/Dialect/Ops.h"
#include "Enzyme/MLIR/Implementations/CoreDialectsAutoDiffImplementations.h"
#include "Enzyme/MLIR/Interfaces/AutoDiffOpInterface.h"
#include "Enzyme/MLIR/Interfaces/GradientUtils.h"
#include "Enzyme/MLIR/Interfaces/GradientUtilsReverse.h"
#include "Enzyme/MLIR/Passes/EnzymeBatchPass.h"
#include "Enzyme/MLIR/Passes/RemovalUtils.h"

#include "Dialect/Ops.h"
#include "stablehlo/dialect/StablehloOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/SymbolTable.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Operation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/LogicalResult.h"

using namespace mlir;
using namespace mlir::enzyme;
using namespace mlir::stablehlo;

namespace details {

static Value makeIntegerConstant(Location loc, OpBuilder &builder, Type type,
                                 int64_t val) {
  auto unrankedTensorType = RankedTensorType::get({}, type);
  return ConstantOp::create(
             builder, loc, unrankedTensorType,
             SplatElementsAttr::get(
                 unrankedTensorType,
                 ArrayRef<Attribute>(IntegerAttr::get(type, val))))
      .getResult();
}

static Value makeI64Constant(Location loc, OpBuilder &builder, int64_t val) {
  return makeIntegerConstant(loc, builder, builder.getI64Type(), val);
}

} // namespace details

inline mlir::TensorType applyBatchSizes(mlir::Type Ty,
                                        llvm::ArrayRef<int64_t> batchSizes) {
  auto T = cast<TensorType>(Ty);
  SmallVector<int64_t> shape(batchSizes.begin(), batchSizes.end());
  shape.append(T.getShape().begin(), T.getShape().end());
  auto T2 = T.clone(shape);
  return T2;
}

// Returns true if `batched` provably holds the same value in every batch
// element.
inline bool isBatchInvariant(Value batched, ArrayRef<int64_t> batchSizes) {
  SplatElementsAttr splat;
  if (matchPattern(batched, m_Constant(&splat)))
    return true;

  Operation *def = batched.getDefiningOp();
  if (def && def->hasTrait<OpTrait::Elementwise>() &&
      def->getNumResults() == 1 && isMemoryEffectFree(def))
    return llvm::all_of(def->getOperands(), [&](Value operand) {
      return isBatchInvariant(operand, batchSizes);
    });

  auto bcast = dyn_cast_or_null<stablehlo::BroadcastInDimOp>(def);
  if (!bcast)
    return false;

  // `broadcast_dimensions` maps operand dimensions onto result dimensions. If
  // no batch dimension is mapped onto, every batch dimension is an expanded
  // (broadcast) dimension and the value does not vary across the batch.
  for (int64_t dim : bcast.getBroadcastDimensions())
    if (dim < (int64_t)batchSizes.size())
      return false;
  return true;
}

// Returns the first element along the batch dimensions of `batched`, as a
// value of type `ty`. This is the value held by every batch element if
// `batched` is batch invariant.
inline Value getFirstBatchElement(OpBuilder &builder, Location loc,
                                  Value batched, RankedTensorType ty,
                                  ArrayRef<int64_t> batchSizes) {
  SmallVector<int64_t> starts(batchSizes.size() + ty.getRank(), 0);
  SmallVector<int64_t> limits(batchSizes.size(), 1);
  llvm::append_range(limits, ty.getShape());
  SmallVector<int64_t> strides(starts.size(), 1);
  auto slice = stablehlo::SliceOp::create(builder, loc, batched, starts, limits,
                                          strides);
  return stablehlo::ReshapeOp::create(builder, loc, ty, slice);
}

inline void getAllReferences(SmallVector<Value> &refs, Operation *op,
                             Region *ref) {
  for (auto operand : op->getOperands()) {
    if (operand.getParentRegion()->isAncestor(ref))
      refs.push_back(operand);
  }

  for (auto &reg : op->getRegions()) {
    for (auto &childOp : reg.getOps()) {
      getAllReferences(refs, &childOp, ref);
    }
  }
}

inline void batchCloneBlock(Block *srcBlock, Block *destBlock,
                            IRMapping &mapper, ArrayRef<int64_t> batchSizes) {
  for (auto arg : srcBlock->getArguments()) {
    auto batched = destBlock->addArgument(
        applyBatchSizes(arg.getType(), batchSizes), arg.getLoc());
    mapper.map(arg, batched);
  }

  OpBuilder builder(destBlock, destBlock->end());

  std::map<enzyme::batchutils::BatchCacheKey, FunctionOpInterface>
      batchedFunctionCache;
  enzyme::batchutils::batchCloneBlock(builder, srcBlock, mapper, batchSizes,
                                      batchedFunctionCache, false);
}

// Clones the operations of `src` (including its terminator) into the end of
// `dest` with batching applied. Block arguments of `src` must already be
// mapped in `mapper`.
inline void batchCloneOps(Block *src, Block *dest, IRMapping &mapper,
                          ArrayRef<int64_t> batchSizes) {
  OpBuilder builder(dest, dest->end());
  std::map<enzyme::batchutils::BatchCacheKey, FunctionOpInterface>
      batchedFunctionCache;
  enzyme::batchutils::batchCloneBlock(builder, src, mapper, batchSizes,
                                      batchedFunctionCache, false);
}

// Broadcasts a per-batch-element predicate (shape `batchSizes`) to the shape
// of `target` (shape `batchSizes ++ elementShape`).
inline Value broadcastBatchPred(OpBuilder &builder, Location loc, Value pred,
                                Type target, size_t nbatch) {
  auto tt = cast<RankedTensorType>(target);
  auto predTy = RankedTensorType::get(tt.getShape(), builder.getI1Type());
  if (pred.getType() == predTy)
    return pred;
  SmallVector<int64_t> dims(nbatch);
  for (size_t i = 0; i < nbatch; i++)
    dims[i] = i;
  return stablehlo::BroadcastInDimOp::create(
      builder, loc, predTy, pred, builder.getDenseI64ArrayAttr(dims));
}

struct ScopedActiveMask {
  static Value &current() {
    static thread_local Value mask;
    return mask;
  }
  Value prev;
  explicit ScopedActiveMask(Value next) : prev(current()) { current() = next; }
  ~ScopedActiveMask() { current() = prev; }
  ScopedActiveMask(const ScopedActiveMask &) = delete;
  ScopedActiveMask &operator=(const ScopedActiveMask &) = delete;
};

inline Value getActiveMask(Block *insertBlock, ArrayRef<int64_t> batchSizes) {
  Value m = ScopedActiveMask::current();
  if (!m)
    return {};
  Region *r = m.getParentRegion();
  if (!r || !insertBlock || !r->isAncestor(insertBlock->getParent()))
    return {};
  auto tt = dyn_cast<RankedTensorType>(m.getType());
  if (!tt || !tt.getElementType().isInteger(1) || tt.getShape() != batchSizes)
    return {};
  return m;
}

inline FunctionOpInterface lookupBatchCallTarget(Operation *op) {
  if (auto callOp = dyn_cast<func::CallOp>(op))
    return SymbolTable::lookupNearestSymbolFrom<FunctionOpInterface>(
        op, callOp.getCalleeAttr());
  if (auto batchOp = dyn_cast<enzyme::BatchOp>(op))
    return SymbolTable::lookupNearestSymbolFrom<FunctionOpInterface>(
        op, batchOp.getFnAttr());
  if (auto fwdOp = dyn_cast<enzyme::ForwardDiffOp>(op))
    return SymbolTable::lookupNearestSymbolFrom<FunctionOpInterface>(
        op, fwdOp.getFnAttr());
  if (auto revOp = dyn_cast<enzyme::AutoDiffOp>(op))
    return SymbolTable::lookupNearestSymbolFrom<FunctionOpInterface>(
        op, revOp.getFnAttr());
  return nullptr;
}

inline bool functionContainsWhile(FunctionOpInterface callee,
                                  SmallPtrSetImpl<Operation *> &visited) {
  if (!callee || callee.isExternal())
    return false;
  if (!visited.insert(callee.getOperation()).second)
    return false;
  bool found = false;
  callee.getFunctionBody().walk([&](Operation *child) {
    if (isa<stablehlo::WhileOp>(child)) {
      found = true;
      return WalkResult::interrupt();
    }
    if (auto nested = lookupBatchCallTarget(child)) {
      if (functionContainsWhile(nested, visited)) {
        found = true;
        return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });
  return found;
}

inline bool calleeContainsWhile(Operation *op) {
  SmallPtrSet<Operation *, 16> visited;
  bool found = false;
  op->walk([&](Operation *child) {
    if (auto callee = lookupBatchCallTarget(child)) {
      if (functionContainsWhile(callee, visited)) {
        found = true;
        return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });
  return found;
}

// Conservative purity check that sees through call-like ops (`func.call`,
// `enzyme.batch`, `enzyme.fwddiff`, `enzyme.autodiff`), `enzyme.transpose`,
// and region-bearing StableHLO / Enzyme diff ops inside `stablehlo.if` /
// `stablehlo.while` bodies.
inline bool isBatchablePure(Operation *op,
                            SmallPtrSetImpl<Operation *> &visited) {
  if (auto callee = lookupBatchCallTarget(op)) {
    if (callee.isExternal()) {
      if (auto memEff =
              callee->getAttrOfType<ArrayAttr>("enzymexla.memory_effects"))
        return memEff.empty();
      return false;
    }
    if (!visited.insert(callee.getOperation()).second)
      return true;
    for (Block &block : callee.getFunctionBody()) {
      for (Operation &inner : block) {
        if (!isBatchablePure(&inner, visited))
          return false;
      }
    }
    return true;
  }
  if (isa<enzyme::TransposeOp>(op))
    return true;
  if (isa<stablehlo::IfOp, stablehlo::WhileOp, stablehlo::ReduceOp,
          stablehlo::ReduceWindowOp, stablehlo::ScatterOp, stablehlo::SortOp,
          stablehlo::MapOp, enzyme::ForwardDiffRegionOp,
          enzyme::AutoDiffRegionOp>(op)) {
    for (Region &reg : op->getRegions()) {
      for (Block &block : reg) {
        for (Operation &inner : block) {
          if (!isBatchablePure(&inner, visited))
            return false;
        }
      }
    }
    return true;
  }
  return isMemoryEffectFree(op);
}

inline bool isBatchablePure(Operation *op) {
  SmallPtrSet<Operation *, 16> visited;
  return isBatchablePure(op, visited);
}

// Batches a `stablehlo.if` whose predicate varies across the batch by
// evaluating both (side-effect free) branches with a scoped active-lane mask
// for any nested `stablehlo.while` loops, then selecting per batch element.
inline LogicalResult tryToBatchPredicatedIf(stablehlo::IfOp ifOp,
                                            OpBuilder &builder,
                                            IRMapping &mapper,
                                            ArrayRef<int64_t> batchSizes) {
  if (!ifOp.getTrueBranch().hasOneBlock() ||
      !ifOp.getFalseBranch().hasOneBlock())
    return failure();
  if (!isBatchablePure(ifOp) || calleeContainsWhile(ifOp))
    return failure();

  Block *insertBlock = builder.getInsertionBlock();
  Value pred = mapper.lookup(ifOp.getPred());
  Value outerMask = getActiveMask(insertBlock, batchSizes);
  builder.setInsertionPointToEnd(insertBlock);
  Value notPred = stablehlo::NotOp::create(builder, ifOp.getLoc(), pred);
  Value trueMask =
      outerMask
          ? Value(stablehlo::AndOp::create(builder, ifOp.getLoc(), outerMask, pred))
          : pred;
  Value falseMask =
      outerMask
          ? Value(stablehlo::AndOp::create(builder, ifOp.getLoc(), outerMask, notPred))
          : notPred;

  SmallVector<Value> trueVals, falseVals;
  for (auto &&[branch, vals, mask] :
       {std::make_tuple(&ifOp.getTrueBranch(), &trueVals, trueMask),
        std::make_tuple(&ifOp.getFalseBranch(), &falseVals, falseMask)}) {
    IRMapping branchMapper = mapper;
    {
      ScopedActiveMask maskGuard(mask);
      batchCloneOps(&branch->front(), insertBlock, branchMapper, batchSizes);
    }
    Operation *term = insertBlock->getTerminator();
    for (auto operand : term->getOperands())
      vals->push_back(operand);
    term->erase();
  }

  builder.setInsertionPointToEnd(insertBlock);
  for (auto &&[res, tv, fv] :
       llvm::zip(ifOp->getResults(), trueVals, falseVals)) {
    Value p = broadcastBatchPred(builder, ifOp.getLoc(), pred, tv.getType(),
                                 batchSizes.size());
    auto sel = stablehlo::SelectOp::create(builder, ifOp.getLoc(), p, tv, fv);
    mapper.map(res, sel.getResult());
  }
  return success();
}

// Batches a `stablehlo.while` by keeping a per-batch-element `active` mask:
// the batched loop runs while any element is active and elements whose
// condition is false hold their state.
inline LogicalResult tryToBatchWhile(stablehlo::WhileOp whileOp,
                                     OpBuilder &builder, IRMapping &mapper,
                                     ArrayRef<int64_t> batchSizes) {
  if (!isBatchablePure(whileOp))
    return failure();
  if (!whileOp.getCond().hasOneBlock() || !whileOp.getBody().hasOneBlock())
    return failure();

  Location loc = whileOp.getLoc();
  Value outerMask = getActiveMask(builder.getInsertionBlock(), batchSizes);
  SmallVector<Value> inits;
  SmallVector<Type> types;
  for (auto operand : whileOp->getOperands()) {
    Value v = mapper.lookup(operand);
    inits.push_back(v);
    types.push_back(v.getType());
  }

  auto newWhile = stablehlo::WhileOp::create(builder, loc, types, inits);
  Block *condBlock = new Block();
  Block *bodyBlock = new Block();
  newWhile.getCond().push_back(condBlock);
  newWhile.getBody().push_back(bodyBlock);

  Block *srcCond = &whileOp.getCond().front();
  Block *srcBody = &whileOp.getBody().front();

  // Condition: any(active).
  {
    IRMapping condMapper = mapper;
    for (auto [arg, ty] : llvm::zip(srcCond->getArguments(), types)) {
      Value newArg = condBlock->addArgument(ty, loc);
      condMapper.map(arg, newArg);
    }
    batchCloneOps(srcCond, condBlock, condMapper, batchSizes);
    Operation *term = condBlock->getTerminator();
    Value pred = term->getOperand(0);
    term->erase();

    OpBuilder cb(condBlock, condBlock->end());
    if (outerMask)
      pred = stablehlo::AndOp::create(cb, loc, pred, outerMask);
    auto scalarI1 = RankedTensorType::get({}, cb.getI1Type());
    Value falseInit = stablehlo::ConstantOp::create(
        cb, loc, DenseElementsAttr::get(scalarI1, false));
    SmallVector<int64_t> dims(batchSizes.size());
    for (size_t i = 0; i < dims.size(); i++)
      dims[i] = i;
    auto red = stablehlo::ReduceOp::create(
        cb, loc, TypeRange{scalarI1}, ValueRange{pred}, ValueRange{falseInit},
        cb.getDenseI64ArrayAttr(dims));
    Block *redBlock = new Block();
    red.getBody().push_back(redBlock);
    Value a = redBlock->addArgument(scalarI1, loc);
    Value b = redBlock->addArgument(scalarI1, loc);
    OpBuilder rb(redBlock, redBlock->end());
    Value orv = stablehlo::OrOp::create(rb, loc, a, b);
    stablehlo::ReturnOp::create(rb, loc, ValueRange{orv});
    stablehlo::ReturnOp::create(cb, loc, ValueRange{red.getResult(0)});
  }

  // Body: recompute the active mask, step, and select.
  {
    IRMapping bodyMapper = mapper;
    SmallVector<Value> args;
    for (auto [i, ty] : llvm::enumerate(types)) {
      Value newArg = bodyBlock->addArgument(ty, loc);
      args.push_back(newArg);
      bodyMapper.map(srcCond->getArgument(i), newArg);
      bodyMapper.map(srcBody->getArgument(i), newArg);
    }

    batchCloneOps(srcCond, bodyBlock, bodyMapper, batchSizes);
    Operation *condTerm = bodyBlock->getTerminator();
    Value active = condTerm->getOperand(0);
    condTerm->erase();

    if (outerMask) {
      OpBuilder ab(bodyBlock, bodyBlock->end());
      active = stablehlo::AndOp::create(ab, loc, active, outerMask);
    }

    {
      ScopedActiveMask maskGuard(active);
      batchCloneOps(srcBody, bodyBlock, bodyMapper, batchSizes);
    }
    Operation *bodyTerm = bodyBlock->getTerminator();
    SmallVector<Value> stepped(bodyTerm->getOperands().begin(),
                               bodyTerm->getOperands().end());
    bodyTerm->erase();

    OpBuilder bb(bodyBlock, bodyBlock->end());
    SmallVector<Value> outs;
    for (auto [next, prev] : llvm::zip(stepped, args)) {
      Value p = broadcastBatchPred(bb, loc, active, next.getType(),
                                   batchSizes.size());
      outs.push_back(stablehlo::SelectOp::create(bb, loc, p, next, prev));
    }
    stablehlo::ReturnOp::create(bb, loc, outs);
  }

  for (auto &&[oldRes, newRes] :
       llvm::zip(whileOp->getResults(), newWhile->getResults()))
    mapper.map(oldRes, newRes);
  return success();
}

inline LogicalResult tryToBatchInner(Operation *src, OpBuilder &builder,
                                     IRMapping &mapper,
                                     ArrayRef<int64_t> batchSizes) {
  if (auto ifOp = dyn_cast<stablehlo::IfOp>(src)) {
    auto predBroadcast =
        mapper.lookup(ifOp.getPred()).getDefiningOp<BroadcastInDimOp>();
    if (predBroadcast && predBroadcast.isSimpleBroadcast() &&
        predBroadcast.getBroadcastDimensions().size() == batchSizes.size()) {
      // %pred = broadcast_in_dim %0
      // if %0 {} {}
      SmallVector<Type> results;
      results.reserve(src->getNumResults());
      for (auto resTy : src->getResultTypes()) {
        results.push_back(applyBatchSizes(resTy, batchSizes));
      }
      auto newIf = stablehlo::IfOp::create(builder, src->getLoc(), results,
                                           predBroadcast.getOperand());
      newIf.getTrueBranch().push_back(new Block());
      newIf.getFalseBranch().push_back(new Block());

      batchCloneBlock(&ifOp.getTrueBranch().front(),
                      &newIf.getTrueBranch().front(), mapper, batchSizes);
      batchCloneBlock(&ifOp.getFalseBranch().front(),
                      &newIf.getFalseBranch().front(), mapper, batchSizes);

      for (auto &&[oldRes, newRes] :
           llvm::zip(ifOp->getResults(), newIf->getResults())) {
        mapper.map(oldRes, newRes);
      }

      return success();
    }

    auto iszero = matchPattern(ifOp.getPred(), m_Zero());
    auto isone = matchPattern(ifOp.getPred(), m_One());

    if (!iszero && !isone)
      return tryToBatchPredicatedIf(ifOp, builder, mapper, batchSizes);

    auto &reg = isone ? ifOp.getTrueBranch() : ifOp.getFalseBranch();

    assert(reg.hasOneBlock());  // stablehlo.if only allows 1 or 0 block in the
    auto *block = &reg.front(); // regions

    batchCloneBlock(block, builder.getInsertionBlock(), mapper, batchSizes);
    auto term = builder.getInsertionBlock()->getTerminator();

    for (auto &&[result, operand] :
         llvm::zip(src->getResults(), term->getOperands())) {
      mapper.map(result, operand);
    }

    term->erase();

    return success();
  }

  if (auto whileOp = dyn_cast<stablehlo::WhileOp>(src))
    return tryToBatchWhile(whileOp, builder, mapper, batchSizes);

  return failure();
}

inline LogicalResult genericCreateBatch(Operation *src, OpBuilder &builder,
                                        IRMapping &mapper,
                                        ArrayRef<int64_t> batchSizes) {
  if (tryToBatchInner(src, builder, mapper, batchSizes).succeeded())
    return success();

  SmallVector<Value> operands;
  operands.reserve(src->getNumOperands());

  getAllReferences(operands, src, src->getParentRegion());

  SmallVector<Value> whileOperands;
  whileOperands.reserve(src->getNumResults() + 1);
  whileOperands.push_back(details::makeI64Constant(src->getLoc(), builder, 0));

  for (auto res : src->getResults()) {
    auto Ty = cast<TensorType>(res.getType());
    SmallVector<int64_t> shape(batchSizes.begin(), batchSizes.end());
    shape.append(Ty.getShape().begin(), Ty.getShape().end());
    auto T2 = cast<AutoDiffTypeInterface>(Ty.clone(shape));
    auto defaultValue = stablehlo::ConstantOp::create(
        builder, src->getLoc(), cast<ElementsAttr>(T2.createNullAttr()));
    mapper.map(res, defaultValue);
    whileOperands.push_back(defaultValue);
  }

  auto ndims = batchSizes.size();

  SmallVector<int64_t> batchStrides;
  batchStrides.reserve(ndims);
  SmallVector<Value> startIndices;
  startIndices.reserve(ndims);

  int64_t N = 1;
  for (auto batchSize : batchSizes) {
    batchStrides.push_back(N);
    N *= batchSize;
  }

  auto whileOp = WhileOp::create(builder, src->getLoc(), whileOperands);

  auto whileCond = new Block();
  auto whileBody = new Block();

  whileOp.getCond().push_back(whileCond);
  whileOp.getBody().push_back(whileBody);

  {
    OpBuilder condBuilder(whileCond, whileCond->end());

    for (auto operand : whileOperands) {
      whileCond->addArgument(operand.getType(), src->getLoc());
    }

    ReturnOp::create(
        condBuilder, src->getLoc(),
        ValueRange(CompareOp::create(
            condBuilder, src->getLoc(), whileCond->getArgument(0),
            details::makeI64Constant(src->getLoc(), condBuilder, N),
            ComparisonDirection::LT)));
  }

  {
    OpBuilder bodyBuilder(whileBody, whileBody->end());

    for (auto operand : whileOperands) {
      whileBody->addArgument(operand.getType(), src->getLoc());
    }

    SmallVector<Value> whileBodyOutputs;
    whileBodyOutputs.reserve(whileBody->getNumArguments());

    whileBodyOutputs.push_back(
        AddOp::create(bodyBuilder, src->getLoc(), whileBody->getArgument(0),
                      details::makeI64Constant(src->getLoc(), bodyBuilder, 1)));

    for (int d = 0; d < ndims; ++d) {
      // auto idx = (i / batchStrides[d]) % batchSizes[d];
      Value stride =
          details::makeI64Constant(src->getLoc(), bodyBuilder, batchStrides[d]);
      Value quotient = DivOp::create(bodyBuilder, src->getLoc(),
                                     whileBody->getArgument(0), stride);
      Value size =
          details::makeI64Constant(src->getLoc(), bodyBuilder, batchSizes[d]);
      auto idx = RemOp::create(bodyBuilder, src->getLoc(), quotient, size);

      startIndices.push_back(idx);
    }

    auto zeroIdx = details::makeI64Constant(src->getLoc(), bodyBuilder, 0);

    IRMapping origToUnbatch;
    for (auto operand : operands) {
      auto batched = mapper.lookup(operand);

      auto Ty = cast<TensorType>(operand.getType());
      SmallVector<int64_t> shape(ndims, 1);
      shape.append(Ty.getShape().begin(), Ty.getShape().end());
      auto sliceTy = Ty.clone(shape);

      SmallVector<Value> operandStartIndices;
      operandStartIndices.append(startIndices.begin(), startIndices.end());
      for (auto i = 0; i < Ty.getShape().size(); i++)
        operandStartIndices.push_back(zeroIdx);

      auto sliceOp = stablehlo::DynamicSliceOp::create(
          bodyBuilder, src->getLoc(), sliceTy, batched, operandStartIndices,
          shape);

      auto reshapeOp = stablehlo::ReshapeOp::create(
          bodyBuilder, src->getLoc(), operand.getType(), sliceOp->getResult(0));

      origToUnbatch.map(operand, reshapeOp->getResult(0));
    }

    auto newOp = bodyBuilder.clone(*src, origToUnbatch);

    for (auto &&[idx, origRes, newRes] :
         llvm::enumerate(src->getResults(), newOp->getResults())) {
      auto batched = whileBody->getArgument(idx + 1);

      auto Ty = cast<TensorType>(newRes.getType());
      SmallVector<int64_t> shape(ndims, 1);
      shape.append(Ty.getShape().begin(), Ty.getShape().end());
      auto reshapeTy = Ty.clone(shape);

      auto reshapeOp = stablehlo::ReshapeOp::create(bodyBuilder, src->getLoc(),
                                                    reshapeTy, newRes);

      SmallVector<Value> operandStartIndices;
      operandStartIndices.append(startIndices.begin(), startIndices.end());
      for (int i = 0; i < Ty.getShape().size(); ++i)
        operandStartIndices.push_back(zeroIdx);

      auto update = stablehlo::DynamicUpdateSliceOp::create(
          bodyBuilder, src->getLoc(), batched, reshapeOp, operandStartIndices);

      whileBodyOutputs.push_back(update);
    }

    ReturnOp::create(bodyBuilder, src->getLoc(), whileBodyOutputs);
  }

  for (auto oldRes : src->getOpResults()) {
    mapper.map(oldRes, whileOp->getResult(oldRes.getResultNumber() + 1));
  }

  return success();
}

template <typename OpTy>
struct SHLOGenericBatchOpInterface
    : public BatchOpInterface::ExternalModel<SHLOGenericBatchOpInterface<OpTy>,
                                             OpTy> {
  LogicalResult createBatch(Operation *src, OpBuilder &builder,
                            IRMapping &mapper,
                            ArrayRef<int64_t> batchSizes) const {
    return genericCreateBatch(src, builder, mapper, batchSizes);
  }
};

template <typename OpTy>
struct HLOConstantOpBatchInterface
    : public BatchOpInterface::ExternalModel<HLOConstantOpBatchInterface<OpTy>,
                                             OpTy> {

  mlir::LogicalResult createBatch(Operation *src, OpBuilder &builder,
                                  IRMapping &mapper,
                                  ArrayRef<int64_t> batchSizes) const {
    auto constOp = cast<OpTy>(src);

    auto T = cast<TensorType>(constOp.getType());
    SmallVector<int64_t> shape(batchSizes.begin(), batchSizes.end());
    shape.append(T.getShape().begin(), T.getShape().end());
    auto Ty = T.clone(shape);

    // If splatted attr then we can easily batch it
    auto eattr = cast<DenseElementsAttr>(constOp.getValue());
    if (eattr.isSplat()) {
      auto splatAttr = cast<SplatElementsAttr>(constOp.getValue());
      auto newSplattedConstOp = OpTy::create(
          builder, constOp->getLoc(), Ty,
          cast<ElementsAttr>(splatAttr.resizeSplat(cast<ShapedType>(Ty))));
      mapper.map(src->getResult(0), newSplattedConstOp->getResult(0));
      return success();
    }

    // otherwise do a broadcast in dim
    SmallVector<int64_t> mapping(T.getShape().size());
    std::iota(mapping.begin(), mapping.end(), batchSizes.size());

    auto constOpCloned = builder.clone(*constOp);
    auto bcastOp = BroadcastInDimOp::create(
        builder, src->getLoc(), Ty, constOpCloned->getResult(0),
        builder.getDenseI64ArrayAttr(mapping));
    mapper.map(src->getResult(0), bcastOp->getResult(0));
    return success();
  }
};
