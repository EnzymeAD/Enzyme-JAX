#include "src/enzyme_ad/jax/Passes/AutoBatching.h"

#include "Enzyme/MLIR/Passes/EnzymeBatchPass.h"
#include "mlir/Analysis/TopologicalSortUtils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "src/enzyme_ad/jax/Dialect/Dialect.h"
#include "src/enzyme_ad/jax/Implementations/WhileLoopInfo.h"
#include "src/enzyme_ad/jax/Passes/Passes.h"
#include "src/enzyme_ad/jax/Utils.h"
#include "stablehlo/dialect/StablehloOps.h"

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SetOperations.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"

#include <algorithm>
#include <llvm/ADT/STLExtras.h>
#include <numeric>
#include <tuple>

#define DEBUG_TYPE "auto-batching"

namespace mlir {
namespace enzyme {
#define GEN_PASS_DEF_AUTOBATCHINGPASS
#include "src/enzyme_ad/jax/Passes/Passes.h.inc"
} // namespace enzyme
} // namespace mlir

using namespace mlir;
using namespace mlir::enzyme;

static int64_t batchCounter = 0;

namespace utils {

// This function checks if any 2 ops in the list are data-dependent on each
// other. We exploit the fact that while traversing the dep graph if we are at a
// position before the other ops in the set, we know that the other ops are not
// data dependent.
bool anyOpsAreDataDependent(ArrayRef<Operation *> ops) {
  if (ops.size() <= 1) {
    return false;
  }

  Block *parentBlock = ops[0]->getBlock();

  SmallVector<Operation *> todo;

  for (auto op : ops) {
    // dependency analysis for ops in different blocks is hard. conservatively
    // assume that all ops are data dependent
    if (op->getBlock() != parentBlock) {
      return true;
    }
    todo.push_back(op);
  }

  SmallPtrSet<Operation *, 1> toCheck(ops.begin(), ops.end());

  SmallPtrSet<Operation *, 1> done;

  while (!todo.empty()) {
    auto cur = todo.pop_back_val();
    if (done.contains(cur))
      continue;
    done.insert(cur);
    // Only consider operations whose values are isolated form above
    if (cur->getNumRegions() != 0 &&
        !cur->hasTrait<mlir::OpTrait::IsIsolatedFromAbove>()) {
      SmallVector<Region *> rtodo;
      for (auto &reg : cur->getRegions()) {
        rtodo.push_back(&reg);
      }
      bool legal = true;
      while (!rtodo.empty()) {
        auto reg = rtodo.pop_back_val();
        for (auto &b : *reg) {
          for (auto &o : b) {
            for (auto v : o.getOperands()) {
              if (!cur->isAncestor(v.getParentBlock()->getParentOp())) {
                legal = false;
                goto endCheck;
              }
            }
            for (auto &reg : o.getRegions()) {
              rtodo.push_back(&reg);
            }
          }
        }
      }
    endCheck:;
      if (!legal)
        return true;
    }
    for (auto v : cur->getOperands()) {
      if (auto op2 = v.getDefiningOp()) {
        if (op2->getBlock() != parentBlock) {
          continue;
        }
        if (toCheck.contains(op2))
          return true;
        todo.push_back(op2);
      } else {
        // No blockargument can be in the list of ops, since it is
        // definitionally defined outside the block
        assert(isa<BlockArgument>(v));
        continue;
      }
    }
  }

  return false;
}

// The values the regions of `ops` read from outside `ops`. A clone of the
// ops into a wrapper function keeps those references, which then reach
// across the function boundary: a constant can be cloned alongside, anything
// else cannot be taken.
static void collectRegionCaptures(ArrayRef<Operation *> ops,
                                  SmallVectorImpl<Value> &captures) {
  llvm::SmallPtrSet<Operation *, 4> roots(ops.begin(), ops.end());
  DenseSet<Value> seen;
  for (Operation *op : ops) {
    for (Region &region : op->getRegions()) {
      region.walk([&](Operation *inner) {
        for (Value v : inner->getOperands()) {
          if (!seen.insert(v).second)
            continue;
          Operation *def = v.getDefiningOp();
          Region *home = def ? def->getParentRegion() : v.getParentRegion();
          bool inside = false;
          for (Region *r = home; r; r = r->getParentRegion())
            if (roots.contains(r->getParentOp())) {
              inside = true;
              break;
            }
          if (!inside)
            captures.push_back(v);
        }
      });
    }
  }
}

bool regionsCaptureOnlyConstants(ArrayRef<Operation *> ops) {
  SmallVector<Value> captures;
  collectRegionCaptures(ops, captures);
  return llvm::all_of(captures, [](Value v) {
    return v.getDefiningOp<stablehlo::ConstantOp>() != nullptr;
  });
}

bool regionsCaptureOnlyConstants(Operation *op) {
  return regionsCaptureOnlyConstants(ArrayRef<Operation *>(op));
}

func::FuncOp CreateWrapperUnbatchedFunction(
    mlir::ModuleOp modOp, PatternRewriter &rewriter, std::string funcName,
    std::optional<SmallVector<BatchLiftingMode>> batchLiftingModes,
    ArrayRef<Operation *> ops, std::optional<SmallVector<int64_t>> inShape,
    std::optional<SmallVector<int64_t>> outShape, FunctionType calleeType) {
  // A region that reads a value from outside the ops keeps reading it from
  // inside the wrapper: a constant is cloned in, anything else refuses the
  // wrapper, and the callers decide this before they build anything.
  SmallVector<Value> captures;
  collectRegionCaptures(ops, captures);
  for (Value v : captures)
    if (!v.getDefiningOp<stablehlo::ConstantOp>())
      return nullptr;
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToStart(modOp.getBody());

  auto lastOp = ops.back();
  auto firstOp = ops.front();

  func::FuncOp funcOp = func::FuncOp::create(
      rewriter, lastOp->getLoc(), funcName + std::to_string(batchCounter++),
      calleeType);
  funcOp.setPrivate();

  auto &entryBlock = *funcOp.addEntryBlock();
  rewriter.setInsertionPointToStart(&entryBlock);

  // Wrapper arguments correspond positionally to the non-CONSTANT operand
  // slots of `firstOp`. If a value occupies several slots (`multiply %x, %x`)
  // the last slot's argument wins; that is sound because the matcher only
  // batches ops with the same repetition structure, so those slots receive
  // identical batched operands.
  IRMapping mapper;
  size_t argIdx = 0;
  for (auto [i, operand] : llvm::enumerate(firstOp->getOperands())) {
    Value mapped;
    if (batchLiftingModes.has_value() &&
        batchLiftingModes.value()[i] ==
            BatchLiftingMode::CONSTANT) { // clone into fn body
      mapped = rewriter.clone(*operand.getDefiningOp())->getResult(0);
    } else {
      mapped = entryBlock.getArguments()[argIdx++];
    }
    if (inShape.has_value()) {
      mapped = stablehlo::ReshapeOpCreate(rewriter, firstOp->getLoc(), mapped,
                                          inShape.value());
    }
    mapper.map(operand, mapped);
  }

  for (auto op : ops) {
    auto clonedOp = rewriter.clone(*op, mapper);
    // A constant the regions read from outside is cloned into the block
    // that reads it, so the region stands on its own: a batch interface
    // clones a region with a mapping of its own, and a value the region
    // took from the wrapper's body would be left behind when the wrapper
    // is inlined and erased.
    for (Region &region : clonedOp->getRegions()) {
      for (Block &block : region) {
        OpBuilder::InsertionGuard g(rewriter);
        rewriter.setInsertionPointToStart(&block);
        DenseMap<Value, Value> local;
        block.walk([&](Operation *inner) {
          for (OpOperand &use : inner->getOpOperands()) {
            Value v = use.get();
            if (!llvm::is_contained(captures, v))
              continue;
            auto it = local.find(v);
            if (it == local.end())
              it =
                  local
                      .insert(
                          {v, rewriter.clone(*v.getDefiningOp())->getResult(0)})
                      .first;
            use.set(it->second);
          }
        });
      }
    }
    for (size_t i = 0; i < op->getNumResults(); i++) {
      mapper.map(op->getResult(i), clonedOp->getResult(i));
    }
  }

  SmallVector<Value> results;
  for (auto result : lastOp->getResults()) {
    results.push_back(mapper.lookup(result));
  }

  if (outShape.has_value()) {
    for (size_t i = 0; i < results.size(); i++) {
      results[i] = stablehlo::ReshapeOpCreate(rewriter, lastOp->getLoc(),
                                              results[i], outShape.value());
    }
  }
  func::ReturnOp::create(rewriter, lastOp->getLoc(), results);

  return funcOp;
}

func::FuncOp CreateWrapperUnbatchedFunction(
    mlir::ModuleOp modOp, PatternRewriter &rewriter, std::string funcName,
    SmallVector<BatchLiftingMode> batchLiftingModes, Operation *op) {
  SmallVector<Type> argTypes;
  for (auto [i, v] : llvm::enumerate(op->getOperands())) {
    if (batchLiftingModes[i] == BatchLiftingMode::CONSTANT) {
      continue;
    }
    argTypes.push_back(v.getType());
  }

  FunctionType calleeType =
      rewriter.getFunctionType(argTypes, op->getResultTypes());

  SmallVector<Operation *> opList = {op};
  return CreateWrapperUnbatchedFunction(modOp, rewriter, funcName,
                                        batchLiftingModes, opList, std::nullopt,
                                        std::nullopt, calleeType);
}

func::FuncOp
CreateWrapperUnbatchedFunction(mlir::ModuleOp modOp, PatternRewriter &rewriter,
                               std::string funcName, ArrayRef<Operation *> ops,
                               RankedTensorType inTy, RankedTensorType outTy,
                               std::optional<SmallVector<int64_t>> inShape,
                               std::optional<SmallVector<int64_t>> outShape) {
  FunctionType calleeType =
      rewriter.getFunctionType(TypeRange(inTy), TypeRange(outTy));

  return CreateWrapperUnbatchedFunction(modOp, rewriter, funcName, std::nullopt,
                                        ops, inShape, outShape, calleeType);
}

void ConstructAndExtractBatchOperands(
    PatternRewriter &rewriter, ArrayRef<Operation *> batchOps, Location loc,
    std::optional<BatchOperandConstructionInfo<stablehlo::SliceOp>> batchInfo,
    SmallVectorImpl<Value> &operands,
    SmallVectorImpl<BatchLiftingMode> &liftingModes) {
  for (int i = 0; i < batchOps[0]->getNumOperands(); i++) {
    SmallVector<Value> currentOperands(batchOps.size());
    for (auto [idx, op] : llvm::enumerate(batchOps)) {
      currentOperands[idx] = op->getOperand(i);
    }

    // all the values are same
    SplatElementsAttr firstSplat;
    if (matchPattern(currentOperands[0], m_Constant(&firstSplat))) {
      if (llvm::all_of(currentOperands, [&](Value v) {
            SplatElementsAttr splatAttr;
            if (matchPattern(v, m_Constant(&splatAttr))) {
              return splatAttr == firstSplat;
            }
            return false;
          })) {
        liftingModes.push_back(BatchLiftingMode::CONSTANT);
        continue;
      }
    }

    if (batchInfo.has_value() && i == batchInfo->sliceOperandIndex) {
      SmallVector<Value> concatOperands(batchInfo->slices.size());
      for (auto [idx, slice] : llvm::enumerate(batchInfo->slices)) {
        assert(slice.dimensions.size() == 1);
        concatOperands[idx] = slice.sliceOp.getResult();
      }
      auto sliceDim = batchInfo->slices[0].dimensions[0];

      SmallVector<Value> newConcatOperands;
      auto canSimplify = stablehlo::concatSliceSimplify(
          rewriter, concatOperands, sliceDim, newConcatOperands);
      Value concatResult = stablehlo::ConcatenateOpCreate(
          rewriter, loc,
          canSimplify.succeeded() ? newConcatOperands : concatOperands,
          sliceDim);

      auto nbatchSize = static_cast<int64_t>(batchInfo->slices.size());
      auto resTy = cast<RankedTensorType>(concatResult.getType());
      assert(resTy.getDimSize(sliceDim) == nbatchSize);

      SmallVector<int64_t> permutation(resTy.getRank());
      permutation[0] = sliceDim;
      for (int64_t i = 0; i < sliceDim; i++) {
        permutation[i + 1] = i;
      }
      for (int64_t i = sliceDim + 1; i < resTy.getRank(); i++) {
        permutation[i] = i;
      }

      Value newOperand = stablehlo::TransposeOpCreate(
          rewriter, loc, concatResult, permutation);

      bool needsReshape = false;
      SmallVector<int64_t> outShape;
      if (batchInfo->intermediateReshape) {
        if (batchInfo->slices[0].explicitReshapeShape.has_value()) {
          needsReshape = true;
          outShape = batchInfo->slices[0].explicitReshapeShape.value();
          outShape.insert(outShape.begin(), nbatchSize);
        }
      } else {
        needsReshape = true;
        outShape =
            llvm::to_vector(cast<ShapedType>(newOperand.getType()).getShape());
        outShape.insert(outShape.begin() + sliceDim + 1, 1);
      }

      if (needsReshape) {
        newOperand =
            stablehlo::ReshapeOpCreate(rewriter, loc, newOperand, outShape);
      }

      liftingModes.push_back(BatchLiftingMode::DEFINED_OUTSIDE_WHILE);
      operands.push_back(newOperand);
    } else { // Non-equivalent operands - need to concatenate them
      SmallVector<Value> newConcatOperands;
      for (Value operand : currentOperands) {
        auto inputType = cast<RankedTensorType>(operand.getType());
        auto inputShape = inputType.getShape();

        SmallVector<int64_t> outputShape(inputShape.begin(), inputShape.end());
        outputShape.insert(outputShape.begin(), 1);

        // expand the batch dim (== 0) to `1`
        newConcatOperands.push_back(
            stablehlo::ReshapeOpCreate(rewriter, loc, operand, outputShape));
      }

      liftingModes.push_back(BatchLiftingMode::DEFINED_OUTSIDE_WHILE);
      operands.push_back(
          stablehlo::ConcatenateOpCreate(rewriter, loc, newConcatOperands, 0));
    }
  }
}

// Two ops are equivalent if they differ only by a consistent renaming of their
// operands: whenever one op uses the same value in two slots, so must the
// other. `multiply %z, %z` and `multiply %y, %z` are therefore *not*
// equivalent. The batching wrapper clones the first op through a value-keyed
// IRMapping, so a value repeated across slots can only be read from one
// wrapper argument; that is only correct if every op in the batch repeats the
// same slots, i.e. those slots receive identical batched operands.
bool IsEquivalentUpToOperandRenaming(Operation *op1, Operation *op2) {
  if (!OperationEquivalence::isEquivalentTo(
          op1, op2, OperationEquivalence::ignoreValueEquivalence, nullptr,
          OperationEquivalence::IgnoreLocations, nullptr))
    return false;
  DenseMap<Value, Value> forward, backward;
  for (auto [a, b] : llvm::zip_equal(op1->getOperands(), op2->getOperands())) {
    if (forward.try_emplace(a, b).first->second != b ||
        backward.try_emplace(b, a).first->second != a)
      return false;
  }
  return true;
}

bool allOpsAreUnique(const SmallVector<Operation *> &ops) {
  SmallPtrSet<Operation *, 8> seen;
  return llvm::all_of(ops,
                      [&](Operation *op) { return seen.insert(op).second; });
}

// dim == -1 => ignore the dimension check
bool CheckIsValidForBatching(
    stablehlo::ReshapeOp op, int64_t dim,
    llvm::SmallVectorImpl<int64_t> &intermediateInsertions,
    bool checkInsertion) {
  auto inTy = cast<RankedTensorType>(op.getOperand().getType());
  auto outTy = cast<RankedTensorType>(op.getType());

  if (!checkInsertion) {
    std::swap(inTy, outTy);
  }

  auto insertionDims = findReshapeInsertionDims(inTy, outTy);
  if (insertionDims.empty()) {
    return false;
  }

  if (dim == -1 || llvm::is_contained(insertionDims, dim)) {
    for (auto i : insertionDims) {
      if (i != dim) {
        intermediateInsertions.push_back(i);
      }
    }
    return true;
  }
  return false;
}

bool CheckIsValidForBatching(
    stablehlo::BroadcastInDimOp op, int64_t dim,
    llvm::SmallVectorImpl<int64_t> &intermediateInsertions,
    bool checkInsertion) {
  if (!checkInsertion) {
    return false; // bcast in dim cannot perform deletion
  }

  auto outputType = cast<RankedTensorType>(op.getType());

  // If concat dim is present in broadcast dims, then it is not a valid insert
  if (dim != -1 && llvm::is_contained(op.getBroadcastDimensions(), dim)) {
    return false;
  }

  if (!stablehlo::OpIsReshapeLike(op)) {
    return false;
  }

  if (dim == -1) {
    return true;
  }

  bool found = false;
  for (size_t i = 0; i < outputType.getRank(); i++) {
    if (!llvm::is_contained(op.getBroadcastDimensions(), i) &&
        outputType.getDimSize(i) == 1) {
      if (i == dim) {
        found = true;
        continue;
      }
      intermediateInsertions.push_back(i);
    }
  }
  return found;
}

} // namespace utils

SliceInfo<stablehlo::SliceOp> constructSliceInfo(stablehlo::SliceOp sliceOp) {
  auto startIndices = llvm::to_vector(sliceOp.getStartIndices());
  auto limitIndices = llvm::to_vector(sliceOp.getLimitIndices());

  SmallVector<int64_t> dimensions;
  for (size_t i = 0; i < startIndices.size(); ++i) {
    if (startIndices[i] == limitIndices[i] - 1) {
      dimensions.push_back(i);
    }
  }

  if (dimensions.empty()) {
    return SliceInfo<stablehlo::SliceOp>();
  }

  return SliceInfo<stablehlo::SliceOp>{sliceOp, dimensions, false,
                                       std::nullopt};
}

void ComputeSliceDimension(ArrayRef<SliceInfo<mlir::stablehlo::SliceOp>> slices,
                           int64_t *sliceDim) {
  // find potential slice dimensions by constructing the intersection of all
  llvm::SmallSetVector<int64_t, 4> dimensions(slices[0].dimensions.begin(),
                                              slices[0].dimensions.end());
  for (auto &slice : llvm::drop_begin(slices)) {
    llvm::SmallSetVector<int64_t, 4> curDims(slice.dimensions.begin(),
                                             slice.dimensions.end());
    llvm::set_intersect(dimensions, curDims);
  }
  if (dimensions.empty()) {
    *sliceDim = -1;
    return;
  }

  // find the first dimension for which all conditions on the slice ops are
  // satisfied
  for (auto dim : dimensions) {
    auto baseSliceOp = slices[0].sliceOp;
    auto explicitReshapeShape = slices[0].explicitReshapeShape;

    for (auto slice : llvm::drop_begin(slices)) {
      auto curSliceOp = slice.sliceOp;

      if (explicitReshapeShape.has_value()) {
        if (!slice.explicitReshapeShape.has_value() ||
            explicitReshapeShape.value() !=
                slice.explicitReshapeShape.value()) {
          *sliceDim = -1;
          return;
        }
      }

      for (int64_t i = 0; i < baseSliceOp.getStartIndices().size(); ++i) {
        if (i == dim) {
          continue;
        }

        if (baseSliceOp.getStartIndices()[i] !=
                curSliceOp.getStartIndices()[i] ||
            baseSliceOp.getLimitIndices()[i] !=
                curSliceOp.getLimitIndices()[i] ||
            baseSliceOp.getStrides()[i] != curSliceOp.getStrides()[i]) {
          *sliceDim = -1;
          return;
        }
      }
    }

    *sliceDim = dim;
    return;
  }

  *sliceDim = -1;
  return;
}

static SmallVector<int64_t> prepend(int64_t n, ArrayRef<int64_t> shape) {
  SmallVector<int64_t> r{n};
  r.append(shape.begin(), shape.end());
  return r;
}

static bool isStaticRankedTensor(Type t) {
  auto rt = dyn_cast<RankedTensorType>(t);
  return rt && rt.hasStaticShape();
}

static bool collectBatchedResultTypes(Operation *op, int64_t batchSize,
                                      SmallVectorImpl<Type> &out) {
  out.reserve(op->getNumResults());
  for (Type resTy : op->getResultTypes()) {
    if (!isStaticRankedTensor(resTy))
      return false;
    auto rankedTy = cast<RankedTensorType>(resTy);
    out.push_back(RankedTensorType::get(prepend(batchSize, rankedTy.getShape()),
                                        rankedTy.getElementType()));
  }
  return true;
}

LogicalResult ConcatInsertDimToBatchBase::matchAndRewriteImpl(
    stablehlo::ConcatenateOp concatOp, PatternRewriter &rewriter) const {
  if (concatOp.getNumOperands() <= 1) {
    return failure();
  }

  auto concatDim = concatOp.getDimension();
  auto concatType = cast<RankedTensorType>(concatOp.getResult().getType());
  auto concatShape = concatType.getShape();

  SmallVector<Operation *> concatOpOperands;
  SmallVector<int64_t> extraIntermediateInsertions;
  unsigned resultIdx = 0;

  for (auto [i, v] : llvm::enumerate(concatOp.getOperands())) {
    auto definingOp = v.getDefiningOp();
    if (!definingOp) {
      return rewriter.notifyMatchFailure(concatOp, "operand is not a valid op");
    }

    SmallVector<int64_t> intermediateInsertions;
    bool validIntermediate =
        TypeSwitch<Operation *, bool>(definingOp)
            .Case<stablehlo::ReshapeOp, stablehlo::BroadcastInDimOp>(
                [&](auto op) {
                  return ::utils::CheckIsValidForBatching(
                      op, concatDim, intermediateInsertions, true);
                })
            .Default([](auto op) { return false; });

    if (i == 0) {
      extraIntermediateInsertions = std::move(intermediateInsertions);
    } else if (extraIntermediateInsertions != intermediateInsertions) {
      return rewriter.notifyMatchFailure(concatOp,
                                         "not all ops have same intermediate "
                                         "reshape");
    }

    if (!validIntermediate) {
      return rewriter.notifyMatchFailure(concatOp, "operand is not a valid op");
    }

    auto innerRes = dyn_cast<OpResult>(definingOp->getOperand(0));
    auto vdefOp = innerRes ? isValidTargetOp(innerRes.getOwner()) : nullptr;
    if (vdefOp && !::utils::regionsCaptureOnlyConstants(vdefOp))
      vdefOp = nullptr;
    if (!vdefOp) {
      return rewriter.notifyMatchFailure(concatOp, "not a valid target op");
    }

    if (concatOpOperands.empty()) {
      resultIdx = innerRes.getResultNumber();
    } else {
      if (innerRes.getResultNumber() != resultIdx) {
        return rewriter.notifyMatchFailure(concatOp,
                                           "op results have different indices");
      }
      if (!::utils::IsEquivalentUpToOperandRenaming(concatOpOperands[0],
                                                    vdefOp)) {
        return rewriter.notifyMatchFailure(concatOp,
                                           "op is not equivalent to first");
      }
    }

    if (!isOnlyUsedInOperation(vdefOp, definingOp)) {
      return rewriter.notifyMatchFailure(concatOp,
                                         "op is not only used in reshape op");
    }

    concatOpOperands.push_back(vdefOp);
  }

  if (!llvm::all_of(concatOpOperands[0]->getOperandTypes(),
                    isStaticRankedTensor)) {
    return rewriter.notifyMatchFailure(
        concatOp, "target op has a non-static tensor operand");
  }

  SmallVector<Type> batchResultTypes;
  if (!collectBatchedResultTypes(concatOpOperands[0], concatShape[concatDim],
                                 batchResultTypes)) {
    return rewriter.notifyMatchFailure(
        concatOp, "target op has a non-static tensor result");
  }

  SmallVector<Value> batchOpOperands;
  SmallVector<BatchLiftingMode> liftingModes;
  ::utils::ConstructAndExtractBatchOperands(rewriter, concatOpOperands,
                                            concatOp.getLoc(), std::nullopt,
                                            batchOpOperands, liftingModes);

  SmallVector<int64_t> outputShape;
  for (int i = 0; i < concatShape.size(); i++) {
    if (i == concatDim) {
      continue;
    }
    outputShape.push_back(concatShape[i]);
  }

  auto moduleOp = concatOp->getParentOfType<ModuleOp>();
  func::FuncOp func = ::utils::CreateWrapperUnbatchedFunction(
      moduleOp, rewriter, "enzymexla_unbatched_ConcatInsertDimToBatch_",
      liftingModes, concatOpOperands[0]);
  if (!func)
    return failure();

  outputShape.insert(outputShape.begin(), concatShape[concatDim]);
  auto batchOp = enzyme::BatchOp::create(
      rewriter, concatOp.getLoc(), batchResultTypes,
      mlir::FlatSymbolRefAttr::get(concatOp.getContext(), func.getName()),
      ValueRange(batchOpOperands),
      rewriter.getDenseI64ArrayAttr({concatShape[concatDim]}));

  SmallVector<int64_t> permutation;
  for (int i = 1; i <= concatDim; i++) {
    permutation.push_back(i);
  }
  permutation.push_back(0);
  for (int i = concatDim + 1; i < concatShape.size(); i++) {
    permutation.push_back(i);
  }

  Value batched = stablehlo::ReshapeOpCreate(
      rewriter, concatOp.getLoc(), batchOp->getResult(resultIdx), outputShape);
  rewriter.replaceOpWithNewOp<stablehlo::TransposeOp>(concatOp, batched,
                                                      permutation);

  enzyme::batchutils::batchOperationInline(
      rewriter, batchOp, cast<FunctionOpInterface>(func.getOperation()));
  return success();
}

LogicalResult
SliceToBatchBase::matchAndRewriteImpl(stablehlo::SliceOp sliceOp,
                                      PatternRewriter &rewriter) const {
  Value sliceInput = sliceOp.getOperand();
  auto block = sliceOp->getBlock();

  // Find all slices of the same input that feed into equivalent operations
  SmallVector<SliceInfo<stablehlo::SliceOp>> relatedSlices;
  SmallVector<Operation *> relatedOps;
  SmallVector<bool> allHaveIntermediateReshapes;
  Operation *targetOp = nullptr;
  int64_t sliceOperandIndex = -1;

  // Build worklist of all slice operations on the same input
  for (auto [idx, user] : llvm::enumerate(sliceInput.getUsers())) {
    auto candidateSlice = dyn_cast<stablehlo::SliceOp>(user);
    if (!candidateSlice || !candidateSlice.getResult().hasOneUse()) {
      continue;
    }

    auto sliceInfo = constructSliceInfo(candidateSlice);

    Operation *onlyUser = *candidateSlice.getResult().getUsers().begin();
    Operation *candidateTargetOp = isValidTargetOp(onlyUser);
    if (candidateTargetOp &&
        !::utils::regionsCaptureOnlyConstants(candidateTargetOp))
      candidateTargetOp = nullptr;

    bool isIntermediateReshape = false;
    Operation *preceedingOp = candidateSlice;
    if (!candidateTargetOp) {
      SmallVector<int64_t> intermediateInsertions;
      isIntermediateReshape =
          TypeSwitch<Operation *, bool>(onlyUser)
              .Case<stablehlo::ReshapeOp, stablehlo::BroadcastInDimOp>(
                  [&](auto op) {
                    auto res = op.getResult();
                    preceedingOp = op;
                    if (res.hasOneUse() &&
                        ::utils::CheckIsValidForBatching(
                            op, -1, intermediateInsertions, false)) {
                      candidateTargetOp =
                          isValidTargetOp(*res.getUsers().begin());
                      if (candidateTargetOp) {
                        return true;
                      }
                      return true;
                    }
                    return false;
                  })
              .Default([](auto op) { return false; });

      if (isIntermediateReshape) {
        // resolve the intermediate reshape
        sliceInfo.intermediateReshape = true;
        sliceInfo.explicitReshapeShape = llvm::to_vector(
            cast<ShapedType>(preceedingOp->getResult(0).getType()).getShape());
      }
    }

    if (!candidateTargetOp || candidateTargetOp->getBlock() != block) {
      continue; // only consider ops in the same block
    }

    // check that all of the ops are equivalent and that the slice operand is
    // at the same location
    if (targetOp) {
      if (!::utils::IsEquivalentUpToOperandRenaming(targetOp,
                                                    candidateTargetOp)) {
        continue;
      }
      if (candidateTargetOp->getOperand(sliceOperandIndex) !=
          preceedingOp->getResult(0)) {
        continue;
      }
    } else {
      for (auto [i, opOperand] :
           llvm::enumerate(candidateTargetOp->getOperands())) {
        if (opOperand == preceedingOp->getResult(0)) {
          sliceOperandIndex = i;
          break;
        }
      }
      targetOp = candidateTargetOp;
    }

    relatedSlices.push_back(sliceInfo);
    relatedOps.push_back(candidateTargetOp);
    allHaveIntermediateReshapes.push_back(isIntermediateReshape);
  }

  if (relatedSlices.size() <= 1) {
    return rewriter.notifyMatchFailure(sliceOp, "no related slices found");
  }

  if (!::utils::allOpsAreUnique(relatedOps)) {
    return rewriter.notifyMatchFailure(sliceOp, "ops are not unique");
  }

  if (sliceOperandIndex < 0) {
    return rewriter.notifyMatchFailure(sliceOp, "slice operand not found");
  }

  // Each result of the target op (a variadic reduce has several) is stacked
  // into a result of the batch op, so all of them must be ranked tensors.
  for (Type resultType : targetOp->getResultTypes()) {
    if (!isa<RankedTensorType>(resultType))
      return rewriter.notifyMatchFailure(sliceOp,
                                         "target op has a non-tensor result");
  }

  if (llvm::any_of(allHaveIntermediateReshapes, [=](bool b) {
        return b != allHaveIntermediateReshapes[0];
      })) {
    return rewriter.notifyMatchFailure(
        sliceOp, "slices have different intermediate reshape");
  }

  int64_t sliceDim = -1;
  ComputeSliceDimension(relatedSlices, &sliceDim);

  if (sliceDim < 0) {
    return rewriter.notifyMatchFailure(sliceOp, "slice dimension not found");
  }

  // Sort all vectors together based on sliceStart to ensure better locality
  SmallVector<size_t> indices(relatedSlices.size());
  std::iota(indices.begin(), indices.end(), 0);

  std::sort(indices.begin(), indices.end(), [&](size_t i, size_t j) {
    return relatedSlices[i].sliceOp.getStartIndices()[sliceDim] <
           relatedSlices[j].sliceOp.getStartIndices()[sliceDim];
  });

  // Reorder all three vectors according to the sorted indices
  SmallVector<SliceInfo<stablehlo::SliceOp>> sortedSlices;
  SmallVector<Operation *> sortedOps;

  for (size_t idx : indices) {
    sortedSlices.push_back(relatedSlices[idx]);
    sortedOps.push_back(relatedOps[idx]);
  }

  relatedSlices = std::move(sortedSlices);
  relatedOps = std::move(sortedOps);

  // The pieces the ops read are stacked into the batched operand. Pieces that
  // follow one another merge into one slice; any others can only be stacked
  // by concatenating them. For a convert that is not a form the
  // simplifications keep: ConvertConcat distributes a convert over a
  // concatenate's inputs unconditionally, a slice of the result then selects
  // one of them, and the converts this pattern batched stand again for it to
  // batch once more. Other ops over such a stack are left as they are
  // (ConcatElementwise refuses converts for the same reason). It is decided
  // here, before anything is built: a pattern that builds and then declines
  // is offered its own leavings for as long as the driver runs.
  if (isa<stablehlo::ConvertOp>(relatedOps[0])) {
    for (size_t i = 1, e = relatedSlices.size(); i < e; ++i) {
      if (!stablehlo::canMergeSlicesAlongAxis(
              sliceDim, relatedSlices[i - 1].sliceOp, relatedSlices[i].sliceOp))
        return rewriter.notifyMatchFailure(
            sliceOp, "converts of pieces that do not follow one another");
    }
  }

  // quite an expensive check, so run at the very end
  if (::utils::anyOpsAreDataDependent(relatedOps)) {
    return rewriter.notifyMatchFailure(sliceOp, "ops are data dependent");
  }

  // Linear time algorithm to find first and last related ops:
  // - Build a set for O(1) lookup
  // - Single pass through block to find first and last
  llvm::SmallPtrSet<Operation *, 8> relatedOpsSet(relatedOps.begin(),
                                                  relatedOps.end());
  Operation *firstRelatedOp = nullptr;
  Operation *lastRelatedOp = nullptr;
  for (auto &op : *block) {
    if (relatedOpsSet.contains(&op)) {
      if (!firstRelatedOp) {
        firstRelatedOp = &op;
      }
      lastRelatedOp = &op;
    }
  }
  assert(firstRelatedOp && lastRelatedOp && "No related ops found in block");

  auto rangeBegin = firstRelatedOp->getIterator();
  auto rangeEnd = std::next(lastRelatedOp->getIterator());

  // First pass: collect all ops in the range and identify which are related
  llvm::SmallPtrSet<Operation *, 16> opsInRange;
  llvm::SetVector<Operation *> relatedOpsInRange;
  llvm::SmallVector<Operation *> nonRelatedOps;

  for (auto it = rangeBegin; it != rangeEnd; ++it) {
    opsInRange.insert(&*it);
    if (relatedOpsSet.contains(&*it)) {
      relatedOpsInRange.insert(&*it);
    } else {
      nonRelatedOps.push_back(&*it);
    }
  }

  // The ops of the range that read a related op's result, directly or
  // through another such op. A value is read by an op when the op takes it as
  // an operand and when an op nested in one of its regions captures it, so
  // ask about every op the range op contains. Definitions precede their uses
  // in the block, so one pass in program order reaches them all.
  llvm::SmallPtrSet<Operation *, 16> dependsOnRelated;
  for (auto it = rangeBegin; it != rangeEnd; ++it) {
    Operation *op = &*it;
    if (relatedOpsSet.contains(op))
      continue;
    bool reads = false;
    op->walk([&](Operation *inner) {
      for (Value v : inner->getOperands()) {
        Operation *defOp = v.getDefiningOp();
        if (defOp &&
            (relatedOpsSet.contains(defOp) || dependsOnRelated.contains(defOp)))
          reads = true;
      }
    });
    if (reads)
      dependsOnRelated.insert(op);
  }

  // Partition non-related ops into preOps and postOps
  llvm::SetVector<Operation *> preOps;
  llvm::SetVector<Operation *> postOps;

  for (Operation *op : nonRelatedOps) {
    if (dependsOnRelated.contains(op)) {
      postOps.insert(op);
    } else {
      preOps.insert(op);
    }
  }

  // Sort each group topologically
  auto sortedPreOps = mlir::topologicalSort(preOps);
  auto sortedRelated = mlir::topologicalSort(relatedOpsInRange);
  auto sortedPostOps = mlir::topologicalSort(postOps);

  // Move all ops in order: preOps, then relatedOps, then postOps.
  // Update blockOrder directly rather than calling rewriter.moveOpBefore so
  // unrelated ops are not re-queued onto the greedy worklist.
  Operation *insertionPoint = &*rangeEnd;
  auto moveBeforePoint = [&](Operation *op) {
    op->moveBefore(insertionPoint);
    if (blockOrder)
      blockOrder->notifyOperationInserted(
          op, OpBuilder::InsertPoint(block, block->end()));
    insertionPoint = op;
  };
  for (Operation *op : llvm::reverse(sortedPostOps))
    moveBeforePoint(op);
  for (Operation *op : llvm::reverse(sortedRelated))
    moveBeforePoint(op);
  for (Operation *op : llvm::reverse(sortedPreOps))
    moveBeforePoint(op);

  // The last related op is now the insertion point
  rewriter.setInsertionPoint(lastRelatedOp);

  for (auto &slice : relatedSlices) {
    slice.dimensions = {sliceDim};
  }

  SmallVector<Value> batchOpOperands;
  SmallVector<BatchLiftingMode> liftingModes;
  ::utils::ConstructAndExtractBatchOperands(
      rewriter, relatedOps, sliceOp.getLoc(),
      BatchOperandConstructionInfo<stablehlo::SliceOp>{
          relatedSlices, static_cast<int32_t>(sliceOperandIndex),
          allHaveIntermediateReshapes[0]},
      batchOpOperands, liftingModes);

  auto moduleOp = sliceOp->getParentOfType<ModuleOp>();
  func::FuncOp func = ::utils::CreateWrapperUnbatchedFunction(
      moduleOp, rewriter, "enzymexla_unbatched_SliceToBatch_", liftingModes,
      relatedOps[0]);
  if (!func)
    return failure();

  // One batch result per result of the ops, with the batch as the leading
  // dimension.
  SmallVector<Type> batchResultTypes;
  for (Type resultType : relatedOps[0]->getResultTypes()) {
    auto tensorType = cast<RankedTensorType>(resultType);
    SmallVector<int64_t> outputShape;
    outputShape.push_back(relatedSlices.size());
    llvm::append_range(outputShape, tensorType.getShape());
    batchResultTypes.push_back(
        RankedTensorType::get(outputShape, tensorType.getElementType()));
  }

  auto batchOp = enzyme::BatchOp::create(
      rewriter, sliceOp.getLoc(), batchResultTypes,
      mlir::FlatSymbolRefAttr::get(sliceOp.getContext(), func.getName()),
      ValueRange(batchOpOperands),
      rewriter.getDenseI64ArrayAttr(
          {static_cast<int64_t>(relatedSlices.size())}));

  for (auto [idx, sliceInfoAndOp] :
       llvm::enumerate(llvm::zip_equal(relatedSlices, relatedOps))) {
    auto &[sliceInfo, otherOp] = sliceInfoAndOp;
    SmallVector<Value> replacements;
    for (auto [result, batched] :
         llvm::zip_equal(otherOp->getResults(), batchOp->getResults())) {
      auto batchedShape = cast<RankedTensorType>(batched.getType()).getShape();
      SmallVector<int64_t> startIndices(batchedShape.size(), 0);
      SmallVector<int64_t> endIndices(batchedShape.begin(), batchedShape.end());
      SmallVector<int64_t> strides(batchedShape.size(), 1);
      startIndices[0] = idx;
      endIndices[0] = idx + 1;
      auto sliced =
          stablehlo::SliceOpCreate(rewriter, sliceOp.getLoc(), batched,
                                   startIndices, endIndices, strides);
      replacements.push_back(stablehlo::ReshapeOpCreate(
          rewriter, sliceOp.getLoc(), sliced,
          cast<RankedTensorType>(result.getType()).getShape()));
    }
    rewriter.replaceOp(otherOp, replacements);
  }

  enzyme::batchutils::batchOperationInline(
      rewriter, batchOp, cast<FunctionOpInterface>(func.getOperation()));
  return success();
}

static bool definedOutside(Value v, Operation *op) {
  return !op->isAncestor(v.getParentBlock()->getParentOp());
}

// traverse a chain of dynamic update slices and extract the broadest slice of
// data that is being updated
static bool extractDynamicUpdateSliceUpdate(
    Operation *op, BlockArgument blockArg, SmallVectorImpl<Value> &startIndices,
    SmallVectorImpl<int64_t> &sliceSizes, WhileLoopInfo &info) {
  bool firstCheck = true;

  // For dimensions that are fully updated, we don't need to repeatedly check
  // those
  SmallVector<bool> fullUpdate(startIndices.size(), false);

  auto fullDimUpdated = [&](Value operand, Value update, Value start,
                            int64_t dim) {
    if (!matchPattern(start, m_Zero())) {
      return false;
    }

    auto operandTy = cast<RankedTensorType>(operand.getType());
    auto updateTy = cast<RankedTensorType>(operand.getType());
    return operandTy.getDimSize(dim) == updateTy.getDimSize(dim);
  };

  while (op) {
    auto dusOp = dyn_cast<stablehlo::DynamicUpdateSliceOp>(op);
    if (!dusOp) {
      return false;
    }

    auto dusOperand = dusOp.getOperand();
    auto dusUpdate = dusOp.getUpdate();
    RankedTensorType dusUpdateTy = dusUpdate.getType();
    auto curStartIndices = dusOp.getStartIndices();

    if (firstCheck) {
      for (size_t i = 0; i < dusOp.getStartIndices().size(); i++) {
        startIndices[i] = curStartIndices[i];
        sliceSizes[i] = dusUpdateTy.getDimSize(i);
        fullUpdate[i] =
            fullDimUpdated(dusOperand, dusUpdate, curStartIndices[i], i);
      }
      firstCheck = false;
    } else {
      for (size_t i = 0; i < dusOp.getStartIndices().size(); i++) {
        if (fullUpdate[i]) {
          continue;
        } else {
          bool wasFullDimUpdated =
              fullDimUpdated(dusOperand, dusUpdate, curStartIndices[i], i);
          if (wasFullDimUpdated) {
            fullUpdate[i] = true;
            startIndices[i] = curStartIndices[i];
            sliceSizes[i] = dusUpdateTy.getDimSize(i);
            continue;
          }
        }

        if (startIndices[i] == curStartIndices[i]) {
          // take the maximum slice size
          sliceSizes[i] = std::max(dusUpdateTy.getDimSize(i), sliceSizes[i]);
        } else {
          LLVM_DEBUG(dusOp->emitError(
              "TODO: support the case where we need to resolve "
              "the starts correctly"));
          return false;
        }
      }
    }

    if (dusOperand == blockArg) {
      return true;
    }

    op = dusOperand.getDefiningOp();
  }

  return false;
}

// The widest region of a loop-carried buffer that the chain of
// dynamic_update_slices feeding the terminator writes back on each iteration.
struct CarriedStoreInfo {
  SmallVector<Value> startIndices;
  SmallVector<int64_t> sliceSizes;
  bool valid = false;
};

// Keyed by the block argument number of the carried buffer. Walking the update
// chain is the expensive part of isSelfLaneCarriedLoad and the answer only
// depends on the argument, so callers that ask about many loads share one.
using CarriedStoreCache = DenseMap<unsigned, CarriedStoreInfo>;

// Recognizes a load of a loop-carried buffer that reads back exactly the lane
// this iteration stores to -- `buf[iv] = f(buf[iv], ...)`. Iterations then
// touch disjoint lanes, so the read carries no cross-iteration dependence and
// the loop is a map over the indexed dimension. `buf[iv + 1]` is the opposite
// case: a genuine recurrence, which this rejects.
//
// On success `permutationOut` receives the mapping from the slice's dimensions
// to the buffer's (the loads may sit behind a chain of transposes) and
// `argNumOut` the buffer's argument number.
static bool isSelfLaneCarriedLoad(stablehlo::DynamicSliceOp dsOp,
                                  stablehlo::WhileOp whileOp,
                                  WhileLoopInfo &info,
                                  SmallVectorImpl<int64_t> *permutationOut,
                                  unsigned *argNumOut,
                                  CarriedStoreCache *cache) {
  auto &whileBody = whileOp.getBody().front();
  auto *term = whileBody.getTerminator();
  if (!term) {
    return false;
  }

  SmallVector<stablehlo::TransposeOp> transposeChain;
  Value operand = dsOp.getOperand();
  while (auto transposeOp = operand.getDefiningOp<stablehlo::TransposeOp>()) {
    transposeChain.push_back(transposeOp);
    operand = transposeOp.getOperand();
  }

  auto blockArg = dyn_cast<BlockArgument>(operand);
  if (!blockArg || blockArg.getOwner() != &whileBody) {
    return false;
  }

  SmallVector<int64_t> permutation(
      cast<RankedTensorType>(operand.getType()).getRank());
  std::iota(permutation.begin(), permutation.end(), 0);
  for (auto transposeOp : transposeChain) {
    auto perm = transposeOp.getPermutation();
    for (auto &dim : permutation) {
      dim = perm[dim];
    }
  }

  unsigned argNum = blockArg.getArgNumber();
  if (argNum >= term->getNumOperands()) {
    return false;
  }

  CarriedStoreInfo local;
  CarriedStoreInfo *store = &local;
  bool needsCompute = true;
  if (cache) {
    auto it = cache->find(argNum);
    if (it != cache->end()) {
      store = &it->second;
      needsCompute = false;
    } else {
      store = &(*cache)[argNum];
    }
  }

  if (needsCompute) {
    auto res = term->getOperand(argNum);
    auto resRank = cast<RankedTensorType>(res.getType()).getRank();
    store->startIndices.assign(resRank, Value());
    store->sliceSizes.assign(resRank, 0);
    store->valid = extractDynamicUpdateSliceUpdate(
        res.getDefiningOp(), blockArg, store->startIndices, store->sliceSizes,
        info);
  }

  if (!store->valid ||
      store->startIndices.size() != dsOp.getStartIndices().size()) {
    return false;
  }

  // we can generalize this but for now we are extremely restrictive (most
  // usecases will generally satisfy these constraints)
  //   1. all start indices must be the same
  //   2. atleast one of the indices must be dependent on the induction
  //      variable
  //   3. all start indices dependent on the induction should have slice sizes
  //      of 1. this can be extended to ensure that each step > step size
  //      (currently not implemented).
  SmallVector<Value> dsStartIndices(store->startIndices.size());
  SmallVector<int64_t> dsSliceSizes(store->sliceSizes.size());
  for (auto [dsDim, argDim] : llvm::enumerate(permutation)) {
    dsStartIndices[argDim] = dsOp.getStartIndices()[dsDim];
    dsSliceSizes[argDim] = dsOp.getSliceSizes()[dsDim];
  }

  bool foundDepIndex = false;
  for (auto [dsStart, dusStart, dsSliceSize, dusSliceSize] :
       llvm::zip_equal(dsStartIndices, store->startIndices, dsSliceSizes,
                       store->sliceSizes)) {
    if (dsStart != dusStart || dsSliceSize != dusSliceSize) {
      return false;
    }

    if (!isDirectlyInvariant(whileOp, dsStart) &&
        info.getAffineIndexInfo(dsStart)) {
      foundDepIndex = true;
      if (dsSliceSize != 1) {
        return false;
      }
    }
  }

  if (!foundDepIndex) {
    return false;
  }

  if (permutationOut) {
    *permutationOut = std::move(permutation);
  }
  if (argNumOut) {
    *argNumOut = argNum;
  }
  return true;
}

static bool isSelfLaneCarriedLoad(stablehlo::DynamicSliceOp dsOp,
                                  stablehlo::WhileOp whileOp,
                                  WhileLoopInfo &info) {
  return isSelfLaneCarriedLoad(dsOp, whileOp, info, /*permutationOut=*/nullptr,
                               /*argNumOut=*/nullptr, /*cache=*/nullptr);
}

// Ops that must not be handed to the batcher: either they are pure metadata
// (a reshape costs nothing inside the loop) or their batched form lowers back
// to a loop, which defeats the point.
static bool avoidBatching(Operation *op) {
  if (!op) {
    return true;
  }

  return llvm::TypeSwitch<Operation *, bool>(op)
      .Case<stablehlo::ReshapeOp, stablehlo::SliceOp, stablehlo::ReturnOp,
            // avoid ops that use SHLOGenericBatchOpInterface since that
            // lowers to loop
            stablehlo::IfOp, stablehlo::CaseOp, stablehlo::WhileOp,
            stablehlo::CustomCallOp>([](auto op) { return true; })
      .Case<stablehlo::BroadcastInDimOp, stablehlo::TransposeOp>(
          [](auto op) { return stablehlo::OpIsReshapeLike(op); })
      .Default([](auto op) { return false; });
}

// Reshapes are transparent to batching: they are skipped when the slices
// reaching an op are collected, and they carry no cost inside the loop.
static bool isTransparentForBatching(Operation *op) {
  return isa<stablehlo::ReshapeOp>(op);
}

// Collect the chain of dynamic_update_slice ops updating `blockArg` up to
// `returnValue` in execution order (first applied to `blockArg` first).
static bool
collectCarriedDUSChain(Block &whileBody, BlockArgument blockArg,
                       Value returnValue,
                       SmallVectorImpl<stablehlo::DynamicUpdateSliceOp> &chain,
                       bool requireSingleChainUse = false) {
  chain.clear();
  Value cur = returnValue;
  while (cur != blockArg) {
    auto dusOp = cur.getDefiningOp<stablehlo::DynamicUpdateSliceOp>();
    if (!dusOp || dusOp->getBlock() != &whileBody) {
      return false;
    }
    if (requireSingleChainUse && cur != returnValue && !cur.hasOneUse()) {
      return false;
    }
    chain.push_back(dusOp);
    cur = dusOp.getOperand();
  }
  if (chain.empty()) {
    return false;
  }
  std::reverse(chain.begin(), chain.end());
  return true;
}

// Summary of the index range written by one DynamicUpdateSliceOp along a
// single dimension across all iterations t in [0, numIters - 1].
struct DUSDimWriteInfo {
  enum class Kind { Unknown, Constant, Affine, Indirect };
  Kind kind = Kind::Unknown;
  int64_t width = 0;
  // Clamped bounding box [minIdx, maxEnd) of all written coordinates.
  int64_t minIdx = 0;
  int64_t maxEnd = 0;
  // Exact unclamped affine form s(t) = stride * t + base (for Kind::Affine).
  llvm::APInt stride = llvm::APInt(256, 0, true);
  llvm::APInt base = llvm::APInt(256, 0, true);
  bool inBounds = false;
};

static bool matchLoopConstantInt(stablehlo::WhileOp whileOp, Value v,
                                 llvm::APInt &constVal) {
  if (matchPattern(v, m_ConstantInt(&constVal))) {
    return true;
  }
  Value outerValue;
  return isDirectlyInvariant(whileOp, v, outerValue) &&
         matchPattern(outerValue, m_ConstantInt(&constVal));
}

static DUSDimWriteInfo
classifyDUSDim(stablehlo::DynamicUpdateSliceOp dusOp, int64_t dim,
               stablehlo::WhileOp whileOp, WhileLoopInfo &info,
               int64_t indirectDim = -1,
               std::pair<int64_t, int64_t> indirectMinMax = {0, 0}) {
  DUSDimWriteInfo result;
  auto operandTy = dyn_cast<RankedTensorType>(dusOp.getOperand().getType());
  auto updateTy = dyn_cast<RankedTensorType>(dusOp.getUpdate().getType());
  if (!operandTy || !updateTy || operandTy.isDynamicDim(dim) ||
      updateTy.isDynamicDim(dim)) {
    return result;
  }

  int64_t dimSize = operandTy.getDimSize(dim);
  int64_t width = updateTy.getDimSize(dim);
  if (width <= 0 || width > dimSize) {
    return result;
  }
  result.width = width;
  int64_t maxStart = dimSize - width;

  if (dim == indirectDim) {
    result.kind = DUSDimWriteInfo::Kind::Indirect;
    result.minIdx = indirectMinMax.first;
    result.maxEnd = indirectMinMax.second + width;
    result.inBounds = true;
    return result;
  }

  Value startIdx = dusOp.getStartIndices()[dim];
  llvm::APInt constVal;
  if (matchLoopConstantInt(whileOp, startIdx, constVal)) {
    unsigned w = std::max<unsigned>(256, constVal.getBitWidth());
    llvm::APInt c = constVal.sext(w);
    llvm::APInt zero(w, 0, true);
    llvm::APInt maxStartAP(w, maxStart, true);
    llvm::APInt clamped =
        c.slt(zero) ? zero : (c.sgt(maxStartAP) ? maxStartAP : c);
    result.kind = DUSDimWriteInfo::Kind::Constant;
    result.minIdx = clamped.getSExtValue();
    result.maxEnd = result.minIdx + width;
    result.inBounds = c.sge(zero) && c.sle(maxStartAP);
    return result;
  }

  const auto &affineIndexInfo = info.getAffineIndexInfo();
  auto it = affineIndexInfo.find(startIdx);
  if (it != affineIndexInfo.end() && info.isConstant()) {
    int64_t numIters = info.getConstantNumIters();
    if (numIters <= 0) {
      return result;
    }
    int64_t lb = info.getConstantStart().value();
    int64_t step = info.getConstantStep().value();
    const auto &idxInfo = it->second;
    unsigned w = std::max<unsigned>(
        {256, idxInfo.scale.getBitWidth(), idxInfo.offset.getBitWidth()});
    llvm::APInt scale = idxInfo.scale.sext(w);
    llvm::APInt offset = idxInfo.offset.sext(w);
    llvm::APInt stride = scale * llvm::APInt(w, step, true);
    llvm::APInt base = scale * llvm::APInt(w, lb, true) + offset;
    llvm::APInt last = base + stride * llvm::APInt(w, numIters - 1, true);
    llvm::APInt rawMin = base.slt(last) ? base : last;
    llvm::APInt rawMax = base.sgt(last) ? base : last;
    llvm::APInt zero(w, 0, true);
    llvm::APInt maxStartAP(w, maxStart, true);
    llvm::APInt clampedMin =
        rawMin.slt(zero) ? zero
                         : (rawMin.sgt(maxStartAP) ? maxStartAP : rawMin);
    llvm::APInt clampedMax =
        rawMax.slt(zero) ? zero
                         : (rawMax.sgt(maxStartAP) ? maxStartAP : rawMax);
    result.kind = DUSDimWriteInfo::Kind::Affine;
    result.minIdx = clampedMin.getSExtValue();
    result.maxEnd = clampedMax.getSExtValue() + width;
    result.stride = stride;
    result.base = base;
    result.inBounds = rawMin.sge(zero) && rawMax.sle(maxStartAP);
    return result;
  }

  return result;
}

// Returns true if we can prove that for DUS `a` executing before DUS `b` in
// each iteration, their written intervals along this dimension never overlap
// with inverted order across iterations: I_a(t_a) ∩ I_b(t_b) = ∅ for all
// 0 <= t_b < t_a < numIters.
static bool dimsHaveNoCrossIterConflict(const DUSDimWriteInfo &a,
                                        const DUSDimWriteInfo &b,
                                        int64_t numIters) {
  if (numIters <= 1) {
    return true;
  }
  if (a.kind == DUSDimWriteInfo::Kind::Unknown ||
      b.kind == DUSDimWriteInfo::Kind::Unknown) {
    return false;
  }

  // Disjoint clamped bounding boxes across all iterations.
  if (a.maxEnd <= b.minIdx || b.maxEnd <= a.minIdx) {
    return true;
  }

  if (a.kind == DUSDimWriteInfo::Kind::Affine &&
      b.kind == DUSDimWriteInfo::Kind::Affine && a.inBounds && b.inBounds) {
    // Modular disjointness for strided accesses (e.g. 2*i and 2*i + 1).
    llvm::APInt absSa = a.stride.abs();
    llvm::APInt absSb = b.stride.abs();
    if (!absSa.isZero() && !absSb.isZero() && absSa.getActiveBits() <= 63 &&
        absSb.getActiveBits() <= 63) {
      int64_t g = static_cast<int64_t>(
          std::gcd(absSa.getZExtValue(), absSb.getZExtValue()));
      unsigned w = std::max(a.base.getBitWidth(), b.base.getBitWidth());
      llvm::APInt diff = b.base.sext(w) - a.base.sext(w);
      llvm::APInt gAP(w, g, true);
      llvm::APInt rem = diff.srem(gAP);
      if (rem.isNegative()) {
        rem += gAP;
      }
      int64_t r = rem.getSExtValue();
      if (a.width <= r && r + b.width <= g) {
        return true;
      }
    }

    // Equal-stride directional non-overlap for t_b < t_a:
    // s_a(t_a) - s_b(t_b) = stride * (t_a - t_b) + (base_a - base_b).
    unsigned w = std::max({a.stride.getBitWidth(), b.stride.getBitWidth(),
                           a.base.getBitWidth(), b.base.getBitWidth()}) +
                 2;
    llvm::APInt sa = a.stride.sext(w);
    llvm::APInt sb = b.stride.sext(w);
    if (sa == sb) {
      llvm::APInt delta = sa + (a.base.sext(w) - b.base.sext(w));
      if (sa.isStrictlyPositive() && delta.sge(llvm::APInt(w, b.width, true))) {
        return true;
      }
      if (sa.isNegative() && (delta + llvm::APInt(w, a.width, true))
                                 .sle(llvm::APInt(w, 0, true))) {
        return true;
      }
    }
  }

  return false;
}

// Reordering `for t: { dus[0](t); ...; dus[K-1](t); }` into sequential hoisted
// writes `{ for t: dus[0](t); ...; for t: dus[K-1](t); }` is sound iff for
// every a < b and t_b < t_a, Box_a(t_a) and Box_b(t_b) are disjoint along at
// least one dimension.
static bool
canReorderDUSChain(ArrayRef<stablehlo::DynamicUpdateSliceOp> chain,
                   stablehlo::WhileOp whileOp, WhileLoopInfo &info,
                   ArrayRef<std::pair<int64_t, std::pair<int64_t, int64_t>>>
                       indirectInfo = {}) {
  if (chain.size() <= 1) {
    return true;
  }
  if (!info.isConstant()) {
    return false;
  }
  int64_t numIters = info.getConstantNumIters();
  if (numIters <= 1) {
    return true;
  }

  auto firstDus = chain.front();
  auto rank = cast<RankedTensorType>(firstDus.getOperand().getType()).getRank();
  SmallVector<SmallVector<DUSDimWriteInfo>> writeInfos(chain.size());
  for (auto [m, dusOp] : llvm::enumerate(chain)) {
    int64_t indirectDim = m < indirectInfo.size() ? indirectInfo[m].first : -1;
    std::pair<int64_t, int64_t> indirectMinMax =
        m < indirectInfo.size() ? indirectInfo[m].second
                                : std::pair<int64_t, int64_t>{0, 0};
    writeInfos[m].reserve(rank);
    for (int64_t d = 0; d < rank; ++d) {
      writeInfos[m].push_back(
          classifyDUSDim(dusOp, d, whileOp, info, indirectDim, indirectMinMax));
    }
  }

  for (size_t a = 0; a < chain.size(); ++a) {
    for (size_t b = a + 1; b < chain.size(); ++b) {
      bool disjoint = false;
      for (int64_t d = 0; d < rank; ++d) {
        if (dimsHaveNoCrossIterConflict(writeInfos[a][d], writeInfos[b][d],
                                        numIters)) {
          disjoint = true;
          break;
        }
      }
      if (!disjoint) {
        return false;
      }
    }
  }
  return true;
}

// The computation a candidate dynamic_slice feeds, grown as far as it can be
// batched, so that the decision to hoist can be taken over the whole thing
// rather than one op at a time.
struct HoistableSliceComputation {
  // What the computations rooted at every candidate slice of one loop share:
  // whether a value can be batched does not depend on which computation asks,
  // so the answer is kept once per loop rather than once per candidate. A
  // loop body of n ops with n candidates otherwise re-walks it n times.
  struct LoopContext {
    stablehlo::WhileOp whileOp;
    WhileLoopInfo &info;
    WhileLoopInvariance &invariance;
    ArrayRef<SliceInfo<stablehlo::DynamicSliceOp>> candidateSlices;
    const llvm::MapVector<Operation *,
                          SmallVector<SliceInfo<stablehlo::DynamicSliceOp>>>
        &userOpToSlicesMap;
    SmallPtrSet<Operation *, 8> candidateSliceOps;
    DenseMap<Value, bool> batchableCache;
    SmallVector<SmallVector<stablehlo::DynamicUpdateSliceOp>>
        carriedStoreChains;
    DenseMap<Operation *, size_t> dusToCarriedChain;
    DenseMap<size_t, bool> carriedChainBatchableCache;

    LoopContext(
        stablehlo::WhileOp whileOp, WhileLoopInfo &info,
        WhileLoopInvariance &invariance,
        ArrayRef<SliceInfo<stablehlo::DynamicSliceOp>> candidateSlices,
        const llvm::MapVector<Operation *,
                              SmallVector<SliceInfo<stablehlo::DynamicSliceOp>>>
            &userOpToSlicesMap)
        : whileOp(whileOp), info(info), invariance(invariance),
          candidateSlices(candidateSlices),
          userOpToSlicesMap(userOpToSlicesMap) {
      for (auto &slice : candidateSlices)
        candidateSliceOps.insert(slice.sliceOp);

      auto &body = whileOp.getBody().front();
      auto *term = body.getTerminator();
      if (!term)
        return;
      const auto &affineIndexInfo = info.getAffineIndexInfo();
      for (auto blockArg : body.getArguments()) {
        unsigned argNum = blockArg.getArgNumber();
        if (argNum >= term->getNumOperands())
          continue;
        SmallVector<stablehlo::DynamicUpdateSliceOp> chain;
        if (!collectCarriedDUSChain(body, blockArg, term->getOperand(argNum),
                                    chain, /*requireSingleChainUse=*/true))
          continue;
        bool validChain = true;
        for (auto dusOp : chain) {
          SmallVector<int64_t> dusDims;
          for (auto [d, startIndex] :
               llvm::enumerate(dusOp.getStartIndices())) {
            if (isDirectlyInvariant(whileOp, startIndex))
              continue;
            if (!affineIndexInfo.contains(startIndex)) {
              validChain = false;
              break;
            }
            dusDims.push_back(d);
          }
          if (!validChain || dusDims.empty()) {
            validChain = false;
            break;
          }
          if (chain.size() > 1) {
            auto updateTy =
                dyn_cast<RankedTensorType>(dusOp.getUpdate().getType());
            if (!updateTy || !info.canHoistOperationFromLoop(dusOp, dusDims) ||
                llvm::any_of(dusDims, [&](int64_t d) {
                  return updateTy.getDimSize(d) != 1;
                })) {
              validChain = false;
              break;
            }
          }
        }
        if (!validChain)
          continue;
        if (chain.size() > 1 && !canReorderDUSChain(chain, whileOp, info))
          continue;
        size_t chainIdx = carriedStoreChains.size();
        for (auto dusOp : chain)
          dusToCarriedChain[dusOp.getOperation()] = chainIdx;
        carriedStoreChains.push_back(std::move(chain));
      }
    }
  };

  LoopContext *ctx;
  stablehlo::WhileOp whileOp;
  WhileLoopInfo *info;
  WhileLoopInvariance *invariance;
  const llvm::MapVector<Operation *,
                        SmallVector<SliceInfo<stablehlo::DynamicSliceOp>>>
      *userOpToSlicesMap;

  SliceInfo<stablehlo::DynamicSliceOp> sInfo;
  SetVector<Operation *> ops; // topologically ordered
  SetVector<Value> results;   // frontier: values escaping `ops`

  // The last state whose frontier was profitable; grow() falls back to it
  // rather than leaving the computation forked.
  SetVector<Operation *> checkpointedOps;
  SetVector<Value> checkpointedResults;

  HoistableSliceComputation(LoopContext &ctx,
                            SliceInfo<stablehlo::DynamicSliceOp> sInfo)
      : ctx(&ctx), whileOp(ctx.whileOp), info(&ctx.info),
        invariance(&ctx.invariance), userOpToSlicesMap(&ctx.userOpToSlicesMap),
        sInfo(sInfo) {
    ops.insert(sInfo.sliceOp);
    results.insert(sInfo.sliceOp.getResult());
    checkpoint();
  }

  Block &body() { return whileOp.getBody().front(); }

  void grow() {
    while (absorbOneLayer()) {
      if (isProfitable()) {
        checkpoint();
      }
    }

    restoreCheckpoint();
  }

  bool isProfitable() {
    // A DAG of nothing but the slice and some reshapes has nothing to batch.
    if (!llvm::any_of(ops, [&](Operation *op) {
          return op != sInfo.sliceOp.getOperation() &&
                 !isTransparentForBatching(op);
        })) {
      return false;
    }

    // A single value is always worth hoisting: whatever stays behind in the
    // loop, the batched computation replaces a per-iteration one.
    if (results.size() == 1) {
      return true;
    }

    // Every value of a forked frontier is materialized across the whole trip
    // count and sliced back in the loop, so it is only worth it when every
    // branch goes on to empty the loop. Otherwise grow() falls back to the
    // last single value.
    return llvm::all_of(results,
                        [&](Value result) { return endsWell(result); });
  }

  // Does hoisting the computation that produces `result` actually shrink the
  // loop?
  bool endsWell(Value result) {
    // The whole body is dead once this is hoisted.
    if (llvm::all_of(result.getUsers(),
                     [&](Operation *user) { return isTerminator(user); })) {
      return true;
    }

    // ... or it lands in another array at the lane this iteration owns, so the
    // loop is a map over that dimension.
    if (reachesCarriedStore(result)) {
      return true;
    }

    return false;
  }

  // Replay the per-op batching path over the ops we decided are worth it, in
  // topological order.
  LogicalResult hoistOut(PatternRewriter &rewriter,
                         SmallPtrSetImpl<Operation *> &alreadyHoisted) {
    bool anyOpRewritten = false;

    for (Operation *op : ops) {
      auto it = userOpToSlicesMap->find(op);
      if (it == userOpToSlicesMap->end() || !alreadyHoisted.insert(op).second) {
        continue;
      }
      ArrayRef<SliceInfo<stablehlo::DynamicSliceOp>> slices = it->second;

      if (auto dsOp = dyn_cast<stablehlo::DynamicSliceOp>(op)) {
        if (raiseDynamicSliceToGather(rewriter, whileOp, slices, dsOp, *info,
                                      *invariance)) {
          anyOpRewritten = true;
        }
      } else if (isa<BatchOpInterface>(op) ||
                 stablehlo::hasTraitElementwise(op)) {
        if (liftOperationByBatching(rewriter, whileOp, slices, op, *info,
                                    *invariance)) {
          anyOpRewritten = true;
        } else if (liftReduceLikeOperation(rewriter, whileOp, slices, op, *info,
                                           *invariance)) {
          anyOpRewritten = true;
        }
      }
    }

    return success(anyOpRewritten);
  }

private:
  bool isTerminator(Operation *op) { return op == body().getTerminator(); }

  // Absorb every op that consumes the current frontier and can be batched.
  // Returns whether anything was added.
  bool absorbOneLayer() {
    SmallVector<Value> frontier(results.begin(), results.end());
    bool changed = false;

    for (Value v : frontier) {
      for (Operation *user : v.getUsers()) {
        if (ops.contains(user) || !canAbsorb(user)) {
          continue;
        }
        ops.insert(user);
        changed = true;
      }
    }

    if (changed) {
      recomputeResults();
    }
    return changed;
  }

  void checkpoint() {
    checkpointedOps = ops;
    checkpointedResults = results;
  }

  void restoreCheckpoint() {
    ops = checkpointedOps;
    results = checkpointedResults;
  }

  void recomputeResults() {
    results.clear();
    for (Operation *op : ops) {
      for (Value result : op->getResults()) {
        if (llvm::any_of(result.getUsers(), [&](Operation *user) {
              return !ops.contains(user);
            })) {
          results.insert(result);
        }
      }
    }
  }

  // Can `op` join the computation? Every one of its operands has to be
  // something the batched form can be fed.
  bool canAbsorb(Operation *op) {
    // Growing into a nested region would batch the inner loop's trip count,
    // not this loop's.
    if (op->getBlock() != &body()) {
      return false;
    }

    if (isCarriedStore(op)) {
      return true;
    }

    if (!isTransparentForBatching(op) &&
        (avoidBatching(op) || op->getNumResults() == 0 ||
         (op->getNumResults() != 1 && !isa<BatchOpInterface>(op)))) {
      return false;
    }

    return llvm::all_of(op->getOperands(), [&](Value v) {
      return isAdmissibleOperand(v) || isCarriedAccumulator(v, op);
    });
  }

  // The `acc = acc <op> x` shape: `v` is a loop-carried accumulator that `op`
  // updates and hands straight back to the terminator. The accumulator itself
  // is not a batchable value -- it is precisely the cross-iteration
  // dependency -- but the loop is then a reduction over the batched dimension,
  // which liftReduceLikeOperation turns into a stablehlo.reduce.
  bool isCarriedAccumulator(Value v, Operation *op) {
    auto blockArg = dyn_cast<BlockArgument>(v);
    if (!blockArg || blockArg.getOwner() != &body() ||
        op->getNumResults() != 1) {
      return false;
    }

    auto *term = body().getTerminator();
    return term && blockArg.getArgNumber() < term->getNumOperands() &&
           term->getOperand(blockArg.getArgNumber()) == op->getResult(0);
  }

  bool isAdmissibleOperand(Value v) {
    if (Operation *defOp = v.getDefiningOp()) {
      if (ops.contains(defOp)) {
        return true;
      }
    }
    return isBatchableValue(v);
  }

  // Can a batched form of this loop produce `v` for all iterations at once?
  //
  // This has to look past the computation being grown: an operand is just as
  // good when it comes from a sibling computation rooted at a different
  // candidate slice. A loop whose body is one big expression over several
  // loads would otherwise stall at the first op that joins two of them.
  bool isBatchableValue(Value v) {
    auto it = ctx->batchableCache.find(v);
    if (it != ctx->batchableCache.end()) {
      return it->second;
    }
    // Guard against cycles; a block argument fed by the terminator can bring
    // the walk back to where it started.
    ctx->batchableCache[v] = false;

    bool batchable = computeIsBatchableValue(v);
    ctx->batchableCache[v] = batchable;
    return batchable;
  }

  bool computeIsBatchableValue(Value v) {
    // Loop invariant, or hoistable to loop invariant.
    if (invariance->isConstantAcrossIterations(v)) {
      return true;
    }

    if (info->getAffineIndexInfo().contains(v)) {
      return true;
    }

    Operation *defOp = v.getDefiningOp();
    if (!defOp || defOp->getBlock() != &body()) {
      return false;
    }

    // A load of some other array at an affine lane: either one of the slices
    // this pattern already knows how to batch, or a read of a carried buffer
    // at exactly the lane this iteration writes back. Anything else read off a
    // carried buffer is a genuine recurrence.
    if (auto dsOp = dyn_cast<stablehlo::DynamicSliceOp>(defOp)) {
      if (ctx->candidateSliceOps.contains(dsOp)) {
        return true;
      }
      if (isSelfLaneCarriedLoad(dsOp, whileOp, *info)) {
        return true;
      }
    }

    if (!isTransparentForBatching(defOp) &&
        (avoidBatching(defOp) ||
         (defOp->getNumResults() != 1 && !isa<BatchOpInterface>(defOp)))) {
      return false;
    }

    return llvm::all_of(defOp->getOperands(), [&](Value operand) {
      return isBatchableValue(operand);
    });
  }

  // A dynamic_update_slice writing this iteration's lane of a loop-carried
  // buffer (either directly or as part of a hoistable chain of non-conflicting
  // stores whose updates are all batchable) back to the terminator -- the sink
  // of an array-to-array map, absorbed so that growth reaches the terminator.
  bool isCarriedStore(Operation *op) {
    auto it = ctx->dusToCarriedChain.find(op);
    if (it == ctx->dusToCarriedChain.end()) {
      return false;
    }
    size_t chainIdx = it->second;
    const auto &chain = ctx->carriedStoreChains[chainIdx];
    if (chain.size() == 1) {
      return true;
    }
    auto batchIt = ctx->carriedChainBatchableCache.find(chainIdx);
    if (batchIt != ctx->carriedChainBatchableCache.end()) {
      return batchIt->second;
    }
    bool allBatchable =
        llvm::all_of(chain, [&](stablehlo::DynamicUpdateSliceOp dus) {
          return isBatchableValue(dus.getUpdate());
        });
    ctx->carriedChainBatchableCache[chainIdx] = allBatchable;
    return allBatchable;
  }

  // Follow `v` through reshapes to see whether it is stored into a carried
  // buffer. Growth normally absorbs such a store, so this only fires when the
  // store itself could not be absorbed.
  bool reachesCarriedStore(Value v) {
    for (OpOperand &use : v.getUses()) {
      Operation *user = use.getOwner();
      if (auto dusOp = dyn_cast<stablehlo::DynamicUpdateSliceOp>(user)) {
        if (&use == &dusOp.getUpdateMutable() && isCarriedStore(dusOp)) {
          return true;
        }
      }
      if (isTransparentForBatching(user) && user->getNumResults() == 1 &&
          reachesCarriedStore(user->getResult(0))) {
        return true;
      }
    }
    return false;
  }
};

// Users of the induction variable are recorded with an empty SliceInfo -- they
// consume an affine index rather than a slice.
static bool
isAffineIndexOnlyUser(ArrayRef<SliceInfo<stablehlo::DynamicSliceOp>> slices) {
  return !slices.empty() &&
         llvm::all_of(slices,
                      [](const SliceInfo<stablehlo::DynamicSliceOp> &slice) {
                        return !slice.sliceOp;
                      });
}

LogicalResult GreedyWhileLoopBatchFission::matchAndRewriteImpl(
    stablehlo::WhileOp whileOp, PatternRewriter &rewriter) const {
  auto info = WhileLoopInfo(whileOp);
  auto computeInfoSuccess = info.computeInfo();
  if (computeInfoSuccess.failed())
    return computeInfoSuccess;

  // TODO: the only actual restriction is that the total loop iterations be
  // constant and the indexing must be affine
  if (!info.isValid() || !info.isConstant())
    return failure();

  // A loop that never runs (an inner loop whose bound became constant when
  // the outer loop was unrolled) has nothing to batch; leave it for
  // canonicalization instead of building zero-sized tensors.
  if (info.getConstantNumIters() <= 0)
    return rewriter.notifyMatchFailure(whileOp, "loop runs no iterations");

  auto &invariance = info.getInvariance();
  auto &whileBody = whileOp.getBody().front();

  auto &affineIndexInfoMap = info.getAffineIndexInfo();

  auto parentFunc = whileOp->getParentOp();
  if (!parentFunc)
    return rewriter.notifyMatchFailure(whileOp, "parent function not found");

  // Find all dynamic slices in the loop body that meet the criteria:
  // 1. All slice variables are constant across iterations
  // 2. Only one variable in the body is a direct descendant of the induction
  // variable
  SmallPtrSet<Operation *, 8> seenOps;
  SmallVector<SliceInfo<stablehlo::DynamicSliceOp>> candidateSlices;

  for (auto &[value, affineIndexInfo] : affineIndexInfoMap) {
    for (auto user : value.getUsers()) {
      if (user->getBlock() != &whileBody || seenOps.contains(user)) {
        continue;
      }

      seenOps.insert(user);

      if (auto sliceOp = dyn_cast<stablehlo::DynamicSliceOp>(user)) {
        auto result = isDynamicSliceValidForBatching(sliceOp, info, invariance,
                                                     whileBody, whileOp);

        if (isValidForBatchingResult(result.result)) {
          candidateSlices.push_back(SliceInfo<stablehlo::DynamicSliceOp>{
              sliceOp, result.dimensions, false, std::nullopt});
        }
      }
    }
  }

  // Create a map of user operations to their corresponding dynamic slices
  llvm::MapVector<Operation *,
                  SmallVector<SliceInfo<stablehlo::DynamicSliceOp>>>
      userOpToSlicesMap;
  for (auto ds : candidateSlices) {
    for (auto op : ds.sliceOp->getUsers()) {
      if (isa<stablehlo::ReshapeOp>(op)) {
        auto operandTy = cast<RankedTensorType>(op->getOperand(0).getType());
        auto resultTy = cast<RankedTensorType>(op->getResult(0).getType());

        std::optional<SmallVector<int64_t>> reshapeShape;
        if (!areValidInsertionDims(resultTy, operandTy, ds.dimensions)) {
          reshapeShape = llvm::to_vector(resultTy.getShape());
        }

        for (auto user : op->getUsers()) {
          if (avoidBatching(user)) {
            continue;
          }

          userOpToSlicesMap[user].push_back(
              SliceInfo<stablehlo::DynamicSliceOp>{ds.sliceOp, ds.dimensions,
                                                   true, reshapeShape});
        }
      } else {
        if (avoidBatching(op)) {
          continue;
        }
        userOpToSlicesMap[op].push_back(ds);
      }
    }
  }

  // for certain operations on index variables it is more efficient to hoist
  // those out of the loop and then perform indirect indexing
  for (auto &[val, info] : affineIndexInfoMap) {
    for (auto user : val.getUsers()) {
      if (avoidBatching(user)) {
        continue;
      }

      if (isa<stablehlo::CompareOp, stablehlo::BroadcastInDimOp>(user)) {
        userOpToSlicesMap[user].push_back(
            SliceInfo<stablehlo::DynamicSliceOp>{});
      }
    }
  }

  if (userOpToSlicesMap.empty()) {
    return failure();
  }

  // Never fission a checkpoint segment loop. Batching trades memory for
  // parallelism by computing every iteration at once; for a loop that
  // checkpointed reverse-mode AD created specifically to keep only one segment
  // live, that rebuilds the very tape the recompute was paying to avoid. Such a
  // loop only becomes eligible in the first place when the segment length
  // divides the trip count evenly (LoopCheckpointing::segmentLength returns the
  // constant nInner rather than a select), so without this guard peak memory
  // silently depends on that divisibility.
  if (isOrContainsNonMaterializableLoop(whileOp))
    return rewriter.notifyMatchFailure(whileOp, "non-materializable loop");

  bool anyOpRewritten = false;
  SmallPtrSet<Operation *, 8> alreadyHoisted;

  SmallVector<HoistableSliceComputation, 2> profitable;
  HoistableSliceComputation::LoopContext computationCtx(
      whileOp, info, invariance, candidateSlices, userOpToSlicesMap);
  for (auto &slice : candidateSlices) {
    HoistableSliceComputation computation(computationCtx, slice);
    computation.grow();

    if (computation.isProfitable()) {
      profitable.push_back(std::move(computation));
    }
  }

  for (auto &computation : profitable) {
    if (computation.hoistOut(rewriter, alreadyHoisted).succeeded()) {
      anyOpRewritten = true;
    }
  }

  for (auto &[op, slices] : userOpToSlicesMap) {
    if (!alreadyHoisted.count(op) && isAffineIndexOnlyUser(slices)) {
      alreadyHoisted.insert(op);
      if (liftOperationByBatching(rewriter, whileOp, slices, op, info,
                                  invariance)) {
        anyOpRewritten = true;
      } else if (liftReduceLikeOperation(rewriter, whileOp, slices, op, info,
                                         invariance)) {
        anyOpRewritten = true;
      }
    }
  }

  return success(anyOpRewritten);
};

GreedyWhileLoopBatchFission::ValidBatchingInfo
GreedyWhileLoopBatchFission::isDynamicSliceValidForBatching(
    stablehlo::DynamicSliceOp sliceOp, mlir::enzyme::WhileLoopInfo &loopInfo,
    mlir::enzyme::WhileLoopInvariance &invariance, Block &whileBody,
    stablehlo::WhileOp whileOp) const {
  auto operand = sliceOp.getOperand();
  auto &affineIndexInfoMap = loopInfo.getAffineIndexInfo();

  if (operand.getParentBlock() == &whileBody) {
    auto failureRetVal = ValidBatchingInfo{
        IsValidForBatchingResult::OPERAND_NOT_ACCESSIBLE_FROM_PARENT, {}};
    if (auto blockArg = dyn_cast<BlockArgument>(operand)) {
      auto terminator = whileBody.getTerminator();
      if (!terminator ||
          terminator->getOperand(blockArg.getArgNumber()) != operand) {
        return failureRetVal;
      }
    } else {
      return failureRetVal;
    }
  }

  SmallVector<int64_t> dimensions;
  auto sliceSizes = sliceOp.getSliceSizes();

  for (auto [i, startIndex] : llvm::enumerate(sliceOp.getStartIndices())) {
    if (affineIndexInfoMap.contains(startIndex) && sliceSizes[i] == 1) {
      dimensions.push_back(i);
      continue;
    }

    if (invariance.isConstantAcrossIterations(startIndex)) {
      continue;
    }

    return ValidBatchingInfo{IsValidForBatchingResult::DYNAMIC_START_INDEX, {}};
  }

  if (dimensions.empty())
    return ValidBatchingInfo{
        IsValidForBatchingResult::NO_INDUCTION_VARIABLE_DETECTED, {}};

  // We should have exactly one index from the body, and it should be
  // a descendant of the induction variable
  return ValidBatchingInfo{IsValidForBatchingResult::VALID, dimensions};
}

bool traverseOperandsForHoisting(
    ArrayRef<Value> operands, stablehlo::WhileOp whileOp,
    ArrayRef<SliceInfo<stablehlo::DynamicSliceOp>> slices, WhileLoopInfo &info,
    WhileLoopInvariance &invariance,
    SmallVectorImpl<BatchLiftingMode> &batchLiftingModes,
    SmallVectorImpl<Value> &batchOperands,
    SmallVectorImpl<SmallVector<int64_t>> &sliceDims,
    SmallVectorImpl<int64_t> &hoistedDims,
    SmallVectorImpl<SliceInfo<stablehlo::DynamicSliceOp>> &mappedSliceInfos,
    DenseMap<Value, SmallVector<Operation *>> &hoistMap) {
  auto &affineIndexInfoMap = info.getAffineIndexInfo();

  batchLiftingModes.resize(operands.size());
  batchOperands.resize(operands.size());
  sliceDims.resize(operands.size());
  hoistedDims.resize(operands.size());
  mappedSliceInfos.resize(operands.size());

  for (auto [i, operand] : llvm::enumerate(operands)) {
    Value outerValue;
    SmallVector<Operation *> canBeHoisted;
    if (invariance.isConstantAcrossIterations(operand, outerValue,
                                              canBeHoisted)) {
      if (outerValue) {
        SplatElementsAttr splat;
        if (matchPattern(operand, m_Constant(&splat))) {
          batchLiftingModes[i] = BatchLiftingMode::CONSTANT;
        } else {
          batchLiftingModes[i] = BatchLiftingMode::DEFINED_OUTSIDE_WHILE;
        }
        batchOperands[i] = outerValue;
      } else {
        hoistMap[operand] = canBeHoisted;
        hoistedDims[i] = cast<mlir::OpResult>(operand).getResultNumber();
        batchLiftingModes[i] = BatchLiftingMode::NEEDS_HOISTING_OUTSIDE_WHILE;
        batchOperands[i] = operand;
      }
      continue;
    }

    if (affineIndexInfoMap.contains(operand) &&
        !cast<RankedTensorType>(operand.getType())
             .getElementType()
             .isInteger(1)) {
      batchLiftingModes[i] = BatchLiftingMode::AFFINE_INDEX;
      batchOperands[i] = operand;
      continue;
    }

    auto defOp = operand.getDefiningOp();
    if (!defOp) {
      return false;
    }

    Operation *dsOp;
    bool mustBeIntermediateReshape = false;
    if (auto reshapeOp = dyn_cast<stablehlo::ReshapeOp>(defOp)) {
      mustBeIntermediateReshape = true;
      dsOp = reshapeOp.getOperand().getDefiningOp();
    } else {
      dsOp = defOp;
    }

    if (!dsOp) {
      return false;
    }

    if (auto ds = dyn_cast<stablehlo::DynamicSliceOp>(dsOp)) {
      auto itr = llvm::find_if(
          slices, [&](const SliceInfo<stablehlo::DynamicSliceOp> &info) {
            return info.sliceOp == ds;
          });
      if (itr != slices.end()) {
        batchLiftingModes[i] = BatchLiftingMode::DYNAMIC_SLICE;
        sliceDims[i] = itr->dimensions;

        auto dsOperand = ds->getOperand(0);
        if (definedOutside(dsOperand, whileOp)) {
          batchOperands[i] = dsOperand;
        } else {
          auto blockArg = dyn_cast<BlockArgument>(dsOperand);
          assert(blockArg && "expected block arg");
          batchOperands[i] = whileOp->getOperand(blockArg.getArgNumber());
        }

        mappedSliceInfos[i] = *itr;
        if (mustBeIntermediateReshape && !itr->intermediateReshape) {
          return false;
        }
        continue;
      } else {
        return false;
      }
    }

    return false;
  }

  return true;
}

// `v` as the value of every iteration of a loop of `numIters` iterations:
// broadcast along a new leading dimension.
static Value broadcastToIterations(OpBuilder &builder, Location loc, Value v,
                                   int64_t numIters) {
  auto ty = cast<RankedTensorType>(v.getType());
  SmallVector<int64_t> shape{numIters};
  llvm::append_range(shape, ty.getShape());
  SmallVector<int64_t> mapping(ty.getRank());
  std::iota(mapping.begin(), mapping.end(), 1);
  return stablehlo::BroadcastInDimOp::create(
      builder, loc, RankedTensorType::get(shape, ty.getElementType()), v,
      builder.getDenseI64ArrayAttr(mapping));
}

LogicalResult constructNewOperandsForHoistedOp(
    PatternRewriter &rewriter, stablehlo::WhileOp whileOp, WhileLoopInfo &info,
    SmallVectorImpl<BatchLiftingMode> &batchLiftingModes,
    SmallVectorImpl<Value> &batchOperands,
    SmallVectorImpl<SmallVector<int64_t>> &sliceDims,
    SmallVectorImpl<int64_t> &hoistedDims,
    SmallVectorImpl<SliceInfo<stablehlo::DynamicSliceOp>> &mappedSliceInfos,
    DenseMap<Value, Value> &hoistedValues, SmallVectorImpl<Value> &newOperands,
    bool batchConstants = false) {
  newOperands.clear();

  for (auto [consType, baseOp, sliceDim, sliceInfo, hoistDim] :
       llvm::zip_equal(batchLiftingModes, batchOperands, sliceDims,
                       mappedSliceInfos, hoistedDims)) {
    auto operandType = cast<RankedTensorType>(baseOp.getType());
    int operandRank = cast<RankedTensorType>(baseOp.getType()).getRank();

    auto broadcastValue = [&](Value operand) {
      return broadcastToIterations(rewriter, whileOp->getLoc(), operand,
                                   info.getConstantNumIters());
    };

    switch (consType) {
    case BatchLiftingMode::DYNAMIC_SLICE: {
      // hoist the dynamic slice out of the loop and replace the sliceDim
      // with full slice.
      Value newSlice;
      bool successfulHoist = info.hoistOperationFromLoop(
          rewriter, baseOp, sliceInfo.sliceOp, sliceDim, newSlice);
      if (!successfulHoist) {
        return failure();
      }
      auto originalShape =
          cast<RankedTensorType>(sliceInfo.sliceOp.getType()).getShape();

      auto DSType = cast<RankedTensorType>(newSlice.getType());
      SmallVector<int64_t> permutation(DSType.getRank());
      permutation[0] = sliceDim[0];
      for (size_t i = 0; i < sliceDim[0]; i++)
        permutation[i + 1] = i;
      for (size_t i = sliceDim[0] + 1; i < DSType.getRank(); i++)
        permutation[i] = i;

      Value newOperand = stablehlo::TransposeOpCreate(
          rewriter, whileOp->getLoc(), newSlice, permutation);

      bool applyReshape = true;
      SmallVector<int64_t> reshapeShape;
      if (sliceInfo.intermediateReshape) {
        if (sliceInfo.explicitReshapeShape.has_value()) {
          reshapeShape = sliceInfo.explicitReshapeShape.value();
          reshapeShape.insert(reshapeShape.begin(), info.getConstantNumIters());
        } else {
          applyReshape = false;
        }
      } else {
        reshapeShape = llvm::to_vector(originalShape);
        reshapeShape.insert(reshapeShape.begin(), info.getConstantNumIters());
        for (auto dim : sliceDim)
          reshapeShape[dim + 1] = 1;
      }

      if (applyReshape) {
        newOperand = stablehlo::ReshapeOpCreate(rewriter, whileOp->getLoc(),
                                                newOperand, reshapeShape);
      }

      newOperands.push_back(newOperand);
      break;
    }
    case BatchLiftingMode::NEEDS_HOISTING_OUTSIDE_WHILE: {
      newOperands.push_back(broadcastValue(hoistedValues[baseOp]));
      break;
    }
    case BatchLiftingMode::DEFINED_OUTSIDE_WHILE: {
      newOperands.push_back(broadcastValue(baseOp));
      break;
    }
    case BatchLiftingMode::CONSTANT: {
      if (batchConstants) {
        newOperands.push_back(broadcastValue(baseOp));
      }
      break; // copied into the function body no need to include in operands
    }
    case BatchLiftingMode::AFFINE_INDEX: {
      SmallVector<int64_t> loopIndicesShape(operandRank + 1, 1);
      loopIndicesShape[0] = info.getConstantNumIters();

      auto hoistedTy =
          RankedTensorType::get(loopIndicesShape, operandType.getElementType());
      Value loopIndices =
          stablehlo::IotaOp::create(rewriter, whileOp->getLoc(), hoistedTy, 0);

      auto createConst = [&](int64_t val) {
        return stablehlo::ConstantOp::create(
            rewriter, whileOp->getLoc(), hoistedTy,
            cast<ElementsAttr>(makeAttr(hoistedTy, val)));
      };

      auto startVal = createConst(info.getConstantStart().value());
      auto stepVal = createConst(info.getConstantStep().value());
      loopIndices = stablehlo::AddOp::create(
          rewriter, whileOp->getLoc(), loopIndices,
          stablehlo::MulOp::create(rewriter, whileOp->getLoc(), stepVal,
                                   startVal));

      auto affineIndexInfo = info.getAffineIndexInfo().lookup(baseOp);
      auto scale = createConst(affineIndexInfo.scale.getSExtValue());
      auto offset = createConst(affineIndexInfo.offset.getSExtValue());
      auto res = stablehlo::AddOp::create(
          rewriter, whileOp->getLoc(),
          stablehlo::MulOp::create(rewriter, whileOp->getLoc(), scale,
                                   loopIndices),
          offset);
      newOperands.push_back(res);
      break;
    }
    }
  }

  return success();
}

bool liftReduceLikeOperation(
    PatternRewriter &rewriter, stablehlo::WhileOp whileOp,
    ArrayRef<SliceInfo<stablehlo::DynamicSliceOp>> slices, Operation *op,
    WhileLoopInfo &info, WhileLoopInvariance &invariance) {
  // we can hoist `sub` / `div` by emitting a `neg` / `reciprocal` and then
  // apply the hoisting. note that this only applies if the LHS is the loop
  // caried dependency
  bool specialOps = isa<stablehlo::SubtractOp, stablehlo::DivOp>(op);
  if (!specialOps && !stablehlo::canFuseIntoReduce(op)) {
    return false;
  }

  auto result = op->getResult(0);
  if (!llvm::hasSingleElement(result.getUsers())) {
    return false;
  }

  auto returnOp = dyn_cast<stablehlo::ReturnOp>(*result.getUsers().begin());
  if (!returnOp || returnOp != whileOp.getBody().front().getTerminator()) {
    return false;
  }

  auto lhs = op->getOperand(0);
  auto rhs = op->getOperand(1);

  bool isLhsLoopCarriedDep = false, isRhsLoopCarriedDep = false;
  int64_t argIdx = -1;
  if (auto lhsBlockArg = dyn_cast<BlockArgument>(lhs)) {
    if (lhsBlockArg.getOwner() == &whileOp.getBody().front() &&
        returnOp->getOperand(lhsBlockArg.getArgNumber()) == result) {
      argIdx = lhsBlockArg.getArgNumber();
      isLhsLoopCarriedDep = true;
    }
  }
  if (auto rhsBlockArg = dyn_cast<BlockArgument>(rhs)) {
    if (rhsBlockArg.getOwner() == &whileOp.getBody().front() &&
        returnOp->getOperand(rhsBlockArg.getArgNumber()) == result) {
      argIdx = rhsBlockArg.getArgNumber();
      isRhsLoopCarriedDep = true;
    }
  }

  if (isLhsLoopCarriedDep == isRhsLoopCarriedDep) {
    return false; // atmost one of lhs/rhs must be loop carried dep
  }
  if (specialOps && isRhsLoopCarriedDep) { // only lhs can be loop carried dep
    return false;
  }

  // Only now does argIdx hold the position the carried value came from: it is
  // set by whichever of the two branches above found one, and asking about it
  // before they have agreed on exactly one reads it unset.
  // while dead args is needed to clean this up
  if (argIdx >= whileOp->getNumResults() ||
      whileOp->getResult(argIdx).getUsers().empty()) {
    return false;
  }

  Value otherOperand = isLhsLoopCarriedDep ? rhs : lhs;

  SmallVector<BatchLiftingMode> batchLiftingModes;
  SmallVector<Value> batchOperands;
  SmallVector<SmallVector<int64_t>> sliceDims;
  SmallVector<int64_t> hoistedDims;
  SmallVector<SliceInfo<stablehlo::DynamicSliceOp>> mappedSliceInfos;
  DenseMap<Value, SmallVector<Operation *>> hoistMap;

  SmallVector<Value> opOperands = {otherOperand};

  if (!traverseOperandsForHoisting(
          opOperands, whileOp, slices, info, invariance, batchLiftingModes,
          batchOperands, sliceDims, hoistedDims, mappedSliceInfos, hoistMap)) {
    return false;
  }

  rewriter.setInsertionPoint(whileOp);
  DenseMap<Value, Value> hoistedValues;
  hoistChainOfOps(hoistMap, rewriter, whileOp, info, hoistedValues);

  SmallVector<Value> newOperands;
  if (!constructNewOperandsForHoistedOp(
           rewriter, whileOp, info, batchLiftingModes, batchOperands, sliceDims,
           hoistedDims, mappedSliceInfos, hoistedValues, newOperands, true)
           .succeeded()) {
    return false;
  }

  auto whileOperand = whileOp->getOperand(argIdx);

  auto elemType =
      cast<RankedTensorType>(whileOperand.getType()).getElementType();

  Value reduceInput = newOperands[0];
  OperationName opName = op->getName();
  if (specialOps) {
    if (isa<stablehlo::SubtractOp>(op)) {
      reduceInput =
          stablehlo::NegOp::create(rewriter, op->getLoc(), reduceInput);
      opName = OperationName("stablehlo.add", op->getContext());
    } else if (isa<stablehlo::DivOp>(op)) {
      auto numerator = stablehlo::ConstantOp::create(
          rewriter, op->getLoc(),
          cast<ElementsAttr>(makeAttr(reduceInput.getType(), 1)));
      reduceInput = stablehlo::DivOp::create(rewriter, op->getLoc(), numerator,
                                             reduceInput);
      opName = OperationName("stablehlo.multiply", op->getContext());
    } else {
      llvm_unreachable("unhandled special op");
    }
  }

  Value initVal;

  if (specialOps) {
    TypeSwitch<Operation *>(op)
        .Case<stablehlo::SubtractOp>([&](auto op) {
          initVal = stablehlo::getIdentityValueForOp<stablehlo::AddOp>(
              rewriter, op->getLoc(), elemType);
        })
        .Case<stablehlo::DivOp>([&](auto op) {
          initVal = stablehlo::getIdentityValueForOp<stablehlo::MulOp>(
              rewriter, op->getLoc(), elemType);
        });
  } else {
    initVal = stablehlo::getIdentityValue(
        rewriter, op->getLoc(),
        cast<RankedTensorType>(otherOperand.getType()).getElementType(), op);
  }

  auto reduceOp = stablehlo::ReduceOp::create(
      rewriter, whileOp->getLoc(),
      TypeRange{whileOp->getResult(argIdx).getType()}, ValueRange{reduceInput},
      ValueRange{initVal}, rewriter.getDenseI64ArrayAttr({0}));

  auto scalarType = RankedTensorType::get({}, elemType);
  Block *block = rewriter.createBlock(&reduceOp.getBody());
  block->addArgument(scalarType, whileOp->getLoc());
  block->addArgument(scalarType, whileOp->getLoc());

  {
    IRRewriter::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(block);
    OperationState state(op->getLoc(), opName);
    state.addTypes(TypeRange{scalarType});
    state.addOperands(ValueRange{block->getArgument(0), block->getArgument(1)});
    // Create the operation from the state.
    auto *newOp = mlir::Operation::create(state);
    rewriter.insert(newOp);
    stablehlo::ReturnOp::create(rewriter, op->getLoc(), newOp->getResults());
  }

  rewriter.setInsertionPointAfter(reduceOp);
  OperationState finalResState(whileOp->getLoc(), opName);
  finalResState.addTypes(TypeRange{whileOp->getResult(argIdx).getType()});
  finalResState.addOperands(ValueRange{reduceOp->getResult(0), whileOperand});
  auto *finalResOp = mlir::Operation::create(finalResState);
  rewriter.insert(finalResOp);

  rewriter.replaceAllUsesWith(whileOp->getResult(argIdx),
                              finalResOp->getResult(0));
  return true;
}

bool raiseDynamicSliceToGather(
    PatternRewriter &rewriter, stablehlo::WhileOp whileOp,
    ArrayRef<SliceInfo<stablehlo::DynamicSliceOp>> slices,
    stablehlo::DynamicSliceOp dsOp, WhileLoopInfo &info,
    WhileLoopInvariance &invariance) {
  // Pattern: x[..., y[idx], z[idx], ...] where idx is an affine function of
  // the loop induction variable. We need to:
  // 1. Hoist the computation of y[idx], z[idx], etc. for all loop iterations
  // 2. Create a gather operation from x using those indices
  // 3. Replace dsOp uses with a dynamic slice into the gather result

  // Find all start indices that are dependent on the loop and come from inner
  // dynamic slices (through possible reshape)
  SmallVector<int64_t> dependentDims;
  SmallVector<Value> innerSliceOperands;
  SmallVector<SliceInfo<stablehlo::DynamicSliceOp>> innerSliceInfos;

  for (auto [i, startIndex] : llvm::enumerate(dsOp.getStartIndices())) {
    // Use traverseOperandsForHoisting to classify this operand
    SmallVector<BatchLiftingMode> modes;
    SmallVector<Value> operands;
    SmallVector<SmallVector<int64_t>> dims;
    SmallVector<int64_t> hoisted;
    SmallVector<SliceInfo<stablehlo::DynamicSliceOp>> mapped;
    DenseMap<Value, SmallVector<Operation *>> hoistMap;

    SmallVector<Value> singleOperand = {startIndex};
    if (!traverseOperandsForHoisting(singleOperand, whileOp, slices, info,
                                     invariance, modes, operands, dims, hoisted,
                                     mapped, hoistMap)) {
      return false;
    }

    if (modes[0] == BatchLiftingMode::DYNAMIC_SLICE) {
      dependentDims.push_back(i);
      innerSliceOperands.push_back(operands[0]);
      innerSliceInfos.push_back(mapped[0]);
    }
  }

  if (dependentDims.empty()) {
    return false;
  }

  // Get outer operand - it must be constant across iterations (loop invariant)
  Value outerOperand;
  Value dsOperand = dsOp.getOperand();
  SmallVector<Operation *> canBeHoisted;
  if (!invariance.isConstantAcrossIterations(dsOperand, outerOperand,
                                             canBeHoisted)) {
    return false;
  }

  // Decide every hoist before creating anything (see liftOperationByBatching).
  for (auto [operand, sliceInfo] :
       llvm::zip_equal(innerSliceOperands, innerSliceInfos)) {
    if (!info.canHoistOperationFromLoop(operand, sliceInfo.sliceOp,
                                        sliceInfo.dimensions))
      return false;
  }

  // Every non-dependent start index must be constant across iterations. The
  // gather window starts there, so the ones not known to be zero are hoisted
  // and become extra columns of the gather indices.
  SmallVector<int64_t> invariantDims;
  SmallVector<Value> invariantStarts;
  DenseMap<Value, SmallVector<Operation *>> invariantHoistMap;
  for (auto [i, startIndex] : llvm::enumerate(dsOp.getStartIndices())) {
    if (llvm::is_contained(dependentDims, i)) {
      continue;
    }
    Value outerStart;
    SmallVector<Operation *> startCanBeHoisted;
    if (!invariance.isConstantAcrossIterations(startIndex, outerStart,
                                               startCanBeHoisted)) {
      return false;
    }
    if (matchPattern(startIndex, m_Zero()))
      continue;
    invariantDims.push_back(i);
    invariantStarts.push_back(outerStart);
    if (!outerStart)
      invariantHoistMap[startIndex] = startCanBeHoisted;
  }

  rewriter.setInsertionPoint(whileOp);

  if (!outerOperand) {
    // The operand is defined inside the loop but is hoistable - hoist it
    DenseMap<Value, SmallVector<Operation *>> hoistMap;
    hoistMap[dsOperand] = canBeHoisted;
    DenseMap<Value, Value> hoistedValues;
    hoistChainOfOps(hoistMap, rewriter, whileOp, info, hoistedValues);
    outerOperand = hoistedValues[dsOperand];
  }

  if (!invariantHoistMap.empty()) {
    DenseMap<Value, Value> hoistedValues;
    hoistChainOfOps(invariantHoistMap, rewriter, whileOp, info, hoistedValues);
    for (size_t k = 0; k < invariantDims.size(); k++) {
      if (!invariantStarts[k])
        invariantStarts[k] =
            hoistedValues[dsOp.getStartIndices()[invariantDims[k]]];
    }
  }

  int64_t numIters = info.getConstantNumIters();
  Location loc = dsOp.getLoc();

  // Step 1: Hoist each inner slice operand and construct the gather indices
  // We need to gather all indices for all loop iterations and concatenate them.
  SmallVector<Value> hoistedIndicesList;
  Type hoistedIndicesElemTy;

  for (size_t idx = 0; idx < dependentDims.size(); idx++) {
    Value hoistedIndices;
    if (!info.hoistOperationFromLoop(
            rewriter, innerSliceOperands[idx], innerSliceInfos[idx].sliceOp,
            innerSliceInfos[idx].dimensions, hoistedIndices)) {
      return false;
    }

    auto hoistedTy = cast<RankedTensorType>(hoistedIndices.getType());
    if (idx == 0) {
      hoistedIndicesElemTy = hoistedTy.getElementType();
    }

    // Reshape to [numIters, 1] for use as gather indices
    SmallVector<int64_t> reshapeShape = {numIters, 1};

    // Convert type if needed
    if (hoistedTy.getElementType() != hoistedIndicesElemTy) {
      hoistedIndices = stablehlo::ConvertOp::create(
          rewriter, loc,
          RankedTensorType::get(hoistedTy.getShape(), hoistedIndicesElemTy),
          hoistedIndices);
    }

    Value reshaped =
        stablehlo::ReshapeOpCreate(rewriter, loc, hoistedIndices, reshapeShape);
    hoistedIndicesList.push_back(reshaped);
  }

  // The invariant start indices are the same in every row.
  auto indexColumnTy =
      RankedTensorType::get({numIters, 1}, hoistedIndicesElemTy);
  for (Value start : invariantStarts) {
    auto startTy = cast<RankedTensorType>(start.getType());
    if (startTy.getElementType() != hoistedIndicesElemTy) {
      start = stablehlo::ConvertOp::create(
          rewriter, loc, RankedTensorType::get({}, hoistedIndicesElemTy),
          start);
    }
    hoistedIndicesList.push_back(
        stablehlo::BroadcastInDimOp::create(rewriter, loc, indexColumnTy, start,
                                            rewriter.getDenseI64ArrayAttr({})));
  }

  // Concatenate all hoisted indices along the last dimension
  Value gatherIndices;
  if (hoistedIndicesList.size() == 1) {
    gatherIndices = hoistedIndicesList[0];
  } else {
    // Result shape: [numIters, numDependentDims + numInvariantDims]
    SmallVector<int64_t> concatShape = {numIters,
                                        (int64_t)hoistedIndicesList.size()};
    auto concatTy = RankedTensorType::get(concatShape, hoistedIndicesElemTy);
    gatherIndices = stablehlo::ConcatenateOp::create(
        rewriter, loc, concatTy, hoistedIndicesList, /*dimension=*/1);
  }

  // Step 2: Create the gather operation from the outer operand
  auto outerOperandTy = cast<RankedTensorType>(outerOperand.getType());
  auto dsSliceSizes = dsOp.getSliceSizes();

  // The gather slice sizes: dependent dimensions get 1, others get original
  SmallVector<int64_t> gatherSliceSizes;
  for (size_t i = 0; i < dsSliceSizes.size(); i++) {
    if (llvm::is_contained(dependentDims, i)) {
      gatherSliceSizes.push_back(1);
    } else {
      gatherSliceSizes.push_back(dsSliceSizes[i]);
    }
  }

  // offsetDims: output dimensions corresponding to non-collapsed slice dims
  // Start at 1 since batch dim is at position 0, then consecutive for each
  // non-collapsed dimension
  SmallVector<int64_t> offsetDims;
  int64_t offsetDimIdx = 1; // Start after the batch dimension
  for (size_t i = 0; i < outerOperandTy.getRank(); i++) {
    if (!llvm::is_contained(dependentDims, i)) {
      offsetDims.push_back(offsetDimIdx);
      offsetDimIdx++;
    }
  }

  // collapsedSliceDims: the dimensions we're indexing into
  SmallVector<int64_t> collapsedSliceDims = llvm::to_vector(dependentDims);

  // startIndexMap: maps index vector dimensions to operand dimensions, in the
  // order the index columns were concatenated
  SmallVector<int64_t> startIndexMap = llvm::to_vector(dependentDims);
  llvm::append_range(startIndexMap, invariantDims);

  // Calculate output shape: [numIters, ...sliceSizes for non-dependent dims...]
  SmallVector<int64_t> gatherOutputShape;
  gatherOutputShape.push_back(numIters);
  for (size_t i = 0; i < dsSliceSizes.size(); i++) {
    if (!llvm::is_contained(dependentDims, i)) {
      gatherOutputShape.push_back(dsSliceSizes[i]);
    }
  }

  auto gatherResultTy =
      RankedTensorType::get(gatherOutputShape, outerOperandTy.getElementType());

  auto gatherOp = stablehlo::GatherOp::create(
      rewriter, loc, gatherResultTy, outerOperand, gatherIndices,
      stablehlo::GatherDimensionNumbersAttr::get(
          rewriter.getContext(),
          /*offsetDims=*/offsetDims,
          /*collapsedSliceDims=*/collapsedSliceDims,
          /*operandBatchingDims=*/{},
          /*startIndicesBatchingDims=*/{},
          /*startIndexMap=*/startIndexMap,
          /*indexVectorDim=*/1),
      gatherSliceSizes);

  // Step 3: Replace the dsOp with a dynamic slice into the gather result
  // The dynamic slice will index using the loop induction variable
  rewriter.setInsertionPointAfter(dsOp);

  auto inductionVar = info.getInductionVariable();
  auto inductionVarType = cast<RankedTensorType>(inductionVar.getType());

  // Compute the index for the dynamic slice
  Value sliceIndex;
  if (info.isConstantStart() && info.getConstantStart() == 0) {
    sliceIndex = inductionVar;
  } else {
    sliceIndex = stablehlo::SubtractOp::create(rewriter, loc, inductionVar,
                                               info.getStart());
  }
  if (!info.isStepOne()) {
    sliceIndex = stablehlo::DivOp::create(rewriter, loc, sliceIndex,
                                          info.getStep(rewriter));
  }

  // Convert sliceIndex to the same type as gather indices if needed
  if (inductionVarType.getElementType() != hoistedIndicesElemTy) {
    auto newIndexTy = RankedTensorType::get({}, hoistedIndicesElemTy);
    sliceIndex =
        stablehlo::ConvertOp::create(rewriter, loc, newIndexTy, sliceIndex);
  }

  // Create constZero with the same type as sliceIndex (after conversion)
  auto sliceIndexTy = cast<RankedTensorType>(sliceIndex.getType());
  auto constZero = stablehlo::ConstantOp::create(
      rewriter, loc, sliceIndexTy,
      cast<ElementsAttr>(makeAttr(sliceIndexTy, 0)));
  // Build the start indices for dynamic slice
  SmallVector<Value> dynSliceStarts;
  dynSliceStarts.push_back(sliceIndex);
  for (size_t i = 0; i < dsSliceSizes.size(); i++) {
    if (!llvm::is_contained(dependentDims, i)) {
      dynSliceStarts.push_back(constZero);
    }
  }

  // Build the slice sizes (1 for the batch dim, original sizes for others)
  SmallVector<int64_t> dynSliceSizes;
  dynSliceSizes.push_back(1);
  for (size_t i = 0; i < dsSliceSizes.size(); i++) {
    if (!llvm::is_contained(dependentDims, i)) {
      dynSliceSizes.push_back(dsSliceSizes[i]);
    }
  }

  auto dynSlice = stablehlo::DynamicSliceOpCreate(
      rewriter, loc, gatherOp.getResult(), dynSliceStarts, dynSliceSizes);

  // Reshape to match the original dsOp output type
  auto replacement = stablehlo::ReshapeOpCreate(
      rewriter, loc, dynSlice, cast<ShapedType>(dsOp.getType()).getShape());
  rewriter.replaceOp(dsOp, replacement);
  invariance.invalidate();
  return true;
}

bool liftOperationByBatching(
    PatternRewriter &rewriter, stablehlo::WhileOp whileOp,
    ArrayRef<SliceInfo<stablehlo::DynamicSliceOp>> slices, Operation *op,
    WhileLoopInfo &info, WhileLoopInvariance &invariance) {
  if (op->use_empty())
    return false;

  int64_t numIters = info.getConstantNumIters();
  SmallVector<Type> outputTypes;
  if (!collectBatchedResultTypes(op, numIters, outputTypes))
    return false;

  auto moduleOp = op->getParentOfType<ModuleOp>();

  SmallVector<BatchLiftingMode> batchLiftingModes;
  SmallVector<Value> batchOperands;
  SmallVector<SmallVector<int64_t>> sliceDims;
  SmallVector<int64_t> hoistedDims;
  SmallVector<SliceInfo<stablehlo::DynamicSliceOp>> mappedSliceInfos;
  DenseMap<Value, SmallVector<Operation *>> hoistMap;

  // The op's regions may read the loop body, as a scatter that writes a
  // constant made there does. The wrapper the lift clones the op into can
  // take a constant along and nothing else; decided here, before anything is
  // built.
  if (!::utils::regionsCaptureOnlyConstants(op))
    return false;

  auto opOperands = llvm::to_vector(op->getOperands());
  if (!traverseOperandsForHoisting(
          opOperands, whileOp, slices, info, invariance, batchLiftingModes,
          batchOperands, sliceDims, hoistedDims, mappedSliceInfos, hoistMap)) {
    return false;
  }

  // Decide every hoist before creating anything: a failed attempt must not
  // leave ops behind, or the greedy driver revisits the loop forever.
  for (auto [mode, baseOp, sliceDim, sliceInfo] : llvm::zip_equal(
           batchLiftingModes, batchOperands, sliceDims, mappedSliceInfos)) {
    if (mode == BatchLiftingMode::DYNAMIC_SLICE &&
        !info.canHoistOperationFromLoop(baseOp, sliceInfo.sliceOp, sliceDim))
      return false;
  }

  func::FuncOp func = ::utils::CreateWrapperUnbatchedFunction(
      moduleOp, rewriter, "enzymexla_unbatched_WhileLoopBatchFission_",
      batchLiftingModes, op);
  if (!func)
    return false;

  rewriter.setInsertionPoint(whileOp);

  // hoist any operations that can be hoisted
  DenseMap<Value, Value> hoistedValues;
  hoistChainOfOps(hoistMap, rewriter, whileOp, info, hoistedValues);

  SmallVector<Value> newOperands;
  if (!constructNewOperandsForHoistedOp(
           rewriter, whileOp, info, batchLiftingModes, batchOperands, sliceDims,
           hoistedDims, mappedSliceInfos, hoistedValues, newOperands)
           .succeeded()) {
    return false;
  }

  auto inductionVar = info.getInductionVariable();

  auto batchOp = enzyme::BatchOp::create(
      rewriter, whileOp->getLoc(), outputTypes,
      mlir::FlatSymbolRefAttr::get(func.getContext(), func.getName()),
      ValueRange(newOperands), rewriter.getDenseI64ArrayAttr({numIters}));

  rewriter.setInsertionPointAfter(op);

  auto inductionVarType = cast<RankedTensorType>(inductionVar.getType());
  auto constZero = stablehlo::ConstantOp::create(
      rewriter, whileOp->getLoc(), inductionVarType,
      cast<ElementsAttr>(makeAttr(inductionVarType, 0)));
  Value resIndex;
  if (info.isConstantStart() && info.getConstantStart() == 0) {
    resIndex = info.getInductionVariable();
  } else {
    resIndex = stablehlo::SubtractOp::create(rewriter, whileOp->getLoc(),
                                             info.getInductionVariable(),
                                             info.getStart());
  }
  if (!info.isStepOne()) {
    resIndex = stablehlo::DivOp::create(rewriter, whileOp->getLoc(), resIndex,
                                        info.getStep(rewriter));
  }

  for (auto [origRes, batchedRes] :
       llvm::zip_equal(op->getResults(), batchOp->getResults())) {
    if (origRes.use_empty())
      continue;
    auto origShape = cast<RankedTensorType>(origRes.getType()).getShape();
    SmallVector<Value> dynamicSliceStarts(origShape.size() + 1, constZero);
    dynamicSliceStarts[0] = resIndex;
    auto dynamicSlice = stablehlo::DynamicSliceOpCreate(
        rewriter, whileOp->getLoc(), batchedRes, dynamicSliceStarts,
        prepend(1, origShape));
    auto newReshape = stablehlo::ReshapeOpCreate(rewriter, whileOp->getLoc(),
                                                 dynamicSlice, origShape);
    rewriter.replaceAllUsesWith(origRes, newReshape);
  }
  rewriter.eraseOp(op);
  // `op` is gone and new ops now live in the body: the invariance memo must
  // not be read against them.
  invariance.invalidate();

  enzyme::batchutils::batchOperationInline(
      rewriter, batchOp, cast<FunctionOpInterface>(func.getOperation()));

  return true;
}

mlir::LogicalResult WhileElementwiseReductionToReduce::matchAndRewriteImpl(
    stablehlo::WhileOp whileOp, PatternRewriter &rewriter) const {
  auto &body = whileOp.getBody().front();
  auto term = body.getTerminator();
  if (!term) {
    return failure();
  }
  auto returnOp = dyn_cast<stablehlo::ReturnOp>(term);
  if (!returnOp) {
    return failure();
  }

  SmallVector<Operation *> candidates;
  for (size_t i = 0; i < whileOp.getNumOperands(); i++) {
    auto iterArg = body.getArgument(i);
    if (!llvm::hasSingleElement(iterArg.getUsers())) {
      continue;
    }
    auto user = *iterArg.getUsers().begin();

    if (!stablehlo::hasTraitElementwise(user) || user->getNumOperands() != 2 ||
        user->getNumResults() != 1) {
      continue;
    }

    if (user->getResult(0) != returnOp.getOperand(i)) {
      continue;
    }

    candidates.push_back(user);
  }
  if (candidates.empty())
    return failure();

  WhileLoopInfo info(whileOp);
  auto computedInfo = info.computeInfo();
  (void)computedInfo;
  if (!info.isValid() || !info.isConstant() ||
      info.getConstantNumIters() <= 0) {
    return failure();
  }

  // Same reasoning as GreedyWhileLoopBatchFission: lifting the reduction
  // materializes every iteration of the segment at once.
  if (isOrContainsNonMaterializableLoop(whileOp))
    return rewriter.notifyMatchFailure(whileOp, "non-materializable loop");

  bool anyRewritten = false;
  SmallVector<SliceInfo<stablehlo::DynamicSliceOp>> slices; // dummy
  auto &invariance = info.getInvariance();

  for (Operation *user : candidates) {
    anyRewritten |= liftReduceLikeOperation(rewriter, whileOp, slices, user,
                                            info, invariance);
  }

  return success(anyRewritten);
}

namespace {
// The combining op of a reduction a loop carries, by kind.
enum class Combine { Add, Mul, Max, Min };

// One term of the addend of a linear recurrence: `coeff` (one when null),
// a value of the iteration, times the value the reduction carried at
// position `carry` holds when the iteration starts.
struct RecurrenceTerm {
  Value coeff;
  unsigned carry;
};

// How a value the loop carries changes in one iteration. Where `keep` (a
// value of the iteration) equals `keepWhen`, the iteration leaves it as it
// was; elsewhere:
//  - Reduce: x = x combine f (f negated first when `negate`);
//  - Linear: x = x * f + sum(terms) + sum(addends);
//  - Copy: x is the value carry `source` takes in the iteration.
struct CarryStep {
  enum Kind { Invariant, Reduce, Linear, Copy } kind = Invariant;
  Value keep;
  bool keepWhen = true;
  Combine combine = Combine::Add;
  bool negate = false;
  Value f;
  SmallVector<RecurrenceTerm> terms;
  SmallVector<Value> addends;
  unsigned source = 0;
};

// What the analysis of a loop body knows: the values that depend on a carried
// value other than the counter (the recurrent ones), and the ops the
// recognized updates are made of.
struct RecurrenceBody {
  Block &body;
  unsigned ivNum;
  DenseSet<Value> recurrent;
  DenseSet<Operation *> consumed;

  bool isIterationValue(Value v) const { return !recurrent.contains(v); }
};

static std::optional<Combine> combineOf(Operation *op) {
  if (isa<stablehlo::AddOp>(op))
    return Combine::Add;
  if (isa<stablehlo::MulOp>(op))
    return Combine::Mul;
  if (isa<stablehlo::MaxOp>(op))
    return Combine::Max;
  if (isa<stablehlo::MinOp>(op))
    return Combine::Min;
  return std::nullopt;
}

// The addend of a linear recurrence, as a sum of values of the iteration and
// of reductions' values at the start of the iteration, scaled by values of
// the iteration.
static bool addendTerms(RecurrenceBody &rb, Value b, CarryStep &step) {
  if (rb.isIterationValue(b)) {
    step.addends.push_back(b);
    return true;
  }
  if (auto arg = dyn_cast<BlockArgument>(b)) {
    if (arg.getOwner() != &rb.body)
      return false;
    step.terms.push_back({Value(), arg.getArgNumber()});
    return true;
  }
  Operation *op = b.getDefiningOp();
  if (auto add = dyn_cast_or_null<stablehlo::AddOp>(op)) {
    rb.consumed.insert(op);
    return addendTerms(rb, add.getLhs(), step) &&
           addendTerms(rb, add.getRhs(), step);
  }
  if (auto mul = dyn_cast_or_null<stablehlo::MulOp>(op)) {
    for (int side = 0; side < 2; ++side) {
      auto arg = dyn_cast<BlockArgument>(mul->getOperand(side));
      Value coeff = mul->getOperand(1 - side);
      if (!arg || arg.getOwner() != &rb.body || !rb.isIterationValue(coeff))
        continue;
      rb.consumed.insert(op);
      step.terms.push_back({coeff, arg.getArgNumber()});
      return true;
    }
  }
  return false;
}

// The update of carried argument `x` in the value `u` the iteration computes
// for it: a reduction with a value of the iteration, or x times a value of
// the iteration plus an addend.
static bool updateOf(RecurrenceBody &rb, BlockArgument x, Value u,
                     CarryStep &step) {
  Operation *op = u.getDefiningOp();
  if (!op || op->getBlock() != &rb.body)
    return false;
  if (auto sub = dyn_cast<stablehlo::SubtractOp>(op)) {
    if (sub.getLhs() == x && rb.isIterationValue(sub.getRhs())) {
      rb.consumed.insert(op);
      step.kind = CarryStep::Reduce;
      step.combine = Combine::Add;
      step.negate = true;
      step.f = sub.getRhs();
      return true;
    }
    return false;
  }
  auto combine = combineOf(op);
  if (!combine)
    return false;
  for (int side = 0; side < 2; ++side) {
    Value other = op->getOperand(1 - side);
    if (op->getOperand(side) == x && rb.isIterationValue(other)) {
      rb.consumed.insert(op);
      step.kind = CarryStep::Reduce;
      step.combine = *combine;
      step.f = other;
      return true;
    }
  }
  if (*combine != Combine::Add)
    return false;
  // x * a + b, in either order
  for (int side = 0; side < 2; ++side) {
    auto mul = op->getOperand(side).getDefiningOp<stablehlo::MulOp>();
    if (!mul)
      continue;
    Value a = mul.getLhs() == x   ? mul.getRhs()
              : mul.getRhs() == x ? mul.getLhs()
                                  : Value();
    if (!a || !rb.isIterationValue(a))
      continue;
    CarryStep linear;
    linear.kind = CarryStep::Linear;
    linear.f = a;
    RecurrenceBody trial = rb;
    trial.consumed.insert(op);
    trial.consumed.insert(mul);
    if (!addendTerms(trial, op->getOperand(1 - side), linear))
      continue;
    rb.consumed = std::move(trial.consumed);
    linear.keep = step.keep;
    linear.keepWhen = step.keepWhen;
    step = std::move(linear);
    return true;
  }
  return false;
}

// The step of carried argument `x`, yielded as `y`: an update, possibly kept
// back where a value of the iteration says so.
static bool stepOf(RecurrenceBody &rb, BlockArgument x, Value y,
                   CarryStep &step) {
  if (auto sel = y.getDefiningOp<stablehlo::SelectOp>();
      sel && sel->getBlock() == &rb.body &&
      rb.isIterationValue(sel.getPred())) {
    for (int side = 0; side < 2; ++side) {
      Value kept = side == 0 ? sel.getOnTrue() : sel.getOnFalse();
      Value updated = side == 0 ? sel.getOnFalse() : sel.getOnTrue();
      if (kept != x)
        continue;
      RecurrenceBody trial = rb;
      CarryStep s;
      s.keep = sel.getPred();
      s.keepWhen = side == 0;
      if (!updateOf(trial, x, updated, s))
        continue;
      trial.consumed.insert(sel);
      rb.consumed = std::move(trial.consumed);
      step = std::move(s);
      return true;
    }
    return false;
  }
  return updateOf(rb, x, y, step);
}
} // namespace

namespace {
// The value a reduction starts from, of `ty`'s element type and shape.
static Value identityOf(OpBuilder &b, Location loc, RankedTensorType ty,
                        Combine c) {
  Type et = ty.getElementType();
  Attribute e;
  if (auto ft = dyn_cast<FloatType>(et)) {
    const auto &sem = ft.getFloatSemantics();
    APFloat v = c == Combine::Add   ? APFloat::getZero(sem)
                : c == Combine::Mul ? APFloat::getOne(sem)
                : c == Combine::Max ? APFloat::getInf(sem, /*Negative=*/true)
                                    : APFloat::getInf(sem);
    e = b.getFloatAttr(et, v);
  } else {
    unsigned w = cast<IntegerType>(et).getWidth();
    APInt v = c == Combine::Add   ? APInt(w, 0)
              : c == Combine::Mul ? APInt(w, 1)
              : c == Combine::Max ? APInt::getSignedMinValue(w)
                                  : APInt::getSignedMaxValue(w);
    e = b.getIntegerAttr(et, v);
  }
  return stablehlo::ConstantOp::create(
      b, loc,
      cast<ElementsAttr>(SplatElementsAttr::get(ty, cast<TypedAttr>(e))));
}

static Value combineValues(OpBuilder &b, Location loc, Combine c, Value x,
                           Value y) {
  switch (c) {
  case Combine::Add:
    return stablehlo::AddOp::create(b, loc, x, y);
  case Combine::Mul:
    return stablehlo::MulOp::create(b, loc, x, y);
  case Combine::Max:
    return stablehlo::MaxOp::create(b, loc, x, y);
  case Combine::Min:
    return stablehlo::MinOp::create(b, loc, x, y);
  }
  llvm_unreachable("combine");
}

// The body of a reduce or reduce_window that combines two scalars.
static void combineBody(OpBuilder &b, Location loc, Region &region,
                        Type element, Combine c) {
  OpBuilder::InsertionGuard g(b);
  auto sty = RankedTensorType::get({}, element);
  Block *blk = b.createBlock(&region, {}, {sty, sty}, {loc, loc});
  Value r = combineValues(b, loc, c, blk->getArgument(0), blk->getArgument(1));
  stablehlo::ReturnOp::create(b, loc, r);
}

// `t` combined over its leading dimension.
static Value reduceFirst(OpBuilder &b, Location loc, Value t, Combine c) {
  auto ty = cast<RankedTensorType>(t.getType());
  auto out =
      RankedTensorType::get(ty.getShape().drop_front(), ty.getElementType());
  Value init =
      identityOf(b, loc, RankedTensorType::get({}, ty.getElementType()), c);
  auto red = stablehlo::ReduceOp::create(b, loc, TypeRange{out}, ValueRange{t},
                                         ValueRange{init},
                                         b.getDenseI64ArrayAttr({0}));
  combineBody(b, loc, red.getBody(), ty.getElementType(), c);
  return red.getResult(0);
}

// The running combination of `t` along its leading dimension, of the
// elements before each (exclusive), from the front or from the back.
static Value scanFirst(OpBuilder &b, Location loc, Value t, Combine c,
                       bool fromBack) {
  auto ty = cast<RankedTensorType>(t.getType());
  int64_t n = ty.getDimSize(0), rank = ty.getRank();
  SmallVector<int64_t> window(rank, 1), ones(rank, 1), padding(2 * rank, 0);
  window[0] = n;
  padding[fromBack ? 1 : 0] = n - 1;
  Value init =
      identityOf(b, loc, RankedTensorType::get({}, ty.getElementType()), c);
  auto rw = stablehlo::ReduceWindowOp::create(
      b, loc, TypeRange{ty}, ValueRange{t}, ValueRange{init},
      b.getDenseI64ArrayAttr(window), b.getDenseI64ArrayAttr(ones),
      b.getDenseI64ArrayAttr(ones), b.getDenseI64ArrayAttr(ones),
      DenseIntElementsAttr::get(
          RankedTensorType::get({rank, 2}, b.getIntegerType(64)), padding));
  combineBody(b, loc, rw.getBody(), ty.getElementType(), c);
  // inclusive to exclusive: shift by one, the identity entering at the end
  // the scan starts from
  SmallVector<int64_t> one(ty.getShape());
  one[0] = 1;
  Value id =
      identityOf(b, loc, RankedTensorType::get(one, ty.getElementType()), c);
  SmallVector<int64_t> lo(rank, 0), hi(ty.getShape()), st(rank, 1);
  if (fromBack)
    lo[0] = 1;
  else
    hi[0] = n - 1;
  Value part = stablehlo::SliceOp::create(b, loc, rw.getResult(0), lo, hi, st);
  SmallVector<Value> pieces =
      fromBack ? SmallVector<Value>{part, id} : SmallVector<Value>{id, part};
  return stablehlo::ConcatenateOp::create(b, loc, pieces, 0);
}

// `v` (of shape [n] or [n, s...]) laid out as `ty` ([n, s...]).
static Value expandTo(OpBuilder &b, Location loc, Value v,
                      RankedTensorType ty) {
  auto vt = cast<RankedTensorType>(v.getType());
  if (vt.getShape() == ty.getShape())
    return v;
  auto out = RankedTensorType::get(ty.getShape(), vt.getElementType());
  return stablehlo::BroadcastInDimOp::create(b, loc, out, v,
                                             b.getDenseI64ArrayAttr({0}));
}

// The values of the iteration the updates read, every iteration's at once:
// a value of the body is written by a loop tagged parallel, one row per
// iteration, which the batcher then makes one batched computation; a value
// defined outside the body is the same row repeated.
struct IterationRows {
  OpBuilder &b;
  Location loc;
  int64_t n;
  DenseMap<Value, Value> rows{};

  Value of(Value v) {
    if (auto it = rows.find(v); it != rows.end())
      return it->second;
    auto ty = cast<RankedTensorType>(v.getType());
    SmallVector<int64_t> shape{n};
    shape.append(ty.getShape().begin(), ty.getShape().end());
    SmallVector<int64_t> dims;
    for (int64_t d = 1; d <= ty.getRank(); ++d)
      dims.push_back(d);
    return stablehlo::BroadcastInDimOp::create(
        b, loc, RankedTensorType::get(shape, ty.getElementType()), v,
        b.getDenseI64ArrayAttr(dims));
  }
};

// The operands of `op` and of every op nested in it.
static void operandsWithin(Operation *op, SmallVectorImpl<Value> &out) {
  out.append(op->operand_begin(), op->operand_end());
  for (Region &r : op->getRegions())
    for (Block &b : r)
      for (Operation &inner : b)
        operandsWithin(&inner, out);
}

static void wantValue(Block &body, Value v, SetVector<Value> &wanted) {
  if (v && body.getParent()->isAncestor(v.getParentRegion()))
    wanted.insert(v);
}

// The ops of the body `wanted` is computed from, in body order.
static SetVector<Operation *> sliceOf(Block &body, ArrayRef<Value> wanted) {
  DenseSet<Operation *> in;
  SmallVector<Value> work(wanted.begin(), wanted.end());
  while (!work.empty()) {
    Value v = work.pop_back_val();
    Operation *op = v.getDefiningOp();
    if (!op)
      continue;
    Operation *top = body.findAncestorOpInBlock(*op);
    if (!top || !in.insert(top).second)
      continue;
    operandsWithin(top, work);
  }
  SetVector<Operation *> ordered;
  for (Operation &op : body.without_terminator())
    if (in.contains(&op))
      ordered.insert(&op);
  return ordered;
}
} // namespace

mlir::LogicalResult
WhileRecurrenceToReduce::matchAndRewriteImpl(stablehlo::WhileOp whileOp,
                                             PatternRewriter &rewriter) const {
  WhileLoopInfo info(whileOp);
  if (failed(info.computeInfo()) || !info.isValid() || !info.isConstant())
    return failure();
  int64_t n = info.getConstantNumIters();
  auto start = info.getConstantStart(), stride = info.getConstantStep();
  Value iv = info.getInductionVariable();
  if (n <= 0 || !start || !stride || *stride <= 0 || !iv)
    return failure();
  Block &body = whileOp.getBody().front();
  auto ret = cast<stablehlo::ReturnOp>(body.getTerminator());
  unsigned ivNum = cast<BlockArgument>(iv).getArgNumber();

  // Carried values the loop hands on unchanged are values of the iteration
  // like the counter; the rest, and everything computed from them, recur.
  RecurrenceBody rb{body, ivNum, {}, {}};
  SmallVector<CarryStep> steps(body.getNumArguments());
  SmallVector<unsigned> recurring;
  for (BlockArgument arg : body.getArguments()) {
    unsigned k = arg.getArgNumber();
    if (k == ivNum || ret.getOperand(k) == arg)
      continue;
    rb.recurrent.insert(arg);
    recurring.push_back(k);
  }
  if (recurring.empty())
    return failure();
  for (Operation &op : body.without_terminator()) {
    SmallVector<Value> read;
    operandsWithin(&op, read);
    bool reads = false;
    for (Value o : read)
      reads |= rb.recurrent.contains(o);
    if (reads)
      for (Value r : op.getResults())
        rb.recurrent.insert(r);
  }
  // The condition decides the trip count from the counter alone.
  for (BlockArgument arg : whileOp.getCond().front().getArguments())
    if (arg.getArgNumber() != ivNum &&
        rb.recurrent.contains(body.getArgument(arg.getArgNumber())) &&
        !arg.use_empty())
      return failure();

  SmallVector<unsigned> copies;
  bool any = false;
  for (unsigned k : recurring) {
    if (stepOf(rb, body.getArgument(k), ret.getOperand(k), steps[k]))
      any = true;
    else
      copies.push_back(k);
  }
  if (!any)
    return failure();
  for (unsigned k : copies) {
    unsigned j = 0;
    for (; j < steps.size(); ++j)
      if (steps[j].kind != CarryStep::Invariant &&
          steps[j].kind != CarryStep::Copy &&
          ret.getOperand(j) == ret.getOperand(k))
        break;
    if (j == steps.size())
      return failure();
    steps[k].kind = CarryStep::Copy;
    steps[k].source = j;
  }
  // A term reads a reduction's value at the start of the iteration.
  for (unsigned k : recurring)
    for (RecurrenceTerm &t : steps[k].terms)
      if (steps[t.carry].kind != CarryStep::Reduce)
        return failure();
  // Nothing recurrent may be read but by the updates recognized.
  for (Operation &op : body.without_terminator())
    if (op.getNumResults() && rb.recurrent.contains(op.getResult(0)) &&
        !rb.consumed.contains(&op))
      return failure();
  for (Value v : rb.recurrent)
    for (Operation *user : v.getUsers())
      if (user != ret && !rb.consumed.contains(user))
        return failure();
  for (unsigned k : recurring) {
    auto ty = dyn_cast<RankedTensorType>(body.getArgument(k).getType());
    if (!ty || !ty.hasStaticShape() ||
        !isa<FloatType, IntegerType>(ty.getElementType()))
      return failure();
  }

  // Every iteration's values of the iteration, written by a parallel loop.
  Location loc = whileOp.getLoc();
  SetVector<Value> wanted;
  for (unsigned k : recurring) {
    CarryStep &s = steps[k];
    wantValue(body, s.keep, wanted);
    wantValue(body, s.f, wanted);
    for (RecurrenceTerm &t : s.terms)
      wantValue(body, t.coeff, wanted);
    for (Value a : s.addends)
      wantValue(body, a, wanted);
  }
  IterationRows rows{rewriter, loc, n};
  if (!wanted.empty()) {
    auto ivTy = cast<RankedTensorType>(iv.getType());
    SmallVector<Value> inits{whileOp->getOperand(ivNum)};
    SmallVector<Type> types{ivTy};
    for (Value w : wanted) {
      auto ty = cast<RankedTensorType>(w.getType());
      SmallVector<int64_t> shape{n};
      shape.append(ty.getShape().begin(), ty.getShape().end());
      auto rowTy = RankedTensorType::get(shape, ty.getElementType());
      types.push_back(rowTy);
      inits.push_back(stablehlo::ConstantOp::create(
          rewriter, loc, cast<ElementsAttr>(rewriter.getZeroAttr(rowTy))));
    }
    auto fw = stablehlo::WhileOp::create(rewriter, loc, types, inits);
    fw->setAttr("enzymexla.parallel", rewriter.getUnitAttr());
    SmallVector<Location> locs(types.size(), loc);
    {
      OpBuilder::InsertionGuard g(rewriter);
      Block *cond =
          rewriter.createBlock(&fw.getCond(), {}, TypeRange(types), locs);
      Value limit = stablehlo::ConstantOp::create(
          rewriter, loc,
          cast<ElementsAttr>(makeAttr(ivTy, *start + n * *stride)));
      Value lt = stablehlo::CompareOp::create(
          rewriter, loc, cond->getArgument(0), limit,
          stablehlo::ComparisonDirection::LT);
      stablehlo::ReturnOp::create(rewriter, loc, lt);

      Block *nb =
          rewriter.createBlock(&fw.getBody(), {}, TypeRange(types), locs);
      IRMapping map;
      for (BlockArgument arg : body.getArguments()) {
        unsigned k = arg.getArgNumber();
        if (k == ivNum)
          map.map(arg, nb->getArgument(0));
        else if (!rb.recurrent.contains(arg))
          map.map(arg, whileOp->getOperand(k));
      }
      for (Operation *op : sliceOf(body, wanted.getArrayRef()))
        rewriter.clone(*op, map);
      // the row of this iteration: (iv - start) / step
      Value row = stablehlo::SubtractOp::create(
          rewriter, loc, nb->getArgument(0),
          stablehlo::ConstantOp::create(
              rewriter, loc, cast<ElementsAttr>(makeAttr(ivTy, *start))));
      if (*stride != 1)
        row = stablehlo::DivOp::create(
            rewriter, loc, row,
            stablehlo::ConstantOp::create(
                rewriter, loc, cast<ElementsAttr>(makeAttr(ivTy, *stride))));
      Value zero = stablehlo::ConstantOp::create(
          rewriter, loc, cast<ElementsAttr>(makeAttr(ivTy, 0)));
      SmallVector<Value> yields{stablehlo::AddOp::create(
          rewriter, loc, nb->getArgument(0),
          stablehlo::ConstantOp::create(
              rewriter, loc, cast<ElementsAttr>(makeAttr(ivTy, *stride))))};
      for (auto [i, w] : llvm::enumerate(wanted)) {
        auto rowTy = cast<RankedTensorType>(types[i + 1]);
        SmallVector<int64_t> one(rowTy.getShape());
        one[0] = 1;
        Value v = stablehlo::ReshapeOpCreate(rewriter, loc,
                                             map.lookupOrDefault(w), one);
        SmallVector<Value> starts(rowTy.getRank(), zero);
        starts[0] = row;
        yields.push_back(stablehlo::DynamicUpdateSliceOp::create(
            rewriter, loc, nb->getArgument(i + 1), v, starts));
      }
      stablehlo::ReturnOp::create(rewriter, loc, yields);
    }
    for (auto [i, w] : llvm::enumerate(wanted))
      rows.rows[w] = fw.getResult(i + 1);
  }

  // Every iteration's contribution, an identity where the iteration keeps
  // the value as it was.
  SmallVector<Value> results(whileOp->getResults().size());
  DenseMap<unsigned, Value> contribution;
  for (unsigned k : recurring) {
    CarryStep &s = steps[k];
    if (s.kind != CarryStep::Reduce && s.kind != CarryStep::Linear)
      continue;
    auto xty = cast<RankedTensorType>(body.getArgument(k).getType());
    SmallVector<int64_t> shape{n};
    shape.append(xty.getShape().begin(), xty.getShape().end());
    auto rowTy = RankedTensorType::get(shape, xty.getElementType());
    Combine c = s.kind == CarryStep::Reduce ? s.combine : Combine::Mul;
    Value f = expandTo(rewriter, loc, rows.of(s.f), rowTy);
    if (s.negate)
      f = stablehlo::NegOp::create(rewriter, loc, f);
    if (s.keep) {
      Value keep = expandTo(rewriter, loc, rows.of(s.keep),
                            RankedTensorType::get(shape, rewriter.getI1Type()));
      Value id = identityOf(rewriter, loc, rowTy, c);
      f = s.keepWhen ? stablehlo::SelectOp::create(rewriter, loc, keep, id, f)
                     : stablehlo::SelectOp::create(rewriter, loc, keep, f, id);
    }
    contribution[k] = f;
  }
  for (unsigned k : recurring) {
    CarryStep &s = steps[k];
    Value x0 = whileOp->getOperand(k);
    if (s.kind == CarryStep::Reduce) {
      results[k] =
          combineValues(rewriter, loc, s.combine, x0,
                        reduceFirst(rewriter, loc, contribution[k], s.combine));
    } else if (s.kind == CarryStep::Linear) {
      // x_n = x_0 * prod(a) + sum_k b_k * prod(a_j for j > k)
      Value a = contribution[k];
      auto rowTy = cast<RankedTensorType>(a.getType());
      Value b;
      for (RecurrenceTerm &t : s.terms) {
        CarryStep &r = steps[t.carry];
        Value start0 = rows.of(whileOp->getOperand(t.carry));
        Value startRows = expandTo(rewriter, loc, start0, rowTy);
        Value prefix = scanFirst(rewriter, loc, contribution[t.carry],
                                 r.combine, /*fromBack=*/false);
        Value before =
            combineValues(rewriter, loc, r.combine, startRows, prefix);
        if (t.coeff)
          before = stablehlo::MulOp::create(
              rewriter, loc, before,
              expandTo(rewriter, loc, rows.of(t.coeff), rowTy));
        b = b ? stablehlo::AddOp::create(rewriter, loc, b, before) : before;
      }
      for (Value addend : s.addends) {
        Value v = expandTo(rewriter, loc, rows.of(addend), rowTy);
        b = b ? stablehlo::AddOp::create(rewriter, loc, b, v) : v;
      }
      Value scaled = stablehlo::MulOp::create(
          rewriter, loc, x0, reduceFirst(rewriter, loc, a, Combine::Mul));
      if (b) {
        if (s.keep) {
          Value keep = expandTo(
              rewriter, loc, rows.of(s.keep),
              RankedTensorType::get(rowTy.getShape(), rewriter.getI1Type()));
          Value zero = identityOf(rewriter, loc, rowTy, Combine::Add);
          b = s.keepWhen
                  ? stablehlo::SelectOp::create(rewriter, loc, keep, zero, b)
                  : stablehlo::SelectOp::create(rewriter, loc, keep, b, zero);
        }
        Value after = scanFirst(rewriter, loc, a, Combine::Mul,
                                /*fromBack=*/true);
        Value sum = reduceFirst(
            rewriter, loc, stablehlo::MulOp::create(rewriter, loc, b, after),
            Combine::Add);
        scaled = stablehlo::AddOp::create(rewriter, loc, scaled, sum);
      }
      results[k] = scaled;
    }
  }
  for (unsigned k : recurring)
    if (steps[k].kind == CarryStep::Copy)
      results[k] = results[steps[k].source];
  for (BlockArgument arg : body.getArguments()) {
    unsigned k = arg.getArgNumber();
    if (k == ivNum)
      results[k] = stablehlo::ConstantOp::create(
          rewriter, loc,
          cast<ElementsAttr>(makeAttr(arg.getType(), *start + n * *stride)));
    else if (!results[k])
      results[k] = whileOp->getOperand(k);
  }
  rewriter.replaceOp(whileOp, results);
  return success();
}

mlir::LogicalResult
RemoveLoopCarriedDependenciesFromWhileLoadOperations::matchAndRewriteImpl(
    stablehlo::WhileOp whileOp, PatternRewriter &rewriter) const {
  auto &whileBody = whileOp.getBody().front();
  auto *term = whileBody.getTerminator();
  if (!term) {
    return failure();
  }

  // First collect loop-carried arguments fed back via a DynamicUpdateSliceOp
  // chain so loops with no carried stores skip WhileLoopInfo entirely.
  unsigned numArgs =
      std::min<unsigned>({whileBody.getNumArguments(), term->getNumOperands(),
                          whileOp.getNumOperands()});
  SmallVector<std::pair<unsigned, Operation *>, 4> carriedArgs;
  for (unsigned argNum = 0; argNum < numArgs; ++argNum) {
    BlockArgument blockArg = whileBody.getArgument(argNum);
    Operation *cur = term->getOperand(argNum).getDefiningOp();
    while (auto dusOp =
               dyn_cast_or_null<stablehlo::DynamicUpdateSliceOp>(cur)) {
      if (dusOp->getBlock() != &whileBody)
        break;
      if (dusOp.getOperand() == blockArg) {
        carriedArgs.push_back({argNum, dusOp});
        break;
      }
      cur = dusOp.getOperand().getDefiningOp();
    }
  }
  if (carriedArgs.empty()) {
    return failure();
  }

  auto info = WhileLoopInfo(whileOp);
  auto computeInfoSuccess = info.computeInfo();
  if (computeInfoSuccess.failed()) {
    return computeInfoSuccess;
  }

  struct RewriteCandidate {
    stablehlo::DynamicSliceOp dsOp;
    SmallVector<int64_t> permutation;
  };

  CarriedStoreCache carriedStores;
  bool anyOpRewritten = false;

  for (auto [argNum, baseDus] : carriedArgs) {
    BlockArgument blockArg = whileBody.getArgument(argNum);

    // Verify that every use of blockArg (and any intermediate TransposeOps)
    // is either the baseDus update operand or a self-lane load. If blockArg
    // has any other use, it carries a cross-iteration dependency or other
    // reference that cannot be eliminated, so reading from the loop operand
    // would force a buffer copy without removing the loop-carried dependency.
    bool allUsesAreBypassed = true;
    SmallVector<RewriteCandidate> candidates;
    SmallVector<Value> worklist = {blockArg};
    DenseSet<Value> visited = {blockArg};

    while (!worklist.empty()) {
      Value val = worklist.pop_back_val();
      for (OpOperand &use : val.getUses()) {
        Operation *user = use.getOwner();
        if (user->getBlock() != &whileBody) {
          allUsesAreBypassed = false;
          break;
        }
        if (val == blockArg && user == baseDus && use.getOperandNumber() == 0) {
          continue;
        }
        if (auto transposeOp = dyn_cast<stablehlo::TransposeOp>(user)) {
          if (use.getOperandNumber() == 0) {
            if (visited.insert(transposeOp.getResult()).second) {
              worklist.push_back(transposeOp.getResult());
            }
            continue;
          }
        }
        if (auto dsOp = dyn_cast<stablehlo::DynamicSliceOp>(user)) {
          if (use.getOperandNumber() == 0) {
            SmallVector<int64_t> permutation;
            unsigned dsArgNum;
            if (isSelfLaneCarriedLoad(dsOp, whileOp, info, &permutation,
                                      &dsArgNum, &carriedStores) &&
                dsArgNum == argNum) {
              candidates.push_back({dsOp, std::move(permutation)});
              continue;
            }
          }
        }
        allUsesAreBypassed = false;
        break;
      }
      if (!allUsesAreBypassed) {
        break;
      }
    }

    if (!allUsesAreBypassed || candidates.empty()) {
      continue;
    }

    // All loads of this carried buffer are self-lane loads that can be
    // bypassed.
    for (auto &cand : candidates) {
      Value newOperand = whileOp->getOperand(argNum);
      bool isIdentityPermutation =
          llvm::all_of(llvm::enumerate(cand.permutation), [](auto pair) {
            return (int64_t)pair.index() == pair.value();
          });
      if (!isIdentityPermutation) {
        OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPoint(whileOp);
        newOperand = stablehlo::TransposeOp::create(
            rewriter, cand.dsOp.getLoc(), newOperand, cand.permutation);
      }
      rewriter.modifyOpInPlace(cand.dsOp,
                               [&]() { cand.dsOp.setOperand(0, newOperand); });
      anyOpRewritten = true;
    }
  }

  return success(anyOpRewritten);
}

LogicalResult
WhileIsCopySimplify::matchAndRewriteImpl(stablehlo::WhileOp whileOp,
                                         PatternRewriter &rewriter) const {
  WhileLoopInfo info(whileOp);
  auto computedInfo = info.computeInfo();
  (void)computedInfo;
  if (!info.isValid() || !info.isConstant() ||
      info.getConstantNumIters() <= 0) {
    return failure();
  }

  auto &whileBody = whileOp.getBody().front();
  auto &invariance = info.getInvariance();

  auto returnOp = dyn_cast<stablehlo::ReturnOp>(whileBody.getTerminator());
  if (!returnOp) {
    return failure();
  }

  auto modOp = whileOp->getParentOfType<mlir::ModuleOp>();
  if (!modOp) {
    return failure();
  }

  bool anyOpRewritten = false;
  SmallVector<std::tuple<enzyme::BatchOp, func::FuncOp>> batchOps;

  struct DUSHoistPlan {
    stablehlo::DynamicUpdateSliceOp dusOp;
    SmallVector<int64_t> dusInductionVarDims;
    int64_t indirectDim = -1;
    stablehlo::DynamicSliceOp indexSlice = nullptr;
    SmallVector<int64_t> indexInductionDims;
    std::pair<int64_t, int64_t> indirectMinMax = {0, 0};
    bool isInvariantUpdate = false;
    Value invariantOuterValue = nullptr;
    SmallVector<Operation *> invariantCanBeHoisted;
    SmallVector<Operation *> updateChain;
    stablehlo::DynamicSliceOp dsOp = nullptr;
    SmallVector<int64_t> dsInductionVarDims;
  };

  for (auto [idx, returnValue] : llvm::enumerate(returnOp.getOperands())) {
    if (whileOp.getResult(idx).getUses().empty()) {
      continue;
    }

    auto blockArg = whileBody.getArgument(idx);
    SmallVector<stablehlo::DynamicUpdateSliceOp> dusChain;
    if (!collectCarriedDUSChain(whileBody, blockArg, returnValue, dusChain)) {
      continue;
    }

    // Phase 1: validate every DUS in the chain before creating any IR.
    SmallVector<DUSHoistPlan, 4> plans;
    plans.reserve(dusChain.size());
    bool allValid = true;
    for (auto dusOp : dusChain) {
      DUSHoistPlan plan;
      plan.dusOp = dusOp;
      plan.dusInductionVarDims =
          getInductionVariableDimension(dusOp, whileOp, info);

      if (plan.dusInductionVarDims.empty()) {
        // Handle a common non-contiguous copy idiom:
        //
        //   dst[index_table[iv]] = src[iv]
        //
        // The destination index is not affine, so it cannot be raised as one
        // large dynamic_update_slice.  If the index table is a constant set of
        // unique indices, hoist its per-iteration load and use it to build a
        // scatter instead.  Requiring uniqueness preserves the sequential
        // overwrite semantics of the original loop.
        int64_t indirectDim = -1;
        stablehlo::DynamicSliceOp indexSlice;
        for (auto [dim, startIndex] :
             llvm::enumerate(dusOp.getStartIndices())) {
          if (isDirectlyInvariant(whileOp, startIndex))
            continue;
          if (indirectDim != -1) {
            indirectDim = -1;
            break;
          }

          Value indexValue = startIndex;
          if (auto reshape = indexValue.getDefiningOp<stablehlo::ReshapeOp>())
            indexValue = reshape.getOperand();
          indexSlice = indexValue.getDefiningOp<stablehlo::DynamicSliceOp>();
          if (!indexSlice)
            break;
          indirectDim = dim;
        }

        DenseElementsAttr indexTable;
        if (indirectDim >= 0 && indexSlice &&
            matchPattern(indexSlice.getOperand(), m_Constant(&indexTable)) &&
            indexTable.getNumElements() ==
                static_cast<size_t>(info.getConstantNumIters())) {
          llvm::SmallDenseSet<APInt> seenIndices;
          bool allUniqueAndInBounds = true;
          int64_t maxIndex =
              cast<RankedTensorType>(dusOp.getOperand().getType())
                  .getDimSize(indirectDim) -
              cast<RankedTensorType>(dusOp.getUpdate().getType())
                  .getDimSize(indirectDim);
          int64_t minVal = std::numeric_limits<int64_t>::max();
          int64_t maxVal = std::numeric_limits<int64_t>::min();
          for (APInt index : indexTable.getValues<APInt>()) {
            int64_t v = index.getSExtValue();
            if (index.isNegative() || v > maxIndex ||
                !seenIndices.insert(index).second) {
              allUniqueAndInBounds = false;
              break;
            }
            minVal = std::min(minVal, v);
            maxVal = std::max(maxVal, v);
          }

          auto indexInductionDims =
              getInductionVariableDimension(indexSlice, whileOp, info);
          if (allUniqueAndInBounds && indexInductionDims.size() == 1 &&
              info.canHoistOperationFromLoop(indexSlice.getOperand(),
                                             indexSlice, indexInductionDims)) {
            plan.indirectDim = indirectDim;
            plan.indexSlice = indexSlice;
            plan.indexInductionDims = std::move(indexInductionDims);
            plan.indirectMinMax = {minVal, maxVal};
            plan.dusInductionVarDims.push_back(indirectDim);
          }
        }
      }

      if (plan.dusInductionVarDims.empty() ||
          (!plan.indexSlice &&
           !info.canHoistOperationFromLoop(dusOp, plan.dusInductionVarDims))) {
        allValid = false;
        break;
      }

      auto origUpdate = dusOp.getUpdate();
      RankedTensorType origUpdateTy = origUpdate.getType();
      if (llvm::any_of(plan.dusInductionVarDims, [&](auto i) {
            return origUpdateTy.getDimSize(i) != 1;
          })) {
        allValid = false;
        break;
      }

      if (invariance.isConstantAcrossIterations(origUpdate,
                                                plan.invariantOuterValue,
                                                plan.invariantCanBeHoisted)) {
        plan.isInvariantUpdate = true;
      } else {
        auto updateChainOrNone =
            extractValidUpdateChain(rewriter, dusOp, whileOp, info);
        if (!updateChainOrNone.has_value() || updateChainOrNone->empty()) {
          allValid = false;
          break;
        }
        plan.updateChain = std::move(*updateChainOrNone);
        plan.dsOp =
            dyn_cast<stablehlo::DynamicSliceOp>(plan.updateChain.back());
        if (!plan.dsOp) {
          allValid = false;
          break;
        }
        plan.dsInductionVarDims =
            getInductionVariableDimension(plan.dsOp, whileOp, info);
        if (plan.dsInductionVarDims.empty() ||
            !info.canHoistOperationFromLoop(plan.dsOp.getOperand(), plan.dsOp,
                                            plan.dsInductionVarDims)) {
          allValid = false;
          break;
        }
      }

      plans.push_back(std::move(plan));
    }

    if (!allValid) {
      continue;
    }

    if (plans.size() > 1) {
      SmallVector<std::pair<int64_t, std::pair<int64_t, int64_t>>> indirectInfo;
      indirectInfo.reserve(plans.size());
      for (const auto &plan : plans) {
        indirectInfo.push_back({plan.indirectDim, plan.indirectMinMax});
      }
      if (!canReorderDUSChain(dusChain, whileOp, info, indirectInfo)) {
        continue;
      }
    }

    // Phase 2: hoist all DUS operations in the chain sequentially before
    // `whileOp`.
    Value curTensor = whileOp.getOperands()[idx];
    for (auto &plan : plans) {
      rewriter.setInsertionPoint(whileOp);
      auto dusOp = plan.dusOp;

      Value indirectScatterIndices;
      if (plan.indexSlice) {
        bool ok = info.hoistOperationFromLoop(
            rewriter, plan.indexSlice.getOperand(), plan.indexSlice,
            plan.indexInductionDims, indirectScatterIndices);
        assert(ok && "pre-validated indexSlice hoist failed");
        (void)ok;
        indirectScatterIndices = stablehlo::ReshapeOpCreate(
            rewriter, whileOp.getLoc(), indirectScatterIndices,
            {info.getConstantNumIters(), 1});
      }

      Value newDUSUpdate;
      auto origUpdate = dusOp.getUpdate();
      if (plan.isInvariantUpdate) {
        if (plan.invariantOuterValue) {
          newDUSUpdate = plan.invariantOuterValue;
        } else {
          DenseMap<Value, SmallVector<Operation *>> hoistMap;
          hoistMap[origUpdate] = plan.invariantCanBeHoisted;
          DenseMap<Value, Value> hoistedValues;
          hoistChainOfOps(hoistMap, rewriter, whileOp, info, hoistedValues);
          newDUSUpdate = hoistedValues[origUpdate];
        }

        SmallVector<int64_t> newUpdateShapeWithoutIndVarDims;
        for (auto [i, sz] : llvm::enumerate(
                 cast<RankedTensorType>(newDUSUpdate.getType()).getShape())) {
          if (llvm::is_contained(plan.dusInductionVarDims, i)) {
            continue;
          }
          newUpdateShapeWithoutIndVarDims.push_back(sz);
        }

        newDUSUpdate =
            stablehlo::ReshapeOpCreate(rewriter, whileOp.getLoc(), newDUSUpdate,
                                       newUpdateShapeWithoutIndVarDims);

        auto newDusUpdateTy = cast<RankedTensorType>(newDUSUpdate.getType());
        SmallVector<int64_t> mapping(newDusUpdateTy.getRank());
        std::iota(mapping.begin(), mapping.end(), 1);

        auto newUpdateShape = llvm::to_vector(newDusUpdateTy.getShape());
        newUpdateShape.insert(newUpdateShape.begin(),
                              info.getConstantNumIters());

        newDUSUpdate = stablehlo::BroadcastInDimOp::create(
            rewriter, whileOp.getLoc(),
            RankedTensorType::get(newUpdateShape,
                                  newDusUpdateTy.getElementType()),
            newDUSUpdate, rewriter.getDenseI64ArrayAttr(mapping));
      } else {
        Value dsResult;
        bool successfulHoist = info.hoistOperationFromLoop(
            rewriter, plan.dsOp.getOperand(), plan.dsOp,
            plan.dsInductionVarDims, dsResult);
        assert(successfulHoist && "pre-validated dsOp hoist failed");
        (void)successfulHoist;
        auto dsResTy = cast<RankedTensorType>(dsResult.getType());

        // move the induction var to the front
        SmallVector<int64_t> dsPerm;
        dsPerm.push_back(plan.dsInductionVarDims[0]);
        for (size_t i = 0; i < dsResTy.getRank(); i++) {
          if (plan.dsInductionVarDims[0] != i) {
            dsPerm.push_back(i);
          }
        }

        dsResult = stablehlo::TransposeOp::create(
            rewriter, whileOp.getLoc(), dsResult,
            rewriter.getDenseI64ArrayAttr(dsPerm));

        SmallVector<Operation *> opList;
        for (size_t i = plan.updateChain.size() - 2; i >= 1; i--) {
          opList.push_back(plan.updateChain[i]);
        }

        auto fnInTy = removeBatchedDims(plan.dsOp.getResult().getType(),
                                        plan.dsInductionVarDims);
        auto fnOutTy = removeBatchedDims(dusOp.getUpdate().getType(),
                                         plan.dusInductionVarDims);

        if (opList.empty()) {
          auto resShape = llvm::to_vector(fnOutTy.getShape());
          resShape.insert(resShape.begin(), info.getConstantNumIters());
          newDUSUpdate = stablehlo::ReshapeOpCreate(rewriter, whileOp.getLoc(),
                                                    dsResult, resShape);
        } else {
          auto funcOp = ::utils::CreateWrapperUnbatchedFunction(
              modOp, rewriter, "__enzymexla__copy_inside_while_loop_", opList,
              fnInTy, fnOutTy,
              llvm::to_vector(
                  cast<RankedTensorType>(plan.dsOp.getResult().getType())
                      .getShape()),
              llvm::to_vector(fnOutTy.getShape()));
          assert(funcOp && "unexpected capture in copy update chain");

          auto dusOpUpdateTy =
              cast<RankedTensorType>(dusOp.getUpdate().getType());

          SmallVector<int64_t> dusOpUpdateShapePreTranspose = {
              info.getConstantNumIters()};
          for (auto [i, sz] : llvm::enumerate(dusOpUpdateTy.getShape())) {
            if (!llvm::is_contained(plan.dusInductionVarDims, i)) {
              dusOpUpdateShapePreTranspose.push_back(sz);
            }
          }
          auto batchOpOutTy = RankedTensorType::get(
              dusOpUpdateShapePreTranspose, dusOpUpdateTy.getElementType());

          auto batchOp = enzyme::BatchOp::create(
              rewriter, whileOp.getLoc(), batchOpOutTy, funcOp.getSymName(),
              ValueRange(dsResult),
              rewriter.getDenseI64ArrayAttr({info.getConstantNumIters()}));
          batchOps.push_back({batchOp, funcOp});

          newDUSUpdate = batchOp.getResult(0);
        }
      }

      rewriter.setInsertionPoint(whileOp);
      Value newDUS;
      if (indirectScatterIndices) {
        auto operandTy = cast<RankedTensorType>(curTensor.getType());
        auto updateTy = cast<RankedTensorType>(newDUSUpdate.getType());
        SmallVector<int64_t> updateWindowDims(updateTy.getRank() - 1);
        std::iota(updateWindowDims.begin(), updateWindowDims.end(), 1);

        auto scatter = stablehlo::ScatterOp::create(
            rewriter, dusOp.getLoc(), ValueRange{curTensor},
            indirectScatterIndices, ValueRange{newDUSUpdate},
            stablehlo::ScatterDimensionNumbersAttr::get(
                dusOp.getContext(), updateWindowDims, plan.dusInductionVarDims,
                /*inputBatchingDims=*/{}, /*scatterIndicesBatchingDims=*/{},
                plan.dusInductionVarDims, /*indexVectorDim=*/1),
            /*indicesAreSorted=*/false, /*uniqueIndices=*/true);
        {
          OpBuilder::InsertionGuard guard(rewriter);
          Block *updateBody = rewriter.createBlock(
              &scatter.getUpdateComputation(), {},
              {RankedTensorType::get({}, operandTy.getElementType()),
               RankedTensorType::get({}, operandTy.getElementType())},
              {dusOp.getLoc(), dusOp.getLoc()});
          rewriter.setInsertionPointToStart(updateBody);
          stablehlo::ReturnOp::create(rewriter, dusOp.getLoc(),
                                      updateBody->getArgument(1));
        }
        newDUS = scatter.getResult(0);
      } else {
        bool successfulHoist = info.hoistOperationFromLoop(
            rewriter, curTensor, newDUSUpdate, dusOp, plan.dusInductionVarDims,
            newDUS);
        assert(successfulHoist && "pre-validated dusOp hoist failed");
        (void)successfulHoist;
      }

      curTensor = newDUS;
    }

    anyOpRewritten = true;
    whileOp.getResult(idx).replaceAllUsesWith(curTensor);
  }

  if (!batchOps.empty()) {
    for (auto &[batchOp, funcOp] : batchOps) {
      enzyme::batchutils::batchOperationInline(
          rewriter, batchOp, cast<FunctionOpInterface>(funcOp.getOperation()));
    }
  }

  return success(anyOpRewritten);
}

std::optional<SmallVector<Operation *>>
WhileIsCopySimplify::extractValidUpdateChain(
    PatternRewriter &rewriter, stablehlo::DynamicUpdateSliceOp dusOp,
    stablehlo::WhileOp whileOp, WhileLoopInfo &info) const {
  SmallVector<Operation *> updateChain;
  updateChain.push_back(dusOp);

  bool success = extractValidUpdateChainInner(
      rewriter, dusOp.getUpdate().getDefiningOp(), whileOp, updateChain);

  if (!success) {
    return std::nullopt;
  }
  return updateChain;
}

bool WhileIsCopySimplify::extractValidUpdateChainInner(
    PatternRewriter &rewriter, Operation *op, stablehlo::WhileOp whileOp,
    SmallVectorImpl<Operation *> &updateChain) const {
  if (!op) {
    return false;
  }

  if (auto sliceOp = dyn_cast<stablehlo::DynamicSliceOp>(op)) {
    // base case, we have reached the dynamic slice
    updateChain.push_back(sliceOp);
    return definedOutside(sliceOp.getOperand(), whileOp);
  }

  if (isa<stablehlo::ConvertOp, stablehlo::BroadcastInDimOp,
          stablehlo::ReshapeOp, stablehlo::TransposeOp>(op)) {
    updateChain.push_back(op);
    return extractValidUpdateChainInner(
        rewriter, op->getOperand(0).getDefiningOp(), whileOp, updateChain);
  }

  return false;
}

template <typename OpTy>
SmallVector<int64_t> WhileIsCopySimplify::getInductionVariableDimension(
    OpTy op, stablehlo::WhileOp whileOp, WhileLoopInfo &info) const {
  return getInductionVariableDimension(op.getStartIndices(), whileOp, info);
}

SmallVector<int64_t> WhileIsCopySimplify::getInductionVariableDimension(
    mlir::OperandRange startIndices, stablehlo::WhileOp whileOp,
    WhileLoopInfo &info) const {
  SmallVector<int64_t> inductionVarDimensions;

  for (auto [i, startIndex] : llvm::enumerate(startIndices)) {
    // we could hoist the other dimensions but licm should fix this
    if (isDirectlyInvariant(whileOp, startIndex)) {
      continue;
    }

    if (!info.getAffineIndexInfo(startIndex)) {
      return {};
    }

    inductionVarDimensions.push_back(i);
  }
  return inductionVarDimensions;
}

static SmallVector<int64_t> shifted(ArrayRef<int64_t> dims) {
  SmallVector<int64_t> r;
  for (int64_t d : dims)
    r.push_back(d + 1);
  return r;
}

namespace {
// Batches the body of an enzymexla.parallel while over its iterations: a value
// that varies with the iteration gains a leading dimension of the trip count,
// a write into a carried buffer becomes one scatter of every iteration's
// write, and a loop nested in the body whose trip count is the same for
// every iteration keeps running, over the batched values (the iterations of
// the parallel loop are independent, so it and the parallel loop
// interchange).
struct ParallelWhileBatcher {
  PatternRewriter &rewriter;
  Location loc;
  enzyme::WhileLoopInfo &info;
  enzyme::WhileLoopInvariance &invariance;
  int64_t numIters;
  DenseSet<Value> batched;
  DenseMap<Value, unsigned> chainRoot; // buffer value -> carried arg number
  // the operand a link of a chain takes the buffer in as -> carried arg number
  DenseMap<OpOperand *, unsigned> chainLinks;
  // Outer parallel loop configuration (one batcher per enzymexla.parallel
  // loop).
  Region *loopBody; // the parallel loop's body
  // Analysis state across the outer loop body and any nested while loops.
  DenseMap<Operation *, unsigned> innerIv; // nested while -> its iv arg
  DenseSet<Operation *> maskedWhile;       // nested while with per-lane mask
  // Emission state: `activeMask` is dynamically scoped (saved/restored around
  // each recursive emitWhile call) and holds the conjunction of per-lane
  // conditions for all currently enclosing masked nested while loops.
  IRMapping map; // body value -> value emitted in its place
  Value activeMask;

  ParallelWhileBatcher(PatternRewriter &rewriter, Location loc,
                       enzyme::WhileLoopInfo &info, int64_t numIters,
                       Region *loopBody)
      : rewriter(rewriter), loc(loc), info(info),
        invariance(info.getInvariance()), numIters(numIters),
        loopBody(loopBody) {}

  bool isBatched(Value v) const { return batched.contains(v); }
  // The operand a write into a carried buffer takes the buffer in as, or
  // null when `op` is not a link of a chain.
  OpOperand *chainLinkOperand(Operation *op) const {
    if (isa<stablehlo::WhileOp>(op))
      return nullptr;
    for (OpOperand &o : op->getOpOperands())
      if (chainLinks.count(&o))
        return &o;
    return nullptr;
  }
  bool isChainLink(Operation *op) const { return chainLinkOperand(op); }
  static int64_t invariantElements(Value v) {
    auto t = dyn_cast<RankedTensorType>(v.getType());
    return t && t.hasStaticShape() ? t.getNumElements() : -1;
  }
  // A region (a scatter's update computation, a reduce body) may capture
  // values of the loop body. An op that keeps its region as is (hoisted, or a
  // write into a carried buffer) takes loop-invariant ones out of the loop
  // along with it, but a per-iteration one cannot be batched inside a scalar
  // region; the batching interfaces take no capture along at all.
  bool captures(Operation *op, bool onlyBatched) const {
    bool found = false;
    for (Region &r : op->getRegions())
      r.walk([&](Operation *inner) {
        for (Value v : inner->getOperands())
          if (!r.isAncestor(v.getParentRegion()) &&
              (!onlyBatched || isBatched(v)))
            found = true;
      });
    return found;
  }

  bool capturesFromLoop(Operation *op) const {
    bool found = false;
    for (Region &r : op->getRegions())
      r.walk([&](Operation *inner) {
        for (Value v : inner->getOperands())
          if (!r.isAncestor(v.getParentRegion()) &&
              (isBatched(v) || loopBody->isAncestor(v.getParentRegion())))
            found = true;
      });
    return found;
  }

  // A carried buffer is the root of a chain of writes (scatter,
  // dynamic_update_slice, a nested loop it is carried through) that ends at
  // the yield, and its only other uses, at any point of the chain, are reads
  // (gather, dynamic_slice): the iterations are independent, so a read sees
  // this iteration's earlier writes over the buffer the loop started from and
  // nothing another iteration writes, which is what a read of the batched
  // writes up to that point returns.
  LogicalResult analyzeChain(BlockArgument arg, Operation *ret, unsigned k) {
    if (auto it = chainRoot.find(arg); it != chainRoot.end())
      return success(it->second == k);
    OpOperand &yield = ret->getOpOperand(arg.getArgNumber());
    SmallVector<Value> chain{arg};
    SmallVector<OpOperand *> links;
    for (Value cur = yield.get(); cur != arg;) {
      Operation *link = cur.getDefiningOp();
      OpOperand *in;
      if (auto sc = dyn_cast_or_null<stablehlo::ScatterOp>(link)) {
        if (sc.getInputs().size() != 1)
          return failure();
        in = &sc->getOpOperand(0);
      } else if (auto dus =
                     dyn_cast_or_null<stablehlo::DynamicUpdateSliceOp>(link)) {
        in = &dus->getOpOperand(0);
      } else if (auto w = dyn_cast_or_null<stablehlo::WhileOp>(link)) {
        in = &w->getOpOperand(cast<OpResult>(cur).getResultNumber());
      } else {
        return failure();
      }
      if (chainRoot.count(cur))
        return failure();
      chain.push_back(cur);
      links.push_back(in);
      cur = in->get();
    }
    for (Value v : chain)
      chainRoot[v] = k;
    for (OpOperand *in : links)
      chainLinks[in] = k;
    // Every use of a state of the buffer is the link that makes the next
    // state, a read of some of its elements, or the yield of the last one.
    for (Value v : chain)
      for (OpOperand &use : v.getUses())
        if (!chainLinks.count(&use) && !isRead(use) && &use != &yield)
          return failure();
    return success();
  }

  // Whether `use` reads elements of the buffer: a gather or dynamic_slice of
  // it, or a reshape of it that only such reads use.
  static bool isRead(OpOperand &use) {
    Operation *user = use.getOwner();
    if (isa<stablehlo::GatherOp, stablehlo::DynamicSliceOp>(user))
      return use.getOperandNumber() == 0;
    if (isa<stablehlo::ReshapeOp>(user))
      return llvm::all_of(user->getResult(0).getUses(), isRead);
    return false;
  }

  // A loop nested in the body runs either the same number of times in every
  // iteration of the parallel loop, or until all lanes exit (masking per-lane
  // updates for lanes whose condition has become false).
  LogicalResult analyzeWhile(stablehlo::WhileOp whileOp) {
    if (!isMemoryEffectFree(whileOp))
      return failure();
    enzyme::WhileLoopInfo loopInfo(whileOp);
    bool uniformCond =
        !maskedWhile.contains(whileOp) && succeeded(loopInfo.computeInfo()) &&
        loopInfo.isValid() && loopInfo.isConstantStart() &&
        loopInfo.isConstantStep() && loopInfo.getInductionVariable() != nullptr;
    Block &condBlock = whileOp.getCond().front();
    Block &bodyBlock = whileOp.getBody().front();
    Operation *bodyReturn = bodyBlock.getTerminator();
    unsigned ivArgIdx = 0;
    if (uniformCond) {
      ivArgIdx =
          cast<BlockArgument>(loopInfo.getInductionVariable()).getArgNumber();
      // Nothing the condition reads (including inside nested regions) varies
      // with the parallel iteration.
      condBlock.walk([&](Operation *condOp) {
        for (Value operandVal : condOp->getOperands()) {
          if (auto condArg = dyn_cast<BlockArgument>(operandVal);
              condArg && condArg.getOwner() == &condBlock) {
            if (condArg.getArgNumber() != ivArgIdx)
              uniformCond = false;
          } else if (isBatched(operandVal) || chainRoot.count(operandVal)) {
            uniformCond = false;
          }
        }
      });
    }
    if (!uniformCond) {
      for (Value init : whileOp->getOperands()) {
        // Carried buffer chains are rejected because predicating per-lane
        // scatter/slice writes inside a masked loop is not supported.
        if (chainRoot.count(init))
          return failure();
        // Masked state updates broadcast the 1D lane mask to carried tensor
        // shapes, which requires static dimensions.
        auto initTy = dyn_cast<RankedTensorType>(init.getType());
        if (!initTy || (initTy.getRank() > 0 && !initTy.hasStaticShape()))
          return failure();
      }
      innerIv.erase(whileOp);
      maskedWhile.insert(whileOp);
      for (BlockArgument arg : bodyBlock.getArguments()) {
        unsigned argIdx = arg.getArgNumber();
        Value init = whileOp->getOperand(argIdx);
        if (isBatched(init) || bodyReturn->getOperand(argIdx) != arg) {
          batched.insert(arg);
          batched.insert(condBlock.getArgument(argIdx));
        }
      }
      size_t prevBatchedSize;
      do {
        prevBatchedSize = batched.size();
        if (failed(analyzeBlock(condBlock)) || failed(analyzeBlock(bodyBlock)))
          return failure();
        for (BlockArgument arg : bodyBlock.getArguments()) {
          unsigned argIdx = arg.getArgNumber();
          if (isBatched(bodyReturn->getOperand(argIdx))) {
            batched.insert(arg);
            batched.insert(condBlock.getArgument(argIdx));
          }
        }
      } while (prevBatchedSize != batched.size());
      for (BlockArgument arg : bodyBlock.getArguments())
        if (isBatched(arg))
          batched.insert(whileOp.getResult(arg.getArgNumber()));
      return success();
    }
    maskedWhile.erase(whileOp);
    innerIv[whileOp] = ivArgIdx;
    for (BlockArgument arg : bodyBlock.getArguments()) {
      unsigned argIdx = arg.getArgNumber();
      if (argIdx == ivArgIdx)
        continue;
      Value init = whileOp->getOperand(argIdx);
      if (chainRoot.count(init)) {
        if (failed(analyzeChain(arg, bodyReturn, chainRoot.lookup(init))))
          return failure();
      } else if (isBatched(init)) {
        batched.insert(arg);
      }
    }
    // A carried value varies with the parallel iteration when its initial
    // value or the value the body yields does.
    size_t prevBatchedSize;
    do {
      prevBatchedSize = batched.size();
      if (failed(analyzeBlock(bodyBlock)))
        return failure();
      for (BlockArgument arg : bodyBlock.getArguments()) {
        unsigned argIdx = arg.getArgNumber();
        if (argIdx != ivArgIdx && !chainRoot.count(arg) &&
            isBatched(bodyReturn->getOperand(argIdx)))
          batched.insert(arg);
      }
    } while (prevBatchedSize != batched.size());
    for (BlockArgument arg : bodyBlock.getArguments())
      if (arg.getArgNumber() != ivArgIdx && isBatched(arg))
        batched.insert(whileOp.getResult(arg.getArgNumber()));
    return success();
  }

  // Which body values vary with the iteration, and can every op that does be
  // batched.
  LogicalResult analyzeBlock(Block &body) {
    for (Operation &op : body.without_terminator()) {
      if (auto w = dyn_cast<stablehlo::WhileOp>(&op)) {
        if (failed(analyzeWhile(w)))
          return failure();
        continue;
      }
      if (isChainLink(&op)) {
        // A write into a carried buffer: its indices and update are batched
        // (or the same every iteration); the buffer itself is not.
        if (auto sc = dyn_cast<stablehlo::ScatterOp>(&op);
            sc && sc.getScatterIndices().getType().getRank() == 0)
          return failure();
        if (auto dus = dyn_cast<stablehlo::DynamicUpdateSliceOp>(&op);
            dus && (!dus.getOperand().getType().hasStaticShape() ||
                    !dus.getUpdate().getType().hasStaticShape()))
          return failure();
        if (captures(&op, /*onlyBatched=*/true))
          return failure();
        continue;
      }
      bool any =
          llvm::any_of(op.getOperands(), [&](Value v) { return isBatched(v); });
      if (!any) {
        // Loop-invariant computation: hoisted as is, so it runs once instead of
        // once per iteration. Region ops are only fine when they read nothing
        // carried.
        if (!isMemoryEffectFree(&op))
          return failure();
        if (op.getNumRegions() &&
            (!isa<stablehlo::ReduceOp, stablehlo::ScatterOp>(&op) ||
             captures(&op, /*onlyBatched=*/true)))
          return failure();
        continue;
      }
      // The batching interfaces clone a region as is: a capture of a value
      // of the loop (batched or not) would dangle.
      if (!isMemoryEffectFree(&op) || capturesFromLoop(&op))
        return failure();
      auto broadcastable = [&](Value v) {
        if (isBatched(v))
          return true;
        int64_t n = invariantElements(v);
        return n >= 0 &&
               n * numIters <=
                   ParallelWhileToBatchedScatter::kMaxBroadcastElements;
      };
      if ((op.hasTrait<OpTrait::Elementwise>() ||
           isa<stablehlo::SelectOp>(&op)) &&
          op.getNumResults() == 1) {
        // A broadcast feeding an elementwise op is fused by XLA; no budget.
      } else if (isa<stablehlo::ReshapeOp, stablehlo::BroadcastInDimOp,
                     stablehlo::TransposeOp, stablehlo::SliceOp,
                     stablehlo::ReverseOp, stablehlo::ConcatenateOp>(&op)) {
        // batched along the new leading dimension
      } else if (auto pad = dyn_cast<stablehlo::PadOp>(&op)) {
        if (isBatched(pad.getPaddingValue()))
          return failure();
      } else if (auto rw = dyn_cast<stablehlo::ReduceWindowOp>(&op)) {
        // the batch interface takes the init back to its scalar constant
        if (rw.getInputs().size() != 1 || isBatched(rw.getInitValues()[0]) ||
            !rw.getInitValues()[0].getDefiningOp<stablehlo::ConstantOp>() ||
            !broadcastable(rw.getInputs()[0]))
          return failure();
      } else if (auto red = dyn_cast<stablehlo::ReduceOp>(&op)) {
        // the batch interface takes each init back to its scalar; an input
        // that is the same every iteration is broadcast
        if (llvm::any_of(red.getInitValues(),
                         [&](Value v) { return isBatched(v); }) ||
            !llvm::all_of(red.getInputs(), broadcastable))
          return failure();
      } else if (auto dus = dyn_cast<stablehlo::DynamicUpdateSliceOp>(&op)) {
        // A write into a tensor of this iteration: every iteration's copy is
        // written (the batch interface makes a scatter with batching dims).
        // A copy the same every iteration is broadcast into the batched
        // write's result, which is that big anyway: no budget.
        if (!isBatched(dus.getOperand()) &&
            invariantElements(dus.getOperand()) < 0)
          return failure();
      } else if (isa<stablehlo::DynamicSliceOp>(&op)) {
        // batched along the new leading dimension, or gathered when the
        // start indices vary
      } else if (auto dot = dyn_cast<stablehlo::DotGeneralOp>(&op)) {
        // the batch interface adds the leading dimension as a batching one;
        // with one side the same every iteration, it is a free dimension of
        // the other side instead, and nothing is broadcast
        if (isBatched(dot.getLhs()) == isBatched(dot.getRhs()) &&
            (!broadcastable(dot.getLhs()) || !broadcastable(dot.getRhs())))
          return failure();
      } else if (isa<stablehlo::GatherOp>(&op)) {
        // the indices gain the leading dimension (and the operand when it
        // varies), existing batching dimensions shift
      } else if (auto sc = dyn_cast<stablehlo::ScatterOp>(&op)) {
        // Likewise a scatter into the iteration's own copy.
        if (sc.getInputs().size() != 1 ||
            (!isBatched(sc.getInputs()[0]) &&
             invariantElements(sc.getInputs()[0]) < 0))
          return failure();
      } else if (isa<enzymexla::WrapOp, enzymexla::ExtendOp,
                     enzymexla::RotateOp, stablehlo::TriangularSolveOp,
                     stablehlo::CholeskyOp, enzymexla::LUFactorizationOp>(
                     &op)) {
        // batched along the new leading dimension
        if (!llvm::all_of(op.getOperands(), broadcastable))
          return failure();
      } else {
        return failure();
      }
      for (Value r : op.getResults())
        batched.insert(r);
    }
    return success();
  }

  Type batchedType(Type t) const {
    auto rt = cast<RankedTensorType>(t);
    return RankedTensorType::get(prepend(numIters, rt.getShape()),
                                 rt.getElementType());
  }
  // A value as an operand of a batched op: itself when batched, otherwise
  // broadcast along the new leading dimension.
  Value operand(Value v) {
    Value m = map.lookupOrDefault(v);
    return isBatched(v) ? m : broadcastToIterations(rewriter, loc, m, numIters);
  }

  // The nested loop again, carrying the batched values with their leading
  // dimension and a buffer as the chain of scatters so far.
  // A dot_general with one side the same every iteration: the other side's
  // leading dimension rides along as a free dimension of it, so the shared
  // side is used as it is, and the result is transposed to put the
  // iterations first.
  void emitOneSidedDot(stablehlo::DotGeneralOp dot, IRMapping &bm) {
    bool lhsVaries = isBatched(dot.getLhs());
    auto dn = dot.getDotDimensionNumbers();
    Value lhs = bm.lookup(dot.getLhs()), rhs = bm.lookup(dot.getRhs());
    SmallVector<int64_t> lb(dn.getLhsBatchingDimensions()),
        rb(dn.getRhsBatchingDimensions()), lc(dn.getLhsContractingDimensions()),
        rc(dn.getRhsContractingDimensions());
    if (lhsVaries) {
      lb = shifted(lb);
      lc = shifted(lc);
    } else {
      rb = shifted(rb);
      rc = shifted(rc);
    }
    auto ndn = stablehlo::DotDimensionNumbersAttr::get(dot.getContext(), lb, rb,
                                                       lc, rc);
    // [batching..., lhs free..., rhs free...], the iterations the first free
    // dimension of the side that varies
    auto lt = cast<RankedTensorType>(lhs.getType());
    auto rt = cast<RankedTensorType>(rhs.getType());
    SmallVector<int64_t> shape;
    for (int64_t d : lb)
      shape.push_back(lt.getDimSize(d));
    int64_t lhsFree = 0;
    for (int64_t d = 0; d < lt.getRank(); ++d)
      if (!llvm::is_contained(lb, d) && !llvm::is_contained(lc, d)) {
        shape.push_back(lt.getDimSize(d));
        ++lhsFree;
      }
    for (int64_t d = 0; d < rt.getRank(); ++d)
      if (!llvm::is_contained(rb, d) && !llvm::is_contained(rc, d))
        shape.push_back(rt.getDimSize(d));
    auto ety = cast<RankedTensorType>(dot.getType()).getElementType();
    auto nd = stablehlo::DotGeneralOp::create(
        rewriter, loc, RankedTensorType::get(shape, ety), lhs, rhs, ndn,
        dot.getPrecisionConfigAttr(), dot.getAlgorithmAttr());
    int64_t at = (int64_t)lb.size() + (lhsVaries ? 0 : lhsFree);
    SmallVector<int64_t> perm{at};
    for (int64_t d = 0; d < (int64_t)shape.size(); ++d)
      if (d != at)
        perm.push_back(d);
    bm.map(dot.getResult(),
           stablehlo::TransposeOpCreate(rewriter, loc, nd.getResult(), perm));
  }

  void emitWhile(stablehlo::WhileOp whileOp) {
    Block &condBlock = whileOp.getCond().front();
    Block &bodyBlock = whileOp.getBody().front();
    Operation *condReturn = condBlock.getTerminator();
    Operation *bodyReturn = bodyBlock.getTerminator();
    SmallVector<Value> inits;
    SmallVector<Type> types;
    for (BlockArgument arg : bodyBlock.getArguments()) {
      Value init = whileOp->getOperand(arg.getArgNumber());
      inits.push_back(isBatched(arg) ? operand(init)
                                     : map.lookupOrDefault(init));
      types.push_back(inits.back().getType());
    }
    if (!maskedWhile.contains(whileOp)) {
      auto newWhileOp = stablehlo::WhileOp::create(rewriter, loc, types, inits);
      newWhileOp->setDiscardableAttrs(whileOp->getDiscardableAttrDictionary());
      SmallVector<Location> locs(types.size(), loc);
      {
        IRMapping condMapping = map;
        whileOp.getCond().cloneInto(&newWhileOp.getCond(), condMapping);
        for (auto [newArg, argType] :
             llvm::zip(newWhileOp.getCond().front().getArguments(), types))
          newArg.setType(argType);
      }
      Block *newBodyBlock =
          rewriter.createBlock(&newWhileOp.getBody(), {}, types, locs);
      map.map(bodyBlock.getArguments(), newBodyBlock->getArguments());
      emitBlock(bodyBlock);
      SmallVector<Value> yields;
      for (BlockArgument arg : bodyBlock.getArguments()) {
        Value yieldVal = bodyReturn->getOperand(arg.getArgNumber());
        yields.push_back(isBatched(arg) ? operand(yieldVal)
                                        : map.lookupOrDefault(yieldVal));
      }
      stablehlo::ReturnOp::create(rewriter, loc, yields);
      rewriter.setInsertionPointAfter(newWhileOp);
      map.map(whileOp.getResults(), newWhileOp.getResults());
      return;
    }

    auto emitLaneCond = [&](ValueRange argValues) -> Value {
      llvm::scope_exit restoreMap(
          [&, savedMap = map]() mutable { map = std::move(savedMap); });
      map.map(condBlock.getArguments(), argValues);
      emitBlock(condBlock);
      Value laneCond = operand(condReturn->getOperand(0));
      if (activeMask)
        laneCond =
            stablehlo::AndOp::create(rewriter, loc, laneCond, activeMask);
      return laneCond;
    };

    // Carry the per-lane condition as an extra loop argument so condBlock is
    // evaluated once per iteration (before the loop and at the end of body).
    Value initLaneCond = emitLaneCond(inits);
    inits.push_back(initLaneCond);
    types.push_back(initLaneCond.getType());
    auto newWhileOp = stablehlo::WhileOp::create(rewriter, loc, types, inits);
    newWhileOp->setDiscardableAttrs(whileOp->getDiscardableAttrDictionary());
    SmallVector<Location> locs(types.size(), loc);

    {
      Block *newCondBlock =
          rewriter.createBlock(&newWhileOp.getCond(), {}, types, locs);
      rewriter.setInsertionPointToStart(newCondBlock);
      Value laneCond = newCondBlock->getArguments().back();
      auto scalarI1 = RankedTensorType::get({}, rewriter.getI1Type());
      Value falseVal = stablehlo::ConstantOp::create(
          rewriter, loc, DenseElementsAttr::get(scalarI1, false));
      auto reduce = stablehlo::ReduceOp::create(
          rewriter, loc, TypeRange{scalarI1}, ValueRange{laneCond},
          ValueRange{falseVal}, rewriter.getDenseI64ArrayAttr({0}));
      Block *reduceBlock = rewriter.createBlock(
          &reduce.getBody(), {}, {scalarI1, scalarI1}, {loc, loc});
      rewriter.setInsertionPointToStart(reduceBlock);
      Value orVal =
          stablehlo::OrOp::create(rewriter, loc, reduceBlock->getArgument(0),
                                  reduceBlock->getArgument(1));
      stablehlo::ReturnOp::create(rewriter, loc, orVal);
      rewriter.setInsertionPointAfter(reduce);
      stablehlo::ReturnOp::create(rewriter, loc, reduce.getResult(0));
    }

    Block *newBodyBlock =
        rewriter.createBlock(&newWhileOp.getBody(), {}, types, locs);
    rewriter.setInsertionPointToStart(newBodyBlock);
    Value laneCond = newBodyBlock->getArguments().back();
    map.map(bodyBlock.getArguments(), newBodyBlock->getArguments().drop_back());
    {
      llvm::scope_exit restoreMask(
          [&, prevMask = activeMask]() { activeMask = prevMask; });
      activeMask = laneCond;
      emitBlock(bodyBlock);
    }

    SmallVector<Value> yields;
    for (BlockArgument arg : bodyBlock.getArguments()) {
      unsigned argIdx = arg.getArgNumber();
      Value yieldVal = bodyReturn->getOperand(argIdx);
      if (yieldVal == arg) {
        yields.push_back(newBodyBlock->getArgument(argIdx));
        continue;
      }
      Value nextVal = operand(yieldVal);
      Value curVal = newBodyBlock->getArgument(argIdx);
      auto valTy = cast<RankedTensorType>(curVal.getType());
      Value condForVal = laneCond;
      if (valTy.getRank() > 1) {
        auto maskTy =
            RankedTensorType::get(valTy.getShape(), rewriter.getI1Type());
        condForVal = stablehlo::BroadcastInDimOp::create(
            rewriter, loc, maskTy, laneCond,
            rewriter.getDenseI64ArrayAttr({0}));
      }
      yields.push_back(stablehlo::SelectOp::create(rewriter, loc, condForVal,
                                                   nextVal, curVal));
    }
    yields.push_back(emitLaneCond(yields));
    stablehlo::ReturnOp::create(rewriter, loc, yields);
    rewriter.setInsertionPointAfter(newWhileOp);
    map.map(whileOp.getResults(), newWhileOp.getResults().drop_back());
  }

  void emitBlock(Block &body) {
    ArrayRef<int64_t> batchSizes(numIters);
    for (Operation &op : body.without_terminator()) {
      if (auto w = dyn_cast<stablehlo::WhileOp>(&op)) {
        emitWhile(w);
        continue;
      }
      if (!llvm::any_of(op.getOperands(),
                        [&](Value v) { return isBatched(v); }) &&
          !isChainLink(&op)) {
        Operation *c = rewriter.clone(op, map);
        for (auto [o, n] : llvm::zip(op.getResults(), c->getResults()))
          map.map(o, n);
        continue;
      }
      // The operands of the batched op, for the batching interfaces. A carried
      // buffer written into, or the operand a dynamic_slice or gather reads, is
      // one tensor that every iteration shares.
      Value shared;
      if (OpOperand *link = chainLinkOperand(&op))
        shared = link->get();
      else if (isa<stablehlo::DynamicSliceOp, stablehlo::GatherOp>(&op) &&
               !isBatched(op.getOperand(0)))
        shared = op.getOperand(0);
      if (auto dot = dyn_cast<stablehlo::DotGeneralOp>(&op);
          dot && isBatched(dot.getLhs()) != isBatched(dot.getRhs()))
        shared = isBatched(dot.getLhs()) ? dot.getRhs() : dot.getLhs();
      IRMapping bm;
      for (Value v : op.getOperands())
        bm.map(v, v == shared ? map.lookupOrDefault(v) : operand(v));
      if (auto dus = dyn_cast<stablehlo::DynamicUpdateSliceOp>(&op);
          dus && isChainLink(&op)) {
        // Every iteration's window, written by one scatter into the buffer.
        (void)stablehlo::batchDynamicUpdateSliceAsScatter(
            dus, rewriter, bm, batchSizes, /*operandIsBatched=*/false);
      } else if (auto sc = dyn_cast<stablehlo::ScatterOp>(&op);
                 sc && isChainLink(&op)) {
        // Every iteration's scatter into the buffer at once: its indices and
        // updates gain the leading dimension, the buffer does not.
        auto dn = sc.getScatterDimensionNumbers();
        auto ndn = stablehlo::ScatterDimensionNumbersAttr::get(
            op.getContext(), shifted(dn.getUpdateWindowDims()),
            dn.getInsertedWindowDims(), dn.getInputBatchingDims(),
            shifted(dn.getScatterIndicesBatchingDims()),
            dn.getScatterDimsToOperandDims(), dn.getIndexVectorDim() + 1);
        auto nsc = stablehlo::ScatterOp::create(
            rewriter, loc, ValueRange{bm.lookup(sc.getInputs()[0])},
            bm.lookup(sc.getScatterIndices()),
            ValueRange{bm.lookup(sc.getUpdates()[0])}, ndn,
            /*indices_are_sorted=*/false, /*unique_indices=*/false);
        IRMapping rmap = map;
        sc.getUpdateComputation().cloneInto(&nsc.getUpdateComputation(), rmap);
        bm.map(sc.getResult(0), nsc.getResult(0));
      } else if (auto ds = dyn_cast<stablehlo::DynamicSliceOp>(&op);
                 ds && !isBatched(ds.getOperand())) {
        // The operand is the same every iteration. With a single
        // start affine in the induction variable and the others the same every
        // iteration too, the windows of all iterations are a slice of it.
        Value src = bm.lookup(ds.getOperand());
        SmallVector<int64_t> dims;
        bool othersInvariant = true;
        for (auto [d, st] : llvm::enumerate(ds.getStartIndices())) {
          if (isBatched(st))
            dims.push_back(d);
          else
            othersInvariant &= invariance.isConstantAcrossIterations(st);
        }
        Value windows;
        if (numIters == info.getConstantNumIters() && othersInvariant &&
            dims.size() == 1 && info.canHoistOperationFromLoop(src, ds, dims) &&
            info.hoistOperationFromLoop(rewriter, src, ds, dims[0], windows)) {
          // The windows lie one after the other along the sliced dimension:
          // split it into (iteration, window), then put the iteration first.
          int64_t dim = dims[0];
          SmallVector<int64_t> split(ds.getSliceSizes());
          split.insert(split.begin() + dim, numIters);
          windows = stablehlo::ReshapeOpCreate(rewriter, loc, windows, split);
          SmallVector<int64_t> perm{dim};
          for (int64_t d = 0; d < (int64_t)split.size(); ++d)
            if (d != dim)
              perm.push_back(d);
          bm.map(ds.getResult(),
                 stablehlo::TransposeOpCreate(rewriter, loc, windows, perm));
        } else {
          // Otherwise every iteration's start indices, gathered at once.
          (void)stablehlo::batchDynamicSliceAsGather(
              ds, rewriter, bm, batchSizes,
              /*operandIsBatched=*/false);
        }
      } else if (auto g = dyn_cast<stablehlo::GatherOp>(&op);
                 g && !isBatched(g.getOperand())) {
        // Every iteration gathers from the same operand: only the indices gain
        // the leading dimension, rather than broadcasting the operand.
        auto dn = g.getDimensionNumbers();
        auto ng = stablehlo::GatherOp::create(
            rewriter, loc, bm.lookup(g.getOperand()),
            bm.lookup(g.getStartIndices()),
            stablehlo::GatherDimensionNumbersAttr::get(
                op.getContext(), shifted(dn.getOffsetDims()),
                dn.getCollapsedSliceDims(), dn.getOperandBatchingDims(),
                shifted(dn.getStartIndicesBatchingDims()),
                dn.getStartIndexMap(), dn.getIndexVectorDim() + 1),
            g.getSliceSizesAttr(), /*indices_are_sorted=*/false);
        bm.map(g.getResult(), ng.getResult());
      } else if (auto dot = dyn_cast<stablehlo::DotGeneralOp>(&op);
                 dot && isBatched(dot.getLhs()) != isBatched(dot.getRhs())) {
        emitOneSidedDot(dot, bm);
      } else if (auto iface = dyn_cast<BatchOpInterface>(&op);
                 iface &&
                 succeeded(iface.createBatch(rewriter, bm, batchSizes))) {
        // Batched by the regular batching machinery.
      } else {
        // Elementwise ops and reshapes batch as themselves on batched types.
        Operation *n = rewriter.clone(op, bm);
        for (Value r : n->getResults())
          r.setType(batchedType(r.getType()));
      }
      for (Value r : op.getResults())
        map.map(r, bm.lookup(r));
    }
  }
};
} // namespace

// The combiner of a reduction the loop carries in `arg`: the one use of the
// argument is an add, a product, a min, a max or a bitwise and, or or xor of
// it and a value each iteration computes, whose result the loop yields as the
// argument's next value and uses nowhere else. The tagged iterations are
// independent but for such reductions, so the value each one combines in can
// be computed for all at once, and combined in a reduce.
static Operation *reductionCombiner(BlockArgument arg,
                                    stablehlo::ReturnOp ret) {
  if (!arg.hasOneUse())
    return nullptr;
  Operation *combiner = *arg.getUsers().begin();
  if (combiner->getNumResults() != 1 ||
      combiner->getBlock() != arg.getOwner() ||
      ret.getOperand(arg.getArgNumber()) != combiner->getResult(0) ||
      llvm::any_of(combiner->getUsers(),
                   [&](Operation *u) { return u != ret.getOperation(); }))
    return nullptr;
  if (auto selectOp = dyn_cast<stablehlo::SelectOp>(combiner)) {
    if (selectOp.getPred() == arg ||
        (selectOp.getOnTrue() == arg) == (selectOp.getOnFalse() == arg))
      return nullptr;
    auto predTy = dyn_cast<RankedTensorType>(selectOp.getPred().getType());
    auto onTrueTy = dyn_cast<RankedTensorType>(selectOp.getOnTrue().getType());
    auto onFalseTy =
        dyn_cast<RankedTensorType>(selectOp.getOnFalse().getType());
    auto resTy = dyn_cast<RankedTensorType>(selectOp.getType());
    if (!predTy || !onTrueTy || !onFalseTy || !resTy ||
        !predTy.hasStaticShape() || !onTrueTy.hasStaticShape() ||
        !onFalseTy.hasStaticShape() || !resTy.hasStaticShape())
      return nullptr;
    if (predTy.getRank() != 0 && predTy.getShape() != resTy.getShape())
      return nullptr;
    if (!isa<IntegerType, FloatType, ComplexType>(resTy.getElementType()))
      return nullptr;
    return combiner;
  }
  if (!stablehlo::canFuseIntoReduce(combiner) ||
      combiner->getOperand(0) == combiner->getOperand(1))
    return nullptr;
  return combiner;
}

static Value emitSelectReduction(PatternRewriter &rewriter, Location loc,
                                 stablehlo::SelectOp selectOp,
                                 BlockArgument arg,
                                 ParallelWhileBatcher &batcher, Value init) {
  bool writeOnTrue = (selectOp.getOnFalse() == arg);
  Value rawCond = selectOp.getPred();
  Value rawVal = writeOnTrue ? selectOp.getOnTrue() : selectOp.getOnFalse();
  Value cond = batcher.operand(rawCond);
  if (!writeOnTrue)
    cond = stablehlo::NotOp::create(rewriter, loc, cond);
  Value values = batcher.operand(rawVal);
  auto batchedValTy = cast<RankedTensorType>(values.getType());
  auto expectedCondTy =
      RankedTensorType::get(batchedValTy.getShape(), rewriter.getI1Type());
  if (cond.getType() != expectedCondTy) {
    assert(cast<RankedTensorType>(cond.getType()).getRank() == 1 &&
           "expected scalar predicate batched to rank-1 before broadcast");
    cond =
        stablehlo::BroadcastInDimOp::create(rewriter, loc, expectedCondTy, cond,
                                            rewriter.getDenseI64ArrayAttr({0}));
  }
  auto ty = cast<RankedTensorType>(init.getType());
  auto condResTy = RankedTensorType::get(ty.getShape(), rewriter.getI1Type());
  auto scalarI1 = RankedTensorType::get({}, rewriter.getI1Type());
  auto scalarElem = RankedTensorType::get({}, ty.getElementType());
  Value falseInit = stablehlo::ConstantOp::create(
      rewriter, loc, DenseElementsAttr::get(scalarI1, false));
  Value zeroInit = stablehlo::getIdentityValueForOp<stablehlo::AddOp>(
      rewriter, loc, ty.getElementType());
  auto reduce = stablehlo::ReduceOp::create(
      rewriter, loc, TypeRange{condResTy, ty}, ValueRange{cond, values},
      ValueRange{falseInit, zeroInit}, rewriter.getDenseI64ArrayAttr({0}));
  Block *block = rewriter.createBlock(
      &reduce.getBody(), {}, {scalarI1, scalarElem, scalarI1, scalarElem},
      {loc, loc, loc, loc});
  {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(block);
    Value lhsC = block->getArgument(0);
    Value lhsV = block->getArgument(1);
    Value rhsC = block->getArgument(2);
    Value rhsV = block->getArgument(3);
    Value nextC = stablehlo::OrOp::create(rewriter, loc, lhsC, rhsC);
    Value nextV = stablehlo::SelectOp::create(rewriter, loc, rhsC, rhsV, lhsV);
    stablehlo::ReturnOp::create(rewriter, loc, ValueRange{nextC, nextV});
  }
  rewriter.setInsertionPointAfter(reduce);
  return stablehlo::SelectOp::create(rewriter, loc, reduce.getResult(0),
                                     reduce.getResult(1), init);
}

// The reduction of `values` over the iterations (dimension 0) by
// `combiner`'s operation, combined with `init`.
static Value emitReduction(PatternRewriter &rewriter, Location loc,
                           Operation *combiner, Value values, Value init) {
  auto ty = cast<RankedTensorType>(init.getType());
  Type elem = ty.getElementType();
  Value identity = stablehlo::getIdentityValue(rewriter, loc, elem, combiner);
  auto reduce = stablehlo::ReduceOp::create(
      rewriter, loc, TypeRange{ty}, ValueRange{values}, ValueRange{identity},
      rewriter.getDenseI64ArrayAttr({0}));
  auto scalar = RankedTensorType::get({}, elem);
  Block *block = rewriter.createBlock(&reduce.getBody());
  block->addArgument(scalar, loc);
  block->addArgument(scalar, loc);
  {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(block);
    OperationState state(loc, combiner->getName());
    state.addOperands(block->getArguments());
    state.addTypes(scalar);
    Operation *op = rewriter.create(state);
    stablehlo::ReturnOp::create(rewriter, loc, op->getResult(0));
  }
  rewriter.setInsertionPointAfter(reduce);
  OperationState state(loc, combiner->getName());
  state.addOperands({init, reduce.getResult(0)});
  state.addTypes(ty);
  return rewriter.create(state)->getResult(0);
}

/// Returns the largest divisor of `numIters` in `[minChunk, maxChunk]`, or
/// `maxChunk` when `numIters > maxChunk` has no exact divisor in that range
/// (so the caller chunks by `maxChunk` and peels the remainder). Returns
/// `numIters` if `numIters <= maxChunk` or the bounds are invalid.
static int64_t findParallelChunkSize(int64_t numIters, int64_t maxChunk,
                                     int64_t minChunk) {
  if (numIters <= maxChunk || maxChunk < minChunk || minChunk <= 0)
    return numIters;
  int64_t best = 0;
  for (int64_t d = 1; d * d <= numIters; ++d) {
    if (numIters % d != 0)
      continue;
    int64_t paired = numIters / d;
    if (paired >= minChunk && paired <= maxChunk)
      return paired;
    if (d >= minChunk && d <= maxChunk)
      best = d;
  }
  return best > 0 ? best : maxChunk;
}

LogicalResult ParallelWhileToBatchedScatter::matchAndRewriteImpl(
    stablehlo::WhileOp whileOp, PatternRewriter &rewriter) const {
  if (!whileOp->hasAttr(enzymexla::EnzymeXLADialect::getParallelAttrName()))
    return failure();
  if (isOrContainsNonMaterializableLoop(whileOp))
    return rewriter.notifyMatchFailure(whileOp, "non-materializable loop");
  enzyme::WhileLoopInfo info(whileOp);
  if (failed(info.computeInfo()) || !info.isValid() || !info.isConstant())
    return failure();
  int64_t numIters = info.getConstantNumIters();
  if (numIters <= 1)
    return failure();
  Value iv = info.getInductionVariable();
  if (!iv)
    return failure();
  Block &body = whileOp.getBody().front();
  auto ret = cast<stablehlo::ReturnOp>(body.getTerminator());
  unsigned ivNum = cast<BlockArgument>(iv).getArgNumber();

  bool hasNestedWhile =
      llvm::any_of(body.without_terminator(),
                   [](Operation &op) { return isa<stablehlo::WhileOp>(&op); });

  int64_t batchIters =
      hasNestedWhile ? findParallelChunkSize(numIters, maxNestedWhileBatchSize,
                                             minParallelChunkSize)
                     : numIters;

  ParallelWhileBatcher batcher(rewriter, whileOp.getLoc(), info, batchIters,
                               &whileOp.getBody());
  batcher.batched.insert(iv);
  // Every carried value other than the induction variable is either
  // unchanged, a reduction, or a buffer written through a chain of writes.
  SmallVector<bool> unchanged(body.getNumArguments(), false);
  llvm::MapVector<unsigned, Operation *> reductions;
  for (auto arg : body.getArguments())
    if (arg.getArgNumber() != ivNum)
      if (Operation *combiner = reductionCombiner(arg, ret))
        reductions[arg.getArgNumber()] = combiner;
  for (auto arg : body.getArguments()) {
    unsigned k = arg.getArgNumber();
    if (k == ivNum || reductions.count(k))
      continue;
    if (ret.getOperand(k) == arg) {
      unchanged[k] = true;
      continue;
    }
    if (failed(batcher.analyzeChain(arg, ret, k)))
      return failure();
  }
  if (failed(batcher.analyzeBlock(body)))
    return failure();

  Location loc = whileOp.getLoc();
  rewriter.setInsertionPoint(whileOp);
  auto ivTy = cast<RankedTensorType>(iv.getType());
  int64_t start = *info.getConstantStart(), step = *info.getConstantStep();

  auto emitBatchedBody = [&](ValueRange initValues, Value ivOffset,
                             int64_t chunkWidth) -> DenseMap<unsigned, Value> {
    batcher.numIters = chunkWidth;
    batcher.map.clear();
    Value iota = stablehlo::IotaOp::create(
        rewriter, loc,
        RankedTensorType::get({chunkWidth}, ivTy.getElementType()), 0);
    if (step != 1)
      iota = stablehlo::MulOp::create(
          rewriter, loc, iota,
          stablehlo::ConstantOp::create(
              rewriter, loc,
              cast<ElementsAttr>(makeAttr(iota.getType(), step))));
    if (ivOffset)
      iota = stablehlo::AddOp::create(rewriter, loc, iota, ivOffset);
    batcher.map.map(iv, iota);
    for (auto arg : body.getArguments())
      if (unchanged[arg.getArgNumber()] || batcher.chainRoot.count(arg))
        batcher.map.map(arg, initValues[arg.getArgNumber()]);
    // A reduction starts every iteration from the identity, so each combines
    // in only its own value; the reduce below combines them all.
    for (auto &[k, combiner] : reductions) {
      if (isa<stablehlo::SelectOp>(combiner)) {
        batcher.map.map(body.getArgument(k), initValues[k]);
        continue;
      }
      auto ty = cast<RankedTensorType>(body.getArgument(k).getType());
      Value identity = stablehlo::getIdentityValue(
          rewriter, loc, ty.getElementType(), combiner);
      if (identity.getType() != ty)
        identity = stablehlo::BroadcastInDimOp::create(
            rewriter, loc, ty, identity, ArrayRef<int64_t>{});
      batcher.map.map(body.getArgument(k), identity);
    }
    batcher.emitBlock(body);
    DenseMap<unsigned, Value> reduced;
    for (auto &[k, combiner] : reductions) {
      if (auto selectOp = dyn_cast<stablehlo::SelectOp>(combiner)) {
        reduced[k] =
            emitSelectReduction(rewriter, loc, selectOp, body.getArgument(k),
                                batcher, initValues[k]);
        continue;
      }
      Value v = combiner->getResult(0);
      Value values = batcher.map.lookup(v);
      // A value no iteration changes is combined in by every one of them.
      if (!batcher.isBatched(v))
        values = stablehlo::BroadcastInDimOp::create(
            rewriter, loc, batcher.batchedType(values.getType()), values,
            llvm::to_vector(llvm::seq<int64_t>(
                1, cast<RankedTensorType>(values.getType()).getRank() + 1)));
      reduced[k] =
          emitReduction(rewriter, loc, combiner, values, initValues[k]);
    }
    return reduced;
  };

  if (batchIters < numIters) {
    int64_t mainIters = (numIters / batchIters) * batchIters;
    int64_t remIters = numIters - mainIters;
    auto outerWhile = stablehlo::WhileOp::create(
        rewriter, loc, whileOp.getResultTypes(), whileOp->getOperands());
    markNoLoopMaterialization(outerWhile);
    SmallVector<Location> locs(body.getNumArguments(), loc);
    if (remIters == 0) {
      IRMapping cm;
      whileOp.getCond().cloneInto(&outerWhile.getCond(), cm);
    } else {
      Block *outerCond = rewriter.createBlock(&outerWhile.getCond(), {},
                                              whileOp.getResultTypes(), locs);
      rewriter.setInsertionPointToStart(outerCond);
      Value mainLimit = stablehlo::ConstantOp::create(
          rewriter, loc,
          cast<ElementsAttr>(makeAttr(ivTy, start + mainIters * step)));
      auto dir = step > 0 ? stablehlo::ComparisonDirection::LT
                          : stablehlo::ComparisonDirection::GT;
      Value cond = stablehlo::CompareOp::create(
          rewriter, loc, outerCond->getArgument(ivNum), mainLimit, dir);
      stablehlo::ReturnOp::create(rewriter, loc, cond);
    }
    Block *outerBody = rewriter.createBlock(&outerWhile.getBody(), {},
                                            whileOp.getResultTypes(), locs);
    rewriter.setInsertionPointToStart(outerBody);

    Value baseIv = broadcastToIterations(
        rewriter, loc, outerBody->getArgument(ivNum), batchIters);
    DenseMap<unsigned, Value> reduced =
        emitBatchedBody(outerBody->getArguments(), baseIv, batchIters);
    SmallVector<Value> yields;
    for (auto arg : body.getArguments()) {
      unsigned k = arg.getArgNumber();
      if (k == ivNum) {
        Value stepConst = stablehlo::ConstantOp::create(
            rewriter, loc,
            cast<ElementsAttr>(makeAttr(ivTy, batchIters * step)));
        yields.push_back(stablehlo::AddOp::create(
            rewriter, loc, outerBody->getArgument(ivNum), stepConst));
      } else if (reduced.count(k)) {
        yields.push_back(reduced[k]);
      } else if (unchanged[k]) {
        yields.push_back(outerBody->getArgument(k));
      } else {
        yields.push_back(batcher.map.lookup(ret.getOperand(k)));
      }
    }
    stablehlo::ReturnOp::create(rewriter, loc, yields);
    if (remIters == 0) {
      rewriter.replaceOp(whileOp, outerWhile.getResults());
      return success();
    }

    // Peel the remaining iterations when `numIters` is not divisible by
    // `batchIters`.
    rewriter.setInsertionPointAfter(outerWhile);
    Value remStartOffset = stablehlo::ConstantOp::create(
        rewriter, loc,
        cast<ElementsAttr>(
            makeAttr(RankedTensorType::get({remIters}, ivTy.getElementType()),
                     start + mainIters * step)));
    DenseMap<unsigned, Value> remReduced =
        emitBatchedBody(outerWhile.getResults(), remStartOffset, remIters);
    SmallVector<Value> results;
    for (auto arg : body.getArguments()) {
      unsigned k = arg.getArgNumber();
      if (k == ivNum) {
        results.push_back(stablehlo::ConstantOp::create(
            rewriter, loc,
            cast<ElementsAttr>(makeAttr(ivTy, start + numIters * step))));
      } else if (remReduced.count(k)) {
        results.push_back(remReduced[k]);
      } else if (unchanged[k]) {
        results.push_back(outerWhile.getResult(k));
      } else {
        results.push_back(batcher.map.lookup(ret.getOperand(k)));
      }
    }
    rewriter.replaceOp(whileOp, results);
    return success();
  }

  // Emit before the loop.
  Value startOffset;
  if (start != 0)
    startOffset = stablehlo::ConstantOp::create(
        rewriter, loc,
        cast<ElementsAttr>(
            makeAttr(RankedTensorType::get({batchIters}, ivTy.getElementType()),
                     start)));
  DenseMap<unsigned, Value> reduced =
      emitBatchedBody(whileOp->getOperands(), startOffset, batchIters);

  SmallVector<Value> results;
  for (auto arg : body.getArguments()) {
    unsigned k = arg.getArgNumber();
    if (k == ivNum) {
      results.push_back(stablehlo::ConstantOp::create(
          rewriter, loc,
          cast<ElementsAttr>(makeAttr(ivTy, start + numIters * step))));
    } else if (reduced.count(k)) {
      results.push_back(reduced[k]);
    } else {
      results.push_back(batcher.map.lookup(ret.getOperand(k)));
    }
  }
  rewriter.replaceOp(whileOp, results);
  return success();
}

namespace mlir {
namespace enzyme {

void populateAutoBatchingPassPatterns(RewritePatternSet &patterns,
                                      MLIRContext *ctx,
                                      AutoBatchingPassPipelineOptions options,
                                      BlockOpOrder *blockOrder) {
  if (options.enableSliceToBatch) {
    patterns
        .add<SliceToBatch<stablehlo::DotGeneralOp>,
             SliceToBatch<stablehlo::GatherOp>, SliceToBatch<stablehlo::IotaOp>,
             SliceToBatch<stablehlo::SortOp>,
             SliceToBatchReduceLike<stablehlo::ReduceOp>,
             SliceToBatchReduceLike<stablehlo::ReduceWindowOp>,
             SliceToBatch<stablehlo::ConcatenateOp>,
             SliceToBatch<stablehlo::GetDimensionSizeOp>,
             SliceToBatch<stablehlo::ReverseOp>,
             SliceToBatch<stablehlo::ConvolutionOp>,
             SliceToBatch<stablehlo::ScatterOp>,
             SliceToBatch<stablehlo::TriangularSolveOp>,
             SliceToBatch<stablehlo::CholeskyOp>,
             SliceToBatch<enzymexla::LUFactorizationOp>,
             SliceToBatchWithReshapeLikeCheck<stablehlo::BroadcastInDimOp>,
             SliceToBatchWithReshapeLikeCheck<stablehlo::TransposeOp>,
             SliceToBatchElementwise>(ctx, PatternBenefit(1), blockOrder);
  }

  if (options.enableConcatInsertDimToBatch) {
    patterns.add<ConcatInsertDimToBatch<stablehlo::DotGeneralOp>,
                 ConcatInsertDimToBatch<stablehlo::GatherOp>,
                 ConcatInsertDimToBatch<stablehlo::IotaOp>,
                 ConcatInsertDimToBatchReduceLike<stablehlo::ReduceOp>,
                 ConcatInsertDimToBatchReduceLike<stablehlo::ReduceWindowOp>,
                 ConcatInsertDimToBatch<stablehlo::ScatterOp>,
                 ConcatInsertDimToBatch<stablehlo::SortOp>,
                 ConcatInsertDimToBatch<stablehlo::ConcatenateOp>,
                 ConcatInsertDimToBatch<stablehlo::GetDimensionSizeOp>,
                 ConcatInsertDimToBatch<stablehlo::ReverseOp>,
                 ConcatInsertDimToBatch<stablehlo::ReduceWindowOp>,
                 ConcatInsertDimToBatch<stablehlo::ConvolutionOp>,
                 ConcatInsertDimToBatch<stablehlo::TriangularSolveOp>,
                 ConcatInsertDimToBatch<stablehlo::CholeskyOp>,
                 ConcatInsertDimToBatch<enzymexla::LUFactorizationOp>,
                 ConcatInsertDimElementwiseToBatch>(ctx);
  }

  if (options.whileLoopBatchingMode == "greedy") {
    patterns.add<GreedyWhileLoopBatchFission>(ctx);
  }

  if (options.enableWhileElementwiseReductionToReduce) {
    patterns.add<WhileRecurrenceToReduce>(ctx);
    patterns.add<WhileElementwiseReductionToReduce>(ctx);
  }

  if (options.enableWhileIsCopySimplify) {
    patterns.add<WhileIsCopySimplify>(ctx);
  }

  if (options.enableRemoveLoopCarriedDependenciesFromWhileLoadOperations) {
    patterns.add<RemoveLoopCarriedDependenciesFromWhileLoadOperations>(ctx);
  }

  if (options.enableParallelWhileToBatchedScatter) {
    // Higher benefit than GreedyWhileLoopBatchFission and
    // WhileElementwiseReductionToReduce so those still act as fallbacks when a
    // parallel loop cannot be lowered to batched scatters.
    patterns.add<ParallelWhileToBatchedScatter>(
        ctx, /*benefit=*/2, options.parallelWhileMaxNestedBatchSize,
        options.parallelWhileMinChunkSize);
  }
}

} // namespace enzyme
} // namespace mlir

struct AutoBatchingPass
    : public enzyme::impl::AutoBatchingPassBase<AutoBatchingPass> {
  using Base::Base;

  void runOnOperation() override {
    auto context = getOperation()->getContext();
    RewritePatternSet patterns(context);

    mlir::enzyme::AutoBatchingPassPipelineOptions options{
        slice_to_batch_passes,
        concat_insert_dim_passes,
        while_loop_batching_mode,
        while_elementwise_reduction_to_reduce_passes,
        while_is_copy_simplify_passes,
        while_remove_loop_carried_dependencies_from_load_operations,
        parallel_while_to_batched_scatter_passes,
        parallel_while_max_nested_batch_size,
        parallel_while_min_chunk_size};
    mlir::enzyme::populateAutoBatchingPassPatterns(patterns, context, options);

    GreedyRewriteConfig config;
    config.setMaxIterations(max_iterations);
    config.setUseTopDownTraversal(top_down);
    config.enableFolding();
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns),
                                     config))) {
      signalPassFailure();
    }
  }
};
