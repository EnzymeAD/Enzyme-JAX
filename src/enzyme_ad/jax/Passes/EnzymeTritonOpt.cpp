//===- EnzymeTritonOpt.cpp - Optimize TTIR around AD ----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/IR/BuiltinOps.h"
#include "src/enzyme_ad/jax/Passes/Passes.h"

#if ENZYME_JAX_ENABLE_TRITON
#include "Enzyme/MLIR/Dialect/Ops.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "src/enzyme_ad/jax/Analysis/TritonAtomicAccess.h"
#include "src/enzyme_ad/jax/Implementations/TritonPointerUtils.h"
#include "src/enzyme_ad/jax/Passes/EnzymeTritonPatterns.h"
#include "llvm/ADT/SetVector.h"
#include <limits>
#endif

namespace mlir::enzyme {
#define GEN_PASS_DEF_ENZYMETRITONOPTPASS
#include "src/enzyme_ad/jax/Passes/Passes.h.inc"
} // namespace mlir::enzyme

using namespace mlir;

namespace {
#if ENZYME_JAX_ENABLE_TRITON
namespace tt = mlir::triton;
using enzyme::triton_detail::findInvalidUse;
using enzyme::triton_detail::pointerRoot;

// The pullback of a broadcast followed by the pullback of expand_dims
// often sums a row, expands it again and sums the new singleton axis.
// Only the first sum combines any values. Preserve the original row even
// for signed zeros, and leave multi-result and custom reducers alone.
struct FoldExpandedSum : OpRewritePattern<tt::ReduceOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tt::ReduceOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getNumOperands() != 1 || op->getNumResults() != 1)
      return failure();
    auto expand = op.getOperand(0).getDefiningOp<tt::ExpandDimsOp>();
    if (!expand || expand.getAxis() != op.getAxis() ||
        expand.getSrc().getType() != op->getResult(0).getType())
      return failure();
    Block &block = op.getRegion().front();
    if (block.getOperations().size() != 2 ||
        !isa<arith::AddFOp, arith::AddIOp>(block.front()) ||
        block.front().getOperand(0) != block.getArgument(0) ||
        block.front().getOperand(1) != block.getArgument(1) ||
        block.getTerminator()->getOperand(0) != block.front().getResult(0))
      return failure();
    rewriter.replaceOp(op, expand.getSrc());
    return success();
  }
};

// A transform descriptor can be populated before any payload is selected.
// Resolve argument indices in the actual kernel when matching the pattern.
static BlockArgument kernelArgument(Value ptr, StringRef function) {
  auto arg = dyn_cast<BlockArgument>(pointerRoot(ptr));
  if (!arg)
    return {};
  auto fn = dyn_cast<tt::FuncOp>(arg.getOwner()->getParentOp());
  if (!fn || fn.getName() != function ||
      arg.getOwner() != &fn.getBody().front() ||
      !isa<tt::PointerType>(arg.getType()))
    return {};
  return arg;
}

// Arguments may be disjoint while indirect accesses still alias. Replay
// needs to account for writes. Replacing an atomic also requires checking
// that reads cannot observe the destination through another pointer.
static bool hasOnlyKnownAccesses(tt::FuncOp fn, bool checkLoads) {
  auto result = fn.walk([&](Operation *op) {
    // The barrier between sweeps orders accesses but writes no data.
    if (op == fn || (!checkLoads && isa<tt::LoadOp>(op)) ||
        isa<gpu::BarrierOp, memref::AllocOp, memref::LoadOp, enzyme::LoadOp>(
            op))
      return WalkResult::advance();
    if (isa<tt::LoadOp, tt::StoreOp, tt::AtomicRMWOp, tt::AtomicCASOp>(op)) {
      auto arg = dyn_cast<BlockArgument>(pointerRoot(op->getOperand(0)));
      if (!arg || arg.getOwner() != &fn.getBody().front())
        return WalkResult::interrupt();
      return WalkResult::advance();
    }
    if (isa<memref::StoreOp, enzyme::StoreOp, memref::DeallocOp>(op)) {
      Value buffer = op->getOperand(isa<memref::DeallocOp>(op) ? 0 : 1);
      return buffer.getDefiningOp<memref::AllocOp>() ? WalkResult::advance()
                                                     : WalkResult::interrupt();
    }
    // Nested operations are themselves visited by walk.
    if (op->hasTrait<OpTrait::HasRecursiveMemoryEffects>() ||
        isMemoryEffectFree(op))
      return WalkResult::advance();
    return WalkResult::interrupt();
  });
  return !result.wasInterrupted();
}

// Single-site TTIR atomics may still conflict across programs or lanes.
// Keep the specialized row proof for dynamic strides known at launch.
struct RemoveTritonAtomics : OpRewritePattern<tt::AtomicRMWOp> {
  RemoveTritonAtomics(MLIRContext *ctx, StringRef function,
                      ArrayRef<int64_t> zeroedArgs, ArrayRef<int64_t> widthArgs,
                      int64_t rowWidth, int64_t columnTiles, bool fp32AtomicFtz,
                      PatternBenefit benefit)
      : OpRewritePattern(ctx, benefit), function(function),
        gradients(zeroedArgs), zeroedArgs(zeroedArgs), widthArgs(widthArgs),
        rowWidth(rowWidth), columnTiles(columnTiles),
        fp32AtomicFtz(fp32AtomicFtz) {}

  RemoveTritonAtomics(MLIRContext *ctx, StringRef function,
                      ArrayRef<int64_t> gradientArgs, ArrayRef<int64_t> grid,
                      ArrayRef<int64_t> zeroedArgs, bool fp32AtomicFtz,
                      bool cudaAtomicAdd, PatternBenefit benefit)
      : OpRewritePattern(ctx, benefit), function(function),
        gradients(gradientArgs), zeroedArgs(zeroedArgs), grid(grid),
        fp32AtomicFtz(fp32AtomicFtz), cudaAtomicAdd(cudaAtomicAdd) {}

  LogicalResult matchAndRewrite(tt::AtomicRMWOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getAtomicRmwOp() != tt::RMWOp::FADD ||
        op.getSem() != tt::MemSemantic::RELAXED ||
        op.getScope() != tt::MemSyncScope::GPU || !op.getResult().use_empty())
      return failure();
    auto type = dyn_cast<RankedTensorType>(op.getVal().getType());
    if (!type)
      return failure();
    Type elem = type.getElementType();
    if (!elem.isBF16() && !elem.isF16() && !(elem.isF32() && fp32AtomicFtz))
      return failure();
    auto arg = kernelArgument(op.getPtr(), function);
    if (!arg ||
        cast<tt::PointerType>(arg.getType()).getAddressSpace() !=
            tt::PtrAddrSpace::Global ||
        !llvm::is_contained(gradients, arg.getArgNumber()) ||
        op->getBlock() != arg.getOwner() ||
        !arg.getOwner()->getParent()->hasOneBlock())
      return failure();

    bool fresh = llvm::is_contained(zeroedArgs, arg.getArgNumber());
    if (!fresh && !(elem.isF32() && cudaAtomicAdd))
      return failure();
    auto fn = cast<tt::FuncOp>(arg.getOwner()->getParentOp());
    if (!hasOnlyKnownAccesses(fn, /*checkLoads=*/true))
      return failure();
    if (grid.empty() ? !isUniqueRow(op, arg)
                     : !enzyme::hasUniqueTritonWriters(op, arg, grid))
      return failure();

    Location loc = op.getLoc();
    Value val = op.getVal();
    Value zero =
        arith::ConstantOp::create(rewriter, loc, rewriter.getZeroAttr(type));
    if (fresh) {
      val = addToZero(rewriter, loc, val, zero, elem);
    } else {
      // CUDA global atom.add.f32 flushes subnormal inputs and results.
      // A plain addf could also contract with the producer of val. Force
      // one rounded, non-contracting add on targets with this contract.
      Value old = tt::LoadOp::create(rewriter, loc, op.getPtr(), op.getMask(),
                                     op.getMask() ? zero : Value());
      val = tt::ElementwiseInlineAsmOp::create(
                rewriter, loc, TypeRange{type}, "add.rn.ftz.f32 $0, $1, $2;",
                "=f,f,f", /*pure=*/true, /*packed_element=*/1,
                ValueRange{old, val})
                ->getResult(0);
    }
    tt::StoreOp::create(rewriter, loc, op.getPtr(), val, op.getMask());
    rewriter.eraseOp(op);
    return success();
  }

private:
  static Value addToZero(PatternRewriter &rewriter, Location loc, Value val,
                         Value zero, Type elem) {
    auto type = cast<RankedTensorType>(val.getType());
    // Adding an already rounded contribution to +0 maps -0 to +0. A
    // select also prevents contraction with a preceding multiply that
    // underflows to -0. On targets with FTZ global FP32 atomics, either
    // sign of a subnormal input produces +0 as well.
    Value isZero;
    if (elem.isF32()) {
      auto minNormal =
          rewriter.getF32FloatAttr(std::numeric_limits<float>::min());
      Value threshold = arith::ConstantOp::create(
          rewriter, loc, DenseElementsAttr::get(type, minNormal));
      Value abs = math::AbsFOp::create(rewriter, loc, val);
      isZero = arith::CmpFOp::create(rewriter, loc, arith::CmpFPredicate::OLT,
                                     abs, threshold);
    } else {
      isZero = arith::CmpFOp::create(rewriter, loc, arith::CmpFPredicate::OEQ,
                                     val, zero);
    }
    return arith::SelectOp::create(rewriter, loc, isZero, zero, val);
  }

  bool isUniqueRow(tt::AtomicRMWOp op, BlockArgument arg) const {
    if (cast<RankedTensorType>(op.getVal().getType()).getRank() != 1 ||
        rowWidth <= 0 || rowWidth > INT32_MAX)
      return false;
    auto ptr = op.getPtr().getDefiningOp<tt::AddPtrOp>();
    if (!ptr || !ptr->hasOneUse())
      return false;
    auto base = ptr.getPtr().getDefiningOp<tt::SplatOp>();
    if (!base || !base->hasOneUse())
      return false;
    auto row = base.getSrc().getDefiningOp<tt::AddPtrOp>();
    return row && row->hasOneUse() && row.getPtr() == arg && arg.hasOneUse() &&
           isRowOffset(row.getOffset(), arg.getOwner()) &&
           isColumn(ptr.getOffset(), op.getMask(), arg.getOwner());
  }

  static bool isPid(Value v, tt::ProgramIDDim axis) {
    auto pid = v.getDefiningOp<tt::GetProgramIdOp>();
    return pid && pid.getAxis() == axis;
  }

  bool isWidth(Value v, Block *entry) const {
    if (auto splat = v.getDefiningOp<tt::SplatOp>())
      v = splat.getSrc();
    if (auto ext = v.getDefiningOp<arith::ExtSIOp>())
      v = ext.getIn();
    APInt c;
    if (matchPattern(v, m_ConstantInt(&c)))
      return c.getSExtValue() == rowWidth;
    auto arg = dyn_cast<BlockArgument>(v);
    return arg && arg.getOwner() == entry && arg.getType().isInteger(32) &&
           llvm::is_contained(widthArgs, arg.getArgNumber());
  }

  // Signed i32 program ids and widths fit in a widened i64 product.
  bool isRowOffset(Value offset, Block *entry) const {
    auto mul = offset.getDefiningOp<arith::MulIOp>();
    if (!mul || !offset.getType().isInteger(64))
      return false;
    auto match = [&](Value row, Value stride) {
      auto ext = row.getDefiningOp<arith::ExtSIOp>();
      return ext && isPid(ext.getIn(), tt::ProgramIDDim::X) &&
             isWidth(stride, entry);
    };
    return match(mul.getLhs(), mul.getRhs()) ||
           match(mul.getRhs(), mul.getLhs());
  }

  // col = pid_y * B + arange(0, B), or just arange for a single tile.
  // Division and remainder by B recover the unique tile and lane. Check
  // the padded extent too, since the comparison is signed i32.
  bool isColumn(Value col, Value mask, Block *entry) const {
    auto type = dyn_cast<RankedTensorType>(col.getType());
    if (!type || type.getRank() != 1 || !type.getElementType().isInteger(32))
      return false;
    int64_t block = type.getDimSize(0);
    if (block <= 0 || columnTiles != 1 + (rowWidth - 1) / block ||
        columnTiles * block > (int64_t{1} << 31))
      return false;
    if (mask) {
      auto cmp = mask.getDefiningOp<arith::CmpIOp>();
      if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt ||
          cmp.getLhs() != col || !isWidth(cmp.getRhs(), entry))
        return false;
    } else if (rowWidth != columnTiles * block) {
      return false;
    }

    auto isRange = [&](Value v) {
      auto range = v.getDefiningOp<tt::MakeRangeOp>();
      return range && range.getStart() == 0 && range.getEnd() == block;
    };
    if (columnTiles == 1 && isRange(col))
      return true;
    auto add = col.getDefiningOp<arith::AddIOp>();
    if (!add)
      return false;
    auto match = [&](Value lanes, Value start) {
      auto splat = start.getDefiningOp<tt::SplatOp>();
      if (!splat || !isRange(lanes))
        return false;
      auto mul = splat.getSrc().getDefiningOp<arith::MulIOp>();
      return mul && ((isPid(mul.getLhs(), tt::ProgramIDDim::Y) &&
                      getConstantIntValue(mul.getRhs()) == block) ||
                     (isPid(mul.getRhs(), tt::ProgramIDDim::Y) &&
                      getConstantIntValue(mul.getLhs()) == block));
    };
    return match(add.getLhs(), add.getRhs()) ||
           match(add.getRhs(), add.getLhs());
  }

  std::string function;
  SmallVector<int64_t> gradients, zeroedArgs, widthArgs, grid;
  int64_t rowWidth = 0, columnTiles = 0;
  bool fp32AtomicFtz, cudaAtomicAdd = false;
};

// Rebuild only address and mask arithmetic. Loop-carried values, additional
// memory reads and control flow invalidate this recipe.
static bool collectRecipe(Value value, scf::ForOp loop, tt::LoadOp source,
                          llvm::SetVector<Operation *> &recipe) {
  if (value == loop.getInductionVar() || loop.isDefinedOutsideOfLoop(value))
    return true;
  Operation *op = value.getDefiningOp();
  if (!op || op->getBlock() != loop.getBody())
    return false;
  if (recipe.contains(op))
    return true;
  if (op != source &&
      !isa<arith::ConstantOp, arith::AddIOp, arith::SubIOp, arith::MulIOp,
           arith::CmpIOp, arith::AndIOp, arith::OrIOp, tt::AddPtrOp,
           tt::MakeRangeOp, tt::SplatOp, tt::ExpandDimsOp, tt::BroadcastOp,
           tt::TransOp>(op))
    return false;
  for (Value operand : op->getOperands())
    if (!collectRecipe(operand, loop, source, recipe))
      return false;
  recipe.insert(op);
  return true;
}

static bool isUnitLoop(scf::ForOp loop) {
  return !loop.getUnsignedCmp() &&
         loop.getInductionVar().getType().isInteger(32) &&
         matchPattern(loop.getLowerBound(), m_Zero()) &&
         matchPattern(loop.getStep(), m_One());
}

// Enzyme may materialize max(upper, 0) independently in each sweep.
// The unclamped bound is equivalent whenever the loop body executes.
static bool isTripCount(Value count, Value upper) {
  if (count == upper)
    return true;
  auto max = count.getDefiningOp<arith::MaxSIOp>();
  return max &&
         ((max.getLhs() == upper && matchPattern(max.getRhs(), m_Zero())) ||
          (max.getRhs() == upper && matchPattern(max.getLhs(), m_Zero())));
}

static bool visitsAllSlots(memref::AllocOp alloc, scf::ForOp forward,
                           scf::ForOp reverse, Value last) {
  if (!isUnitLoop(forward) || !isUnitLoop(reverse))
    return false;
  Value upper = forward.getUpperBound();
  if (alloc.getType().hasStaticShape()) {
    int64_t length = alloc.getType().getDimSize(0);
    return length > 0 && getConstantIntValue(upper) == length &&
           getConstantIntValue(reverse.getUpperBound()) == length &&
           getConstantIntValue(last) == length - 1;
  }

  auto extent =
      alloc.getDynamicSizes()[0].getDefiningOp<arith::IndexCastUIOp>();
  auto sub = last.getDefiningOp<arith::SubIOp>();
  return reverse.getUpperBound() == upper && extent &&
         isTripCount(extent.getIn(), upper) && sub &&
         matchPattern(sub.getRhs(), m_One()) &&
         isTripCount(sub.getLhs(), upper);
}

// Enzyme's annotated loads/stores can carry dynamic sizes after the indices.
template <typename PlainOp, typename AnnotatedOp>
static arith::IndexCastUIOp getTapeIndex(Operation *access) {
  OperandRange indices = isa<PlainOp>(access)
                             ? cast<PlainOp>(access).getIndices()
                             : cast<AnnotatedOp>(access).getIndices();
  if (indices.size() != 1)
    return {};
  return indices.front().getDefiningOp<arith::IndexCastUIOp>();
}

// Restrict this optimization to Enzyme's two sibling unit-stride loops.
// The producer stores slot i exactly once. The consumer reads slot n-1-j,
// so cloning the load with i := n-1-j reproduces the captured tile.
struct ReplayImmutableLoad : OpRewritePattern<memref::AllocOp> {
  ReplayImmutableLoad(MLIRContext *ctx, StringRef function,
                      ArrayRef<int64_t> readonlyArgs,
                      ArrayRef<int64_t> noaliasArgs, PatternBenefit benefit)
      : OpRewritePattern(ctx, benefit), function(function),
        readonlyArgs(readonlyArgs), noaliasArgs(noaliasArgs) {}

  LogicalResult matchAndRewrite(memref::AllocOp alloc,
                                PatternRewriter &rewriter) const override {
    auto type = alloc.getType();
    if (type.getRank() != 1 || !type.getLayout().isIdentity() ||
        type.getMemorySpace())
      return failure();
    Operation *store = nullptr, *load = nullptr;
    memref::DeallocOp dealloc;
    for (Operation *user : alloc->getUsers()) {
      if (!store && isa<memref::StoreOp, enzyme::StoreOp>(user))
        store = user;
      else if (!load && isa<memref::LoadOp, enzyme::LoadOp>(user))
        load = user;
      else if (!dealloc && isa<memref::DeallocOp>(user))
        dealloc = cast<memref::DeallocOp>(user);
      else
        return failure();
    }
    // A memref can itself be the value stored into a different memref.
    // Such an escape is not a write of a slot in this allocation.
    if (!store || !load || store->getOperand(1) != alloc.getResult())
      return failure();
    auto forward = dyn_cast<scf::ForOp>(store->getParentOp());
    auto reverse = dyn_cast<scf::ForOp>(load->getParentOp());
    if (!forward || !reverse || forward == reverse ||
        forward->getBlock() != alloc->getBlock() ||
        reverse->getBlock() != alloc->getBlock() ||
        !forward->isBeforeInBlock(reverse) ||
        (dealloc && (dealloc->getBlock() != alloc->getBlock() ||
                     !reverse->isBeforeInBlock(dealloc))))
      return failure();

    auto write = getTapeIndex<memref::StoreOp, enzyme::StoreOp>(store);
    auto read = getTapeIndex<memref::LoadOp, enzyme::LoadOp>(load);
    if (!write || !read || write.getIn() != forward.getInductionVar())
      return failure();
    auto slot = read.getIn().getDefiningOp<arith::SubIOp>();
    if (!slot || slot.getRhs() != reverse.getInductionVar() ||
        !visitsAllSlots(alloc, forward, reverse, slot.getLhs()))
      return failure();

    Value saved = store->getOperand(0);
    Value tile = saved;
    if (auto trans = tile.getDefiningOp<tt::TransOp>())
      tile = trans.getSrc();
    auto source = tile.getDefiningOp<tt::LoadOp>();
    if (!source || source->getBlock() != forward.getBody() ||
        source.getIsVolatile() || (source.getMask() && !source.getOther()) ||
        !isImmutable(source.getPtr()))
      return failure();
    llvm::SetVector<Operation *> recipe;
    if (!collectRecipe(saved, forward, source, recipe))
      return failure();

    rewriter.setInsertionPoint(load);
    IRMapping mapping;
    mapping.map(forward.getInductionVar(), read.getIn());
    for (Operation *op : recipe)
      rewriter.clone(*op, mapping);
    rewriter.replaceOp(load, mapping.lookup(saved));
    rewriter.eraseOp(store);
    if (dealloc)
      rewriter.eraseOp(dealloc);

    rewriter.eraseOp(alloc);
    return success();
  }

private:
  bool isImmutable(Value ptr) const {
    BlockArgument arg = kernelArgument(ptr, function);
    if (!arg || findInvalidUse<tt::LoadOp>(arg))
      return false;
    int64_t index = arg.getArgNumber();
    if (llvm::is_contained(readonlyArgs, index))
      return true;
    return llvm::is_contained(noaliasArgs, index) &&
           hasOnlyKnownAccesses(cast<tt::FuncOp>(arg.getOwner()->getParentOp()),
                                /*checkLoads=*/false);
  }

  std::string function;
  SmallVector<int64_t> readonlyArgs, noaliasArgs;
};

// Dot pullbacks can have one primal tile extended from f16 and an f32
// cotangent. Rounding the cotangent to f16 can enable tensor cores, but
// changes the derivative. Require both an explicit policy and an f16 result
// consumer and leave the f32 accumulator untouched.
struct NarrowDotInputs : OpRewritePattern<tt::DotOp> {
  NarrowDotInputs(MLIRContext *ctx, StringRef function, PatternBenefit benefit)
      : OpRewritePattern(ctx, benefit), function(function) {}

  static Value halfInput(Value operand) {
    if (auto ext = operand.getDefiningOp<arith::ExtFOp>())
      if (cast<RankedTensorType>(ext.getIn().getType())
              .getElementType()
              .isF16())
        return ext.getIn();
    return {};
  }

  LogicalResult matchAndRewrite(tt::DotOp op,
                                PatternRewriter &rewriter) const override {
    auto fn = op->getParentOfType<tt::FuncOp>();
    if (!fn || fn.getName() != function || !op->hasOneUse() ||
        op.getInputPrecision() != tt::InputPrecision::IEEE ||
        op.getMaxNumImpreciseAcc() != 0)
      return failure();
    auto trunc = dyn_cast<arith::TruncFOp>(*op->getUsers().begin());
    if (!trunc ||
        !cast<RankedTensorType>(trunc.getType()).getElementType().isF16())
      return failure();
    for (Value value : op->getOperands()) {
      auto type = cast<RankedTensorType>(value.getType());
      if (type.getRank() != 2 || !type.getElementType().isF32() ||
          type.getEncoding() || !type.hasStaticShape() ||
          type.getDimSize(0) < 16 || type.getDimSize(1) < 16)
        return failure();
    }
    Value lhs = halfInput(op.getA());
    Value rhs = halfInput(op.getB());
    if (!lhs && !rhs)
      return failure();
    auto narrow = [&](TypedValue<RankedTensorType> x) {
      return arith::TruncFOp::create(rewriter, op.getLoc(),
                                     x.getType().clone(rewriter.getF16Type()),
                                     x)
          .getResult();
    };
    if (!lhs)
      lhs = narrow(op.getA());
    if (!rhs)
      rhs = narrow(op.getB());
    rewriter.modifyOpInPlace(op, [&] {
      op.getAMutable().set(lhs);
      op.getBMutable().set(rhs);
    });
    return success();
  }

private:
  std::string function;
};

template <class Combiner> bool reducesRow(tt::ReduceOp reduce, Value input) {
  if (!reduce || reduce.getNumOperands() != 1 ||
      reduce.getOperand(0) != input || reduce.getAxis() != 0 ||
      cast<RankedTensorType>(input.getType()).getRank() != 1)
    return false;
  Block &block = reduce.getRegion().front();
  auto combine = dyn_cast<Combiner>(block.front());
  return block.getOperations().size() == 2 && combine &&
         combine.getLhs() == block.getArgument(0) &&
         combine.getRhs() == block.getArgument(1) &&
         block.getTerminator()->getOperand(0) == combine.getResult();
}

struct DetachSoftmaxShift : OpRewritePattern<arith::SubFOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::SubFOp centered,
                                PatternRewriter &rewriter) const override {
    if (!centered->hasOneUse())
      return failure();
    auto shift = centered.getRhs().getDefiningOp<tt::SplatOp>();
    if (!shift ||
        !reducesRow<arith::MaxNumFOp>(
            shift.getSrc().getDefiningOp<tt::ReduceOp>(), centered.getLhs()))
      return failure();

    auto exp = dyn_cast<math::ExpOp>(*centered->getUsers().begin());
    if (!exp || !llvm::hasNItems(exp->getUses(), 2))
      return failure();
    arith::DivFOp divide;
    for (Operation *user : exp->getUsers())
      if (auto div = dyn_cast<arith::DivFOp>(user))
        divide = div;
    if (!divide || divide.getLhs() != exp.getResult())
      return failure();
    auto denominator = divide.getRhs().getDefiningOp<tt::SplatOp>();
    if (!denominator || !denominator->hasOneUse())
      return failure();
    auto sum = denominator.getSrc().getDefiningOp<tt::ReduceOp>();
    if (!reducesRow<arith::AddFOp>(sum, exp.getResult()) || !sum->hasOneUse())
      return failure();

    // Detach only this use. A separately returned maximum still needs its AD.
    Value detached = enzyme::IgnoreDerivativesOp::create(
        rewriter, centered.getLoc(), shift.getType(), shift.getResult());
    rewriter.modifyOpInPlace(
        centered, [&] { centered.getRhsMutable().assign(detached); });
    return success();
  }
};

} // namespace

namespace mlir::enzyme {
void addFoldExpandedSum(RewritePatternSet &patterns, PatternBenefit benefit) {
  patterns.add<FoldExpandedSum>(patterns.getContext(), benefit);
}
void addDetachSoftmaxShift(RewritePatternSet &patterns,
                           PatternBenefit benefit) {
  patterns.add<DetachSoftmaxShift>(patterns.getContext(), benefit);
}
void addNarrowDotInputs(RewritePatternSet &patterns, StringRef function,
                        PatternBenefit benefit) {
  patterns.add<NarrowDotInputs>(patterns.getContext(), function, benefit);
}
void addStoreZeroedGradient(RewritePatternSet &patterns, StringRef function,
                            ArrayRef<int64_t> zeroedArgs,
                            ArrayRef<int64_t> widthArgs, int64_t rowWidth,
                            int64_t columnTiles, bool fp32AtomicFtz,
                            PatternBenefit benefit) {
  patterns.add<RemoveTritonAtomics>(patterns.getContext(), function, zeroedArgs,
                                    widthArgs, rowWidth, columnTiles,
                                    fp32AtomicFtz, benefit);
}
void addRemoveTritonAtomics(RewritePatternSet &patterns, StringRef function,
                            ArrayRef<int64_t> gradientArgs,
                            ArrayRef<int64_t> gradientGrid,
                            ArrayRef<int64_t> zeroedArgs, bool fp32AtomicFtz,
                            bool cudaAtomicAdd, PatternBenefit benefit) {
  patterns.add<RemoveTritonAtomics>(patterns.getContext(), function,
                                    gradientArgs, gradientGrid, zeroedArgs,
                                    fp32AtomicFtz, cudaAtomicAdd, benefit);
}
void addReplayImmutableLoad(RewritePatternSet &patterns, StringRef function,
                            ArrayRef<int64_t> readonlyArgs,
                            ArrayRef<int64_t> noaliasArgs,
                            PatternBenefit benefit) {
  patterns.add<ReplayImmutableLoad>(patterns.getContext(), function,
                                    readonlyArgs, noaliasArgs, benefit);
}
} // namespace mlir::enzyme

namespace {

using Options = enzyme::EnzymeTritonOptPassOptions;

// Register the selected patterns together so a rewrite can expose matches
// for any other pattern, irrespective of their registration order.
static LogicalResult populateTritonPatterns(RewritePatternSet &patterns,
                                            tt::FuncOp fn,
                                            const Options &options) {
  if (options.foldExpandedSum)
    enzyme::addFoldExpandedSum(patterns);

  for (int64_t index : options.readonlyArgs) {
    if (index < 0 || index >= fn.getNumArguments() ||
        !isa<tt::PointerType>(fn.getArgument(index).getType()) ||
        findInvalidUse<tt::LoadOp>(fn.getArgument(index)))
      return fn.emitError("expected a read-only pointer argument at index ")
             << index;
  }
  for (int64_t index : options.noaliasArgs) {
    if (index < 0 || index >= fn.getNumArguments() ||
        !isa<tt::PointerType>(fn.getArgument(index).getType()))
      return fn.emitError("expected a pointer argument at index ") << index;
  }
  if (!options.readonlyArgs.empty() || !options.noaliasArgs.empty())
    enzyme::addReplayImmutableLoad(patterns, fn.getName(), options.readonlyArgs,
                                   options.noaliasArgs);

  bool tiled = !options.gradientArgs.empty() || !options.gradientGrid.empty();
  if (tiled) {
    if (options.gradientArgs.empty() || options.gradientGrid.size() != 3 ||
        llvm::any_of(options.gradientGrid,
                     [](int64_t n) { return n <= 0 || n > INT32_MAX; }))
      return fn.emitError(
          "gradient-args requires three positive i32 gradient-grid bounds");
    for (int64_t index : options.gradientArgs)
      if (index < 0 || index >= fn.getNumArguments() ||
          !isa<tt::PointerType>(fn.getArgument(index).getType()))
        return fn.emitError("expected a gradient pointer at index ") << index;
    for (int64_t index : options.zeroedArgs)
      if (!llvm::is_contained(options.gradientArgs, index))
        return fn.emitError("zeroed-args must be a subset of gradient-args");
    enzyme::addRemoveTritonAtomics(
        patterns, fn.getName(), options.gradientArgs, options.gradientGrid,
        options.zeroedArgs, options.fp32AtomicFtz, options.cudaAtomicAdd);
  }
  // One kernel may use runtime strides for a subset of its gradients.
  // Register both proofs when the launcher supplies both sets of facts.
  if (!options.zeroedArgs.empty() &&
      (!tiled || options.rowWidth || options.columnTiles ||
       !options.widthArgs.empty())) {
    if (tiled && (options.gradientGrid[1] != options.columnTiles ||
                  options.gradientGrid[2] != 1))
      return fn.emitError("row proof requires a (rows, column-tiles, 1) grid");
    if (options.rowWidth <= 0 || options.rowWidth > INT32_MAX ||
        options.columnTiles <= 0 || options.columnTiles > INT32_MAX)
      return fn.emitError(
          "zeroed-args requires positive i32 row-width and column-tiles");
    for (int64_t index : options.zeroedArgs)
      if (index < 0 || index >= fn.getNumArguments() ||
          !isa<tt::PointerType>(fn.getArgument(index).getType()))
        return fn.emitError("expected a gradient pointer at index ") << index;
    for (int64_t index : options.widthArgs)
      if (index < 0 || index >= fn.getNumArguments() ||
          !fn.getArgument(index).getType().isInteger(32))
        return fn.emitError("expected an i32 width at index ") << index;
    enzyme::addStoreZeroedGradient(patterns, fn.getName(), options.zeroedArgs,
                                   options.widthArgs, options.rowWidth,
                                   options.columnTiles, options.fp32AtomicFtz);
  }

  if (options.allowFp16Dot)
    enzyme::addNarrowDotInputs(patterns, fn.getName());

  if (options.detachSoftmaxShift)
    enzyme::addDetachSoftmaxShift(patterns);

  return success();
}
#endif

static LogicalResult
optimize(ModuleOp module, const enzyme::EnzymeTritonOptPassOptions &options) {
#if ENZYME_JAX_ENABLE_TRITON
  if (options.max_iterations == 0 || options.max_iterations < -1)
    return module.emitError("max_iterations must be positive or -1");

  GreedyRewriteConfig config;
  config.setMaxIterations(options.max_iterations);
  config.setUseTopDownTraversal(options.top_down);
  config.enableFolding();
  config.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Normal);

  // Keep folding and dead-code elimination inside TTIR. In particular, a
  // surrounding module may contain StableHLO and unrelated functions.
  auto run = [&](tt::FuncOp fn) -> LogicalResult {
    RewritePatternSet patterns(module.getContext());
    if (failed(populateTritonPatterns(patterns, fn, options)))
      return failure();
    if (failed(applyPatternsGreedily(fn, std::move(patterns), config)))
      return fn.emitError("enzyme-triton-opt did not converge");
    return success();
  };

  if (!options.function.empty()) {
    auto fn = module.lookupSymbol<tt::FuncOp>(options.function);
    if (!fn || fn.isExternal())
      return module.emitError("expected a defined tt.func named '")
             << options.function << "'";
    return run(fn);
  }

  if (!options.gradientArgs.empty() || !options.gradientGrid.empty())
    return module.emitError("gradient-args requires a function name");

  if (!options.zeroedArgs.empty())
    return module.emitError("zeroed-args requires a function name");

  if (!options.readonlyArgs.empty())
    return module.emitError("readonly-args requires a function name");

  if (!options.noaliasArgs.empty())
    return module.emitError("noalias-args requires a function name");

  if (options.allowFp16Dot)
    return module.emitError("allow-fp16-dot requires a function name");

  WalkResult result = module.walk([&](tt::FuncOp fn) {
    if (!fn.isExternal() && failed(run(fn)))
      return WalkResult::interrupt();
    return WalkResult::advance();
  });
  return failure(result.wasInterrupted());
#else
  return module.emitError("Triton is disabled in this build");
#endif
}

struct EnzymeTritonOptPass final
    : enzyme::impl::EnzymeTritonOptPassBase<EnzymeTritonOptPass> {
  using Base::Base;

  void runOnOperation() override {
    enzyme::EnzymeTritonOptPassOptions options;
    options.max_iterations = max_iterations;
    options.top_down = top_down;
    options.foldExpandedSum = foldExpandedSum;
    options.function = function;
    options.readonlyArgs.assign(readonlyArgs.begin(), readonlyArgs.end());
    options.noaliasArgs.assign(noaliasArgs.begin(), noaliasArgs.end());
    options.gradientArgs.assign(gradientArgs.begin(), gradientArgs.end());
    options.gradientGrid.assign(gradientGrid.begin(), gradientGrid.end());
    options.cudaAtomicAdd = cudaAtomicAdd;
    options.zeroedArgs.assign(zeroedArgs.begin(), zeroedArgs.end());
    options.widthArgs.assign(widthArgs.begin(), widthArgs.end());
    options.rowWidth = rowWidth;
    options.columnTiles = columnTiles;
    options.fp32AtomicFtz = fp32AtomicFtz;
    options.allowFp16Dot = allowFp16Dot;
    options.detachSoftmaxShift = detachSoftmaxShift;

    if (failed(optimize(getOperation(), options)))
      signalPassFailure();
  }
};
} // namespace
