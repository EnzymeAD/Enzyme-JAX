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
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/SetVector.h"
#endif

namespace mlir::enzyme {
#define GEN_PASS_DEF_ENZYMETRITONOPTPASS
#include "src/enzyme_ad/jax/Passes/Passes.h.inc"
} // namespace mlir::enzyme

using namespace mlir;

namespace {
#if ENZYME_JAX_ENABLE_TRITON
namespace tt = mlir::triton;

// The argument contract covers aliases outside the function as well. Reject
// visible writes or escapes so a mistaken ABI index cannot silently select an
// adjoint buffer. Only follow pointer-preserving operands.
static bool readOnlyUses(Value arg) {
  SmallVector<Value> worklist{arg};
  while (!worklist.empty()) {
    Value ptr = worklist.pop_back_val();
    for (OpOperand &use : ptr.getUses()) {
      Operation *op = use.getOwner();
      if (use.getOperandNumber() != 0)
        return false;
      if (isa<tt::LoadOp>(op))
        continue;
      if (!isa<tt::AddPtrOp, tt::SplatOp, tt::BroadcastOp, tt::ExpandDimsOp,
               tt::TransOp, tt::ReshapeOp>(op))
        return false;
      worklist.push_back(op->getResult(0));
    }
  }
  return true;
}

static Value pointerRoot(Value ptr) {
  while (Operation *op = ptr.getDefiningOp()) {
    if (!isa<tt::AddPtrOp, tt::SplatOp, tt::BroadcastOp, tt::ExpandDimsOp,
             tt::TransOp, tt::ReshapeOp>(op))
      break;
    ptr = op->getOperand(0);
  }
  return ptr;
}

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

static bool visitsAllSlots(scf::ForOp loop, int64_t length) {
  return loop.getInductionVar().getType().isInteger(32) &&
         matchPattern(loop.getLowerBound(), m_Zero()) &&
         getConstantIntValue(loop.getUpperBound()) == length &&
         matchPattern(loop.getStep(), m_One());
}

// Restrict this optimization to Enzyme's two sibling unit-stride loops.
// The producer stores slot i exactly once. The consumer reads slot n-1-j,
// so cloning the load with i := n-1-j reproduces the captured tile.
static void rematerialize(memref::AllocOp alloc, ArrayRef<Value> immutable) {
  auto type = alloc.getType();
  if (type.getRank() != 1 || !type.hasStaticShape() ||
      type.getDimSize(0) <= 0 || !type.getLayout().isIdentity() ||
      type.getMemorySpace())
    return;
  memref::StoreOp store;
  memref::LoadOp load;
  memref::DeallocOp dealloc;
  for (Operation *user : alloc->getUsers()) {
    if (!store && isa<memref::StoreOp>(user))
      store = cast<memref::StoreOp>(user);
    else if (!load && isa<memref::LoadOp>(user))
      load = cast<memref::LoadOp>(user);
    else if (!dealloc && isa<memref::DeallocOp>(user))
      dealloc = cast<memref::DeallocOp>(user);
    else
      return;
  }
  // A memref can itself be the value stored into a different memref.
  // Such an escape is not a write of a slot in this allocation.
  if (!store || !load || store.getMemRef() != alloc.getResult() ||
      store.getIndices().size() != 1 || load.getIndices().size() != 1)
    return;
  auto forward = dyn_cast<scf::ForOp>(store->getParentOp());
  auto reverse = dyn_cast<scf::ForOp>(load->getParentOp());
  int64_t length = type.getDimSize(0);
  if (!forward || !reverse || forward == reverse ||
      forward->getBlock() != alloc->getBlock() ||
      reverse->getBlock() != alloc->getBlock() ||
      !forward->isBeforeInBlock(reverse) || !visitsAllSlots(forward, length) ||
      !visitsAllSlots(reverse, length) ||
      (dealloc && (dealloc->getBlock() != alloc->getBlock() ||
                   !reverse->isBeforeInBlock(dealloc))))
    return;

  auto write = store.getIndices()[0].getDefiningOp<arith::IndexCastUIOp>();
  auto read = load.getIndices()[0].getDefiningOp<arith::IndexCastUIOp>();
  if (!write || !read || write.getIn() != forward.getInductionVar())
    return;
  auto slot = read.getIn().getDefiningOp<arith::SubIOp>();
  if (!slot || slot.getRhs() != reverse.getInductionVar() ||
      getConstantIntValue(slot.getLhs()) != length - 1)
    return;

  Value saved = store.getValue();
  Value tile = saved;
  if (auto trans = tile.getDefiningOp<tt::TransOp>())
    tile = trans.getSrc();
  auto source = tile.getDefiningOp<tt::LoadOp>();
  if (!source || source->getBlock() != forward.getBody() ||
      source.getIsVolatile() || (source.getMask() && !source.getOther()) ||
      !llvm::is_contained(immutable, pointerRoot(source.getPtr())))
    return;
  llvm::SetVector<Operation *> recipe;
  if (!collectRecipe(saved, forward, source, recipe))
    return;

  IRRewriter rewriter(alloc.getContext());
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
}

// Dot pullbacks can have one primal tile extended from f16 and an f32
// cotangent. Rounding the cotangent to f16 can enable tensor cores, but
// changes the derivative. Require both an explicit policy and an f16 result
// consumer and leave the f32 accumulator untouched.
struct NarrowDotInputs : OpRewritePattern<tt::DotOp> {
  using OpRewritePattern::OpRewritePattern;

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
    if (!op->hasOneUse() ||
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
};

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
#endif

struct EnzymeTritonOptPass final
    : enzyme::impl::EnzymeTritonOptPassBase<EnzymeTritonOptPass> {
  using Base::Base;

  void runOnOperation() override {
#if ENZYME_JAX_ENABLE_TRITON
    ModuleOp module = getOperation();
    Operation *scope = module;
    SmallVector<Value> immutable;
    if (!function.empty()) {
      auto fn = module.lookupSymbol<tt::FuncOp>(function);
      if (!fn || fn.isExternal()) {
        module.emitError("expected a defined tt.func named '")
            << function << "'";
        return signalPassFailure();
      }
      scope = fn;
      for (int64_t index : readonlyArgs) {
        if (index < 0 || index >= fn.getNumArguments() ||
            !isa<tt::PointerType>(fn.getArgument(index).getType()) ||
            !readOnlyUses(fn.getArgument(index))) {
          fn.emitError("expected a read-only pointer argument at index ")
              << index;
          return signalPassFailure();
        }
        immutable.push_back(fn.getArgument(index));
      }
    } else if (allowFp16Dot) {
      module.emitError("allow-fp16-dot requires a function name");
      return signalPassFailure();
    } else if (!readonlyArgs.empty()) {
      module.emitError("readonly-args requires a function name");
      return signalPassFailure();
    }

    RewritePatternSet patterns(&getContext());
    patterns.add<FoldExpandedSum>(&getContext());
    if (allowFp16Dot)
      patterns.add<NarrowDotInputs>(&getContext());
    walkAndApplyPatterns(scope, std::move(patterns));
    if (!immutable.empty()) {
      SmallVector<memref::AllocOp> tapes;
      scope->walk([&](memref::AllocOp alloc) { tapes.push_back(alloc); });
      for (memref::AllocOp alloc : tapes)
        rematerialize(alloc, immutable);
    }
#else
    getOperation().emitError("Triton is disabled in this build");
    signalPassFailure();
#endif
  }
};
} // namespace
