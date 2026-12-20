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
#include "src/enzyme_ad/jax/Passes/EnzymeTritonPatterns.h"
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

// These operations preserve the identity of the underlying pointer argument.
static bool isAddressOp(Operation *op) {
  return isa<tt::AddPtrOp, tt::SplatOp, tt::BroadcastOp, tt::ExpandDimsOp,
             tt::TransOp, tt::ReshapeOp>(op);
}

// A contract covers aliases outside the function as well. Reject visible
// conflicting accesses and escapes before making any changes to the kernel.
template <typename AccessOp> static Operation *findInvalidUse(Value arg) {
  SmallVector<Value> worklist{arg};
  while (!worklist.empty()) {
    Value ptr = worklist.pop_back_val();
    for (OpOperand &use : ptr.getUses()) {
      Operation *op = use.getOwner();
      if (use.getOperandNumber() != 0)
        return op;
      if (isa<AccessOp>(op))
        continue;
      if (!isAddressOp(op))
        return op;
      worklist.push_back(op->getResult(0));
    }
  }
  return nullptr;
}

static Value pointerRoot(Value ptr) {
  while (Operation *op = ptr.getDefiningOp()) {
    if (!isAddressOp(op))
      break;
    ptr = op->getOperand(0);
  }
  return ptr;
}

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

// Disjoint arguments do not rule out a store through a pointer loaded from
// memory or constructed from an integer. Account for every write in the
// differentiated kernel, including the gradient atomics in the reverse sweep.
static bool hasOnlyKnownWrites(tt::FuncOp fn) {
  auto result = fn.walk([&](Operation *op) {
    // The barrier between sweeps orders accesses but writes no data.
    if (op == fn || isa<tt::LoadOp, gpu::BarrierOp, memref::AllocOp,
                        memref::LoadOp, enzyme::LoadOp>(op))
      return WalkResult::advance();
    if (isa<tt::StoreOp, tt::AtomicRMWOp, tt::AtomicCASOp>(op)) {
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
           hasOnlyKnownWrites(cast<tt::FuncOp>(arg.getOwner()->getParentOp()));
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

struct DiscardOutputStore : OpRewritePattern<tt::StoreOp> {
  DiscardOutputStore(MLIRContext *ctx, StringRef function,
                     ArrayRef<int64_t> outputs, PatternBenefit benefit)
      : OpRewritePattern(ctx, benefit), function(function), outputs(outputs) {}

  LogicalResult matchAndRewrite(tt::StoreOp op,
                                PatternRewriter &rewriter) const override {
    BlockArgument arg = kernelArgument(op.getPtr(), function);
    if (!arg || !llvm::is_contained(outputs, arg.getArgNumber()) ||
        findInvalidUse<tt::StoreOp>(arg))
      return failure();
    rewriter.eraseOp(op);
    return success();
  }

private:
  std::string function;
  SmallVector<int64_t> outputs;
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
void addReplayImmutableLoad(RewritePatternSet &patterns, StringRef function,
                            ArrayRef<int64_t> readonlyArgs,
                            ArrayRef<int64_t> noaliasArgs,
                            PatternBenefit benefit) {
  patterns.add<ReplayImmutableLoad>(patterns.getContext(), function,
                                    readonlyArgs, noaliasArgs, benefit);
}
void addDiscardOutputStore(RewritePatternSet &patterns, StringRef function,
                           ArrayRef<int64_t> outputs, PatternBenefit benefit) {
  patterns.add<DiscardOutputStore>(patterns.getContext(), function, outputs,
                                   benefit);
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

  if (options.allowFp16Dot)
    enzyme::addNarrowDotInputs(patterns, fn.getName());

  if (options.detachSoftmaxShift)
    enzyme::addDetachSoftmaxShift(patterns);

  for (int64_t index : options.discardOutput) {
    if (index < 0 || index >= fn.getNumArguments() ||
        !isa<tt::PointerType>(fn.getArgument(index).getType()))
      return fn.emitError("expected a pointer argument at index ") << index;
    Value arg = fn.getArgument(index);
    if (Operation *op = findInvalidUse<tt::StoreOp>(arg))
      return op->emitOpError("cannot discard output argument ")
             << index << " of @" << fn.getName()
             << ": expected only address construction and ordinary stores";
  }
  if (!options.discardOutput.empty())
    enzyme::addDiscardOutputStore(patterns, fn.getName(),
                                  options.discardOutput);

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

  if (!options.readonlyArgs.empty())
    return module.emitError("readonly-args requires a function name");

  if (!options.noaliasArgs.empty())
    return module.emitError("noalias-args requires a function name");

  if (options.allowFp16Dot)
    return module.emitError("allow-fp16-dot requires a function name");

  if (!options.discardOutput.empty())
    return module.emitError("discard-output requires a function name");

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
    options.allowFp16Dot = allowFp16Dot;
    options.detachSoftmaxShift = detachSoftmaxShift;
    options.discardOutput.assign(discardOutput.begin(), discardOutput.end());

    if (failed(optimize(getOperation(), options)))
      signalPassFailure();
  }
};
} // namespace
