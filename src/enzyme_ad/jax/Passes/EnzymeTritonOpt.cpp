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
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "src/enzyme_ad/jax/Analysis/TritonAtomicAccess.h"
#include "src/enzyme_ad/jax/Dialect/TritonExt/Dialect.h"
#include "src/enzyme_ad/jax/Implementations/TritonMathUtils.h"
#include "src/enzyme_ad/jax/Implementations/TritonPointerUtils.h"
#include "src/enzyme_ad/jax/Implementations/TritonReductionUtils.h"
#include "src/enzyme_ad/jax/Passes/EnzymeTritonPatterns.h"
#include "src/enzyme_ad/jax/Passes/TritonLoopTape.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <limits>
#include <optional>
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
using enzyme::triton_detail::GradientSlice;
using enzyme::triton_detail::LoopTape;
using enzyme::triton_detail::pointerRoot;
using enzyme::triton_detail::reduces;
using enzyme::triton_detail::unbroadcast;

// Turn a uniform p += stride into base + iv * stride. Before AD this
// lets the reverse loop reconstruct addresses instead of taping pointers.
// The indexed accesses are also visible to replay and writer analysis.
struct CanonicalizePointerInduction : OpRewritePattern<scf::ForOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::ForOp loop,
                                PatternRewriter &rewriter) const override {
    Value iv = loop.getInductionVar();
    if (loop.getUnsignedCmp() || !iv.getType().isInteger(32) ||
        getConstantIntValue(loop.getLowerBound()) != 0 ||
        getConstantIntValue(loop.getStep()) != 1)
      return failure();

    auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
    llvm::BitVector remove(loop.getNumResults());
    rewriter.setInsertionPointToStart(loop.getBody());
    Value iteration;
    for (auto [i, arg] : llvm::enumerate(loop.getRegionIterArgs())) {
      auto tile = dyn_cast<RankedTensorType>(arg.getType());
      // Integer offsets have the same induction as pointer tiles, but
      // each increment wraps at the original index width. Reconstruct
      // them before AD so a reverse sweep needs no address history.
      if (tile && !tile.getEncoding() && loop.getResult(i).use_empty() &&
          (tile.getElementType().isInteger(32) ||
           tile.getElementType().isInteger(64))) {
        auto update = yield.getOperand(i).getDefiningOp<arith::AddIOp>();
        if (!update ||
            update.getOverflowFlags() != arith::IntegerOverflowFlags::none)
          continue;
        Value delta;
        if (update.getLhs() == arg)
          delta = update.getRhs();
        else if (update.getRhs() == arg)
          delta = update.getLhs();
        else
          continue;
        bool address = false;
        for (auto *user : arg.getUsers()) {
          if (isa<tt::AddPtrOp>(user))
            address = true;
          else if (user != update.getOperation()) {
            address = false;
            break;
          }
        }
        if (!address)
          continue;
        auto splat = delta.getDefiningOp<tt::SplatOp>();
        if (!splat || !loop.isDefinedOutsideOfLoop(splat.getSrc()))
          continue;
        Location loc = update.getLoc();
        Value index = iv;
        if (tile.getElementType().isInteger(64)) {
          if (!iteration)
            iteration = arith::ExtSIOp::create(rewriter, loc,
                                               rewriter.getI64Type(), iv);
          index = iteration;
        }
        Value distance =
            arith::MulIOp::create(rewriter, loc, index, splat.getSrc());
        Value step = tt::SplatOp::create(rewriter, loc, tile, distance);
        Value offset =
            arith::AddIOp::create(rewriter, loc, loop.getInitArgs()[i], step);
        rewriter.replaceAllUsesWith(arg, offset);
        remove.set(i);
        continue;
      }
      if ((tile && tile.getEncoding()) ||
          !isa<tt::PointerType>(tile ? tile.getElementType() : arg.getType()) ||
          !loop.getResult(i).use_empty())
        continue;
      auto next = yield.getOperand(i).getDefiningOp<tt::AddPtrOp>();
      if (!next || next.getPtr() != arg)
        continue;
      // A runtime stride can be shared by every lane, e.g. H * K when
      // only K is known at compile time. The splat itself can be in the
      // loop, but the scalar must be available at the loop entry.
      Value stride = next.getOffset();
      if (auto splat = stride.getDefiningOp<tt::SplatOp>())
        stride = splat.getSrc();
      if (!getElementTypeOrSelf(stride).isInteger(32))
        continue;
      APInt c;
      bool constant = matchPattern(stride, m_ConstantInt(&c));
      if (!constant && (!stride.getType().isInteger(32) ||
                        !loop.isDefinedOutsideOfLoop(stride)))
        continue;

      // Keep the original i32 stride arithmetic, including wrapping, then
      // sign-extend before multiplying by the nonnegative i32 trip index.
      Location loc = next.getLoc();
      if (!iteration)
        iteration =
            arith::ExtSIOp::create(rewriter, loc, rewriter.getI64Type(), iv);
      Value step;
      if (constant)
        step =
            arith::ConstantIntOp::create(rewriter, loc, c.getSExtValue(), 64);
      else
        step = arith::ExtSIOp::create(rewriter, loc, rewriter.getI64Type(),
                                      stride);
      Value offset = arith::MulIOp::create(rewriter, loc, iteration, step);
      if (tile) {
        auto offsets =
            RankedTensorType::get(tile.getShape(), rewriter.getI64Type());
        offset = tt::SplatOp::create(rewriter, loc, offsets, offset);
      }
      Value ptr = tt::AddPtrOp::create(rewriter, loc, arg.getType(),
                                       loop.getInitArgs()[i], offset);
      rewriter.replaceAllUsesWith(arg, ptr);
      remove.set(i);
    }
    if (remove.none())
      return failure();

    // Drop just the matched carries, leaving numerical recurrences intact.
    rewriter.eraseOperands(yield, remove);
    rewriter.modifyOpInPlace(loop, [&] {
      for (int i = remove.find_last(); i >= 0; i = remove.find_prev(i)) {
        loop.getInitArgsMutable().erase(i);
        loop.getBody()->eraseArgument(loop.getRegionIterArg(i).getArgNumber());
      }
    });
    rewriter.eraseOpResults(loop, remove);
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

// Expose single-step recurrences to AD directly. If canonicalization
// first promotes a one-trip loop after AD, its cache push and pop can
// outlive the loop that was meant to lower them to a tape.
struct PromoteTrivialLoop : OpRewritePattern<scf::ForOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::ForOp loop,
                                PatternRewriter &b) const override {
    auto type = loop.getInductionVar().getType();
    if (!type.isIndex() && !type.isInteger(32) && !type.isInteger(64))
      return failure();
    return loop.promoteIfSingleIteration(b);
  }
};

// A broadcast pullback can accumulate a matrix across several tiles only
// to sum each row at the end. Carry the row sums instead. For example,
// dBeta can accumulate contributions from two successive V and K loops.
struct ReduceLoopRows : OpRewritePattern<tt::ReduceOp> {
  using OpRewritePattern::OpRewritePattern;

  static std::optional<unsigned> tileBudget(scf::ForOp loop,
                                            unsigned remaining) {
    if (auto trips = loop.getStaticTripCount()) {
      if (trips->isZero() || trips->ugt(remaining))
        return std::nullopt;
      return trips->getZExtValue();
    }
    // A causal bound clips the last tile separately in each program.
    // Use the signed cap only to bound the cost of reducing inside the
    // loop. Preserve the original trip count, including empty intervals.
    auto upper = loop.getUpperBound().getDefiningOp<arith::MinSIOp>();
    auto step = getConstantIntValue(loop.getStep());
    if (!upper || !upper.getType().isInteger(32) || loop.getUnsignedCmp() ||
        getConstantIntValue(loop.getLowerBound()) != 0 || !step || *step <= 0)
      return std::nullopt;
    for (Value bound : upper.getOperands())
      if (auto cap = getConstantIntValue(bound); cap && *cap > 0) {
        int64_t count = 1 + (*cap - 1) / *step;
        if (count <= remaining)
          return count;
      }
    return std::nullopt;
  }

  LogicalResult matchAndRewrite(tt::ReduceOp sum,
                                PatternRewriter &rewriter) const override {
    auto combine = dyn_cast_or_null<arith::AddFOp>(sum.getSingleCombiner());
    if (!combine || combine.getRoundingmode() || sum.getAxis() != 1 ||
        sum.getRegion().front().getOperations().size() != 2)
      return failure();
    Value value = sum.getOperand(0);
    auto type = cast<RankedTensorType>(value.getType());
    if (type.getRank() != 2 || !type.hasStaticShape() || type.getEncoding() ||
        !type.getElementType().isF32() || type.getDimSize(1) <= 1)
      return failure();

    // Each iteration now pays for a reduction. Bound that cost over the
    // whole chain, including loops whose result initializes another loop.
    // Gated DeltaNet with 256-wide heads and 32-wide tiles uses 8 + 8.
    constexpr unsigned maxTiles = 16;
    unsigned tiles = 0;
    SmallVector<std::pair<scf::ForOp, unsigned>, 2> chain;
    while (auto loop = value.getDefiningOp<scf::ForOp>()) {
      if (loop->getBlock() != sum->getBlock() || !value.hasOneUse())
        return failure();
      auto trips = tileBudget(loop, maxTiles - tiles);
      if (!trips)
        return failure();
      tiles += *trips;

      unsigned i = cast<OpResult>(value).getResultNumber();
      Value acc = loop.getRegionIterArg(i);
      auto add = loop.getBody()
                     ->getTerminator()
                     ->getOperand(i)
                     .getDefiningOp<arith::AddFOp>();
      // The tile cannot depend on this accumulator and no other use
      // may observe the matrix or its intermediate values.
      if (!add || !add->hasOneUse() || !acc.hasOneUse() ||
          (add.getLhs() != acc && add.getRhs() != acc) ||
          add.getRoundingmode() ||
          !arith::bitEnumContainsAll(add.getFastmath(),
                                     arith::FastMathFlags::reassoc))
        return failure();
      chain.emplace_back(loop, i);
      value = loop.getInitArgs()[i];
    }
    if (tiles < 2 || !matchPattern(value, m_PosZeroFloat()))
      return failure();

    // All links have been checked. Change only the selected iter_arg
    // and leave other reductions and memory operations in their order.
    rewriter.setInsertionPoint(chain.back().first);
    Type row = sum->getResult(0).getType();
    Value partial = arith::ConstantOp::create(rewriter, sum.getLoc(),
                                              rewriter.getZeroAttr(row));
    for (auto [loop, i] : llvm::reverse(chain)) {
      rewriter.setInsertionPoint(loop);
      SmallVector<Value> init(loop.getInitArgs());
      init[i] = partial;
      auto next =
          scf::ForOp::create(rewriter, loop.getLoc(), loop.getLowerBound(),
                             loop.getUpperBound(), loop.getStep(), init);
      next->setAttrs(loop->getAttrs());
      rewriter.mergeBlocks(loop.getBody(), next.getBody(),
                           next.getBody()->getArguments());

      auto add = next.getBody()
                     ->getTerminator()
                     ->getOperand(i)
                     .getDefiningOp<arith::AddFOp>();
      Value acc = next.getRegionIterArg(i);
      bool left = add.getLhs() == acc;
      IRMapping mapping;
      mapping.map(sum.getOperand(0), left ? add.getRhs() : add.getLhs());
      rewriter.setInsertionPoint(add);
      Value tile = rewriter.clone(*sum, mapping)->getResult(0);
      rewriter.replaceOpWithNewOp<arith::AddFOp>(
          add, left ? acc : tile, left ? tile : acc, add.getFastmath());
      partial = next.getResult(i);
      rewriter.replaceOp(loop, next.getResults());
    }
    rewriter.replaceOp(sum, partial);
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
    // Barriers in the primal and between sweeps order accesses but write no
    // data.
    if (op == fn ||
        (!checkLoads && isa<tt::LoadOp, tt::DescriptorLoadOp>(op)) ||
        isa<gpu::BarrierOp, tt::gpu::BarrierOp, memref::AllocOp, memref::LoadOp,
            enzyme::LoadOp>(op))
      return WalkResult::advance();
    // Replay may cross an independent TMA write only if we know its
    // underlying pointer. A host descriptor could alias any argument.
    if (!checkLoads && isa<tt::DescriptorStoreOp, tt::DescriptorReduceOp>(op)) {
      auto desc = op->getOperand(0).getDefiningOp<tt::MakeTensorDescOp>();
      if (!desc || !kernelArgument(desc.getBase(), fn.getName()))
        return WalkResult::interrupt();
      return WalkResult::advance();
    }
    if (isa<tt::LoadOp, tt::StoreOp, tt::AtomicRMWOp, tt::AtomicCASOp>(op)) {
      Value root = pointerRoot(op->getOperand(0));
      // Triton loads a boolean mask through a byte pointer. Trace this
      // storage cast for provenance only. Keep typed access checks on
      // saved outputs and gradient addresses strict.
      if (isa<tt::LoadOp>(op)) {
        if (auto bits = root.getDefiningOp<tt::BitcastOp>()) {
          auto src = dyn_cast<tt::PointerType>(
              getElementTypeOrSelf(bits.getSrc().getType()));
          auto dst =
              dyn_cast<tt::PointerType>(getElementTypeOrSelf(root.getType()));
          if (src && dst && src.getPointeeType().isInteger(1) &&
              dst.getPointeeType().isInteger(8) &&
              src.getAddressSpace() == dst.getAddressSpace())
            root = pointerRoot(bits.getSrc());
        }
      }
      auto arg = dyn_cast<BlockArgument>(root);
      if (!arg || arg.getOwner() != &fn.getBody().front())
        return WalkResult::interrupt();
      return WalkResult::advance();
    }
    if (isa<memref::StoreOp, enzyme::StoreOp, memref::DeallocOp>(op)) {
      Value buffer = op->getOperand(isa<memref::DeallocOp>(op) ? 0 : 1);
      // Nested loops store their derivative cache through rank-reduced
      // views. A subview of a local allocation cannot alias a caller's
      // buffer. Only accept an actual allocation as the deallocation base.
      if (!isa<memref::DeallocOp>(op))
        while (auto view = buffer.getDefiningOp<memref::SubViewOp>())
          buffer = view.getSource();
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

// A generated read/clear barrier can also order unrelated memory effects.
// Drop it only when every write is isolated from all reads and other
// writes. A single relaxed additive update per destination is harmless
// even when several programs contribute to it. In loops the same update
// can execute repeatedly, so prove it never revisits an address locally.
static bool
independentGradientWrites(tt::FuncOp fn,
                          const enzyme::EnzymeTritonOptPassOptions &options) {
  if (!fn.getBody().hasOneBlock())
    return false;
  DenseSet<Value> seen;
  auto independent = [&](Operation &op) {
    if (auto load = dyn_cast<tt::LoadOp>(&op)) {
      return !load.getIsVolatile();
    }
    if (&op == fn ||
        isa<gpu::BarrierOp, tt::ReturnOp, scf::ForOp, scf::IfOp>(&op) ||
        isMemoryEffectFree(&op))
      return true;
    if (!isa<tt::StoreOp, tt::AtomicRMWOp>(&op))
      return false;
    BlockArgument arg = kernelArgument(op.getOperand(0), fn.getName());
    if (!arg || !llvm::is_contained(options.gradientArgs, arg.getArgNumber()))
      return false;
    if (!seen.insert(arg).second)
      return true;
    if (auto update = dyn_cast<tt::AtomicRMWOp>(&op)) {
      if (!update->use_empty() || update.getAtomicRmwOp() != tt::RMWOp::FADD ||
          update.getSem() != tt::MemSemantic::RELAXED ||
          update.getScope() != tt::MemSyncScope::GPU ||
          findInvalidUse(arg, [&](Operation *use) { return use == &op; }))
        return false;
      return !op.getParentOfType<scf::ForOp>() ||
             enzyme::isLocallyInjectiveTritonUpdate(
                 update, arg, options.gradientGrid, options.gradientConstants);
    }
    SmallVector<tt::StoreOp> stores;
    return !findInvalidUse<tt::StoreOp>(arg, &stores) &&
           enzyme::areDisjointTritonStores(stores, arg, options.gradientGrid,
                                           options.gradientConstants);
  };
  return !fn.walk([&](Operation *op) {
              return independent(*op) ? WalkResult::advance()
                                      : WalkResult::interrupt();
            }).wasInterrupted();
}

// The reverse rule marks a seed clear only when the caller disclaims the
// final shadow. A later read of an earlier assignment can still need the
// zero. Pair clears with reads and prove no two reads touch the same
// address across the launch. Prove synchronization redundant separately.
static void removeDeadSeedClears(BlockArgument seed, ArrayRef<int64_t> grid,
                                 ArrayRef<int64_t> constants,
                                 llvm::SetVector<Operation *> &barriers) {
  // Each immediate arm of the entry branch is visited at most once.
  // The load analysis can ignore this predicate for conflict checks.
  auto entryArm = [&](Block *block) {
    return block->getSinglePredecessor() == seed.getOwner() &&
           isa<cf::CondBranchOp>(seed.getOwner()->getTerminator());
  };
  SmallVector<tt::LoadOp> reads;
  SmallVector<tt::StoreOp> clears;
  if (findInvalidUse(
          seed,
          [&](Operation *op) {
            if (op->getBlock() != seed.getOwner() &&
                !entryArm(op->getBlock()) && !isa<scf::IfOp>(op->getParentOp()))
              return false;
            if (auto read = dyn_cast<tt::LoadOp>(op)) {
              reads.push_back(read);
              return !read.getIsVolatile();
            }
            auto clear = dyn_cast<tt::StoreOp>(op);
            if (!clear ||
                !clear->hasAttr(enzyme::triton_detail::deadSeedClear) ||
                !matchPattern(clear.getValue(), m_PosZeroFloat()))
              return false;
            clears.push_back(clear);
            return true;
          }) ||
      clears.empty())
    return;
  SmallVector<tt::StoreOp> unpaired;
  bool localPairs = true;
  for (auto clear : clears)
    if (llvm::none_of(reads, [&](tt::LoadOp read) {
          if (read.getMask() != clear.getMask())
            return false;
          // An early return with a constant result can construct the
          // same address independently of the arm that reads the seed.
          // Neither arm can reach the other or be visited a second time.
          if (read->getBlock() != clear->getBlock() &&
              entryArm(read->getBlock()) && entryArm(clear->getBlock())) {
            if (read.getPtr() == clear.getPtr())
              return true;
            auto a = read.getPtr().getDefiningOp<tt::AddPtrOp>();
            auto b = clear.getPtr().getDefiningOp<tt::AddPtrOp>();
            return a && b && a.getPtr() == b.getPtr() &&
                   a.getOffset() == b.getOffset();
          }
          if (read.getPtr() != clear.getPtr())
            return false;
          if (read->getBlock() == clear->getBlock())
            return read->isBeforeInBlock(clear);
          // A constant output in the opposite arm can leave a clear
          // without a read. The disjointness proof ignores the condition,
          // so the read's domain covers the matching clear in either arm.
          if (isa<scf::IfOp>(read->getParentOp()) &&
              read->getParentOp() == clear->getParentOp()) {
            localPairs = false;
            return true;
          }
          return false;
        }))
      unpaired.push_back(clear);
  if (enzyme::areDisjointTritonLoads(reads, seed, grid, constants, unpaired,
                                     /*useGuards=*/localPairs))
    for (auto clear : clears) {
      auto barrier = dyn_cast_or_null<gpu::BarrierOp>(clear->getPrevNode());
      if (barrier && barrier->hasAttr(enzyme::triton_detail::seedBarrier))
        barriers.insert(barrier);
      clear.erase();
    }
}

// The derivative of a maximum counts tied lanes. Integer reductions can
// use warp-wide instructions and keep the per-lane FP32 conversion out
// of the reduction. Every partial sum is an integer between zero and
// the row length, so the original FP32 sum is exact through 2^24 lanes.
struct CountPredicates : OpRewritePattern<tt::ReduceOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(tt::ReduceOp op,
                                PatternRewriter &b) const override {
    if (op.getNumOperands() != 1 ||
        !reduces<arith::AddFOp>(op, op.getOperand(0), op.getAxis()))
      return failure();
    auto flags = op.getOperand(0).getDefiningOp<arith::UIToFPOp>();
    if (!flags)
      return failure();
    auto type = dyn_cast<RankedTensorType>(flags.getIn().getType());
    if (!type || type.getEncoding() || !type.hasStaticShape() ||
        !type.getElementType().isInteger(1) ||
        !getElementTypeOrSelf(flags.getType()).isF32() ||
        type.getDimSize(op.getAxis()) > (1 << 24))
      return failure();

    Location loc = op.getLoc();
    Type i32 = b.getI32Type();
    Value bits = arith::ExtUIOp::create(b, loc, type.clone(i32), flags.getIn());
    auto sum = tt::ReduceOp::create(b, loc, ValueRange{bits}, op.getAxis());
    sum->setAttrs(op->getAttrs());
    {
      OpBuilder::InsertionGuard guard(b);
      auto *body = b.createBlock(&sum.getRegion(), {}, {i32, i32}, {loc, loc});
      Value total = arith::AddIOp::create(b, loc, body->getArgument(0),
                                          body->getArgument(1));
      tt::ReduceReturnOp::create(b, loc, ValueRange{total});
    }
    // Delay any remaining FP32 conversion until after the reduction.
    if (flags->getBlock() == op->getBlock() &&
        llvm::all_of(flags->getUsers(), [&](Operation *user) {
          return user == op || (user->getBlock() == op->getBlock() &&
                                op->isBeforeInBlock(user));
        }))
      b.moveOpAfter(flags, op);
    b.replaceOpWithNewOp<arith::UIToFPOp>(op, op->getResult(0).getType(),
                                          sum->getResult(0));
    return success();
  }
};

// Two live FP32 rows in this range use between half and all of a CUDA
// 64K register file. Shorter rows favor the original schedule. Above
// this range the additional live predicates can themselves cause spills.
static bool registerHeavyRow(RankedTensorType t) {
  return t && t.getRank() == 1 && !t.getEncoding() && t.hasStaticShape() &&
         t.getElementType().isF32() && t.getNumElements() > 16384 &&
         t.getNumElements() <= 32768;
}

// If an indicator is divided by the number of matching lanes, there
// are only two possible quotients. Evaluate both in scalar precision,
// including 0 / 0 if no lane matches. Computing the count alongside
// the maximum avoids keeping the input row live through the backward sum.
struct ScalarizeTieWeights : OpRewritePattern<arith::DivFOp> {
  ScalarizeTieWeights(MLIRContext *ctx, bool gradients, bool zeroed)
      : OpRewritePattern(ctx), gradients(gradients), zeroed(zeroed) {}

  LogicalResult matchAndRewrite(arith::DivFOp div,
                                PatternRewriter &b) const override {
    auto t = dyn_cast<RankedTensorType>(div.getType());
    // A masked FP32 row as large as the register file is also worth
    // shortening in accumulation mode. A fused indexed store to a fresh
    // gradient has a different live set. In that case limit the extension
    // to a row shared with a separate scalar load for the primal.
    bool full = gradients && t && t.getRank() == 1 && !t.getEncoding() &&
                t.hasStaticShape() && t.getElementType().isF32() &&
                t.getNumElements() == 65536;
    if ((!registerHeavyRow(t) && !full) ||
        div.getFastmath() != arith::FastMathFlags::none ||
        div.getRoundingmode())
      return failure();
    auto x = div.getLhs().getDefiningOp<arith::UIToFPOp>();
    auto bc = div.getRhs().getDefiningOp<tt::SplatOp>();
    if (!x || !bc || !x->hasOneUse() || !bc->hasOneUse())
      return failure();
    auto count = bc.getSrc().getDefiningOp<arith::UIToFPOp>();
    if (!count || !count->hasOneUse())
      return failure();
    auto sum = count.getIn().getDefiningOp<tt::ReduceOp>();
    if (!sum || sum.getNumOperands() != 1 ||
        !reduces<arith::AddIOp>(sum, sum.getOperand(0), 0))
      return failure();
    auto bits = sum.getOperand(0).getDefiningOp<arith::ExtUIOp>();
    auto pred = x.getIn().getDefiningOp<arith::CmpFOp>();
    if (!bits || !pred || !getElementTypeOrSelf(bits.getType()).isInteger(32) ||
        bits.getIn() != pred.getResult() ||
        pred.getPredicate() != arith::CmpFPredicate::OEQ)
      return failure();
    auto peak = pred.getRhs().getDefiningOp<tt::SplatOp>();
    if (!peak)
      return failure();
    auto maximum = peak.getSrc().getDefiningOp<tt::ReduceOp>();
    if (!reduces<arith::MaxNumFOp>(maximum, pred.getLhs(), 0))
      return failure();

    // Move only this closed chain of pure operations. The reduction
    // bodies are single additions / maxima over their block arguments.
    Operation *anchor = maximum;
    SmallVector<Operation *> early{peak, pred, bits, sum, count};
    if (anchor->getBlock() != div->getBlock() ||
        llvm::any_of(early, [&](Operation *o) {
          return o->getBlock() != div->getBlock();
        }))
      return failure();
    // A full unmasked load has no mask or computation to keep live.
    // For that case keep the count late and only scalarize the division.
    auto load = pred.getLhs().getDefiningOp<tt::LoadOp>();
    if (full &&
        (!load || !load.getMask() || (zeroed && !alsoReadAsScalar(load))))
      return failure();
    if (!load || load.getMask())
      for (auto *op : early) {
        if (anchor->getNextNode() != op)
          b.moveOpAfter(op, anchor);
        anchor = op;
      }

    Location loc = div.getLoc();
    auto quotient = [&](float f) {
      Value c = arith::ConstantOp::create(b, loc, b.getF32FloatAttr(f));
      Value q = arith::DivFOp::create(b, loc, c, count);
      return tt::SplatOp::create(b, loc, t, q);
    };
    Value one = quotient(1.0f), zero = quotient(0.0f);
    b.replaceOpWithNewOp<arith::SelectOp>(div, pred, one, zero);
    return success();
  }

private:
  static bool alsoReadAsScalar(tt::LoadOp load) {
    auto source = pointerRoot(load.getPtr());
    for (auto user : source.getUsers()) {
      auto ptr = dyn_cast<tt::AddPtrOp>(user);
      if (!ptr || !isa<tt::PointerType>(ptr.getType()))
        continue;
      for (Operation *use : ptr->getUsers())
        if (auto scalar = dyn_cast<tt::LoadOp>(use);
            scalar && scalar.getMask() && scalar.getType().isF32())
          return true;
    }
    return false;
  }
  bool gradients;
  bool zeroed;
};

// The launch specialization may record upper bounds. An executing
// program proves that every extent is positive, so a bound of one is
// exact. This exposes a common origin for point and dense row accesses.
template <typename Op> struct FoldUnitGridAxis : OpRewritePattern<Op> {
  FoldUnitGridAxis(MLIRContext *ctx, StringRef function, tt::ProgramIDDim axis,
                   PatternBenefit benefit)
      : OpRewritePattern<Op>(ctx, benefit), function(function), axis(axis) {}

  LogicalResult matchAndRewrite(Op query,
                                PatternRewriter &rewriter) const override {
    auto fn = query->template getParentOfType<tt::FuncOp>();
    if (!fn || fn.getName() != function || query.getAxis() != axis)
      return failure();
    rewriter.replaceOpWithNewOp<arith::ConstantIntOp>(
        query, isa<tt::GetProgramIdOp>(query.getOperation()) ? 0 : 1, 32);
    return success();
  }

  std::string function;
  tt::ProgramIDDim axis;
};

static void addUnitGridAxis(RewritePatternSet &patterns, StringRef function,
                            tt::ProgramIDDim axis, PatternBenefit benefit) {
  patterns.add<FoldUnitGridAxis<tt::GetProgramIdOp>,
               FoldUnitGridAxis<tt::GetNumProgramsOp>>(patterns.getContext(),
                                                       function, axis, benefit);
}

// Prove all updates to a gradient together, before changing any of them.
// Keep the specialized row proof for dynamic strides known at launch.
struct RemoveTritonAtomics : OpRewritePattern<tt::AtomicRMWOp> {
  RemoveTritonAtomics(MLIRContext *ctx, StringRef function,
                      ArrayRef<int64_t> zeroedArgs, ArrayRef<int64_t> widthArgs,
                      int64_t rowWidth, int64_t columnTiles, bool fp32AtomicFtz,
                      bool cudaAtomicAdd, PatternBenefit benefit)
      : OpRewritePattern(ctx, benefit), function(function),
        gradients(zeroedArgs), zeroedArgs(zeroedArgs), widthArgs(widthArgs),
        rowWidth(rowWidth), columnTiles(columnTiles),
        fp32AtomicFtz(fp32AtomicFtz), cudaAtomicAdd(cudaAtomicAdd) {}

  RemoveTritonAtomics(MLIRContext *ctx, StringRef function,
                      ArrayRef<int64_t> gradientArgs, ArrayRef<int64_t> grid,
                      ArrayRef<int64_t> constants, ArrayRef<int64_t> zeroedArgs,
                      bool fp32AtomicFtz, bool cudaAtomicAdd,
                      PatternBenefit benefit, ArrayRef<int64_t> noaliasArgs,
                      bool reduceUniformAtomics)
      : OpRewritePattern(ctx, benefit), function(function),
        gradients(gradientArgs), zeroedArgs(zeroedArgs), grid(grid),
        constants(constants), noaliasArgs(noaliasArgs),
        fp32AtomicFtz(fp32AtomicFtz), cudaAtomicAdd(cudaAtomicAdd),
        reduceUniformAtomics(reduceUniformAtomics) {}

  LogicalResult matchAndRewrite(tt::AtomicRMWOp op,
                                PatternRewriter &rewriter) const override {
    auto arg = kernelArgument(op.getPtr(), function);
    if (!arg ||
        cast<tt::PointerType>(arg.getType()).getAddressSpace() !=
            tt::PtrAddrSpace::Global ||
        !llvm::is_contained(gradients, arg.getArgNumber()))
      return failure();

    Type elem = cast<tt::PointerType>(arg.getType()).getPointeeType();
    bool fresh = llvm::is_contained(zeroedArgs, arg.getArgNumber());
    if (!fresh && cudaAtomicAdd && !grid.empty() &&
        ((elem.isF32() && fp32AtomicFtz) || elem.isF64() || elem.isF16() ||
         elem.isBF16()) &&
        succeeded(foldOverwrite(rewriter, op, arg, elem)))
      return success();
    if ((!fresh && !cudaAtomicAdd) ||
        (!elem.isBF16() && !elem.isF16() && !(elem.isF32() && fp32AtomicFtz) &&
         !(elem.isF64() && fresh && cudaAtomicAdd && !grid.empty())))
      return failure();

    SmallVector<tt::AtomicRMWOp> updates;
    if (findInvalidUse<tt::AtomicRMWOp>(arg, &updates) || updates.empty())
      return failure();
    // The only incoming edge of an early-return guard's other successor
    // comes from entry. The update can be skipped but cannot repeat.
    bool guarded = op->getBlock()->getSinglePredecessor() == arg.getOwner();
    for (auto site : updates)
      if (site.getAtomicRmwOp() != tt::RMWOp::FADD ||
          site.getSem() != tt::MemSemantic::RELAXED ||
          site.getScope() != tt::MemSyncScope::GPU ||
          !site.getResult().use_empty() ||
          (!isa<RankedTensorType>(site.getVal().getType()) &&
           site.getVal().getType() != elem))
        return failure();

    auto fn = cast<tt::FuncOp>(arg.getOwner()->getParentOp());
    if (!hasOnlyKnownAccesses(fn, /*checkLoads=*/true))
      return failure();
    // Multiple small FP64 sums need two shuffles per double plus
    // mask shuffles and inter-warp synchronization at each site.
    // Keep independent relaxed adds in flight through the loop instead.
    auto lanes = dyn_cast<RankedTensorType>(op.getVal().getType());
    bool shortBatch =
        elem.isF64() && lanes && lanes.getRank() == 1 &&
        lanes.hasStaticShape() && lanes.getNumElements() <= 128 &&
        op->getParentOfType<scf::ForOp>() &&
        llvm::any_of(updates, [&](tt::AtomicRMWOp other) {
          return other != op && other->getBlock() == op->getBlock();
        });
    if (reduceUniformAtomics && !shortBatch && cudaAtomicAdd && !grid.empty() &&
        (elem.isF32() || elem.isF64()) &&
        succeeded(reduceUniform(rewriter, op, arg, elem)))
      return success();
    // A unique FP64 contribution to +0 needs only signed-zero
    // normalization. Do not route accumulations through the narrow
    // rounded-add or FP32 FTZ patterns below.
    if (elem.isF64()) {
      if (updates.front() != op)
        return failure();
      auto sites =
          enzyme::getTritonRevisitedUpdates(updates, arg, grid, constants);
      if (!sites || !sites->empty())
        return failure();
      for (auto site : updates)
        replaceUpdate(rewriter, site, elem, /*fresh=*/true);
      return success();
    }
    if (fresh && cudaAtomicAdd && !grid.empty() && updates.size() >= 2 &&
        updates.size() <= 3 && (op->getBlock() == arg.getOwner() || guarded) &&
        succeeded(foldRowPoints(rewriter, arg, op, updates, elem)))
      return success();
    if (!arg.getOwner()->getParent()->hasOneBlock() &&
        (!guarded || updates.size() != 1))
      return failure();
    // With an existing accumulator the scalar and dense updates
    // must be handled together in program order.
    if (!fresh && llvm::any_of(updates, [&](tt::AtomicRMWOp site) {
          return site.getVal().getType() == elem;
        })) {
      if (updates.front() != op || updates.size() != 2 || !elem.isF32())
        return failure();
      return foldIndexedRow(rewriter, arg, op, updates.back(), fresh);
    }

    // Let the writer proof revisit the smaller tile. A single program
    // may now own every address and need no atomic at all.
    if (!grid.empty() && elem.isF32() &&
        succeeded(reduceBroadcast(rewriter, op)))
      return success();
    if (updates.front() != op)
      return failure();
    DenseSet<Operation *> revisited;
    if (grid.empty()) {
      if (updates.size() == 2 && cudaAtomicAdd)
        return foldIndexedRow(rewriter, arg, op, updates.back(), fresh);
      if (updates.size() != 1 ||
          !isa<RankedTensorType>(op.getVal().getType()) ||
          (op->getBlock() != arg.getOwner() && !guarded) ||
          !isUniqueRow(op, arg))
        return failure();
    } else {
      auto sites =
          enzyme::getTritonRevisitedUpdates(updates, arg, grid, constants);
      if (!sites && cudaAtomicAdd && updates.size() >= 2)
        return gatherShift(rewriter, arg, updates, elem, fresh);
      if (!sites)
        return failure();
      revisited = std::move(*sites);
    }

    // A zeroed gradient is fresh only on its first write. The later loop
    // may use a different lane layout to read the same program's stores.
    llvm::SmallSetVector<Operation *, 4> barriers;
    for (auto site : updates) {
      if (!revisited.contains(site))
        continue;
      if (!cudaAtomicAdd || !isa<RankedTensorType>(site.getVal().getType()))
        return failure();
      barriers.insert(site->getParentOp());
    }
    for (Operation *loop : barriers) {
      rewriter.setInsertionPoint(loop);
      gpu::BarrierOp::create(rewriter, loop->getLoc());
    }
    for (auto site : updates)
      replaceUpdate(rewriter, site, elem, fresh && !revisited.contains(site));
    return success();
  }

private:
  // A coefficient carried over from another program must agree at both
  // sites. The address proof preserves all lanes outside the shift axis.
  static bool invariantFactor(Value value, Block *entry, unsigned axis,
                              DenseSet<Operation *> &seen) {
    if (auto arg = dyn_cast<BlockArgument>(value))
      return arg.getOwner() == entry;
    Operation *op = value.getDefiningOp();
    if (op->getBlock() != entry)
      return false;
    if (!seen.insert(op).second)
      return true;
    if (auto pid = dyn_cast<tt::GetProgramIdOp>(op))
      return static_cast<unsigned>(pid.getAxis()) != axis;
    if (auto load = dyn_cast<tt::LoadOp>(op)) {
      if (load.getIsVolatile() || (load.getMask() && !load.getOther()) ||
          findInvalidUse<tt::LoadOp>(pointerRoot(load.getPtr())))
        return false;
    } else if (auto sum = dyn_cast<tt::ReduceOp>(op)) {
      if (sum.getNumOperands() != 1 ||
          !reduces<arith::AddFOp>(sum, sum.getOperand(0), sum.getAxis()))
        return false;
    } else if (!isa<tt::AddPtrOp, tt::SplatOp, tt::BroadcastOp,
                    tt::ExpandDimsOp, tt::MakeRangeOp, tt::GetNumProgramsOp>(
                   op) &&
               !isa<arith::ArithDialect>(op->getDialect()))
      return false;
    return llvm::all_of(op->getOperands(), [&](Value v) {
      return invariantFactor(v, entry, axis, seen);
    });
  }

  // A coefficient must be immutable across programs. A disjoint write-only
  // output cannot supply or alias a coefficient, even before saved output
  // stores are removed. A read/write argument still blocks the gather.
  bool immutablePrimalLoads(Block *entry) const {
    for (auto arg : entry->getArguments()) {
      int64_t index = arg.getArgNumber();
      if (!isa<tt::PointerType>(arg.getType()) ||
          llvm::is_contained(gradients, index) ||
          !findInvalidUse<tt::LoadOp>(arg))
        continue;
      if (!llvm::is_contained(noaliasArgs, index) ||
          findInvalidUse<tt::StoreOp>(arg))
        return false;
    }
    return true;
  }

  // Reindex one weighted contribution across flattened segment boundaries.
  // Keep the FP32 product and its original FP16/BF16 rounding separate from
  // the addition at the destination.
  LogicalResult gatherSegment(PatternRewriter &b, BlockArgument dst,
                              tt::AtomicRMWOp home, tt::AtomicRMWOp site,
                              Type elem, bool fresh) const {
    if ((!elem.isBF16() && !elem.isF16()) || !site.getMask())
      return failure();
    auto trunc = site.getVal().getDefiningOp<arith::TruncFOp>();
    if (!trunc || trunc.getRoundingmode())
      return failure();
    auto select = trunc.getIn().getDefiningOp<arith::SelectOp>();
    if (select && !matchPattern(select.getTrueValue(), m_PosZeroFloat()))
      return failure();
    auto mul = (select ? select.getFalseValue() : trunc.getIn())
                   .getDefiningOp<arith::MulFOp>();
    if (!mul || !getElementTypeOrSelf(mul.getType()).isF32())
      return failure();
    auto lhs = mul.getLhs().getDefiningOp<arith::ExtFOp>();
    auto rhs = mul.getRhs().getDefiningOp<arith::ExtFOp>();
    if (!lhs || !rhs)
      return failure();
    auto seed = lhs.getIn().getDefiningOp<tt::LoadOp>();
    auto factor = rhs.getIn().getDefiningOp<tt::LoadOp>();
    if (!seed || !factor || seed.getIsVolatile() || factor.getIsVolatile() ||
        seed->getBlock() != dst.getOwner() ||
        factor->getBlock() != dst.getOwner())
      return failure();
    auto src = kernelArgument(seed.getPtr(), function);
    auto weight = kernelArgument(factor.getPtr(), function);
    if (!src || !weight)
      return failure();
    if (!llvm::is_contained(gradients, src.getArgNumber())) {
      std::swap(lhs, rhs);
      std::swap(seed, factor);
      std::swap(src, weight);
    }
    if (src == dst || !llvm::is_contained(gradients, src.getArgNumber()) ||
        llvm::is_contained(gradients, weight.getArgNumber()) ||
        findInvalidUse<tt::LoadOp>(src) ||
        !immutablePrimalLoads(dst.getOwner()))
      return failure();
    auto plan = enzyme::getTritonSegmentShift(
        home, site, seed, factor, dst, src, weight,
        select ? select.getCondition() : Value(), grid, constants);
    if (!plan)
      return failure();

    auto last = home->isBeforeInBlock(site) ? site : home;
    b.setInsertionPoint(last);
    Location loc = last.getLoc();
    auto type = cast<RankedTensorType>(seed.getType());
    int32_t width = type.getDimSize(0);
    auto idx = type.clone(b.getI32Type());
    auto number = [&](int32_t v) {
      return arith::ConstantIntOp::create(b, loc, v, 32);
    };
    auto splat = [&](Value v) { return tt::SplatOp::create(b, loc, idx, v); };
    Value pid = tt::GetProgramIdOp::create(b, loc, 0);
    Value n = tt::GetNumProgramsOp::create(b, loc, 0);
    Value span = number(width), distance = number(plan->distance);
    Value base = arith::MulIOp::create(b, loc, pid, span);
    Value lane = tt::MakeRangeOp::create(b, loc, idx, 0, width);
    Value i = arith::AddIOp::create(b, loc, splat(base), lane);
    // The specialization has upper bounds. Also respect the actual last
    // program.
    Value count = arith::MulIOp::create(b, loc, n, span);
    if (home.getMask())
      count = arith::MinSIOp::create(b, loc, count, number(plan->active));
    Value end = arith::SubIOp::create(b, loc, count, distance);
    Value present =
        arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, i, splat(end));
    Value local =
        arith::RemSIOp::create(b, loc, i, splat(number(plan->period)));
    Value inside =
        arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, local,
                              splat(number(plan->period - plan->distance)));
    Value mask = arith::AndIOp::create(b, loc, present, inside);
    Value ptr = tt::AddPtrOp::create(b, loc, seed.getPtr().getType(),
                                     seed.getPtr(), splat(distance));
    Value zero = arith::ConstantOp::create(b, loc, b.getZeroAttr(type));
    Value shifted = tt::LoadOp::create(b, loc, ptr, mask, zero);
    IRMapping map;
    map.map(seed.getResult(), shifted);
    b.clone(*lhs, map);
    Value product = b.clone(*mul, map)->getResult(0);
    if (select)
      map.map(select.getResult(), product);
    Value rounded = b.clone(*trunc, map)->getResult(0);
    Value sum;
    if (fresh) {
      Value next = arith::SelectOp::create(b, loc, mask, rounded, zero);
      Value here = addToZero(b, loc, home.getVal(), zero, elem);
      sum = roundedAdd(b, loc, here, next, elem);
    } else {
      Value old = tt::LoadOp::create(b, loc, home.getPtr(), home.getMask(),
                                     home.getMask() ? zero : Value());
      // Accumulating into an existing gradient requires two rounded
      // additions in a valid order. Keep the order of the source sites.
      // An absent update must leave negative zero untouched.
      auto addNext = [&](Value acc) {
        Value added = roundedAdd(b, loc, acc, rounded, elem);
        return arith::SelectOp::create(b, loc, mask, added, acc);
      };
      if (last == home)
        sum = roundedAdd(b, loc, addNext(old), home.getVal(), elem);
      else
        sum = addNext(roundedAdd(b, loc, old, home.getVal(), elem));
    }
    tt::StoreOp::create(b, loc, home.getPtr(), sum, home.getMask());
    b.eraseOp(site);
    b.eraseOp(home);
    return success();
  }

  struct Gather {
    tt::LoadOp load;
    arith::ExtFOp extend;
    arith::MulFOp product;
    enzyme::TritonShiftedLoad plan;
  };

  std::optional<Gather> matchShift(BlockArgument dst, tt::AtomicRMWOp home,
                                   tt::AtomicRMWOp site,
                                   bool allowUnweighted) const {
    Value value = site.getVal();
    auto mul = value.getDefiningOp<arith::MulFOp>();
    tt::BroadcastOp weight;
    if (mul) {
      if (!getElementTypeOrSelf(value).isF32() ||
          !arith::bitEnumContainsAll(mul.getFastmath(),
                                     arith::FastMathFlags::reassoc))
        return std::nullopt;
      weight = mul.getRhs().getDefiningOp<tt::BroadcastOp>();
      value = mul.getLhs();
      if (!weight) {
        weight = mul.getLhs().getDefiningOp<tt::BroadcastOp>();
        value = mul.getRhs();
      }
      if (!weight)
        return std::nullopt;
    } else if (!allowUnweighted)
      return std::nullopt;
    auto ext = value.getDefiningOp<arith::ExtFOp>();
    auto load = (ext ? ext.getIn() : value).getDefiningOp<tt::LoadOp>();
    if (!load || load.getIsVolatile() || load->getBlock() != dst.getOwner())
      return std::nullopt;
    auto src = kernelArgument(load.getPtr(), function);
    if (!src || src == dst ||
        !llvm::is_contained(gradients, src.getArgNumber()) ||
        findInvalidUse<tt::LoadOp>(src))
      return std::nullopt;
    auto plan = enzyme::getTritonShiftedLoad(home, site, load, dst, src, grid,
                                             constants);
    if (!plan || (!mul && plan->keepAtomic))
      return std::nullopt;
    if (weight) {
      DenseSet<Operation *> seen;
      if (weight.getSrc().getType().getDimSize(plan->laneAxis) != 1 ||
          !invariantFactor(weight, dst.getOwner(), plan->programAxis, seen))
        return std::nullopt;
    }
    return Gather{load, ext, mul, *plan};
  }

  // Reindex each dx[t-k] += dy[t] * weight[k] at the writer of dx[t].
  // Prove every shifted site before changing any of them. Keep the IR
  // order of the shifted terms independent of pointer use-list order.
  LogicalResult gatherShift(PatternRewriter &b, BlockArgument dst,
                            MutableArrayRef<tt::AtomicRMWOp> updates, Type elem,
                            bool fresh) const {
    // Two masked sites may share the exact same tail predicate.
    if (updates.size() == 2 && updates[0]->getBlock() == dst.getOwner() &&
        updates[1]->getBlock() == dst.getOwner() &&
        (succeeded(
             gatherSegment(b, dst, updates[0], updates[1], elem, fresh)) ||
         succeeded(gatherSegment(b, dst, updates[1], updates[0], elem, fresh))))
      return success();
    // Other shifted gathers combine contributions starting at zero.
    if (!fresh)
      return failure();
    tt::AtomicRMWOp home;
    for (auto site : updates) {
      if (site->getBlock() != dst.getOwner())
        return failure();
      if (!site.getMask()) {
        if (home)
          return failure();
        home = site;
      }
    }
    if (!home)
      return failure();

    llvm::sort(updates, [](auto x, auto y) { return x->isBeforeInBlock(y); });
    SmallVector<Gather> gathers;
    for (auto site : updates) {
      if (site == home)
        continue;
      auto g =
          matchShift(dst, home, site, /*allowUnweighted=*/updates.size() == 2);
      if (!g)
        return failure();
      gathers.push_back(*g);
    }

    if (llvm::any_of(gathers,
                     [](const Gather &g) { return bool(g.product); }) &&
        !immutablePrimalLoads(dst.getOwner()))
      return failure();

    auto last = updates.back();
    b.setInsertionPoint(last);
    Location loc = last.getLoc();
    Value zero = arith::ConstantOp::create(
        b, loc, b.getZeroAttr(home.getVal().getType()));
    Value sum = addToZero(b, loc, home.getVal(), zero, elem);
    for (auto &g : gathers)
      sum = roundedAdd(b, loc, sum, gatherValue(b, loc, g, zero), elem);
    if (llvm::any_of(gathers,
                     [](const Gather &g) { return g.plan.keepAtomic; }))
      tt::AtomicRMWOp::create(b, loc, sum.getType(), home.getAtomicRmwOp(),
                              home.getPtr(), sum, Value(), home.getSem(),
                              home.getScope());
    else
      tt::StoreOp::create(b, loc, home.getPtr(), sum, Value());
    for (auto update : updates)
      b.eraseOp(update);
    return success();
  }

  static Value gatherValue(PatternRewriter &b, Location loc, Gather &g,
                           Value zero) {
    auto &[load, extend, product, plan] = g;
    auto type = cast<RankedTensorType>(load.getType());
    int64_t width = type.getDimSize(plan.laneAxis);
    auto lanes = RankedTensorType::get({width}, b.getI32Type());
    auto splat = [&](RankedTensorType t, int32_t value) {
      return arith::ConstantOp::create(
          b, loc, SplatElementsAttr::get(t, b.getI32IntegerAttr(value)));
    };
    // The last program has only the local prefix of the tile. Use the
    // actual grid size, since the specialization records an upper bound.
    Value p = tt::GetProgramIdOp::create(b, loc, plan.programAxis);
    Value n = tt::GetNumProgramsOp::create(b, loc, plan.programAxis);
    Value one = arith::ConstantIntOp::create(b, loc, 1, 32);
    Value last = arith::SubIOp::create(b, loc, n, one);
    Value earlier =
        arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, p, last);
    Value lane = tt::MakeRangeOp::create(b, loc, lanes, 0, width);
    Value local = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, lane,
                                        splat(lanes, plan.cutoff));
    Value full = tt::SplatOp::create(b, loc, local.getType(), earlier);
    Value mask = arith::OrIOp::create(b, loc, full, local);
    for (unsigned i = 0; i < type.getRank(); ++i)
      if (i != plan.laneAxis)
        mask = tt::ExpandDimsOp::create(b, loc, mask, i);
    if (type.getRank() > 1)
      mask = tt::BroadcastOp::create(b, loc, type.clone(b.getI1Type()), mask);
    Value ptr =
        tt::AddPtrOp::create(b, loc, load.getPtr().getType(), load.getPtr(),
                             splat(type.clone(b.getI32Type()), plan.offset));
    Value pad = arith::ConstantOp::create(b, loc, b.getZeroAttr(type));
    Value other = tt::LoadOp::create(b, loc, ptr, mask, pad);
    IRMapping map;
    map.map(load.getResult(), other);
    if (extend)
      other = b.clone(*extend, map)->getResult(0);
    if (!product)
      return other;
    Value scaled = b.clone(*product, map)->getResult(0);
    return arith::SelectOp::create(b, loc, mask, scaled, zero);
  }

  // A differentiated overwrite consumes its incoming cotangent, clears
  // the slot, then accumulates the pullback at the same address. Under
  // the single-writer proof no other lane can observe the intermediate
  // zero. The original load is still required, even on a reused buffer.
  LogicalResult foldOverwrite(PatternRewriter &b, tt::AtomicRMWOp op,
                              BlockArgument arg, Type elem) const {
    if (op->getBlock() != arg.getOwner() ||
        !op->getBlock()->getParent()->hasOneBlock() ||
        !isa<RankedTensorType>(op.getVal().getType()) ||
        op.getAtomicRmwOp() != tt::RMWOp::FADD ||
        op.getSem() != tt::MemSemantic::RELAXED ||
        op.getScope() != tt::MemSyncScope::GPU || !op.getResult().use_empty())
      return failure();
    tt::LoadOp read;
    tt::StoreOp clear;
    if (findInvalidUse(arg,
                       [&](Operation *use) {
                         if (use == op)
                           return true;
                         if (use->getBlock() != op->getBlock() ||
                             use->getOperand(0) != op.getPtr())
                           return false;
                         if (auto load = dyn_cast<tt::LoadOp>(use)) {
                           if (read || load.getIsVolatile() ||
                               load.getMask() != op.getMask())
                             return false;
                           read = load;
                           return true;
                         }
                         if (auto store = dyn_cast<tt::StoreOp>(use)) {
                           if (clear || store.getMask() != op.getMask() ||
                               !matchPattern(store.getValue(),
                                             m_PosZeroFloat()))
                             return false;
                           clear = store;
                           return true;
                         }
                         return false;
                       }) ||
        !read || !clear || !read->isBeforeInBlock(clear) ||
        !clear->isBeforeInBlock(op))
      return failure();

    auto fn = cast<tt::FuncOp>(arg.getOwner()->getParentOp());
    if (!hasOnlyKnownAccesses(fn, /*checkLoads=*/true) ||
        !enzyme::isInjectiveTritonStore(clear, arg, grid, constants))
      return failure();
    b.eraseOp(clear);
    replaceUpdate(b, op, elem, /*fresh=*/true);
    return success();
  }

  // A gradient can be indexed by an unflattened row and then multiplied
  // by a runtime stride. Only the division needs an affine proof. The
  // stride need only be a splat. Reject unknown operations even below a
  // proven division so we can replay group leaders without cloning a load.
  int64_t pointerGrouping(Value ptr, BlockArgument arg,
                          SmallVectorImpl<Value> &order) const {
    DenseMap<Value, int64_t> uniform;
    int64_t width = cast<RankedTensorType>(ptr.getType()).getDimSize(0);
    unsigned budget = 128;
    auto visit = [&](auto &&self, Value v) -> bool {
      if (uniform.contains(v))
        return true;
      if (!budget)
        return false;
      --budget;
      auto type = dyn_cast<RankedTensorType>(v.getType());
      Operation *op = v.getDefiningOp();
      if (!type || type.getRank() != 1 || type.getEncoding() || !op)
        return false;
      int64_t same = width;
      if (auto splat = dyn_cast<tt::SplatOp>(op)) {
        if (isa<ShapedType>(splat.getSrc().getType()))
          return false;
      } else if (auto c = dyn_cast<arith::ConstantOp>(op)) {
        auto data = dyn_cast<DenseIntElementsAttr>(c.getValue());
        if (!data || !data.isSplat())
          return false;
      } else if (isa<tt::MakeRangeOp>(op)) {
        same = 1;
      } else {
        if (!isa<tt::AddPtrOp, arith::AddIOp, arith::SubIOp, arith::MulIOp,
                 arith::DivSIOp, arith::DivUIOp, arith::RemSIOp,
                 arith::ExtSIOp>(op))
          return false;
        for (Value operand : op->getOperands()) {
          if (!self(self, operand))
            return false;
          same = std::min(same, uniform.lookup(operand));
        }
        // A runtime broadcast stride often multiplies a widened lane
        // number. Prove the product uniform using the exact launch facts
        // without rewriting unrelated scalar uses of those arguments.
        if (same < width && (isa<arith::DivSIOp, arith::DivUIOp>(op) ||
                             (isa<arith::MulIOp>(op) && !constants.empty())))
          same = std::max(
              same, enzyme::getTritonUniformWidth(v, arg, grid, constants));
      }
      order.push_back(v);
      uniform[v] = same;
      return true;
    };
    return visit(visit, ptr) ? uniform.lookup(ptr) : 0;
  }

  static Value leaderPointers(PatternRewriter &b, Value ptr,
                              ArrayRef<Value> order, int64_t group,
                              int64_t first = 0) {
    int64_t width = cast<RankedTensorType>(ptr.getType()).getDimSize(0);
    int64_t count = width / group;
    auto leaderType = [&](Type type) -> Type {
      if (count == 1)
        return type;
      return RankedTensorType::get({count}, type);
    };
    IRMapping leaders;
    for (Value v : order) {
      Operation *op = v.getDefiningOp();
      Location loc = op->getLoc();
      Type type = leaderType(getElementTypeOrSelf(v));
      auto replicate = [&](Value scalar) -> Value {
        if (count == 1)
          return scalar;
        return tt::SplatOp::create(b, loc, type, scalar);
      };
      if (auto splat = dyn_cast<tt::SplatOp>(op)) {
        leaders.map(v, replicate(splat.getSrc()));
      } else if (auto c = dyn_cast<arith::ConstantOp>(op)) {
        auto data = cast<DenseIntElementsAttr>(c.getValue());
        Value scalar = arith::ConstantOp::create(
            b, loc, data.getSplatValue<IntegerAttr>());
        leaders.map(v, replicate(scalar));
      } else if (auto range = dyn_cast<tt::MakeRangeOp>(op)) {
        Value lane =
            arith::ConstantIntOp::create(b, loc, range.getStart() + first, 32);
        if (count > 1) {
          Value ordinal = tt::MakeRangeOp::create(
              b, loc, cast<RankedTensorType>(type), 0, count);
          Value step = arith::ConstantIntOp::create(b, loc, group, 32);
          Value delta = arith::MulIOp::create(b, loc, ordinal, replicate(step));
          lane = arith::AddIOp::create(b, loc, replicate(lane), delta);
        }
        leaders.map(v, lane);
      } else {
        OperationState state(loc, op->getName());
        for (Value operand : op->getOperands())
          state.addOperands(leaders.lookup(operand));
        state.addTypes(type);
        state.addAttributes(op->getAttrs());
        leaders.map(v, b.create(state)->getResult(0));
      }
    }
    return leaders.lookup(ptr);
  }

  LogicalResult reduceUniform(PatternRewriter &b, tt::AtomicRMWOp op,
                              BlockArgument arg, Type elem) const {
    auto type = dyn_cast<RankedTensorType>(op.getVal().getType());
    if (!type || type.getRank() != 1 || type.getEncoding() ||
        type.getDimSize(0) <= 1)
      return failure();
    SmallVector<Value> order;
    int64_t group = pointerGrouping(op.getPtr(), arg, order);
    if (!group)
      return failure();
    if (group > 1) {
      Value ptr = leaderPointers(b, op.getPtr(), order, group);
      emitReduction(b, op, elem, ptr, op.getMask(), group);
      b.eraseOp(op);
      return success();
    }

    // When a flattened tile crosses a row boundary, use one reduction
    // per representative. Limit the extra reductions to large tiles.
    auto add = op.getPtr().getDefiningOp<tt::AddPtrOp>();
    int64_t width = type.getDimSize(0);
    if (!add || !add.getPtr().getDefiningOp<tt::SplatOp>() || width < 256 ||
        !llvm::any_of(order, [](Value v) {
          return isa<arith::DivSIOp, arith::DivUIOp>(v.getDefiningOp());
        }))
      return failure();
    auto lanes =
        enzyme::getTritonIndexLeaders(add.getOffset(), arg, grid, constants);
    if (lanes.empty())
      return failure();
    Location loc = op.getLoc();
    Value remaining = op.getMask();
    for (auto [idx, i] : llvm::enumerate(lanes)) {
      Value ptr = leaderPointers(b, op.getPtr(), order, width, i);
      Value mask = remaining;
      // Leaders can coincide. Each lane contributes to its first match
      // only. The coverage proof assigns every remaining lane to the last.
      if (idx + 1 != lanes.size()) {
        Value offset = ptr.getDefiningOp<tt::AddPtrOp>().getOffset();
        Value key =
            tt::SplatOp::create(b, loc, add.getOffset().getType(), offset);
        auto filtered = [&](arith::CmpIPredicate predicate) -> Value {
          Value test =
              arith::CmpIOp::create(b, loc, predicate, add.getOffset(), key);
          if (!remaining)
            return test;
          return arith::AndIOp::create(b, loc, remaining, test);
        };
        mask = filtered(arith::CmpIPredicate::eq);
        remaining = filtered(arith::CmpIPredicate::ne);
      }
      emitReduction(b, op, elem, ptr, mask, width);
    }
    b.eraseOp(op);
    return success();
  }

  void emitReduction(PatternRewriter &b, tt::AtomicRMWOp op, Type elem,
                     Value ptr, Value mask, int64_t group) const {
    Value value = op.getVal();
    auto type = cast<RankedTensorType>(value.getType());
    // Inactive lanes contribute zero. The address can be out of bounds
    // if no lane was active, so preserve the predicate as well as the sum.
    Location loc = op.getLoc();
    SmallVector<Value> inputs;
    SmallVector<Type> args;
    if (mask) {
      Value zero = arith::ConstantOp::create(b, loc, b.getZeroAttr(type));
      value = arith::SelectOp::create(b, loc, mask, value, zero);
      inputs = {value, mask};
      args = {elem, b.getI1Type(), elem, b.getI1Type()};
    } else {
      inputs = {value};
      args = {elem, elem};
    }
    int64_t count = type.getDimSize(0) / group;
    if (count > 1)
      for (Value &input : inputs)
        input = tt::ReshapeOp::create(b, loc, ArrayRef<int64_t>{count, group},
                                      input);
    auto sum = tt::ReduceOp::create(b, loc, inputs, count > 1 ? 1 : 0);
    {
      OpBuilder::InsertionGuard guard(b);
      auto *body = b.createBlock(&sum.getRegion(), {}, args,
                                 SmallVector<Location>(args.size(), loc));
      Value lhs = body->getArgument(0), rhs = body->getArgument(inputs.size());
      Value total;
      if (elem.isF32())
        total = roundedAdd(b, loc, lhs, rhs, elem);
      else
        total = arith::AddFOp::create(b, loc, lhs, rhs);
      SmallVector<Value> results{total};
      if (mask)
        results.push_back(arith::OrIOp::create(b, loc, body->getArgument(1),
                                               body->getArgument(3)));
      tt::ReduceReturnOp::create(b, loc, results);
    }
    tt::AtomicRMWOp::create(b, loc, sum->getResult(0).getType(),
                            op.getAtomicRmwOp(), ptr, sum->getResult(0),
                            mask ? sum->getResult(1) : Value(), op.getSem(),
                            op.getScope());
  }

  // A broadcast repeats one gradient address along an entire tile axis.
  // Sum the lanes locally only if the mask is uniform along that axis.
  static LogicalResult reduceBroadcast(PatternRewriter &rewriter,
                                       tt::AtomicRMWOp op) {
    auto ptr = op.getPtr().getDefiningOp<tt::BroadcastOp>();
    if (!ptr)
      return failure();
    auto src = ptr.getSrc().getType();
    auto dst = ptr.getType();
    if (src.getRank() < 2 || src.getEncoding() || dst.getEncoding())
      return failure();
    int axis = -1;
    for (int i = 0; i < src.getRank(); ++i) {
      if (src.getDimSize(i) == dst.getDimSize(i))
        continue;
      if (axis != -1 || src.getDimSize(i) != 1)
        return failure();
      axis = i;
    }
    if (axis == -1)
      return failure();

    Value mask;
    if (op.getMask()) {
      auto broadcast = op.getMask().getDefiningOp<tt::BroadcastOp>();
      if (!broadcast ||
          broadcast.getSrc().getType().getShape() != src.getShape())
        return failure();
      mask = broadcast.getSrc();
    }

    Location loc = op.getLoc();
    auto sum =
        tt::ReduceOp::create(rewriter, loc, ValueRange{op.getVal()}, axis);
    {
      OpBuilder::InsertionGuard guard(rewriter);
      Type f32 = rewriter.getF32Type();
      Block *body =
          rewriter.createBlock(&sum.getRegion(), {}, {f32, f32}, {loc, loc});
      Value total = arith::AddFOp::create(rewriter, loc, body->getArgument(0),
                                          body->getArgument(1));
      tt::ReduceReturnOp::create(rewriter, loc, ValueRange{total});
    }
    Value value =
        tt::ExpandDimsOp::create(rewriter, loc, sum->getResult(0), axis);
    tt::AtomicRMWOp::create(rewriter, loc, value.getType(), op.getAtomicRmwOp(),
                            ptr.getSrc(), value, mask, op.getSem(),
                            op.getScope());
    rewriter.eraseOp(op);
    return success();
  }

  // A truncation, or a sum of two truncations, already rounds each
  // half-precision term. An ordinary add to positive zero fixes -0 and
  // permits packed adds. Keep the explicit select for a product that
  // could otherwise contract with the add.
  static bool isRoundedTile(Value value) {
    auto truncated = [](Value v) { return v.getDefiningOp<arith::TruncFOp>(); };
    if (truncated(value))
      return true;
    auto add = value.getDefiningOp<arith::AddFOp>();
    return add && truncated(add.getLhs()) && truncated(add.getRhs());
  }

  void replaceUpdate(PatternRewriter &rewriter, tt::AtomicRMWOp op, Type elem,
                     bool fresh) const {
    rewriter.setInsertionPoint(op);
    auto type = op.getVal().getType();
    Location loc = op.getLoc();
    Value val = op.getVal();
    // Start a vector accumulator load as soon as its address and mask
    // are ready. The writer proof excludes conflicts within the loop.
    // A barrier for a revisited tile still precedes the whole loop.
    auto tile = dyn_cast<RankedTensorType>(type);
    if (!fresh && tile && tile.getRank() == 1 &&
        isa<scf::ForOp>(op->getParentOp())) {
      Operation *last = op.getPtr().getDefiningOp();
      if (last && last->getBlock() == op->getBlock()) {
        if (Value mask = op.getMask()) {
          Operation *def = mask.getDefiningOp();
          if (def && def->getBlock() == op->getBlock() &&
              last->isBeforeInBlock(def))
            last = def;
        }
        rewriter.setInsertionPointAfter(last);
      }
    }
    Value zero =
        arith::ConstantOp::create(rewriter, loc, rewriter.getZeroAttr(type));
    if (fresh) {
      // Limit loop tiles separately. On large FP32 dot kernels the
      // packed epilogue can increase spilling.
      if (cudaAtomicAdd && tile && (elem.isBF16() || elem.isF16()) &&
          ((tile.getRank() == 2 && tile.getNumElements() <= 2048 &&
            isa<scf::ForOp>(op->getParentOp())) ||
           (tile.getRank() == 1 && isa<tt::FuncOp>(op->getParentOp()))) &&
          isRoundedTile(val))
        val = arith::AddFOp::create(rewriter, loc, val, zero);
      else
        val = addToZero(rewriter, loc, val, zero, elem);
    } else {
      Value old = tt::LoadOp::create(rewriter, loc, op.getPtr(), op.getMask(),
                                     op.getMask() ? zero : Value());
      rewriter.setInsertionPoint(op);
      val = roundedAdd(rewriter, loc, old, val, elem);
    }
    tt::StoreOp::create(rewriter, loc, op.getPtr(), val, op.getMask());
    rewriter.eraseOp(op);
  }

  // Keep each contribution rounded before addition. CUDA global FP32
  // atomics flush subnormals, while FP16 and BF16 preserve them.
  // Multiplication by one implements BF16 addition on SM80 as well.
  static Value roundedAdd(PatternRewriter &rewriter, Location loc, Value old,
                          Value val, Type elem) {
    StringRef instruction = elem.isF32() ? "add.rn.ftz.f32 $0, $1, $2;"
                            : elem.isF16()
                                ? "add.rn.f16 $0, $1, $2;"
                                : "{ .reg .b16 one; mov.b16 one, 0x3f80; "
                                  "fma.rn.bf16 $0, $1, one, $2; }";
    return tt::ElementwiseInlineAsmOp::create(
               rewriter, loc, TypeRange{val.getType()}, instruction,
               elem.isF32() ? "=f,f,f" : "=h,h,h", /*pure=*/true,
               /*packed_element=*/1, ValueRange{old, val})
        ->getResult(0);
  }

  static Value addToZero(PatternRewriter &rewriter, Location loc, Value val,
                         Value zero, Type elem) {
    // Adding an already rounded contribution to +0 maps -0 to +0. A
    // select also prevents contraction with a preceding multiply that
    // underflows to -0. On targets with FTZ global FP32 atomics, either
    // sign of a subnormal input produces +0 as well.
    Value isZero;
    if (elem.isF32()) {
      TypedAttr minNormal =
          rewriter.getF32FloatAttr(std::numeric_limits<float>::min());
      if (auto type = dyn_cast<RankedTensorType>(val.getType()))
        minNormal = DenseElementsAttr::get(type, minNormal);
      Value threshold = arith::ConstantOp::create(rewriter, loc, minNormal);
      Value abs = math::AbsFOp::create(rewriter, loc, val);
      isZero = arith::CmpFOp::create(rewriter, loc, arith::CmpFPredicate::OLT,
                                     abs, threshold);
    } else if (elem.isF64()) {
      // Positive zero is already normalized. Identify just -0 by its
      // representation, without an FP64 comparison.
      TypedAttr pattern = rewriter.getI64IntegerAttr(INT64_MIN);
      if (auto type = dyn_cast<RankedTensorType>(val.getType()))
        pattern =
            DenseElementsAttr::get(type.clone(rewriter.getI64Type()), pattern);
      Value negZero = arith::ConstantOp::create(rewriter, loc, pattern);
      Value bits =
          tt::BitcastOp::create(rewriter, loc, negZero.getType(), val);
      isZero = arith::CmpIOp::create(rewriter, loc, arith::CmpIPredicate::eq,
                                     bits, negZero);
    } else {
      isZero = arith::CmpFOp::create(rewriter, loc, arith::CmpFPredicate::OEQ,
                                     val, zero);
    }
    return arith::SelectOp::create(rewriter, loc, isZero, zero, val);
  }

  // Prove the masked point is in [0, width) before narrowing its i64
  // index. With one column tile, any pid_y * block starts at zero. A
  // clipped tile end may be smaller than the width, never larger.
  bool inRow(Value mask, Value index, Block *entry, int64_t width,
             bool zeroBased = false) const {
    auto bounds = mask.getDefiningOp<arith::AndIOp>();
    if (!bounds)
      return false;
    auto lower = bounds.getLhs().getDefiningOp<arith::CmpIOp>();
    auto upper = bounds.getRhs().getDefiningOp<arith::CmpIOp>();
    if (!lower || !upper || lower.getLhs() != index || upper.getLhs() != index)
      return false;
    using Pred = arith::CmpIPredicate;
    if (lower.getPredicate() == Pred::slt)
      std::swap(lower, upper);
    if (lower.getPredicate() != Pred::sge || upper.getPredicate() != Pred::slt)
      return false;
    auto narrow = [](Value v) {
      if (auto ext = v.getDefiningOp<arith::ExtSIOp>())
        return ext.getIn();
      return v;
    };
    Value lo = narrow(lower.getRhs()), hi = narrow(upper.getRhs());
    auto start = lo.getDefiningOp<arith::MulIOp>();
    if (!matchPattern(lo, m_Zero())) {
      if (zeroBased || !start ||
          (!isPid(start.getLhs(), tt::ProgramIDDim::Y) &&
           !isPid(start.getRhs(), tt::ProgramIDDim::Y)))
        return false;
    }
    if (auto end = hi.getDefiningOp<arith::MinSIOp>())
      return isWidth(end.getLhs(), entry, width) ||
             isWidth(end.getRhs(), entry, width);
    return isWidth(hi, entry, width);
  }

  // Forward scalar contributions to a later dense update without
  // speculating a load from an untaken branch.
  static scf::IfOp exposePoint(PatternRewriter &b, scf::IfOp branch,
                               bool inThen, ValueRange active,
                               ValueRange inactive) {
    b.setInsertionPoint(branch);
    SmallVector<Type> types(branch.getResultTypes());
    llvm::append_range(types, active.getTypes());
    auto updated =
        scf::IfOp::create(b, branch.getLoc(), types, branch.getCondition(),
                          /*addThenBlock=*/false, /*addElseBlock=*/false);
    updated->setAttrs(branch->getAttrs());
    b.inlineRegionBefore(branch.getThenRegion(), updated.getThenRegion(),
                         updated.getThenRegion().end());
    b.inlineRegionBefore(branch.getElseRegion(), updated.getElseRegion(),
                         updated.getElseRegion().end());
    auto yieldExtra = [&](Block *block, bool taken) {
      auto yield = block->getTerminator();
      b.modifyOpInPlace(yield, [&] {
        yield->insertOperands(yield->getNumOperands(),
                              taken ? active : inactive);
      });
    };
    yieldExtra(updated.thenBlock(), inThen);
    if (updated.getElseRegion().empty()) {
      b.createBlock(&updated.getElseRegion());
      scf::YieldOp::create(b, branch.getLoc(), inactive);
    } else {
      yieldExtra(updated.elseBlock(), !inThen);
    }
    b.replaceOp(branch,
                updated.getResults().take_front(branch.getNumResults()));
    return updated;
  }

  // When a program owns a full row it can also perform earlier scalar
  // updates in registers. Match the same base and a unit-stride prefix.
  // The general grid proof must establish that no other program writes
  // the prefix, even when the row is skipped by an early return.
  LogicalResult foldRowPoints(PatternRewriter &b, BlockArgument arg,
                              tt::AtomicRMWOp dense,
                              ArrayRef<tt::AtomicRMWOp> updates,
                              Type elem) const {
    using Pred = arith::CmpIPredicate;
    auto type = dyn_cast<RankedTensorType>(dense.getVal().getType());
    if (!type || type.getRank() != 1 || type.getEncoding() ||
        type.getElementType() != elem || !type.hasStaticShape() ||
        type.getDimSize(0) > INT32_MAX || !dense.getMask())
      return failure();
    auto ptr = dense.getPtr().getDefiningOp<tt::AddPtrOp>();
    auto mask = dense.getMask().getDefiningOp<arith::CmpIOp>();
    if (!ptr || !mask || mask.getPredicate() != Pred::slt ||
        mask.getLhs() != ptr.getOffset())
      return failure();
    auto lanes = ptr.getOffset().getDefiningOp<tt::MakeRangeOp>();
    auto splat = ptr.getPtr().getDefiningOp<tt::SplatOp>();
    auto limit = mask.getRhs().getDefiningOp<tt::SplatOp>();
    if (!lanes || lanes.getStart() != 0 || !splat || !limit)
      return failure();
    auto row = splat.getSrc().getDefiningOp<tt::AddPtrOp>();
    auto widthArg = dyn_cast<BlockArgument>(limit.getSrc());
    if (!row || row.getPtr() != arg || !widthArg ||
        widthArg.getOwner() != arg.getOwner() ||
        !widthArg.getType().isInteger(32))
      return failure();
    int64_t width = 0;
    for (size_t i = 0; i + 1 < constants.size(); i += 2)
      if (constants[i] == widthArg.getArgNumber())
        width = constants[i + 1];
    if (width <= 0 || width > lanes.getEnd())
      return failure();

    struct Point {
      tt::AtomicRMWOp op;
      OpOperand *index;
      scf::IfOp branch;
      Operation *order;
    };
    SmallVector<Point> points;
    Value uniform;
    Block *block = dense->getBlock();
    for (auto op : updates) {
      if (op == dense)
        continue;
      auto addr = op.getPtr().getDefiningOp<tt::AddPtrOp>();
      if (!addr || op.getVal().getType() != elem)
        return failure();
      scf::IfOp branch;
      Operation *order = op;
      if (op->getBlock() != block) {
        branch = dyn_cast<scf::IfOp>(op->getParentOp());
        if (!branch || branch->getBlock() != block ||
            llvm::any_of(points,
                         [&](const Point &p) { return p.branch == branch; }))
          return failure();
        order = branch;
      }
      if (!order->isBeforeInBlock(dense))
        return failure();
      OpOperand *column = nullptr;
      if (addr.getPtr() == row.getResult()) {
        column = &addr->getOpOperand(1);
      } else if (addr.getPtr() == arg) {
        auto offset = addr.getOffset().getDefiningOp<arith::AddIOp>();
        if (!offset || !offset.getType().isInteger(64))
          return failure();
        if (offset.getLhs() == row.getOffset())
          column = &offset->getOpOperand(1);
        if (offset.getRhs() == row.getOffset())
          column = &offset->getOpOperand(0);
      }
      if (!column)
        return failure();
      Value index = column->get();
      if (!(index.getType().isInteger(32) || index.getType().isInteger(64)))
        return failure();
      if (op.getMask()) {
        if (!inRow(op.getMask(), index, arg.getOwner(), width,
                   /*zeroBased=*/true))
          return failure();
      } else {
        // An unmasked offset need not be in the row. Check a single
        // launch-uniform index once, preserving all original atomics
        // on a launch that can address a different program's row.
        // Limit the extra branch to narrow atomic adds.
        // Keep native FP32 atomics when we cannot prove the range.
        auto formal = dyn_cast<BlockArgument>(index);
        if (!formal || formal.getOwner() != arg.getOwner() ||
            !index.getType().isInteger(32) || uniform || elem.isF32())
          return failure();
        uniform = index;
      }
      // A preceding branch may yield the column. Track its operand so
      // extending the branch also updates this reference.
      points.push_back({op, column, branch, order});
    }
    auto sites =
        enzyme::getTritonRevisitedUpdates({dense}, arg, grid, constants);
    if (!sites || !sites->empty())
      return failure();
    llvm::sort(points, [](const Point &a, const Point &b) {
      return a.order->isBeforeInBlock(b.order);
    });

    auto loc = dense.getLoc();
    b.setInsertionPoint(points.front().order);
    Value fallback;
    if (uniform)
      fallback = arith::CmpIOp::create(b, loc, Pred::uge, uniform, widthArg);
    Value zero = arith::ConstantOp::create(b, loc, b.getZeroAttr(elem));
    Value skip = arith::ConstantIntOp::create(b, loc, -1, 32);
    SmallVector<std::pair<Value, Value>> terms;
    for (auto [op, index, branch, order] : points) {
      b.setInsertionPoint(op);
      Value i = index->get();
      if (i.getType().isInteger(64))
        i = arith::TruncIOp::create(b, loc, b.getI32Type(), i);
      Value value = op.getVal();
      if (auto valid = op.getMask())
        i = arith::SelectOp::create(b, loc, valid, i, skip);
      if (branch) {
        auto next = exposePoint(b, branch, op->getBlock() == branch.thenBlock(),
                                {i, value}, {skip, zero});
        i = next.getResults().take_back(2).front();
        value = next.getResults().back();
      }
      terms.emplace_back(i, value);
      if (fallback) {
        b.setInsertionPoint(op);
        Value keep = fallback;
        if (auto valid = op.getMask())
          keep = arith::AndIOp::create(b, loc, valid, fallback);
        b.modifyOpInPlace(op, [&] { op.getMaskMutable().assign(keep); });
      } else {
        b.eraseOp(op);
      }
    }

    b.setInsertionPoint(dense);
    if (fallback) {
      auto guard = scf::IfOp::create(b, loc, fallback, /*withElseRegion=*/true);
      b.moveOpBefore(dense, guard.thenYield());
      b.setInsertionPoint(guard.elseYield());
    }
    // Points may coincide. Round the original additions in program order,
    // including signed zero and CUDA's flush-to-zero behavior for FP32.
    Value acc = arith::ConstantOp::create(b, loc, b.getZeroAttr(type));
    Value first;
    for (auto [index, value] : terms) {
      Value part = addToZero(b, loc, value, zero, elem);
      if (first) {
        // Combine a collision in the scalar type before broadcasting.
        Value same =
            arith::CmpIOp::create(b, loc, Pred::eq, terms.front().first, index);
        Value both = roundedAdd(b, loc, first, value, elem);
        part = arith::SelectOp::create(b, loc, same, both, part);
      }
      first = part;
      Value col = tt::SplatOp::create(b, loc, lanes.getType(), index);
      Value hit = arith::CmpIOp::create(b, loc, Pred::eq, lanes, col);
      Value amount = tt::SplatOp::create(b, loc, type, part);
      acc = arith::SelectOp::create(b, loc, hit, amount, acc);
    }
    Value total = roundedAdd(b, loc, acc, dense.getVal(), elem);
    tt::StoreOp::create(b, loc, dense.getPtr(), total, dense.getMask());
    if (!fallback)
      b.eraseOp(dense);
    return success();
  }

  // For a single tile per row, fold a predicated scalar update into
  // the unique dense writer. The argument use walk has checked both sites.
  // Never infer the target range from the tensor shape alone.
  LogicalResult foldIndexedRow(PatternRewriter &b, BlockArgument arg,
                               tt::AtomicRMWOp dense, tt::AtomicRMWOp point,
                               bool fresh) const {
    Type elem = cast<tt::PointerType>(arg.getType()).getPointeeType();
    if (dense.getVal().getType() == elem)
      std::swap(dense, point);
    auto type = dyn_cast<RankedTensorType>(dense.getVal().getType());
    auto entry = arg.getOwner();
    if (!type || type.getRank() != 1 || type.getEncoding() ||
        type.getElementType() != elem || point.getVal().getType() != elem ||
        dense->getBlock() != entry || !point.getMask())
      return failure();
    auto branch = dyn_cast<scf::IfOp>(point->getParentOp());
    if (!branch || branch->getBlock() != entry ||
        !branch->isBeforeInBlock(dense))
      return failure();
    int64_t width = rowWidth;
    if (fresh) {
      if (columnTiles != 1)
        return failure();
    } else {
      // Keep this read-modify-write to a single full tile. A masked
      // reload can cost more than the atomics, and keeping an extra
      // FP32 vector live can spill on larger rows.
      if (grid.size() != 3 || grid[1] != 1 || grid[2] != 1 || dense.getMask() ||
          !type.hasStaticShape() || type.getNumElements() > 16384)
        return failure();
      width = type.getDimSize(0);
    }
    if (width <= 0 || width > INT32_MAX)
      return failure();
    auto vectorPtr = dense.getPtr().getDefiningOp<tt::AddPtrOp>();
    auto scalarPtr = point.getPtr().getDefiningOp<tt::AddPtrOp>();
    if (!vectorPtr || !scalarPtr || scalarPtr.getPtr() != arg ||
        !isColumn(vectorPtr.getOffset(), dense.getMask(), entry, width, 1))
      return failure();
    auto splat = vectorPtr.getPtr().getDefiningOp<tt::SplatOp>();
    if (!splat)
      return failure();
    auto row = splat.getSrc().getDefiningOp<tt::AddPtrOp>();
    auto offset = scalarPtr.getOffset().getDefiningOp<arith::AddIOp>();
    if (!row || row.getPtr() != arg ||
        !isRowOffset(row.getOffset(), entry, width) || !offset)
      return failure();
    Value index = offset.getRhs(), base = offset.getLhs();
    if (index == row.getOffset())
      std::swap(index, base);
    if (base != row.getOffset() || index.getParentBlock() != entry ||
        !index.getType().isInteger(64))
      return failure();

    if (!inRow(point.getMask(), index, entry, width))
      return failure();

    Location loc = point.getLoc();
    b.setInsertionPoint(branch);
    Value zero = arith::ConstantOp::create(b, loc, b.getZeroAttr(elem));
    Value skip;
    if (!fresh)
      skip = arith::ConstantIntOp::create(b, loc, 0, 1);
    b.setInsertionPoint(point);
    Value selected = point.getVal();
    if (fresh)
      selected =
          arith::SelectOp::create(b, loc, point.getMask(), selected, zero);
    bool inThen = point->getBlock() == branch.thenBlock();
    SmallVector<Value> active{selected}, inactive{zero};
    if (!fresh) {
      active.push_back(point.getMask());
      inactive.push_back(skip);
    }
    b.eraseOp(point);
    unsigned n = branch.getNumResults();
    auto updated = exposePoint(b, branch, inThen, active, inactive);
    Value contribution = updated.getResult(n);

    b.setInsertionPoint(dense);
    loc = dense.getLoc();
    Value col = vectorPtr.getOffset();
    // When a second reduction overlaps the dense update, form the index
    // predicate before starting the vector work. Issuing it in the
    // epilogue instead can spill a large part of the computed gradient.
    if (registerHeavyRow(type)) {
      Operation *start = nullptr;
      for (Operation *op = updated->getNextNode(); op != dense;
           op = op->getNextNode()) {
        if (!start && op->getNumResults() == 1 &&
            op->getResult(0).getType() == type &&
            op->hasTrait<OpTrait::Elementwise>() && !isa<tt::SplatOp>(op))
          start = op;
        if (start && isa<tt::ReduceOp>(op) && op->getNumOperands() == 1 &&
            op->getOperand(0).getType() == type) {
          if (auto *range = col.getDefiningOp(); range &&
                                                 range->getBlock() == entry &&
                                                 range->isBeforeInBlock(start))
            b.setInsertionPoint(start);
          break;
        }
      }
    }
    Value i = arith::TruncIOp::create(b, loc, b.getI32Type(), index);
    // A truncated out-of-bounds index may alias a valid lane. For an
    // existing accumulator even adding +0 can change -0. Send inactive
    // points to an impossible column and skip the first addition there.
    if (!fresh) {
      Value invalid = arith::ConstantIntOp::create(b, loc, -1, 32);
      i = arith::SelectOp::create(b, loc, updated.getResult(n + 1), i, invalid);
    }
    Value broadcast = tt::SplatOp::create(b, loc, col.getType(), i);
    Value hit =
        arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, col, broadcast);
    b.setInsertionPoint(dense);
    if (!fresh) {
      // Round and flush each add separately, including the one
      // selected only at the target column. Misses keep the old bits.
      Value old = tt::LoadOp::create(b, loc, dense.getPtr(), Value(), Value());
      Value amount = tt::SplatOp::create(b, loc, type, contribution);
      Value changed = roundedAdd(b, loc, old, amount, elem);
      Value acc = arith::SelectOp::create(b, loc, hit, changed, old);
      Value sum = roundedAdd(b, loc, acc, dense.getVal(), elem);
      tt::StoreOp::create(b, loc, dense.getPtr(), sum);
      b.eraseOp(dense);
      return success();
    }
    // Normalize signed zero and flush FP32 subnormals in the scalar.
    Value normalized = addToZero(b, loc, contribution, zero, elem);
    Value amount = tt::SplatOp::create(b, loc, type, normalized);
    Value zeros = arith::ConstantOp::create(b, loc, b.getZeroAttr(type));
    Value sum;
    // A promoted product has already rounded when it reaches this
    // conversion. Select the scalar contribution first and let the
    // backend use a packed add to normalize signed zero on other lanes.
    auto rounded = dense.getVal().getDefiningOp<arith::TruncFOp>();
    if (!elem.isF32() && rounded &&
        rounded.getIn().getDefiningOp<arith::MulFOp>()) {
      Value delta = arith::SelectOp::create(b, loc, hit, amount, zeros);
      sum = arith::AddFOp::create(b, loc, dense.getVal(), delta);
    } else {
      // Otherwise keep the dense calculation independent of the predicate
      // to reduce register pressure, and preserve the FP32 FTZ behavior.
      Value hitSum = roundedAdd(b, loc, amount, dense.getVal(), elem);
      Value missSum = addToZero(b, loc, dense.getVal(), zeros, elem);
      sum = arith::SelectOp::create(b, loc, hit, hitSum, missSum);
    }
    tt::StoreOp::create(b, loc, dense.getPtr(), sum, dense.getMask());
    b.eraseOp(dense);
    return success();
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
           isRowOffset(row.getOffset(), arg.getOwner(), rowWidth) &&
           isColumn(ptr.getOffset(), op.getMask(), arg.getOwner(), rowWidth,
                    columnTiles);
  }

  static bool isPid(Value v, tt::ProgramIDDim axis) {
    auto pid = v.getDefiningOp<tt::GetProgramIdOp>();
    return pid && pid.getAxis() == axis;
  }

  bool isWidth(Value v, Block *entry, int64_t width) const {
    if (auto splat = v.getDefiningOp<tt::SplatOp>())
      v = splat.getSrc();
    if (auto ext = v.getDefiningOp<arith::ExtSIOp>())
      v = ext.getIn();
    APInt c;
    if (matchPattern(v, m_ConstantInt(&c)))
      return c.getSExtValue() == width;
    auto arg = dyn_cast<BlockArgument>(v);
    if (!arg || arg.getOwner() != entry || !arg.getType().isInteger(32))
      return false;
    if (grid.empty())
      return llvm::is_contained(widthArgs, arg.getArgNumber());
    for (size_t i = 0; i + 1 < constants.size(); i += 2)
      if (constants[i] == arg.getArgNumber())
        return constants[i + 1] == width;
    return false;
  }

  // Signed i32 program ids and widths fit in a widened i64 product.
  bool isRowOffset(Value offset, Block *entry, int64_t width) const {
    auto mul = offset.getDefiningOp<arith::MulIOp>();
    if (!mul || !offset.getType().isInteger(64))
      return false;
    auto match = [&](Value row, Value stride) {
      auto ext = row.getDefiningOp<arith::ExtSIOp>();
      return ext && isPid(ext.getIn(), tt::ProgramIDDim::X) &&
             isWidth(stride, entry, width);
    };
    return match(mul.getLhs(), mul.getRhs()) ||
           match(mul.getRhs(), mul.getLhs());
  }

  // col = pid_y * B + arange(0, B), or just arange for a single tile.
  // Division and remainder by B recover the unique tile and lane. Check
  // the padded extent too, since the comparison is signed i32.
  bool isColumn(Value col, Value mask, Block *entry, int64_t width,
                int64_t tiles) const {
    auto type = dyn_cast<RankedTensorType>(col.getType());
    if (!type || type.getRank() != 1 || !type.getElementType().isInteger(32))
      return false;
    int64_t block = type.getDimSize(0);
    if (block <= 0 || tiles != 1 + (width - 1) / block ||
        tiles * block > (int64_t{1} << 31))
      return false;
    if (mask) {
      auto cmp = mask.getDefiningOp<arith::CmpIOp>();
      if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt ||
          cmp.getLhs() != col || !isWidth(cmp.getRhs(), entry, width))
        return false;
    } else if (width != tiles * block) {
      return false;
    }

    auto isRange = [&](Value v) {
      auto range = v.getDefiningOp<tt::MakeRangeOp>();
      return range && range.getStart() == 0 && range.getEnd() == block;
    };
    if (tiles == 1 && isRange(col))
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
  SmallVector<int64_t> gradients, zeroedArgs, widthArgs, grid, constants,
      noaliasArgs;
  int64_t rowWidth = 0, columnTiles = 0;
  bool fp32AtomicFtz, cudaAtomicAdd;
  bool reduceUniformAtomics = false;
};

// Replay an input load, an optional scalar shift, and their conversions.
// A loop-carried scalar is usable only with a matching reverse reload.
// In a matched pair of guarded loops the source block is also available.
// Other loop-carried values, reads and control flow invalidate replay.
static bool collectRecipe(Value value, scf::ForOp loop, Operation *source,
                          llvm::SetVector<Operation *> &recipe,
                          const IRMapping *available = nullptr,
                          tt::LoadOp shift = {}, bool allowDivRem = false,
                          llvm::function_ref<bool(tt::LoadOp)> canRead = {}) {
  if ((available && available->contains(value)) ||
      value == loop.getInductionVar() || loop.isDefinedOutsideOfLoop(value))
    return true;
  Operation *op = value.getDefiningOp();
  if (!op || (op->getBlock() != loop.getBody() &&
              (!source || op->getBlock() != source->getBlock())))
    return false;
  if (recipe.contains(op))
    return true;
  if (op != source && op != shift &&
      !(canRead && isa<tt::LoadOp>(op) && canRead(cast<tt::LoadOp>(op))) &&
      !(isa<arith::SelectOp>(op) &&
        getElementTypeOrSelf(value).isIntOrIndex()) &&
      !(allowDivRem &&
        isa<arith::DivSIOp, arith::RemSIOp, arith::DivUIOp, arith::RemUIOp>(
            op)) &&
      !(available && isa<arith::SubFOp, arith::CmpFOp, arith::SelectOp>(op)) &&
      !isa<arith::ConstantOp, arith::AddIOp, arith::SubIOp, arith::MulIOp,
           arith::CmpIOp, arith::AndIOp, arith::OrIOp, arith::ExtSIOp,
           arith::MulFOp, arith::AddFOp, arith::ExtFOp, arith::TruncFOp,
           tt::AddPtrOp, tt::MakeRangeOp, tt::SplatOp, tt::ExpandDimsOp,
           tt::BroadcastOp, tt::TransOp>(op))
    return false;
  for (Value operand : op->getOperands())
    if (!collectRecipe(operand, loop, source, recipe, available, shift,
                       allowDivRem, canRead))
      return false;
  recipe.insert(op);
  return true;
}

// Enzyme numbers slots by iteration, not by the strided induction variable.
static bool isSlot(Value value, scf::ForOp loop, int64_t step) {
  if (step == 1)
    return value == loop.getInductionVar();
  auto div = value.getDefiningOp<arith::DivUIOp>();
  return div && div.getLhs() == loop.getInductionVar() &&
         getConstantIntValue(div.getRhs()) == step;
}

// Enzyme may materialize max(upper, 0) independently in each sweep.
// The unclamped bound is equivalent whenever the loop body executes.
static bool isTripCount(Value count, Value upper, int64_t step) {
  if (step != 1) {
    auto div = count.getDefiningOp<arith::CeilDivUIOp>();
    if (!div || getConstantIntValue(div.getRhs()) != step)
      return false;
    count = div.getLhs();
  }
  if (count == upper)
    return true;
  auto max = count.getDefiningOp<arith::MaxSIOp>();
  return max &&
         ((max.getLhs() == upper && matchPattern(max.getRhs(), m_Zero())) ||
          (max.getRhs() == upper && matchPattern(max.getLhs(), m_Zero())));
}

static bool visitsAllSlots(memref::AllocOp alloc, scf::ForOp forward,
                           scf::ForOp reverse, Value write, arith::SubIOp slot,
                           unsigned dim = 0) {
  auto step = getConstantIntValue(forward.getStep());
  auto type = forward.getInductionVar().getType();
  if (!step || *step <= 0 || forward.getUnsignedCmp() ||
      reverse.getUnsignedCmp() ||
      (!type.isInteger(32) && !type.isInteger(64)) ||
      type != reverse.getInductionVar().getType() ||
      getConstantIntValue(reverse.getStep()) != step ||
      getConstantIntValue(forward.getLowerBound()) != 0 ||
      getConstantIntValue(reverse.getLowerBound()) != 0 ||
      !isSlot(write, forward, *step) || !isSlot(slot.getRhs(), reverse, *step))
    return false;
  Value last = slot.getLhs();
  Value upper = forward.getUpperBound();
  if (!alloc.getType().isDynamicDim(dim)) {
    int64_t length = alloc.getType().getDimSize(dim);
    auto end = getConstantIntValue(upper);
    return length > 0 && end && *end > 0 &&
           getConstantIntValue(reverse.getUpperBound()) == end &&
           llvm::divideCeilSigned(*end, *step) == length &&
           getConstantIntValue(last) == length - 1;
  }

  unsigned position = alloc.getType().getDynamicDimIndex(dim);
  auto extent =
      alloc.getDynamicSizes()[position].getDefiningOp<arith::IndexCastUIOp>();
  auto sub = last.getDefiningOp<arith::SubIOp>();
  return reverse.getUpperBound() == upper && extent &&
         isTripCount(extent.getIn(), upper, *step) && sub &&
         matchPattern(sub.getRhs(), m_One()) &&
         isTripCount(sub.getLhs(), upper, *step);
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

} // namespace

namespace mlir::enzyme::triton_detail {
// For a one-based unit-step loop Enzyme starts the tape at slot zero.
// Both sweeps visit max(upper, 1)-1 slots. The subtraction of two only
// executes on iterations where the signed upper bound is at least two.
static bool visitsOneBasedSlots(memref::AllocOp alloc, scf::ForOp forward,
                                scf::ForOp reverse, Value write,
                                arith::SubIOp slot) {
  auto shifted = [](Value v, scf::ForOp loop) {
    auto sub = v.getDefiningOp<arith::SubIOp>();
    return sub && sub.getLhs() == loop.getInductionVar() &&
           getConstantIntValue(sub.getRhs()) == 1 && !loop.getUnsignedCmp() &&
           getConstantIntValue(loop.getLowerBound()) == 1 &&
           getConstantIntValue(loop.getStep()) == 1;
  };
  if (alloc.getType().hasStaticShape() ||
      forward.getUpperBound() != reverse.getUpperBound() ||
      !forward.getUpperBound().getType().isInteger(32) ||
      !shifted(write, forward) || !shifted(slot.getRhs(), reverse))
    return false;
  auto matchesBound = [&](Value value, int64_t offset) {
    auto sub = value.getDefiningOp<arith::SubIOp>();
    if (!sub || getConstantIntValue(sub.getRhs()) != offset)
      return false;
    auto upper = sub.getLhs().getDefiningOp<arith::MaxSIOp>();
    return upper && upper.getLhs() == forward.getUpperBound() &&
           getConstantIntValue(upper.getRhs()) == 1;
  };
  auto size = alloc.getDynamicSizes()[0].getDefiningOp<arith::IndexCastUIOp>();
  return size && matchesBound(size.getIn(), 1) &&
         matchesBound(slot.getLhs(), 2);
}

static std::optional<LoopTape> matchLoopTape(memref::AllocOp alloc,
                                             bool allowGuards,
                                             bool allowOneBased = false) {
  auto type = alloc.getType();
  if (type.getRank() != 1 || !type.getLayout().isIdentity() ||
      type.getMemorySpace())
    return std::nullopt;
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
      return std::nullopt;
  }
  // A memref can itself be the value stored into a different memref.
  // Such an escape is not a write of a slot in this allocation.
  if (!store || !load || store->getOperand(1) != alloc.getResult())
    return std::nullopt;
  // Only immutable replay can stay under the reverse guard. Require the
  // same SSA predicate and the same arm at every level. In particular,
  // never speculate the original read on a skipped iteration.
  Operation *writeSite = store, *readSite = load;
  if (allowGuards) {
    while (auto guard = dyn_cast<scf::IfOp>(writeSite->getParentOp())) {
      auto other = dyn_cast<scf::IfOp>(readSite->getParentOp());
      if (!other || other.getCondition() != guard.getCondition() ||
          (writeSite->getParentRegion() == &guard.getThenRegion()) !=
              (readSite->getParentRegion() == &other.getThenRegion()))
        return std::nullopt;
      writeSite = guard;
      readSite = other;
    }
  }
  auto forward = dyn_cast<scf::ForOp>(writeSite->getParentOp());
  auto reverse = dyn_cast<scf::ForOp>(readSite->getParentOp());
  if (!forward || !reverse || forward == reverse ||
      forward->getBlock() != alloc->getBlock() ||
      reverse->getBlock() != alloc->getBlock() ||
      !forward->isBeforeInBlock(reverse) ||
      (dealloc && (dealloc->getBlock() != alloc->getBlock() ||
                   !reverse->isBeforeInBlock(dealloc))))
    return std::nullopt;

  auto write = getTapeIndex<memref::StoreOp, enzyme::StoreOp>(store);
  auto read = getTapeIndex<memref::LoadOp, enzyme::LoadOp>(load);
  if (!write || !read)
    return std::nullopt;
  auto slot = read.getIn().getDefiningOp<arith::SubIOp>();
  if (!slot)
    return std::nullopt;
  if (!visitsAllSlots(alloc, forward, reverse, write.getIn(), slot) &&
      !(allowOneBased &&
        visitsOneBasedSlots(alloc, forward, reverse, write.getIn(), slot)))
    return std::nullopt;
  return LoopTape{store, load, dealloc, forward, reverse, slot};
}

std::optional<LoopTape> LoopTape::match(memref::AllocOp alloc) {
  return matchLoopTape(alloc, /*allowGuards=*/false);
}

bool LoopTape::collectAddress(Value address,
                              llvm::SetVector<Operation *> &ops) const {
  return collectRecipe(address, forward, /*source=*/{}, ops);
}

void LoopTape::erase(PatternRewriter &rewriter) const {
  Operation *alloc = store->getOperand(1).getDefiningOp();
  rewriter.eraseOp(load);
  rewriter.eraseOp(store);
  if (dealloc)
    rewriter.eraseOp(dealloc);
  rewriter.eraseOp(alloc);
}

bool isImmutableInput(Value ptr, StringRef function,
                      ArrayRef<int64_t> readonlyArgs,
                      ArrayRef<int64_t> noaliasArgs) {
  BlockArgument arg = kernelArgument(ptr, function);
  // Follow every descriptor built from this input, including separate
  // views of the same base. Escapes, reductions and stores forbid replay.
  auto read = [](Operation *op) {
    if (isa<tt::LoadOp>(op))
      return true;
    auto desc = dyn_cast<tt::MakeTensorDescOp>(op);
    return desc && llvm::all_of(desc->getUsers(), [](Operation *user) {
             return isa<tt::DescriptorLoadOp>(user);
           });
  };
  if (!arg || findInvalidUse(arg, read))
    return false;
  int64_t index = arg.getArgNumber();
  if (llvm::is_contained(readonlyArgs, index))
    return true;
  return llvm::is_contained(noaliasArgs, index) &&
         hasOnlyKnownAccesses(cast<tt::FuncOp>(arg.getOwner()->getParentOp()),
                              /*checkLoads=*/false);
}

} // namespace mlir::enzyme::triton_detail

namespace {
// Store a new tile at the insertion point, keeping the extent, indices and
// optional dynamic size annotations of the matched tape.
static void replaceTapeTile(PatternRewriter &rewriter, LoopTape &tape,
                            memref::AllocOp alloc, Value tile, Operation *old,
                            Operation *first) {
  auto storePoint = rewriter.saveInsertionPoint();
  rewriter.setInsertionPoint(alloc);
  auto type = MemRefType::get(alloc.getType().getShape(), tile.getType());
  auto buffer = memref::AllocOp::create(rewriter, alloc.getLoc(), type,
                                        alloc.getDynamicSizes(),
                                        alloc.getAlignmentAttr());
  rewriter.restoreInsertionPoint(storePoint);
  IRMapping map;
  map.map(alloc.getResult(), buffer.getResult());
  map.map(tape.store->getOperand(0), tile);
  rewriter.clone(*tape.store, map);
  rewriter.setInsertionPoint(first);
  if (auto load = dyn_cast<enzyme::LoadOp>(tape.load))
    rewriter.replaceOpWithNewOp<enzyme::LoadOp>(old, buffer, load.getIndices(),
                                                load.getSizes(),
                                                load.getStaticSizesAttr());
  else
    rewriter.replaceOpWithNewOp<memref::LoadOp>(
        old, buffer, cast<memref::LoadOp>(tape.load).getIndices());
  if (tape.dealloc) {
    rewriter.setInsertionPoint(tape.dealloc);
    memref::DeallocOp::create(rewriter, tape.dealloc.getLoc(), buffer);
  }
}

// Match the rounded residual X - H * X. The pullback of a second dot
// often needs its transpose. Replaying immutable X should not make the
// reverse sweep repeat the first matrix multiply.
struct DotResidual {
  tt::DotOp dot;
  arith::ExtFOp extend;
  arith::SubFOp sub;
  arith::TruncFOp trunc;

  static std::optional<DotResidual> match(Operation *user, Value x,
                                          Block *body) {
    auto dot = dyn_cast<tt::DotOp>(user);
    if (!dot || dot.getB() != x || !dot->hasOneUse() ||
        user->getBlock() != body)
      return std::nullopt;
    auto sub = dyn_cast<arith::SubFOp>(*dot->user_begin());
    if (!sub || sub.getRhs() != dot || !sub->hasOneUse() ||
        sub->getBlock() != body)
      return std::nullopt;
    auto ext = sub.getLhs().getDefiningOp<arith::ExtFOp>();
    auto trunc = dyn_cast<arith::TruncFOp>(*sub->user_begin());
    if (!ext || ext.getIn() != x || !trunc || trunc.getType() != x.getType() ||
        trunc->getBlock() != body || !trunc->hasOneUse())
      return std::nullopt;
    return DotResidual{dot, ext, sub, trunc};
  }

  bool equivalent(DotResidual &other, LoopTape &tape) {
    if (dot.getC() != other.dot.getC() ||
        dot->getAttrDictionary() != other.dot->getAttrDictionary() ||
        extend->getAttrDictionary() != other.extend->getAttrDictionary() ||
        sub->getAttrDictionary() != other.sub->getAttrDictionary() ||
        trunc->getAttrDictionary() != other.trunc->getAttrDictionary())
      return false;
    // H must come from the same iteration. A mixed-precision recurrence
    // may tape H in FP32 and apply the same rounding in both sweeps.
    Value lhs = dot.getA(), rhs = other.dot.getA();
    if (auto r = rhs.getDefiningOp<arith::TruncFOp>()) {
      auto l = lhs.getDefiningOp<arith::TruncFOp>();
      if (!l || l.getType() != r.getType() ||
          l->getAttrDictionary() != r->getAttrDictionary())
        return false;
      lhs = l.getIn();
      rhs = r.getIn();
    }
    Operation *load = rhs.getDefiningOp();
    if (!isa_and_nonnull<enzyme::LoadOp, memref::LoadOp>(load))
      return false;
    auto alloc = load->getOperand(0).getDefiningOp<memref::AllocOp>();
    auto state = alloc ? LoopTape::match(alloc) : std::nullopt;
    return state && state->store->getOperand(0) == lhs &&
           state->forward == tape.forward && state->reverse == tape.reverse;
  }
};

static void saveDotResidual(PatternRewriter &rewriter, LoopTape &tape,
                            memref::AllocOp alloc) {
  auto type = dyn_cast<RankedTensorType>(alloc.getType().getElementType());
  if (!type || type.getRank() != 2 || type.getEncoding() ||
      !type.hasStaticShape() || type.getDimSize(0) < 32 ||
      type.getDimSize(1) < 16 ||
      !(type.getElementType().isF16() || type.getElementType().isBF16()))
    return;
  Value saved = tape.store->getOperand(0), loaded = tape.load->getResult(0);
  for (Operation *op : loaded.getUsers()) {
    auto rev = DotResidual::match(op, loaded, tape.reverse.getBody());
    if (!rev)
      continue;
    auto trans = dyn_cast<tt::TransOp>(*rev->trunc->user_begin());
    if (!trans || trans->getBlock() != tape.reverse.getBody() ||
        trans.getOrder() != ArrayRef<int32_t>({1, 0}))
      continue;
    // Keep replay for FP32 consumers. The extra live tile competes
    // with the registers needed by the widened product.
    if (!trans->hasOneUse() || !isa<tt::DotOp>(*trans->user_begin()))
      continue;
    for (Operation *user : saved.getUsers()) {
      auto fwd = DotResidual::match(user, saved, tape.forward.getBody());
      if (!fwd || !fwd->equivalent(*rev, tape))
        continue;
      auto use = dyn_cast<tt::DotOp>(*fwd->trunc->user_begin());
      if (!use || use.getA() != fwd->trunc ||
          use->getBlock() != tape.forward.getBody() ||
          !tape.store->isBeforeInBlock(use))
        continue;
      // Repurpose at most one input-sized tape. Write it in the layout
      // consumed by the reverse dot, with the original sizes and indices.
      rewriter.setInsertionPointAfter(use);
      IRMapping mapping;
      mapping.map(rev->trunc.getResult(), fwd->trunc.getResult());
      Value tile = rewriter.clone(*trans, mapping)->getResult(0);
      replaceTapeTile(rewriter, tape, alloc, tile, trans, tape.load);
      return;
    }
  }
}

// A centered tile can be much larger than the scalar shift used to
// construct it. Reuse scalar values that already have a private tape.
// The other tape must pair the same two sweeps at the same logical slot,
// and its reload must dominate the recipe we are about to insert.
static void mapSavedScalars(LoopTape &tape, IRMapping &available) {
  for (Operation &op : tape.forward.getBody()->without_terminator()) {
    if (!isa<memref::StoreOp, enzyme::StoreOp>(op))
      continue;
    Value value = op.getOperand(0);
    if (!value.getType().isF32() || tape.forward.isDefinedOutsideOfLoop(value))
      continue;
    auto alloc = op.getOperand(1).getDefiningOp<memref::AllocOp>();
    auto scalar = alloc ? LoopTape::match(alloc) : std::nullopt;
    if (scalar && scalar->forward == tape.forward &&
        scalar->reverse == tape.reverse && scalar->slot == tape.slot &&
        scalar->load->isBeforeInBlock(tape.load))
      available.map(value, scalar->load->getResult(0));
  }
}

// A loop can save both sides of one scalar recurrence. If forward slot i
// holds (m_i, m_{i+1}), the next reverse iteration already has m_i.
// Start at the final result and carry that value backwards. Keep a short
// history of the incoming scalars in a single warp and gather the original
// bits, including signed zeros, without changing any rescaling arithmetic.
struct PromoteScalarHistory : OpRewritePattern<memref::AllocOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(memref::AllocOp alloc,
                                PatternRewriter &b) const override {
    auto type = alloc.getType();
    if (type.getRank() != 1 || !type.hasStaticShape() ||
        !type.getElementType().isF32())
      return failure();
    int64_t n = type.getDimSize(0);
    if (n < 2 || n > 32)
      return failure();
    auto before = LoopTape::match(alloc);
    if (!before || !before->slot.getType().isInteger(32))
      return failure();
    auto forward = before->forward;
    auto previous = dyn_cast<BlockArgument>(before->store->getOperand(0));
    if (!previous || !previous.getArgNumber() ||
        previous.getOwner() != forward.getBody())
      return failure();
    unsigned index = previous.getArgNumber() - 1;
    Value updated = forward.getBody()->getTerminator()->getOperand(index);
    if (updated == previous)
      return failure();
    std::optional<LoopTape> after;
    for (Operation *op : updated.getUsers()) {
      if (!isa<memref::StoreOp, enzyme::StoreOp>(op) ||
          op->getBlock() != forward.getBody() || op->getOperand(0) != updated)
        continue;
      auto other = op->getOperand(1).getDefiningOp<memref::AllocOp>();
      if (!other || other.getType() != type)
        continue;
      auto tape = LoopTape::match(other);
      if (tape && tape->forward == forward &&
          tape->reverse == before->reverse && tape->slot == before->slot) {
        after = tape;
        break;
      }
    }
    if (!after)
      return failure();

    Location loc = alloc.getLoc();
    // Triton requires power-of-two tensor sizes. visitsAllSlots proves
    // that neither loop uses the padded lanes.
    int64_t width = llvm::PowerOf2Ceil(n);
    auto floats = RankedTensorType::get({width}, b.getF32Type());
    auto indices = RankedTensorType::get({width}, b.getI32Type());
    Value empty = arith::ConstantOp::create(b, loc, b.getZeroAttr(floats));
    Value lanes = tt::MakeRangeOp::create(b, loc, indices, 0, width);
    Value slot =
        getTapeIndex<memref::StoreOp, enzyme::StoreOp>(before->store).getIn();
    auto saved = forward.replaceWithAdditionalYields(
        b, ValueRange{empty}, false,
        [&](OpBuilder &builder, Location loc,
            ArrayRef<BlockArgument> extra) -> SmallVector<Value> {
          Value pos = tt::SplatOp::create(builder, loc, indices, slot);
          Value hit = arith::CmpIOp::create(
              builder, loc, arith::CmpIPredicate::eq, lanes, pos);
          Value old = tt::SplatOp::create(builder, loc, floats, previous);
          return {
              arith::SelectOp::create(builder, loc, hit, old, extra.front())};
        });
    Value last = (*saved)->getResult(index);
    Value history = (*saved)->getResults().back();
    auto carried = before->reverse.replaceWithAdditionalYields(
        b, ValueRange{last}, false,
        [&](OpBuilder &, Location, ArrayRef<BlockArgument>)
            -> SmallVector<Value> { return {before->load->getResult(0)}; });
    auto reverse = cast<scf::ForOp>((*carried).getOperation());
    b.setInsertionPoint(before->load);
    auto one = RankedTensorType::get({1}, b.getI32Type());
    Value i = tt::SplatOp::create(b, loc, one, before->slot);
    Value lane = tt::GatherOp::create(b, loc, history, i, 0u);
    Value old = tt::UnsplatOp::create(b, loc, lane);
    b.replaceAllUsesWith(after->load->getResult(0),
                         reverse.getRegionIterArgs().back());
    b.replaceAllUsesWith(before->load->getResult(0), old);
    after->erase(b);
    before->erase(b);
    return success();
  }
};

// Unroll a short pair of elementwise recurrences together. Addressing a
// tape by a runtime iteration would otherwise send a handful of values
// per thread through global memory. Keep the exact operations and order,
// and connect each load directly to its producer in the opposite sweep.
struct PromoteVectorHistory : OpRewritePattern<memref::AllocOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::AllocOp alloc,
                                PatternRewriter &b) const override {
    auto type = alloc.getType();
    if (type.getRank() != 1 || !type.hasStaticShape() ||
        !isa<RankedTensorType>(type.getElementType()))
      return failure();
    int64_t n = type.getDimSize(0);
    if (n < 2 || n > 16)
      return failure();
    auto first = LoopTape::match(alloc);
    if (!first)
      return failure();
    auto fwd = first->forward, rev = first->reverse;
    if (!fwd.getInductionVar().getType().isInteger(32) ||
        getConstantIntValue(fwd.getStep()) != 1 || !fwd->getAttrs().empty() ||
        !rev->getAttrs().empty())
      return failure();
    // Bound instruction growth and the total live history independently.
    // The latter counts saved vectors in both masks and floating point.
    SmallVector<LoopTape> tapes;
    DenseMap<Operation *, unsigned> accesses;
    int64_t bits = 0, ops = 0;
    for (auto loop : {fwd, rev}) {
      for (Operation &op : loop.getBody()->without_terminator()) {
        if (++ops * n > 512 || op.getNumRegions() != 0)
          return failure();
        if (accesses.contains(&op) || isMemoryEffectFree(&op))
          continue;
        auto store = dyn_cast<memref::StoreOp>(op);
        if (!store || loop != fwd)
          return failure();
        auto other = store.getMemref().getDefiningOp<memref::AllocOp>();
        auto tape = other ? LoopTape::match(other) : std::nullopt;
        if (!tape || tape->forward != fwd || tape->reverse != rev ||
            tape->store != &op)
          return failure();
        auto vec = dyn_cast<RankedTensorType>(store.getValue().getType());
        if (!vec || vec.getRank() != 1 || !vec.hasStaticShape() ||
            vec.getDimSize(0) > 1024 || !vec.getElementType().isIntOrFloat())
          return failure();
        bits += vec.getNumElements() * vec.getElementTypeBitWidth() * n;
        if (bits > 16 * 1024 * 8)
          return failure();
        accesses[&op] = tapes.size();
        accesses[tape->load] = tapes.size();
        tapes.push_back(*tape);
      }
    }
    if (!accesses.contains(first->store))
      return failure();

    SmallVector<SmallVector<Value>> history(tapes.size());
    auto expand = [&](scf::ForOp loop, bool forward) {
      b.setInsertionPoint(loop);
      SmallVector<Value> args(loop.getInitArgs());
      for (int64_t i = 0; i < n; ++i) {
        IRMapping map;
        map.map(
            loop.getInductionVar(),
            arith::ConstantIntOp::create(b, loop.getLoc(), i, 32).getResult());
        map.map(loop.getRegionIterArgs(), args);
        for (Operation &op : loop.getBody()->without_terminator()) {
          auto it = accesses.find(&op);
          if (it == accesses.end())
            b.clone(op, map);
          else if (forward)
            history[it->second].push_back(
                map.lookupOrDefault(op.getOperand(0)));
          else
            map.map(op.getResult(0), history[it->second][n - 1 - i]);
        }
        args.clear();
        for (Value v : loop.getBody()->getTerminator()->getOperands())
          args.push_back(map.lookupOrDefault(v));
      }
      b.replaceOp(loop, args);
    };
    expand(fwd, /*forward=*/true);
    expand(rev, /*forward=*/false);
    for (auto &tape : tapes)
      if (tape.dealloc)
        b.eraseOp(tape.dealloc);
    // Other allocations are dead and can be removed by the greedy driver.
    b.eraseOp(alloc);
    return success();
  }
};

struct ReplayImmutableLoad : OpRewritePattern<memref::AllocOp> {
  ReplayImmutableLoad(MLIRContext *ctx, StringRef function,
                      ArrayRef<int64_t> readonlyArgs,
                      ArrayRef<int64_t> noaliasArgs, PatternBenefit benefit,
                      bool saveResiduals)
      : OpRewritePattern(ctx, benefit), function(function),
        readonlyArgs(readonlyArgs), noaliasArgs(noaliasArgs),
        saveResiduals(saveResiduals) {}

  LogicalResult matchAndRewrite(memref::AllocOp alloc,
                                PatternRewriter &rewriter) const override {
    if (alloc.getType().getRank() == 2)
      return replayNested(rewriter, alloc);
    auto tape =
        enzyme::triton_detail::matchLoopTape(alloc, /*allowGuards=*/true);
    if (!tape)
      return failure();
    auto [store, load, dealloc, forward, reverse, slot] = *tape;
    bool guarded = store->getBlock() != forward.getBody();
    Value saved = store->getOperand(0);
    // Flattened loops can save a whole tensor of offsets and another of
    // masks even though both are pure functions of the iteration. Replay
    // the exact integer arithmetic once per corresponding reverse slot.
    // An unconditional producer never speculates a division across a guard.
    if (!guarded &&
        (isa<RankedTensorType>(saved.getType()) ||
         saved.getType().isIntOrIndex()) &&
        getElementTypeOrSelf(saved).isIntOrIndex()) {
      llvm::SetVector<Operation *> recipe;
      if (collectRecipe(saved, forward, nullptr, recipe, nullptr, {},
                        /*allowDivRem=*/true) &&
          recipe.size() <= 64) {
        IRMapping mapping;
        return replay(rewriter, alloc, *tape, mapping, recipe);
      }
    }
    // Rebuild a membership mask, or a tile centered on an invariant
    // vector of per-row shifts, from a single immutable read. In the
    // latter case replay before the exponential-cache rewrite can turn
    // the difference into a tape of exponentials.
    auto sub = saved.getDefiningOp<arith::SubFOp>();
    if (!guarded && (saved.getDefiningOp<arith::CmpFOp>() ||
                     (sub && forward.isDefinedOutsideOfLoop(sub.getRhs())))) {
      llvm::SetVector<Operation *> recipe;
      IRMapping mapping;
      unsigned loads = 0;
      auto read = [&](tt::LoadOp op) { return ++loads == 1 && replayable(op); };
      if (collectRecipe(saved, forward, nullptr, recipe, &mapping, {}, true,
                        read) &&
          loads && recipe.size() <= 32)
        return replay(rewriter, alloc, *tape, mapping, recipe);
    }

    Value tile = saved;
    tt::SplatOp center;
    // A recurrent kernel can save expand_dims(load(q[i]) * scale).
    // Trace the input tile, keeping a scalar shift separate. Replay operations
    // (including any rounding) in the same order as the primal.
    while (Operation *op = tile.getDefiningOp()) {
      if (isa<arith::MulFOp, arith::AddFOp>(op)) {
        // A unit-offset weight can be cached after adding the constant.
        // Replay the same operation at the same precision and in order.
        bool lhs = forward.isDefinedOutsideOfLoop(op->getOperand(0));
        bool rhs = forward.isDefinedOutsideOfLoop(op->getOperand(1));
        if (lhs == rhs)
          return failure();
        tile = op->getOperand(lhs ? 1 : 0);
      } else if (auto sub = dyn_cast<arith::SubFOp>(op)) {
        if (center)
          return failure();
        // A reverse prefix difference subtracts each lane from a shared
        // endpoint. Trace the load on either side, but replay the original
        // subtraction so no reassociation or sign change is needed.
        center = sub.getRhs().getDefiningOp<tt::SplatOp>();
        if (center) {
          tile = sub.getLhs();
        } else {
          center = sub.getLhs().getDefiningOp<tt::SplatOp>();
          if (!center)
            return failure();
          tile = sub.getRhs();
        }
      } else if (isa<tt::TransOp, tt::ExpandDimsOp, arith::TruncFOp,
                     arith::ExtFOp>(op)) {
        tile = op->getOperand(0);
      } else {
        break;
      }
    }
    Operation *source = tile.getDefiningOp();
    if (!source || source->getBlock() != store->getBlock())
      return failure();
    Value base;
    if (auto read = dyn_cast<tt::LoadOp>(source)) {
      if (read.getIsVolatile() || (read.getMask() && !read.getOther()))
        return failure();
      base = read.getPtr();
    } else if (auto read = dyn_cast<tt::DescriptorLoadOp>(source)) {
      auto desc = read.getDesc().getDefiningOp<tt::MakeTensorDescOp>();
      if (!desc || !forward.isDefinedOutsideOfLoop(read.getDesc()))
        return failure();
      base = desc.getBase();
    } else {
      return failure();
    }
    if (!enzyme::triton_detail::isImmutableInput(base, function, readonlyArgs,
                                                 noaliasArgs))
      return failure();
    IRMapping mapping;
    if (center && !guarded)
      mapSavedScalars(*tape, mapping);
    // A row may be centered on an independent immutable scalar load.
    // Validate this second read separately, including all aliases. The
    // recipe still has to prove its address and mask can be replayed.
    tt::LoadOp shift;
    if (center && !mapping.contains(center.getSrc()) &&
        !forward.isDefinedOutsideOfLoop(center.getSrc())) {
      shift = center.getSrc().getDefiningOp<tt::LoadOp>();
      if (shift &&
          (shift.getIsVolatile() || (shift.getMask() && !shift.getOther()) ||
           !enzyme::triton_detail::isImmutableInput(shift.getPtr(), function,
                                                    readonlyArgs, noaliasArgs)))
        return failure();
    }
    llvm::SetVector<Operation *> recipe;
    if (!collectRecipe(saved, forward, source, recipe,
                       center ? &mapping : nullptr, shift,
                       /*allowDivRem=*/!guarded))
      return failure();

    if (saveResiduals && !guarded)
      saveDotResidual(rewriter, *tape, alloc);
    return replay(rewriter, alloc, *tape, mapping, recipe);
  }

private:
  // The tape counts iterations. The primal induction variable also
  // includes the step. The matcher requires a zero lower bound.
  static void mapInduction(OpBuilder &b, Location loc, IRMapping &mapping,
                           scf::ForOp loop, Value slot) {
    if (getConstantIntValue(loop.getStep()) != 1)
      slot = arith::MulIOp::create(b, loc, slot, loop.getStep());
    mapping.map(loop.getInductionVar(), slot);
  }

  bool replayable(tt::LoadOp read) const {
    return !read.getIsVolatile() && (!read.getMask() || read.getOther()) &&
           enzyme::triton_detail::isImmutableInput(read.getPtr(), function,
                                                   readonlyArgs, noaliasArgs);
  }

  // A rectangular loop nest uses an outer row subview and an inner
  // index into that row. Both induction variables must correspond to
  // the same coordinates, including when the inner loop steps by a tile.
  LogicalResult replayNested(PatternRewriter &b, memref::AllocOp alloc) const {
    auto type = alloc.getType();
    if (!type.getLayout().isIdentity() || type.getMemorySpace())
      return failure();

    struct Use {
      memref::SubViewOp view;
      Operation *access;
      scf::ForOp outer, inner;
      Value row, col;
    };
    std::optional<Use> write, read;
    memref::DeallocOp dealloc;
    for (Operation *user : alloc->getUsers()) {
      if (!dealloc && isa<memref::DeallocOp>(user)) {
        dealloc = cast<memref::DeallocOp>(user);
        continue;
      }
      auto view = dyn_cast<memref::SubViewOp>(user);
      if (!view || !view->hasOneUse() || view.getType().getRank() != 1 ||
          view.getStaticOffsets() !=
              ArrayRef<int64_t>{ShapedType::kDynamic, 0} ||
          view.getStaticSizes() != ArrayRef<int64_t>{1, type.getDimSize(1)} ||
          view.getStaticStrides() != ArrayRef<int64_t>{1, 1})
        return failure();
      // A dynamic subview must span the same full row as the original
      // allocation. Each dynamic dimension has its own iteration count.
      if (type.isDynamicDim(1) &&
          view.getSizes().front() !=
              alloc.getDynamicSizes()[type.getDynamicDimIndex(1)])
        return failure();
      Operation *access = *view->user_begin();
      auto outer = dyn_cast<scf::ForOp>(view->getParentOp());
      auto inner = dyn_cast<scf::ForOp>(access->getParentOp());
      if (!outer || !inner || outer->getBlock() != alloc->getBlock() ||
          inner->getBlock() != outer.getBody())
        return failure();
      auto row =
          view.getOffsets().front().getDefiningOp<arith::IndexCastUIOp>();
      bool store = isa<memref::StoreOp, enzyme::StoreOp>(access);
      if (!store && !isa<memref::LoadOp, enzyme::LoadOp>(access))
        return failure();
      auto &use = store ? write : read;
      if (use || !row || access->getOperand(store ? 1 : 0) != view.getResult())
        return failure();
      auto col = store ? getTapeIndex<memref::StoreOp, enzyme::StoreOp>(access)
                       : getTapeIndex<memref::LoadOp, enzyme::LoadOp>(access);
      if (!col)
        return failure();
      use = Use{view, access, outer, inner, row.getIn(), col.getIn()};
    }
    if (!write || !read || write->outer == read->outer ||
        !write->outer->isBeforeInBlock(read->outer) ||
        (dealloc && (dealloc->getBlock() != alloc->getBlock() ||
                     !read->outer->isBeforeInBlock(dealloc))))
      return failure();
    Value saved = write->access->getOperand(0);
    if (!saved.getDefiningOp() ||
        saved.getDefiningOp()->getBlock() != write->inner.getBody())
      return failure();
    if (!saved.getDefiningOp<tt::LoadOp>() &&
        !saved.getDefiningOp<arith::SubFOp>())
      return failure();

    auto row = read->row.getDefiningOp<arith::SubIOp>();
    auto col = read->col.getDefiningOp<arith::SubIOp>();
    if (!row || !col ||
        !visitsAllSlots(alloc, write->outer, read->outer, write->row, row) ||
        !visitsAllSlots(alloc, write->inner, read->inner, write->col, col, 1))
      return failure();
    IRMapping mapping;
    // The outer IV is always available to collectRecipe. Mark the inner
    // IV available too. Its actual scaled value is built after matching.
    mapping.map(write->inner.getInductionVar(), col.getResult());
    llvm::SetVector<Operation *> recipe;
    // Replaying a gather also requires replaying its integer index.
    // Prove each dereference immutable, including intermediate addresses.
    // The store delimits the inner block and cannot produce a value.
    unsigned loads = 0;
    auto canRead = [&](tt::LoadOp op) {
      return ++loads <= 2 && replayable(op);
    };
    if (!collectRecipe(saved, write->outer, write->access, recipe, &mapping, {},
                       /*allowDivRem=*/true, canRead) ||
        !loads || (loads > 1 && recipe.size() > 48))
      return failure();
    b.setInsertionPoint(read->access);
    mapInduction(b, read->access->getLoc(), mapping, write->outer, row);
    mapInduction(b, read->access->getLoc(), mapping, write->inner, col);
    for (Operation *op : recipe)
      b.clone(*op, mapping);
    b.replaceOp(read->access, mapping.lookup(saved));
    b.eraseOp(write->access);
    b.eraseOp(read->view);
    b.eraseOp(write->view);
    if (dealloc)
      b.eraseOp(dealloc);
    b.eraseOp(alloc);
    return success();
  }

  static LogicalResult replay(PatternRewriter &rewriter, memref::AllocOp alloc,
                              LoopTape &tape, IRMapping &mapping,
                              const llvm::SetVector<Operation *> &recipe) {
    auto [store, load, dealloc, forward, reverse, slot] = tape;
    Value saved = store->getOperand(0);
    rewriter.setInsertionPoint(load);
    mapInduction(rewriter, load->getLoc(), mapping, forward, slot);
    for (Operation *op : recipe)
      rewriter.clone(*op, mapping);
    rewriter.replaceOp(load, mapping.lookupOrDefault(saved));
    rewriter.eraseOp(store);
    if (dealloc)
      rewriter.eraseOp(dealloc);

    rewriter.eraseOp(alloc);
    return success();
  }

  std::string function;
  SmallVector<int64_t> readonlyArgs, noaliasArgs;
  bool saveResiduals;
};

// A mixed-precision pullback can reload a large FP32 state just to compute
// H.to(fp16) and H.to(bf16). Save the two independently rounded tiles in
// place of H. They occupy the same four bytes per element, and each load
// can now use its consumer's layout without keeping H live in reverse.
struct SaveTruncatedState : OpRewritePattern<memref::AllocOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::AllocOp alloc,
                                PatternRewriter &rewriter) const override {
    auto tile = dyn_cast<RankedTensorType>(alloc.getType().getElementType());
    if (!tile || !tile.getElementType().isF32() || tile.getEncoding())
      return failure();
    auto tape = LoopTape::match(alloc);
    if (!tape)
      return failure();

    arith::TruncFOp fp16, bf16;
    for (Operation *user : tape->load->getUsers()) {
      auto trunc = dyn_cast<arith::TruncFOp>(user);
      if (!trunc || user->getBlock() != tape->reverse.getBody())
        return failure();
      Type elem = getElementTypeOrSelf(trunc.getType());
      if (elem.isF16() && !fp16)
        fp16 = trunc;
      else if (elem.isBF16() && !bf16)
        bf16 = trunc;
      else
        return failure();
    }
    if (!fp16 || !bf16)
      return failure();

    for (arith::TruncFOp trunc : {bf16, fp16}) {
      rewriter.setInsertionPoint(tape->store);
      IRMapping map;
      map.map(tape->load->getResult(0), tape->store->getOperand(0));
      Value rounded = rewriter.clone(*trunc, map)->getResult(0);
      // The private tape has no writes in reverse. Load each tile at its
      // first consumer, before the enclosing op for a nested use.
      Block *body = tape->reverse.getBody();
      Operation *first = body->getTerminator();
      for (Operation *user : trunc->getUsers()) {
        Operation *anchor = body->findAncestorOpInBlock(*user);
        if (anchor->isBeforeInBlock(first))
          first = anchor;
      }
      // If saving the residual leaves only a transpose, issue the state
      // read with the other tape loads to overlap it with independent dots.
      if (trunc->hasOneUse() && isa<tt::TransOp>(*trunc->user_begin()))
        first = tape->load;
      replaceTapeTile(rewriter, *tape, alloc, rounded, trunc, first);
    }
    tape->erase(rewriter);
    return success();
  }
};

} // namespace

namespace mlir::enzyme::triton_detail {
namespace tt = mlir::triton;
// The reverse slot and the specified state are the only remapped roots.
// No reverse-loop block argument (including dH) can move.
bool GradientSlice::collect(Value v) {
  if (v == tape.slot)
    return true;
  Operation *op = v.getDefiningOp();
  if (!op)
    return cast<BlockArgument>(v).getOwner() == tape.forward->getBlock();
  if (op->getBlock() == tape.forward->getBlock())
    return op->isBeforeInBlock(tape.forward);
  if (op->getBlock() != tape.reverse.getBody())
    return false;
  if (ops.contains(op))
    return true;
  if (op == state) {
    ops.insert(op);
    return true;
  }
  if (auto read = dyn_cast<tt::LoadOp>(op)) {
    if (seed || read.getIsVolatile() || (read.getMask() && !read.getOther()))
      return false;
    seed = read;
  } else if (auto reduce = dyn_cast<tt::ReduceOp>(op)) {
    if (sum || reduce.getNumOperands() != 1 ||
        !reduces<arith::AddFOp>(reduce, reduce.getOperand(0), reduce.getAxis()))
      return false;
    sum = reduce;
  } else if (op->getNumRegions() || !isPure(op)) {
    return false;
  }
  for (Value operand : op->getOperands())
    if (!collect(operand))
      return false;
  ops.insert(op);
  return true;
}

bool GradientSlice::match(tt::StoreOp store,
                          const EnzymeTritonOptPassOptions &options) {
  for (Value operand : store->getOperands())
    if (!collect(operand))
      return false;
  if (!seed || !sum || !ops.contains(state))
    return false;
  // Shared computations stay in the reverse loop. Require that the
  // reduction and the last use of the state both disappear.
  dead.insert(store);
  for (Operation *op : llvm::reverse(ops))
    if (llvm::all_of(op->getUsers(),
                     [&](Operation *u) { return dead.contains(u); }))
      dead.insert(op);
  if (!dead.contains(state) || !dead.contains(sum))
    return false;
  auto gradient = [&](Value ptr) -> BlockArgument {
    auto arg = kernelArgument(ptr, options.function);
    if (!arg || !llvm::is_contained(options.gradientArgs, arg.getArgNumber()))
      return {};
    return arg;
  };

  auto unique = [&](tt::StoreOp store, BlockArgument arg) {
    return enzyme::isInjectiveTritonStore(store, arg, options.gradientGrid,
                                          options.gradientConstants);
  };
  auto target = gradient(store.getPtr());
  if (!target ||
      findInvalidUse(target, [&](Operation *op) { return op == store; }))
    return false;

  if (!unique(store, target))
    return false;

  // The reverse sweep may consume the seed. A single matching clear
  // is safe only when no other iteration can already have cleared it.
  auto input = gradient(seed.getPtr());
  if (!input ||
      findInvalidUse(input,
                     [&](Operation *op) {
                       if (op == seed)
                         return true;
                       auto write = dyn_cast<tt::StoreOp>(op);
                       if (clear || !write ||
                           write->getBlock() != seed->getBlock() ||
                           !seed->isBeforeInBlock(write) ||
                           write.getPtr() != seed.getPtr() ||
                           write.getMask() != seed.getMask() ||
                           !matchPattern(write.getValue(), m_PosZeroFloat()))
                         return false;
                       clear = write;
                       return true;
                     }) ||
      (clear && !unique(clear, input)))
    return false;

  return true;
}

void GradientSlice::moveStore(PatternRewriter &rewriter, tt::StoreOp store,
                              Value forwardValue, bool reread) {
  IRMapping map;
  map.map(tape.slot, tape.forward.getInductionVar());
  map.map(state->getResult(0), forwardValue);
  rewriter.setInsertionPoint(state == tape.load
                                 ? tape.store
                                 : tape.forward.getBody()->getTerminator());
  for (Operation *op : ops)
    if (op != state)
      rewriter.clone(*op, map);
  rewriter.clone(*store, map);
  if (clear || reread) {
    // The cloned load and the consuming store can use different lanes.
    rewriter.setInsertionPoint(tape.reverse);
    gpu::BarrierOp::create(rewriter, seed.getLoc());
  }
  rewriter.eraseOp(store);
  for (Operation *op : llvm::reverse(ops))
    if (op != state && dead.contains(op) && op->use_empty())
      rewriter.eraseOp(op);
}
} // namespace mlir::enzyme::triton_detail

namespace {
// In a combined pullback the primal sweep can already compute some
// gradients. For example, dQ[i] = sum(H[i] * dO[i]) needs the current
// state and an output seed, but neither dH nor any later iteration.
// Move the complete store only when this eliminates the state tape.
struct MoveGradientToForward : OpRewritePattern<memref::AllocOp> {
  MoveGradientToForward(MLIRContext *ctx,
                        const enzyme::EnzymeTritonOptPassOptions &options)
      : OpRewritePattern(ctx), options(options) {}

  LogicalResult matchAndRewrite(memref::AllocOp alloc,
                                PatternRewriter &rewriter) const override {
    auto state = dyn_cast<RankedTensorType>(alloc.getType().getElementType());
    if (!state || !state.hasStaticShape() || state.getRank() < 2)
      return failure();
    auto tape = LoopTape::match(alloc);
    if (!tape || getConstantIntValue(tape->forward.getStep()) != 1 ||
        !isa<tt::FuncOp>(alloc->getParentOp()))
      return failure();

    for (auto store : tape->reverse.getBody()->getOps<tt::StoreOp>()) {
      GradientSlice slice{*tape, tape->load};
      if (!slice.match(store, options))
        continue;
      slice.moveStore(rewriter, store, tape->store->getOperand(0));
      tape->erase(rewriter);
      return success();
    }
    return failure();
  }

private:
  const enzyme::EnzymeTritonOptPassOptions &options;
};

using StableSigmoidOp = enzymexla::triton_ext::StableSigmoidOp;
using LogSoftmaxOp = enzymexla::triton_ext::LogSoftmaxOp;

// z - broadcast(log(sum(exp(z)))). Only the normalized result may escape.
// In particular a separate use of exp(z) still needs the shift derivative.
static arith::SubFOp matchLogSoftmax(arith::SubFOp centered, unsigned axis,
                                     bool &base2) {
  auto type = dyn_cast<RankedTensorType>(centered.getType());
  if (!type ||
      (!type.getElementType().isF32() && !type.getElementType().isF64()) ||
      type.getEncoding() || !type.hasStaticShape() ||
      !llvm::hasNItems(centered->getUses(), 2))
    return {};
  arith::SubFOp normalized;
  for (Operation *user : centered->getUsers())
    if (auto sub = dyn_cast<arith::SubFOp>(user))
      normalized = sub;
  if (!normalized || normalized.getRoundingmode() ||
      normalized.getLhs() != centered.getResult())
    return {};
  unsigned dim;
  Value log = unbroadcast(normalized.getRhs(), dim, /*exclusive=*/true);
  if (!log || !log.hasOneUse() || dim != axis)
    return {};
  auto *logOp = log.getDefiningOp();
  if (!isa_and_nonnull<math::LogOp, math::Log2Op>(logOp))
    return {};
  base2 = isa<math::Log2Op>(logOp);
  auto sum = logOp->getOperand(0).getDefiningOp<tt::ReduceOp>();
  if (!sum || !sum->hasOneUse() || sum.getNumOperands() != 1)
    return {};
  Value exp = sum.getOperand(0);
  Operation *expOp = exp.getDefiningOp();
  if (!expOp || !exp.hasOneUse() ||
      !(base2 ? isa<math::Exp2Op>(expOp) : isa<math::ExpOp>(expOp)) ||
      expOp->getOperand(0) != centered.getResult() ||
      !reduces<arith::AddFOp>(sum, exp, axis) ||
      cast<arith::AddFOp>(sum.getRegion().front().front()).getRoundingmode())
    return {};
  return normalized;
}

// A difference of two probability rows has zero sum. Scaling the row
// by one scalar, or changing its sign, preserves that property. Elide
// the normalization correction only at a matching projection. A separate
// use of the reduction can still observe the floating-point residual.
struct FoldZeroSumProjection : OpRewritePattern<arith::SubFOp> {
  using OpRewritePattern::OpRewritePattern;

  // Require stable natural log-softmax over the complete row. A masked
  // scalar seed must cover all of the support of both probability rows.
  static bool isProbability(Value value, Value mask) {
    auto exp = value.getDefiningOp<math::ExpOp>();
    if (!exp)
      return false;
    auto logP = exp.getOperand().getDefiningOp<arith::SubFOp>();
    if (!logP)
      return false;
    auto centered = logP.getLhs().getDefiningOp<arith::SubFOp>();
    bool base2;
    if (!centered || centered.getRoundingmode() ||
        matchLogSoftmax(centered, 0, base2) != logP || base2)
      return false;
    auto max = centered.getRhs().getDefiningOp<tt::SplatOp>();
    Value logits = centered.getLhs();
    if (!max || !reduces<arith::MaxNumFOp>(
                    max.getSrc().getDefiningOp<tt::ReduceOp>(), logits, 0))
      return false;
    if (!mask)
      return true;
    if (auto ext = logits.getDefiningOp<arith::ExtFOp>())
      logits = ext.getIn();
    auto load = logits.getDefiningOp<tt::LoadOp>();
    return load && load.getMask() == mask && load.getOther() &&
           matchPattern(load.getOther(), m_NegInfFloat());
  }

  // The adjoint may rematerialize exp(logP) before common subexpression
  // elimination has run. Compare the underlying normalized values.
  static bool sameProbability(Value a, Value b) {
    auto x = a.getDefiningOp<math::ExpOp>();
    auto y = b.getDefiningOp<math::ExpOp>();
    return x && y && x.getOperand() == y.getOperand() &&
           x.getFastmath() == y.getFastmath();
  }

  LogicalResult matchAndRewrite(arith::SubFOp project,
                                PatternRewriter &b) const override {
    auto type = dyn_cast<RankedTensorType>(project.getType());
    if (!type || type.getRank() != 1 || project.getRoundingmode())
      return failure();
    auto correction = project.getRhs().getDefiningOp<arith::MulFOp>();
    if (!correction || correction.getRoundingmode())
      return failure();
    auto broadcast = correction.getRhs().getDefiningOp<tt::SplatOp>();
    if (!broadcast)
      return failure();
    Value seed = project.getLhs();
    auto sum = broadcast.getSrc().getDefiningOp<tt::ReduceOp>();
    if (!reduces<arith::AddFOp>(sum, seed, 0) ||
        cast<arith::AddFOp>(sum.getRegion().front().front()).getRoundingmode())
      return failure();

    auto fast = arith::FastMathFlags::fast;
    Value scaled = seed;
    if (auto neg = seed.getDefiningOp<arith::SubFOp>()) {
      if (neg.getRoundingmode() || neg.getFastmath() != fast ||
          !matchPattern(neg.getLhs(), m_PosZeroFloat()))
        return failure();
      scaled = neg.getRhs();
    }
    auto mul = scaled.getDefiningOp<arith::MulFOp>();
    if (!mul || mul.getRoundingmode() || mul.getFastmath() != fast)
      return failure();
    auto diff = mul.getRhs().getDefiningOp<arith::SubFOp>();
    if (!diff || diff.getRoundingmode() ||
        (!sameProbability(correction.getLhs(), diff.getLhs()) &&
         !sameProbability(correction.getLhs(), diff.getRhs())))
      return failure();
    Value scalar = mul.getLhs(), mask;
    if (auto select = scalar.getDefiningOp<arith::SelectOp>()) {
      if (!matchPattern(select.getFalseValue(), m_PosZeroFloat()))
        return failure();
      mask = select.getCondition();
      scalar = select.getTrueValue();
    }
    if (!scalar.getDefiningOp<tt::SplatOp>() ||
        !isProbability(diff.getLhs(), mask) ||
        !isProbability(diff.getRhs(), mask))
      return failure();
    b.replaceOp(project, seed);
    return success();
  }
};

static bool matchesSoftmax(arith::SubFOp centered, unsigned axis) {
  if (!centered->hasOneUse())
    return false;
  auto exp = dyn_cast<math::ExpOp>(*centered->getUsers().begin());
  if (!exp || !llvm::hasNItems(exp->getUses(), 2))
    return false;
  arith::DivFOp divide;
  for (Operation *user : exp->getUsers())
    if (auto div = dyn_cast<arith::DivFOp>(user))
      divide = div;
  if (!divide || divide.getLhs() != exp.getResult())
    return false;
  unsigned dim;
  Value total = unbroadcast(divide.getRhs(), dim, /*exclusive=*/true);
  return total && total.hasOneUse() && dim == axis &&
         reduces<arith::AddFOp>(total.getDefiningOp<tt::ReduceOp>(), exp, axis);
}

// On finite rows the two paths through m in log(sum(exp(x - m))) + m
// cancel. The same holds for (target - m) - log(sum(exp(x - m))).
// Detach all cancelling uses together. Other uses of the maximum (even
// in the same iteration) must retain their own derivatives.
struct LogSumExp {
  struct Normalization {
    Value maximum, empty, peak, terms;
    Value previous;
    arith::MulFOp carry;
    unsigned factor;
  };

  static std::optional<Normalization>
  matchNormalization(Value maximum, Value total, Value empty, Value sentinel) {
    // In the online form, l' = l * exp(m - m') + sum(exp(x - m')).
    // Consequently exp(m') * l' is invariant to every normalization
    // shift. This argument requires (-inf, 0) initialization and the
    // running sum must not escape the recurrence.
    Value prevMax, prevSum;
    if (auto loop = maximum.getDefiningOp<scf::ForOp>()) {
      // Other loop-carried values may include independent normalizations.
      // Bind this pair through the operands of the final log-sum-exp.
      if (total.getDefiningOp() != loop.getOperation() || total == maximum ||
          !total.hasOneUse())
        return std::nullopt;
      unsigned mi = cast<OpResult>(maximum).getResultNumber();
      unsigned si = cast<OpResult>(total).getResultNumber();
      if (!matchPattern(loop.getInitArgs()[mi], m_NegInfFloat()) ||
          !matchPattern(loop.getInitArgs()[si], m_PosZeroFloat()))
        return std::nullopt;
      prevMax = loop.getRegionIterArgs()[mi];
      prevSum = loop.getRegionIterArgs()[si];
      if (!prevSum.hasOneUse())
        return std::nullopt;
      auto *yield = loop.getBody()->getTerminator();
      maximum = yield->getOperand(mi);
      total = yield->getOperand(si);
    }
    if (!prevMax && !empty) {
      auto merge = maximum.getDefiningOp<arith::MaxNumFOp>();
      if (!merge)
        return Normalization{maximum, {}, maximum, total, {}, {}, 0};
      // After inlining a one-tile loop, the running maximum and the
      // multiplier of the carry must still be the initial -inf and +0.
      prevMax = matchPattern(merge.getLhs(), m_NegInfFloat()) ? merge.getLhs()
                                                              : merge.getRhs();
      if (!matchPattern(prevMax, m_NegInfFloat()))
        return std::nullopt;
    }
    auto den = total.getDefiningOp<arith::SelectOp>();
    if (empty) {
      if (!den || !den->hasOneUse())
        return std::nullopt;
      if (prevMax) {
        auto guard = den.getCondition().getDefiningOp<arith::CmpFOp>();
        if (!guard || guard.getPredicate() != arith::CmpFPredicate::OEQ ||
            !((guard.getLhs() == maximum && guard.getRhs() == sentinel) ||
              (guard.getRhs() == maximum && guard.getLhs() == sentinel)))
          return std::nullopt;
        empty = guard.getResult();
      } else if (den.getCondition() != empty) {
        return std::nullopt;
      }
    } else if (!prevMax || den) {
      // Only the unguarded online recurrence uses the sum directly.
      return std::nullopt;
    }

    Value sumValue = den ? den.getFalseValue() : total, peak = maximum;
    arith::MulFOp carry;
    unsigned factor = 0;
    if (!den || matchPattern(den.getTrueValue(), m_PosZeroFloat())) {
      // Also recognize a single, already inlined first tile.
      if (!prevMax) {
        prevMax = sentinel;
        prevSum = den.getTrueValue();
      }
      auto merge = maximum.getDefiningOp<arith::MaxNumFOp>();
      auto combine = sumValue.getDefiningOp<arith::AddFOp>();
      if (!merge || !combine || !combine->hasOneUse() ||
          combine.getRoundingmode())
        return std::nullopt;
      unsigned k = merge.getLhs() == prevMax ? 0 : 1;
      if (merge.getOperand(k) != prevMax)
        return std::nullopt;
      peak = merge.getOperand(1 - k);
      unsigned c = combine.getLhs().getDefiningOp<arith::MulFOp>() ? 0 : 1;
      carry = combine.getOperand(c).getDefiningOp<arith::MulFOp>();
      if (!carry || !carry->hasOneUse() || carry.getRoundingmode())
        return std::nullopt;
      if (!prevSum) {
        prevSum = matchPattern(carry.getLhs(), m_PosZeroFloat())
                      ? carry.getLhs()
                      : carry.getRhs();
        if (!matchPattern(prevSum, m_PosZeroFloat()))
          return std::nullopt;
      }
      factor = carry.getLhs() == prevSum ? 1 : 0;
      if (carry.getOperand(1 - factor) != prevSum)
        return std::nullopt;
      sumValue = combine.getOperand(1 - c);
    } else if (prevMax || !matchPattern(den.getTrueValue(), m_OneFloat())) {
      return std::nullopt;
    }
    return Normalization{maximum, empty, peak,  sumValue,
                         prevMax, carry, factor};
  }

  static LogicalResult detach(PatternRewriter &rewriter, Value active,
                              Value maximum, Value empty = {},
                              Value sentinel = {}) {
    Operation *outerShift;
    unsigned m;
    Operation *log;
    if (auto add = active.getDefiningOp<arith::AddFOp>()) {
      m = add.getLhs() == maximum ? 0 : 1;
      if (add.getRoundingmode() || add.getOperand(m) != maximum)
        return failure();
      outerShift = add;
      log = add.getOperand(1 - m).getDefiningOp();
    } else if (auto sub = active.getDefiningOp<arith::SubFOp>()) {
      auto target = sub.getLhs().getDefiningOp<arith::SubFOp>();
      if (!target || !target->hasOneUse() || target.getRhs() != maximum ||
          target.getRoundingmode() || sub.getRoundingmode())
        return failure();
      outerShift = target;
      m = 1;
      log = sub.getRhs().getDefiningOp();
    } else {
      return failure();
    }
    if (!isa_and_nonnull<math::LogOp, math::Log2Op>(log))
      return failure();

    // Several selected log probabilities may share a single scalar
    // log(sum(exp(x - m))). Every score must use the same m and its
    // shifted numerator must not escape. A write-only primal store can
    // also consume the shifted log without observing its derivative.
    SmallVector<arith::SubFOp> targets;
    if (!log->hasOneUse()) {
      if (empty || (!maximum.getType().isF32() && !maximum.getType().isF64()) ||
          !maximum.getDefiningOp<tt::ReduceOp>() ||
          !active.getDefiningOp<arith::SubFOp>())
        return failure();
      for (OpOperand &use : log->getResult(0).getUses()) {
        if (enzyme::triton_detail::primalStore(use.getOwner(), use.get()))
          continue;
        auto score = dyn_cast<arith::SubFOp>(use.getOwner());
        if (!score || use.getOperandNumber() != 1 || score.getRoundingmode())
          return failure();
        auto target = score.getLhs().getDefiningOp<arith::SubFOp>();
        if (!target || !target->hasOneUse() || target.getRhs() != maximum ||
            target.getRoundingmode())
          return failure();
        if (target != outerShift)
          targets.push_back(target);
      }
    }
    auto norm =
        matchNormalization(maximum, log->getOperand(0), empty, sentinel);
    if (!norm)
      return failure();
    auto sum = norm->terms.getDefiningOp<tt::ReduceOp>();
    if (!sum || !sum->hasOneUse() || sum.getNumOperands() != 1)
      return failure();
    unsigned axis = sum.getAxis();
    auto *exp = sum.getOperand(0).getDefiningOp();
    if (!exp || !exp->hasOneUse() ||
        !(isa<math::LogOp>(log) ? isa<math::ExpOp>(exp)
                                : isa<math::Exp2Op>(exp)) ||
        !reduces<arith::AddFOp>(sum, exp->getResult(0), axis) ||
        cast<arith::AddFOp>(sum.getRegion().front().front()).getRoundingmode())
      return failure();
    auto centered = exp->getOperand(0).getDefiningOp<arith::SubFOp>();
    if (!centered || !centered->hasOneUse() || centered.getRoundingmode() ||
        !reduces<arith::MaxNumFOp>(norm->peak.getDefiningOp<tt::ReduceOp>(),
                                   centered.getLhs(), axis))
      return failure();
    unsigned dim;
    Value shift = unbroadcast(centered.getRhs(), dim, /*exclusive=*/false);
    if (!shift || dim != axis)
      return failure();
    if (norm->empty) {
      auto safe = shift.getDefiningOp<arith::SelectOp>();
      if (!safe || safe.getCondition() != norm->empty ||
          safe.getFalseValue() != norm->maximum ||
          !matchPattern(safe.getTrueValue(), m_PosZeroFloat()))
        return failure();
    } else if (shift != norm->maximum) {
      return failure();
    }

    if (norm->carry) {
      auto *rescale = norm->carry.getOperand(norm->factor).getDefiningOp();
      if (!rescale || rescale->getName() != exp->getName())
        return failure();
      auto diff = rescale->getOperand(0).getDefiningOp<arith::SubFOp>();
      if (!diff || diff.getRoundingmode() || diff.getLhs() != norm->previous ||
          diff.getRhs() != shift)
        return failure();
    }

    // A separate use of the maximum or its safe value still needs its AD.
    auto stop = [&](Operation *op, unsigned operand) {
      rewriter.setInsertionPoint(op);
      Value v = op->getOperand(operand);
      Value detached = enzyme::IgnoreDerivativesOp::create(
          rewriter, op->getLoc(), v.getType(), v);
      rewriter.modifyOpInPlace(op, [&] { op->setOperand(operand, detached); });
    };
    if (norm->carry)
      stop(norm->carry, norm->factor);
    stop(centered, 1);
    stop(outerShift, m);
    for (auto target : targets)
      stop(target, 1);
    return success();
  }
};

// A small log-sum-exp can be expressed entirely with elementwise
// operations. Require the tree of additions to mirror the maxima, with
// one centered exponential per input. This also covers unreachable
// states whose -inf maximum is replaced by zero before subtraction.
struct DetachElementwiseLogSumExp : OpRewritePattern<arith::AddFOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::AddFOp add,
                                PatternRewriter &rewriter) const override {
    Type elem = getElementTypeOrSelf(add.getType());
    if ((!elem.isF32() && !elem.isF64()) || add.getRoundingmode())
      return failure();
    unsigned m =
        isa_and_nonnull<math::LogOp, math::Log2Op>(add.getLhs().getDefiningOp())
            ? 1
            : 0;
    auto *log = add.getOperand(1 - m).getDefiningOp();
    if (!isa_and_nonnull<math::LogOp, math::Log2Op>(log) || !log->hasOneUse())
      return failure();
    Value shift = add.getOperand(m);
    Value peak = shift;
    if (auto safe = shift.getDefiningOp<arith::SelectOp>()) {
      peak = safe.getFalseValue();
      auto cmp = safe.getCondition().getDefiningOp<arith::CmpFOp>();
      if (!matchPattern(safe.getTrueValue(), m_PosZeroFloat()) || !cmp ||
          cmp.getPredicate() != arith::CmpFPredicate::OEQ ||
          cmp.getLhs() != peak || !matchPattern(cmp.getRhs(), m_NegInfFloat()))
        return failure();
    }
    if (!peak.getDefiningOp<arith::MaxNumFOp>())
      return failure();

    SmallVector<std::pair<Value, Value>> work{{peak, log->getOperand(0)}};
    SmallVector<arith::SubFOp> terms;
    while (!work.empty()) {
      auto [input, sum] = work.pop_back_val();
      if (!sum.hasOneUse())
        return failure();
      if (auto part = sum.getDefiningOp<arith::AddFOp>()) {
        auto maximum = input.getDefiningOp<arith::MaxNumFOp>();
        if (!maximum || part.getRoundingmode())
          return failure();
        work.emplace_back(maximum.getLhs(), part.getLhs());
        work.emplace_back(maximum.getRhs(), part.getRhs());
        continue;
      }
      auto *exp = sum.getDefiningOp();
      if (!(isa<math::LogOp>(log) ? isa_and_nonnull<math::ExpOp>(exp)
                                  : isa_and_nonnull<math::Exp2Op>(exp)))
        return failure();
      auto sub = exp->getOperand(0).getDefiningOp<arith::SubFOp>();
      if (!sub || !sub->hasOneUse() || sub.getRoundingmode() ||
          sub.getLhs() != input || sub.getRhs() != shift)
        return failure();
      terms.push_back(sub);
    }
    if (terms.size() < 2)
      return failure();
    // Keep the derivative on any separate use of the maximum.
    rewriter.setInsertionPointAfter(shift.getDefiningOp());
    Value detached = enzyme::IgnoreDerivativesOp::create(
        rewriter, add.getLoc(), shift.getType(), shift);
    for (auto term : terms)
      rewriter.modifyOpInPlace(term, [&] { term.setOperand(1, detached); });
    rewriter.modifyOpInPlace(add, [&] { add.setOperand(m, detached); });
    return success();
  }
};

// A local log-sum-exp can feed a larger recurrence. Each finite row
// normalizes independently, even if the input logits also escape.
struct DetachLocalLogSumExp : OpRewritePattern<arith::AddFOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::AddFOp add,
                                PatternRewriter &rewriter) const override {
    if (!getElementTypeOrSelf(add.getType()).isF32())
      return failure();
    for (Value peak : add->getOperands())
      if (peak.getDefiningOp<tt::ReduceOp>() ||
          peak.getDefiningOp<arith::MaxNumFOp>())
        return LogSumExp::detach(rewriter, add.getResult(), peak);
    return failure();
  }
};

struct DetachSelectedLogProbs : OpRewritePattern<arith::SubFOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::SubFOp score,
                                PatternRewriter &rewriter) const override {
    auto target = score.getLhs().getDefiningOp<arith::SubFOp>();
    if (!target || (!score.getType().isF32() && !score.getType().isF64()) ||
        !target.getRhs().getDefiningOp<tt::ReduceOp>())
      return failure();
    return LogSumExp::detach(rewriter, score.getResult(), target.getRhs());
  }
};

// Empty partitions take the constant -inf arm.
struct DetachGuardedLogSumExp : OpRewritePattern<arith::SelectOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::SelectOp result,
                                PatternRewriter &rewriter) const override {
    if (!result.getType().isF32() || !result.getFalseValue().hasOneUse() ||
        !matchPattern(result.getTrueValue(), m_NegInfFloat()))
      return failure();
    Value empty = result.getCondition();
    auto cond = empty.getDefiningOp<arith::CmpFOp>();
    if (!cond || cond.getPredicate() != arith::CmpFPredicate::OEQ)
      return failure();
    Value maximum = cond.getLhs(), sentinel = cond.getRhs();
    if (maximum == result.getTrueValue())
      std::swap(maximum, sentinel);
    if (sentinel != result.getTrueValue())
      return failure();

    return LogSumExp::detach(rewriter, result.getFalseValue(), maximum, empty,
                             sentinel);
  }
};

// A vector of independent rows can omit the empty-row guards when the
// first tile has a finite value in every row. Match the log's only user,
// leaving a separate use of the final maximum active.
struct DetachOnlineLogSumExp : OpRewritePattern<scf::ForOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::ForOp loop,
                                PatternRewriter &rewriter) const override {
    bool changed = false;
    for (Value total : loop.getResults()) {
      auto type = dyn_cast<RankedTensorType>(total.getType());
      if (!type || type.getRank() != 1 || !type.getElementType().isF32() ||
          !total.hasOneUse())
        continue;
      Operation *log = *total.getUsers().begin();
      if (!isa<math::LogOp, math::Log2Op>(log) || !log->hasOneUse())
        continue;
      Operation *user = *log->user_begin();
      Value peak;
      if (auto add = dyn_cast<arith::AddFOp>(user)) {
        peak = add.getLhs() == log->getResult(0) ? add.getRhs() : add.getLhs();
      } else if (auto sub = dyn_cast<arith::SubFOp>(user)) {
        if (auto target = sub.getLhs().getDefiningOp<arith::SubFOp>())
          peak = target.getRhs();
      }
      if (peak && peak.getDefiningOp() == loop.getOperation())
        changed |= succeeded(LogSumExp::detach(rewriter, user->getResult(0),
                                                peak));
    }
    return success(changed);
  }
};

// Both select(p, 1, z) / d and select(p, 1 / d, z / d) occur before AD.
// Require the same sign test, bounded exponential and denominator throughout.
static bool plainDivision(arith::DivFOp div) {
  return div && div.getFastmath() == arith::FastMathFlags::none &&
         !div.getRoundingmode();
}

static LogicalResult recognizeStableSigmoid(PatternRewriter &b, Operation *root,
                                            Value predicate, Value one, Value z,
                                            Value denominator) {
  auto type = dyn_cast<RankedTensorType>(z.getType());
  auto den = denominator.getDefiningOp<arith::AddFOp>();
  if (!type || type.getEncoding() || !type.hasStaticShape() ||
      !(type.getElementType().isF32() || type.getElementType().isF64()) ||
      !den || den.getFastmath() != arith::FastMathFlags::none ||
      den.getRoundingmode() || !matchPattern(one, m_OneFloat()) ||
      den.getLhs() != z || den.getRhs() != one)
    return failure();
  auto exp = z.getDefiningOp<math::ExpOp>();
  auto sign = predicate.getDefiningOp<arith::CmpFOp>();
  if (!exp || exp.getFastmath() != arith::FastMathFlags::none || !sign ||
      sign.getFastmath() != arith::FastMathFlags::none ||
      sign.getPredicate() != arith::CmpFPredicate::OGE ||
      !matchPattern(sign.getRhs(), m_PosZeroFloat()))
    return failure();
  auto which = exp.getOperand().getDefiningOp<arith::SelectOp>();
  if (!which || which.getCondition() != predicate ||
      which.getFalseValue() != sign.getLhs())
    return failure();
  auto neg = which.getTrueValue().getDefiningOp<arith::NegFOp>();
  if (!neg || neg.getOperand() != sign.getLhs() ||
      neg.getFastmath() != arith::FastMathFlags::none)
    return failure();
  b.replaceOpWithNewOp<StableSigmoidOp>(root, sign.getLhs());
  return success();
}

// tl.sigmoid lowers to 1 / (1 + exp(-x)). At large negative x the
// exponential overflows and the chain rule evaluates 0 * inf. Under the
// same numerical opt-in as other normalizations, bound the exponential
// before AD. Require the exact unary expression, with no other users of
// the unbounded exponential or denominator that would need a second exp.
struct RecognizeSigmoid : OpRewritePattern<arith::DivFOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::DivFOp div,
                                PatternRewriter &b) const override {
    auto type = dyn_cast<RankedTensorType>(div.getType());
    auto den = div.getRhs().getDefiningOp<arith::AddFOp>();
    if (!type || type.getEncoding() || !type.hasStaticShape() ||
        !(type.getElementType().isF32() || type.getElementType().isF64()) ||
        !plainDivision(div) || !matchPattern(div.getLhs(), m_OneFloat()) ||
        !den || !den->hasOneUse() || den.getRoundingmode() ||
        den.getFastmath() != arith::FastMathFlags::none)
      return failure();
    Value z = den.getLhs(), one = den.getRhs();
    if (!matchPattern(one, m_OneFloat()))
      std::swap(z, one);
    if (!matchPattern(one, m_OneFloat()) || !z.hasOneUse())
      return failure();
    auto exp = z.getDefiningOp<math::ExpOp>();
    if (!exp || exp.getFastmath() != arith::FastMathFlags::none)
      return failure();
    auto neg = exp.getOperand().getDefiningOp<arith::NegFOp>();
    if (!neg || neg.getFastmath() != arith::FastMathFlags::none)
      return failure();
    b.replaceOpWithNewOp<StableSigmoidOp>(div, neg.getOperand());
    return success();
  }
};

struct RecognizeStableSigmoid : OpRewritePattern<arith::DivFOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::DivFOp div,
                                PatternRewriter &b) const override {
    auto num = div.getLhs().getDefiningOp<arith::SelectOp>();
    if (!num || !plainDivision(div))
      return failure();
    return recognizeStableSigmoid(b, div, num.getCondition(),
                                  num.getTrueValue(), num.getFalseValue(),
                                  div.getRhs());
  }
};

struct RecognizeSelectedSigmoid : OpRewritePattern<arith::SelectOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::SelectOp sel,
                                PatternRewriter &b) const override {
    auto pos = sel.getTrueValue().getDefiningOp<arith::DivFOp>();
    auto neg = sel.getFalseValue().getDefiningOp<arith::DivFOp>();
    if (!plainDivision(pos) || !plainDivision(neg) ||
        pos.getRhs() != neg.getRhs() || !pos->hasOneUse() || !neg->hasOneUse())
      return failure();
    return recognizeStableSigmoid(b, sel, sel.getCondition(), pos.getLhs(),
                                  neg.getLhs(), pos.getRhs());
  }
};

struct ExpandStableSigmoid : OpRewritePattern<StableSigmoidOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(StableSigmoidOp op,
                                PatternRewriter &b) const override {
    Location loc = op.getLoc();
    Value x = op.getInput();
    Value zero = arith::ConstantOp::create(b, loc, b.getZeroAttr(x.getType()));
    Value one = arith::ConstantOp::create(b, loc, b.getOneAttr(x.getType()));
    Value sign =
        arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OGE, x, zero);
    // exp(+0) == exp(-0). Keep the primal and derivative expressions
    // identical so a gate which needs both evaluates the exponential once.
    Value magnitude = math::AbsFOp::create(b, loc, x);
    Value exponent = arith::NegFOp::create(b, loc, magnitude);
    Value z = math::ExpOp::create(b, loc, exponent);
    Value num = arith::SelectOp::create(b, loc, sign, one, z);
    Value den = arith::AddFOp::create(b, loc, z, one);
    if (op.getType().getElementType().isF64()) {
      // The slope already computes 1 / (1 + z). Share that FP64 divide
      // with the primal. The denominator lies in [1, 2] for finite x.
      Value reciprocal = arith::DivFOp::create(b, loc, one, den);
      b.replaceOpWithNewOp<arith::MulFOp>(op, num, reciprocal);
    } else {
      b.replaceOpWithNewOp<arith::DivFOp>(op, num, den);
    }
    return success();
  }
};

struct DetachSoftmaxShift : OpRewritePattern<arith::SubFOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::SubFOp centered,
                                PatternRewriter &rewriter) const override {
    unsigned axis;
    Value shift = centered.getRhs();
    Value max = unbroadcast(shift, axis, /*exclusive=*/false);
    if (!max || !reduces<arith::MaxNumFOp>(max.getDefiningOp<tt::ReduceOp>(),
                                           centered.getLhs(), axis))
      return failure();
    bool base2;
    auto logSoftmax = matchLogSoftmax(centered, axis, base2);
    if (!logSoftmax && !matchesSoftmax(centered, axis))
      return failure();

    // Detach only this use. A separately returned maximum still needs its AD.
    Value detached = enzyme::IgnoreDerivativesOp::create(
        rewriter, centered.getLoc(), shift.getType(), shift);
    rewriter.modifyOpInPlace(
        centered, [&] { centered.getRhsMutable().assign(detached); });
    if (logSoftmax) {
      rewriter.setInsertionPoint(logSoftmax);
      rewriter.replaceOpWithNewOp<LogSoftmaxOp>(
          logSoftmax, centered.getResult(), axis, base2);
    }
    return success();
  }
};

// The derivative has been formed. Restore the primal TTIR inside the same
// loop so the forward sweep retains its original normalization order.
struct ExpandLogSoftmax : OpRewritePattern<LogSoftmaxOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(LogSoftmaxOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value x = op.getInput();
    Value exp;
    if (op.getBase2())
      exp = math::Exp2Op::create(rewriter, loc, x);
    else
      exp = math::ExpOp::create(rewriter, loc, x);
    Value total = enzyme::triton_detail::sum(rewriter, loc, exp, op.getAxis());
    Value log;
    if (op.getBase2())
      log = math::Log2Op::create(rewriter, loc, total);
    else
      log = math::LogOp::create(rewriter, loc, total);
    Value expanded = enzyme::triton_detail::expandReduction(
        rewriter, loc, log, op.getInput().getType(), op.getAxis());
    rewriter.replaceOpWithNewOp<arith::SubFOp>(op, x, expanded);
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
  patterns.add<DetachSoftmaxShift, DetachLocalLogSumExp,
               DetachElementwiseLogSumExp, DetachSelectedLogProbs,
               DetachGuardedLogSumExp, DetachOnlineLogSumExp, RecognizeSigmoid,
               RecognizeStableSigmoid, RecognizeSelectedSigmoid>(
      patterns.getContext(), benefit);
}
void addStoreZeroedGradient(RewritePatternSet &patterns, StringRef function,
                            ArrayRef<int64_t> zeroedArgs,
                            ArrayRef<int64_t> widthArgs, int64_t rowWidth,
                            int64_t columnTiles, bool fp32AtomicFtz,
                            bool cudaAtomicAdd, PatternBenefit benefit) {
  if (!zeroedArgs.empty() && columnTiles == 1)
    addUnitGridAxis(patterns, function, tt::ProgramIDDim::Y, benefit);
  patterns.add<RemoveTritonAtomics>(patterns.getContext(), function, zeroedArgs,
                                    widthArgs, rowWidth, columnTiles,
                                    fp32AtomicFtz, cudaAtomicAdd, benefit);
}
void addRemoveTritonAtomics(RewritePatternSet &patterns, StringRef function,
                            ArrayRef<int64_t> gradientArgs,
                            ArrayRef<int64_t> gradientGrid,
                            ArrayRef<int64_t> gradientConstants,
                            ArrayRef<int64_t> zeroedArgs, bool fp32AtomicFtz,
                            bool cudaAtomicAdd, PatternBenefit benefit,
                            ArrayRef<int64_t> noaliasArgs,
                            bool reduceUniformAtomics) {
  if (gradientGrid.size() == 3)
    for (auto [axis, bound] : llvm::enumerate(gradientGrid))
      if (bound == 1)
        addUnitGridAxis(patterns, function, static_cast<tt::ProgramIDDim>(axis),
                        benefit);
  patterns.add<RemoveTritonAtomics>(
      patterns.getContext(), function, gradientArgs, gradientGrid,
      gradientConstants, zeroedArgs, fp32AtomicFtz, cudaAtomicAdd, benefit,
      noaliasArgs, reduceUniformAtomics);
}
void addReplayImmutableLoad(RewritePatternSet &patterns, StringRef function,
                            ArrayRef<int64_t> readonlyArgs,
                            ArrayRef<int64_t> noaliasArgs,
                            PatternBenefit benefit, bool saveResiduals) {
  patterns.add<ReplayImmutableLoad>(patterns.getContext(), function,
                                    readonlyArgs, noaliasArgs, benefit,
                                    saveResiduals);
}
} // namespace mlir::enzyme

namespace {

using Options = enzyme::EnzymeTritonOptPassOptions;

// In a matrix recurrence, a seed-only product and the next iteration's
// state can be independent of several output-only products. Issue the
// seed path first, then the recurrence, leaving output-only products
// close to their stores. Narrow each product immediately. Do not cross
// a read, a barrier, another effect or an unrecognized region.
static bool scheduleMatrixProducts(scf::ForOp loop, tt::LoadOp read,
                                   tt::StoreOp clear) {
  if (loop.getNumRegionIterArgs() != 1)
    return false;
  auto state = loop.getRegionIterArgs().front();
  auto type = dyn_cast<RankedTensorType>(state.getType());
  if (!type || type.getRank() != 2 || !type.getElementType().isF32())
    return false;
  Operation *yield = loop.getBody()->getTerminator();
  SmallVector<tt::StoreOp> stores;
  DenseSet<Operation *> local;
  DenseSet<Value> fromSeed{read.getResult()}, fromState{state};
  for (Operation *op = clear->getNextNode(); op != yield;
       op = op->getNextNode()) {
    if (auto store = dyn_cast<tt::StoreOp>(op)) {
      stores.push_back(store);
      continue;
    }
    if (op->getNumRegions() || !isPure(op))
      return false;
    if (isa<tt::DotOp>(op)) {
      if (!op->hasOneUse() || !isa<arith::TruncFOp>(*op->user_begin()))
        return false;
    }
    local.insert(op);
    for (auto *path : {&fromSeed, &fromState})
      if (llvm::any_of(op->getOperands(),
                       [&](Value v) { return path->contains(v); }))
        path->insert(op->result_begin(), op->result_end());
  }

  // Discover dependences in priority order but change only the order
  // of pure arithmetic. In particular, the stores stay in source order.
  SmallVector<Operation *> products;
  DenseSet<Operation *> visited;
  auto collect = [&](auto &&self, Value val) -> void {
    auto *op = val.getDefiningOp();
    if (!local.contains(op) || !visited.insert(op).second)
      return;
    for (Value v : op->getOperands())
      self(self, v);
    if (isa<tt::DotOp>(op))
      products.push_back(*op->user_begin());
  };
  for (auto store : stores)
    if (fromSeed.contains(store.getValue()) &&
        !fromState.contains(store.getValue()))
      collect(collect, store.getValue());
  if (products.empty())
    return false;
  auto independent = products.size();
  collect(collect, yield->getOperand(0));
  auto recurrent = products.size();
  for (auto store : llvm::reverse(stores))
    collect(collect, store.getValue());
  if (recurrent == independent || recurrent == products.size())
    return false;

  llvm::SetVector<Operation *> order;
  auto emit = [&](auto &&self, Operation *op) -> void {
    if (!local.contains(op) || order.contains(op))
      return;
    for (Value operand : op->getOperands())
      self(self, operand.getDefiningOp());
    order.insert(op);
  };
  for (Operation *op : products)
    emit(emit, op);
  for (auto store : stores) {
    for (Value operand : store->getOperands())
      emit(emit, operand.getDefiningOp());
    order.insert(store);
  }
  emit(emit, yield->getOperand(0).getDefiningOp());
  if (order.size() != local.size() + stores.size())
    return false;
  for (Operation *op : order)
    op->moveBefore(yield);

  // Reuse the original rounded value for low-precision dot operands.
  // Keeping an extend-truncate pair here can make the backend assign
  // two separate live ranges to the same tile. Preserve the extension
  // for consumers that actually use the wider type.
  for (Operation *op : order) {
    auto back = dyn_cast<arith::TruncFOp>(op);
    if (!back || back.getRoundingmode())
      continue;
    auto up = back.getIn().getDefiningOp<arith::ExtFOp>();
    auto tile = dyn_cast<RankedTensorType>(back.getType());
    if (!up || up.getFastmathAttr() != back.getFastmathAttr() || !tile ||
        tile.getRank() != 2 || tile.getEncoding() ||
        up.getIn().getType() != tile ||
        (!tile.getElementType().isF16() && !tile.getElementType().isBF16()) ||
        !getElementTypeOrSelf(up.getType()).isF32())
      continue;
    back.getResult().replaceAllUsesWith(up.getIn());
    back.erase();
  }
  return true;
}

static int64_t pipelineDepth(scf::ForOp loop, const Options &opts) {
  auto depth = loop->getAttrOfType<IntegerAttr>("tt.num_stages");
  return depth ? depth.getInt() : opts.scheduleLoopLoads;
}

// A double-buffered dot loop can use a fixed bound for the initial load
// and the last iteration if every program executes the same number of
// tiles. A deeper pipeline can spill more with a known trip count.
static void specializeMatrixBounds(tt::FuncOp fn, const Options &opts) {
  for (auto loop : fn.getBody().front().getOps<scf::ForOp>()) {
    if (pipelineDepth(loop, opts) != 2 ||
        loop.getBody()->getOps<tt::DotOp>().empty())
      continue;
    auto upper = loop.getUpperBound().getDefiningOp<arith::MinSIOp>();
    if (!upper ||
        (!upper.getType().isInteger(32) && !upper.getType().isInteger(64)))
      continue;
    auto count = enzyme::getTritonLoopBound(fn, upper, opts.gradientGrid,
                                            opts.gradientConstants);
    if (!count)
      continue;
    OpBuilder b(upper);
    upper.getResult().replaceAllUsesWith(arith::ConstantOp::create(
        b, upper.getLoc(), b.getIntegerAttr(upper.getType(), *count)));
  }
}

// Elide the clear of a disposable seed in a rolled recurrence.
// Run after load grouping. A grouped loop has several seed uses and a
// different load schedule. For a matrix seed leave multi-stage loops
// alone unless the products can be scheduled without keeping the seed
// live across unrelated output work.
static void removeLoopSeedClears(tt::FuncOp fn, const Options &opts) {
  for (auto loop : fn.getBody().front().getOps<scf::ForOp>()) {
    auto *body = loop.getBody();
    if (!body->getOps<tt::AtomicRMWOp>().empty() ||
        !body->getOps<tt::AtomicCASOp>().empty())
      continue;
    for (auto barrier : body->getOps<gpu::BarrierOp>()) {
      auto read = dyn_cast_or_null<tt::LoadOp>(barrier->getPrevNode());
      auto clear = dyn_cast_or_null<tt::StoreOp>(barrier->getNextNode());
      if (!read || !clear || read.getIsVolatile() ||
          read.getCachePolicyAttr() ||
          !clear->hasAttr(enzyme::triton_detail::deadSeedClear) ||
          !matchPattern(clear.getValue(), m_PosZeroFloat()) ||
          read.getPtr() != clear.getPtr() || read.getMask() != clear.getMask())
        continue;
      auto row = dyn_cast<RankedTensorType>(read.getType());
      auto arg = dyn_cast<BlockArgument>(pointerRoot(read.getPtr()));
      bool matrix = row && row.getRank() == 2 && opts.tensorCoreReduce &&
                    opts.scheduleLoopLoads;
      if (!row || (!matrix && row.getRank() != 1) || !arg ||
          arg.getOwner() != &fn.getBody().front() ||
          !llvm::is_contained(opts.gradientArgs, arg.getArgNumber()) ||
          findInvalidUse(
              arg, [&](Operation *op) { return op == read || op == clear; }) ||
          !enzyme::areDisjointTritonLoads({read}, arg, opts.gradientGrid,
                                          opts.gradientConstants))
        continue;

      if (matrix) {
        if (pipelineDepth(loop, opts) > 1 &&
            !scheduleMatrixProducts(loop, read, clear))
          continue;
        clear.erase();
        continue;
      }

      // Pin the read to hide load latency in recurrences with matrix
      // state (e.g. IPLR). In a single-stage row reduction this instead
      // forces system-scope loads for the seed. Keep the barrier since
      // it can still order unrelated accesses.
      auto isRow = [&](Type type) {
        auto tensor = dyn_cast<RankedTensorType>(type);
        return tensor && tensor.getShape() == row.getShape();
      };
      if (pipelineDepth(loop, opts) != 1 ||
          !llvm::all_of(loop.getResultTypes(), isRow) ||
          llvm::none_of(body->getOps<tt::ReduceOp>(), [&](tt::ReduceOp op) {
            return isRow(op.getOperand(0).getType());
          }))
        read.setIsVolatile(true);
      clear.erase();
    }
  }
}

// Lowering an FP64 divide to PTX generally introduces an expensive
// correction sequence. Share a reciprocal within a block only when
// each division explicitly allows it. Leave strict primal divisions
// and single uses of dynamic divisors alone.
static void shareGradientDivisors(tt::FuncOp fn) {
  IRRewriter b(fn.getContext());
  fn.walk([&](Block *block) {
    llvm::MapVector<Value, SmallVector<arith::DivFOp>> groups;
    llvm::DenseMap<std::pair<Value, Value>, Value> strict;
    for (auto div :
         llvm::make_early_inc_range(block->getOps<arith::DivFOp>())) {
      auto type = dyn_cast<RankedTensorType>(div.getType());
      if (!type || type.getEncoding() || !type.hasStaticShape() ||
          !type.getElementType().isF64() || div.getRoundingmode())
        continue;
      auto key = std::make_pair(div.getLhs(), div.getRhs());
      if (div.getFastmath() == arith::FastMathFlags::none)
        strict.try_emplace(key, div.getResult());
      if (!arith::bitEnumContainsAll(div.getFastmath(),
                                     arith::FastMathFlags::arcp))
        continue;
      // CSE cannot merge divisions with different flags. A quotient
      // already computed by the primal is more precise than the allowed
      // reciprocal and does not need to be recomputed.
      if (auto value = strict.lookup(key)) {
        b.replaceOp(div, value);
        continue;
      }

      // CUDA still emits a full divide for constant FP64 denominators.
      // With arcp, round the reciprocal once at compile time. Do not
      // materialize infinite, zero or subnormal reciprocals.
      APFloat d(0.);
      if (matchPattern(div.getRhs(), m_ConstantFloat(&d)) && d.isNormal()) {
        APFloat reciprocal(1.);
        reciprocal.divide(d, APFloat::rmNearestTiesToEven);
        if (reciprocal.isNormal()) {
          b.setInsertionPoint(div);
          auto attr = SplatElementsAttr::get(
              type, b.getFloatAttr(b.getF64Type(), reciprocal));
          auto inverse = arith::ConstantOp::create(b, div.getLoc(), attr);
          b.replaceOpWithNewOp<arith::MulFOp>(div, div.getLhs(), inverse);
          continue;
        }
      }
      groups[div.getRhs()].push_back(div);
    }
    for (auto &group : groups) {
      auto &divs = group.second;
      auto first = divs.front();
      // A division's two adjoints can contain duplicate quotients
      // before CSE. Count distinct numerators, not SSA definitions.
      if (llvm::all_of(divs, [&](arith::DivFOp div) {
            return div.getLhs() == first.getLhs();
          }))
        continue;
      auto d = first.getRhs();
      auto type = cast<RankedTensorType>(d.getType());
      Location loc = first.getLoc();
      b.setInsertionPoint(first);
      auto constant = [&](double value) -> Value {
        auto attr = SplatElementsAttr::get(type, b.getF64FloatAttr(value));
        return arith::ConstantOp::create(b, loc, attr);
      };
      // The reciprocal of a subnormal may overflow even though the
      // quotient is finite. Scale both operands by the same power of
      // two before inverting. This is exact for every tiny denominator.
      Value one = constant(1.0);
      Value abs = math::AbsFOp::create(b, loc, d);
      Value tiny =
          arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, abs,
                                constant(std::numeric_limits<double>::min()));
      Value scale =
          arith::SelectOp::create(b, loc, tiny, constant(0x1p+54), one);
      Value scaled = arith::MulFOp::create(b, loc, d, scale);
      Value inverse = arith::DivFOp::create(b, loc, one, scaled);
      for (auto div : divs) {
        b.setInsertionPoint(div);
        Value x = arith::MulFOp::create(b, div.getLoc(), div.getLhs(), scale);
        b.replaceOpWithNewOp<arith::MulFOp>(div, x, inverse);
      }
    }
  });
}

// Wide division and remainder are expensive when an exact launch dimension
// survives as a runtime value. Resolve each divisor once, after the ownership
// and tape proofs have finished matching the original address expressions.
static void specializeWideDivisors(tt::FuncOp fn, const Options &opts) {
  if (opts.gradientConstants.empty())
    return;
  llvm::SmallSetVector<Value, 8> divisors;
  bool hasLoops = !fn.getBody().front().getOps<scf::ForOp>().empty();
  fn.walk([&](Operation *op) {
    if (!isa<arith::DivSIOp, arith::DivUIOp, arith::RemSIOp, arith::RemUIOp>(
            op))
      return;
    Value divisor = op->getOperand(1);
    // Focus on lane-wise divisions and straight-line scalar arithmetic.
    // Changing scalar strides in recurrent loops can hurt scheduling.
    if (auto tile = dyn_cast<RankedTensorType>(divisor.getType())) {
      if (!tile.hasStaticShape() || tile.getEncoding() ||
          !tile.getElementType().isInteger(64))
        return;
    } else if (hasLoops || !divisor.getType().isInteger(64)) {
      return;
    }
    if (!matchPattern(divisor, m_Constant()))
      divisors.insert(divisor);
  });

  OpBuilder b(fn.getContext());
  b.setInsertionPointToStart(&fn.getBody().front());
  for (Value divisor : divisors) {
    auto value = enzyme::getTritonLoopBound(fn, divisor, opts.gradientGrid,
                                            opts.gradientConstants);
    if (!value)
      continue;
    TypedAttr attr = b.getI64IntegerAttr(*value);
    if (auto tile = dyn_cast<RankedTensorType>(divisor.getType()))
      attr = SplatElementsAttr::get(tile, attr);
    divisor.replaceAllUsesWith(
        arith::ConstantOp::create(b, divisor.getLoc(), attr));
  }
}

// A whole-row predicate selecting a constant after widening a load can
// instead mask the read. Preserve the unconditional gradient store even
// on inactive rows, where the caller need not prefill its output buffer.
struct PredicateRowLoad : OpRewritePattern<arith::SelectOp> {
  PredicateRowLoad(MLIRContext *ctx, const Options &opts)
      : OpRewritePattern(ctx), opts(opts) {}

  LogicalResult matchAndRewrite(arith::SelectOp op,
                                PatternRewriter &b) const override {
    auto cond = op.getCondition().getDefiningOp<tt::SplatOp>();
    auto ext = op.getTrueValue().getDefiningOp<arith::ExtFOp>();
    if (!cond || !ext || !ext->hasOneUse())
      return failure();
    auto read = ext.getIn().getDefiningOp<tt::LoadOp>();
    if (!read || !read->hasOneUse() || read.getIsVolatile() || read.getMask() ||
        read.getCachePolicyAttr() || read->getBlock() != op->getBlock() ||
        !isa<tt::FuncOp>(op->getParentOp()))
      return failure();
    auto t = dyn_cast<RankedTensorType>(read.getType());
    DenseFPElementsAttr other;
    if (!t || t.getRank() != 1 || t.getEncoding() ||
        !(t.getElementType().isF16() || t.getElementType().isBF16()) ||
        !matchPattern(op.getFalseValue(), m_Constant(&other)) ||
        !other.isSplat())
      return failure();
    // Sink only an immutable load. The row predicate may be computed
    // after the original load, possibly across intervening stores.
    auto fill = other.getSplatValue<APFloat>();
    auto elem = cast<FloatType>(t.getElementType());
    bool lost;
    if (fill.isNaN() ||
        fill.convert(elem.getFloatSemantics(), APFloat::rmNearestTiesToEven,
                     &lost) != APFloat::opOK ||
        lost ||
        !enzyme::triton_detail::isImmutableInput(
            read.getPtr(), opts.function, opts.readonlyArgs, opts.noaliasArgs))
      return failure();
    Value pad = arith::ConstantOp::create(
        b, op.getLoc(), SplatElementsAttr::get(t, FloatAttr::get(elem, fill)));
    Value masked =
        tt::LoadOp::create(b, read.getLoc(), read.getPtr(), cond, pad);
    // Do not propagate any finite-only promises onto the padding.
    b.replaceOpWithNewOp<arith::ExtFOp>(op, op.getType(), masked);
    b.eraseOp(ext);
    b.eraseOp(read);
    return success();
  }

  const Options &opts;
};

// Differentiating sum(where(lane == index, row, 0)) lets the indexed and
// dense adjoints meet in registers. If reverse still needs the primal
// scalar, reread one element instead of reducing a whole row of zeros.
struct ReloadIndexedElement : OpRewritePattern<tt::ReduceOp> {
  ReloadIndexedElement(MLIRContext *ctx, const Options &opts)
      : OpRewritePattern(ctx), opts(opts) {}

  LogicalResult matchAndRewrite(tt::ReduceOp op,
                                PatternRewriter &b) const override {
    if (op.getNumOperands() != 1 ||
        !reduces<arith::AddFOp>(op, op.getOperand(0), 0) ||
        !op->getResult(0).getType().isF32())
      return failure();
    auto select = op.getOperand(0).getDefiningOp<arith::SelectOp>();
    if (!select || !matchPattern(select.getFalseValue(), m_PosZeroFloat()))
      return failure();
    auto cmp = select.getCondition().getDefiningOp<arith::CmpIOp>();
    if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::eq)
      return failure();
    Value lanes = cmp.getLhs(), target = cmp.getRhs();
    if (!target.getDefiningOp<tt::SplatOp>())
      std::swap(lanes, target);
    // A 64-bit label widens the lane ids for comparison. Trace through
    // the widening only on the zero-based range. Keep the full label
    // width for the bounds check so e.g. 2^32 + 3 cannot select lane 3.
    if (auto *ext = lanes.getDefiningOp();
        isa_and_nonnull<arith::ExtSIOp, arith::ExtUIOp>(ext))
      lanes = ext->getOperand(0);
    auto range = lanes.getDefiningOp<tt::MakeRangeOp>();
    auto index = target.getDefiningOp<tt::SplatOp>();
    if (!range || range.getStart() != 0 || range.getEnd() <= 1 || !index ||
        !(index.getSrc().getType().isInteger(32) ||
          index.getSrc().getType().isInteger(64)))
      return failure();

    Value tile = select.getTrueValue();
    if (auto ext = tile.getDefiningOp<arith::ExtFOp>())
      tile = ext.getIn();
    auto load = tile.getDefiningOp<tt::LoadOp>();
    if (!load || load.getMask() || load.getIsVolatile() ||
        load.getCachePolicyAttr() ||
        cast<RankedTensorType>(tile.getType()).getEncoding())
      return failure();
    auto ptr = load.getPtr().getDefiningOp<tt::AddPtrOp>();
    if (!ptr || ptr.getOffset() != lanes)
      return failure();
    auto base = ptr.getPtr().getDefiningOp<tt::SplatOp>();
    if (!base ||
        !enzyme::triton_detail::isImmutableInput(
            base.getSrc(), opts.function, opts.readonlyArgs, opts.noaliasArgs))
      return failure();

    Location loc = op.getLoc();
    // An invalid index selects no lane. Keep even the speculative
    // pointer within the original unmasked tile.
    unsigned bits = index.getSrc().getType().getIntOrFloatBitWidth();
    Value limit = arith::ConstantIntOp::create(b, loc, range.getEnd(), bits);
    Value hit = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ult,
                                      index.getSrc(), limit);
    Value first = arith::ConstantIntOp::create(b, loc, 0, bits);
    Value offset = arith::SelectOp::create(b, loc, hit, index.getSrc(), first);
    Value addr = tt::AddPtrOp::create(b, loc, base.getSrc().getType(),
                                      base.getSrc(), offset);
    Value value = tt::LoadOp::create(b, loc, addr);
    if (!value.getType().isF32())
      value = arith::ExtFOp::create(b, loc, b.getF32Type(), value);
    // At least one other lane contributes positive zero, including
    // when the selected value is negative zero.
    Value zero = arith::ConstantOp::create(b, loc, b.getF32FloatAttr(0.0));
    value = arith::AddFOp::create(b, loc, value, zero);
    b.replaceOpWithNewOp<arith::SelectOp>(op, hit, value, zero);
    return success();
  }

  const Options &opts;
};

// Recompose (offset / width) * stride + offset % width when the launch
// fixes stride to width. The quotient and remainder must use the same
// convention and the same operands. A positive divisor also excludes the
// signed division overflow case, including for negative offsets.
struct RecomposeIndex : OpRewritePattern<arith::AddIOp> {
  RecomposeIndex(MLIRContext *ctx, tt::FuncOp fn, const Options &opts)
      : OpRewritePattern(ctx), fn(fn), opts(opts) {}

  LogicalResult matchAndRewrite(arith::AddIOp add,
                                PatternRewriter &b) const override {
    auto type = dyn_cast<RankedTensorType>(add.getType());
    if (!type || type.getEncoding() || !type.hasStaticShape() ||
        (!type.getElementType().isInteger(64) &&
         !type.getElementType().isInteger(32)))
      return failure();

    Value product = add.getLhs(), remainder = add.getRhs();
    if (!product.getDefiningOp<arith::MulIOp>())
      std::swap(product, remainder);
    auto mul = product.getDefiningOp<arith::MulIOp>();
    auto *rem = remainder.getDefiningOp();
    if (!mul || !isa_and_nonnull<arith::RemSIOp, arith::RemUIOp>(rem))
      return failure();
    for (unsigned i = 0; i < 2; ++i) {
      auto *div = mul.getOperand(i).getDefiningOp();
      if (!((isa<arith::RemSIOp>(rem) &&
             isa_and_nonnull<arith::DivSIOp>(div)) ||
            (isa<arith::RemUIOp>(rem) &&
             isa_and_nonnull<arith::DivUIOp>(div))) ||
          !llvm::equal(div->getOperands(), rem->getOperands()))
        continue;
      auto bound = [&](Value v) {
        return enzyme::getTritonLoopBound(fn, v, opts.gradientGrid,
                                          opts.gradientConstants);
      };
      auto width = bound(rem->getOperand(1));
      if (!width || bound(mul.getOperand(1 - i)) != width)
        continue;
      b.replaceOp(add, rem->getOperand(0));
      return success();
    }
    return failure();
  }

private:
  tt::FuncOp fn;
  const Options &opts;
};

// When a contiguous vector has a runtime tail mask, even a full program
// may issue one global memory instruction per half element. Prove the
// common case with one uniform comparison and keep the original mask on
// the boundary. Specialize one short straight-line body so the loads and
// stores share a branch without joins across live vectors.
static void specializeFullVectorTiles(tt::FuncOp fn) {
  if (!fn.getBody().hasOneBlock())
    return;
  Block &entry = fn.getBody().front();
  Operation *ret = entry.getTerminator();
  if (ret->getNumOperands() || ret->getNumSuccessors())
    return;
  auto alignment = [&](Value v) -> std::optional<int64_t> {
    auto arg = dyn_cast<BlockArgument>(v);
    if (!arg || arg.getOwner() != &entry)
      return std::nullopt;
    auto attr =
        fn.getArgAttrOfType<IntegerAttr>(arg.getArgNumber(), "tt.divisibility");
    return attr ? attr.getInt() : 1;
  };
  unsigned accesses = 0;
  Value mask;
  for (Operation &op : entry) {
    Value pred, ptr;
    if (auto load = dyn_cast<tt::LoadOp>(op)) {
      if (load.getIsVolatile())
        return;
      pred = load.getMask();
      ptr = load.getPtr();
    } else if (auto store = dyn_cast<tt::StoreOp>(op)) {
      pred = store.getMask();
      ptr = store.getPtr();
    } else {
      if (op.getNumRegions() || isa<tt::DotOp, tt::AtomicRMWOp>(op))
        return;
      continue;
    }
    auto cmp = pred ? pred.getDefiningOp<arith::CmpIOp>() : nullptr;
    auto addr = ptr.getDefiningOp<tt::AddPtrOp>();
    if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt ||
        (mask && pred != mask) || !addr || addr.getOffset() != cmp.getLhs())
      return;
    auto ptrBase = addr.getPtr().getDefiningOp<tt::SplatOp>();
    if (!ptrBase || alignment(ptrBase.getSrc()).value_or(1) < 16)
      return;
    auto ty =
        cast<tt::PointerType>(ptrBase.getSrc().getType()).getPointeeType();
    if (!ty.isBF16() && !ty.isF16())
      return;
    mask = pred;
    ++accesses;
  }
  // Amortize the comparison over a few accesses and bound code growth.
  if (accesses < 2 || accesses > 6)
    return;

  auto cmp = mask.getDefiningOp<arith::CmpIOp>();
  auto index = cmp.getLhs().getDefiningOp<arith::AddIOp>();
  auto limit = cmp.getRhs().getDefiningOp<tt::SplatOp>();
  if (!index || !limit || !limit.getSrc().getType().isInteger(64))
    return;
  // A divisible length already lets the backend group masked lanes.
  auto length = limit.getSrc().getDefiningOp<arith::ExtSIOp>();
  if (!length || !length.getIn().getType().isInteger(32) ||
      alignment(length.getIn()) != 1)
    return;
  Value base = index.getLhs(), lane = index.getRhs();
  if (!base.getDefiningOp<tt::SplatOp>())
    std::swap(base, lane);
  auto splat = base.getDefiningOp<tt::SplatOp>();
  auto ext = lane.getDefiningOp<arith::ExtSIOp>();
  if (!splat || !ext)
    return;
  auto range = ext.getIn().getDefiningOp<tt::MakeRangeOp>();
  auto mul = splat.getSrc().getDefiningOp<arith::MulIOp>();
  if (!range || range.getStart() != 0 || range.getEnd() < 512 ||
      range.getEnd() > 4096 || !mul)
    return;
  Value pid = mul.getLhs(), factor = mul.getRhs();
  if (!pid.getDefiningOp<arith::ExtSIOp>())
    std::swap(pid, factor);
  auto id = pid.getDefiningOp<arith::ExtSIOp>();
  APInt width;
  if (!id || !id.getIn().getDefiningOp<tt::GetProgramIdOp>() ||
      !matchPattern(factor, m_ConstantInt(&width)) ||
      width.getSExtValue() != range.getEnd())
    return;

  // Restrict versioning to short, region-free kernels. With a single
  // block and a void return, all values defined in the suffix stay there.
  SmallVector<Operation *> body;
  for (Operation *op = cmp->getNextNode(); op != ret; op = op->getNextNode()) {
    if (body.size() >= 96 ||
        (!isa<tt::LoadOp, tt::StoreOp>(op) && !isMemoryEffectFree(op)))
      return;
    body.push_back(op);
  }

  // The signed i32 program id times at most 4096 plus one tile fits i64.
  // Thus every lane satisfies the strict bound iff the exclusive end does.
  OpBuilder b(body.front());
  Value end = arith::AddIOp::create(b, cmp.getLoc(), mul, factor);
  Value full = arith::CmpIOp::create(b, cmp.getLoc(), arith::CmpIPredicate::sle,
                                     end, limit.getSrc());
  auto branch = scf::IfOp::create(b, cmp.getLoc(), full,
                                  /*withElseRegion=*/true);
  auto fast = branch.getThenBodyBuilder();
  IRMapping mapping;
  for (Operation *op : body) {
    Operation *clone = fast.clone(*op, mapping);
    if (auto load = dyn_cast<tt::LoadOp>(clone)) {
      load.getOtherMutable().clear();
      load.getMaskMutable().clear();
    } else if (auto store = dyn_cast<tt::StoreOp>(clone)) {
      store.getMaskMutable().clear();
    }
    op->moveBefore(branch.elseBlock()->getTerminator());
  }
}

// Register the selected patterns together so a rewrite can expose matches
// for any other pattern, irrespective of their registration order.
// A masked output is available only on the rows it writes. For the
// complementary rows the log-sum-exp of an all -inf tile is exactly -inf.
// Recognize either a row selection or its predicated-load lowering.
static bool fillsInactiveRowsWithNegInf(Value row, Value mask) {
  if (auto ext = row.getDefiningOp<arith::ExtFOp>())
    row = ext.getIn();
  Value cond, other;
  if (auto select = row.getDefiningOp<arith::SelectOp>()) {
    cond = select.getCondition();
    other = select.getFalseValue();
  } else if (auto load = row.getDefiningOp<tt::LoadOp>()) {
    cond = load.getMask();
    other = load.getOther();
  }
  if (!cond || !other || !matchPattern(other, m_NegInfFloat()))
    return false;
  auto splat = cond.getDefiningOp<tt::SplatOp>();
  return splat && splat.getSrc() == mask;
}

// In the derivative of a guarded log-sum-exp, the shift cancels between
// exp(x - shift) and its sum. A saved FP32 LSE is a suitable shift, but
// exp(x - LSE) alone need not sum to one (e.g. large, tied logits).
// Keep the sum and division. Require that none of the shifted quantities
// are observed outside this normalized product.
static void recenterSavedLSE(tt::StoreOp store, BlockArgument output) {
  auto lse = store.getValue().getDefiningOp<arith::SelectOp>();
  if (!lse || !lse.getType().isF32() ||
      !matchPattern(lse.getTrueValue(), m_NegInfFloat()))
    return;
  auto empty = lse.getCondition().getDefiningOp<arith::CmpFOp>();
  auto add = lse.getFalseValue().getDefiningOp<arith::AddFOp>();
  if (!empty || empty.getPredicate() != arith::CmpFPredicate::OEQ || !add ||
      !add->hasOneUse() || add.getRoundingmode())
    return;
  Value peak = empty.getLhs(), sentinel = empty.getRhs();
  if (peak == lse.getTrueValue())
    std::swap(peak, sentinel);
  auto max = peak.getDefiningOp<tt::ReduceOp>();
  if (sentinel != lse.getTrueValue() || !max ||
      max->getBlock() != output.getOwner() || max.getNumOperands() != 1 ||
      !reduces<arith::MaxNumFOp>(max, max.getOperand(0), 0))
    return;
  unsigned m = add.getLhs() == peak ? 0 : 1;
  auto log = add.getOperand(1 - m).getDefiningOp<math::LogOp>();
  if (add.getOperand(m) != peak || !log || !log->hasOneUse())
    return;
  auto den = log.getOperand().getDefiningOp<arith::SelectOp>();
  if (!den || den.getCondition() != empty ||
      !matchPattern(den.getTrueValue(), m_OneFloat()))
    return;
  auto sum = den.getFalseValue().getDefiningOp<tt::ReduceOp>();
  if (!sum || !sum->hasOneUse() || sum.getNumOperands() != 1 ||
      !reduces<arith::AddFOp>(sum, sum.getOperand(0), 0) ||
      cast<arith::AddFOp>(sum.getRegion().front().front()).getRoundingmode())
    return;
  auto exp = sum.getOperand(0).getDefiningOp<math::ExpOp>();
  if (!exp)
    return;
  auto sub = exp.getOperand().getDefiningOp<arith::SubFOp>();
  if (!sub || sub.getRoundingmode() || sub.getLhs() != max.getOperand(0))
    return;
  auto shift = sub.getRhs().getDefiningOp<tt::SplatOp>();
  if (!shift || !shift->hasOneUse())
    return;
  auto safe = shift.getSrc().getDefiningOp<arith::SelectOp>();
  if (!safe || !safe->hasOneUse() || safe.getCondition() != empty ||
      !matchPattern(safe.getTrueValue(), m_PosZeroFloat()) ||
      safe.getFalseValue() != peak ||
      llvm::any_of(peak.getUsers(), [&](Operation *op) {
        return op != empty && op != add && op != safe;
      }))
    return;

  arith::DivFOp div;
  for (Operation *op : den->getUsers()) {
    if (op == log)
      continue;
    if (div || !(div = dyn_cast<arith::DivFOp>(op)) || div.getRhs() != den ||
        div.getRoundingmode())
      return;
  }
  auto singleUser = [](Operation *op) -> Operation * {
    return op && op->hasOneUse() ? *op->user_begin() : nullptr;
  };
  auto guard = dyn_cast_or_null<arith::SelectOp>(singleUser(div));
  if (!guard || guard.getCondition() != empty || guard.getFalseValue() != div ||
      !matchPattern(guard.getTrueValue(), m_PosZeroFloat()))
    return;
  auto scale = dyn_cast_or_null<tt::SplatOp>(singleUser(guard));
  auto product = dyn_cast_or_null<arith::MulFOp>(singleUser(scale));
  if (!product || product.getRoundingmode())
    return;
  Value term = product.getLhs() == scale ? product.getRhs() : product.getLhs();
  auto dexp = term.getDefiningOp<math::ExpOp>();
  if (!dexp || dexp.getOperand() != sub ||
      llvm::any_of(sub->getUsers(),
                   [&](Operation *op) { return op != exp && op != dexp; }) ||
      llvm::any_of(exp->getUsers(),
                   [&](Operation *op) { return op != sum && op != product; }) ||
      (dexp != exp && !dexp->hasOneUse()))
    return;

  // Rematerialize only a direct address whose offset is already available
  // before the maximum. A masked reload must give the exact empty-row
  // sentinel without ever touching an unavailable memory location.
  Value mask = store.getMask();
  if (mask && !fillsInactiveRowsWithNegInf(max.getOperand(0), mask))
    return;
  auto addr = store.getPtr().getDefiningOp<tt::AddPtrOp>();
  if (!addr || addr.getPtr() != output)
    return;
  Operation *offset = addr.getOffset().getDefiningOp();
  if (offset &&
      (offset->getBlock() != max->getBlock() || !offset->isBeforeInBlock(max)))
    return;
  OpBuilder b(max);
  Value ptr = b.clone(*addr)->getResult(0);
  Value pad;
  if (mask)
    pad = arith::ConstantOp::create(
        b, store.getLoc(),
        b.getF32FloatAttr(-std::numeric_limits<float>::infinity()));
  Value saved = tt::LoadOp::create(b, store.getLoc(), ptr, mask, pad);
  lse.getResult().replaceAllUsesWith(saved);
  peak.replaceAllUsesWith(saved);
}

// A saved r = rsqrt(z) normally still leaves the variance live through
// dr = seed * (-r / (2*z)). In fast math use 1/z = r*r. Scale the seed
// first to avoid materializing r^3 on its own for small variances.
static void reuseSavedRsqrt(Value r, Value z) {
  if (!getElementTypeOrSelf(r).isF32())
    return;
  constexpr auto fast = arith::FastMathFlags::fast;
  // The product being erased may itself use r as its incoming seed.
  SmallVector<arith::NegFOp> candidates;
  for (Operation *op : r.getUsers())
    if (auto neg = dyn_cast<arith::NegFOp>(op))
      candidates.push_back(neg);
  for (auto neg : candidates) {
    if (neg.getFastmath() != fast || !neg->hasOneUse())
      continue;
    auto slope = dyn_cast<arith::DivFOp>(*neg->user_begin());
    if (!slope || slope.getLhs() != neg || slope.getFastmath() != fast ||
        slope.getRoundingmode() || !slope->hasOneUse())
      continue;
    auto twice = slope.getRhs().getDefiningOp<arith::MulFOp>();
    APFloat factor(0.0f);
    if (!twice || twice.getFastmath() != fast || twice.getRoundingmode() ||
        twice.getLhs() != z ||
        !matchPattern(twice.getRhs(), m_ConstantFloat(&factor)) ||
        !factor.isExactlyValue(2.0))
      continue;
    auto product = dyn_cast<arith::MulFOp>(*slope->user_begin());
    if (!product || product.getFastmath() != fast || product.getRoundingmode())
      continue;
    Value seed =
        product.getLhs() == slope ? product.getRhs() : product.getLhs();
    OpBuilder b(product);
    Value grad = enzyme::triton_detail::rsqrtDerivative(b, product.getLoc(), r,
                                                        seed, fast);
    product.replaceAllUsesWith(grad);
    product.erase();
  }
}

// A saved reciprocal sqrt is also spelled 1 / sqrt(z). Only the exact
// FP32 result can stand in for the inverse denominator.
static math::SqrtOp reciprocalSqrt(Operation *producer) {
  auto div = dyn_cast<arith::DivFOp>(producer);
  if (!plainDivision(div) || !div.getType().isF32() ||
      !matchPattern(div.getLhs(), m_OneFloat()))
    return {};
  auto root = div.getRhs().getDefiningOp<math::SqrtOp>();
  if (!root || root.getFastmath() != arith::FastMathFlags::none)
    return {};
  return root;
}

template <typename Op> static Op fastBinary(Value value) {
  auto op = value.getDefiningOp<Op>();
  if (!op || op.getFastmath() != arith::FastMathFlags::fast ||
      op.getRoundingmode())
    return {};
  return op;
}

// Use an exact factor of two. Reject denormals and overflow even when
// reassociation is legal under the operation's fast-math flags.
static DenseElementsAttr doubledCoefficient(Value scale, bool negate = false) {
  DenseFPElementsAttr coeff;
  if (!matchPattern(scale, m_Constant(&coeff)) || !coeff.isSplat())
    return {};
  auto c = coeff.getSplatValue<APFloat>();
  if (!c.isNormal())
    return {};
  auto doubled = c + c;
  if (!doubled.isNormal())
    return {};
  if (negate)
    doubled.changeSign();
  auto attr = FloatAttr::get(coeff.getElementType(), doubled);
  return SplatElementsAttr::get(coeff.getType(), attr);
}

// Differentiating (c * x) * x produces both s * (c * x) and (s * x) * c.
// The latter can reassociate to the former without changing the original
// product or its uses. Require a dominating product in the same block.
struct ReuseScaledProduct : OpRewritePattern<arith::MulFOp> {
  using OpRewritePattern::OpRewritePattern;

  // If the two product-rule terms meet in a fast sum, fold their
  // multiplicity into the coefficient of the fully fast path. Form
  // seed * (2 * c) first for reuse across coordinates. A separately
  // observed primal product keeps its original rounding.
  static bool foldPair(PatternRewriter &b, arith::MulFOp first,
                       arith::MulFOp other, Value seed, Value x) {
    if (!first->hasOneUse() || !other->hasOneUse())
      return false;
    auto sum = dyn_cast<arith::AddFOp>(*other->user_begin());
    if (!sum || sum.getRhs() != other ||
        !fastBinary<arith::AddFOp>(sum.getResult()))
      return false;
    Value initial;
    if (sum.getLhs() != first) {
      auto partial = fastBinary<arith::AddFOp>(sum.getLhs());
      if (!partial || !partial->hasOneUse() || partial.getRhs() != first)
        return false;
      initial = partial.getLhs();
    }
    auto doubled = doubledCoefficient(other.getRhs());
    if (!doubled)
      return false;
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPoint(sum);
    Location loc = sum.getLoc();
    Value scale = arith::ConstantOp::create(b, loc, doubled);
    auto fast = arith::FastMathFlags::fast;
    Value scaled = arith::MulFOp::create(b, loc, seed, scale, fast);
    Value value = arith::MulFOp::create(b, loc, scaled, x, fast);
    if (initial)
      value = arith::AddFOp::create(b, loc, initial, value, fast);
    b.replaceOp(sum, value);
    return true;
  }

  // Adjoints of a scaled monomial can have (s * x) * c and (s * y) * c.
  // Put the common s * c in the same order at both sites so CSE can
  // share it. Only move the constant inward, across single-use fast
  // products, and only when there is a second use of the scale.
  static LogicalResult shareScale(PatternRewriter &b, arith::MulFOp op,
                                  arith::MulFOp pair) {
    Value scale = op.getRhs();
    DenseFPElementsAttr coeff;
    if (!matchPattern(scale, m_Constant(&coeff)) || !coeff.isSplat() ||
        !coeff.getSplatValue<APFloat>().isNormal() ||
        matchPattern(pair.getLhs(), m_Constant()) ||
        matchPattern(pair.getRhs(), m_Constant()))
      return failure();

    for (unsigned i = 0; i < 2; ++i) {
      Value seed = pair->getOperand(i);
      for (Operation *user : seed.getUsers()) {
        auto other = dyn_cast<arith::MulFOp>(user);
        if (!other || other == pair || other->getBlock() != op->getBlock() ||
            !fastBinary<arith::MulFOp>(other.getResult()))
          continue;
        if (other.getRhs() != scale) {
          if (!other->hasOneUse() ||
              matchPattern(other.getLhs(), m_Constant()) ||
              matchPattern(other.getRhs(), m_Constant()))
            continue;
          auto mul = dyn_cast<arith::MulFOp>(*other->user_begin());
          if (!mul || mul->getBlock() != op->getBlock() ||
              mul.getRhs() != scale ||
              !fastBinary<arith::MulFOp>(mul.getResult()))
            continue;
        }
        auto scaled = arith::MulFOp::create(b, op.getLoc(), seed, scale,
                                            op.getFastmath());
        b.replaceOpWithNewOp<arith::MulFOp>(op, pair->getOperand(1 - i), scaled,
                                            op.getFastmath());
        return success();
      }
    }
    return failure();
  }

  LogicalResult matchAndRewrite(arith::MulFOp op,
                                PatternRewriter &rewriter) const override {
    auto type = dyn_cast<RankedTensorType>(op.getType());
    if (!type ||
        (!type.getElementType().isF32() && !type.getElementType().isF64()) ||
        !fastBinary<arith::MulFOp>(op.getResult()))
      return failure();
    Value scale = op.getRhs();
    auto pair = fastBinary<arith::MulFOp>(op.getLhs());
    if (!pair || !pair->hasOneUse() || !matchPattern(scale, m_Constant()))
      return failure();

    for (unsigned i = 0; i < 2; ++i) {
      Value seed = pair->getOperand(i), x = pair->getOperand(1 - i);
      for (OpOperand &use : seed.getUses()) {
        auto earlier = dyn_cast<arith::MulFOp>(use.getOwner());
        if (!earlier || earlier == pair ||
            earlier->getBlock() != op->getBlock() ||
            !earlier->isBeforeInBlock(op) ||
            !fastBinary<arith::MulFOp>(earlier.getResult()))
          continue;
        Value term = earlier->getOperand(1 - use.getOperandNumber());
        auto scaled = term.getDefiningOp<arith::MulFOp>();
        if (!scaled || scaled.getRoundingmode() ||
            scaled.getFastmath() != arith::FastMathFlags::none ||
            scaled.getRhs() != scale || scaled.getLhs() != x)
          continue;
        if (foldPair(rewriter, earlier, op, seed, x))
          rewriter.eraseOp(op);
        else
          rewriter.replaceOp(op, earlier.getResult());
        return success();
      }
    }
    return shareScale(rewriter, op, pair);
  }
};

// The pullback can add a*x and b*x to one gradient several terms
// apart. Replace those terms by (a+b)*x. Only open single-use fast
// expressions, so every match removes at least one multiplication.
struct FactorGradient : OpRewritePattern<arith::AddFOp> {
  using OpRewritePattern::OpRewritePattern;
  using Factors = SmallVector<Value, 4>;
  static constexpr auto fast = arith::FastMathFlags::fast;

  static void collect(Value v, Factors &out, unsigned depth = 2) {
    auto product = fastBinary<arith::MulFOp>(v);
    if (!depth || !product || !product->hasOneUse()) {
      out.push_back(v);
      return;
    }
    collect(product.getLhs(), out, depth - 1);
    collect(product.getRhs(), out, depth - 1);
  }

  LogicalResult matchAndRewrite(arith::AddFOp op,
                                PatternRewriter &b) const override {
    auto ty = dyn_cast<RankedTensorType>(op.getType());
    if (!ty || (!ty.getElementType().isF32() && !ty.getElementType().isF64()) ||
        !fastBinary<arith::AddFOp>(op.getResult()))
      return failure();
    Factors rhs;
    collect(op.getRhs(), rhs);
    if (rhs.size() < 2)
      return failure();
    // Search a short suffix of the sum to bound both compile time and
    // the live ranges of the operands that move past other terms.
    SmallVector<Value, 8> skipped;
    Value acc = op.getLhs();
    for (unsigned n = 0; n < 8; ++n) {
      auto sum = fastBinary<arith::AddFOp>(acc);
      if (sum && !sum->hasOneUse())
        break;
      Value term = sum ? sum.getRhs() : acc;
      Factors lhs;
      collect(term, lhs);
      if (lhs.size() > 1 && !std::is_permutation(rhs.begin(), rhs.end(),
                                                 lhs.begin(), lhs.end())) {
        for (unsigned i = 0; i < rhs.size(); ++i) {
          Value common = rhs[i];
          auto pos = llvm::find(lhs, common);
          if (pos == lhs.end() || matchPattern(common, m_Constant()))
            continue;
          lhs.erase(pos);
          rhs.erase(rhs.begin() + i);
          auto add = [&](Value x, Value y) -> Value {
            return arith::AddFOp::create(b, op.getLoc(), x, y, fast);
          };
          auto mul = [&](Value x, Value y) -> Value {
            return arith::MulFOp::create(b, op.getLoc(), x, y, fast);
          };
          auto product = [&](ArrayRef<Value> terms) {
            Value p = terms.front();
            for (Value t : terms.drop_front())
              p = mul(p, t);
            return p;
          };
          Value combined = mul(common, add(product(lhs), product(rhs)));
          Value base = sum ? sum.getLhs() : Value();
          for (Value v : llvm::reverse(skipped))
            base = base ? add(base, v) : v;
          b.replaceOp(op, base ? add(base, combined) : combined);
          return success();
        }
      }
      if (!sum)
        break;
      skipped.push_back(term);
      acc = sum.getLhs();
    }
    return failure();
  }
};

// A square x*x also contributes two copies of the same fast product
// to dx, sometimes after a partial sum. The cotangent of the square can
// itself be a scaled input or a sum of two scaled inputs. Double those
// coefficients and accumulate the product only once.
struct FoldRepeatedProduct : OpRewritePattern<arith::AddFOp> {
  using OpRewritePattern::OpRewritePattern;
  static constexpr auto fast = arith::FastMathFlags::fast;

  // The pullback of x^p * x contributes s*x to the adjoint of x^p
  // and s*x^p to that of x. Walk both sums together, starting from
  // the two contributions of x*x. For example,
  //   a + s*x^2 + (b + s*x)*x + (b + s*x)*x
  // becomes a + 2*(b*x) + 3*(s*x^2). Require the same s in both
  // recurrences and reuse each existing power without changing it.
  static bool foldPowers(arith::AddFOp op, PatternRewriter &b, Value acc,
                         Value adj, Value x, arith::MulFOp first,
                         arith::MulFOp second) {
    if (!acc || !llvm::all_of(adj.getUsers(), [&](Operation *user) {
          return user == first || user == second;
        }))
      return false;

    SmallVector<Value> powers{x}, seeds;
    // Bound the search and keep the degree exactly representable in FP32.
    for (unsigned n = 0; n < 8; ++n) {
      auto sum = fastBinary<arith::AddFOp>(adj);
      auto partial = fastBinary<arith::AddFOp>(acc);
      if (!sum || !partial || !partial->hasOneUse() || (n && !adj.hasNUses(2)))
        break;
      auto step = fastBinary<arith::MulFOp>(sum.getRhs());
      auto contribution = fastBinary<arith::MulFOp>(partial.getRhs());
      if (!step || !contribution || !step->hasOneUse() ||
          !contribution->hasOneUse() || step.getRhs() != x ||
          step.getLhs() != contribution.getLhs())
        break;
      auto power = contribution.getRhs().getDefiningOp<arith::MulFOp>();
      if (!power || power.getRoundingmode() ||
          power.getLhs() != powers.back() || power.getRhs() != x)
        break;
      powers.push_back(power);
      seeds.push_back(sum.getLhs());
      adj = step.getLhs();
      acc = partial.getLhs();
    }
    if (seeds.empty())
      return false;
    seeds.push_back(adj);

    Location loc = op.getLoc();
    auto type = cast<RankedTensorType>(op.getType());
    for (auto [i, seed] : llvm::enumerate(seeds)) {
      auto degree = b.getFloatAttr(type.getElementType(), double(i + 2));
      Value c = arith::ConstantOp::create(b, loc,
                                          SplatElementsAttr::get(type, degree));
      Value product = arith::MulFOp::create(b, loc, seed, powers[i], fast);
      Value term = arith::MulFOp::create(b, loc, product, c, fast);
      acc = arith::AddFOp::create(b, loc, acc, term, fast);
    }
    b.replaceOp(op, acc);
    return true;
  }

  struct Factor {
    Value input;
    DenseElementsAttr twice;

    bool match(Value v) {
      auto neg = fastBinary<arith::SubFOp>(v);
      if (neg && !matchPattern(neg.getLhs(), m_PosZeroFloat()))
        return false;
      auto mul = fastBinary<arith::MulFOp>(neg ? neg.getRhs() : v);
      if (!mul)
        return false;
      input = mul.getLhs();
      twice = doubledCoefficient(mul.getRhs(), static_cast<bool>(neg));
      return static_cast<bool>(twice);
    }

    Value build(PatternRewriter &b, Location loc) const {
      if (twice.getSplatValue<APFloat>().isExactlyValue(1.0))
        return input;
      Value c = arith::ConstantOp::create(b, loc, twice);
      return arith::MulFOp::create(b, loc, input, c, fast);
    }
  };

  LogicalResult matchAndRewrite(arith::AddFOp op,
                                PatternRewriter &b) const override {
    auto ty = dyn_cast<RankedTensorType>(op.getType());
    if (!ty || (!ty.getElementType().isF32() && !ty.getElementType().isF64()) ||
        !fastBinary<arith::AddFOp>(op.getResult()))
      return failure();
    auto term = fastBinary<arith::MulFOp>(op.getRhs());
    if (!term)
      return failure();
    Value initial, first = op.getLhs();
    if (auto partial = fastBinary<arith::AddFOp>(first)) {
      if (!partial->hasOneUse())
        return failure();
      first = partial.getRhs();
      initial = partial.getLhs();
    }
    // The two terms may not have been CSE'd yet.
    auto other = fastBinary<arith::MulFOp>(first);
    if (other == term) {
      if (!first.hasNUses(2))
        return failure();
    } else if (!other || !other->hasOneUse() || !term->hasOneUse() ||
               !((other.getLhs() == term.getLhs() &&
                  other.getRhs() == term.getRhs()) ||
                 (other.getRhs() == term.getLhs() &&
                  other.getLhs() == term.getRhs())))
      return failure();

    for (unsigned i = 0; i < 2; ++i) {
      Value factor = term->getOperand(i);
      if (foldPowers(op, b, initial, factor, term->getOperand(1 - i), term,
                     other))
        return success();
      auto sum = fastBinary<arith::AddFOp>(factor);
      Factor x, y;
      if (sum) {
        if (!llvm::all_of(
                sum->getUsers(),
                [&](Operation *u) { return u == term || u == other; }) ||
            !x.match(sum.getLhs()) || !y.match(sum.getRhs()))
          continue;
      } else if (!x.match(factor))
        continue;
      Location loc = op.getLoc();
      Value doubled = x.build(b, loc);
      if (sum)
        doubled = arith::AddFOp::create(b, loc, doubled, y.build(b, loc), fast);
      Value value =
          arith::MulFOp::create(b, loc, doubled, term->getOperand(1 - i), fast);
      if (initial)
        value = arith::AddFOp::create(b, loc, initial, value, fast);
      b.replaceOp(op, value);
      return success();
    }
    return failure();
  }
};

// The adjoint of 1/sqrt(z) has two divisions by the primal root and
// a third by twice the rematerialized root. Match the complete chain
// before using the saved inverse. Keep Enzyme's guarded zero derivative.
static void reuseSavedReciprocalSqrt(Value r, math::SqrtOp root) {
  Value z = root.getOperand();
  constexpr auto fast = arith::FastMathFlags::fast;
  SmallVector<arith::SelectOp> candidates;
  for (Operation *user : z.getUsers()) {
    auto cmp = dyn_cast<arith::CmpFOp>(user);
    if (!cmp || cmp.getPredicate() != arith::CmpFPredicate::OEQ ||
        cmp.getLhs() != z || !matchPattern(cmp.getRhs(), m_PosZeroFloat()) ||
        !cmp->hasOneUse())
      continue;
    auto select = dyn_cast<arith::SelectOp>(*cmp->user_begin());
    if (select && select->getBlock() == r.getParentBlock() &&
        r.getDefiningOp()->isBeforeInBlock(select) &&
        matchPattern(select.getTrueValue(), m_PosZeroFloat()))
      candidates.push_back(select);
  }
  for (auto select : candidates) {
    auto slope = fastBinary<arith::DivFOp>(select.getFalseValue());
    if (!slope)
      continue;
    auto neg = fastBinary<arith::SubFOp>(slope.getLhs());
    auto twice = fastBinary<arith::MulFOp>(slope.getRhs());
    APFloat scale(0.0f);
    if (!neg || !twice || !matchPattern(neg.getLhs(), m_PosZeroFloat()) ||
        !matchPattern(twice.getRhs(), m_ConstantFloat(&scale)) ||
        !scale.isExactlyValue(2.0))
      continue;
    auto again = twice.getLhs().getDefiningOp<math::SqrtOp>();
    auto product = fastBinary<arith::MulFOp>(neg.getRhs());
    if (!again || again.getOperand() != z || again.getFastmath() != fast ||
        !product)
      continue;
    auto lhs = fastBinary<arith::DivFOp>(product.getLhs());
    auto rhs = fastBinary<arith::DivFOp>(product.getRhs());
    if (!lhs || !rhs || lhs.getRhs() != root || rhs.getRhs() != root ||
        !matchPattern(rhs.getLhs(), m_OneFloat()))
      continue;
    OpBuilder b(select);
    Location loc = select.getLoc();
    Value grad =
        enzyme::triton_detail::rsqrtDerivative(b, loc, r, lhs.getLhs(), fast);
    // Even the smallest positive FP32 subnormal has a finite reciprocal
    // square root. Both signs of zero map to an infinity.
    Value inf = arith::ConstantOp::create(
        b, loc, b.getF32FloatAttr(std::numeric_limits<float>::infinity()));
    Value magnitude = math::AbsFOp::create(b, loc, r);
    Value zero = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ,
                                       magnitude, inf);
    Value result =
        arith::SelectOp::create(b, loc, zero, select.getTrueValue(), grad);
    select.replaceAllUsesWith(result);
    select.erase();
  }
}

// Reusing a saved rsqrt can leave the old variance history with no
// readers. Erase only private allocations used solely as destinations.
struct DropUnreadTape : OpRewritePattern<memref::AllocOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::AllocOp alloc,
                                PatternRewriter &rewriter) const override {
    for (OpOperand &use : alloc->getUses()) {
      auto *op = use.getOwner();
      if (!isa<memref::DeallocOp>(op) &&
          (!isa<memref::StoreOp, enzyme::StoreOp>(op) ||
           use.getOperandNumber() != 1))
        return failure();
    }
    for (auto *op : llvm::make_early_inc_range(alloc->getUsers()))
      rewriter.eraseOp(op);
    rewriter.eraseOp(alloc);
    return success();
  }
};

// Keep an already computed primal exponential in the slot of its input
// when that exponential is the only value needed from the slot in reverse.
struct SavePrimalExp : OpRewritePattern<memref::AllocOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::AllocOp alloc,
                                PatternRewriter &b) const override {
    using Flags = arith::FastMathFlags;
    auto type = dyn_cast<RankedTensorType>(alloc.getType().getElementType());
    if (!type || !type.hasStaticShape() || type.getEncoding() ||
        !(type.getElementType().isF32() || type.getElementType().isF64()))
      return failure();
    auto tape = LoopTape::match(alloc);
    if (!tape || !tape->load->hasOneUse())
      return failure();
    auto reverse = dyn_cast<math::ExpOp>(*tape->load->getUsers().begin());
    if (!reverse || reverse->getBlock() != tape->reverse.getBody() ||
        (reverse.getFastmath() != Flags::none &&
         reverse.getFastmath() != Flags::fast))
      return failure();

    Value value = tape->store->getOperand(0);
    for (auto exp : value.getUsers()) {
      auto primal = dyn_cast<math::ExpOp>(exp);
      if (!primal || primal->getBlock() != tape->forward.getBody() ||
          primal.getFastmath() != Flags::none)
        continue;
      // The write can precede the exponential. Only move it later so all
      // its other operands still dominate it. The array has no other uses
      // in the forward loop.
      if (tape->store->isBeforeInBlock(primal))
        b.moveOpAfter(tape->store, primal);
      b.modifyOpInPlace(
          tape->store, [&] { tape->store->setOperand(0, primal.getResult()); });
      b.replaceOp(reverse, tape->load->getResult(0));
      return success();
    }
    return failure();
  }
};

// After detaching a stabilizing shift the backward loop can reproduce
// two centered exponentials and an empty-row predicate from the same
// two private slots. Keep the exponentials themselves. Negative infinity
// cannot be an exponential, so a sentinel in the first slot can encode
// the predicate without increasing tape size. On that path both arguments
// were -inf and the two exponentials had identical operands.
struct SaveCenteredExponentials : OpRewritePattern<arith::MaxNumFOp> {
  using OpRewritePattern::OpRewritePattern;

  struct Pair {
    arith::SubFOp shift[2];
    SmallVector<math::ExpOp, 2> exp[2];
    arith::CmpFOp absent[2];
    arith::AndIOp empty;
  };

  static bool matchTerms(arith::MaxNumFOp peak, bool reverse, Pair &pair) {
    using Flags = arith::FastMathFlags;
    if (peak.getLhs() == peak.getRhs() || peak.getFastmath() != Flags::none ||
        (reverse && !llvm::hasNItems(peak->getUses(), 2)))
      return false;
    for (auto [i, v] : llvm::enumerate(peak->getOperands())) {
      if (reverse && !llvm::hasNItems(v.getUses(), 3))
        return false;
      for (Operation *op : v.getUsers()) {
        if (op->getBlock() != peak->getBlock())
          continue;
        if (auto sub = dyn_cast<arith::SubFOp>(op);
            sub && sub.getLhs() == v && sub.getRhs() == peak.getResult() &&
            !sub.getRoundingmode() && sub.getFastmath() == Flags::none)
          pair.shift[i] = sub;
        if (auto cmp = dyn_cast<arith::CmpFOp>(op);
            cmp && cmp.getPredicate() == arith::CmpFPredicate::OEQ &&
            cmp.getLhs() == v && matchPattern(cmp.getRhs(), m_NegInfFloat()) &&
            cmp.getFastmath() == Flags::none)
          pair.absent[i] = cmp;
      }
      auto sub = pair.shift[i];
      auto cmp = pair.absent[i];
      if (!sub || !cmp || (reverse && !cmp->hasOneUse()))
        return false;
      for (Operation *op : sub->getUsers()) {
        auto exp = dyn_cast<math::ExpOp>(op);
        if (!exp || exp->getBlock() != peak->getBlock() ||
            (exp.getFastmath() != Flags::none &&
             (!reverse || exp.getFastmath() != Flags::fast)))
          return false;
        pair.exp[i].push_back(exp);
      }
      if (pair.exp[i].empty())
        return false;
    }
    for (Operation *op : pair.absent[0]->getUsers()) {
      auto both = dyn_cast<arith::AndIOp>(op);
      if (both && both.getLhs() == pair.absent[0] &&
          both.getRhs() == pair.absent[1] &&
          both->getBlock() == peak->getBlock()) {
        pair.empty = both;
        return true;
      }
    }
    return false;
  }

  LogicalResult matchAndRewrite(arith::MaxNumFOp peak,
                                PatternRewriter &b) const override {
    auto type = dyn_cast<RankedTensorType>(peak.getType());
    if (!type || !type.hasStaticShape() || type.getEncoding() ||
        !(type.getElementType().isF32() || type.getElementType().isF64()))
      return failure();
    // Both arrays are private. Every read must see the pair produced
    // by the same iteration of the forward sweep.
    using namespace enzyme::triton_detail;
    LoopTape pair[2];
    for (auto [i, v] : llvm::enumerate(peak->getOperands())) {
      auto *load = v.getDefiningOp();
      if (!isa_and_nonnull<memref::LoadOp, enzyme::LoadOp>(load) ||
          load->getBlock() != peak->getBlock())
        return failure();
      auto alloc = load->getOperand(0).getDefiningOp<memref::AllocOp>();
      if (!alloc)
        return failure();
      auto access =
          matchLoopTape(alloc, /*allowGuards=*/false, /*allowOneBased=*/true);
      if (!access || access->load != load)
        return failure();
      pair[i] = *access;
    }
    auto &left = pair[0], &right = pair[1];
    if (left.forward != right.forward || left.reverse != right.reverse)
      return failure();

    Pair reverse;
    if (!matchTerms(peak, true, reverse))
      return failure();
    Value x = left.store->getOperand(0);
    Value y = right.store->getOperand(0);
    for (Operation *user : x.getUsers()) {
      auto primal = dyn_cast<arith::MaxNumFOp>(user);
      Pair forward;
      if (!primal || primal.getLhs() != x || primal.getRhs() != y ||
          primal->getBlock() != left.forward.getBody() ||
          !matchTerms(primal, false, forward) ||
          forward.absent[0].getRhs() != reverse.absent[0].getRhs())
        continue;

      auto end = left.forward.getBody()->getTerminator();
      b.setInsertionPoint(end);
      Value encoded = arith::SelectOp::create(
          b, primal.getLoc(), forward.empty, forward.absent[0].getRhs(),
          forward.exp[0].front().getResult());
      for (auto [i, p] : llvm::enumerate(pair)) {
        b.moveOpBefore(p.store, end);
        b.modifyOpInPlace(p.store, [&] {
          p.store->setOperand(0, i == 0 ? encoded
                                        : forward.exp[1].front().getResult());
        });
      }
      // The identical comparison constant is available to both sweeps.
      auto flag = reverse.absent[0];
      if (!flag->isBeforeInBlock(peak))
        b.moveOpBefore(flag, peak);
      b.setInsertionPoint(peak);
      Value decoded = arith::SelectOp::create(b, peak.getLoc(), flag,
                                              peak.getRhs(), peak.getLhs());
      for (auto exp : reverse.exp[0])
        b.replaceOp(exp, decoded);
      for (auto exp : reverse.exp[1])
        b.replaceOp(exp, peak.getRhs());
      b.replaceOp(reverse.empty, flag.getResult());
      for (auto shift : reverse.shift)
        b.eraseOp(shift);
      b.eraseOp(peak);
      return success();
    }
    return failure();
  }
};

// A saved rsqrt is also available to the derivative of rsqrt itself.
// Enzyme can recompute it from the variance, including from a second
// tape in a loop. Redirect only uses dominated by the saved result.
static void reuseMarkedRsqrt(tt::ExternElementwiseOp marker) {
  if (!enzyme::triton_detail::isSavedValue(marker))
    return;
  auto root = marker.getOperand(0).getDefiningOp<math::RsqrtOp>();
  if (!root || root.getFastmath() != arith::FastMathFlags::none ||
      !getElementTypeOrSelf(root.getType()).isF32())
    return;

  auto reuse = [](Value r, Value z) {
    Operation *anchor = r.getDefiningOp();
    for (Operation *user : z.getUsers()) {
      auto rsqrt = dyn_cast<math::RsqrtOp>(user);
      if (!rsqrt || user->getBlock() != anchor->getBlock())
        continue;
      rsqrt.getResult().replaceUsesWithIf(r, [&](OpOperand &use) {
        auto *op = use.getOwner();
        return op->getBlock() == anchor->getBlock() &&
               anchor->isBeforeInBlock(op);
      });
    }
    reuseSavedRsqrt(r, z);
  };
  Value z = root.getOperand();
  reuse(marker.getResult(), z);

  // Only pair private scalar tapes for the same forward and reverse
  // loops, with the saved result reloaded first at the same logical slot.
  if (!z.getType().isF32())
    return;
  for (Operation *user : z.getUsers()) {
    if (!isa<memref::StoreOp, enzyme::StoreOp>(user))
      continue;
    auto alloc = user->getOperand(1).getDefiningOp<memref::AllocOp>();
    auto tape = alloc ? LoopTape::match(alloc) : std::nullopt;
    if (!tape || tape->store != user)
      continue;
    IRMapping available;
    mapSavedScalars(*tape, available);
    if (Value r = available.lookupOrNull(marker.getResult()))
      reuse(r, tape->load->getResult(0));
  }
}

// The primal output of combined reverse is deliberately kept live until
// after AD. Its store identifies the exact value (including any rounding)
// that the caller already has. Never look through a truncation here.
static void reuseSavedValue(tt::StoreOp store, BlockArgument output,
                            const Options &options) {
  if (options.reuseSavedLSE)
    recenterSavedLSE(store, output);
  if (store.getMask())
    return;
  Value value = store.getValue();
  Operation *producer = value.getDefiningOp();
  if (!producer)
    return;
  // Row means are reductions normalized by the width or its reciprocal.
  bool scaledReduction =
      (isa<arith::DivFOp, arith::MulFOp>(producer) &&
       producer->getOperand(0).getDefiningOp<tt::ReduceOp>()) ||
      (isa<arith::MulFOp>(producer) &&
       producer->getOperand(1).getDefiningOp<tt::ReduceOp>());
  auto root =
      options.reuseSavedRsqrt ? reciprocalSqrt(producer) : math::SqrtOp();
  if (!scaledReduction && !root &&
      !enzyme::triton_detail::hasLibdeviceDerivative(producer) &&
      !isa<math::ExpOp, math::Exp2Op, math::TanhOp, math::SqrtOp, math::RsqrtOp,
           tt::ReduceOp, tt::DotOp>(producer))
    return;

  // Enzyme can rematerialize a unary operation with relaxed math flags
  // in the adjoint. The original, stricter result is also valid there.
  SmallVector<Value> available{value};
  if (auto flags =
          producer->getAttrOfType<arith::FastMathFlagsAttr>("fastmath");
      isa<math::ExpOp, math::Exp2Op, math::RsqrtOp>(producer) &&
      (!flags || flags.getValue() == arith::FastMathFlags::none)) {
    for (Operation *user : producer->getOperand(0).getUsers())
      if (user != producer && user->getName() == producer->getName() &&
          user->getBlock() == store->getBlock() && store->isBeforeInBlock(user))
        available.push_back(user->getResult(0));
  }
  OpBuilder b(store);
  // Centering often precedes the store of the mean. The saved buffer is
  // disjoint and immutable, so reload it as early as the address permits.
  if (scaledReduction && producer->getBlock() == store->getBlock()) {
    auto *addr = store.getPtr().getDefiningOp();
    if (!addr || (addr->getBlock() == producer->getBlock() &&
                  addr->isBeforeInBlock(producer)))
      b.setInsertionPoint(producer);
  }
  Value saved = tt::LoadOp::create(b, store.getLoc(), store.getPtr());
  for (Value v : available)
    v.replaceUsesWithIf(saved, [&](OpOperand &use) {
      Operation *op = use.getOwner();
      return op->getBlock() == store->getBlock() &&
             saved.getDefiningOp()->isBeforeInBlock(op);
    });
  if (options.reuseSavedRsqrt && isa<math::RsqrtOp>(producer))
    reuseSavedRsqrt(saved, producer->getOperand(0));
  if (root)
    reuseSavedReciprocalSqrt(saved, root);
}

static LogicalResult removeSavedOutputStores(tt::FuncOp fn,
                                             const Options &options) {
  if (options.savedOutputArgs.empty())
    return success();
  if (!hasOnlyKnownAccesses(fn, /*checkLoads=*/true))
    return fn.emitError("saved-output-args requires known pointer accesses");

  llvm::SmallDenseSet<int64_t> seen;
  for (int64_t i : options.savedOutputArgs) {
    // populateTritonPatterns already checked every no-alias argument.
    if (!seen.insert(i).second || !llvm::is_contained(options.noaliasArgs, i) ||
        llvm::is_contained(options.readonlyArgs, i) ||
        llvm::is_contained(options.gradientArgs, i) ||
        llvm::is_contained(options.zeroedArgs, i))
      return fn.emitError("expected a unique disjoint saved output at index ")
             << i;
    BlockArgument output = fn.getArgument(i);
    SmallVector<tt::StoreOp> stores;
    if (findInvalidUse<tt::StoreOp>(output, &stores) || stores.empty())
      return fn.emitError("expected a write-only saved output at index ") << i;

    // An unrolled program can save a separate statistic for each row.
    // Check all sites together: per-site injectivity would allow one
    // row's statistic to overwrite another program's saved result.
    if (!options.gradientGrid.empty() &&
        llvm::all_of(stores,
                     [&](tt::StoreOp store) {
                       return store->getBlock() == output.getOwner();
                     }) &&
        enzyme::areDisjointTritonStores(stores, output, options.gradientGrid,
                                        options.gradientConstants))
      for (auto store : stores)
        reuseSavedValue(store, output, options);
    // Suppress the primal writes even if we could not identify a value.
    for (tt::StoreOp store : stores)
      store.erase();
  }
  return success();
}

// A dot JVP updating two loop carries often ends with
//   t = dot(dA, B, dC),  dD = dot(A, dB, t),  D = dot(A, B, C).
// Put D first so B dies at t, before the second tangent product. Keep
// the order of accumulation within dD. Adjacency and the single uses
// of t and dD rule out a dependency of D on either operation.
struct SchedulePrimalDot : OpRewritePattern<tt::DotOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tt::DotOp dot,
                                PatternRewriter &b) const override {
    if (!dot->hasOneUse())
      return failure();
    auto yield = dyn_cast<scf::YieldOp>(*dot->user_begin());
    auto last = dyn_cast_or_null<tt::DotOp>(dot->getPrevNode());
    if (!yield || !isa<scf::ForOp, scf::WhileOp>(yield->getParentOp()) ||
        !last || !last->hasOneUse() || *last->user_begin() != yield ||
        last.getA() != dot.getA())
      return failure();
    auto first = last.getC().getDefiningOp<tt::DotOp>();
    if (!first || first != last->getPrevNode() || !first->hasOneUse() ||
        first.getB() != dot.getB() ||
        !llvm::hasNItems(dot.getA().getUses(), 2) ||
        !llvm::hasNItems(dot.getB().getUses(), 2))
      return failure();
    b.moveOpBefore(dot, first);
    return success();
  }
};

// In the reverse of a polynomial in half precision, many FP32 terms can
// be rounded before propagating through the product rule. Accumulate an
// isolated fast sum in FP32. Strict products (e.g. the original powers)
// remain narrow, and the update to the gradient retains its original type.
static void widenPointwiseGradient(tt::AtomicRMWOp atomic,
                                   const Options &options) {
  if (atomic.getAtomicRmwOp() != tt::RMWOp::FADD || !atomic->use_empty())
    return;
  Value root = atomic.getVal();
  auto ty = dyn_cast<RankedTensorType>(root.getType());
  if (!ty || (!ty.getElementType().isF16() && !ty.getElementType().isBF16()) ||
      !fastBinary<arith::AddFOp>(root))
    return;
  BlockArgument arg = kernelArgument(atomic.getPtr(), options.function);
  if (!arg || !llvm::is_contained(options.gradientArgs, arg.getArgNumber()))
    return;
  constexpr auto fast = arith::FastMathFlags::fast;
  SmallVector<Value> work{root};
  llvm::SmallPtrSet<Operation *, 16> nodes;
  SmallVector<Operation *> arithmetic;
  DenseMap<Value, Value> wide;
  while (!work.empty()) {
    Value term = work.pop_back_val();
    Operation *op = term.getDefiningOp();
    if (!op || op->getBlock() != atomic->getBlock() || nodes.contains(op))
      continue;
    if (fastBinary<arith::AddFOp>(term) || fastBinary<arith::MulFOp>(term)) {
      nodes.insert(op);
      arithmetic.push_back(op);
      llvm::append_range(work, op->getOperands());
    } else if (auto trunc = dyn_cast<arith::TruncFOp>(op);
               trunc && trunc.getFastmath() == fast &&
               !trunc.getRoundingmode() &&
               getElementTypeOrSelf(trunc.getIn().getType()).isF32()) {
      nodes.insert(op);
      wide[term] = trunc.getIn();
    }
  }
  if (wide.size() < 2)
    return;
  for (Operation *node : nodes)
    for (Operation *user : node->getUsers())
      if (user != atomic && !nodes.contains(user))
        return;

  // Build in definition order so shared partials are promoted only once.
  llvm::sort(arithmetic,
             [](auto *a, auto *b) { return a->isBeforeInBlock(b); });
  OpBuilder b(atomic);
  auto fp32 = ty.clone(b.getF32Type());
  auto promote = [&](Value term) -> Value {
    Value &v = wide[term];
    if (!v)
      v = arith::ExtFOp::create(b, term.getLoc(), fp32, term);
    return v;
  };
  for (Operation *op : arithmetic) {
    Value x = promote(op->getOperand(0)), y = promote(op->getOperand(1));
    Value &v = wide[op->getResult(0)];
    if (isa<arith::AddFOp>(op))
      v = arith::AddFOp::create(b, op->getLoc(), x, y, fast);
    else
      v = arith::MulFOp::create(b, op->getLoc(), x, y, fast);
  }
  atomic.getValMutable().assign(
      arith::TruncFOp::create(b, root.getLoc(), ty, wide.lookup(root)));
}

// Reverse broadcasting can add the lanes in the primal's narrow precision
// before widening the result for a shared FP32 gradient. Widen each term
// instead. Do this only for the final sum into an explicit gradient buffer.
struct WidenGradientSum : OpRewritePattern<arith::ExtFOp> {
  const Options &options;
  WidenGradientSum(MLIRContext *ctx, const Options &options)
      : OpRewritePattern(ctx), options(options) {}

  // Row-at-a-time primals use a loop carry rather than tt.reduce.
  // Only widen an isolated sum with a zero initial value. Neither the
  // current partial nor the narrow final result may be observed elsewhere.
  static LogicalResult widenLoop(arith::ExtFOp ext, scf::ForOp loop,
                                 PatternRewriter &b) {
    Value result = ext.getIn();
    auto elem = getElementTypeOrSelf(result.getType());
    if ((!elem.isF16() && !elem.isBF16()) || !result.hasOneUse())
      return failure();
    unsigned i = cast<OpResult>(result).getResultNumber();
    auto acc = loop.getRegionIterArg(i);
    auto add = loop.getBody()
                   ->getTerminator()
                   ->getOperand(i)
                   .getDefiningOp<arith::AddFOp>();
    if (!add || !acc.hasOneUse() || !add->hasOneUse() ||
        (add.getLhs() != acc && add.getRhs() != acc) || add.getRoundingmode() ||
        !arith::bitEnumContainsAll(add.getFastmath(),
                                   arith::FastMathFlags::reassoc) ||
        !matchPattern(loop.getInitArgs()[i], m_PosZeroFloat()))
      return failure();

    b.setInsertionPoint(loop);
    SmallVector<Value> init(loop.getInitArgs());
    init[i] = arith::ConstantOp::create(b, loop.getLoc(),
                                        b.getZeroAttr(ext.getType()));
    auto wide = scf::ForOp::create(b, loop.getLoc(), loop.getLowerBound(),
                                   loop.getUpperBound(), loop.getStep(), init);
    wide->setAttrs(loop->getAttrs());
    bool left = add.getLhs() == acc;
    b.mergeBlocks(loop.getBody(), wide.getBody(),
                  wide.getBody()->getArguments());
    b.setInsertionPoint(add);
    Value term = arith::ExtFOp::create(b, ext.getLoc(), ext.getType(),
                                       left ? add.getRhs() : add.getLhs());
    Value carry = wide.getRegionIterArg(i);
    b.replaceOpWithNewOp<arith::AddFOp>(add, left ? carry : term,
                                        left ? term : carry, add.getFastmath());
    b.replaceOp(ext, wide.getResult(i));
    b.replaceOp(loop, wide.getResults());
    return success();
  }

  LogicalResult matchAndRewrite(arith::ExtFOp ext,
                                PatternRewriter &b) const override {
    if (!getElementTypeOrSelf(ext.getType()).isF32() ||
        ext.getFastmath() != arith::FastMathFlags::fast || !ext->hasOneUse())
      return failure();
    auto atomic = dyn_cast<tt::AtomicRMWOp>(*ext->user_begin());
    if (!atomic || atomic.getAtomicRmwOp() != tt::RMWOp::FADD ||
        atomic.getVal() != ext || !atomic->use_empty())
      return failure();
    BlockArgument arg = kernelArgument(atomic.getPtr(), options.function);
    if (!arg || !llvm::is_contained(options.gradientArgs, arg.getArgNumber()))
      return failure();
    if (auto loop = ext.getIn().getDefiningOp<scf::ForOp>())
      return widenLoop(ext, loop, b);
    auto sum = ext.getIn().getDefiningOp<tt::ReduceOp>();
    if (!sum || !sum->hasOneUse() || sum.getNumOperands() != 1 ||
        !enzyme::triton_detail::reduces<arith::AddFOp>(sum, sum.getOperand(0),
                                                       sum.getAxis()))
      return failure();
    auto input = sum.getOperand(0);
    auto ty = cast<RankedTensorType>(input.getType());
    // A broadcast pullback often has a redundant sum(expand_dims(...))
    // around the actual sum. Let FoldExpandedSum remove it first, even
    // when visiting uses before definitions.
    if (ty.getDimSize(sum.getAxis()) == 1)
      return failure();
    Type elt = ty.getElementType();
    if (!elt.isBF16() && !elt.isF16())
      return failure();
    auto wide = ty.clone(b.getF32Type());
    auto terms = arith::ExtFOp::create(b, ext.getLoc(), wide, input);
    b.replaceOp(
        ext, enzyme::triton_detail::sum(b, sum.getLoc(), terms, sum.getAxis()));
    return success();
  }
};

// Detach this use only. Other users of the same SSA value remain active.
struct LowerStopGradient : OpRewritePattern<tt::ExternElementwiseOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tt::ExternElementwiseOp op,
                                PatternRewriter &b) const override {
    if (!enzyme::triton_detail::isValueMarker(
            op, "__enzyme_triton_stop_gradient", 1))
      return failure();
    b.replaceOpWithNewOp<enzyme::IgnoreDerivativesOp>(op, op.getType(),
                                                      op.getOperand(0));
    return success();
  }
};

// The cotangent is routed to the original expression during AD. Only
// now can we replace its primal uses and drop any redundant computation.
struct LowerSavedValue : OpRewritePattern<tt::ExternElementwiseOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tt::ExternElementwiseOp op,
                                PatternRewriter &b) const override {
    if (!enzyme::triton_detail::isSavedValue(op))
      return failure();
    b.replaceOp(op, op.getOperand(1));
    return success();
  }
};

// The reverse ABI normally pairs pointers of the same type. A caller with
// a separate FP32 accumulator can keep the original narrow input. Check
// the full use graph before changing a type. Seeds, in-place updates and
// escaped pointers need a different ABI and must fail closed.
static LogicalResult
widenGradientBuffers(tt::FuncOp fn, const Options &options,
                     SmallVectorImpl<Operation *> &updates) {
  if (options.fp32GradientArgs.empty())
    return success();

  SmallVector<Value> pointers;
  llvm::SmallDenseSet<int64_t> seen;
  for (int64_t i : options.fp32GradientArgs) {
    if (!seen.insert(i).second || !llvm::is_contained(options.gradientArgs, i))
      return fn.emitError("expected a unique gradient argument for "
                          "fp32-gradient-args at index ")
             << i;
    BlockArgument arg = fn.getArgument(i);
    auto ptr = cast<tt::PointerType>(arg.getType());
    auto elem = ptr.getPointeeType();
    if (!elem.isBF16() && !elem.isF16())
      return fn.emitError("expected an FP16 or BF16 gradient pointer at index ")
             << i;
    pointers.push_back(arg);
  }

  for (size_t i = 0; i != pointers.size(); ++i) {
    Value ptr = pointers[i];
    for (OpOperand &use : ptr.getUses()) {
      Operation *op = use.getOwner();
      if (use.getOperandNumber() != 0)
        return op->emitError("unexpected use of an FP32 gradient pointer");
      if (enzyme::triton_detail::isAddressOp(op) ||
          isa<tt::MakeTensorDescOp>(op)) {
        pointers.push_back(op->getResult(0));
        continue;
      }
      if (auto atomic = dyn_cast<tt::AtomicRMWOp>(op)) {
        if (atomic.getAtomicRmwOp() == tt::RMWOp::FADD && op->use_empty()) {
          updates.push_back(op);
          continue;
        }
      } else if (auto reduce = dyn_cast<tt::DescriptorReduceOp>(op)) {
        if (reduce.getKind() == tt::DescriptorReduceKind::ADD) {
          updates.push_back(op);
          continue;
        }
      }
      return op->emitError(
          "FP32 gradient storage requires additive input gradients");
    }
  }

  Type fp32 = Float32Type::get(fn.getContext());
  for (Value ptr : pointers) {
    if (auto desc = dyn_cast<tt::TensorDescType>(ptr.getType())) {
      if (desc.getSharedLayout())
        return fn.emitError("cannot widen a descriptor after layout selection");
      ptr.setType(tt::TensorDescType::get(desc.getShape(), fp32, Attribute{}));
      continue;
    }
    auto base = cast<tt::PointerType>(getElementTypeOrSelf(ptr.getType()));
    Type wide = tt::PointerType::get(fp32, base.getAddressSpace());
    if (auto tile = dyn_cast<RankedTensorType>(ptr.getType()))
      wide = tile.clone(wide);
    ptr.setType(wide);
  }
  fn.setFunctionType(FunctionType::get(fn.getContext(),
                                       fn.getBody().front().getArgumentTypes(),
                                       fn.getFunctionType().getResults()));

  // Preserve the original rounding until TensorCoreReduce has seen the
  // complete product, including any inverse transpose or paired addition.
  for (Operation *op : updates) {
    OpBuilder b(op);
    Value val = op->getOperand(1);
    Type wide = fp32;
    if (auto tile = dyn_cast<RankedTensorType>(val.getType()))
      wide = tile.clone(fp32);
    // The synthesized extension is the one the explicit FP32 input
    // workaround used to provide. Give it the same reduction policy.
    auto flags = options.widenGradientSums ? arith::FastMathFlags::fast
                                           : arith::FastMathFlags::none;
    auto ext = arith::ExtFOp::create(
        b, op->getLoc(), wide, val,
        arith::FastMathFlagsAttr::get(b.getContext(), flags));
    op->setOperand(1, ext);
    if (isa<tt::AtomicRMWOp>(op))
      op->getResult(0).setType(wide);
  }
  return success();
}

// A load followed by an FP32 extension contributes an FP32 adjoint.
// Omit its final conversion back to the primal's storage type.
static void dropGradientRoundTrips(ArrayRef<Operation *> updates) {
  for (Operation *op : updates) {
    auto ext = op->getOperand(1).getDefiningOp<arith::ExtFOp>();
    if (!ext)
      continue;
    auto trunc = ext.getIn().getDefiningOp<arith::TruncFOp>();
    if (trunc && !trunc.getRoundingmode() &&
        trunc.getIn().getType() == ext.getType())
      op->setOperand(1, trunc.getIn());
  }
}

static LogicalResult populateTritonPatterns(RewritePatternSet &patterns,
                                            tt::FuncOp fn,
                                            const Options &options) {
  patterns.add<LowerStopGradient>(patterns.getContext());
  // Enzyme can mark generated arithmetic fast independently of the
  // caller's math policy. Require permission to regroup the products.
  if (options.reassociateGradientProducts && !options.function.empty())
    patterns.add<ReuseScaledProduct, FoldRepeatedProduct>(
        patterns.getContext());
  if (options.lowerSavedValues)
    patterns.add<LowerSavedValue>(patterns.getContext());
  if (options.widenGradientSums && !options.gradientArgs.empty())
    patterns.add<WidenGradientSum>(patterns.getContext(), options);
  if (options.cudaAtomicAdd) {
    patterns.add<CountPredicates>(patterns.getContext());
    if (!options.gradientArgs.empty())
      patterns.add<ReloadIndexedElement, PredicateRowLoad>(
          patterns.getContext(), options);
    patterns.add<ScalarizeTieWeights>(patterns.getContext(),
                                      !options.gradientArgs.empty(),
                                      !options.zeroedArgs.empty());
  }
  if (!options.gradientGrid.empty())
    patterns.add<RecomposeIndex>(patterns.getContext(), fn, options);
  if (options.function.empty())
    patterns.add<PromoteTrivialLoop>(patterns.getContext());
  patterns.add<CanonicalizePointerInduction, ReduceLoopRows, SchedulePrimalDot>(
      patterns.getContext());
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
                                   options.noaliasArgs, /*benefit=*/1,
                                   options.tensorCoreReduce);

  bool tiled = !options.gradientArgs.empty() || !options.gradientGrid.empty() ||
               !options.gradientConstants.empty();
  if (tiled) {
    if (options.gradientArgs.empty() || options.gradientGrid.size() != 3 ||
        llvm::any_of(options.gradientGrid,
                     [](int64_t n) { return n <= 0 || n > INT32_MAX; }))
      return fn.emitError(
          "gradient-args requires three positive i32 gradient-grid bounds");
    if (options.gradientConstants.size() % 2)
      return fn.emitError("gradient-constants requires index/value pairs");
    llvm::SmallDenseSet<int64_t> seen;
    for (size_t i = 0; i < options.gradientConstants.size(); i += 2) {
      int64_t index = options.gradientConstants[i];
      if (index < 0 || index >= fn.getNumArguments() ||
          !fn.getArgument(index).getType().isInteger(32) ||
          !llvm::isInt<32>(options.gradientConstants[i + 1]) ||
          !seen.insert(index).second)
        return fn.emitError("expected a unique i32 gradient constant at index ")
               << index;
    }
    for (int64_t index : options.gradientArgs)
      if (index < 0 || index >= fn.getNumArguments() ||
          !isa<tt::PointerType>(fn.getArgument(index).getType()))
        return fn.emitError("expected a gradient pointer at index ") << index;
    for (int64_t index : options.zeroedArgs)
      if (!llvm::is_contained(options.gradientArgs, index))
        return fn.emitError("zeroed-args must be a subset of gradient-args");
    enzyme::addRemoveTritonAtomics(
        patterns, fn.getName(), options.gradientArgs, options.gradientGrid,
        options.gradientConstants, options.zeroedArgs, options.fp32AtomicFtz,
        options.cudaAtomicAdd, /*benefit=*/1, options.noaliasArgs,
        options.reduceUniformAtomics);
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
                                   options.columnTiles, options.fp32AtomicFtz,
                                   options.cudaAtomicAdd);
  }

  if (options.simplifyRmsJvp)
    enzyme::addSimplifyRmsJvp(patterns);
  if (options.detachAttentionShift)
    enzyme::addDetachAttentionShift(patterns);
  if (options.expandPaddedDots)
    enzyme::addExpandPaddedDots(patterns);
  if (options.detachSoftmaxShift)
    enzyme::addDetachSoftmaxShift(patterns);
  else
    patterns.add<ExpandLogSoftmax, ExpandStableSigmoid>(patterns.getContext());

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

  // The pre-AD indices refer to the sole TTIR entry of the AD request.
  if (!options.polynomialOutputArgs.empty() && options.function.empty()) {
    auto functions = module.getOps<tt::FuncOp>();
    if (llvm::hasSingleElement(functions))
      enzyme::shareTritonPolynomialProducts(*functions.begin(),
                                            options.polynomialOutputArgs);
  }
  // Keep folding and dead-code elimination inside TTIR. In particular, a
  // surrounding module may contain StableHLO and unrelated functions.
  auto run = [&](tt::FuncOp fn) -> LogicalResult {
    if (options.packWideColumnSums)
      enzyme::packTritonColumnSums(fn);
    RewritePatternSet patterns(module.getContext());
    if (failed(populateTritonPatterns(patterns, fn, options)))
      return failure();
    // Expose full tiles and unreachable tail branches to the regular folds.
    if (!options.gradientGrid.empty()) {
      // Collapse early exits exposed by launch bounds before the single-block
      // writer analysis examines stores and atomics.
      if (!fn.getBody().hasOneBlock()) {
        cf::CondBranchOp::getCanonicalizationPatterns(patterns, fn.getContext());
        cf::BranchOp::getCanonicalizationPatterns(patterns, fn.getContext());
      }
      IRRewriter rewriter(fn.getContext());
      for (auto [mask, value] : enzyme::getTritonConstantMasks(
               fn, options.gradientGrid, options.gradientConstants)) {
        rewriter.setInsertionPoint(mask.getDefiningOp());
        TypedAttr attr = rewriter.getBoolAttr(value);
        if (auto type = dyn_cast<RankedTensorType>(mask.getType()))
          attr = SplatElementsAttr::get(type, attr);
        rewriter.replaceOpWithNewOp<arith::ConstantOp>(mask.getDefiningOp(),
                                                       attr);
      }
    }
    if (options.lowerSavedValues && options.reuseSavedRsqrt)
      fn.walk([](tt::ExternElementwiseOp marker) { reuseMarkedRsqrt(marker); });
    if (options.widenGradientSums && !options.gradientArgs.empty())
      fn.walk([&](tt::AtomicRMWOp op) { widenPointwiseGradient(op, options); });
    SmallVector<Operation *> wideUpdates;
    if (failed(widenGradientBuffers(fn, options, wideUpdates)))
      return failure();
    // Inspect gradient contributions before the writer proof turns an
    // atomic add into a store. The greedy pass cleans up the bypassed casts.
    if (options.tensorCoreReduce && !options.gradientArgs.empty())
      enzyme::narrowTritonAtomicDots(fn, options.gradientArgs,
                                     options.narrowCarriedDotInputs,
                                     options.narrowPairedDotInputs,
                                     options.narrowNegatedDotInputs);
    dropGradientRoundTrips(wideUpdates);
    if (failed(applyPatternsGreedily(fn, std::move(patterns), config)))
      return fn.emitError("enzyme-triton-opt did not converge");
    // The pointer activity describes the primal signature only. Do not
    // propagate it onto the differentiated function.
    if (options.detachAttentionShift || options.detachSoftmaxShift)
      for (unsigned i = 0; i < fn.getNumArguments(); ++i)
        fn.removeArgAttr(i, enzyme::triton_detail::primalOnly);
    if (failed(removeSavedOutputStores(fn, options)))
      return failure();
    // Replay first. Cross-program reductions can reread immutable tiles,
    // but cannot reuse the original program's tape. Widen the exposed
    // loop carries only after ownership has been established.
    const bool analyzed = !options.gradientGrid.empty() &&
                          hasOnlyKnownAccesses(fn, /*checkLoads=*/true);
    if (analyzed) {
      // A disposable seed may be disjoint even when its element type
      // is ineligible for the gradient atomic optimization (e.g. f64).
      llvm::SmallSetVector<int64_t, 8> disjoint;
      disjoint.insert(options.gradientArgs.begin(), options.gradientArgs.end());
      disjoint.insert(options.noaliasArgs.begin(), options.noaliasArgs.end());
      llvm::SetVector<Operation *> barriers;
      for (int64_t index : disjoint)
        removeDeadSeedClears(fn.getArgument(index), options.gradientGrid,
                             options.gradientConstants, barriers);
      if (!barriers.empty() && independentGradientWrites(fn, options))
        for (Operation *barrier : barriers)
          barrier->erase();
    }
    // Only seed disjointness may consider mutually exclusive entry arms.
    const bool knownAccesses = analyzed && fn.getBody().hasOneBlock();
    if (!options.tensorCoreReduce && !options.rollFP32Dots &&
        !options.cachePrimalExp && !options.foldZeroSumProjections &&
        !knownAccesses && options.savedOutputArgs.empty() &&
        !options.lowerSavedValues)
      return success();
    if (options.tensorCoreReduce && knownAccesses) {
      SmallVector<int64_t> immutable(options.readonlyArgs);
      llvm::append_range(immutable, options.noaliasArgs);
      enzyme::splitTritonAtomicReductions(
          fn, options.gradientArgs, options.gradientGrid,
          options.gradientConstants, options.zeroedArgs, immutable,
          options.cudaAtomicAdd);
    }
    // Splitting has finished changing which elements are written. Prove
    // coverage before gradient motion, which preserves that set and can
    // introduce a read of a value written earlier in the same program.
    if (knownAccesses && !options.zeroedArgs.empty() &&
        hasOnlyKnownAccesses(fn, /*checkLoads=*/true)) {
      for (int64_t i : options.zeroedArgs) {
        SmallVector<tt::StoreOp> stores;
        auto arg = fn.getArgument(i);
        if (findInvalidUse<tt::StoreOp>(arg, &stores))
          continue;
        if (auto count = enzyme::getTritonWrittenElements(
                stores, arg, options.gradientGrid, options.gradientConstants))
          fn.setArgAttr(i, "enzyme.written_elements",
                        Builder(fn.getContext()).getI64IntegerAttr(*count));
      }
    }
    RewritePatternSet reductions(module.getContext());
    // Give the scaled-square and power folds the original chain first.
    if (options.reassociateGradientProducts && !options.function.empty() &&
        !options.gradientArgs.empty())
      reductions.add<FactorGradient>(module.getContext());
    if (options.foldZeroSumProjections)
      reductions.add<FoldZeroSumProjection>(module.getContext());
    if (options.cachePrimalExp)
      reductions.add<SaveCenteredExponentials, SavePrimalExp>(
          module.getContext());
    if (options.rollFP32Dots)
      enzyme::addRollFP32Dots(reductions);
    if (options.lowerSavedValues)
      reductions.add<DropUnreadTape>(module.getContext());
    // A single-writer atomic has now become a plain gradient store.
    if (knownAccesses) {
      enzyme::triton_detail::addReduceStateAdjoint(reductions, options);
      reductions.add<MoveGradientToForward>(module.getContext(), options);
    }
    if (knownAccesses && options.cudaAtomicAdd)
      reductions.add<PromoteScalarHistory>(module.getContext());
    if (knownAccesses && options.cudaAtomicAdd && options.scheduleLoopLoads > 1)
      reductions.add<PromoteVectorHistory>(module.getContext());
    if (options.tensorCoreReduce) {
      enzyme::addTensorCoreReduce(reductions, fn.getName());
      reductions.add<SaveTruncatedState>(module.getContext());
      // Widening a half-precision carry can expose another FP32 row sum.
      reductions.add<ReduceLoopRows>(module.getContext());
    }
    if (failed(applyPatternsGreedily(fn, std::move(reductions), config)))
      return fn.emitError("enzyme-triton-opt reductions did not converge");
    if (options.reassociateGradientProducts && options.cudaAtomicAdd)
      shareGradientDivisors(fn);
    specializeWideDivisors(fn, options);
    // Schedule once, after replay and gradient motion have exposed the
    // independent loads. Unrolling earlier obscures the paired sweeps.
    if (options.scheduleLoopLoads && knownAccesses)
      enzyme::scheduleTritonLoopLoads(fn, options);
    if (options.cudaAtomicAdd && knownAccesses) {
      removeLoopSeedClears(fn, options);
      if (options.scheduleLoopLoads)
        specializeMatrixBounds(fn, options);
      specializeFullVectorTiles(fn);
    }
    return success();
  };

  if (!options.function.empty()) {
    auto fn = module.lookupSymbol<tt::FuncOp>(options.function);
    if (!fn || fn.isExternal())
      return module.emitError("expected a defined tt.func named '")
             << options.function << "'";
    return run(fn);
  }

  if (!options.gradientArgs.empty() || !options.gradientGrid.empty() ||
      !options.gradientConstants.empty())
    return module.emitError("gradient-args requires a function name");

  if (!options.zeroedArgs.empty())
    return module.emitError("zeroed-args requires a function name");

  if (!options.readonlyArgs.empty())
    return module.emitError("readonly-args requires a function name");

  if (!options.fp32GradientArgs.empty())
    return module.emitError("fp32-gradient-args requires a function name");
  if (options.lowerSavedValues)
    return module.emitError("lower-saved-values requires a function name");
  if (!options.savedOutputArgs.empty())
    return module.emitError("saved-output-args requires a function name");

  if (!options.noaliasArgs.empty())
    return module.emitError("noalias-args requires a function name");

  if (options.scheduleLoopLoads)
    return module.emitError("schedule-loop-loads requires a function name");

  if (options.foldZeroSumProjections)
    return module.emitError("fold-zero-sum-projections requires a function name");

  if (options.cachePrimalExp)
    return module.emitError("cache-primal-exp requires a function name");

  if (options.rollFP32Dots)
    return module.emitError("roll-fp32-dots requires a function name");

  if (options.tensorCoreReduce)
    return module.emitError("tensor-core-reduce requires a function name");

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

#if ENZYME_JAX_ENABLE_TRITON
  void getDependentDialects(DialectRegistry &registry) const override {
    Base::getDependentDialects(registry);
    registry
        .insert<enzymexla::triton_ext::TritonExtDialect, math::MathDialect>();
  }
#endif

  void runOnOperation() override {
    enzyme::EnzymeTritonOptPassOptions options;
    options.max_iterations = max_iterations;
    options.top_down = top_down;
    options.foldExpandedSum = foldExpandedSum;
    options.function = function;
    options.readonlyArgs.assign(readonlyArgs.begin(), readonlyArgs.end());
    options.noaliasArgs.assign(noaliasArgs.begin(), noaliasArgs.end());
    options.lowerSavedValues = lowerSavedValues;
    options.reuseSavedLSE = reuseSavedLSE;
    options.reuseSavedRsqrt = reuseSavedRsqrt;
    options.reduceUniformAtomics = reduceUniformAtomics;
    options.widenGradientSums = widenGradientSums;
    options.packWideColumnSums = packWideColumnSums;
    options.reassociateGradientProducts = reassociateGradientProducts;
    options.polynomialOutputArgs.assign(polynomialOutputArgs.begin(),
                                        polynomialOutputArgs.end());
    options.fp32GradientArgs.assign(fp32GradientArgs.begin(),
                                    fp32GradientArgs.end());
    options.savedOutputArgs.assign(savedOutputArgs.begin(),
                                   savedOutputArgs.end());
    options.gradientArgs.assign(gradientArgs.begin(), gradientArgs.end());
    options.gradientGrid.assign(gradientGrid.begin(), gradientGrid.end());
    options.gradientConstants.assign(gradientConstants.begin(),
                                     gradientConstants.end());
    options.cudaAtomicAdd = cudaAtomicAdd;
    options.zeroedArgs.assign(zeroedArgs.begin(), zeroedArgs.end());
    options.widthArgs.assign(widthArgs.begin(), widthArgs.end());
    options.rowWidth = rowWidth;
    options.columnTiles = columnTiles;
    options.fp32AtomicFtz = fp32AtomicFtz;
    options.tensorCoreReduce = tensorCoreReduce;
    options.rollFP32Dots = rollFP32Dots;
    options.cachePrimalExp = cachePrimalExp;
    options.foldZeroSumProjections = foldZeroSumProjections;
    options.narrowCarriedDotInputs = narrowCarriedDotInputs;
    options.narrowPairedDotInputs = narrowPairedDotInputs;
    options.narrowNegatedDotInputs = narrowNegatedDotInputs;
    options.scheduleLoopLoads = scheduleLoopLoads;
    options.simplifyRmsJvp = simplifyRmsJvp;
    options.detachAttentionShift = detachAttentionShift;
    options.expandPaddedDots = expandPaddedDots;
    options.detachSoftmaxShift = detachSoftmaxShift;

    if (failed(optimize(getOperation(), options)))
      signalPassFailure();
  }
};
} // namespace
