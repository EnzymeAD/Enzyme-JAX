//===- ScheduleTritonLoads.cpp - Schedule TTIR loads after AD --------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#if ENZYME_JAX_ENABLE_TRITON
#include "Enzyme/MLIR/Dialect/Ops.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "src/enzyme_ad/jax/Analysis/TritonAtomicAccess.h"
#include "src/enzyme_ad/jax/Implementations/TritonPointerUtils.h"
#include "src/enzyme_ad/jax/Passes/EnzymeTritonPatterns.h"
#include "src/enzyme_ad/jax/Passes/Passes.h"
#include "src/enzyme_ad/jax/Passes/TritonLoopTape.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetVector.h"
#include <algorithm>

using namespace mlir;
namespace {
namespace tt = mlir::triton;
using Options = enzyme::EnzymeTritonOptPassOptions;

// Static unrolling of a row reduction leaves the primal for all rows
// live at the first reverse row. Sink the immutable slices of that prefix
// to their first uses, in operand order. Shared weights stay shared.
static void delayReductionRows(tt::FuncOp fn, const Options &opts) {
  using namespace enzyme::triton_detail;
  Block &entry = fn.getBody().front();
  auto sums = entry.getOps<tt::ReduceOp>();
  if (sums.empty() || llvm::hasSingleElement(sums) ||
      llvm::any_of(sums, [](tt::ReduceOp op) {
        return op.getNumResults() != 1 ||
               !isa<FloatType>(op->getResult(0).getType()) ||
               !isa_and_nonnull<arith::AddFOp>(op.getSingleCombiner());
      }))
    return;

  // The last vector read before the first reduction normally fetches
  // that row's cotangent. Leave that read and the reverse schedule in
  // place. Look for another such row after this reduction.
  auto sum = *sums.begin();
  tt::LoadOp start;
  bool repeated = false;
  for (Operation &op : entry) {
    if (auto load = dyn_cast<tt::LoadOp>(op)) {
      if (load.getIsVolatile() || load.getCachePolicyAttr())
        return;
      auto ty = dyn_cast<RankedTensorType>(load.getType());
      if (ty && ty.getRank() == 1 && isa<FloatType>(ty.getElementType())) {
        if (op.isBeforeInBlock(sum))
          start = load;
        else if (start &&
                 pointerRoot(load.getPtr()) == pointerRoot(start.getPtr()))
          repeated = true;
      }
      continue;
    }
    if (isa<tt::StoreOp, tt::ReturnOp>(op))
      continue;
    if (auto rmw = dyn_cast<tt::AtomicRMWOp>(op)) {
      if (rmw.getSem() != tt::MemSemantic::RELAXED)
        return;
      continue;
    }
    if ((op.getNumRegions() && !isa<tt::ReduceOp>(op)) ||
        !isMemoryEffectFree(&op))
      return;
  }
  if (!repeated)
    return;

  llvm::SmallDenseSet<Value> checked;
  llvm::DenseSet<Operation *> pending;
  for (Operation &op : entry) {
    if (&op == start)
      break;
    if (auto load = dyn_cast<tt::LoadOp>(op)) {
      if (checked.insert(pointerRoot(load.getPtr())).second &&
          !isImmutableInput(load.getPtr(), fn.getName(), opts.readonlyArgs,
                            opts.noaliasArgs))
        return;
    } else if (!isa<tt::SplatOp, tt::AddPtrOp>(op) &&
               op.getName().getDialectNamespace() != "arith" &&
               op.getName().getDialectNamespace() != "math")
      continue;
    if (op.use_empty() || op.getNumOperands() == 0)
      continue;
    if (llvm::any_of(op.getUsers(), [&](Operation *user) {
          return user->getBlock() != &entry;
        }))
      return;
    pending.insert(&op);
  }

  if (checked.empty())
    return;
  // Emit each pending slice just before the first fixed user. Use an
  // explicit stack for long chains from static unrolling.
  SmallVector<Operation *> stack;
  for (Operation &op : entry) {
    if (pending.contains(&op))
      continue;
    stack.push_back(&op);
    while (!stack.empty()) {
      auto *next = stack.back();
      auto operands = next->getOperands();
      auto it = llvm::find_if(operands, [&](Value v) {
        return pending.contains(v.getDefiningOp());
      });
      if (it != operands.end()) {
        stack.push_back((*it).getDefiningOp());
        continue;
      }
      stack.pop_back();
      if (pending.erase(next))
        next->moveBefore(&op);
    }
  }
}

// The reverse of a product preceding a scan can replay both input tiles
// before the sweep even when its two dots come after the sweep. Keeping
// those tiles live in the loop can cause spills on every iteration. Delay
// only immutable reads that have no other consumer or synchronization.
static void delayPostLoopInputs(tt::FuncOp fn, const Options &opts) {
  Block &entry = fn.getBody().front();
  auto loops = entry.getOps<scf::ForOp>();
  if (!llvm::hasSingleElement(loops))
    return;
  auto loop = *loops.begin();
  if (loop.getBody()->getOps<tt::DotOp>().empty() ||
      llvm::none_of(entry.getOps<tt::DotOp>(),
                    [&](tt::DotOp dot) { return loop->isBeforeInBlock(dot); }))
    return;

  auto sync = fn.walk([](Operation *op) {
    if (isa<gpu::BarrierOp, tt::gpu::BarrierOp, tt::AtomicCASOp>(op))
      return WalkResult::interrupt();
    if (auto update = dyn_cast<tt::AtomicRMWOp>(op))
      if (update.getSem() != tt::MemSemantic::RELAXED)
        return WalkResult::interrupt();
    return WalkResult::advance();
  });
  if (sync.wasInterrupted())
    return;

  SmallVector<Operation *> loads, casts;
  for (auto load : entry.getOps<tt::LoadOp>()) {
    if (loop->isBeforeInBlock(load))
      break;
    auto ty = dyn_cast<RankedTensorType>(load.getType());
    if (!ty || ty.getRank() != 2 || load.getIsVolatile() ||
        load.getCachePolicyAttr() || !load->hasOneUse())
      continue;
    Operation *first = *load->user_begin();
    Operation *user = first;
    if (isa<arith::ExtFOp>(first) && first->getBlock() == &entry &&
        first->isBeforeInBlock(loop) && first->hasOneUse())
      user = *first->user_begin();
    if (user->getBlock() != &entry || !loop->isBeforeInBlock(user) ||
        !enzyme::triton_detail::isImmutableInput(
            load.getPtr(), fn.getName(), opts.readonlyArgs, opts.noaliasArgs))
      continue;
    loads.push_back(load);
    if (first != user)
      casts.push_back(first);
  }
  // Preserve read order and issue all loads before widening their values.
  Operation *insert = loop->getNextNode();
  for (auto *load : loads)
    load->moveBefore(insert);
  for (auto *cast : casts)
    cast->moveBefore(insert);
}

// Two reverse sweeps may use different scalings of the same FP32 seed.
// Finish its row sum and narrow the second dot operand before starting
// the first sweep. This replaces two live FP32 tiles with a vector and
// a narrow tile. Neither the reduction tree nor any memory access moves
// relative to another use of the same data.
static void prepareSecondSweep(tt::FuncOp fn) {
  Block &entry = fn.getBody().front();
  auto loops = entry.getOps<scf::ForOp>();
  if (llvm::range_size(loops) != 2)
    return;
  auto first = *loops.begin(), next = *std::next(loops.begin());
  if (first.getBody()->getOps<tt::DotOp>().empty())
    return;

  // Consider only products whose inputs are already available. The
  // reduction must be a self-contained sum, with no values captured
  // from between the two loops.
  arith::MulFOp row, scaled;
  for (Operation *op = first->getNextNode(); op != next;
       op = op->getNextNode()) {
    auto mul = dyn_cast<arith::MulFOp>(op);
    if (!mul || mul->use_empty() || mul.getResult().hasNUsesOrMore(3))
      continue;
    auto type = dyn_cast<RankedTensorType>(mul.getType());
    if (!type || type.getRank() != 2 || !type.getElementType().isF32() ||
        llvm::any_of(mul.getOperands(), [&](Value v) {
          return v.getParentBlock() != &entry ||
                 (v.getDefiningOp() &&
                  !v.getDefiningOp()->isBeforeInBlock(first));
        }))
      continue;
    Operation *use = *mul->user_begin();
    if (auto sum = dyn_cast<tt::ReduceOp>(use)) {
      auto add = dyn_cast_or_null<arith::AddFOp>(sum.getSingleCombiner());
      if (mul->hasOneUse() && use->getBlock() == &entry &&
          use->isBeforeInBlock(next) && sum.getAxis() == 1 && add &&
          sum.getRegion().front().getOperations().size() == 2)
        row = mul;
      continue;
    }
    // Before LICM the two adjoint dots may each have a private cast
    // inside the loop. Both are pure and take only the product as input.
    if (llvm::all_of(mul->getUsers(), [&](Operation *op) {
          auto cast = dyn_cast<arith::TruncFOp>(op);
          if (!cast || cast->use_empty() ||
              getElementTypeOrSelf(cast).getIntOrFloatBitWidth() != 16)
            return false;
          return llvm::all_of(cast->getUsers(), [&](Operation *dot) {
            return isa<tt::DotOp>(dot) && dot->getBlock() == next.getBody();
          });
        }))
      scaled = mul;
  }
  if (!row || !scaled || !llvm::any_of(row.getOperands(), [&](Value v) {
        return llvm::is_contained(scaled.getOperands(), v);
      }))
    return;
  scaled->moveBefore(first);
  row->moveBefore(first);
  (*row->user_begin())->moveBefore(first);
  for (auto *op : scaled->getUsers())
    op->moveBefore(first);
}

static bool isSeedClear(tt::LoadOp load, tt::StoreOp clear) {
  return load && clear && load.getPtr() == clear.getPtr() &&
         load.getMask() == clear.getMask() &&
         matchPattern(clear.getValue(), m_PosZeroFloat());
}

// A reverse loop may read and clear dY before computing independent weight
// gradients. Keeping that tile live across the dots can cause spills. Move
// the whole sequence, including an immediate widening cast, past only pure,
// independent computation. All memory operations stay in their original
// order with respect to one another and to the barrier.
static void delaySeedLoad(gpu::BarrierOp barrier) {
  auto load = dyn_cast_or_null<tt::LoadOp>(barrier->getPrevNode());
  auto clear = dyn_cast_or_null<tt::StoreOp>(barrier->getNextNode());
  if (!isSeedClear(load, clear) || load.getIsVolatile())
    return;

  SmallVector<Operation *, 4> seed{load, barrier, clear};
  auto ext = dyn_cast<arith::ExtFOp>(clear->getNextNode());
  if (ext && ext.getIn() == load.getResult())
    seed.push_back(ext);

  Operation *stop = seed.back()->getNextNode();
  bool crossesDot = false;
  for (; !stop->hasTrait<OpTrait::IsTerminator>(); stop = stop->getNextNode()) {
    if (stop->getNumRegions() || !isPure(stop) ||
        llvm::any_of(stop->getOperands(), [&](Value v) {
          return llvm::is_contained(seed, v.getDefiningOp());
        }))
      break;
    crossesDot |= isa<tt::DotOp>(stop);
  }
  if (crossesDot)
    for (Operation *op : seed)
      op->moveBefore(stop);
}

// In h[t] = f(h[t-1], load(x[t])), only the update must wait for h[t-1].
// Check the original loop before cloning anything. In particular, moving a
// load from t+1 must not cross a write to the same element at t.
static bool canSchedule(scf::ForOp loop, tt::FuncOp fn, const Options &opts,
                        int64_t group) {
  if (group <= 1 || !loop.getNumRegionIterArgs() || loop.getUnsignedCmp() ||
      !loop.getInductionVar().getType().isInteger(32) ||
      getConstantIntValue(loop.getLowerBound()) != 0 ||
      getConstantIntValue(loop.getStep()) != 1 ||
      loop->hasAttr("tt.loop_unroll_factor"))
    return false;
  auto count = enzyme::getTritonLoopBound(
      fn, loop.getUpperBound(), opts.gradientGrid, opts.gradientConstants);
  if (!count || *count < group)
    return false;

  DenseMap<BlockArgument, tt::LoadOp> loads;
  DenseMap<BlockArgument, tt::StoreOp> stores;
  DenseSet<Value> dependent;
  dependent.insert_range(loop.getRegionIterArgs());
  DenseSet<Value> tapes;
  int64_t largestTile = 0;
  bool wroteTape = false, barrier = false;
  for (Operation &op : loop.getBody()->without_terminator()) {
    // Track every operand of each load, including the mask and fallback.
    // Do not pull a nested computation (e.g. a reduction) into this slice.
    if (op.getNumRegions() || llvm::any_of(op.getOperands(), [&](Value v) {
          return dependent.contains(v);
        })) {
      if (isa<tt::LoadOp, enzyme::LoadOp>(op))
        return false;
      dependent.insert_range(op.getResults());
    }
    if (isa<enzyme::LoadOp, enzyme::StoreOp>(op)) {
      // Each allocation is private. A recurrence may save both a matrix
      // and a vector per step. Never reorder two uses of the same tape.
      Value mem = op.getOperand(isa<enzyme::LoadOp>(op) ? 0 : 1);
      if (!mem.getDefiningOp<memref::AllocOp>() || !tapes.insert(mem).second)
        return false;
      wroteTape |= isa<enzyme::StoreOp>(op);
      if (auto read = dyn_cast<enzyme::LoadOp>(op)) {
        if (auto tile =
                dyn_cast<RankedTensorType>(read.getResult().getType())) {
          if (!tile.hasStaticShape())
            return false;
          largestTile = std::max(largestTile, tile.getNumElements());
        }
      }
      continue;
    }
    if (isa<gpu::BarrierOp>(op)) {
      // Only cross the barrier of the load/clear pair checked below.
      // Keep every barrier and clear, including in the cleanup loop.
      auto load = dyn_cast_or_null<tt::LoadOp>(op.getPrevNode());
      auto clear = dyn_cast_or_null<tt::StoreOp>(op.getNextNode());
      if (barrier || !isSeedClear(load, clear))
        return false;
      barrier = true;
      continue;
    }
    if (!isa<tt::LoadOp, tt::StoreOp>(op)) {
      if ((op.getNumRegions() && !isa<tt::ReduceOp>(op)) ||
          !isMemoryEffectFree(&op))
        return false;
      continue;
    }

    auto base = dyn_cast<BlockArgument>(
        enzyme::triton_detail::pointerRoot(op.getOperand(0)));
    if (!base || base.getOwner() != &fn.getBody().front())
      return false;
    unsigned i = base.getArgNumber();
    if (!llvm::is_contained(opts.noaliasArgs, i) &&
        !llvm::is_contained(opts.gradientArgs, i) &&
        !llvm::is_contained(opts.readonlyArgs, i))
      return false;
    if (auto load = dyn_cast<tt::LoadOp>(op)) {
      if (load.getIsVolatile() || !loads.try_emplace(base, load).second)
        return false;
    } else {
      auto store = cast<tt::StoreOp>(op);
      if (!stores.try_emplace(base, store).second ||
          !enzyme::isInjectiveTritonStore(store, base, opts.gradientGrid,
                                          opts.gradientConstants))
        return false;
    }
  }
  // A no-need output can leave just the stores of multiple saved states.
  // Keep the existing single-tape heuristic for loops without global
  // stores, where grouping competes with the backend's dot pipeline.
  if (loads.size() < 2 || (stores.empty() && (!wroteTape || tapes.size() < 2)))
    return false;
  // Loading several tapes up front also extends their live ranges. Avoid
  // grouping more than 8192 elements of a state tile in this case. Four
  // 64x64 FP32 states can spill heavily even with sixteen warps.
  if (tapes.size() > 1 && largestTile > 8192 / group)
    return false;
  // A shared base is legal only for a read of exactly the lanes written
  // later in the same iteration. Injectivity rules out inter-iteration RAW.
  for (auto [base, store] : stores)
    if (auto load = loads.lookup(base))
      if (!load->isBeforeInBlock(store) || load.getPtr() != store.getPtr() ||
          load.getMask() != store.getMask())
        return false;
  return true;
}

// Gather the backward slices in dependency order. The update of each
// timestep still consumes the previous timestep's state in program order.
static void issueLoads(scf::ForOp loop) {
  Block *body = loop.getBody();
  llvm::SetVector<Operation *> early;
  auto collect = [&](auto &&self, Operation *op) -> void {
    if (!op || op->getBlock() != body || early.contains(op))
      return;
    for (Value operand : op->getOperands())
      self(self, operand.getDefiningOp());
    early.insert(op);
  };
  for (Operation &op : body->without_terminator())
    if (isa<tt::LoadOp, enzyme::LoadOp>(op))
      collect(collect, &op);
  for (Operation *op : llvm::reverse(early))
    if (op != &body->front())
      op->moveBefore(&body->front());
}
} // namespace

void mlir::enzyme::scheduleTritonLoopLoads(tt::FuncOp fn, const Options &opts) {
  if (opts.cudaAtomicAdd) {
    delayReductionRows(fn, opts);
    delayPostLoopInputs(fn, opts);
    prepareSecondSweep(fn);
  }
  for (auto loop :
       llvm::make_early_inc_range(fn.getBody().front().getOps<scf::ForOp>())) {
    // Respect tl.range(num_stages=...) over the launch configuration.
    // The autotuner chooses the load depth, independent of the state shape.
    auto stages = loop->getAttrOfType<IntegerAttr>("tt.num_stages");
    int64_t group = stages ? stages.getInt() : opts.scheduleLoopLoads;
    if (group == 1) {
      for (auto barrier :
           llvm::make_early_inc_range(loop.getBody()->getOps<gpu::BarrierOp>()))
        delaySeedLoad(barrier);
      continue;
    }
    if (!canSchedule(loop, fn, opts, group))
      continue;
    auto result = loopUnrollByFactor(loop, group, nullptr,
                                     /*shouldPromoteIfSingleIteration=*/false);
    if (failed(result) || !result->mainLoopOp)
      continue;
    issueLoads(*result->mainLoopOp);
    // The group already overlaps the requested iterations. Do not
    // pipeline multiple such groups again during TTGIR lowering.
    auto one = IntegerAttr::get(IntegerType::get(fn.getContext(), 32), 1);
    (*result->mainLoopOp)->setAttr("tt.num_stages", one);
    if (result->epilogueLoopOp)
      (*result->epilogueLoopOp)->setAttr("tt.num_stages", one);
  }
}
#endif
