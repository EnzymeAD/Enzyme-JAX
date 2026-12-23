//===- SplitAtomicReductions.cpp - Split triangular TTIR reductions ------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#if ENZYME_JAX_ENABLE_TRITON
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "src/enzyme_ad/jax/Analysis/TritonAtomicAccess.h"
#include "src/enzyme_ad/jax/Implementations/TritonPointerUtils.h"
#include "src/enzyme_ad/jax/Passes/EnzymeTritonPatterns.h"
#include "llvm/ADT/SetVector.h"

using namespace mlir;
namespace {
namespace tt = mlir::triton;
using enzyme::triton_detail::findInvalidUse;
using enzyme::triton_detail::pointerRoot;
using Schedule = enzyme::TritonReductionSchedule;
using Slice = llvm::SetVector<Operation *>;

// Follow the value all the way to kernel arguments, including computations
// outside the loop. The old program id may be hidden in a preloaded tile.
// A program-local tape or a seed cleared anywhere in the kernel cannot be
// read by another program. Writes to unrelated arguments do not matter.
static bool collect(Value value, scf::ForOp loop, ArrayRef<int64_t> immutable,
                    Slice &slice) {
  if (!value || value == loop.getInductionVar())
    return true;
  if (auto arg = dyn_cast<BlockArgument>(value))
    return arg.getOwner() == loop->getBlock();
  Operation *op = value.getDefiningOp();
  if (slice.contains(op))
    return true;
  if (op->getBlock() != loop.getBody() && op->getBlock() != loop->getBlock())
    return false;

  if (auto load = dyn_cast<tt::LoadOp>(op)) {
    auto root = dyn_cast<BlockArgument>(pointerRoot(load.getPtr()));
    if (load.getIsVolatile() || (load.getMask() && !load.getOther()) || !root ||
        root.getOwner() != loop->getBlock() ||
        !llvm::is_contained(immutable, root.getArgNumber()) ||
        findInvalidUse<tt::LoadOp>(root))
      return false;
  } else if (!isa<tt::GetProgramIdOp, tt::GetNumProgramsOp, tt::MakeRangeOp,
                  tt::SplatOp, tt::ExpandDimsOp, tt::BroadcastOp, tt::AddPtrOp,
                  tt::TransOp, tt::DotOp>(op) &&
             !isa<arith::ArithDialect>(op->getDialect())) {
    return false;
  }
  for (auto operand : op->getOperands())
    if (!collect(operand, loop, immutable, slice))
      return false;
  slice.insert(op);
  return true;
}

struct Update {
  tt::AtomicRMWOp atomic, diagonal;
  bool fresh;
};

// Try one gradient at a time. A destination must have exactly one update
// in this loop and at most one other update for the preceding diagonal.
static std::optional<Schedule>
matchUpdate(Update &update, ArrayRef<int64_t> gradients, ArrayRef<int64_t> grid,
            ArrayRef<int64_t> constants, ArrayRef<int64_t> zeroed, bool cuda) {
  auto op = update.atomic;
  auto base = dyn_cast<BlockArgument>(pointerRoot(op.getPtr()));
  if (!base || base.getOwner() != op->getParentOp()->getBlock() ||
      !llvm::is_contained(gradients, base.getArgNumber()))
    return std::nullopt;
  auto ptr = cast<tt::PointerType>(base.getType());
  auto elem = ptr.getPointeeType();
  update.fresh = llvm::is_contained(zeroed, base.getArgNumber());
  if (ptr.getAddressSpace() != tt::PtrAddrSpace::Global ||
      (!elem.isF16() && !elem.isBF16()) || (!update.fresh && !cuda))
    return std::nullopt;

  SmallVector<tt::AtomicRMWOp> sites;
  if (findInvalidUse<tt::AtomicRMWOp>(base, &sites) || sites.size() > 2)
    return std::nullopt;
  for (auto site : sites) {
    if (site.getAtomicRmwOp() != tt::RMWOp::FADD ||
        site.getSem() != tt::MemSemantic::RELAXED ||
        site.getScope() != tt::MemSyncScope::GPU ||
        !site.getResult().use_empty())
      return std::nullopt;
    if (site != op)
      update.diagonal = site;
  }
  return enzyme::getTritonReductionSchedule(op, update.diagonal, base, grid,
                                            constants);
}

static void cloneSlice(OpBuilder &builder, const Slice &slice, IRMapping &map,
                       unsigned axis, Value program) {
  for (Operation *op : slice) {
    if (auto pid = dyn_cast<tt::GetProgramIdOp>(op);
        pid && static_cast<unsigned>(pid.getAxis()) == axis)
      map.map(pid.getResult(), program);
    else
      builder.clone(*op, map);
  }
}

// For the original program q, partition the old IV range into blocks of
// 'width'. Program p now owns one of these blocks, and r is its subtile.
// In reverse order the last off-diagonal block is visited first.
static Value oldIV(OpBuilder &b, Location loc, Schedule schedule, Value first,
                   Value p, Value r, Value q, Type type) {
  Value block = schedule.reverse ? arith::SubIOp::create(b, loc, q, first) : p;
  Value width = arith::ConstantIntOp::create(b, loc, schedule.width, 32);
  Value iv = arith::MulIOp::create(b, loc, block, width);
  if (r) {
    if (r.getType().isInteger(64))
      r = arith::TruncIOp::create(b, loc, b.getI32Type(), r);
    iv = arith::AddIOp::create(b, loc, iv, r);
  }
  if (type.isInteger(64))
    iv = arith::ExtSIOp::create(b, loc, type, iv);
  return iv;
}

static void split(IRRewriter &b, scf::ForOp loop, scf::ForOp diagonal,
                  Schedule schedule, ArrayRef<Update> updates,
                  const Slice &address, const Slice &contributions) {
  if (diagonal)
    b.setInsertionPoint(diagonal.getBody()->getTerminator());
  else
    b.setInsertionPointAfter(loop);
  Location loc = loop.getLoc();
  Value p = tt::GetProgramIdOp::create(b, loc, schedule.axis);
  Value n = tt::GetNumProgramsOp::create(b, loc, schedule.axis);
  Value one = arith::ConstantIntOp::create(b, loc, 1, 32);
  Value first = p;
  Value r, iv = loop.getInductionVar();
  IRMapping owner;
  bool hasDiagonal = bool(updates.front().diagonal);
  if (hasDiagonal) {
    if (diagonal)
      r = diagonal.getInductionVar();
    first = arith::AddIOp::create(b, loc, p, one);
  } else {
    owner.map(iv, oldIV(b, loc, schedule, p, p, {}, p, iv.getType()));
    cloneSlice(b, address, owner, schedule.axis, p);
  }

  SmallVector<Value> ptrs, masks, init;
  for (auto update : updates) {
    auto site = hasDiagonal ? update.diagonal : update.atomic;
    Value ptr = owner.lookupOrDefault(site.getPtr());
    Value mask = owner.lookupOrDefault(site.getMask());
    ptrs.push_back(ptr);
    masks.push_back(mask);
    auto type = site.getVal().getType();
    Value zero = arith::ConstantOp::create(b, loc, b.getZeroAttr(type));
    Value acc = zero;
    if (!update.fresh)
      acc = tt::LoadOp::create(b, loc, ptr, mask, mask ? zero : Value());
    if (hasDiagonal)
      acc = arith::AddFOp::create(b, loc, acc, site.getVal());
    init.push_back(acc);
  }

  // Keep common producers (e.g. the attention score) shared across dK
  // and dV. All remaining work in the original query loop stays in place.
  auto reduction = scf::ForOp::create(
      b, loc, first, n, one, init,
      [&](OpBuilder &body, Location loc, Value q, ValueRange args) {
        IRMapping map;
        map.map(iv, oldIV(body, loc, schedule, first, p, r, q, iv.getType()));
        cloneSlice(body, contributions, map, schedule.axis, q);
        SmallVector<Value> next;
        for (auto [i, update] : llvm::enumerate(updates)) {
          auto atomic = update.atomic;
          Value term = map.lookupOrDefault(atomic.getVal());
          next.push_back(arith::AddFOp::create(body, loc, args[i], term));
        }
        scf::YieldOp::create(body, loc, next);
      });
  for (auto [i, update] : llvm::enumerate(updates)) {
    tt::StoreOp::create(b, loc, ptrs[i], reduction.getResult(i), masks[i]);
    b.eraseOp(update.atomic);
    if (update.diagonal)
      b.eraseOp(update.diagonal);
  }
}
} // namespace

void mlir::enzyme::splitTritonAtomicReductions(
    tt::FuncOp fn, ArrayRef<int64_t> gradientArgs, ArrayRef<int64_t> grid,
    ArrayRef<int64_t> constants, ArrayRef<int64_t> zeroed,
    ArrayRef<int64_t> immutable, bool cuda) {
  IRRewriter rewriter(fn.getContext());
  for (auto loop :
       llvm::make_early_inc_range(fn.getBody().front().getOps<scf::ForOp>())) {
    SmallVector<Update> updates;
    scf::ForOp diagonal;
    std::optional<Schedule> schedule;
    Slice address, contributions;
    for (auto op : loop.getBody()->getOps<tt::AtomicRMWOp>()) {
      Update update{op, {}, false};
      auto candidate =
          matchUpdate(update, gradientArgs, grid, constants, zeroed, cuda);
      if (!candidate)
        continue;
      auto diag = update.diagonal
                      ? dyn_cast<scf::ForOp>(update.diagonal->getParentOp())
                      : scf::ForOp();
      if (schedule &&
          (diag != diagonal ||
           bool(updates.front().diagonal) != bool(update.diagonal) ||
           schedule->axis != candidate->axis ||
           schedule->reverse != candidate->reverse))
        continue;
      Slice values, pointers;
      if (!collect(op.getVal(), loop, immutable, values) ||
          (!update.diagonal && (!collect(op.getPtr(), loop, {}, pointers) ||
                                !collect(op.getMask(), loop, {}, pointers))))
        continue;
      contributions.insert(values.begin(), values.end());
      address.insert(pointers.begin(), pointers.end());
      updates.push_back(update);
      schedule = candidate;
      diagonal = diag;
    }
    if (schedule)
      split(rewriter, loop, diagonal, *schedule, updates, address,
            contributions);
  }
}
#endif
