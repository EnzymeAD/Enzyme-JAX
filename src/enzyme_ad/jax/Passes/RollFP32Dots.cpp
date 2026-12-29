//===- RollFP32Dots.cpp - Tile register-heavy SIMT dot products -----------===//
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
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "src/enzyme_ad/jax/Passes/EnzymeTritonPatterns.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"

using namespace mlir;
namespace {
namespace tt = mlir::triton;

// An IEEE FP32 dot can expand into thousands of straight-line FMAs per
// thread. Keep its accumulator in a loop and produce only a slice of the
// contraction operands at a time. The slices partition the original loads,
// including the tail masks, and visit K in the original order.
constexpr int32_t tileK = 16;

struct ContractionSlice {
  explicit ContractionSlice(int32_t k, Block *block) : k(k), block(block) {}

  // Each operand is either sliced on one consistent axis or left invariant
  // by a broadcast. Do not look through arbitrary reshapes or indexing.
  bool collect(Value v, unsigned axis) {
    auto ty = dyn_cast<RankedTensorType>(v.getType());
    Operation *op = v.getDefiningOp();
    if (!ty || ty.getEncoding() || !ty.hasStaticShape() ||
        axis >= ty.getRank() || ty.getDimSize(axis) != k || !op ||
        op->getNumResults() != 1 ||
        !op->getDiscardableAttrDictionary().empty() || invariant.contains(v))
      return false;
    auto [it, inserted] = axes.try_emplace(op, axis);
    if (!inserted)
      return it->second == axis;
    if (auto range = dyn_cast<tt::MakeRangeOp>(op)) {
      if (range.getStart() != 0 || range.getEnd() != k)
        return false;
    } else if (auto cst = dyn_cast<arith::ConstantOp>(op)) {
      auto attr = dyn_cast<DenseElementsAttr>(cst.getValue());
      if (!attr || !attr.isSplat())
        return false;
    } else if (auto splat = dyn_cast<tt::SplatOp>(op)) {
      if (isa<ShapedType>(splat.getSrc().getType()))
        return false;
    } else if (auto broadcast = dyn_cast<tt::BroadcastOp>(op)) {
      Value src = broadcast.getSrc();
      if (cast<RankedTensorType>(src.getType()).getDimSize(axis) == 1) {
        if (axes.contains(src.getDefiningOp()))
          return false;
        invariant.insert(src);
      } else if (!collect(src, axis)) {
        return false;
      }
    } else if (auto expand = dyn_cast<tt::ExpandDimsOp>(op)) {
      if (!collect(expand.getSrc(), axis - (expand.getAxis() < axis)))
        return false;
    } else if (auto trans = dyn_cast<tt::TransOp>(op)) {
      if (!collect(trans.getSrc(), trans.getOrder()[axis]))
        return false;
    } else {
      if (auto read = dyn_cast<tt::LoadOp>(op)) {
        if (read.getIsVolatile() || read->getBlock() != block ||
            (read.getMask() && !read.getOther()))
          return false;
        if (!first || op->isBeforeInBlock(first))
          first = op;
        loaded.insert(op);
      } else if (!isa<tt::AddPtrOp, arith::AddIOp, arith::MulIOp,
                      arith::ExtSIOp, arith::CmpIOp, arith::AndIOp,
                      arith::SelectOp>(op)) {
        return false;
      }
      for (Value x : op->getOperands())
        if (!collect(x, axis))
          return false;
    }
    if (llvm::any_of(op->getOperands(), [&](Value x) {
          return loaded.contains(x.getDefiningOp());
        }))
      loaded.insert(op);
    order.push_back(op);
    return true;
  }

  bool canMove(ArrayRef<tt::DotOp> dots) const {
    // No extra readers of the original loads, even through a transpose
    // or a select. Do not delay a read past a store, barrier or call.
    if (!first || llvm::any_of(dots, [&](tt::DotOp dot) {
          return loaded.contains(dot.getC().getDefiningOp());
        }))
      return false;
    for (Operation *op : loaded)
      for (Operation *user : op->getUsers())
        if (!loaded.contains(user) && !llvm::is_contained(dots, user))
          return false;
    for (Operation *op = first; op != dots.back(); op = op->getNextNode()) {
      if (auto read = dyn_cast<tt::LoadOp>(op)) {
        if (read.getIsVolatile())
          return false;
      } else if (!isPure(op) || op->getNumRegions()) {
        return false;
      }
    }
    return true;
  }

  void materialize(PatternRewriter &b, Value iv, IRMapping &values) const {
    for (Operation *op : order) {
      Location loc = op->getLoc();
      Value old = op->getResult(0);
      auto type = cast<RankedTensorType>(old.getType());
      SmallVector<int64_t> shape(type.getShape());
      shape[axes.lookup(op)] = tileK;
      auto slice = type.clone(shape);
      if (isa<tt::MakeRangeOp>(op)) {
        Value lane = tt::MakeRangeOp::create(b, loc, slice, 0, tileK);
        Value start = tt::SplatOp::create(b, loc, slice, iv);
        values.map(old, arith::AddIOp::create(b, loc, start, lane).getResult());
      } else if (auto cst = dyn_cast<arith::ConstantOp>(op)) {
        auto attr = cast<DenseElementsAttr>(cst.getValue()).resizeSplat(slice);
        values.map(old, arith::ConstantOp::create(b, loc, attr).getResult());
      } else {
        // The matched operators are shape-polymorphic, with a single
        // tensor result. Keep cache policies and integer flags intact.
        Operation *copy = op->cloneWithoutRegions(values);
        copy->getResult(0).setType(slice);
        b.insert(copy);
      }
    }
  }

  int32_t k;
  Block *block;
  Operation *first = nullptr;
  DenseMap<Operation *, unsigned> axes;
  DenseSet<Value> invariant;
  DenseSet<Operation *> loaded;
  SmallVector<Operation *> order;
};

struct RollFP32Dots : OpRewritePattern<tt::DotOp> {
  using OpRewritePattern::OpRewritePattern;

  static bool eligible(tt::DotOp dot) {
    if (dot.getInputPrecision() != tt::InputPrecision::IEEE ||
        dot.getMaxNumImpreciseAcc() != 0 ||
        !dot->getDiscardableAttrDictionary().empty())
      return false;
    for (Value v : dot->getOperands()) {
      auto ty = dyn_cast<RankedTensorType>(v.getType());
      if (!ty || ty.getRank() != 2 || ty.getEncoding() ||
          !ty.hasStaticShape() || !ty.getElementType().isF32())
        return false;
    }
    auto k = cast<RankedTensorType>(dot.getA().getType()).getDimSize(1);
    // A loop adds control flow and can reduce load pipelining. Limit it
    // to large accumulators with at least 256K scalar FMAs per program
    // (2048 per thread with four warps).
    int64_t elements =
        cast<RankedTensorType>(dot.getC().getType()).getNumElements();
    return k >= 2 * tileK && k <= INT32_MAX && k % tileK == 0 &&
           elements >= 4096 && elements >= (262144 + k - 1) / k;
  }

  LogicalResult matchAndRewrite(tt::DotOp dot,
                                PatternRewriter &b) const override {
    if (!eligible(dot))
      return failure();
    // Two projections may read a common weight tile. Slice it only once
    // and carry both accumulators through the same loop.
    SmallVector<tt::DotOp, 2> dots;
    for (Operation *user : dot.getB().getUsers()) {
      if (user == dot)
        continue;
      auto other = dyn_cast<tt::DotOp>(user);
      if (!dots.empty() || !other || other.getB() != dot.getB() ||
          other->getBlock() != dot->getBlock() ||
          !other->isBeforeInBlock(dot) || !eligible(other))
        return failure();
      for (Operation *use : other->getUsers())
        if (use->getBlock() != dot->getBlock() || !dot->isBeforeInBlock(use))
          return failure();
      dots.push_back(other);
    }
    dots.push_back(dot);
    int32_t k = cast<RankedTensorType>(dot.getA().getType()).getDimSize(1);
    ContractionSlice inputs(k, dot->getBlock());
    SmallVector<Value> init;
    for (auto op : dots) {
      if (!inputs.collect(op.getA(), 1) || !inputs.collect(op.getB(), 0) ||
          !inputs.loaded.contains(op.getA().getDefiningOp()) ||
          !inputs.loaded.contains(op.getB().getDefiningOp()))
        return failure();
      init.push_back(op.getC());
    }
    if (!inputs.canMove(dots))
      return failure();

    auto loc = dot.getLoc();
    Value lb = arith::ConstantIntOp::create(b, loc, 0, 32);
    Value ub = arith::ConstantIntOp::create(b, loc, k, 32);
    Value step = arith::ConstantIntOp::create(b, loc, tileK, 32);
    auto loop = scf::ForOp::create(b, loc, lb, ub, step, init);
    b.setInsertionPointToStart(loop.getBody());
    IRMapping values;
    inputs.materialize(b, loop.getInductionVar(), values);
    SmallVector<Value> results;
    for (auto [op, acc] : llvm::zip(dots, loop.getRegionIterArgs())) {
      auto updated = cast<tt::DotOp>(op->cloneWithoutRegions(values));
      updated.getCMutable().assign(acc);
      b.insert(updated);
      results.push_back(updated.getResult());
    }
    scf::YieldOp::create(b, loc, results);
    for (auto [op, result] : llvm::zip(dots, loop.getResults()))
      b.replaceOp(op, result);
    return success();
  }
};
} // namespace

void mlir::enzyme::addRollFP32Dots(RewritePatternSet &patterns) {
  patterns.add<RollFP32Dots>(patterns.getContext());
}
#endif
