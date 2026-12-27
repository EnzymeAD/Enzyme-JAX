//===- ReduceStateAdjoint.cpp - Project a recurrent state tape -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#if ENZYME_JAX_ENABLE_TRITON
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "src/enzyme_ad/jax/Analysis/TritonAtomicAccess.h"
#include "src/enzyme_ad/jax/Implementations/TritonPointerUtils.h"
#include "src/enzyme_ad/jax/Implementations/TritonReductionUtils.h"
#include "src/enzyme_ad/jax/Passes/Passes.h"
#include "src/enzyme_ad/jax/Passes/TritonLoopTape.h"
#include <limits>

using namespace mlir;
namespace {
namespace tt = mlir::triton;
using namespace mlir::enzyme::triton_detail;
using Options = enzyme::EnzymeTritonOptPassOptions;

template <typename Op> static Op onlyUser(Value v) {
  return v && v.hasOneUse() ? dyn_cast<Op>(*v.getUsers().begin()) : Op();
}

template <typename Op> static bool reassociable(Op op) {
  return op && !op.getRoundingmode() &&
         arith::bitEnumContainsAll(op.getFastmath(),
                                   arith::FastMathFlags::reassoc);
}

template <typename Op> static Value other(Op op, Value v) {
  if (op && op.getLhs() == v)
    return op.getRhs();
  if (op && op.getRhs() == v)
    return op.getLhs();
  return {};
}

static bool isSum(tt::ReduceOp op, unsigned axis) {
  if (!op || op.getNumOperands() != 1 || op->getNumResults() != 1 ||
      op.getAxis() != axis ||
      op.getRegion().front().getOperations().size() != 2)
    return false;
  auto add = dyn_cast_or_null<arith::AddFOp>(op.getSingleCombiner());
  return add && !add.getRoundingmode();
}

// Match the exact replay of a tile in the reverse sweep. Match even the
// addresses, masks and padding of immutable loads. The only substitutions
// are the complementary iteration number and the state read from the tape.
struct Replay {
  LoopTape &tape;
  const Options &options;
  DenseSet<std::pair<Value, Value>> equivalent;

  bool same(Value f, Value r) {
    if (f == r)
      return true;
    if (!f || !r)
      return false;
    if (f == tape.forward.getInductionVar())
      return r == tape.slot;
    if (f == tape.store->getOperand(0))
      return r == tape.load->getResult(0);
    if (equivalent.contains({f, r}))
      return true;
    Operation *a = f.getDefiningOp(), *b = r.getDefiningOp();
    if (!a || !b || a->getBlock() != tape.forward.getBody() ||
        b->getBlock() != tape.reverse.getBody() || a->getNumRegions() ||
        a->getNumResults() != 1 || f.getType() != r.getType())
      return false;
    if (auto load = dyn_cast<tt::LoadOp>(a)) {
      if (load.getIsVolatile() || (load.getMask() && !load.getOther()) ||
          !isImmutableInput(load.getPtr(), options.function,
                            options.readonlyArgs, options.noaliasArgs))
        return false;
    } else if (!isPure(a)) {
      return false;
    }
    if (!OperationEquivalence::isEquivalentTo(
            a, b, [&](Value x, Value y) { return success(same(x, y)); },
            nullptr, OperationEquivalence::IgnoreLocations))
      return false;
    equivalent.insert({f, r});
    return true;
  }
};

// A rank-one update has one vector broadcast on each matrix axis.
// Keep both vectors and their expansions so the existing reductions can
// be identified by their operands rather than the order of gradient stores.
struct OuterProduct {
  Value vector[2], tile[2];

  bool match(Value v) {
    auto mul = v.getDefiningOp<arith::MulFOp>();
    auto matrix = dyn_cast<RankedTensorType>(v.getType());
    if (!mul || mul.getRoundingmode() || !matrix || matrix.getRank() != 2 ||
        !matrix.hasStaticShape())
      return false;
    for (Value x : mul->getOperands()) {
      auto b = x.getDefiningOp<tt::BroadcastOp>();
      auto e = b ? b.getSrc().getDefiningOp<tt::ExpandDimsOp>() : nullptr;
      if (!e || e.getAxis() > 1 || vector[e.getAxis()] ||
          e.getSrc().getType() !=
              RankedTensorType::get({matrix.getDimSize(1 - e.getAxis())},
                                    matrix.getElementType()))
        return false;
      tile[e.getAxis()] = x;
      vector[e.getAxis()] = e.getSrc();
    }
    return true;
  }
};

static tt::ReduceOp contraction(Value matrix, Value tile, unsigned axis,
                                Block *block) {
  for (auto mul : matrix.getUsers()) {
    auto product = dyn_cast<arith::MulFOp>(mul);
    if (!reassociable(product) || other(product, matrix) != tile ||
        product->getBlock() != block)
      continue;
    auto sum = onlyUser<tt::ReduceOp>(product);
    if (isSum(sum, axis) && sum->getBlock() == block)
      return sum;
  }
  return {};
}

// Enzyme can recompute exp with fast-math flags in its pullback. The
// logarithmic derivative equals the primal multiplier for exp, provided
// both exponentials read the very same input.
static bool sameScale(Value a, Value b) {
  if (a == b)
    return true;
  auto lhs = a.getDefiningOp<math::ExpOp>();
  auto rhs = b.getDefiningOp<math::ExpOp>();
  return lhs && rhs && lhs.getOperand() == rhs.getOperand() &&
         arith::bitEnumContainsAll(rhs.getFastmath(),
                                   arith::FastMathFlags::reassoc);
}

// R(X * D) * A, for a scalar or row/column scale A. Enzyme may restore a
// singleton dimension before the multiplication and reduce it away again.
struct Projection {
  unsigned axis;
  bool scalar;
  SmallVector<Operation *, 6> path;

  bool match(arith::MulFOp product, Value scale) {
    auto rows = onlyUser<tt::ReduceOp>(product);
    if (!rows || rows.getAxis() > 1 || !isSum(rows, rows.getAxis()))
      return false;
    axis = rows.getAxis();
    path = {product, rows};
    Value factor;
    auto splat = scale.getDefiningOp<tt::SplatOp>();
    scalar = !!splat;
    bool expanded = false;
    if (splat) {
      factor = splat.getSrc();
      auto all = onlyUser<tt::ReduceOp>(rows->getResult(0));
      if (!isSum(all, 0))
        return false;
      path.push_back(all);
    } else {
      auto broadcast = scale.getDefiningOp<tt::BroadcastOp>();
      if (!broadcast)
        return false;
      factor = broadcast.getSrc();
      auto ty = dyn_cast<RankedTensorType>(factor.getType());
      if (!ty || ty.getRank() != 2 || ty.getDimSize(axis) != 1)
        return false;
      if (auto expand = onlyUser<tt::ExpandDimsOp>(rows->getResult(0))) {
        if (expand.getAxis() != axis)
          return false;
        path.push_back(expand);
        expanded = true;
      } else {
        auto expandScale = factor.getDefiningOp<tt::ExpandDimsOp>();
        if (!expandScale || expandScale.getAxis() != axis)
          return false;
        factor = expandScale.getSrc();
      }
    }
    Value sum = path.back()->getResult(0);
    auto mul = onlyUser<arith::MulFOp>(sum);
    if (!reassociable(mul) || !sameScale(factor, other(mul, sum)))
      return false;
    path.push_back(mul);
    if (expanded) {
      auto drop = onlyUser<tt::ReduceOp>(mul);
      if (!isSum(drop, axis))
        return false;
      path.push_back(drop);
    }
    return llvm::all_of(path, [&](Operation *op) {
      return op->getBlock() == product->getBlock();
    });
  }
};

// The only permitted postprocessing is the FP32 add-to-zero from
// RemoveTritonAtomics. Retain it in the moved store, including its FTZ
// behaviour. Never read a previous contribution to a shared gradient.
static Value beforeFlush(Value value) {
  auto sel = value.getDefiningOp<arith::SelectOp>();
  if (!sel || !matchPattern(sel.getTrueValue(), m_PosZeroFloat()))
    return value;
  auto cmp = sel.getCondition().getDefiningOp<arith::CmpFOp>();
  if (!cmp || cmp.getPredicate() != arith::CmpFPredicate::OLT)
    return value;
  auto abs = cmp.getLhs().getDefiningOp<math::AbsFOp>();
  APFloat limit(0.f);
  if (!abs || abs.getOperand() != sel.getFalseValue() ||
      !matchPattern(cmp.getRhs(), m_ConstantFloat(&limit)) ||
      !limit.bitwiseIsEqual(APFloat(std::numeric_limits<float>::min())))
    return value;
  return sel.getFalseValue();
}

// If a single scale was pulled through the reduction, cancel it
// symbolically rather than dividing by a possibly zero scale.
static Value matchReadout(tt::StoreOp store, Value sum, Value q) {
  Value stored = beforeFlush(store.getValue());
  if (stored != sum) {
    auto scaled = stored.getDefiningOp<arith::MulFOp>();
    auto input = q.getDefiningOp<arith::MulFOp>();
    if (!reassociable(scaled) || !input || input.getRoundingmode())
      return {};
    Value scale = other(scaled, sum);
    if (!scale || !(q = other(input, scale)))
      return {};
  }
  // The reload supplies zero in an unwritten lane. Its contribution to
  // the original contraction must have been zero as well.
  if (Value mask = store.getMask()) {
    auto load = q.getDefiningOp<tt::LoadOp>();
    if (!load || load.getMask() != mask || !load.getOther() ||
        !matchPattern(load.getOther(), m_PosZeroFloat()))
      return {};
  }
  return q;
}

// R(Y * U) can use either side of the readout. For a row gate this
// is q * dq. For a column gate it is the seed times the forward output.
// In both cases reload an exact local value, never a global reduction.
struct ReadoutProduct {
  Value factor, ptr, mask;
  llvm::SetVector<Operation *> address;

  bool matchOutput(Replay &replay, Value y, Value tile, unsigned axis,
                   tt::LoadOp seed) {
    auto &tape = replay.tape;
    auto &options = replay.options;
    if (seed.getMask() &&
        (!seed.getOther() || !matchPattern(seed.getOther(), m_PosZeroFloat())))
      return false;
    for (auto store : tape.forward.getBody()->getOps<tt::StoreOp>()) {
      auto sum = store.getValue().getDefiningOp<tt::ReduceOp>();
      if (!isSum(sum, axis) || !replay.same(store.getMask(), seed.getMask()))
        continue;
      auto product = sum.getOperand(0).getDefiningOp<arith::MulFOp>();
      if (!product || product.getRoundingmode() ||
          !replay.same(other(product, y), tile))
        continue;
      auto arg = dyn_cast<BlockArgument>(pointerRoot(store.getPtr()));
      if (!arg || arg.getOwner() != tape.forward->getBlock() ||
          !llvm::is_contained(options.noaliasArgs, arg.getArgNumber()) ||
          findInvalidUse(arg, [&](Operation *op) { return op == store; }) ||
          !enzyme::isInjectiveTritonStore(store, arg, options.gradientGrid,
                                          options.gradientConstants))
        continue;
      factor = seed;
      ptr = store.getPtr();
      mask = seed.getMask();
      return tape.collectAddress(ptr, address);
    }
    return false;
  }

  Value emit(PatternRewriter &rewriter, Location loc, LoopTape &tape) {
    IRMapping map;
    map.map(tape.forward.getInductionVar(), tape.slot);
    for (Operation *op : address)
      rewriter.clone(*op, map);
    Value zero;
    if (mask)
      zero = arith::ConstantOp::create(rewriter, loc,
                                       rewriter.getZeroAttr(factor.getType()));
    Value cached =
        tt::LoadOp::create(rewriter, loc, map.lookupOrDefault(ptr), mask, zero);
    return arith::MulFOp::create(rewriter, loc, factor, cached);
  }
};

// With X the incoming state, Y the updated state, d the adjoint from later
// steps and U the local output contribution, the two sweeps have the form
//
//   Y = A * X + B             D = d + U,  d_prev = A * D.
//
// For a sum R along the broadcast axes of A, carry P = R(Y * d). Then
//
//   R(X * d_prev) = P + R(Y * U) - R(B * D).
//
// The left side is the scaled gate gradient and exactly the P needed by
// the next reverse iteration. For outer products U = q (x) u, B = k (x) v,
// the residuals factor into q * sum(Y * u) and k * sum(D * v). Reuse the
// two existing contractions and move the first into the primal sweep.
struct ReduceStateAdjoint : OpRewritePattern<memref::AllocOp> {
  ReduceStateAdjoint(MLIRContext *ctx, const Options &options)
      : OpRewritePattern(ctx), options(options) {}

  LogicalResult matchAndRewrite(memref::AllocOp alloc,
                                PatternRewriter &rewriter) const override {
    auto type = dyn_cast<RankedTensorType>(alloc.getType().getElementType());
    if (!type || type.getRank() != 2 || !type.hasStaticShape() ||
        !type.getElementType().isF32() || type.getEncoding() ||
        type.getDimSize(0) <= 1 || type.getDimSize(1) <= 1 ||
        !isa<tt::FuncOp>(alloc->getParentOp()))
      return failure();
    auto tape = LoopTape::match(alloc);
    if (!tape || getConstantIntValue(tape->forward.getStep()) != 1 ||
        !tape->load->getResult(0).hasNUses(2))
      return failure();
    auto x = dyn_cast<BlockArgument>(tape->store->getOperand(0));
    auto fwd = tape->forward;
    auto rev = tape->reverse;
    if (!x || x.getOwner() != fwd.getBody() || !x.getArgNumber())
      return failure();
    unsigned index = x.getArgNumber() - 1;
    Value y = fwd.getBody()->getTerminator()->getOperand(index);
    Value read = tape->load->getResult(0);
    for (auto [i, d] : llvm::enumerate(rev.getRegionIterArgs())) {
      if (d.getType() != type)
        continue;
      auto propagated = rev.getBody()
                            ->getTerminator()
                            ->getOperand(i)
                            .getDefiningOp<arith::MulFOp>();
      if (!reassociable(propagated))
        continue;
      for (Value operand : propagated->getOperands()) {
        auto total = operand.getDefiningOp<arith::AddFOp>();
        if (!reassociable(total))
          continue;
        Value local = other(total, d);
        OuterProduct u;
        if (!local || !u.match(local) ||
            !reassociable(local.getDefiningOp<arith::MulFOp>()))
          continue;
        Value scale = other(propagated, total);
        arith::MulFOp scaled, product;
        for (Operation *user : read.getUsers()) {
          auto mul = dyn_cast<arith::MulFOp>(user);
          if (!mul || user->getBlock() != rev.getBody())
            continue;
          if (other(mul, read) == scale)
            scaled = mul;
          if (other(mul, read) == total)
            product = mul;
        }
        if (!scaled || !reassociable(product))
          continue;
        auto replay = onlyUser<arith::AddFOp>(scaled);
        OuterProduct b;
        Projection gate;
        Replay equivalent{*tape, options};
        if (!replay || !replay->hasOneUse() || !equivalent.same(y, replay) ||
            !b.match(other(replay, scaled)) || !gate.match(product, scale))
          continue;

        unsigned axis = gate.axis;
        auto dq = contraction(replay, u.tile[1 - axis], axis, rev.getBody());
        bool useOutput = !dq;
        if (useOutput)
          dq = contraction(replay, u.tile[axis], 1 - axis, rev.getBody());
        auto update = contraction(total, b.tile[1 - axis], axis, rev.getBody());
        Operation *insert = gate.path.back();
        if (!dq || !update || !update->isBeforeInBlock(insert))
          continue;

        for (auto store : rev.getBody()->getOps<tt::StoreOp>()) {
          GradientSlice slice{*tape, replay};
          if (!slice.match(store, options) || slice.sum != dq)
            continue;
          ReadoutProduct readout;
          if (useOutput) {
            if (u.vector[axis] != slice.seed ||
                !readout.matchOutput(equivalent, y, u.tile[1 - axis], axis,
                                     slice.seed))
              continue;
          } else {
            readout.factor =
                matchReadout(store, dq->getResult(0), u.vector[axis]);
            readout.ptr = store.getPtr();
            readout.mask = store.getMask();
            if (!readout.factor || !available(readout.ptr, insert) ||
                !available(readout.mask, insert))
              continue;
          }

          Location loc = insert->getLoc();
          rewriter.setInsertionPoint(insert);
          Value plus = readout.emit(rewriter, loc, *tape);
          Value minus = arith::MulFOp::create(rewriter, loc, b.vector[axis],
                                              update->getResult(0));
          Value delta = arith::SubFOp::create(rewriter, loc, plus, minus);
          if (gate.scalar)
            delta = sum(rewriter, loc, delta, 0);

          slice.moveStore(rewriter, store, y, /*reread=*/true);
          rewriter.eraseOp(replay);
          rewriter.eraseOp(scaled);
          addCarry(rewriter, rev, i, fwd.getResult(index), gate, delta);
          tape->erase(rewriter);
          return success();
        }
      }
    }
    return failure();
  }

private:
  static bool available(Value v, Operation *at) {
    if (!v || isa<BlockArgument>(v))
      return true;
    Operation *op = v.getDefiningOp();
    return op->getBlock() != at->getBlock() || op->isBeforeInBlock(at);
  }

  // Preserve any other loop carries and all original externally visible
  // results. A supplied final-state adjoint contributes a boundary term.
  static void addCarry(PatternRewriter &rewriter, scf::ForOp loop, unsigned i,
                       Value finalState, Projection &gate, Value delta) {
    Location loc = loop.getLoc();
    rewriter.setInsertionPoint(loop);
    Value terminal = loop.getInitArgs()[i], init;
    if (matchPattern(terminal, m_PosZeroFloat())) {
      init = arith::ConstantOp::create(rewriter, loc,
                                       rewriter.getZeroAttr(delta.getType()));
    } else {
      init = arith::MulFOp::create(rewriter, loc, finalState, terminal);
      init = sum(rewriter, loc, init, gate.axis);
      if (gate.scalar)
        init = sum(rewriter, loc, init, 0);
    }
    SmallVector<Value> args(loop.getInitArgs());
    args.push_back(init);
    auto next = scf::ForOp::create(rewriter, loc, loop.getLowerBound(),
                                   loop.getUpperBound(), loop.getStep(), args);
    next->setAttrs(loop->getAttrs());
    rewriter.mergeBlocks(loop.getBody(), next.getBody(),
                         next.getBody()->getArguments().drop_back());
    rewriter.setInsertionPoint(gate.path.back());
    Value acc = arith::AddFOp::create(rewriter, loc,
                                      next.getRegionIterArgs().back(), delta);
    rewriter.replaceOp(gate.path.pop_back_val(), acc);
    for (Operation *op : llvm::reverse(gate.path))
      rewriter.eraseOp(op);
    Operation *yield = next.getBody()->getTerminator();
    rewriter.modifyOpInPlace(
        yield, [&] { yield->insertOperands(yield->getNumOperands(), acc); });
    rewriter.replaceOp(loop, next->getResults().drop_back());
  }

  const Options &options;
};
} // namespace

void mlir::enzyme::triton_detail::addReduceStateAdjoint(
    RewritePatternSet &patterns, const EnzymeTritonOptPassOptions &options) {
  patterns.add<ReduceStateAdjoint>(patterns.getContext(), options);
}
#endif
