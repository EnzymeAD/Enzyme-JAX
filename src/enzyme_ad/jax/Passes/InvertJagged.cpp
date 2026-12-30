//===- InvertJagged.cpp - Reindex a split before reverse AD --------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Enzyme/MLIR/Passes/Passes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/PassManager.h"
#include "src/enzyme_ad/jax/Passes/Passes.h"

#if ENZYME_JAX_ENABLE_TRITON
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/SymbolTable.h"
#include "src/enzyme_ad/jax/Implementations/TritonPointerUtils.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#endif

namespace mlir::enzyme {
#define GEN_PASS_DEF_ENZYMETRITONJAGGEDWRAPPASS
#include "src/enzyme_ad/jax/Passes/Passes.h.inc"
} // namespace mlir::enzyme

using namespace mlir;

namespace {
#if ENZYME_JAX_ENABLE_TRITON
namespace tt = mlir::triton;
using enzyme::triton_detail::pointerRoot;

// Match L = O[y + 1] - O[y], with the same O[y] as in the row address.
// The caller must guarantee the prefix property separately.
struct Prefix {
  tt::AddPtrOp ptr;
  tt::LoadOp start, end;

  bool match(Value base, Value length, Value y) {
    auto diff = length.getDefiningOp<arith::SubIOp>();
    if (!diff || diff.getRhs() != base)
      return false;
    start = base.getDefiningOp<tt::LoadOp>();
    end = diff.getLhs().getDefiningOp<tt::LoadOp>();
    if (!start || !end || start.getMask() || end.getMask())
      return false;
    ptr = start.getPtr().getDefiningOp<tt::AddPtrOp>();
    auto next = end.getPtr().getDefiningOp<tt::AddPtrOp>();
    return ptr && next && ptr.getOffset() == y && next.getPtr() == ptr &&
           getConstantIntValue(next.getOffset()) == 1;
  }

  Value load(OpBuilder &b, Value index) {
    IRMapping map;
    map.map(ptr.getOffset(), index);
    b.clone(*ptr, map);
    return b.clone(*start, map)->getResult(0);
  }
};

// The row bound can be conjoined with the routing predicate either before
// or after tt.splat. Do not look through arbitrary boolean expressions.
static bool guarded(Value mask, Value bound) {
  if (!mask)
    return false;
  SmallVector<Value> worklist{mask};
  llvm::SmallPtrSet<Operation *, 8> seen;
  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    if (value == bound)
      return true;
    Operation *op = value.getDefiningOp();
    if (!op || !seen.insert(op).second)
      continue;
    if (auto splat = dyn_cast<tt::SplatOp>(op))
      worklist.push_back(splat.getSrc());
    else if (auto both = dyn_cast<arith::AndIOp>(op))
      llvm::append_range(worklist, both.getOperands());
  }
  return false;
}

// A single TTIR program copies one row to one of two destinations. Preserve
// the original routing (including prefixes and tails) by substituting the
// inverse coordinates into the original body, before Enzyme sees any load.
struct JaggedSplit {
  tt::GetProgramIdOp x, y;
  arith::AddIOp row;
  arith::ExtSIOp pos;
  arith::CmpIOp valid;
  Prefix a, b;

  bool match(tt::FuncOp fn, ArrayRef<StringRef> activities) {
    if (!llvm::hasSingleElement(fn.getBody()) ||
        activities.size() != fn.getNumArguments())
      return false;
    auto activity = [&](Value v) -> StringRef {
      if (auto arg = dyn_cast<BlockArgument>(v))
        return activities[arg.getArgNumber()];
      return {};
    };

    tt::LoadOp input;
    SmallVector<tt::StoreOp, 2> stores;
    unsigned offsets = 0;
    for (Operation &op : fn.getBody().front()) {
      if (auto pid = dyn_cast<tt::GetProgramIdOp>(op)) {
        if (pid.getAxis() == tt::ProgramIDDim::X && !x)
          x = pid;
        else if (pid.getAxis() == tt::ProgramIDDim::Y && !y)
          y = pid;
        else
          return false;
      } else if (auto load = dyn_cast<tt::LoadOp>(op)) {
        if (load.getIsVolatile())
          return false;
        if (load.getType().isInteger(64))
          ++offsets;
        else if (!input && isa<RankedTensorType>(load.getType()))
          input = load;
        else
          return false;
      } else if (auto store = dyn_cast<tt::StoreOp>(op)) {
        stores.push_back(store);
      } else if (!isa<tt::SplatOp, tt::AddPtrOp, tt::ExpandDimsOp,
                      tt::MakeRangeOp, tt::ReturnOp, arith::ConstantOp,
                      arith::ExtSIOp, arith::AddIOp, arith::SubIOp,
                      arith::MulIOp, arith::CmpIOp, arith::AndIOp,
                      arith::XOrIOp, arith::SelectOp>(op)) {
        // In particular, never speculate side effects or a division on
        // the new padding coordinates.
        return false;
      }
    }
    if (!x || !y || !y.getResult().hasNUses(2) || !input || offsets != 4 ||
        stores.empty() || stores.size() > 2 || fn.getNumResults())
      return false;

    auto type = cast<RankedTensorType>(input.getType());
    if (!isa<FloatType>(type.getElementType()) ||
        !(type.getRank() == 1 ||
          (type.getRank() == 2 && type.getDimSize(0) == 1)))
      return false;

    // X + (A[y] + B[y] + sext(x)) * stride + columns.
    auto tile = input.getPtr().getDefiningOp<tt::AddPtrOp>();
    if (!tile)
      return false;
    Value columns = tile.getOffset();
    if (auto expand = columns.getDefiningOp<tt::ExpandDimsOp>())
      columns = expand.getSrc();
    if (!columns.getDefiningOp<tt::MakeRangeOp>())
      return false;
    auto splat = tile.getPtr().getDefiningOp<tt::SplatOp>();
    if (!splat)
      return false;
    auto base = splat.getSrc().getDefiningOp<tt::AddPtrOp>();
    if (!base || activity(base.getPtr()) != "enzyme_dup")
      return false;
    auto mul = base.getOffset().getDefiningOp<arith::MulIOp>();
    if (!mul)
      return false;
    Value stride = mul.getRhs();
    if (auto ext = stride.getDefiningOp<arith::ExtSIOp>())
      stride = ext.getIn();
    if (activity(stride) != "enzyme_const" && !getConstantIntValue(stride))
      return false;
    row = mul.getLhs().getDefiningOp<arith::AddIOp>();
    if (!row || !row.getType().isInteger(64))
      return false;
    auto sum = row.getLhs().getDefiningOp<arith::AddIOp>();
    pos = row.getRhs().getDefiningOp<arith::ExtSIOp>();
    if (!sum || !pos || pos.getIn() != x)
      return false;

    // pos < (A[y+1] - A[y]) + (B[y+1] - B[y]).
    for (Operation *user : pos->getUsers()) {
      auto cmp = dyn_cast<arith::CmpIOp>(user);
      if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt ||
          cmp.getLhs() != pos || !guarded(input.getMask(), cmp))
        continue;
      auto len = cmp.getRhs().getDefiningOp<arith::AddIOp>();
      if (len && a.match(sum.getLhs(), len.getLhs(), y) &&
          b.match(sum.getRhs(), len.getRhs(), y)) {
        valid = cmp;
        break;
      }
    }
    if (!valid || a.ptr.getPtr() == b.ptr.getPtr() ||
        activity(a.ptr.getPtr()) != "enzyme_const" ||
        activity(b.ptr.getPtr()) != "enzyme_const")
      return false;

    // A split that skips the left output has only one masked store.
    bool seeded = false;
    for (tt::StoreOp store : stores) {
      Value dst = pointerRoot(store.getPtr());
      if (store.getValue() != input || !guarded(store.getMask(), valid) ||
          !isa<BlockArgument>(dst) || dst == base.getPtr() ||
          dst == a.ptr.getPtr() || dst == b.ptr.getPtr())
        return false;
      seeded |=
          activity(dst) == "enzyme_dupnoneed" || activity(dst) == "enzyme_dup";
    }
    return seeded &&
           (stores.size() == 1 ||
            pointerRoot(stores[0].getPtr()) != pointerRoot(stores[1].getPtr()));
  }

  void invert(int64_t batches) {
    OpBuilder build = OpBuilder::atBlockBegin(row->getBlock());
    Location loc = row.getLoc();
    auto i64 = build.getI64Type();
    auto zero = arith::ConstantIntOp::create(build, loc, 0, 64);
    auto n = arith::ConstantIntOp::create(build, loc, batches, 64);
    auto px = build.clone(*x)->getResult(0);
    auto py = build.clone(*y)->getResult(0);
    Value x64 = arith::ExtSIOp::create(build, loc, i64, px);
    Value y64 = arith::ExtSIOp::create(build, loc, i64, py);
    // Write S[k] = A[k] + B[k]. The old grid contains X*N programs.
    // Each segment fits X rows, hence S[N] <= X*N and r = x*N + y
    // enumerates every live row exactly once without changing the launch.
    Value r = arith::AddIOp::create(
        build, loc, arith::MulIOp::create(build, loc, x64, n), y64);

    // Find the last k with S[k] <= r. Equality skips empty segments.
    // Select both endpoints together to avoid a dependent prefix lookup.
    SmallVector<Value> offsetsA{zero}, offsetsB{zero};
    for (int k = 1; k <= batches; ++k) {
      Value index = arith::ConstantIntOp::create(build, loc, k, 32);
      offsetsA.push_back(a.load(build, index));
      offsetsB.push_back(b.load(build, index));
    }
    auto boundary = [&](int k) -> Value {
      return arith::AddIOp::create(build, loc, offsetsA[k], offsetsB[k]);
    };
    Value a0 = offsetsA[0], b0 = offsetsB[0], a1 = offsetsA[1],
          b1 = offsetsB[1];
    for (int k = 1; k < batches; ++k) {
      Value take = arith::CmpIOp::create(build, loc, arith::CmpIPredicate::sle,
                                         boundary(k), r);
      auto update = [&](Value &v, Value candidate) {
        v = arith::SelectOp::create(build, loc, take, candidate, v);
      };
      update(a0, offsetsA[k]);
      update(b0, offsetsB[k]);
      update(a1, offsetsA[k + 1]);
      update(b1, offsetsB[k + 1]);
    }

    // The proof of distinct writers may use a rounded-up grid. Keep the
    // exact y limit in the mask as well as excluding the padded rows.
    Value inBatch =
        arith::CmpIOp::create(build, loc, arith::CmpIPredicate::slt, y64, n);
    Value inRows = arith::CmpIOp::create(build, loc, arith::CmpIPredicate::slt,
                                         r, boundary(batches));
    Value live = arith::AndIOp::create(build, loc, inBatch, inRows);
    Value start = arith::AddIOp::create(build, loc, a0, b0);
    Value p = arith::SubIOp::create(build, loc, r, start);
    // A live p fits i32 by the launch contract. A padded r can exceed it.
    p = arith::SelectOp::create(build, loc, live, p, zero);
    auto local = arith::TruncIOp::create(build, loc, build.getI32Type(), p);
    row.replaceAllUsesWith(r);
    valid.replaceAllUsesWith(live);
    pos.replaceAllUsesWith(p);
    x.replaceAllUsesWith(local.getResult());
    a.start.replaceAllUsesWith(a0);
    a.end.replaceAllUsesWith(a1);
    b.start.replaceAllUsesWith(b0);
    b.end.replaceAllUsesWith(b1);
    a.start.erase();
    a.end.erase();
    b.start.erase();
    b.end.erase();
  }
};
#endif

// Use one set of activities for matching and AD. The usual enzyme-wrap and
// forward compilation paths are unchanged.
struct EnzymeTritonJaggedWrapPass final
    : enzyme::impl::EnzymeTritonJaggedWrapPassBase<EnzymeTritonJaggedWrapPass> {
  using Base::Base;

  void getDependentDialects(DialectRegistry &registry) const override {
    enzyme::createDifferentiateWrapperPass()->getDependentDialects(registry);
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    enzyme::DifferentiateWrapperPassOptions opts;
    opts.infn = infn;
    opts.outfn = outfn;
    opts.argTys = argTys;
    opts.retTys = retTys;
    opts.strongZero = strongZero;
    opts.dataflowActivity = dataflow;
    opts.atomicAdd = atomicAdd;
    opts.markReadonly = markReadonly;
    opts.deadShadowArgs.assign(deadShadowArgs.begin(), deadShadowArgs.end());
    if (mode == "ReverseModeCombined")
      opts.mode = DerivativeMode::ReverseModeCombined;
    else if (mode != "ForwardMode") {
      module.emitError("expected ForwardMode or ReverseModeCombined");
      return signalPassFailure();
    }

#if ENZYME_JAX_ENABLE_TRITON
    tt::FuncOp temporary;
    if (opts.mode == DerivativeMode::ReverseModeCombined && batches >= 2 &&
        batches <= 16 && !opts.outfn.empty()) {
      if (auto fn = module.lookupSymbol<tt::FuncOp>(opts.infn)) {
        SmallVector<StringRef> activities;
        StringRef(opts.argTys).split(activities, ',');
        OwningOpRef<tt::FuncOp> copy(cast<tt::FuncOp>(fn->clone()));
        JaggedSplit split;
        if (split.match(*copy, activities)) {
          temporary = copy.release();
          opts.infn = SymbolTable(module).insert(temporary).getValue().str();
          split.invert(batches);
        }
      }
    }
#endif
    OpPassManager pm;
    pm.addPass(enzyme::createDifferentiateWrapperPass(opts));
    if (failed(runPipeline(pm, module)))
      return signalPassFailure();
#if ENZYME_JAX_ENABLE_TRITON
    if (temporary)
      temporary.erase();
#endif
  }
};
} // namespace
