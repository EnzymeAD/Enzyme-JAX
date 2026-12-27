//===- BlockOpOrderTest.cpp - Unit tests for BlockOpOrder -----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "src/enzyme_ad/jax/BlockOpOrder.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/SmallVector.h"

#include <gtest/gtest.h>
#include <optional>
#include <random>

using namespace mlir;
using namespace mlir::enzyme;

namespace {

class BlockOpOrderTest : public ::testing::Test {
protected:
  BlockOpOrderTest() {
    context.loadDialect<arith::ArithDialect, cf::ControlFlowDialect,
                        func::FuncDialect, scf::SCFDialect>();
    loc = UnknownLoc::get(&context);
  }

  OwningOpRef<ModuleOp> createModuleWithFunc(func::FuncOp &funcOut) {
    OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
    OpBuilder builder(&context);
    builder.setInsertionPointToEnd(module->getBody());
    auto funcType = builder.getFunctionType({}, {});
    funcOut = func::FuncOp::create(builder, loc, "test", funcType);
    Block *entry = funcOut.addEntryBlock();
    builder.setInsertionPointToEnd(entry);
    func::ReturnOp::create(builder, loc);
    return module;
  }

  arith::ConstantOp createConst(RewriterBase &rewriter, int32_t value) {
    return arith::ConstantOp::create(rewriter, loc,
                                     rewriter.getI32IntegerAttr(value));
  }

  /// Checks that `order.isBeforeInBlock` agrees with the physical operation
  /// order in `block` for every pair of operations in `block`.
  void verifyAllPairs(BlockOpOrder &order, Block *block) {
    SmallVector<Operation *> ops;
    for (Operation &op : *block)
      ops.push_back(&op);
    for (size_t i = 0; i < ops.size(); ++i) {
      EXPECT_FALSE(order.isBeforeInBlock(ops[i], ops[i]));
      for (size_t j = i + 1; j < ops.size(); ++j) {
        EXPECT_TRUE(order.isBeforeInBlock(ops[i], ops[j]))
            << "expected op " << i << " before op " << j;
        EXPECT_FALSE(order.isBeforeInBlock(ops[j], ops[i]))
            << "expected op " << j << " not before op " << i;
      }
    }
  }

  /// Checks strict monotonicity along adjacent operations in `block`, plus a
  /// handful of long-range pairs.
  void verifyChainOrder(BlockOpOrder &order, Block *block) {
    SmallVector<Operation *> ops;
    for (Operation &op : *block)
      ops.push_back(&op);
    for (size_t i = 0; i + 1 < ops.size(); ++i) {
      EXPECT_TRUE(order.isBeforeInBlock(ops[i], ops[i + 1]))
          << "adjacent mismatch at index " << i;
      EXPECT_FALSE(order.isBeforeInBlock(ops[i + 1], ops[i]))
          << "reverse adjacent mismatch at index " << i;
    }
    if (ops.size() >= 2) {
      EXPECT_TRUE(order.isBeforeInBlock(ops.front(), ops.back()));
      EXPECT_FALSE(order.isBeforeInBlock(ops.back(), ops.front()));
    }
  }

  MLIRContext context;
  Location loc = UnknownLoc::get(&context);
};

TEST_F(BlockOpOrderTest, BasicOrderAndSelfComparison) {
  func::FuncOp func;
  OwningOpRef<ModuleOp> module = createModuleWithFunc(func);
  Block *block = &func.getBody().front();

  IRRewriter rewriter(&context);
  BlockOpOrder order;
  rewriter.setListener(&order);

  rewriter.setInsertionPoint(block->getTerminator());
  Operation *op0 = createConst(rewriter, 0);
  Operation *op1 = createConst(rewriter, 1);
  Operation *op2 = createConst(rewriter, 2);

  EXPECT_FALSE(order.isBeforeInBlock(op0, op0));
  EXPECT_TRUE(order.isBeforeInBlock(op0, op1));
  EXPECT_TRUE(order.isBeforeInBlock(op1, op2));
  EXPECT_TRUE(order.isBeforeInBlock(op0, op2));
  EXPECT_FALSE(order.isBeforeInBlock(op1, op0));
  EXPECT_FALSE(order.isBeforeInBlock(op2, op1));
  EXPECT_FALSE(order.isBeforeInBlock(op2, op0));
  verifyAllPairs(order, block);
}

TEST_F(BlockOpOrderTest, MultipleBlocksTrackedIndependently) {
  func::FuncOp func;
  OwningOpRef<ModuleOp> module = createModuleWithFunc(func);
  Block *blockA = &func.getBody().front();

  IRRewriter rewriter(&context);
  BlockOpOrder order;
  rewriter.setListener(&order);

  Block *blockB = rewriter.createBlock(&func.getBody());
  rewriter.setInsertionPointToEnd(blockB);
  func::ReturnOp::create(rewriter, loc);

  rewriter.setInsertionPoint(blockA->getTerminator());
  Operation *a0 = createConst(rewriter, 0);
  Operation *a1 = createConst(rewriter, 1);

  rewriter.setInsertionPoint(blockB->getTerminator());
  createConst(rewriter, 10);
  Operation *b1 = createConst(rewriter, 11);

  // Query only blockA first; blockB remains lazily untracked.
  EXPECT_TRUE(order.isBeforeInBlock(a0, a1));

  // Mutate both blocks.
  rewriter.setInsertionPoint(a1);
  createConst(rewriter, 2);
  rewriter.setInsertionPoint(b1);
  createConst(rewriter, 12);

  verifyAllPairs(order, blockA);
  verifyAllPairs(order, blockB);
}

TEST_F(BlockOpOrderTest, DenseInsertionsTriggerRebalance) {
  func::FuncOp func;
  OwningOpRef<ModuleOp> module = createModuleWithFunc(func);
  Block *block = &func.getBody().front();

  IRRewriter rewriter(&context);
  BlockOpOrder order;
  rewriter.setListener(&order);

  rewriter.setInsertionPoint(block->getTerminator());
  Operation *anchorBefore = createConst(rewriter, 0);
  Operation *anchorAfter = createConst(rewriter, 1);

  // Trigger initial labeling before dense insertions.
  EXPECT_TRUE(order.isBeforeInBlock(anchorBefore, anchorAfter));

  // Prepend well past 32 halvings at the front of the block.
  for (int i = 0; i < 150; ++i) {
    rewriter.setInsertionPointToStart(block);
    createConst(rewriter, i);
  }
  verifyChainOrder(order, block);

  // Insert repeatedly strictly before `anchorAfter`.
  for (int i = 0; i < 150; ++i) {
    rewriter.setInsertionPoint(anchorAfter);
    createConst(rewriter, i);
  }
  verifyChainOrder(order, block);

  // Insert repeatedly strictly after `anchorBefore`.
  for (int i = 0; i < 150; ++i) {
    rewriter.setInsertionPointAfter(anchorBefore);
    createConst(rewriter, i);
  }
  verifyChainOrder(order, block);

  // Append repeatedly at the end of the block.
  for (int i = 0; i < 150; ++i) {
    rewriter.setInsertionPointToEnd(block);
    createConst(rewriter, i);
  }
  verifyChainOrder(order, block);

  // Spot-check all-pairs order across a strided sample.
  SmallVector<Operation *> ops;
  for (Operation &op : *block)
    ops.push_back(&op);
  for (size_t i = 0; i < ops.size(); i += 17)
    for (size_t j = i + 1; j < ops.size(); j += 17)
      EXPECT_TRUE(order.isBeforeInBlock(ops[i], ops[j]));
}

TEST_F(BlockOpOrderTest, AlternatingInsertionsInTightGap) {
  func::FuncOp func;
  OwningOpRef<ModuleOp> module = createModuleWithFunc(func);
  Block *block = &func.getBody().front();

  IRRewriter rewriter(&context);
  BlockOpOrder order;
  rewriter.setListener(&order);

  rewriter.setInsertionPoint(block->getTerminator());
  Operation *left = createConst(rewriter, 0);
  Operation *right = createConst(rewriter, 1);
  EXPECT_TRUE(order.isBeforeInBlock(left, right));

  // Always insert between `left` and `right`, alternating which side narrows
  // the gap.
  for (int i = 0; i < 200; ++i) {
    rewriter.setInsertionPoint(right);
    Operation *inserted = createConst(rewriter, i);
    if (i % 2 == 0)
      left = inserted;
    else
      right = inserted;
  }
  verifyAllPairs(order, block);
}

TEST_F(BlockOpOrderTest, MoveWithinAndAcrossBlocks) {
  func::FuncOp func;
  OwningOpRef<ModuleOp> module = createModuleWithFunc(func);
  Block *blockA = &func.getBody().front();

  IRRewriter rewriter(&context);
  BlockOpOrder order;
  rewriter.setListener(&order);

  Block *blockB = rewriter.createBlock(&func.getBody());
  rewriter.setInsertionPointToEnd(blockB);
  func::ReturnOp::create(rewriter, loc);

  rewriter.setInsertionPoint(blockA->getTerminator());
  SmallVector<Operation *> opsA;
  for (int i = 0; i < 8; ++i)
    opsA.push_back(createConst(rewriter, i));

  rewriter.setInsertionPoint(blockB->getTerminator());
  SmallVector<Operation *> opsB;
  for (int i = 0; i < 4; ++i)
    opsB.push_back(createConst(rewriter, 100 + i));

  verifyAllPairs(order, blockA);
  verifyAllPairs(order, blockB);

  // Move backward to front, forward before terminator, and swap neighbors.
  rewriter.moveOpBefore(opsA[5], &blockA->front());
  verifyAllPairs(order, blockA);

  rewriter.moveOpAfter(opsA[0], opsA[7]);
  verifyAllPairs(order, blockA);

  rewriter.moveOpBefore(opsA[3], opsA[2]);
  verifyAllPairs(order, blockA);

  // No-op move in place.
  rewriter.moveOpBefore(opsA[2], opsA[2]->getNextNode());
  verifyAllPairs(order, blockA);

  // Move across tracked blocks and back.
  rewriter.moveOpBefore(opsA[4], opsB[2]);
  verifyAllPairs(order, blockA);
  verifyAllPairs(order, blockB);

  rewriter.moveOpAfter(opsA[4], opsA[1]);
  verifyAllPairs(order, blockA);
  verifyAllPairs(order, blockB);

  // Move an op into a saturated gap to exercise rebalance on move.
  Operation *anchor = opsA[7];
  for (int i = 0; i < 40; ++i) {
    rewriter.setInsertionPoint(anchor);
    createConst(rewriter, 200 + i);
  }
  rewriter.moveOpBefore(opsA[1], anchor);
  verifyChainOrder(order, blockA);
}

TEST_F(BlockOpOrderTest, EmptyAndRepopulateTrackedBlockAndInlineRegion) {
  func::FuncOp func;
  OwningOpRef<ModuleOp> module = createModuleWithFunc(func);
  Block *block = &func.getBody().front();

  IRRewriter rewriter(&context);
  BlockOpOrder order;
  rewriter.setListener(&order);

  // Track `block`, empty it completely, and repopulate from scratch.
  Operation *term = block->getTerminator();
  rewriter.setInsertionPoint(term);
  Operation *op0 = createConst(rewriter, 0);
  EXPECT_TRUE(order.isBeforeInBlock(op0, term));
  rewriter.eraseOp(op0);
  rewriter.eraseOp(term);
  EXPECT_TRUE(block->empty());

  rewriter.setInsertionPointToStart(block);
  Operation *fresh0 = createConst(rewriter, 1);
  Operation *fresh1 = createConst(rewriter, 2);
  func::ReturnOp::create(rewriter, loc);
  verifyAllPairs(order, block);

  // Move a tracked block to a new function via inlineRegionBefore.
  rewriter.setInsertionPointToEnd(module->getBody());
  auto dstFunc = func::FuncOp::create(rewriter, loc, "dst",
                                      rewriter.getFunctionType({}, {}));
  rewriter.inlineRegionBefore(func.getBody(), dstFunc.getBody(),
                              dstFunc.getBody().end());
  EXPECT_TRUE(order.isBeforeInBlock(fresh0, fresh1));
  verifyAllPairs(order, block);
}

TEST_F(BlockOpOrderTest, EraseAndReplaceOperations) {
  func::FuncOp func;
  OwningOpRef<ModuleOp> module = createModuleWithFunc(func);
  Block *block = &func.getBody().front();

  IRRewriter rewriter(&context);
  BlockOpOrder order;
  rewriter.setListener(&order);

  rewriter.setInsertionPoint(block->getTerminator());
  SmallVector<Operation *> ops;
  for (int i = 0; i < 10; ++i)
    ops.push_back(createConst(rewriter, i));

  // Add an op with a nested block so erasing exercises recursive notifications.
  Value cond =
      arith::ConstantOp::create(rewriter, loc, rewriter.getBoolAttr(true));
  auto ifOp = scf::IfOp::create(rewriter, loc, cond, /*withElseRegion=*/false);
  rewriter.setInsertionPointToStart(ifOp.thenBlock());
  Operation *nestedA = createConst(rewriter, 42);
  Operation *nestedB = createConst(rewriter, 43);
  EXPECT_TRUE(order.isBeforeInBlock(nestedA, nestedB));

  verifyAllPairs(order, block);

  // Erase front, middle, nested-region op, and replace an op in place.
  rewriter.eraseOp(ops[0]);
  rewriter.eraseOp(ops[5]);
  rewriter.eraseOp(ifOp);
  rewriter.setInsertionPoint(ops[3]);
  rewriter.replaceOpWithNewOp<arith::ConstantOp>(
      ops[3], rewriter.getI32IntegerAttr(99));

  verifyAllPairs(order, block);
}

TEST_F(BlockOpOrderTest, SplitInlineAndMergeBlocks) {
  func::FuncOp func;
  OwningOpRef<ModuleOp> module = createModuleWithFunc(func);
  Block *block = &func.getBody().front();

  IRRewriter rewriter(&context);
  BlockOpOrder order;
  rewriter.setListener(&order);

  rewriter.setInsertionPoint(block->getTerminator());
  SmallVector<Operation *> ops;
  for (int i = 0; i < 8; ++i)
    ops.push_back(createConst(rewriter, i));
  verifyAllPairs(order, block);

  // Split block in the middle and verify both halves after further edits.
  Block *tail = rewriter.splitBlock(block, ops[4]->getIterator());
  verifyAllPairs(order, block);
  verifyAllPairs(order, tail);

  rewriter.setInsertionPoint(ops[6]);
  createConst(rewriter, 60);
  verifyAllPairs(order, tail);

  // Merge tail back into block.
  rewriter.mergeBlocks(tail, block);
  verifyAllPairs(order, block);

  // Inline a new block into the middle of `block`.
  Block *mid = rewriter.createBlock(&func.getBody());
  rewriter.setInsertionPointToEnd(mid);
  Operation *mid0 = createConst(rewriter, 100);
  Operation *mid1 = createConst(rewriter, 101);
  EXPECT_TRUE(order.isBeforeInBlock(mid0, mid1));

  rewriter.inlineBlockBefore(mid, ops[2]);
  verifyAllPairs(order, block);
}

TEST_F(BlockOpOrderTest, InvalidateAndClearRecoverAfterUntrackedMutation) {
  func::FuncOp func;
  OwningOpRef<ModuleOp> module = createModuleWithFunc(func);
  Block *block = &func.getBody().front();

  IRRewriter rewriter(&context);
  BlockOpOrder order;
  rewriter.setListener(&order);

  rewriter.setInsertionPoint(block->getTerminator());
  Operation *op0 = createConst(rewriter, 0);
  Operation *op1 = createConst(rewriter, 1);
  Operation *op2 = createConst(rewriter, 2);
  EXPECT_TRUE(order.isBeforeInBlock(op0, op2));

  // Mutate without notifying the listener, then invalidate the block.
  op2->moveBefore(op0);
  order.invalidate(block);
  verifyAllPairs(order, block);

  op1->moveBefore(op2);
  order.clear();
  verifyAllPairs(order, block);
}

TEST_F(BlockOpOrderTest, DominanceQueriesMatchDominanceInfo) {
  func::FuncOp func;
  OwningOpRef<ModuleOp> module = createModuleWithFunc(func);
  Block *entry = &func.getBody().front();

  IRRewriter rewriter(&context);
  BlockOpOrder order;
  rewriter.setListener(&order);

  // Build an entry block containing a nested `scf.if`, branching into a
  // diamond CFG (`thenBlock`, `elseBlock`, `mergeBlock`).
  rewriter.eraseOp(entry->getTerminator());
  rewriter.setInsertionPointToEnd(entry);
  Value cond =
      arith::ConstantOp::create(rewriter, loc, rewriter.getBoolAttr(true));
  Operation *beforeIf = createConst(rewriter, 1);
  auto ifOp = scf::IfOp::create(rewriter, loc, cond, /*withElseRegion=*/false);
  rewriter.setInsertionPointToStart(ifOp.thenBlock());
  Operation *insideIf0 = createConst(rewriter, 2);
  Operation *insideIf1 = createConst(rewriter, 3);
  rewriter.setInsertionPointAfter(ifOp);
  Operation *afterIf = createConst(rewriter, 4);

  Block *thenBlock = rewriter.createBlock(&func.getBody());
  Block *elseBlock = rewriter.createBlock(&func.getBody());
  Block *mergeBlock = rewriter.createBlock(&func.getBody());

  rewriter.setInsertionPointToEnd(entry);
  cf::CondBranchOp::create(rewriter, loc, cond, thenBlock, elseBlock);

  rewriter.setInsertionPointToEnd(thenBlock);
  createConst(rewriter, 5);
  cf::BranchOp::create(rewriter, loc, mergeBlock);

  rewriter.setInsertionPointToEnd(elseBlock);
  createConst(rewriter, 6);
  cf::BranchOp::create(rewriter, loc, mergeBlock);

  rewriter.setInsertionPointToEnd(mergeBlock);
  createConst(rewriter, 7);
  func::ReturnOp::create(rewriter, loc);

  // Same-block and nested-in-same-block queries must not construct
  // DominanceInfo.
  std::optional<DominanceInfo> lazyDom;
  EXPECT_TRUE(order.properlyDominates(beforeIf, insideIf0, lazyDom));
  EXPECT_FALSE(order.properlyDominates(afterIf, insideIf0, lazyDom));
  EXPECT_TRUE(order.properlyDominates(ifOp, insideIf0, lazyDom,
                                      /*enclosingOpOk=*/true));
  EXPECT_FALSE(order.properlyDominates(ifOp, insideIf0, lazyDom,
                                       /*enclosingOpOk=*/false));
  EXPECT_TRUE(order.properlyDominates(insideIf0, insideIf1, lazyDom));
  EXPECT_FALSE(order.properlyDominates(beforeIf, beforeIf, lazyDom));
  EXPECT_TRUE(order.dominates(beforeIf, beforeIf, lazyDom));
  EXPECT_FALSE(lazyDom.has_value());

  // Cross-block and all-pairs agreement with MLIR's DominanceInfo.
  DominanceInfo referenceDom(func);
  SmallVector<Operation *> allOps;
  func.walk([&](Operation *op) {
    if (op != func)
      allOps.push_back(op);
  });
  for (Operation *a : allOps) {
    for (Operation *b : allOps) {
      EXPECT_EQ(order.properlyDominates(a, b, lazyDom, /*enclosingOpOk=*/true),
                referenceDom.properlyDominates(a, b, /*enclosingOpOk=*/true));
      EXPECT_EQ(order.properlyDominates(a, b, lazyDom, /*enclosingOpOk=*/false),
                referenceDom.properlyDominates(a, b, /*enclosingOpOk=*/false));
      EXPECT_EQ(order.dominates(a, b, lazyDom), referenceDom.dominates(a, b));
    }
  }
  EXPECT_TRUE(lazyDom.has_value());

  // Graph region (`builtin.module`): every op in the block properly dominates
  // every op in the block, including itself.
  rewriter.setInsertionPointToEnd(module->getBody());
  auto func2 = func::FuncOp::create(rewriter, loc, "other",
                                    rewriter.getFunctionType({}, {}));
  std::optional<DominanceInfo> graphDom;
  DominanceInfo referenceModuleDom(*module);
  for (Operation *a : {func.getOperation(), func2.getOperation()}) {
    for (Operation *b : {func.getOperation(), func2.getOperation()}) {
      EXPECT_EQ(order.properlyDominates(a, b, graphDom),
                referenceModuleDom.properlyDominates(a, b));
      EXPECT_EQ(order.dominates(a, b, graphDom),
                referenceModuleDom.dominates(a, b));
    }
  }
  EXPECT_FALSE(graphDom.has_value());
}

TEST_F(BlockOpOrderTest, GreedyPatternRewriteDriverIntegration) {
  struct SplitConstantPattern : public OpRewritePattern<arith::ConstantOp> {
    BlockOpOrder &order;
    int &rewrites;
    SplitConstantPattern(MLIRContext *context, BlockOpOrder &order,
                         int &rewrites)
        : OpRewritePattern<arith::ConstantOp>(context), order(order),
          rewrites(rewrites) {}

    LogicalResult matchAndRewrite(arith::ConstantOp op,
                                  PatternRewriter &rewriter) const override {
      auto intAttr = dyn_cast<IntegerAttr>(op.getValue());
      if (!intAttr || intAttr.getInt() <= 1)
        return failure();
      int64_t val = intAttr.getInt();
      auto halfA = arith::ConstantOp::create(
          rewriter, op.getLoc(), rewriter.getI32IntegerAttr(val / 2));
      auto halfB = arith::ConstantOp::create(
          rewriter, op.getLoc(), rewriter.getI32IntegerAttr(val - val / 2));
      EXPECT_TRUE(order.isBeforeInBlock(halfA, halfB));
      EXPECT_TRUE(order.isBeforeInBlock(halfB, op));
      auto sum = arith::AddIOp::create(rewriter, op.getLoc(), halfA, halfB);
      EXPECT_TRUE(order.isBeforeInBlock(halfB, sum));
      rewriter.replaceOp(op, sum.getResult());
      ++rewrites;
      return success();
    }
  };

  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  OpBuilder builder(&context);
  builder.setInsertionPointToEnd(module->getBody());
  auto func =
      func::FuncOp::create(builder, loc, "greedy",
                           builder.getFunctionType({}, {builder.getI32Type()}));
  Block *entry = func.addEntryBlock();
  builder.setInsertionPointToEnd(entry);
  auto seed =
      arith::ConstantOp::create(builder, loc, builder.getI32IntegerAttr(64));
  func::ReturnOp::create(builder, loc, ValueRange{seed});

  BlockOpOrder order;
  int rewrites = 0;
  RewritePatternSet patterns(&context);
  patterns.add<SplitConstantPattern>(&context, order, rewrites);

  GreedyRewriteConfig config;
  config.setListener(&order);
  config.enableFolding(false);
  ASSERT_TRUE(
      succeeded(applyPatternsGreedily(func, std::move(patterns), config)));
  EXPECT_GT(rewrites, 0);
  verifyChainOrder(order, entry);
}

TEST_F(BlockOpOrderTest, RandomizedMutationsStress) {
  func::FuncOp func;
  OwningOpRef<ModuleOp> module = createModuleWithFunc(func);
  Block *block0 = &func.getBody().front();

  IRRewriter rewriter(&context);
  BlockOpOrder order;
  rewriter.setListener(&order);

  Block *block1 = rewriter.createBlock(&func.getBody());
  rewriter.setInsertionPointToEnd(block1);
  func::ReturnOp::create(rewriter, loc);
  Block *block2 = rewriter.createBlock(&func.getBody());
  rewriter.setInsertionPointToEnd(block2);
  func::ReturnOp::create(rewriter, loc);

  SmallVector<Block *> blocks = {block0, block1, block2};
  SmallVector<SmallVector<Operation *>> live(3);

  for (size_t b = 0; b < blocks.size(); ++b) {
    rewriter.setInsertionPoint(blocks[b]->getTerminator());
    for (int i = 0; i < 10; ++i)
      live[b].push_back(createConst(rewriter, i));
    verifyAllPairs(order, blocks[b]);
  }

  std::mt19937 rng(42);
  for (int step = 0; step < 1000; ++step) {
    size_t b = rng() % blocks.size();
    unsigned action = rng() % 10;
    if (action < 5 || live[b].empty()) {
      // Insert at front, before a random op, after a random op, or before end.
      unsigned where = rng() % 4;
      if (where == 0 || live[b].empty()) {
        rewriter.setInsertionPointToStart(blocks[b]);
      } else if (where == 1) {
        rewriter.setInsertionPoint(live[b][rng() % live[b].size()]);
      } else if (where == 2) {
        rewriter.setInsertionPointAfter(live[b][rng() % live[b].size()]);
      } else {
        rewriter.setInsertionPoint(blocks[b]->getTerminator());
      }
      live[b].push_back(createConst(rewriter, step));
    } else if (action < 8 && live[b].size() >= 2) {
      // Move within the same block or to another block.
      size_t idx = rng() % live[b].size();
      Operation *op = live[b][idx];
      size_t dstB = (rng() % 3 == 0) ? (rng() % blocks.size()) : b;
      if (live[dstB].empty() || rng() % 4 == 0) {
        rewriter.moveOpBefore(op, &blocks[dstB]->front());
      } else {
        Operation *target = live[dstB][rng() % live[dstB].size()];
        if (target != op) {
          if (rng() % 2 == 0)
            rewriter.moveOpBefore(op, target);
          else
            rewriter.moveOpAfter(op, target);
        }
      }
      if (dstB != b) {
        live[b].erase(live[b].begin() + idx);
        live[dstB].push_back(op);
      }
    } else {
      // Erase a random live op.
      size_t idx = rng() % live[b].size();
      Operation *op = live[b][idx];
      live[b].erase(live[b].begin() + idx);
      rewriter.eraseOp(op);
    }

    if (step % 100 == 99) {
      for (Block *block : blocks)
        verifyChainOrder(order, block);
    }
  }

  for (Block *block : blocks)
    verifyAllPairs(order, block);
}

TEST_F(BlockOpOrderTest, LargeBlockManyInsertions) {
  func::FuncOp func;
  OwningOpRef<ModuleOp> module = createModuleWithFunc(func);
  Block *block = &func.getBody().front();

  IRRewriter rewriter(&context);
  BlockOpOrder order;
  rewriter.setListener(&order);

  rewriter.setInsertionPoint(block->getTerminator());
  Operation *middleAnchor = nullptr;
  for (int i = 0; i < 10000; ++i) {
    Operation *op = createConst(rewriter, i);
    if (i == 5000)
      middleAnchor = op;
  }

  // Materialize initial labels.
  EXPECT_TRUE(order.isBeforeInBlock(&block->front(), middleAnchor));
  EXPECT_TRUE(order.isBeforeInBlock(middleAnchor, block->getTerminator()));

  for (int i = 0; i < 1000; ++i) {
    rewriter.setInsertionPointToStart(block);
    createConst(rewriter, i);
  }
  for (int i = 0; i < 1000; ++i) {
    rewriter.setInsertionPoint(middleAnchor);
    createConst(rewriter, i);
  }
  for (int i = 0; i < 1000; ++i) {
    rewriter.setInsertionPoint(block->getTerminator());
    createConst(rewriter, i);
  }

  verifyChainOrder(order, block);
}

TEST_F(BlockOpOrderTest, ReduceSliceCacheInvalidation) {
  context.allowUnregisteredDialects();
  func::FuncOp func;
  OwningOpRef<ModuleOp> module = createModuleWithFunc(func);
  Block *block = &func.getBody().front();

  IRRewriter rewriter(&context);
  BlockOpOrder order;
  rewriter.setListener(&order);
  rewriter.setInsertionPoint(block->getTerminator());

  Type i32 = rewriter.getI32Type();
  auto createUnregistered = [&](StringRef name, ValueRange operands,
                                unsigned numRegions = 0) {
    OperationState state(loc, name);
    state.addOperands(operands);
    state.addTypes(i32);
    for (unsigned i = 0; i < numRegions; ++i)
      state.addRegion();
    return rewriter.create(state);
  };

  Operation *src = createConst(rewriter, 0);
  Operation *unrelated = createConst(rewriter, 1);
  Operation *slice = createUnregistered("stablehlo.slice", {src->getResult(0)});
  Operation *reduce =
      createUnregistered("stablehlo.reduce", {slice->getResult(0)}, 1);
  Block *reduceBody = rewriter.createBlock(&reduce->getRegion(0));
  rewriter.setInsertionPoint(block->getTerminator());
  Operation *reshape =
      createUnregistered("stablehlo.reshape", {reduce->getResult(0)});
  Operation *add1 = createUnregistered(
      "stablehlo.add", {reshape->getResult(0), unrelated->getResult(0)});
  Operation *add2 = createUnregistered(
      "stablehlo.add", {add1->getResult(0), unrelated->getResult(0)});
  Operation *otherAdd = createUnregistered(
      "stablehlo.add", {unrelated->getResult(0), unrelated->getResult(0)});

  auto populateCache = [&]() {
    order.setReduceSliceSummary(add1, {add1, true});
    order.setReduceSliceSummary(add2, {add1, true});
    order.setReduceSliceSummary(otherAdd, {nullptr, true});
  };

  // Modifying an unrelated op preserves cached summaries.
  populateCache();
  rewriter.modifyOpInPlace(unrelated, [] {});
  EXPECT_NE(order.lookupReduceSliceSummary(add1), nullptr);
  EXPECT_NE(order.lookupReduceSliceSummary(add2), nullptr);
  EXPECT_NE(order.lookupReduceSliceSummary(otherAdd), nullptr);

  // Modifying `slice` propagates through slice -> reduce -> reshape -> add1 ->
  // add2 without disturbing unrelated entries.
  rewriter.modifyOpInPlace(slice, [] {});
  EXPECT_EQ(order.lookupReduceSliceSummary(add1), nullptr);
  EXPECT_EQ(order.lookupReduceSliceSummary(add2), nullptr);
  EXPECT_NE(order.lookupReduceSliceSummary(otherAdd), nullptr);

  // Inserting and erasing an op inside `stablehlo.reduce` invalidates its
  // cached ancestors.
  populateCache();
  rewriter.setInsertionPointToStart(reduceBody);
  Operation *bodyOp = createConst(rewriter, 42);
  EXPECT_EQ(order.lookupReduceSliceSummary(add1), nullptr);
  EXPECT_EQ(order.lookupReduceSliceSummary(add2), nullptr);
  EXPECT_NE(order.lookupReduceSliceSummary(otherAdd), nullptr);

  populateCache();
  rewriter.eraseOp(bodyOp);
  EXPECT_EQ(order.lookupReduceSliceSummary(add1), nullptr);
  EXPECT_EQ(order.lookupReduceSliceSummary(add2), nullptr);
  EXPECT_NE(order.lookupReduceSliceSummary(otherAdd), nullptr);

  // Modifying a cached op invalidates it and its cached ancestors.
  populateCache();
  rewriter.modifyOpInPlace(add1, [] {});
  EXPECT_EQ(order.lookupReduceSliceSummary(add1), nullptr);
  EXPECT_EQ(order.lookupReduceSliceSummary(add2), nullptr);
  EXPECT_NE(order.lookupReduceSliceSummary(otherAdd), nullptr);

  order.clear();
  EXPECT_EQ(order.lookupReduceSliceSummary(otherAdd), nullptr);
}

} // namespace
