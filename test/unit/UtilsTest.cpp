//===- UtilsTest.cpp - Unit tests for Enzyme-JAX utilities ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "src/enzyme_ad/jax/Utils.h"

#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Parser/Parser.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "stablehlo/dialect/StablehloOps.h"

#include <gtest/gtest.h>
#include <iterator>
#include <limits>

namespace mlir::enzyme {
namespace {

/// Test fixture loading the dialects exercised by `hasCompatibleSharding`.
class HasCompatibleShardingTest : public ::testing::Test {
protected:
  void SetUp() override {
    context.loadDialect<cf::ControlFlowDialect, func::FuncDialect,
                        sdy::SdyDialect, stablehlo::StablehloDialect>();
  }

  /// Parses `ir` into a verified module and returns it (asserting non-null).
  OwningOpRef<ModuleOp> parseModule(StringRef ir) {
    OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(ir, &context);
    EXPECT_TRUE(module) << "Failed to parse IR:\n" << ir.str();
    return module;
  }

  /// Looks up the single operation in `func` carrying a unit attribute `tag`.
  static Operation *findTaggedOp(func::FuncOp func, StringRef tag) {
    Operation *found = nullptr;
    func.walk([&](Operation *op) {
      if (op->hasAttr(tag))
        found = op;
    });
    return found;
  }

  MLIRContext context;
};

TEST_F(HasCompatibleShardingTest, UnannotatedAndAsymmetric) {
  OwningOpRef<ModuleOp> module = parseModule(R"mlir(
    sdy.mesh @mesh = <["x"=2, "y"=2]>
    func.func @f(%plain: tensor<4xf32>,
                 %sdy_arg: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
                 %mhlo_arg: tensor<4xf32> {mhlo.sharding = "{replicated}"})
        -> tensor<4xf32> {
      return %plain : tensor<4xf32>
    }
  )mlir");
  ASSERT_TRUE(module);
  auto func = module->lookupSymbol<func::FuncOp>("f");
  Value plain = func.getArgument(0);
  Value sdyArg = func.getArgument(1);
  Value mhloArg = func.getArgument(2);

  EXPECT_TRUE(hasCompatibleSharding(plain, plain));
  EXPECT_TRUE(hasCompatibleSharding(plain, sdyArg));
  EXPECT_TRUE(hasCompatibleSharding(plain, mhloArg));
  EXPECT_FALSE(hasCompatibleSharding(sdyArg, plain));
  EXPECT_FALSE(hasCompatibleSharding(mhloArg, plain));
}

TEST_F(HasCompatibleShardingTest, SdyMatchMismatchAndMultiResult) {
  OwningOpRef<ModuleOp> module = parseModule(R"mlir(
    sdy.mesh @mesh = <["x"=2, "y"=2]>
    func.func private @pair() -> (tensor<4xf32>, tensor<4xf32>)
    func.func @f(%x: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
                 %y: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>})
        -> tensor<4xf32> {
      %p:2 = func.call @pair() {
        tag_pair,
        sdy.sharding = #sdy.sharding_per_value<[
          <@mesh, [{"x"}]>, <@mesh, [{"y"}]>
        ]>
      } : () -> (tensor<4xf32>, tensor<4xf32>)
      return %p#0 : tensor<4xf32>
    }
  )mlir");
  ASSERT_TRUE(module);
  auto func = module->lookupSymbol<func::FuncOp>("f");
  Operation *pairOp = findTaggedOp(func, "tag_pair");
  ASSERT_NE(pairOp, nullptr);

  EXPECT_TRUE(hasCompatibleSharding(pairOp->getResult(0), func.getArgument(0)));
  EXPECT_FALSE(
      hasCompatibleSharding(pairOp->getResult(0), func.getArgument(1)));
  EXPECT_TRUE(hasCompatibleSharding(pairOp->getResult(1), func.getArgument(1)));
  EXPECT_FALSE(
      hasCompatibleSharding(pairOp->getResult(1), func.getArgument(0)));
}

TEST_F(HasCompatibleShardingTest, NonEntryFunctionBlockArgsGuarded) {
  // Entry block has 2 arguments with arg_attrs attached; ^bb1 has 3 arguments
  // so arg 0 tests argNumber < numArguments and arg 2 tests
  // argNumber >= numArguments.
  OwningOpRef<ModuleOp> module = parseModule(R"mlir(
    sdy.mesh @mesh = <["x"=2, "y"=2]>
    func.func @f(
        %a0: tensor<4xf32> {
          sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>,
          mhlo.sharding = "{replicated}"
        },
        %a1: tensor<4xf32> {
          sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>,
          mhlo.sharding = "{devices=[2]0,1}"
        }) -> tensor<4xf32> {
      cf.br ^bb1(%a1, %a1, %a0 : tensor<4xf32>, tensor<4xf32>, tensor<4xf32>)
    ^bb1(%b0: tensor<4xf32>, %b1: tensor<4xf32>, %b2: tensor<4xf32>):
      %plain = stablehlo.add %b0, %b0 {tag_plain} : tensor<4xf32>
      %sdy_x = stablehlo.add %b0, %b0 {
        tag_sdy_x,
        sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>
      } : tensor<4xf32>
      %mhlo_rep = stablehlo.add %b0, %b0 {
        tag_mhlo_rep,
        mhlo.sharding = "{replicated}"
      } : tensor<4xf32>
      return %plain : tensor<4xf32>
    }
  )mlir");
  ASSERT_TRUE(module);
  auto func = module->lookupSymbol<func::FuncOp>("f");
  auto it = func.getBlocks().begin();
  Block &bb1 = *std::next(it);
  Value b0 = bb1.getArgument(0);
  Value b2 = bb1.getArgument(2);
  Value plain = findTaggedOp(func, "tag_plain")->getResult(0);
  Value sdyX = findTaggedOp(func, "tag_sdy_x")->getResult(0);
  Value mhloRep = findTaggedOp(func, "tag_mhlo_rep")->getResult(0);

  // Neither b0 (index 0 < 2) nor b2 (index 2 >= 2) may inherit entry arg 0's
  // sharding or crash on out-of-bounds arg_attrs lookup.
  EXPECT_FALSE(hasCompatibleSharding(sdyX, b0));
  EXPECT_FALSE(hasCompatibleSharding(sdyX, b2));
  EXPECT_FALSE(hasCompatibleSharding(mhloRep, b0));
  EXPECT_FALSE(hasCompatibleSharding(mhloRep, b2));

  // As `fromValue`, non-entry block args have no sharding (so replacing them
  // with an unannotated value is safe and does not spuriously read entry
  // arg 0's sharding).
  EXPECT_TRUE(hasCompatibleSharding(b0, plain));
  EXPECT_TRUE(hasCompatibleSharding(b2, plain));
}

TEST_F(HasCompatibleShardingTest, SdyAsyncStartForwardingNonEntryBlockArg) {
  OwningOpRef<ModuleOp> module = parseModule(R"mlir(
    sdy.mesh @mesh = <["x"=2]>
    func.func @f(%a0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
        -> tensor<4xf32> {
      cf.br ^bb1(%a0, %a0 : tensor<4xf32>, tensor<4xf32>)
    ^bb1(%b0: tensor<4xf32>, %b1: tensor<4xf32>):
      %plain = stablehlo.add %b0, %b0 {tag_plain} : tensor<4xf32>
      %sdy_x = stablehlo.add %b0, %b0 {
        tag_sdy_x,
        sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>
      } : tensor<4xf32>
      %async0 = "stablehlo.async_start"(%b0) ({
      ^body0(%ab0: tensor<4xf32>):
        %g0 = "stablehlo.all_gather"(%ab0) <{all_gather_dim = 0 : i64, channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> : (tensor<4xf32>) -> tensor<8xf32>
        "stablehlo.return"(%g0) : (tensor<8xf32>) -> ()
      }) {tag_async0} : (tensor<4xf32>) -> !stablehlo.future<tensor<8xf32>>
      %async1 = "stablehlo.async_start"(%b1) ({
      ^body1(%ab1: tensor<4xf32>):
        %g1 = "stablehlo.all_gather"(%ab1) <{all_gather_dim = 0 : i64, channel_handle = #stablehlo.channel_handle<handle = 2, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> : (tensor<4xf32>) -> tensor<8xf32>
        "stablehlo.return"(%g1) : (tensor<8xf32>) -> ()
      }) {tag_async1} : (tensor<4xf32>) -> !stablehlo.future<tensor<8xf32>>
      return %plain : tensor<4xf32>
    }
  )mlir");
  ASSERT_TRUE(module);
  auto func = module->lookupSymbol<func::FuncOp>("f");
  Operation *asyncOp0 = findTaggedOp(func, "tag_async0");
  Operation *asyncOp1 = findTaggedOp(func, "tag_async1");
  ASSERT_NE(asyncOp0, nullptr);
  ASSERT_NE(asyncOp1, nullptr);
  Value ab0 = asyncOp0->getRegion(0).front().getArgument(0);
  Value ab1 = asyncOp1->getRegion(0).front().getArgument(0);
  Value plain = findTaggedOp(func, "tag_plain")->getResult(0);
  Value sdyX = findTaggedOp(func, "tag_sdy_x")->getResult(0);

  // sdy::getShardableValue forwards %ab0/%ab1 to %b0/%b1 (non-entry func args).
  EXPECT_FALSE(hasCompatibleSharding(sdyX, ab0));
  EXPECT_FALSE(hasCompatibleSharding(sdyX, ab1));
  EXPECT_TRUE(hasCompatibleSharding(ab0, plain));
  EXPECT_TRUE(hasCompatibleSharding(ab1, plain));
}

TEST_F(HasCompatibleShardingTest, MhloSingleValueAndMultiResultConservative) {
  OwningOpRef<ModuleOp> module = parseModule(R"mlir(
    func.func private @one() -> tensor<4xf32>
    func.func private @two() -> (tensor<4xf32>, tensor<4xf32>)
    func.func @f(
        %rep: tensor<4xf32> {mhlo.sharding = "{replicated}"},
        %tiled: tensor<4xf32> {mhlo.sharding = "{devices=[2]0,1}"},
        %plain: tensor<4xf32>) -> tensor<4xf32> {
      %op_rep = func.call @one() {
        tag_op_rep,
        mhlo.sharding = "{replicated}"
      } : () -> tensor<4xf32>
      %op_tiled = func.call @one() {
        tag_op_tiled,
        mhlo.sharding = "{devices=[2]0,1}"
      } : () -> tensor<4xf32>
      %pair_sharded:2 = func.call @two() {
        tag_pair_sharded,
        mhlo.sharding = "{{replicated}, {devices=[2]0,1}}"
      } : () -> (tensor<4xf32>, tensor<4xf32>)
      %pair_plain:2 = func.call @two() {tag_pair_plain}
          : () -> (tensor<4xf32>, tensor<4xf32>)
      return %rep : tensor<4xf32>
    }
  )mlir");
  ASSERT_TRUE(module);
  auto func = module->lookupSymbol<func::FuncOp>("f");
  Value rep = func.getArgument(0);
  Value tiled = func.getArgument(1);
  Value plain = func.getArgument(2);
  Value opRep = findTaggedOp(func, "tag_op_rep")->getResult(0);
  Value opTiled = findTaggedOp(func, "tag_op_tiled")->getResult(0);
  Operation *pairSharded = findTaggedOp(func, "tag_pair_sharded");
  Operation *pairPlain = findTaggedOp(func, "tag_pair_plain");

  EXPECT_TRUE(hasCompatibleSharding(rep, opRep));
  EXPECT_TRUE(hasCompatibleSharding(opRep, rep));
  EXPECT_FALSE(hasCompatibleSharding(rep, opTiled));
  EXPECT_FALSE(hasCompatibleSharding(opRep, tiled));

  // Multi-result ops carrying mhlo.sharding are not unpacked and return false
  // conservatively both as fromValue and as toValue.
  EXPECT_FALSE(hasCompatibleSharding(rep, pairSharded->getResult(0)));
  EXPECT_FALSE(hasCompatibleSharding(tiled, pairSharded->getResult(1)));
  EXPECT_FALSE(hasCompatibleSharding(pairSharded->getResult(0),
                                     pairSharded->getResult(0)));
  EXPECT_FALSE(hasCompatibleSharding(pairSharded->getResult(0), rep));

  // Unannotated multi-result ops remain compatible with unannotated values.
  EXPECT_TRUE(hasCompatibleSharding(pairPlain->getResult(0), plain));
  EXPECT_TRUE(hasCompatibleSharding(plain, pairSharded->getResult(0)));
}

TEST(ClampedAffineAxisTest, NormalizeCollapsesEqualBoundsBeforeOverflow) {
  ClampedAffineAxis axis{/*numIters=*/10,
                         /*stride=*/std::numeric_limits<int64_t>::max(),
                         /*offset=*/0, /*minBound=*/7, /*maxBound=*/7};
  EXPECT_TRUE(succeeded(axis.normalize()));
  EXPECT_TRUE(axis.isConstant());
  EXPECT_EQ(axis.offset, 7);
  EXPECT_FALSE(axis.minBound.has_value());
  EXPECT_FALSE(axis.maxBound.has_value());
}

TEST(ClampedAffineAxisTest, GetRangeClampsUnnormalizedAndRejectsInverted) {
  ClampedAffineAxis inverted{/*numIters=*/4, /*stride=*/0, /*offset=*/3,
                             /*minBound=*/5, /*maxBound=*/2};
  EXPECT_FALSE(inverted.getRange().has_value());

  ClampedAffineAxis unnormalizedConst{/*numIters=*/4, /*stride=*/0,
                                      /*offset=*/-3, /*minBound=*/0,
                                      /*maxBound=*/5};
  auto clampedRange = unnormalizedConst.getRange();
  ASSERT_TRUE(clampedRange.has_value());
  EXPECT_EQ(clampedRange->first, 0);
  EXPECT_EQ(clampedRange->second, 0);
}

TEST(ClampedAffineAxisTest, AddAndMulConstLeaveAxisUnchangedOnOverflow) {
  const int64_t maxI64 = std::numeric_limits<int64_t>::max();
  ClampedAffineAxis validAdd{/*numIters=*/4, /*stride=*/2,
                             /*offset=*/maxI64 - 6, /*minBound=*/std::nullopt,
                             /*maxBound=*/std::nullopt};
  ASSERT_TRUE(succeeded(validAdd.normalize()));
  ClampedAffineAxis beforeAdd = validAdd;
  EXPECT_TRUE(failed(validAdd.addConst(1)));
  EXPECT_EQ(validAdd, beforeAdd);

  ClampedAffineAxis validMul{/*numIters=*/4, /*stride=*/maxI64 / 4,
                             /*offset=*/0, /*minBound=*/std::nullopt,
                             /*maxBound=*/std::nullopt};
  ASSERT_TRUE(succeeded(validMul.normalize()));
  ClampedAffineAxis beforeMul = validMul;
  EXPECT_TRUE(failed(validMul.mulConst(2)));
  EXPECT_EQ(validMul, beforeMul);
}

TEST(ClampedAffineAxisTest, RejectsInvalidNumIters) {
  ClampedAffineAxis invalid{/*numIters=*/0, /*stride=*/1, /*offset=*/0,
                            /*minBound=*/std::nullopt,
                            /*maxBound=*/std::nullopt};
  EXPECT_TRUE(failed(invalid.mulConst(0)));
  EXPECT_TRUE(failed(invalid.applyLowerClamp(0)));
  EXPECT_TRUE(failed(invalid.applyUpperClamp(0)));
}

} // namespace
} // namespace mlir::enzyme
