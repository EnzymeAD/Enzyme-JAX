//===- thrust_rewrite_test.cpp - Unit tests for ThrustRewrite -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "src/enzyme_ad/jax/Passes/ThrustRewrite.h"

#include <cstdint>
#include <limits>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/AtomicOrdering.h"
#include "llvm/Support/ModRef.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Triple.h"

namespace mlir::enzyme {
namespace {

using ::testing::Eq;
using ::testing::IsEmpty;
using ::testing::IsNull;
using ::testing::NotNull;

constexpr llvm::StringLiteral kLp64Triple = "x86_64-unknown-linux-gnu";
constexpr llvm::StringLiteral kLp64DataLayout =
    "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-"
    "n8:16:32:64-S128";

void initLp64Module(llvm::Module &module) {
  module.setTargetTriple(llvm::Triple(kLp64Triple));
  module.setDataLayout(kLp64DataLayout);
}

std::string verifyModuleToString(const llvm::Module &module) {
  std::string err;
  llvm::raw_string_ostream os(err);
  llvm::verifyModule(module, &os);
  return err;
}

// Adds a placeholder body to `fn` (optionally calling `callee`) and an external
// caller so GlobalDCE retains `fn` after rewriting sets InternalLinkage.
llvm::Function *addRetainedFunction(llvm::Module &module, llvm::StringRef name,
                                    llvm::FunctionType *fnTy,
                                    llvm::Function *innerCallee = nullptr) {
  llvm::LLVMContext &ctx = module.getContext();
  auto *fn = llvm::Function::Create(fnTy, llvm::Function::LinkOnceODRLinkage,
                                    name, &module);
  auto *entry = llvm::BasicBlock::Create(ctx, "entry", fn);
  llvm::IRBuilder<> b(entry);
  if (innerCallee)
    b.CreateCall(innerCallee);
  if (fnTy->getReturnType()->isVoidTy())
    b.CreateRetVoid();
  else
    b.CreateRet(llvm::Constant::getNullValue(fnTy->getReturnType()));

  auto *caller = llvm::Function::Create(
      llvm::FunctionType::get(llvm::Type::getVoidTy(ctx), /*isVarArg=*/false),
      llvm::Function::ExternalLinkage, "caller_" + name, &module);
  llvm::IRBuilder<> cb(llvm::BasicBlock::Create(ctx, "entry", caller));
  llvm::SmallVector<llvm::Value *> args;
  for (llvm::Type *paramTy : fnTy->params())
    args.push_back(llvm::Constant::getNullValue(paramTy));
  cb.CreateCall(fn, args);
  cb.CreateRetVoid();
  return fn;
}

llvm::BasicBlock *findBlock(llvm::Function &fn, llvm::StringRef name) {
  for (llvm::BasicBlock &bb : fn) {
    if (bb.getName() == name)
      return &bb;
  }
  return nullptr;
}

bool isTrapOnlyBlock(const llvm::BasicBlock &bb) {
  auto it = bb.begin();
  if (it == bb.end())
    return false;
  const auto *intrinsic = llvm::dyn_cast<llvm::IntrinsicInst>(&*it++);
  if (!intrinsic || intrinsic->getIntrinsicID() != llvm::Intrinsic::trap)
    return false;
  if (it == bb.end() || !llvm::isa<llvm::UnreachableInst>(&*it++))
    return false;
  return it == bb.end();
}

bool isTrapStub(const llvm::Function &fn) {
  return fn.hasInternalLinkage() && fn.doesNotThrow() && fn.size() == 1 &&
         isTrapOnlyBlock(fn.getEntryBlock());
}

bool callsNamedFunction(const llvm::BasicBlock &bb, llvm::StringRef name) {
  for (const llvm::Instruction &inst : bb) {
    if (const auto *call = llvm::dyn_cast<llvm::CallBase>(&inst)) {
      if (const llvm::Function *callee = call->getCalledFunction()) {
        if (callee->getName() == name)
          return true;
      }
    }
  }
  return false;
}

template <typename InstT> bool containsInst(const llvm::Function &fn) {
  for (const llvm::BasicBlock &bb : fn) {
    for (const llvm::Instruction &inst : bb) {
      if (llvm::isa<InstT>(&inst))
        return true;
    }
  }
  return false;
}

bool hasCondBranchOnConst(const llvm::BasicBlock &bb,
                          llvm::CmpInst::Predicate pred, uint64_t rhsVal,
                          llvm::StringRef trueName, llvm::StringRef falseName) {
  const auto *br = llvm::dyn_cast<llvm::CondBrInst>(bb.getTerminator());
  if (!br)
    return false;
  const auto *cmp = llvm::dyn_cast<llvm::ICmpInst>(br->getCondition());
  if (!cmp || cmp->getPredicate() != pred)
    return false;
  const auto *rhs = llvm::dyn_cast<llvm::ConstantInt>(cmp->getOperand(1));
  if (!rhs || rhs->getZExtValue() != rhsVal)
    return false;
  return br->getSuccessor(0)->getName() == trueName &&
         br->getSuccessor(1)->getName() == falseName;
}

bool hasMonotonicAtomicRmw(const llvm::Function &fn,
                           llvm::AtomicRMWInst::BinOp op,
                           llvm::Type *valTy) {
  for (const llvm::BasicBlock &bb : fn) {
    for (const llvm::Instruction &inst : bb) {
      if (const auto *rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&inst)) {
        if (rmw->getOperation() == op &&
            rmw->getOrdering() == llvm::AtomicOrdering::Monotonic &&
            rmw->getValOperand()->getType() == valTy) {
          return true;
        }
      }
    }
  }
  return false;
}

llvm::Value *getReturnedPhiIncomingFrom(const llvm::BasicBlock &doneBB,
                                        const llvm::BasicBlock *predBB) {
  const auto *ret = llvm::dyn_cast<llvm::ReturnInst>(doneBB.getTerminator());
  if (!ret)
    return nullptr;
  const auto *phi = llvm::dyn_cast_or_null<llvm::PHINode>(ret->getReturnValue());
  if (!phi)
    return nullptr;
  int idx = phi->getBasicBlockIndex(predBB);
  return idx >= 0 ? phi->getIncomingValue(idx) : nullptr;
}

llvm::Function *buildAndRewriteReduce(llvm::Module &module,
                                      llvm::StringRef mangledName,
                                      llvm::Type *retTy, llvm::Type *sizeTy,
                                      llvm::Type *initTy) {
  llvm::LLVMContext &ctx = module.getContext();
  llvm::Type *i32Ty = llvm::Type::getInt32Ty(ctx);
  llvm::Type *ptrTy = llvm::PointerType::getUnqual(ctx);
  auto *fnTy = llvm::FunctionType::get(
      retTy, {i32Ty, ptrTy, sizeTy, initTy, i32Ty}, /*isVarArg=*/false);
  llvm::Function *fn = addRetainedFunction(module, mangledName, fnTy);
  rewriteThrustForNonGpuBackends(module);
  return fn;
}

TEST(ThrustRewriteTest, RewritesSignedPlusReduceWithEmptyAndOverflowGuards) {
  llvm::LLVMContext ctx;
  llvm::Module module("thrust_rewrite_test", ctx);
  initLp64Module(module);
  llvm::Type *i32Ty = llvm::Type::getInt32Ty(ctx);
  // thrust::cuda_cub::reduce_n_impl(int, int*, int, int, std::plus<int>)
  constexpr llvm::StringLiteral kReduceI32 =
      "_ZN6thrust8cuda_cub13reduce_n_implEiPiiiSt4plusIiE";

  llvm::Function *fn =
      buildAndRewriteReduce(module, kReduceI32, i32Ty, i32Ty, i32Ty);

  ASSERT_THAT(verifyModuleToString(module), IsEmpty());
  EXPECT_TRUE(fn->hasInternalLinkage());
  EXPECT_TRUE(fn->doesNotThrow());
  EXPECT_TRUE(containsInst<llvm::SExtInst>(*fn));
  EXPECT_TRUE(hasCondBranchOnConst(fn->getEntryBlock(), llvm::ICmpInst::ICMP_SGT,
                                   0, "launch", "done"));

  llvm::BasicBlock *launchBB = findBlock(*fn, "launch");
  llvm::BasicBlock *overflowBB = findBlock(*fn, "grid_overflow");
  llvm::BasicBlock *doLaunchBB = findBlock(*fn, "do_launch");
  llvm::BasicBlock *doneBB = findBlock(*fn, "done");
  ASSERT_THAT(launchBB, NotNull());
  ASSERT_THAT(overflowBB, NotNull());
  ASSERT_THAT(doLaunchBB, NotNull());
  ASSERT_THAT(doneBB, NotNull());

  EXPECT_TRUE(hasCondBranchOnConst(
      *launchBB, llvm::ICmpInst::ICMP_UGT,
      static_cast<uint64_t>(std::numeric_limits<int32_t>::max()),
      "grid_overflow", "do_launch"));
  EXPECT_TRUE(isTrapOnlyBlock(*overflowBB));
  EXPECT_TRUE(callsNamedFunction(*doLaunchBB, "cudaMalloc"));
  EXPECT_TRUE(callsNamedFunction(*doLaunchBB, "cudaMemcpy"));
  EXPECT_TRUE(callsNamedFunction(*doLaunchBB, "__mlir_cuda_caller_phase3"));
  EXPECT_TRUE(callsNamedFunction(*doLaunchBB, "cudaFree"));
  EXPECT_THAT(getReturnedPhiIncomingFrom(*doneBB, &fn->getEntryBlock()),
              Eq(fn->getArg(3)));

  llvm::Function *kernel =
      module.getFunction("reactant$__thrust_reduce_kernel_0");
  ASSERT_THAT(kernel, NotNull());
  EXPECT_TRUE(
      hasMonotonicAtomicRmw(*kernel, llvm::AtomicRMWInst::Add, i32Ty));
}

TEST(ThrustRewriteTest, RewritesUnsignedCountAndCudaStdPlusReduce) {
  llvm::LLVMContext ctx;
  llvm::Module module("thrust_rewrite_test", ctx);
  initLp64Module(module);
  llvm::Type *i64Ty = llvm::Type::getInt64Ty(ctx);
  // thrust::cuda_cub::reduce_n_impl(int, int*, unsigned long, unsigned long,
  //                                 cuda::std::plus<unsigned long>)
  constexpr llvm::StringLiteral kReduceUnsigned =
      "_ZN6thrust8cuda_cub13reduce_n_implEiPimmN4cuda3std4plusImEE";

  llvm::Function *fn =
      buildAndRewriteReduce(module, kReduceUnsigned, i64Ty, i64Ty, i64Ty);

  ASSERT_THAT(verifyModuleToString(module), IsEmpty());
  EXPECT_TRUE(hasCondBranchOnConst(fn->getEntryBlock(), llvm::ICmpInst::ICMP_UGT,
                                   0, "launch", "done"));
  llvm::Function *kernel =
      module.getFunction("reactant$__thrust_reduce_kernel_0");
  ASSERT_THAT(kernel, NotNull());
  EXPECT_TRUE(containsInst<llvm::SExtInst>(*kernel));
  EXPECT_TRUE(hasMonotonicAtomicRmw(*kernel, llvm::AtomicRMWInst::Add, i64Ty));
}

TEST(ThrustRewriteTest, SignExtendsSignedCharToLongForThrustPlus) {
  llvm::LLVMContext ctx;
  llvm::Module module("thrust_rewrite_test", ctx);
  initLp64Module(module);
  llvm::Type *i32Ty = llvm::Type::getInt32Ty(ctx);
  llvm::Type *i64Ty = llvm::Type::getInt64Ty(ctx);
  // thrust::cuda_cub::reduce_n_impl(int, signed char*, int, long,
  //                                 thrust::plus<long>)
  buildAndRewriteReduce(module,
                        "_ZN6thrust8cuda_cub13reduce_n_implEiPailNS_4plusIlEE",
                        i64Ty, i32Ty, i64Ty);

  ASSERT_THAT(verifyModuleToString(module), IsEmpty());
  llvm::Function *kernel =
      module.getFunction("reactant$__thrust_reduce_kernel_0");
  ASSERT_THAT(kernel, NotNull());
  EXPECT_TRUE(containsInst<llvm::SExtInst>(*kernel));
}

TEST(ThrustRewriteTest, ZeroExtendsUnsignedCharToUnsignedLong) {
  llvm::LLVMContext ctx;
  llvm::Module module("thrust_rewrite_test", ctx);
  initLp64Module(module);
  llvm::Type *i32Ty = llvm::Type::getInt32Ty(ctx);
  llvm::Type *i64Ty = llvm::Type::getInt64Ty(ctx);
  // thrust::cuda_cub::reduce_n_impl(int, unsigned char*, int, unsigned long,
  //                                 std::plus<unsigned long>)
  buildAndRewriteReduce(module,
                        "_ZN6thrust8cuda_cub13reduce_n_implEiPhimSt4plusImE",
                        i64Ty, i32Ty, i64Ty);

  ASSERT_THAT(verifyModuleToString(module), IsEmpty());
  llvm::Function *kernel =
      module.getFunction("reactant$__thrust_reduce_kernel_0");
  ASSERT_THAT(kernel, NotNull());
  EXPECT_TRUE(containsInst<llvm::ZExtInst>(*kernel));
}

TEST(ThrustRewriteTest, ConvertsSignedIntToFloatWithSIToFPAndFAdd) {
  llvm::LLVMContext ctx;
  llvm::Module module("thrust_rewrite_test", ctx);
  initLp64Module(module);
  llvm::Type *i32Ty = llvm::Type::getInt32Ty(ctx);
  llvm::Type *f32Ty = llvm::Type::getFloatTy(ctx);
  // thrust::cuda_cub::reduce_n_impl(int, int*, int, float, std::plus<float>)
  buildAndRewriteReduce(module,
                        "_ZN6thrust8cuda_cub13reduce_n_implEiPiifSt4plusIfE",
                        f32Ty, i32Ty, f32Ty);

  ASSERT_THAT(verifyModuleToString(module), IsEmpty());
  llvm::Function *kernel =
      module.getFunction("reactant$__thrust_reduce_kernel_0");
  ASSERT_THAT(kernel, NotNull());
  EXPECT_TRUE(containsInst<llvm::SIToFPInst>(*kernel));
  EXPECT_TRUE(hasMonotonicAtomicRmw(*kernel, llvm::AtomicRMWInst::FAdd, f32Ty));
}

TEST(ThrustRewriteTest, ConvertsUnsignedIntToFloatWithUIToFP) {
  llvm::LLVMContext ctx;
  llvm::Module module("thrust_rewrite_test", ctx);
  initLp64Module(module);
  llvm::Type *i32Ty = llvm::Type::getInt32Ty(ctx);
  llvm::Type *f32Ty = llvm::Type::getFloatTy(ctx);
  // thrust::cuda_cub::reduce_n_impl(int, unsigned int*, int, float,
  //                                 std::plus<float>)
  buildAndRewriteReduce(module,
                        "_ZN6thrust8cuda_cub13reduce_n_implEiPjifSt4plusIfE",
                        f32Ty, i32Ty, f32Ty);

  ASSERT_THAT(verifyModuleToString(module), IsEmpty());
  llvm::Function *kernel =
      module.getFunction("reactant$__thrust_reduce_kernel_0");
  ASSERT_THAT(kernel, NotNull());
  EXPECT_TRUE(containsInst<llvm::UIToFPInst>(*kernel));
}

TEST(ThrustRewriteTest, ConvertsFloatToSignedIntWithFPToSI) {
  llvm::LLVMContext ctx;
  llvm::Module module("thrust_rewrite_test", ctx);
  initLp64Module(module);
  llvm::Type *i32Ty = llvm::Type::getInt32Ty(ctx);
  // thrust::cuda_cub::reduce_n_impl(int, float*, int, int, std::plus<int>)
  buildAndRewriteReduce(module,
                        "_ZN6thrust8cuda_cub13reduce_n_implEiPfiiSt4plusIiE",
                        i32Ty, i32Ty, i32Ty);

  ASSERT_THAT(verifyModuleToString(module), IsEmpty());
  llvm::Function *kernel =
      module.getFunction("reactant$__thrust_reduce_kernel_0");
  ASSERT_THAT(kernel, NotNull());
  EXPECT_TRUE(containsInst<llvm::FPToSIInst>(*kernel));
}

TEST(ThrustRewriteTest, ConvertsFloatToUnsignedIntWithFPToUI) {
  llvm::LLVMContext ctx;
  llvm::Module module("thrust_rewrite_test", ctx);
  initLp64Module(module);
  llvm::Type *i32Ty = llvm::Type::getInt32Ty(ctx);
  // thrust::cuda_cub::reduce_n_impl(int, float*, int, unsigned int,
  //                                 std::plus<unsigned int>)
  buildAndRewriteReduce(module,
                        "_ZN6thrust8cuda_cub13reduce_n_implEiPfijSt4plusIjE",
                        i32Ty, i32Ty, i32Ty);

  ASSERT_THAT(verifyModuleToString(module), IsEmpty());
  llvm::Function *kernel =
      module.getFunction("reactant$__thrust_reduce_kernel_0");
  ASSERT_THAT(kernel, NotNull());
  EXPECT_TRUE(containsInst<llvm::FPToUIInst>(*kernel));
}

TEST(ThrustRewriteTest, WidensFloatToDoubleWithFPExtAndFAdd) {
  llvm::LLVMContext ctx;
  llvm::Module module("thrust_rewrite_test", ctx);
  initLp64Module(module);
  llvm::Type *i32Ty = llvm::Type::getInt32Ty(ctx);
  llvm::Type *f64Ty = llvm::Type::getDoubleTy(ctx);
  // thrust::cuda_cub::reduce_n_impl(int, float*, int, double,
  //                                 std::plus<double>)
  buildAndRewriteReduce(module,
                        "_ZN6thrust8cuda_cub13reduce_n_implEiPfidSt4plusIdE",
                        f64Ty, i32Ty, f64Ty);

  ASSERT_THAT(verifyModuleToString(module), IsEmpty());
  llvm::Function *kernel =
      module.getFunction("reactant$__thrust_reduce_kernel_0");
  ASSERT_THAT(kernel, NotNull());
  EXPECT_TRUE(containsInst<llvm::FPExtInst>(*kernel));
  EXPECT_TRUE(hasMonotonicAtomicRmw(*kernel, llvm::AtomicRMWInst::FAdd, f64Ty));
}

TEST(ThrustRewriteTest, TrapsNonPlusReduceBinaryOp) {
  llvm::LLVMContext ctx;
  llvm::Module module("thrust_rewrite_test", ctx);
  initLp64Module(module);
  llvm::Type *i32Ty = llvm::Type::getInt32Ty(ctx);
  // thrust::cuda_cub::reduce_n_impl(int, int*, int, int, thrust::maximum<int>)
  llvm::Function *fn = buildAndRewriteReduce(
      module, "_ZN6thrust8cuda_cub13reduce_n_implEiPiiiNS_7maximumIiEE", i32Ty,
      i32Ty, i32Ty);

  ASSERT_THAT(verifyModuleToString(module), IsEmpty());
  EXPECT_TRUE(isTrapStub(*fn));
  EXPECT_THAT(module.getFunction("reactant$__thrust_reduce_kernel_0"),
              IsNull());
}

TEST(ThrustRewriteTest, TrapsBoolReduceReturnType) {
  llvm::LLVMContext ctx;
  llvm::Module module("thrust_rewrite_test", ctx);
  initLp64Module(module);
  llvm::Type *i1Ty = llvm::Type::getInt1Ty(ctx);
  llvm::Type *i32Ty = llvm::Type::getInt32Ty(ctx);
  // thrust::cuda_cub::reduce_n_impl(int, bool*, int, bool, std::plus<bool>)
  llvm::Function *fn = buildAndRewriteReduce(
      module, "_ZN6thrust8cuda_cub13reduce_n_implEiPbibSt4plusIbE", i1Ty, i32Ty,
      i1Ty);

  ASSERT_THAT(verifyModuleToString(module), IsEmpty());
  EXPECT_TRUE(isTrapStub(*fn));
}

TEST(ThrustRewriteTest, RewritesTransparentPlusVoidWhenElemMatchesRet) {
  llvm::LLVMContext ctx;
  llvm::Module module("thrust_rewrite_test", ctx);
  initLp64Module(module);
  llvm::Type *i32Ty = llvm::Type::getInt32Ty(ctx);
  // thrust::cuda_cub::reduce_n_impl(int, int*, int, int, thrust::plus<void>)
  buildAndRewriteReduce(module,
                        "_ZN6thrust8cuda_cub13reduce_n_implEiPiiiNS_4plusIvEE",
                        i32Ty, i32Ty, i32Ty);

  ASSERT_THAT(verifyModuleToString(module), IsEmpty());
  EXPECT_THAT(module.getFunction("reactant$__thrust_reduce_kernel_0"),
              NotNull());
}

TEST(ThrustRewriteTest, RewritesInlineNamespaceCudaStdPlus) {
  llvm::LLVMContext ctx;
  llvm::Module module("thrust_rewrite_test", ctx);
  initLp64Module(module);
  llvm::Type *i32Ty = llvm::Type::getInt32Ty(ctx);
  // thrust::cuda_cub::reduce_n_impl(int, unsigned long*, int, int,
  //                                 cuda::std::__4::plus<int>)
  buildAndRewriteReduce(
      module,
      "_ZN6thrust8cuda_cub13reduce_n_implEiPmiiN4cuda3std3__44plusIiEE", i32Ty,
      i32Ty, i32Ty);

  ASSERT_THAT(verifyModuleToString(module), IsEmpty());
  llvm::Function *kernel =
      module.getFunction("reactant$__thrust_reduce_kernel_0");
  ASSERT_THAT(kernel, NotNull());
  EXPECT_TRUE(containsInst<llvm::TruncInst>(*kernel));
}

TEST(ThrustRewriteTest, TrapsTransparentPlusVoidWhenElemDiffersFromRet) {
  llvm::LLVMContext ctx;
  llvm::Module module("thrust_rewrite_test", ctx);
  initLp64Module(module);
  llvm::Type *i32Ty = llvm::Type::getInt32Ty(ctx);
  // thrust::cuda_cub::reduce_n_impl(int, float*, int, int, thrust::plus<void>)
  llvm::Function *fn = buildAndRewriteReduce(
      module, "_ZN6thrust8cuda_cub13reduce_n_implEiPfiiNS_4plusIvEE", i32Ty,
      i32Ty, i32Ty);

  ASSERT_THAT(verifyModuleToString(module), IsEmpty());
  EXPECT_TRUE(isTrapStub(*fn));
}

TEST(ThrustRewriteTest, TrapsMismatchedPlusTemplateArgument) {
  llvm::LLVMContext ctx;
  llvm::Module module("thrust_rewrite_test", ctx);
  initLp64Module(module);
  llvm::Type *i32Ty = llvm::Type::getInt32Ty(ctx);
  // thrust::cuda_cub::reduce_n_impl(int, float*, int, int, thrust::plus<float>)
  llvm::Function *fn = buildAndRewriteReduce(
      module, "_ZN6thrust8cuda_cub13reduce_n_implEiPfiiNS_4plusIfEE", i32Ty,
      i32Ty, i32Ty);

  ASSERT_THAT(verifyModuleToString(module), IsEmpty());
  EXPECT_TRUE(isTrapStub(*fn));
}

TEST(ThrustRewriteTest, TrapsBoolPlusTemplateArgumentOnByteReturn) {
  llvm::LLVMContext ctx;
  llvm::Module module("thrust_rewrite_test", ctx);
  initLp64Module(module);
  llvm::Type *i8Ty = llvm::Type::getInt8Ty(ctx);
  llvm::Type *i32Ty = llvm::Type::getInt32Ty(ctx);
  // thrust::cuda_cub::reduce_n_impl(int, unsigned char*, int, unsigned char,
  //                                 std::plus<bool>)
  llvm::Function *fn = buildAndRewriteReduce(
      module, "_ZN6thrust8cuda_cub13reduce_n_implEiPhihSt4plusIbE", i8Ty, i32Ty,
      i8Ty);

  ASSERT_THAT(verifyModuleToString(module), IsEmpty());
  EXPECT_TRUE(isTrapStub(*fn));
}

TEST(ThrustRewriteTest, TrapsPlusTemplateArgumentSignednessMismatch) {
  llvm::LLVMContext ctx;
  llvm::Module module("thrust_rewrite_test", ctx);
  initLp64Module(module);
  llvm::Type *i32Ty = llvm::Type::getInt32Ty(ctx);
  // thrust::cuda_cub::reduce_n_impl(int, float*, int, int,
  //                                 std::plus<unsigned int>)
  llvm::Function *fn = buildAndRewriteReduce(
      module, "_ZN6thrust8cuda_cub13reduce_n_implEiPfiiSt4plusIjE", i32Ty,
      i32Ty, i32Ty);

  ASSERT_THAT(verifyModuleToString(module), IsEmpty());
  EXPECT_TRUE(isTrapStub(*fn));
}

TEST(ThrustRewriteTest, Uses32BitSizeTForCudaRuntimeCallsOnIlp32Module) {
  llvm::LLVMContext ctx;
  llvm::Module module("thrust_rewrite_test", ctx);
  module.setTargetTriple(llvm::Triple("i386-unknown-linux-gnu"));
  module.setDataLayout("e-m:e-p:32:32-i64:32-f64:32-n8:16:32-S128");
  llvm::Type *i32Ty = llvm::Type::getInt32Ty(ctx);
  llvm::Type *ptrTy = llvm::PointerType::getUnqual(ctx);
  llvm::Function::Create(
      llvm::FunctionType::get(i32Ty, {ptrTy, i32Ty}, /*isVarArg=*/false),
      llvm::Function::ExternalLinkage, "cudaMalloc", &module);
  llvm::Function::Create(
      llvm::FunctionType::get(i32Ty, {ptrTy, ptrTy, i32Ty, i32Ty},
                              /*isVarArg=*/false),
      llvm::Function::ExternalLinkage, "cudaMemcpy", &module);

  llvm::Function *fn = buildAndRewriteReduce(
      module, "_ZN6thrust8cuda_cub13reduce_n_implEiPiiiSt4plusIiE", i32Ty,
      i32Ty, i32Ty);

  ASSERT_THAT(verifyModuleToString(module), IsEmpty());
  llvm::BasicBlock *doLaunchBB = findBlock(*fn, "do_launch");
  ASSERT_THAT(doLaunchBB, NotNull());
  EXPECT_TRUE(callsNamedFunction(*doLaunchBB, "cudaMalloc"));
  EXPECT_TRUE(callsNamedFunction(*doLaunchBB, "cudaMemcpy"));
}

TEST(ThrustRewriteTest, TrapsVoidAndMismatchedAndByValReduceSignatures) {
  llvm::LLVMContext ctx;
  llvm::Module module("thrust_rewrite_test", ctx);
  initLp64Module(module);
  llvm::Type *voidTy = llvm::Type::getVoidTy(ctx);
  llvm::Type *i32Ty = llvm::Type::getInt32Ty(ctx);
  llvm::Type *i64Ty = llvm::Type::getInt64Ty(ctx);
  llvm::Type *ptrTy = llvm::PointerType::getUnqual(ctx);
  constexpr llvm::StringLiteral kBase =
      "_ZN6thrust8cuda_cub13reduce_n_implEiPiiiSt4plusIiE";

  llvm::Function *voidFn = addRetainedFunction(
      module, (kBase + ".void").str(),
      llvm::FunctionType::get(voidTy, {i32Ty, ptrTy, i32Ty, i32Ty, i32Ty},
                              false));
  llvm::Function *mismatchFn = addRetainedFunction(
      module, (kBase + ".mismatch").str(),
      llvm::FunctionType::get(i32Ty, {i32Ty, ptrTy, i32Ty, i64Ty, i32Ty},
                              false));
  llvm::Function *byValFn = addRetainedFunction(
      module, (kBase + ".byval").str(),
      llvm::FunctionType::get(i32Ty, {i32Ty, ptrTy, i32Ty, i32Ty, i32Ty},
                              false));
  byValFn->addParamAttr(1, llvm::Attribute::getWithByValType(ctx, i32Ty));

  rewriteThrustForNonGpuBackends(module);

  ASSERT_THAT(verifyModuleToString(module), IsEmpty());
  EXPECT_TRUE(isTrapStub(*voidFn));
  EXPECT_TRUE(isTrapStub(*mismatchFn));
  EXPECT_TRUE(isTrapStub(*byValFn));
}

TEST(ThrustRewriteTest, TrapsUnsupportedWrappersAndRunsGlobalDCE) {
  llvm::LLVMContext ctx;
  llvm::Module module("thrust_rewrite_test", ctx);
  initLp64Module(module);
  llvm::Type *voidTy = llvm::Type::getVoidTy(ctx);
  llvm::Type *i32Ty = llvm::Type::getInt32Ty(ctx);
  llvm::Type *ptrTy = llvm::PointerType::getUnqual(ctx);

  auto *deadCubKernel = llvm::Function::Create(
      llvm::FunctionType::get(voidTy, /*isVarArg=*/false),
      llvm::Function::InternalLinkage, "dead_cub_kernel", &module);
  llvm::IRBuilder<>(llvm::BasicBlock::Create(ctx, "entry", deadCubKernel))
      .CreateRetVoid();

  llvm::Function *countFn = addRetainedFunction(
      module, "_ZN6thrust8cuda_cub5countEiPiii",
      llvm::FunctionType::get(i32Ty, {i32Ty, ptrTy, i32Ty, i32Ty}, false),
      deadCubKernel);
  llvm::Function *sortFn = addRetainedFunction(
      module, "_ZN6thrust8cuda_cub10smart_sortEiPii",
      llvm::FunctionType::get(voidTy, {i32Ty, ptrTy, i32Ty}, false));
  llvm::Function *partFn = addRetainedFunction(
      module, "_ZN6thrust8cuda_cub17inplace_partitionEiPiii",
      llvm::FunctionType::get(ptrTy, {i32Ty, ptrTy, i32Ty, i32Ty}, false));

  rewriteThrustForNonGpuBackends(module);

  ASSERT_THAT(verifyModuleToString(module), IsEmpty());
  EXPECT_TRUE(isTrapStub(*countFn));
  EXPECT_TRUE(isTrapStub(*sortFn));
  EXPECT_TRUE(isTrapStub(*partFn));
  EXPECT_THAT(module.getFunction("dead_cub_kernel"), IsNull());
}

TEST(ThrustRewriteTest, StripsStaleAttrsOnTrapStubAndKeepsAbiAttrs) {
  llvm::LLVMContext ctx;
  llvm::Module module("thrust_rewrite_test", ctx);
  initLp64Module(module);
  llvm::Type *i32Ty = llvm::Type::getInt32Ty(ctx);
  llvm::Type *ptrTy = llvm::PointerType::getUnqual(ctx);

  llvm::Function *fn = addRetainedFunction(
      module, "_ZN6thrust8cuda_cub5countEiPiii",
      llvm::FunctionType::get(i32Ty, {i32Ty, ptrTy, i32Ty, i32Ty}, false));
  fn->addFnAttr(
      llvm::Attribute::getWithMemoryEffects(ctx, llvm::MemoryEffects::none()));
  fn->addFnAttr(llvm::Attribute::Speculatable);
  fn->addFnAttr(llvm::Attribute::WillReturn);
  fn->addFnAttr(llvm::Attribute::NoFree);
  fn->addFnAttr(llvm::Attribute::NoSync);
  fn->addFnAttr(llvm::Attribute::NoCallback);
  fn->addFnAttr(llvm::Attribute::NoRecurse);
  fn->addFnAttr(llvm::Attribute::Convergent);
  fn->addFnAttr(llvm::Attribute::MustProgress);
  fn->addFnAttr("target-cpu", "x86-64");
  fn->addFnAttr("target-features", "+sse2");
  fn->addParamAttr(0, llvm::Attribute::Returned);
  fn->addParamAttr(0, llvm::Attribute::SExt);
  fn->addParamAttr(1, llvm::Attribute::WriteOnly);
  fn->addRetAttr(llvm::Attribute::SExt);

  rewriteThrustForNonGpuBackends(module);

  ASSERT_THAT(verifyModuleToString(module), IsEmpty());
  EXPECT_TRUE(isTrapStub(*fn));
  EXPECT_FALSE(fn->hasFnAttribute(llvm::Attribute::Memory));
  EXPECT_FALSE(fn->hasFnAttribute(llvm::Attribute::Speculatable));
  EXPECT_FALSE(fn->hasFnAttribute(llvm::Attribute::WillReturn));
  EXPECT_FALSE(fn->hasFnAttribute(llvm::Attribute::NoFree));
  EXPECT_FALSE(fn->hasFnAttribute(llvm::Attribute::NoSync));
  EXPECT_FALSE(fn->hasFnAttribute(llvm::Attribute::NoCallback));
  EXPECT_FALSE(fn->hasFnAttribute(llvm::Attribute::NoRecurse));
  EXPECT_FALSE(fn->hasFnAttribute(llvm::Attribute::Convergent));
  EXPECT_FALSE(fn->hasFnAttribute(llvm::Attribute::MustProgress));
  EXPECT_FALSE(fn->hasParamAttribute(0, llvm::Attribute::Returned));
  EXPECT_FALSE(fn->hasParamAttribute(1, llvm::Attribute::WriteOnly));
  EXPECT_TRUE(fn->hasParamAttribute(0, llvm::Attribute::SExt));
  EXPECT_TRUE(fn->hasRetAttribute(llvm::Attribute::SExt));
  EXPECT_EQ(fn->getFnAttribute("target-cpu").getValueAsString(), "x86-64");
  EXPECT_EQ(fn->getFnAttribute("target-features").getValueAsString(), "+sse2");
}

TEST(ThrustRewriteTest, StripsNoReturnAndMemoryAttrsOnRewrittenReduce) {
  llvm::LLVMContext ctx;
  llvm::Module module("thrust_rewrite_test", ctx);
  initLp64Module(module);
  llvm::Type *i32Ty = llvm::Type::getInt32Ty(ctx);
  llvm::Type *ptrTy = llvm::PointerType::getUnqual(ctx);

  llvm::Function *fn = addRetainedFunction(
      module, "_ZN6thrust8cuda_cub13reduce_n_implEiPiiiSt4plusIiE",
      llvm::FunctionType::get(i32Ty, {i32Ty, ptrTy, i32Ty, i32Ty, i32Ty},
                              false));
  fn->addFnAttr(llvm::Attribute::NoReturn);
  fn->addFnAttr(
      llvm::Attribute::getWithMemoryEffects(ctx, llvm::MemoryEffects::none()));
  fn->addParamAttr(3, llvm::Attribute::Returned);
  fn->addParamAttr(1, llvm::Attribute::ReadNone);
  fn->addParamAttr(3, llvm::Attribute::SExt);

  rewriteThrustForNonGpuBackends(module);

  ASSERT_THAT(verifyModuleToString(module), IsEmpty());
  EXPECT_FALSE(fn->hasFnAttribute(llvm::Attribute::NoReturn));
  EXPECT_FALSE(fn->hasFnAttribute(llvm::Attribute::Memory));
  EXPECT_FALSE(fn->hasParamAttribute(3, llvm::Attribute::Returned));
  EXPECT_FALSE(fn->hasParamAttribute(1, llvm::Attribute::ReadNone));
  EXPECT_TRUE(fn->hasParamAttribute(3, llvm::Attribute::SExt));
  EXPECT_THAT(module.getFunction("reactant$__thrust_reduce_kernel_0"),
              NotNull());
}

} // namespace
} // namespace mlir::enzyme
