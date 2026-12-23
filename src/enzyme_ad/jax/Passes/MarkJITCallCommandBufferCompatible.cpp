//===- MarkJITCallCommandBufferCompatible.cpp -----------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "llvm/ADT/DenseMap.h"

#include "src/enzyme_ad/jax/Dialect/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Ops.h"
#include "src/enzyme_ad/jax/Passes/JITCallOrdering.h"
#include "src/enzyme_ad/jax/Passes/Passes.h"

#define DEBUG_TYPE "mark-jit-call-command-buffer-compatible"

namespace mlir::enzyme {
#define GEN_PASS_DEF_MARKJITCALLCOMMANDBUFFERCOMPATIBLE
#include "src/enzyme_ad/jax/Passes/Passes.h.inc"
} // namespace mlir::enzyme

using namespace mlir;

/// Returns true if `stream` is the stream the enclosing jit_call executes on,
/// or the token of another launch.
static bool isCallStreamOrLaunchToken(Value stream) {
  while (auto toToken = stream.getDefiningOp<enzymexla::StreamToTokenOp>())
    stream = toToken.getSource();
  return isa_and_nonnull<enzymexla::GetStreamOp, gpu::LaunchFuncOp>(
      stream.getDefiningOp());
}

/// Returns true if running `fn` once while its stream is being captured, then
/// replaying the captured kernel launches, is equivalent to running `fn` each
/// time with the same arguments.
static bool isCommandBufferCompatible(FunctionOpInterface fn) {
  // A returned error would only be checked during the capture.
  if (fn.isExternal() || llvm::any_of(fn.getResultTypes(), [](Type type) {
        return !isa<LLVM::LLVMVoidType>(type);
      }))
    return false;

  bool hasLaunch = false;
  WalkResult result = fn.getFunctionBody().walk([&](Operation *op) {
    if (auto launch = dyn_cast<gpu::LaunchFuncOp>(op)) {
      hasLaunch = true;
      Value stream = launch.getAsyncObject();
      if (!stream && launch.getAsyncDependencies().size() == 1)
        stream = launch.getAsyncDependencies().front();
      // Work submitted to any other stream is not captured.
      return stream && isCallStreamOrLaunchToken(stream)
                 ? WalkResult::advance()
                 : WalkResult::interrupt();
    }
    // The walk visits the nested operations on their own.
    if (op->hasTrait<OpTrait::HasRecursiveMemoryEffects>() &&
        !isa<MemoryEffectOpInterface>(op))
      return WalkResult::advance();
    // Host memory accesses are not replayed, and allocations, copies and
    // synchronizations are illegal during a capture. Without memory reads, the
    // launches only depend on the arguments.
    return isMemoryEffectFree(op) ? WalkResult::advance()
                                  : WalkResult::interrupt();
  });
  return hasLaunch && !result.wasInterrupted();
}

namespace {

struct MarkJITCallCommandBufferCompatible
    : public mlir::enzyme::impl::MarkJITCallCommandBufferCompatibleBase<
          MarkJITCallCommandBufferCompatible> {
  using MarkJITCallCommandBufferCompatibleBase::
      MarkJITCallCommandBufferCompatibleBase;

  void runOnOperation() override {
    SymbolTableCollection symbolTables;
    DenseMap<Operation *, bool> compatible;
    getOperation().walk([&](enzymexla::JITCallOp call) {
      // Commands of a command buffer are only ordered by the buffers they use,
      // which does not cover other side effects.
      if (!call.getXlaSideEffectFreeAttr() && !isMemoryEffectFree(call))
        return;
      auto fn = symbolTables.lookupNearestSymbolFrom<FunctionOpInterface>(
          call, call.getFnAttr());
      if (!fn)
        return;
      auto [it, inserted] = compatible.try_emplace(fn, false);
      if (inserted)
        it->second = isCommandBufferCompatible(fn);
      if (it->second)
        call->setAttr(kCommandBufferCompatibleAttrName,
                      UnitAttr::get(call.getContext()));
    });
  }
};

} // namespace
