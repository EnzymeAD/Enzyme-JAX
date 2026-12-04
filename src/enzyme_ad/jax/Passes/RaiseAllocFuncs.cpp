//===- RaiseAllocFuncs.cpp - Raise allocator calls to llvm_ext ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===---------------------------------------------------------------------===//
//
// A call to malloc, free, or one of the C++ allocation functions is a call to
// a declaration as far as differentiation can tell, and it has no derivative
// for one. llvm_ext.alloc and llvm_ext.free say the same thing in a form it
// does know: an allocation whose shadow is another allocation, and a
// deallocation that is inactive.
//
// lower-llvm-ext turns both back into malloc and free, so operator new and
// operator delete come out the other side as the C functions. They are raised
// together for that reason: a module either keeps both as it found them or
// has both rewritten, which is sound wherever the C++ functions sit on top of
// malloc and free -- every allocator that replaces one replaces the other.
// The aligned forms are left alone, as malloc promises no such alignment.
//
//===---------------------------------------------------------------------===//
#include "Dialect/LLVMExt/LLVMExt.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "src/enzyme_ad/jax/Passes/Passes.h"

#include "llvm/ADT/StringSwitch.h"

namespace mlir {
namespace enzyme {
#define GEN_PASS_DEF_RAISEALLOCFUNCSPASS
#include "src/enzyme_ad/jax/Passes/Passes.h.inc"
} // namespace enzyme
} // namespace mlir

using namespace mlir;
using namespace mlir::enzyme;

namespace {
enum class AllocFuncKind { None, Alloc, Free };

AllocFuncKind classify(StringRef name) {
  return llvm::StringSwitch<AllocFuncKind>(name)
      .Case("malloc", AllocFuncKind::Alloc)
      // operator new(size_t), operator new[](size_t) and their nothrow forms.
      .Cases({"_Znwm", "_Znam"}, AllocFuncKind::Alloc)
      .Cases({"_ZnwmRKSt9nothrow_t", "_ZnamRKSt9nothrow_t"},
             AllocFuncKind::Alloc)
      .Case("free", AllocFuncKind::Free)
      // operator delete(void *), operator delete[](void *), their sized forms
      // and their nothrow forms.
      .Cases({"_ZdlPv", "_ZdaPv"}, AllocFuncKind::Free)
      .Cases({"_ZdlPvm", "_ZdaPvm"}, AllocFuncKind::Free)
      .Cases({"_ZdlPvRKSt9nothrow_t", "_ZdaPvRKSt9nothrow_t"},
             AllocFuncKind::Free)
      .Default(AllocFuncKind::None);
}

struct RaiseAllocFuncsPass
    : public enzyme::impl::RaiseAllocFuncsPassBase<RaiseAllocFuncsPass> {
  using RaiseAllocFuncsPassBase::RaiseAllocFuncsPassBase;

  void runOnOperation() override {
    SymbolTableCollection symbolTable;

    // Collected first, as raising erases them. Only the operations are kept:
    // the operand of a free is the result of an allocation raised before it.
    SmallVector<Operation *> calls;
    getOperation()->walk([&](Operation *op) {
      if (isa<LLVM::CallOp, func::CallOp>(op))
        calls.push_back(op);
    });

    for (Operation *op : calls) {
      // Either spelling of a direct call.
      StringRef callee;
      SmallVector<Value> args;
      if (auto call = dyn_cast<LLVM::CallOp>(op)) {
        auto name = call.getCallee();
        if (!name)
          continue;
        callee = *name;
        args = llvm::to_vector(call.getArgOperands());
      } else {
        auto funcCall = cast<func::CallOp>(op);
        callee = funcCall.getCallee();
        args = llvm::to_vector(funcCall.getArgOperands());
      }

      AllocFuncKind kind = classify(callee);
      if (kind == AllocFuncKind::None || args.empty())
        continue;

      // Only the library's function: a module that defines one of these names
      // itself means something by the body.
      auto fn = dyn_cast_or_null<FunctionOpInterface>(
          symbolTable.lookupNearestSymbolFrom(
              op, StringAttr::get(op->getContext(), callee)));
      if (!fn || !fn.isExternal())
        continue;

      OpBuilder builder(op);
      if (kind == AllocFuncKind::Alloc) {
        if (op->getNumResults() != 1 ||
            !isa<LLVM::LLVMPointerType>(op->getResult(0).getType()))
          continue;
        auto sizeTy = dyn_cast<IntegerType>(args[0].getType());
        if (!sizeTy || sizeTy.getWidth() != 64)
          continue;
        auto alloc = llvm_ext::AllocOp::create(
            builder, op->getLoc(), op->getResult(0).getType(), args[0]);
        op->getResult(0).replaceAllUsesWith(alloc.getResult());
      } else {
        if (op->getNumResults() != 0 ||
            !isa<LLVM::LLVMPointerType>(args[0].getType()))
          continue;
        llvm_ext::FreeOp::create(builder, op->getLoc(), args[0]);
      }
      op->erase();
    }
  }
};
} // namespace
