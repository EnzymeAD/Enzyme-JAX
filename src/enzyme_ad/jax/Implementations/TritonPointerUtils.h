//===- TritonPointerUtils.h - TTIR pointer analysis -------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef ENZYME_JAX_IMPLEMENTATIONS_TRITONPOINTERUTILS_H
#define ENZYME_JAX_IMPLEMENTATIONS_TRITONPOINTERUTILS_H

#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/StringRef.h"

namespace mlir::enzyme::triton_detail {

// Only the final contents are dead. A subsequent load may need the zero.
inline constexpr llvm::StringLiteral deadSeedClear = "enzyme.dead_seed_clear";
// Only the synchronization inserted by reverse AD ahead of such a clear.
inline constexpr llvm::StringLiteral seedBarrier = "enzyme.seed_barrier";

// These operations preserve the identity of the underlying pointer argument.
inline bool isAddressOp(Operation *op) {
  return isa<triton::AddPtrOp, triton::SplatOp, triton::BroadcastOp,
             triton::ExpandDimsOp, triton::TransOp, triton::ReshapeOp>(op);
}

// A contract covers aliases outside the function as well. Reject visible
// conflicting accesses and escapes before making any changes to the kernel.
inline Operation *findInvalidUse(Value arg,
                                 llvm::function_ref<bool(Operation *)> accept) {
  SmallVector<Value> worklist{arg};
  while (!worklist.empty()) {
    Value ptr = worklist.pop_back_val();
    for (OpOperand &use : ptr.getUses()) {
      Operation *op = use.getOwner();
      if (use.getOperandNumber() != 0)
        return op;
      if (accept(op))
        continue;
      if (!isAddressOp(op))
        return op;
      worklist.push_back(op->getResult(0));
    }
  }
  return nullptr;
}

template <typename AccessOp>
inline Operation *
findInvalidUse(Value arg, SmallVectorImpl<AccessOp> *accesses = nullptr) {
  return findInvalidUse(arg, [&](Operation *op) {
    auto access = dyn_cast<AccessOp>(op);
    if (access && accesses)
      accesses->push_back(access);
    return static_cast<bool>(access);
  });
}

inline Value pointerRoot(Value ptr) {
  while (Operation *op = ptr.getDefiningOp()) {
    if (!isAddressOp(op))
      break;
    ptr = op->getOperand(0);
  }
  return ptr;
}

// A write-only destination can receive a raw normalization intermediate
// without observing its derivative. Reject a later read through the pointer.
inline constexpr llvm::StringLiteral primalOnly =
    "enzymexla_tt_ext.primal_only";

inline bool primalStore(Operation *op, Value value) {
  auto store = dyn_cast<triton::StoreOp>(op);
  if (!store || store.getValue() != value)
    return false;
  auto arg = dyn_cast<BlockArgument>(pointerRoot(store.getPtr()));
  auto fn = store->getParentOfType<triton::FuncOp>();
  if (!arg || !fn || arg.getOwner() != &fn.getBody().front())
    return false;
  auto marker =
      fn.getArgAttrOfType<IntegerAttr>(arg.getArgNumber(), primalOnly);
  return marker && marker.getType().isInteger(32) &&
         marker.getValue().isOne() && !findInvalidUse<triton::StoreOp>(arg);
}

} // namespace mlir::enzyme::triton_detail

#endif
