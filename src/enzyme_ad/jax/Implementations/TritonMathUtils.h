//===- TritonMathUtils.h - TTIR math derivatives       ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef ENZYME_JAX_IMPLEMENTATIONS_TRITONMATHUTILS_H
#define ENZYME_JAX_IMPLEMENTATIONS_TRITONMATHUTILS_H

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir::enzyme::triton_detail {

// Triton frontends can use these reserved externs to annotate individual
// SSA values. Leave real library calls and unrelated overloads untouched.
inline bool isValueMarker(triton::ExternElementwiseOp call, StringRef name,
                          unsigned arity) {
  Type type = call.getType();
  return call.getPure() && call.getLibname().empty() &&
         call.getLibpath().empty() && call.getSymbol() == name &&
         call.getNumOperands() == arity &&
         isa<FloatType>(getElementTypeOrSelf(type)) &&
         llvm::all_of(call.getOperandTypes(),
                      [=](Type t) { return t == type; });
}

inline bool isSavedValue(triton::ExternElementwiseOp call) {
  return isValueMarker(call, "__enzyme_triton_saved_value", 2);
}

// Only the standard pure, unary FP32 declarations have these derivatives.
// An external library may provide a function of its own with the same name.
inline bool hasLibdeviceDerivative(Operation *op) {
  auto call = dyn_cast<triton::ExternElementwiseOp>(op);
  return call && call.getPure() && call.getLibname().empty() &&
         call.getLibpath().empty() && call.getNumOperands() == 1 &&
         (call.getSymbol() == "__nv_tanhf" ||
          call.getSymbol() == "__nv_rsqrtf") &&
         call.getOperand(0).getType() == call.getResult().getType() &&
         getElementTypeOrSelf(call.getResult()).isF32();
}

// d rsqrt(x) = -0.5 * y^3 for y = rsqrt(x). Scale the seed before forming
// higher powers of y to avoid overflowing y^3 in isolation.
inline Value rsqrtDerivative(OpBuilder &b, Location loc, Value y, Value seed,
                             arith::FastMathFlags flags) {
  TypedAttr half = b.getF32FloatAttr(-0.5f);
  if (auto ty = dyn_cast<ShapedType>(y.getType()))
    half = DenseElementsAttr::get(ty, half);
  Value c = arith::ConstantOp::create(b, loc, half);
  Value grad = arith::MulFOp::create(b, loc, seed, y, flags);
  grad = arith::MulFOp::create(b, loc, grad, c, flags);
  grad = arith::MulFOp::create(b, loc, grad, y, flags);
  return arith::MulFOp::create(b, loc, grad, y, flags);
}

} // namespace mlir::enzyme::triton_detail

#endif
