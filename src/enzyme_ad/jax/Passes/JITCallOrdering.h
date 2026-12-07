#pragma once

#include "src/enzyme_ad/jax/Dialect/Ops.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/LogicalResult.h"

namespace mlir {
class OpBuilder;
} // namespace mlir

/// Unit attribute marking a JIT call that `lower-jit` wraps in a
/// `call_ordered`, ordering it with respect to the other `call_ordered` of its
/// function.
inline constexpr llvm::StringLiteral kRequireJITOrderingAttrName =
    "enzymexla.require_jit_ordering";

/// Builds a copy of `call` taking `token` as an extra last operand and
/// returning a token aliasing it as an extra last result. `call` is left in
/// place.
mlir::enzymexla::JITCallOp
createTokenThreadedJITCall(mlir::OpBuilder &builder,
                           mlir::enzymexla::JITCallOp call, mlir::Value token);

/// Replaces `call` by a `call_ordered` whose body runs its token-threaded
/// copy.
mlir::enzymexla::CallOrderedOp
wrapInCallOrdered(mlir::OpBuilder &builder, mlir::enzymexla::JITCallOp call);

/// Inlines the bodies of `ops`, threading one token through the
/// `call_ordered` operations of each function in program order.
llvm::LogicalResult
lowerCallOrderedOps(llvm::ArrayRef<mlir::enzymexla::CallOrderedOp> ops);
