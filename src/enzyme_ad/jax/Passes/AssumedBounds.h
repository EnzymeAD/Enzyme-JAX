#ifndef ENZYME_JAX_PASSES_ASSUMEDBOUNDS_H_
#define ENZYME_JAX_PASSES_ASSUMEDBOUNDS_H_

#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/APInt.h"

namespace mlir::enzyme {

// Whether an `index` constant is guaranteed to have the same positive value on
// both 32-bit and 64-bit targets (fits in signed 32-bit and is non-zero).
bool isPortablePositiveIndexConst(const llvm::APInt &val);

// Creates an integer or `index` constant with value `val`.
Value createConstIntOrIndex(PatternRewriter &rewriter, Location loc, Type ty,
                            const llvm::APInt &val);

// Uses dominating `llvm.intr.assume` bounds to simplify non-wrapping linear
// dividends of constant-divisor `divui`/`remui`/`divsi`/`remsi` ops.
LogicalResult tryOptimizeBoundedRemOrDiv(Operation *op, Value lhs, Value rhs,
                                         const llvm::APInt &constDiv,
                                         bool isRem, PatternRewriter &rewriter);

// Registers `arith.divsi` and `arith.remsi` bounded delinearization patterns.
void populateAssumedBoundsDivRemPatterns(RewritePatternSet &patterns,
                                         PatternBenefit benefit = 1);

} // namespace mlir::enzyme

#endif // ENZYME_JAX_PASSES_ASSUMEDBOUNDS_H_
