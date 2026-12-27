#ifndef ENZYME_JAX_PASSES_ASSUMEDBOUNDS_H_
#define ENZYME_JAX_PASSES_ASSUMEDBOUNDS_H_

#include "mlir/IR/PatternMatch.h"

namespace mlir {
namespace enzyme {

// Patterns that simplify `arith.divui`, `arith.remui`, `arith.divsi` and
// `arith.remsi` by a positive constant where the `llvm.intr.assume`s executed
// before them bound the dividend: a flat offset whose indices are assumed in
// bounds splits back into those indices without a division. They come after
// the patterns of AffineCFG for the same operations.
void populateAssumedBoundsDivRemPatterns(RewritePatternSet &patterns);

} // namespace enzyme
} // namespace mlir

#endif // ENZYME_JAX_PASSES_ASSUMEDBOUNDS_H_
