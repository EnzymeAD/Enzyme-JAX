#ifndef ENZYME_JAX_PASSES_ASSUMEDBOUNDS_H_
#define ENZYME_JAX_PASSES_ASSUMEDBOUNDS_H_

#include "mlir/IR/AffineMap.h"
#include "mlir/IR/PatternMatch.h"

#include <optional>
#include <utility>

namespace mlir {
namespace enzyme {

// Patterns that simplify `arith.divui`, `arith.remui`, `arith.divsi` and
// `arith.remsi` by a positive constant where the `llvm.intr.assume`s executed
// before them bound the dividend: a flat offset whose indices are assumed in
// bounds splits back into those indices without a division. They come after
// the patterns of AffineCFG for the same operations.
void populateAssumedBoundsDivRemPatterns(RewritePatternSet &patterns);

// The least and greatest values `v` takes wherever it is used, if they are
// known: those of a constant, of the induction variable of an affine or scf
// loop or parallel, and of what is computed from such values by additions,
// subtractions, multiplications, divisions and remainders by a positive
// constant, index casts, extensions and affine.apply, as long as none of it
// wraps. The values in between need not all be taken (a loop with a step skips
// some).
std::optional<std::pair<int64_t, int64_t>> getConstantRange(Value v);

// The least and greatest values the single result of `map` takes over
// `operands`, under the same conditions.
std::optional<std::pair<int64_t, int64_t>>
getConstantRange(AffineMap map, ValueRange operands);

} // namespace enzyme
} // namespace mlir

#endif // ENZYME_JAX_PASSES_ASSUMEDBOUNDS_H_
