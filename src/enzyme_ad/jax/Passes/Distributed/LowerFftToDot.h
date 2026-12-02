#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_LOWERFFTTODOT_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_LOWERFFTTODOT_H

#include "mlir/IR/Operation.h"
#include "mlir/Support/LogicalResult.h"

#include <cstdint>

// The rewrite behind distributed-lower-fft-to-dot: every stablehlo.fft as real
// dot_generals against constant DFT matrices (see LowerFftToDot.cpp).

namespace mlir::enzyme::distributed {

// How a 1-D length above the block size is split into N1 * N2.
enum class FftSplitPolicy {
  // N1 is the largest divisor at most the block size.
  LargestFirst,
  // N1 is the divisor nearest the L-th root of N, where L is the fewest
  // levels N needs, among those leaving N2 doable in L - 1 levels.
  Balanced,
};

// Fails, with an error on each stablehlo.fft nested in `root` that
// lowerFftsToDot cannot take: a dynamic shape, an element type other than f32
// or f64, FFT or IFFT operand dimensions that differ from fft_length, a zero
// length, or a length with a prime factor above `blockSize`.
LogicalResult checkFftsLowerable(Operation *root, int64_t blockSize);

// Rewrites every stablehlo.fft nested in `root`, in or outside a function.
// `blockSize` must be at least 1. Every fft is checked first: when
// checkFftsLowerable fails, this fails and leaves `root` unchanged.
LogicalResult lowerFftsToDot(Operation *root, int64_t blockSize,
                             FftSplitPolicy split);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_LOWERFFTTODOT_H
