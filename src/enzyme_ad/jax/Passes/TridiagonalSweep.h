//===- TridiagonalSweep.h - Thomas sweeps in affine loops -------*- C++ -*-===//
//
// Recognizes a batched tridiagonal solve written as a Thomas sweep, so that
// raising can replace it with one enzymexla.linalg.tridiagonal_solve.
//
//===----------------------------------------------------------------------===//

#ifndef ENZYMEXLA_PASSES_TRIDIAGONALSWEEP_H
#define ENZYMEXLA_PASSES_TRIDIAGONALSWEEP_H

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"

#include <optional>

namespace mlir {
namespace enzyme {

// A Thomas sweep: per column, a forward loop that eliminates the lower
// diagonal, carrying the pivot and the eliminated solution, then a back
// substitution loop. Both loops count from 0 in steps of 1; with L the trip
// count of both, the system has L + 1 levels:
//
//   level 0, before the forward loop:
//     pivot = firstDiagonal; x[0] = firstRhs / pivot; store x[0]
//   forward iteration n, eliminating level n + 1:
//     ratio[n + 1] = upper / pivot;                 store ratio[n + 1]
//     pivot = diagonal - lower * ratio[n + 1]
//     x[n + 1] = (rhs - lower * x[n]) / pivot;      store x[n + 1]
//   back substitution iteration m, solving level k = L - 1 - m:
//     x[k] = x[k] - ratio[k + 1] * x[k + 1];        store x[k]
//
// where `lower`, `diagonal`, `upper` and `rhs` are values of the forward
// body that do not depend on the carried values: row n + 1 of the system is
// `lower * x[n] + diagonal * x[n + 1] + upper' * x[n + 2] = rhs`, with
// `upper'` the `upper` of iteration n + 1.
//
// The elimination may be guarded, keeping the right-hand side where the new
// pivot is nearly zero, and the off-diagonal products may be masked to zero
// where the off-diagonal is zero. A tridiagonal solve does neither, so the
// two agree only where the guard does not trigger and the products are
// finite.
struct ThomasSweep {
  affine::AffineForOp forward;
  affine::AffineForOp backward;
  int64_t numIterations = 0;

  // Positions of the pivot and of the eliminated solution among the forward
  // loop's carried values.
  unsigned pivotPosition = 0;
  unsigned solutionPosition = 1;

  // Row 0, defined before the forward loop.
  Value firstDiagonal;
  Value firstRhs;

  // The coefficients, values of the forward body.
  Value lower;
  Value diagonal;
  Value upper;
  Value rhs;

  // The ratio the forward loop stores, the pivot and the solution it yields,
  // and the solution the back substitution stores.
  Value ratio;
  Value nextPivot;
  Value nextSolution;
  Value solution;

  affine::AffineStoreOp ratioStore;
  affine::AffineStoreOp eliminatedStore;
  affine::AffineStoreOp solutionStore;

  // The ops of the forward body that depend on a carried value, including
  // the two stores; raising skips them. `pivotOps`, in order, are those that
  // depend on the carried pivot only, which recompute the ratios.
  llvm::SmallPtrSet<Operation *, 16> recurrenceOps;
  llvm::SmallVector<Operation *> pivotOps;
};

// The Thomas sweep whose forward loop is `forward`, if it is one.
std::optional<ThomasSweep> matchThomasSweep(affine::AffineForOp forward);

} // namespace enzyme
} // namespace mlir

#endif // ENZYMEXLA_PASSES_TRIDIAGONALSWEEP_H
