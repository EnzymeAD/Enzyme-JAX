// Recognizes the batched custom calls that JAX lowers its linear-algebra
// primitives to (Solver.cpp): any call it marks with `num_batch_dims`, and the
// dense and tridiagonal solvers by target. The per-device lowering's base case
// for them is registered by registerSolverKind (GrammarKinds.h), and
// ComputeCost prices the solvers it knows by routine.

#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_GRAMMARKINDS_SOLVER_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_GRAMMARKINDS_SOLVER_H

#include "mlir/IR/Operation.h"

#include <optional>

namespace mlir::enzyme::distributed {

// The LAPACK routine a solver custom call performs on each problem of its
// batch.
enum class SolverRoutine {
  // syevd / heevd: the eigenvalues, and with them usually the eigenvectors,
  // of a symmetric or Hermitian matrix.
  SymmetricEigen,
  // potrf: Cholesky factorization.
  Cholesky,
  // getrf: LU factorization with partial pivoting.
  LU,
  // geqrf: QR factorization as Householder reflectors.
  QR,
  // orgqr / ungqr: the Q of a QR factorization from its reflectors.
  HouseholderProduct,
  // trsm: a triangular solve against several right-hand sides.
  TriangularSolve,
  // gtsv: a tridiagonal solve against several right-hand sides.
  TridiagonalSolve,
};

// The routine `op` calls, or nullopt when `op` is neither a solver custom call
// whose routine ComputeCost prices nor enzymexla.linalg.tridiagonal_solve,
// the tridiagonal kind's base case, which has the operands of the gtsv calls
// and is priced as one. The targets recognized are:
// - the LAPACK FFI targets `lapack_<s|d|c|z><routine>_ffi`;
// - the cuSolver and hipSolver FFI targets `cusolver_<routine>_ffi` and
//   `hipsolver_<routine>_ffi`, and the cuSPARSE and hipSPARSE tridiagonal
//   solves `cusparse_gtsv2_ffi` and `hipsparse_gtsv2_ffi`;
// - the TPU targets `Eigh` and `Cholesky`.
// A call whose operands don't have its routine's ranks is not recognized.
std::optional<SolverRoutine> getSolverRoutine(Operation *op);

// Whether `op` is a custom call that computes each problem of a batch whole:
// one carrying the `num_batch_dims` frontend attribute, with which JAX marks
// an FFI call it may partition along its batch only, or a call
// getSolverRoutine recognizes. Its operands and results are ranked tensors.
// registerSolverKind (GrammarKinds.h) gives these calls their base case.
bool isBatchedCustomCall(Operation *op);

// The number of leading batch dimensions every operand and result of `op`, a
// call isBatchedCustomCall accepts, shares: its `num_batch_dims`, or without
// one all but the problem dimensions of operand 0.
//
// The attribute is metadata from JAX that no verifier checks. A value that is
// not a decimal integer between 0 and the smallest rank of the call's tensors
// (for a recognized routine, operand 0's rank less its problem rank) counts
// as no batch dimensions at all, so the whole call runs on each device,
// which is correct but unsharded.
int64_t getSolverBatchCount(Operation *op);

// The rank of one problem's operand 0 under `routine`: a matrix, or for a
// tridiagonal solve one of its diagonals.
int64_t getProblemRank(SolverRoutine routine);

// Whether a SymmetricEigen call also computes eigenvectors: every one but a
// LAPACK call whose backend config sets mode 'N'.
bool computesEigenvectors(Operation *call);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_GRAMMARKINDS_SOLVER_H
