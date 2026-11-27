#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_MIN_SUM_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_MIN_SUM_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

#include <optional>
#include <tuple>
#include <vector>

namespace mlir::enzyme::distributed::lns {

// Exact minimization of a sum of unary and pair tables over discrete
// variables, as segment plans search their joint layouts: one variable per
// segment, its labels a domain of joint layouts, a unary table per segment and
// a pair table per handoff between two segments (MinSumTables).

// A pair table (first variable, second variable, row-major
// [first label][second label]). Several tables may join one pair; they add.
using PairTable = std::tuple<unsigned, unsigned, std::vector<double>>;

// A label per variable and the sum of the tables at those labels.
struct MinSumSolution {
  double value = 0;
  llvm::SmallVector<unsigned> labels;
  // The most entries of an intermediate table, for the work counters.
  size_t largestTable = 0;
};

// The minimum of the sum of `unary` (one table per variable, its size the
// variable's domain size, each at least 1) and `pairs`, by variable
// elimination in min-degree order: each step eliminates the variable with the
// fewest neighbours (then the smallest table, then the lowest index) through a
// table over it and its neighbours. On a path or a tree this is dynamic
// programming, with tables of at most two variables.
//
// Infinite entries are allowed; the labels of an infinite minimum are
// unspecified. None when an intermediate table (over a variable and its
// neighbours) would have more than `maxTable` entries: a graph with wide
// cycles reaches the guard, and so does one pair of large domains.
//
// Each step rescans every variable and factor, so the cost grows with the
// square of the variables; segment graphs have tens of them.
std::optional<MinSumSolution> minSum(llvm::ArrayRef<std::vector<double>> unary,
                                     llvm::ArrayRef<PairTable> pairs,
                                     size_t maxTable);

// Iterated conditional modes from `start`: each variable in turn moves to its
// best label with the others fixed, for at most `sweeps` sweeps or until one
// sweep changes nothing. Never worse than `start`; not exact.
MinSumSolution coordinateDescent(llvm::ArrayRef<std::vector<double>> unary,
                                 llvm::ArrayRef<PairTable> pairs,
                                 llvm::ArrayRef<unsigned> start,
                                 unsigned sweeps = 10);

// The sum of the tables at `labels`.
double minSumValue(llvm::ArrayRef<std::vector<double>> unary,
                   llvm::ArrayRef<PairTable> pairs,
                   llvm::ArrayRef<unsigned> labels);

// The product of the domain sizes, saturating at SIZE_MAX: the labelings an
// enumeration would visit.
size_t numLabelings(llvm::ArrayRef<std::vector<double>> unary);

// The minimum by enumerating every labeling, as a reference for minSum.
MinSumSolution bruteForceMinSum(llvm::ArrayRef<std::vector<double>> unary,
                                llvm::ArrayRef<PairTable> pairs);

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_MIN_SUM_H
