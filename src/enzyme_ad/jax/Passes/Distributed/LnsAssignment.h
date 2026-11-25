#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSASSIGNMENT_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSASSIGNMENT_H

#include "src/enzyme_ad/jax/Passes/Distributed/LnsEvents.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMachine.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsPartCache.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsPlan.h"

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

#include <optional>
#include <string>
#include <vector>

// The binding a plan's walk starts from: the linear assignment of its groups
// to mesh digits, which is exact when the plan's cost adds up per mesh digit.
// Each group is charged, on each mesh digit of its prime, the time of its
// shares of the plan's unbound events on that digit's link.
namespace mlir::enzyme::distributed::lns {

// The column for each row that minimizes the summed cost: the Hungarian
// method by shortest augmenting paths, with row and column potentials, in
// O(rows^2 * columns). `cost` is row-major, `rows` by `columns`, with finite
// entries and rows <= columns.
//
// Rows are added one at a time in order, and each row's search scans columns
// rising and moves to a column only on a strictly smaller reduced cost, so a
// lower column wins a tie. The answer is deterministic and optimal, but among
// several optima it need not be the one scipy's linear_sum_assignment picks.
llvm::SmallVector<unsigned> hungarian(llvm::ArrayRef<double> cost,
                                      unsigned rows, unsigned columns);

// Per plan group (Plan::groups order), per mesh digit: nanoseconds, or +inf on
// a mesh digit of another prime.
using Charges = std::vector<llvm::SmallVector<double>>;

// What each group of `plan` costs on each mesh digit of its prime: the sum of
// shareSeconds over the group's shares in `unbound`, at that digit's link.
// Launches and kernel events cost the same on every digit, so they add
// nothing. `unbound` is unboundEvents' of `plan` and is feasible.
Charges assignmentCharges(const Machine &machine, const Plan &plan,
                          const UnboundEvents &unbound);

// Whether some group's prime has two mesh digits whose links differ in
// bandwidth or round latency. When none does, every binding is charged alike.
bool linksDiffer(const DigitProgram &program, const Machine &machine,
                 const Plan &plan);

struct Assignment {
  enum class Kind {
    Solved,
    // The plan has no groups, or its links are alike and were skipped.
    Skipped,
    // Its parts are unreadable or its unbound events infeasible at the
    // median link.
    Fallback,
  };
  Kind kind;
  // In canonical form; first-fit unless Solved.
  Binding binding;
  Binding firstFit;
  // Empty unless Solved.
  Charges charges;
  // Set for a Fallback.
  std::optional<std::string> fallbackReason;
};

// The assignment of the legal `plan`. `median` is a PartCache over
// preparedAtMedianLink of the search's program and a KernelCostQuery at its
// parameters; the plan's parts are read through it at firstFitBinding, with
// read errors collected into the fallback reason rather than emitted.
// `machine` is built from the mesh's own links, which the charges are timed
// on. With `skipAlikeLinks`, a plan whose links are alike (linksDiffer) is
// Skipped and nothing is read.
//
// Each prime is solved on its own, since a group costs +inf on another prime's
// mesh digits: its groups in planId order (Group::operator<, then group index)
// as rows, its mesh digits rising as columns. The rows' planId order makes the
// binding a function of the plan id.
//
// Fails, with nothing emitted, only when `median` is in check mode and a hit
// differed from its fresh read; median.checkFailure() says how.
FailureOr<Assignment> assign(const DigitProgram &program, LeafFactors &factors,
                             const ProgramOrder &order, const Machine &machine,
                             PartCache &median, const Plan &plan,
                             bool skipAlikeLinks);

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSASSIGNMENT_H
