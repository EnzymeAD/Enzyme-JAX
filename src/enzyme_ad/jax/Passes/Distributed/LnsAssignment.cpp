#include "src/enzyme_ad/jax/Passes/Distributed/LnsAssignment.h"

#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>

namespace mlir::enzyme::distributed::lns {

SmallVector<unsigned> hungarian(ArrayRef<double> cost, unsigned rows,
                                unsigned columns) {
  assert(rows <= columns && "no more rows than columns");
  assert(cost.size() == size_t(rows) * columns && "a rows by columns matrix");
  assert(
      llvm::all_of(cost, [](double entry) { return std::isfinite(entry); }) &&
      "finite costs");
  const double infinity = std::numeric_limits<double>::infinity();
  // Rows and columns are numbered from 1 here: column 0 is the root of each
  // row's search, and row 0 stands for no row.
  auto at = [&](unsigned row, unsigned column) {
    return cost[size_t(row - 1) * columns + (column - 1)];
  };
  std::vector<double> rowPotential(rows + 1, 0);
  std::vector<double> columnPotential(columns + 1, 0);
  // Per column, the row matched to it.
  std::vector<unsigned> matched(columns + 1, 0);
  // Per column, the column before it on the shortest path reaching it.
  std::vector<unsigned> previous(columns + 1, 0);
  for (unsigned row = 1; row <= rows; ++row) {
    // Grow a shortest-path tree from the new row, in reduced costs, until it
    // reaches a free column; then augment along the path to it.
    matched[0] = row;
    unsigned column = 0;
    std::vector<double> distance(columns + 1, infinity);
    std::vector<bool> reached(columns + 1, false);
    do {
      reached[column] = true;
      unsigned from = matched[column];
      double delta = infinity;
      unsigned next = 0;
      for (unsigned other = 1; other <= columns; ++other) {
        if (reached[other])
          continue;
        double reduced =
            at(from, other) - rowPotential[from] - columnPotential[other];
        if (reduced < distance[other]) {
          distance[other] = reduced;
          previous[other] = column;
        }
        if (distance[other] < delta) {
          delta = distance[other];
          next = other;
        }
      }
      for (unsigned other = 0; other <= columns; ++other) {
        if (reached[other]) {
          rowPotential[matched[other]] += delta;
          columnPotential[other] -= delta;
        } else {
          distance[other] -= delta;
        }
      }
      column = next;
    } while (matched[column] != 0);
    do {
      unsigned before = previous[column];
      matched[column] = matched[before];
      column = before;
    } while (column != 0);
  }

  SmallVector<unsigned> assigned(rows);
  for (unsigned column = 1; column <= columns; ++column)
    if (matched[column] != 0)
      assigned[matched[column] - 1] = column - 1;
  return assigned;
}

Charges assignmentCharges(const Machine &machine, const Plan &plan,
                          const UnboundEvents &unbound) {
  assert(!unbound.events.infeasible && "the unbound events are feasible");
  unsigned meshDigits = machine.digitPrime.size();
  Charges charges;
  charges.reserve(plan.groups.size());
  for (const Group &group : plan.groups) {
    SmallVector<double> &row = charges.emplace_back(meshDigits, 0.0);
    for (unsigned meshDigit : llvm::seq<unsigned>(0, meshDigits))
      if (machine.digitPrime[meshDigit] != group.prime)
        row[meshDigit] = std::numeric_limits<double>::infinity();
  }
  for (const SmallVector<GroupShare> &shares : unbound.shares)
    for (const GroupShare &share : shares) {
      SmallVector<double> &row = charges[share.group];
      for (unsigned meshDigit : llvm::seq<unsigned>(0, meshDigits))
        if (machine.digitPrime[meshDigit] == plan.groups[share.group].prime)
          row[meshDigit] +=
              shareSeconds(machine, machine.link(meshDigit), share);
    }
  return charges;
}

bool linksDiffer(const DigitProgram &program, const Machine &machine,
                 const Plan &plan) {
  for (const Group &group : plan.groups) {
    std::optional<Link> first;
    for (auto [meshDigit, digit] : llvm::enumerate(program.meshDigits)) {
      if (digit.prime != group.prime)
        continue;
      Link link = machine.link(meshDigit);
      if (!first)
        first = link;
      else if (link.bandwidth != first->bandwidth ||
               link.roundLatency != first->roundLatency)
        return true;
    }
  }
  return false;
}

namespace {

// The binding minimizing the summed `charges`, solved per prime, in canonical
// form.
Binding solvePerPrime(const DigitProgram &program, const Plan &plan,
                      const Charges &charges) {
  SmallVector<uint64_t> primes;
  for (const Group &group : plan.groups)
    primes.push_back(group.prime);
  llvm::sort(primes);
  primes.erase(std::unique(primes.begin(), primes.end()), primes.end());

  Binding binding(plan.groups.size());
  for (uint64_t prime : primes) {
    SmallVector<unsigned> rows;
    for (auto [index, group] : llvm::enumerate(plan.groups))
      if (group.prime == prime)
        rows.push_back(index);
    llvm::stable_sort(rows, [&](unsigned lhs, unsigned rhs) {
      return plan.groups[lhs] < plan.groups[rhs];
    });
    SmallVector<unsigned> columns;
    for (auto [meshDigit, digit] : llvm::enumerate(program.meshDigits))
      if (digit.prime == prime)
        columns.push_back(meshDigit);

    SmallVector<double> cost;
    for (unsigned group : rows)
      for (unsigned meshDigit : columns)
        cost.push_back(charges[group][meshDigit]);
    SmallVector<unsigned> assigned =
        hungarian(cost, rows.size(), columns.size());
    for (auto [group, column] : llvm::zip_equal(rows, assigned))
      binding[group] = columns[column];
  }
  return canonicalBinding(program, plan, binding);
}

} // namespace

FailureOr<Assignment> assign(const DigitProgram &program, LeafFactors &factors,
                             const ProgramOrder &order, const Machine &machine,
                             PartCache &median, const Plan &plan,
                             bool skipAlikeLinks) {
  Assignment assignment;
  assignment.kind = Assignment::Kind::Skipped;
  if (plan.groups.empty())
    return assignment;
  assignment.firstFit = firstFitBinding(program, plan);
  assignment.binding = assignment.firstFit;
  if (skipAlikeLinks && !linksDiffer(program, machine, plan))
    return assignment;
  auto fallBack = [&](std::string reason) {
    assignment.kind = Assignment::Kind::Fallback;
    assignment.fallbackReason = std::move(reason);
    return assignment;
  };

  AxisDecisions decisions =
      leafBindingsOf(program, plan, assignment.firstFit, factors);
  LeafBindings view = leafBindingsView(decisions);
  FailureOr<LeafPartsView> parts = failure();
  std::string readError;
  {
    // The `end` step's op is main's terminator, so the order has an op.
    ErrorCollector errors(order.steps.back().op->getContext(),
                          "the plan's parts can't be read at the median link");
    parts = median.read(plan, assignment.firstFit, view);
    if (failed(parts))
      readError = errors.str();
  }
  if (median.checkFailure())
    return failure();
  if (failed(parts))
    return fallBack(std::move(readError));

  UnboundEvents unbound =
      unboundEvents(order, *parts, machine, plan, assignment.firstFit);
  if (unbound.events.infeasible)
    return fallBack(*unbound.events.infeasible);

  assignment.charges = assignmentCharges(machine, plan, unbound);
  assignment.binding = solvePerPrime(program, plan, assignment.charges);
  assignment.kind = Assignment::Kind::Solved;
  return assignment;
}

} // namespace mlir::enzyme::distributed::lns
