#include "src/enzyme_ad/jax/Passes/Distributed/MinSum.h"

#include "llvm/ADT/STLExtras.h"

#include <cassert>
#include <cstdint>
#include <limits>

namespace mlir::enzyme::distributed::lns {

namespace {

// A table over `scope`, row-major: the last variable varies fastest.
struct Factor {
  llvm::SmallVector<unsigned> scope;
  std::vector<double> table;
};

size_t saturatingProduct(size_t first, size_t second) {
  size_t product;
  if (__builtin_mul_overflow(first, second, &product))
    return std::numeric_limits<size_t>::max();
  return product;
}

// The index into `factor`'s table of the labels `labels` gives its scope.
size_t entryOf(const Factor &factor, llvm::ArrayRef<size_t> sizes,
               llvm::ArrayRef<unsigned> labels) {
  size_t index = 0;
  for (unsigned variable : factor.scope)
    index = index * sizes[variable] + labels[variable];
  return index;
}

// A variable eliminated: its best label per labeling of the variables it
// was tabled with (row-major over `rest`).
struct Elimination {
  unsigned variable;
  llvm::SmallVector<unsigned> rest;
  std::vector<unsigned> best;
};

} // namespace

size_t numLabelings(llvm::ArrayRef<std::vector<double>> unary) {
  size_t product = 1;
  for (const std::vector<double> &table : unary)
    product = saturatingProduct(product, table.size());
  return product;
}

double minSumValue(llvm::ArrayRef<std::vector<double>> unary,
                   llvm::ArrayRef<PairTable> pairs,
                   llvm::ArrayRef<unsigned> labels) {
  double value = 0;
  for (auto [table, label] : llvm::zip_equal(unary, labels))
    value += table[label];
  for (const auto &[first, second, table] : pairs)
    value += table[labels[first] * unary[second].size() + labels[second]];
  return value;
}

std::optional<MinSumSolution> minSum(llvm::ArrayRef<std::vector<double>> unary,
                                     llvm::ArrayRef<PairTable> pairs,
                                     size_t maxTable) {
  size_t numVariables = unary.size();
  llvm::SmallVector<size_t> sizes;
  std::vector<Factor> factors;
  for (auto [variable, table] : llvm::enumerate(unary)) {
    assert(!table.empty() && "every variable has a label");
    sizes.push_back(table.size());
    factors.push_back({{unsigned(variable)}, table});
  }
  for (const auto &[first, second, table] : pairs) {
    assert(first != second && first < numVariables && second < numVariables &&
           table.size() == sizes[first] * sizes[second] &&
           "a pair table joins two variables over their domains");
    factors.push_back({{first, second}, table});
  }

  MinSumSolution solution;
  std::vector<bool> eliminated(numVariables, false);
  std::vector<Elimination> order;
  double constant = 0;
  for (size_t step = 0; step < numVariables; ++step) {
    // Neighbours through the factors left, which hold only variables not yet
    // eliminated.
    std::vector<llvm::SmallVector<unsigned>> neighbours(numVariables);
    for (const Factor &factor : factors)
      for (unsigned variable : factor.scope)
        for (unsigned other : factor.scope)
          if (other != variable &&
              !llvm::is_contained(neighbours[variable], other))
            neighbours[variable].push_back(other);
    std::optional<unsigned> chosen;
    std::pair<size_t, size_t> chosenCost;
    for (unsigned variable = 0; variable < numVariables; ++variable) {
      if (eliminated[variable])
        continue;
      size_t tableSize = sizes[variable];
      for (unsigned other : neighbours[variable])
        tableSize = saturatingProduct(tableSize, sizes[other]);
      std::pair<size_t, size_t> cost{neighbours[variable].size(), tableSize};
      if (!chosen || cost < chosenCost) {
        chosen = variable;
        chosenCost = cost;
      }
    }
    unsigned variable = *chosen;
    size_t tableSize = chosenCost.second;
    if (tableSize > maxTable)
      return std::nullopt;
    solution.largestTable = std::max(solution.largestTable, tableSize);

    // Build a table over the neighbours: each entry sums every factor that
    // holds the variable, minimized over the variable's labels, and records
    // the best label for the back-substitution below.
    Elimination &elimination = order.emplace_back();
    elimination.variable = variable;
    elimination.rest = neighbours[variable];
    llvm::sort(elimination.rest);
    std::vector<Factor> involved, kept;
    for (Factor &factor : factors)
      (llvm::is_contained(factor.scope, variable) ? involved : kept)
          .push_back(std::move(factor));
    factors = std::move(kept);

    size_t restSize = tableSize / sizes[variable];
    std::vector<double> reduced(restSize);
    elimination.best.resize(restSize);
    llvm::SmallVector<unsigned> labels(numVariables, 0);
    for (size_t restIndex = 0; restIndex < restSize; ++restIndex) {
      size_t remainder = restIndex;
      for (unsigned other : llvm::reverse(elimination.rest)) {
        labels[other] = remainder % sizes[other];
        remainder /= sizes[other];
      }
      double best = std::numeric_limits<double>::infinity();
      unsigned bestLabel = 0;
      for (unsigned label = 0; label < sizes[variable]; ++label) {
        labels[variable] = label;
        double value = 0;
        for (const Factor &factor : involved)
          value += factor.table[entryOf(factor, sizes, labels)];
        if (value < best) {
          best = value;
          bestLabel = label;
        }
      }
      reduced[restIndex] = best;
      elimination.best[restIndex] = bestLabel;
    }
    if (elimination.rest.empty())
      constant += reduced.front();
    else
      factors.push_back({elimination.rest, std::move(reduced)});
    eliminated[variable] = true;
  }
  assert(factors.empty() && "every factor's variables are eliminated");

  solution.value = constant;
  solution.labels.assign(numVariables, 0);
  for (const Elimination &elimination : llvm::reverse(order)) {
    size_t restIndex = 0;
    for (unsigned other : elimination.rest)
      restIndex = restIndex * sizes[other] + solution.labels[other];
    solution.labels[elimination.variable] = elimination.best[restIndex];
  }
  return solution;
}

MinSumSolution coordinateDescent(llvm::ArrayRef<std::vector<double>> unary,
                                 llvm::ArrayRef<PairTable> pairs,
                                 llvm::ArrayRef<unsigned> start,
                                 unsigned sweeps) {
  MinSumSolution solution;
  solution.labels.assign(start.begin(), start.end());
  for (unsigned sweep = 0; sweep < sweeps; ++sweep) {
    bool changed = false;
    for (auto [variable, table] : llvm::enumerate(unary)) {
      std::vector<double> values = table;
      for (const auto &[first, second, pair] : pairs) {
        size_t columns = unary[second].size();
        for (unsigned label = 0; label < values.size(); ++label) {
          if (first == variable)
            values[label] += pair[label * columns + solution.labels[second]];
          else if (second == variable)
            values[label] += pair[solution.labels[first] * columns + label];
        }
      }
      unsigned &current = solution.labels[variable];
      unsigned best = llvm::min_element(values) - values.begin();
      if (values[best] < values[current]) {
        current = best;
        changed = true;
      }
    }
    if (!changed)
      break;
  }
  solution.value = minSumValue(unary, pairs, solution.labels);
  return solution;
}

MinSumSolution bruteForceMinSum(llvm::ArrayRef<std::vector<double>> unary,
                                llvm::ArrayRef<PairTable> pairs) {
  MinSumSolution best;
  best.value = std::numeric_limits<double>::infinity();
  best.labels.assign(unary.size(), 0);
  llvm::SmallVector<unsigned> labels(unary.size(), 0);
  while (true) {
    double value = minSumValue(unary, pairs, labels);
    if (value < best.value) {
      best.value = value;
      best.labels = labels;
    }
    // The next labeling, the last variable fastest.
    size_t variable = unary.size();
    while (variable > 0) {
      --variable;
      if (++labels[variable] < unary[variable].size())
        break;
      labels[variable] = 0;
      if (variable == 0)
        return best;
    }
    if (unary.empty())
      return best;
  }
}

} // namespace mlir::enzyme::distributed::lns
