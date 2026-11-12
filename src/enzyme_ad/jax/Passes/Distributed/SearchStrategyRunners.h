#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_SEARCHSTRATEGYRUNNERS_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_SEARCHSTRATEGYRUNNERS_H

#include "src/enzyme_ad/jax/Passes/Distributed/BeamSearchDriver.h"

#include "llvm/ADT/DenseMap.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <vector>

// The MCTS search. runMcts takes the root, the explorer and the scorer,
// spends a budget of scorer calls, and returns the best finalized node. `stop`
// is checked between evaluations so fail-on-bad-candidate halts the search
// early. Per-candidate logging happens inside the scorer itself
// (StrategyScorer::score, gated on distributed.logging_root) whenever
// runMcts calls scorer.score(), so nothing here needs its own metrics hook.

namespace mlir::enzyme::distributed {

// Scores one leaf and keeps the best.
template <typename Node>
double scoreLeaf(const std::shared_ptr<Node> &leaf,
                 BeamSearchScorerBase<Node> &scorer,
                 std::shared_ptr<Node> &best) {
  double sc = scorer.score(leaf);
  leaf->score = sc;
  if (!best || sc > best->score)
    best = leaf;
  return sc;
}

// Kept outside the node. The children vector owns the tree, so addresses are
// never recycled under the map. Keys are stable; values are not, since the map
// moves them when it grows, so nothing holds a reference to one across a
// lookup that could trigger a rehash (see the expand/select loop below).
template <typename Node> struct UctStats {
  unsigned visits = 0;
  double sumValue = 0;
  double bestValue = -std::numeric_limits<double>::infinity();
  std::vector<std::shared_ptr<Node>> children;
  bool expanded = false;
};

// Value of runMcts's `greedyCompleteAfter` that keeps every rollout fully
// random.
constexpr int kGreedyCompleteAfterDisabled = -1;

// Monte Carlo Tree Search (UCT). Rollouts are random by default, and ties
// break at random because sibling UCB values tie often. An iteration that lands
// on a node already scored in an earlier iteration reuses that score rather
// than evaluating again, so the number of real evaluations can be less than
// `iterations`.
//
// With `greedyCompleteAfter` = N >= 0, a rollout takes at most N uniformly
// random steps from the selected node and then hands the remaining decisions
// to `completeGreedily`, which must return a new finalized node for a
// partial one without modifying it. N = 0 is fully greedy from the selected
// node. A greedy completion is deterministic, so with N = 0 the completed
// leaf is cached per selected node: a later iteration reaching that node
// reuses the leaf and its recorded score instead of re-completing and
// re-scoring an identical plan under a new node object. For N > 0 the start
// node of the greedy phase is new each time, so nothing is cached.
template <typename Node>
std::shared_ptr<Node> runMcts(
    std::shared_ptr<Node> root, BeamSearchExplorerBase<Node> &explorer,
    BeamSearchScorerBase<Node> &scorer, unsigned iterations, unsigned seed,
    double explorationC, bool maxBackup, int greedyCompleteAfter,
    const std::function<std::shared_ptr<Node>(const std::shared_ptr<Node> &)>
        &completeGreedily,
    const bool &stop) {
  std::mt19937 rng(seed);
  std::shared_ptr<Node> best;
  llvm::DenseMap<const Node *, std::shared_ptr<Node>> greedyLeaves;

  llvm::DenseMap<const Node *, UctStats<Node>> stats;
  // Normalised into [0,1]; a constant means nothing against raw magnitudes.
  double obsMin = std::numeric_limits<double>::infinity();
  double obsMax = -std::numeric_limits<double>::infinity();

  // Returns the children by value. A later lookup inserts, and DenseMap moves
  // every value when it grows, so a reference into a bucket does not survive
  // one.
  auto expand = [&](const std::shared_ptr<Node> &n) {
    UctStats<Node> &st = stats[n.get()];
    if (!st.expanded && !n->finalized()) {
      st.children = explorer.generateCandidatesFromNode(n);
      st.expanded = true;
    }
    return st.children;
  };

  auto normalise = [&](double v) {
    if (!std::isfinite(v))
      return 0.0;
    if (obsMax <= obsMin)
      return 0.5;
    return (v - obsMin) / (obsMax - obsMin);
  };

  for (unsigned iter = 0; iter < iterations && !stop; ++iter) {
    // Select.
    std::vector<std::shared_ptr<Node>> path;
    auto node = root;
    path.push_back(node);
    while (!node->finalized()) {
      std::vector<std::shared_ptr<Node>> children = expand(node);
      if (children.empty())
        break;
      // Visit every child once before trusting any UCB comparison.
      std::vector<std::shared_ptr<Node>> unvisited;
      for (auto &c : children)
        if (stats[c.get()].visits == 0)
          unvisited.push_back(c);
      if (!unvisited.empty()) {
        std::uniform_int_distribution<size_t> pick(0, unvisited.size() - 1);
        node = unvisited[pick(rng)];
        path.push_back(node);
        break;
      }
      // Read once: the lookups below insert, which can move this value.
      unsigned parentVisits = stats[node.get()].visits;
      double bestU = -std::numeric_limits<double>::infinity();
      std::vector<std::shared_ptr<Node>> tied;
      for (size_t i = 0; i < children.size(); ++i) {
        auto &c = children[i];
        UctStats<Node> &cs = stats[c.get()];
        double exploit =
            normalise(maxBackup ? cs.bestValue : cs.sumValue / cs.visits);
        double explore = explorationC *
                         std::sqrt(std::log((double)parentVisits) / cs.visits);
        double u = exploit + explore;
        if (u > bestU + 1e-12) {
          bestU = u;
          tied.assign(1, c);
        } else if (std::abs(u - bestU) <= 1e-12) {
          tied.push_back(c);
        }
      }
      if (tied.empty())
        break;
      std::uniform_int_distribution<size_t> pick(0, tied.size() - 1);
      node = tied[pick(rng)];
      path.push_back(node);
    }

    // Rollout: complete the leaf with random or greedy steps.
    auto leaf = node;
    int randomSteps = 0;
    while (!leaf->finalized() &&
           (greedyCompleteAfter == kGreedyCompleteAfterDisabled ||
            randomSteps < greedyCompleteAfter)) {
      auto children = explorer.generateCandidatesFromNode(leaf);
      if (children.empty())
        break;
      std::uniform_int_distribution<size_t> pick(0, children.size() - 1);
      leaf = children[pick(rng)];
      ++randomSteps;
    }
    if (!leaf->finalized() &&
        greedyCompleteAfter != kGreedyCompleteAfterDisabled) {
      if (randomSteps == 0) {
        auto &cached = greedyLeaves[leaf.get()];
        if (!cached)
          cached = completeGreedily(leaf);
        leaf = cached;
      } else {
        leaf = completeGreedily(leaf);
      }
    }
    if (!leaf->finalized())
      continue;

    // The select loop's UCB comparison can revisit the same finalized node
    // on a later iteration. Since scorer.score() clones the module and runs
    // the full nested lowering pipeline, a revisit reuses the value
    // recorded on the node's first visit instead of paying for that again.
    //
    // `visits > 0` on a finalized node is a reliable revisit check because:
    //   - backprop (below) is what increments visits, so it's only nonzero
    //     once a select path has ended here and been scored.
    //   - a finalized node only ever appears as the last element of a
    //     select path, never as an interior one.
    UctStats<Node> &leafStats = stats[leaf.get()];
    double value;
    if (leafStats.visits > 0) {
      value = leaf->score;
    } else {
      value = scoreLeaf(leaf, scorer, best);
      if (std::isfinite(value)) {
        obsMin = std::min(obsMin, value);
        obsMax = std::max(obsMax, value);
      }
    }

    // Backprop.
    for (auto &n : path) {
      UctStats<Node> &st = stats[n.get()];
      st.visits++;
      if (std::isfinite(value)) {
        st.sumValue += value;
        st.bestValue = std::max(st.bestValue, value);
      }
    }
  }
  return best;
}

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_SEARCHSTRATEGYRUNNERS_H
