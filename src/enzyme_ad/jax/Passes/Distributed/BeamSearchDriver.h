
#ifndef ENZYME_PASSES_DISTRIBUTED_BEAMSEARCHDRIVER_H
#define ENZYME_PASSES_DISTRIBUTED_BEAMSEARCHDRIVER_H

#include <cstdint>
#include <memory>
#include <vector>

namespace mlir::enzyme::distributed {

// The interfaces the MCTS search in SearchStrategyRunners.h is written
// against: a node of the search tree, the explorer that expands it and the
// scorer that prices a finalized one.
class BeamSearchNodeBase {
public:
  double score;
  virtual bool finalized() const = 0;
  // Identifies the node in logs and dumps.
  virtual uint64_t getUid() const = 0;
  virtual ~BeamSearchNodeBase() = default;
};

template <typename NodeType> class BeamSearchScorerBase {
public:
  virtual double score(const std::shared_ptr<NodeType> &node) = 0;
  virtual ~BeamSearchScorerBase() = default;
};

template <typename NodeType> class BeamSearchExplorerBase {
public:
  using NodePtr = std::shared_ptr<NodeType>;
  virtual std::vector<NodePtr> generateCandidatesFromNode(NodePtr node) = 0;
  virtual ~BeamSearchExplorerBase() = default;
};

} // namespace mlir::enzyme::distributed

#endif // ENZYME_PASSES_DISTRIBUTED_BEAMSEARCHDRIVER_H