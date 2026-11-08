#include "src/enzyme_ad/jax/Passes/Distributed/StringSelection.h"

#include "src/enzyme_ad/jax/Passes/Distributed/OperatorInstantiation.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"

#include <tuple>

namespace mlir::enzyme::distributed {

bool SandboxScore::operator<(const SandboxScore &other) const {
  if (newLocalExtent != other.newLocalExtent) {
    return newLocalExtent < other.newLocalExtent;
  }
  // Breaks compare by the bytes of the tensors they break first, so breaking a
  // further tensor costs more than breaking more digits of one already
  // broken, and only then by the digits broken.
  size_t common = std::min(breaks.size(), other.breaks.size());
  for (size_t index = 0; index < common; ++index) {
    if (breaks[index].first != other.breaks[index].first) {
      return breaks[index].first < other.breaks[index].first;
    }
  }
  if (breaks.size() != other.breaks.size()) {
    return breaks.size() < other.breaks.size();
  }
  for (size_t index = 0; index < common; ++index) {
    if (breaks[index].second != other.breaks[index].second) {
      return breaks[index].second < other.breaks[index].second;
    }
  }
  return std::tie(fusions, addedOverlaps) <
         std::tie(other.fusions, other.addedOverlaps);
}

namespace {

// The current roots of each global class (index into the caller's list), and
// which classes each root belongs to.
struct GlobalPieces {
  llvm::SmallVector<llvm::SmallVector<axis::AxisSymbol>> roots;
  llvm::DenseMap<axis::AxisSymbol, llvm::SmallVector<unsigned>> owners;

  GlobalPieces(axis::IncrementalAxisConstraints &solution,
               llvm::ArrayRef<axis::AxisSymbol> globals) {
    for (auto [index, global] : llvm::enumerate(globals)) {
      roots.push_back(solution.resolve(global));
      for (axis::AxisSymbol root : roots.back()) {
        owners[root].push_back(index);
      }
    }
  }

  // Merged classes: a root shared by n classes counts n - 1.
  uint64_t countFusions() const {
    uint64_t fusions = 0;
    for (const auto &[root, classes] : owners) {
      fusions += classes.size() - 1;
    }
    return fusions;
  }

  // The unordered pairs of distinct classes some roots of which overlap.
  llvm::DenseSet<std::pair<unsigned, unsigned>>
  overlappingPairs(axis::IncrementalAxisConstraints &solution) const {
    llvm::DenseSet<std::pair<unsigned, unsigned>> pairs;
    for (auto [index, classRoots] : llvm::enumerate(roots)) {
      for (axis::AxisSymbol root : classRoots) {
        for (axis::AxisSymbol other : solution.overlapping(root)) {
          auto it = owners.find(other);
          if (it == owners.end()) {
            continue;
          }
          for (unsigned otherIndex : it->second) {
            if (otherIndex != index) {
              pairs.insert({std::min<unsigned>(index, otherIndex),
                            std::max<unsigned>(index, otherIndex)});
            }
          }
        }
      }
    }
    return pairs;
  }
};

} // namespace

SandboxScore scoreCandidate(axis::IncrementalAxisConstraints &solution,
                            const Neighbourhood &hood,
                            const CanonicalString &candidate) {
  llvm::SmallVector<axis::AxisSymbol> allDigits;
  for (const NeighbourTensor &neighbour : hood.tensors) {
    for (const auto &dimDigits : neighbour.digits) {
      llvm::append_range(allDigits, dimDigits);
    }
  }
  MirroredConstraints sandbox = mirror(solution, allDigits);
  axis::IncrementalAxisConstraints &state = sandbox.constraints;
  // The sandbox's merges stand in for the visit's, so they follow the same
  // local edge rule.
  state.setLocalEdgeBreaks(solution.hasLocalEdgeBreaks());
  llvm::SmallVector<axis::AxisSymbol> globals;
  for (const auto &[root, mirrored] : sandbox.mirrorOf) {
    globals.push_back(mirrored);
  }
  llvm::SmallVector<bool> wasLocal = llvm::map_to_vector(
      globals, [&](axis::AxisSymbol global) { return state.isLocal(global); });
  auto overlapsBefore = GlobalPieces(state, globals).overlappingPairs(state);

  auto axisSymbols =
      instantiateAxes(state, hood.description, hood.axisMap, candidate);
  addTensorOverlaps(state, hood.description, axisSymbols);

  // The breaks per tensor of the operator: its bytes and the product of the
  // extents of the digits that stay distinct.
  llvm::DenseMap<std::pair<int64_t, int64_t>, std::pair<double, uint64_t>>
      broken;
  for (const NeighbourTensor &neighbour : hood.tensors) {
    auto opDims = getDimSymbols(hood.description, axisSymbols,
                                neighbour.isResult, neighbour.tensor);
    for (auto [neighbourDigits, opDim] :
         llvm::zip_equal(neighbour.digits, opDims)) {
      llvm::SmallVector<axis::AxisSymbol> mirroredDigits =
          llvm::map_to_vector(neighbourDigits, [&](axis::AxisSymbol digit) {
            return sandbox.mirrorOf.at(digit);
          });
      // The sides of the real merge: the producer first.
      llvm::SmallVector<axis::AxisSymbol> opDigits = state.resolve(opDim);
      axis::IncrementalAxisConstraints::MeetPlan plan =
          neighbour.isResult
              ? state.partialMeetNoLocalize(opDigits, mirroredDigits)
              : state.partialMeetNoLocalize(mirroredDigits, opDigits);
      for (const auto &stretch : plan.stretches) {
        if (stretch.conflict ==
            axis::IncrementalAxisConstraints::MergeConflict::None) {
          continue;
        }
        auto &[bytes, product] =
            broken
                .try_emplace({int64_t(neighbour.isResult), neighbour.tensor},
                             neighbour.bytes, 1)
                .first->second;
        product *= stretch.extent();
      }
    }
  }

  SandboxScore score;
  GlobalPieces after(state, globals);
  // Each newly local root counts once, even when several classes share it.
  llvm::DenseSet<axis::AxisSymbol> newlyLocal;
  for (auto [index, classRoots] : llvm::enumerate(after.roots)) {
    if (wasLocal[index]) {
      continue;
    }
    for (axis::AxisSymbol root : classRoots) {
      if (state.isLocal(root)) {
        newlyLocal.insert(root);
      }
    }
  }
  if (!newlyLocal.empty()) {
    score.newLocalExtent = 1;
    for (axis::AxisSymbol root : newlyLocal) {
      score.newLocalExtent *= root.getExtent();
    }
  }
  for (const auto &[tensorKey, tensorBreak] : broken) {
    score.breaks.push_back(tensorBreak);
  }
  llvm::sort(score.breaks, std::greater<>());
  score.fusions = after.countFusions();
  // Only pairs that overlap after the candidate and not before count: a merge
  // can also drop a class, and with it a pair that overlapped.
  for (const auto &pair : after.overlappingPairs(state)) {
    score.addedOverlaps += !overlapsBefore.contains(pair);
  }
  return score;
}

size_t selectString(axis::IncrementalAxisConstraints &solution,
                    llvm::ArrayRef<ParetoEntry> frontier,
                    const CanonicalString &incoming,
                    const Neighbourhood &hood) {
  assert(!frontier.empty() && "a key has at least its base string");
  for (auto [index, entry] : llvm::enumerate(frontier)) {
    if (StringDomain::dominates(entry.value, incoming)) {
      return index;
    }
  }
  size_t best = 0;
  SandboxScore bestScore = scoreCandidate(solution, hood, frontier[0].value);
  for (size_t index = 1; index < frontier.size(); ++index) {
    SandboxScore score = scoreCandidate(solution, hood, frontier[index].value);
    if (score < bestScore) {
      best = index;
      bestScore = std::move(score);
    }
  }
  return best;
}

} // namespace mlir::enzyme::distributed
