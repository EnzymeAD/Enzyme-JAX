#include "src/enzyme_ad/jax/Passes/Distributed/StringSelection.h"

#include "src/enzyme_ad/jax/Passes/Distributed/OperatorInstantiation.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"

#include <tuple>

namespace mlir::enzyme::distributed {

uint64_t largestSmoothDivisor(uint64_t extent,
                              llvm::ArrayRef<uint64_t> primes) {
  uint64_t divisor = 1;
  for (uint64_t prime : primes) {
    while (extent % prime == 0) {
      extent /= prime;
      divisor *= prime;
    }
  }
  return divisor;
}

double potential(const BreakTerm &term, llvm::ArrayRef<uint64_t> meshPrimes) {
  if (term.kind == BreakTerm::Kind::Slice) {
    return 0;
  }
  uint64_t shardableExtent = 1;
  for (uint64_t extent : term.source) {
    shardableExtent *= largestSmoothDivisor(extent, meshPrimes);
  }
  return term.bytes * (1 - 1.0 / shardableExtent);
}

bool SandboxScore::operator<(const SandboxScore &other) const {
  return std::tie(newLocalExtent, breaks, fusions, addedOverlaps) <
         std::tie(other.newLocalExtent, other.breaks, other.fusions,
                  other.addedOverlaps);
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

// The break a conflicting stretch of a meet leaves, read from the plan before
// it is applied, while each slice's symbol is a root of its side. `lhs` is the
// producer's side. A side counts as local only when all its digits in the
// stretch are; a mixed source is priced on its non-local digits alone, since a
// local digit holds no mesh atoms.
BreakTerm
makeBreakTerm(axis::IncrementalAxisConstraints &state,
              const axis::IncrementalAxisConstraints::MeetStretch &stretch,
              double bytes) {
  using Slice = axis::IncrementalAxisConstraints::SymbolSlice;
  auto isLocalSide = [&](llvm::ArrayRef<Slice> side) {
    return llvm::all_of(
        side, [&](const Slice &slice) { return state.isLocal(slice.symbol); });
  };
  auto nonLocalExtents = [&](llvm::ArrayRef<Slice> side) {
    llvm::SmallVector<uint64_t> extents;
    for (const Slice &slice : side) {
      if (!state.isLocal(slice.symbol)) {
        extents.push_back(slice.extent);
      }
    }
    return extents;
  };
  BreakTerm::Kind kind = isLocalSide(stretch.lhs)   ? BreakTerm::Kind::Slice
                         : isLocalSide(stretch.rhs) ? BreakTerm::Kind::Gather
                                                    : BreakTerm::Kind::Reshard;
  return {bytes, kind, nonLocalExtents(stretch.lhs),
          nonLocalExtents(stretch.rhs)};
}

} // namespace

SandboxScore scoreCandidate(axis::IncrementalAxisConstraints &solution,
                            const Neighbourhood &hood,
                            const CanonicalString &candidate,
                            llvm::ArrayRef<uint64_t> meshPrimes) {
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

  SandboxScore score;
  for (const NeighbourTensor &neighbour : hood.tensors) {
    auto opDims = getDimSymbols(hood.description, axisSymbols,
                                neighbour.isResult, neighbour.tensor);
    for (auto [neighbourDigits, opDim] :
         llvm::zip_equal(neighbour.digits, opDims)) {
      llvm::SmallVector<axis::AxisSymbol> mirroredDigits =
          llvm::map_to_vector(neighbourDigits, [&](axis::AxisSymbol digit) {
            return sandbox.mirrorOf.at(digit);
          });
      // The sides of the real merge: the producer first, so each stretch's
      // `lhs` is its break's source.
      llvm::SmallVector<axis::AxisSymbol> opDigits = state.resolve(opDim);
      axis::IncrementalAxisConstraints::MeetPlan plan =
          neighbour.isResult ? state.planMeet(opDigits, mirroredDigits)
                             : state.planMeet(mirroredDigits, opDigits);
      for (const auto &stretch : plan.stretches) {
        if (stretch.conflict !=
            axis::IncrementalAxisConstraints::MergeConflict::None) {
          score.breaks += potential(
              makeBreakTerm(state, stretch, neighbour.bytes), meshPrimes);
        }
      }
      state.applyMeet(plan, /*localizeConflicts=*/false);
    }
  }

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
                    const CanonicalString &incoming, const Neighbourhood &hood,
                    llvm::ArrayRef<uint64_t> meshPrimes) {
  assert(!frontier.empty() && "a key has at least its base string");
  for (auto [index, entry] : llvm::enumerate(frontier)) {
    if (StringDomain::dominates(entry.value, incoming)) {
      return index;
    }
  }
  size_t best = 0;
  SandboxScore bestScore =
      scoreCandidate(solution, hood, frontier[0].value, meshPrimes);
  for (size_t index = 1; index < frontier.size(); ++index) {
    SandboxScore score =
        scoreCandidate(solution, hood, frontier[index].value, meshPrimes);
    if (score < bestScore) {
      best = index;
      bestScore = std::move(score);
    }
  }
  return best;
}

} // namespace mlir::enzyme::distributed
