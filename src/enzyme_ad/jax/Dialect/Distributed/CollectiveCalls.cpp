#include "CollectiveCalls.h"

#include "CollectiveDecomposer.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <cassert>
#include <optional>
#include <string>

namespace mlir::enzyme::distributed {

namespace {

// What a step does, as far as cutting windows is concerned.
enum class StepRole {
  AllReduce,
  // A peel's reduce-scatter, which places no digit, and the all-gather on
  // the same atom that closes the peel.
  PeelScatter,
  PeelGather,
  // An all-gather that brings digits into the tile.
  Gather,
  // A reduce-scatter that places digits of the tile on its atoms.
  Scatter,
  LocalSlice,
  Other,
};

bool isSameAtom(const StepAtom &lhs, const StepAtom &rhs) {
  return lhs.axis == rhs.axis && lhs.atom == rhs.atom;
}

// Each step's role, and the chain's digit model just before each step.
struct ChainScan {
  std::vector<StepRole> roles;
  std::vector<ChainDigitModel> before;
};

// Advances a copy of the chain's digit model through `chain`: whether a
// reduce-scatter or all-gather is a peel's depends on the digits at that point
// of the chain, and the block of a gather or scatter window on the digits
// around it.
ChainScan scanChain(const NormalizedCollective &collective,
                    ArrayRef<PrimitiveStep> chain) {
  std::string why;
  std::optional<ChainDigitModel> model =
      ChainDigitModel::create(collective, why);
  assert(model && "a planned collective has a digit model");
  ChainScan scan;
  std::vector<StepRole> &roles = scan.roles;
  roles.reserve(chain.size());
  scan.before.reserve(chain.size());
  for (const PrimitiveStep &step : chain) {
    scan.before.push_back(*model);
    switch (step.kind) {
    case PrimitiveKind::AllReduce:
      roles.push_back(StepRole::AllReduce);
      break;
    case PrimitiveKind::ReduceScatter:
      roles.push_back(model->digitsToPlace(step).empty() ? StepRole::PeelScatter
                                                         : StepRole::Scatter);
      break;
    case PrimitiveKind::AllGather:
      roles.push_back(model->digitsToGather(step).empty() ? StepRole::PeelGather
                                                          : StepRole::Gather);
      break;
    case PrimitiveKind::LocalSlice:
      roles.push_back(StepRole::LocalSlice);
      break;
    case PrimitiveKind::AllToAll:
    case PrimitiveKind::Permute:
      roles.push_back(StepRole::Other);
      break;
    }
    bool applied = model->apply(step, why);
    assert(applied && "a planned chain realizes its collective");
    (void)applied;
  }
  return scan;
}

// The last step of the reduce window starting at `first`: the longest run of
// all-reduces and peel steps that closes every peel it opens and no peel
// opened before it. `first` itself when no longer window starts there.
size_t reduceWindowLast(ArrayRef<PrimitiveStep> chain, ArrayRef<StepRole> roles,
                        size_t first) {
  std::vector<StepAtom> openPeels;
  size_t last = first;
  for (size_t index = first; index < chain.size(); ++index) {
    if (roles[index] == StepRole::PeelScatter) {
      openPeels.push_back(chain[index].atoms.front());
    } else if (roles[index] == StepRole::PeelGather) {
      const StepAtom &atom = chain[index].atoms.front();
      auto open = llvm::find_if(openPeels, [&](const StepAtom &peel) {
        return isSameAtom(peel, atom);
      });
      if (open == openPeels.end())
        break;
      openPeels.erase(open);
    } else if (roles[index] != StepRole::AllReduce) {
      break;
    }
    if (openPeels.empty())
      last = index;
  }
  return last;
}

// A gather or scatter window: its last step, and its atoms in the order their
// digits take in the block, major first.
struct BlockWindow {
  size_t last;
  // Empty when the atoms keep their order in the chain.
  std::vector<StepAtom> blockAtoms;
};

// The first of `positions` when they are one block of adjacent positions, in
// any order; nullopt otherwise. The positions are distinct.
std::optional<size_t> blockStart(ArrayRef<size_t> positions) {
  assert(!positions.empty() && "a window places or gathers some digit");
  size_t first = *llvm::min_element(positions);
  if (llvm::any_of(positions, [&](size_t position) {
        return position - first >= positions.size();
      }))
    return std::nullopt;
  return first;
}

// `atoms` reordered so that the atom whose digit sits at `positions[k]` is at
// `positions[k] - start`.
std::vector<StepAtom> inBlockOrder(ArrayRef<StepAtom> atoms,
                                   ArrayRef<size_t> positions, size_t start) {
  std::vector<StepAtom> ordered(atoms.begin(), atoms.end());
  for (size_t k = 0; k < atoms.size(); ++k)
    ordered[positions[k] - start] = atoms[k];
  return ordered;
}

BlockWindow gatherWindow(ArrayRef<PrimitiveStep> chain,
                         ArrayRef<StepRole> roles, const ChainDigitModel &start,
                         size_t first, bool merge) {
  ChainDigitModel after = start;
  SmallVector<int> gathered;
  std::vector<StepAtom> atoms;
  BlockWindow window{first, {}};
  for (size_t index = first;
       index < chain.size() && roles[index] == StepRole::Gather &&
       (merge || index == first);
       ++index) {
    llvm::append_range(gathered, after.digitsToGather(chain[index]));
    llvm::append_range(atoms, chain[index].atoms);
    std::string why;
    bool applied = after.apply(chain[index], why);
    assert(applied && "a planned chain realizes its collective");
    (void)applied;
    std::optional<size_t> destination = gatherDestination(after, gathered);
    if (!destination)
      break;
    window.last = index;
    window.blockAtoms = inBlockOrder(
        atoms,
        llvm::map_to_vector(
            gathered, [&](int digit) { return after.dimensionOf(digit); }),
        *destination);
  }
  return window;
}

// The scatter window starting at `first`, where the chain's digit model is
// `start`: the longest run of reduce-scatters whose placed digits are one
// block of adjacent dimensions of `start`, so that merging them into one
// scatter dimension needs no transpose. Every digit a scatter places is local
// from before the run, since no scatter brings one in. A shorter run may fail
// the test where a longer one passes, so every run up to the last scatter is
// tried. Without `merge` the run is the first scatter alone, whose atoms are
// still put in block order when its digits are adjacent.
BlockWindow scatterWindow(ArrayRef<PrimitiveStep> chain,
                          ArrayRef<StepRole> roles,
                          const ChainDigitModel &start, size_t first,
                          bool merge) {
  SmallVector<size_t> positions;
  std::vector<StepAtom> atoms;
  BlockWindow window{first, {}};
  for (size_t index = first;
       index < chain.size() && roles[index] == StepRole::Scatter &&
       (merge || index == first);
       ++index) {
    for (int digit : start.digitsToPlace(chain[index]))
      positions.push_back(start.dimensionOf(digit));
    llvm::append_range(atoms, chain[index].atoms);
    std::optional<size_t> block = blockStart(positions);
    if (!block)
      continue;
    window.last = index;
    window.blockAtoms = inBlockOrder(atoms, positions, *block);
  }
  return window;
}

size_t localSliceRunLast(ArrayRef<StepRole> roles, size_t first) {
  size_t last = first;
  while (last + 1 < roles.size() && roles[last + 1] == StepRole::LocalSlice)
    ++last;
  return last;
}

// The step the lowering emits for chain[first..last], as ChainCall::step
// describes it.
PrimitiveStep mergedStep(ArrayRef<PrimitiveStep> chain, PrimitiveKind kind,
                         size_t first, size_t last) {
  if (first == last)
    return chain[first];
  PrimitiveStep merged;
  merged.kind = kind;
  for (const PrimitiveStep &step : chain.slice(first, last + 1 - first))
    for (const StepAtom &atom : step.atoms)
      if (llvm::none_of(merged.atoms, [&](const StepAtom &seen) {
            return isSameAtom(seen, atom);
          }))
        merged.atoms.push_back(atom);
  merged.payloadIn = chain[first].payloadIn;
  merged.payloadOut = chain[last].payloadOut;
  return merged;
}

} // namespace

std::optional<size_t> gatherDestination(const ChainDigitModel &after,
                                        ArrayRef<int> gathered) {
  if (!after.relabels().empty())
    return std::nullopt;
  return blockStart(llvm::map_to_vector(
      gathered, [&](int digit) { return after.dimensionOf(digit); }));
}

std::vector<ChainCall> chainCalls(const NormalizedCollective &collective,
                                  ArrayRef<PrimitiveStep> chain, bool merge,
                                  const MeshCostParams &params) {
  ChainScan scan = scanChain(collective, chain);
  const std::vector<StepRole> &roles = scan.roles;
  std::vector<ChainCall> calls;
  // The call starting at `first`, merging steps when `mergeHere` allows.
  auto callFrom = [&](size_t first, bool mergeHere) {
    size_t last = first;
    PrimitiveKind kind = chain[first].kind;
    std::vector<StepAtom> blockAtoms;
    if (roles[first] == StepRole::LocalSlice) {
      last = localSliceRunLast(roles, first);
    } else if (mergeHere && (roles[first] == StepRole::AllReduce ||
                             roles[first] == StepRole::PeelScatter)) {
      last = reduceWindowLast(chain, roles, first);
      kind = PrimitiveKind::AllReduce;
    } else if (roles[first] == StepRole::Gather) {
      BlockWindow window =
          gatherWindow(chain, roles, scan.before[first], first, mergeHere);
      last = window.last;
      blockAtoms = std::move(window.blockAtoms);
    } else if (roles[first] == StepRole::Scatter) {
      BlockWindow window =
          scatterWindow(chain, roles, scan.before[first], first, mergeHere);
      last = window.last;
      blockAtoms = std::move(window.blockAtoms);
    }
    PrimitiveStep step = mergedStep(chain, kind, first, last);
    if (!blockAtoms.empty())
      step.atoms = std::move(blockAtoms);
    return ChainCall{first, last, std::move(step)};
  };
  // A merged collective must run as one: every step of its window direct, and
  // its product group one the mesh's group rule runs. A local slice run moves
  // nothing and is always one call.
  auto runsAsOne = [&](const ChainCall &call) {
    if (call.first == call.last ||
        chain[call.first].kind == PrimitiveKind::LocalSlice)
      return true;
    return llvm::all_of(chain.slice(call.first, call.last + 1 - call.first),
                        [](const PrimitiveStep &step) {
                          return step.realization == Realization::Direct;
                        }) &&
           admitsGroup(call.step.atoms, params);
  };
  for (size_t first = 0; first < chain.size();) {
    ChainCall call = callFrom(first, merge);
    if (!runsAsOne(call))
      call = callFrom(first, false);
    first = call.last + 1;
    calls.push_back(std::move(call));
  }
  return calls;
}

} // namespace mlir::enzyme::distributed
