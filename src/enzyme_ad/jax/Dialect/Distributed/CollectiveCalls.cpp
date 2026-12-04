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
// of the chain, and a gather window's block on the digits after it.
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
                                                         : StepRole::Other);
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

// The gather window starting at `first`.
struct GatherWindow {
  size_t last;
  // The window's atoms in the order their digits take in the block, major
  // first; empty when even the first gather's digits land as no block.
  std::vector<StepAtom> blockAtoms;
};

// The gather window starting at `first`, where the chain's digit model is
// `start`: the longest run of gathers whose gathered digits land as one block
// (gatherDestination) once the run is applied, so a run ends before a gather
// that completes a piece relabel. Without `merge` the run is the first gather
// alone, whose atoms are still put in block order.
GatherWindow gatherWindow(ArrayRef<PrimitiveStep> chain,
                          ArrayRef<StepRole> roles,
                          const ChainDigitModel &start, size_t first,
                          bool merge) {
  ChainDigitModel after = start;
  SmallVector<int> gathered;
  std::vector<StepAtom> atoms;
  GatherWindow window{first, {}};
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
    window.blockAtoms = atoms;
    for (size_t k = 0; k < gathered.size(); ++k)
      window.blockAtoms[after.dimensionOf(gathered[k]) - *destination] =
          atoms[k];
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
  SmallVector<size_t> positions = llvm::map_to_vector(
      gathered, [&](int digit) { return after.dimensionOf(digit); });
  // The positions are distinct, so they are adjacent when they all fall in
  // the gathered.size() positions from the lowest one.
  size_t first = *llvm::min_element(positions);
  if (llvm::any_of(positions, [&](size_t position) {
        return position - first >= gathered.size();
      }))
    return std::nullopt;
  return first;
}

std::vector<ChainCall> chainCalls(const NormalizedCollective &collective,
                                  ArrayRef<PrimitiveStep> chain, bool merge) {
  ChainScan scan = scanChain(collective, chain);
  const std::vector<StepRole> &roles = scan.roles;
  std::vector<ChainCall> calls;
  for (size_t first = 0; first < chain.size();) {
    size_t last = first;
    PrimitiveKind kind = chain[first].kind;
    std::vector<StepAtom> blockAtoms;
    if (roles[first] == StepRole::LocalSlice) {
      last = localSliceRunLast(roles, first);
    } else if (merge && (roles[first] == StepRole::AllReduce ||
                         roles[first] == StepRole::PeelScatter)) {
      last = reduceWindowLast(chain, roles, first);
      kind = PrimitiveKind::AllReduce;
    } else if (roles[first] == StepRole::Gather) {
      GatherWindow window =
          gatherWindow(chain, roles, scan.before[first], first, merge);
      last = window.last;
      blockAtoms = std::move(window.blockAtoms);
    }
    PrimitiveStep step = mergedStep(chain, kind, first, last);
    if (!blockAtoms.empty())
      step.atoms = std::move(blockAtoms);
    calls.push_back({first, last, std::move(step)});
    first = last + 1;
  }
  return calls;
}

} // namespace mlir::enzyme::distributed
