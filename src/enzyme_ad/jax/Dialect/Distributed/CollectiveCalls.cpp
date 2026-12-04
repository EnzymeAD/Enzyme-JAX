#include "CollectiveCalls.h"

#include "CollectiveDecomposer.h"

#include "llvm/ADT/STLExtras.h"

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
  LocalSlice,
  Other,
};

bool isSameAtom(const StepAtom &lhs, const StepAtom &rhs) {
  return lhs.axis == rhs.axis && lhs.atom == rhs.atom;
}

// The role of each step of `chain`. Whether a reduce-scatter or all-gather is
// a peel's depends on the digits at that point of the chain, so a copy of the
// chain's digit model is advanced through it.
std::vector<StepRole> classifySteps(const NormalizedCollective &collective,
                                    ArrayRef<PrimitiveStep> chain) {
  std::string why;
  std::optional<ChainDigitModel> model =
      ChainDigitModel::create(collective, why);
  assert(model && "a planned collective has a digit model");
  std::vector<StepRole> roles;
  roles.reserve(chain.size());
  for (const PrimitiveStep &step : chain) {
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
                                                          : StepRole::Other);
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
  return roles;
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

std::vector<ChainCall> chainCalls(const NormalizedCollective &collective,
                                  ArrayRef<PrimitiveStep> chain, bool merge) {
  std::vector<StepRole> roles = classifySteps(collective, chain);
  std::vector<ChainCall> calls;
  for (size_t first = 0; first < chain.size();) {
    size_t last = first;
    PrimitiveKind kind = chain[first].kind;
    if (roles[first] == StepRole::LocalSlice) {
      last = localSliceRunLast(roles, first);
    } else if (merge && (roles[first] == StepRole::AllReduce ||
                         roles[first] == StepRole::PeelScatter)) {
      last = reduceWindowLast(chain, roles, first);
      kind = PrimitiveKind::AllReduce;
    }
    calls.push_back({first, last, mergedStep(chain, kind, first, last)});
    first = last + 1;
  }
  return calls;
}

} // namespace mlir::enzyme::distributed
