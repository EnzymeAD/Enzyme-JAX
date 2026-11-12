#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/ExploreKey.h"

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"

#include "llvm/ADT/Hashing.h"

#include <algorithm>
#include <random>
#include <set>

namespace mlir::enzyme::distributed {

namespace {

void printHeld(raw_ostream &os, const std::optional<SubDigit> &digit) {
  if (digit)
    digit->print(os);
  else
    os << "none";
}

llvm::hash_code hashOf(const std::optional<SubDigit> &digit) {
  if (!digit)
    return llvm::hash_value(0);
  return llvm::hash_combine(1, digit->axis, digit->stride, digit->extent);
}

} // namespace

void ExploreKey::print(raw_ostream &os) const {
  for (size_t digit = 0; digit < numMeshDigits(); ++digit) {
    if (digit != 0)
      os << "\n";
    os << "mesh digit " << digit << ": extent " << meshExtents[digit] << " in ";
    printHeld(os, in[digit]);
    os << " out ";
    printHeld(os, out[digit]);
  }
}

llvm::hash_code hash_value(const ExploreKey &key) {
  llvm::hash_code hash = llvm::hash_combine(
      key.key, hash_value(key.opinion),
      llvm::hash_combine_range(key.meshExtents.begin(), key.meshExtents.end()));
  for (size_t digit = 0; digit < key.numMeshDigits(); ++digit)
    hash =
        llvm::hash_combine(hash, hashOf(key.in[digit]), hashOf(key.out[digit]));
  return hash;
}

ChildExploreKey childExploreKey(KeyId key, Opinion opinion,
                                ArrayRef<uint64_t> parentExtents,
                                ArrayRef<std::optional<ChildEnds>> ends) {
  ExploreKey explore{key, {}, {}, {}, {}};
  SmallVector<size_t> parentDigit;
  for (auto [digit, held] : llvm::enumerate(ends)) {
    if (!held)
      continue;
    parentDigit.push_back(digit);
    explore.meshExtents.push_back(parentExtents[digit]);
    explore.in.push_back(held->in);
    explore.out.push_back(held->out);
  }
  SmallVector<size_t> order =
      llvm::to_vector(llvm::seq<size_t>(0, explore.numMeshDigits()));
  llvm::stable_sort(order, [&](size_t lhs, size_t rhs) {
    return std::tie(explore.meshExtents[lhs], explore.in[lhs],
                    explore.out[lhs]) < std::tie(explore.meshExtents[rhs],
                                                 explore.in[rhs],
                                                 explore.out[rhs]);
  });
  ChildExploreKey child{{key, std::move(opinion), {}, {}, {}}, {}};
  for (size_t index : order) {
    child.key.meshExtents.push_back(explore.meshExtents[index]);
    child.key.in.push_back(explore.in[index]);
    child.key.out.push_back(explore.out[index]);
    child.parentDigit.push_back(parentDigit[index]);
  }
  return child;
}

ExploreKey canonicalExploreKey(ExploreKey key) {
  SmallVector<std::optional<ChildEnds>> ends;
  for (size_t digit = 0; digit < key.numMeshDigits(); ++digit)
    ends.push_back(ChildEnds{key.in[digit], key.out[digit]});
  return childExploreKey(key.key, std::move(key.opinion), key.meshExtents, ends)
      .key;
}

namespace {

// What a mesh digit holds on one side of a unit: nothing, a sub-digit of the
// key's axes, or a digit of the peeled batch (addressed by peeled axis index).
struct SideHold {
  enum class Kind { None, Key, Batch };
  Kind kind = Kind::None;
  SubDigit subDigit{};

  bool operator==(const SideHold &other) const {
    return kind == other.kind && subDigit == other.subDigit;
  }
};

// What `meshDigit` holds of `tensor`, the one tensor of its side. The held
// tensor digit has a weight and extent within its dimension; the dimension is
// the concatenation of the operator axes `mapping` lists, so the digit is a
// piece of one of them, at the stride the weight gives within it.
FailureOr<SideHold> readHold(Operation *op,
                             const GrammarDescription &description,
                             ArrayRef<KeyAxisRef> axisMap,
                             sdy::TensorMappingAttr mapping,
                             const TensorAssignment &tensor, size_t meshDigit) {
  std::optional<DigitPlace> place = tensor.layout[meshDigit];
  if (!place)
    return SideHold{};
  ArrayRef<int64_t> axisExtents = description.axes.getAxisExtents();
  int64_t weight = getDigitWeight(tensor, *place);
  int64_t extent = getDigitExtent(tensor, *place);
  ArrayRef<int64_t> factors =
      mapping.getDimMappings()[place->dimension].getFactorIndices();
  SmallVector<uint64_t> factorExtents;
  for (int64_t factor : factors)
    factorExtents.push_back(axisExtents[factor]);
  SmallVector<uint64_t> factorStrides = axis::digitStrides(factorExtents);
  // The digit lies inside the one factor whose stride divides its weight and
  // whose extent its span divides.
  for (size_t index = factors.size(); index-- > 0;) {
    if (weight % factorStrides[index] != 0)
      continue;
    uint64_t offset = weight / factorStrides[index];
    if (factorExtents[index] % (offset * extent) != 0)
      continue;
    KeyAxisRef ref = axisMap[factors[index]];
    return SideHold{ref.peeled ? SideHold::Kind::Batch : SideHold::Kind::Key,
                    SubDigit{static_cast<size_t>(ref.index), offset,
                             static_cast<uint64_t>(extent)}};
  }
  return op->emitError() << "a mesh digit holds a tensor digit (extent "
                         << extent << ", weight " << weight
                         << ") that straddles two axes of its dimension";
}

} // namespace

FailureOr<ChildExploreKey>
exploreKeyOfContract(Operation *op, const GrammarDescription &description,
                     KeyId key, ArrayRef<KeyAxisRef> axisMap,
                     const TermAssignment &contract, const Opinion &opinion) {
  if (contract.inputs.size() != 1 || contract.outputs.size() != 1)
    return op->emitError() << "explore keys cover operators with one input and "
                              "one output, found "
                           << contract.inputs.size() << " and "
                           << contract.outputs.size();
  // Per contract mesh digit, what it holds in the key's sub-problem; nullopt
  // for the digits it leaves out.
  SmallVector<std::optional<ChildEnds>> ends(contract.mesh.digits.size());
  SmallVector<uint64_t> extents;
  for (const MeshDigit &digit : contract.mesh.digits)
    extents.push_back(digit.extent);
  for (auto [index, digit] : llvm::enumerate(contract.mesh.digits)) {
    if (digit.extent == 1)
      continue;
    FailureOr<SideHold> in = readHold(op, description, axisMap,
                                      description.axes.getMappings(false)[0],
                                      contract.inputs[0], index);
    FailureOr<SideHold> out = readHold(op, description, axisMap,
                                       description.axes.getMappings(true)[0],
                                       contract.outputs[0], index);
    if (failed(in) || failed(out))
      return failure();
    bool batch =
        in->kind == SideHold::Kind::Batch || out->kind == SideHold::Kind::Batch;
    if (batch && !(*in == *out))
      return op->emitError() << "mesh digit " << index
                             << " holds a batch digit at one end that it does "
                                "not hold at the other";
    if (batch)
      continue;
    auto meshExtent = digit.extent;
    auto held = [&](const SideHold &hold) -> std::optional<SubDigit> {
      if (hold.kind == SideHold::Kind::None)
        return std::nullopt;
      assert(hold.subDigit.extent == static_cast<uint64_t>(meshExtent) &&
             "a held digit has its mesh digit's extent");
      return hold.subDigit;
    };
    ends[index] = ChildEnds{held(*in), held(*out)};
  }
  return childExploreKey(key, opinion, extents, ends);
}

namespace {

// Enumerates the bindings of a key's mesh digits to physical axes, one class
// each (see samples). A digit goes to an axis whose unused capacity its extent
// divides. Two symmetries are broken as the digits are placed:
// - physical axes of one type are interchangeable until used, so a digit
//   opens only the lowest unused axis of a type;
// - mesh digits that agree in extent and both ends are interchangeable, so
//   they go to nondecreasing axes.
class BindingSpace {
public:
  BindingSpace(const ExploreKey &key, ArrayRef<PhysicalCommAxisType> axes)
      : key(key), axes(axes) {
    for (PhysicalCommAxisType axis : axes)
      capacity.push_back(axis.getExtent());
  }

  // Every class, depth-first, stopping once `limit` are found. `complete` is
  // false when the limit cut the walk short.
  SmallVector<MeshBinding> enumerate(size_t limit, bool &complete) {
    SmallVector<MeshBinding> found;
    std::set<MeshBinding> classes;
    MeshBinding binding;
    SmallVector<uint64_t> remaining = capacity;
    complete = true;
    walk(binding, remaining, found, classes, limit, complete);
    return found;
  }

  // One binding, each digit placed on an axis chosen at random among those
  // that fit; nullopt when the draw reaches a digit nothing fits.
  std::optional<MeshBinding> draw(std::mt19937_64 &random) const {
    MeshBinding binding;
    SmallVector<uint64_t> remaining = capacity;
    for (size_t digit = 0; digit < key.numMeshDigits(); ++digit) {
      SmallVector<size_t> options = candidates(binding, remaining, digit);
      if (options.empty())
        return std::nullopt;
      size_t axis = options[random() % options.size()];
      remaining[axis] /= key.meshExtents[digit];
      binding.push_back(axis);
    }
    return binding;
  }

  // The least binding of `binding`'s class: the least over the renamings of
  // the axes of each type, with each run of interchangeable mesh digits sorted.
  // The walk's two symmetry breaks don't pick one binding per class on their
  // own, since they interact.
  MeshBinding canonicalForm(const MeshBinding &binding) const {
    SmallVector<SmallVector<size_t>> typeGroups;
    SmallVector<bool> grouped(axes.size(), false);
    for (size_t axis = 0; axis < axes.size(); ++axis) {
      if (grouped[axis])
        continue;
      SmallVector<size_t> &group = typeGroups.emplace_back();
      for (size_t other = axis; other < axes.size(); ++other)
        if (axes[other] == axes[axis]) {
          group.push_back(other);
          grouped[other] = true;
        }
    }
    SmallVector<size_t> renaming =
        llvm::to_vector(llvm::seq<size_t>(0, axes.size()));
    MeshBinding best;
    minimizeOverRenamings(typeGroups, 0, renaming, binding, best);
    return best;
  }

private:
  void minimizeOverRenamings(ArrayRef<SmallVector<size_t>> typeGroups,
                             size_t group, SmallVector<size_t> &renaming,
                             const MeshBinding &binding,
                             MeshBinding &best) const {
    if (group == typeGroups.size()) {
      MeshBinding renamed;
      for (size_t axis : binding)
        renamed.push_back(renaming[axis]);
      for (size_t start = 0; start < renamed.size();) {
        size_t end = start + 1;
        while (end < renamed.size() && sameDigit(end - 1, end))
          ++end;
        std::sort(renamed.begin() + start, renamed.begin() + end);
        start = end;
      }
      if (best.empty() || renamed < best)
        best = std::move(renamed);
      return;
    }
    const SmallVector<size_t> &members = typeGroups[group];
    SmallVector<size_t> permuted = members;
    do {
      for (auto [member, image] : llvm::zip_equal(members, permuted))
        renaming[member] = image;
      minimizeOverRenamings(typeGroups, group + 1, renaming, binding, best);
    } while (std::next_permutation(permuted.begin(), permuted.end()));
  }

  bool sameDigit(size_t lhs, size_t rhs) const {
    return key.meshExtents[lhs] == key.meshExtents[rhs] &&
           key.in[lhs] == key.in[rhs] && key.out[lhs] == key.out[rhs];
  }

  bool isUntouched(size_t axis, ArrayRef<uint64_t> remaining) const {
    return remaining[axis] == capacity[axis];
  }

  SmallVector<size_t> candidates(const MeshBinding &binding,
                                 ArrayRef<uint64_t> remaining,
                                 size_t digit) const {
    SmallVector<size_t> options;
    for (size_t axis = 0; axis < axes.size(); ++axis) {
      if (remaining[axis] % key.meshExtents[digit] != 0)
        continue;
      if (digit != 0 && sameDigit(digit - 1, digit) &&
          axis < binding[digit - 1])
        continue;
      // Only the lowest untouched axis of a type is a distinct choice.
      if (isUntouched(axis, remaining) &&
          llvm::any_of(llvm::seq<size_t>(0, axis), [&](size_t earlier) {
            return axes[earlier] == axes[axis] &&
                   isUntouched(earlier, remaining);
          }))
        continue;
      options.push_back(axis);
    }
    return options;
  }

  void walk(MeshBinding &binding, SmallVector<uint64_t> &remaining,
            SmallVector<MeshBinding> &found, std::set<MeshBinding> &classes,
            size_t limit, bool &complete) const {
    if (found.size() >= limit) {
      complete = false;
      return;
    }
    size_t digit = binding.size();
    if (digit == key.numMeshDigits()) {
      if (classes.insert(canonicalForm(binding)).second)
        found.push_back(binding);
      return;
    }
    for (size_t axis : candidates(binding, remaining, digit)) {
      remaining[axis] /= key.meshExtents[digit];
      binding.push_back(axis);
      walk(binding, remaining, found, classes, limit, complete);
      binding.pop_back();
      remaining[axis] *= key.meshExtents[digit];
      if (!complete)
        return;
    }
  }

  const ExploreKey &key;
  ArrayRef<PhysicalCommAxisType> axes;
  SmallVector<uint64_t> capacity;
};

// A seed for the samples of `key` that depends on the extents and ends of its
// mesh digits alone (FNV-1a), so it is the same across processes and however
// the key was interned.
uint64_t seedOf(const ExploreKey &key) {
  uint64_t seed = 14695981039346656037ull;
  auto mix = [&](uint64_t value) { seed = (seed ^ value) * 1099511628211ull; };
  auto mixHeld = [&](const std::optional<SubDigit> &held) {
    mix(held.has_value());
    if (held) {
      mix(held->axis);
      mix(held->stride);
      mix(held->extent);
    }
  };
  for (size_t digit = 0; digit < key.numMeshDigits(); ++digit) {
    mix(key.meshExtents[digit]);
    mixHeld(key.in[digit]);
    mixHeld(key.out[digit]);
  }
  return seed;
}

// How many classes are listed before sampling switches from choosing among
// them to random draws.
constexpr size_t kEnumerationLimit = 1024;
// How many draws are made per sample wanted before giving up on more.
constexpr unsigned kDrawAttemptsPerSample = 32;

} // namespace

SmallVector<MeshBinding> samples(const ExploreKey &key,
                                 ArrayRef<PhysicalCommAxisType> axes) {
  BindingSpace space(key, axes);
  bool complete;
  SmallVector<MeshBinding> classes =
      space.enumerate(kEnumerationLimit, complete);
  if (complete && classes.size() <= kSamplesPerKey)
    return classes;
  std::mt19937_64 random(seedOf(key));
  if (complete) {
    // A partial Fisher-Yates shuffle: the first kSamplesPerKey entries are a
    // uniform draw without repeats.
    for (size_t index = 0; index < kSamplesPerKey; ++index)
      std::swap(classes[index],
                classes[index + random() % (classes.size() - index)]);
    classes.resize(kSamplesPerKey);
    return classes;
  }
  SmallVector<MeshBinding> drawn;
  std::set<MeshBinding> drawnClasses;
  for (unsigned attempt = 0;
       attempt < kSamplesPerKey * kDrawAttemptsPerSample &&
       drawn.size() < kSamplesPerKey;
       ++attempt) {
    std::optional<MeshBinding> binding = space.draw(random);
    if (binding && drawnClasses.insert(space.canonicalForm(*binding)).second)
      drawn.push_back(std::move(*binding));
  }
  return drawn;
}

} // namespace mlir::enzyme::distributed
