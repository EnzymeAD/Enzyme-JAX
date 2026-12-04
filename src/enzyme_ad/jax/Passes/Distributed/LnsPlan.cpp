#include "src/enzyme_ad/jax/Passes/Distributed/LnsPlan.h"

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/MeshCostMetadata.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LogicalAxisOverlap.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/raw_ostream.h"

#include <deque>

namespace mlir::enzyme::distributed::lns {

std::vector<TypedValue<LogicalMeshAxisType>>
findAllLogicalAxes(ModuleOp moduleOp) {
  std::vector<TypedValue<LogicalMeshAxisType>> logicalAxes;
  moduleOp.walk([&](LogicalMeshAxesOp axesOp) {
    // Check dead axes have been cleaned up so we don't have to search over them
    Value axis = axesOp.getAxis();
    bool hasUsers = !axis.use_empty();
#ifndef NDEBUG
    static bool remarked = false;
    if (!remarked && !hasUsers) {
      axesOp.emitWarning("Skipping dead logical axis: will unnecessarily "
                         "increase search space. Skipping future remarks.");
      remarked = true;
    }
#endif
    if (hasUsers)
      logicalAxes.push_back(cast<TypedValue<LogicalMeshAxisType>>(axis));
  });
  return logicalAxes;
}

FailureOr<llvm::SmallVector<SharedOpRef<axis::AxisFactorOp>>>
findAllPhysicalAxes(ModuleOp moduleOp, OpBuilder &builder, Location loc) {
  llvm::SmallVector<SharedOpRef<axis::AxisFactorOp>> physicalFactors;
  GetPhysicalMeshAxesOp getAxesOp = nullptr;
  int count = 0;
  moduleOp.walk([&](GetPhysicalMeshAxesOp op) {
    getAxesOp = op;
    count++;
  });
  assert(count <= 1 && "Expected at most one GetPhysicalMeshAxesOp");
  if (!getAxesOp) {
    FailureOr<PhysicalMeshOp> physicalMesh = findUniquePhysicalMesh(moduleOp);
    if (failed(physicalMesh)) {
      return failure();
    }
    OpBuilder moduleBuilder = OpBuilder::atBlockBegin(moduleOp.getBody());
    getAxesOp = buildGetPhysicalMeshAxes(moduleBuilder, physicalMesh->getLoc(),
                                         *physicalMesh);
  }

  auto factorValues =
      axis::viewAxesAsFactors(getAxesOp.getAxes(), builder, loc);
  for (TypedValue<axis::AxisFactorType> axisValue : factorValues) {
    auto opRef = sharedOpRefFromValue<TypedValue<axis::AxisFactorType>,
                                      axis::AxisFactorOp>(axisValue);
    if (opRef) {
      physicalFactors.push_back(opRef);
    }
  }
  return physicalFactors;
}

FailureOr<DigitProgram> DigitProgram::build(ModuleOp moduleOp) {
  FailureOr<PhysicalMeshOp> physicalMesh = findUniquePhysicalMesh(moduleOp);
  if (failed(physicalMesh))
    return failure();

  DigitProgram program;
  llvm::DenseMap<Value, unsigned> axisIndex;
  for (TypedValue<LogicalMeshAxisType> axis : findAllLogicalAxes(moduleOp)) {
    axisIndex[axis] = program.axes.size();
    program.axes.push_back(
        {axis, getPrimeFactors(axis::getAxisExtent(
                   cast<TypedValue<axis::AxisTypeInterface>>(axis)))});
  }

  LogicalAxisOverlap overlap(moduleOp);
  for (auto [index, axis] : llvm::enumerate(program.axes)) {
    llvm::SmallVector<unsigned> &conflicts = program.conflicts.emplace_back();
    conflicts.push_back(index);
    if (auto overlaps = overlap.getOverlaps(axis.value)) {
      for (TypedValue<LogicalMeshAxisType> other : *overlaps) {
        // An axis without users is in no kernel or collective, so every
        // overlapping axis is one of `axes`.
        auto found = axisIndex.find(other);
        assert(found != axisIndex.end() && "overlapping axis has users");
        conflicts.push_back(found->second);
      }
    }
    llvm::sort(conflicts);
    conflicts.erase(llvm::unique(conflicts), conflicts.end());
  }

  program.meshDigits = primeMeshDigits(*physicalMesh);
  return program;
}

llvm::SmallVector<MeshDigit> primeMeshDigits(PhysicalMeshOp mesh) {
  MeshCostParams params = meshCostParamsFromPhysicalMesh(mesh);
  llvm::SmallVector<MeshDigit> digits;
  unsigned termMeshIndex = 0;
  // Classes past the physical axes, one per digit of a non-switch axis.
  unsigned nextOwnClass = params.numAxes();
  for (auto [physicalAxis, extent] : llvm::enumerate(params.axisExtents)) {
    llvm::SmallVector<uint64_t> primes = getPrimeFactors(extent);
    // refineToPrimeMesh keeps one extent-1 digit for an extent-1 axis.
    if (primes.empty())
      ++termMeshIndex;
    bool isSwitch = params.topology[physicalAxis] == AxisTopology::Switch;
    llvm::SmallVector<uint64_t> strides = getPrimeDigitStrides(extent);
    for (auto [prime, stride] : llvm::zip_equal(primes, strides)) {
      unsigned swapClass =
          isSwitch ? static_cast<unsigned>(physicalAxis) : nextOwnClass++;
      digits.push_back({static_cast<unsigned>(physicalAxis), stride, prime,
                        swapClass, termMeshIndex++});
    }
  }
  return digits;
}

unsigned DigitProgram::digitCount(unsigned axis, uint64_t prime) const {
  return llvm::count(axes[axis].primes, prime);
}

unsigned DigitProgram::meshDigitCount(uint64_t prime) const {
  return llvm::count_if(
      meshDigits, [&](const MeshDigit &digit) { return digit.prime == prime; });
}

bool DigitProgram::conflict(unsigned axis, unsigned other) const {
  return llvm::binary_search(conflicts[axis], other);
}

Group::Group(uint64_t prime, llvm::ArrayRef<unsigned> axes)
    : prime(prime), axes(axes) {
  llvm::sort(this->axes);
  assert(llvm::adjacent_find(this->axes) == this->axes.end() &&
         "a group holds at most one digit of an axis");
}

llvm::hash_code hash_value(const PlanId &id) {
  llvm::hash_code hash = llvm::hash_value(id.groups.size());
  for (const Group &group : id.groups)
    hash = llvm::hash_combine(
        hash, group.prime,
        llvm::hash_combine_range(group.axes.begin(), group.axes.end()));
  return hash;
}

PlanId planId(const Plan &plan) {
  PlanId id{plan.groups};
  llvm::sort(id.groups);
  return id;
}

std::string formatGroups(llvm::ArrayRef<Group> groups) {
  std::string text;
  llvm::raw_string_ostream os(text);
  os << "[";
  llvm::interleave(
      groups, os,
      [&](const Group &group) {
        os << group.prime << ":{";
        llvm::interleave(group.axes, os, ",");
        os << "}";
      },
      " ");
  os << "]";
  return text;
}

std::map<std::pair<unsigned, uint64_t>, unsigned> counts(const Plan &plan) {
  std::map<std::pair<unsigned, uint64_t>, unsigned> sharded;
  for (const Group &group : plan.groups)
    for (unsigned axis : group.axes)
      ++sharded[{axis, group.prime}];
  return sharded;
}

std::optional<std::string> legality(const DigitProgram &program,
                                    const Plan &plan) {
  for (auto [index, group] : llvm::enumerate(plan.groups))
    if (group.axes.empty())
      return llvm::formatv("group {0} is empty", index).str();

  std::map<uint64_t, unsigned> groupsPerPrime;
  for (const Group &group : plan.groups)
    ++groupsPerPrime[group.prime];
  for (auto [prime, groups] : groupsPerPrime) {
    unsigned available = program.meshDigitCount(prime);
    if (groups > available)
      return llvm::formatv(
                 "more groups of prime {0} ({1}) than mesh digits of it ({2})",
                 prime, groups, available)
          .str();
  }

  for (auto [key, sharded] : counts(plan)) {
    auto [axis, prime] = key;
    unsigned available = program.digitCount(axis, prime);
    if (sharded > available)
      return llvm::formatv(
                 "axis {0} shards {1} digits of prime {2} but has {3}", axis,
                 sharded, prime, available)
          .str();
  }

  for (auto [index, group] : llvm::enumerate(plan.groups))
    for (auto [position, axis] : llvm::enumerate(group.axes))
      for (unsigned other : llvm::drop_begin(group.axes, position + 1))
        if (program.conflict(axis, other))
          return llvm::formatv("axes {0} and {1} in group {2} conflict", axis,
                               other, index)
              .str();
  return std::nullopt;
}

// Whether `binding` gives each group of `plan` a distinct mesh digit of its
// prime.
[[maybe_unused]] static bool isValidBinding(const DigitProgram &program,
                                            const Plan &plan,
                                            llvm::ArrayRef<unsigned> binding) {
  if (binding.size() != plan.groups.size())
    return false;
  llvm::SmallVector<unsigned> used(binding);
  llvm::sort(used);
  if (llvm::adjacent_find(used) != used.end())
    return false;
  return llvm::all_of(llvm::zip_equal(plan.groups, binding), [&](auto entry) {
    auto [group, meshDigit] = entry;
    return meshDigit < program.meshDigits.size() &&
           program.meshDigits[meshDigit].prime == group.prime;
  });
}

Binding canonicalBinding(const DigitProgram &program, const Plan &plan,
                         llvm::ArrayRef<unsigned> binding) {
  assert(isValidBinding(program, plan, binding) &&
         "each group is bound to a distinct mesh digit of its prime");
  using SwapClass = std::pair<unsigned, uint64_t>;
  auto classOf = [&](unsigned meshDigit) {
    const MeshDigit &digit = program.meshDigits[meshDigit];
    return SwapClass{digit.swapClass, digit.prime};
  };
  std::map<SwapClass, std::deque<unsigned>> free;
  for (unsigned meshDigit = 0; meshDigit < program.meshDigits.size();
       ++meshDigit)
    free[classOf(meshDigit)].push_back(meshDigit);

  // Twins (groups of one prime and axes) are interchangeable, so which twin
  // holds which class is not part of the canon: each set of twins is dealt its
  // classes sorted, in group order. Two bindings of one canon then give one
  // canonical binding.
  std::map<Group, llvm::SmallVector<unsigned>> twinSets;
  for (auto [index, group] : llvm::enumerate(plan.groups))
    twinSets[group].push_back(index);
  llvm::SmallVector<SwapClass> dealt(plan.groups.size());
  for (const auto &[group, twins] : twinSets) {
    llvm::SmallVector<SwapClass> classes;
    for (unsigned twin : twins)
      classes.push_back(classOf(binding[twin]));
    llvm::sort(classes);
    for (auto [twin, swapClass] : llvm::zip_equal(twins, classes))
      dealt[twin] = swapClass;
  }

  llvm::SmallVector<unsigned> order =
      llvm::to_vector(llvm::seq<unsigned>(0, plan.groups.size()));
  llvm::sort(order, [&](unsigned lhs, unsigned rhs) {
    return std::tie(plan.groups[lhs].axes, lhs) <
           std::tie(plan.groups[rhs].axes, rhs);
  });

  Binding canonical(plan.groups.size());
  for (unsigned group : order) {
    std::deque<unsigned> &candidates = free[dealt[group]];
    canonical[group] = candidates.front();
    candidates.pop_front();
  }
  return canonical;
}

llvm::SmallVector<unsigned> legalGroups(const DigitProgram &program,
                                        const Plan &plan, Digit digit) {
  assert(!legality(program, plan) && "the plan is legal");
  std::map<std::pair<unsigned, uint64_t>, unsigned> sharded = counts(plan);
  auto found = sharded.find({digit.axis, digit.prime});
  unsigned shardedCount = found == sharded.end() ? 0 : found->second;
  if (shardedCount >= program.digitCount(digit.axis, digit.prime))
    return {};

  llvm::SmallVector<unsigned> legal;
  unsigned groupsOfPrime = 0;
  for (auto [index, group] : llvm::enumerate(plan.groups)) {
    if (group.prime != digit.prime)
      continue;
    ++groupsOfPrime;
    // The conflicts hold the axis itself, so this also excludes a group that
    // already holds a digit of it.
    if (llvm::none_of(group.axes, [&](unsigned other) {
          return program.conflict(digit.axis, other);
        }))
      legal.push_back(index);
  }
  if (groupsOfPrime < program.meshDigitCount(digit.prime))
    legal.push_back(plan.groups.size());
  return legal;
}

llvm::SmallVector<std::pair<Digit, llvm::SmallVector<unsigned>>>
addable(const DigitProgram &program, const Plan &plan) {
  llvm::SmallVector<std::pair<Digit, llvm::SmallVector<unsigned>>> found;
  for (auto [index, axis] : llvm::enumerate(program.axes)) {
    llvm::SmallVector<uint64_t> primes(axis.primes);
    llvm::sort(primes);
    primes.erase(llvm::unique(primes), primes.end());
    for (uint64_t prime : primes) {
      Digit digit{static_cast<unsigned>(index), prime};
      llvm::SmallVector<unsigned> groups = legalGroups(program, plan, digit);
      if (!groups.empty())
        found.emplace_back(digit, std::move(groups));
    }
  }
  return found;
}

llvm::SmallVector<ShardedDigit> shardedDigits(const Plan &plan) {
  llvm::SmallVector<ShardedDigit> sharded;
  for (auto [index, group] : llvm::enumerate(plan.groups))
    for (unsigned axis : group.axes)
      sharded.push_back({axis, static_cast<unsigned>(index)});
  return sharded;
}

Plan add(const DigitProgram &program, const Plan &plan, Digit digit,
         unsigned group) {
  assert(llvm::is_contained(legalGroups(program, plan, digit), group) &&
         "the digit may join the group");
  Plan added = plan;
  if (group == added.groups.size()) {
    added.groups.emplace_back(digit.prime,
                              llvm::ArrayRef<unsigned>{digit.axis});
    return added;
  }
  Group &target = added.groups[group];
  llvm::SmallVector<unsigned> axes(target.axes);
  axes.push_back(digit.axis);
  target = Group(target.prime, axes);
  return added;
}

Plan drop(const Plan &plan, llvm::ArrayRef<ShardedDigit> digits) {
  Plan dropped = plan;
  for (ShardedDigit digit : digits) {
    assert(digit.group < dropped.groups.size() &&
           llvm::is_contained(dropped.groups[digit.group].axes, digit.axis) &&
           "each dropped digit is sharded, and dropped once");
    llvm::erase(dropped.groups[digit.group].axes, digit.axis);
  }
  llvm::erase_if(dropped.groups,
                 [](const Group &group) { return group.axes.empty(); });
  return dropped;
}

Binding firstFitBinding(const DigitProgram &program, const Plan &plan) {
  assert(!legality(program, plan) && "the plan is legal");
  // Visiting the groups in id order makes the binding a function of the id,
  // independent of the order the plan lists its groups in.
  llvm::SmallVector<unsigned> order =
      llvm::to_vector(llvm::seq<unsigned>(0, plan.groups.size()));
  llvm::sort(order, [&](unsigned lhs, unsigned rhs) {
    return std::tie(plan.groups[lhs], lhs) < std::tie(plan.groups[rhs], rhs);
  });

  llvm::SmallVector<bool> used(program.meshDigits.size(), false);
  Binding binding(plan.groups.size());
  for (unsigned group : order) {
    // Legality allows no more groups of a prime than mesh digits of it, so a
    // free one is always found.
    unsigned meshDigit = 0;
    while (used[meshDigit] ||
           program.meshDigits[meshDigit].prime != plan.groups[group].prime)
      ++meshDigit;
    used[meshDigit] = true;
    binding[group] = meshDigit;
  }
  return canonicalBinding(program, plan, binding);
}

LeafFactors::LeafFactors(ModuleOp moduleOp, const DigitProgram &program)
    : builder(moduleOp.getContext()), loc(moduleOp.getLoc()) {
  // DigitProgram::build found the unique physical mesh, so this succeeds.
  llvm::SmallVector<SharedOpRef<axis::AxisFactorOp>> physicalFactors =
      *findAllPhysicalAxes(moduleOp, builder, loc);
  for (const MeshDigit &digit : program.meshDigits) {
    TypedValue<axis::AxisFactorType> physicalFactor =
        sharedOpRefToUniqueValue<TypedValue<axis::AxisFactorType>>(
            physicalFactors[digit.physicalAxis]);
    meshDigitFactors.push_back(
        sharedOpRefFromValue<TypedValue<axis::AxisFactorType>,
                             axis::AxisFactorOp>(axis::createSubfactor(
            physicalFactor, digit.prime, digit.stride, builder, loc)));
  }
}

TypedValue<axis::AxisFactorType>
LeafFactors::meshDigitFactor(unsigned meshDigit) const {
  return sharedOpRefToUniqueValue<TypedValue<axis::AxisFactorType>>(
      meshDigitFactors[meshDigit]);
}

std::optional<unsigned> LeafFactors::meshDigitOf(Value factor) const {
  for (unsigned meshDigit = 0; meshDigit < meshDigitFactors.size(); ++meshDigit)
    if (meshDigitFactor(meshDigit) == factor)
      return meshDigit;
  return std::nullopt;
}

TypedValue<axis::AxisFactorType>
LeafFactors::deviceLocalFactor(unsigned axis, uint64_t extent) {
  SharedOpRef<axis::AxisFactorOp> &factor = deviceLocalFactors[{axis, extent}];
  if (!factor) {
    DeviceLocalFactor local = makeDeviceLocalFactor(builder, loc, extent);
    deviceLocalAxes.push_back(local.axis);
    factor = local.factor;
  }
  return sharedOpRefToUniqueValue<TypedValue<axis::AxisFactorType>>(factor);
}

AxisDecisions leafBindingsOf(const DigitProgram &program, const Plan &plan,
                             llvm::ArrayRef<unsigned> binding,
                             LeafFactors &factors) {
  assert(!legality(program, plan) && "the plan is legal");
  assert(isValidBinding(program, plan, binding) &&
         "each group is bound to a distinct mesh digit of its prime");
  llvm::SmallVector<llvm::SmallVector<unsigned>> boundDigits(
      program.axes.size());
  for (auto [group, meshDigit] : llvm::zip_equal(plan.groups, binding))
    for (unsigned axis : group.axes)
      boundDigits[axis].push_back(meshDigit);

  AxisDecisions decisions;
  for (auto [index, logicalAxis] : llvm::enumerate(program.axes)) {
    auto &[value, decided] = decisions.emplace_back();
    value = logicalAxis.value;
    llvm::sort(boundDigits[index]);
    uint64_t remaining = axis::getAxisExtent(
        cast<TypedValue<axis::AxisTypeInterface>>(logicalAxis.value));
    for (unsigned meshDigit : boundDigits[index]) {
      decided.push_back(factors.meshDigitFactor(meshDigit));
      remaining /= program.meshDigits[meshDigit].prime;
    }
    if (remaining > 1 || decided.empty())
      decided.push_back(factors.deviceLocalFactor(index, remaining));
  }
  return decisions;
}

LeafBindings leafBindingsView(const AxisDecisions &decisions) {
  LeafBindings view;
  for (const auto &[axis, factors] : decisions)
    view[axis] = factors;
  return view;
}

} // namespace mlir::enzyme::distributed::lns
