#include "src/enzyme_ad/jax/Passes/Distributed/LnsMemory.h"

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/ComputeCost.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LogicalAxisOverlap.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <map>
#include <set>
#include <tuple>
#include <utility>

namespace mlir::enzyme::distributed::lns {

// What a plan shards of each logical axis: the product of the primes of the
// groups holding a digit of it, and those groups' indices, rising.
struct AxisShards {
  llvm::SmallVector<uint64_t> divisor;
  llvm::SmallVector<llvm::SmallVector<unsigned>> groups;
};

namespace {

using Step = ProgramOrder::Step;

AxisShards shardsOf(const Plan &plan, size_t axes) {
  AxisShards shards;
  shards.divisor.assign(axes, 1);
  shards.groups.resize(axes);
  for (auto [index, group] : llvm::enumerate(plan.groups))
    for (unsigned axis : group.axes) {
      shards.divisor[axis] *= group.prime;
      shards.groups[axis].push_back(index);
    }
  return shards;
}

double tileOf(double bytes, llvm::ArrayRef<unsigned> axes,
              const AxisShards &shards) {
  double divisor = 1;
  for (unsigned axis : axes)
    divisor *= shards.divisor[axis];
  return bytes / divisor;
}

// Reads the IR the account is built from.
class AccountBuilder {
public:
  AccountBuilder(const ProgramOrder &order, const DigitProgram &program)
      : order(order) {
    for (auto [index, axis] : llvm::enumerate(program.axes))
      indexOf[axis.value] = index;
  }

  // A tensor's factors as the IR declares them: per dimension, the factors of
  // its factor groups major-first; the logical axes among them, sorted; and
  // the extents of the physical factors it already fixes (a frozen boundary's
  // layout), which divide its tile under every plan.
  struct Layout {
    llvm::SmallVector<llvm::SmallVector<MemoryAccount::Factor>> dimensions;
    llvm::SmallVector<unsigned> axes;
    double physicalExtent = 1;
    // Every factor's extent: a local tensor's elements times this are its
    // global elements.
    double factorExtent = 1;
  };
  FailureOr<Layout> layoutOf(const distributed::Binding &binding) {
    Layout layout;
    for (const llvm::SmallVector<Value> &groups : binding) {
      llvm::SmallVector<MemoryAccount::Factor> &dimension =
          layout.dimensions.emplace_back();
      for (Value group : groups) {
        // stepAxes and the earlier passes read every factor group's factors
        // this way.
        FailureOr<llvm::SmallVector<TypedValue<axis::AxisFactorType>>> factors =
            axis::getProductProvenanceFactors(
                cast<TypedValue<axis::FactorGroupType>>(group));
        assert(succeeded(factors) && "a factor group lists its factors");
        for (TypedValue<axis::AxisFactorType> factor : *factors) {
          int64_t extent = axis::getFactorExtent(factor);
          layout.factorExtent *= extent;
          auto provenance = axis::getFactorProvenanceAxis(factor);
          if (succeeded(provenance))
            if (auto logical = dyn_cast<TypedValue<LogicalMeshAxisType>>(
                    Value(*provenance))) {
              unsigned index = indexOf.at(logical);
              dimension.push_back(
                  {MemoryAccount::Factor::Kind::Logical, index});
              layout.axes.push_back(index);
              continue;
            }
          if (extent == 1)
            continue;
          FailureOr<SlotFactor> read = readFactor(factor);
          if (failed(read))
            return failure();
          if (read->kind == SlotFactor::Kind::Physical) {
            layout.physicalExtent *= extent;
            dimension.push_back({MemoryAccount::Factor::Kind::Physical,
                                 static_cast<unsigned>(read->axis),
                                 read->stride, extent});
          } else if (read->kind == SlotFactor::Kind::DeviceLocal) {
            dimension.push_back(
                {MemoryAccount::Factor::Kind::DeviceLocal, 0, 1, extent});
          }
        }
      }
    }
    llvm::sort(layout.axes);
    assert(std::adjacent_find(layout.axes.begin(), layout.axes.end()) ==
               layout.axes.end() &&
           "a tensor reads each logical axis once");
    return layout;
  }

  // The layout of a tensor `sharding` partitions over `slots`.
  FailureOr<Layout> layoutOf(IndexedTensorShardingAttr sharding,
                             ValueRange slots) {
    distributed::Binding binding;
    for (DenseI64ArrayAttr dimension : sharding.getDimPartitioningAxes()) {
      llvm::SmallVector<Value> &groups = binding.emplace_back();
      for (int64_t slot : dimension.asArrayRef())
        groups.push_back(slots[slot]);
    }
    return layoutOf(binding);
  }

  // The points reading result `result` of step `step`, directly or through
  // edges, rising. A reader edge counts as reading wherever its own output is
  // read, since it may alias the result.
  llvm::SmallVector<unsigned> readingPoints(unsigned step, unsigned result) {
    llvm::SmallVector<unsigned> points;
    for (unsigned reader : readers.lookup({step, result})) {
      if (order.steps[reader].kind == Step::Kind::Edge)
        llvm::append_range(points, readingPoints(reader, 0));
      else
        points.push_back(pointOf.at(reader));
    }
    llvm::sort(points);
    points.erase(std::unique(points.begin(), points.end()), points.end());
    return points;
  }

  // The first point after step `step`; the `end` step comes after every edge.
  unsigned pointAfter(unsigned step) const {
    while (order.steps[step].kind == Step::Kind::Edge)
      ++step;
    return pointOf.at(step);
  }

  const ProgramOrder &order;
  llvm::DenseMap<Value, unsigned> indexOf;
  // Kernel and `end` steps to their points.
  llvm::DenseMap<unsigned, unsigned> pointOf;
  // (step, result) to the steps reading it, each once.
  llvm::DenseMap<std::pair<unsigned, unsigned>, llvm::SmallVector<unsigned>>
      readers;
};

// The bytes of a value of `type`, 0 for a value that is not a tensor (a
// token), as SectionSchedule counts it. Main's logical axis analysis refuses
// dynamic shapes, so every tensor here is static.
double bytesOf(Type type) {
  assert((!isa<TensorType>(type) || cast<TensorType>(type).hasStaticShape()) &&
         "the program's tensors have static shapes");
  return staticTensorBytes(type).value_or(0);
}

// The argument of `main` that `value`, an operand in main's body, reads past
// casts and anchors; none for a value no argument holds, such as a constant.
std::optional<unsigned> mainArgumentOf(Value value, Block &mainBody) {
  while (Operation *definition = value.getDefiningOp()) {
    if (auto toLocal = dyn_cast<DistributedCastGlobalToLocalOp>(definition))
      value = toLocal.getInput();
    else if (auto anchor = dyn_cast<AnchorPartitioningOp>(definition))
      value = anchor.getInput();
    else
      return std::nullopt;
  }
  auto argument = cast<BlockArgument>(value);
  assert(argument.getOwner() == &mainBody &&
         "a kernel of main reads main's arguments");
  return argument.getArgNumber();
}

} // namespace

FailureOr<MemoryAccount> MemoryAccount::build(ModuleOp module,
                                              const ProgramOrder &order,
                                              const DigitProgram &program,
                                              llvm::ArrayRef<StepAxes> axes) {
  MemoryAccount account;
  for (const LogicalAxis &axis : program.axes)
    account.axisPrimes.push_back(axis.primes);

  AccountBuilder builder(order, program);
  for (auto [index, step] : llvm::enumerate(order.steps)) {
    if (step.kind != Step::Kind::Edge) {
      builder.pointOf[index] = account.pointSteps.size();
      account.pointSteps.push_back(index);
    }
    for (const Producer &input : step.inputs)
      if (input.step)
        builder.readers[{*input.step, input.result}].push_back(index);
  }
  unsigned end = account.pointSteps.size() - 1;

  // Main's arguments, held throughout.
  auto main = module.lookupSymbol<DistributedFunctionOp>(kEntryFunctionName);
  Block &mainBody = main.getBody().front();
  for (BlockArgument argument : mainBody.getArguments()) {
    FailureOr<AccountBuilder::Layout> layout = builder.layoutOf(
        main.getArgumentShardings().getShardings()[argument.getArgNumber()],
        main.getPartitioningAxes());
    if (failed(layout))
      return failure();
    account.tensors.push_back(
        {bytesOf(argument.getType()) / layout->physicalExtent,
         std::move(layout->axes), 0, end});
  }

  // Each kernel's results, then the reads of its operands, in order: a
  // kernel reads only earlier steps.
  llvm::DenseMap<std::pair<unsigned, unsigned>, unsigned> resultTensor;
  llvm::DenseMap<unsigned, unsigned> edgeCopy;
  for (auto [index, step] : llvm::enumerate(order.steps)) {
    if (step.kind == Step::Kind::Edge) {
      auto collective = cast<DistributedCollectiveOp>(step.op);
      FailureOr<std::pair<distributed::Binding, distributed::Binding>>
          bindings = getCollectiveBindings(collective);
      if (failed(bindings))
        return failure();
      FailureOr<AccountBuilder::Layout> input =
          builder.layoutOf(bindings->first);
      FailureOr<AccountBuilder::Layout> output =
          builder.layoutOf(bindings->second);
      if (failed(input) || failed(output))
        return failure();
      edgeCopy[index] = account.copies.size();
      account.copies.push_back(
          {static_cast<unsigned>(index),
           step.part,
           bytesOf(collective.getOutputType()) * output->factorExtent /
               output->physicalExtent,
           std::move(output->axes),
           std::move(input->dimensions),
           std::move(output->dimensions),
           axes[index].reduced,
           builder.pointAfter(index),
           -1,
           {}});
      continue;
    }
    if (step.kind != Step::Kind::Kernel)
      continue;
    auto kernel = cast<DistributedKernelOp>(step.op);
    unsigned point = builder.pointOf.at(index);
    KernelReads reads{static_cast<unsigned>(index), {}, {}};
    for (auto [operand, producer] : llvm::enumerate(step.operandInputs)) {
      const Producer &input = step.inputs[producer];
      std::optional<Source> source;
      if (input.step && order.steps[*input.step].kind == Step::Kind::Edge) {
        source = Source{Source::Kind::Copy, edgeCopy.at(*input.step)};
      } else if (input.step) {
        source = Source{Source::Kind::Tensor,
                        resultTensor.at({*input.step, input.result})};
      } else if (step.call == 0) {
        if (std::optional<unsigned> argument =
                mainArgumentOf(kernel.getArguments()[operand], mainBody))
          source = Source{Source::Kind::Tensor, *argument};
      }
      reads.operands.push_back(source);
    }
    Operation *yield = kernel.getBody().front().getTerminator();
    for (auto [result, value] : llvm::enumerate(yield->getOperands())) {
      FailureOr<AccountBuilder::Layout> layout =
          builder.layoutOf(kernel.getOutputShardings().getShardings()[result],
                           kernel.getPartitioningAxes());
      if (failed(layout))
        return failure();
      llvm::SmallVector<unsigned> points = builder.readingPoints(index, result);
      unsigned last = points.empty() ? point : std::max(point, points.back());
      resultTensor[{static_cast<unsigned>(index),
                    static_cast<unsigned>(result)}] = account.tensors.size();
      reads.results.push_back(account.tensors.size());
      account.tensors.push_back(
          {bytesOf(value.getType()) / layout->physicalExtent,
           std::move(layout->axes), point, last});
    }
    account.kernelReads.push_back(std::move(reads));
  }
  // The axes edges read, and the pairs they relate within a dimension.
  account.edgeAxes.assign(program.axes.size(), false);
  std::set<std::pair<unsigned, unsigned>> pairs;
  for (const Copy &copy : account.copies)
    for (auto [input, output] : llvm::zip_equal(copy.input, copy.output))
      for (const Factor &in : input) {
        if (in.kind != Factor::Kind::Logical)
          continue;
        account.edgeAxes[in.index] = true;
        for (const Factor &out : output) {
          if (out.kind != Factor::Kind::Logical)
            continue;
          account.edgeAxes[out.index] = true;
          if (in.index != out.index)
            pairs.insert(std::minmax(in.index, out.index));
        }
      }
  account.relatedPairs.assign(pairs.begin(), pairs.end());
  // Each copy's readers, which all come after its edge.
  for (auto [index, copy] : llvm::enumerate(account.copies))
    for (unsigned reader : builder.readers.lookup({copy.step, 0})) {
      if (order.steps[reader].kind == Step::Kind::Edge) {
        // heldCopies walks the copies in reverse, relying on this order.
        assert(edgeCopy.at(reader) > index &&
               "a reading edge's copy follows the copy it reads");
        copy.edgeReaders.push_back(edgeCopy.at(reader));
      } else
        copy.lastReader =
            std::max(copy.lastReader, int(builder.pointOf.at(reader)));
    }
  return account;
}

double MemoryAccount::tile(const Plan &plan, double bytes,
                           llvm::ArrayRef<unsigned> axes) const {
  return tileOf(bytes, axes, shardsOf(plan, axisPrimes.size()));
}

namespace {

// A mesh digit run a dimension reads under a plan: the groups of a sharded
// logical axis, or a physical factor the IR fixes, with the product of the
// extents of the dimension's factors major to and including it. The dimension's
// size is the same on both sides of an edge, so equal products place the run's
// digits at equal strides.
struct HeldRun {
  const llvm::SmallVector<unsigned> *groups = nullptr;
  const MemoryAccount::Factor *physical = nullptr;
  uint64_t major = 1;

  bool operator==(const HeldRun &other) const {
    if (major != other.major || bool(groups) != bool(other.groups))
      return false;
    if (groups)
      return *groups == *other.groups;
    return physical->physicalAxis() == other.physical->physicalAxis() &&
           physical->stride == other.physical->stride &&
           physical->extent == other.physical->extent;
  }
};

llvm::SmallVector<HeldRun>
readDimension(llvm::ArrayRef<MemoryAccount::Factor> factors,
              const AxisShards &shards,
              llvm::ArrayRef<llvm::SmallVector<uint64_t>> axisPrimes) {
  llvm::SmallVector<HeldRun> read;
  uint64_t major = 1;
  for (const MemoryAccount::Factor &factor : factors) {
    switch (factor.kind) {
    case MemoryAccount::Factor::Kind::DeviceLocal:
      major *= factor.extent;
      break;
    case MemoryAccount::Factor::Kind::Physical:
      major *= factor.extent;
      read.push_back({nullptr, &factor, major});
      break;
    case MemoryAccount::Factor::Kind::Logical: {
      if (!shards.groups[factor.index].empty())
        read.push_back({&shards.groups[factor.index], nullptr,
                        major * shards.divisor[factor.index]});
      for (uint64_t prime : axisPrimes[factor.index])
        major *= prime;
      break;
    }
    }
  }
  return read;
}

bool copyHeldUnder(const MemoryAccount::Copy &copy, const AxisShards &shards,
                   llvm::ArrayRef<llvm::SmallVector<uint64_t>> axisPrimes) {
  if (llvm::any_of(copy.reduced,
                   [&](unsigned axis) { return shards.divisor[axis] > 1; }))
    return true;
  assert(copy.input.size() == copy.output.size() &&
         "an edge keeps its tensor's rank");
  for (auto [input, output] : llvm::zip_equal(copy.input, copy.output)) {
    if (readDimension(input, shards, axisPrimes) !=
        readDimension(output, shards, axisPrimes))
      return true;
  }
  return false;
}

} // namespace

bool MemoryAccount::copyHeld(const Plan &plan, const Copy &copy) const {
  return copyHeldUnder(copy, shardsOf(plan, axisPrimes.size()), axisPrimes);
}

llvm::SmallVector<std::optional<std::pair<unsigned, unsigned>>>
MemoryAccount::heldCopies(const Plan &plan) const {
  return heldCopiesUnder(shardsOf(plan, axisPrimes.size()));
}

llvm::SmallVector<std::optional<std::pair<unsigned, unsigned>>>
MemoryAccount::heldCopiesUnder(const AxisShards &shards) const {
  // Readers come after the edges they read, so a reverse walk knows each
  // reading edge's last use first. A reading edge that moves data ends the use
  // at the first point after it (the transfer may still be in flight). One that
  // moves none aliases the copy, so the use lasts to its own last use.
  llvm::SmallVector<bool> moves(copies.size());
  llvm::SmallVector<int> lastUse(copies.size());
  for (size_t index = copies.size(); index-- > 0;) {
    const Copy &copy = copies[index];
    moves[index] = copyHeldUnder(copy, shards, axisPrimes);
    int last = copy.lastReader;
    for (unsigned reader : copy.edgeReaders)
      last = std::max(last, moves[reader] ? int(copies[reader].first)
                                          : lastUse[reader]);
    lastUse[index] = last;
  }
  llvm::SmallVector<std::optional<std::pair<unsigned, unsigned>>> ranges;
  for (auto [index, copy] : llvm::enumerate(copies)) {
    if (moves[index] && lastUse[index] >= int(copy.first))
      ranges.push_back(std::make_pair(copy.first, unsigned(lastUse[index])));
    else
      ranges.push_back(std::nullopt);
  }
  return ranges;
}

llvm::SmallVector<double> MemoryAccount::held(const Plan &plan) const {
  return heldUnder(shardsOf(plan, axisPrimes.size()));
}

uint64_t MemoryAccount::violationAfter(const Plan &plan,
                                       llvm::ArrayRef<MemoryAdd> adds,
                                       uint64_t capacity) const {
  AxisShards shards = shardsOf(plan, axisPrimes.size());
  for (const MemoryAdd &add : adds) {
    shards.divisor[add.digit.axis] *= add.digit.prime;
    llvm::SmallVector<unsigned> &groups = shards.groups[add.digit.axis];
    groups.insert(llvm::upper_bound(groups, add.group), add.group);
  }
  return memoryViolation(heldUnder(shards), capacity);
}

llvm::SmallVector<double>
MemoryAccount::heldUnder(const AxisShards &shards) const {
  // Interval adds as a difference array, then a prefix sum.
  llvm::SmallVector<double> held(pointSteps.size() + 1, 0);
  for (const Tensor &tensor : tensors) {
    double tile = tileOf(tensor.bytes, tensor.axes, shards);
    held[tensor.first] += tile;
    held[tensor.last + 1] -= tile;
  }
  for (auto [copy, range] : llvm::zip_equal(copies, heldCopiesUnder(shards))) {
    if (!range)
      continue;
    double tile = tileOf(copy.bytes, copy.axes, shards);
    held[range->first] += tile;
    held[range->second + 1] -= tile;
  }
  for (size_t point = 1; point < held.size(); ++point)
    held[point] += held[point - 1];
  held.pop_back();
  return held;
}

uint64_t memoryOverflow(llvm::ArrayRef<double> held, uint64_t capacity) {
  double most = held.empty() ? 0 : *llvm::max_element(held);
  return most > capacity ? std::ceil(most - capacity) : 0;
}

uint64_t memoryViolation(llvm::ArrayRef<double> held, uint64_t capacity) {
  double excess = 0;
  for (double bytes : held)
    if (bytes > capacity)
      excess += bytes - capacity;
  return std::ceil(excess);
}

namespace {

// A completion candidate: its adds and their relief.
struct Candidate {
  llvm::SmallVector<MemoryAdd, 2> adds;
  uint64_t relief;
};

// The order ties fall back to: the adds' (axis, prime, group), rising.
bool addsBefore(llvm::ArrayRef<MemoryAdd> a, llvm::ArrayRef<MemoryAdd> b) {
  auto key = [](const MemoryAdd &add) {
    return std::make_tuple(add.digit.axis, add.digit.prime, add.group);
  };
  return std::lexicographical_compare(
      a.begin(), a.end(), b.begin(), b.end(),
      [&](const MemoryAdd &x, const MemoryAdd &y) { return key(x) < key(y); });
}

// The candidates of `plan` (see complete) with positive relief from `now`.
std::vector<Candidate> relievingCandidates(const MemoryAccount &account,
                                           const DigitProgram &program,
                                           const Plan &plan, uint64_t now,
                                           uint64_t capacity) {
  std::vector<Candidate> found;
  auto consider = [&](llvm::SmallVector<MemoryAdd, 2> adds,
                      std::optional<uint64_t> &after) {
    if (!after)
      after = account.violationAfter(plan, adds, capacity);
    if (*after < now)
      found.push_back({std::move(adds), now - *after});
  };
  for (const auto &[digit, groups] : addable(program, plan)) {
    // Every group gives an axis no edge reads the same violation.
    std::optional<uint64_t> shared;
    for (unsigned group : groups) {
      std::optional<uint64_t> after =
          account.readByEdge(digit.axis) ? std::nullopt : shared;
      consider({{digit, group}}, after);
      shared = after;
    }
  }
  for (auto [first, second] : account.getRelatedPairs()) {
    if (program.conflict(first, second))
      continue;
    llvm::SmallVector<uint64_t> primes(program.axes[first].primes);
    llvm::sort(primes);
    primes.erase(std::unique(primes.begin(), primes.end()), primes.end());
    for (uint64_t prime : primes) {
      if (!llvm::is_contained(program.axes[second].primes, prime))
        continue;
      llvm::SmallVector<unsigned> secondGroups =
          legalGroups(program, plan, {second, prime});
      for (unsigned group : legalGroups(program, plan, {first, prime})) {
        if (!llvm::is_contained(secondGroups, group))
          continue;
        std::optional<uint64_t> after;
        consider({{{first, prime}, group}, {{second, prime}, group}}, after);
      }
    }
  }
  return found;
}

} // namespace

FailureOr<Completion> complete(const MemoryAccount &account,
                               const DigitProgram &program, Plan draft,
                               uint64_t capacity, TiedGains gains) {
  Completion completion{std::move(draft), {}, false};
  Plan &plan = completion.plan;
  while (true) {
    uint64_t now = memoryViolation(account.held(plan), capacity);
    if (now == 0) {
      completion.fits = true;
      return completion;
    }
    std::vector<Candidate> found =
        relievingCandidates(account, program, plan, now, capacity);
    if (found.empty())
      return completion;
    uint64_t most = 0;
    for (const Candidate &candidate : found)
      most = std::max(most, candidate.relief);
    std::vector<Candidate> tied;
    for (Candidate &candidate : found)
      if (double(candidate.relief) >= double(most) * (1 - 1e-6))
        tied.push_back(std::move(candidate));
    llvm::stable_sort(tied, [](const Candidate &a, const Candidate &b) {
      return addsBefore(a.adds, b.adds);
    });
    if (tied.size() > 1) {
      llvm::SmallVector<llvm::SmallVector<MemoryAdd, 2>> tiedAdds;
      for (const Candidate &candidate : tied)
        tiedAdds.push_back(candidate.adds);
      FailureOr<llvm::SmallVector<double>> tiedGains = gains(plan, tiedAdds);
      if (failed(tiedGains))
        return failure();
      // The first of the highest gain, in the fallback order.
      size_t chosen = 0;
      for (size_t index = 1; index < tied.size(); ++index)
        if ((*tiedGains)[index] > (*tiedGains)[chosen])
          chosen = index;
      std::swap(tied[0], tied[chosen]);
    }
    for (const MemoryAdd &add : tied[0].adds)
      plan = lns::add(program, plan, add.digit, add.group);
    completion.steps.push_back({tied[0].adds, tied[0].relief});
  }
}

namespace {

// Whether the edge `part` moves data between devices: it reduces over a mesh
// digit, or some mesh digit is held on one side only, in another dimension or
// at another stride. Otherwise it only regroups device-local digits.
bool movesData(const CollectivePart &part) {
  const CollectiveLayouts &layouts = part.layouts;
  if (!layouts.reducedDigits.empty())
    return true;
  for (auto [input, output] :
       llvm::zip_equal(layouts.input.layout, layouts.output.layout)) {
    if (bool(input) != bool(output))
      return true;
    if (input && (input->dimension != output->dimension ||
                  getDigitWeight(layouts.input, *input) !=
                      getDigitWeight(layouts.output, *output)))
      return true;
  }
  return false;
}

// Whether some binding may make `copy`'s edge move nothing although the
// account holds its copy under `shards`: it reduces over no sharded axis, and
// each dimension holds a fixed physical factor on some side, which a group may
// be bound onto, or holds the same groups on both sides, whose order and
// strides may then depend on the binding. A dimension holding `A{g0,g1}`
// against `[B{g0}, C{g1}]`, B fully sharded, is an identity only when g0's mesh
// digit is below g1's. There the account over-counts, which memory-check
// accepts.
bool copyMayVanish(const MemoryAccount::Copy &copy, const AxisShards &shards) {
  if (llvm::any_of(copy.reduced,
                   [&](unsigned axis) { return shards.divisor[axis] > 1; }))
    return false;
  auto heldGroups = [&](llvm::ArrayRef<MemoryAccount::Factor> factors,
                        bool &physical) {
    llvm::SmallVector<unsigned> groups;
    for (const MemoryAccount::Factor &factor : factors) {
      if (factor.kind == MemoryAccount::Factor::Kind::Physical)
        physical = true;
      else if (factor.kind == MemoryAccount::Factor::Kind::Logical)
        llvm::append_range(groups, shards.groups[factor.index]);
    }
    llvm::sort(groups);
    return groups;
  };
  for (auto [input, output] : llvm::zip_equal(copy.input, copy.output)) {
    bool physical = false;
    llvm::SmallVector<unsigned> in = heldGroups(input, physical);
    llvm::SmallVector<unsigned> out = heldGroups(output, physical);
    if (!physical && in != out)
      return false;
  }
  return true;
}

} // namespace

llvm::SmallVector<std::string>
describeMemoryMismatch(const MemoryAccount &account, const ProgramOrder &order,
                       const Plan &plan, const LeafPartsView &parts) {
  llvm::SmallVector<std::string> mismatches;
  auto tileOfSource = [&](const MemoryAccount::Source &source) {
    if (source.kind == MemoryAccount::Source::Kind::Copy) {
      const MemoryAccount::Copy &copy = account.getCopies()[source.index];
      return account.tile(plan, copy.bytes, copy.axes);
    }
    const MemoryAccount::Tensor &tensor = account.getTensors()[source.index];
    return account.tile(plan, tensor.bytes, tensor.axes);
  };
  auto compare = [&](unsigned step, llvm::StringRef what, size_t index,
                     double accountTile, const TensorAssignment &assignment,
                     Value value) {
    std::optional<double> bound = staticTensorBytes(getLocalType(
        assignment, cast<RankedTensorType>(value.getType()).getElementType()));
    assert(bound && "the account was built from static tensor types");
    if (std::abs(*bound - accountTile) <= 0.5)
      return;
    std::string text =
        "kernel step " + std::to_string(step) + " " + what.str() + " " +
        std::to_string(index) + ": the account holds " +
        std::to_string(std::llround(accountTile)) + " bytes, its part " +
        std::to_string(std::llround(*bound));
    mismatches.push_back(std::move(text));
  };
  for (const MemoryAccount::KernelReads &reads : account.getKernelReads()) {
    const KernelPart &part =
        *parts.kernels()[order.steps[reads.step].part].part;
    DistributedKernelOp kernel = part.kernel;
    Block &body = kernel.getBody().front();
    for (auto [index, source] : llvm::enumerate(reads.operands))
      if (source)
        compare(reads.step, "operand", index, tileOfSource(*source),
                part.assignment.inputs[index], body.getArgument(index));
    for (auto [index, tensor] : llvm::enumerate(reads.results))
      compare(reads.step, "result", index,
              tileOfSource({MemoryAccount::Source::Kind::Tensor, tensor}),
              part.assignment.outputs[index],
              body.getTerminator()->getOperand(index));
  }
  AxisShards shards = shardsOf(plan, account.getAxisCount());
  for (const MemoryAccount::Copy &copy : account.getCopies()) {
    bool held = account.copyHeld(plan, copy);
    const CollectivePart *part = parts.edges()[copy.edge].part;
    bool moves = part && movesData(*part);
    // An over-count that depends on the binding is the account's upper bound,
    // so it is not reported.
    if (held && !moves && copyMayVanish(copy, shards))
      continue;
    if (held != moves)
      mismatches.push_back(
          "edge step " + std::to_string(copy.step) + ": the account " +
          (held ? "holds" : "holds no") + " copy, its part " +
          (moves ? "moves data between devices" : "moves none"));
  }
  return mismatches;
}

} // namespace mlir::enzyme::distributed::lns
