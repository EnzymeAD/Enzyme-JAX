// distributed-legalize-collective-groups: rewrites an exported per-device
// program's collectives whose groups the mesh's runtime does not run
// (CollectiveCost.h, "Groups the runtime does not run") into chains of
// single-digit collectives the runtime does run. See the pass's description
// in Passes.td.
//
// A collective over a product group of digits D_1 .. D_m, most significant
// first in the order its groups list their members, is the same as one
// collective per digit:
//   - all_reduce: one all_reduce per digit, in any order;
//   - all_gather: one all_gather per digit on the gathered dimension, least
//     significant digit first, so the dimension ends up indexed
//     [D_1, ..., D_m, shard];
//   - reduce_scatter: one reduce_scatter per digit on the scattered
//     dimension, most significant digit first, the reverse;
//   - all_to_all: the split dimension expanded to [D_1, ..., D_m, rest] and
//     one unit dimension per digit inserted before the concat dimension; the
//     all_to_all over D_i splits its block dimension and concatenates into
//     its unit dimension, so a device receives from each member of the group
//     the block that member held at the device's own digits, as the original
//     op delivers it.
// Each step is a footprint over its one digit, so a step whose group the rule
// rejects comes out realized over its enclosing ring, and is emitted by the
// builders the decomposer's lowering uses (CollectivePrimitiveBuilders.h).
//
// A collective_permute that permutes the digits of every device's id, as a
// swap of a core digit with a chip digit does, is one permute per cycle of
// digits. The swapFootprint of a cycle the rule rejects is the exchanges the
// decomposer realizes it as: all-to-alls over one digit each, through a
// scratch split of the payload.
//
// A collective_permute that shifts every device by one along a sequence of
// digits, as a halo exchange does, sends its carries across several rings at
// once. It is sent over runs of those digits in turn, minor first, each run's
// shift a permute the rule runs, so a carry takes one link per run.

#include "src/enzyme_ad/jax/Dialect/Distributed/CollectiveCost.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GatherScatter.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweredCommunication.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/MeshCostMetadata.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/CollectivePrimitiveBuilders.h"
#include "src/enzyme_ad/jax/Passes/Distributed/HloCollectiveDecoding.h"
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"
#include "src/enzyme_ad/jax/Utils.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringMap.h"

#include <set>
#include <string>
#include <vector>

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_LEGALIZECOLLECTIVEGROUPSPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

// The single-digit steps an op's group decomposes into, in emission order,
// or why it can't be rewritten.
struct Chain {
  std::vector<PrimitiveStep> steps;
  std::string reason;
};

StepAtom stepAtomOf(const MeshDigit &digit) {
  return {digit.axis, 0, static_cast<uint64_t>(digit.extent),
          static_cast<uint64_t>(digit.stride)};
}

// `digits` split into digits of prime extent, each a digit of its axis since
// the decoder's digits start and end at prime-digit boundaries.
SmallVector<MeshDigit> primeDigits(ArrayRef<MeshDigit> digits) {
  SmallVector<MeshDigit> primes;
  for (const MeshDigit &digit : digits) {
    int64_t stride = digit.stride, extent = digit.extent;
    for (int64_t factor = 2; extent > 1; ++factor) {
      while (extent % factor == 0) {
        primes.push_back({digit.axis, stride, factor});
        stride *= factor;
        extent /= factor;
      }
    }
  }
  return primes;
}

// The order in which `group` lists the members of the product of its digits,
// most significant first, or none when its listing is no such order: member
// i is the first member plus i's mixed-radix digits, in that order, times the
// digits' device-id strides.
//
// A listing may interleave parts of one decoded digit with other digits (the
// core digit of {0, 1, 8, 9, 2, 3, 10, 11} on a 4-core axis), so the order is
// found over prime digits, and digits it lists next to each other that touch
// on one axis are merged back into one.
std::optional<SmallVector<MeshDigit>>
listingOrder(const DecodedGroup &group, ArrayRef<PhysicalCommAxisType> axes) {
  auto idStride = [&](const MeshDigit &digit) {
    return digit.stride * axes[digit.axis].getIdStride();
  };
  // Found least significant first: the member after the first `period` ones
  // lies one step of the next digit away from the first member.
  SmallVector<MeshDigit> remaining = primeDigits(group.digits), order;
  size_t period = 1;
  while (!remaining.empty()) {
    int64_t offset = group.devices[period] - group.devices.front();
    auto next = llvm::find_if(remaining, [&](const MeshDigit &digit) {
      return idStride(digit) == offset;
    });
    if (next == remaining.end())
      return std::nullopt;
    order.insert(order.begin(), *next);
    period *= next->extent;
    remaining.erase(next);
  }
  SmallVector<int64_t> listed{group.devices.front()};
  for (const MeshDigit &digit : order) {
    SmallVector<int64_t> grown;
    for (int64_t member : listed)
      for (int64_t value = 0; value < digit.extent; ++value)
        grown.push_back(member + value * idStride(digit));
    listed = std::move(grown);
  }
  if (!llvm::equal(listed, group.devices))
    return std::nullopt;
  SmallVector<MeshDigit> merged;
  for (const MeshDigit &digit : order) {
    if (!merged.empty() && merged.back().axis == digit.axis &&
        merged.back().stride == digit.stride * digit.extent) {
      merged.back().stride = digit.stride;
      merged.back().extent *= digit.extent;
      continue;
    }
    merged.push_back(digit);
  }
  return merged;
}

// The digits every group of `decoded` is the product of, most significant
// first in the order the groups list their members, or the reason there are
// none. Every group must list its members in one such order, since the chain
// places them that way; an all-reduce's result does not depend on it.
std::optional<SmallVector<StepAtom>>
commonDigits(const DecodedCommunication &decoded,
             ArrayRef<PhysicalCommAxisType> axes, int64_t deviceCount,
             std::string &reason) {
  const DecodedGroup &first = decoded.groups.front();
  std::set<int64_t> covered;
  std::optional<SmallVector<MeshDigit>> order;
  for (const DecodedGroup &group : decoded.groups) {
    if (!group.regular) {
      reason = "a group is no product of mesh digits";
      return std::nullopt;
    }
    if (group.digits != first.digits) {
      reason = "its groups vary on different digits";
      return std::nullopt;
    }
    if (decoded.kind != "all_reduce") {
      std::optional<SmallVector<MeshDigit>> listed = listingOrder(group, axes);
      if (!listed || (order && *listed != *order)) {
        reason = "its groups do not all list their devices as one product "
                 "of their digits";
        return std::nullopt;
      }
      order = std::move(listed);
    }
    covered.insert(group.devices.begin(), group.devices.end());
  }
  if ((int64_t)covered.size() != deviceCount ||
      (int64_t)(decoded.groups.size() * first.devices.size()) != deviceCount) {
    reason = "its groups do not hold every device once";
    return std::nullopt;
  }
  return llvm::map_to_vector(order ? *order : first.digits, stepAtomOf);
}

// Whether the runtime runs every group of `decoded`: each is a single device
// or a product of digits that admitsGroup admits. An op whose groups vary on
// different digits, as a pipeline stage's may, is run when each of them is.
bool runsEveryGroup(const DecodedCommunication &decoded,
                    const MeshCostParams &params) {
  return llvm::all_of(decoded.groups, [&](const DecodedGroup &group) {
    if (group.devices.size() < 2)
      return true;
    if (!group.regular)
      return false;
    SmallVector<StepAtom> atoms = llvm::map_to_vector(group.digits, stepAtomOf);
    return admitsGroup(std::vector<StepAtom>(atoms.begin(), atoms.end()),
                       params);
  });
}

// Why a step over `digit` can't be run: its group is rejected and no ring
// the runtime runs encloses it, as on a Line axis.
std::string noEnclosingRing(const StepAtom &digit) {
  return "no ring the runtime runs encloses its digit (axis " +
         std::to_string(digit.axis) + ", stride " +
         std::to_string(digit.stride) + ", extent " +
         std::to_string(digit.extent) + ")";
}

// The chain for `op`, of `kind`, over `digits` (most significant first), with
// `payload` per-device bytes moving into it.
Chain planChain(Operation *op, StringRef kind, ArrayRef<StepAtom> digits,
                int64_t payload, const MeshCostParams &params) {
  Chain chain;
  SmallVector<StepAtom> order(digits);
  if (kind == "all_gather")
    std::reverse(order.begin(), order.end());
  for (const StepAtom &digit : order) {
    std::vector<StepAtom> atoms{digit};
    PrimitiveStep step;
    if (kind == "all_reduce")
      step = allReduceFootprint(atoms, payload, params);
    else if (kind == "reduce_scatter")
      step = reduceScatterFootprint(atoms, payload, params);
    else if (kind == "all_gather")
      step = allGatherFootprint(atoms, payload, params);
    else
      step = allToAllFootprint(atoms, payload, params);
    payload = step.payloadOut;
    // A step on a Line axis, or on a ring the rule does not run, has no
    // enclosing collective to carry it.
    if (step.realization == Realization::Direct &&
        !admitsGroup(atoms, params)) {
      chain.reason = noEnclosingRing(digit);
      return chain;
    }
    chain.steps.push_back(std::move(step));
  }

  // Slots no device fills hold the reduction's identity.
  bool fillsSlots = llvm::any_of(chain.steps, [](const PrimitiveStep &step) {
    return step.realization == Realization::EnclosingSlots;
  });
  if (fillsSlots && (kind == "all_reduce" || kind == "reduce_scatter")) {
    Region &body = op->getRegion(0);
    stablehlo::ReduceOpKind reduction =
        stablehlo::classifyReduceBlockKind(body.front());
    if (reduction == stablehlo::ReduceOpKind::Unknown ||
        !hasReductionIdentity(op->getOperandTypes(), reduction)) {
      chain.reason = "its reduction has no identity to fill the enclosing "
                     "ring's other slots";
      chain.steps.clear();
    }
  }
  return chain;
}

// `operand`'s part of `op` as `chain`'s collectives.
Value buildChain(OpBuilder &builder, Operation *op, Value operand,
                 Type resultType, const Chain &chain,
                 ArrayRef<PhysicalCommAxisType> axes) {
  Location loc = op->getLoc();
  Value current = operand;
  if (auto allReduce = dyn_cast<stablehlo::AllReduceOp>(op)) {
    for (const PrimitiveStep &step : chain.steps)
      current = buildAllReduceStep(builder, loc, current, step, axes,
                                   allReduce.getComputation());
    return current;
  }
  if (auto scatter = dyn_cast<stablehlo::ReduceScatterOp>(op)) {
    for (const PrimitiveStep &step : chain.steps)
      current = buildReduceScatterStep(builder, loc, current, step,
                                       scatter.getScatterDimension(), axes,
                                       scatter.getComputation());
    return current;
  }
  if (auto gather = dyn_cast<stablehlo::AllGatherOp>(op)) {
    for (const PrimitiveStep &step : chain.steps)
      current = buildAllGatherStep(builder, loc, current, step,
                                   gather.getAllGatherDim(), axes);
    return current;
  }

  // all_to_all on the digit shape of the file comment: the split dimension
  // as [D_1, ..., D_m, rest] and, when the concat dimension is another one,
  // m unit dimensions before it. Step i splits and concatenates its own
  // digit's dimension (the same one when split and concat coincide).
  auto allToAll = cast<stablehlo::AllToAllOp>(op);
  int64_t splitDimension = allToAll.getSplitDimension();
  int64_t concatDimension = allToAll.getConcatDimension();
  ArrayRef<int64_t> shape =
      cast<RankedTensorType>(operand.getType()).getShape();
  int64_t groupSize = 1;
  for (const PrimitiveStep &step : chain.steps)
    groupSize *= static_cast<int64_t>(step.atoms.front().extent);
  SmallVector<int64_t> digitShape;
  int64_t splitStart = 0, concatStart = 0;
  for (auto [dimension, size] : llvm::enumerate(shape)) {
    if ((int64_t)dimension == splitDimension) {
      splitStart = digitShape.size();
      for (const PrimitiveStep &step : chain.steps)
        digitShape.push_back(static_cast<int64_t>(step.atoms.front().extent));
      digitShape.push_back(size / groupSize);
    } else if ((int64_t)dimension == concatDimension) {
      concatStart = digitShape.size();
      digitShape.append(chain.steps.size(), 1);
      digitShape.push_back(size);
    } else {
      digitShape.push_back(size);
    }
  }
  if (splitDimension == concatDimension)
    concatStart = splitStart;
  current = reshapeToDigits(builder, loc, operand, digitShape);
  for (auto [index, step] : llvm::enumerate(chain.steps))
    current = buildAllToAllStep(builder, loc, current, step, splitStart + index,
                                concatStart + index, axes);
  return reshapeToDigits(builder, loc, current,
                         cast<RankedTensorType>(resultType).getShape());
}

// A permute as cycles of mesh digits: in each, digit i of the receiving
// device is digit i + 1 of the sending one, the last digit the first's.
using DigitCycle = SmallVector<MeshDigit>;

int64_t idStrideOf(const MeshDigit &digit,
                   ArrayRef<PhysicalCommAxisType> axes) {
  return digit.stride * axes[digit.axis].getIdStride();
}

// Every prime digit of the mesh, by axis and major first within an axis.
SmallVector<MeshDigit> meshPrimeDigits(ArrayRef<PhysicalCommAxisType> axes) {
  SmallVector<MeshDigit> primes;
  for (auto [axis, type] : llvm::enumerate(axes))
    for (auto [extent, stride] :
         llvm::zip_equal(getPrimeFactors(type.getExtent()),
                         getPrimeDigitStrides(type.getExtent())))
      primes.push_back({axis, (int64_t)stride, (int64_t)extent});
  return primes;
}

// Merges `high` into `low` when each digit of `high` lies just above the digit
// at the same place of `low`'s cycle, on its axis: the two cycles are then one
// cycle of the merged digits.
bool mergeParallelCycle(DigitCycle &low, const DigitCycle &high) {
  if (low.size() != high.size())
    return false;
  auto above = [](const MeshDigit &lower, const MeshDigit &upper) {
    return lower.axis == upper.axis &&
           upper.stride == lower.stride * lower.extent;
  };
  size_t size = low.size();
  for (size_t shift = 0; shift < size; ++shift) {
    if (!llvm::all_of(llvm::seq<size_t>(0, size), [&](size_t i) {
          return above(low[i], high[(i + shift) % size]);
        }))
      continue;
    for (size_t i = 0; i < size; ++i)
      low[i].extent *= high[(i + shift) % size].extent;
    return true;
  }
  return false;
}

// The digit cycles of the permute sending device d to targetOf[d], or none
// when it permutes no mesh digits. The cycles are over the mesh's prime
// digits (getPrimeDigitStrides, the cuts the decoder and the scorer place
// digits at), with parallel cycles merged, so a swap of two whole axes is one
// cycle of two digits rather than one per prime factor.
//
// A digit permutation fixes device 0 and sends the device whose one nonzero
// digit is k, at 1, to the device whose one nonzero digit is the digit that
// takes k's value. The assignment read off those devices is then checked on
// every device.
std::optional<SmallVector<DigitCycle>>
digitCycles(ArrayRef<int64_t> targetOf, ArrayRef<PhysicalCommAxisType> axes) {
  if (targetOf.front() != 0)
    return std::nullopt;
  SmallVector<MeshDigit> primes = meshPrimeDigits(axes);
  SmallVector<std::optional<size_t>> source(primes.size());
  for (auto [k, digit] : llvm::enumerate(primes)) {
    int64_t target = targetOf[idStrideOf(digit, axes)];
    std::optional<size_t> taker;
    for (auto [j, candidate] : llvm::enumerate(primes))
      if (idStrideOf(candidate, axes) == target &&
          candidate.extent == digit.extent)
        taker = j;
    if (!taker || source[*taker])
      return std::nullopt;
    source[*taker] = k;
  }
  for (auto [device, target] : llvm::enumerate(targetOf)) {
    int64_t expected = 0;
    for (auto [j, digit] : llvm::enumerate(primes)) {
      const MeshDigit &from = primes[*source[j]];
      int64_t value = ((int64_t)device / idStrideOf(from, axes)) % from.extent;
      expected += value * idStrideOf(digit, axes);
    }
    if (expected != target)
      return std::nullopt;
  }

  SmallVector<DigitCycle> cycles;
  SmallVector<bool> seen(primes.size(), false);
  for (size_t start = 0; start < primes.size(); ++start) {
    if (seen[start] || *source[start] == start)
      continue;
    DigitCycle cycle;
    for (size_t j = start; !seen[j]; j = *source[j]) {
      seen[j] = true;
      cycle.push_back(primes[j]);
    }
    cycles.push_back(std::move(cycle));
  }
  // A merged cycle may merge again with one above it.
  for (bool merged = true; merged;) {
    merged = false;
    for (size_t low = 0; low < cycles.size() && !merged; ++low)
      for (size_t high = 0; high < cycles.size() && !merged; ++high)
        if (low != high && mergeParallelCycle(cycles[low], cycles[high])) {
          cycles.erase(cycles.begin() + high);
          merged = true;
        }
  }
  return cycles;
}

// Whether the runtime runs the permute of `pairs` (source, target, ...): its
// pairs close into cycles, as the runtime sends only around rings, and each
// joins devices the rule allows (admitsPermuteMove).
bool runsPermute(ArrayRef<int64_t> pairs, ArrayRef<PhysicalCommAxisType> axes,
                 const MeshCostParams &params) {
  std::set<int64_t> sources, targets;
  for (size_t index = 0; index < pairs.size(); index += 2) {
    sources.insert(pairs[index]);
    targets.insert(pairs[index + 1]);
    SmallVector<int64_t> from = decodeAxes(pairs[index], axes);
    SmallVector<int64_t> to = decodeAxes(pairs[index + 1], axes);
    std::vector<int64_t> move(axes.size());
    for (size_t axis = 0; axis < axes.size(); ++axis)
      move[axis] = to[axis] - from[axis];
    if (!admitsPermuteMove(move, params))
      return false;
  }
  return sources == targets;
}

// A permute that moves every device by `offset` (1 or -1) along `digits`,
// major first: the device at position p of the digits' mixed-radix number
// sends to the one at p + offset, wrapping around, its other digits
// unchanged. A halo exchange over the digits holding a dimension is one
// (buildShiftPermute).
struct DigitShift {
  SmallVector<MeshDigit> digits;
  int64_t offset;
};

// The shift that the permute sending device d to targetOf[d] is, or none.
// Device 0's orbit, followed forwards for offset 1 and backwards for -1, lists
// the devices at positions 0, 1, ... as a group lists the product of its
// digits, so listingOrder reads the digits off it. The shift is then checked
// on every device.
std::optional<DigitShift> digitShift(ArrayRef<int64_t> targetOf,
                                     ArrayRef<PhysicalCommAxisType> axes) {
  SmallVector<int64_t> sourceOf(targetOf.size());
  for (auto [device, target] : llvm::enumerate(targetOf))
    sourceOf[target] = device;
  for (int64_t offset : {1, -1}) {
    ArrayRef<int64_t> next = offset > 0 ? targetOf : ArrayRef(sourceOf);
    SmallVector<int64_t> orbit{0};
    while (next[orbit.back()] != 0)
      orbit.push_back(next[orbit.back()]);
    // Both directions' orbits hold the same devices, so a failure here holds
    // for both.
    if (orbit.size() < 2)
      return std::nullopt;
    DecodedGroup group = decodeGroup(orbit, axes);
    if (!group.regular)
      return std::nullopt;
    std::optional<SmallVector<MeshDigit>> digits = listingOrder(group, axes);
    if (!digits)
      continue;
    SmallVector<int64_t> pairs = buildShiftPairs(*digits, offset, 0, axes);
    bool matches = true;
    for (size_t index = 0; index < pairs.size(); index += 2)
      matches &= targetOf[pairs[index]] == pairs[index + 1];
    if (matches)
      return DigitShift{std::move(*digits), offset};
  }
  return std::nullopt;
}

// The runs of `shift`'s digits it is sent over in turn, minor run first, each
// given by the index of its major digit, or none when the rule rejects the
// shift over some single digit. A carry out of several digits on different
// rings crosses no single link, so the shift moves one run at a time; each run
// is the longest, grown majorwards, whose own shift the rule runs as one
// permute (a carry from a digit within a chip into a ring digit is one link).
std::optional<SmallVector<size_t>>
shiftRuns(const DigitShift &shift, ArrayRef<PhysicalCommAxisType> axes,
          const MeshCostParams &params, std::string &reason) {
  ArrayRef<MeshDigit> digits = shift.digits;
  auto runs = [&](size_t begin, size_t end) {
    return runsPermute(buildShiftPairs(digits.slice(begin, end - begin),
                                       shift.offset, 0, axes),
                       axes, params);
  };
  SmallVector<size_t> starts;
  for (size_t end = digits.size(); end > 0; end = starts.back()) {
    size_t begin = end - 1;
    if (!runs(begin, end)) {
      const MeshDigit &digit = digits[begin];
      reason = "its shift over the digit (axis " + std::to_string(digit.axis) +
               ", stride " + std::to_string(digit.stride) + ", extent " +
               std::to_string(digit.extent) + ") is no single link";
      return std::nullopt;
    }
    while (begin > 0 && runs(begin - 1, end))
      --begin;
    starts.push_back(begin);
  }
  return starts;
}

// `operand` shifted by `shift`, sent over the runs starting at `runStarts`,
// minor run first (shiftRuns):
//   - the minor run's shift moves every device's value;
//   - each later run's shift moves on only what carried out of the runs
//     before it. That arrived at the devices whose digits there are at their
//     entry value (0 shifting up, the last value shifting down), and only
//     those devices send;
//   - a device keeps the value of the last run that reached it.
Value buildShift(OpBuilder &builder, Location loc, Value operand,
                 const DigitShift &shift, ArrayRef<size_t> runStarts,
                 ArrayRef<PhysicalCommAxisType> axes) {
  ArrayRef<MeshDigit> digits = shift.digits;
  auto entryValue = [&](const MeshDigit &digit) {
    return shift.offset > 0 ? 0 : digit.extent - 1;
  };
  assert(runStarts.size() > 1 && "a shift the rule runs whole is left as is");
  // Only the digits of runs some later run carries out of need decoding.
  size_t firstCarried = runStarts[runStarts.size() - 2];
  SmallVector<Value> coordinates = decodeDeviceCoordinates(
      builder, loc, digits.drop_front(firstCarried), axes);
  auto scalarType = RankedTensorType::get({}, builder.getI64Type());
  // `entered` holds on the devices where every digit of the runs sent so far
  // is at its entry value.
  Value moved = operand, result, entered;
  size_t end = digits.size();
  for (size_t begin : runStarts) {
    SmallVector<int64_t> runPairs = buildShiftPairs(
        digits.slice(begin, end - begin), shift.offset, 0, axes);
    SmallVector<int64_t> pairs;
    for (size_t index = 0; index < runPairs.size(); index += 2) {
      SmallVector<int64_t> source = decodeAxes(runPairs[index], axes);
      if (llvm::all_of(digits.drop_front(end), [&](const MeshDigit &digit) {
            return digitValue(source[digit.axis], digit) == entryValue(digit);
          }))
        pairs.append({runPairs[index], runPairs[index + 1]});
    }
    moved = builder.create<stablehlo::CollectivePermuteOp>(
        loc, moved.getType(), moved, makePairs(builder.getContext(), pairs),
        createUniqueStablehloChannelHandle(builder.getContext()));
    result = result ? Value(builder.create<stablehlo::SelectOp>(loc, entered,
                                                                moved, result))
                    : moved;
    // The last run's digits need no predicate: no run follows it.
    for (size_t index = begin; begin > 0 && index < end; ++index) {
      Value entry = builder.create<stablehlo::ConstantOp>(
          loc,
          DenseIntElementsAttr::get(scalarType, entryValue(digits[index])));
      Value atEntry = builder.create<stablehlo::CompareOp>(
          loc, coordinates[index - firstCarried], entry,
          stablehlo::ComparisonDirection::EQ);
      entered =
          entered
              ? Value(builder.create<stablehlo::AndOp>(loc, entered, atEntry))
              : atEntry;
    }
    end = begin;
  }
  return result;
}

// A rejected permute's plan, or why it can't be rewritten: for a permute of
// digits, its steps, one per digit cycle, each with the sources
// buildPermuteStep reads; for a shift, its runs (shiftRuns).
struct PermuteChain {
  std::vector<PrimitiveStep> steps;
  std::vector<std::vector<size_t>> sources;
  std::optional<DigitShift> shift;
  SmallVector<size_t> shiftRuns;
  std::string reason;
};

// The chain for the permute of `pairs`, with `payload` per-device bytes. A
// cycle the rule runs on its own stays a permute; any other is realized as
// exchanges, each of which must be run, over its digit or the enclosing ring.
PermuteChain planPermute(ArrayRef<int64_t> pairs, int64_t payload,
                         ArrayRef<PhysicalCommAxisType> axes,
                         int64_t deviceCount, const MeshCostParams &params) {
  PermuteChain chain;
  SmallVector<int64_t> targetOf(deviceCount, -1);
  std::set<int64_t> sources, targets;
  for (size_t index = 0; index < pairs.size(); index += 2) {
    targetOf[pairs[index]] = pairs[index + 1];
    sources.insert(pairs[index]);
    targets.insert(pairs[index + 1]);
  }
  if (sources != targets) {
    chain.reason = "its pairs do not close into cycles";
    return chain;
  }
  // A device no pair sends to receives zeros, which no digit permutation
  // delivers.
  if ((int64_t)pairs.size() != 2 * deviceCount) {
    chain.reason = "its pairs do not send to every device";
    return chain;
  }
  std::optional<SmallVector<DigitCycle>> cycles = digitCycles(targetOf, axes);
  if (!cycles) {
    chain.shift = digitShift(targetOf, axes);
    if (!chain.shift) {
      chain.reason = "its pairs neither permute nor shift mesh digits";
      return chain;
    }
    if (std::optional<SmallVector<size_t>> runs =
            shiftRuns(*chain.shift, axes, params, chain.reason))
      chain.shiftRuns = std::move(*runs);
    return chain;
  }
  for (const DigitCycle &cycle : *cycles) {
    std::vector<StepAtom> atoms;
    std::vector<size_t> sources;
    for (auto [i, digit] : llvm::enumerate(cycle)) {
      atoms.push_back(stepAtomOf(digit));
      sources.push_back((i + 1) % cycle.size());
    }
    PrimitiveStep step = swapFootprint(atoms, payload, params, sources);
    for (const PrimitiveStep &part : step.parts) {
      if (part.realization == Realization::Direct &&
          !admitsGroup(part.atoms, params)) {
        chain.reason = noEnclosingRing(part.atoms.front());
        chain.steps.clear();
        return chain;
      }
    }
    chain.steps.push_back(std::move(step));
    chain.sources.push_back(std::move(sources));
  }
  return chain;
}

// Records the channel-carrying ops a builder inserts, so they can be given
// handles that don't collide with the module's own.
struct ChannelRecorder : public OpBuilder::Listener {
  SmallVector<Operation *> inserted;
  void notifyOperationInserted(Operation *op,
                               OpBuilder::InsertPoint previous) override {
    if (op->getAttrOfType<stablehlo::ChannelHandleAttr>("channel_handle"))
      inserted.push_back(op);
  }
};

struct LegalizeCollectiveGroupsPass
    : public impl::LegalizeCollectiveGroupsPassBase<
          LegalizeCollectiveGroupsPass> {
  using LegalizeCollectiveGroupsPassBase::LegalizeCollectiveGroupsPassBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    FailureOr<PhysicalMeshOp> mesh = findUniquePhysicalMesh(module);
    if (failed(mesh))
      return signalPassFailure(); // Diagnostic already emitted.
    MeshCostParams params = meshCostParamsFromPhysicalMesh(*mesh);
    SmallVector<PhysicalCommAxisType> axes = getPhysicalAxes(*mesh);
    int64_t deviceCount = getDenseDeviceCount(axes);

    SmallVector<Operation *> grouped;
    SmallVector<stablehlo::CollectivePermuteOp> permutes;
    int64_t largestHandle = 0;
    module.walk([&](Operation *op) {
      if (auto handle =
              op->getAttrOfType<stablehlo::ChannelHandleAttr>("channel_handle"))
        largestHandle = std::max(largestHandle, handle.getHandle());
      if (isa<stablehlo::AllReduceOp, stablehlo::AllGatherOp,
              stablehlo::ReduceScatterOp, stablehlo::AllToAllOp>(op))
        grouped.push_back(op);
      else if (auto permute = dyn_cast<stablehlo::CollectivePermuteOp>(op))
        permutes.push_back(permute);
    });

    int64_t rewritten = 0, left = 0;
    ChannelRecorder recorder;
    OpBuilder builder(&getContext(), &recorder);
    // Replaces `op` with what `build` emits for each operand, giving the new
    // collectives fresh handles above every existing one, of the op's own
    // channel type: the builders' handles come from a process-wide counter
    // that knows nothing of this module.
    auto replace =
        [&](Operation *op,
            function_ref<Value(Value operand, Type resultType)> build) {
          builder.setInsertionPoint(op);
          for (auto [operand, result] :
               llvm::zip_equal(op->getOperands(), op->getResults()))
            result.replaceAllUsesWith(build(operand, result.getType()));
          auto channel =
              op->getAttrOfType<stablehlo::ChannelHandleAttr>("channel_handle");
          for (Operation *inserted : recorder.inserted)
            inserted->setAttr("channel_handle",
                              stablehlo::ChannelHandleAttr::get(
                                  &getContext(), ++largestHandle,
                                  channel ? channel.getType() : 0));
          recorder.inserted.clear();
          op->erase();
          ++rewritten;
        };
    // At the location alone: emitting on the op would print it.
    auto leave = [&](Operation *op, StringRef kind, StringRef what,
                     StringRef reason) {
      emitWarning(op->getLoc())
          << "distributed-legalize-collective-groups: left " << kind
          << " whose " << what << " the runtime does not run: " << reason;
      ++left;
    };

    if (params.groupRule) {
      for (Operation *op : grouped) {
        FailureOr<DecodedCommunication> decoded =
            decodeHloCommunication(op, *mesh, params);
        if (failed(decoded))
          return signalPassFailure();
        if (runsEveryGroup(*decoded, params))
          continue;
        std::string reason;
        std::optional<SmallVector<StepAtom>> digits =
            commonDigits(*decoded, axes, deviceCount, reason);
        Chain chain;
        if (digits)
          chain = planChain(op, decoded->kind, *digits, decoded->bytes, params);
        else
          chain.reason = reason;
        if (chain.steps.empty()) {
          leave(op, decoded->kind, "group", chain.reason);
          continue;
        }
        replace(op, [&](Value operand, Type resultType) {
          return buildChain(builder, op, operand, resultType, chain, axes);
        });
      }
    }

    if (params.groupRule && params.groupRule->linkedPermutes) {
      for (stablehlo::CollectivePermuteOp permute : permutes) {
        // Without a channel each partition keeps its own data.
        if (!permute.getChannelHandleAttr())
          continue;
        FailureOr<DecodedCommunication> decoded =
            decodeHloCommunication(permute, *mesh, params);
        if (failed(decoded))
          return signalPassFailure();
        SmallVector<int64_t> pairs(
            permute.getSourceTargetPairs().getValues<int64_t>());
        if (runsPermute(pairs, axes, params))
          continue;
        PermuteChain chain =
            planPermute(pairs, decoded->bytes, axes, deviceCount, params);
        if (!chain.reason.empty()) {
          leave(permute, decoded->kind, "pairs", chain.reason);
          continue;
        }
        replace(permute, [&](Value operand, Type) {
          if (chain.shift)
            return buildShift(builder, permute.getLoc(), operand, *chain.shift,
                              chain.shiftRuns, axes);
          Value current = operand;
          for (auto [step, sources] :
               llvm::zip_equal(chain.steps, chain.sources))
            current = buildPermuteStep(builder, permute.getLoc(), current, step,
                                       sources, axes);
          return current;
        });
      }
    }

    if (summary)
      emitRemark(module.getLoc())
          << "distributed-legalize-collective-groups: rewrote " << rewritten
          << ", left " << left << ", permutes " << permutes.size();
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
