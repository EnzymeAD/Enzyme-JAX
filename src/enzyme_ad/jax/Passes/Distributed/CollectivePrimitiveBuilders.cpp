#include "src/enzyme_ad/jax/Passes/Distributed/CollectivePrimitiveBuilders.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/CollectiveDecomposer.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GatherScatter.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweredCommunication.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/NormalizedCollective.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Utils.h"

#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/IR/IRMapping.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/ErrorHandling.h"

#include <numeric>
#include <optional>
#include <string>

namespace mlir::enzyme::distributed {

namespace {

// `type` with `dimension` divided by `extent`: the piece of it one device
// keeps.
RankedTensorType shrinkDimension(Type type, int64_t dimension, int64_t extent) {
  auto ranked = cast<RankedTensorType>(type);
  SmallVector<int64_t> shape(ranked.getShape());
  assert(shape[dimension] % extent == 0 &&
         "the atom's extent divides the dimension it shrinks");
  shape[dimension] /= extent;
  return RankedTensorType::get(shape, ranked.getElementType());
}

// `type` with `dimension` multiplied by `extent`: one piece per device.
RankedTensorType growDimension(Type type, int64_t dimension, int64_t extent) {
  auto ranked = cast<RankedTensorType>(type);
  SmallVector<int64_t> shape(ranked.getShape());
  shape[dimension] *= extent;
  return RankedTensorType::get(shape, ranked.getElementType());
}

// The number of devices in each of the step's replica groups: the product of
// its atoms' extents.
int64_t groupExtent(const PrimitiveStep &step) {
  int64_t extent = 1;
  for (const StepAtom &atom : step.atoms)
    extent *= static_cast<int64_t>(atom.extent);
  return extent;
}

// The device's own coset on the enclosing ring of a step realized over it
// (CollectiveCost.h, "Groups the runtime does not run"): its coordinates on
// the digits above and below the step's, as tensor<i64> scalars decoded from
// stablehlo.partition_id.
struct OwnCoset {
  RingCosets cosets;
  Value high, low;
};

OwnCoset ownCosetOf(OpBuilder &builder, Location loc, const PrimitiveStep &step,
                    ArrayRef<PhysicalCommAxisType> meshAxisTypes) {
  size_t axis = step.atoms.front().axis;
  RingCosets cosets = ringCosetsOf(
      step.atoms, static_cast<uint64_t>(meshAxisTypes[axis].getExtent()));
  auto digit = [&](uint64_t stride, uint64_t extent) -> Value {
    if (extent == 1)
      return builder.create<stablehlo::ConstantOp>(
          loc,
          DenseIntElementsAttr::get(
              RankedTensorType::get({}, builder.getI64Type()), int64_t{0}));
    MeshDigit meshDigit{axis, static_cast<int64_t>(stride),
                        static_cast<int64_t>(extent)};
    return decodeDeviceCoordinates(builder, loc, {meshDigit}, meshAxisTypes)
        .front();
  };
  Value high = digit(cosets.stride * cosets.extent, cosets.highExtent);
  Value low = digit(1, cosets.stride);
  return {cosets, high, low};
}

// The step's collective over the whole enclosing ring.
PrimitiveStep carrierOf(const PrimitiveStep &step, const OwnCoset &own) {
  PrimitiveStep carrier = step;
  carrier.atoms = {StepAtom{own.cosets.axis, step.atoms.front().atom,
                            own.cosets.axisExtent, 1}};
  carrier.realization = Realization::Direct;
  return carrier;
}

// `shape` with `dimension` replaced by `parts`.
SmallVector<int64_t> replaceDimension(ArrayRef<int64_t> shape,
                                      int64_t dimension,
                                      ArrayRef<int64_t> parts) {
  SmallVector<int64_t> split(shape.take_front(dimension));
  llvm::append_range(split, parts);
  llvm::append_range(split, shape.drop_front(dimension + 1));
  return split;
}

// Puts `tensor` in the device's own slot of the enclosing ring: its
// `dimension`, extent * m long, grows to k * extent * m with k the number of
// cosets, read as [high, extent, low, m], and holds the tensor at the
// device's own (high, low) and `fill` (a scalar) everywhere else, or copies of
// the tensor when `fill` is null. With
// `extent` the step's group size, that is the ring members' order, one
// member per slice of m.
Value placeInOwnSlot(OpBuilder &builder, Location loc, Value tensor,
                     int64_t dimension, int64_t extent, const OwnCoset &own,
                     TypedAttr fill) {
  auto type = cast<RankedTensorType>(tensor.getType());
  int64_t high = static_cast<int64_t>(own.cosets.highExtent);
  int64_t low = static_cast<int64_t>(own.cosets.stride);
  int64_t rest = type.getDimSize(dimension) / extent;
  Value update = reshapeToDigits(
      builder, loc, tensor,
      replaceDimension(type.getShape(), dimension, {1, extent, 1, rest}));
  auto slotsType = RankedTensorType::get(
      replaceDimension(type.getShape(), dimension, {high, extent, low, rest}),
      type.getElementType());
  Value slots;
  if (fill) {
    slots = builder.create<stablehlo::ConstantOp>(
        loc, SplatElementsAttr::get(slotsType, fill));
  } else {
    // Any value will do: the tensor itself in every slot.
    slots = builder.create<stablehlo::BroadcastInDimOp>(
        loc, slotsType, update,
        llvm::to_vector(llvm::seq<int64_t>(0, slotsType.getRank())));
  }
  Value zero = builder.create<stablehlo::ConstantOp>(
      loc, DenseIntElementsAttr::get(
               RankedTensorType::get({}, builder.getI64Type()), int64_t{0}));
  SmallVector<Value> starts(slotsType.getRank(), zero);
  starts[dimension] = own.high;
  starts[dimension + 2] = own.low;
  Value placed = builder.create<stablehlo::DynamicUpdateSliceOp>(
      loc, slots, update, starts);
  return reshapeToDigits(
      builder, loc, placed,
      growDimension(type, dimension, static_cast<int64_t>(own.cosets.count()))
          .getShape());
}

// The inverse of placeInOwnSlot: of `dimension`, k * extent * m long and read
// as [high, extent, low, m], keeps the device's own (high, low), extent * m
// long.
Value keepOwnSlot(OpBuilder &builder, Location loc, Value tensor,
                  int64_t dimension, int64_t extent, const OwnCoset &own) {
  auto type = cast<RankedTensorType>(tensor.getType());
  int64_t high = static_cast<int64_t>(own.cosets.highExtent);
  int64_t low = static_cast<int64_t>(own.cosets.stride);
  int64_t rest = type.getDimSize(dimension) / (high * extent * low);
  Value split = reshapeToDigits(
      builder, loc, tensor,
      replaceDimension(type.getShape(), dimension, {high, extent, low, rest}));
  SmallVector<int64_t> sizes =
      replaceDimension(type.getShape(), dimension, {1, extent, 1, rest});
  Value zero = builder.create<stablehlo::ConstantOp>(
      loc, DenseIntElementsAttr::get(
               RankedTensorType::get({}, builder.getI64Type()), int64_t{0}));
  SmallVector<Value> starts(sizes.size(), zero);
  starts[dimension] = own.high;
  starts[dimension + 2] = own.low;
  Value kept = builder.create<stablehlo::DynamicSliceOp>(
      loc, RankedTensorType::get(sizes, type.getElementType()), split, starts,
      builder.getDenseI64ArrayAttr(sizes));
  return reshapeToDigits(
      builder, loc, kept,
      replaceDimension(type.getShape(), dimension, {extent * rest}));
}

// The scalar a slot holds that no device's data fills: the identity of the
// reduction `body` performs.
TypedAttr slotFill(Type tensorType, Region &body) {
  auto scalarType = RankedTensorType::get({}, getElementTypeOrSelf(tensorType));
  DenseElementsAttr identity = getReductionIdentity(
      scalarType, stablehlo::classifyReduceBlockKind(body.front()));
  assert(identity && "a decomposed reduction's kind has an identity");
  return identity.getSplatValue<TypedAttr>();
}

// `tensor` with `dimension`, e * m long, holding the step's e members in the
// order of the atoms `from` (first most significant), reordered to the order
// of `to`, the same atoms.
Value reorderMembers(OpBuilder &builder, Location loc, Value tensor,
                     int64_t dimension, ArrayRef<StepAtom> from,
                     ArrayRef<StepAtom> to) {
  SmallVector<int64_t> order =
      llvm::map_to_vector(to, [&](const StepAtom &atom) {
        return static_cast<int64_t>(
            llvm::find_if(from,
                          [&](const StepAtom &other) {
                            return other.axis == atom.axis &&
                                   other.stride == atom.stride;
                          }) -
            from.begin());
      });
  if (isIdentityPermutation(order))
    return tensor;
  auto type = cast<RankedTensorType>(tensor.getType());
  int64_t members = 1;
  SmallVector<int64_t> parts;
  for (const StepAtom &atom : from) {
    parts.push_back(static_cast<int64_t>(atom.extent));
    members *= static_cast<int64_t>(atom.extent);
  }
  parts.push_back(type.getDimSize(dimension) / members);
  SmallVector<int64_t> splitShape =
      replaceDimension(type.getShape(), dimension, parts);
  SmallVector<int64_t> permutation =
      llvm::to_vector(llvm::seq<int64_t>(0, splitShape.size()));
  for (auto [k, position] : llvm::enumerate(order))
    permutation[dimension + k] = dimension + position;
  Value transposed = builder.create<stablehlo::TransposeOp>(
      loc, reshapeToDigits(builder, loc, tensor, splitShape), permutation);
  return reshapeToDigits(builder, loc, transposed, type.getShape());
}

// The step's atoms in the order the enclosing ring lists one coset's members,
// the largest stride first. A step's own order may differ (a gather or scatter
// call lists its atoms as its digits lie in the tile, CollectiveCalls.h).
SmallVector<StepAtom> ringOrder(const PrimitiveStep &step) {
  SmallVector<StepAtom> atoms(step.atoms.begin(), step.atoms.end());
  llvm::sort(atoms, [](const StepAtom &a, const StepAtom &b) {
    return a.stride > b.stride;
  });
  return atoms;
}

} // namespace

DenseIntElementsAttr
createReplicaGroupsFromStepAtoms(ArrayRef<StepAtom> atoms,
                                 ArrayRef<PhysicalCommAxisType> meshAxisTypes,
                                 OpBuilder &builder) {
  assert(!atoms.empty() &&
         "expected at least one atom for replica group creation");

  // A device id is the sum of each physical axis's coordinate times its id
  // stride, and an atom's stride locates its digit within its axis's
  // coordinate (StepAtom's field comment, CollectiveCost.h), so the atom is
  // the device-id digit of stride `atom.stride * idStride`.
  SmallVector<axis::AxisAtom> deviceIdDigits;
  deviceIdDigits.reserve(atoms.size());
  for (const StepAtom &atom : atoms) {
    PhysicalCommAxisType axisType = meshAxisTypes[atom.axis];
    deviceIdDigits.push_back(
        {atom.extent,
         atom.stride * static_cast<uint64_t>(axisType.getIdStride())});
  }
  SmallVector<SmallVector<uint64_t>> groups = axis::groupIndicesByDigits(
      getDenseDeviceCount(meshAxisTypes), deviceIdDigits);

  SmallVector<int64_t> deviceIds;
  for (ArrayRef<uint64_t> group : groups)
    llvm::append_range(deviceIds, group);
  auto groupsType =
      RankedTensorType::get({static_cast<int64_t>(groups.size()),
                             static_cast<int64_t>(groups.front().size())},
                            builder.getI64Type());
  return DenseIntElementsAttr::get(groupsType, deviceIds);
}

Value reshapeToDigits(OpBuilder &builder, Location loc, Value tensor,
                      ArrayRef<int64_t> shape) {
  auto type = cast<RankedTensorType>(tensor.getType());
  if (type.getShape() == shape)
    return tensor;
  return builder.create<stablehlo::ReshapeOp>(
      loc, RankedTensorType::get(shape, type.getElementType()), tensor);
}

Value buildAllReduceStep(OpBuilder &builder, Location loc, Value operand,
                         const PrimitiveStep &step,
                         ArrayRef<PhysicalCommAxisType> meshAxisTypes,
                         Region &reductionBody) {
  if (step.realization == Realization::EnclosingSlots) {
    OwnCoset own = ownCosetOf(builder, loc, step, meshAxisTypes);
    auto type = cast<RankedTensorType>(operand.getType());
    SmallVector<int64_t> withSlots{1};
    llvm::append_range(withSlots, type.getShape());
    // One slot per coset: the ring's members are [high, e, low], and every
    // member of a coset holds the same slot.
    Value slots = placeInOwnSlot(
        builder, loc, reshapeToDigits(builder, loc, operand, withSlots), 0,
        /*extent=*/1, own, slotFill(type, reductionBody));
    Value reduced =
        buildAllReduceStep(builder, loc, slots, carrierOf(step, own),
                           meshAxisTypes, reductionBody);
    return reshapeToDigits(
        builder, loc, keepOwnSlot(builder, loc, reduced, 0, /*extent=*/1, own),
        type.getShape());
  }
  Attribute replicaGroups =
      createReplicaGroupsFromStepAtoms(step.atoms, meshAxisTypes, builder);

  auto allReduceOp = builder.create<stablehlo::AllReduceOp>(
      loc, TypeRange{operand.getType()}, ValueRange{operand}, replicaGroups,
      createUniqueStablehloChannelHandle(builder.getContext()),
      /*use_global_device_ids=*/true);
  IRMapping mapper;
  reductionBody.cloneInto(&allReduceOp.getComputation(), mapper);
  return allReduceOp->getResult(0);
}

Value buildReduceScatterStep(OpBuilder &builder, Location loc, Value operand,
                             const PrimitiveStep &step, int64_t dimension,
                             ArrayRef<PhysicalCommAxisType> meshAxisTypes,
                             Region &reductionBody) {
  if (step.realization == Realization::EnclosingSlots) {
    OwnCoset own = ownCosetOf(builder, loc, step, meshAxisTypes);
    Value inRingOrder = reorderMembers(builder, loc, operand, dimension,
                                       step.atoms, ringOrder(step));
    Value slots =
        placeInOwnSlot(builder, loc, inRingOrder, dimension, groupExtent(step),
                       own, slotFill(operand.getType(), reductionBody));
    return buildReduceScatterStep(builder, loc, slots, carrierOf(step, own),
                                  dimension, meshAxisTypes, reductionBody);
  }
  RankedTensorType resultType =
      shrinkDimension(operand.getType(), dimension, groupExtent(step));
  Attribute replicaGroups =
      createReplicaGroupsFromStepAtoms(step.atoms, meshAxisTypes, builder);

  auto reduceScatterOp = builder.create<stablehlo::ReduceScatterOp>(
      loc, resultType, operand, static_cast<uint64_t>(dimension), replicaGroups,
      createUniqueStablehloChannelHandle(builder.getContext()),
      /*use_global_device_ids=*/true);
  IRMapping mapper;
  reductionBody.cloneInto(&reduceScatterOp.getComputation(), mapper);
  return reduceScatterOp->getResult(0);
}

Value buildAllGatherStep(OpBuilder &builder, Location loc, Value operand,
                         const PrimitiveStep &step, int64_t dimension,
                         ArrayRef<PhysicalCommAxisType> meshAxisTypes) {
  if (step.realization == Realization::EnclosingGather) {
    OwnCoset own = ownCosetOf(builder, loc, step, meshAxisTypes);
    Value gathered = buildAllGatherStep(
        builder, loc, operand, carrierOf(step, own), dimension, meshAxisTypes);
    Value kept =
        keepOwnSlot(builder, loc, gathered, dimension, groupExtent(step), own);
    return reorderMembers(builder, loc, kept, dimension, ringOrder(step),
                          step.atoms);
  }
  RankedTensorType resultType =
      growDimension(operand.getType(), dimension, groupExtent(step));
  Attribute replicaGroups =
      createReplicaGroupsFromStepAtoms(step.atoms, meshAxisTypes, builder);

  auto allGatherOp = builder.create<stablehlo::AllGatherOp>(
      loc, TypeRange{resultType}, ValueRange{operand},
      static_cast<uint64_t>(dimension), replicaGroups,
      createUniqueStablehloChannelHandle(builder.getContext()),
      /*use_global_device_ids=*/true);
  return allGatherOp->getResult(0);
}

Value buildAllToAllStep(OpBuilder &builder, Location loc, Value operand,
                        const PrimitiveStep &step, int64_t splitDimension,
                        int64_t concatDimension,
                        ArrayRef<PhysicalCommAxisType> meshAxisTypes) {
  if (step.realization == Realization::EnclosingSlots) {
    OwnCoset own = ownCosetOf(builder, loc, step, meshAxisTypes);
    Value inRingOrder = reorderMembers(builder, loc, operand, splitDimension,
                                       step.atoms, ringOrder(step));
    Value slots = placeInOwnSlot(builder, loc, inRingOrder, splitDimension,
                                 groupExtent(step), own, /*fill=*/nullptr);
    Value exchanged =
        buildAllToAllStep(builder, loc, slots, carrierOf(step, own),
                          splitDimension, concatDimension, meshAxisTypes);
    Value kept = keepOwnSlot(builder, loc, exchanged, concatDimension,
                             groupExtent(step), own);
    return reorderMembers(builder, loc, kept, concatDimension, ringOrder(step),
                          step.atoms);
  }
  int64_t extent = groupExtent(step);
  RankedTensorType resultType =
      growDimension(shrinkDimension(operand.getType(), splitDimension, extent),
                    concatDimension, extent);
  Attribute replicaGroups =
      createReplicaGroupsFromStepAtoms(step.atoms, meshAxisTypes, builder);

  auto allToAllOp = builder.create<stablehlo::AllToAllOp>(
      loc, TypeRange{resultType}, ValueRange{operand},
      static_cast<uint64_t>(splitDimension),
      static_cast<uint64_t>(concatDimension), static_cast<uint64_t>(extent),
      replicaGroups, createUniqueStablehloChannelHandle(builder.getContext()));
  return allToAllOp->getResult(0);
}

namespace {

// A permute realized as exchanges (CollectiveCost.h's swapFootprint). The
// payload is flattened and padded to a multiple of every atom's extent. Before
// each of the step's parts, an all-to-all over one atom of extent e, it is
// read as [e, rest], its leading dimension the scratch digit: the all-to-all
// splits and concatenates that dimension, which swaps the atom's digit with
// the scratch digit. Each cycle of the permute restores the scratch digit, so
// cycles of different extents read it at their own extent. The padding, any
// value, is cut off afterwards; the price ignores it.
Value buildPermuteExchanges(OpBuilder &builder, Location loc, Value operand,
                            const PrimitiveStep &step,
                            ArrayRef<PhysicalCommAxisType> meshAxisTypes) {
  auto type = cast<RankedTensorType>(operand.getType());
  int64_t elements = type.getNumElements();
  int64_t multiple = 1;
  for (const StepAtom &atom : step.atoms)
    multiple = std::lcm(multiple, static_cast<int64_t>(atom.extent));
  int64_t padded = llvm::divideCeil(elements, multiple) * multiple;
  Value current = reshapeToDigits(builder, loc, operand, {elements});
  if (padded != elements) {
    // The payload's first element, which works for every element type.
    Value first =
        reshapeToDigits(builder, loc,
                        builder.create<stablehlo::SliceOp>(
                            loc, current, builder.getDenseI64ArrayAttr({0}),
                            builder.getDenseI64ArrayAttr({1}),
                            builder.getDenseI64ArrayAttr({1})),
                        {});
    current = builder.create<stablehlo::PadOp>(
        loc, current, first, builder.getDenseI64ArrayAttr({0}),
        builder.getDenseI64ArrayAttr({padded - elements}),
        builder.getDenseI64ArrayAttr({0}));
  }
  for (const PrimitiveStep &part : step.parts) {
    int64_t extent = static_cast<int64_t>(part.atoms.front().extent);
    current = reshapeToDigits(builder, loc, current, {extent, padded / extent});
    current =
        buildAllToAllStep(builder, loc, current, part, 0, 0, meshAxisTypes);
  }
  current = reshapeToDigits(builder, loc, current, {padded});
  if (padded != elements)
    current = builder.create<stablehlo::SliceOp>(
        loc, current, builder.getDenseI64ArrayAttr({0}),
        builder.getDenseI64ArrayAttr({elements}),
        builder.getDenseI64ArrayAttr({1}));
  return reshapeToDigits(builder, loc, current, type.getShape());
}

} // namespace

Value buildPermuteStep(OpBuilder &builder, Location loc, Value operand,
                       const PrimitiveStep &step,
                       ArrayRef<PhysicalCommAxisType> meshAxisTypes,
                       const NormalizedCollective &normalized) {
  if (step.realization == Realization::Exchanges)
    return buildPermuteExchanges(builder, loc, operand, step, meshAxisTypes);
  // Which atom's digit each atom in step.atoms takes. A flat StepAtom list
  // alone does not carry this (see permuteSources); the plain 2-atom
  // case is common enough (it's what every whole-axis swap and D16
  // conjugation produces) to skip deriving it.
  std::vector<size_t> source = step.atoms.size() == 2
                                   ? std::vector<size_t>{1, 0}
                                   : permuteSources(normalized, step.atoms);
  return buildPermuteStep(builder, loc, operand, step, source, meshAxisTypes);
}

Value buildPermuteStep(OpBuilder &builder, Location loc, Value operand,
                       const PrimitiveStep &step, ArrayRef<size_t> source,
                       ArrayRef<PhysicalCommAxisType> meshAxisTypes) {
  assert(step.atoms.size() >= 2 && "a permute step needs at least two atoms");
  if (step.realization == Realization::Exchanges)
    return buildPermuteExchanges(builder, loc, operand, step, meshAxisTypes);
#ifndef NDEBUG
  for (auto [atom, from] : llvm::zip_equal(step.atoms, source))
    assert(atom.extent == step.atoms[from].extent &&
           "an atom takes the digit of an atom of its own extent");
#endif

  // The source/target pairing is static (every device's paired peer is
  // known at compile time, even though the value that moves is not), so the
  // whole table is built directly from mesh metadata rather than any
  // runtime device id.
  int64_t deviceCount =
      static_cast<int64_t>(getDenseDeviceCount(meshAxisTypes));

  auto axisCoordinate = [&](int64_t device, size_t axis) -> int64_t {
    PhysicalCommAxisType axisType = meshAxisTypes[axis];
    return (device / static_cast<int64_t>(axisType.getIdStride())) %
           static_cast<int64_t>(axisType.getExtent());
  };
  // An atom's own digit within its axis's mixed-radix coordinate (StepAtom's
  // field comment, CollectiveCost.h): stride picks out the atom's place,
  // extent bounds its digit.
  auto atomDigit = [&](ArrayRef<int64_t> coords,
                       const StepAtom &atom) -> int64_t {
    return (coords[atom.axis] / static_cast<int64_t>(atom.stride)) %
           static_cast<int64_t>(atom.extent);
  };

  SmallVector<int64_t> pairs;
  pairs.reserve(deviceCount * 2);
  SmallVector<int64_t> coords(meshAxisTypes.size());
  SmallVector<int64_t> oldDigits(step.atoms.size());
  for (int64_t device = 0; device < deviceCount; ++device) {
    for (size_t axis = 0; axis < meshAxisTypes.size(); ++axis)
      coords[axis] = axisCoordinate(device, axis);
    // Every atom's digit is read before any is written, so a cycle's
    // simultaneous reassignment doesn't see another atom's already-updated
    // value (the direct generalization of the 2-atom case's std::swap).
    for (size_t i = 0; i < step.atoms.size(); ++i)
      oldDigits[i] = atomDigit(coords, step.atoms[i]);
    for (size_t i = 0; i < step.atoms.size(); ++i) {
      const StepAtom &atom = step.atoms[i];
      int64_t delta = oldDigits[source[i]] - oldDigits[i];
      coords[atom.axis] += delta * static_cast<int64_t>(atom.stride);
    }
    int64_t target = 0;
    for (size_t axis = 0; axis < meshAxisTypes.size(); ++axis)
      target += coords[axis] *
                static_cast<int64_t>(meshAxisTypes[axis].getIdStride());
    pairs.push_back(device);
    pairs.push_back(target);
  }

  auto pairsType =
      RankedTensorType::get({deviceCount, 2}, builder.getI64Type());
  auto sourceTargetPairs = DenseIntElementsAttr::get(pairsType, pairs);
  // A permute preserves the payload, so the operand's own type is the
  // result type.
  auto permuteOp = builder.create<stablehlo::CollectivePermuteOp>(
      loc, operand.getType(), operand, sourceTargetPairs,
      createUniqueStablehloChannelHandle(builder.getContext()));
  return permuteOp->getResult(0);
}

Value buildLocalSliceSteps(OpBuilder &builder, Location loc, Value operand,
                           ArrayRef<PrimitiveStep> steps,
                           ArrayRef<int64_t> dimensions,
                           ArrayRef<PhysicalCommAxisType> meshAxisTypes) {
  RankedTensorType resultType = cast<RankedTensorType>(operand.getType());
  SmallVector<MeshDigit> digits;
  for (auto [step, dimension] : llvm::zip_equal(steps, dimensions)) {
    assert(step.kind == PrimitiveKind::LocalSlice && step.atoms.size() == 1 &&
           "a local slice has exactly one atom");
    const StepAtom &atom = step.atoms.front();
    resultType = shrinkDimension(resultType, dimension, groupExtent(step));
    digits.push_back(MeshDigit{atom.axis, static_cast<int64_t>(atom.stride),
                               static_cast<int64_t>(atom.extent)});
  }

  // Each atom's own digit of this device's coordinate.
  SmallVector<Value> coordinates =
      decodeDeviceCoordinates(builder, loc, digits, meshAxisTypes);
  Type indexElementType = builder.getI64Type();
  auto scalarIndexType = RankedTensorType::get({}, indexElementType);
  auto constIndex = [&](int64_t value) -> Value {
    return builder.create<stablehlo::ConstantOp>(
        loc, DenseIntElementsAttr::get(scalarIndexType, value));
  };
  SmallVector<Value> startIndices(resultType.getRank());
  for (auto [coordinate, dimension] :
       llvm::zip_equal(coordinates, dimensions)) {
    assert(!startIndices[dimension] && "each slice cuts its own dimension");
    Value chunkSize = constIndex(resultType.getDimSize(dimension));
    startIndices[dimension] =
        builder.create<stablehlo::MulOp>(loc, coordinate, chunkSize);
  }

  // Every other dimension is kept whole, from index 0.
  Value zero;
  for (Value &start : startIndices) {
    if (start)
      continue;
    if (!zero)
      zero = constIndex(0);
    start = zero;
  }
  auto sliceOp = builder.create<stablehlo::DynamicSliceOp>(
      loc, resultType, operand, startIndices,
      builder.getDenseI64ArrayAttr(resultType.getShape()));
  return sliceOp->getResult(0);
}

} // namespace mlir::enzyme::distributed
