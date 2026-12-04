#include "src/enzyme_ad/jax/Passes/Distributed/HloCollectiveDecoding.h"

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/ComputeCost.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweredCommunication.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/NormalizedCollective.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "stablehlo/dialect/ReplicaGroupUtils.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/STLExtras.h"

#include <functional>
#include <map>
#include <numeric>
#include <set>

namespace mlir::enzyme::distributed {

namespace {

// The per-device bytes of `values`, which communication ops hold at static
// shapes (the verifier and the scoring pass's preparation guarantee it).
int64_t bytesOf(TypeRange types) {
  int64_t bytes = 0;
  for (Type type : types) {
    std::optional<double> size = staticTensorBytes(type);
    assert(size && "communication moves static tensors");
    bytes += static_cast<int64_t>(*size);
  }
  return bytes;
}

// The greatest common divisor of the element widths of `types`, so a variadic
// op's summed payload is a whole number of elements.
int64_t commonElementBytes(TypeRange types) {
  int64_t common = 0;
  for (Type type : types)
    common = std::gcd(common,
                      elementBytesOf(cast<ShapedType>(type).getElementType()));
  return common ? common : 1;
}

// The groups `attr` lists, as written: rows of a dense table with -1 padding
// dropped, or the groups a #stablehlo.replica_group_mesh_axes names. The
// latter's mesh is inline or, as Shardy exports it, an sdy.mesh symbol; it is
// expanded as StableHLO defines it (flattenReplicaGroupMeshAxes), sub-axes
// included; an expansion it rejects is an error on `op`. Empty for an empty
// table.
FailureOr<SmallVector<SmallVector<int64_t>>> listedGroups(Attribute attr,
                                                          Operation *op) {
  if (auto meshAxes = dyn_cast<stablehlo::ReplicaGroupMeshAxesAttr>(attr)) {
    Attribute mesh = meshAxes.getMesh();
    if (auto symbol = dyn_cast<FlatSymbolRefAttr>(mesh)) {
      // The verifier only checks that the symbol exists; the mesh it names
      // comes from the partitioner.
      auto meshOp =
          SymbolTable::lookupNearestSymbolFrom<sdy::MeshOp>(op, symbol);
      if (!meshOp)
        return op->emitError()
               << "replica_groups names " << symbol << ", which is no sdy.mesh";
      sdy::MeshAttr sdyMesh = meshOp.getMesh();
      SmallVector<stablehlo::MeshAxisAttr> axes =
          llvm::map_to_vector(sdyMesh.getAxes(), [&](sdy::MeshAxisAttr axis) {
            return stablehlo::MeshAxisAttr::get(op->getContext(),
                                                axis.getName(), axis.getSize());
          });
      DenseIntElementsAttr deviceIds;
      if (!sdyMesh.getDeviceIds().empty())
        deviceIds = DenseIntElementsAttr::get(
            RankedTensorType::get({(int64_t)sdyMesh.getDeviceIds().size()},
                                  IntegerType::get(op->getContext(), 64)),
            sdyMesh.getDeviceIds());
      mesh = stablehlo::MeshAttr::get(op->getContext(), axes, deviceIds);
    }
    return stablehlo::flattenReplicaGroupMeshAxes(mesh, meshAxes.getAxes(),
                                                  op->getLoc());
  }
  auto groups = cast<DenseIntElementsAttr>(attr);
  SmallVector<SmallVector<int64_t>> result;
  if (groups.empty())
    return result;
  auto type = cast<RankedTensorType>(groups.getType());
  int64_t width =
      type.getRank() == 2 ? type.getDimSize(1) : type.getNumElements();
  SmallVector<int64_t> ids(groups.getValues<int64_t>());
  for (size_t start = 0; start < ids.size(); start += width) {
    SmallVector<int64_t> &group = result.emplace_back();
    for (int64_t id : ArrayRef(ids).slice(start, width))
      if (id >= 0)
        group.push_back(id);
  }
  return result;
}

// The replica groups of an op whose groups list `listed` as device-id lists
// (see the header's mode table).
SmallVector<SmallVector<int64_t>>
deviceGroups(SmallVector<SmallVector<int64_t>> listed, bool hasChannel,
             bool globalDeviceIds, int64_t deviceCount) {
  SmallVector<int64_t> everyDevice =
      llvm::to_vector(llvm::seq<int64_t>(0, deviceCount));
  if (!hasChannel)
    return llvm::map_to_vector(everyDevice, [](int64_t device) {
      return SmallVector<int64_t>{device};
    });
  if (!globalDeviceIds || listed.empty())
    return {everyDevice};
  return listed;
}

// The normal form of a collective of `kind` over the digits of a regular
// group: each digit one mesh atom with the roles the header lists. Tile
// atoms are listed only where a mesh atom names them: the local relabelings
// of the rest move nothing.
NormalizedCollective groupForm(StringRef kind, ArrayRef<MeshDigit> digits,
                               int64_t payloadBytes, int64_t elementBytes,
                               int64_t inputDim, int64_t outputDim) {
  NormalizedCollective form;
  form.payloadBytes = payloadBytes;
  form.elementBytes = elementBytes;
  bool reduces = kind == "all_reduce" || kind == "reduce_scatter";
  form.reductionKind = reduces ? ReductionKind::Add : ReductionKind::None;
  std::map<size_t, size_t> atomsOnAxis;
  for (auto [position, digit] : llvm::enumerate(digits)) {
    size_t index = position;
    MeshAtom atom{digit.axis,
                  atomsOnAxis[digit.axis]++,
                  static_cast<uint64_t>(digit.extent),
                  static_cast<uint64_t>(digit.stride),
                  {AtomRole::Replicate},
                  {AtomRole::Replicate}};
    AtomLabel self{AtomSpace::Mesh, atom.axis, atom.atom};
    auto gatherInto = [&](MeshAtomRole &role) {
      role = {AtomRole::Tile, {AtomSpace::OutTile, (size_t)outputDim, index}};
      form.tileAtoms.push_back(
          {false, (size_t)outputDim, index, atom.extent, self, std::nullopt});
    };
    auto scatterFrom = [&](MeshAtomRole &role) {
      role = {AtomRole::Tile, {AtomSpace::InTile, (size_t)inputDim, index}};
      form.tileAtoms.push_back(
          {true, (size_t)inputDim, index, atom.extent, self, std::nullopt});
    };
    if (reduces)
      atom.in = {AtomRole::Reduced};
    if (kind == "all_gather" || kind == "all_to_all")
      gatherInto(atom.in);
    if (kind == "reduce_scatter" || kind == "all_to_all")
      scatterFrom(atom.out);
    form.meshAtoms.push_back(atom);
  }
  // Input tile atoms first, as NormalizedCollective orders them.
  llvm::stable_sort(form.tileAtoms, [](const TileAtom &a, const TileAtom &b) {
    return a.isInput > b.isInput;
  });
  return form;
}

// One footprint of `kind` over a group of `size` devices treated as one atom
// of the slowest of `axes`: the price of an irregular group.
PrimitiveStep irregularStep(StringRef kind, ArrayRef<size_t> axes,
                            uint64_t size, int64_t payload,
                            const MeshCostParams &params) {
  assert(!axes.empty() && "a group of distinct devices varies on some axis");
  auto footprintOn = [&](size_t axis) {
    std::vector<StepAtom> atoms{{axis, 0, size, 1}};
    if (kind == "all_reduce")
      return allReduceFootprint(atoms, payload, params);
    if (kind == "reduce_scatter")
      return reduceScatterFootprint(atoms, payload, params);
    if (kind == "all_gather")
      return allGatherFootprint(atoms, payload, params);
    assert(kind == "all_to_all" && "a grouped collective kind");
    return allToAllFootprint(atoms, payload, params);
  };
  // The slowest axis for this footprint, its rounds and its bandwidth both
  // counted.
  PrimitiveStep slowest = footprintOn(axes.front());
  for (size_t axis : axes.drop_front()) {
    PrimitiveStep step = footprintOn(axis);
    if (step.isolatedDuration() > slowest.isolatedDuration())
      slowest = std::move(step);
  }
  return slowest;
}

// The permute's pairs as a summary: per physical axis whose coordinate
// changes for some pair, the axis as one digit, with the share of the mesh's
// devices whose coordinate on it changes.
CommunicationSummary permuteSummary(stablehlo::CollectivePermuteOp permute,
                                    ArrayRef<PhysicalCommAxisType> axes,
                                    int64_t deviceCount) {
  SmallVector<int64_t> pairs(
      permute.getSourceTargetPairs().getValues<int64_t>());
  SmallVector<int64_t> changes(axes.size(), 0);
  for (size_t index = 0; index + 1 < pairs.size(); index += 2) {
    SmallVector<int64_t> from = decodeAxes(pairs[index], axes);
    SmallVector<int64_t> to = decodeAxes(pairs[index + 1], axes);
    for (size_t axis = 0; axis < axes.size(); ++axis)
      changes[axis] += from[axis] != to[axis];
  }
  CommunicationSummary summary{PrimitiveKind::Permute, {}, 0, 0};
  for (auto [axis, count] : llvm::enumerate(changes))
    if (count)
      summary.digits.push_back(
          {MeshDigit{axis, 1, (int64_t)axes[axis].getExtent()},
           (double)count / deviceCount});
  summary.bytesIn = bytesOf(permute->getOperandTypes());
  summary.bytesOut = bytesOf(permute->getResultTypes());
  return summary;
}

// The digits of an axis of `axisExtent` whose product, offset by a base with
// value 0 on each of them, is exactly `coordinates`, major first. Returns none
// when there are no such digits, or when one of them doesn't start and end at
// prime-digit boundaries of the axis (getPrimeDigitStrides): the scorer's
// events place each step atom on whole prime digits.
//
// Assumes `coordinates` is rising with at least two entries.
//
// The factoring is the coarsest one: digits that touch (one's stride * extent
// is the next one's stride) are one digit, so {0, 1, 2, 3} on an axis of 8 is
// the single digit (stride 1, extent 4). That makes it unique, so a group's
// digits depend only on its devices.
std::optional<SmallVector<axis::AxisAtom>>
productDigits(ArrayRef<int64_t> coordinates, int64_t axisExtent) {
  assert(coordinates.size() >= 2 &&
         std::adjacent_find(coordinates.begin(), coordinates.end(),
                            std::greater_equal<int64_t>()) ==
             coordinates.end() &&
         "expected rising coordinates, at least two");
  SmallVector<uint64_t> boundaries = getPrimeDigitStrides(axisExtent);
  boundaries.push_back(axisExtent);
  auto isBoundary = [&](int64_t stride) {
    return llvm::is_contained(boundaries, (uint64_t)stride);
  };

  int64_t base = coordinates.front();
  SmallVector<int64_t> offsets = llvm::map_to_vector(
      coordinates, [&](int64_t coordinate) { return coordinate - base; });
  SmallVector<axis::AxisAtom> digits;
  // Found minor first: the smallest offset from the base is the minor digit's
  // stride, the run of its multiples from the base is its extent, and the
  // offsets at which that digit is 0 hold the remaining digits.
  while (offsets.size() > 1) {
    int64_t stride = offsets[1];
    int64_t extent = 1;
    while (extent < (int64_t)offsets.size() &&
           offsets[extent] == extent * stride)
      ++extent;
    if (!isBoundary(stride) || !isBoundary(stride * extent))
      return std::nullopt;
    digits.push_back({(uint64_t)extent, (uint64_t)stride});
    llvm::erase_if(offsets, [&](int64_t offset) {
      return offset % (stride * extent) != 0;
    });
  }
  std::reverse(digits.begin(), digits.end());

  // The coordinates are these digits' product exactly when the base is 0 on
  // each digit and the base's group holds them all. The group is built major
  // first, so its members rise.
  if (llvm::any_of(digits, [&](axis::AxisAtom digit) {
        return (base / (int64_t)digit.stride) % (int64_t)digit.extent != 0;
      }))
    return std::nullopt;
  SmallVector<int64_t> group{base};
  for (axis::AxisAtom digit : digits) {
    SmallVector<int64_t> grown;
    for (int64_t member : group)
      for (uint64_t value = 0; value < digit.extent; ++value)
        grown.push_back(member + (int64_t)(value * digit.stride));
    group = std::move(grown);
  }
  if (!llvm::equal(group, coordinates))
    return std::nullopt;
  return digits;
}

// Sets `decoded`'s chain and latency to `steps`.
void setChain(DecodedCommunication &decoded, std::vector<PrimitiveStep> steps) {
  decoded.latency = 0;
  for (const PrimitiveStep &step : steps)
    decoded.latency += step.isolatedDuration();
  decoded.steps = std::move(steps);
}

} // namespace

DecodedGroup decodeGroup(ArrayRef<int64_t> group,
                         ArrayRef<PhysicalCommAxisType> axes) {
  DecodedGroup decoded;
  decoded.devices.assign(group.begin(), group.end());
  SmallVector<std::set<int64_t>> coordinates(axes.size());
  for (int64_t device : group)
    for (auto [axis, coordinate] : llvm::enumerate(decodeAxes(device, axes)))
      coordinates[axis].insert(coordinate);

  int64_t product = 1;
  for (auto [axis, values] : llvm::enumerate(coordinates)) {
    if (values.size() < 2)
      continue;
    decoded.axes.push_back(axis);
    SmallVector<int64_t> sorted(values.begin(), values.end());
    std::optional<SmallVector<axis::AxisAtom>> digits =
        productDigits(sorted, axes[axis].getExtent());
    if (!digits) {
      decoded.regular = false;
      continue;
    }
    for (const axis::AxisAtom &digit : *digits) {
      decoded.digits.push_back(
          {axis, (int64_t)digit.stride, (int64_t)digit.extent});
      product *= digit.extent;
    }
  }
  std::set<int64_t> distinct(group.begin(), group.end());
  if (product != (int64_t)group.size() || distinct.size() != group.size())
    decoded.regular = false;
  if (!decoded.regular)
    decoded.digits.clear();
  return decoded;
}

FailureOr<DecodedCommunication>
decodeHloCommunication(Operation *op, PhysicalMeshOp mesh,
                       const MeshCostParams &params) {
  // The program comes from any partitioner, so its numbering is checked
  // against the mesh here.
  auto module = op->getParentOfType<ModuleOp>();
  if (auto replicas = module->getAttrOfType<IntegerAttr>("mhlo.num_replicas"))
    if (replicas.getInt() != 1)
      return op->emitError()
             << "exported-program scoring reads ids as partition ids, which "
                "needs one replica, not "
             << replicas.getInt();
  SmallVector<PhysicalCommAxisType> axes = getPhysicalAxes(mesh);
  int64_t deviceCount = getDenseDeviceCount(axes);
  if (auto partitions =
          module->getAttrOfType<IntegerAttr>("mhlo.num_partitions"))
    if (partitions.getInt() != deviceCount)
      return op->emitError()
             << "the program has " << partitions.getInt()
             << " partitions but the mesh has " << deviceCount << " devices";
  auto outsideMesh = [&](ArrayRef<int64_t> ids) {
    return llvm::find_if(
        ids, [&](int64_t id) { return id < 0 || id >= deviceCount; });
  };
  DecodedCommunication decoded;
  StringRef name = op->getName().getStringRef();
  name.consume_front("stablehlo.");
  decoded.kind = name.str();
  decoded.bytes = bytesOf(op->getOperandTypes());

  if (auto permute = dyn_cast<stablehlo::CollectivePermuteOp>(op)) {
    // Without a channel the pairs name replicas, and with one replica each
    // partition keeps its own data.
    if (!permute.getChannelHandleAttr()) {
      decoded.summary =
          CommunicationSummary{PrimitiveKind::Permute,
                               {},
                               decoded.bytes,
                               bytesOf(permute->getResultTypes())};
      return decoded;
    }
    SmallVector<int64_t> pairs(
        permute.getSourceTargetPairs().getValues<int64_t>());
    if (const int64_t *id = outsideMesh(pairs); id != pairs.end())
      return op->emitError() << "device id " << *id << " is outside the mesh's "
                             << deviceCount << " devices";
    decoded.summary = permuteSummary(permute, axes, deviceCount);
    for (const CrossedDigit &crossed : decoded.summary->digits)
      decoded.digits.push_back(crossed.digit);
    if (!decoded.digits.empty())
      setChain(decoded, {priceCommunication(*decoded.summary, params)});
    return decoded;
  }

  // The replica-group fields and tile dimensions of each grouped kind.
  Attribute groups;
  bool hasChannel, globalDeviceIds = false;
  int64_t inputDim = 0, outputDim = 0;
  if (auto allReduce = dyn_cast<stablehlo::AllReduceOp>(op)) {
    groups = allReduce.getReplicaGroupsAttr();
    hasChannel = (bool)allReduce.getChannelHandleAttr();
    globalDeviceIds = allReduce.getUseGlobalDeviceIds();
  } else if (auto gather = dyn_cast<stablehlo::AllGatherOp>(op)) {
    groups = gather.getReplicaGroupsAttr();
    hasChannel = (bool)gather.getChannelHandleAttr();
    globalDeviceIds = gather.getUseGlobalDeviceIds();
    outputDim = gather.getAllGatherDim();
  } else if (auto scatter = dyn_cast<stablehlo::ReduceScatterOp>(op)) {
    groups = scatter.getReplicaGroupsAttr();
    hasChannel = (bool)scatter.getChannelHandleAttr();
    globalDeviceIds = scatter.getUseGlobalDeviceIds();
    inputDim = scatter.getScatterDimension();
  } else if (auto allToAll = dyn_cast<stablehlo::AllToAllOp>(op)) {
    groups = allToAll.getReplicaGroupsAttr();
    // all_to_all has no use_global_device_ids: with a channel its groups
    // list partition ids.
    hasChannel = (bool)allToAll.getChannelHandleAttr();
    globalDeviceIds = true;
    inputDim = allToAll.getSplitDimension();
    outputDim = allToAll.getConcatDimension();
  } else {
    return op->emitError() << "exported-program scoring has no normal form for "
                           << op->getName();
  }

  FailureOr<SmallVector<SmallVector<int64_t>>> listed =
      listedGroups(groups, op);
  if (failed(listed))
    return failure();
  int64_t elementBytes = commonElementBytes(op->getOperandTypes());
  for (ArrayRef<int64_t> group : deviceGroups(std::move(*listed), hasChannel,
                                              globalDeviceIds, deviceCount)) {
    if (const int64_t *id = outsideMesh(group); id != group.end())
      return op->emitError() << "device id " << *id << " is outside the mesh's "
                             << deviceCount << " devices";
    decoded.groups.push_back(decodeGroup(group, axes));
  }

  // Each distinct digit set is priced once (a group's digits are its
  // coarsest factoring, so equal sets list equal digits); the op takes the
  // slowest.
  std::optional<int64_t> slowest;
  std::set<std::pair<std::vector<int64_t>, bool>> priced;
  for (const DecodedGroup &group : decoded.groups) {
    if (group.devices.size() < 2)
      continue;
    std::vector<int64_t> signature;
    for (const MeshDigit &digit : group.digits)
      llvm::append_range(
          signature,
          ArrayRef<int64_t>{(int64_t)digit.axis, digit.stride, digit.extent});
    for (size_t axis : group.axes)
      signature.push_back(-1 - (int64_t)axis);
    signature.push_back(group.devices.size());
    if (!priced.insert({signature, group.regular}).second)
      continue;

    std::vector<PrimitiveStep> steps;
    if (group.regular) {
      NormalizedCollective form =
          groupForm(decoded.kind, group.digits, decoded.bytes, elementBytes,
                    inputDim, outputDim);
      bool cached;
      CostCache::CollectiveEntry entry =
          priceNormalized(form, params, op->getContext(), cached);
      // Each digit takes one plain role, which the planner can always plan
      // when the extents divide what moves. StableHLO's verifier makes
      // reduce_scatter's and all_to_all's shapes divide by their group width
      // and rejects padded groups for them; all_gather and all_reduce need no
      // division.
      assert(entry.cost && "a regular group's collective can be planned");
      steps = *entry.steps;
    } else {
      steps.push_back(irregularStep(decoded.kind, group.axes,
                                    group.devices.size(), decoded.bytes,
                                    params));
    }
    int64_t latency = 0;
    for (const PrimitiveStep &step : steps)
      latency += step.isolatedDuration();
    if (slowest && latency <= *slowest)
      continue;
    slowest = latency;
    decoded.digits = group.digits;
    decoded.irregular = !group.regular;
    setChain(decoded, std::move(steps));
  }
  return decoded;
}

} // namespace mlir::enzyme::distributed
