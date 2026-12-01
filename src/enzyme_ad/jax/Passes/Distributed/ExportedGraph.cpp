#include "src/enzyme_ad/jax/Passes/Distributed/ExportedGraph.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/ComputeCost.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/MeshCostMetadata.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsEvents.h"

#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

#include <map>
#include <set>

namespace mlir::enzyme::distributed {

namespace {

constexpr llvm::StringLiteral kSchema = "enzymexla.exported-graph/1";

std::string locationText(Location loc) {
  std::string text;
  llvm::raw_string_ostream os(text);
  loc.print(os);
  return text;
}

llvm::json::Array digitsJson(ArrayRef<MeshDigit> digits) {
  llvm::json::Array array;
  for (const MeshDigit &digit : digits)
    array.push_back(
        llvm::json::Array{(int64_t)digit.axis, digit.stride, digit.extent});
  return array;
}

template <typename Range> llvm::json::Array integersJson(Range &&values) {
  llvm::json::Array array;
  for (auto value : values)
    array.push_back((int64_t)value);
  return array;
}

double bytesOfTypes(TypeRange types) {
  double bytes = 0;
  for (Type type : types)
    bytes += staticTensorBytes(type).value_or(0);
  return bytes;
}

llvm::json::Object meshJson(PhysicalMeshOp mesh, const lns::Machine &machine) {
  SmallVector<PhysicalCommAxisType> axes = getPhysicalAxes(mesh);
  MeshCostParams params = meshCostParamsFromPhysicalMesh(mesh);
  llvm::json::Array axesJson;
  for (auto [index, axis] : llvm::enumerate(axes)) {
    std::optional<unsigned> inFlight = machine.inFlight[index];
    axesJson.push_back(
        llvm::json::Object{{"extent", (int64_t)axis.getExtent()},
                           {"id_stride", (int64_t)axis.getIdStride()},
                           {"bandwidth_bytes_per_ns", params.bandwidth[index]},
                           {"round_latency_ns", params.roundLatency[index]},
                           {"collectives_in_flight",
                            inFlight ? llvm::json::Value((int64_t)*inFlight)
                                     : llvm::json::Value(nullptr)}});
  }
  return llvm::json::Object{{"symbol", mesh.getSymName()},
                            {"device_target", mesh.getDeviceTarget()},
                            {"devices", getDenseDeviceCount(axes)},
                            {"launch_latency_ns", params.launchLatency},
                            {"axes", std::move(axesJson)}};
}

// Whether every group of `groups` is the same product of whole axes of the
// mesh with `axes`, and the groups cover the mesh: the case a simulator can
// express as network dimensions rather than as a list of groups.
bool isWholeAxes(ArrayRef<DecodedGroup> groups,
                 ArrayRef<PhysicalCommAxisType> axes) {
  if (groups.front().digits.empty())
    return false;
  int64_t devices = 0;
  for (const DecodedGroup &group : groups) {
    if (!group.regular || group.digits != groups.front().digits)
      return false;
    for (const MeshDigit &digit : group.digits)
      if (digit.stride != 1 || digit.extent != axes[digit.axis].getExtent())
        return false;
    devices += group.devices.size();
  }
  return devices == getDenseDeviceCount(axes);
}

// Whether every group of `groups` is regular on the same digits and together
// they cover the mesh's `devices`: the case where each chain step's groups
// follow from its atoms alone (stepGroups).
bool isOneDigitSet(ArrayRef<DecodedGroup> groups, int64_t devices) {
  int64_t covered = 0;
  for (const DecodedGroup &group : groups) {
    if (!group.regular || group.digits != groups.front().digits)
      return false;
    covered += group.devices.size();
  }
  return covered == devices;
}

// The distinct replica-group lists of the graph's collectives, numbered in
// the order first met, each written as first met.
class GroupSets {
public:
  explicit GroupSets(PhysicalMeshOp mesh) : axes(getPhysicalAxes(mesh)) {}

  // The index of `groups`' set. Lists equal up to group and member order
  // share a set, written in the order first met. Group order changes no
  // collective's meaning. Member order changes what all_gather,
  // reduce_scatter and all_to_all compute (which device holds which shard)
  // but not their cost, so a set's member order is that of its first op.
  unsigned indexOf(ArrayRef<DecodedGroup> groups) {
    std::vector<std::vector<int64_t>> sorted;
    for (const DecodedGroup &group : groups) {
      sorted.emplace_back(group.devices.begin(), group.devices.end());
      llvm::sort(sorted.back());
    }
    llvm::sort(sorted);
    std::string key;
    llvm::raw_string_ostream os(key);
    for (ArrayRef<int64_t> group : sorted) {
      llvm::interleave(group, os, ",");
      os << ";";
    }
    auto [it, inserted] = index.try_emplace(key, sets.size());
    if (inserted)
      sets.push_back(setJson(groups));
    return it->second;
  }

  llvm::json::Array take() { return std::move(sets); }

private:
  llvm::json::Object setJson(ArrayRef<DecodedGroup> groups) {
    llvm::json::Array groupsJson;
    std::set<size_t> axesUsed;
    for (const DecodedGroup &group : groups) {
      groupsJson.push_back(
          llvm::json::Object{{"devices", integersJson(group.devices)},
                             {"digits", digitsJson(group.digits)},
                             {"axes", integersJson(group.axes)},
                             {"regular", group.regular}});
      axesUsed.insert(group.axes.begin(), group.axes.end());
    }
    return llvm::json::Object{{"groups", std::move(groupsJson)},
                              {"axes", integersJson(axesUsed)},
                              {"whole_axes", isWholeAxes(groups, axes)}};
  }

  SmallVector<PhysicalCommAxisType> axes;
  llvm::StringMap<unsigned> index;
  llvm::json::Array sets;
};

// The groups of `step`: the devices that differ only in the digits of its
// atoms, each group listed by rising id, the groups by their first device.
SmallVector<SmallVector<int64_t>>
stepGroups(const PrimitiveStep &step, ArrayRef<PhysicalCommAxisType> axes) {
  // A group's first device has every one of the step's digits at 0.
  std::map<int64_t, SmallVector<int64_t>> byFirst;
  for (int64_t device = 0, count = getDenseDeviceCount(axes); device < count;
       ++device) {
    int64_t first = device;
    for (const StepAtom &atom : step.atoms) {
      int64_t idStride = axes[atom.axis].getIdStride();
      int64_t coordinate = device / idStride % axes[atom.axis].getExtent();
      int64_t digit = coordinate / atom.stride % atom.extent;
      first -= digit * atom.stride * idStride;
    }
    byFirst[first].push_back(device);
  }
  return llvm::to_vector(llvm::make_second_range(byFirst));
}

// The graph's nodes in program order, as the scorer's timeline places them
// (buildTimeline): the collectives issued before any region, then each region
// followed by the collectives issued after it.
class NodeList {
public:
  NodeList(const ExportedProgram &program, GroupSets &groupSets)
      : program(program), groupSets(groupSets),
        axes(getPhysicalAxes(program.mesh)),
        received(program.cut.regions.size()) {
    for (const GraphCollective &collective : program.collectives)
      if (auto it = program.cut.firstReceive.find(collective.op);
          it != program.cut.firstReceive.end() && it->second < received.size())
        llvm::append_range(received[it->second], collective.op->getResults());
  }

  llvm::json::Array build() {
    addCollectivesIssuedAfter(0);
    for (unsigned region = 0; region < program.cut.regions.size(); ++region) {
      addRegion(region);
      addCollectivesIssuedAfter(region + 1);
    }
    assert(nextCollective == program.collectives.size() &&
           "every collective is issued after some number of regions");
    return std::move(nodes);
  }

private:
  // The nodes producing `values`, rising, without repeats. Arguments,
  // constants and partition_id have none.
  SmallVector<int64_t> producersOf(ValueRange values) {
    SmallVector<int64_t> ids;
    for (Value value : values)
      if (auto it = producers.find(value); it != producers.end())
        llvm::append_range(ids, it->second);
    llvm::sort(ids);
    ids.erase(llvm::unique(ids), ids.end());
    return ids;
  }

  void addRegion(unsigned index) {
    const ExportedRegion &region = program.cut.regions[index];
    SmallVector<Value> reads(region.inputs);
    llvm::append_range(reads, received[index]);
    double flops = 0, bytes = 0;
    for (const auto &[computeClass, cost] : region.classes) {
      flops += cost.flops;
      bytes += cost.bytes;
    }
    const RegionModule &module =
        program.modules.modules[program.modules.moduleOf[index]];
    int64_t id = nodes.size();
    nodes.push_back(llvm::json::Object{
        {"id", id},
        {"kind", "compute"},
        {"region", (int64_t)index},
        {"module", module.id},
        {"duration_ns", region.latency},
        {"flops", flops},
        {"bytes", bytes},
        {"bytes_in", region.bytesIn},
        {"bytes_out", region.bytesOut},
        {"location", locationText(region.ops.front()->getLoc())},
        {"reads", integersJson(producersOf(reads))}});
    regionNodes.push_back(id);
    for (Value output : region.outputs)
      producers[output] = {id};
  }

  // The planner's chain in step order, with each step's time alone on the
  // timeline's machine (which adds memory traffic to the isolated duration).
  // A step's atoms name its groups only when the op's groups are one digit
  // set over the whole mesh. Otherwise (an irregular op, whose one step
  // stands for it on its slowest axis, or groups of several digit sets) each
  // step takes the op's own group set, `opGroupSet`. A permute's step has
  // none.
  llvm::json::Array chainJson(const DecodedCommunication &decoded,
                              std::optional<unsigned> opGroupSet,
                              bool stepsTakeOpGroups) {
    llvm::json::Array chain;
    for (auto [index, step] : llvm::enumerate(decoded.steps)) {
      llvm::json::Array digits;
      std::set<size_t> stepAxes;
      for (const StepAtom &atom : step.atoms) {
        digits.push_back(llvm::json::Array{
            (int64_t)atom.axis, (int64_t)atom.stride, (int64_t)atom.extent});
        stepAxes.insert(atom.axis);
      }
      llvm::json::Value groupSet = nullptr;
      if (stepsTakeOpGroups) {
        assert(opGroupSet && "only a grouped collective has the op's groups");
        groupSet = (int64_t)*opGroupSet;
      } else if (opGroupSet)
        groupSet = (int64_t)groupSets.indexOf(llvm::map_to_vector(
            stepGroups(step, axes),
            [&](ArrayRef<int64_t> group) { return decodeGroup(group, axes); }));
      lns::Event event{
          0, std::nullopt,
          lns::commEventOf(program.machine, step, index, decoded.irregular)};
      chain.push_back(llvm::json::Object{
          {"step", (int64_t)index},
          {"kind", toString(step.kind)},
          {"algorithm", toString(step.algorithm)},
          {"axes", integersJson(stepAxes)},
          {"digits", std::move(digits)},
          {"group_set", std::move(groupSet)},
          {"bytes_in", step.payloadIn},
          {"bytes_out", step.payloadOut},
          {"duration_ns", step.isolatedDuration()},
          {"alone_ns", lns::aloneSeconds(program.machine, event)}});
    }
    return chain;
  }

  void addCollectivesIssuedAfter(unsigned regions) {
    for (; nextCollective < program.collectives.size() &&
           program.cut.regionsBefore.lookup(
               program.collectives[nextCollective].op) == regions;
         ++nextCollective)
      addCollective(program.collectives[nextCollective]);
  }

  void addCollective(const GraphCollective &collective) {
    Operation *op = collective.op;
    const DecodedCommunication &decoded = *collective.decoded;
    if (decoded.steps.empty()) {
      SmallVector<int64_t> operandProducers = producersOf(op->getOperands());
      for (Value result : op->getResults())
        producers[result] = operandProducers;
      return;
    }
    int64_t id = nodes.size();
    unsigned before = program.cut.regionsBefore.lookup(op);
    llvm::json::Object node{
        {"id", id},
        {"op", decoded.kind},
        {"bytes_in", bytesOfTypes(op->getOperandTypes())},
        {"bytes_out", bytesOfTypes(op->getResultTypes())},
        {"reads", integersJson(producersOf(op->getOperands()))},
        {"issued_after", before ? llvm::json::Value(regionNodes[before - 1])
                                : llvm::json::Value(nullptr)},
        {"scorer_ns", decoded.latency},
        {"alone_ns", collective.alone},
        {"location", locationText(op->getLoc())}};
    if (auto permute = dyn_cast<stablehlo::CollectivePermuteOp>(op)) {
      SmallVector<int64_t> flat(
          permute.getSourceTargetPairs().getValues<int64_t>());
      llvm::json::Array pairs;
      for (size_t index = 0; index + 1 < flat.size(); index += 2)
        pairs.push_back(llvm::json::Array{flat[index], flat[index + 1]});
      node["kind"] = "permute";
      node["pairs"] = std::move(pairs);
      node["chain"] = chainJson(decoded, std::nullopt, false);
    } else {
      unsigned groupSet = groupSets.indexOf(decoded.groups);
      bool mixed = !decoded.irregular &&
                   !isOneDigitSet(decoded.groups, getDenseDeviceCount(axes));
      node["kind"] = "collective";
      node["group_set"] = (int64_t)groupSet;
      node["digits"] = digitsJson(decoded.digits);
      node["irregular"] = decoded.irregular;
      node["mixed"] = mixed;
      node["chain"] = chainJson(decoded, groupSet, decoded.irregular || mixed);
    }
    nodes.push_back(std::move(node));
    for (Value result : op->getResults())
      producers[result] = {id};
  }

  const ExportedProgram &program;
  GroupSets &groupSets;
  SmallVector<PhysicalCommAxisType> axes;
  // Per region, the results of the collectives it first receives.
  std::vector<SmallVector<Value>> received;
  // Per value, the nodes a reader of it reads.
  DenseMap<Value, SmallVector<int64_t>> producers;
  SmallVector<int64_t> regionNodes;
  unsigned nextCollective = 0;
  llvm::json::Array nodes;
};

llvm::json::Array modulesJson(const ExportedProgram &program) {
  llvm::json::Array array;
  for (const RegionModule &module : program.modules.modules)
    array.push_back(llvm::json::Object{
        {"id", module.id},
        {"key", toString(program.modules.key)},
        {"text_hash", module.textHash},
        {"representative", (int64_t)module.representative},
        {"regions", (int64_t)module.regions},
        {"price_ns", program.cut.regions[module.representative].latency}});
  return array;
}

// Prints `members` as one JSON object, each array member's elements compact
// on lines of their own and every other member compact on one line, so a
// reader can match one node per line.
void printGraph(llvm::raw_ostream &os,
                ArrayRef<std::pair<StringRef, llvm::json::Value>> members) {
  os << "{\n";
  for (auto [position, member] : llvm::enumerate(members)) {
    const auto &[key, value] = member;
    os << llvm::json::Value(key) << ": ";
    if (const llvm::json::Array *array = value.getAsArray()) {
      os << "[\n";
      for (auto [index, element] : llvm::enumerate(*array))
        os << element << (index + 1 < array->size() ? ",\n" : "\n");
      os << "]";
    } else {
      os << value;
    }
    os << (position + 1 < members.size() ? ",\n" : "\n");
  }
  os << "}\n";
}

} // namespace

LogicalResult writeExportedGraph(const ExportedProgram &program, StringRef path,
                                 Operation *errorAt) {
  GroupSets groupSets(program.mesh);
  llvm::json::Array nodes = NodeList(program, groupSets).build();
  std::pair<StringRef, llvm::json::Value> members[] = {
      {"schema", kSchema},
      {"time_unit", "ns"},
      {"program", llvm::json::Object{{"entry", program.entry},
                                     {"backend", program.backend}}},
      {"scorer", llvm::json::Object{{"headline", "overlap"},
                                    {"serial_ns", program.serial},
                                    {"overlap_ns", program.overlap}}},
      {"mesh", meshJson(program.mesh, program.machine)},
      {"group_sets", groupSets.take()},
      {"modules", modulesJson(program)},
      {"nodes", std::move(nodes)}};
  if (path == "-") {
    printGraph(llvm::outs(), members);
    return success();
  }
  std::error_code error;
  llvm::raw_fd_ostream os(path, error);
  if (error)
    return errorAt->emitError()
           << "can't write the graph to " << path << ": " << error.message();
  printGraph(os, members);
  return closeChecked(os, "graph", path, errorAt);
}

} // namespace mlir::enzyme::distributed
