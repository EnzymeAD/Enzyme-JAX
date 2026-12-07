// distributed-score-exported-program: prices any partitioner's exported
// per-device StableHLO under the search's own cost model, so every
// partitioner's program is scored by one model. See the pass's description in
// Passes.td for what it reads and reports.
//
// The pipeline:
//  - prepareForScoring and diagnoseUnpriceable (ExportedRegions.h) make a copy
//    of the entry that can be priced;
//  - scoreDeviceClasses (ExportedScore.h) splits it into device classes,
//    prices each class's regions and collectives, and times them together,
//    giving the overlap numbers;
//  - peakMemory gives the per-device memory numbers.

#include "src/enzyme_ad/jax/Dialect/Distributed/ComputeCost.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweredCommunication.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/MeshCostMetadata.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ExportedDeviceClasses.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ExportedGraph.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ExportedModules.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ExportedRegions.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ExportedScore.h"
#include "src/enzyme_ad/jax/Passes/Distributed/FusionViews.h"
#include "src/enzyme_ad/jax/Passes/Distributed/HloCollectiveDecoding.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsEvents.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMachine.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMemory.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsRollout.h"
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"
#include "src/enzyme_ad/jax/Passes/Distributed/RegionBuffers.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

#include <cmath>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_SCOREEXPORTEDPROGRAMPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

constexpr llvm::StringLiteral kSchema = "enzymexla.exported-score/1";

// The model's times are nanoseconds; the report's are seconds.
double seconds(double nanoseconds) { return nanoseconds * 1e-9; }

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

llvm::json::Object classJson(const ClassCost &cost) {
  return llvm::json::Object{{"seconds", seconds(cost.latency)},
                            {"ops", (int64_t)cost.ops},
                            {"flops", cost.flops},
                            {"bytes", cost.bytes}};
}

llvm::json::Object computeByClass(const Score &score) {
  std::map<ComputeClass, ClassCost> total;
  for (const ExportedRegion &region : score.cut.regions)
    for (const auto &[computeClass, cost] : region.classes) {
      ClassCost &sum = total[computeClass];
      sum.latency += cost.latency;
      sum.ops += cost.ops;
      sum.flops += cost.flops;
      sum.bytes += cost.bytes;
    }
  llvm::json::Object object;
  for (const auto &[computeClass, cost] : total)
    object[toString(computeClass)] = classJson(cost);
  return object;
}

// The collectives grouped by kind, digits and bytes, in first-met order.
llvm::json::Array collectivesJson(const Score &score, const Overlap &overlap) {
  struct Group {
    const DecodedCommunication *first;
    size_t count = 0;
    double serial = 0;
    double exposed = 0;
  };
  std::vector<Group> groups;
  llvm::StringMap<size_t> index;
  for (auto [position, collective] : llvm::enumerate(score.collectives)) {
    const DecodedCommunication &decoded = collective.decoded;
    std::string key;
    llvm::raw_string_ostream os(key);
    os << decoded.kind << " " << decoded.bytes << " " << decoded.irregular;
    for (const MeshDigit &digit : decoded.digits)
      os << " " << digit.axis << "," << digit.stride << "," << digit.extent;
    // An irregular group has no digits, and a permute's digits leave out its
    // shares: their priced steps tell them apart.
    for (const PrimitiveStep &step : decoded.steps)
      os << " " << step.isolatedDuration();
    auto [it, inserted] = index.try_emplace(key, groups.size());
    if (inserted)
      groups.push_back({&decoded});
    ++groups[it->second].count;
    groups[it->second].serial += overlap.aloneByCollective[position];
    groups[it->second].exposed += overlap.exposedByCollective[position];
  }
  llvm::json::Array array;
  for (const Group &group : groups) {
    const DecodedCommunication &decoded = *group.first;
    std::set<size_t> axes;
    for (const PrimitiveStep &step : decoded.steps)
      for (const StepAtom &atom : step.atoms)
        axes.insert(atom.axis);
    // A regular group is the product of its digits; an irregular one is
    // priced as one atom of its size.
    int64_t groupSize = 1;
    if (decoded.irregular)
      groupSize = decoded.steps.front().atoms.front().extent;
    else if (!decoded.summary)
      for (const MeshDigit &digit : decoded.digits)
        groupSize *= digit.extent;
    array.push_back(llvm::json::Object{
        {"kind", decoded.kind},
        {"digits", digitsJson(decoded.digits)},
        {"axes", llvm::json::Array(llvm::map_range(
                     axes, [](size_t axis) { return (int64_t)axis; }))},
        {"group_size", decoded.summary ? llvm::json::Value(nullptr)
                                       : llvm::json::Value(groupSize)},
        {"count", (int64_t)group.count},
        {"bytes", decoded.bytes},
        {"serial_seconds", seconds(group.serial)},
        {"exposed_seconds", seconds(group.exposed)},
        {"irregular", decoded.irregular}});
  }
  return array;
}

// The representatives with the largest latency times multiplicity.
llvm::json::Array topJson(const Score &score, unsigned top) {
  SmallVector<unsigned> representatives;
  for (auto [index, region] : llvm::enumerate(score.cut.regions))
    if (region.representative == index)
      representatives.push_back(index);
  auto weight = [&](unsigned index) {
    const ExportedRegion &region = score.cut.regions[index];
    return region.latency * region.multiplicity;
  };
  llvm::stable_sort(representatives, [&](unsigned a, unsigned b) {
    return weight(a) > weight(b);
  });
  llvm::json::Array array;
  for (unsigned index : ArrayRef(representatives).take_front(top)) {
    const ExportedRegion &region = score.cut.regions[index];
    llvm::json::Array classes;
    for (const auto &[computeClass, cost] : region.classes)
      classes.push_back(toString(computeClass));
    array.push_back(llvm::json::Object{
        {"region", (int64_t)index},
        {"seconds", seconds(region.latency)},
        {"share", score.compute > 0 ? weight(index) / score.compute : 0.0},
        {"multiplicity", (int64_t)region.multiplicity},
        {"ops", (int64_t)region.ops.size()},
        {"classes", std::move(classes)},
        {"location", locationText(region.ops.front()->getLoc())}});
  }
  return array;
}

llvm::json::Object heavyJson(const Score &score, double share,
                             double referenceSeconds) {
  if (!score.heavyThreshold)
    return llvm::json::Object{
        {"share", share},         {"reference_seconds", nullptr},
        {"threshold", nullptr},   {"regions", nullptr},
        {"invocations", nullptr}, {"coverage", nullptr}};
  size_t regions = 0, invocations = 0;
  double covered = 0;
  for (auto [index, region] : llvm::enumerate(score.cut.regions)) {
    if (!isBigTicket(region, *score.heavyThreshold))
      continue;
    ++regions;
    covered += region.latency;
    invocations += region.representative == index;
  }
  return llvm::json::Object{
      {"share", share},
      {"reference_seconds", referenceSeconds},
      {"threshold", seconds(*score.heavyThreshold)},
      {"regions", (int64_t)regions},
      {"invocations", (int64_t)invocations},
      {"coverage", score.compute > 0 ? covered / score.compute : 0.0}};
}

// Peak memory per device, by the plan search's memory rules applied to exact
// local types (LnsMemory.h). The points are the regions in program order, so
// a value is held where the program has it live:
//  - an argument is held at every point;
//  - a region's output (RegionBuffers.h) is held from its region to its last
//    reader;
//  - a collective's output is a new buffer, held from the first region after
//    the collective (or the last region, if none follows) to its last reader;
//  - a collective's operands are held while it is in flight: through the
//    region before its first receive and at least at its own point. One
//    nothing receives is in flight to the last region;
//  - a value the entry returns is read at the last point;
//  - a region's own buffers (RegionBuffers.h), the values it makes and reads
//    itself, are held op by op within it, so its point also holds the most
//    they hold at one of its ops;
//  - a fused view that is not materialized (FusionViews.h) is no buffer: its
//    readers read its input, which is held until the last of them;
//  - a stablehlo.optimization_barrier's result is the buffer of the value it
//    passes through, as XLA gives it: when that value is held by a rule above,
//    the result adds nothing and that value is held until the last reader of
//    either, and counts as donated when the result is returned donated. So is
//    the result of a dynamic_update_slice that writes in place
//    (updatesInPlace, ComputeCost.h, judged on the whole entry), whose buffer
//    is the value it updates. An argument's first update copies it.
// With donation, an argument the program returns updated shares its buffer
// with that result: the buffer is held at every point, as the argument's and
// then the result's, and the result adds nothing. peakMemory's `donors` gives,
// per result, the argument donated to it (declaredDonations); nothing else is
// donated.
struct Memory {
  double peak = 0;
  double peakDonated = 0;
  // The region at the fullest point without donation.
  unsigned peakRegion = 0;
  double arguments = 0;
  double results = 0;
  double donatedArguments = 0;
  std::optional<uint64_t> capacity;
};

// The most bytes `buffers`, a region's own, hold at one of its ops.
double buffersHeld(const ExportedRegion &region,
                   ArrayRef<RegionBuffer> buffers) {
  SmallVector<double> live(region.ops.size() + 1, 0);
  for (const RegionBuffer &buffer : buffers) {
    double bytes = staticTensorBytes(buffer.value.getType()).value_or(0);
    live[buffer.first] += bytes;
    live[buffer.last + 1] -= bytes;
  }
  double held = 0, most = 0;
  for (double change : ArrayRef<double>(live).drop_back()) {
    held += change;
    most = std::max(most, held);
  }
  return most;
}

Memory peakMemory(const Score &score, func::FuncOp entry,
                  ArrayRef<std::optional<unsigned>> donors,
                  std::optional<uint64_t> capacity) {
  const RegionCut &cut = score.cut;
  unsigned last = cut.regions.empty() ? 0 : cut.regions.size() - 1;
  Block &body = entry.getBody().front();
  Operation *terminator = body.getTerminator();
  FusedViews views;
  SmallVector<RegionMemory> regionMemory;
  for (const ExportedRegion &region : cut.regions)
    regionMemory.push_back(regionBuffers(region.ops, views));

  // A member's point is its region, and a collective's the first region
  // after it.
  auto pointOf = [&](Operation *op) -> unsigned {
    if (op == terminator)
      return last;
    if (auto it = cut.regionOf.find(op); it != cut.regionOf.end())
      return it->second;
    return std::min(cut.regionsBefore.lookup(op), last);
  };
  // Per collective, the last point it is in flight: the region before its
  // first receive. One nothing receives is read only by the return, if at
  // all, so it is in flight to the last point.
  DenseMap<Operation *, unsigned> inFlightUntil;
  for (const ScoredCollective &collective : score.collectives) {
    Operation *op = collective.op;
    unsigned until = last;
    if (auto it = cut.firstReceive.find(op); it != cut.firstReceive.end())
      until = it->second > 0 ? std::min(it->second - 1, last) : 0;
    inFlightUntil[op] = std::max(pointOf(op), until);
  }
  auto readerOf = [&](OpOperand *read) {
    return body.findAncestorOpInBlock(*read->getOwner());
  };
  // The last point at which `read` reads its value.
  auto readsUntil = [&](OpOperand *read) -> unsigned {
    Operation *op = readerOf(read);
    if (auto it = inFlightUntil.find(op); it != inFlightUntil.end())
      return it->second;
    return pointOf(op);
  };
  // The last point reading `value`, through the views of it that hold no
  // buffer (FusionViews.h).
  auto lastReader = [&](Value value) {
    unsigned point = 0;
    for (OpOperand *read : views.viewedReads(value))
      point = std::max(point, readsUntil(read));
    return point;
  };

  Memory memory;
  memory.capacity = capacity;
  // Bytes held over [first, last] points, as a difference array.
  SmallVector<double> plain(last + 2, 0), donated(last + 2, 0);
  auto hold = [](SmallVector<double> &held, double bytes, unsigned first,
                 unsigned to) {
    held[first] += bytes;
    held[to + 1] -= bytes;
  };
  auto bytesOf = [](Value value) {
    return staticTensorBytes(value.getType()).value_or(0);
  };

  for (BlockArgument argument : entry.getArguments()) {
    double bytes = bytesOf(argument);
    memory.arguments += bytes;
    hold(plain, bytes, 0, last);
    hold(donated, bytes, 0, last);
  }
  DenseSet<unsigned> donatedResults;
  for (auto [result, argument] : llvm::enumerate(donors))
    if (argument) {
      memory.donatedArguments += bytesOf(entry.getArgument(*argument));
      donatedResults.insert(result);
    }
  for (Value result : terminator->getOperands())
    memory.results += bytesOf(result);

  // A value returned in a donated argument's buffer adds nothing there. A
  // returned alias view (FusionViews.h) is its input's buffer.
  auto donatedValue = [&](Value value) {
    return llvm::any_of(terminator->getOpOperands(), [&](OpOperand &use) {
      Value returned = use.get();
      for (Operation *op = returned.getDefiningOp(); op && isAliasView(op);
           op = returned.getDefiningOp())
        returned = op->getOperand(0);
      return returned == value &&
             donatedResults.contains(use.getOperandNumber());
    });
  };
  // The values the rules above hold, and per such value, the last point a
  // result passing its buffer on (a barrier's or an in-place update's) is
  // read.
  DenseSet<Value> heldValues;
  for (const RegionMemory &region : regionMemory)
    heldValues.insert(region.outputs.begin(), region.outputs.end());
  for (const ScoredCollective &collective : score.collectives)
    heldValues.insert(collective.op->getResults().begin(),
                      collective.op->getResults().end());
  auto passedValue = [](Value value) {
    while (true) {
      if (auto barrier =
              value.getDefiningOp<stablehlo::OptimizationBarrierOp>())
        value = barrier->getOperand(cast<OpResult>(value).getResultNumber());
      else if (auto update =
                   value.getDefiningOp<stablehlo::DynamicUpdateSliceOp>();
               update && updatesInPlace(update))
        value = updatedBuffer(update);
      else
        return value;
    }
  };
  auto heldElsewhere = [&](Value value) {
    Value passed = passedValue(value);
    return passed != value &&
           (isa<BlockArgument>(passed) || heldValues.contains(passed));
  };
  // The results passing a buffer on that their region doesn't hold
  // (RegionMemory::outputs leaves them out): those its outputs list or that
  // are read past it through views.
  SmallVector<std::pair<Value, unsigned>> passingOutputs;
  for (auto [index, region] : llvm::enumerate(cut.regions))
    for (Operation *op : region.ops)
      for (Value result : op->getResults())
        if (passedValue(result) != result &&
            (llvm::is_contained(region.outputs, result) ||
             lastReader(result) > index))
          passingOutputs.push_back({result, index});
  DenseMap<Value, unsigned> aliasLastReader;
  // Values whose buffer is returned, through a result passing it on, in a
  // donated argument's buffer.
  DenseSet<Value> donatedThroughAlias;
  for (auto [output, index] : passingOutputs)
    if (heldElsewhere(output)) {
      unsigned &point = aliasLastReader[passedValue(output)];
      if (donatedValue(output))
        donatedThroughAlias.insert(passedValue(output));
      point = std::max(point, lastReader(output));
    }
  auto holdValue = [&](Value value, unsigned first) {
    double bytes = bytesOf(value);
    unsigned to =
        std::max({first, lastReader(value), aliasLastReader.lookup(value)});
    hold(plain, bytes, first, to);
    if (!donatedValue(value) && !donatedThroughAlias.contains(value))
      hold(donated, bytes, first, to);
  };
  for (auto [index, region] : llvm::enumerate(regionMemory))
    for (Value output : region.outputs)
      holdValue(output, index);
  for (auto [output, index] : passingOutputs)
    if (!heldElsewhere(output))
      holdValue(output, index);
  for (const ScoredCollective &collective : score.collectives)
    for (Value result : collective.op->getResults())
      holdValue(result, pointOf(collective.op));
  // A buffer is never returned, so donation doesn't change it.
  for (auto [index, region] : llvm::enumerate(cut.regions)) {
    double bytes = buffersHeld(region, regionMemory[index].buffers);
    hold(plain, bytes, index, index);
    hold(donated, bytes, index, index);
  }

  double held = 0, heldDonated = 0;
  for (unsigned point = 0; point <= last; ++point) {
    held += plain[point];
    heldDonated += donated[point];
    if (held > memory.peak) {
      memory.peak = held;
      memory.peakRegion = point;
    }
    memory.peakDonated = std::max(memory.peakDonated, heldDonated);
  }
  return memory;
}

llvm::json::Object memoryJson(const Memory &memory) {
  auto fits = [&](double peak) -> llvm::json::Value {
    if (!memory.capacity)
      return nullptr;
    return lns::memoryOverflow({peak}, *memory.capacity) == 0;
  };
  return llvm::json::Object{
      {"peak", memory.peak},
      {"peak_region", (int64_t)memory.peakRegion},
      {"peak_donated", memory.peakDonated},
      {"capacity", memory.capacity
                       ? llvm::json::Value((int64_t)*memory.capacity)
                       : llvm::json::Value(nullptr)},
      {"fits", fits(memory.peak)},
      {"fits_donated", fits(memory.peakDonated)},
      {"arguments", memory.arguments},
      {"donated_arguments", memory.donatedArguments},
      {"results", memory.results}};
}

// Writes `report` to `path`, or to stdout when it is empty.
LogicalResult writeReport(const llvm::json::Value &report, StringRef path,
                          Operation *errorAt) {
  if (path.empty()) {
    llvm::outs() << llvm::formatv("{0:2}", report) << "\n";
    return success();
  }
  std::error_code error;
  llvm::raw_fd_ostream os(path, error);
  if (error)
    return errorAt->emitError()
           << "can't write the report to " << path << ": " << error.message();
  os << llvm::formatv("{0:2}", report) << "\n";
  return success();
}

struct ScoreExportedProgramPass
    : public impl::ScoreExportedProgramPassBase<ScoreExportedProgramPass> {
  using ScoreExportedProgramPassBase::ScoreExportedProgramPassBase;

  void getDependentDialects(DialectRegistry &registry) const override {
    ScoreExportedProgramPassBase::getDependentDialects(registry);
    addScoringPreparationDialects(registry);
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    FailureOr<CostSetup> setup = resolveCostSetup(module);
    if (failed(setup))
      return signalPassFailure(); // Diagnostic already emitted.
    if (failed(findScoringEntry(module, entry)))
      return signalPassFailure();

    if (failed(checkExportOptions()))
      return signalPassFailure();

    OwningOpRef<ModuleOp> copy = module.clone();
    func::FuncOp copied = *findScoringEntry(*copy, entry);
    if (failed(prepareForScoring(*copy, copied)))
      return signalPassFailure();
    unsigned devices = getDenseDeviceCount(getPhysicalAxes(setup->mesh));
    // The reference sums top-level ops, so it too needs a program without
    // loops or branches.
    if (failed(diagnoseUnpriceable(
            copied, referenceOnly ? std::nullopt : std::optional(devices))))
      return signalPassFailure();

    if (referenceOnly) {
      double total = rooflineNanoseconds(copied, setup->target.device);
      llvm::json::Object report{
          {"schema", kSchema},
          {"reference",
           llvm::json::Object{{"roofline_seconds", seconds(total)},
                              {"devices", (int64_t)devices},
                              {"seconds", seconds(total / devices)}}}};
      if (failed(writeReport(std::move(report), this->report, module)))
        signalPassFailure();
      return;
    }
    // The decoder checks this per collective; a program without collectives
    // is checked here, as its regions are priced per device all the same.
    if (auto partitions =
            module->getAttrOfType<IntegerAttr>("mhlo.num_partitions"))
      if (partitions.getInt() != devices) {
        module.emitError() << "the program has " << partitions.getInt()
                           << " partitions but the mesh has " << devices
                           << " devices";
        return signalPassFailure();
      }

    std::vector<DeviceClass> classes =
        splitDeviceClasses(*copy, copied, devices);
    if (classes.size() > 1 && (!graph.empty() || !modules.empty())) {
      module.emitError() << "graph and modules need a program of one device "
                            "class, not "
                         << classes.size();
      return signalPassFailure();
    }
    lns::Machine machine = lns::Machine::build(setup->mesh, {});
    FailureOr<ProgramScore> program = scoreDeviceClasses(
        std::move(classes), *setup, devices,
        {normalizeOffsets, referenceSeconds, heavyShare}, machine, module);
    if (failed(program))
      return signalPassFailure();
    std::vector<Memory> memories;
    for (auto [score, deviceClass] :
         llvm::zip_equal(program->scores, program->classes)) {
      FailureOr<SmallVector<std::optional<unsigned>>> donors =
          declaredDonations(deviceClass.entry);
      if (failed(donors))
        return signalPassFailure();
      memories.push_back(
          peakMemory(score, deviceClass.entry, *donors, machine.capacity));
    }
    if (failed(writeReport(classesReportJson(*program, memories), this->report,
                           module)))
      return signalPassFailure();
    if ((!graph.empty() || !modules.empty()) &&
        failed(exportProgram(program->scores.front(), program->overlaps.front(),
                             machine, program->classes.front().entry)))
      signalPassFailure();
  }

private:
  // The export options are user input, so they are checked here:
  //  - graph and modules need a full score;
  //  - the graph can't share its file or stdout with the report.
  LogicalResult checkExportOptions() {
    if (modulesKey != "pricing" && modulesKey != "text")
      return getOperation().emitError()
             << "modules-key is pricing or text, not '" << modulesKey << "'";
    if (graph.empty() && modules.empty())
      return success();
    if (referenceOnly)
      return getOperation().emitError()
             << "graph and modules need a full score, not reference-only";
    if (!graph.empty() && graph == report)
      return getOperation().emitError()
             << "graph and report are both written to '" << graph << "'";
    if (graph == "-" && report.empty())
      return getOperation().emitError()
             << "graph=- prints the graph to stdout, so report needs a path";
    return success();
  }

  // Writes the graph and modules options' outputs from the score
  // (ExportedGraph.h, ExportedModules.h).
  LogicalResult exportProgram(const Score &score, const Overlap &overlap,
                              const lns::Machine &machine,
                              func::FuncOp copied) {
    // Regions share a module only where the scorer shares their price, so
    // without normalized offsets the pricing key is the text key.
    ModuleKey key = modulesKey == "text" || !normalizeOffsets
                        ? ModuleKey::Text
                        : ModuleKey::Pricing;
    FailureOr<RegionModules> regionModules =
        collectRegionModules(score.cut, score.setup, key);
    if (failed(regionModules))
      return failure();
    if (!modules.empty() &&
        failed(writeRegionModules(*regionModules, score.cut, score.setup.mesh,
                                  modules, getOperation())))
      return failure();
    if (graph.empty())
      return success();
    SmallVector<GraphCollective> collectives;
    for (auto [collective, alone] :
         llvm::zip_equal(score.collectives, overlap.aloneByCollective))
      collectives.push_back({collective.op, &collective.decoded, alone});
    ExportedProgram program{score.cut,
                            collectives,
                            *regionModules,
                            score.setup.mesh,
                            machine,
                            copied.getSymName(),
                            score.setup.backend->name(),
                            overlap.serial(),
                            overlap.makespan};
    return writeExportedGraph(program, graph, getOperation());
  }

  // The report of a program priced per device class. Its program-wide
  // sections are those of the critical class, the one finishing last, so its
  // headline is the program's; its memory is that of the class with the
  // highest peak. A program of several classes also lists each class's
  // devices, times and peak.
  llvm::json::Object classesReportJson(const ProgramScore &program,
                                       ArrayRef<Memory> memories) {
    ArrayRef<Score> scores = program.scores;
    ArrayRef<Overlap> overlaps = program.overlaps;
    ArrayRef<DeviceClass> classes = program.classes;
    size_t critical = program.criticalClass();
    auto fullest = std::distance(
        memories.begin(),
        llvm::max_element(memories, [](const Memory &a, const Memory &b) {
          return a.peak < b.peak;
        }));
    llvm::json::Object report =
        reportJson(scores[critical], overlaps[critical], memories[fullest],
                   classes[critical].entry, classes.size());
    if (classes.size() == 1)
      return report;
    llvm::json::Array classesJson;
    for (auto [deviceClass, overlap, memory] :
         llvm::zip_equal(classes, overlaps, memories))
      classesJson.push_back(llvm::json::Object{
          {"devices", llvm::json::Array(deviceClass.devices)},
          {"overlap", seconds(overlap.makespan)},
          {"serial", seconds(overlap.serial())},
          {"waiting", seconds(overlap.waiting)},
          {"peak", memory.peak}});
    report["classes"] = std::move(classesJson);
    return report;
  }

  llvm::json::Object reportJson(const Score &score, const Overlap &overlap,
                                const Memory &memory, func::FuncOp copied,
                                size_t deviceClasses) {
    size_t irregular =
        llvm::count_if(score.collectives, [](const ScoredCollective &c) {
          return c.decoded.irregular;
        });
    llvm::json::Object unknownOps;
    for (const auto &[name, count] : score.unknownOps)
      unknownOps[name] = (int64_t)count;
    return llvm::json::Object{
        {"schema", kSchema},
        {"program",
         llvm::json::Object{
             {"entry", copied.getSymName()},
             {"devices", (int64_t)score.devices},
             {"mesh", PhysicalMeshOp(score.setup.mesh).getSymName()},
             {"backend", score.setup.backend->name()},
             {"device_classes", (int64_t)deviceClasses}}},
        {"headline", "overlap"},
        {"time", llvm::json::Object{{"overlap", seconds(overlap.makespan)},
                                    {"serial", seconds(overlap.serial())}}},
        {"serial", llvm::json::Object{{"compute", seconds(overlap.compute)},
                                      {"communication",
                                       seconds(overlap.communicationAlone)}}},
        {"compute_by_class", computeByClass(score)},
        // The tail after the last region is idle but given to no event.
        {"overlap",
         llvm::json::Object{
             {"compute", seconds(overlap.compute)},
             {"communication_alone", seconds(overlap.communicationAlone)},
             {"exposed_communication", seconds(overlap.exposed)},
             {"idle", seconds(overlap.makespan - overlap.compute)}}},
        {"collectives", collectivesJson(score, overlap)},
        {"memory", memoryJson(memory)},
        {"top", topJson(score, top)},
        {"backend",
         llvm::json::Object{
             {"name", score.setup.backend->name()},
             {"regions", (int64_t)score.cut.regions.size()},
             {"unique_text", (int64_t)score.stats.uniqueText},
             {"unique_normalized", (int64_t)score.stats.uniqueNormalized},
             {"invocations", (int64_t)score.stats.invocations},
             {"cache_hits", (int64_t)score.stats.cacheHits},
             {"heavy", heavyJson(score, heavyShare, referenceSeconds)}}},
        {"diagnostics",
         llvm::json::Object{{"irregular_collectives", (int64_t)irregular},
                            {"unknown_ops", std::move(unknownOps)},
                            {"skipped_ops", (int64_t)score.skippedOps}}}};
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
