// distributed-score-exported-program: prices any partitioner's exported
// per-device StableHLO under the search's own cost model, so every
// partitioner's program is scored by one model. See the pass's description in
// Passes.td for what it reads and reports.

#include "src/enzyme_ad/jax/Dialect/Distributed/ComputeCost.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweredCommunication.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/MeshCostMetadata.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ExportedRegions.h"
#include "src/enzyme_ad/jax/Passes/Distributed/HloCollectiveDecoding.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsEvents.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMachine.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsRollout.h"
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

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

// Makes `entry` the copy's one public function, inlines every call, and
// simplifies the copy as a kernel module is simplified. The inliner then
// drops the functions nothing calls any more, our export's global wrapper
// around the entry among them.
LogicalResult prepare(ModuleOp copy, func::FuncOp entry) {
  for (auto function : copy.getOps<func::FuncOp>())
    function.setVisibility(function == entry
                               ? SymbolTable::Visibility::Public
                               : SymbolTable::Visibility::Private);
  PassManager passManager(copy.getContext());
  passManager.addPass(createInlinerPass(
      /*opPipelines=*/{}, /*defaultPipelineBuilder=*/[](OpPassManager &) {}));
  passManager.addPass(createCSEPass());
  GreedyRewriteConfig canonicalizeConfig;
  canonicalizeConfig.setRegionSimplificationLevel(
      GreedySimplifyRegionLevel::Disabled);
  passManager.addPass(createCanonicalizerPass(canonicalizeConfig));
  return passManager.run(copy);
}

bool hasStaticShape(Type type) {
  auto shaped = dyn_cast<ShapedType>(type);
  return !shaped || shaped.hasStaticShape();
}

// Whether `value` depends on the device that computes it.
bool dependsOnPartitionId(Value value) {
  SetVector<Operation *> slice;
  BackwardSliceOptions options;
  options.inclusive = true;
  (void)getBackwardSlice(value, &slice, options);
  return llvm::any_of(slice, [](Operation *op) {
    return isa<stablehlo::PartitionIdOp, stablehlo::ReplicaIdOp>(op);
  });
}

// Emits an error at each op of `entry` scoring can't price, and fails if
// there is one. Collective kinds are left to the decoder.
LogicalResult diagnoseUnpriceable(func::FuncOp entry) {
  bool failed = false;
  entry.walk([&](Operation *op) {
    auto fail = [&](const Twine &message) {
      op->emitError() << "exported-program scoring can't price " << message;
      failed = true;
    };
    if (isa<stablehlo::WhileOp>(op))
      return fail("stablehlo.while: its body would be priced per iteration");
    if (isa<stablehlo::CaseOp, stablehlo::IfOp>(op)) {
      if (dependsOnPartitionId(op->getOperand(0)))
        return fail(op->getName().getStringRef() +
                    " on partition_id: each device class takes its own branch");
      return fail(op->getName().getStringRef() +
                  " on data: its branch is not known statically");
    }
    if (isa<func::CallOp>(op))
      return fail("a call left after inlining");
    // A terminator returns what an earlier op already reported.
    if (op->hasTrait<OpTrait::IsTerminator>())
      return;
    if (!llvm::all_of(op->getOperandTypes(), hasStaticShape) ||
        !llvm::all_of(op->getResultTypes(), hasStaticShape))
      return fail("non-static shapes");
  });
  return success(!failed);
}

// A collective of the entry with its decoded price.
struct ScoredCollective {
  Operation *op;
  DecodedCommunication decoded;
};

// Everything the report says.
struct Score {
  CostSetup setup;
  unsigned devices;
  RegionCut cut;
  RegionPricingStats stats;
  std::vector<ScoredCollective> collectives;
  double compute = 0;
  double communication = 0;
  std::optional<double> heavyThreshold;
  std::map<std::string, size_t> unknownOps;
  size_t skippedOps = 0;
};

// The rollout of a score's timeline. Times are nanoseconds.
struct Overlap {
  double makespan = 0;
  // The kernel events' times alone, and the communication events'.
  double compute = 0;
  double communicationAlone = 0;
  // The kernel events' delay given to communication (SimResult::exposed).
  double exposed = 0;
  // Per collective of the score, its events' exposure.
  std::vector<double> exposedByCollective;
};

// The overlap timeline: the score's regions and collective steps as the
// rollout's events, in canonical order.
//
// - Each region is a kernel event of its latency and boundary bytes, reading
//   the events that produce its inputs.
// - Each collective's chain steps follow, as communication events, once every
//   event producing its operands is placed. Each later step's supplier is the
//   step before it. A communication event has one supplier, so the first
//   step's is the operand event that finishes last in `finish` (an earlier
//   rollout's finish times), else the last placed. A collective that moves
//   nothing places no event, and its readers read its operand's.
// Regions run on the operator stream in canonical order (depth, then program
// order), and communication runs in the background from its supplier's
// finish, so every program is scheduled by one rule whatever order its
// exporter wrote it in.
struct Timeline {
  lns::EventList events;
  // Per collective of the score, the indices of its events.
  std::vector<SmallVector<unsigned>> collectiveEvents;
  // Per collective of the score, its first step's supplier, if any.
  std::vector<std::optional<unsigned>> firstSuppliers;
};

Timeline buildTimeline(const Score &score, const lns::Machine &machine,
                       ArrayRef<double> finish) {
  Timeline timeline;
  timeline.collectiveEvents.resize(score.collectives.size());
  timeline.firstSuppliers.resize(score.collectives.size());
  DenseMap<Value, unsigned> producer;
  auto eventsOf = [&](ValueRange values) {
    SmallVector<unsigned> events;
    for (Value value : values)
      if (auto it = producer.find(value); it != producer.end())
        events.push_back(it->second);
    llvm::sort(events);
    events.erase(llvm::unique(events), events.end());
    return events;
  };
  // A collective is ready once no region it reads from is still unplaced.
  SmallVector<unsigned> pending;
  for (unsigned index = 0; index < score.collectives.size(); ++index)
    pending.push_back(index);
  DenseSet<unsigned> placedRegions;
  DenseSet<Operation *> placedCollectives;
  auto ready = [&](const ScoredCollective &collective) {
    for (Value operand : collective.op->getOperands()) {
      Operation *def = operand.getDefiningOp();
      if (!def)
        continue;
      if (auto it = score.cut.regionOf.find(def);
          it != score.cut.regionOf.end() && !placedRegions.contains(it->second))
        return false;
      if (isRegionBoundary(def) && !placedCollectives.contains(def))
        return false;
    }
    return true;
  };
  auto placeCollective = [&](unsigned index) {
    const ScoredCollective &collective = score.collectives[index];
    SmallVector<unsigned> suppliers = eventsOf(collective.op->getOperands());
    std::optional<unsigned> supplier;
    if (!suppliers.empty())
      supplier =
          finish.empty()
              ? suppliers.back()
              : *llvm::max_element(suppliers, [&](unsigned a, unsigned b) {
                  return finish[a] < finish[b];
                });
    timeline.firstSuppliers[index] = supplier;
    for (auto [chainIndex, step] : llvm::enumerate(collective.decoded.steps)) {
      lns::CommEvent comm = lns::commEventOf(machine, step, chainIndex);
      comm.supplier = supplier;
      supplier = timeline.events.events.size();
      timeline.collectiveEvents[index].push_back(*supplier);
      timeline.events.events.push_back(
          {static_cast<unsigned>(score.cut.regions.size() + index),
           std::nullopt, std::move(comm)});
    }
    if (supplier)
      for (Value result : collective.op->getResults())
        producer[result] = *supplier;
    placedCollectives.insert(collective.op);
  };
  auto placeReady = [&] {
    bool placed = true;
    while (placed) {
      placed = false;
      for (unsigned *it = pending.begin(); it != pending.end();) {
        if (!ready(score.collectives[*it])) {
          ++it;
          continue;
        }
        placeCollective(*it);
        it = pending.erase(it);
        placed = true;
      }
    }
  };

  placeReady();
  for (auto [index, region] : llvm::enumerate(score.cut.regions)) {
    lns::KernelEvent kernel{region.latency, region.bytesIn + region.bytesOut,
                            eventsOf(region.inputs)};
    unsigned event = timeline.events.events.size();
    timeline.events.events.push_back(
        {static_cast<unsigned>(index), std::nullopt, std::move(kernel)});
    for (Value output : region.outputs)
      producer[output] = event;
    placedRegions.insert(index);
    placeReady();
  }
  assert(pending.empty() && "every collective reads only placed events");
  return timeline;
}

// How many times rollOut rebuilds the timeline to settle the suppliers of
// collectives with several operand events. One rebuild settles every program
// whose late operands don't depend on another such choice.
constexpr unsigned kSupplierRounds = 8;

// Times the score's timeline with the rollout on `machine`. A collective
// reading several events must wait for all of them, but a communication event
// waits on one supplier, so the timeline is rebuilt with each such
// collective's latest-finishing operand event as its supplier until the
// choice no longer changes.
FailureOr<Overlap> rollOut(const Score &score, const lns::Machine &machine,
                           Operation *errorAt) {
  Timeline timeline;
  FailureOr<lns::CostRecord> record = failure();
  std::vector<double> finish;
  for (unsigned round = 0; round < kSupplierRounds; ++round) {
    Timeline next = buildTimeline(score, machine, finish);
    if (round > 0 && next.firstSuppliers == timeline.firstSuppliers)
      break;
    timeline = std::move(next);
    record = lns::rollout(timeline.events, machine,
                          [&] { return errorAt->emitError(); });
    if (failed(record))
      return failure();
    finish.assign(timeline.events.events.size(), 0);
    for (const lns::OpRecord &op : record->ops)
      finish[op.event] = op.finish;
    for (const lns::EventRecord &event : record->events)
      finish[event.event] = event.finish;
  }
  Overlap overlap;
  overlap.makespan = record->time;
  DenseMap<unsigned, double> exposedOf;
  for (const lns::EventRecord &event : record->events) {
    exposedOf[event.event] = event.exposed;
    overlap.exposed += event.exposed;
    overlap.communicationAlone +=
        lns::aloneSeconds(machine, timeline.events.events[event.event]);
  }
  for (const lns::OpRecord &op : record->ops)
    overlap.compute += op.alone;
  for (ArrayRef<unsigned> events : timeline.collectiveEvents) {
    double exposed = 0;
    for (unsigned event : events)
      exposed += exposedOf.lookup(event);
    overlap.exposedByCollective.push_back(exposed);
  }
  return overlap;
}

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
    groups[it->second].serial += decoded.latency;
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

  void runOnOperation() override {
    ModuleOp module = getOperation();
    FailureOr<CostSetup> setup = resolveCostSetup(module);
    if (failed(setup))
      return signalPassFailure(); // Diagnostic already emitted.
    if (failed(findScoringEntry(module, entry)))
      return signalPassFailure();

    OwningOpRef<ModuleOp> copy = module.clone();
    func::FuncOp copied = *findScoringEntry(*copy, entry);
    if (failed(prepare(*copy, copied)))
      return signalPassFailure();
    unsigned devices = getDenseDeviceCount(getPhysicalAxes(setup->mesh));
    // The reference sums top-level ops, so it too needs a program without
    // loops or branches.
    if (failed(diagnoseUnpriceable(copied)))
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

    FailureOr<Score> score = scoreEntry(copied, *setup, devices);
    if (failed(score))
      return signalPassFailure();
    FailureOr<Overlap> overlap =
        rollOut(*score, lns::Machine::build(setup->mesh, {}), module);
    if (failed(overlap))
      return signalPassFailure();
    if (failed(writeReport(reportJson(*score, *overlap, copied), this->report,
                           module)))
      signalPassFailure();
  }

private:
  FailureOr<Score> scoreEntry(func::FuncOp copied, CostSetup setup,
                              unsigned devices) {
    Score score;
    if (referenceSeconds > 0) {
      score.heavyThreshold =
          heavyTierThreshold(referenceSeconds * 1e9, heavyShare);
      setup.target.heavyThreshold = score.heavyThreshold;
    }
    score.setup = setup;
    score.devices = devices;
    score.cut = cutRegions(copied);
    FailureOr<RegionPricingStats> stats =
        priceRegions(score.cut, setup, normalizeOffsets);
    if (failed(stats))
      return failure();
    score.stats = *stats;
    for (const ExportedRegion &region : score.cut.regions)
      score.compute += region.latency;

    MeshCostParams params = meshCostParamsFromPhysicalMesh(setup.mesh);
    for (Operation &op : copied.getBody().front().without_terminator()) {
      if (isHloCommunication(&op)) {
        FailureOr<DecodedCommunication> decoded =
            decodeHloCommunication(&op, setup.mesh, params);
        if (failed(decoded))
          return failure();
        score.communication += decoded->latency;
        score.collectives.push_back({&op, std::move(*decoded)});
        continue;
      }
      // Constants and partition_id are no region's members (ExportedRegions.h).
      if (op.hasTrait<OpTrait::ConstantLike>() ||
          isa<stablehlo::PartitionIdOp>(op))
        continue;
      std::optional<OpCost> cost = costOp(&op);
      if (!cost)
        ++score.skippedOps;
      else if (cost->unknown)
        ++score.unknownOps[op.getName().getStringRef().str()];
    }
    return score;
  }

  llvm::json::Value reportJson(const Score &score, const Overlap &overlap,
                               func::FuncOp copied) {
    size_t irregular =
        llvm::count_if(score.collectives, [](const ScoredCollective &c) {
          return c.decoded.irregular;
        });
    llvm::json::Object unknownOps;
    for (const auto &[name, count] : score.unknownOps)
      unknownOps[name] = (int64_t)count;
    double serial = score.compute + score.communication;
    return llvm::json::Object{
        {"schema", kSchema},
        {"program",
         llvm::json::Object{
             {"entry", copied.getSymName()},
             {"devices", (int64_t)score.devices},
             {"mesh", PhysicalMeshOp(score.setup.mesh).getSymName()},
             {"backend", score.setup.backend->name()},
             {"device_classes", 1}}},
        {"headline", "overlap"},
        {"time", llvm::json::Object{{"overlap", seconds(overlap.makespan)},
                                    {"serial", seconds(serial)}}},
        {"serial",
         llvm::json::Object{{"compute", seconds(score.compute)},
                            {"communication", seconds(score.communication)}}},
        {"compute_by_class", computeByClass(score)},
        // The tail after the last region is idle but given to no event.
        {"overlap",
         llvm::json::Object{
             {"compute", seconds(overlap.compute)},
             {"communication_alone", seconds(overlap.communicationAlone)},
             {"exposed_communication", seconds(overlap.exposed)},
             {"idle", seconds(overlap.makespan - overlap.compute)}}},
        {"collectives", collectivesJson(score, overlap)},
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
