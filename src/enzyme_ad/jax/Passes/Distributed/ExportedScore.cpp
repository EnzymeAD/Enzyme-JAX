#include "src/enzyme_ad/jax/Passes/Distributed/ExportedScore.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/ComputeCost.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweredCommunication.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/MeshCostMetadata.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsEvents.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsRollout.h"

#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"

#include <cmath>

namespace mlir::enzyme::distributed {

namespace {

// The overlap timeline: the score's regions and collective steps as the
// rollout's events, in the order the device issues them (walkIssueOrder).
//
// - Each region is a kernel event of its latency and boundary bytes, reading
//   the events that produce its inputs and those of the collectives it waits
//   for (RegionCut::firstReceive). Regions run on the operator stream in
//   program order.
// - Each collective's chain steps follow the region the program issues it
//   after, as communication events. Each later step's supplier is the step
//   before it. A communication event has one supplier, so the first step's is
//   whichever of that region and the events producing its operands finishes
//   last in `finish` (an earlier rollout's finish times), else the last
//   placed. A collective that moves nothing places no event, and its readers
//   read the operand event that finishes last.
// A collective thus runs in the background from where the program issues it,
// under the regions before the one that waits for it, as does every region
// after that one on the stream.
//
// A collective the device takes no part in places no event either. A
// collective held to a start time (rollOutClasses) gets a wait event: a
// communication event that moves nothing, released at 0 and ending at that
// time. Its first step's supplier is then the later of the wait and the
// supplier above, so the chain starts at the later of the device's own issue
// and the held time.
struct Timeline {
  lns::EventList events;
  // Per collective of the score, the indices of its events, without its wait.
  std::vector<SmallVector<unsigned>> collectiveEvents;
  // Per collective of the score, its first step's supplier, if any. For a
  // collective that moves nothing, the operand event its readers read.
  std::vector<std::optional<unsigned>> firstSuppliers;
  // Per collective of the score given a wait, which of the wait and its
  // first supplier the chain follows.
  std::vector<std::optional<unsigned>> heldSuppliers;
  // The wait events.
  DenseSet<unsigned> waitEvents;
};

Timeline buildTimeline(const Score &score, const lns::Machine &machine,
                       ArrayRef<double> finish, ArrayRef<int64_t> heldStarts) {
  Timeline timeline;
  timeline.collectiveEvents.resize(score.collectives.size());
  timeline.firstSuppliers.resize(score.collectives.size());
  timeline.heldSuppliers.resize(score.collectives.size());
  // The event of `events` that finishes last in `finish`, else the last
  // placed.
  auto latest = [&](ArrayRef<unsigned> events) -> std::optional<unsigned> {
    if (events.empty())
      return std::nullopt;
    if (finish.empty())
      return *llvm::max_element(events);
    return *llvm::max_element(
        events, [&](unsigned a, unsigned b) { return finish[a] < finish[b]; });
  };
  auto addRegion = [&](unsigned index, ArrayRef<unsigned> reads) {
    const ExportedRegion &region = score.cut.regions[index];
    unsigned event = timeline.events.events.size();
    timeline.events.events.push_back(
        {index, std::nullopt,
         lns::KernelEvent{region.latency, region.bytesIn + region.bytesOut,
                          SmallVector<unsigned>(reads)}});
    return event;
  };
  auto addCollective = [&](unsigned index, ArrayRef<unsigned> operandEvents,
                           std::optional<unsigned> issuedAfter) {
    const ScoredCollective &collective = score.collectives[index];
    unsigned step = score.cut.regions.size() + index;
    if (collective.decoded.steps.empty() || !collective.takesPart) {
      std::optional<unsigned> supplier = latest(operandEvents);
      timeline.firstSuppliers[index] = supplier;
      return supplier ? SmallVector<unsigned>{*supplier}
                      : SmallVector<unsigned>();
    }
    SmallVector<unsigned> waits(operandEvents);
    if (issuedAfter)
      waits.push_back(*issuedAfter);
    std::optional<unsigned> supplier = latest(waits);
    timeline.firstSuppliers[index] = supplier;
    if (heldStarts[index] > 0) {
      lns::CommEvent comm{/*chainIndex=*/0,
                          PrimitiveKind::LocalSlice,
                          heldStarts[index],
                          std::vector<double>(machine.axisLink.size(), 0),
                          /*meshDigits=*/{},
                          /*supplier=*/std::nullopt};
      unsigned wait = timeline.events.events.size();
      timeline.waitEvents.insert(wait);
      timeline.events.events.push_back({step, std::nullopt, std::move(comm)});
      waits.assign({wait});
      if (supplier)
        waits.push_back(*supplier);
      supplier = latest(waits);
      timeline.heldSuppliers[index] = supplier;
    }
    for (auto [chainIndex, primitive] :
         llvm::enumerate(collective.decoded.steps)) {
      lns::CommEvent comm = lns::commEventOf(machine, primitive, chainIndex,
                                             collective.decoded.irregular);
      comm.supplier = supplier;
      supplier = timeline.events.events.size();
      timeline.collectiveEvents[index].push_back(*supplier);
      timeline.events.events.push_back({step, std::nullopt, std::move(comm)});
    }
    return SmallVector<unsigned>{*supplier};
  };
  walkIssueOrder(score.cut,
                 llvm::map_to_vector(score.collectives,
                                     [](const ScoredCollective &collective) {
                                       return collective.op;
                                     }),
                 addRegion, addCollective);
  return timeline;
}

// How many times rollOut rebuilds the timeline to settle the suppliers of
// collectives with several events to wait for. One rebuild settles every
// program whose late operands don't depend on another such choice.
constexpr unsigned kSupplierRounds = 8;

// Times the score's timeline with the rollout on `machine`. A collective
// must wait for its operands' events and for the region it is issued after,
// but a communication event waits on one supplier, so the timeline is rebuilt
// with each collective's latest-finishing such event as its supplier until
// the choice no longer changes. `heldStarts` are buildTimeline's.
FailureOr<Overlap> rollOut(const Score &score, const lns::Machine &machine,
                           ArrayRef<int64_t> heldStarts, Operation *errorAt) {
  Timeline timeline;
  FailureOr<lns::CostRecord> record = failure();
  std::vector<double> finish;
  for (unsigned round = 0; round < kSupplierRounds; ++round) {
    Timeline next = buildTimeline(score, machine, finish, heldStarts);
    if (round > 0 && next.firstSuppliers == timeline.firstSuppliers &&
        next.heldSuppliers == timeline.heldSuppliers)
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
  DenseMap<unsigned, double> exposedOf, aloneOf;
  for (const lns::EventRecord &event : record->events) {
    if (timeline.waitEvents.contains(event.event)) {
      overlap.waiting += event.exposed;
      continue;
    }
    double alone =
        lns::aloneSeconds(machine, timeline.events.events[event.event]);
    exposedOf[event.event] = event.exposed;
    aloneOf[event.event] = alone;
    overlap.exposed += event.exposed;
    overlap.communicationAlone += alone;
  }
  for (const lns::OpRecord &op : record->ops)
    overlap.compute += op.alone;
  for (ArrayRef<unsigned> events : timeline.collectiveEvents) {
    double alone = 0, exposed = 0;
    for (unsigned event : events) {
      alone += aloneOf.lookup(event);
      exposed += exposedOf.lookup(event);
    }
    overlap.aloneByCollective.push_back(alone);
    overlap.exposedByCollective.push_back(exposed);
  }
  for (std::optional<unsigned> supplier : timeline.firstSuppliers)
    overlap.issueTimes.push_back(supplier ? finish[*supplier] : 0);
  return overlap;
}

// How many rounds rollOutClasses may take before it gives up.
constexpr size_t kClassRounds = 256;

// Times every device class's program (rollOut), one device of each class
// standing for all of them. Collectives with the same id in several classes
// (DeviceClass::collectiveIds) that those classes take part in are one
// collective: it is held until the last of them issues it, so each class that
// issues it earlier first waits for that time (buildTimeline's wait events).
//
// The issue times and the held times depend on each other, so the classes are
// rolled out in rounds, each holding every shared collective to its latest
// issue in the round before. The rounds settle once no held time moves by
// more than the nanosecond they round to.
//  - For the first half of kClassRounds, the held time is taken afresh each
//    round: contention in the rollout can let a later round issue earlier,
//    and a held time kept as the latest ever seen would then hold a
//    collective to a time no class issues it at.
//  - Contention can also make fresh held times alternate without settling,
//    so after that the held times only rise, which settles.
// A guard of kClassRounds rounds reports a fault in the simulation otherwise.
FailureOr<std::vector<Overlap>> rollOutClasses(ArrayRef<Score> scores,
                                               ArrayRef<DeviceClass> classes,
                                               const lns::Machine &machine,
                                               Operation *errorAt) {
  // Per shared collective, its (class, collective index) per class taking
  // part in it.
  std::map<unsigned, SmallVector<std::pair<unsigned, unsigned>>> shared;
  for (auto [classIndex, score] : llvm::enumerate(scores))
    for (auto [index, collective] : llvm::enumerate(score.collectives))
      if (collective.takesPart && !collective.decoded.steps.empty())
        if (auto it = classes[classIndex].collectiveIds.find(collective.op);
            it != classes[classIndex].collectiveIds.end())
          shared[it->second].push_back({classIndex, index});
  for (auto it = shared.begin(); it != shared.end();)
    it = it->second.size() > 1 ? std::next(it) : shared.erase(it);

  // Per shared collective, the start time it is held to.
  std::map<unsigned, int64_t> heldTo;
  // Per class, per collective of its score, the start time it waits for; 0
  // when it issues the collective last.
  std::vector<std::vector<int64_t>> heldStarts;
  for (const Score &score : scores)
    heldStarts.emplace_back(score.collectives.size(), 0);
  for (size_t round = 0; round < kClassRounds; ++round) {
    std::vector<Overlap> overlaps;
    for (auto [score, classHeldStarts] : llvm::zip_equal(scores, heldStarts)) {
      FailureOr<Overlap> overlap =
          rollOut(score, machine, classHeldStarts, errorAt);
      if (failed(overlap))
        return failure();
      overlaps.push_back(std::move(*overlap));
    }
    if (shared.empty())
      return overlaps;
    bool settled = round > 0;
    bool rising = round >= kClassRounds / 2;
    for (const auto &[id, members] : shared) {
      double latest = 0;
      for (auto [classIndex, index] : members)
        latest = std::max(latest, overlaps[classIndex].issueTimes[index]);
      int64_t &held = heldTo[id];
      int64_t next = std::llround(latest);
      if (rising)
        next = std::max(next, held);
      settled &= std::abs(next - held) <= 1;
      held = next;
      for (auto [classIndex, index] : members)
        heldStarts[classIndex][index] =
            held > overlaps[classIndex].issueTimes[index] + 1 ? held : 0;
    }
    if (settled)
      return overlaps;
  }
  return errorAt->emitError()
         << "the device classes' collectives didn't settle on start times in "
         << kClassRounds << " rounds";
}

FailureOr<Score> scoreEntry(func::FuncOp copied, CostSetup setup,
                            unsigned devices, const ScoringOptions &options) {
  Score score;
  setup = scoringCostSetup(setup, options);
  if (options.referenceSeconds > 0)
    score.heavyThreshold = setup.target.heavyThreshold;
  score.setup = setup;
  score.devices = devices;
  score.cut = cutRegions(copied);
  FailureOr<RegionPricingStats> stats =
      priceRegions(score.cut, setup, options.normalizeOffsets);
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

} // namespace

CostSetup scoringCostSetup(CostSetup setup, const ScoringOptions &options) {
  if (options.referenceSeconds > 0)
    setup.target.heavyThreshold =
        heavyTierThreshold(options.referenceSeconds * 1e9, options.heavyShare);
  return setup;
}

size_t ProgramScore::criticalClass() const {
  return std::distance(
      overlaps.begin(),
      llvm::max_element(overlaps, [](const Overlap &a, const Overlap &b) {
        return a.makespan < b.makespan;
      }));
}

FailureOr<ProgramScore>
scoreDeviceClasses(std::vector<DeviceClass> classes, const CostSetup &setup,
                   unsigned devices, const ScoringOptions &options,
                   const lns::Machine &machine, Operation *errorAt) {
  ProgramScore program;
  for (const DeviceClass &deviceClass : classes) {
    FailureOr<Score> score =
        scoreEntry(deviceClass.entry, setup, devices, options);
    if (failed(score))
      return failure();
    for (ScoredCollective &collective : score->collectives)
      collective.takesPart =
          takesPart(collective.op, collective.decoded, deviceClass.devices);
    program.scores.push_back(std::move(*score));
  }
  FailureOr<std::vector<Overlap>> overlaps =
      rollOutClasses(program.scores, classes, machine, errorAt);
  if (failed(overlaps))
    return failure();
  program.overlaps = std::move(*overlaps);
  program.classes = std::move(classes);
  return program;
}

FailureOr<ProgramScore> scoreProgram(ModuleOp module, func::FuncOp entry,
                                     const CostSetup &setup, unsigned devices,
                                     const ScoringOptions &options,
                                     const lns::Machine &machine,
                                     Operation *errorAt) {
  return scoreDeviceClasses(splitDeviceClasses(module, entry, devices), setup,
                            devices, options, machine, errorAt);
}

} // namespace mlir::enzyme::distributed
