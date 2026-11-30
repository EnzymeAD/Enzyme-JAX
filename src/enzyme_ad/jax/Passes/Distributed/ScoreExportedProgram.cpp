// distributed-score-exported-program: prices any partitioner's exported
// per-device StableHLO under the search's own cost model, so every
// partitioner's program is scored by one model. See the pass's description in
// Passes.td for what it reads and reports.
//
// The pipeline:
//  - prepare and diagnoseUnpriceable make a copy of the entry that can be
//    priced;
//  - scoreEntry cuts it into regions (ExportedRegions.h), prices them, and
//    decodes each collective (HloCollectiveDecoding.h);
//  - rollOut times the regions and collectives together on the search's
//    machine model, giving the overlap numbers: the makespan, the time
//    communication is hidden under compute, and the part of it that delays
//    compute (exposed);
//  - peakMemory gives the per-device memory numbers.

#include "src/enzyme_ad/jax/Dialect/Distributed/ComputeCost.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweredCommunication.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/MeshCostMetadata.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ExportedGraph.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ExportedModules.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ExportedRegions.h"
#include "src/enzyme_ad/jax/Passes/Distributed/HloCollectiveDecoding.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsEvents.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMachine.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMemory.h"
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
  std::optional<double> heavyThreshold;
  std::map<std::string, size_t> unknownOps;
  size_t skippedOps = 0;
};

// The rollout of a score's timeline. Times are nanoseconds.
//
// The serial time is the sum of the events' times alone, compute and
// communication, so that it bounds the makespan up to rounding. A
// collective's time alone is its planned price plus what the timeline adds
// to it, such as its traffic through the memory channel.
struct Overlap {
  double makespan = 0;
  // The kernel events' times alone, and the communication events'.
  double compute = 0;
  double communicationAlone = 0;
  // The kernel events' delay given to communication (SimResult::exposed).
  double exposed = 0;
  // Per collective of the score, its events' times alone and exposure.
  std::vector<double> aloneByCollective;
  std::vector<double> exposedByCollective;

  double serial() const { return compute + communicationAlone; }
};

// The overlap timeline: the score's regions and collective steps as the
// rollout's events, in program order.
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
//   read its operand's.
// A collective thus runs in the background from where the program issues it,
// under the regions before the one that waits for it, as does every region
// after that one on the stream.
struct Timeline {
  lns::EventList events;
  // Per collective of the score, the indices of its events.
  std::vector<SmallVector<unsigned>> collectiveEvents;
  // Per collective of the score, its first step's supplier, if any. For a
  // collective that moves nothing, the operand event its readers read.
  std::vector<std::optional<unsigned>> firstSuppliers;
};

Timeline buildTimeline(const Score &score, const lns::Machine &machine,
                       ArrayRef<double> finish) {
  Timeline timeline;
  timeline.collectiveEvents.resize(score.collectives.size());
  timeline.firstSuppliers.resize(score.collectives.size());
  DenseMap<Value, unsigned> producer;
  SmallVector<unsigned> regionEvents;
  auto eventsOf = [&](ValueRange values) {
    SmallVector<unsigned> events;
    for (Value value : values)
      if (auto it = producer.find(value); it != producer.end())
        events.push_back(it->second);
    llvm::sort(events);
    events.erase(llvm::unique(events), events.end());
    return events;
  };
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
  auto placeCollective = [&](unsigned index) {
    const ScoredCollective &collective = score.collectives[index];
    SmallVector<unsigned> operandEvents =
        eventsOf(collective.op->getOperands());
    if (collective.decoded.steps.empty()) {
      std::optional<unsigned> supplier = latest(operandEvents);
      timeline.firstSuppliers[index] = supplier;
      if (supplier)
        for (Value result : collective.op->getResults())
          producer[result] = *supplier;
      return;
    }
    SmallVector<unsigned> waits = operandEvents;
    if (unsigned before = score.cut.regionsBefore.lookup(collective.op))
      waits.push_back(regionEvents[before - 1]);
    std::optional<unsigned> supplier = latest(waits);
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
    for (Value result : collective.op->getResults())
      producer[result] = *supplier;
  };
  // The score's collectives are in program order, so each is placed once the
  // regions the program starts before it are.
  unsigned nextCollective = 0;
  auto placeCollectivesAfter = [&](unsigned regions) {
    for (; nextCollective < score.collectives.size() &&
           score.cut.regionsBefore.lookup(
               score.collectives[nextCollective].op) == regions;
         ++nextCollective)
      placeCollective(nextCollective);
  };

  // Per region, the results of the collectives it first receives.
  std::vector<SmallVector<Value>> received(score.cut.regions.size());
  for (const ScoredCollective &collective : score.collectives)
    if (auto it = score.cut.firstReceive.find(collective.op);
        it != score.cut.firstReceive.end() && it->second < received.size())
      llvm::append_range(received[it->second], collective.op->getResults());

  placeCollectivesAfter(0);
  for (auto [index, region] : llvm::enumerate(score.cut.regions)) {
    SmallVector<Value> reads(region.inputs);
    llvm::append_range(reads, received[index]);
    lns::KernelEvent kernel{region.latency, region.bytesIn + region.bytesOut,
                            eventsOf(reads)};
    unsigned event = timeline.events.events.size();
    timeline.events.events.push_back(
        {static_cast<unsigned>(index), std::nullopt, std::move(kernel)});
    regionEvents.push_back(event);
    for (Value output : region.outputs)
      producer[output] = event;
    placeCollectivesAfter(index + 1);
  }
  assert(nextCollective == score.collectives.size() &&
         "every collective is issued after some number of regions");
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
// the choice no longer changes.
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
  DenseMap<unsigned, double> exposedOf, aloneOf;
  for (const lns::EventRecord &event : record->events) {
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
//  - a region's output is held from its region to its last reader;
//  - a collective's output is a new buffer, held from the first region after
//    the collective (or the last region, if none follows) to its last reader;
//  - a collective's operands are held while it is in flight: through the
//    region before its first receive and at least at its own point. One
//    nothing receives is in flight to the last region;
//  - a value the entry returns is read at the last point.
// With donation, an argument the program returns updated shares its buffer
// with that result: the buffer is held at every point, as the argument's and
// then the result's, and the result adds nothing. No workload marks donation,
// so each result is paired with the first unmatched argument of its type,
// which pairs a training step's parameters and optimizer state with their
// updates whatever else (a loss, a batch) sits between them.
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

// Per argument of `entry`, the result it is donated to, if any.
SmallVector<std::optional<unsigned>> donations(func::FuncOp entry) {
  ArrayRef<Type> arguments = entry.getArgumentTypes();
  SmallVector<std::optional<unsigned>> donated(arguments.size());
  for (auto [result, type] : llvm::enumerate(entry.getResultTypes()))
    for (size_t argument = 0; argument < arguments.size(); ++argument)
      if (!donated[argument] && arguments[argument] == type) {
        donated[argument] = result;
        break;
      }
  return donated;
}

Memory peakMemory(const Score &score, func::FuncOp entry,
                  std::optional<uint64_t> capacity) {
  const RegionCut &cut = score.cut;
  unsigned last = cut.regions.empty() ? 0 : cut.regions.size() - 1;
  Block &body = entry.getBody().front();
  Operation *terminator = body.getTerminator();

  // A member's point is its region, and a collective's the first region
  // after it.
  auto pointOf = [&](Operation *op) -> unsigned {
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
  // The last point at which `op` reads its operands.
  auto readsUntil = [&](Operation *op) -> unsigned {
    if (op == terminator)
      return last;
    if (auto it = inFlightUntil.find(op); it != inFlightUntil.end())
      return it->second;
    return pointOf(op);
  };
  auto lastReader = [&](Value value) {
    unsigned point = 0;
    for (Operation *user : value.getUsers())
      point = std::max(point, readsUntil(body.findAncestorOpInBlock(*user)));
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

  SmallVector<std::optional<unsigned>> donatedTo = donations(entry);
  DenseSet<unsigned> donatedResults;
  for (auto [index, argument] : llvm::enumerate(entry.getArguments())) {
    double bytes = bytesOf(argument);
    memory.arguments += bytes;
    hold(plain, bytes, 0, last);
    hold(donated, bytes, 0, last);
    if (donatedTo[index]) {
      memory.donatedArguments += bytes;
      donatedResults.insert(*donatedTo[index]);
    }
  }
  for (Value result : terminator->getOperands())
    memory.results += bytesOf(result);

  // A value returned in a donated argument's buffer adds nothing there.
  auto donatedValue = [&](Value value) {
    return llvm::any_of(terminator->getOpOperands(), [&](OpOperand &use) {
      return use.get() == value &&
             donatedResults.contains(use.getOperandNumber());
    });
  };
  auto holdValue = [&](Value value, unsigned first) {
    double bytes = bytesOf(value);
    unsigned to = std::max(first, lastReader(value));
    hold(plain, bytes, first, to);
    if (!donatedValue(value))
      hold(donated, bytes, first, to);
  };
  for (auto [index, region] : llvm::enumerate(cut.regions))
    for (Value output : region.outputs)
      holdValue(output, index);
  for (const ScoredCollective &collective : score.collectives)
    for (Value result : collective.op->getResults())
      holdValue(result, pointOf(collective.op));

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
    lns::Machine machine = lns::Machine::build(setup->mesh, {});
    FailureOr<Overlap> overlap = rollOut(*score, machine, module);
    if (failed(overlap))
      return signalPassFailure();
    Memory memory = peakMemory(*score, copied, machine.capacity);
    if (failed(writeReport(reportJson(*score, *overlap, memory, copied),
                           this->report, module)))
      return signalPassFailure();
    if ((!graph.empty() || !modules.empty()) &&
        failed(exportProgram(*score, *overlap, machine, copied)))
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
                               const Memory &memory, func::FuncOp copied) {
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
             {"device_classes", 1}}},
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
