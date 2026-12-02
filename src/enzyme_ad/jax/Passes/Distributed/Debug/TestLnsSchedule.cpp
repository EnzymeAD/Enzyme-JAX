#include "src/enzyme_ad/jax/Passes/Distributed/LnsRollout.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsSchedule.h"
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"
#include "src/enzyme_ad/jax/Passes/Distributed/TestEventLists.h"

#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_TESTLNSSCHEDULEPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

constexpr llvm::StringLiteral kEventsAttrName = "distributed.test_events";

std::string formatNumber(double value) {
  std::string text;
  llvm::raw_string_ostream(text) << llvm::format("%g", value);
  return text;
}

struct TestLnsSchedulePass
    : public impl::TestLnsSchedulePassBase<TestLnsSchedulePass> {
  using TestLnsSchedulePassBase::TestLnsSchedulePassBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    auto text = module->getAttrOfType<StringAttr>(kEventsAttrName);
    if (!text) {
      module.emitError() << "expects a '" << kEventsAttrName
                         << "' string attribute";
      return signalPassFailure();
    }
    EventListParser parser(module, /*issuePoints=*/true);
    if (failed(parser.parse(text.getValue())))
      return signalPassFailure();
    if (std::optional<StringRef> name = module.getSymName())
      module.emitRemark() << "events @" << *name;
    if (failed(
            reportTimes(module, parser.events, parser.machine, parser.names)))
      return signalPassFailure();
    if (schedule && failed(reportSchedule(module, parser)))
      return signalPassFailure();
  }

  // The list's schedule, and the list's times and held bytes in that order.
  LogicalResult reportSchedule(ModuleOp module, const EventListParser &parser) {
    const lns::EventList &events = parser.events;
    ArrayRef<std::string> names = parser.names;
    lns::ScheduleOptions options;
    options.window = window;
    options.fillThreshold = fillThreshold;
    options.feedbackPasses = feedbackPasses;
    options.steps = parser.steps;
    options.tileBytes = parser.outputBytes;
    if (parser.machine.capacity)
      options.capacity = double(*parser.machine.capacity);
    lns::Schedule scheduled = lns::schedule(events, parser.machine, options);
    lns::Schedule again = lns::schedule(events, parser.machine, options);
    if (again.order != scheduled.order ||
        again.holds.size() != scheduled.holds.size())
      return module.emitError("the schedule differs between two runs on the "
                              "list");

    auto namedList = [&](ArrayRef<std::pair<unsigned, double>> entries) {
      SmallVector<std::string> items;
      for (auto [event, value] : entries)
        items.push_back(names[event] + ": " + formatNumber(value));
      return llvm::join(items, " ");
    };
    auto describeHold = [&](const lns::ScheduleHold &hold) {
      std::string text = names[hold.head];
      if (hold.issueAfter)
        text += " after " + names[*hold.issueAfter];
      return text + ": " + formatNumber(hold.held);
    };
    for (auto [index, pass] : llvm::enumerate(scheduled.passes)) {
      module.emitRemark() << "pass " << index << " model "
                          << formatNumber(pass.modelTime) << " held "
                          << pass.holds.size() << " allowances ["
                          << namedList(pass.allowances) << "] bites ["
                          << namedList(pass.bites) << "]";
      for (const lns::ScheduleHold &hold : pass.holds)
        module.emitRemark()
            << "pass " << index << " hold " << describeHold(hold);
    }
    SmallVector<StringRef> order;
    for (unsigned kernel : scheduled.order)
      order.push_back(names[kernel]);
    module.emitRemark() << "chosen pass " << scheduled.chosen << " order ["
                        << llvm::join(order, " ") << "]";
    for (const lns::ScheduleHold &hold : scheduled.holds)
      module.emitRemark() << "hold " << describeHold(hold);
    lns::OrderMoves moves = lns::orderMoves(events, scheduled.order);
    module.emitRemark() << "moves " << moves.moved << " largest "
                        << moves.largestMove << " pairs broken "
                        << moves.pairsBroken << " of " << moves.pairs;

    lns::ScheduledList list = lns::scheduledList(events, scheduled);
    FailureOr<lns::CostRecord> record = lns::rollout(
        list.events, parser.machine, [&] { return module.emitError(); });
    if (failed(record))
      return failure();
    module.emitRemark()
        << "scheduled model "
        << formatNumber(
               lns::criticalPathModel(list.events, parser.machine).time)
        << " rollout " << formatNumber(record->time);
    SmallVector<double> scheduledBytes;
    for (unsigned original : list.original)
      scheduledBytes.push_back(parser.outputBytes[original]);
    module.emitRemark()
        << "held peak list "
        << formatNumber(lns::heldPeak(events, parser.outputBytes))
        << " scheduled "
        << formatNumber(lns::heldPeak(list.events, scheduledBytes));
    return success();
  }

  // The list's model and rollout times, and each event's.
  LogicalResult reportTimes(ModuleOp module, const lns::EventList &events,
                            const lns::Machine &machine,
                            ArrayRef<std::string> names) {
    lns::ModelRecord model = lns::criticalPathModel(events, machine);
    FailureOr<lns::CostRecord> record =
        lns::rollout(events, machine, [&] { return module.emitError(); });
    if (failed(record))
      return failure();
    module.emitRemark() << "model " << formatNumber(model.time) << " rollout "
                        << formatNumber(record->time);
    SmallVector<std::pair<double, double>> simulated(events.events.size());
    for (const lns::OpRecord &op : record->ops)
      simulated[op.event] = {op.start, op.finish};
    for (const lns::EventRecord &event : record->events)
      simulated[event.event] = {event.start, event.finish};
    auto namesOf = [&](ArrayRef<unsigned> events) {
      SmallVector<StringRef> named;
      for (unsigned event : events)
        named.push_back(names[event]);
      return llvm::join(named, " ");
    };
    module.emitRemark() << "model critical [" << namesOf(model.critical)
                        << "] rollout critical ["
                        << namesOf(record->criticalPath) << "]";
    for (auto [index, name] : llvm::enumerate(names))
      module.emitRemark() << name << ": model "
                          << formatNumber(model.start[index]) << " "
                          << formatNumber(model.finish[index]) << " rollout "
                          << formatNumber(simulated[index].first) << " "
                          << formatNumber(simulated[index].second);
    return success();
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
