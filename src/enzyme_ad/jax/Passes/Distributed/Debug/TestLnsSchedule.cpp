#include "src/enzyme_ad/jax/Passes/Distributed/LnsRollout.h"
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
