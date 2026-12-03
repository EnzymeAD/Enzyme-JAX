#include "src/enzyme_ad/jax/Passes/Distributed/LnsSimulation.h"
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

#include <cmath>

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_TESTLNSSIMULATIONPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

constexpr llvm::StringLiteral kTimelineAttrName = "distributed.test_timeline";
constexpr llvm::StringLiteral kMomentsAttrName =
    "distributed.test_moments_per_activity";

std::string formatNumber(double value) {
  std::string text;
  llvm::raw_string_ostream(text) << llvm::format("%g", value);
  return text;
}

/// Reads the timeline grammar of the pass description into an lns::Timeline,
/// keeping the activities' names for the remarks. Every error is emitted on
/// the module.
class TimelineParser {
public:
  explicit TimelineParser(ModuleOp module) : module(module) {}

  LogicalResult parse(StringRef text) {
    SmallVector<StringRef> statements;
    text.split(statements, ';', /*MaxSplit=*/-1, /*KeepEmpty=*/false);
    for (StringRef statement : statements) {
      SmallVector<StringRef> tokens;
      llvm::SplitString(statement, tokens);
      if (tokens.empty())
        continue;
      if (failed(parseStatement(tokens)))
        return failure();
    }
    return success();
  }

  lns::Timeline timeline;
  SmallVector<std::string> names;

private:
  LogicalResult fail(const Twine &message) {
    module.emitError(message);
    return failure();
  }

  LogicalResult parseStatement(ArrayRef<StringRef> tokens) {
    StringRef keyword = tokens.front();
    if (keyword == "channel" || keyword == "link")
      return parseChannel(tokens);
    if (keyword == "op" || keyword == "event")
      return parseActivity(tokens);
    return fail("unknown keyword '" + keyword + "'");
  }

  LogicalResult parseNumber(StringRef token, double &value) {
    if (token.getAsDouble(value) || !std::isfinite(value))
      return fail("'" + token + "' is not a number");
    return success();
  }

  /// `channel <name> <capacity>` or `link <name> <capacity> [in-flight <n>]`.
  LogicalResult parseChannel(ArrayRef<StringRef> tokens) {
    lns::Service service;
    service.link = tokens[0] == "link";
    if (service.link && tokens.size() == 5 && tokens[3] == "in-flight") {
      unsigned count;
      if (tokens[4].getAsInteger(10, count) || count == 0)
        return fail("link '" + tokens[1] +
                    "' needs a positive integer after 'in-flight', got '" +
                    tokens[4] + "'");
      service.inFlight = count;
    } else if (tokens.size() != 3) {
      return fail(service.link
                      ? "expected 'link <name> <capacity> [in-flight <n>]'"
                      : "expected 'channel <name> <capacity>'");
    }
    double capacity;
    if (failed(parseNumber(tokens[2], capacity)))
      return failure();
    if (capacity <= 0)
      return fail("channel '" + tokens[1] + "' needs a capacity above 0");
    if (!channels.try_emplace(tokens[1], timeline.capacity.size()).second)
      return fail("channel '" + tokens[1] + "' is defined twice");
    timeline.capacity.push_back(capacity);
    timeline.service.push_back(service);
    return success();
  }

  /// `op <name> seconds <s> [clause]...` or `event <name> [clause]...`, where
  /// each clause is a keyword and one value, and each keyword appears at most
  /// once.
  LogicalResult parseActivity(ArrayRef<StringRef> tokens) {
    if (tokens.size() < 2)
      return fail("expected a name after '" + tokens[0] + "'");
    StringRef name = tokens[1];
    lns::Activity activity;
    activity.isOperator = tokens[0] == "op";
    ArrayRef<StringRef> clauses = tokens.drop_front(2);
    if (activity.isOperator) {
      if (clauses.size() < 2 || clauses[0] != "seconds")
        return fail("expected 'seconds <s>' after operator '" + name + "'");
      double seconds;
      if (failed(parseNumber(clauses[1], seconds)))
        return failure();
      if (seconds < 0)
        return fail("operator '" + name + "' has negative seconds");
      if (seconds > 0)
        activity.cap = 1.0 / seconds;
      clauses = clauses.drop_front(2);
    }
    llvm::StringSet<> seenKeywords;
    for (; !clauses.empty(); clauses = clauses.drop_front(2)) {
      StringRef keyword = clauses[0];
      if (keyword != "uses" && keyword != "after" &&
          (activity.isOperator || (keyword != "latency" && keyword != "issue")))
        return fail("unknown keyword '" + keyword + "' in '" + name + "'");
      if (!seenKeywords.insert(keyword).second)
        return fail("'" + keyword + "' appears twice in '" + name + "'");
      if (clauses.size() < 2)
        return fail("expected a value after '" + keyword + "' in '" + name +
                    "'");
      StringRef value = clauses[1];
      if (keyword == "latency") {
        if (failed(parseNumber(value, activity.latency)))
          return failure();
        if (activity.latency < 0)
          return fail("event '" + name + "' has negative latency");
      } else if (keyword == "uses") {
        if (failed(parseUses(name, activity.isOperator, value, activity.uses)))
          return failure();
      } else if (keyword == "issue") {
        if (failed(parseIssue(name, value, activity)))
          return failure();
      } else if (failed(parseAfter(name, value, activity))) {
        return failure();
      }
    }
    if (!activity.isOperator && activity.uses.empty())
      return fail("event '" + name + "' uses no channel");
    if (!activityIndex.try_emplace(name, timeline.activities.size()).second)
      return fail("activity '" + name + "' is defined twice");
    timeline.activities.push_back(std::move(activity));
    names.push_back(name.str());
    return success();
  }

  LogicalResult parseUses(StringRef name, bool isOperator, StringRef list,
                          SmallVectorImpl<lns::Use> &uses) {
    SmallVector<StringRef> items;
    list.split(items, ',');
    for (StringRef item : items) {
      auto [channelName, weightText] = item.split(':');
      auto channel = channels.find(channelName);
      if (channel == channels.end())
        return fail("unknown channel '" + channelName + "' in '" + name + "'");
      if (isOperator && timeline.service[channel->second].link)
        return fail("operator '" + name + "' uses link '" + channelName +
                    "'; only events use links");
      double weight;
      if (failed(parseNumber(weightText, weight)))
        return failure();
      if (weight <= 0)
        return fail("'" + name + "' needs bytes above 0 on '" + channelName +
                    "'");
      uses.push_back({channel->second, weight});
    }
    return success();
  }

  /// Names already defined are earlier activities, so a name not yet in
  /// `activityIndex` is unknown or later.
  LogicalResult parseAfter(StringRef name, StringRef list,
                           lns::Activity &activity) {
    SmallVector<StringRef> items;
    list.split(items, ',');
    if (!activity.isOperator && items.size() > 1)
      return fail("event '" + name + "' has more than one supplier");
    for (StringRef item : items) {
      auto earlier = activityIndex.find(item);
      if (earlier == activityIndex.end())
        return fail("'" + name + "' is after '" + item +
                    "', which is not an earlier activity");
      if (activity.isOperator)
        activity.waitsOn.push_back(earlier->second);
      else
        activity.supplier = earlier->second;
    }
    return success();
  }

  /// An event's issue point: an earlier operator.
  LogicalResult parseIssue(StringRef name, StringRef operatorName,
                           lns::Activity &activity) {
    auto earlier = activityIndex.find(operatorName);
    if (earlier == activityIndex.end() ||
        !timeline.activities[earlier->second].isOperator)
      return fail("event '" + name + "' is issued after '" + operatorName +
                  "', which is not an earlier operator");
    activity.issueAfter = earlier->second;
    return success();
  }

  ModuleOp module;
  llvm::StringMap<unsigned> channels;
  llvm::StringMap<unsigned> activityIndex;
};

struct TestLnsSimulationPass
    : public impl::TestLnsSimulationPassBase<TestLnsSimulationPass> {
  using TestLnsSimulationPassBase::TestLnsSimulationPassBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    auto text = module->getAttrOfType<StringAttr>(kTimelineAttrName);
    if (!text) {
      module.emitError() << "expects a '" << kTimelineAttrName
                         << "' string attribute";
      return signalPassFailure();
    }
    unsigned moments = lns::kDefaultMomentsPerActivity;
    if (Attribute attr = module->getAttr(kMomentsAttrName)) {
      auto value = dyn_cast<IntegerAttr>(attr);
      if (!value || value.getValue().isNegative() ||
          !value.getValue().isIntN(32)) {
        module.emitError() << "expects '" << kMomentsAttrName
                           << "' to be a non-negative integer";
        return signalPassFailure();
      }
      moments = value.getValue().getZExtValue();
    }

    TimelineParser parser(module);
    if (failed(parser.parse(text.getValue())))
      return signalPassFailure();
    lns::SimResult result = lns::simulate(parser.timeline, moments);
    if (result.failure) {
      module.emitError(*result.failure);
      return signalPassFailure();
    }

    module.emitRemark() << "time " << formatNumber(result.time);
    for (auto [index, name] : llvm::enumerate(parser.names)) {
      InFlightDiagnostic remark = module.emitRemark();
      remark << name << ": start " << formatNumber(result.start[index])
             << " finish " << formatNumber(result.finish[index]);
      if (parser.timeline.activities[index].isOperator)
        remark << " delay " << formatNumber(result.delay[index]);
    }
    for (auto [name, exposed] : llvm::zip_equal(parser.names, result.exposed))
      if (exposed != 0)
        module.emitRemark() << name << ": exposed " << formatNumber(exposed);
    for (auto [name, slices] : llvm::zip_equal(parser.names, result.slices)) {
      if (slices.empty())
        continue;
      InFlightDiagnostic remark = module.emitRemark();
      remark << name << ": slices [";
      llvm::interleave(
          slices, remark,
          [&](const lns::Slice &slice) {
            remark << parser.names[slice.activity] << ": "
                   << formatNumber(slice.seconds);
          },
          " ");
      remark << "]";
    }
    for (auto [name, holder] : llvm::zip_equal(parser.names, result.heldBehind))
      if (holder)
        module.emitRemark() << name << ": behind " << parser.names[*holder];
    SmallVector<StringRef> critical;
    for (auto [name, onPath] : llvm::zip_equal(parser.names, result.critical))
      if (onPath)
        critical.push_back(name);
    module.emitRemark() << "critical [" << llvm::join(critical, " ") << "]";
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
