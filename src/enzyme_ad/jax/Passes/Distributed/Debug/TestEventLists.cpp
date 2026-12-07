#include "src/enzyme_ad/jax/Passes/Distributed/TestEventLists.h"

#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/StringSwitch.h"

#include <cmath>
#include <variant>

namespace mlir::enzyme::distributed {

LogicalResult EventListParser::parse(StringRef text) {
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
  if (!launch)
    return fail("expects a 'launch <ns>' statement");
  buildMachine();
  return success();
}

LogicalResult EventListParser::fail(const Twine &message) {
  module.emitError(message);
  return failure();
}

LogicalResult EventListParser::parseStatement(ArrayRef<StringRef> tokens) {
  StringRef keyword = tokens.front();
  if (keyword == "launch")
    return parseLaunch(tokens);
  if (keyword == "overlap")
    return parseOverlap(tokens);
  if (keyword == "memory")
    return parseMemory(tokens);
  if (keyword == "link")
    return parseLink(tokens);
  if (keyword == "op" || keyword == "event")
    return parseEvent(tokens);
  return fail("unknown keyword '" + keyword + "'");
}

LogicalResult EventListParser::parseNumber(StringRef token, double &value) {
  if (token.getAsDouble(value) || !std::isfinite(value) || value < 0)
    return fail("'" + token + "' is not a non-negative number");
  return success();
}

LogicalResult EventListParser::parseLaunch(ArrayRef<StringRef> tokens) {
  if (tokens.size() != 2)
    return fail("expected 'launch <ns>'");
  double value;
  if (failed(parseNumber(tokens[1], value)))
    return failure();
  launch = value;
  return success();
}

LogicalResult EventListParser::parseOverlap(ArrayRef<StringRef> tokens) {
  std::optional<lns::Overlap> overlap;
  if (tokens.size() == 2)
    overlap = llvm::StringSwitch<std::optional<lns::Overlap>>(tokens[1])
                  .Case("none", lns::Overlap::None)
                  .Case("emit", lns::Overlap::Emit)
                  .Case("backend", lns::Overlap::Backend)
                  .Default(std::nullopt);
  if (!overlap)
    return fail("expected 'overlap <none|emit|backend>'");
  machine.overlap = *overlap;
  return success();
}

LogicalResult EventListParser::parseMemory(ArrayRef<StringRef> tokens) {
  if (tokens.size() < 2 || tokens.size() % 2 != 0)
    return fail("expected 'memory <bandwidth> [factor <f>] [capacity "
                "<bytes>]'");
  if (failed(parseNumber(tokens[1], memoryBandwidth)))
    return failure();
  if (memoryBandwidth <= 0)
    return fail("memory needs a bandwidth above 0");
  for (size_t index = 2; index < tokens.size(); index += 2) {
    double value;
    if (failed(parseNumber(tokens[index + 1], value)))
      return failure();
    if (tokens[index] == "factor")
      memoryFactor = value;
    else if (tokens[index] == "capacity")
      capacity = value;
    else
      return fail("unknown keyword '" + tokens[index] + "' in 'memory'");
  }
  return success();
}

LogicalResult EventListParser::parseLink(ArrayRef<StringRef> tokens) {
  std::optional<unsigned> inFlight;
  if (tokens.size() == 5 && tokens[3] == "in-flight") {
    unsigned count;
    if (tokens[4].getAsInteger(10, count) || count == 0)
      return fail("link '" + tokens[1] +
                  "' needs a positive integer after 'in-flight', got '" +
                  tokens[4] + "'");
    inFlight = count;
  } else if (tokens.size() != 3) {
    return fail("expected 'link <name> <bandwidth> [in-flight <n>]'");
  }
  double bandwidth;
  if (failed(parseNumber(tokens[2], bandwidth)))
    return failure();
  if (bandwidth <= 0)
    return fail("link '" + tokens[1] + "' needs a bandwidth above 0");
  if (!links.try_emplace(tokens[1], bandwidths.size()).second)
    return fail("link '" + tokens[1] + "' is defined twice");
  bandwidths.push_back(bandwidth);
  inFlights.push_back(inFlight);
  return success();
}

LogicalResult EventListParser::parseEvent(ArrayRef<StringRef> tokens) {
  if (tokens.size() < 2)
    return fail("expected a name after '" + tokens[0] + "'");
  StringRef name = tokens[1];
  bool isKernel = tokens[0] == "op";
  lns::KernelEvent kernel{0, 0, {}};
  lns::CommEvent comm{};
  comm.volume.assign(bandwidths.size(), 0);
  lns::Event event{0, std::nullopt, kernel};
  std::optional<double> chunk;
  SmallVector<lns::CarriedDigit> refusedDigits;
  double output = 0, heldBytes = 0;
  unsigned section = 0;
  // Default steps lie past any a test writes, so each stays alone.
  unsigned step = (1u << 30) + events.events.size();
  llvm::StringSet<> seen;
  ArrayRef<StringRef> clauses = tokens.drop_front(2);
  for (; !clauses.empty(); clauses = clauses.drop_front(2)) {
    StringRef keyword = clauses[0];
    bool known = keyword == "after" || keyword == "out" || keyword == "held" ||
                 keyword == "carries" ||
                 (isKernel && (keyword == "seconds" || keyword == "bytes" ||
                               keyword == "chunk" || keyword == "section" ||
                               keyword == "refused")) ||
                 (isKernel && issuePoints && keyword == "step") ||
                 (!isKernel &&
                  (keyword == "uses" || keyword == "latency" ||
                   (issuePoints && (keyword == "issue" || keyword == "step"))));
    if (!known)
      return fail("unknown keyword '" + keyword + "' in '" + name + "'");
    if (!seen.insert(keyword).second)
      return fail("'" + keyword + "' appears twice in '" + name + "'");
    if (clauses.size() < 2)
      return fail("expected a value after '" + keyword + "' in '" + name + "'");
    StringRef value = clauses[1];
    double number = 0;
    bool numeric = keyword != "after" && keyword != "carries" &&
                   keyword != "uses" && keyword != "section" &&
                   keyword != "refused" && keyword != "issue" &&
                   keyword != "step";
    if (numeric && failed(parseNumber(value, number)))
      return failure();
    if (keyword == "seconds") {
      kernel.seconds = number;
    } else if (keyword == "bytes") {
      kernel.touchedBytes = number;
    } else if (keyword == "chunk") {
      chunk = number;
    } else if (keyword == "out") {
      output = number;
    } else if (keyword == "held") {
      heldBytes = number;
    } else if (keyword == "latency") {
      comm.latency = std::llround(number);
    } else if (keyword == "step") {
      if (value.getAsInteger(10, step))
        return fail("'" + value + "' is not a step number");
    } else if (keyword == "section") {
      if (value.getAsInteger(10, section))
        return fail("'" + value + "' is not a section number");
    } else if (keyword == "uses") {
      if (failed(parseUses(name, value, comm.volume)))
        return failure();
    } else if (keyword == "carries") {
      if (failed(parseCarries(name, value, event.carries)))
        return failure();
    } else if (keyword == "refused") {
      if (failed(parseCarries(name, value, refusedDigits)))
        return failure();
    } else if (keyword == "issue") {
      auto earlier = eventIndex.find(value);
      if (earlier == eventIndex.end() ||
          !std::holds_alternative<lns::KernelEvent>(
              events.events[earlier->second].body))
        return fail("event '" + name + "' is issued after '" + value +
                    "', which is not an earlier op");
      comm.issueAfter = earlier->second;
    } else if (failed(parseAfter(name, isKernel, value, kernel, comm))) {
      return failure();
    }
  }
  if (isKernel && !seen.contains("seconds"))
    return fail("expected 'seconds <s>' in operator '" + name + "'");
  if (!isKernel &&
      llvm::all_of(comm.volume, [](double volume) { return volume == 0; }))
    return fail("event '" + name + "' uses no link");
  if (!eventIndex.try_emplace(name, events.events.size()).second)
    return fail("'" + name + "' is defined twice");
  if (isKernel)
    event.body = kernel;
  else
    event.body = comm;
  events.events.push_back(std::move(event));
  names.push_back(name.str());
  largestChunk.push_back(chunk);
  refused.push_back(std::move(refusedDigits));
  outputBytes.push_back(output);
  held.push_back(heldBytes);
  sections.push_back(section);
  steps.push_back(step);
  return success();
}

LogicalResult EventListParser::parseUses(StringRef name, StringRef list,
                                         std::vector<double> &volume) {
  SmallVector<StringRef> items;
  list.split(items, ',');
  for (StringRef item : items) {
    auto [linkName, bytesText] = item.split(':');
    auto link = links.find(linkName);
    if (link == links.end())
      return fail("unknown link '" + linkName + "' in '" + name + "'");
    double bytes;
    if (failed(parseNumber(bytesText, bytes)))
      return failure();
    volume[link->second] = bytes;
  }
  return success();
}

LogicalResult
EventListParser::parseCarries(StringRef name, StringRef list,
                              SmallVectorImpl<lns::CarriedDigit> &carries) {
  SmallVector<StringRef> items;
  list.split(items, ',');
  for (StringRef item : items) {
    auto [names, extentText] = item.rsplit('x');
    auto [readText, writtenText] = names.split('>');
    std::optional<lns::DigitName> read = parseName(readText);
    std::optional<lns::DigitName> written =
        names.contains('>') ? parseName(writtenText) : read;
    uint64_t extent;
    if (!read || !written || extentText.getAsInteger(10, extent) || extent < 2)
      return fail("'" + item + "' in '" + name +
                  "' is not a digit <axis>@<stride>[><axis>@<stride>]x"
                  "<extent> of extent at least 2");
    carries.push_back({*read, *written, extent});
  }
  return success();
}

std::optional<lns::DigitName> EventListParser::parseName(StringRef text) {
  auto [axis, strideText] = text.split('@');
  uint64_t stride;
  if (axis.empty() || strideText.getAsInteger(10, stride) || stride == 0)
    return std::nullopt;
  auto [entry, inserted] = axes.try_emplace(axis, axisNames.size());
  if (inserted)
    axisNames.push_back(axis.str());
  return lns::DigitName{{lns::ChunkClass::Kind::LogicalAxis, entry->second},
                        stride};
}

LogicalResult EventListParser::parseAfter(StringRef name, bool isKernel,
                                          StringRef list,
                                          lns::KernelEvent &kernel,
                                          lns::CommEvent &comm) {
  SmallVector<StringRef> items;
  list.split(items, ',');
  if (!isKernel && items.size() > 1)
    return fail("event '" + name + "' has more than one supplier");
  for (StringRef item : items) {
    auto earlier = eventIndex.find(item);
    if (earlier == eventIndex.end())
      return fail("'" + name + "' is after '" + item +
                  "', which is not an earlier event");
    if (isKernel)
      kernel.inputs.push_back(earlier->second);
    else
      comm.supplier = earlier->second;
  }
  return success();
}

void EventListParser::buildMachine() {
  for (auto [axis, bandwidth] : llvm::enumerate(bandwidths)) {
    machine.channels.push_back({lns::Channel::Kind::Link, bandwidth});
    machine.axisLink.push_back(axis);
    machine.roundLatency.push_back(0);
    machine.topology.push_back(AxisTopology::Switch);
  }
  machine.inFlight.assign(inFlights.begin(), inFlights.end());
  machine.memory = machine.channels.size();
  machine.channels.push_back({lns::Channel::Kind::Memory, memoryBandwidth});
  machine.launchLatency = *launch;
  machine.flops = 1;
  machine.eventMemoryFactor = memoryFactor;
  machine.vectorWidth = 1024;
  if (capacity)
    machine.capacity = uint64_t(*capacity);
}

} // namespace mlir::enzyme::distributed
