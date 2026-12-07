#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_TEST_EVENT_LISTS_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_TEST_EVENT_LISTS_H

#include "src/enzyme_ad/jax/Passes/Distributed/LnsEvents.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMachine.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"

#include <optional>
#include <string>
#include <vector>

namespace mlir::enzyme::distributed {

/// Reads the synthetic event-list grammar of the test passes
/// distributed-test-chunk-runs and distributed-test-lns-schedule (see
/// distributed-test-chunk-runs' description in Passes.td) into an event list,
/// a machine and per-event test data, keeping the events' and logical axes'
/// names for the remarks. Every error is emitted on the module.
class EventListParser {
public:
  /// With `issuePoints`, an event may also take `issue <op>`: its issue point
  /// (lns::CommEvent::issueAfter), an earlier op; and an op or event may take
  /// `step <n>`, kept in `steps` for the passes that read it.
  EventListParser(ModuleOp module, bool issuePoints)
      : module(module), issuePoints(issuePoints) {}

  LogicalResult parse(StringRef text);

  lns::EventList events;
  lns::Machine machine;
  SmallVector<std::string> names;
  SmallVector<std::string> axisNames;
  // Per event: its c_K if given, the digits refused at their largest count,
  // output bytes, held bytes and section.
  SmallVector<std::optional<double>> largestChunk;
  SmallVector<SmallVector<lns::CarriedDigit>> refused;
  SmallVector<double> outputBytes, held;
  SmallVector<unsigned> sections;
  // Per event, the step it is part of: its `step` (with issue points), else
  // one of its own.
  SmallVector<unsigned> steps;

private:
  LogicalResult fail(const Twine &message);

  LogicalResult parseStatement(ArrayRef<StringRef> tokens);

  LogicalResult parseNumber(StringRef token, double &value);

  /// `launch <ns>`: the machine's launch latency, the stall threshold.
  LogicalResult parseLaunch(ArrayRef<StringRef> tokens);

  /// `overlap <none|emit|backend>`: the machine's overlap, none by default.
  LogicalResult parseOverlap(ArrayRef<StringRef> tokens);

  /// `memory <bandwidth> [factor <f>] [capacity <bytes>]`.
  LogicalResult parseMemory(ArrayRef<StringRef> tokens);

  /// `link <name> <bandwidth> [in-flight <n>]`: one physical axis's link.
  LogicalResult parseLink(ArrayRef<StringRef> tokens);

  /// `op <name> seconds <s> [clause]...` or
  /// `event <name> uses <link>:<bytes>,... latency <l> [clause]...`, each
  /// keyword at most once.
  LogicalResult parseEvent(ArrayRef<StringRef> tokens);

  LogicalResult parseUses(StringRef name, StringRef list,
                          std::vector<double> &volume);

  /// Digits `<name>x<extent>` or `<read>><written>x<extent>`, a name being
  /// `<axis>@<stride>`, comma-separated; axes are named freely and numbered
  /// by first appearance.
  LogicalResult parseCarries(StringRef name, StringRef list,
                             SmallVectorImpl<lns::CarriedDigit> &carries);

  /// `<axis>@<stride>`, a logical axis's digit, or none when it isn't one.
  std::optional<lns::DigitName> parseName(StringRef text);

  /// Names already defined are earlier events, so a name not in `eventIndex`
  /// is unknown or later.
  LogicalResult parseAfter(StringRef name, bool isKernel, StringRef list,
                           lns::KernelEvent &kernel, lns::CommEvent &comm);

  /// One link channel per physical axis, then memory; the rest of the
  /// machine is unused by the rollout and the planner.
  void buildMachine();

  ModuleOp module;
  bool issuePoints;
  std::optional<double> launch;
  double memoryBandwidth = 1e15;
  double memoryFactor = 0;
  std::optional<double> capacity;
  SmallVector<double> bandwidths;
  SmallVector<std::optional<unsigned>> inFlights;
  llvm::StringMap<unsigned> links, axes, eventIndex;
};

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_TEST_EVENT_LISTS_H
