#include "XlaCommon.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/SymbolTable.h"
#include "xla/debug_options_flags.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/translate/mhlo_to_hlo/mlir_hlo_to_hlo.h"
#include "xla/primitive_util.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_module_config.h"
#include "xla/shape_util.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/LibraryOptionsContext.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace mlir::enzyme::distributed::xla_cost {

xla::DebugOptions defaultDebugOptions() {
  return xla::DefaultDebugOptionsIgnoringFlags();
}

absl::StatusOr<std::unique_ptr<xla::HloModule>>
toHloModule(ModuleOp kernelModule, const xla::DebugOptions &debugOptions) {
  OwningOpRef<ModuleOp> copy(cast<ModuleOp>(kernelModule->clone()));
  auto kernel = SymbolTable(*copy).lookup<func::FuncOp>("kernel");
  assert(kernel && "a kernel module holds func.func @kernel");
  // The converter takes the public function named main as the entry.
  kernel.setSymName("main");
  kernel.setPublic();
  // Latencies and other distributed attributes mean nothing to XLA.
  copy->walk([](Operation *op) {
    SmallVector<StringAttr> distributedAttributes;
    for (NamedAttribute attribute : op->getDiscardableAttrs())
      if (attribute.getName().strref().starts_with("distributed."))
        distributedAttributes.push_back(attribute.getName());
    for (StringAttr name : distributedAttributes)
      op->removeDiscardableAttr(name);
  });

  MlirToHloConversionOptions options;
  options.direct_stablehlo_to_hlo = true;
  options.return_tuple = false;
  xla::HloProto proto;
  if (absl::Status status = ConvertMlirHloToHlo(*copy, &proto, options);
      !status.ok())
    return status;
  absl::StatusOr<xla::HloModuleConfig> config =
      xla::HloModule::CreateModuleConfigFromProto(proto.hlo_module(),
                                                  debugOptions);
  if (!config.ok())
    return config.status();
  config->set_replica_count(1);
  config->set_num_partitions(1);
  return xla::HloModule::CreateFromProto(proto.hlo_module(), *config);
}

bool isFree(const xla::HloInstruction &instruction) {
  switch (instruction.opcode()) {
  case xla::HloOpcode::kParameter:
  case xla::HloOpcode::kConstant:
  case xla::HloOpcode::kTuple:
  case xla::HloOpcode::kGetTupleElement:
  case xla::HloOpcode::kBitcast:
    return true;
  default:
    return false;
  }
}

double complexFlopFactor(xla::PrimitiveType type) {
  return xla::primitive_util::IsComplexType(type) ? 4 : 1;
}

xla::PrimitiveType componentType(xla::PrimitiveType type) {
  return xla::primitive_util::IsComplexType(type)
             ? xla::primitive_util::ComplexComponentType(type)
             : type;
}

double triangularSolveFlops(const xla::Shape &a, const xla::Shape &b) {
  int64_t length = a.dimensions(a.dimensions().size() - 1);
  return xla::ShapeUtil::ElementsIn(b) * static_cast<double>(length) *
         complexFlopFactor(b.element_type());
}

std::optional<double> inHouseFlops(const xla::HloInstruction &instruction) {
  if (instruction.opcode() == xla::HloOpcode::kFft) {
    // 5 n log2(n) flops per transform of length n, so 5 * elements * log2(n)
    // per axis of fft_length, summed; a real transform does half that over
    // its real elements.
    xla::FftType type = instruction.fft_type();
    bool real = type == xla::FftType::RFFT || type == xla::FftType::IRFFT;
    const xla::Shape &transformed = type == xla::FftType::IRFFT
                                        ? instruction.shape()
                                        : instruction.operand(0)->shape();
    double logSum = 0;
    for (int64_t length : instruction.fft_length())
      logSum += std::log2(static_cast<double>(length));
    return (real ? 2.5 : 5.0) * xla::ShapeUtil::ElementsIn(transformed) *
           logSum;
  }
  if (instruction.opcode() == xla::HloOpcode::kSort) {
    // n log2(n) compares per row of length n along the sorted dimension.
    const xla::Shape &keys = instruction.operand(0)->shape();
    int64_t dimension =
        xla::Cast<xla::HloSortInstruction>(&instruction)->sort_dimension();
    double length = keys.dimensions(dimension);
    if (length <= 1)
      return 0.0;
    return xla::ShapeUtil::ElementsIn(keys) * std::log2(length);
  }
  if (instruction.opcode() == xla::HloOpcode::kTriangularSolve)
    return triangularSolveFlops(instruction.operand(0)->shape(),
                                instruction.operand(1)->shape());
  return std::nullopt;
}

namespace {

// The bytes of `shape`'s arrays.
double arrayBytes(const xla::Shape &shape) {
  double bytes = 0;
  xla::ShapeUtil::ForEachSubshape(
      shape, [&](const xla::Shape &subshape, const xla::ShapeIndex &) {
        if (subshape.IsArray())
          bytes += xla::ShapeUtil::ByteSizeOfElements(subshape);
      });
  return bytes;
}

// The bytes `item` reads and writes by its shapes, less the last result of
// a tuple with `returnsWorkspace`.
double shapeBytes(const xla::HloInstruction &item, bool returnsWorkspace) {
  const xla::Shape &shape = item.shape();
  double bytes = arrayBytes(shape);
  if (returnsWorkspace && shape.IsTuple() && shape.tuple_shapes_size() > 0)
    bytes -= arrayBytes(shape.tuple_shapes(shape.tuple_shapes_size() - 1));
  for (const xla::HloInstruction *operand : item.operands())
    bytes += arrayBytes(operand->shape());
  return bytes;
}

} // namespace

double itemBytes(const xla::HloInstruction &item,
                 const xla::HloCostAnalysis &analysis, bool returnsWorkspace) {
  double bytes = analysis.bytes_accessed(item);
  if (bytes < 0)
    return shapeBytes(item, returnsWorkspace);
  if (item.opcode() != xla::HloOpcode::kFusion)
    return bytes;
  const xla::HloComputation *fused = item.fused_instructions_computation();
  for (int64_t index = 0; index < item.operand_count(); ++index) {
    const xla::HloInstruction *parameter = fused->parameter_instruction(index);
    if (parameter->users().empty())
      continue;
    double gathered = 0;
    bool onlyGathered = true;
    for (const xla::HloInstruction *user : parameter->users()) {
      if (user->opcode() != xla::HloOpcode::kGather ||
          user->operand(0) != parameter) {
        onlyGathered = false;
        break;
      }
      gathered += xla::ShapeUtil::ByteSizeOfElements(user->shape());
    }
    if (!onlyGathered)
      continue;
    double charged = analysis.operand_bytes_accessed(item, index);
    bytes -= std::max(0.0, charged - gathered);
  }
  return bytes;
}

namespace {

// Set by HostCommandLineGuard before a call into XLA; a reset puts it back to
// false.
llvm::cl::opt<bool> hostOptionsLive("distributed-xla-cost-host-options-live",
                                    llvm::cl::init(false),
                                    llvm::cl::ReallyHidden);

// The lock HostCommandLineGuard holds.
std::mutex &guardMutex() {
  static std::mutex mutex;
  return mutex;
}

// The process's command line, read once. Options may keep pointers into the
// arguments, so they live as long as the process. Empty on a system without
// /proc/self/cmdline.
const std::vector<std::string> &hostArguments() {
  static const std::vector<std::string> *arguments = [] {
    auto *words = new std::vector<std::string>();
    llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> commandLine =
        llvm::MemoryBuffer::getFileAsStream("/proc/self/cmdline");
    if (!commandLine)
      return words;
    // Every argument, an empty one too, ends in a NUL.
    StringRef buffer = (*commandLine)->getBuffer();
    if (!buffer.consume_back(StringRef("\0", 1)))
      return words;
    SmallVector<StringRef> parts;
    buffer.split(parts, '\0', /*MaxSplit=*/-1, /*KeepEmpty=*/true);
    for (StringRef part : parts)
      words->push_back(part.str());
    return words;
  }();
  return *arguments;
}

// Parses the process's own command line as the host's main did. Library
// options are recognized but land in a context of their own: XLA's reset
// leaves the host's library options alone.
void parseHostCommandLineAgain() {
  const std::vector<std::string> &arguments = hostArguments();
  if (arguments.empty())
    return;
  std::vector<const char *> argv;
  for (const std::string &argument : arguments)
    argv.push_back(argument.c_str());
  llvm::cl::LibraryOptionsContext discarded;
  if (!llvm::cl::parseCommandLineOptions(discarded, argv, "", &llvm::errs()))
    llvm::report_fatal_error(
        "the host's command line, which parsed before a call into XLA, no "
        "longer parses after it; an option given both on the host's command "
        "line and by XLA would do this");
}

} // namespace

HostCommandLineGuard::HostCommandLineGuard() : lock(guardMutex()) {
  hostOptionsLive = true;
}

HostCommandLineGuard::~HostCommandLineGuard() {
  if (hostOptionsLive)
    return;
  parseHostCommandLineAgain();
  hostOptionsLive = true;
}

InFlightDiagnostic emitXlaError(Location loc, llvm::StringRef backend,
                                llvm::StringRef what,
                                const absl::Status &status) {
  return emitError(loc) << "cost backend '" << backend << "': " << what << ": "
                        << status.ToString();
}

} // namespace mlir::enzyme::distributed::xla_cost
