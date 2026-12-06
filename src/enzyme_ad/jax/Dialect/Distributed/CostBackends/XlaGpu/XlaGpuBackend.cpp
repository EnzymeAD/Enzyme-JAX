// The cost backend "xla_gpu": a kernel's price on an NVIDIA GPU under the
// fusion XLA's GPU compiler would give it, found without a GPU.
//
// The kernel is converted to HLO and run through the GPU compiler's HLO
// passes against a target spec embedded in XLA (`gpu_spec`), with
// autotuning off. A GpuTopology built from the spec is passed with the
// compile options: without one the compiler asks the CUDA driver for its
// devices. Each top-level instruction the passes leave is priced by its kind:
//   - a loop or input fusion, or a lone op: GpuPerformanceModel's run time;
//   - a GEMM or convolution (a dot, a cuBLAS or cuDNN call, a Triton or
//     cuDNN fusion around a contraction): a roofline at the spec's
//     matrix-unit rate for its element type and precision (contractionRate).
//     The model prices a Triton GEMM fusion as an elementwise loop at the
//     scalar rate, 4 to 12 times slow;
//   - an fft, a sort, a triangular solve or another custom call, which XLA
//     has no model for: a roofline, with the in-house flop counts for fft,
//     sort and triangular solve;
//   - a while loop, a conditional or a call: the items of the computations
//     it runs, a loop's body times its known trip count and its condition
//     once more (one trip, with a warning, when XLA doesn't know the count),
//     a conditional's costliest branch. XLA expands a Cholesky factorization
//     into such a loop. The host's wait on each trip's condition isn't
//     priced;
// and every item but the free ones and the control ops pays `fusion_launch`
// once.
//
// Arguments, a mesh's cost_backend_args:
//   - gpu_spec (required): the spec, one of kGpuSpecs' names;
//   - fusion_launch: seconds each item pays, at least 0. Default 1e-6,
//     XLA's own launch estimate.

#include "src/enzyme_ad/jax/Dialect/Distributed/CostBackend.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/CostBackends/XlaCommon/XlaCommon.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/MeshCostMetadata.h"

#include "absl/status/statusor.h"
#include "absl/time/time.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/SymbolTable.h"
#include "xla/backends/gpu/cost_model/gpu_hlo_cost_analysis.h"
#include "xla/backends/gpu/cost_model/gpu_performance_model.h"
#include "xla/backends/gpu/cost_model/gpu_performance_model_base.h"
#include "xla/backends/gpu/target_config/target_config.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/service/algorithm_util.h"
#include "xla/service/compiler.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/cublas_cudnn.h"
#include "xla/service/gpu/nvptx_compiler.h"
#include "xla/service/gpu_topology.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/xla_data.pb.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Debug.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <mutex>
#include <optional>

#define DEBUG_TYPE "xla-gpu-cost-backend"

namespace mlir::enzyme::distributed {
namespace {

namespace se = stream_executor;

// The target specs a mesh may name, XLA's embedded NVIDIA A100 and H100
// specs.
struct GpuSpec {
  llvm::StringLiteral name;
  xla::gpu::GpuModel model;
};
constexpr GpuSpec kGpuSpecs[] = {
    {"a100_pcie_80", xla::gpu::GpuModel::A100_PCIE_80},
    {"a100_sxm_40", xla::gpu::GpuModel::A100_SXM_40},
    {"a100_sxm_80", xla::gpu::GpuModel::A100_SXM_80},
    {"h100_pcie", xla::gpu::GpuModel::H100_PCIE},
    {"h100_sxm", xla::gpu::GpuModel::H100_SXM},
};

struct XlaGpuArguments {
  xla::gpu::GpuModel spec;
  // Nanoseconds.
  double fusionLaunch = 1000;

  // Reads `args`. Fails with a diagnostic from `emitError` on an unknown or
  // missing key, or a value of the wrong type or range.
  static FailureOr<XlaGpuArguments>
  read(DictionaryAttr args,
       llvm::function_ref<InFlightDiagnostic()> emitError) {
    XlaGpuArguments arguments;
    bool hasSpec = false;
    for (NamedAttribute entry : args) {
      StringRef key = entry.getName().getValue();
      if (key == "gpu_spec") {
        auto name = dyn_cast<StringAttr>(entry.getValue());
        const GpuSpec *spec =
            name ? llvm::find_if(kGpuSpecs,
                                 [&](const GpuSpec &known) {
                                   return known.name == name.getValue();
                                 })
                 : std::end(kGpuSpecs);
        if (spec == std::end(kGpuSpecs))
          return emitError()
                 << "xla_gpu cost backend argument 'gpu_spec' must name a "
                    "known spec ("
                 << llvm::join(llvm::map_range(kGpuSpecs,
                                               [](const GpuSpec &known) {
                                                 return known.name;
                                               }),
                               ", ")
                 << "), got " << entry.getValue();
        arguments.spec = spec->model;
        hasSpec = true;
        continue;
      }
      if (key == "fusion_launch") {
        std::optional<double> launch = numericArgument(entry.getValue());
        if (!launch || !(*launch >= 0))
          return emitError() << "xla_gpu cost backend argument "
                                "'fusion_launch' must be a number of seconds "
                                "at least 0, got "
                             << entry.getValue();
        arguments.fusionLaunch = *launch * kNsPerSecond;
        continue;
      }
      return emitError() << "unknown xla_gpu cost backend argument '" << key
                         << "' (known: gpu_spec, fusion_launch)";
    }
    if (!hasSpec)
      return emitError()
             << "xla_gpu cost backend needs the argument 'gpu_spec'";
    return arguments;
  }

  // The arguments of `target`, which the backend has checked.
  static XlaGpuArguments of(const CostTarget &target) {
    FailureOr<XlaGpuArguments> arguments =
        read(target.args, [&]() -> InFlightDiagnostic {
          llvm_unreachable("the backend checked its arguments");
        });
    return *arguments;
  }
};

// Peak FLOP/ns of `unit` on `device` for elements of `type`, a multiply-add
// counted as 2 flops, or nullopt when the spec gives no rate for it.
std::optional<double> peakRate(const se::ExecutionUnitDescription *unit,
                               const se::DeviceDescription &device,
                               xla::PrimitiveType type) {
  if (!unit)
    return std::nullopt;
  std::optional<se::ExecutionUnitDescription::RateInfo> rate =
      unit->GetRateInfo(type);
  if (!rate)
    return std::nullopt;
  // GHz is cycles per nanosecond.
  return 2.0 * rate->ops_per_clock * rate->units_per_core *
         device.core_count() * rate->clock_rate_ghz;
}

// The scalar units' rate for `type`'s parts, or for f32 when the spec gives
// none for them.
double scalarRate(const se::DeviceDescription &device,
                  xla::PrimitiveType type) {
  const se::ExecutionUnitDescription *scalar = device.scalar_unit_description();
  if (std::optional<double> rate =
          peakRate(scalar, device, xla_cost::componentType(type)))
    return *rate;
  std::optional<double> f32 = peakRate(scalar, device, xla::F32);
  assert(f32 && "every supported spec gives a scalar f32 rate");
  return *f32;
}

// The matrix units' rate for `type`'s parts, or the scalar rate when the
// spec's matrix units don't take them. An f32 dot runs at the matrix units'
// f32 (TF32) rate, as XLA's default precision allows.
double matrixRate(const se::DeviceDescription &device,
                  xla::PrimitiveType type) {
  if (std::optional<double> rate =
          peakRate(device.matrix_unit_description(), device,
                   xla_cost::componentType(type)))
    return *rate;
  return scalarRate(device, type);
}

// Whether `instruction` is a dot of any kind: plain, general, scaled or
// ragged.
bool isDot(const xla::HloInstruction &instruction) {
  switch (instruction.opcode()) {
  case xla::HloOpcode::kDot:
  case xla::HloOpcode::kDotGeneral:
  case xla::HloOpcode::kScaledDot:
  case xla::HloOpcode::kRaggedDot:
    return true;
  default:
    return false;
  }
}

// The single dot or convolution of a fused computation, or null.
const xla::HloInstruction *findContraction(const xla::HloInstruction &fusion) {
  for (const xla::HloInstruction *instruction :
       fusion.fused_instructions_computation()->instructions())
    if (isDot(*instruction) ||
        instruction->opcode() == xla::HloOpcode::kConvolution)
      return instruction;
  return nullptr;
}

// How an item of a compiled computation is priced: "model" by
// GpuPerformanceModel, "control" by the computations it runs, "gemm" by the
// matrix-unit roofline, any other class (fft, sort, triangular_solve,
// convolution, custom_call) by the library roofline.
StringRef itemClass(const xla::HloInstruction &instruction) {
  switch (instruction.opcode()) {
  case xla::HloOpcode::kWhile:
  case xla::HloOpcode::kConditional:
  case xla::HloOpcode::kCall:
    return "control";
  case xla::HloOpcode::kDot:
    return "gemm";
  case xla::HloOpcode::kConvolution:
    return "convolution";
  case xla::HloOpcode::kFft:
    return "fft";
  case xla::HloOpcode::kSort:
    return "sort";
  case xla::HloOpcode::kTriangularSolve:
    return "triangular_solve";
  case xla::HloOpcode::kCustomCall: {
    if (xla::gpu::IsCublasGemm(instruction))
      return "gemm";
    if (xla::gpu::IsCustomCallToDnnConvolution(instruction))
      return "convolution";
    if (xla::gpu::IsTriangularSolve(instruction))
      return "triangular_solve";
    StringRef target(instruction.custom_call_target().data(),
                     instruction.custom_call_target().size());
    if (target.starts_with("xla.gpu.ext.cub_sort"))
      return "sort";
    return "custom_call";
  }
  case xla::HloOpcode::kFusion: {
    // A Triton, cuDNN or other library fusion around a contraction runs as
    // one GEMM or convolution.
    if (instruction.fusion_kind() == xla::HloInstruction::FusionKind::kCustom)
      if (const xla::HloInstruction *contraction = findContraction(instruction))
        return isDot(*contraction) ? "gemm" : "convolution";
    return "model";
  }
  default:
    return "model";
  }
}

// The contraction a GEMM or convolution item runs: the item itself, or the
// dot or convolution its fusion holds.
const xla::HloInstruction &contractionOf(const xla::HloInstruction &item) {
  if (item.opcode() != xla::HloOpcode::kFusion)
    return item;
  const xla::HloInstruction *contraction = findContraction(item);
  assert(contraction && "a GEMM fusion holds its contraction");
  return *contraction;
}

// The precision a GEMM or convolution item asks for: a cuBLAS call's from its
// backend config, any other contraction's its own.
xla::PrecisionConfig precisionOf(const xla::HloInstruction &contraction) {
  if (!xla::gpu::IsCublasGemm(contraction))
    return contraction.precision_config();
  absl::StatusOr<xla::gpu::GpuBackendConfig> config =
      contraction.backend_config<xla::gpu::GpuBackendConfig>();
  return config.ok() ? config->gemm_backend_config().precision_config()
                     : xla::PrecisionConfig();
}

// Whether a contraction of f32 parts may run on the matrix units as TF32,
// as XLA's GEMM rewriting decides: by the algorithm when one is named, else
// when no operand asks for more than HIGH precision.
bool allowsTensorFloat(const xla::PrecisionConfig &precision) {
  if (precision.algorithm() != xla::PrecisionConfig::ALG_UNSET)
    return xla::algorithm_util::HasTf32InputType(precision.algorithm());
  return llvm::all_of(precision.operand_precision(), [](int operand) {
    return operand <= xla::PrecisionConfig::HIGH;
  });
}

// FLOP/ns of a contraction of `type` under `precision`. A multi-pass
// algorithm splits each f32 operand into several TF32 or BF16 parts and runs
// one matrix-unit pass per product of parts kept. Otherwise an f32
// contraction runs as TF32 when allowsTensorFloat, else on the scalar units,
// and any other type at its matrix rate.
double contractionRate(const se::DeviceDescription &device,
                       xla::PrimitiveType type,
                       const xla::PrecisionConfig &precision) {
  switch (precision.algorithm()) {
  case xla::PrecisionConfig::ALG_DOT_TF32_TF32_F32_X3:
    return matrixRate(device, xla::F32) / 3;
  case xla::PrecisionConfig::ALG_DOT_BF16_BF16_F32_X3:
    return matrixRate(device, xla::BF16) / 3;
  case xla::PrecisionConfig::ALG_DOT_BF16_BF16_F32_X6:
    return matrixRate(device, xla::BF16) / 6;
  case xla::PrecisionConfig::ALG_DOT_BF16_BF16_F32_X9:
    return matrixRate(device, xla::BF16) / 9;
  default:
    break;
  }
  if (xla_cost::componentType(type) == xla::F32 &&
      !allowsTensorFloat(precision))
    return scalarRate(device, type);
  return matrixRate(device, type);
}

// The element type of `instruction`'s first operand, f32 when it has no
// array operand.
xla::PrimitiveType firstOperandType(const xla::HloInstruction &instruction) {
  if (instruction.operand_count() == 0 ||
      !instruction.operand(0)->shape().IsArray())
    return xla::F32;
  return instruction.operand(0)->shape().element_type();
}

// Flops of a GEMM or convolution item in real flops. HloCostAnalysis has no
// count for a legacy cuBLAS call; its dot is read from the backend config.
double contractionFlops(const xla::HloInstruction &item,
                        const xla::HloInstruction &contraction,
                        const xla::HloCostAnalysis &analysis) {
  double flops = analysis.flop_count(item);
  if (flops < 0 && xla::gpu::IsCublasGemm(contraction)) {
    absl::StatusOr<xla::gpu::GpuBackendConfig> config =
        contraction.backend_config<xla::gpu::GpuBackendConfig>();
    const xla::Shape &result = contraction.shape().IsTuple()
                                   ? contraction.shape().tuple_shapes(0)
                                   : contraction.shape();
    flops = config.ok()
                ? xla::HloCostAnalysis::GetDotFlops(
                      contraction.operand(0)->shape(), result,
                      config->gemm_backend_config().dot_dimension_numbers())
                : 0;
  }
  return std::max(flops, 0.0) *
         xla_cost::complexFlopFactor(firstOperandType(contraction));
}

// Flops of a library item in real flops: the in-house counts for fft, sort
// and triangular solve, XLA's otherwise, or none when XLA has no count.
double libraryFlops(const xla::HloInstruction &instruction, StringRef kind,
                    const xla::HloCostAnalysis &analysis) {
  if (std::optional<double> flops = xla_cost::inHouseFlops(instruction))
    return *flops;
  if (kind == "triangular_solve")
    return xla_cost::triangularSolveFlops(instruction.operand(0)->shape(),
                                          instruction.operand(1)->shape());
  if (kind == "sort") {
    // A CUB radix sort along the minor dimension, n log2(n) per row.
    const xla::Shape &keys = instruction.operand(0)->shape();
    int64_t length = keys.dimensions().empty()
                         ? 1
                         : keys.dimensions(keys.dimensions().size() - 1);
    return length > 1 ? xla::ShapeUtil::ElementsIn(keys) *
                            std::log2(static_cast<double>(length))
                      : 0;
  }
  return std::max(static_cast<double>(analysis.flop_count(instruction)), 0.0) *
         xla_cost::complexFlopFactor(firstOperandType(instruction));
}

// Prices the items of a compiled module on one device.
class ItemPricer {
public:
  ItemPricer(const se::DeviceDescription &device,
             const XlaGpuArguments &arguments,
             const xla::gpu::GpuHloCostAnalysis &analysis)
      : device(device), arguments(arguments), analysis(analysis), model(device),
        bandwidth(device.memory_bandwidth() / kNsPerSecond) {}

  // Nanoseconds of `computation`: its items' prices summed.
  double price(const xla::HloComputation &computation) {
    double total = 0;
    for (const xla::HloInstruction *instruction : computation.instructions())
      if (!xla_cost::isFree(*instruction))
        total += price(*instruction);
    return total;
  }

  // While loops priced as one iteration, their trip count unknown.
  int64_t unknownTripCounts = 0;

private:
  double price(const xla::HloInstruction &instruction) {
    StringRef kind = itemClass(instruction);
    if (kind == "control")
      return priceControl(instruction);
    double time;
    if (kind == "model") {
      time = absl::ToDoubleNanoseconds(
          model.Get()
              .EstimateRunTimeForInstruction(&instruction, &analysis)
              .exec_time);
    } else if (kind == "gemm" || kind == "convolution") {
      const xla::HloInstruction &contraction = contractionOf(instruction);
      xla::PrimitiveType type = firstOperandType(contraction);
      double rate = contractionRate(device, type, precisionOf(contraction));
      time = roofline(contractionFlops(instruction, contraction, analysis),
                      rate, instruction);
    } else {
      time = roofline(libraryFlops(instruction, kind, analysis),
                      scalarRate(device, firstOperandType(instruction)),
                      instruction);
    }
    LLVM_DEBUG(llvm::dbgs() << "xla_gpu item " << instruction.name() << " ("
                            << kind << "): " << time << " ns + launch\n");
    return time + arguments.fusionLaunch;
  }

  // A while loop is its body times its trip count and its condition once
  // more, a conditional its costliest branch, a call its computation. Their
  // items pay their own launches; the control op itself pays none.
  double priceControl(const xla::HloInstruction &instruction) {
    switch (instruction.opcode()) {
    case xla::HloOpcode::kWhile: {
      absl::StatusOr<xla::WhileLoopBackendConfig> config =
          instruction.backend_config<xla::WhileLoopBackendConfig>();
      int64_t trips = 1;
      if (config.ok() && config->has_known_trip_count())
        trips = config->known_trip_count().n();
      else
        ++unknownTripCounts;
      return static_cast<double>(trips) * price(*instruction.while_body()) +
             static_cast<double>(trips + 1) *
                 price(*instruction.while_condition());
    }
    case xla::HloOpcode::kConditional: {
      double costliest = 0;
      for (const xla::HloComputation *branch :
           instruction.branch_computations())
        costliest = std::max(costliest, price(*branch));
      return costliest;
    }
    case xla::HloOpcode::kCall:
      return price(*instruction.to_apply());
    default:
      llvm_unreachable("itemClass's control ops");
    }
  }

  double roofline(double flops, double rate,
                  const xla::HloInstruction &instruction) const {
    // A known library call returns its workspace last; an unknown custom
    // call's results are all its own.
    bool returnsWorkspace =
        instruction.opcode() == xla::HloOpcode::kCustomCall &&
        itemClass(instruction) != "custom_call";
    return std::max(flops / rate, xla_cost::itemBytes(instruction, analysis,
                                                      returnsWorkspace) /
                                      bandwidth);
  }

  const se::DeviceDescription &device;
  const XlaGpuArguments &arguments;
  const xla::gpu::GpuHloCostAnalysis &analysis;
  xla::gpu::GpuPerformanceModelOwning model;
  // Bytes per nanosecond.
  double bandwidth;
};

// Nanoseconds of the compiled entry computation of `module` on `device`: its
// items' prices summed. Sets `unknownTripCounts` to the number of while
// loops priced as one iteration.
absl::StatusOr<double>
priceEntry(const xla::HloModule &module, const se::DeviceDescription &device,
           const XlaGpuArguments &arguments,
           xla::HloCostAnalysis::ShapeSizeFunction shapeSize,
           int64_t &unknownTripCounts) {
  // As the compiler's own cost model statistics are collected. The visit of
  // the entry also records the items of the loop bodies and branches it
  // runs.
  xla::gpu::GpuHloCostAnalysis::Options options{
      std::move(shapeSize), /*per_second_rates=*/{},
      /*min_latencies_seconds=*/{},
      /*count_multiple_input_accesses=*/true};
  xla::gpu::GpuHloCostAnalysis analysis(options, device);
  if (absl::Status status = module.entry_computation()->Accept(&analysis);
      !status.ok())
    return status;
  ItemPricer pricer(device, arguments, analysis);
  double total = pricer.price(*module.entry_computation());
  unknownTripCounts = pricer.unknownTripCounts;
  return total;
}

class XlaGpuBackend : public CostBackend {
public:
  llvm::StringRef name() const override { return "xla_gpu"; }

  LogicalResult checkArguments(DictionaryAttr args,
                               Location loc) const override {
    return XlaGpuArguments::read(args, [&] { return emitError(loc); });
  }

  bool pricesWholeKernel(const CostTarget &target) const override {
    return true;
  }

  LogicalResult annotate(ModuleOp kernelModule,
                         const CostTarget &target) override {
    auto kernel = SymbolTable(kernelModule).lookup<func::FuncOp>("kernel");
    assert(kernel && "a kernel module holds func.func @kernel");
    XlaGpuArguments arguments = XlaGpuArguments::of(target);
    Location loc = kernel.getLoc();

    absl::StatusOr<const xla::gpu::GpuTargetConfig *> config =
        targetConfig(arguments.spec);
    if (!config.ok())
      return xla_cost::emitXlaError(loc, name(), "reading the target spec",
                                    config.status());
    absl::StatusOr<std::unique_ptr<xla::HloModule>> hlo =
        xla_cost::toHloModule(kernelModule, debugOptions());
    if (!hlo.ok())
      return xla_cost::emitXlaError(loc, name(), "converting to HLO",
                                    hlo.status());

    xla::Compiler::CompileOptions options;
    options.gpu_topology = xla::GetSingleDeviceGpuTopology(
        (*config)->device_description.platform_version(), **config);
    absl::StatusOr<std::unique_ptr<xla::HloModule>> compiled;
    {
      xla_cost::HostCommandLineGuard keepHostOptions;
      compiled = compiler.RunHloPasses(std::move(*hlo), /*stream_exec=*/nullptr,
                                       options);
    }
    if (!compiled.ok())
      return xla_cost::emitXlaError(loc, name(), "running XLA's GPU passes",
                                    compiled.status());

    LLVM_DEBUG(llvm::dbgs() << "xla_gpu compiled kernel:\n"
                            << (*compiled)->ToString() << "\n");
    int64_t unknownTripCounts = 0;
    absl::StatusOr<double> price =
        priceEntry(**compiled, (*config)->device_description, arguments,
                   compiler.ShapeSizeBytesFunction(), unknownTripCounts);
    if (!price.ok())
      return xla_cost::emitXlaError(loc, name(), "analyzing the compiled HLO",
                                    price.status());
    if (unknownTripCounts > 0)
      emitWarning(loc) << "cost backend 'xla_gpu' priced " << unknownTripCounts
                       << " while loop(s) of unknown trip count as one "
                          "iteration";
    setWholeKernelLatency(kernel.getBody().front(), *price);
    return success();
  }

private:
  // XLA's defaults with autotuning off: autotuning would time candidates on
  // a device.
  static xla::DebugOptions debugOptions() {
    xla::DebugOptions options = xla_cost::defaultDebugOptions();
    options.set_xla_gpu_autotune_level(0);
    return options;
  }

  // The target config of `spec`, parsed once per process.
  absl::StatusOr<const xla::gpu::GpuTargetConfig *>
  targetConfig(xla::gpu::GpuModel spec) {
    std::lock_guard<std::mutex> lock(configsMutex);
    auto it = configs.find(spec);
    if (it != configs.end())
      return &it->second;
    absl::StatusOr<se::GpuTargetConfigProto> proto =
        xla::gpu::GetGpuTargetConfig(spec);
    if (!proto.ok())
      return proto.status();
    absl::StatusOr<xla::gpu::GpuTargetConfig> config =
        xla::gpu::GpuTargetConfig::FromProto(*proto);
    if (!config.ok())
      return config.status();
    return &configs.emplace(spec, std::move(*config)).first->second;
  }

  xla::gpu::NVPTXCompiler compiler;
  std::mutex configsMutex;
  std::map<xla::gpu::GpuModel, xla::gpu::GpuTargetConfig> configs;
};

const CostBackendRegistrar registrar("xla_gpu", [] {
  return std::make_unique<XlaGpuBackend>();
});

} // namespace
} // namespace mlir::enzyme::distributed
