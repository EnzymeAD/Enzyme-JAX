#include "RooflineBackend.h"

#include "ComputeCost.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/SymbolTable.h"
#include "stablehlo/dialect/StablehloOps.h"

#include <cmath>

namespace mlir::enzyme::distributed {

namespace {

// The value of a numeric argument, a finite integer or float. An i1
// (boolean) IntegerAttr is rejected.
std::optional<double> numberOf(Attribute value) {
  std::optional<double> number;
  if (auto floatValue = dyn_cast<FloatAttr>(value))
    number = floatValue.getValueAsDouble();
  else if (auto integer = dyn_cast<IntegerAttr>(value);
           integer && !integer.getType().isInteger(1))
    number = integer.getValue().roundToDouble(
        /*isSigned=*/!integer.getType().isUnsignedInteger());
  if (number && !std::isfinite(*number))
    return std::nullopt;
  return number;
}

} // namespace

FailureOr<InHouseArguments>
InHouseArguments::read(DictionaryAttr args, const DeviceCostParams &meshDevice,
                       llvm::function_ref<InFlightDiagnostic()> emitError) {
  InHouseArguments arguments{meshDevice};
  // Reads a per-second rate that must be above 0, converting it to per
  // nanosecond.
  auto readRate = [&](NamedAttribute entry) -> FailureOr<double> {
    std::optional<double> rate = numberOf(entry.getValue());
    if (!rate || !(*rate > 0))
      return emitError() << "in-house cost backend argument '"
                         << entry.getName().getValue()
                         << "' must be a number above 0, got "
                         << entry.getValue();
    return *rate / kNsPerSecond;
  };
  for (NamedAttribute entry : args) {
    StringRef key = entry.getName().getValue();
    if (key == "flops" || key == "memory_bandwidth") {
      FailureOr<double> rate = readRate(entry);
      if (failed(rate))
        return failure();
      (key == "flops" ? arguments.device.flops
                      : arguments.device.memBandwidth) = *rate;
      continue;
    }
    return emitError() << "unknown in-house cost backend argument '" << key
                       << "' (known: flops, memory_bandwidth)";
  }
  return arguments;
}

InHouseArguments InHouseArguments::of(const CostTarget &target) {
  FailureOr<InHouseArguments> arguments =
      read(target.args, target.device, [&]() -> InFlightDiagnostic {
        llvm_unreachable("the backend checked its arguments");
      });
  return *arguments;
}

LogicalResult RooflineBackend::checkArguments(DictionaryAttr args,
                                              Location loc) const {
  return InHouseArguments::read(args, DeviceCostParams(),
                                [&] { return emitError(loc); });
}

LogicalResult RooflineBackend::annotate(ModuleOp kernelModule,
                                        const CostTarget &target) {
  auto kernel = SymbolTable(kernelModule).lookup<func::FuncOp>("kernel");
  assert(kernel && "a kernel module holds func.func @kernel");
  DeviceCostParams device = InHouseArguments::of(target).device;
  for (Operation &op : kernel.getBody().front().without_terminator())
    setLatency(&op, costOp(&op).value_or(OpCost{}).time(device));
  return success();
}

void RooflineBackend::normalizeForPricing(ModuleOp kernelModule) const {
  kernelModule.walk([](Operation *op) {
    if (auto slice = dyn_cast<stablehlo::SliceOp>(op)) {
      auto type = cast<RankedTensorType>(slice.getType());
      SmallVector<int64_t> starts(type.getRank(), 0), limits;
      for (auto [size, stride] :
           llvm::zip_equal(type.getShape(), slice.getStrides()))
        limits.push_back(size ? (size - 1) * stride + 1 : 0);
      slice.setStartIndices(starts);
      slice.setLimitIndices(limits);
      return;
    }
    if (auto pad = dyn_cast<stablehlo::PadOp>(op)) {
      auto operand = cast<RankedTensorType>(pad.getOperand().getType());
      auto result = cast<RankedTensorType>(pad.getType());
      SmallVector<int64_t> low(operand.getRank(), 0), high;
      for (auto [index, interior] : llvm::enumerate(pad.getInteriorPadding())) {
        int64_t size = operand.getDimSize(index);
        high.push_back(result.getDimSize(index) - size -
                       std::max<int64_t>(size - 1, 0) * interior);
      }
      pad.setEdgePaddingLow(low);
      pad.setEdgePaddingHigh(high);
      return;
    }
    if (auto constant = dyn_cast<stablehlo::ConstantOp>(op)) {
      auto type = cast<ShapedType>(constant.getType());
      Attribute zero = Builder(op->getContext()).getZeroAttr(type);
      if (zero)
        constant.setValueAttr(cast<ElementsAttr>(zero));
    }
  });
}

} // namespace mlir::enzyme::distributed
