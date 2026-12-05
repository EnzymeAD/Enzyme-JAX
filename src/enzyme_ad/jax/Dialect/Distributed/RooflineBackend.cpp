#include "RooflineBackend.h"

#include "ComputeCost.h"
#include "OptimisticEstimate.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/SymbolTable.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/StringExtras.h"

#include <algorithm>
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

// Reads `ceiling`, a table of fractions of the device's flops keyed by op
// class or by op class and element type, into `ceilings`.
LogicalResult readCeilings(Attribute ceiling, llvm::StringMap<double> &ceilings,
                           llvm::function_ref<InFlightDiagnostic()> emitError) {
  auto table = dyn_cast<DictionaryAttr>(ceiling);
  if (!table)
    return emitError() << "in-house cost backend argument 'ceiling' must be a "
                          "table of op classes, got "
                       << ceiling;
  for (NamedAttribute entry : table) {
    StringRef key = entry.getName().getValue();
    auto [opClass, elementType] = key.split('.');
    if (!llvm::is_contained(kHarnessOpClasses, opClass))
      return emitError() << "in-house cost backend argument 'ceiling' names "
                            "an unknown op class in '"
                         << key << "' (known: "
                         << llvm::join(std::begin(kHarnessOpClasses),
                                       std::end(kHarnessOpClasses), ", ")
                         << ")";
    if (key.contains('.') && elementType.empty())
      return emitError() << "in-house cost backend argument 'ceiling' entry '"
                         << key << "' names no element type after its class";
    std::optional<double> fraction = numberOf(entry.getValue());
    if (!fraction || !(*fraction > 0 && *fraction <= 1))
      return emitError() << "in-house cost backend argument 'ceiling' entry '"
                         << key << "' must be a number in (0, 1], got "
                         << entry.getValue();
    ceilings[key] = *fraction;
  }
  return success();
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
    if (key == "model") {
      auto model = dyn_cast<StringAttr>(entry.getValue());
      if (model && model.getValue() == "per_op")
        arguments.model = InHouseModel::PerOp;
      else if (model && model.getValue() == "optimistic")
        arguments.model = InHouseModel::Optimistic;
      else
        return emitError() << "in-house cost backend argument 'model' must be "
                              "\"per_op\" or \"optimistic\", got "
                           << entry.getValue();
      continue;
    }
    if (key == "launch") {
      std::optional<double> launch = numberOf(entry.getValue());
      if (!launch || !(*launch >= 0))
        return emitError() << "in-house cost backend argument 'launch' must "
                              "be a number of seconds at least 0, got "
                           << entry.getValue();
      arguments.launch = *launch * kNsPerSecond;
      continue;
    }
    if (key == "ceiling") {
      if (failed(readCeilings(entry.getValue(), arguments.ceilings, emitError)))
        return failure();
      continue;
    }
    return emitError() << "unknown in-house cost backend argument '" << key
                       << "' (known: flops, memory_bandwidth, model, launch, "
                          "ceiling)";
  }
  return arguments;
}

double InHouseArguments::ceiling(Operation *op) const {
  if (ceilings.empty())
    return 1;
  StringRef opClass = harnessOpClass(op);
  assert(op->getNumOperands() + op->getNumResults() > 0 &&
         "an op with flops has an operand or a result");
  Value typed = op->getNumOperands() ? op->getOperand(0) : op->getResult(0);
  std::string typedKey;
  llvm::raw_string_ostream(typedKey)
      << opClass << "." << getElementTypeOrSelf(typed.getType());
  if (auto it = ceilings.find(typedKey); it != ceilings.end())
    return it->second;
  if (auto it = ceilings.find(opClass); it != ceilings.end())
    return it->second;
  return 1;
}

InHouseArguments InHouseArguments::of(const CostTarget &target) {
  FailureOr<InHouseArguments> arguments =
      read(target.args, target.device, [&]() -> InFlightDiagnostic {
        llvm_unreachable("the backend checked its arguments");
      });
  return *arguments;
}

OptimisticPrice optimisticKernelPrice(Block &body,
                                      const InHouseArguments &arguments) {
  OptimisticPrice price;
  for (Operation &op : body.without_terminator()) {
    std::optional<OpCost> cost = costOp(&op);
    if (!cost) {
      ++price.numSkippedOps;
      continue;
    }
    if (cost->flops == 0)
      continue;
    price.flops += cost->flops;
    price.flopTime +=
        cost->flops / (arguments.device.flops * arguments.ceiling(&op));
  }
  price.memory = optimisticKernelMemory(body);
  price.memoryTime = price.memory.bytes() / arguments.device.memBandwidth;
  price.launch = arguments.launch;
  return price;
}

LogicalResult RooflineBackend::checkArguments(DictionaryAttr args,
                                              Location loc) const {
  return InHouseArguments::read(args, DeviceCostParams(),
                                [&] { return emitError(loc); });
}

bool RooflineBackend::pricesWholeKernel(const CostTarget &target) const {
  return InHouseArguments::of(target).model == InHouseModel::Optimistic;
}

LogicalResult RooflineBackend::annotate(ModuleOp kernelModule,
                                        const CostTarget &target) {
  auto kernel = SymbolTable(kernelModule).lookup<func::FuncOp>("kernel");
  assert(kernel && "a kernel module holds func.func @kernel");
  InHouseArguments arguments = InHouseArguments::of(target);
  Block &body = kernel.getBody().front();
  if (arguments.model == InHouseModel::PerOp) {
    for (Operation &op : body.without_terminator())
      setLatency(&op, costOp(&op).value_or(OpCost{}).time(arguments.device));
    return success();
  }
  // The whole price goes on the last op, so that the kernel's ops sum to it.
  double total = optimisticKernelPrice(body, arguments).time();
  for (Operation &op : body.without_terminator())
    setLatency(&op, &op == body.getTerminator()->getPrevNode() ? total : 0);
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
