#include "RooflineBackend.h"

#include "ComputeCost.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/SymbolTable.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::enzyme::distributed {

LogicalResult RooflineBackend::annotate(ModuleOp kernelModule,
                                        const CostTarget &target) {
  auto kernel = SymbolTable(kernelModule).lookup<func::FuncOp>("kernel");
  assert(kernel && "a kernel module holds func.func @kernel");
  for (Operation &op : kernel.getBody().front().without_terminator())
    setLatency(&op, costOp(&op).value_or(OpCost{}).time(target.device));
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
