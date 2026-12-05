#include "src/enzyme_ad/jax/Passes/Distributed/ExportedDeviceClasses.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/LoweredCommunication.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Transforms/RegionUtils.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/STLExtras.h"

#include <algorithm>
#include <map>

namespace mlir::enzyme::distributed {

namespace {

// Marks each collective of the prepared entry with its position, so that its
// clones in the classes' entries can be matched.
constexpr llvm::StringLiteral kCollectiveIdAttr = "enzymexla.collective_id";

// The elements of `operand` in the window of `starts`, `sizes` and `strides`,
// as `resultType`.
DenseIntElementsAttr sliceElements(DenseIntElementsAttr operand,
                                   ArrayRef<int64_t> starts,
                                   ArrayRef<int64_t> sizes,
                                   ArrayRef<int64_t> strides,
                                   ShapedType resultType) {
  ArrayRef<int64_t> shape = operand.getType().getShape();
  SmallVector<APInt> elements(operand.getValues<APInt>());
  SmallVector<APInt> window;
  SmallVector<int64_t> index(sizes.size(), 0);
  for (int64_t count = resultType.getNumElements(); count > 0; --count) {
    int64_t linear = 0;
    for (auto [dimension, extent] : llvm::enumerate(shape))
      linear = linear * extent + starts[dimension] +
               index[dimension] * strides[dimension];
    window.push_back(elements[linear]);
    // The next index in row-major order.
    for (int64_t dimension = sizes.size() - 1; dimension >= 0; --dimension) {
      if (++index[dimension] < sizes[dimension])
        break;
      index[dimension] = 0;
    }
  }
  return cast<DenseIntElementsAttr>(DenseElementsAttr::get(resultType, window));
}

int64_t scalarValue(DenseIntElementsAttr scalar) {
  APInt value = *scalar.getValues<APInt>().begin();
  return scalar.getElementType().isUnsignedInteger() ? value.getZExtValue()
                                                     : value.getSExtValue();
}

// The value of `value` on `device`, when it is computed from partition_id and
// integer constants by the ops a merged program's table lookup uses.
std::optional<DenseIntElementsAttr> evaluateOnDevice(Value value,
                                                     int64_t device) {
  Operation *op = value.getDefiningOp();
  if (!op)
    return std::nullopt;
  auto resultType = cast<ShapedType>(value.getType());
  auto operandValue = [&](unsigned index) {
    return evaluateOnDevice(op->getOperand(index), device);
  };
  if (auto constant = dyn_cast<stablehlo::ConstantOp>(op)) {
    if (auto elements = dyn_cast<DenseIntElementsAttr>(constant.getValue()))
      return elements;
    return std::nullopt;
  }
  if (isa<stablehlo::PartitionIdOp>(op))
    return cast<DenseIntElementsAttr>(DenseElementsAttr::get(
        resultType, APInt(resultType.getElementTypeBitWidth(), device)));
  if (isa<stablehlo::ReshapeOp>(op)) {
    std::optional<DenseIntElementsAttr> operand = operandValue(0);
    if (!operand)
      return std::nullopt;
    return cast<DenseIntElementsAttr>(operand->reshape(resultType));
  }
  if (isa<stablehlo::ConvertOp>(op)) {
    std::optional<DenseIntElementsAttr> operand = operandValue(0);
    auto target = dyn_cast<IntegerType>(resultType.getElementType());
    if (!operand || !target)
      return std::nullopt;
    bool fromUnsigned = operand->getElementType().isUnsignedInteger() ||
                        operand->getElementType().isInteger(1);
    SmallVector<APInt> converted;
    for (APInt element : operand->getValues<APInt>()) {
      unsigned width = target.getWidth();
      // An integer converts to a boolean by comparing with zero.
      if (width == 1)
        converted.push_back(APInt(1, !element.isZero()));
      else
        converted.push_back(fromUnsigned ? element.zextOrTrunc(width)
                                         : element.sextOrTrunc(width));
    }
    return cast<DenseIntElementsAttr>(
        DenseElementsAttr::get(resultType, converted));
  }
  if (auto slice = dyn_cast<stablehlo::SliceOp>(op)) {
    std::optional<DenseIntElementsAttr> operand = operandValue(0);
    if (!operand)
      return std::nullopt;
    return sliceElements(*operand, slice.getStartIndices(),
                         resultType.getShape(), slice.getStrides(), resultType);
  }
  if (auto slice = dyn_cast<stablehlo::DynamicSliceOp>(op)) {
    std::optional<DenseIntElementsAttr> operand = operandValue(0);
    if (!operand)
      return std::nullopt;
    ArrayRef<int64_t> shape = operand->getType().getShape();
    ArrayRef<int64_t> sizes = slice.getSliceSizes();
    SmallVector<int64_t> starts;
    for (auto [dimension, start] : llvm::enumerate(slice.getStartIndices())) {
      std::optional<DenseIntElementsAttr> index =
          evaluateOnDevice(start, device);
      if (!index)
        return std::nullopt;
      // StableHLO clamps each start so the window stays in bounds.
      starts.push_back(std::clamp<int64_t>(
          scalarValue(*index), 0, shape[dimension] - sizes[dimension]));
    }
    SmallVector<int64_t> strides(sizes.size(), 1);
    return sliceElements(*operand, starts, sizes, strides, resultType);
  }
  return std::nullopt;
}

// Replaces `caseOp` by the ops of its branch `branch`, its results by what
// that branch returns.
void inlineBranch(stablehlo::CaseOp caseOp, unsigned branch) {
  Block &body = caseOp.getBranches()[branch].front();
  caseOp->replaceAllUsesWith(body.getTerminator()->getOperands());
  caseOp->getBlock()->getOperations().splice(
      caseOp->getIterator(), body.getOperations(), body.begin(),
      body.getTerminator()->getIterator());
  caseOp->erase();
}

// Erases the ops of `entry`'s body that nothing reads and that have no
// effects: the index lookups of the inlined cases.
void eraseDeadOps(func::FuncOp entry) {
  Block &body = entry.getBody().front();
  // Readers follow what they read, so one pass in reverse erases chains.
  for (Operation &op : llvm::make_early_inc_range(llvm::reverse(body)))
    if (isOpTriviallyDead(&op))
      op.erase();
}

} // namespace

std::optional<unsigned> branchIndexOnDevice(stablehlo::CaseOp caseOp,
                                            int64_t device) {
  std::optional<DenseIntElementsAttr> index =
      evaluateOnDevice(caseOp.getIndex(), device);
  if (!index)
    return std::nullopt;
  int64_t value = scalarValue(*index);
  unsigned branches = caseOp.getBranches().size();
  if (value < 0 || value >= branches)
    return branches - 1;
  return value;
}

bool isResolvedPerDevice(stablehlo::CaseOp caseOp, unsigned devices) {
  for (unsigned device = 0; device < devices; ++device)
    if (!branchIndexOnDevice(caseOp, device))
      return false;
  return true;
}

std::vector<DeviceClass> splitDeviceClasses(ModuleOp module, func::FuncOp entry,
                                            unsigned devices) {
  // Post order, so a nested case is inlined before the case holding it.
  SmallVector<stablehlo::CaseOp> resolved;
  entry.walk([&](stablehlo::CaseOp caseOp) {
    if (isResolvedPerDevice(caseOp, devices))
      resolved.push_back(caseOp);
  });
  std::vector<DeviceClass> classes;
  if (resolved.empty()) {
    DeviceClass whole;
    whole.devices = llvm::to_vector(llvm::seq<int64_t>(0, devices));
    whole.entry = entry;
    classes.push_back(std::move(whole));
    return classes;
  }

  // Per device, the branch of each resolved case; equal keys share a class.
  std::map<std::vector<unsigned>, unsigned> classOfKey;
  std::vector<std::vector<unsigned>> keys;
  for (unsigned device = 0; device < devices; ++device) {
    std::vector<unsigned> key;
    for (stablehlo::CaseOp caseOp : resolved)
      key.push_back(*branchIndexOnDevice(caseOp, device));
    auto [it, inserted] = classOfKey.try_emplace(key, classes.size());
    if (inserted) {
      classes.emplace_back();
      keys.push_back(key);
    }
    classes[it->second].devices.push_back(device);
  }

  unsigned position = 0;
  Builder builder(module.getContext());
  entry.walk([&](Operation *op) {
    if (isHloCommunication(op))
      op->setAttr(kCollectiveIdAttr, builder.getI64IntegerAttr(position++));
  });
  // The resolved cases' positions among all cases in walk order, which a
  // clone's walk visits alike.
  DenseMap<Operation *, unsigned> casePosition;
  entry.walk([&](stablehlo::CaseOp caseOp) {
    unsigned next = casePosition.size();
    casePosition[caseOp] = next;
  });

  for (auto [deviceClass, key] : llvm::zip_equal(classes, keys)) {
    deviceClass.owned = module.clone();
    deviceClass.entry =
        SymbolTable(*deviceClass.owned).lookup<func::FuncOp>(entry.getName());
    SmallVector<stablehlo::CaseOp> cases;
    deviceClass.entry.walk(
        [&](stablehlo::CaseOp caseOp) { cases.push_back(caseOp); });
    for (auto [caseOp, branch] : llvm::zip_equal(resolved, key))
      inlineBranch(cases[casePosition.lookup(caseOp)], branch);
    eraseDeadOps(deviceClass.entry);
    deviceClass.entry.walk([&](Operation *op) {
      if (auto id = op->getAttrOfType<IntegerAttr>(kCollectiveIdAttr)) {
        deviceClass.collectiveIds[op] = id.getInt();
        op->removeAttr(kCollectiveIdAttr);
      }
    });
  }
  return classes;
}

bool takesPart(Operation *collective, const DecodedCommunication &decoded,
               ArrayRef<int64_t> devices) {
  auto isClassDevice = [&](int64_t device) {
    return llvm::binary_search(devices, device);
  };
  if (auto permute = dyn_cast<stablehlo::CollectivePermuteOp>(collective)) {
    SmallVector<int64_t> pairs(
        permute.getSourceTargetPairs().getValues<int64_t>());
    for (size_t pair = 0; pair + 1 < pairs.size(); pair += 2)
      if (pairs[pair] != pairs[pair + 1] &&
          (isClassDevice(pairs[pair]) || isClassDevice(pairs[pair + 1])))
        return true;
    return false;
  }
  return llvm::any_of(decoded.groups, [&](const DecodedGroup &group) {
    return group.devices.size() > 1 &&
           llvm::any_of(group.devices, isClassDevice);
  });
}

} // namespace mlir::enzyme::distributed
