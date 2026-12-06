#include "Dialect.h"
#include "MeshCostMetadata.h"
#include "Utilities.h"

#include "mlir/IR/PatternMatch.h"

#include "llvm/Support/MathExtras.h"

#include <cmath>
#include <cstdint>
#include <limits>

namespace mlir::enzyme::distributed {

uint64_t PhysicalMeshOp::getDeviceCount() {
  uint64_t count = 1;
  for (Attribute axisAttr : getAxesAttr()) {
    count *= cast<PhysicalCommAxisType>(cast<TypeAttr>(axisAttr).getValue())
                 .getExtent();
  }
  return count;
}

LogicalResult PhysicalMeshOp::verify() {
  SmallVector<PhysicalCommAxisType> physicalAxes;
  for (auto [idx, axisAttr] : llvm::enumerate(getAxesAttr())) {
    auto typeAttr = dyn_cast<TypeAttr>(axisAttr);
    if (!typeAttr) {
      return emitOpError() << "requires axes[" << idx << "] to be a TypeAttr";
    }
    auto axisType = dyn_cast<PhysicalCommAxisType>(typeAttr.getValue());
    if (!axisType) {
      return emitOpError() << "requires axes[" << idx
                           << "] to be a PhysicalCommAxisType attribute";
    }
    if (axisType.getExtent() == 0) {
      return emitOpError() << "requires axes[" << idx
                           << "] to have a positive extent";
    }
    physicalAxes.push_back(axisType);
  }

  // The export writes the device count as a 32-bit mhlo.num_partitions, and
  // on a dense mesh every id stride is below the device count, so this bound
  // also keeps the id strides within their 32 bits. The product saturates, so
  // one beyond 64 bits still exceeds the bound.
  constexpr uint64_t kMaxDeviceCount = std::numeric_limits<int32_t>::max();
  uint64_t deviceCount = 1;
  for (PhysicalCommAxisType axis : physicalAxes)
    deviceCount = llvm::SaturatingMultiply(deviceCount, axis.getExtent());
  if (deviceCount > kMaxDeviceCount) {
    return emitOpError() << "requires the product of the axis extents to be "
                            "at most "
                         << kMaxDeviceCount
                         << ", the largest device count the export can number";
  }

  // Device-id arithmetic everywhere downstream (coordinate decoding, replica
  // groups, permute tables, the export's device count) assumes the ids are
  // exactly 0..N-1, each naming one device.
  if (std::optional<DenseNumberingFault> fault =
          findDenseNumberingFault(physicalAxes)) {
    return emitOpError()
           << "requires the axes to number devices densely as 0..N-1, but axes["
           << fault->axisIndex << "] has id stride "
           << physicalAxes[fault->axisIndex].getIdStride() << ", not "
           << fault->expectedIdStride
           << ", the product of the extents of the axes before it in order of "
              "id stride";
  }

  auto verifyPerAxis = [&](ArrayAttr values, StringRef name,
                           bool strictlyPositive) -> LogicalResult {
    if (!values) {
      return success();
    }
    if (values.size() != getAxesAttr().size()) {
      return emitOpError() << "requires " << name << " to have one entry per "
                           << "axis (" << getAxesAttr().size() << "), got "
                           << values.size();
    }
    for (auto [idx, value] :
         llvm::enumerate(values.getAsValueRange<FloatAttr>())) {
      double v = value.convertToDouble();
      if (!std::isfinite(v) || v < 0.0 || (strictlyPositive && v == 0.0)) {
        return emitOpError() << "requires " << name << "[" << idx << "] to be "
                             << (strictlyPositive ? "positive" : "non-negative")
                             << " and finite";
      }
    }
    return success();
  };
  if (failed(verifyPerAxis(getAxisBandwidthsAttr(), "axis_bandwidths", true)) ||
      failed(verifyPerAxis(getAxisLatenciesAttr(), "axis_latencies", false))) {
    return failure();
  }

  if (ArrayAttr topologies = getAxisTopologiesAttr()) {
    if (topologies.size() != getAxesAttr().size()) {
      return emitOpError() << "requires axis_topologies to have one entry per "
                           << "axis (" << getAxesAttr().size() << "), got "
                           << topologies.size();
    }
    for (auto [idx, name] :
         llvm::enumerate(topologies.getAsValueRange<StringAttr>())) {
      if (!parseAxisTopology(name)) {
        return emitOpError()
               << "requires axis_topologies[" << idx
               << "] to be switch, ring or line, got '" << name << "'";
      }
    }
  }

  if (DictionaryAttr groups = getCollectiveGroupsAttr()) {
    std::string why;
    if (!parseCollectiveGroupRule(groups, why))
      return emitOpError() << "requires collective_groups " << why;
  }

  if (ArrayAttr inFlight = getAxisCollectivesInFlightAttr()) {
    if (inFlight.size() != getAxesAttr().size()) {
      return emitOpError() << "requires axis_collectives_in_flight to have one "
                           << "entry per axis (" << getAxesAttr().size()
                           << "), got " << inFlight.size();
    }
    for (auto [idx, value] :
         llvm::enumerate(inFlight.getAsValueRange<IntegerAttr>())) {
      if (value.isNegative()) {
        return emitOpError() << "requires axis_collectives_in_flight[" << idx
                             << "] to be non-negative";
      }
    }
  }

  auto verifyScalar = [&](FloatAttr value, StringRef name,
                          bool strictlyPositive) -> LogicalResult {
    if (!value) {
      return success();
    }
    double v = value.getValueAsDouble();
    if (!std::isfinite(v) || v < 0.0 || (strictlyPositive && v == 0.0)) {
      return emitOpError() << "requires " << name << " to be "
                           << (strictlyPositive ? "positive" : "non-negative")
                           << " and finite";
    }
    return success();
  };
  if (failed(verifyScalar(getLaunchLatencyAttr(), "launch_latency", false)) ||
      failed(verifyScalar(getDeviceFlopsAttr(), "device_flops", true)) ||
      failed(verifyScalar(getDeviceMemBandwidthAttr(), "device_mem_bandwidth",
                          true))) {
    return failure();
  }
  if (IntegerAttr capacity = getDeviceMemoryCapacityAttr();
      capacity && capacity.getInt() <= 0) {
    return emitOpError() << "requires device_memory_capacity to be positive";
  }
  if (std::optional<StringRef> overlap = getOverlap();
      overlap && *overlap != "none" && *overlap != "emit" &&
      *overlap != "backend") {
    return emitOpError()
           << "requires overlap to be none, emit or backend, got '" << *overlap
           << "'";
  }

  return success();
}

// Resolves the mesh through the module-wide SymbolTableCollection. Like
// resolveSymbolOpFromAttr, it searches the enclosing symbol tables from the
// nearest outward and stops at the first op with the name.
LogicalResult
GetPhysicalMeshAxesOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  Operation *named = nullptr;
  for (Operation *scope = (*this)->getParentOp(); scope && !named;
       scope = scope->getParentOp())
    if (scope->hasTrait<OpTrait::SymbolTable>())
      named = symbolTable.lookupSymbolIn(scope, getPhysicalMeshAttr());
  auto physicalMesh = dyn_cast_or_null<PhysicalMeshOp>(named);
  if (!physicalMesh) {
    return emitOpError() << "references unknown physical mesh symbol "
                         << getPhysicalMeshAttr();
  }

  ArrayAttr axisAttrs = physicalMesh.getAxesAttr();
  if (getAxes().size() != axisAttrs.size()) {
    return emitOpError() << "requires result count to match referenced "
                            "physical mesh axes size ("
                         << getAxes().size() << " != " << axisAttrs.size()
                         << ")";
  }

  for (auto [idx, axisAttr] : llvm::enumerate(axisAttrs)) {
    auto typeAttr = dyn_cast<TypeAttr>(axisAttr);
    if (!typeAttr) {
      return emitOpError() << "requires referenced physical mesh axes[" << idx
                           << "] to be a TypeAttr";
    }

    auto expectedAxisType = dyn_cast<PhysicalCommAxisType>(typeAttr.getValue());
    if (!expectedAxisType) {
      return emitOpError() << "requires referenced physical mesh axes[" << idx
                           << "] to be a PhysicalCommAxisType attribute";
    }

    auto actualAxisType =
        dyn_cast<PhysicalCommAxisType>(getAxes()[idx].getType());
    if (!actualAxisType) {
      return emitOpError() << "requires result #" << idx
                           << " to have PhysicalCommAxisType";
    }

    if (actualAxisType != expectedAxisType) {
      return emitOpError() << "requires result #" << idx << " to have type "
                           << expectedAxisType << ", but got "
                           << actualAxisType;
    }
  }

  return success();
}

LogicalResult LogicalMeshAxesOp::inferReturnTypes(
    MLIRContext *context, std::optional<Location> location, ValueRange operands,
    DictionaryAttr attributes, PropertyRef properties, RegionRange regions,
    SmallVectorImpl<Type> &inferredReturnTypes) {
  LogicalMeshAxesOpAdaptor adaptor(operands, attributes, properties, regions);

  int64_t extent = adaptor.getExtent();
  if (extent <= 0) {
    if (location) {
      mlir::emitError(*location)
          << "requires extent to be positive, got " << extent;
    }
    return failure();
  }

  inferredReturnTypes.push_back(LogicalMeshAxisType::get(
      context, static_cast<axis::AxisExtentT>(extent)));
  return success();
}

namespace {
// LogicalMeshAxesOp/DeviceLocalAxisOp both deliberately opt out of Pure (see
// DeclarativeMetadataTrait): two structurally-identical declarations denote
// two distinct axes, so they must never be CSE'd together. That trait choice
// also opts each op out of MLIR's generic DCE, since DCE and CSE both key off
// the same memory-effect-free check. PruneUnusedMetadataAxis restores DCE --
// templated since both ops need the exact same single-result "erase if
// unused" logic, differing only in their concrete op type.
template <typename ConcreteOp>
struct PruneUnusedMetadataAxis : public OpRewritePattern<ConcreteOp> {
  using OpRewritePattern<ConcreteOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(ConcreteOp op,
                                PatternRewriter &rewriter) const override {
    if (!op->getResult(0).use_empty()) {
      return failure();
    }
    rewriter.eraseOp(op);
    return success();
  }
};
} // namespace

void LogicalMeshAxesOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                                    MLIRContext *context) {
  results.add<PruneUnusedMetadataAxis<LogicalMeshAxesOp>>(context);
}

LogicalResult ReplicationAxisOp::inferReturnTypes(
    MLIRContext *context, std::optional<Location> location, ValueRange operands,
    DictionaryAttr attributes, PropertyRef properties, RegionRange regions,
    SmallVectorImpl<Type> &inferredReturnTypes) {
  ReplicationAxisOpAdaptor adaptor(operands, attributes, properties, regions);

  int64_t extent = adaptor.getExtent();
  if (extent <= 0) {
    if (location) {
      mlir::emitError(*location)
          << "requires extent to be positive, got " << extent;
    }
    return failure();
  }

  inferredReturnTypes.push_back(ReplicationAxisType::get(
      context, static_cast<axis::AxisExtentT>(extent)));
  return success();
}

LogicalResult DeviceLocalAxisOp::inferReturnTypes(
    MLIRContext *context, std::optional<Location> location, ValueRange operands,
    DictionaryAttr attributes, PropertyRef properties, RegionRange regions,
    SmallVectorImpl<Type> &inferredReturnTypes) {
  DeviceLocalAxisOpAdaptor adaptor(operands, attributes, properties, regions);

  int64_t extent = adaptor.getExtent();
  if (extent <= 0) {
    if (location) {
      mlir::emitError(*location)
          << "requires extent to be positive, got " << extent;
    }
    return failure();
  }

  inferredReturnTypes.push_back(DeviceLocalAxisType::get(
      context, static_cast<axis::AxisExtentT>(extent)));
  return success();
}

void DeviceLocalAxisOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                                    MLIRContext *context) {
  results.add<PruneUnusedMetadataAxis<DeviceLocalAxisOp>>(context);
}

} // namespace mlir::enzyme::distributed
