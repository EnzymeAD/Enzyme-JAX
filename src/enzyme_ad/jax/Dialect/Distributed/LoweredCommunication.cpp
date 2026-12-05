#include "LoweredCommunication.h"

#include "ChunkAxis.h"
#include "ComputeCost.h"
#include "Utilities.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <limits>

namespace mlir::enzyme::distributed {

namespace {

// How far a decoded share may be from the declared one.
constexpr double kShareTolerance = 1e-9;

// The summary in `value`, or nullopt when it doesn't have the attribute's form
// (kCommunicationAttrName).
std::optional<CommunicationSummary> parseSummary(Attribute value) {
  auto dictionary = dyn_cast<DictionaryAttr>(value);
  if (!dictionary)
    return std::nullopt;
  auto pattern = dictionary.getAs<StringAttr>("pattern");
  auto digits = dictionary.getAs<ArrayAttr>("digits");
  auto shares = dictionary.getAs<ArrayAttr>("shares");
  auto bytesIn = dictionary.getAs<IntegerAttr>("bytes_in");
  auto bytesOut = dictionary.getAs<IntegerAttr>("bytes_out");
  if (!pattern || pattern.getValue() != toString(PrimitiveKind::Permute) ||
      !digits || !shares || digits.size() != shares.size() || !bytesIn ||
      !bytesOut || bytesIn.getInt() < 0 || bytesOut.getInt() < 0)
    return std::nullopt;
  CommunicationSummary summary{
      PrimitiveKind::Permute, {}, bytesIn.getInt(), bytesOut.getInt()};
  for (auto [digit, share] : llvm::zip_equal(digits, shares)) {
    auto fields = dyn_cast<DenseI64ArrayAttr>(digit);
    auto fraction = dyn_cast<FloatAttr>(share);
    // A digit's stride times its extent bounds it within its axis, so the
    // product must not overflow.
    if (!fields || fields.size() != 3 || fields[0] < 0 || fields[1] < 1 ||
        fields[2] < 2 ||
        fields[1] > std::numeric_limits<int64_t>::max() / fields[2] ||
        !fraction)
      return std::nullopt;
    double value = fraction.getValueAsDouble();
    // Written so that NaN is rejected too.
    if (!(value > 0 && value <= 1))
      return std::nullopt;
    summary.digits.push_back(
        {MeshDigit{(size_t)fields[0], fields[1], fields[2]}, value});
  }
  return summary;
}

int64_t getStaticBytes(Type type) {
  std::optional<double> bytes = staticTensorBytes(type);
  assert(bytes && "communication moves static tensors");
  return (int64_t)*bytes;
}

void printDigit(llvm::raw_ostream &os, const MeshDigit &digit) {
  os << "(" << digit.axis << ", " << digit.stride << ", " << digit.extent
     << ")";
}

std::string describe(StringRef kind, TypeRange operandTypes,
                     TypeRange resultTypes,
                     const CommunicationSummary &summary) {
  std::string text;
  llvm::raw_string_ostream os(text);
  os << kind << " (" << operandTypes << ") -> (" << resultTypes << ") "
     << toString(summary.pattern) << " over ";
  llvm::interleaveComma(summary.digits, os, [&](const CrossedDigit &crossed) {
    printDigit(os, crossed.digit);
    os << " share " << crossed.share;
  });
  os << ", bytes " << summary.bytesIn << " -> " << summary.bytesOut;
  return text;
}

int64_t encodeAxes(ArrayRef<int64_t> coordinates,
                   ArrayRef<PhysicalCommAxisType> axes) {
  int64_t device = 0;
  for (auto [coordinate, axis] : llvm::zip_equal(coordinates, axes))
    device += coordinate * (int64_t)axis.getIdStride();
  return device;
}

// The source-target pairs of a shift by `offset` over `group` (major first)
// on the mesh with axes `axes`, one per device whose shift carries out of the
// group's `carried` minor digits (every device when `carried` is 0).
SmallVector<int64_t> buildShiftPairs(ArrayRef<MeshDigit> group, int64_t offset,
                                     size_t carried,
                                     ArrayRef<PhysicalCommAxisType> axes) {
  int64_t groupSize = 1, carriedSize = 1;
  for (const MeshDigit &digit : group)
    groupSize *= digit.extent;
  for (const MeshDigit &digit : group.take_back(carried))
    carriedSize *= digit.extent;
  // The carried digits' value on a source whose shift carries out of them.
  int64_t carrying = offset > 0 ? carriedSize - 1 : 0;
  int64_t deviceCount = getDenseDeviceCount(axes);
  SmallVector<int64_t> pairs;
  pairs.reserve(2 * deviceCount / carriedSize);
  for (int64_t device = 0; device < deviceCount; ++device) {
    SmallVector<int64_t> coordinates = decodeAxes(device, axes);
    int64_t position = 0;
    for (const MeshDigit &digit : group)
      position =
          position * digit.extent + digitValue(coordinates[digit.axis], digit);
    if (position % carriedSize != carrying)
      continue;
    int64_t shifted = ((position + offset) % groupSize + groupSize) % groupSize;
    for (const MeshDigit &digit : llvm::reverse(group)) {
      int64_t old = digitValue(coordinates[digit.axis], digit);
      coordinates[digit.axis] += (shifted % digit.extent - old) * digit.stride;
      shifted /= digit.extent;
    }
    pairs.push_back(device);
    pairs.push_back(encodeAxes(coordinates, axes));
  }
  return pairs;
}

DenseIntElementsAttr makePairs(MLIRContext *context, ArrayRef<int64_t> pairs) {
  auto type = RankedTensorType::get({(int64_t)pairs.size() / 2, 2},
                                    IntegerType::get(context, 64));
  return DenseIntElementsAttr::get(type, pairs);
}

} // namespace

int64_t digitValue(int64_t coordinate, const MeshDigit &digit) {
  return (coordinate / digit.stride) % digit.extent;
}

SmallVector<int64_t> decodeAxes(int64_t device,
                                ArrayRef<PhysicalCommAxisType> axes) {
  return llvm::map_to_vector(axes, [&](PhysicalCommAxisType axis) {
    return (device / (int64_t)axis.getIdStride()) % (int64_t)axis.getExtent();
  });
}

void writeCommunicationSummary(Operation *op,
                               const CommunicationSummary &summary) {
  Builder builder(op->getContext());
  SmallVector<Attribute> digits, shares;
  for (const CrossedDigit &crossed : summary.digits) {
    digits.push_back(builder.getDenseI64ArrayAttr({(int64_t)crossed.digit.axis,
                                                   crossed.digit.stride,
                                                   crossed.digit.extent}));
    shares.push_back(builder.getF64FloatAttr(crossed.share));
  }
  op->setAttr(
      kCommunicationAttrName,
      builder.getDictionaryAttr(
          {builder.getNamedAttr(
               "pattern", builder.getStringAttr(toString(summary.pattern))),
           builder.getNamedAttr("digits", builder.getArrayAttr(digits)),
           builder.getNamedAttr("shares", builder.getArrayAttr(shares)),
           builder.getNamedAttr("bytes_in",
                                builder.getI64IntegerAttr(summary.bytesIn)),
           builder.getNamedAttr("bytes_out",
                                builder.getI64IntegerAttr(summary.bytesOut))}));
}

std::optional<CommunicationSummary> readCommunicationSummary(Operation *op) {
  Attribute value = op->getAttr(kCommunicationAttrName);
  if (!value)
    return std::nullopt;
  std::optional<CommunicationSummary> summary = parseSummary(value);
  assert(summary && "the attribute verifier checks the summary's form");
  return summary;
}

LogicalResult verifyCommunicationAttribute(Operation *op, Attribute value) {
  if (!isa<stablehlo::CollectivePermuteOp>(op))
    return op->emitOpError()
           << "carries '" << kCommunicationAttrName
           << "', which only a stablehlo.collective_permute may carry";
  // The summary's bytes are a tile's, which only a static shape has.
  auto isStatic = [](Type type) {
    auto tensor = dyn_cast<RankedTensorType>(type);
    return tensor && tensor.hasStaticShape();
  };
  if (!llvm::all_of(op->getOperandTypes(), isStatic) ||
      !llvm::all_of(op->getResultTypes(), isStatic))
    return op->emitOpError()
           << "carries '" << kCommunicationAttrName
           << "', which needs static ranked tensor operands and results";
  std::optional<CommunicationSummary> summary = parseSummary(value);
  if (!summary)
    return op->emitOpError()
           << "expects '" << kCommunicationAttrName
           << "' to be {pattern = \"permute\", digits = [array<i64: axis, "
              "stride, extent>, ...], shares = [f64 in (0, 1], one per "
              "digit], bytes_in, bytes_out = non-negative integers}, got "
           << value;
  // Digits of one axis are digits of one mixed-radix coordinate: the minor
  // one's stride times its extent divides the major one's stride. Digits
  // that overlap or don't nest can't be decoded apart.
  for (auto [index, first] : llvm::enumerate(summary->digits))
    for (const CrossedDigit &second :
         ArrayRef(summary->digits).drop_front(index + 1)) {
      const MeshDigit &a = first.digit, &b = second.digit;
      const MeshDigit &minor = a.stride <= b.stride ? a : b;
      const MeshDigit &major = a.stride <= b.stride ? b : a;
      if (a.axis == b.axis && major.stride % (minor.stride * minor.extent)) {
        InFlightDiagnostic error = op->emitOpError()
                                   << "expects '" << kCommunicationAttrName
                                   << "' to name nested digits, but ";
        std::string digits;
        llvm::raw_string_ostream os(digits);
        printDigit(os, a);
        os << " and ";
        printDigit(os, b);
        return error << digits << " don't nest";
      }
    }
  return success();
}

bool isHloCommunication(Operation *op) {
  return isa<stablehlo::CollectivePermuteOp, stablehlo::AllReduceOp,
             stablehlo::AllGatherOp, stablehlo::ReduceScatterOp,
             stablehlo::AllToAllOp, stablehlo::CollectiveBroadcastOp,
             stablehlo::SendOp, stablehlo::RecvOp>(op);
}

std::string describeCommunication(Operation *op) {
  return describeCommunication(makeCommunicationPart(op));
}

std::string describeCommunication(const Part::Communication &part) {
  return describe(part.kind, part.operandTypes, part.resultTypes, part.summary);
}

bool hasDeviceIds(Operation *op) {
  return !cast<stablehlo::CollectivePermuteOp>(op)
              .getSourceTargetPairs()
              .empty();
}

Part::Communication makeCommunicationPart(Operation *op) {
  std::optional<CommunicationSummary> summary = readCommunicationSummary(op);
  assert(summary && "a communication part's op carries a summary");
  return Part::Communication{op->getName().getStringRef().str(),
                             SmallVector<Type>(op->getOperandTypes()),
                             SmallVector<Type>(op->getResultTypes()),
                             std::move(*summary)};
}

PrimitiveStep priceCommunication(const CommunicationSummary &summary,
                                 const MeshCostParams &params) {
  assert(summary.pattern == PrimitiveKind::Permute &&
         "only permutes have a price line");
  // An atom's index only relates a step to a normal form, which a summary
  // has none of; the summary's order numbers them.
  std::vector<StepAtom> atoms;
  std::vector<double> shares;
  for (auto [index, crossed] : llvm::enumerate(summary.digits)) {
    atoms.push_back(StepAtom{crossed.digit.axis, index,
                             (uint64_t)crossed.digit.extent,
                             (uint64_t)crossed.digit.stride});
    shares.push_back(crossed.share);
  }
  return permuteFootprint(atoms, shares, summary.bytesIn, params);
}

std::optional<std::string> checkCommunicationIds(Operation *op,
                                                 PhysicalMeshOp realMesh) {
  assert(!getChunkAxis(realMesh) && "ids are numbered on the real mesh");
  std::optional<CommunicationSummary> summary = readCommunicationSummary(op);
  assert(summary && "checked ops carry a summary");
  assert(summary->pattern == PrimitiveKind::Permute &&
         "only permutes are emitted");
  auto permute = cast<stablehlo::CollectivePermuteOp>(op);
  SmallVector<PhysicalCommAxisType> axes = getPhysicalAxes(realMesh);
  int64_t deviceCount = getDenseDeviceCount(axes);

  std::string text;
  llvm::raw_string_ostream os(text);
  for (const CrossedDigit &crossed : summary->digits) {
    const MeshDigit &digit = crossed.digit;
    if (digit.axis >= axes.size() ||
        (int64_t)axes[digit.axis].getExtent() % (digit.stride * digit.extent)) {
      os << "digit ";
      printDigit(os, digit);
      os << " lies within no axis of the mesh";
      return text;
    }
  }
  SmallVector<int64_t> pairs(
      permute.getSourceTargetPairs().getValues<int64_t>());
  SmallVector<bool> isSource(deviceCount), isTarget(deviceCount);
  SmallVector<int64_t> crossings(summary->digits.size());
  for (size_t index = 0; index < pairs.size(); index += 2) {
    int64_t source = pairs[index], target = pairs[index + 1];
    if (source < 0 || source >= deviceCount || target < 0 ||
        target >= deviceCount) {
      os << "the pair (" << source << ", " << target
         << ") names a device outside the mesh's " << deviceCount;
      return text;
    }
    if (isSource[source] || isTarget[target]) {
      os << "device " << (isSource[source] ? source : target) << " is a "
         << (isSource[source] ? "source" : "target") << " twice";
      return text;
    }
    isSource[source] = isTarget[target] = true;
    SmallVector<int64_t> from = decodeAxes(source, axes);
    SmallVector<int64_t> to = decodeAxes(target, axes);
    // What each axis's coordinate holds outside the declared digits must not
    // change.
    for (auto [index, crossed] : llvm::enumerate(summary->digits)) {
      const MeshDigit &digit = crossed.digit;
      int64_t before = digitValue(from[digit.axis], digit);
      int64_t after = digitValue(to[digit.axis], digit);
      crossings[index] += before != after;
      from[digit.axis] -= before * digit.stride;
      to[digit.axis] -= after * digit.stride;
    }
    for (size_t axis = 0; axis < axes.size(); ++axis)
      if (from[axis] != to[axis]) {
        os << "the pair (" << source << ", " << target
           << ") crosses a digit of axis " << axis
           << " that the summary doesn't declare";
        return text;
      }
  }
  for (auto [crossed, count] : llvm::zip_equal(summary->digits, crossings)) {
    double share = (double)count / deviceCount;
    if (std::abs(share - crossed.share) > kShareTolerance) {
      os << "digit ";
      printDigit(os, crossed.digit);
      os << " is crossed by a share " << share << " of the devices, not "
         << crossed.share;
      return text;
    }
  }
  int64_t bytesIn = getStaticBytes(permute.getOperand().getType());
  int64_t bytesOut = getStaticBytes(permute.getType());
  if (bytesIn != summary->bytesIn || bytesOut != summary->bytesOut) {
    os << "the op moves " << bytesIn << " -> " << bytesOut
       << " bytes, not the declared " << summary->bytesIn << " -> "
       << summary->bytesOut;
    return text;
  }
  if (!permute.getChannelHandleAttr())
    return std::string("the op has no channel handle");
  return std::nullopt;
}

LogicalResult retargetFirstPairOffSummary(Operation *op,
                                          PhysicalMeshOp realMesh,
                                          ArrayRef<MeshDigit> candidates) {
  std::optional<CommunicationSummary> summary = readCommunicationSummary(op);
  assert(summary && "a retargeted op carries a summary");
  const MeshDigit *undeclared =
      llvm::find_if(candidates, [&](const MeshDigit &candidate) {
        return candidate.extent >= 2 &&
               llvm::none_of(summary->digits, [&](const CrossedDigit &crossed) {
                 return crossed.digit == candidate;
               });
      });
  auto permute = cast<stablehlo::CollectivePermuteOp>(op);
  SmallVector<int64_t> pairs(
      permute.getSourceTargetPairs().getValues<int64_t>());
  if (undeclared == candidates.end() || pairs.empty())
    return failure();
  SmallVector<PhysicalCommAxisType> axes = getPhysicalAxes(realMesh);
  SmallVector<int64_t> coordinates = decodeAxes(pairs[0], axes);
  int64_t old = digitValue(coordinates[undeclared->axis], *undeclared);
  coordinates[undeclared->axis] +=
      ((old + 1) % undeclared->extent - old) * undeclared->stride;
  pairs[1] = encodeAxes(coordinates, axes);
  permute.setSourceTargetPairsAttr(makePairs(op->getContext(), pairs));
  return success();
}

stablehlo::ChannelHandleAttr
createUniqueStablehloChannelHandle(MLIRContext *context) {
  // StableHLO channel ids are global within this process and independent of
  // which communication op kind requests the next id.
  static std::atomic<int64_t> nextChannelId{1};
  // StableHLO collectives use channel type 0.
  constexpr int64_t kCollectiveChannelType = 0;
  return stablehlo::ChannelHandleAttr::get(
      context, nextChannelId.fetch_add(1, std::memory_order_relaxed),
      kCollectiveChannelType);
}

void assignFreshChannel(Operation *op) {
  cast<stablehlo::CollectivePermuteOp>(op).setChannelHandleAttr(
      createUniqueStablehloChannelHandle(op->getContext()));
}

Value buildShiftPermute(LoweringContext &context, Value value,
                        ArrayRef<MeshDigit> group, int64_t offset,
                        size_t carried) {
  assert(std::abs(offset) == 1 && "only shifts by one are built");
  assert(carried < group.size() && "a shift crosses a digit above the carry");
  [[maybe_unused]] std::optional<size_t> chunkAxis = getChunkAxis(context.mesh);
  assert(llvm::none_of(
             group,
             [&](const MeshDigit &digit) { return digit.axis == chunkAxis; }) &&
         "a term doesn't communicate over its chunk digit");
  MLIRContext *mlirContext = context.builder.getContext();
  int64_t bytes = getStaticBytes(value.getType());

  // A shift by one carries into digit j only when every digit minor to it
  // wraps, which happens on one in (the product of their extents) devices.
  // Only the devices that carry out of the carried digits send, and they
  // cross every carried digit.
  CommunicationSummary summary{PrimitiveKind::Permute, {}, bytes, bytes};
  int64_t carriedSize = 1;
  for (const MeshDigit &digit : group.take_back(carried))
    carriedSize *= digit.extent;
  int64_t minorSize = 1;
  for (auto [index, digit] : llvm::enumerate(llvm::reverse(group))) {
    summary.digits.push_back(
        {digit, 1.0 / (index < carried ? carriedSize : minorSize)});
    minorSize *= digit.extent;
  }
  std::reverse(summary.digits.begin(), summary.digits.end());

  SmallVector<int64_t> pairs;
  if (context.emitDeviceIds)
    pairs = buildShiftPairs(group, offset, carried, getRealAxes(context.mesh));
  auto permute = context.builder.create<stablehlo::CollectivePermuteOp>(
      context.loc, value.getType(), value, makePairs(mlirContext, pairs),
      stablehlo::ChannelHandleAttr());
  writeCommunicationSummary(permute, summary);
  return permute.getResult();
}

} // namespace mlir::enzyme::distributed
