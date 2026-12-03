#include "GrammarRegistry.h"

#include "LoweredCommunication.h"
#include "TermLowering.h"
#include "Utilities.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "stablehlo/dialect/StablehloOps.h"

#include <functional>
#include <numeric>

namespace mlir::enzyme::distributed {

namespace {

// Whether every digit of `tensor.dims` appears exactly once across its layout
// and local order, and nothing else does.
bool coversEachDigitOnce(const TensorAssignment &tensor) {
  SmallVector<SmallVector<int>> counts;
  for (ArrayRef<int64_t> digits : tensor.dims)
    counts.emplace_back(digits.size(), 0);
  auto count = [&](DigitPlace place) {
    if (place.dimension < 0 || place.dimension >= (int64_t)counts.size() ||
        place.digit < 0 ||
        place.digit >= (int64_t)counts[place.dimension].size())
      return false;
    ++counts[place.dimension][place.digit];
    return true;
  };
  for (const std::optional<DigitPlace> &place : tensor.layout)
    if (place && !count(*place))
      return false;
  for (ArrayRef<DigitPlace> dimension : tensor.localOrder)
    for (DigitPlace place : dimension)
      if (!count(place))
        return false;
  return llvm::all_of(counts, [](ArrayRef<int> row) {
    return llvm::all_of(row, [](int times) { return times == 1; });
  });
}

// Whether every mesh digit a tensor holds has the extent of the place that
// holds it. getLocalType sizes the local shape from the digits left unheld, so
// a held place with a different extent would leave the local shape out of step
// with the mesh.
bool heldExtentsMatchMesh(const TensorAssignment &tensor,
                          ArrayRef<MeshDigit> digits) {
  for (auto [place, digit] : llvm::zip_equal(tensor.layout, digits))
    if (place && getDigitExtent(tensor, *place) != digit.extent)
      return false;
  return true;
}

Type getElementType(Type type) {
  if (auto derivation = dyn_cast<DerivationTensorType>(type))
    return derivation.getElementType();
  return cast<ShapedType>(type).getElementType();
}

// The Kernel part for one emitted StableHLO op.
Part::Kernel makeKernelFromOp(Operation &op) {
  return makeKernel(op.getName().getStringRef(), op.getOperandTypes(),
                    op.getResultTypes(), op.getAttrDictionary());
}

} // namespace

Part::Kernel makeKernel(StringRef kind, TypeRange operandTypes,
                        TypeRange resultTypes, DictionaryAttr attributes) {
  Part::Kernel kernel;
  kernel.kind = kind.str();
  for (Type type : operandTypes) {
    auto tensor = cast<RankedTensorType>(type);
    kernel.operandShapes.emplace_back(tensor.getShape());
    kernel.operandElementTypes.push_back(tensor.getElementType());
  }
  for (Type type : resultTypes) {
    auto tensor = cast<RankedTensorType>(type);
    kernel.resultShapes.emplace_back(tensor.getShape());
    kernel.resultElementTypes.push_back(tensor.getElementType());
  }
  kernel.attributes = attributes;
  return kernel;
}

std::string printPart(const Part &part) {
  std::string text;
  llvm::raw_string_ostream os(text);
  if (auto *collective = std::get_if<NormalizedCollective>(&part.content)) {
    os << "part collective, element bytes " << collective->elementBytes << "\n"
       << describeNormalizedCollective(*collective);
    return text;
  }
  if (auto *communication = std::get_if<Part::Communication>(&part.content))
    return "part communication " + describeCommunication(*communication);
  const auto &kernel = std::get<Part::Kernel>(part.content);
  auto printTypes = [&](ArrayRef<SmallVector<int64_t>> shapes,
                        ArrayRef<Type> elementTypes) {
    llvm::interleaveComma(
        llvm::zip_equal(shapes, elementTypes), os, [&](auto pair) {
          os << RankedTensorType::get(std::get<0>(pair), std::get<1>(pair));
        });
  };
  os << "part " << kernel.kind << " (";
  printTypes(kernel.operandShapes, kernel.operandElementTypes);
  os << ") -> (";
  printTypes(kernel.resultShapes, kernel.resultElementTypes);
  os << ") " << kernel.attributes;
  return text;
}

bool sameTensorAssignment(const TensorAssignment &lhs,
                          const TensorAssignment &rhs) {
  return lhs.dims == rhs.dims && lhs.layout == rhs.layout &&
         lhs.localOrder == rhs.localOrder;
}

bool sameTermAssignment(const TermAssignment &lhs, const TermAssignment &rhs) {
  return lhs.mesh.symbol == rhs.mesh.symbol &&
         lhs.mesh.digits == rhs.mesh.digits &&
         llvm::equal(lhs.inputs, rhs.inputs, sameTensorAssignment) &&
         llvm::equal(lhs.outputs, rhs.outputs, sameTensorAssignment);
}

Value buildIndexFromDigits(LoweringContext &context,
                           const TensorAssignment &tensor,
                           RankedTensorType indexType,
                           function_ref<int64_t(DigitPlace)> weightOf) {
  OpBuilder &builder = context.builder;
  Location loc = context.loc;
  auto splat = [&](RankedTensorType type, int64_t value) -> Value {
    return builder.create<stablehlo::ConstantOp>(
        loc, DenseElementsAttr::get(type, builder.getI64IntegerAttr(value)));
  };
  auto scalarType = RankedTensorType::get({}, builder.getI64Type());

  // The held digits contribute one device-dependent scalar.
  Value held = splat(scalarType, 0);
  for (auto [place, coordinate] :
       llvm::zip_equal(tensor.layout, context.deviceCoordinates)) {
    if (!place || weightOf(*place) == 0)
      continue;
    Value weight = splat(scalarType, weightOf(*place));
    Value scaled = builder.create<stablehlo::MulOp>(loc, coordinate, weight);
    held = builder.create<stablehlo::AddOp>(loc, held, scaled);
  }
  Value index = builder.create<stablehlo::BroadcastInDimOp>(
      loc, indexType, held, builder.getDenseI64ArrayAttr({}));

  // Each local digit contributes its value along its local dimension.
  for (auto [localDimension, places] : llvm::enumerate(tensor.localOrder)) {
    if (llvm::all_of(places,
                     [&](DigitPlace place) { return weightOf(place) == 0; }))
      continue;
    SmallVector<uint64_t> extents = getDigitExtents(tensor, places);
    SmallVector<uint64_t> localStrides = axis::digitStrides(extents);
    Value position = builder.create<stablehlo::IotaOp>(
        loc, indexType, builder.getI64IntegerAttr(localDimension));
    for (auto [place, extent, localStride] :
         llvm::zip_equal(places, extents, localStrides)) {
      if (weightOf(place) == 0)
        continue;
      Value localWeight = splat(indexType, localStride);
      Value quotient =
          builder.create<stablehlo::DivOp>(loc, position, localWeight);
      Value digit = builder.create<stablehlo::RemOp>(loc, quotient,
                                                     splat(indexType, extent));
      Value scaled = builder.create<stablehlo::MulOp>(
          loc, digit, splat(indexType, weightOf(place)));
      index = builder.create<stablehlo::AddOp>(loc, index, scaled);
    }
  }
  return index;
}

void appendIndexParts(MLIRContext *context, const TensorAssignment &tensor,
                      RankedTensorType indexType,
                      function_ref<int64_t(DigitPlace)> weightOf,
                      SmallVectorImpl<Part> &parts) {
  OpBuilder builder(context);
  auto scalarType = RankedTensorType::get({}, builder.getI64Type());
  auto add = [&](StringRef kind, ArrayRef<Type> operands, Type result,
                 ArrayRef<NamedAttribute> attributes = {}) {
    parts.push_back(Part{makeKernel(kind, operands, ArrayRef<Type>(result),
                                    builder.getDictionaryAttr(attributes))});
  };
  auto splat = [&](RankedTensorType type, int64_t value) {
    add("stablehlo.constant", {}, type,
        {builder.getNamedAttr(
            "value",
            DenseElementsAttr::get(type, builder.getI64IntegerAttr(value)))});
  };

  splat(scalarType, 0);
  for (const std::optional<DigitPlace> &place : tensor.layout) {
    if (!place || weightOf(*place) == 0)
      continue;
    splat(scalarType, weightOf(*place));
    add("stablehlo.multiply", {scalarType, scalarType}, scalarType);
    add("stablehlo.add", {scalarType, scalarType}, scalarType);
  }
  add("stablehlo.broadcast_in_dim", {scalarType}, indexType,
      {builder.getNamedAttr("broadcast_dimensions",
                            builder.getDenseI64ArrayAttr({}))});

  for (auto [localDimension, places] : llvm::enumerate(tensor.localOrder)) {
    if (llvm::all_of(places,
                     [&](DigitPlace place) { return weightOf(place) == 0; }))
      continue;
    SmallVector<uint64_t> extents = getDigitExtents(tensor, places);
    SmallVector<uint64_t> localStrides = axis::digitStrides(extents);
    add("stablehlo.iota", {}, indexType,
        {builder.getNamedAttr("iota_dimension",
                              builder.getI64IntegerAttr(localDimension))});
    for (auto [place, extent, localStride] :
         llvm::zip_equal(places, extents, localStrides)) {
      if (weightOf(place) == 0)
        continue;
      splat(indexType, localStride);
      add("stablehlo.divide", {indexType, indexType}, indexType);
      splat(indexType, extent);
      add("stablehlo.remainder", {indexType, indexType}, indexType);
      splat(indexType, weightOf(place));
      add("stablehlo.multiply", {indexType, indexType}, indexType);
      add("stablehlo.add", {indexType, indexType}, indexType);
    }
  }
}

OwnedPosition buildOwnedPosition(LoweringContext &context,
                                 const TensorAssignment &tensor,
                                 int64_t dimension, Value global) {
  OpBuilder &builder = context.builder;
  Location loc = context.loc;
  auto type = cast<RankedTensorType>(global.getType());
  Type elementType = type.getElementType();
  auto splat = [&](int64_t value) -> Value {
    return builder.create<stablehlo::ConstantOp>(
        loc, DenseElementsAttr::get(
                 type, builder.getIntegerAttr(elementType, value)));
  };

  ArrayRef<int64_t> extents = tensor.dims[dimension];
  SmallVector<uint64_t> weights =
      axis::digitStrides(SmallVector<uint64_t>(extents.begin(), extents.end()));
  ArrayRef<DigitPlace> localPlaces = tensor.localOrder[dimension];
  assert(llvm::equal(localPlaces, getNaturalLocalOrder(
                                      tensor.dims, tensor.layout)[dimension]) &&
         "the dimension's local digits are its own, in natural order");
  SmallVector<uint64_t> localStrides =
      axis::digitStrides(getDigitExtents(tensor, localPlaces));

  Value owned, local;
  size_t nextLocal = 0;
  for (auto [digit, extent] : llvm::enumerate(extents)) {
    // The digit's value; the major digit needs no remainder, since `global`
    // is below the dimension's size.
    Value value = global;
    if (weights[digit] != 1) {
      Value weight = splat(weights[digit]);
      value = builder.create<stablehlo::DivOp>(loc, value, weight);
    }
    if (digit != 0) {
      Value digitExtent = splat(extent);
      value = builder.create<stablehlo::RemOp>(loc, value, digitExtent);
    }
    if (std::optional<size_t> meshDigit =
            getHoldingMeshDigit(tensor, {dimension, (int64_t)digit})) {
      Value coordinate = context.deviceCoordinates[*meshDigit];
      if (elementType != builder.getI64Type())
        coordinate = builder.create<stablehlo::ConvertOp>(
            loc, RankedTensorType::get({}, elementType), coordinate);
      coordinate = builder.create<stablehlo::BroadcastInDimOp>(
          loc, type, coordinate, builder.getDenseI64ArrayAttr({}));
      Value match = builder.create<stablehlo::CompareOp>(
          loc, value, coordinate, stablehlo::ComparisonDirection::EQ);
      owned =
          owned
              ? builder.create<stablehlo::AndOp>(loc, owned, match).getResult()
              : match;
      continue;
    }
    if (uint64_t stride = localStrides[nextLocal++]; stride != 1) {
      Value localStride = splat(stride);
      value = builder.create<stablehlo::MulOp>(loc, value, localStride);
    }
    local =
        local ? builder.create<stablehlo::AddOp>(loc, local, value).getResult()
              : value;
  }
  if (!local)
    local = splat(0);
  if (!owned)
    owned = builder.create<stablehlo::ConstantOp>(
        loc, DenseElementsAttr::get(type.clone(builder.getI1Type()), true));
  return {owned, local};
}

// The element types of `op`'s inputs and outputs, per tensor position. A
// GrammarTermOp's inputs are its tensor operands (its other operands are axes),
// and its outputs are term_outputs; their element types are on the tensor
// nodes that define them.
std::pair<SmallVector<Type>, SmallVector<Type>> getElementTypes(Operation *op) {
  SmallVector<Type> inputs, outputs;
  if (auto term = dyn_cast<GrammarTermOp>(op)) {
    for (Value input : term.getInputs())
      inputs.push_back(getElementType(input.getType()));
    for (int64_t position = 0, count = term.getOutputs().size();
         position < count; ++position)
      outputs.push_back(
          getElementType(term.getTensor(true, position).getType()));
    return {inputs, outputs};
  }
  for (Value operand : op->getOperands())
    inputs.push_back(getElementType(operand.getType()));
  for (Type type : op->getResultTypes())
    outputs.push_back(getElementType(type));
  return {inputs, outputs};
}

SmallVector<PhysicalCommAxisType> getPhysicalAxes(PhysicalMeshOp mesh) {
  return llvm::map_to_vector(mesh.getAxesAttr(), [](Attribute axis) {
    return cast<PhysicalCommAxisType>(cast<TypeAttr>(axis).getValue());
  });
}

int64_t getDigitExtent(const TensorAssignment &tensor, DigitPlace place) {
  return tensor.dims[place.dimension][place.digit];
}

SmallVector<uint64_t> getDigitExtents(const TensorAssignment &tensor,
                                      ArrayRef<DigitPlace> places) {
  return llvm::map_to_vector(places, [&](DigitPlace place) -> uint64_t {
    return getDigitExtent(tensor, place);
  });
}

PhysicalMeshOp getAssignmentMesh(Operation *op,
                                 const TermAssignment &assignment,
                                 PhysicalMeshOp programMesh) {
  return *resolvePhysicalMesh(op, assignment.mesh.symbol, programMesh);
}

int64_t getDigitWeight(const TensorAssignment &tensor, DigitPlace place) {
  SmallVector<uint64_t> extents(tensor.dims[place.dimension].begin(),
                                tensor.dims[place.dimension].end());
  return axis::digitStrides(extents)[place.digit];
}

std::optional<size_t> getHoldingMeshDigit(const TensorAssignment &tensor,
                                          DigitPlace place) {
  auto held = llvm::find(tensor.layout, place);
  if (held == tensor.layout.end())
    return std::nullopt;
  return held - tensor.layout.begin();
}

bool holdsDimension(const TensorAssignment &tensor, int64_t dimension) {
  return llvm::any_of(tensor.layout, [&](std::optional<DigitPlace> place) {
    return place && place->dimension == dimension;
  });
}

SmallVector<std::optional<std::pair<int64_t, int64_t>>>
getDimensionHolding(const TensorAssignment &tensor, int64_t dimension) {
  return llvm::map_to_vector(tensor.layout,
                             [&](std::optional<DigitPlace> place)
                                 -> std::optional<std::pair<int64_t, int64_t>> {
                               if (!place || place->dimension != dimension)
                                 return std::nullopt;
                               return std::pair(getDigitExtent(tensor, *place),
                                                getDigitWeight(tensor, *place));
                             });
}

SmallVector<SmallVector<DigitPlace>>
getNaturalLocalOrder(ArrayRef<SmallVector<int64_t>> dims,
                     ArrayRef<std::optional<DigitPlace>> layout) {
  SmallVector<SmallVector<DigitPlace>> order(dims.size());
  for (auto [dimension, digits] : llvm::enumerate(dims))
    for (int64_t digit = 0, count = digits.size(); digit < count; ++digit) {
      DigitPlace place{(int64_t)dimension, digit};
      if (!llvm::is_contained(layout, place))
        order[dimension].push_back(place);
    }
  return order;
}

int64_t getDimensionSize(ArrayRef<int64_t> digitExtents) {
  return std::accumulate(digitExtents.begin(), digitExtents.end(), int64_t(1),
                         std::multiplies<int64_t>());
}

RankedTensorType getGlobalType(const TensorAssignment &tensor,
                               Type elementType) {
  SmallVector<int64_t> shape;
  for (ArrayRef<int64_t> digits : tensor.dims)
    shape.push_back(getDimensionSize(digits));
  return RankedTensorType::get(shape, elementType);
}

RankedTensorType getLocalType(const TensorAssignment &tensor,
                              Type elementType) {
  assert(coversEachDigitOnce(tensor) &&
         "layout and localOrder must cover each digit exactly once");
  SmallVector<int64_t> shape;
  for (ArrayRef<DigitPlace> dimension : tensor.localOrder) {
    int64_t size = 1;
    for (DigitPlace place : dimension)
      size *= getDigitExtent(tensor, place);
    shape.push_back(size);
  }
  return RankedTensorType::get(shape, elementType);
}

// Emitted in the order partition_id, convert, then per digit: stride constant,
// extent constant, div, rem.
SmallVector<Value>
decodeDeviceCoordinates(OpBuilder &builder, Location loc,
                        ArrayRef<MeshDigit> digits,
                        ArrayRef<PhysicalCommAxisType> physicalAxes) {
  auto scalarType = RankedTensorType::get({}, builder.getI64Type());
  auto constant = [&](int64_t value) -> Value {
    return builder.create<stablehlo::ConstantOp>(
        loc, DenseIntElementsAttr::get(scalarType, value));
  };
  Value partitionId = builder.create<stablehlo::PartitionIdOp>(loc);
  Value id = builder.create<stablehlo::ConvertOp>(loc, scalarType, partitionId);
  SmallVector<Value> coordinates;
  for (const MeshDigit &digit : digits) {
    Value deviceStride =
        constant(digit.stride * physicalAxes[digit.axis].getIdStride());
    Value extent = constant(digit.extent);
    Value quotient = builder.create<stablehlo::DivOp>(loc, id, deviceStride);
    coordinates.push_back(
        builder.create<stablehlo::RemOp>(loc, quotient, extent));
  }
  return coordinates;
}

FailureOr<SmallVector<Part, 4>> partsOfScratchEmission(
    PhysicalMeshOp mesh, ArrayRef<MeshDigit> digits, TypeRange localInputTypes,
    Location loc,
    function_ref<FailureOr<SmallVector<Value>>(LoweringContext &, ValueRange)>
        emit) {
  FailureOr<LoweredTerm> scratch =
      emitOnScratch(mesh, digits, localInputTypes, loc, emit);
  if (failed(scratch))
    return failure();
  assert(succeeded(verify(*scratch->module)) && "scratch IR must verify");
  return readParts(scratch->getEmittedOps(), getPhysicalAxes(mesh), loc);
}

FailureOr<SmallVector<Part, 4>>
readParts(iterator_range<Block::iterator> emitted,
          ArrayRef<PhysicalCommAxisType> physicalAxes, Location loc) {
  SmallVector<Part, 4> parts;
  for (Operation &emittedOp : emitted) {
    if (auto collective = dyn_cast<DistributedCollectiveOp>(emittedOp)) {
      std::string reason;
      std::optional<NormalizedCollective> normal =
          normalizeCollective(collective, physicalAxes, reason);
      if (!normal)
        return mlir::emitError(loc) << reason;
      parts.push_back(Part{std::move(*normal)});
    } else if (emittedOp.hasAttr(kCommunicationAttrName)) {
      assert(!hasDeviceIds(&emittedOp) &&
             "parts are read off pricing lowerings, which build no ids");
      parts.push_back(Part{makeCommunicationPart(&emittedOp)});
    } else if (isa_and_nonnull<stablehlo::StablehloDialect>(
                   emittedOp.getDialect())) {
      parts.push_back(Part{makeKernelFromOp(emittedOp)});
    }
  }
  return parts;
}

FailureOr<SmallVector<Part, 4>>
partsByLowering(const GrammarKindEntry &entry, Operation *op,
                const TermAssignment &assignment) {
  FailureOr<PhysicalMeshOp> mesh =
      resolveSymbolOpFromAttr<PhysicalMeshOp>(op, assignment.mesh.symbol);
  if (failed(mesh))
    return op->emitError() << "unknown physical mesh "
                           << assignment.mesh.symbol;

  for ([[maybe_unused]] const TensorAssignment &tensor :
       llvm::concat<const TensorAssignment>(assignment.inputs,
                                            assignment.outputs))
    assert(heldExtentsMatchMesh(tensor, assignment.mesh.digits) &&
           "a held mesh digit must have the extent of its place in dims");

  FailureOr<LoweredTerm> lowered =
      lowerTermPerDevice(entry, op, assignment, *mesh);
  if (failed(lowered))
    return failure();
  assert(succeeded(verify(*lowered->module)) && "scratch IR must verify");
  return readParts(lowered->getEmittedOps(), getPhysicalAxes(*mesh),
                   op->getLoc());
}

FailureOr<SmallVector<Part, 4>> partsOf(const GrammarKindEntry &entry,
                                        Operation *op,
                                        const TermAssignment &assignment) {
  if (entry.parts)
    return entry.parts(op, assignment);
  return partsByLowering(entry, op, assignment);
}

namespace {

// A dictionary entry that is an array of arrays of integers.
std::optional<SmallVector<SmallVector<int64_t>>>
getIntegerLists(Operation *op, DictionaryAttr dictionary, StringRef name,
                const Twine &where) {
  auto lists = dictionary.getAs<ArrayAttr>(name);
  if (!lists) {
    op->emitError() << where << " needs an array `" << name << "`";
    return std::nullopt;
  }
  SmallVector<SmallVector<int64_t>> result;
  for (Attribute element : lists) {
    auto list = dyn_cast<DenseI64ArrayAttr>(element);
    if (!list) {
      op->emitError() << where << " `" << name
                      << "` must hold array<i64: ...> entries";
      return std::nullopt;
    }
    result.emplace_back(list.asArrayRef());
  }
  return result;
}

// The mesh digits must cover each physical axis whole, major-first, with the
// axes in physical order.
LogicalResult verifyMeshDigits(Operation *op, ArrayRef<MeshDigit> digits,
                               ArrayRef<PhysicalCommAxisType> physicalAxes) {
  size_t next = 0;
  for (auto [axisIndex, axis] : llvm::enumerate(physicalAxes)) {
    int64_t remaining = axis.getExtent();
    while (remaining > 1) {
      if (next == digits.size() || digits[next].axis != axisIndex ||
          digits[next].extent < 2 || remaining % digits[next].extent != 0 ||
          digits[next].stride != remaining / digits[next].extent)
        return op->emitError()
               << "mesh digits must cover physical axis " << axisIndex
               << " whole, major-first, with strides that follow from the "
                  "extents";
      remaining /= digits[next].extent;
      ++next;
    }
  }
  if (next != digits.size())
    return op->emitError() << "mesh digits has digits beyond the physical axes";
  return success();
}

FailureOr<TensorAssignment>
parseTensorAssignment(Operation *op, DictionaryAttr dictionary,
                      ArrayRef<MeshDigit> meshDigits, const Twine &where) {
  TensorAssignment tensor;
  std::optional<SmallVector<SmallVector<int64_t>>> dims =
      getIntegerLists(op, dictionary, "dims", where);
  std::optional<SmallVector<SmallVector<int64_t>>> layout =
      getIntegerLists(op, dictionary, "layout", where);
  if (!dims || !layout)
    return failure();
  for (ArrayRef<int64_t> digits : *dims) {
    if (llvm::any_of(digits, [](int64_t extent) { return extent < 2; }))
      return op->emitError() << where << " has a digit extent below 2";
    tensor.dims.emplace_back(digits);
  }

  if (layout->size() != meshDigits.size())
    return op->emitError() << where << " `layout` has " << layout->size()
                           << " entries, expected one per mesh digit ("
                           << meshDigits.size() << ")";
  auto parsePlace = [&](ArrayRef<int64_t> pair,
                        const Twine &what) -> std::optional<DigitPlace> {
    if (pair.size() != 2 || pair[0] < 0 ||
        pair[0] >= (int64_t)tensor.dims.size() || pair[1] < 0 ||
        pair[1] >= (int64_t)tensor.dims[pair[0]].size()) {
      op->emitError() << where << " " << what
                      << " must be (dimension, digit) naming a digit of `dims`";
      return std::nullopt;
    }
    return DigitPlace{pair[0], pair[1]};
  };
  for (auto [index, entry] : llvm::enumerate(*layout)) {
    if (entry.empty()) {
      tensor.layout.push_back(std::nullopt);
      continue;
    }
    std::optional<DigitPlace> place =
        parsePlace(entry, "`layout` entry " + Twine(index));
    if (!place)
      return failure();
    tensor.layout.push_back(place);
  }

  if (dictionary.contains("local")) {
    std::optional<SmallVector<SmallVector<int64_t>>> local =
        getIntegerLists(op, dictionary, "local", where);
    if (!local)
      return failure();
    for (ArrayRef<int64_t> flattened : *local) {
      if (flattened.size() % 2 != 0)
        return op->emitError()
               << where << " `local` entries must be (dimension, digit) pairs";
      SmallVector<DigitPlace> &dimension = tensor.localOrder.emplace_back();
      for (size_t at = 0; at < flattened.size(); at += 2) {
        std::optional<DigitPlace> place =
            parsePlace(flattened.slice(at, 2), "`local` place");
        if (!place)
          return failure();
        dimension.push_back(*place);
      }
    }
  } else {
    tensor.localOrder = getNaturalLocalOrder(tensor.dims, tensor.layout);
  }

  // The helpers' preconditions, checked here since the attribute is input.
  if (!coversEachDigitOnce(tensor))
    return op->emitError() << where
                           << " must place each digit of `dims` exactly once, "
                              "in `layout` or `local`";
  if (!heldExtentsMatchMesh(tensor, meshDigits))
    return op->emitError() << where
                           << " holds a mesh digit at a place whose extent "
                              "differs from the mesh digit's";
  return tensor;
}

} // namespace

FailureOr<TermAssignment> parseTermAssignment(Operation *op,
                                              DictionaryAttr attribute) {
  TermAssignment assignment;
  auto symbol = attribute.getAs<FlatSymbolRefAttr>("mesh");
  if (!symbol)
    return op->emitError() << "the term assignment needs a `mesh` symbol";
  assignment.mesh.symbol = symbol;
  FailureOr<PhysicalMeshOp> mesh =
      resolveSymbolOpFromAttr<PhysicalMeshOp>(op, symbol);
  if (failed(mesh))
    return op->emitError() << "unknown physical mesh " << symbol;

  std::optional<SmallVector<SmallVector<int64_t>>> digits =
      getIntegerLists(op, attribute, "digits", "the term assignment");
  if (!digits)
    return failure();
  SmallVector<PhysicalCommAxisType> physicalAxes = getPhysicalAxes(*mesh);
  for (ArrayRef<int64_t> digit : *digits) {
    if (digit.size() != 3 || digit[0] < 0 ||
        digit[0] >= (int64_t)physicalAxes.size())
      return op->emitError() << "a mesh digit must be (physical axis, stride, "
                                "extent) naming a physical axis of the mesh";
    assignment.mesh.digits.push_back(
        MeshDigit{(size_t)digit[0], digit[1], digit[2]});
  }
  if (failed(verifyMeshDigits(op, assignment.mesh.digits, physicalAxes)))
    return failure();

  for (bool isOutput : {false, true}) {
    StringRef name = isOutput ? "outputs" : "inputs";
    auto tensors = attribute.getAs<ArrayAttr>(name);
    if (!tensors)
      return op->emitError()
             << "the term assignment needs an array `" << name << "`";
    for (auto [position, element] : llvm::enumerate(tensors)) {
      auto dictionary = dyn_cast<DictionaryAttr>(element);
      if (!dictionary)
        return op->emitError() << name << " entries must be dictionaries";
      FailureOr<TensorAssignment> tensor =
          parseTensorAssignment(op, dictionary, assignment.mesh.digits,
                                getTensorPositionName(isOutput, position));
      if (failed(tensor))
        return failure();
      (isOutput ? assignment.outputs : assignment.inputs)
          .push_back(std::move(*tensor));
    }
  }
  return assignment;
}

namespace {

ArrayAttr printTensorAssignments(MLIRContext *context,
                                 ArrayRef<TensorAssignment> tensors) {
  Builder builder(context);
  auto list = [&](ArrayRef<int64_t> values) {
    return DenseI64ArrayAttr::get(context, values);
  };
  SmallVector<Attribute> printed;
  for (const TensorAssignment &tensor : tensors) {
    SmallVector<Attribute> dims, layout, local;
    for (ArrayRef<int64_t> digits : tensor.dims)
      dims.push_back(list(digits));
    for (const std::optional<DigitPlace> &place : tensor.layout)
      layout.push_back(place ? list({place->dimension, place->digit})
                             : list({}));
    for (ArrayRef<DigitPlace> dimension : tensor.localOrder) {
      SmallVector<int64_t> flattened;
      for (DigitPlace place : dimension)
        flattened.append({place.dimension, place.digit});
      local.push_back(list(flattened));
    }
    printed.push_back(builder.getDictionaryAttr(
        {builder.getNamedAttr("dims", builder.getArrayAttr(dims)),
         builder.getNamedAttr("layout", builder.getArrayAttr(layout)),
         builder.getNamedAttr("local", builder.getArrayAttr(local))}));
  }
  return builder.getArrayAttr(printed);
}

} // namespace

DictionaryAttr printTermAssignment(MLIRContext *context,
                                   const TermAssignment &assignment) {
  Builder builder(context);
  SmallVector<Attribute> digits;
  for (const MeshDigit &digit : assignment.mesh.digits)
    digits.push_back(DenseI64ArrayAttr::get(
        context, {(int64_t)digit.axis, digit.stride, digit.extent}));
  return builder.getDictionaryAttr(
      {builder.getNamedAttr("mesh", assignment.mesh.symbol),
       builder.getNamedAttr("digits", builder.getArrayAttr(digits)),
       builder.getNamedAttr("inputs",
                            printTensorAssignments(context, assignment.inputs)),
       builder.getNamedAttr(
           "outputs", printTensorAssignments(context, assignment.outputs))});
}

} // namespace mlir::enzyme::distributed
