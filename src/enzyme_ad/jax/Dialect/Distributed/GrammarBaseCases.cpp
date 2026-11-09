#include "GrammarRegistry.h"

#include "Utilities.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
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
    if (place && tensor.dims[place->dimension][place->digit] != digit.extent)
      return false;
  return true;
}

// The mesh's physical axis types, in physical order.
SmallVector<PhysicalCommAxisType> getPhysicalAxes(PhysicalMeshOp mesh) {
  return llvm::map_to_vector(mesh.getAxesAttr(), [](Attribute axis) {
    return cast<PhysicalCommAxisType>(cast<TypeAttr>(axis).getValue());
  });
}

Type getElementType(Type type) {
  if (auto derivation = dyn_cast<DerivationTensorType>(type))
    return derivation.getElementType();
  return cast<ShapedType>(type).getElementType();
}

// The element types of `op`'s inputs and outputs, per tensor position. A
// GrammarTermOp's outputs are term_outputs; their element types are on the
// tensor nodes that define them.
std::pair<SmallVector<Type>, SmallVector<Type>> getElementTypes(Operation *op) {
  SmallVector<Type> inputs;
  for (Value operand : op->getOperands())
    inputs.push_back(getElementType(operand.getType()));
  SmallVector<Type> outputs;
  if (auto term = dyn_cast<GrammarTermOp>(op)) {
    for (int64_t position = 0, count = term.getOutputs().size();
         position < count; ++position)
      outputs.push_back(
          getElementType(term.getTensor(true, position).getType()));
  } else {
    for (Type type : op->getResultTypes())
      outputs.push_back(getElementType(type));
  }
  return {inputs, outputs};
}

// The Kernel part for one emitted StableHLO op.
Part::Kernel makeKernel(Operation &op) {
  Part::Kernel kernel;
  kernel.kind = op.getName().getStringRef().str();
  for (Type type : op.getOperandTypes()) {
    auto tensor = cast<RankedTensorType>(type);
    kernel.operandShapes.emplace_back(tensor.getShape());
    kernel.operandElementTypes.push_back(tensor.getElementType());
  }
  for (Type type : op.getResultTypes()) {
    auto tensor = cast<RankedTensorType>(type);
    kernel.resultShapes.emplace_back(tensor.getShape());
    kernel.resultElementTypes.push_back(tensor.getElementType());
  }
  kernel.attributes = op.getAttrDictionary();
  return kernel;
}

} // namespace

int64_t getDigitWeight(const TensorAssignment &tensor, DigitPlace place) {
  ArrayRef<int64_t> digits = tensor.dims[place.dimension];
  int64_t weight = 1;
  for (int64_t extent : digits.drop_front(place.digit + 1))
    weight *= extent;
  return weight;
}

SmallVector<SmallVector<DigitPlace>>
getNaturalLocalOrder(ArrayRef<SmallVector<int64_t>> dims,
                     ArrayRef<std::optional<DigitPlace>> layout) {
  SmallVector<SmallVector<DigitPlace>> order(dims.size());
  for (auto [dimension, digits] : llvm::enumerate(dims))
    for (int64_t digit = 0, count = digits.size(); digit < count; ++digit) {
      DigitPlace place{(int64_t)dimension, digit};
      bool held =
          llvm::any_of(layout, [&](const std::optional<DigitPlace> &at) {
            return at && at->dimension == place.dimension &&
                   at->digit == place.digit;
          });
      if (!held)
        order[dimension].push_back(place);
    }
  return order;
}

RankedTensorType getGlobalType(const TensorAssignment &tensor,
                               Type elementType) {
  SmallVector<int64_t> shape;
  for (ArrayRef<int64_t> digits : tensor.dims)
    shape.push_back(std::accumulate(digits.begin(), digits.end(), int64_t(1),
                                    std::multiplies<int64_t>()));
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
      size *= tensor.dims[place.dimension][place.digit];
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

FailureOr<SmallVector<Part, 4>>
partsByLowering(const GrammarKindEntry &entry, Operation *op,
                const TermAssignment &assignment) {
  if (!entry.lower)
    return failure();

  MLIRContext *context = op->getContext();
  context->getOrLoadDialect<stablehlo::StablehloDialect>();
  Location loc = op->getLoc();

  FailureOr<PhysicalMeshOp> mesh =
      resolveSymbolOpFromAttr<PhysicalMeshOp>(op, assignment.mesh.symbol);
  if (failed(mesh))
    return op->emitError() << "unknown physical mesh "
                           << assignment.mesh.symbol;
  SmallVector<PhysicalCommAxisType> physicalAxes = getPhysicalAxes(*mesh);

  for (const TensorAssignment &tensor : llvm::concat<const TensorAssignment>(
           assignment.inputs, assignment.outputs))
    assert(heldExtentsMatchMesh(tensor, assignment.mesh.digits) &&
           "a held mesh digit must have the extent of its place in dims");

  // Scratch IR: a module holding a copy of the mesh, so that the axis values a
  // lowering materialises from its symbol resolve, and a function whose
  // arguments are the local-typed inputs and whose body receives the lowering.
  // Nothing of it outlives this call.
  auto [inputElementTypes, outputElementTypes] = getElementTypes(op);
  context->getOrLoadDialect<func::FuncDialect>();
  OpBuilder builder(context);
  OwningOpRef<ModuleOp> scratch = ModuleOp::create(loc);
  builder.setInsertionPointToStart(scratch->getBody());
  builder.clone(**mesh);
  SmallVector<Type> localInputTypes;
  for (auto [tensor, elementType] :
       llvm::zip_equal(assignment.inputs, inputElementTypes))
    localInputTypes.push_back(getLocalType(tensor, elementType));
  auto function = builder.create<func::FuncOp>(
      loc, "scratch", builder.getFunctionType(localInputTypes, {}));
  Block *body = function.addEntryBlock();
  builder.setInsertionPointToStart(body);
  SmallVector<Value> localInputs(body->args_begin(), body->args_end());

  LoweringContext lowering{builder, loc,
                           decodeDeviceCoordinates(builder, loc,
                                                   assignment.mesh.digits,
                                                   physicalAxes)};
  // Only what lowering emits counts, not the mesh copy or the coordinate
  // decoding before it.
  size_t setupOps = body->getOperations().size();
  FailureOr<SmallVector<Value>> outputs =
      entry.lower(lowering, op, assignment, localInputs);
  if (failed(outputs))
    return failure();
  assert(outputs->size() == assignment.outputs.size() &&
         "lower must return one value per output position");
  for (auto [output, tensor, elementType] :
       llvm::zip_equal(*outputs, assignment.outputs, outputElementTypes))
    assert(output.getType() == getLocalType(tensor, elementType) &&
           "lower's output must have the assignment's local type");
  builder.create<func::ReturnOp>(loc);
  assert(succeeded(verify(*scratch)) && "scratch IR must verify");

  SmallVector<Part, 4> parts;
  for (Operation &emittedOp : llvm::drop_begin(*body, setupOps)) {
    if (auto collective = dyn_cast<DistributedCollectiveOp>(emittedOp)) {
      std::string reason;
      std::optional<NormalizedCollective> normal =
          normalizeCollective(collective, physicalAxes, reason);
      if (!normal)
        return op->emitError() << reason;
      parts.push_back(Part{std::move(*normal)});
    } else if (isa_and_nonnull<stablehlo::StablehloDialect>(
                   emittedOp.getDialect())) {
      parts.push_back(Part{makeKernel(emittedOp)});
    }
  }
  return parts;
}

} // namespace mlir::enzyme::distributed
