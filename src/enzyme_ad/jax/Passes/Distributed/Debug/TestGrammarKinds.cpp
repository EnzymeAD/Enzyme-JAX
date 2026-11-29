#include "src/enzyme_ad/jax/Passes/Distributed/TestGrammarKinds.h"

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweredCommunication.h"
#include "src/enzyme_ad/jax/Utils.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::enzyme::distributed {

namespace {

constexpr StringLiteral kScaleKind = "test_scale";
constexpr StringLiteral kNegateKind = "test_negate";
constexpr StringLiteral kShiftKind = "test_shift";

// The global flat (row-major) index of each local element, as i64. The digits
// of all dimensions, major to minor, form one mixed-radix number, so each digit
// contributes its value times its flat stride whether it is held or local.
Value buildGlobalIndex(LoweringContext &context, const TensorAssignment &tensor,
                       RankedTensorType indexType) {
  SmallVector<uint64_t> flatExtents;
  SmallVector<size_t> firstDigit;
  for (ArrayRef<int64_t> digits : tensor.dims) {
    firstDigit.push_back(flatExtents.size());
    flatExtents.append(digits.begin(), digits.end());
  }
  SmallVector<uint64_t> flatStrides = axis::digitStrides(flatExtents);
  return buildIndexFromDigits(
      context, tensor, indexType, [&](DigitPlace place) {
        return (int64_t)flatStrides[firstDigit[place.dimension] + place.digit];
      });
}

// Multiplies each element by one plus its global flat index. The factor
// depends on every digit of every dimension, held or local, so a wrong digit
// stride, device coordinate or local order shows up in the values.
FailureOr<SmallVector<Value>> lowerTestScale(LoweringContext &context,
                                             Operation *,
                                             const TermAssignment &assignment,
                                             ValueRange localInputs) {
  OpBuilder &builder = context.builder;
  auto type = cast<RankedTensorType>(localInputs[0].getType());
  Value index = buildGlobalIndex(
      context, assignment.inputs[0],
      RankedTensorType::get(type.getShape(), builder.getI64Type()));
  Value one = builder.create<stablehlo::ConstantOp>(
      context.loc, cast<ElementsAttr>(makeAttr(type, 1)));
  Value converted =
      builder.create<stablehlo::ConvertOp>(context.loc, type, index);
  Value factor = builder.create<stablehlo::AddOp>(context.loc, converted, one);
  return SmallVector<Value>{
      builder.create<stablehlo::MulOp>(context.loc, localInputs[0], factor)};
}

// Negates each element, a lowering of one operator whose parts can be written
// down by hand.
FailureOr<SmallVector<Value>> lowerTestNegate(LoweringContext &context,
                                              Operation *,
                                              const TermAssignment &,
                                              ValueRange localInputs) {
  return SmallVector<Value>{
      context.builder.create<stablehlo::NegOp>(context.loc, localInputs[0])};
}

FailureOr<SmallVector<Part, 4>>
testNegateParts(Operation *op, const TermAssignment &assignment) {
  RankedTensorType local =
      getLocalType(assignment.inputs[0], getElementTypes(op).first.front());
  return SmallVector<Part, 4>{Part{makeKernel(
      "stablehlo.negate", ArrayRef<Type>(local), ArrayRef<Type>(local),
      DictionaryAttr::get(op->getContext()))}};
}

// The mesh digits that hold dimension 0 of `tensor`, major first, when they
// are a major prefix of its digits (the blocks are all held), else nullopt.
std::optional<SmallVector<MeshDigit>>
getHeldBlockDigits(const TensorAssignment &tensor, const TermMesh &mesh) {
  SmallVector<MeshDigit> group;
  bool local = false;
  for (int64_t digit = 0, count = tensor.dims[0].size(); digit < count;
       ++digit) {
    std::optional<size_t> holder = getHoldingMeshDigit(tensor, {0, digit});
    if (!holder) {
      local = true;
      continue;
    }
    if (local)
      return std::nullopt;
    group.push_back(mesh.digits[*holder]);
  }
  return group;
}

// y[x, ...] = u[(x - 1) mod n, ...] along dimension 0. Each device's run of
// dimension 0 moves down one row, and its first row is the last row of the
// block before it, which comes from the previous device of the held digits'
// group by a shift (or from the run itself when dimension 0 is local).
FailureOr<SmallVector<Value>> lowerTestShift(LoweringContext &context,
                                             Operation *,
                                             const TermAssignment &assignment,
                                             ValueRange localInputs) {
  OpBuilder &builder = context.builder;
  Location loc = context.loc;
  Value local = localInputs[0];
  auto type = cast<RankedTensorType>(local.getType());
  int64_t rank = type.getRank(), run = type.getDimSize(0);
  auto sliceRows = [&](int64_t begin, int64_t end) -> Value {
    SmallVector<int64_t> starts(rank, 0), limits(type.getShape());
    starts[0] = begin;
    limits[0] = end;
    return builder.create<stablehlo::SliceOp>(
        loc, local, builder.getDenseI64ArrayAttr(starts),
        builder.getDenseI64ArrayAttr(limits),
        builder.getDenseI64ArrayAttr(SmallVector<int64_t>(rank, 1)));
  };
  Value incoming = sliceRows(run - 1, run);
  SmallVector<MeshDigit> group =
      *getHeldBlockDigits(assignment.inputs[0], assignment.mesh);
  if (!group.empty())
    incoming = buildShiftPermute(context, incoming, group, 1);
  if (run == 1)
    return SmallVector<Value>{incoming};
  return SmallVector<Value>{builder.create<stablehlo::ConcatenateOp>(
      loc, ValueRange{incoming, sliceRows(0, run - 1)}, 0)};
}

// The verifier of a test kind with one input and one output of the same
// element type.
std::function<LogicalResult(const GrammarVerifyInput &)>
verifyOneToOne(StringRef name) {
  return [name = name.str()](const GrammarVerifyInput &input) -> LogicalResult {
    if (input.inputElementTypes.size() != 1 ||
        input.outputElementTypes.size() != 1)
      return input.emitError()
             << name << " takes one input and one output, found "
             << input.inputElementTypes.size() << " and "
             << input.outputElementTypes.size();
    if (input.inputElementTypes.front() != input.outputElementTypes.front())
      return input.emitError()
             << name << " needs an output of the input's element type "
             << input.inputElementTypes.front() << ", found "
             << input.outputElementTypes.front();
    return success();
  };
}

// Registers an elementwise test kind: parallel on every axis, one input and one
// output of the same element type, laid out identically.
void registerElementwiseKind(
    GrammarRegistry &registry, StringRef name,
    decltype(GrammarKindEntry::lower) lower,
    decltype(GrammarKindEntry::parts) parts = nullptr) {
  GrammarKindEntry entry;
  entry.getBaseSignature = [](OperatorAxesAttr axes, DictionaryAttr) {
    return BaseSignature{SmallVector<AxisSignature>(axes.getNumAxes(),
                                                    AxisSignature::parallel())};
  };
  entry.verify = verifyOneToOne(name);
  entry.admits = [](Operation *, const TermAssignment &assignment) {
    return sameTensorAssignment(assignment.inputs[0], assignment.outputs[0]);
  };
  entry.lower = std::move(lower);
  entry.parts = std::move(parts);
  registry.registerEntry(name, std::move(entry));
}

// Registers test_shift: the axes of dimension 0 are custom-terminal, since the
// base case communicates over them, and the rest parallel. It admits equal
// input and output assignments in natural local order whose dimension 0 is
// local or held on all its blocks.
void registerShiftKind(GrammarRegistry &registry) {
  GrammarKindEntry entry;
  entry.getBaseSignature = [](OperatorAxesAttr roles, DictionaryAttr) {
    BaseSignature signature{SmallVector<AxisSignature>(
        roles.getNumAxes(), AxisSignature::parallel())};
    for (int64_t axis :
         roles.getMappings(false)[0].getDimMappings()[0].getFactorIndices())
      signature.axes[axis] = AxisSignature::customTerminal();
    return signature;
  };
  entry.verify = [verifyTypes = verifyOneToOne(kShiftKind)](
                     const GrammarVerifyInput &input) -> LogicalResult {
    if (failed(verifyTypes(input)))
      return failure();
    if (input.roles.getMappings(false)[0].getRank() == 0)
      return input.emitError() << kShiftKind
                               << " shifts along dimension 0, "
                                  "which a scalar doesn't have";
    if (input.roles.getMappings(false)[0] != input.roles.getMappings(true)[0])
      return input.emitError()
             << kShiftKind << " needs its output's roles to be its input's";
    return success();
  };
  entry.admits = [](Operation *, const TermAssignment &assignment) {
    const TensorAssignment &tensor = assignment.inputs[0];
    return sameTensorAssignment(tensor, assignment.outputs[0]) &&
           tensor.localOrder ==
               getNaturalLocalOrder(tensor.dims, tensor.layout) &&
           getHeldBlockDigits(tensor, assignment.mesh);
  };
  entry.lower = lowerTestShift;
  registry.registerEntry(kShiftKind, std::move(entry));
}

} // namespace

void registerTestGrammarKinds(DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *, DistributedDialect *dialect) {
    GrammarRegistry &grammar = dialect->getGrammarRegistry();
    registerElementwiseKind(grammar, kScaleKind, lowerTestScale);
    registerElementwiseKind(grammar, kNegateKind, lowerTestNegate,
                            testNegateParts);
    registerShiftKind(grammar);
  });
}

} // namespace mlir::enzyme::distributed
