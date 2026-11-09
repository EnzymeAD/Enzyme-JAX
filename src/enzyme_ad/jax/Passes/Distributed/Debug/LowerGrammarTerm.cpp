// A test harness for the grammar kinds' base cases: lowers one GrammarTerm
// under a given TermAssignment to a per-device program, and wraps it in a
// global-shaped entry that XLA compiles with SPMD partitioning, so the result
// can be run on virtual devices and compared with the global operator.
//
// The export is built here rather than through distributed-to-stablehlo, which
// takes a lowered DistributedFunction whose boundary is described by factor
// groups and must not interleave a held digit under a local one. A term's
// assignment has arbitrary digit order, so the entry instead rearranges each
// global tensor into a tile-major boundary tensor (one tile dimension per
// logical dimension, tiled by the held digits, then the local dimensions),
// which any assignment tiles evenly. The arguments and results of @main are
// replicated, leaving the slicing and gathering to XLA.

#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/DistributedToStablehlo.h"
#include "src/enzyme_ad/jax/Utils.h"

#include <numeric>

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_LOWERGRAMMARTERMPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

constexpr StringLiteral kAssignmentAttrName = "distributed.term_assignment";
constexpr StringLiteral kEntryName = "main";
constexpr StringLiteral kPerDeviceEntryName = "main_per_device";

//===----------------------------------------------------------------------===//
// The test kinds
//===----------------------------------------------------------------------===//

constexpr StringLiteral kScaleKind = "test_scale";
constexpr StringLiteral kNegateKind = "test_negate";

bool sameTensorAssignment(const TensorAssignment &lhs,
                          const TensorAssignment &rhs) {
  auto samePlace = [](const std::optional<DigitPlace> &a,
                      const std::optional<DigitPlace> &b) {
    return a.has_value() == b.has_value() &&
           (!a || (a->dimension == b->dimension && a->digit == b->digit));
  };
  auto sameLocal = [](ArrayRef<DigitPlace> a, ArrayRef<DigitPlace> b) {
    return llvm::equal(a, b, [](DigitPlace x, DigitPlace y) {
      return x.dimension == y.dimension && x.digit == y.digit;
    });
  };
  return lhs.dims == rhs.dims &&
         llvm::equal(lhs.layout, rhs.layout, samePlace) &&
         llvm::equal(lhs.localOrder, rhs.localOrder, sameLocal);
}

// A splat of one in `type`, whatever its element type.
Value createOnes(OpBuilder &builder, Location loc, RankedTensorType type) {
  return builder.create<stablehlo::ConstantOp>(
      loc, cast<ElementsAttr>(makeAttr(type, 1)));
}

// The global flat (row-major) index of each local element, as i64. The digits
// of all dimensions, major to minor, form one mixed-radix number, so each digit
// contributes its value times its flat weight whether it is held or local.
Value buildGlobalIndex(LoweringContext &context, const TensorAssignment &tensor,
                       RankedTensorType indexType) {
  OpBuilder &builder = context.builder;
  Location loc = context.loc;
  auto splat = [&](RankedTensorType type, int64_t value) -> Value {
    return builder.create<stablehlo::ConstantOp>(
        loc, DenseElementsAttr::get(type, builder.getI64IntegerAttr(value)));
  };
  auto scalarType = RankedTensorType::get({}, builder.getI64Type());

  SmallVector<uint64_t> flatExtents;
  SmallVector<size_t> firstDigit;
  for (ArrayRef<int64_t> digits : tensor.dims) {
    firstDigit.push_back(flatExtents.size());
    flatExtents.append(digits.begin(), digits.end());
  }
  SmallVector<uint64_t> flatWeights = axis::digitStrides(flatExtents);
  auto getFlatWeight = [&](DigitPlace place) -> int64_t {
    return flatWeights[firstDigit[place.dimension] + place.digit];
  };

  // The held digits contribute one device-dependent scalar.
  Value held = splat(scalarType, 0);
  for (auto [place, coordinate] :
       llvm::zip_equal(tensor.layout, context.deviceCoordinates)) {
    if (!place)
      continue;
    Value weight = splat(scalarType, getFlatWeight(*place));
    Value scaled = builder.create<stablehlo::MulOp>(loc, coordinate, weight);
    held = builder.create<stablehlo::AddOp>(loc, held, scaled);
  }
  Value index = builder.create<stablehlo::BroadcastInDimOp>(
      loc, indexType, held, builder.getDenseI64ArrayAttr({}));

  // Each local digit contributes its value along its local dimension.
  for (auto [localDimension, places] : llvm::enumerate(tensor.localOrder)) {
    SmallVector<uint64_t> extents;
    for (DigitPlace place : places)
      extents.push_back(tensor.dims[place.dimension][place.digit]);
    SmallVector<uint64_t> localStrides = axis::digitStrides(extents);
    Value position = builder.create<stablehlo::IotaOp>(
        loc, indexType, builder.getI64IntegerAttr(localDimension));
    for (auto [place, extent, localStride] :
         llvm::zip_equal(places, extents, localStrides)) {
      Value localWeight = splat(indexType, localStride);
      Value quotient =
          builder.create<stablehlo::DivOp>(loc, position, localWeight);
      Value digit = builder.create<stablehlo::RemOp>(loc, quotient,
                                                     splat(indexType, extent));
      Value scaled = builder.create<stablehlo::MulOp>(
          loc, digit, splat(indexType, getFlatWeight(place)));
      index = builder.create<stablehlo::AddOp>(loc, index, scaled);
    }
  }
  return index;
}

// Test-only: multiplies each element by one plus its global flat index. The
// factor depends on every digit of every dimension, held or local, so a wrong
// digit weight, device coordinate or local order shows up in the values.
FailureOr<SmallVector<Value>> lowerTestScale(LoweringContext &context,
                                             Operation *,
                                             const TermAssignment &assignment,
                                             ValueRange localInputs) {
  OpBuilder &builder = context.builder;
  auto type = cast<RankedTensorType>(localInputs[0].getType());
  Value index = buildGlobalIndex(
      context, assignment.inputs[0],
      RankedTensorType::get(type.getShape(), builder.getI64Type()));
  Value one = createOnes(builder, context.loc, type);
  Value converted =
      builder.create<stablehlo::ConvertOp>(context.loc, type, index);
  Value factor = builder.create<stablehlo::AddOp>(context.loc, converted, one);
  return SmallVector<Value>{
      builder.create<stablehlo::MulOp>(context.loc, localInputs[0], factor)};
}

// Test-only: negates each element, a lowering of one operator whose parts can
// be written down by hand.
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
  Part::Kernel kernel;
  kernel.kind = "stablehlo.negate";
  kernel.operandShapes.emplace_back(local.getShape());
  kernel.operandElementTypes.push_back(local.getElementType());
  kernel.resultShapes.emplace_back(local.getShape());
  kernel.resultElementTypes.push_back(local.getElementType());
  kernel.attributes = DictionaryAttr::get(op->getContext());
  return SmallVector<Part, 4>{Part{std::move(kernel)}};
}

// Registers an elementwise test kind: parallel on every axis, one input and one
// output of the same element type, laid out identically.
void registerTestKind(GrammarRegistry &registry, StringRef name,
                      decltype(GrammarKindEntry::lower) lower,
                      decltype(GrammarKindEntry::parts) parts = nullptr) {
  if (registry.lookup(name))
    return;
  GrammarKindEntry entry;
  entry.getBaseSignature = [](OperatorAxesAttr axes, DictionaryAttr) {
    return BaseSignature{SmallVector<AxisSignature>(axes.getNumAxes(),
                                                    AxisSignature::parallel())};
  };
  entry.verify = [](GrammarTermOp term) -> LogicalResult {
    if (term.getInputs().size() != 1 || term.getOutputs().size() != 1)
      return term.emitError()
             << term.getKind() << " takes one input and one output, found "
             << term.getInputs().size() << " and " << term.getOutputs().size();
    auto [inputs, outputs] = getElementTypes(term);
    if (inputs.front() != outputs.front())
      return term.emitError() << term.getKind() << " needs an output of the "
                              << "input's element type " << inputs.front()
                              << ", found " << outputs.front();
    return success();
  };
  entry.admits = [](Operation *, const TermAssignment &assignment) {
    return sameTensorAssignment(assignment.inputs[0], assignment.outputs[0]);
  };
  entry.lower = std::move(lower);
  entry.parts = std::move(parts);
  registry.registerEntry(name, std::move(entry));
}

// Registers the test kinds in the context's grammar registry, skipping any
// already present. test_scale has no parts; test_negate's parts are written by
// hand.
void ensureTestKinds(MLIRContext *context) {
  GrammarRegistry &registry = getGrammarRegistry(context);
  registerTestKind(registry, kScaleKind, lowerTestScale);
  registerTestKind(registry, kNegateKind, lowerTestNegate, testNegateParts);
}

//===----------------------------------------------------------------------===//
// Parts check
//===----------------------------------------------------------------------===//

// The first way `actual` differs from `expected`, or nullopt. Collectives are
// compared by their printed normal form and element width, which together cover
// every field.
std::optional<std::string> describePartDifference(const Part &actual,
                                                  const Part &expected) {
  auto *actualKernel = std::get_if<Part::Kernel>(&actual.content);
  auto *expectedKernel = std::get_if<Part::Kernel>(&expected.content);
  if (!actualKernel || !expectedKernel) {
    if (actualKernel || expectedKernel)
      return std::string("a kernel against a collective");
    auto &a = std::get<NormalizedCollective>(actual.content);
    auto &b = std::get<NormalizedCollective>(expected.content);
    if (a.elementBytes != b.elementBytes)
      return "collectives of element bytes " + std::to_string(a.elementBytes) +
             " against " + std::to_string(b.elementBytes);
    std::string actualText = describeNormalizedCollective(a);
    std::string expectedText = describeNormalizedCollective(b);
    if (actualText != expectedText)
      return "collective\n" + actualText + "against\n" + expectedText;
    return std::nullopt;
  }
  if (actualKernel->kind != expectedKernel->kind)
    return "kernel " + actualKernel->kind + " against " + expectedKernel->kind;
  if (actualKernel->operandShapes != expectedKernel->operandShapes ||
      actualKernel->resultShapes != expectedKernel->resultShapes)
    return "kernel " + actualKernel->kind + " with different shapes";
  if (actualKernel->operandElementTypes !=
          expectedKernel->operandElementTypes ||
      actualKernel->resultElementTypes != expectedKernel->resultElementTypes)
    return "kernel " + actualKernel->kind + " with different element types";
  if (actualKernel->attributes != expectedKernel->attributes)
    return "kernel " + actualKernel->kind + " with different attributes";
  return std::nullopt;
}

// Fails with an error on `term` unless the kind's parts are what lowering
// emits. `mutate` optionally breaks the kind's parts first, to see that the
// check catches it.
LogicalResult verifyParts(const GrammarKindEntry &entry, GrammarTermOp term,
                          const TermAssignment &assignment, StringRef mutate) {
  if (!entry.parts)
    return term.emitError() << "the kind has no parts to check";
  FailureOr<SmallVector<Part, 4>> parts = entry.parts(term, assignment);
  if (failed(parts))
    return term.emitError() << "computing the kind's parts failed";
  FailureOr<SmallVector<Part, 4>> lowered =
      partsByLowering(entry, term, assignment);
  if (failed(lowered))
    return term.emitError() << "lowering the term to read off its parts failed";
  if (mutate == "part") {
    auto *kernel = llvm::find_if(*parts, [](Part &part) {
      return std::holds_alternative<Part::Kernel>(part.content);
    });
    if (kernel == parts->end())
      return term.emitError() << "mutate=part found no kernel part to alter";
    std::get<Part::Kernel>(kernel->content).resultShapes.front().push_back(1);
  } else if (mutate == "drop-part") {
    if (parts->empty())
      return term.emitError() << "mutate=drop-part found no part to drop";
    parts->pop_back();
  }
  if (parts->size() != lowered->size())
    return term.emitError()
           << "parts has " << parts->size() << " entries, but lowering emits "
           << lowered->size();
  for (auto [index, pair] : llvm::enumerate(llvm::zip(*parts, *lowered)))
    if (std::optional<std::string> difference =
            describePartDifference(std::get<0>(pair), std::get<1>(pair)))
      return term.emitError() << "part " << index
                              << " differs from the lowering: " << *difference;
  return success();
}

//===----------------------------------------------------------------------===//
// The global entry
//===----------------------------------------------------------------------===//

// How one tensor crosses between its global form and the per-device program:
// the global tensor's digits are reshaped, transposed so that each logical
// dimension's held digits come first, then the local dimensions' digits, and
// reshaped into the boundary tensor, whose tile dimensions XLA shards.
//
// With replicas exposed, the tensor has one more leading dimension, tiled over
// the mesh digits the tensor doesn't hold. XLA takes a replicated result from
// one device of each replica group, so this is how every copy is returned to
// be compared.
struct Boundary {
  // The extent of the leading replica dimension, 1 when there is none.
  int64_t replicas = 1;
  // The global tensor reshaped to one dimension per digit.
  SmallVector<int64_t> digitShape;
  // The transpose to boundary order: result dimension t is digit
  // permutation[t].
  SmallVector<int64_t> permutation;
  // The extents of the digits in boundary order.
  SmallVector<int64_t> orderedShape;
  // The boundary tensor: a tile dimension per logical dimension, then the
  // local dimensions.
  SmallVector<int64_t> boundaryShape;
  // What one device holds of the boundary tensor: the tile dimensions are 1.
  SmallVector<int64_t> manualShape;
  std::string sharding;
};

Boundary getBoundary(const TensorAssignment &tensor, const TermMesh &mesh,
                     ArrayRef<PhysicalCommAxisType> physicalAxes,
                     uint64_t deviceCount, bool exposeReplicas) {
  Boundary boundary;
  DimensionDigits shardedDigits;
  auto getDeviceAtom = [&](const MeshDigit &meshDigit) {
    return axis::AxisAtom{(uint64_t)meshDigit.extent,
                          (uint64_t)meshDigit.stride *
                              physicalAxes[meshDigit.axis].getIdStride()};
  };
  if (exposeReplicas) {
    SmallVector<axis::AxisAtom> replicated;
    for (auto [held, meshDigit] : llvm::zip_equal(tensor.layout, mesh.digits))
      if (!held) {
        boundary.replicas *= meshDigit.extent;
        replicated.push_back(getDeviceAtom(meshDigit));
      }
    if (boundary.replicas > 1) {
      boundary.digitShape.push_back(boundary.replicas);
      boundary.permutation.push_back(0);
      boundary.orderedShape.push_back(boundary.replicas);
      boundary.boundaryShape.push_back(boundary.replicas);
      boundary.manualShape.push_back(1);
      shardedDigits.push_back(std::move(replicated));
    }
  }
  // Flat position of each digit in the digit shape.
  SmallVector<SmallVector<int64_t>> flat;
  for (ArrayRef<int64_t> digits : tensor.dims) {
    flat.emplace_back();
    for (int64_t extent : digits) {
      flat.back().push_back(boundary.digitShape.size());
      boundary.digitShape.push_back(extent);
    }
  }

  auto place = [&](DigitPlace at) {
    boundary.permutation.push_back(flat[at.dimension][at.digit]);
    boundary.orderedShape.push_back(tensor.dims[at.dimension][at.digit]);
  };
  for (auto [dimension, digits] : llvm::enumerate(tensor.dims)) {
    int64_t tile = 1;
    SmallVector<axis::AxisAtom> &sharded = shardedDigits.emplace_back();
    for (int64_t digit = 0, count = digits.size(); digit < count; ++digit)
      for (auto [held, meshDigit] :
           llvm::zip_equal(tensor.layout, mesh.digits)) {
        if (!held || held->dimension != (int64_t)dimension ||
            held->digit != digit)
          continue;
        place(*held);
        tile *= meshDigit.extent;
        sharded.push_back(getDeviceAtom(meshDigit));
      }
    boundary.boundaryShape.push_back(tile);
    boundary.manualShape.push_back(1);
  }
  for (ArrayRef<DigitPlace> dimension : tensor.localOrder) {
    int64_t size = 1;
    for (DigitPlace at : dimension) {
      place(at);
      size *= tensor.dims[at.dimension][at.digit];
    }
    shardedDigits.emplace_back();
    boundary.boundaryShape.push_back(size);
    boundary.manualShape.push_back(size);
  }
  boundary.sharding = formatHloSharding(shardedDigits, deviceCount);
  return boundary;
}

Value reshapeTo(OpBuilder &builder, Location loc, Value value,
                ArrayRef<int64_t> shape) {
  auto type = cast<RankedTensorType>(value.getType());
  if (type.getShape() == shape)
    return value;
  return builder.create<stablehlo::ReshapeOp>(loc, type.clone(shape), value);
}

Value transposeBy(OpBuilder &builder, Location loc, Value value,
                  ArrayRef<int64_t> permutation) {
  if (llvm::is_sorted(permutation))
    return value;
  auto type = cast<RankedTensorType>(value.getType());
  SmallVector<int64_t> shape;
  for (int64_t source : permutation)
    shape.push_back(type.getDimSize(source));
  return builder.create<stablehlo::TransposeOp>(
      loc, type.clone(shape), value, builder.getDenseI64ArrayAttr(permutation));
}

struct LowerGrammarTermPass
    : public impl::LowerGrammarTermPassBase<LowerGrammarTermPass> {
  using LowerGrammarTermPassBase::LowerGrammarTermPassBase;

  void runOnOperation() override {
    if (failed(run()))
      signalPassFailure();
  }

  LogicalResult run() {
    ModuleOp module = getOperation();
    MLIRContext *context = &getContext();
    if (!mutate.empty() && mutate != "lowering" && mutate != "part" &&
        mutate != "drop-part")
      return module.emitError() << "mutate must be `lowering`, `part` or "
                                   "`drop-part`, found `"
                                << mutate << "`";
    if ((mutate == "part" || mutate == "drop-part") && !checkParts)
      return module.emitError() << "mutate=" << mutate << " needs check-parts";
    ensureTestKinds(context);

    SmallVector<GrammarTermOp> terms;
    module.walk([&](GrammarTermOp term) {
      if (term->hasAttr(kAssignmentAttrName))
        terms.push_back(term);
    });
    if (terms.size() != 1)
      return module.emitError()
             << "expected exactly one grammar term with a "
             << kAssignmentAttrName << " attribute, found " << terms.size();
    GrammarTermOp term = terms.front();

    auto attribute =
        dyn_cast<DictionaryAttr>(term->getAttr(kAssignmentAttrName));
    if (!attribute)
      return term.emitError() << kAssignmentAttrName << " must be a dictionary";
    FailureOr<TermAssignment> assignment = parseTermAssignment(term, attribute);
    if (failed(assignment))
      return failure();
    if (assignment->inputs.size() != term.getInputs().size() ||
        assignment->outputs.size() != term.getOutputs().size())
      return term.emitError()
             << "the assignment has " << assignment->inputs.size()
             << " inputs and " << assignment->outputs.size()
             << " outputs, but the term has " << term.getInputs().size()
             << " and " << term.getOutputs().size();
    // Each assigned tensor must have the shape of the term's.
    OperatorAxesAttr roles = term.getRoles();
    for (bool isOutput : {false, true}) {
      ArrayRef<TensorAssignment> tensors =
          isOutput ? assignment->outputs : assignment->inputs;
      for (auto [position, tensor] : llvm::enumerate(tensors)) {
        std::string name = getTensorPositionName(isOutput, position);
        int64_t rank = roles.getMappings(isOutput)[position].getRank();
        if ((int64_t)tensor.dims.size() != rank)
          return term.emitError()
                 << name << " of the assignment has " << tensor.dims.size()
                 << " dimensions, but the term's has " << rank;
        for (auto [dimension, digits] : llvm::enumerate(tensor.dims)) {
          int64_t size = std::accumulate(digits.begin(), digits.end(),
                                         int64_t(1), std::multiplies<>());
          int64_t expected = roles.getDimExtent(isOutput, position, dimension);
          if (size != expected)
            return term.emitError() << name << " of the assignment has size "
                                    << size << " in dimension " << dimension
                                    << ", but the term's has " << expected;
        }
      }
    }

    const GrammarKindEntry *entry =
        getGrammarRegistry(context).lookup(term.getKind());
    if (!entry || !entry->lower)
      return term.emitError()
             << "the kind " << term.getKind() << " has no lowering";
    if (entry->verify && failed(entry->verify(term)))
      return failure();
    if (entry->admits && !entry->admits(term, *assignment))
      return term.emitError() << "the kind's base case does not admit this "
                                 "assignment";
    if (checkParts && failed(verifyParts(*entry, term, *assignment, mutate)))
      return failure();

    // parseTermAssignment resolved the symbol, so it names a PhysicalMesh.
    PhysicalMeshOp mesh =
        *resolveSymbolOpFromAttr<PhysicalMeshOp>(term, assignment->mesh.symbol);
    SmallVector<PhysicalCommAxisType> physicalAxes = getPhysicalAxes(mesh);
    if (!numbersDevicesDensely(physicalAxes))
      return mesh.emitError() << "expected the physical axes to number devices "
                                 "densely as 0..N-1";
    uint64_t deviceCount = getDenseDeviceCount(physicalAxes);

    auto [inputElementTypes, outputElementTypes] = getElementTypes(term);
    SmallVector<Boundary, 2> inputBoundaries, outputBoundaries;
    for (const TensorAssignment &tensor : assignment->inputs)
      inputBoundaries.push_back(getBoundary(tensor, assignment->mesh,
                                            physicalAxes, deviceCount, false));
    for (const TensorAssignment &tensor : assignment->outputs)
      outputBoundaries.push_back(getBoundary(
          tensor, assignment->mesh, physicalAxes, deviceCount, exposeReplicas));

    // Everything the module held but the mesh, for erasing once lowered.
    SmallVector<Operation *> previous;
    for (Operation &op : *module.getBody())
      if (&op != mesh.getOperation())
        previous.push_back(&op);

    OpBuilder builder(context);
    builder.setInsertionPointToEnd(module.getBody());
    Location loc = term.getLoc();
    SmallVector<Type> localInputs, localOutputs;
    for (auto [tensor, element] :
         llvm::zip_equal(assignment->inputs, inputElementTypes))
      localInputs.push_back(getLocalType(tensor, element));
    for (auto [tensor, element] :
         llvm::zip_equal(assignment->outputs, outputElementTypes))
      localOutputs.push_back(getLocalType(tensor, element));

    auto perDevice = builder.create<func::FuncOp>(
        loc, kPerDeviceEntryName,
        builder.getFunctionType(localInputs, localOutputs));
    perDevice.setPrivate();
    {
      OpBuilder::InsertionGuard guard(builder);
      Block *body = perDevice.addEntryBlock();
      builder.setInsertionPointToStart(body);
      LoweringContext lowering{builder, loc,
                               decodeDeviceCoordinates(builder, loc,
                                                       assignment->mesh.digits,
                                                       physicalAxes)};
      FailureOr<SmallVector<Value>> outputs =
          entry->lower(lowering, term, *assignment, body->getArguments());
      if (failed(outputs))
        return term.emitError() << "lowering the term failed";
      if (mutate == "lowering")
        for (Value &output : *outputs) {
          Value one = createOnes(builder, loc,
                                 cast<RankedTensorType>(output.getType()));
          output = builder.create<stablehlo::AddOp>(loc, output, one);
        }
      builder.create<func::ReturnOp>(loc, *outputs);
    }

    SmallVector<Type> globalInputs, globalOutputs;
    for (auto [tensor, element] :
         llvm::zip_equal(assignment->inputs, inputElementTypes))
      globalInputs.push_back(getGlobalType(tensor, element));
    for (auto [tensor, element, boundary] : llvm::zip_equal(
             assignment->outputs, outputElementTypes, outputBoundaries)) {
      RankedTensorType type = getGlobalType(tensor, element);
      if (boundary.replicas > 1) {
        SmallVector<int64_t> shape{boundary.replicas};
        shape.append(type.getShape().begin(), type.getShape().end());
        type = type.clone(shape);
      }
      globalOutputs.push_back(type);
    }
    auto entryFunction = builder.create<func::FuncOp>(
        loc, kEntryName, builder.getFunctionType(globalInputs, globalOutputs));
    Attribute replicated = builder.getDictionaryAttr({builder.getNamedAttr(
        kShardingAttrName, builder.getStringAttr(kReplicatedSharding))});
    entryFunction.setAllArgAttrs(
        SmallVector<Attribute>(globalInputs.size(), replicated));
    entryFunction.setAllResultAttrs(
        SmallVector<Attribute>(globalOutputs.size(), replicated));
    builder.setInsertionPointToStart(entryFunction.addEntryBlock());

    SmallVector<Value> arguments;
    for (auto [argument, boundary, localType] : llvm::zip_equal(
             entryFunction.getArguments(), inputBoundaries, localInputs)) {
      Value value = reshapeTo(builder, loc, argument, boundary.digitShape);
      value = transposeBy(builder, loc, value, boundary.permutation);
      value = reshapeTo(builder, loc, value, boundary.boundaryShape);
      value = createShardingCustomCall(builder, loc, "Sharding", value,
                                       value.getType(), boundary.sharding);
      value = createShardingCustomCall(
          builder, loc, "SPMDFullToShardShape", value,
          cast<RankedTensorType>(value.getType()).clone(boundary.manualShape),
          kManualSharding);
      arguments.push_back(reshapeTo(
          builder, loc, value, cast<RankedTensorType>(localType).getShape()));
    }
    auto call = builder.create<func::CallOp>(loc, perDevice, arguments);
    SmallVector<Value> results;
    for (auto [local, boundary, globalType] :
         llvm::zip_equal(call.getResults(), outputBoundaries, globalOutputs)) {
      Value value = reshapeTo(builder, loc, local, boundary.manualShape);
      value = createShardingCustomCall(builder, loc, "Sharding", value,
                                       value.getType(), kManualSharding);
      value = createShardingCustomCall(
          builder, loc, "SPMDShardToFullShape", value,
          cast<RankedTensorType>(value.getType()).clone(boundary.boundaryShape),
          boundary.sharding);
      value = reshapeTo(builder, loc, value, boundary.orderedShape);
      value = transposeBy(builder, loc, value,
                          invertPermutationVector(boundary.permutation));
      results.push_back(reshapeTo(
          builder, loc, value, cast<RankedTensorType>(globalType).getShape()));
    }
    builder.create<func::ReturnOp>(loc, results);

    // The term and the module's other contents are no longer needed, and the
    // mesh stays only if the lowering left ops that still refer to it.
    for (Operation *op : previous)
      op->dropAllReferences();
    for (Operation *op : previous)
      op->erase();
    bool meshInUse = false;
    module.walk([&](Operation *op) {
      meshInUse |=
          isa<DistributedDialect>(op->getDialect()) && !isa<PhysicalMeshOp>(op);
    });
    if (!meshInUse)
      mesh->erase();
    module->setAttr("mhlo.num_partitions",
                    builder.getI32IntegerAttr(deviceCount));
    module->setAttr("mhlo.num_replicas", builder.getI32IntegerAttr(1));
    return success();
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
