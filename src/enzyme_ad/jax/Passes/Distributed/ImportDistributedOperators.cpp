// Imports the operators a frontend tags as grammar kinds, and the HLO ops
// matched directly as one, into distributed.Term ops; see
// ImportDistributedOperatorsPass in Passes.td.
//
// Each op is read into a TermRequest (its kind, the data and the kind's
// dimensions on it, and params) or declined with the condition it fails.
// Every condition a term's verifier would check is checked while reading, so
// a built term always verifies. buildTerm then lays the data out as the kind
// spells it, with the kind's dimensions first and batch after.

#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/SymbolTable.h"
#include "stablehlo/dialect/ChloOps.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/MathExtras.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"

#include <optional>
#include <string>

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_IMPORTDISTRIBUTEDOPERATORSPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

constexpr llvm::StringLiteral kTagPrefix = "enzyme.distributed.";

// A term to build in place of an op: `kind` applied to `data`, whose
// dimensions `ownDimensions` are the kind's own, in the kind's order, and
// whose other dimensions are batch. A stencil also has its `kernel`, which
// is already laid out as the kind spells it.
struct TermRequest {
  StringRef kind;
  Value data;
  Value kernel;
  SmallVector<int64_t> ownDimensions;
  DictionaryAttr params;
  // A scan from the back: the term's data and output are reversed along the
  // scanned dimension.
  bool reverse = false;
};

// Whether an op is taken as a term, or declined with the condition it fails.
struct Reading {
  std::optional<TermRequest> request;
  std::string declineReason;
};

Reading take(TermRequest request) { return {std::move(request), {}}; }

Reading decline(const Twine &reason) { return {std::nullopt, reason.str()}; }

//===----------------------------------------------------------------------===//
// Checks shared by the readers
//===----------------------------------------------------------------------===//

// Why `op` doesn't have `numOperands` operands and one result, statically
// shaped tensors of one element type, or none.
std::optional<std::string> checkTensors(Operation *op, int64_t numOperands) {
  if (static_cast<int64_t>(op->getNumOperands()) != numOperands ||
      op->getNumResults() != 1)
    return (Twine("expected ") + Twine(numOperands) +
            (numOperands == 1 ? " operand" : " operands") + " and one result")
        .str();
  SmallVector<Type> types(op->getOperandTypes());
  llvm::append_range(types, op->getResultTypes());
  Type element;
  for (Type type : types) {
    auto tensor = dyn_cast<RankedTensorType>(type);
    if (!tensor || !tensor.hasStaticShape())
      return std::string("its operands and result are statically shaped "
                         "tensors");
    if (element && tensor.getElementType() != element)
      return std::string("its operands and result have one element type");
    element = tensor.getElementType();
  }
  return std::nullopt;
}

// Why `dimensions`, named by attribute `name`, aren't distinct dimensions of
// a tensor of `rank`, or none.
std::optional<std::string> checkDimensions(ArrayRef<int64_t> dimensions,
                                           int64_t rank, StringRef name) {
  for (auto [index, dimension] : llvm::enumerate(dimensions)) {
    if (dimension < 0 || dimension >= rank)
      return (Twine("`") + name + "` names dimension " + Twine(dimension) +
              ", out of range for rank " + Twine(rank))
          .str();
    if (llvm::is_contained(dimensions.take_front(index), dimension))
      return (Twine("`") + name + "` names dimension " + Twine(dimension) +
              " twice")
          .str();
  }
  return std::nullopt;
}

// Why `result` doesn't have `data`'s shape, which every kind keeps, or none.
// `ownDimensions` are the kind's dimensions; the others are batch.
std::optional<std::string> checkSameShape(RankedTensorType data,
                                          RankedTensorType result,
                                          ArrayRef<int64_t> ownDimensions) {
  if (data.getRank() != result.getRank())
    return (Twine("its result has rank ") + Twine(result.getRank()) +
            ", expected the input's " + Twine(data.getRank()))
        .str();
  for (int64_t dimension = 0; dimension < data.getRank(); ++dimension) {
    int64_t input = data.getDimSize(dimension);
    int64_t output = result.getDimSize(dimension);
    if (input == output)
      continue;
    StringRef role = llvm::is_contained(ownDimensions, dimension)
                         ? "dimension "
                         : "batch dimension ";
    return (role + Twine(dimension) + " has extent " + Twine(input) +
            " on the input but " + Twine(output) + " on the result")
        .str();
  }
  return std::nullopt;
}

std::string printType(Type type) {
  std::string printed;
  llvm::raw_string_ostream(printed) << type;
  return printed;
}

// Why a sort's elements of `element` type aren't imported, or none.
std::optional<std::string> checkSortElements(Type element) {
  if (isa<IntegerType>(element))
    return std::nullopt;
  if (isa<FloatType>(element))
    return std::string("float sorts are not imported until the sort base "
                       "cases order NaNs and signed zeros as JAX does");
  return "the sort kind orders integers, found " + printType(element);
}

// Why the scan kind can't compute on elements of `element` type, or none.
std::optional<std::string> checkScanElements(Type element) {
  if (isScannable(element))
    return std::nullopt;
  return (Twine("its elements are integers, floats or complex floats, found ") +
          printType(element))
      .str();
}

//===----------------------------------------------------------------------===//
// Tags
//===----------------------------------------------------------------------===//

// The value of an integer attribute of integer type `type` as an int64, or
// nullopt when it doesn't fit. The value is read as unsigned for an unsigned
// type and as signed otherwise (signless included). NumPy scalars give
// unsigned and narrow attributes.
std::optional<int64_t> toInt64(const APInt &value, Type type) {
  if (type.isUnsignedInteger())
    return value.isIntN(63) ? std::optional<int64_t>(value.getZExtValue())
                            : std::nullopt;
  return value.isSignedIntN(64) ? std::optional<int64_t>(value.getSExtValue())
                                : std::nullopt;
}

// Reads a tag's composite_attributes, keeping the first problem found.
struct TagAttributes {
  DictionaryAttr attributes;
  std::optional<std::string> problem;

  void fail(const Twine &reason) {
    if (!problem)
      problem = reason.str();
  }

  // Fails on any attribute not in `known`.
  void rejectOthers(StringRef kind, ArrayRef<StringRef> known) {
    for (NamedAttribute attribute : attributes) {
      if (llvm::is_contained(known, attribute.getName().getValue()))
        continue;
      std::string list;
      llvm::raw_string_ostream os(list);
      llvm::interleave(
          known, os, [&](StringRef name) { os << "`" << name << "`"; }, ", ");
      fail(Twine("unknown attribute `") + attribute.getName().getValue() +
           "`; a " + kind + " tag's attributes are " + list);
      return;
    }
  }

  Attribute lookup(StringRef name, bool required) {
    Attribute attribute = attributes.get(name);
    if (!attribute && required)
      fail(Twine("missing attribute `") + name + "`");
    return attribute;
  }

  std::optional<int64_t> readInteger(StringRef name, bool required) {
    Attribute attribute = lookup(name, required);
    if (!attribute)
      return std::nullopt;
    auto integer = dyn_cast<IntegerAttr>(attribute);
    if (!integer || isa<BoolAttr>(attribute)) {
      fail(Twine("`") + name + "` is an integer");
      return std::nullopt;
    }
    std::optional<int64_t> value =
        toInt64(integer.getValue(), integer.getType());
    if (!value)
      fail(Twine("`") + name + "` doesn't fit in an int64");
    return value;
  }

  bool readBool(StringRef name) {
    Attribute attribute = lookup(name, /*required=*/false);
    if (!attribute)
      return false;
    auto value = dyn_cast<BoolAttr>(attribute);
    if (!value) {
      fail(Twine("`") + name + "` is a bool");
      return false;
    }
    return value.getValue();
  }

  std::optional<StringRef> readString(StringRef name) {
    Attribute attribute = lookup(name, /*required=*/true);
    if (!attribute)
      return std::nullopt;
    auto value = dyn_cast<StringAttr>(attribute);
    if (!value) {
      fail(Twine("`") + name + "` is a string");
      return std::nullopt;
    }
    return value.getValue();
  }

  // A list of integers, as an array of integers (a Python list or tuple, as
  // jax.lax.composite writes it) or a dense integer array (a NumPy array).
  std::optional<SmallVector<int64_t>> readIntegers(StringRef name) {
    Attribute attribute = lookup(name, /*required=*/true);
    if (!attribute)
      return std::nullopt;
    if (auto dense = dyn_cast<DenseI64ArrayAttr>(attribute))
      return SmallVector<int64_t>(dense.asArrayRef());
    SmallVector<int64_t> values;
    auto append = [&](const APInt &value, Type type) {
      std::optional<int64_t> converted = toInt64(value, type);
      if (converted)
        values.push_back(*converted);
      else
        fail(Twine("`") + name + "` has an entry that doesn't fit in an int64");
      return converted.has_value();
    };
    if (auto elements = dyn_cast<DenseIntElementsAttr>(attribute);
        elements && elements.getType().getRank() == 1) {
      for (const APInt &value : elements.getValues<APInt>())
        if (!append(value, elements.getElementType()))
          return std::nullopt;
      return values;
    }
    if (auto array = dyn_cast<ArrayAttr>(attribute);
        array && llvm::all_of(array, [](Attribute element) {
          return isa<IntegerAttr>(element) && !isa<BoolAttr>(element);
        })) {
      for (Attribute element : array) {
        auto integer = cast<IntegerAttr>(element);
        if (!append(integer.getValue(), integer.getType()))
          return std::nullopt;
      }
      return values;
    }
    fail(Twine("`") + name + "` is a list of integers");
    return std::nullopt;
  }
};

Reading readSortTag(stablehlo::CompositeOp op) {
  if (std::optional<std::string> problem = checkTensors(op, 1))
    return decline(*problem);
  TagAttributes attributes{op.getCompositeAttributes()};
  attributes.rejectOthers("sort", {"dimension", "descending"});
  std::optional<int64_t> dimension =
      attributes.readInteger("dimension", /*required=*/true);
  bool descending = attributes.readBool("descending");
  if (attributes.problem)
    return decline(*attributes.problem);

  Value data = op.getOperand(0);
  auto dataType = cast<RankedTensorType>(data.getType());
  if (std::optional<std::string> problem =
          checkDimensions(*dimension, dataType.getRank(), "dimension"))
    return decline(*problem);
  if (std::optional<std::string> problem =
          checkSortElements(dataType.getElementType()))
    return decline(*problem);
  if (std::optional<std::string> problem = checkSameShape(
          dataType, cast<RankedTensorType>(op.getResult(0).getType()),
          *dimension))
    return decline(*problem);
  return take({"sort",
               data,
               Value(),
               {*dimension},
               getSortParams(op.getContext(), descending, /*flipCount=*/0)});
}

Reading readScanTag(stablehlo::CompositeOp op) {
  if (std::optional<std::string> problem = checkTensors(op, 1))
    return decline(*problem);
  TagAttributes attributes{op.getCompositeAttributes()};
  std::optional<StringRef> monoid = attributes.readString("monoid");
  bool affine = monoid == "affine";
  SmallVector<StringRef> known{"dimension", "monoid", "exclusive", "reverse"};
  if (affine)
    known.push_back("pair_dimension");
  attributes.rejectOthers("scan", known);
  std::optional<int64_t> dimension =
      attributes.readInteger("dimension", /*required=*/true);
  bool exclusive = attributes.readBool("exclusive");
  bool reverse = attributes.readBool("reverse");
  std::optional<int64_t> pairDimension =
      affine ? attributes.readInteger("pair_dimension", /*required=*/true)
             : std::nullopt;
  if (attributes.problem)
    return decline(*attributes.problem);
  if (!affine && *monoid != "add")
    return decline(Twine("`monoid` is \"add\" or \"affine\", found \"") +
                   *monoid + "\"");

  Value data = op.getOperand(0);
  auto dataType = cast<RankedTensorType>(data.getType());
  if (std::optional<std::string> problem =
          checkDimensions(*dimension, dataType.getRank(), "dimension"))
    return decline(*problem);
  SmallVector<int64_t> own{*dimension};
  if (affine) {
    if (std::optional<std::string> problem = checkDimensions(
            *pairDimension, dataType.getRank(), "pair_dimension"))
      return decline(*problem);
    if (*pairDimension == *dimension)
      return decline(Twine("`dimension` and `pair_dimension` both name "
                           "dimension ") +
                     Twine(*dimension));
    own.push_back(*pairDimension);
  }
  if (std::optional<std::string> problem =
          checkScanElements(dataType.getElementType()))
    return decline(*problem);
  if (affine && dataType.getDimSize(*pairDimension) != 2)
    return decline(Twine("the pair dimension has extent ") +
                   Twine(dataType.getDimSize(*pairDimension)) + ", expected 2");
  if (std::optional<std::string> problem = checkSameShape(
          dataType, cast<RankedTensorType>(op.getResult(0).getType()), own))
    return decline(*problem);
  TermRequest request{"scan", data, Value(), own,
                      getScanParams(op.getContext(), affine, exclusive)};
  request.reverse = reverse;
  return take(std::move(request));
}

Reading readStencilTag(stablehlo::CompositeOp op) {
  if (std::optional<std::string> problem = checkTensors(op, 2))
    return decline(*problem);
  TagAttributes attributes{op.getCompositeAttributes()};
  attributes.rejectOthers("stencil", {"dimensions", "steps"});
  std::optional<SmallVector<int64_t>> dimensions =
      attributes.readIntegers("dimensions");
  std::optional<int64_t> steps =
      attributes.readInteger("steps", /*required=*/true);
  if (attributes.problem)
    return decline(*attributes.problem);

  Value data = op.getOperand(0);
  Value kernel = op.getOperand(1);
  auto dataType = cast<RankedTensorType>(data.getType());
  auto kernelType = cast<RankedTensorType>(kernel.getType());
  if (dimensions->empty())
    return decline("`dimensions` names at least one dimension");
  if (std::optional<std::string> problem =
          checkDimensions(*dimensions, dataType.getRank(), "dimensions"))
    return decline(*problem);
  if (kernelType.getRank() != static_cast<int64_t>(dimensions->size()))
    return decline(Twine("the kernel has rank ") + Twine(kernelType.getRank()) +
                   ", expected one dimension per spatial dimension, " +
                   Twine(dimensions->size()));
  int64_t extent = kernelType.getDimSize(0);
  if (extent < 3 || extent % 2 == 0 ||
      llvm::any_of(kernelType.getShape(),
                   [&](int64_t size) { return size != extent; })) {
    std::string shape;
    llvm::raw_string_ostream os(shape);
    llvm::interleave(kernelType.getShape(), os, "x");
    return decline(Twine("the kernel has extent 2 r + 1, for a radius r of at "
                         "least 1, in every dimension, found ") +
                   shape);
  }
  if (!isStencilElementType(dataType.getElementType()))
    return decline(Twine("its elements are integers, floats or complex "
                         "floats, found ") +
                   printType(dataType.getElementType()));
  int64_t radius = (extent - 1) / 2;
  if (*steps < 1)
    return decline(Twine("`steps` is ") + Twine(*steps) +
                   ", expected at least 1");
  // The halo of all the steps, 2 * radius * steps + 1 elements, must fit in
  // an int64.
  int64_t reach;
  if (llvm::MulOverflow(radius, *steps, reach) || reach > INT64_MAX / 2)
    return decline("the halo of all the steps, 2 * radius * steps + 1 "
                   "elements, overflows int64");
  if (std::optional<std::string> problem = checkSameShape(
          dataType, cast<RankedTensorType>(op.getResult(0).getType()),
          *dimensions))
    return decline(*problem);
  return take({"stencil", data, kernel, *dimensions,
               getStencilParams(op.getContext(), radius, *steps)});
}

Reading readTag(stablehlo::CompositeOp op) {
  StringRef kind = op.getName().drop_front(kTagPrefix.size());
  if (kind != "sort" && kind != "scan" && kind != "stencil")
    return decline(Twine("unknown kind '") + kind +
                   "'; the tagged kinds are sort, scan and stencil");
  if (int32_t version = op.getVersion(); version != 0)
    return decline(Twine("version ") + Twine(version) + ", expected 0");
  if (kind == "sort")
    return readSortTag(op);
  if (kind == "scan")
    return readScanTag(op);
  return readStencilTag(op);
}

//===----------------------------------------------------------------------===//
// Building terms
//===----------------------------------------------------------------------===//

Value reverseFirstDimension(OpBuilder &builder, Location loc, Value value) {
  return builder.create<stablehlo::ReverseOp>(
      loc, value.getType(), value, builder.getDenseI64ArrayAttr({0}));
}

// Builds the term `request` describes, before `op`, and returns its output in
// the layout of `request.data`. The term's data has the kind's dimensions
// first and then the batch dimensions in their original order, without those
// of extent 1, which carry nothing to distribute. Each of its dimensions is
// one operator axis, shared with the output; the kernel's dimensions are
// axes of their own.
Value buildTerm(OpBuilder &builder, Location loc, const TermRequest &request) {
  auto dataType = cast<RankedTensorType>(request.data.getType());
  SmallVector<int64_t> permutation(request.ownDimensions);
  for (int64_t dimension = 0; dimension < dataType.getRank(); ++dimension)
    if (!llvm::is_contained(request.ownDimensions, dimension))
      permutation.push_back(dimension);
  SmallVector<int64_t> transposedShape =
      applyPermutation(dataType.getShape(), permutation);
  int64_t numOwn = request.ownDimensions.size();
  SmallVector<int64_t> termShape(ArrayRef(transposedShape).take_front(numOwn));
  for (int64_t size : ArrayRef(transposedShape).drop_front(numOwn))
    if (size != 1)
      termShape.push_back(size);

  Value data = transposeBy(builder, loc, request.data, permutation);
  data = reshapeTo(builder, loc, data, termShape);
  if (request.reverse)
    data = reverseFirstDimension(builder, loc, data);

  SmallVector<int64_t> extents(termShape);
  SmallVector<SmallVector<int64_t>> dataDims;
  for (int64_t axis = 0; axis < static_cast<int64_t>(termShape.size()); ++axis)
    dataDims.push_back({axis});
  SmallVector<SmallVector<SmallVector<int64_t>>> inputDims{dataDims};
  SmallVector<Value> inputs{data};
  if (request.kernel) {
    SmallVector<SmallVector<int64_t>> &kernelDims = inputDims.emplace_back();
    for (int64_t size :
         cast<RankedTensorType>(request.kernel.getType()).getShape()) {
      kernelDims.push_back({static_cast<int64_t>(extents.size())});
      extents.push_back(size);
    }
    inputs.push_back(request.kernel);
  }
  auto roles = OperatorAxesAttr::get(builder.getContext(), extents, inputDims,
                                     {dataDims});
  auto term = builder.create<TermOp>(loc, TypeRange{data.getType()}, inputs,
                                     builder.getStringAttr(request.kind), roles,
                                     request.params);

  Value output = term.getOutputs().front();
  if (request.reverse)
    output = reverseFirstDimension(builder, loc, output);
  output = reshapeTo(builder, loc, output, transposedShape);
  return transposeBy(builder, loc, output,
                     invertPermutationVector(permutation));
}

void replaceWithTerm(Operation *op, const TermRequest &request) {
  OpBuilder builder(op);
  Value output = buildTerm(builder, op->getLoc(), request);
  op->getResult(0).replaceAllUsesWith(output);
  op->erase();
}

//===----------------------------------------------------------------------===//
// Direct matchers
//===----------------------------------------------------------------------===//

// The compare type stablehlo.compare uses for integers of `type` when none is
// given: unsigned for unsigned integers and booleans, signed otherwise.
stablehlo::ComparisonType getNaturalCompareType(IntegerType type) {
  return type.isUnsigned() || type.getWidth() == 1
             ? stablehlo::ComparisonType::UNSIGNED
             : stablehlo::ComparisonType::SIGNED;
}

// The direction of `op`'s comparator: true for descending (GT), false for
// ascending (LT).
//
// Returns nullopt unless the comparator is exactly one LT or GT compare of
// its two arguments in order, returned as the result, with no compare type
// or `element`'s natural one.
std::optional<bool> readSortDirection(stablehlo::SortOp op,
                                      IntegerType element) {
  Block &block = op.getComparator().front();
  if (!llvm::hasNItems(block, 2))
    return std::nullopt;
  auto compare = dyn_cast<stablehlo::CompareOp>(block.front());
  Operation *terminator = block.getTerminator();
  if (!compare || terminator->getNumOperands() != 1 ||
      terminator->getOperand(0) != compare.getResult())
    return std::nullopt;
  if (compare.getLhs() != block.getArgument(0) ||
      compare.getRhs() != block.getArgument(1))
    return std::nullopt;
  if (std::optional<stablehlo::ComparisonType> type = compare.getCompareType();
      type && *type != getNaturalCompareType(element))
    return std::nullopt;
  switch (compare.getComparisonDirection()) {
  case stablehlo::ComparisonDirection::LT:
    return false;
  case stablehlo::ComparisonDirection::GT:
    return true;
  default:
    return std::nullopt;
  }
}

// A stablehlo.sort as the sort kind: one operand of integers, ordered by
// readSortDirection's comparator. Every sort resembles the kind, so any other
// is a near-miss. `is_stable` is moot for one operand.
std::optional<Reading> matchSort(stablehlo::SortOp op) {
  if (op.getInputs().size() != 1)
    return decline(Twine("it sorts ") + Twine(op.getInputs().size()) +
                   " operands, as a key/value sort does, and the sort kind "
                   "has one");
  if (std::optional<std::string> problem = checkTensors(op, 1))
    return decline(*problem);
  Value data = op.getInputs().front();
  auto dataType = cast<RankedTensorType>(data.getType());
  if (std::optional<std::string> problem =
          checkSortElements(dataType.getElementType()))
    return decline(*problem);
  std::optional<bool> descending =
      readSortDirection(op, cast<IntegerType>(dataType.getElementType()));
  if (!descending)
    return decline("its comparator is not one LT or GT compare of its two "
                   "arguments in order");
  int64_t dimension = op.getDimension();
  if (dimension < 0)
    dimension += dataType.getRank();
  return take({"sort",
               data,
               Value(),
               {dimension},
               getSortParams(op.getContext(), *descending, /*flipCount=*/0)});
}

// The add of `block`'s two arguments, in either order, when that add is the
// block's only op besides its terminator.
stablehlo::AddOp getAddOfArguments(Block &block) {
  if (block.getNumArguments() != 2 || !llvm::hasNItems(block, 2))
    return {};
  auto add = dyn_cast<stablehlo::AddOp>(block.front());
  if (!add)
    return {};
  Value first = block.getArgument(0), second = block.getArgument(1);
  if ((add.getLhs() == first && add.getRhs() == second) ||
      (add.getLhs() == second && add.getRhs() == first))
    return add;
  return {};
}

// Whether `value` is a splat constant equal to zero, the add identity (-0.0
// included, as JAX's own check `val == 0` takes it), or a broadcast_in_dim of
// one as JAX writes a reduction's init.
bool isZeroConstant(Value value) {
  if (auto broadcast = value.getDefiningOp<stablehlo::BroadcastInDimOp>())
    value = broadcast.getOperand();
  DenseElementsAttr constant;
  if (!matchPattern(value, m_Constant(&constant)) || !constant.isSplat())
    return false;
  Type element = constant.getElementType();
  if (isa<IntegerType>(element))
    return constant.getSplatValue<APInt>().isZero();
  if (isa<FloatType>(element))
    return constant.getSplatValue<APFloat>().isZero();
  auto complex = constant.getSplatValue<mlir::Complex<APFloat>>();
  return complex.real().isZero() && complex.imag().isZero();
}

// A prefix-sum reduce_window as an add scan. Taken when it has:
//   - one operand, an add body and a zero init;
//   - a result of the operand's type, so no promotion of the elements;
//   - a window of the whole extent N along one dimension d and 1 elsewhere;
//   - padding (N - 1, 0) along d ((0, N - 1) for a reverse scan), 0 elsewhere;
//   - strides and dilations of 1.
// It is a near-miss when it has one operand, an add body, and a window that
// spans a whole dimension of extent above 1 with some padding there. Any
// other is silent: in particular a full window without padding along it is
// a reduction, such as a global sum or average pool.
std::optional<Reading> matchReduceWindow(stablehlo::ReduceWindowOp op) {
  if (op.getInputs().size() != 1 || !getAddOfArguments(op.getBody().front()))
    return std::nullopt;
  Value data = op.getInputs().front();
  auto dataType = cast<RankedTensorType>(data.getType());
  if (!dataType.hasStaticShape())
    return std::nullopt;
  ArrayRef<int64_t> shape = dataType.getShape();
  ArrayRef<int64_t> window = op.getWindowDimensions();
  // The padding as (low, high) per dimension; absent, it is all 0.
  SmallVector<int64_t> padding(2 * dataType.getRank(), 0);
  if (std::optional<DenseIntElementsAttr> attr = op.getPadding())
    padding = llvm::to_vector(attr->getValues<int64_t>());
  std::optional<int64_t> scanned;
  for (int64_t dimension = 0; dimension < dataType.getRank() && !scanned;
       ++dimension)
    if (shape[dimension] > 1 && window[dimension] == shape[dimension] &&
        (padding[2 * dimension] != 0 || padding[2 * dimension + 1] != 0))
      scanned = dimension;
  if (!scanned)
    return std::nullopt;
  int64_t dimension = *scanned;
  int64_t extent = shape[dimension];

  for (int64_t other = 0; other < dataType.getRank(); ++other)
    if (other != dimension && window[other] != 1)
      return decline(Twine("its window spans dimension ") + Twine(dimension) +
                     " and has extent " + Twine(window[other]) +
                     " along dimension " + Twine(other) + ", expected 1");
  auto allOnes = [](std::optional<ArrayRef<int64_t>> values) {
    return !values || llvm::all_of(*values, [](int64_t v) { return v == 1; });
  };
  if (!allOnes(op.getWindowStrides()) || !allOnes(op.getBaseDilations()) ||
      !allOnes(op.getWindowDilations()))
    return decline("its strides and dilations are not all 1");

  bool reverse = padding[2 * dimension] == 0;
  for (int64_t other = 0; other < dataType.getRank(); ++other) {
    int64_t low = padding[2 * other], high = padding[2 * other + 1];
    bool expected = other == dimension ? (low == extent - 1 && high == 0) ||
                                             (low == 0 && high == extent - 1)
                                       : low == 0 && high == 0;
    if (!expected)
      return decline(Twine("its padding along dimension ") + Twine(other) +
                     " is (" + Twine(low) + ", " + Twine(high) +
                     "), expected (" + Twine(extent - 1) + ", 0) or (0, " +
                     Twine(extent - 1) + ") along dimension " +
                     Twine(dimension) + ", and 0 elsewhere");
  }
  // With the window, padding, strides and dilations above, the result has
  // the operand's shape, so a type that differs promotes the elements.
  if (op.getResult(0).getType() != dataType)
    return decline("its result type differs from its operand's, so it "
                   "promotes the elements");
  if (!isZeroConstant(op.getInitValues().front()))
    return decline("its init is not a zero constant");
  if (std::optional<std::string> problem =
          checkScanElements(dataType.getElementType()))
    return decline(*problem);
  TermRequest request{"scan",
                      data,
                      Value(),
                      {dimension},
                      getScanParams(op.getContext(), /*affine=*/false,
                                    /*exclusive=*/false)};
  request.reverse = reverse;
  return take(std::move(request));
}

// A chlo.scan as an add scan: one input and one zero init, a body that
// returns the sum of its input and carry as both its output and its carry,
// and an unused carry result. `is_reverse` is a reverse scan. A scan of
// several inputs or whose body adds its input and carry is a near-miss; one
// of one input with any other body (a cumprod, cummax or cummin) is silent.
std::optional<Reading> matchChloScan(chlo::ScanOp op) {
  if (op.getInputs().size() != 1)
    return decline(Twine("it scans ") + Twine(op.getInputs().size()) +
                   " inputs, and the scan kind has one");
  Block &body = op.getBody().front();
  stablehlo::AddOp add = getAddOfArguments(body);
  if (!add)
    return std::nullopt;
  Operation *terminator = body.getTerminator();
  if (terminator->getNumOperands() != 2 || terminator->getOperand(0) != add ||
      terminator->getOperand(1) != add)
    return decline("its body doesn't return the sum of its input and carry "
                   "as both output and carry");
  if (!op.getCarries().front().use_empty())
    return decline("its carry result is used");
  if (!isZeroConstant(op.getInits().front()))
    return decline("its init is not a zero constant");
  Value data = op.getInputs().front();
  auto dataType = cast<RankedTensorType>(data.getType());
  if (!dataType.hasStaticShape() ||
      data.getType() != op.getOutputs().front().getType())
    return decline("its input and output are one statically shaped tensor "
                   "type");
  if (std::optional<std::string> problem =
          checkScanElements(dataType.getElementType()))
    return decline(*problem);
  TermRequest request{"scan",
                      data,
                      Value(),
                      {static_cast<int64_t>(op.getDimension())},
                      getScanParams(op.getContext(), /*affine=*/false,
                                    /*exclusive=*/false)};
  request.reverse = op.getIsReverse();
  return take(std::move(request));
}

//===----------------------------------------------------------------------===//
// The pass
//===----------------------------------------------------------------------===//

bool isTag(stablehlo::CompositeOp op) {
  return op.getName().starts_with(kTagPrefix);
}

// Clones `decomposition`'s body in place of `op` and erases `op`. Appends the
// tags among the cloned ops to `tags`.
LogicalResult
inlineDecomposition(stablehlo::CompositeOp op, func::FuncOp decomposition,
                    SmallVectorImpl<stablehlo::CompositeOp> &tags) {
  Region &body = decomposition.getBody();
  if (!llvm::hasSingleElement(body))
    return op.emitError() << "can't inline the decomposition @"
                          << decomposition.getSymName()
                          << " of a declined tag: it has no body or more "
                             "than one block";
  Block &entry = body.front();
  IRMapping mapping;
  mapping.map(entry.getArguments(), op->getOperands());
  OpBuilder builder(op);
  for (Operation &bodyOp : entry.without_terminator()) {
    Operation *clone = builder.clone(bodyOp, mapping);
    clone->walk([&](stablehlo::CompositeOp nested) {
      if (isTag(nested))
        tags.push_back(nested);
    });
  }
  for (auto [result, returned] :
       llvm::zip_equal(op->getResults(), entry.getTerminator()->getOperands()))
    result.replaceAllUsesWith(mapping.lookupOrDefault(returned));
  op.erase();
  return success();
}

// Imports or declines every tag in `module`, then erases the decompositions
// left unused.
LogicalResult importTags(ModuleOp module) {
  SmallVector<stablehlo::CompositeOp> tags;
  module.walk([&](stablehlo::CompositeOp op) {
    if (isTag(op))
      tags.push_back(op);
  });
  llvm::SetVector<func::FuncOp> decompositions;
  while (!tags.empty()) {
    stablehlo::CompositeOp op = tags.pop_back_val();
    // The composite's verifier checks that its decomposition is a function
    // of its signature.
    auto decomposition = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
        op, op.getDecompositionAttr());
    decompositions.insert(decomposition);
    Reading reading = readTag(op);
    if (reading.request) {
      replaceWithTerm(op, *reading.request);
      continue;
    }
    op.emitWarning() << "declined the " << op.getName()
                     << " tag, so its decomposition is inlined: "
                     << reading.declineReason;
    if (failed(inlineDecomposition(op, decomposition, tags)))
      return failure();
  }
  // Erasing one decomposition can leave another, which it called, unused.
  bool erased = true;
  while (erased) {
    erased = false;
    for (func::FuncOp decomposition : decompositions.takeVector()) {
      if (decomposition.isPrivate() &&
          SymbolTable::symbolKnownUseEmpty(decomposition, module)) {
        decomposition.erase();
        erased = true;
        continue;
      }
      decompositions.insert(decomposition);
    }
  }
  return success();
}

// Imports every op a direct matcher takes, and warns about each near-miss.
// Runs after importTags, so it also sees the decompositions of declined tags
// (inlined in place) but not those of imported tags (erased).
void importMatches(ModuleOp module) {
  SmallVector<Operation *> candidates;
  module.walk([&](Operation *op) {
    if (isa<stablehlo::SortOp, stablehlo::ReduceWindowOp, chlo::ScanOp>(op))
      candidates.push_back(op);
  });
  for (Operation *op : candidates) {
    std::optional<Reading> reading =
        llvm::TypeSwitch<Operation *, std::optional<Reading>>(op)
            .Case([](stablehlo::SortOp sort) { return matchSort(sort); })
            .Case([](stablehlo::ReduceWindowOp window) {
              return matchReduceWindow(window);
            })
            .Case([](chlo::ScanOp scan) { return matchChloScan(scan); });
    if (!reading)
      continue;
    if (reading->request) {
      replaceWithTerm(op, *reading->request);
      continue;
    }
    StringRef kind = isa<stablehlo::SortOp>(op) ? "sort" : "scan";
    op->emitWarning() << "not imported as a distributed " << kind << ": "
                      << reading->declineReason;
  }
}

struct ImportDistributedOperatorsPass
    : public impl::ImportDistributedOperatorsPassBase<
          ImportDistributedOperatorsPass> {
  using ImportDistributedOperatorsPassBase::ImportDistributedOperatorsPassBase;

  void runOnOperation() override {
    if (failed(importTags(getOperation())))
      return signalPassFailure();
    importMatches(getOperation());
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
