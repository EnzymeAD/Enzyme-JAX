#include "src/enzyme_ad/jax/Dialect/Distributed/OperatorImport.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir::enzyme::distributed {

Reading take(TermRequest request) { return {std::move(request), {}}; }

Reading decline(const Twine &reason) { return {std::nullopt, reason.str()}; }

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

namespace {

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

} // namespace

void TagAttributes::fail(const Twine &reason) {
  if (!problem)
    problem = reason.str();
}

void TagAttributes::rejectOthers(StringRef kind, ArrayRef<StringRef> known) {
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

Attribute TagAttributes::lookup(StringRef name, bool required) {
  Attribute attribute = attributes.get(name);
  if (!attribute && required)
    fail(Twine("missing attribute `") + name + "`");
  return attribute;
}

std::optional<int64_t> TagAttributes::readInteger(StringRef name,
                                                  bool required) {
  Attribute attribute = lookup(name, required);
  if (!attribute)
    return std::nullopt;
  auto integer = dyn_cast<IntegerAttr>(attribute);
  if (!integer || isa<BoolAttr>(attribute)) {
    fail(Twine("`") + name + "` is an integer");
    return std::nullopt;
  }
  std::optional<int64_t> value = toInt64(integer.getValue(), integer.getType());
  if (!value)
    fail(Twine("`") + name + "` doesn't fit in an int64");
  return value;
}

bool TagAttributes::readBool(StringRef name) {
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

std::optional<StringRef> TagAttributes::readString(StringRef name) {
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

std::optional<SmallVector<int64_t>>
TagAttributes::readIntegers(StringRef name) {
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

} // namespace mlir::enzyme::distributed
