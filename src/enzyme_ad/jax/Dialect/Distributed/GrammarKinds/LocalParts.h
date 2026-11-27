// Building the parts of a kind's local program without building IR (Sort.cpp,
// Scan.cpp).

#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_GRAMMARKINDS_LOCALPARTS_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_GRAMMARKINDS_LOCALPARTS_H

#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"

#include "mlir/IR/Builders.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::enzyme::distributed {

// Builds the kernel parts of a local program, tracking the shape of the value
// the program works on so that reshapes and transposes that would do nothing
// are left out.
class LocalParts {
public:
  LocalParts(MLIRContext *context, Type elementType, ArrayRef<int64_t> shape)
      : builder(context), elementType(elementType), shape(shape) {}

  RankedTensorType type() const {
    return RankedTensorType::get(shape, elementType);
  }
  RankedTensorType typeOf(Type element) const {
    return RankedTensorType::get(shape, element);
  }
  ArrayRef<int64_t> getShape() const { return shape; }
  OpBuilder &getBuilder() { return builder; }
  SmallVector<Part, 4> &getParts() { return parts; }

  void add(StringRef kind, ArrayRef<Type> operands, Type result,
           ArrayRef<NamedAttribute> attributes = {}) {
    parts.push_back(Part{makeKernel(kind, operands, ArrayRef<Type>(result),
                                    builder.getDictionaryAttr(attributes))});
  }
  void constant(RankedTensorType type, Attribute value) {
    add("stablehlo.constant", {}, type,
        {builder.getNamedAttr("value", DenseElementsAttr::get(type, value))});
  }

  void reshape(ArrayRef<int64_t> target) {
    if (shape == target)
      return;
    RankedTensorType from = type();
    shape.assign(target.begin(), target.end());
    add("stablehlo.reshape", {from}, type());
  }
  void transpose(ArrayRef<int64_t> permutation) {
    if (llvm::is_sorted(permutation))
      return;
    RankedTensorType from = type();
    SmallVector<int64_t> result;
    for (int64_t source : permutation)
      result.push_back(shape[source]);
    shape = std::move(result);
    add("stablehlo.transpose", {from}, type(),
        {builder.getNamedAttr("permutation",
                              builder.getDenseI64ArrayAttr(permutation))});
  }

  // `index % 2 == expected` on the current shape, from an i64 index there.
  void parityPredicate(int64_t expected) {
    RankedTensorType indexType = typeOf(builder.getI64Type());
    RankedTensorType predicateType = typeOf(builder.getI1Type());
    constant(indexType, builder.getI64IntegerAttr(2));
    add("stablehlo.remainder", {indexType, indexType}, indexType);
    constant(indexType, builder.getI64IntegerAttr(expected));
    add("stablehlo.compare", {indexType, indexType}, predicateType,
        {builder.getNamedAttr(
            "comparison_direction",
            stablehlo::ComparisonDirectionAttr::get(
                builder.getContext(), stablehlo::ComparisonDirection::EQ))});
  }
  // A select between two values of the current type.
  void select() {
    add("stablehlo.select", {typeOf(builder.getI1Type()), type(), type()},
        type());
  }

private:
  OpBuilder builder;
  Type elementType;
  SmallVector<int64_t> shape;
  SmallVector<Part, 4> parts;
};

// The local digits of `tensor`, in local order.
inline SmallVector<DigitPlace> getLocalDigits(const TensorAssignment &tensor) {
  SmallVector<DigitPlace> digits;
  for (ArrayRef<DigitPlace> dimension : tensor.localOrder)
    digits.append(dimension.begin(), dimension.end());
  return digits;
}

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_GRAMMARKINDS_LOCALPARTS_H
