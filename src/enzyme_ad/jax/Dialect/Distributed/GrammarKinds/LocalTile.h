// Building a kind's local program on one device's tile (Sort.cpp, Scan.cpp,
// Stencil.cpp).

#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_GRAMMARKINDS_LOCALTILE_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_GRAMMARKINDS_LOCALTILE_H

#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"

#include "mlir/IR/Builders.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::enzyme::distributed {

// The value a local program works on, as it is reshaped and transposed. A
// reshape or transpose that would do nothing emits no op, and a reshape of an
// unused reshape replaces it.
class LocalTile {
public:
  LocalTile(LoweringContext &context, Value value)
      : builder(context.builder), loc(context.loc), value(value) {}

  Value get() const { return value; }
  void set(Value next) { value = next; }
  RankedTensorType type() const {
    return cast<RankedTensorType>(value.getType());
  }
  ArrayRef<int64_t> getShape() const { return type().getShape(); }
  // The current shape with another element type.
  RankedTensorType typeOf(Type element) const { return type().clone(element); }

  void reshape(ArrayRef<int64_t> target) {
    if (auto previous = value.getDefiningOp<stablehlo::ReshapeOp>();
        previous && value.use_empty()) {
      value = previous.getOperand();
      previous.erase();
    }
    if (getShape() == target)
      return;
    value =
        builder.create<stablehlo::ReshapeOp>(loc, type().clone(target), value);
  }
  void transpose(ArrayRef<int64_t> permutation) {
    if (llvm::is_sorted(permutation))
      return;
    SmallVector<int64_t> shape;
    for (int64_t source : permutation)
      shape.push_back(getShape()[source]);
    value = builder.create<stablehlo::TransposeOp>(
        loc, type().clone(shape), value,
        builder.getDenseI64ArrayAttr(permutation));
  }

private:
  OpBuilder &builder;
  Location loc;
  Value value;
};

// A splat of `value` in `type`, for any integer, float or complex element
// type (a complex splat has a zero imaginary part).
Value buildSplat(OpBuilder &builder, Location loc, RankedTensorType type,
                 int64_t value);

// `index % 2 == expected`, elementwise on an i64 `index`.
Value buildParityPredicate(OpBuilder &builder, Location loc, Value index,
                           int64_t expected);

// `value` sliced to [start, start + 1) along `dimension`.
Value buildUnitSlice(OpBuilder &builder, Location loc, Value value,
                     int64_t dimension, int64_t start);

// The local digits of `tensor`, in local order.
inline SmallVector<DigitPlace> getLocalDigits(const TensorAssignment &tensor) {
  SmallVector<DigitPlace> digits;
  for (ArrayRef<DigitPlace> dimension : tensor.localOrder)
    digits.append(dimension.begin(), dimension.end());
  return digits;
}

// `tensor` with each local digit as its own local dimension, in local order:
// the tile a local program reshapes to one dimension per digit.
TensorAssignment withDigitPerLocalDimension(const TensorAssignment &tensor);

// The shape of `tensor`'s tile with one dimension per local digit.
SmallVector<int64_t> getLocalDigitShape(const TensorAssignment &tensor);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_GRAMMARKINDS_LOCALTILE_H
