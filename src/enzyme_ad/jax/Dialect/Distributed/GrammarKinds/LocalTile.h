// Building a kind's local program on one device's tile (Dft.cpp, Sort.cpp,
// Scan.cpp, Stencil.cpp), and the glue around a term kernel's term
// (PerDeviceLowering.cpp).

#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_GRAMMARKINDS_LOCALTILE_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_GRAMMARKINDS_LOCALTILE_H

#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"

#include "mlir/IR/Builders.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::enzyme::distributed {

// The value a local program works on, as it is reshaped and transposed. A
// reshape or transpose that would do nothing emits no op, and a reshape of an
// unused reshape replaces it.
//
// A transpose composes with the transpose the tile was last reshaped from when:
// - the reshapes since then bring it back to that transpose's result shape;
// - nothing reads the earlier transpose or those reshapes.
// The earlier ops are erased, and a composite identity emits nothing. The
// earlier transpose is read off the IR, so a tile continues one that another
// tile or another emission in the same block left behind; this is how glue
// before a term folds into the term's own input transposes.
//
// Callers must not keep an unread intermediate value (in an IRMapping, say)
// that they mean to read later, since a later transpose may erase it.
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
  void transpose(ArrayRef<int64_t> permutation);

private:
  OpBuilder &builder;
  Location loc;
  Value value;
};

// Whether transposing `shape` by `permutation` moves only extent-1
// dimensions, which keeps the row-major order of the elements: such a
// transpose is a reshape.
bool movesOnlyUnitDimensions(ArrayRef<int64_t> shape,
                             ArrayRef<int64_t> permutation);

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

// Whether `tensor`'s local tile is in natural order (getNaturalLocalOrder):
// one local dimension per dimension, its unheld digits in digit order.
inline bool inNaturalOrder(const TensorAssignment &tensor) {
  return tensor.localOrder == getNaturalLocalOrder(tensor.dims, tensor.layout);
}

// `tensor` with each local digit as its own local dimension, in local order:
// the tile a local program reshapes to one dimension per digit.
TensorAssignment withDigitPerLocalDimension(const TensorAssignment &tensor);

// The shape of `tensor`'s tile with one dimension per local digit.
SmallVector<int64_t> getLocalDigitShape(const TensorAssignment &tensor);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_GRAMMARKINDS_LOCALTILE_H
