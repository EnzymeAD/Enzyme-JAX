#include "src/enzyme_ad/jax/Passes/Distributed/LowerFftToDot.h"

#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/MathExtras.h"

#include <cmath>
#include <limits>
#include <optional>

// Lowers every stablehlo.fft to real dot_generals against constant DFT
// matrices, for backends without an FFT or complex types (Trainium). It runs
// on the device-local program after partitioning, so it needs no sharding
// logic.
//
// - A multi-dimensional FFT is one 1-D transform per transformed dimension.
//   RFFT transforms its real last dimension first; IRFFT transforms it last.
// - A 1-D transform of length at most `block-size` is one dense stage: one
//   dot_general per (input half, matrix) pair, every other dimension free.
//   Above, it is four-step Cooley-Tukey with N = N1 * N2, N1 at most the block
//   size, recursing on N2.
// - Complex values are (real, imaginary) pairs inside the pass: a real input
//   takes 2 matmuls per stage, a complex one 4. The result is wrapped back in
//   stablehlo.complex, so a consumer reading only one half lets the other die.
// - Matrices and twiddles are host constants from the exact integer k*n mod N,
//   computed in f64 and rounded to the element type. The inverse conjugates
//   them and folds 1/N into its last stage.

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_LOWERFFTTODOTPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

// A complex tensor as two real ones. `imaginary` is null for a real tensor.
struct RealPair {
  Value real;
  Value imaginary;
};

int64_t largestPrimeFactor(int64_t value) {
  int64_t largest = 1;
  for (int64_t factor = 2; factor * factor <= value; ++factor) {
    while (value % factor == 0) {
      largest = factor;
      value /= factor;
    }
  }
  return value > 1 ? value : largest;
}

// cos and sin of the angle 2*pi*product/length. The angle is reduced exactly,
// in integers, to a quarter turn q plus an angle of at most an eighth turn, so
// that multiples of a quarter turn are exact and the libm call sees a small
// argument.
std::pair<double, double> unitRoot(int64_t product, int64_t length) {
  int64_t scaled = 4 * (product % length);
  int64_t quarterTurns = scaled / length;
  int64_t remainder = scaled % length;
  bool mirrored = 2 * remainder > length;
  double angle =
      llvm::numbers::pi / 2 *
      static_cast<double>(mirrored ? length - remainder : remainder) /
      static_cast<double>(length);
  double cosine = std::cos(angle);
  double sine = std::sin(angle);
  if (mirrored)
    std::swap(cosine, sine);
  switch (quarterTurns) {
  case 0:
    return {cosine, sine};
  case 1:
    return {-sine, cosine};
  case 2:
    return {-cosine, -sine};
  case 3:
    return {sine, -cosine};
  }
  llvm_unreachable("a reduced angle is under four quarter turns");
}

RankedTensorType withDimension(Value value, int64_t dimension, int64_t size) {
  auto type = cast<RankedTensorType>(value.getType());
  SmallVector<int64_t> shape(type.getShape());
  shape[dimension] = size;
  return RankedTensorType::get(shape, type.getElementType());
}

// Erases `value`'s producer and, transitively, every producer left without a
// use. Used for the imaginary half of an IRFFT's last transform, which
// nothing reads.
void eraseDeadChain(Value value) {
  llvm::SetVector<Operation *> worklist;
  if (Operation *op = value.getDefiningOp())
    worklist.insert(op);
  while (!worklist.empty()) {
    Operation *op = worklist.pop_back_val();
    if (!isOpTriviallyDead(op))
      continue;
    for (Value operand : op->getOperands())
      if (Operation *producer = operand.getDefiningOp())
        worklist.insert(producer);
    op->erase();
  }
}

// Builds the real ops for one stablehlo.fft. Every stage is emitted at the
// builder's insertion point, before the fft.
class FftLowering {
public:
  FftLowering(OpBuilder &builder, Location loc, FloatType elementType,
              int64_t blockSize, FftSplitPolicy split)
      : builder(builder), loc(loc), elementType(elementType),
        blockSize(blockSize), split(split) {}

  // The DFT of `x` along `dimension`, of the given length. Only the first
  // `outputs` frequencies are kept (RFFT keeps length/2 + 1). Every product
  // is multiplied by `scale` once, in the last dense stage.
  RealPair transform(RealPair x, int64_t dimension, int64_t length,
                     bool inverse, int64_t outputs, double scale) {
    if (length <= blockSize)
      return denseStage(x, dimension, length, inverse, outputs, scale,
                        /*hermitianInput=*/false);
    RealPair full = fourStep(x, dimension, length, inverse, scale);
    if (outputs == length)
      return full;
    return {sliceDimension(full.real, dimension, /*start=*/0, outputs),
            sliceDimension(full.imaginary, dimension, /*start=*/0, outputs)};
  }

  // The real inverse DFT along `dimension` of a half spectrum
  // (length/2 + 1 frequencies), with 1/length folded in.
  Value inverseReal(RealPair x, int64_t dimension, int64_t length) {
    double scale = 1.0 / static_cast<double>(length);
    if (length <= blockSize)
      return denseStage(x, dimension, length, /*inverse=*/true, length, scale,
                        /*hermitianInput=*/true)
          .real;
    RealPair full = hermitianExtension(x, dimension, length);
    RealPair result =
        transform(full, dimension, length, /*inverse=*/true, length, scale);
    eraseDeadChain(result.imaginary);
    return result.real;
  }

private:
  // The first (dense) length N1 of a four-step split of `length`, by the
  // split option.
  int64_t chooseFirstLength(int64_t length) {
    int64_t best = 0;
    if (split == FftSplitPolicy::LargestFirst) {
      for (int64_t divisor = 2; divisor <= blockSize; ++divisor)
        if (length % divisor == 0)
          best = divisor;
      assert(best != 0 && "every prime factor is at most the block size");
      return best;
    }
    int64_t levels = minimumLevels(length);
    double root = std::pow(static_cast<double>(length), 1.0 / levels);
    for (int64_t divisor = 2; divisor <= blockSize; ++divisor) {
      if (length % divisor != 0 ||
          minimumLevels(length / divisor) != levels - 1)
        continue;
      if (best == 0 || std::abs(divisor - root) <=
                           std::abs(static_cast<double>(best) - root))
        best = divisor;
    }
    assert(best != 0 && "every prime factor is at most the block size");
    return best;
  }

  // The fewest dense stages a length needs; every prime factor of it is at
  // most the block size.
  int64_t minimumLevels(int64_t length) {
    if (length <= blockSize)
      return 1;
    auto found = levelsCache.find(length);
    if (found != levelsCache.end())
      return found->second;
    int64_t fewest = std::numeric_limits<int64_t>::max();
    for (int64_t divisor = 2; divisor <= blockSize; ++divisor)
      if (length % divisor == 0)
        fewest = std::min(fewest, 1 + minimumLevels(length / divisor));
    levelsCache[length] = fewest;
    return fewest;
  }

  // Four-step Cooley-Tukey along `dimension`, with N = N1 * N2 (N1 the first
  // length, N2 the second), n = n1 * N2 + n2 and k = k1 + N1 * k2:
  //   X[k1 + N1 k2] = sum_n2 w_N2^(n2 k2) w_N^(n2 k1) sum_n1 w_N1^(n1 k1) x[n]
  // The n1 transform is dense, the n2 one recursive.
  RealPair fourStep(RealPair x, int64_t dimension, int64_t length, bool inverse,
                    double scale) {
    int64_t firstLength = chooseFirstLength(length);
    int64_t secondLength = length / firstLength;
    auto type = cast<RankedTensorType>(x.real.getType());
    SmallVector<int64_t> splitShape(type.getShape());
    splitShape[dimension] = secondLength;
    splitShape.insert(splitShape.begin() + dimension, firstLength);
    auto splitType = RankedTensorType::get(splitShape, elementType);

    RealPair rows = {reshape(x.real, splitType),
                     x.imaginary ? reshape(x.imaginary, splitType) : Value()};
    RealPair firstStage =
        denseStage(rows, dimension, firstLength, inverse, firstLength,
                   /*scale=*/1.0, /*hermitianInput=*/false);
    RealPair twiddled = multiplyTwiddles(firstStage, dimension, firstLength,
                                         secondLength, length, inverse);
    RealPair secondStage = transform(twiddled, dimension + 1, secondLength,
                                     inverse, secondLength, scale);
    return {joinFrequencies(secondStage.real, dimension),
            joinFrequencies(secondStage.imaginary, dimension)};
  }

  // A dense DFT stage: `x` (whose `dimension` has `inputs` entries) times the
  // [inputs x outputs] matrices C + iS, where C[n][k] = cos(2 pi n k / length)
  // and S[n][k] = -sin(2 pi n k / length) forward, +sin inverse, both times
  // `scale`.
  //
  // With `hermitianInput`, `x` holds frequencies 0..length/2 of a Hermitian
  // spectrum and only the real result is built: each frequency other than 0
  // and length/2 stands for itself and its conjugate, so it counts twice.
  RealPair denseStage(RealPair x, int64_t dimension, int64_t length,
                      bool inverse, int64_t outputs, double scale,
                      bool hermitianInput) {
    int64_t inputs =
        cast<RankedTensorType>(x.real.getType()).getDimSize(dimension);
    double sign = inverse ? 1.0 : -1.0;
    SmallVector<double> cosines, sines;
    cosines.reserve(inputs * outputs);
    sines.reserve(inputs * outputs);
    for (int64_t n = 0; n < inputs; ++n) {
      double factor = scale;
      if (hermitianInput && n != 0 && 2 * n != length)
        factor *= 2.0;
      for (int64_t k = 0; k < outputs; ++k) {
        auto [cosine, sine] = unitRoot(n * k, length);
        cosines.push_back(factor * cosine);
        sines.push_back(factor * sign * sine);
      }
    }
    Value cosineMatrix = constant({inputs, outputs}, cosines);
    Value sineMatrix = constant({inputs, outputs}, sines);

    Value realByCosine = contract(x.real, dimension, cosineMatrix);
    if (!x.imaginary) {
      Value realBySine = contract(x.real, dimension, sineMatrix);
      return {realByCosine, realBySine};
    }
    Value imaginaryBySine = contract(x.imaginary, dimension, sineMatrix);
    Value real = stablehlo::SubtractOp::create(builder, loc, realByCosine,
                                               imaginaryBySine);
    if (hermitianInput)
      return {real, Value()};
    Value realBySine = contract(x.real, dimension, sineMatrix);
    Value imaginaryByCosine = contract(x.imaginary, dimension, cosineMatrix);
    Value imaginary =
        stablehlo::AddOp::create(builder, loc, realBySine, imaginaryByCosine);
    return {real, imaginary};
  }

  // `x` (with frequency k1 at `dimension` and time n2 at `dimension` + 1)
  // times w_length^(k1 n2), conjugated for the inverse.
  RealPair multiplyTwiddles(RealPair x, int64_t dimension, int64_t firstLength,
                            int64_t secondLength, int64_t length,
                            bool inverse) {
    double sign = inverse ? 1.0 : -1.0;
    SmallVector<double> cosines, sines;
    cosines.reserve(firstLength * secondLength);
    sines.reserve(firstLength * secondLength);
    for (int64_t k1 = 0; k1 < firstLength; ++k1) {
      for (int64_t n2 = 0; n2 < secondLength; ++n2) {
        auto [cosine, sine] = unitRoot(k1 * n2, length);
        cosines.push_back(cosine);
        sines.push_back(sign * sine);
      }
    }
    auto type = cast<RankedTensorType>(x.real.getType());
    Value cosine = broadcast(constant({firstLength, secondLength}, cosines),
                             type, dimension);
    Value sine = broadcast(constant({firstLength, secondLength}, sines), type,
                           dimension);

    Value realByCosine = stablehlo::MulOp::create(builder, loc, x.real, cosine);
    Value imaginaryBySine =
        stablehlo::MulOp::create(builder, loc, x.imaginary, sine);
    Value realBySine = stablehlo::MulOp::create(builder, loc, x.real, sine);
    Value imaginaryByCosine =
        stablehlo::MulOp::create(builder, loc, x.imaginary, cosine);
    Value real = stablehlo::SubtractOp::create(builder, loc, realByCosine,
                                               imaginaryBySine);
    Value imaginary =
        stablehlo::AddOp::create(builder, loc, realBySine, imaginaryByCosine);
    return {real, imaginary};
  }

  // Frequencies 0..length/2 extended to the full spectrum: X[k] for
  // k > length/2 is conj(X[length - k]).
  RealPair hermitianExtension(RealPair x, int64_t dimension, int64_t length) {
    int64_t mirrored = length - (length / 2 + 1);
    auto mirror = [&](Value half) -> Value {
      Value source = sliceDimension(half, dimension, 1, mirrored + 1);
      return stablehlo::ReverseOp::create(builder, loc, source,
                                          ArrayRef<int64_t>{dimension});
    };
    Value mirroredReal = mirror(x.real);
    Value mirroredImaginaryPositive = mirror(x.imaginary);
    Value mirroredImaginary =
        stablehlo::NegOp::create(builder, loc, mirroredImaginaryPositive);
    Value real = stablehlo::ConcatenateOp::create(
        builder, loc, ValueRange{x.real, mirroredReal}, dimension);
    Value imaginary = stablehlo::ConcatenateOp::create(
        builder, loc, ValueRange{x.imaginary, mirroredImaginary}, dimension);
    return {real, imaginary};
  }

  // `value` contracted along `dimension` with the first dimension of
  // `matrix`; the matrix's second dimension takes `dimension`'s place.
  Value contract(Value value, int64_t dimension, Value matrix) {
    auto type = cast<RankedTensorType>(value.getType());
    int64_t rank = type.getRank();
    int64_t outputs = cast<RankedTensorType>(matrix.getType()).getDimSize(1);
    SmallVector<int64_t> productShape;
    for (int64_t index = 0; index < rank; ++index)
      if (index != dimension)
        productShape.push_back(type.getDimSize(index));
    productShape.push_back(outputs);

    auto dimensions = stablehlo::DotDimensionNumbersAttr::get(
        builder.getContext(), /*lhsBatchingDimensions=*/{},
        /*rhsBatchingDimensions=*/{}, /*lhsContractingDimensions=*/{dimension},
        /*rhsContractingDimensions=*/{0});
    Value product = stablehlo::DotGeneralOp::create(
        builder, loc, RankedTensorType::get(productShape, elementType), value,
        matrix, dimensions, /*precision_config=*/nullptr,
        /*algorithm=*/nullptr);
    if (dimension == rank - 1)
      return product;

    SmallVector<int64_t> permutation;
    for (int64_t index = 0; index < dimension; ++index)
      permutation.push_back(index);
    permutation.push_back(rank - 1);
    for (int64_t index = dimension; index < rank - 1; ++index)
      permutation.push_back(index);
    return stablehlo::TransposeOp::create(
        builder, loc, withDimension(value, dimension, outputs), product,
        permutation);
  }

  // [.., k1, k2, ..] at `dimension` to [.., k1 + N1 * k2, ..].
  Value joinFrequencies(Value value, int64_t dimension) {
    auto type = cast<RankedTensorType>(value.getType());
    int64_t rank = type.getRank();
    SmallVector<int64_t> permutation;
    for (int64_t index = 0; index < rank; ++index)
      permutation.push_back(index);
    std::swap(permutation[dimension], permutation[dimension + 1]);
    SmallVector<int64_t> swappedShape(type.getShape());
    std::swap(swappedShape[dimension], swappedShape[dimension + 1]);
    Value swapped = stablehlo::TransposeOp::create(
        builder, loc, RankedTensorType::get(swappedShape, elementType), value,
        permutation);

    SmallVector<int64_t> joinedShape(swappedShape);
    joinedShape[dimension] *= joinedShape[dimension + 1];
    joinedShape.erase(joinedShape.begin() + dimension + 1);
    return reshape(swapped, RankedTensorType::get(joinedShape, elementType));
  }

  // Entries [start, limit) of `value` along `dimension`.
  Value sliceDimension(Value value, int64_t dimension, int64_t start,
                       int64_t limit) {
    auto type = cast<RankedTensorType>(value.getType());
    SmallVector<int64_t> starts(type.getRank(), 0);
    SmallVector<int64_t> limits(type.getShape());
    SmallVector<int64_t> strides(type.getRank(), 1);
    starts[dimension] = start;
    limits[dimension] = limit;
    return stablehlo::SliceOp::create(builder, loc, value, starts, limits,
                                      strides);
  }

  Value reshape(Value value, RankedTensorType type) {
    return stablehlo::ReshapeOp::create(builder, loc, type, value);
  }

  // `matrix` (first length by second length) broadcast to `type` at
  // `dimension` and `dimension` + 1.
  Value broadcast(Value matrix, RankedTensorType type, int64_t dimension) {
    return stablehlo::BroadcastInDimOp::create(
        builder, loc, type, matrix,
        builder.getDenseI64ArrayAttr({dimension, dimension + 1}));
  }

  Value constant(ArrayRef<int64_t> shape, ArrayRef<double> values) {
    auto type = RankedTensorType::get(shape, elementType);
    DenseElementsAttr attribute;
    if (elementType.isF64()) {
      attribute = DenseElementsAttr::get(type, values);
    } else {
      assert(elementType.isF32() && "fft element types are f32 or f64");
      SmallVector<float> rounded(values.begin(), values.end());
      attribute = DenseElementsAttr::get(type, ArrayRef<float>(rounded));
    }
    return stablehlo::ConstantOp::create(builder, loc, attribute);
  }

  OpBuilder &builder;
  Location loc;
  FloatType elementType;
  int64_t blockSize;
  FftSplitPolicy split;
  llvm::DenseMap<int64_t, int64_t> levelsCache;
};

FloatType realElementType(stablehlo::FftOp fft) {
  Type element =
      cast<RankedTensorType>(fft.getOperand().getType()).getElementType();
  if (auto complex = dyn_cast<ComplexType>(element))
    element = complex.getElementType();
  return cast<FloatType>(element);
}

// Replaces `fft` with its real-valued lowering, transforming dimensions in the
// order the file header describes.
void lowerFft(stablehlo::FftOp fft, int64_t blockSize, FftSplitPolicy split) {
  OpBuilder builder(fft);
  Location loc = fft.getLoc();
  FftLowering lowering(builder, loc, realElementType(fft), blockSize, split);
  stablehlo::FftType fftType = fft.getFftType();
  ArrayRef<int64_t> lengths = fft.getFftLength();
  int64_t rank = cast<RankedTensorType>(fft.getType()).getRank();
  int64_t firstTransformed = rank - static_cast<int64_t>(lengths.size());
  int64_t last = rank - 1;
  Value operand = fft.getOperand();

  RealPair x;
  if (fftType == stablehlo::FftType::RFFT) {
    x = {operand, Value()};
  } else {
    Value real = stablehlo::RealOp::create(builder, loc, operand);
    Value imaginary = stablehlo::ImagOp::create(builder, loc, operand);
    x = {real, imaginary};
  }

  auto transformRange = [&](int64_t begin, int64_t end, bool inverse) {
    for (int64_t dimension = begin; dimension < end; ++dimension) {
      int64_t length = lengths[dimension - firstTransformed];
      double scale = inverse ? 1.0 / static_cast<double>(length) : 1.0;
      x = lowering.transform(x, dimension, length, inverse, length, scale);
    }
  };

  Value result;
  switch (fftType) {
  case stablehlo::FftType::FFT:
  case stablehlo::FftType::IFFT: {
    transformRange(firstTransformed, rank, fftType == stablehlo::FftType::IFFT);
    result = stablehlo::ComplexOp::create(builder, loc, x.real, x.imaginary);
    break;
  }
  case stablehlo::FftType::RFFT: {
    int64_t length = lengths.back();
    x = lowering.transform(x, last, length, /*inverse=*/false, length / 2 + 1,
                           /*scale=*/1.0);
    transformRange(firstTransformed, last, /*inverse=*/false);
    result = stablehlo::ComplexOp::create(builder, loc, x.real, x.imaginary);
    break;
  }
  case stablehlo::FftType::IRFFT: {
    transformRange(firstTransformed, last, /*inverse=*/true);
    result = lowering.inverseReal(x, last, lengths.back());
    break;
  }
  }
  fft.replaceAllUsesWith(result);
  fft.erase();
}

// Emits an error on `fft` and fails when the lowering cannot take it. The
// verifier already ties RFFT and IRFFT operand dimensions to fft_length, but
// not FFT and IFFT ones, and allows a zero length.
LogicalResult checkFft(stablehlo::FftOp fft, int64_t blockSize) {
  auto type = cast<RankedTensorType>(fft.getOperand().getType());
  if (!type.hasStaticShape())
    return fft.emitError()
           << "fft with a dynamic shape: the matmuls need static shapes";
  Type element = type.getElementType();
  if (auto complex = dyn_cast<ComplexType>(element))
    element = complex.getElementType();
  if (!element.isF32() && !element.isF64())
    return fft.emitError() << "fft over " << element
                           << ": the constants are built in f32 or f64 only";

  ArrayRef<int64_t> lengths = fft.getFftLength();
  ArrayRef<int64_t> transformed =
      type.getShape().take_back(static_cast<int64_t>(lengths.size()));
  stablehlo::FftType fftType = fft.getFftType();
  bool complexToComplex =
      fftType == stablehlo::FftType::FFT || fftType == stablehlo::FftType::IFFT;
  if (complexToComplex && transformed != lengths)
    return fft.emitError() << "fft operand dimensions [" << transformed
                           << "] differ from fft_length [" << lengths << "]";
  for (int64_t length : lengths) {
    if (length < 1)
      return fft.emitError()
             << "fft length " << length << " has no points to transform";
    int64_t prime = largestPrimeFactor(length);
    if (prime > blockSize)
      return fft.emitError()
             << "fft length " << length << " has the prime factor " << prime
             << ", above the block size " << blockSize
             << "; it needs Bluestein or Rader, which are not implemented";
  }
  return success();
}

struct LowerFftToDotPass
    : public impl::LowerFftToDotPassBase<LowerFftToDotPass> {
  using LowerFftToDotPassBase::LowerFftToDotPassBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    std::optional<FftSplitPolicy> splitPolicy =
        llvm::StringSwitch<std::optional<FftSplitPolicy>>(split)
            .Case("largest-first", FftSplitPolicy::LargestFirst)
            .Case("balanced", FftSplitPolicy::Balanced)
            .Default(std::nullopt);
    if (!splitPolicy) {
      emitError(module.getLoc())
          << "unknown split '" << split << "' (known: largest-first, balanced)";
      return signalPassFailure();
    }
    if (blockSize < 1) {
      // The option object does not stream as a number.
      emitError(module.getLoc()) << "block-size must be at least 1, got "
                                 << static_cast<int64_t>(blockSize);
      return signalPassFailure();
    }

    // lowerFftsToDot checks every fft in the module before rewriting any, so
    // a failing module is left whole.
    if (failed(lowerFftsToDot(module, blockSize, *splitPolicy)))
      return signalPassFailure();
  }
};

} // namespace

LogicalResult checkFftsLowerable(Operation *root, int64_t blockSize) {
  bool supported = true;
  root->walk([&](stablehlo::FftOp fft) {
    supported &= succeeded(checkFft(fft, blockSize));
  });
  return success(supported);
}

LogicalResult lowerFftsToDot(Operation *root, int64_t blockSize,
                             FftSplitPolicy split) {
  assert(blockSize >= 1 && "a dense stage holds at least one point");
  if (failed(checkFftsLowerable(root, blockSize)))
    return failure();
  SmallVector<stablehlo::FftOp> ffts;
  root->walk([&](stablehlo::FftOp fft) { ffts.push_back(fft); });
  for (stablehlo::FftOp fft : ffts)
    lowerFft(fft, blockSize, split);
  return success();
}

} // namespace mlir::enzyme::distributed
