#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"

#include <numeric>

namespace mlir::enzyme::distributed {

namespace {

// The block decomposition of a multi-dimensional DFT (Cooley-Tukey).
//
// Each transformed dimension d of extent N_d = A_d · B_d splits its input
// index j = j_top · B_d + j_bot and its output index k = k_top · A_d + k_bot.
// The DFT is then
//   - block 1: a DFT over every j_top (extent A_d) to k_bot, j_bot as batch;
//   - a twiddle w_{N_d}^(j_bot · k_bot) per dimension split strictly inside;
//   - a relayout onto fresh axes;
//   - block 2: a DFT over every j_bot (extent B_d) to k_top, k_bot as batch.
// A dimension with A_d = N_d is transformed whole in block 1, and with
// A_d = 1 whole in block 2, so separating whole dimensions, 1-D Cooley-Tukey
// and vector-radix splits are all choices of this rule.
//
// The relayout is the rule's declared break: without it, the tensor between
// the blocks would need block 1's outputs and block 2's inputs both local.

// The digits of each transformed dimension, as the term's factors major-first,
// in the order the dimensions pair up.
struct DftDimensions {
  SmallVector<SmallVector<AxisFactor>> inputs;
  SmallVector<SmallVector<AxisFactor>> outputs;
  SmallVector<int64_t> extents;
};

// Rules see key instances, whose batch is peeled, so every dimension is
// transformed.
DftDimensions getDftDimensions(GrammarTermOp term) {
  OperatorAxesAttr roles = term.getRoles();
  SmallVector<SmallVector<Value>> axisFactors = term.getOperatorAxisFactors();
  auto factorsOf = [&](sdy::DimMappingAttr dim) {
    SmallVector<AxisFactor> factors;
    for (int64_t axis : dim.getFactorIndices())
      for (Value factor : axisFactors[axis])
        factors.push_back(cast<AxisFactor>(factor));
    return factors;
  };
  DftDimensions dimensions;
  for (auto [index, dim] :
       llvm::enumerate(roles.getMappings(false)[0].getDimMappings())) {
    dimensions.inputs.push_back(factorsOf(dim));
    dimensions.extents.push_back(
        roles.getDimExtent(/*isResult=*/false, 0, index));
  }
  for (sdy::DimMappingAttr dim : roles.getMappings(true)[0].getDimMappings())
    dimensions.outputs.push_back(factorsOf(dim));
  assert(dimensions.inputs.size() == dimensions.outputs.size() &&
         "a key's dft has only transformed dimensions, paired");
  return dimensions;
}

// Where the major `top` extent of the digit string `extents` (major-first)
// ends: the number of whole digits above the cut, and how much of the next
// digit lies above it (1 when the cut is at a digit border). None when the
// cut would split a digit at an extent that doesn't divide it.
std::optional<std::pair<size_t, int64_t>> findCut(ArrayRef<int64_t> extents,
                                                  int64_t top) {
  int64_t above = 1;
  for (auto [index, extent] : llvm::enumerate(extents)) {
    if (above == top)
      return std::make_pair(index, int64_t(1));
    if (top % above != 0)
      return std::nullopt;
    int64_t part = top / above;
    if (part < extent)
      return extent % part == 0 ? std::optional(std::make_pair(index, part))
                                : std::nullopt;
    above *= extent;
  }
  return above == top
             ? std::optional(std::make_pair(extents.size(), int64_t(1)))
             : std::nullopt;
}

SmallVector<int64_t> extentsOf(ArrayRef<AxisFactor> factors) {
  return llvm::map_to_vector(
      factors, [](AxisFactor factor) { return axis::getFactorExtent(factor); });
}

// `factors` cut into the major digits of extent `top` and the rest. The cut
// must exist (findCut).
std::pair<SmallVector<AxisFactor>, SmallVector<AxisFactor>>
cutFactors(DerivationBuilder &builder, ArrayRef<AxisFactor> factors,
           int64_t top) {
  auto [index, part] = *findCut(extentsOf(factors), top);
  SmallVector<AxisFactor> major(factors.take_front(index));
  SmallVector<AxisFactor> minor;
  if (part != 1) {
    AxisFactor cut = factors[index];
    SmallVector<AxisFactor> pieces =
        builder.split(cut, {part, axis::getFactorExtent(cut) / part});
    major.push_back(pieces[0]);
    minor.push_back(pieces[1]);
    ++index;
  }
  llvm::append_range(minor, factors.drop_front(index));
  return {major, minor};
}

// Above this many choices on one key, the block rule warns.
constexpr size_t kManyBlockChoices = 64;

// Every split A_d of each dimension both its input and output digits can be
// cut at (the input at A_d, the output at B_d = N_d / A_d), except the two
// that leave a block empty. Most balanced blocks first, then fewer dimensions
// split inside, then by A_d in dimension order.
SmallVector<Attribute> blockSplits(GrammarTermOp term) {
  DftDimensions dimensions = getDftDimensions(term);
  SmallVector<SmallVector<int64_t>> perDimension;
  for (auto [input, output, extent] : llvm::zip_equal(
           dimensions.inputs, dimensions.outputs, dimensions.extents)) {
    SmallVector<int64_t> inputExtents = extentsOf(input);
    SmallVector<int64_t> outputExtents = extentsOf(output);
    SmallVector<int64_t> divisors;
    for (int64_t divisor = 1; divisor * divisor <= extent; ++divisor)
      if (extent % divisor == 0)
        divisors.append({divisor, extent / divisor});
    llvm::sort(divisors);
    divisors.erase(llvm::unique(divisors), divisors.end());
    SmallVector<int64_t> &tops = perDimension.emplace_back();
    for (int64_t top : divisors)
      if (findCut(inputExtents, top) && findCut(outputExtents, extent / top))
        tops.push_back(top);
  }

  SmallVector<SmallVector<int64_t>> splits = {{}};
  for (ArrayRef<int64_t> tops : perDimension) {
    SmallVector<SmallVector<int64_t>> extended;
    for (ArrayRef<int64_t> prefix : splits)
      for (int64_t top : tops) {
        SmallVector<int64_t> &split = extended.emplace_back(prefix);
        split.push_back(top);
      }
    splits = std::move(extended);
  }
  ArrayRef<int64_t> extents = dimensions.extents;
  llvm::erase_if(splits, [&](ArrayRef<int64_t> split) {
    return llvm::all_of(split, [](int64_t top) { return top == 1; }) ||
           llvm::equal(split, extents);
  });

  struct Ranked {
    SmallVector<int64_t> split;
    // The larger block's extent over the smaller's, as a fraction.
    uint64_t larger, smaller;
    int64_t numInside;
  };
  SmallVector<Ranked> ranked;
  for (SmallVector<int64_t> &split : splits) {
    uint64_t top = 1, bottom = 1;
    int64_t numInside = 0;
    for (auto [splitTop, extent] : llvm::zip_equal(split, extents)) {
      top *= splitTop;
      bottom *= extent / splitTop;
      numInside += splitTop != 1 && splitTop != extent;
    }
    ranked.push_back({std::move(split), std::max(top, bottom),
                      std::min(top, bottom), numInside});
  }
  llvm::stable_sort(ranked, [](const Ranked &lhs, const Ranked &rhs) {
    uint64_t lhsBalance = lhs.larger * rhs.smaller;
    uint64_t rhsBalance = rhs.larger * lhs.smaller;
    if (lhsBalance != rhsBalance)
      return lhsBalance < rhsBalance;
    if (lhs.numInside != rhs.numInside)
      return lhs.numInside < rhs.numInside;
    return lhs.split < rhs.split;
  });

  // Every combination of per-dimension splits is a choice, so high-rank dfts
  // have very many; say so rather than expanding them silently.
  if (ranked.size() > kManyBlockChoices) {
    InFlightDiagnostic warning = term.emitWarning();
    warning << "the dft block rule has " << ranked.size()
            << " choices on dimensions of extents [";
    llvm::interleaveComma(extents, warning);
    warning << "]";
  }

  MLIRContext *context = term.getContext();
  return llvm::map_to_vector(ranked, [&](const Ranked &candidate) {
    return Attribute(DenseI64ArrayAttr::get(context, candidate.split));
  });
}

// Collects the operator axes of a one-input, one-output term whose every
// logical dimension is a single axis, and builds the term. The i-th input
// dimension pairs with the i-th output dimension.
class TermAxes {
public:
  // `input` as the next input dimension, and `output` as the output dimension
  // at the same position.
  void addPair(OperatorAxis input, OperatorAxis output) {
    inputDims.push_back(add(input));
    outputDims.push_back(add(output));
  }
  // `axis` as the next dimension on both the input and the output.
  void addCarried(OperatorAxis axis) {
    int64_t index = add(axis);
    inputDims.push_back(index);
    outputDims.push_back(index);
  }

  DerivationTensor build(DerivationBuilder &builder, StringRef kind,
                         Value input, DictionaryAttr params,
                         Type elementType) const {
    SmallVector<int64_t> extents =
        llvm::map_to_vector(axes, [](OperatorAxis axis) {
          return static_cast<int64_t>(axis.getType().getExtent());
        });
    auto dimsOf = [](ArrayRef<int64_t> indices) {
      return llvm::map_to_vector(
          indices, [](int64_t index) { return SmallVector<int64_t>{index}; });
    };
    OperatorAxesAttr roles = OperatorAxesAttr::get(
        input.getContext(), extents, {dimsOf(inputDims)}, {dimsOf(outputDims)});
    return builder.term(kind, {input}, axes, roles, params, {elementType})[0];
  }

private:
  int64_t add(OperatorAxis axis) {
    axes.push_back(axis);
    return axes.size() - 1;
  }

  SmallVector<OperatorAxis> axes;
  SmallVector<int64_t> inputDims, outputDims;
};

SmallVector<DerivationTensor> applyBlock(DerivationBuilder &builder,
                                         GrammarTermOp term, Attribute choice) {
  DftDimensions dimensions = getDftDimensions(term);
  ArrayRef<int64_t> tops = cast<DenseI64ArrayAttr>(choice).asArrayRef();
  DictionaryAttr params = term.getParams().value_or(nullptr);
  Type elementType = term.getTensor(/*isOutput=*/true, 0)
                         .getTensor()
                         .getType()
                         .getElementType();

  struct Dimension {
    int64_t top, bottom;
    SmallVector<AxisFactor> inputTop, inputBottom, outputTop, outputBottom;
    // Block 1's output, then block 2's input.
    std::optional<AxisFactor> middle, fresh;

    // Block 1 transforms the top digits when there are any; block 2 the
    // bottom ones, and a dimension of extent 1, so that its output factor is
    // the one block 2 writes.
    bool inBlock2() const { return top == 1 || bottom != 1; }
  };
  std::vector<Dimension> split;
  for (auto [input, output, extent, top] : llvm::zip_equal(
           dimensions.inputs, dimensions.outputs, dimensions.extents, tops)) {
    Dimension &dimension = split.emplace_back();
    dimension.top = top;
    dimension.bottom = extent / top;
    std::tie(dimension.inputTop, dimension.inputBottom) =
        cutFactors(builder, input, top);
    std::tie(dimension.outputTop, dimension.outputBottom) =
        cutFactors(builder, output, dimension.bottom);
  }

  // Block 1: j_top to k_bot, through a fresh axis the relayout moves.
  TermAxes block1;
  for (Dimension &dimension : split) {
    if (dimension.top == 1)
      continue;
    dimension.middle = builder.newAxis(dimension.top);
    OperatorAxis input = builder.product(dimension.inputTop);
    OperatorAxis output = builder.product({*dimension.middle});
    block1.addPair(input, output);
  }
  Value tensor =
      block1.build(builder, "dft", term.getInputs()[0], params, elementType);

  // Twiddles on the dimensions split inside.
  for (Dimension &dimension : split) {
    if (dimension.top == 1 || dimension.bottom == 1)
      continue;
    TermAxes twiddle;
    OperatorAxis middle = builder.product({*dimension.middle});
    twiddle.addCarried(middle);
    OperatorAxis bottom = builder.product(dimension.inputBottom);
    twiddle.addCarried(bottom);
    tensor = twiddle.build(builder, "twiddle", tensor, params, elementType);
  }

  // The relayout: block 1's outputs onto k_bot, and j_bot onto fresh axes.
  TermAxes relayout;
  for (Dimension &dimension : split) {
    if (dimension.top != 1) {
      OperatorAxis input = builder.product({*dimension.middle});
      OperatorAxis output = builder.product(dimension.outputBottom);
      relayout.addPair(input, output);
    }
    if (dimension.inBlock2()) {
      dimension.fresh = builder.newAxis(dimension.bottom);
      OperatorAxis input = builder.product(dimension.inputBottom);
      OperatorAxis output = builder.product({*dimension.fresh});
      relayout.addPair(input, output);
    }
  }
  tensor = relayout.build(builder, "relayout", tensor,
                          /*params=*/nullptr, elementType);

  // Block 2: the fresh j_bot to k_top, writing the key's output.
  TermAxes block2;
  for (Dimension &dimension : split) {
    if (!dimension.inBlock2())
      continue;
    OperatorAxis input = builder.product({*dimension.fresh});
    OperatorAxis output = builder.product(dimension.outputTop);
    block2.addPair(input, output);
  }
  return {block2.build(builder, "dft", tensor, params, elementType)};
}

} // namespace

void registerDftRules(GrammarRegistry &registry) {
  registry.registerRule("dft", {"block", blockSplits, applyBlock});
}

} // namespace mlir::enzyme::distributed
