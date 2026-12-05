#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/RuleBuilding.h"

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

// A block choice's decimation level: each dimension's input cut at a_d of its
// digits from the major end has cutLevel(a_d), and level 0 when the dimension
// is transformed whole in one block (a_d is 0 or every digit). The choice
// takes its dimensions' smallest nonzero level, so a stride keeps it only
// when every dimension cut inside is cut on that stride's lattice, and a
// choice of whole dimensions is kept at every stride.
unsigned blockLevel(GrammarTermOp term, Attribute choice) {
  ArrayRef<int64_t> tops = cast<DenseI64ArrayAttr>(choice).asArrayRef();
  OperatorAxesAttr roles = term.getRoles();
  unsigned level = 0;
  for (auto [index, top] : llvm::enumerate(tops)) {
    unsigned digits = countPrimeDigits(top);
    unsigned total =
        countPrimeDigits(roles.getDimExtent(/*isResult=*/false, 0, index));
    if (digits == 0 || digits == total)
      continue;
    unsigned dimensionLevel = cutLevel(digits);
    level = level == 0 ? dimensionLevel : std::min(level, dimensionLevel);
  }
  return level;
}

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
  tensor = relayout.build(builder, kRelayoutKind, tensor,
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
  registry.registerRule("dft", {"block", blockSplits, applyBlock,
                                /*ties=*/nullptr, blockLevel});
}

} // namespace mlir::enzyme::distributed
