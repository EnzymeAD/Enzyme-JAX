#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/RuleBuilding.h"

namespace mlir::enzyme::distributed {

namespace {

// The bitonic rules on the sort family (see Sort.cpp for its roles). Each
// splits the top digit m, of extent 2, off the ordered dimension, the rest
// being n; the flip dimensions F and direction d pass through unchanged
// unless said otherwise.
//
// - b1, on sort: sort n with m as a new, last flip dimension (the two halves
//   in opposite directions), then merge_bitonic over m n. When n is empty
//   (a sort of 2) the first stage is the identity and is left out.
// - b2, on merge_bitonic: srt_swap over m with n as batch, then
//   merge_bitonic over n with m as batch.
// - b3, on a merge_bitonic of extent 2: srt_swap over it.
// - b1-break and b2-break: b1 and b2 with a relayout of the tensor between
//   their two stages, the way the dft block rule places its relayout. Without
//   them a sort's layout can't change between stages. The relayout moves the
//   digits the second stage orders onto fresh axes, so that stage reads them
//   on one side and writes the key's output digits on the other.
//
// A merge_bitonic whose every digit is local is its own base case, a local
// sort; it is not a rule, since rewriting merge_bitonic to sort would let b1
// reach the same key again.
//
// The rules apply only where m can be cut: the ordered dimension's top factor
// is 2, or an even extent whose major 2 is split off.

// The factors of a key's sort family term, and its params.
struct SortTermDims {
  // Dimension 0's factors on each side, major-first; the same factors when
  // the dimension is both-sided.
  SmallVector<AxisFactor> input, output;
  bool bothSided;
  // Each flip dimension's factors.
  SmallVector<SmallVector<AxisFactor>> flips;
  bool descending;
  Type elementType;
};

// Rules see key instances, whose batch is peeled, so the term's dimensions
// are its ordered and flip dimensions.
SortTermDims readSortTerm(GrammarTermOp term) {
  OperatorAxesAttr roles = term.getRoles();
  DictionaryAttr params = term.getParams().value_or(nullptr);
  SmallVector<SmallVector<Value>> axisFactors = term.getOperatorAxisFactors();
  auto factorsOf = [&](bool isOutput, int64_t dimension) {
    SmallVector<AxisFactor> factors;
    for (int64_t axis : roles.getMappings(isOutput)[0]
                            .getDimMappings()[dimension]
                            .getFactorIndices())
      for (Value factor : axisFactors[axis])
        factors.push_back(cast<AxisFactor>(factor));
    return factors;
  };
  int64_t flipCount = getSortFlipCount(params);
  assert(static_cast<int64_t>(
             roles.getMappings(false)[0].getDimMappings().size()) ==
             1 + flipCount &&
         "a key's sort family term has only its ordered and flip dimensions");
  SortTermDims dims;
  dims.input = factorsOf(false, 0);
  dims.output = factorsOf(true, 0);
  dims.bothSided = roles.getMappings(false)[0].getDimMappings()[0] ==
                   roles.getMappings(true)[0].getDimMappings()[0];
  for (int64_t dimension = 1; dimension <= flipCount; ++dimension)
    dims.flips.push_back(factorsOf(false, dimension));
  dims.descending = isSortDescending(params);
  dims.elementType = term.getTensor(/*isOutput=*/true, 0)
                         .getTensor()
                         .getType()
                         .getElementType();
  return dims;
}

int64_t extentOf(ArrayRef<AxisFactor> factors) {
  return llvm::product_of(extentsOf(factors));
}

// Builds the roles of a sort family term: its ordered dimension, then its
// flip dimensions, then the term.
class SortTermBuilder {
public:
  SortTermBuilder(DerivationBuilder &builder, const SortTermDims &dims)
      : builder(builder), dims(dims) {}

  // The ordered dimension, read from `input` and written to `output`; both
  // sides are one axis when `output` is `input`.
  SortTermBuilder &ordered(ArrayRef<AxisFactor> input,
                           ArrayRef<AxisFactor> output) {
    OperatorAxis inputAxis = builder.product(input);
    if (llvm::equal(input, output))
      axes.addCarried(inputAxis);
    else
      axes.addPair(inputAxis, builder.product(output));
    return *this;
  }
  // The key's flip dimensions, then `extra` as one more.
  SortTermBuilder &flips(ArrayRef<AxisFactor> extra = {}) {
    for (ArrayRef<AxisFactor> flip : dims.flips)
      axes.addCarried(builder.product(flip));
    if (!extra.empty())
      axes.addCarried(builder.product(extra));
    numFlips = dims.flips.size() + !extra.empty();
    return *this;
  }
  DerivationTensor build(StringRef kind, Value input) {
    return axes.build(
        builder, kind, input,
        getSortParams(input.getContext(), dims.descending, numFlips),
        dims.elementType);
  }

private:
  DerivationBuilder &builder;
  const SortTermDims &dims;
  TermAxes axes;
  int64_t numFlips = 0;
};

// The relayout of `tensor`'s digits `factors` onto one fresh axis, returned
// in `fresh`.
DerivationTensor relayoutOntoFresh(DerivationBuilder &builder,
                                   const SortTermDims &dims, Value tensor,
                                   ArrayRef<AxisFactor> factors,
                                   AxisFactor &fresh) {
  fresh = builder.newAxis(extentOf(factors));
  OperatorAxis input = builder.product(factors);
  OperatorAxis output = builder.product({fresh});
  TermAxes relayout;
  relayout.addPair(input, output);
  return relayout.build(builder, kRelayoutKind, tensor, /*params=*/nullptr,
                        dims.elementType);
}

// The one choice of the rules that cut m: its extent.
SmallVector<Attribute> topCutChoice(GrammarTermOp term) {
  return {IntegerAttr::get(IntegerType::get(term.getContext(), 64), 2)};
}

// Whether m can be cut off dimension 0 on both of its sides, leaving at least
// `minimumRest` of it.
bool canCutTop(const SortTermDims &dims, int64_t minimumRest) {
  return findCut(extentsOf(dims.input), 2) &&
         findCut(extentsOf(dims.output), 2) &&
         extentOf(dims.input) >= 2 * minimumRest;
}

SmallVector<DerivationTensor> applyB1(DerivationBuilder &builder,
                                      GrammarTermOp term, bool withBreak) {
  SortTermDims dims = readSortTerm(term);
  auto [top, rest] = cutFactors(builder, dims.input, 2);
  SmallVector<AxisFactor> ordered(top);
  llvm::append_range(ordered, rest);
  SmallVector<AxisFactor> output = dims.bothSided ? ordered : dims.output;

  Value tensor = term.getInputs()[0];
  if (extentOf(rest) > 1)
    tensor = SortTermBuilder(builder, dims)
                 .ordered(rest, rest)
                 .flips(top)
                 .build("sort", tensor);
  SmallVector<AxisFactor> mergeInput = ordered;
  if (withBreak) {
    AxisFactor fresh;
    tensor = relayoutOntoFresh(builder, dims, tensor, ordered, fresh);
    mergeInput = {fresh};
  }
  return {SortTermBuilder(builder, dims)
              .ordered(mergeInput, output)
              .flips()
              .build("merge_bitonic", tensor)};
}

SmallVector<DerivationTensor> applyB2(DerivationBuilder &builder,
                                      GrammarTermOp term, bool withBreak) {
  SortTermDims dims = readSortTerm(term);
  auto [inputTop, inputRest] = cutFactors(builder, dims.input, 2);
  SmallVector<AxisFactor> outputTop = inputTop, outputRest = inputRest;
  if (!dims.bothSided)
    std::tie(outputTop, outputRest) = cutFactors(builder, dims.output, 2);

  Value tensor = SortTermBuilder(builder, dims)
                     .ordered(inputTop, outputTop)
                     .flips()
                     .build("srt_swap", term.getInputs()[0]);
  SmallVector<AxisFactor> mergeInput = inputRest;
  if (withBreak) {
    AxisFactor fresh;
    tensor = relayoutOntoFresh(builder, dims, tensor, inputRest, fresh);
    mergeInput = {fresh};
  }
  return {SortTermBuilder(builder, dims)
              .ordered(mergeInput, outputRest)
              .flips()
              .build("merge_bitonic", tensor)};
}

SmallVector<DerivationTensor> applyB3(DerivationBuilder &builder,
                                      GrammarTermOp term, Attribute) {
  SortTermDims dims = readSortTerm(term);
  return {SortTermBuilder(builder, dims)
              .ordered(dims.input, dims.output)
              .flips()
              .build("srt_swap", term.getInputs()[0])};
}

} // namespace

void registerSortRules(GrammarRegistry &registry) {
  auto ifCuts = [](int64_t minimumRest) {
    return [minimumRest](GrammarTermOp term) -> SmallVector<Attribute> {
      if (!canCutTop(readSortTerm(term), minimumRest))
        return {};
      return topCutChoice(term);
    };
  };
  auto rule = [](auto apply, bool withBreak) {
    return [apply, withBreak](DerivationBuilder &builder, GrammarTermOp term,
                              Attribute) {
      return apply(builder, term, withBreak);
    };
  };
  registry.registerRule("sort", {"b1", ifCuts(1), rule(applyB1, false)});
  registry.registerRule("sort", {"b1-break", ifCuts(2), rule(applyB1, true)});
  registry.registerRule("merge_bitonic",
                        {"b2", ifCuts(2), rule(applyB2, false)});
  registry.registerRule("merge_bitonic",
                        {"b2-break", ifCuts(2), rule(applyB2, true)});
  registry.registerRule("merge_bitonic",
                        {"b3",
                         [](GrammarTermOp term) -> SmallVector<Attribute> {
                           SortTermDims dims = readSortTerm(term);
                           if (extentOf(dims.input) != 2)
                             return {};
                           return {UnitAttr::get(term.getContext())};
                         },
                         applyB3});
}

} // namespace mlir::enzyme::distributed
