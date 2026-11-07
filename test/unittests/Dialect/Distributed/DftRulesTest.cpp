// Unit tests for the block decomposition rule on dft: its choices and their
// order, and the derivation IR a choice materializes into.

#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationExpander.h"

#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Verifier.h"
#include "gtest/gtest.h"

namespace mlir::enzyme::distributed {
namespace {

class DftRulesTest : public ::testing::Test {
protected:
  DftRulesTest() {
    context.loadDialect<DistributedDialect, axis::AxisDialect,
                        func::FuncDialect>();
  }

  // A dft over `extents`, all transformed: input dimension d is axis d and
  // output dimension d is axis rank + d.
  TypedDescription dft(ArrayRef<int64_t> extents, bool inverse = false) {
    int64_t rank = extents.size();
    SmallVector<int64_t> axisExtents(extents);
    llvm::append_range(axisExtents, extents);
    SmallVector<SmallVector<int64_t>> inputDims, outputDims;
    for (int64_t dim = 0; dim < rank; ++dim) {
      inputDims.push_back({dim});
      outputDims.push_back({rank + dim});
    }
    OperatorAxesAttr roles =
        OperatorAxesAttr::get(&context, axisExtents, {inputDims}, {outputDims});
    DictionaryAttr params;
    if (inverse)
      params = DictionaryAttr::get(
          &context, {NamedAttribute(StringAttr::get(&context, "inverse"),
                                    BoolAttr::get(&context, true))});
    BaseSignature signature =
        getGrammarRegistry(&context).lookup("dft")->getBaseSignature(roles,
                                                                     params);
    Type type = RankedTensorType::get(
        extents, ComplexType::get(Float32Type::get(&context)));
    return TypedDescription{GrammarDescription{StringAttr::get(&context, "dft"),
                                               roles, params,
                                               std::move(signature)},
                            {type},
                            {type}};
  }

  // The block rule's choices on the description's key, as top extents.
  SmallVector<SmallVector<int64_t>> blockChoices(const TypedDescription &td) {
    Instance instance = buildInstance(PropagationKey::from(td).key.getSpec());
    SmallVector<SmallVector<int64_t>> result;
    for (auto [rule, choice] : choices(instance)) {
      EXPECT_EQ(getGrammarRegistry(&context).getRule(rule).name, "block");
      result.push_back(
          SmallVector<int64_t>(cast<DenseI64ArrayAttr>(choice).asArrayRef()));
    }
    return result;
  }

  // The terms of a block step of `td`'s key, each occurrence derived by its
  // base step, materialized into the key's instance.
  struct Materialized {
    Instance instance;
    SmallVector<GrammarTermOp> terms;
  };
  Materialized materializeBlock(const TypedDescription &td,
                                ArrayRef<int64_t> tops) {
    BottomUpExpander expander(&context);
    KeyId key = expander.intern(td).first;
    Attribute choice = DenseI64ArrayAttr::get(&context, tops);
    std::optional<StepRef> ref;
    for (auto [index, step] : llvm::enumerate(expander.steps(key)))
      if (step.choice == choice)
        ref = StepRef{key, static_cast<unsigned>(index)};
    EXPECT_TRUE(ref.has_value()) << "no block step with that choice";
    if (!ref)
      return {};
    Derivation derivation{*ref, {}};
    for (const StepGraph::Occurrence &occurrence :
         expander.graph(*ref).occurrences)
      derivation.children.push_back(Derivation{{occurrence.key, 0}, {}});

    Materialized result{buildInstance(expander.key(key).getSpec()), {}};
    materialize(expander, derivation, result.instance.term);
    EXPECT_TRUE(succeeded(verify(*result.instance.func)));
    result.terms = llvm::to_vector(
        result.instance.func->getBody().getOps<GrammarTermOp>());
    return result;
  }

  // Each term's kind, in IR order.
  static SmallVector<std::string> kindsOf(ArrayRef<GrammarTermOp> terms) {
    return llvm::map_to_vector(
        terms, [](GrammarTermOp term) { return term.getKind().str(); });
  }

  // The extents of each logical dimension of the term's single input and
  // single output.
  static std::pair<SmallVector<int64_t>, SmallVector<int64_t>>
  dimExtentsOf(GrammarTermOp term) {
    OperatorAxesAttr roles = term.getRoles();
    auto extents = [&](bool isOutput) {
      SmallVector<int64_t> result;
      for (sdy::DimMappingAttr dim :
           roles.getMappings(isOutput)[0].getDimMappings()) {
        int64_t extent = 1;
        for (int64_t axis : dim.getFactorIndices())
          extent *= roles.getAxisExtent(axis);
        result.push_back(extent);
      }
      return result;
    };
    return {extents(false), extents(true)};
  }

  MLIRContext context;
};

using Splits = SmallVector<SmallVector<int64_t>>;
using Extents = SmallVector<int64_t>;

// An 8-point dft splits 2·4 or 4·2, equally balanced, so by top extent.
TEST_F(DftRulesTest, OneDimensionalChoices) {
  EXPECT_EQ(blockChoices(dft({8})), (Splits{{2}, {4}}));
}

// A prime-length dft has no choice: every split leaves a block empty.
TEST_F(DftRulesTest, PrimeLengthHasNoChoice) {
  EXPECT_TRUE(blockChoices(dft({7})).empty());
}

// A dimension read as digits 3 · 4 can only be cut on a digit border or
// inside the 4: 2 and 4 would split the 3. 3 · 4 is more balanced than 6 · 2.
TEST_F(DftRulesTest, SplitsFollowDigitBorders) {
  OperatorAxesAttr roles = OperatorAxesAttr::get(
      &context, {3, 4, 12}, {SmallVector<SmallVector<int64_t>>{{0, 1}}},
      {SmallVector<SmallVector<int64_t>>{{2}}});
  BaseSignature signature =
      getGrammarRegistry(&context).lookup("dft")->getBaseSignature(roles,
                                                                   nullptr);
  Type type =
      RankedTensorType::get({12}, ComplexType::get(Float32Type::get(&context)));
  TypedDescription td{GrammarDescription{StringAttr::get(&context, "dft"),
                                         roles, nullptr, std::move(signature)},
                      {type},
                      {type}};
  EXPECT_EQ(blockChoices(td), (Splits{{3}, {6}}));
}

// A 4x4 dft: the balanced splits first (whole-dimension separations before
// vector-radix, which splits both dimensions inside), then the rest by top
// extents.
TEST_F(DftRulesTest, TwoDimensionalChoicesMostBalancedFirst) {
  EXPECT_EQ(blockChoices(dft({4, 4})),
            (Splits{{1, 4}, {4, 1}, {2, 2}, {1, 2}, {2, 1}, {2, 4}, {4, 2}}));
}

// Choices multiply across dimensions: a 16x16x16 dft has 5^3 - 2 of them,
// which warns; a 4x4 dft's seven don't.
TEST_F(DftRulesTest, ManyChoicesWarn) {
  SmallVector<std::string> warnings;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic &diagnostic) {
    if (diagnostic.getSeverity() == DiagnosticSeverity::Warning)
      warnings.push_back(diagnostic.str());
    return success();
  });
  blockChoices(dft({4, 4}));
  EXPECT_TRUE(warnings.empty());
  EXPECT_EQ(blockChoices(dft({16, 16, 16})).size(), 123u);
  EXPECT_EQ(warnings,
            (SmallVector<std::string>{"the dft block rule has 123 choices on "
                                      "dimensions of extents [16, 16, 16]"}));
}

// Vector-radix on a 4x4 dft: a 2-D dft over both top digits, a twiddle per
// dimension, one relayout of all four digits, and a 2-D dft over both
// bottom digits.
TEST_F(DftRulesTest, VectorRadixMaterializes) {
  Materialized result = materializeBlock(dft({4, 4}), {2, 2});
  ASSERT_EQ(kindsOf(result.terms),
            (SmallVector<std::string>{"dft", "twiddle", "twiddle", "relayout",
                                      "dft"}));
  EXPECT_EQ(dimExtentsOf(result.terms[0]),
            std::make_pair(Extents{2, 2}, Extents{2, 2}));
  for (GrammarTermOp twiddle : {result.terms[1], result.terms[2]})
    EXPECT_EQ(dimExtentsOf(twiddle),
              std::make_pair(Extents{2, 2}, Extents{2, 2}));
  EXPECT_EQ(dimExtentsOf(result.terms[3]),
            std::make_pair(Extents{2, 2, 2, 2}, Extents{2, 2, 2, 2}));
  EXPECT_EQ(dimExtentsOf(result.terms[4]),
            std::make_pair(Extents{2, 2}, Extents{2, 2}));
}

// Separating whole dimensions needs no twiddle: a 1-D dft per block, with the
// relayout between them.
TEST_F(DftRulesTest, SeparationHasNoTwiddle) {
  Materialized result = materializeBlock(dft({4, 4}), {4, 1});
  ASSERT_EQ(kindsOf(result.terms),
            (SmallVector<std::string>{"dft", "relayout", "dft"}));
  EXPECT_EQ(dimExtentsOf(result.terms[0]),
            std::make_pair(Extents{4}, Extents{4}));
  EXPECT_EQ(dimExtentsOf(result.terms[1]),
            std::make_pair(Extents{4, 4}, Extents{4, 4}));
  EXPECT_EQ(dimExtentsOf(result.terms[2]),
            std::make_pair(Extents{4}, Extents{4}));
}

// A dimension of extent 1 goes whole to block 2, which writes its output
// factor; nothing is split inside it.
TEST_F(DftRulesTest, UnitDimensionGoesToTheSecondBlock) {
  EXPECT_EQ(blockChoices(dft({1, 4})), (Splits{{1, 2}}));
  Materialized result = materializeBlock(dft({1, 4}), {1, 2});
  ASSERT_EQ(kindsOf(result.terms),
            (SmallVector<std::string>{"dft", "twiddle", "relayout", "dft"}));
  EXPECT_EQ(dimExtentsOf(result.terms[3]),
            std::make_pair(Extents{1, 2}, Extents{1, 2}));
}

// An inverse dft's blocks and twiddle are inverse too; the relayout only
// moves data and carries no params.
TEST_F(DftRulesTest, InverseReachesBlocksAndTwiddles) {
  Materialized result = materializeBlock(dft({8}, /*inverse=*/true), {4});
  ASSERT_EQ(kindsOf(result.terms),
            (SmallVector<std::string>{"dft", "twiddle", "relayout", "dft"}));
  for (GrammarTermOp term : result.terms) {
    std::optional<DictionaryAttr> params = term.getParams();
    bool inverse = params && *params && (*params).get("inverse");
    EXPECT_EQ(inverse, term.getKind() != "relayout") << term.getKind().str();
  }
  EXPECT_EQ(dimExtentsOf(result.terms[0]),
            std::make_pair(Extents{4}, Extents{4}));
  EXPECT_EQ(dimExtentsOf(result.terms[1]),
            std::make_pair(Extents{4, 2}, Extents{4, 2}));
  EXPECT_EQ(dimExtentsOf(result.terms[3]),
            std::make_pair(Extents{2}, Extents{2}));
}

} // namespace
} // namespace mlir::enzyme::distributed
