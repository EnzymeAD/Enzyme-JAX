// Unit tests for the derivation engine's traversal layer: variable elimination
// over a step graph, and the bounded Pareto sets of ParetoDerivationEngine
// over a toy grammar of test kinds and rules registered in the test's own
// context. Expected strings are worked by hand from the string algebra.

#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationPareto.h"

#include "mlir/IR/Diagnostics.h"
#include "llvm/Support/raw_ostream.h"
#include "gtest/gtest.h"

namespace mlir::enzyme::distributed {

// Prints a failed comparison's strings through gtest; defined with the string
// tests.
void PrintTo(const CanonicalString &value, std::ostream *os);

namespace {

using Labels = SmallVector<CanonicalString::Label>;
using Pieces = SmallVector<SmallVector<StringPiece>>;
using Overlaps = SmallVector<CanonicalString::Overlap>;
using Strings = SmallVector<CanonicalString>;

// Every registered kind has a lowering. The test never lowers its kinds, so
// theirs is never called.
GrammarKindEntry withUnusedLowering(GrammarKindEntry entry) {
  entry.lower = [](LoweringContext &, Operation *, const TermAssignment &,
                   ValueRange) -> FailureOr<SmallVector<Value>> {
    llvm_unreachable("the test never lowers its kinds");
  };
  return entry;
}

StringPiece piece(uint64_t extent, unsigned stringClass) {
  return {extent, stringClass};
}
StringPiece local(uint64_t extent) { return {extent, std::nullopt}; }

CanonicalString string(Labels labels, Pieces pieces, Overlaps overlaps = {}) {
  return CanonicalString::get(std::move(labels), std::move(pieces), overlaps);
}

// Strings of a one-to-one operator over two key axes of extent 4: the first
// axis shardable, or the second.
CanonicalString firstFree() {
  return string({0, 1}, {{piece(4, 0)}, {local(4)}});
}
CanonicalString secondFree() {
  return string({0, 1}, {{local(4)}, {piece(4, 0)}});
}

Strings valuesOf(ArrayRef<EliminatedString> strings) {
  return llvm::map_to_vector(
      strings, [](const EliminatedString &string) { return string.value; });
}
Strings valuesOf(ArrayRef<ParetoEntry> entries) {
  return llvm::map_to_vector(
      entries, [](const ParetoEntry &entry) { return entry.value; });
}

// A step graph over `digitExtents` with an occurrence per entry of
// `occurrenceAxes` and one tensor per digit, for testing eliminate alone.
StepGraph graphOf(SmallVector<uint64_t> digitExtents,
                  SmallVector<SmallVector<SmallVector<DigitId>>> occurrenceAxes,
                  SmallVector<SmallVector<DigitId>> external) {
  StepGraph graph;
  graph.digitExtents = std::move(digitExtents);
  graph.external = std::move(external);
  for (auto &axes : occurrenceAxes)
    graph.occurrences.push_back({/*key=*/0, std::move(axes), {}});
  for (DigitId digit = 0; digit < graph.digitExtents.size(); ++digit)
    graph.tensors.push_back({digit});
  return graph;
}

// Two axes of an occurrence on one digit, where the occurrence's string keeps
// them apart, leave that digit local.
TEST(EliminateTest, UnionOfOverlappingDigitsIsLocal) {
  StepGraph graph = graphOf({4}, {{{0}, {0}}}, {{0}});
  CanonicalString apart =
      string({0, 1}, {{piece(4, 0)}, {piece(4, 1)}}, {{0, 1}});
  EXPECT_EQ(valuesOf(eliminate(graph, {{apart}}, 8)),
            Strings{string({0}, {{local(4)}})});

  CanonicalString free = string({0, 1}, {{piece(4, 0)}, {piece(4, 1)}});
  EXPECT_EQ(valuesOf(eliminate(graph, {{free}}, 8)),
            Strings{string({0}, {{piece(4, 0)}})});
}

// An internal digit both occurrences touch is hidden after they meet on it:
// of the four pairings, only "first free, then second free" leaves both ends
// shardable, and it dominates the rest.
TEST(EliminateTest, HidesAnInternalDigitAfterItsMeet) {
  StepGraph graph = graphOf({4, 4, 4}, {{{0}, {1}}, {{1}, {2}}}, {{0}, {2}});
  std::vector<EliminatedString> result = eliminate(
      graph, {{firstFree(), secondFree()}, {firstFree(), secondFree()}}, 8);
  ASSERT_EQ(result.size(), 1u);
  EXPECT_EQ(result[0].value, string({0, 1}, {{piece(4, 0)}, {piece(4, 1)}}));
  EXPECT_EQ(result[0].children, (SmallVector<unsigned>{0, 1}));
}

// Occurrences sharing no digit combine only at the end; every pairing of
// their strings survives, and each is the string of its own choices.
TEST(EliminateTest, DisjointComponentsMatchTheirFixedChoices) {
  StepGraph graph =
      graphOf({4, 4, 4, 4}, {{{0}, {1}}, {{2}, {3}}}, {{0}, {1}, {2}, {3}});
  SmallVector<SmallVector<CanonicalString>> sets = {
      {firstFree(), secondFree()}, {firstFree(), secondFree()}};
  std::vector<EliminatedString> result = eliminate(graph, sets, 8);
  EXPECT_EQ(result.size(), 4u);
  for (const EliminatedString &string : result) {
    SmallVector<SmallVector<CanonicalString>> fixed;
    for (auto [set, child] : llvm::zip_equal(sets, string.children))
      fixed.push_back({set[child]});
    EXPECT_EQ(valuesOf(eliminate(graph, fixed, 8)), Strings{string.value});
  }
}

// Over the bound, a frontier keeps its best strings by rank and reports how
// many it dropped.
TEST(EliminateTest, FrontierOverTheBoundEvicts) {
  StepGraph graph =
      graphOf({4, 4, 4, 4}, {{{0}, {1}}, {{2}, {3}}}, {{0}, {1}, {2}, {3}});
  SmallVector<SmallVector<CanonicalString>> sets = {
      {firstFree(), secondFree()}, {firstFree(), secondFree()}};
  Strings all = valuesOf(eliminate(graph, sets, 0));
  size_t dropped = 0;
  Strings kept = valuesOf(
      eliminate(graph, sets, 2, [&](size_t count) { dropped += count; }));
  EXPECT_EQ(dropped, 2u);
  EXPECT_EQ(kept, Strings(all.begin(), all.begin() + 2));
}

// Strings differing only on an internal digit become one once it is hidden,
// so a bound of one evicts nothing.
TEST(EliminateTest, CapsAFrontierOnlyAfterHiding) {
  StepGraph graph = graphOf({4, 6}, {{{0}, {1}}}, {{0}});
  CanonicalString twoThree =
      string({0, 1}, {{piece(4, 0)}, {piece(2, 1), piece(3, 2)}});
  CanonicalString threeTwo =
      string({0, 1}, {{piece(4, 0)}, {piece(3, 1), piece(2, 2)}});
  size_t dropped = 0;
  EXPECT_EQ(valuesOf(eliminate(graph, {{twoThree, threeTwo}}, 1,
                               [&](size_t count) { dropped += count; })),
            Strings{string({0}, {{piece(4, 0)}})});
  EXPECT_EQ(dropped, 0u);
}

class ParetoEngineTest : public ::testing::Test {
protected:
  ParetoEngineTest() {
    context.loadDialect<DistributedDialect, axis::AxisDialect,
                        func::FuncDialect>();
    registerKind("test.op", AxisSignature::local(), AxisSignature::local());
    registerKind("test.left", AxisSignature::parallel(),
                 AxisSignature::local());
    registerKind("test.right", AxisSignature::local(),
                 AxisSignature::parallel());
    registerKind("test.chain", AxisSignature::local(), AxisSignature::local());
    registerKind("test.loop", AxisSignature::local(), AxisSignature::local());
    // test.pair is two independent maps, <([i], [k])->([j], [l])>, each output
    // depending on its own input.
    GrammarKindEntry pair;
    pair.getBaseSignature = [](OperatorAxesAttr roles, DictionaryAttr) {
      return BaseSignature{SmallVector<AxisSignature>(roles.getNumAxes(),
                                                      AxisSignature::local())};
    };
    pair.dependence = [](OperatorAxesAttr, DictionaryAttr) {
      return SmallVector<SmallVector<int64_t>>{{0}, {1}};
    };
    getGrammarRegistry(&context).registerEntry(
        "test.pair", withUnusedLowering(std::move(pair)));

    GrammarRegistry &registry = getGrammarRegistry(&context);
    // test.op becomes test.left (choice 0) or test.right (choice 1).
    registry.registerRule(
        "test.op",
        {"via",
         [&](GrammarTermOp) {
           return SmallVector<Attribute>{choice(0), choice(1)};
         },
         [&](DerivationBuilder &builder, GrammarTermOp term, Attribute value) {
           auto [in, out] = endsOf(term);
           StringRef kind = value == choice(0) ? "test.left" : "test.right";
           return SmallVector<DerivationTensor>{
               map(builder, kind, term.getInputs()[0], in, out)};
         }});
    // test.chain becomes two test.ops through a fresh axis.
    registry.registerRule(
        "test.chain",
        {"twice",
         [&](GrammarTermOp) { return SmallVector<Attribute>{choice(0)}; },
         [&](DerivationBuilder &builder, GrammarTermOp term, Attribute) {
           auto [in, out] = endsOf(term);
           AxisFactor middle = builder.newAxis(axis::getFactorExtent(in));
           DerivationTensor first =
               map(builder, "test.op", term.getInputs()[0], in, middle);
           return SmallVector<DerivationTensor>{
               map(builder, "test.op", first, middle, out)};
         }});
    // test.pair becomes its two test.ops.
    registry.registerRule(
        "test.pair",
        {"apart",
         [&](GrammarTermOp) { return SmallVector<Attribute>{choice(0)}; },
         [&](DerivationBuilder &builder, GrammarTermOp term, Attribute) {
           SmallVector<SmallVector<Value>> factors =
               term.getOperatorAxisFactors();
           auto factor = [&](int64_t axis) {
             return cast<AxisFactor>(factors[axis][0]);
           };
           DerivationTensor first = map(builder, "test.op", term.getInputs()[0],
                                        factor(0), factor(2));
           DerivationTensor second = map(
               builder, "test.op", term.getInputs()[1], factor(1), factor(3));
           return SmallVector<DerivationTensor>{first, second};
         }});
    // test.loop becomes itself.
    registry.registerRule(
        "test.loop",
        {"again",
         [&](GrammarTermOp) { return SmallVector<Attribute>{choice(0)}; },
         [&](DerivationBuilder &builder, GrammarTermOp term, Attribute) {
           auto [in, out] = endsOf(term);
           return SmallVector<DerivationTensor>{
               map(builder, "test.loop", term.getInputs()[0], in, out)};
         }});
  }

  void registerKind(StringRef kind, AxisSignature in, AxisSignature out) {
    getGrammarRegistry(&context).registerEntry(
        kind, withUnusedLowering({[=](OperatorAxesAttr, DictionaryAttr) {
          return BaseSignature{{in, out}};
        }}));
  }

  // <([i])->([j])> with i and j of the given extents.
  OperatorAxesAttr mapRoles(int64_t in, int64_t out) {
    using TensorDigits = SmallVector<SmallVector<int64_t>>;
    return OperatorAxesAttr::get(&context, {in, out}, {TensorDigits{{0}}},
                                 {TensorDigits{{1}}});
  }

  static std::pair<AxisFactor, AxisFactor> endsOf(GrammarTermOp term) {
    SmallVector<SmallVector<Value>> factors = term.getOperatorAxisFactors();
    return {cast<AxisFactor>(factors[0][0]), cast<AxisFactor>(factors[1][0])};
  }

  DerivationTensor map(DerivationBuilder &builder, StringRef kind, Value input,
                       AxisFactor in, AxisFactor out) {
    return builder.term(
        kind, {input}, {builder.product({in}), builder.product({out})},
        mapRoles(axis::getFactorExtent(in), axis::getFactorExtent(out)),
        /*params=*/nullptr, {complex()})[0];
  }

  KeyId intern(BottomUpExpander &expander, StringRef kind, int64_t in,
               int64_t out) {
    OperatorAxesAttr roles = mapRoles(in, out);
    BaseSignature signature =
        getGrammarRegistry(&context).lookup(kind)->getBaseSignature(
            roles, /*params=*/nullptr);
    TypedDescription description{
        GrammarDescription{StringAttr::get(&context, kind), roles,
                           /*params=*/nullptr, std::move(signature)},
        {RankedTensorType::get({in}, complex())},
        {RankedTensorType::get({out}, complex())}};
    return expander.intern(description).first;
  }

  // A test.pair with every axis of extent 4.
  KeyId internPair(BottomUpExpander &expander) {
    using TensorDigits = SmallVector<SmallVector<int64_t>>;
    OperatorAxesAttr roles = OperatorAxesAttr::get(
        &context, {4, 4, 4, 4}, {TensorDigits{{0}}, TensorDigits{{1}}},
        {TensorDigits{{2}}, TensorDigits{{3}}});
    BaseSignature signature = getGrammarRegistry(&context)
                                  .lookup("test.pair")
                                  ->getBaseSignature(roles, /*params=*/nullptr);
    Type type = RankedTensorType::get({4}, complex());
    TypedDescription description{
        GrammarDescription{StringAttr::get(&context, "test.pair"), roles,
                           /*params=*/nullptr, std::move(signature)},
        {type, type},
        {type, type}};
    return expander.intern(description).first;
  }

  // The step of `key` with `value` as its rule's choice.
  StepRef stepWithChoice(BottomUpExpander &expander, KeyId key, int64_t value) {
    for (auto [index, step] : llvm::enumerate(expander.steps(key)))
      if (step.choice == choice(value))
        return {key, static_cast<unsigned>(index)};
    ADD_FAILURE() << "no step with choice " << value;
    return {key, 0};
  }

  Attribute choice(int64_t value) {
    return IntegerAttr::get(IntegerType::get(&context, 64), value);
  }
  Type complex() { return ComplexType::get(Float32Type::get(&context)); }
  Location loc() { return UnknownLoc::get(&context); }

  // Records every diagnostic while alive.
  struct Diagnostics {
    explicit Diagnostics(MLIRContext *context)
        : handler(context, [this](Diagnostic &diagnostic) {
            messages.push_back({diagnostic.getSeverity(), diagnostic.str()});
            return success();
          }) {}
    size_t count(DiagnosticSeverity severity, StringRef text) const {
      return llvm::count_if(messages, [&](const auto &message) {
        return message.first == severity &&
               StringRef(message.second).contains(text);
      });
    }
    SmallVector<std::pair<DiagnosticSeverity, std::string>> messages;
    ScopedDiagnosticHandler handler;
  };

  MLIRContext context;
};

bool sameDerivation(const Derivation &lhs, const Derivation &rhs) {
  return lhs.step.key == rhs.step.key && lhs.step.index == rhs.step.index &&
         lhs.children.size() == rhs.children.size() &&
         llvm::all_of(
             llvm::zip_equal(lhs.children, rhs.children), [](auto pair) {
               return sameDerivation(std::get<0>(pair), std::get<1>(pair));
             });
}

// The base string (both axes local) is dominated by each choice, which are
// incomparable: the set keeps both, less local extent first.
TEST_F(ParetoEngineTest, KeepsTheNonDominatedSet) {
  BottomUpExpander expander(&context);
  ParetoDerivationEngine engine(expander);
  KeyId id = intern(expander, "test.op", 4, 2);
  Diagnostics diagnostics(&context);
  FailureOr<ArrayRef<ParetoEntry>> set = engine.set(id, loc());
  ASSERT_TRUE(succeeded(set));
  EXPECT_EQ(valuesOf(*set),
            (Strings{string({0, 1}, {{piece(4, 0)}, {local(2)}}),
                     string({0, 1}, {{local(4)}, {piece(2, 0)}})}));
  EXPECT_EQ((*set)[0].witness.step.index,
            stepWithChoice(expander, id, 0).index);
  EXPECT_EQ((*set)[1].witness.step.index,
            stepWithChoice(expander, id, 1).index);
  EXPECT_TRUE(diagnostics.messages.empty());
  EXPECT_EQ(engine.evictions(id), 0u);
}

// Unbounded keeps the same set, with no warning.
TEST_F(ParetoEngineTest, UnboundedKeepsEveryNonDominatedString) {
  BottomUpExpander expander(&context);
  ParetoDerivationEngine engine(expander, {/*maxSetSize=*/0});
  KeyId id = intern(expander, "test.op", 4, 2);
  Diagnostics diagnostics(&context);
  FailureOr<ArrayRef<ParetoEntry>> set = engine.set(id, loc());
  ASSERT_TRUE(succeeded(set));
  EXPECT_EQ(set->size(), 2u);
  EXPECT_TRUE(diagnostics.messages.empty());
}

// A bound of one keeps the best by rank and warns about the other.
TEST_F(ParetoEngineTest, MaxSetSizeOneKeepsTheWinnerAndWarns) {
  BottomUpExpander expander(&context);
  ParetoDerivationEngine engine(expander, {/*maxSetSize=*/1});
  KeyId id = intern(expander, "test.op", 4, 2);
  Diagnostics diagnostics(&context);
  FailureOr<ArrayRef<ParetoEntry>> set = engine.set(id, loc());
  ASSERT_TRUE(succeeded(set));
  EXPECT_EQ(valuesOf(*set),
            Strings{string({0, 1}, {{piece(4, 0)}, {local(2)}})});
  EXPECT_EQ(diagnostics.count(DiagnosticSeverity::Warning,
                              "dropped 1 strings over max-set-size 1 at 1 "
                              "keys, first at the set of test.op"),
            1u);
  EXPECT_EQ(engine.evictions(id), 1u);
}

// stepsPerRule takes each rule's first choices only.
TEST_F(ParetoEngineTest, StepsPerRuleTakesTheFirstChoices) {
  BottomUpExpander expander(&context);
  ParetoDerivationEngine engine(
      expander, {/*maxSetSize=*/8, /*maxDepth=*/64, /*stepsPerRule=*/1});
  KeyId id = intern(expander, "test.op", 4, 2);
  FailureOr<ArrayRef<ParetoEntry>> set = engine.set(id, loc());
  ASSERT_TRUE(succeeded(set));
  EXPECT_EQ(valuesOf(*set),
            Strings{string({0, 1}, {{piece(4, 0)}, {local(2)}})});
}

// Two independent ops give four incomparable pairings: over a bound of two,
// the step's frontier evicts and warns, naming the step.
TEST_F(ParetoEngineTest, FrontierEvictionWarnsWithItsStep) {
  BottomUpExpander expander(&context);
  ParetoDerivationEngine engine(expander, {/*maxSetSize=*/2});
  KeyId pair = internPair(expander);
  Diagnostics diagnostics(&context);
  FailureOr<ArrayRef<ParetoEntry>> set = engine.set(pair, loc());
  ASSERT_TRUE(succeeded(set));
  EXPECT_EQ(set->size(), 2u);
  EXPECT_EQ(diagnostics.count(DiagnosticSeverity::Warning,
                              "dropped 2 strings over max-set-size 2 at 1 "
                              "keys, first at a frontier of step apart("),
            1u);
  EXPECT_EQ(diagnostics.count(DiagnosticSeverity::Warning, "at the set of"),
            0u);
  EXPECT_EQ(engine.evictions(pair), 2u);
}

// A chain of two ops is shardable at both ends when the first frees its input
// and the second its output; its witness rebuilds that derivation, and
// evaluating each witness's derivation gives the string claimed for it.
TEST_F(ParetoEngineTest, WitnessesRebuildTheirDerivations) {
  BottomUpExpander expander(&context);
  ParetoDerivationEngine engine(expander);
  KeyId chain = intern(expander, "test.chain", 4, 4);
  FailureOr<ArrayRef<ParetoEntry>> set = engine.set(chain, loc());
  ASSERT_TRUE(succeeded(set));
  EXPECT_EQ(valuesOf(*set),
            Strings{string({0, 1}, {{piece(4, 0)}, {piece(4, 1)}})});

  KeyId op = intern(expander, "test.op", 4, 4);
  FailureOr<ArrayRef<ParetoEntry>> opSet = engine.set(op, loc());
  ASSERT_TRUE(succeeded(opSet));
  auto indexOf = [&](const CanonicalString &value) {
    return llvm::find_if(
               *opSet,
               [&](const ParetoEntry &entry) { return entry.value == value; }) -
           opSet->begin();
  };
  // Each choice of test.op is one test.left or test.right term, derived by its
  // base step.
  KeyId left = intern(expander, "test.left", 4, 4);
  KeyId right = intern(expander, "test.right", 4, 4);
  Derivation expected{
      stepWithChoice(expander, chain, 0),
      {Derivation{stepWithChoice(expander, op, 0), {Derivation{{left, 0}, {}}}},
       Derivation{stepWithChoice(expander, op, 1),
                  {Derivation{{right, 0}, {}}}}}};
  EXPECT_EQ(
      (*set)[0].witness.children,
      (SmallVector<unsigned>{static_cast<unsigned>(indexOf(firstFree())),
                             static_cast<unsigned>(indexOf(secondFree()))}));
  EXPECT_TRUE(sameDerivation(engine.derivation(chain, 0), expected));

  for (KeyId id : {chain, op})
    for (auto [index, entry] : llvm::enumerate(*engine.set(id, loc())))
      EXPECT_EQ(evaluate(expander, engine.derivation(id, index)), entry.value);
}

// A rule that rebuilds its own key is reported, and nothing is cached: asking
// again reports it again.
TEST_F(ParetoEngineTest, ReentryIsReportedAndNotCached) {
  BottomUpExpander expander(&context);
  ParetoDerivationEngine engine(expander);
  KeyId id = intern(expander, "test.loop", 4, 4);
  Diagnostics diagnostics(&context);
  EXPECT_TRUE(failed(engine.set(id, loc())));
  EXPECT_TRUE(failed(engine.set(id, loc())));
  EXPECT_EQ(diagnostics.count(DiagnosticSeverity::Error,
                              "derivation reaches a key it is still deriving"),
            2u);
}

// A chain derives three keys deep (chain, op, left or right): a depth limit of
// three allows it, and two fails it every time it is asked.
TEST_F(ParetoEngineTest, DepthLimitIsReported) {
  BottomUpExpander expander(&context);
  KeyId chain = intern(expander, "test.chain", 4, 4);
  Diagnostics diagnostics(&context);
  ParetoDerivationEngine shallow(expander, {/*maxSetSize=*/8, /*maxDepth=*/2});
  EXPECT_TRUE(failed(shallow.set(chain, loc())));
  EXPECT_TRUE(failed(shallow.set(chain, loc())));
  EXPECT_EQ(diagnostics.count(DiagnosticSeverity::Error,
                              "derivation is deeper than 2 keys"),
            2u);
  ParetoDerivationEngine deep(expander, {/*maxSetSize=*/8, /*maxDepth=*/3});
  EXPECT_TRUE(succeeded(deep.set(chain, loc())));
}

} // namespace
} // namespace mlir::enzyme::distributed
