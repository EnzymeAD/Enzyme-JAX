#include "GrammarRegistry.h"
#include "Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"

namespace mlir::enzyme::distributed {

bool isShardyKind(StringRef kind) {
  return kind.consume_front(sdy::SdyDialect::getDialectNamespace()) &&
         kind.starts_with(".");
}

namespace {

// Ops described through their Shardy rule get kinds in the Shardy dialect's
// namespace: `sdy.<op name>`.
StringAttr getShardyKind(Operation *op) {
  return StringAttr::get(op->getContext(),
                         sdy::SdyDialect::getDialectNamespace() + "." +
                             op->getName().getStringRef());
}

// Shardy factor types map onto the base case: reductions combine partial
// results, need-replication and permutation factors can't be sharded, and
// pass-through factors are carried through, except terminal factors, which the
// op's base case communicates over itself.
AxisSignature shardyFactorSignature(const OpShardingRuleAndReductionKind &rule,
                                    int64_t factor) {
  if (llvm::is_contained(rule.terminalFactors, factor))
    return AxisSignature::customTerminal();
  switch (rule.rule.getFactorType(factor)) {
  case sdy::FactorType::kPassThrough:
    return AxisSignature::parallel();
  case sdy::FactorType::kReduction:
    return AxisSignature::reduce(rule.reductionKind);
  case sdy::FactorType::kNeedReplication:
  case sdy::FactorType::kPermutation:
    return AxisSignature::local();
  }
  llvm_unreachable("unknown Shardy factor type");
}

BaseSignature shardyRuleSignature(const OpShardingRuleAndReductionKind &rule) {
  BaseSignature signature;
  for (int64_t factor = 0; factor < rule.rule.getNumFactors(); ++factor)
    signature.axes.push_back(shardyFactorSignature(rule, factor));
  return signature;
}

// Ops reach the Shardy rule adapter from arbitrary input IR, where Shardy
// rules can exist for dynamic shapes that no operator axis can describe.
bool hasStaticShapes(Operation *op) {
  auto isStatic = [](Type type) {
    auto tensorType = dyn_cast<RankedTensorType>(type);
    return tensorType && tensorType.hasStaticShape();
  };
  return llvm::all_of(op->getOperandTypes(), isStatic) &&
         llvm::all_of(op->getResultTypes(), isStatic);
}

// A Shardy rule's factors fitted to `op`'s shapes: the operator axes and base
// signature that recognize()'s header comment describes, and the factors left
// describing no dimension.
struct FittedRule {
  SmallVector<int64_t> extents;
  SmallVector<sdy::TensorMappingAttr> operandMappings;
  SmallVector<sdy::TensorMappingAttr> resultMappings;
  BaseSignature signature;
  // A factor stays in use when some dimension that maps it fits, or when a
  // dimension maps it alone and is resized to it. Every factor of the rules
  // Shardy builds has one of these, but a rule written on the op (which
  // nothing upstream checks against its shapes) can leave a factor only in
  // mismatched dimensions that map several factors.
  SmallVector<int64_t> undescribedFactors;
};

FittedRule fitRuleToShapes(Operation *op,
                           const OpShardingRuleAndReductionKind &rule) {
  MLIRContext *context = op->getContext();
  ArrayRef<int64_t> factorSizes = rule.rule.getFactorSizes();
  FittedRule fitted{
      SmallVector<int64_t>(factorSizes), {}, {}, shardyRuleSignature(rule), {}};
  auto fits = [&](sdy::DimMappingAttr dimMapping, int64_t size) {
    int64_t product = 1;
    for (int64_t factor : dimMapping.getFactorIndices())
      product *= factorSizes[factor];
    return product == size;
  };
  // The uses of each factor that fitting keeps: dimensions whose factors
  // multiply to their size.
  SmallVector<int64_t> keptUses(factorSizes.size(), 0);
  auto countKeptUses = [&](ArrayRef<sdy::TensorMappingAttr> mappings,
                           TypeRange types) {
    for (auto [mapping, type] : llvm::zip_equal(mappings, types)) {
      ArrayRef<int64_t> shape = cast<RankedTensorType>(type).getShape();
      for (auto [dim, dimMapping] : llvm::enumerate(mapping.getDimMappings()))
        if (fits(dimMapping, shape[dim]))
          for (int64_t factor : dimMapping.getFactorIndices())
            ++keptUses[factor];
    }
  };
  countKeptUses(rule.rule.getOperandMappings(), op->getOperandTypes());
  countKeptUses(rule.rule.getResultMappings(), op->getResultTypes());

  auto fitToShapes = [&](ArrayRef<sdy::TensorMappingAttr> mappings,
                         TypeRange types) {
    SmallVector<sdy::TensorMappingAttr> tensors;
    for (auto [mapping, type] : llvm::zip_equal(mappings, types)) {
      ArrayRef<int64_t> shape = cast<RankedTensorType>(type).getShape();
      SmallVector<sdy::DimMappingAttr> dims;
      for (auto [dim, dimMapping] : llvm::enumerate(mapping.getDimMappings())) {
        if (fits(dimMapping, shape[dim])) {
          dims.push_back(dimMapping);
          continue;
        }
        // A lone factor that no fitting dimension maps is resized to this
        // dimension and made local; appending a new axis would leave it
        // unused. Shardy sizes some factors from neither dimension that maps
        // them, such as a convolution's window factor clamped to what is left
        // of the input, and gives a dimension its rule doesn't cover a size-1
        // factor of its own.
        ArrayRef<int64_t> factors = dimMapping.getFactorIndices();
        if (factors.size() == 1 && keptUses[factors.front()] == 0) {
          fitted.extents[factors.front()] = shape[dim];
          fitted.signature.axes[factors.front()] = AxisSignature::local();
          keptUses[factors.front()] = 1;
          dims.push_back(dimMapping);
          continue;
        }
        // Otherwise the dimension gets a new local axis. Its factors are made
        // local too: they no longer reach this dimension, so sharding one of
        // them would leave this tensor whole while the others are split.
        for (int64_t factor : factors)
          fitted.signature.axes[factor] = AxisSignature::local();
        dims.push_back(sdy::DimMappingAttr::get(
            context, {(int64_t)fitted.extents.size()}));
        fitted.extents.push_back(shape[dim]);
        fitted.signature.axes.push_back(AxisSignature::local());
      }
      tensors.push_back(sdy::TensorMappingAttr::get(context, dims));
    }
    return tensors;
  };
  fitted.operandMappings =
      fitToShapes(rule.rule.getOperandMappings(), op->getOperandTypes());
  fitted.resultMappings =
      fitToShapes(rule.rule.getResultMappings(), op->getResultTypes());
  for (auto [factor, uses] : llvm::enumerate(keptUses))
    if (uses == 0)
      fitted.undescribedFactors.push_back(factor);
  return fitted;
}

// The adapter that recognize() falls back on. See its header comment for the
// one-sided dimensions. An op whose rule leaves a factor describing no
// dimension has no operator axes and is left undescribed.
FailureOr<GrammarDescription> describeByShardyRule(Operation *op) {
  OpShardingRuleAndReductionKind rule = getOrSynthesizeOpShardingRule(op);
  if (!rule.rule || !hasStaticShapes(op))
    return failure();
  FittedRule fitted = fitRuleToShapes(op, rule);
  if (!fitted.undescribedFactors.empty())
    return failure();
  auto axes =
      OperatorAxesAttr::get(op->getContext(), fitted.extents,
                            fitted.operandMappings, fitted.resultMappings);
  return GrammarDescription{getShardyKind(op), axes, /*params=*/nullptr,
                            std::move(fitted.signature)};
}

StringRef reduceKindName(stablehlo::ReduceOpKind kind) {
  switch (kind) {
  case stablehlo::ReduceOpKind::Unknown:
    return "unknown";
  case stablehlo::ReduceOpKind::Add:
    return "add";
  case stablehlo::ReduceOpKind::Min:
    return "min";
  case stablehlo::ReduceOpKind::Max:
    return "max";
  case stablehlo::ReduceOpKind::Mul:
    return "mul";
  case stablehlo::ReduceOpKind::And:
    return "and";
  case stablehlo::ReduceOpKind::Or:
    return "or";
  case stablehlo::ReduceOpKind::Xor:
    return "xor";
  }
  llvm_unreachable("covered switch");
}

// `description` with each operator axis `axis` replaced by the axes
// `replacement[axis]` (major-first), of extents `newExtents`. Each new axis
// takes the signature of the axis it replaces.
GrammarDescription replaceAxes(const GrammarDescription &description,
                               ArrayRef<int64_t> newExtents,
                               ArrayRef<SmallVector<int64_t>> replacement) {
  OperatorAxesAttr axes = description.axes;
  using TensorDigits = SmallVector<SmallVector<int64_t>>;
  auto replaceDigits = [&](bool isResult) {
    SmallVector<TensorDigits> tensors;
    for (sdy::TensorMappingAttr mapping : axes.getMappings(isResult)) {
      TensorDigits &dims = tensors.emplace_back();
      for (sdy::DimMappingAttr dimMapping : mapping.getDimMappings()) {
        SmallVector<int64_t> &digits = dims.emplace_back();
        for (int64_t axis : dimMapping.getFactorIndices())
          llvm::append_range(digits, replacement[axis]);
      }
    }
    return tensors;
  };

  // Every new axis appears in some replacement, so the placeholder is always
  // overwritten.
  BaseSignature signature{
      SmallVector<AxisSignature>(newExtents.size(), AxisSignature::local())};
  for (auto [axis, newAxes] : llvm::enumerate(replacement))
    for (int64_t newAxis : newAxes)
      signature.axes[newAxis] = description.signature.axes[axis];

  auto newOperatorAxes = OperatorAxesAttr::get(
      axes.getContext(), newExtents, replaceDigits(/*isResult=*/false),
      replaceDigits(/*isResult=*/true));
  return GrammarDescription{description.kind, newOperatorAxes,
                            description.params, std::move(signature)};
}

} // namespace

GrammarRegistry &getGrammarRegistry(MLIRContext *context) {
  auto *dialect = context->getLoadedDialect<DistributedDialect>();
  assert(dialect && "the distributed dialect must be loaded");
  return dialect->getGrammarRegistry();
}

llvm::raw_ostream &operator<<(llvm::raw_ostream &os,
                              const AxisSignature &signature) {
  switch (signature.getKind()) {
  case AxisSignature::Kind::Local:
    return os << "local";
  case AxisSignature::Kind::Parallel:
    return os << "parallel";
  case AxisSignature::Kind::Reduce:
    return os << "reduce(" << reduceKindName(signature.getReduceKind()) << ")";
  case AxisSignature::Kind::Custom:
    return os << "custom";
  case AxisSignature::Kind::CustomTerminal:
    return os << "custom-terminal";
  }
  llvm_unreachable("covered switch");
}

llvm::raw_ostream &operator<<(llvm::raw_ostream &os,
                              const AxisShardingType &shardingType) {
  switch (shardingType.kind) {
  case AxisShardingType::Kind::Free:
    return os << "free";
  case AxisShardingType::Kind::Localize:
    return os << "localize";
  case AxisShardingType::Kind::Reduce:
    return os << "reduce(" << reduceKindName(shardingType.reduceKind) << ")";
  case AxisShardingType::Kind::Communicate:
    return os << "communicate";
  }
  llvm_unreachable("covered switch");
}

SmallVector<AxisShardingType>
deriveShardingTypes(const BaseSignature &signature) {
  return llvm::map_to_vector(
      signature.axes, [](const AxisSignature &axis) -> AxisShardingType {
        switch (axis.getKind()) {
        case AxisSignature::Kind::Parallel:
          return AxisShardingType::free();
        case AxisSignature::Kind::Reduce:
          return AxisShardingType::reduce(axis.getReduceKind());
        case AxisSignature::Kind::CustomTerminal:
          return AxisShardingType::communicate();
        case AxisSignature::Kind::Local:
        case AxisSignature::Kind::Custom:
          return AxisShardingType::localize();
        }
        llvm_unreachable("covered switch");
      });
}

SmallVector<std::pair<int64_t, int64_t>>
alignedDimensionsOf(const GrammarKindEntry &entry, OperatorAxesAttr roles) {
  if (entry.alignedDimensions)
    return entry.alignedDimensions(roles);
  if (entry.pairedDimensions)
    return entry.pairedDimensions(roles);
  return {};
}

SmallVector<AxisShardingType> shardingTypesOf(const GrammarKindEntry &entry,
                                              OperatorAxesAttr roles,
                                              DictionaryAttr params) {
  if (entry.shardingTypes)
    return entry.shardingTypes(roles, params);
  return deriveShardingTypes(entry.getBaseSignature(roles, params));
}

void GrammarRegistry::registerEntry(StringRef kind, GrammarKindEntry entry) {
  assert(!isShardyKind(kind) &&
         "the sdy. kind namespace is reserved for Shardy-described ops");
  assert(entry.lower && "every grammar kind has a lowering");
  [[maybe_unused]] bool inserted =
      entries.try_emplace(kind, std::move(entry)).second;
  assert(inserted && "grammar kind registered twice");
}

const GrammarKindEntry *GrammarRegistry::lookup(StringRef kind) const {
  auto it = entries.find(kind);
  return it == entries.end() ? nullptr : &it->second;
}

SmallVector<StringRef> GrammarRegistry::getKinds() const {
  SmallVector<StringRef> kinds = llvm::to_vector(entries.keys());
  llvm::sort(kinds);
  return kinds;
}

void GrammarRegistry::registerRecognizer(GrammarRecognizer recognizer) {
  recognizers.push_back(std::move(recognizer));
}

void GrammarRegistry::registerLoweringOnlyEntry(
    LoweringOnlyRecognizer recognizes, GrammarKindEntry entry) {
  assert(entry.lower && "a lowering-only entry has a lowering");
  loweringOnlyEntries.emplace_back(std::move(recognizes), std::move(entry));
}

const GrammarKindEntry *
GrammarRegistry::lookupLoweringOnlyEntry(Operation *op) const {
  for (const auto &[recognizes, entry] : loweringOnlyEntries)
    if (recognizes(op))
      return &entry;
  return nullptr;
}

RuleId GrammarRegistry::registerRule(StringRef kind, DerivationRule rule) {
  assert(lookup(kind) && "rules attach to registered grammar kinds only");
  RuleId id = rules.size();
  rules.push_back(std::move(rule));
  rulesByKind[kind].push_back(id);
  return id;
}

ArrayRef<RuleId> GrammarRegistry::getRules(StringRef kind) const {
  auto it = rulesByKind.find(kind);
  return it == rulesByKind.end() ? ArrayRef<RuleId>() : it->second;
}

SmallVector<SmallVector<int64_t>> getDependence(MLIRContext *context,
                                                StringRef kind,
                                                OperatorAxesAttr roles,
                                                DictionaryAttr params) {
  const GrammarKindEntry *entry = getGrammarRegistry(context).lookup(kind);
  int64_t numInputs = roles.getMappings(/*isResult=*/false).size();
  if (entry && entry->dependence) {
    SmallVector<SmallVector<int64_t>> dependence =
        entry->dependence(roles, params);
    assert(dependence.size() == roles.getMappings(/*isResult=*/true).size() &&
           llvm::all_of(dependence,
                        [&](ArrayRef<int64_t> inputs) {
                          return llvm::all_of(inputs, [&](int64_t input) {
                            return input >= 0 && input < numInputs;
                          });
                        }) &&
           "a kind's dependence lists input tensor positions per output tensor "
           "position");
    return dependence;
  }
  SmallVector<int64_t> allInputs =
      llvm::to_vector(llvm::seq<int64_t>(0, numInputs));
  return SmallVector<SmallVector<int64_t>>(
      roles.getMappings(/*isResult=*/true).size(), allInputs);
}

std::optional<GrammarDescription> recognizeRegistered(Operation *op) {
  const GrammarRegistry &registry = getGrammarRegistry(op->getContext());
  // A program-form term states its kind, roles and params itself.
  if (auto term = dyn_cast<TermOp>(op)) {
    GrammarDescription description{term.getKindAttr(),
                                   term.getRoles(),
                                   term.getParams().value_or(nullptr),
                                   {}};
    description.signature =
        registry.lookup(term.getKind())
            ->getBaseSignature(description.axes, description.params);
    return description;
  }
  for (const GrammarRecognizer &recognizer : registry.getRecognizers()) {
    std::optional<GrammarDescription> description = recognizer(op);
    if (!description)
      continue;
    const GrammarKindEntry *entry =
        registry.lookup(description->kind.getValue());
    assert(entry && "recognizer produced an unregistered grammar kind");
    description->signature =
        entry->getBaseSignature(description->axes, description->params);
    return description;
  }
  return std::nullopt;
}

FailureOr<GrammarDescription> recognize(Operation *op) {
  if (std::optional<GrammarDescription> description = recognizeRegistered(op))
    return *description;
  return describeByShardyRule(op);
}

void warnIfRuleLeavesFactorsUndescribed(Operation *op) {
  if (recognizeRegistered(op))
    return;
  OpShardingRuleAndReductionKind rule = getOrSynthesizeOpShardingRule(op);
  if (!rule.rule || !hasStaticShapes(op))
    return;
  FittedRule fitted = fitRuleToShapes(op, rule);
  if (fitted.undescribedFactors.empty())
    return;
  std::string factors;
  llvm::raw_string_ostream os(factors);
  llvm::interleaveComma(fitted.undescribedFactors, os, [&](int64_t factor) {
    os << sdy::factorSymbolString(factor);
  });
  op->emitWarning() << "sharding rule leaves "
                    << (fitted.undescribedFactors.size() == 1 ? "factor "
                                                              : "factors ")
                    << factors
                    << " describing no dimension; the op is left undescribed";
}

void warnIfCustomRuleReductionsAreAdditions(Operation *op) {
  FailureOr<GrammarDescription> description = recognize(op);
  if (failed(description) || !isShardyKind(description->kind.getValue()))
    return;
  OpShardingRuleAndReductionKind rule = getOrSynthesizeOpShardingRule(op);
  if (rule.rule.getIsCustomRule() && !rule.rule.getReductionFactors().empty())
    op->emitWarning("custom sharding rule has reduction factors; they are "
                    "treated as additions");
}

FailureOr<TypedDescription> describe(Operation *op) {
  FailureOr<GrammarDescription> description = recognize(op);
  if (failed(description))
    return failure();
  return TypedDescription{*description,
                          SmallVector<Type>(op->getOperandTypes()),
                          SmallVector<Type>(op->getResultTypes())};
}

CanonicalizedAxes canonicalizeAxes(const GrammarDescription &description) {
  OperatorAxesAttr axes = description.axes;
  constexpr int64_t kUnnumbered = -1;
  SmallVector<int64_t> perm(axes.getNumAxes(), kUnnumbered);
  int64_t next = 0;
  for (bool isResult : {false, true})
    for (sdy::TensorMappingAttr mapping : axes.getMappings(isResult))
      for (sdy::DimMappingAttr dimMapping : mapping.getDimMappings())
        for (int64_t axis : dimMapping.getFactorIndices())
          if (perm[axis] == kUnnumbered)
            perm[axis] = next++;
  assert(next == axes.getNumAxes() &&
         "OperatorAxesAttr maps every axis on some tensor");

  SmallVector<int64_t> extents(axes.getNumAxes());
  SmallVector<SmallVector<int64_t>> replacement;
  for (auto [axis, canonical] : llvm::enumerate(perm)) {
    extents[canonical] = axes.getAxisExtent(axis);
    replacement.push_back({canonical});
  }
  return {replaceAxes(description, extents, replacement), std::move(perm)};
}

FailureOr<RefinedAxes>
refineAxes(const GrammarDescription &description,
           ArrayRef<SmallVector<SmallVector<int64_t>>> operandDigits,
           ArrayRef<SmallVector<SmallVector<int64_t>>> resultDigits) {
  auto asLists = [](ArrayRef<SmallVector<SmallVector<int64_t>>> digits) {
    return llvm::map_to_vector(digits, [](ArrayRef<SmallVector<int64_t>> dims) {
      return llvm::map_to_vector(dims, [](const SmallVector<int64_t> &dim) {
        return DigitLists{dim};
      });
    });
  };
  return refineAxesByAll(description, asLists(operandDigits),
                         asLists(resultDigits));
}

FailureOr<RefinedAxes>
refineAxesToExtents(const GrammarDescription &description,
                    ArrayRef<SmallVector<int64_t>> pieces) {
  OperatorAxesAttr axes = description.axes;
  if (static_cast<int64_t>(pieces.size()) != axes.getNumAxes())
    return failure();
  SmallVector<int64_t> extents;
  SmallVector<SmallVector<int64_t>> split;
  for (auto [axis, axisPieces] : llvm::enumerate(pieces)) {
    assert((axisPieces.size() == 1 ||
            llvm::all_of(axisPieces,
                         [](int64_t extent) { return extent >= 2; })) &&
           "an axis splits into extents of at least 2, or stays whole");
    if (llvm::product_of(axisPieces) != axes.getAxisExtent(axis))
      return failure();
    SmallVector<int64_t> &indices = split.emplace_back();
    for (int64_t extent : axisPieces) {
      indices.push_back(extents.size());
      extents.push_back(extent);
    }
  }
  return RefinedAxes{replaceAxes(description, extents, split),
                     std::move(split)};
}

FailureOr<RefinedAxes>
refineAxesByAll(const GrammarDescription &description,
                ArrayRef<SmallVector<DigitLists>> operandDigits,
                ArrayRef<SmallVector<DigitLists>> resultDigits) {
  // A common-atoms problem: each given digit is an atom axis of its own, and
  // each tensor dimension pairs its operator axes with its digits, so the
  // operator axes are cut wherever some dimension's digits need it. The atoms
  // of the operator axes are the refined axes.
  OperatorAxesAttr axes = description.axes;
  SmallVector<uint64_t> atomAxisExtents =
      llvm::map_to_vector(axes.getAxisExtents(), [](int64_t extent) {
        return static_cast<uint64_t>(extent);
      });
  SmallVector<axis::AtomFactorPair> pairs;
  for (bool isResult : {false, true}) {
    ArrayRef<SmallVector<DigitLists>> digits =
        isResult ? resultDigits : operandDigits;
    ArrayRef<sdy::TensorMappingAttr> mappings = axes.getMappings(isResult);
    assert(digits.size() == mappings.size() &&
           "digits are given for every tensor");
    for (auto [tensorIdx, mapping] : llvm::enumerate(mappings)) {
      assert(digits[tensorIdx].size() == mapping.getRank() &&
             "digits are given for every dimension");
      for (int64_t dim = 0; dim < mapping.getRank(); ++dim) {
        for (const SmallVector<int64_t> &dimDigits : digits[tensorIdx][dim]) {
          axis::AtomFactorPair &pair = pairs.emplace_back();
          for (int64_t axisIdx : axes.getDigits(isResult, tensorIdx, dim))
            pair.lhs.push_back({static_cast<size_t>(axisIdx),
                                atomAxisExtents[axisIdx], /*stride=*/1});
          for (int64_t extent : dimDigits) {
            pair.rhs.push_back({atomAxisExtents.size(),
                                static_cast<uint64_t>(extent), /*stride=*/1});
            atomAxisExtents.push_back(extent);
          }
          assert(llvm::product_of(llvm::map_to_vector(
                     pair.lhs,
                     [](const axis::AtomFactor &f) { return f.extent; })) ==
                     llvm::product_of(llvm::map_to_vector(
                         pair.rhs,
                         [](const axis::AtomFactor &f) { return f.extent; })) &&
                 "digit extents must multiply to the dimension's size");
        }
      }
    }
  }
  // The operator axes can express a dimension's digits only if every piece is
  // one digit to one digit. An indivisible piece (axes 3*2 against digits 2*3)
  // rules out every refinement.
  SmallVector<axis::PairAtomPieces> pairPieces;
  FailureOr<axis::CommonAtoms> atoms = axis::computeCommonAtomsAndMappingSplits(
      atomAxisExtents, pairs, /*otherFactors=*/{}, &pairPieces);
  if (failed(atoms))
    return failure();
  if (axis::hasIndivisiblePiece(pairPieces))
    return failure();

  SmallVector<SmallVector<int64_t>> pieces;
  for (int64_t axisIdx = 0; axisIdx < axes.getNumAxes(); ++axisIdx)
    pieces.push_back(llvm::map_to_vector(
        atoms->atomsOf(axisIdx),
        [](const axis::AxisAtom &atom) -> int64_t { return atom.extent; }));
  return refineAxesToExtents(description, pieces);
}

} // namespace mlir::enzyme::distributed
