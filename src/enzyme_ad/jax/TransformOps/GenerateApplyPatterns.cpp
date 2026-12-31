//===- GenerateApplyPatterns.cpp - Generate transform scripts --------------- //
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Enzyme/MLIR/Dialect/Dialect.h"
#include "Enzyme/MLIR/Dialect/Ops.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/TransformOps/LinalgTransformOps.h"
#include "mlir/Dialect/Transform/IR/TransformDialect.h"
#include "mlir/Dialect/Transform/IR/TransformOps.h"
#include "mlir/Dialect/Transform/IR/TransformTypes.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "src/enzyme_ad/jax/Dialect/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Ops.h"
#include "src/enzyme_ad/jax/TransformOps/TransformOps.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringSwitch.h"

using namespace mlir;

struct OpConfig {
  OperationName name;
  DictionaryAttr attrs;
};

// The limits are forwarded to each generated
// transform.enzyme_hlo.apply_patterns op. The default (-1) disables the limit
// (GreedyRewriteConfig::kNoLimit).
transform::ApplyEnzymeHLOPatternsOp
createApplyPatterns(OpBuilder &builder, Location loc, Value root,
                    uint64_t maxIterations, uint64_t maxNumRewrites) {
  auto apply = transform::ApplyEnzymeHLOPatternsOp::create(
      builder, loc, root, [](OpBuilder &builder, Location loc) {});
  if (maxIterations != static_cast<uint64_t>(-1))
    apply.setMaxIterations(maxIterations);
  if (maxNumRewrites != static_cast<uint64_t>(-1))
    apply.setMaxNumRewrites(maxNumRewrites);
  return apply;
}

void generatePatternGroup(OpBuilder &builder, Location loc, Value root,
                          ArrayRef<OpConfig> configurations,
                          llvm::APInt selectionBitmask, uint64_t maxIterations,
                          uint64_t maxNumRewrites) {
  OpBuilder::InsertionGuard guard(builder);
  auto apply =
      createApplyPatterns(builder, loc, root, maxIterations, maxNumRewrites);
  builder.setInsertionPointToStart(apply.getBody());
  for (auto &&[i, opConfig] : llvm::enumerate(configurations)) {
    if (selectionBitmask.extractBits(/*numBits=*/1, /*bitPosition=*/i).isZero())
      continue;
    OperationState state(loc, opConfig.name);
    state.addAttributes(opConfig.attrs.getValue());
    builder.create(state);
  }
}

Value generateTransformMain(OpBuilder &builder, Location loc) {
  auto namedSequence = transform::NamedSequenceOp::create(
      builder, loc, "__transform_main", builder.getType<transform::AnyOpType>(),
      TypeRange(), [](OpBuilder &builder, Location loc, BlockArgument) {
        transform::YieldOp::create(builder, loc);
      });
  builder.setInsertionPointToStart(&namedSequence.getBody().front());
  auto match = transform::MatchOp::create(
      builder, loc, namedSequence.getBody().front().getArgument(0),
      ArrayRef<StringRef>{func::FuncOp::getOperationName()});
  return match;
}

LogicalResult generateTransform(OpBuilder &builder, llvm::APInt version,
                                uint64_t maxIterations,
                                uint64_t maxNumRewrites) {
  auto loc = builder.getUnknownLoc();
  Value match = generateTransformMain(builder, loc);

  SmallVector<OpConfig> opConfigurations;
  for (StringRef name : mlir::enzyme::getTransformOperationNames()) {
    std::optional<RegisteredOperationName> opName =
        RegisteredOperationName::lookup(name, builder.getContext());
    if (!opName) {
      return emitError(loc) << "unregistered pattern op '" << name
                            << "' listed for construction";
    }
    auto *conceptV =
        opName->getInterface<SearchablePatternDescriptorOpInterface>();
    for (DictionaryAttr attrs :
         conceptV->getPossibleAttrCombinations(builder)) {
      opConfigurations.push_back(OpConfig{*opName, attrs});
    }
  }

  if (version.getBitWidth() < opConfigurations.size() + 1)
    version = version.zext(opConfigurations.size() + 1);

  auto configPow =
      llvm::APInt::getOneBitSet(version.getBitWidth(), opConfigurations.size());
  do {
    llvm::APInt configuration = version.srem(configPow);
    generatePatternGroup(builder, loc, match, opConfigurations, configuration,
                         maxIterations, maxNumRewrites);
    version = version.sdiv(configPow);
  } while (!version.isZero());
  return success();
}

static bool isBoolParameterPattern(StringRef opName) {
  return llvm::StringSwitch<bool>(opName)
      .Cases({"no_nan_add_sub_simplify",
              "while_simplify",
              "sum_to_conv",
              "while_licm",
              "slice_licm",
              "dot_general_licm",
              "reverse_licm",
              "reduce_licm",
              "reduce_window_licm",
              "dus_licm",
              "wrap_licm",
              "extend_licm",
              "rotate_licm",
              "pad_licm",
              "elementwise_licm",
              "concatenate_licm",
              "broadcastindim_licm",
              "reshape_licm",
              "transpose_licm",
              "convolution_licm",
              "dynamic_slice_licm",
              "scatter_licm",
              "gather_licm",
              "iota_licm",
              "transpose_elementwise",
              "transpose_elementwise_transpose",
              "transpose_like_broadcast_elementwise",
              "reshape_elementwise",
              "reshape_elementwise_only_fusible",
              "reshape_slice",
              "reshape_dynamic_slice",
              "extend_unary_elementwise",
              "wrap_unary_elementwise",
              "no_nan_mul_simplify",
              "no_nan_div_simplify",
              "no_nan_zero_base_pow_simplify",
              "no_nan_self_sub_simplify",
              "no_nan_compare_simplify",
              "no_nan_compare_abs",
              "abs_of_exp_simplify",
              "dot_general_simplify",
              "not_compare",
              "common_compare_expression_rewrite",
              "square_abs_simplify",
              "mul_zero_pad",
              "div_zero_pad",
              "binop_pad_to_concat_mul",
              "self_subtract_to_convolution_like",
              "self_add_to_convolution_like",
              "self_mul_to_convolution_like"},
             true)
      .Default(false);
}

LogicalResult parseTransform(OpBuilder &builder, Location loc,
                             StringRef patterns, uint64_t maxIterations,
                             uint64_t maxNumRewrites) {
  Value root = generateTransformMain(builder, loc);
  auto apply =
      createApplyPatterns(builder, loc, root, maxIterations, maxNumRewrites);
  builder.setInsertionPointToStart(apply.getBody());

  MLIRContext *ctx = builder.getContext();
  static constexpr llvm::StringLiteral kEnzymeHLOPrefix =
      "transform.apply_patterns.enzyme_hlo.";
  static constexpr llvm::StringLiteral kTransformPrefix =
      "transform.apply_patterns.";
  SmallString<96> potentialOpName;

  for (StringRef remaining = patterns; !remaining.empty();) {
    auto [pattern, rest] = remaining.split(';');
    remaining = rest;
    if (pattern.empty())
      continue;

    pattern = pattern.trim();
    size_t pos = pattern.find_first_of("<(");
    StringRef opName =
        pos == StringRef::npos ? pattern : pattern.take_front(pos).trim();
    StringRef remainder = pos == StringRef::npos ? "" : pattern.drop_front(pos);

    int64_t benefit = 1;
    if (remainder.starts_with("<")) {
      size_t closing = remainder.find('>');
      if (closing == StringRef::npos) {
        return ::emitError(loc)
               << "couldn't find matching '>' in " << remainder;
      }
      StringRef benefitStr = remainder.drop_front().take_front(closing - 1);
      if (benefitStr.getAsInteger(0, benefit)) {
        return ::emitError(loc) << "couldn't parse benefit: " << benefitStr;
      }
      remainder = remainder.drop_front(closing + 1).trim();
    }

    int64_t parameter = -1;
    int64_t precision = -1;
    if (remainder.starts_with("(")) {
      if (!remainder.ends_with(")")) {
        return ::emitError(loc)
               << "couldn't find the closing ')' in " << remainder;
      }
      StringRef parameterStr = remainder.drop_front().drop_back();
      auto [firstStr, secondStr] = parameterStr.split(',');
      if (firstStr.trim().getAsInteger(0, parameter)) {
        return ::emitError(loc) << "couldn't parse parameter: " << parameterStr;
      }
      if (!secondStr.empty()) {
        if (secondStr.trim().getAsInteger(0, precision)) {
          return ::emitError(loc) << "couldn't parse precision: " << secondStr;
        }
      }
    }

    potentialOpName.assign(kEnzymeHLOPrefix);
    potentialOpName.append(opName);
    std::optional<RegisteredOperationName> registeredName =
        RegisteredOperationName::lookup(potentialOpName, ctx);
    if (!registeredName) {
      potentialOpName.assign(kTransformPrefix);
      potentialOpName.append(opName);
      registeredName = RegisteredOperationName::lookup(potentialOpName, ctx);
      if (!registeredName) {
        return ::emitError(loc)
               << "couldn't find a pattern operation corresponding to "
               << opName;
      }
    }

    OperationState state(loc, *registeredName);
    if (benefit != 1)
      state.addAttribute("benefit", builder.getI64IntegerAttr(benefit));
    if (parameter != -1) {
      if (isBoolParameterPattern(opName))
        state.addAttribute("parameter", builder.getBoolAttr(parameter));
      else
        state.addAttribute("parameter", builder.getI64IntegerAttr(parameter));
    }
    if (precision != -1)
      state.addAttribute("precision", builder.getI64IntegerAttr(precision));
    builder.create(state);
  }
  return success();
}

namespace {
class GenerateApplyPatternsPass
    : public PassWrapper<GenerateApplyPatternsPass, OperationPass<>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(GenerateApplyPatternsPass)

  GenerateApplyPatternsPass() = default;
  GenerateApplyPatternsPass(const GenerateApplyPatternsPass &other)
      : PassWrapper<GenerateApplyPatternsPass, OperationPass<>>(other) {}

  StringRef getArgument() const override { return "enzyme-hlo-generate-td"; }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<transform::TransformDialect>();
    registry.insert<enzymexla::EnzymeXLADialect>();
    registry.insert<enzyme::EnzymeDialect>();
  }

  void runOnOperation() override {
    Operation *op = getOperation();
    if (!flags.getValue().empty() && !patterns.getValue().empty()) {
      op->emitError() << "flags and patterns are mutually exclusive";
      return signalPassFailure();
    }
    if (op->getNumRegions() != 1 || !llvm::hasSingleElement(op->getRegion(0))) {
      op->emitError()
          << "can only run on a single-region single-block operation";
      return signalPassFailure();
    }

    OpBuilder builder(&getContext());
    builder.setInsertionPointToStart(&op->getRegion(0).front());
    if (createModule) {
      auto transformModule = ModuleOp::create(builder, op->getLoc());
      op = transformModule;
      builder.setInsertionPointToStart(&op->getRegion(0).front());
    }
    op->setAttr(transform::TransformDialect::kWithNamedSequenceAttrName,
                builder.getUnitAttr());

    if (!flags.empty()) {
      llvm::APInt version(
          llvm::APInt::getSufficientBitsNeeded(flags.getValue(), radix) + 1,
          flags.getValue(), radix);
      if (failed(generateTransform(builder, version, maxIterations,
                                   maxNumRewrites)))
        return signalPassFailure();
    } else {
      if (failed(parseTransform(builder, op->getLoc(), patterns, maxIterations,
                                maxNumRewrites)))
        return signalPassFailure();
    }
  }

  Option<std::string> flags{*this, "flags", llvm::cl::init("")};
  Option<int> radix{*this, "radix", llvm::cl::init(10)};
  Option<std::string> patterns{*this, "patterns", llvm::cl::init("")};
  Option<bool> createModule{*this, "create-module", llvm::cl::init(false)};
  Option<uint64_t> maxNumRewrites{
      *this, "max-num-rewrites", llvm::cl::init(static_cast<uint64_t>(-1)),
      llvm::cl::desc("Maximum number of rewrites the generated apply_patterns "
                     "ops may apply (default -1: unlimited)")};
  Option<uint64_t> maxIterations{
      *this, "max-iterations", llvm::cl::init(static_cast<uint64_t>(-1)),
      llvm::cl::desc("Maximum number of iterations the generated "
                     "apply_patterns ops may run (default -1: unlimited)")};
};

class RemoveTransform : public PassWrapper<RemoveTransform, OperationPass<>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RemoveTransform)

  StringRef getArgument() const override {
    return "enzyme-hlo-remove-transform";
  }

  void runOnOperation() override;
};
} // namespace

static bool eraseNestedTransformOps(Operation *op) {
  bool changed = false;
  for (Region &region : op->getRegions()) {
    for (Block &block : region) {
      for (Operation &nested : llvm::make_early_inc_range(block)) {
        if (isa<transform::TransformOpInterface>(&nested)) {
          nested.erase();
          changed = true;
          continue;
        }
        // Transform scripts live at module scope, not inside function bodies.
        if (isa<FunctionOpInterface>(&nested))
          continue;
        changed |= eraseNestedTransformOps(&nested);
      }
    }
  }
  return changed;
}

void RemoveTransform::runOnOperation() {
  Operation *op = getOperation();
  bool changed = false;
  if (op->hasAttr(transform::TransformDialect::kWithNamedSequenceAttrName)) {
    op->removeAttr(transform::TransformDialect::kWithNamedSequenceAttrName);
    changed = true;
  }
  changed |= eraseNestedTransformOps(op);
  if (!changed)
    markAllAnalysesPreserved();
}

void mlir::enzyme::registerGenerateApplyPatternsPass() {
  PassRegistration<GenerateApplyPatternsPass>();
}

void mlir::enzyme::registerRemoveTransformPass() {
  PassRegistration<RemoveTransform>();
}
