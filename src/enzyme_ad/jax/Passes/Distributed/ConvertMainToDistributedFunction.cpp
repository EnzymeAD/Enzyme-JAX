#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Operation.h"

#include "shardy/dialect/sdy/ir/dialect.h"
#include "src/enzyme_ad/jax/Dialect/Axis/Traits.h"
#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/MainFunctionAnalysis.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ShardyLogicalAxisAnalysis.h"

#include <optional>
#include <string>
#include <utility>

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_CONVERTMAINTODISTRIBUTEDFUNCTIONPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

using TV_AxisFactor = mlir::TypedValue<mlir::enzyme::axis::AxisFactorType>;
using TV_FactorGroup = mlir::TypedValue<mlir::enzyme::axis::FactorGroupType>;
using TensorPartitioningAxes =
    ShardyLogicalAxisAnalysis::SymbolsPerPartitioningAxis;

// Wraps one logical axis factor as a factor-group operand for function
// metadata.
static TV_FactorGroup getOrCreatePartitioningAxisGroup(
    axis::AxisSymbol symbol, ShardyLogicalAxisAnalysis &axisAnalysis,
    OpBuilder &axisBuilder, Location axisLoc,
    llvm::DenseMap<axis::AxisSymbol, TV_AxisFactor> &symbolToLogicalAxis) {
  auto factor = getOrCreateLogicalAxisFactor(symbol, axisAnalysis, axisBuilder,
                                             axisLoc, symbolToLogicalAxis);
  return axis::viewFactorsAsProduct(factor, axisBuilder, axisLoc);
}

// The factor-group value for one tensor dimension's axes.
static TV_FactorGroup getDimensionAxisGroup(
    ArrayRef<axis::AxisSymbol> dimSymbols,
    ShardyLogicalAxisAnalysis &axisAnalysis, OpBuilder &axisBuilder,
    Location axisLoc,
    llvm::DenseMap<axis::AxisSymbol, TV_AxisFactor> &symbolToLogicalAxis) {
  SmallVector<Value> factors;
  for (axis::AxisSymbol symbol : dimSymbols) {
    factors.push_back(getOrCreateLogicalAxisFactor(
        symbol, axisAnalysis, axisBuilder, axisLoc, symbolToLogicalAxis));
  }
  return axis::viewFactorsAsProduct(factors, axisBuilder, axisLoc);
}

// One factor-group value per tensor dimension, as a cast's axes.
static SmallVector<Value> getAxisGroups(
    const TensorPartitioningAxes &dims, ShardyLogicalAxisAnalysis &axisAnalysis,
    OpBuilder &axisBuilder, Location axisLoc,
    llvm::DenseMap<axis::AxisSymbol, TV_AxisFactor> &symbolToLogicalAxis) {
  SmallVector<Value> groups;
  for (const auto &dimSymbols : dims) {
    groups.push_back(getDimensionAxisGroup(
        dimSymbols, axisAnalysis, axisBuilder, axisLoc, symbolToLogicalAxis));
  }
  return groups;
}

// Builds per-dimension sharding indices against a stable partitioning-axis
// table.
static IndexedTensorShardingAttr buildIndexedShardingAttr(
    RankedTensorType tensorType,
    const ShardyLogicalAxisAnalysis::TensorAxesToPartitionAxes
        &partitioningDims,
    llvm::DenseMap<axis::AxisSymbol, int64_t> &symbolToPartitioningAxisIdx) {
  auto *ctx = tensorType.getContext();
  SmallVector<DenseI64ArrayAttr> dimPartitioningAxes;
  dimPartitioningAxes.reserve(tensorType.getRank());

  for (int64_t dimIdx = 0; dimIdx < tensorType.getRank(); ++dimIdx) {
    SmallVector<int64_t> partitioningAxisIndices;
    if (dimIdx < static_cast<int64_t>(partitioningDims.size())) {
      for (axis::AxisSymbol symbol : partitioningDims[dimIdx]) {
        auto [it, inserted] = symbolToPartitioningAxisIdx.try_emplace(
            symbol, symbolToPartitioningAxisIdx.size());
        (void)inserted;
        partitioningAxisIndices.push_back(it->second);
      }
    }
    dimPartitioningAxes.push_back(
        DenseI64ArrayAttr::get(ctx, partitioningAxisIndices));
  }

  return IndexedTensorShardingAttr::get(
      ctx, dimPartitioningAxes,
      DenseI64ArrayAttr::get(ctx, llvm::ArrayRef<int64_t>{}));
}

// Replaces a func.func with a distributed.function and preserves sharding
// intent. Each yielded tensor passes through an AnchorPartitioning naming its
// output contract axes (see below).
static LogicalResult convertFunctionToDistributedFunction(
    ModuleOp moduleOp, func::FuncOp mainFunc,
    ShardyLogicalAxisAnalysis &axisAnalysis, OpBuilder &axisBuilder,
    Location axisLoc,
    llvm::DenseMap<axis::AxisSymbol, TV_AxisFactor> &symbolToLogicalAxis) {
  auto *ctx = moduleOp.getContext();
  Block *mainBlock = &mainFunc.getBody().front();
  auto returnOp = dyn_cast<func::ReturnOp>(mainBlock->getTerminator());
  if (!returnOp) {
    mainFunc.emitError() << "expected function terminator to be func.return";
    return failure();
  }

  llvm::DenseMap<axis::AxisSymbol, int64_t> symbolToPartitioningAxisIdx;

  // Derive argument sharding metadata and populate the axis-index table.
  SmallVector<IndexedTensorShardingAttr> argumentShardings;
  argumentShardings.reserve(mainBlock->getNumArguments());
  for (BlockArgument arg : mainBlock->getArguments()) {
    auto tensorType = dyn_cast<RankedTensorType>(arg.getType());
    if (!tensorType) {
      argumentShardings.push_back(IndexedTensorShardingAttr::get(
          ctx, SmallVector<DenseI64ArrayAttr>{},
          DenseI64ArrayAttr::get(ctx, llvm::ArrayRef<int64_t>{})));
      continue;
    }

    auto maybePartitioning = axisAnalysis.getTensorPartitionDims(arg);
    if (!maybePartitioning) {
      mainFunc.emitError() << "missing partitioning mapping for block argument "
                           << arg.getArgNumber();
      return failure();
    }

    argumentShardings.push_back(buildIndexedShardingAttr(
        tensorType, *maybePartitioning, symbolToPartitioningAxisIdx));
  }

  // Derive output sharding metadata from the yielded producer values, except
  // that a result an argument is donated to takes that argument's partitioning:
  // XLA aliases the two only when their per-device shapes match. Where the
  // producer's partitioning differs, the result passes through a reshard point
  // breaking the dimensions that differ, and the anchor below ties its far
  // side to the argument's axes. A result already anchored by a frozen
  // contract keeps that contract.
  // Only the entry's donations reach XLA.
  FailureOr<SmallVector<std::optional<unsigned>>> donated =
      SmallVector<std::optional<unsigned>>(returnOp.getNumOperands());
  if (mainFunc.getSymName() == kEntryFunctionName)
    donated = getDonatedArguments(mainFunc);
  if (failed(donated))
    return failure();
  SmallVector<IndexedTensorShardingAttr> outputShardings;
  SmallVector<std::optional<TensorPartitioningAxes>> outputPartitionings;
  // Per donated result resharded to its argument's layout, the dimensions
  // whose partitioning differs.
  llvm::SmallDenseMap<unsigned, SmallVector<bool>> reshardedToArgument;
  outputShardings.reserve(returnOp.getNumOperands());
  outputPartitionings.reserve(returnOp.getNumOperands());
  for (OpOperand &operand : returnOp->getOpOperands()) {
    auto tensorType = dyn_cast<RankedTensorType>(operand.get().getType());
    if (!tensorType) {
      outputShardings.push_back(IndexedTensorShardingAttr::get(
          ctx, SmallVector<DenseI64ArrayAttr>{},
          DenseI64ArrayAttr::get(ctx, llvm::ArrayRef<int64_t>{})));
      outputPartitionings.push_back(std::nullopt);
      continue;
    }

    std::optional<TensorPartitioningAxes> maybePartitioning =
        axisAnalysis.getProducerTensorPartitionDims(operand.get());
    std::optional<unsigned> argument = (*donated)[operand.getOperandNumber()];
    if (maybePartitioning && argument &&
        mainBlock->getArgument(*argument).getType() == tensorType &&
        !operand.get().getDefiningOp<AnchorPartitioningOp>()) {
      std::optional<TensorPartitioningAxes> argumentPartitioning =
          axisAnalysis.getTensorPartitionDims(
              mainBlock->getArgument(*argument));
      // Either list may leave out trailing unpartitioned dimensions.
      TensorPartitioningAxes produced = *maybePartitioning;
      TensorPartitioningAxes wanted = *argumentPartitioning;
      produced.resize(tensorType.getRank());
      wanted.resize(tensorType.getRank());
      if (produced != wanted) {
        SmallVector<bool> broken;
        for (auto [producedDimension, wantedDimension] :
             llvm::zip_equal(produced, wanted))
          broken.push_back(producedDimension != wantedDimension);
        reshardedToArgument[operand.getOperandNumber()] = std::move(broken);
        maybePartitioning = std::move(argumentPartitioning);
      }
    }
    if (!maybePartitioning) {
      mainFunc.emitError() << "missing partitioning mapping for return operand "
                           << operand.getOperandNumber();
      return failure();
    }

    outputShardings.push_back(buildIndexedShardingAttr(
        tensorType, *maybePartitioning, symbolToPartitioningAxisIdx));
    outputPartitionings.push_back(std::move(maybePartitioning));
  }

  // Rebuild partitioning axis SSA operands in the same index order used above.
  // The map is hashed on global symbol ids, so ops are created in index order
  // rather than in map iteration order to keep the emitted IR deterministic.
  SmallVector<axis::AxisSymbol> symbolsByIndex(
      symbolToPartitioningAxisIdx.size());
  for (const auto &[symbol, idx] : symbolToPartitioningAxisIdx)
    symbolsByIndex[idx] = symbol;
  SmallVector<Value> orderedPartitioningAxes;
  orderedPartitioningAxes.reserve(symbolsByIndex.size());
  for (axis::AxisSymbol symbol : symbolsByIndex)
    orderedPartitioningAxes.push_back(getOrCreatePartitioningAxisGroup(
        symbol, axisAnalysis, axisBuilder, axisLoc, symbolToLogicalAxis));

  auto argShardingsAttr =
      IndexedTensorShardingPerValueAttr::get(ctx, argumentShardings);
  auto outputShardingsAttr =
      IndexedTensorShardingPerValueAttr::get(ctx, outputShardings);

  OpBuilder builder(ctx);
  builder.setInsertionPoint(mainFunc);

  auto distributedFunction = builder.create<DistributedFunctionOp>(
      mainFunc.getLoc(), mainFunc.getSymNameAttr(),
      TypeAttr::get(mainFunc.getFunctionType()),
      ValueRange(orderedPartitioningAxes), argShardingsAttr,
      outputShardingsAttr, mainFunc.getSymVisibilityAttr(),
      mainFunc.getArgAttrsAttr(), mainFunc.getResAttrsAttr());
  distributedFunction.getBody().takeBody(mainFunc.getBody());
  mainBlock = &distributedFunction.getBody().front();

  auto movedReturnOp = dyn_cast<func::ReturnOp>(mainBlock->getTerminator());
  if (!movedReturnOp) {
    distributedFunction.emitError()
        << "expected moved function block to end with func.return";
    return failure();
  }

  // Every function's results are anchored to their output contract axes.
  // ShardyLogicalAxisAnalysis anchors only arguments, through function
  // metadata, so without the anchor the contract axes do not appear in the
  // body:
  // - In main they could land on any mesh factor, including one shared with
  //   another contract axis. An annotated main already ends in FreezeContracts'
  //   anchor.
  // - In a callee, only an edge to the call site's cast would tie a result to
  //   the contract, and a later analysis build may break that edge rather than
  //   one inside the body. A carry chained from one call site to the next
  //   forces a break somewhere on its loop, so the returned value could then
  //   contradict output_shardings.
  builder.setInsertionPoint(movedReturnOp);
  SmallVector<Value> yielded;
  for (auto [operand, partitioning] :
       llvm::zip_equal(movedReturnOp->getOpOperands(), outputPartitionings)) {
    if (!partitioning || operand.get().getDefiningOp<AnchorPartitioningOp>()) {
      yielded.push_back(operand.get());
      continue;
    }
    // Name the contract's own axis groups, not fresh products of them.
    SmallVector<Value> groups;
    for (const auto &dimSymbols : *partitioning) {
      if (dimSymbols.size() == 1) {
        groups.push_back(orderedPartitioningAxes[symbolToPartitioningAxisIdx.at(
            dimSymbols.front())]);
      } else {
        groups.push_back(getDimensionAxisGroup(dimSymbols, axisAnalysis,
                                               axisBuilder, axisLoc,
                                               symbolToLogicalAxis));
      }
    }
    Value returned = operand.get();
    if (auto broken = reshardedToArgument.find(operand.getOperandNumber());
        broken != reshardedToArgument.end())
      returned = buildReshardPoint(builder, movedReturnOp.getLoc(), returned,
                                   broken->second);
    yielded.push_back(builder.create<AnchorPartitioningOp>(
        movedReturnOp.getLoc(), returned.getType(), returned, groups));
  }
  auto yieldOp =
      builder.create<DistributedYieldOp>(movedReturnOp.getLoc(), yielded);
  axisAnalysis.markRewrite(movedReturnOp, yieldOp);
  movedReturnOp.erase();

  // Axis ops go before the module's first op. When that op is this function,
  // its replacement takes over as the anchor, so the insertion point outlives
  // the erase.
  if (axisBuilder.getInsertionPoint() == Block::iterator(mainFunc)) {
    axisBuilder.setInsertionPoint(distributedFunction);
  }
  mainFunc.erase();
  return success();
}

struct ConvertMainToDistributedFunctionPass
    : public impl::ConvertMainToDistributedFunctionPassBase<
          ConvertMainToDistributedFunctionPass> {
  using ConvertMainToDistributedFunctionPassBase::
      ConvertMainToDistributedFunctionPassBase;

  llvm::DenseMap<axis::AxisSymbol, TV_AxisFactor> symbolToLogicalAxis;
  std::optional<OpBuilder> axisBuilder;
  std::optional<Location> axisLoc;

  // What every call site of one callee shares: the callee's global argument
  // and result axes, as per-dimension factor-group values ready for casts.
  struct CalleeBinding {
    SmallVector<std::optional<TensorPartitioningAxes>> argDims, resultDims;
    SmallVector<SmallVector<Value>> argGroups, resultGroups;
  };
  llvm::DenseMap<Operation *, CalleeBinding> calleeBindings;

  // Computes a callee's binding once, from the analysis, for all its calls.
  FailureOr<CalleeBinding *>
  getCalleeBinding(DistributedFunctionOp callee,
                   ShardyLogicalAxisAnalysis &axisAnalysis) {
    auto [it, inserted] = calleeBindings.try_emplace(callee);
    CalleeBinding &binding = it->second;
    if (!inserted) {
      return &binding;
    }
    auto bind = [&](Value value, auto &dimsList, auto &groupsList) {
      std::optional<TensorPartitioningAxes> dims;
      SmallVector<Value> groups;
      if (isa<RankedTensorType>(value.getType())) {
        dims = axisAnalysis.getProducerTensorPartitionDims(value);
        if (!dims) {
          return false;
        }
        groups = getAxisGroups(*dims, axisAnalysis, *axisBuilder, *axisLoc,
                               symbolToLogicalAxis);
      }
      dimsList.push_back(std::move(dims));
      groupsList.push_back(std::move(groups));
      return true;
    };
    Block &body = callee.getBody().front();
    for (BlockArgument arg : body.getArguments()) {
      if (!bind(arg, binding.argDims, binding.argGroups)) {
        callee.emitError() << "missing partitioning mapping for argument "
                           << arg.getArgNumber();
        return failure();
      }
    }
    for (Value returned : body.getTerminator()->getOperands()) {
      if (!bind(returned, binding.resultDims, binding.resultGroups)) {
        callee.emitError() << "missing partitioning mapping for a result";
        return failure();
      }
    }
    return &binding;
  }

  // Replaces a call with a localized distributed call: local operands and
  // results bound to the callee's own axes, with casts to and from the
  // surrounding global values. The call shares the callee's sharding
  // metadata, since both index the same partitioning axes.
  LogicalResult localizeCall(func::CallOp call,
                             ShardyLogicalAxisAnalysis &axisAnalysis) {
    auto callee = SymbolTable::lookupNearestSymbolFrom<DistributedFunctionOp>(
        call, call.getCalleeAttr());
    if (!callee) {
      return call.emitError() << "call to a non-distributed function";
    }
    auto binding = getCalleeBinding(callee, axisAnalysis);
    if (failed(binding)) {
      return failure();
    }
    OpBuilder builder(call);

    SmallVector<Value> localOperands;
    for (auto [idx, operand] : llvm::enumerate(call.getOperands())) {
      if (!(*binding)->argDims[idx]) {
        localOperands.push_back(operand);
        continue;
      }
      localOperands.push_back(
          builder
              .create<DistributedCastGlobalToLocalOp>(
                  call.getLoc(),
                  getLocalTensorType(cast<RankedTensorType>(operand.getType()),
                                     *(*binding)->argDims[idx]),
                  operand, (*binding)->argGroups[idx])
              .getOutput());
    }

    SmallVector<Type> localResultTypes;
    for (auto [idx, result] : llvm::enumerate(call.getResults())) {
      localResultTypes.push_back(
          (*binding)->resultDims[idx]
              ? getLocalTensorType(cast<RankedTensorType>(result.getType()),
                                   *(*binding)->resultDims[idx])
              : result.getType());
    }

    auto localCall = builder.create<DistributedCallOp>(
        call.getLoc(), localResultTypes, call.getCalleeAttr(), localOperands,
        callee.getPartitioningAxes(), callee.getArgumentShardingsAttr(),
        callee.getOutputShardingsAttr(), call.getArgAttrsAttr(),
        call.getResAttrsAttr());
    axisAnalysis.markRewrite(call, localCall);

    for (auto [idx, result] : llvm::enumerate(call.getResults())) {
      Value replacement = localCall.getResult(idx);
      if ((*binding)->resultDims[idx]) {
        replacement = builder
                          .create<DistributedCastLocalToGlobalOp>(
                              call.getLoc(), result.getType(), replacement,
                              (*binding)->resultGroups[idx])
                          .getOutput();
      }
      result.replaceAllUsesWith(replacement);
    }
    call.erase();
    return success();
  }

  // Localizes every call, after all functions are converted, since a call
  // verifies against a distributed function.
  LogicalResult localizeCalls(ModuleOp moduleOp,
                              ShardyLogicalAxisAnalysis &axisAnalysis) {
    SmallVector<func::CallOp> calls;
    moduleOp.walk([&](func::CallOp call) { calls.push_back(call); });
    for (func::CallOp call : calls) {
      if (failed(localizeCall(call, axisAnalysis))) {
        return failure();
      }
    }
    return success();
  }

  // Converts main and every function it transitively calls, leaving
  // already-converted distributed functions unchanged.
  void runOnOperation() override {
    ModuleOp moduleOp = getOperation();

    // The pass reads only operator sharding rules from Shardy and would
    // silently ignore any other Shardy IR.
    if (Operation *shardy = findShardyIR(moduleOp)) {
      shardy->emitError() << "Shardy IR other than sdy.sharding_rule reaches "
                             "convert-main-to-distributed-function; run "
                             "distributed-strip-shardy first";
      signalPassFailure();
      return;
    }

    // The options are the single source of truth for every later analysis
    // build, so they are recorded before anything else can return.
    auto recordFlag = [&](StringRef name, bool enabled) {
      if (enabled) {
        moduleOp->setAttr(name, UnitAttr::get(moduleOp.getContext()));
      } else {
        moduleOp->removeAttr(name);
      }
    };
    recordFlag(kDeriveOperatorsAttr, deriveOperators);
    recordFlag(kLocalEdgeBreaksAttr, localEdgeBreaks);
    // A module converted before keeps its threshold unless the option is
    // given, so that its recorded strings stay on the frontiers they came from.
    if (decimationThreshold.hasValue() ||
        !moduleOp->hasAttr(kDecimationThresholdAttr))
      moduleOp->setAttr(
          kDecimationThresholdAttr,
          IntegerAttr::get(IntegerType::get(moduleOp.getContext(), 64),
                           decimationThreshold));

    const auto &mainFunctionAnalysis = getAnalysis<FindMainFunctionAnalysis>();
    if (!mainFunctionAnalysis.isValid()) {
      if (!mainFunctionAnalysis.hasMainFunction()) {
        emitWarning(moduleOp.getLoc())
            << "no main function found; skipping pass";
        return;
      }
      emitError(moduleOp.getLoc()) << "failed to find main function";
      signalPassFailure();
      return;
    }

    Operation *mainScopeOp = mainFunctionAnalysis.getMainFunctionOp();
    auto mainFunc = dyn_cast<func::FuncOp>(mainScopeOp);
    if (!mainFunc) {
      return;
    }

    Block *mainBlock = mainFunctionAnalysis.getMainBlock();
    if (!mainBlock) {
      emitError(mainFunc.getLoc()) << "main function has no body";
      signalPassFailure();
      return;
    }

    axisBuilder = OpBuilder(moduleOp.getContext());
    axisBuilder->setInsertionPointToStart(&moduleOp.getBodyRegion().front());
    axisLoc = mainFunc.getLoc();

    // An op left undescribed can make the analysis below fail, so this warning
    // comes before it and covers every function body.
    for (auto func : moduleOp.getOps<func::FuncOp>())
      if (!func.isExternal())
        for (Operation &op : func.getBody().front())
          warnIfRuleLeavesFactorsUndescribed(&op);

    const auto &mainAxisAnalysis = withRecordedChoices(
        getAnalysis<MainFunctionShardyLogicalAxisAnalysis>());
    if (!mainAxisAnalysis.isValid()) {
      emitError(mainFunc.getLoc())
          << "failed to build module-scoped main logical axis analysis";
      signalPassFailure();
      return;
    }

    auto axisAnalysis = mainAxisAnalysis.getAnalysis();
    if (verifyShardingCoverage && failed(axisAnalysis.verifyCoverage())) {
      signalPassFailure();
      return;
    }

    if (reportBreaks) {
      axisAnalysis.printBreakReport(llvm::errs());
    }

    // Snapshot the functions first: conversion erases the analyzed ops.
    SmallVector<func::FuncOp> funcs;
    for (Operation *func : axisAnalysis.getAnalyzedFunctions()) {
      funcs.push_back(cast<func::FuncOp>(func));
    }

    // The analysis describes the ops of each function body, not those nested
    // in their regions.
    for (func::FuncOp func : funcs) {
      for (Operation &op : func.getBody().front()) {
        warnIfCustomRuleReductionsAreAdditions(&op);
      }
    }

    // Dump before any rewriting below, so the output reflects analysis of
    // Shardy IR and remains available even if a later step fails.
    if (dumpValueAxes || dumpOperationAxes) {
      for (func::FuncOp func : funcs) {
        if (dumpValueAxes) {
          distributed::dumpValueAxes(llvm::errs(), &func.getBody().front(),
                                     axisAnalysis);
        }
        if (dumpOperationAxes) {
          distributed::dumpOperationAxes(llvm::errs(), &func.getBody().front(),
                                         axisAnalysis);
        }
      }
    }

    for (func::FuncOp func : funcs) {
      if (failed(convertFunctionToDistributedFunction(
              moduleOp, func, axisAnalysis, *axisBuilder, *axisLoc,
              symbolToLogicalAxis))) {
        signalPassFailure();
        return;
      }
    }
    if (failed(localizeCalls(moduleOp, axisAnalysis))) {
      signalPassFailure();
      return;
    }
    hoistAxisMetadata(moduleOp);
  }

  // Moves the axis metadata at the top of each distributed function body (an
  // anchor's factors, written inside the body) to module scope, where the
  // pipeline's CSE merges it with the module's own, leaving one
  // GetPhysicalMeshAxes for the search.
  static void hoistAxisMetadata(ModuleOp moduleOp) {
    Operation *moduleFront = &moduleOp.getBody()->front();
    moduleOp.walk([&](DistributedFunctionOp function) {
      for (Operation &op :
           llvm::make_early_inc_range(function.getBody().front())) {
        if (op.hasTrait<OpTrait::enzyme::axis::MetadataTrait>()) {
          op.moveBefore(moduleFront);
        }
      }
    });
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
