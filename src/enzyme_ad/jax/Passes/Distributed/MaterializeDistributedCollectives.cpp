#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Operation.h"

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/MainFunctionAnalysis.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ShardyLogicalAxisAnalysis.h"

#include <optional>

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_MATERIALIZEDISTRIBUTEDCOLLECTIVESPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

using TV_AxisFactor = mlir::TypedValue<mlir::enzyme::axis::AxisFactorType>;
using TV_Axis = mlir::TypedValue<mlir::enzyme::axis::AxisTypeInterface>;
using TV_FactorGroup = mlir::TypedValue<mlir::enzyme::axis::FactorGroupType>;

// Converts typed SSA ranges to Value ranges for axis helper builders.
template <typename RangeT>
static llvm::SmallVector<Value> asValues(const RangeT &groups) {
  llvm::SmallVector<Value> values;
  values.reserve(groups.size());
  for (Value group : groups) {
    values.push_back(group);
  }
  return values;
}

// Removes reshard points after we have committed to rebuilding them: each
// dimension they reshard left distinct symbols on the producer and consumer
// sides, so the conflict detection below places a collective on that edge
// exactly when the sides differ.
static void removeExistingReshards(Operation *scopeOp) {
  std::vector<Operation *> toRemove;
  scopeOp->walk([&](Operation *op) {
    if (isReshardPoint(op)) {
      toRemove.push_back(op);
      op->getResult(0).replaceAllUsesWith(op->getOperand(0));
    }
  });
  for (Operation *op : toRemove) {
    op->erase();
  }
}

struct MaterializeDistributedCollectivesPass
    : public impl::MaterializeDistributedCollectivesPassBase<
          MaterializeDistributedCollectivesPass> {
  using MaterializeDistributedCollectivesPassBase::
      MaterializeDistributedCollectivesPassBase;

  struct ShardConflict {
    // An op result or a function argument.
    Value value;
    Operation *owner() {
      return value.getDefiningOp() ? value.getDefiningOp()
                                   : value.getParentBlock()->getParentOp();
    }
    OpShardingRuleAndReductionKind shardingRule;
    llvm::SmallVector<llvm::SmallVector<axis::AxisSymbol>>
        producerPartitioningAxes;
    RankedTensorType globalType;
    llvm::SmallVector<axis::AxisSymbol> reductionAxes;
    llvm::SmallVector<OpOperand *> conflictingUses;
    llvm::SmallVector<OpOperand *> nonConflictingUses;
    Value currentValue;
    RankedTensorType currentValueType;
  };

  llvm::DenseMap<axis::AxisSymbol, TV_AxisFactor> symbolToLogicalAxis;
  ShardyLogicalAxisAnalysis axisAnalysis;
  // The axes each terminator operand is returned with, which are the
  // function's result axes (see recordReturnedAxes).
  llvm::DenseMap<OpOperand *,
                 ShardyLogicalAxisAnalysis::TensorAxesToPartitionAxes>
      returnedAxes;
  std::optional<OpBuilder> axisBuilder;
  std::optional<Location> axisLoc;

  // Lazily materializes one axis value for each logical symbol: a
  // LogicalMeshAxesOp, or a DeviceLocalAxisOp for a symbol that must never be
  // sharded across the mesh. Keeping the latter in each tensor's axes, rather
  // than omitting them, preserves the position of every factor within its
  // dimension.
  TV_AxisFactor getOrCreateLogicalAxisForSymbol(axis::AxisSymbol symbol) {
    auto it = symbolToLogicalAxis.find(symbol);
    if (it != symbolToLogicalAxis.end()) {
      return it->second;
    }
    auto asFactor =
        createLogicalAxisFactor(symbol, axisAnalysis, *axisBuilder, *axisLoc);
    symbolToLogicalAxis[symbol] = asFactor;
    return asFactor;
  }

  // Collects logical-axis factors for one tensor partitioning dimension list.
  llvm::SmallVector<TV_AxisFactor>
  getLogicalAxesForSymbols(llvm::ArrayRef<axis::AxisSymbol> symbols) {
    llvm::SmallVector<TV_AxisFactor> logicalAxes;
    logicalAxes.reserve(symbols.size());
    for (const auto &symbol : symbols) {
      logicalAxes.push_back(getOrCreateLogicalAxisForSymbol(symbol));
    }
    return logicalAxes;
  }

  // Builds one positional factor group per tensor dimension for a tensor view
  // cast. Each group preserves the logical-axis provenance of that dimension.
  SmallVector<Value> getTensorPartitioningAxisGroups(
      llvm::ArrayRef<llvm::SmallVector<axis::AxisSymbol>> partitioningAxes) {
    SmallVector<Value> partitioningAxisGroups;
    partitioningAxisGroups.reserve(partitioningAxes.size());
    for (const auto &dimensionAxes : partitioningAxes) {
      auto factors = getLogicalAxesForSymbols(dimensionAxes);
      partitioningAxisGroups.push_back(axis::viewFactorsAsProduct(
          asValues(factors), *axisBuilder, *axisLoc));
    }
    return partitioningAxisGroups;
  }

  // Reuse distributed.function's serialized logical-axis factors so every
  // materialized cast and collective shares its existing SSA axis anchors.
  LogicalResult seedLogicalAxesFromFunction(DistributedFunctionOp function) {
    auto partitioningAxes = function.getPartitioningAxes();
    auto seedValue = [&](Value value, IndexedTensorShardingAttr sharding) {
      if (!isa<RankedTensorType>(value.getType())) {
        return success();
      }

      std::optional<ShardyLogicalAxisAnalysis::TensorAxesToPartitionAxes>
          maybePartitioning =
              axisAnalysis.getProducerTensorPartitionDims(value);
      if (!maybePartitioning || maybePartitioning->size() !=
                                    sharding.getDimPartitioningAxes().size()) {
        function.emitError()
            << "failed to align function sharding metadata with logical axes";
        return failure();
      }

      for (auto [dimIdx, symbolsAndAxisIndices] :
           llvm::enumerate(llvm::zip_equal(
               *maybePartitioning, sharding.getDimPartitioningAxes()))) {
        auto &[symbols, axisIndices] = symbolsAndAxisIndices;
        if (symbols.size() != axisIndices.size()) {
          function.emitError()
              << "function sharding metadata does not match logical-axis "
                 "basis (dim "
              << dimIdx << " of " << value << ": fresh analysis has "
              << symbols.size()
              << " unshardable-filtered symbols, frozen metadata has "
              << axisIndices.size() << " axis indices)";
          return failure();
        }
        for (auto [symbol, axisIndex] :
             llvm::zip_equal(symbols, axisIndices.asArrayRef())) {
          if (axisIndex < 0 ||
              axisIndex >= static_cast<int64_t>(partitioningAxes.size())) {
            function.emitError()
                << "function sharding metadata references an invalid axis";
            return failure();
          }
          auto factorGroup =
              dyn_cast<TV_FactorGroup>(partitioningAxes[axisIndex]);
          if (!factorGroup) {
            function.emitError()
                << "function sharding metadata references a non-factor axis";
            return failure();
          }
          auto factors = axis::getProductProvenanceFactors(factorGroup);
          if (failed(factors) || factors->size() != 1) {
            function.emitError()
                << "function partitioning axis must have one logical factor";
            return failure();
          }
          TV_AxisFactor factor = factors->front();
          if (failed(axisAnalysis.assignLogicalAxis(symbol, factor))) {
            return failure();
          }
          // assignLogicalAxis has rejected a factor that cannot anchor the
          // symbol's class alongside the existing anchors.
          symbolToLogicalAxis.try_emplace(symbol, factor);
        }
      }
      return success();
    };

    for (auto [argument, sharding] :
         llvm::zip_equal(function.getBody().front().getArguments(),
                         function.getArgumentShardings().getShardings())) {
      if (failed(seedValue(argument, sharding))) {
        return failure();
      }
    }

    auto yield = dyn_cast<DistributedYieldOp>(
        function.getBody().front().getTerminator());
    if (!yield || yield.getNumOperands() !=
                      function.getOutputShardings().getShardings().size()) {
      function.emitError() << "failed to align function results with sharding "
                              "metadata";
      return failure();
    }
    for (auto [operand, sharding] :
         llvm::zip_equal(yield.getOperands(),
                         function.getOutputShardings().getShardings())) {
      if (failed(seedValue(operand, sharding))) {
        return failure();
      }
    }
    return success();
  }

  // Builds a local-type-aware axis product for collective mapping operands.
  TV_FactorGroup toLocallyTypedAxisProduct(
      RankedTensorType localType,
      llvm::ArrayRef<llvm::SmallVector<axis::AxisSymbol>> partitioningAxes) {
    assert(localType.getRank() == partitioningAxes.size() &&
           "local type and partitioning axes must have the same rank");
    llvm::SmallVector<TV_AxisFactor> factors;
    for (auto [axisIndex, axisSymbols] : llvm::enumerate(partitioningAxes)) {
      // axisSymbols may legitimately be empty for a dimension whose only
      // symbol was excluded as unshardable -- getLogicalAxesForSymbols({})
      // and the localAxisFactor below both already handle that correctly.
      auto logicalAxes = getLogicalAxesForSymbols(axisSymbols);
      factors.append(logicalAxes.begin(), logicalAxes.end());

      auto localAxis = axisBuilder->create<mlir::enzyme::axis::AxisGetAxisOp>(
          *axisLoc, localType, axisIndex);
      llvm::SmallVector<TV_Axis> localAxes = {localAxis.getAxis()};
      auto localAxisFactor =
          axis::viewAxesAsFactors(localAxes, *axisBuilder, *axisLoc);
      factors.push_back(localAxisFactor.front());
    }

    auto factorGroup = axisBuilder->create<mlir::enzyme::axis::AxisProductOp>(
        *axisLoc, asValues(factors));
    return factorGroup.getProduct();
  }

  // Computes mesh factor-group operands from partitioning symbols.
  TV_FactorGroup getMeshForTensorPartitioning(
      llvm::ArrayRef<llvm::SmallVector<axis::AxisSymbol>> partitioningAxes) {
    llvm::SmallVector<llvm::SmallVector<TV_AxisFactor>> logicalAxes;
    logicalAxes.reserve(partitioningAxes.size());
    for (const auto &axis : partitioningAxes) {
      logicalAxes.push_back(getLogicalAxesForSymbols(axis));
    }
    auto product = axisBuilder->create<mlir::enzyme::axis::AxisProductOp>(
        *axisLoc, asValues(flattenNested(logicalAxes)));
    return product.getProduct();
  }

  // Records the axes of every value `function` returns, as the function's
  // result axes. A terminator has no sharding rule of its own, so once a
  // reshard point feeding it is erased, these are the only record of the axes
  // the result must be delivered in, which may differ from the reshard
  // point's input's.
  void recordReturnedAxes(DistributedFunctionOp function) {
    for (OpOperand &operand :
         function.getBody().front().getTerminator()->getOpOperands()) {
      if (std::optional<ShardyLogicalAxisAnalysis::TensorAxesToPartitionAxes>
              axes =
                  axisAnalysis.getProducerTensorPartitionDims(operand.get())) {
        returnedAxes[&operand] = std::move(*axes);
      }
    }
  }

  // The axes a use consumes its operand with:
  // - a terminator operand: the function's result axes;
  // - a read from a nested op, such as a reducer capturing a top-level value:
  //   no axes, and fully reduced. The nested op has no sharding rule, so every
  //   device evaluates it on the whole value;
  // - otherwise the consuming op's own view.
  std::optional<ShardyLogicalAxisAnalysis::TensorAxesToPartitionAxes>
  getConsumerAxes(OpOperand &use) {
    if (auto it = returnedAxes.find(&use); it != returnedAxes.end()) {
      return it->second;
    }
    if (use.getOwner()->getBlock() != use.get().getParentBlock()) {
      auto type = dyn_cast<RankedTensorType>(use.get().getType());
      if (!type) {
        return std::nullopt;
      }
      return ShardyLogicalAxisAnalysis::TensorAxesToPartitionAxes(
          type.getRank());
    }
    return axisAnalysis.getTensorPartitionDims(use);
  }

  // The op of the function body that holds `use`: the owner itself, or for a
  // read from a nested op, its ancestor. Rewrites of the use go before it, so
  // that collectives and casts stay at the top level.
  static Operation *getReaderInBlock(OpOperand &use) {
    Operation *reader =
        use.get().getParentBlock()->findAncestorOpInBlock(*use.getOwner());
    assert(reader && "a value of the body is used only within it");
    return reader;
  }

  // Scans SSA uses to find sharding conflicts and reduction requirements.
  std::vector<ShardConflict> collectShardConflicts(Block *mainBlock) {
    std::vector<ShardConflict> conflicts;

    // Records `value`'s uses whose consumer view of the sharding differs from
    // the producer's. Unshardable axes (e.g. the sliced-away layer axis of a
    // static per-layer stablehlo.slice) stay in the partitioning axes, but must
    // never be treated as a real sharding conflict needing a collective, so
    // conflicts are decided on the shardable axes alone.
    auto collectFor =
        [&](Value value,
            const ShardyLogicalAxisAnalysis::TensorAxesToPartitionAxes
                &producerAxes,
            llvm::SmallVector<axis::AxisSymbol> reductionAxes,
            OpShardingRuleAndReductionKind shardingRule) {
          auto producerShardableAxes =
              axisAnalysis.excludeUnshardable(producerAxes);

          ShardConflict conflict;
          conflict.value = value;
          conflict.shardingRule = shardingRule;
          conflict.producerPartitioningAxes = producerAxes;
          conflict.globalType = dyn_cast<RankedTensorType>(value.getType());
          conflict.reductionAxes = std::move(reductionAxes);

          for (OpOperand &use : value.getUses()) {
            auto maybeConsumerSharded = getConsumerAxes(use);
            auto isReturn =
                isa<func::ReturnOp, distributed::DistributedYieldOp>(
                    use.getOwner());
            if (!maybeConsumerSharded && !isReturn) {
              use.getOwner()->emitRemark("Found non-sharded use of value ")
                  << value;
              continue;
            }
            bool conflicting =
                maybeConsumerSharded &&
                producerShardableAxes !=
                    axisAnalysis.excludeUnshardable(*maybeConsumerSharded);
            if (conflicting) {
              conflict.conflictingUses.push_back(&use);
            } else {
              conflict.nonConflictingUses.push_back(&use);
            }
          }

          if (!conflict.conflictingUses.empty() ||
              !conflict.reductionAxes.empty()) {
            conflicts.push_back(std::move(conflict));
          }
        };

    // A function argument's axes differ from a consumer's where the two were
    // kept apart: across an erased reshard point, or at a break where
    // propagation left a conflicting edge unmerged. Such a use needs a
    // collective like any op result's.
    for (BlockArgument arg : mainBlock->getArguments()) {
      auto axes = axisAnalysis.getTensorPartitionDims(arg);
      if (axes) {
        collectFor(arg, *axes, {}, OpShardingRuleAndReductionKind());
      }
    }

    for (Operation &op : mainBlock->getOperations()) {
      for (OpResult result : op.getResults()) {
        auto maybeProducerSharded = axisAnalysis.getTensorPartitionDims(result);
        if (!maybeProducerSharded) {
          op.emitRemark("Found non-sharded result number ")
              << result.getResultNumber() << " of op " << op;
          continue;
        }
        collectFor(result, *maybeProducerSharded,
                   axisAnalysis.excludeUnshardable(
                       axisAnalysis.getReductionAxes(result)),
                   getOrSynthesizeOpShardingRule(result.getOwner()));
      }
    }
    return conflicts;
  }

  // Rewrites one operand use, always routing it through something that
  // implements PartitioningAnchorOpInterface: a real cast when the scope
  // genuinely changes (local collective result -> global consumer type), or
  // an AnchorPartitioningOp when it doesn't (the types already coincide, but
  // the edge still needs a legible anchor -- see Ops.td's rule of thumb
  // above DistributedCastGlobalToLocalOp). Never leave a collective's bare
  // Await result feeding a consumer directly: passes downstream (e.g.
  // PerDeviceLowering, which reads a collective's layouts from the anchors
  // around it) trust every collective boundary to be anchored this way, and an
  // un-anchored same-type edge is indistinguishable from a genuinely
  // un-bookended chain to them.
  void rewriteUseWithValue(
      OpBuilder &builder, Location loc, OpOperand *use, Value replacement,
      llvm::ArrayRef<llvm::SmallVector<axis::AxisSymbol>> partitioningAxes) {
    Type expectedUseType = use->get().getType();
    Value valueForUse = replacement;
    builder.setInsertionPoint(getReaderInBlock(*use));
    if (isa<RankedTensorType>(valueForUse.getType()) &&
        isa<RankedTensorType>(expectedUseType)) {
      auto partitioningAxisGroups =
          getTensorPartitioningAxisGroups(partitioningAxes);
      if (valueForUse.getType() != expectedUseType) {
        valueForUse =
            builder
                .create<DistributedCastLocalToGlobalOp>(
                    loc, expectedUseType, valueForUse, partitioningAxisGroups)
                .getOutput();
      } else {
        valueForUse = builder
                          .create<AnchorPartitioningOp>(loc, valueForUse,
                                                        partitioningAxisGroups)
                          .getOutput();
      }
    } else if (valueForUse.getType() != expectedUseType) {
      valueForUse = builder
                        .create<UnrealizedConversionCastOp>(
                            loc, expectedUseType, valueForUse)
                        .getResult(0);
    }
    use->set(valueForUse);
  }

  // Builds one distributed collective+await pair, cloning reduction regions.
  Value createCollectiveForConflict(
      OpBuilder &builder, ShardConflict &conflict, TV_FactorGroup lhsMesh,
      TV_FactorGroup lhsDims, TV_FactorGroup rhsMesh, TV_FactorGroup rhsDims,
      Type collectiveOutputType, Value collectiveInput,
      llvm::ArrayRef<TV_AxisFactor> collectiveReductionDims) {
    llvm::SmallVector<Value> reductionGroupValues;
    mlir::enzyme::axis::AxisMapOp mapping;
    {
      // axis.product/axis.map are pure metadata and go where the guard places
      // them, while the collective and await ops below stay at the builder's
      // position.
      axis::IsolatedScopeGuard isolatedScope(builder);
      if (!collectiveReductionDims.empty()) {
        auto reductionGroup =
            builder
                .create<mlir::enzyme::axis::AxisProductOp>(
                    conflict.value.getLoc(), asValues(collectiveReductionDims))
                .getProduct();
        reductionGroupValues.push_back(reductionGroup);
      }

      mapping = builder.create<mlir::enzyme::axis::AxisMapOp>(
          conflict.value.getLoc(), ValueRange{lhsDims}, ValueRange{rhsDims});
    }
    auto collectiveAndAwait =
        mlir::enzyme::distributed::createCollectiveAndAwait(
            builder, conflict.value.getLoc(), collectiveInput, lhsMesh, rhsMesh,
            ValueRange(reductionGroupValues), mapping.getMap(),
            collectiveOutputType);

    if (!collectiveReductionDims.empty()) {
      if (!conflict.globalType) {
        conflict.owner()->emitError()
            << "expected ranked tensor type when materializing reduction "
               "collective";
        return Value();
      }
      auto *reductionBody = conflict.shardingRule.getReductionBody(
          conflict.globalType.getElementType());
      if (!reductionBody) {
        conflict.owner()->emitError()
            << "expected reduction body metadata when materializing reduction "
               "collective";
        return Value();
      }
      IRMapping mapper;
      reductionBody->cloneInto(
          &collectiveAndAwait.collective.getReductionBodies()[0], mapper);
    }

    return collectiveAndAwait.await.getValue();
  }

  // The one layout every use of `conflict` reads, when all of them conflict
  // with the producer's and agree with each other; empty otherwise. The
  // layouts must agree in full, device-local symbols included, since the
  // fused collective has one output layout and each use is cast from it.
  std::optional<ShardyLogicalAxisAnalysis::TensorAxesToPartitionAxes>
  getSoleConflictingLayout(ShardConflict &conflict) {
    if (conflict.conflictingUses.empty() ||
        !conflict.nonConflictingUses.empty()) {
      return std::nullopt;
    }
    auto layout = getConsumerAxes(*conflict.conflictingUses.front());
    for (OpOperand *use : llvm::drop_begin(conflict.conflictingUses)) {
      if (getConsumerAxes(*use) != layout) {
        return std::nullopt;
      }
    }
    return layout;
  }

  // Materializes each reduction and updates the conflict state:
  // - when every use reads one conflicting layout, a single collective
  //   reduces into that layout and feeds the uses directly. Its output may
  //   hold a reduced mesh digit, so the search prices it as the
  //   reduce-scatter (or whatever the decomposer picks) that the lowering
  //   emits. It sits right after the producer, where the reduction would,
  //   so its result is held from there to the readers, even when the
  //   readers' layout is the larger one (a gather);
  // - otherwise the reduction keeps the producer's layout (an all-reduce),
  //   and materializeCollectivesForConflicts chains a relayout for each
  //   conflicting use.
  LogicalResult
  materializeCollectivesForReductions(ModuleOp moduleOp,
                                      std::vector<ShardConflict> &conflicts) {
    OpBuilder builder(moduleOp.getContext());

    for (ShardConflict &conflict : conflicts) {
      if (!conflict.globalType) {
        conflict.owner()->emitError()
            << "Found non-ranked tensor type for sharded value "
            << conflict.value;
        return failure();
      }

      auto localType = getLocalTensorType(conflict.globalType,
                                          conflict.producerPartitioningAxes);
      builder.setInsertionPointAfterValue(conflict.value);
      auto partitioningAxisGroups =
          getTensorPartitioningAxisGroups(conflict.producerPartitioningAxes);
      auto localCast = builder.create<DistributedCastGlobalToLocalOp>(
          conflict.value.getLoc(), localType, conflict.value,
          partitioningAxisGroups);
      conflict.currentValue = localCast.getOutput();
      conflict.currentValueType = localType;

      if (conflict.reductionAxes.empty()) {
        continue;
      }

      auto reductionDims = getLogicalAxesForSymbols(conflict.reductionAxes);
      auto lhsDims = toLocallyTypedAxisProduct(
          localType, conflict.producerPartitioningAxes);
      llvm::SmallVector<llvm::SmallVector<axis::AxisSymbol>>
          lhsPartitioningAxes(conflict.producerPartitioningAxes.begin(),
                              conflict.producerPartitioningAxes.end());
      lhsPartitioningAxes.push_back(llvm::SmallVector<axis::AxisSymbol>(
          conflict.reductionAxes.begin(), conflict.reductionAxes.end()));
      auto lhsMesh = getMeshForTensorPartitioning(lhsPartitioningAxes);

      if (auto consumerAxes = getSoleConflictingLayout(conflict)) {
        auto consumerLocalType =
            getLocalTensorType(conflict.globalType, *consumerAxes);
        auto consumerDims =
            toLocallyTypedAxisProduct(consumerLocalType, *consumerAxes);
        auto consumerMesh = getMeshForTensorPartitioning(*consumerAxes);
        Value reducedValue = createCollectiveForConflict(
            builder, conflict, lhsMesh, lhsDims, consumerMesh, consumerDims,
            consumerLocalType, conflict.currentValue, reductionDims);
        if (!reducedValue) {
          return failure();
        }
        for (OpOperand *use : conflict.conflictingUses) {
          rewriteUseWithValue(builder, conflict.value.getLoc(), use,
                              reducedValue, *consumerAxes);
        }
        conflict.conflictingUses.clear();
        conflict.reductionAxes.clear();
        conflict.currentValue = reducedValue;
        conflict.currentValueType = consumerLocalType;
        continue;
      }

      auto rhsMesh =
          getMeshForTensorPartitioning(conflict.producerPartitioningAxes);
      Value reducedValue = createCollectiveForConflict(
          builder, conflict, lhsMesh, lhsDims, rhsMesh, lhsDims, localType,
          conflict.currentValue, reductionDims);
      if (!reducedValue) {
        return failure();
      }

      conflict.currentValue = reducedValue;
      conflict.reductionAxes.clear();

      if (conflict.conflictingUses.empty()) {
        continue;
      }

      // A conflicting use makes materializeCollectivesForConflicts chain a
      // second (layout) collective directly off this reduction collective's
      // own await result, with no cast in between.
      // PerDeviceLowering assumes every collective is "bookended" by a cast:
      // that's its only anchor for a tensor dimension's declared factor
      // order. Round-trip through a cast pair using the exact same
      // partitioning-axis operands as the local cast above, so the next
      // collective sees a properly-anchored producer. The round trip is a
      // pure relabeling (no data movement -- see this project's "same
      // materialization" invariant), and gets folded back away by
      // DistributedCastGlobalToLocalOp/CastLocalToGlobalOp's own
      // canonicalization pattern once nothing downstream still needs the
      // anchor.
      // The pair must dominate every conflicting reader, so it goes directly
      // after the reduction's Await.
      builder.setInsertionPointAfterValue(reducedValue);
      auto globalCast = builder.create<DistributedCastLocalToGlobalOp>(
          conflict.value.getLoc(), conflict.globalType, reducedValue,
          partitioningAxisGroups);
      auto relocalCast = builder.create<DistributedCastGlobalToLocalOp>(
          conflict.value.getLoc(), localType, globalCast.getOutput(),
          partitioningAxisGroups);
      conflict.currentValue = relocalCast.getOutput();
    }

    return success();
  }

  // Materializes layout-only collectives for use-sites that still conflict.
  LogicalResult
  materializeCollectivesForConflicts(ModuleOp moduleOp,
                                     std::vector<ShardConflict> &conflicts) {
    OpBuilder builder(moduleOp.getContext());

    for (ShardConflict &conflict : conflicts) {
      if (!conflict.currentValue || !conflict.globalType ||
          !conflict.currentValueType) {
        conflict.owner()->emitError()
            << "missing conflict state before layout collective "
               "materialization";
        return failure();
      }
      // A reduction fused into its readers' layout has already fed them.
      if (conflict.conflictingUses.empty() &&
          conflict.nonConflictingUses.empty()) {
        continue;
      }

      auto lhsMesh =
          getMeshForTensorPartitioning(conflict.producerPartitioningAxes);
      auto lhsDims = toLocallyTypedAxisProduct(
          conflict.currentValueType, conflict.producerPartitioningAxes);

      for (OpOperand *use : conflict.nonConflictingUses) {
        rewriteUseWithValue(builder, conflict.value.getLoc(), use,
                            conflict.currentValue,
                            conflict.producerPartitioningAxes);
      }

      for (OpOperand *use : conflict.conflictingUses) {
        builder.setInsertionPoint(getReaderInBlock(*use));
        auto rhsPartitioningAxes = getConsumerAxes(*use);
        if (!rhsPartitioningAxes) {
          use->getOwner()->emitError()
              << "missing partitioning axes for conflicting use";
          return failure();
        }

        auto rhsLocalType =
            getLocalTensorType(conflict.globalType, *rhsPartitioningAxes);
        auto rhsDims =
            toLocallyTypedAxisProduct(rhsLocalType, *rhsPartitioningAxes);
        auto rhsMesh = getMeshForTensorPartitioning(*rhsPartitioningAxes);
        Value collective = createCollectiveForConflict(
            builder, conflict, lhsMesh, lhsDims, rhsMesh, rhsDims, rhsLocalType,
            conflict.currentValue, {});
        if (!collective) {
          return failure();
        }
        rewriteUseWithValue(builder, conflict.value.getLoc(), use, collective,
                            *rhsPartitioningAxes);
      }
    }

    return success();
  }

  // Replaces reshards with collectives for the current main function-like op.
  void runOnOperation() override {
    ModuleOp moduleOp = getOperation();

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
    if (!mainScopeOp) {
      emitWarning(moduleOp.getLoc())
          << "main is not a function-like op; skipping pass";
      return;
    }

    Block *mainBlock = mainFunctionAnalysis.getMainBlock();
    if (!mainBlock) {
      mainScopeOp->emitRemark()
          << "main is not a single-block function-like op; skipping pass";
      signalPassFailure();
      return;
    }

    axisBuilder = OpBuilder(moduleOp.getContext());
    axisBuilder->setInsertionPointToStart(&moduleOp.getBodyRegion().front());
    axisLoc = mainScopeOp->getLoc();

    const auto &mainAxisAnalysis = withRecordedChoices(
        getAnalysis<MainFunctionShardyLogicalAxisAnalysis>());
    if (!mainAxisAnalysis.isValid()) {
      mainScopeOp->emitRemark()
          << "failed to build module-scoped main logical axis analysis";
      signalPassFailure();
      return;
    }
    axisAnalysis = mainAxisAnalysis.getAnalysis();

    // Every analyzed function (main and its transitive callees) is
    // materialized against the one shared analysis, so a callee's collectives
    // are placed once no matter how many call sites reach it.
    SmallVector<DistributedFunctionOp> functions;
    for (Operation *func : axisAnalysis.getAnalyzedFunctions()) {
      auto distributedFunction = dyn_cast<DistributedFunctionOp>(func);
      if (!distributedFunction) {
        func->emitError() << "expected a distributed function";
        signalPassFailure();
        return;
      }
      functions.push_back(distributedFunction);
    }

    // Dump before any rewriting below, so the output reflects analysis of
    // Shardy IR and remains available even if a later step fails.
    for (DistributedFunctionOp function : functions) {
      if (dumpValueAxes) {
        distributed::dumpValueAxes(llvm::errs(), &function.getBody().front(),
                                   axisAnalysis);
      }
      if (dumpOperationAxes) {
        distributed::dumpOperationAxes(
            llvm::errs(), &function.getBody().front(), axisAnalysis);
      }
    }

    for (DistributedFunctionOp function : functions) {
      if (failed(seedLogicalAxesFromFunction(function))) {
        signalPassFailure();
        return;
      }
    }

    for (DistributedFunctionOp function : functions) {
      recordReturnedAxes(function);
      removeExistingReshards(function);
      std::vector<ShardConflict> conflicts =
          collectShardConflicts(&function.getBody().front());

      if (failed(materializeCollectivesForReductions(moduleOp, conflicts))) {
        signalPassFailure();
        return;
      }
      if (failed(materializeCollectivesForConflicts(moduleOp, conflicts))) {
        signalPassFailure();
        return;
      }
    }

    // Explicit tensor view casts retain the logical-axis basis across this
    // rewrite, so clustering may safely reuse the analysis. Preserve both
    // layers because the module wrapper references the child analysis.
    markAnalysesPreserved<ShardyLogicalAxisAnalysis>();
    markAnalysesPreserved<MainFunctionShardyLogicalAxisAnalysis>();
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
