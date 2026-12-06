#include "src/enzyme_ad/jax/Passes/Distributed/ShardyLogicalAxisAnalysis.h"

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/ComputeCost.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationCache.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/OperatorInstantiation.h"
#include "src/enzyme_ad/jax/Passes/Distributed/StringSelection.h"

#include "mlir/IR/Attributes.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/AnalysisManager.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/ir/utils.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringRef.h"

namespace mlir::enzyme::distributed {
using namespace mlir::sdy;

// Resolves a call to its callee function-like op (a func.func before
// conversion, a distributed.DistributedFunction after).
static Operation *resolveCallee(CallOpInterface call) {
  Operation *callee = call.resolveCallable();
  assert(callee && isa<FunctionOpInterface>(callee) &&
         "axis analysis requires every call to target a function");
  assert(callee->getRegion(0).hasOneBlock() &&
         "axis analysis currently only supports single-block callees");
  return callee;
}

// The callee's argument that operand `operandNumber` of a call binds.
BlockArgument getCalleeArgument(CallOpInterface call, unsigned operandNumber) {
  return resolveCallee(call)->getRegion(0).front().getArgument(operandNumber);
}

// The value a call's result takes from its callee: the operand of the callee's
// terminator.
Value getCalleeReturnedValue(CallOpInterface call, unsigned resultNumber) {
  return resolveCallee(call)->getRegion(0).front().getTerminator()->getOperand(
      resultNumber);
}

// The operand an optimization barrier passes to `result`, its operand of the
// same position. The analysis treats a barrier as an alias, like a call: it has
// no symbols of its own and each result reads its operand's. This lets the
// grouped values share logical axes (an attention's queries, keys and cotangent
// all carry the batch and sequence axes).
static Value getBarrierOperand(OpResult result) {
  assert(isa<stablehlo::OptimizationBarrierOp>(result.getOwner()) &&
         "a barrier's result");
  return result.getOwner()->getOperand(result.getResultNumber());
}

// These operations are introduced after Shardy propagation to materialize
// communication and local tensor views. They intentionally have no Shardy
// rule and should be ignored by a later analysis.
// In the context of our shardy --> distributed pipeline, these are all
// centered around collectives, which shouldn't have propagation anyways.
static bool isNoncomputationalOp(Operation *op) {
  return isa<UnrealizedConversionCastOp, DistributedCollectiveOp,
             DistributedAwait>(op) ||
         op->getName().getDialectNamespace() == "axis";
}

RankedTensorType getLocalTensorType(
    RankedTensorType globalType,
    llvm::ArrayRef<llvm::SmallVector<axis::AxisSymbol>> partitioningAxes) {
  auto globalShape = globalType.getShape();
  assert(globalShape.size() == partitioningAxes.size() &&
         "global shape and partitioning axes must have the same rank");
  llvm::SmallVector<int64_t> localShape;
  localShape.reserve(globalShape.size());
  for (size_t i = 0; i < globalShape.size(); ++i) {
    int64_t globalDim = globalShape[i];
    uint64_t extent = 1;
    for (const auto &symbol : partitioningAxes[i]) {
      extent *= symbol.getExtent();
    }
    assert(globalDim % extent == 0 &&
           "global dimension must be divisible by partitioning extent");
    localShape.push_back(globalDim / extent);
  }
  return RankedTensorType::get(localShape, globalType.getElementType());
}

// A producer-to-consumer edge between two values that both have a mapping.
// Each side names the operator whose record it reads, or null when that side
// is settled before propagation (see resolveProducer).
struct ShardyLogicalAxisAnalysis::PropagationEdge {
  Value producer;
  OpOperand *use;
  // The value whose symbols `producer` reads; differs from `producer` when the
  // producer is a call's or an optimization barrier's result.
  Value producerEnd;
  Operation *producerOp;
  Operation *consumerOp;
  bool merged = false;
};

struct ShardyLogicalAxisAnalysis::PropagationState {
  // Describable ops, whose record is built when the op is visited.
  llvm::DenseMap<Operation *, GrammarDescription> pending;
  llvm::SmallVector<PropagationEdge> edges;
  llvm::DenseMap<Operation *, llvm::SmallVector<unsigned>> edgesOf;
  llvm::DenseSet<Operation *> settled;
  // Position in the block order across the analyzed functions.
  llvm::DenseMap<Operation *, unsigned> position;

  bool isSettled(Operation *op) const { return !op || settled.contains(op); }
};

ShardyLogicalAxisAnalysis::ShardyLogicalAxisAnalysis(Operation *sdy_func)
    : sdy_func(sdy_func) {
  assert(sdy_func && sdy_func->getNumRegions() == 1 &&
         sdy_func->getRegion(0).hasOneBlock() &&
         "axis analysis currently only supports single-block main ops");
  ModuleOp module = sdy_func->getParentOfType<ModuleOp>();
  deriveOperators = module->hasAttr(kDeriveOperatorsAttr);
  axisConstraints.setLocalEdgeBreaks(module->hasAttr(kLocalEdgeBreaksAttr));
  // String selection prices breaks against the mesh's primes, so the module
  // must already carry its PhysicalMesh.
  FailureOr<PhysicalMeshOp> physicalMesh = findUniquePhysicalMesh(module);
  if (failed(physicalMesh)) {
    valid = false;
    return;
  }
  meshPrimes = getMeshPrimes(*physicalMesh);
  collectAnalyzedFunctions();
  // Every function's symbols must exist before any union runs, since a call
  // reads the callee's argument and return symbols.
  PropagationState state;
  for (Operation *func : analyzedFuncs) {
    buildInitialSymbolsFor(func, state);
  }
  if (!valid) {
    return;
  }
  propagate(state);
  if (!valid) {
    return;
  }
  anchorReductionCollectives();
  if (!valid) {
    return;
  }
  validateLogicalAxisAssignments();
  snapshotBarrierAxes();
}

void ShardyLogicalAxisAnalysis::snapshotBarrierAxes() {
  // In block order, so a barrier reading another's result finds its snapshot.
  for (Operation *func : analyzedFuncs) {
    for (auto barrier : func->getRegion(0)
                            .front()
                            .getOps<stablehlo::OptimizationBarrierOp>()) {
      auto &axes = barrierAxes[barrier];
      for (Value operand : barrier->getOperands())
        axes.push_back(getProducerTensorPartitionDims(operand));
    }
  }
}

void ShardyLogicalAxisAnalysis::collectAnalyzedFunctions() {
  llvm::SmallPtrSet<Operation *, 8> seen;
  llvm::SmallVector<Operation *> worklist{sdy_func};
  while (!worklist.empty()) {
    Operation *func = worklist.pop_back_val();
    if (!seen.insert(func).second) {
      continue;
    }
    analyzedFuncs.push_back(func);
    Block &body = func->getRegion(0).front();
    for (CallOpInterface call : body.getOps<CallOpInterface>()) {
      worklist.push_back(resolveCallee(call));
    }
  }
}

MainFunctionShardyLogicalAxisAnalysis::MainFunctionShardyLogicalAxisAnalysis(
    ModuleOp module, AnalysisManager &analysisManager) {
  const auto &mainFunctionAnalysis =
      analysisManager.getAnalysis<FindMainFunctionAnalysis, ModuleOp>();
  if (!mainFunctionAnalysis.isValid()) {
    valid = false;
    return;
  }

  Operation *mainOp = mainFunctionAnalysis.getMainFunctionOp();
  if (!mainOp) {
    valid = false;
    return;
  }
  if (mainOp->getNumRegions() != 1 || !mainOp->getRegion(0).hasOneBlock()) {
    valid = false;
    return;
  }

  analysis =
      &analysisManager.getChildAnalysis<ShardyLogicalAxisAnalysis>(mainOp);
  valid = analysis->isValid();
}

const MainFunctionShardyLogicalAxisAnalysis &
withRecordedChoices(const MainFunctionShardyLogicalAxisAnalysis &mainAnalysis) {
  if (mainAnalysis.isValid()) {
    mainAnalysis.getAnalysis().writeChoices();
  }
  return mainAnalysis;
}

ShardyLogicalAxisAnalysis::SymbolsPerPartitioningAxis
ShardyLogicalAxisAnalysis::getPartitioningAxes(Operation *op) {
  // Ops may be moved after analysis construction (e.g. into
  // distributed.function). We key by operation identity, not parent op type.
  SymbolsPerPartitioningAxis result;
  auto it = records.find(op);
  if (it == records.end()) {
    return result;
  }
  result.reserve(it->second.axisSymbols.size());
  for (const auto &symbols : it->second.axisSymbols) {
    result.push_back(axisConstraints.resolve(symbols));
  }
  return result;
}

std::optional<ShardyLogicalAxisAnalysis::ChosenStringClasses>
ShardyLogicalAxisAnalysis::getChosenStringClasses(Operation *op) {
  auto it = records.find(op);
  if (it == records.end())
    return std::nullopt;
  const OperatorRecord &record = it->second;
  const CanonicalString &chosen = record.choice.chosen;

  // A key axis is one label of the string, and instantiateAxes gave its axis
  // one symbol per piece, in order.
  ChosenStringClasses result;
  for (auto [axis, ref] : llvm::enumerate(record.choice.axisMap)) {
    if (ref.peeled)
      continue;
    ArrayRef<StringPiece> pieces = chosen.getPieces(ref.index);
    const auto &symbols = record.axisSymbols[axis];
    assert(pieces.size() == symbols.size() &&
           "a key axis has one symbol per piece");
    for (auto [piece, symbol] : llvm::zip_equal(pieces, symbols)) {
      if (!piece.stringClass)
        continue;
      if (result.classSymbols.size() <= *piece.stringClass)
        result.classSymbols.resize(*piece.stringClass + 1);
      for (axis::AxisSymbol root : axisConstraints.resolve(symbol))
        result.classSymbols[*piece.stringClass].push_back(root);
    }
  }
  llvm::append_range(result.overlaps, chosen.getOverlaps());
  return result;
}

void ShardyLogicalAxisAnalysis::markRewrite(Operation *from, Operation *to) {
  if (!from || !to || from == to) {
    return;
  }

  if (auto opIt = records.find(from); opIt != records.end()) {
    OperatorRecord record = std::move(opIt->second);
    records.erase(opIt);
    assert(!records.contains(to) && "a rewrite target has no record yet");
    records.try_emplace(to, std::move(record));
  }

  if (auto lhsIt = reshardLHSSymbols.find(from);
      lhsIt != reshardLHSSymbols.end()) {
    reshardLHSSymbols[to] = std::move(lhsIt->second);
    reshardLHSSymbols.erase(lhsIt);
  }

  if (auto rhsIt = reshardRHSSymbols.find(from);
      rhsIt != reshardRHSSymbols.end()) {
    reshardRHSSymbols[to] = std::move(rhsIt->second);
    reshardRHSSymbols.erase(rhsIt);
  }
}

llvm::SmallVector<axis::AxisSymbol>
ShardyLogicalAxisAnalysis::getReductionAxes(OpResult result) {
  Operation *op = result.getOwner();
  // Ops without a record (reshard points, for one) reduce nothing.
  auto it = records.find(op);
  if (it == records.end()) {
    return {};
  }
  const OperatorRecord &record = it->second;

  // Local axes (e.g. the sliced-away dimension of a static per-layer
  // stablehlo.slice, or the concatenated dimension of a stablehlo.concatenate)
  // are never reduction axes, so the loop below skips them. Whatever the
  // chosen string makes local is localized when the record is instantiated, so
  // it is never handed out as a real logical axis for materialization either.
#ifndef NDEBUG
  if (!emittedLocalAxisRemark &&
      llvm::any_of(record.axisSymbols,
                   [&](const llvm::SmallVector<axis::AxisSymbol> &symbols) {
                     return llvm::any_of(symbols, [&](axis::AxisSymbol symbol) {
                       return axisConstraints.isLocal(symbol);
                     });
                   })) {
    emittedLocalAxisRemark = true;
    op->emitRemark() << "op has local operator axes; the corresponding "
                        "logical axes are unshardable";
  }
#endif

  llvm::SmallVector<axis::AxisSymbol> reductionSymbols;
  for (auto [axis, signature] :
       llvm::enumerate(record.choice.description.signature.axes)) {
    if (signature.getKind() != AxisSignature::Kind::Reduce) {
      continue;
    }
    llvm::append_range(reductionSymbols,
                       axisConstraints.resolve(record.axisSymbols[axis]));
  }
  return reductionSymbols;
}

bool ShardyLogicalAxisAnalysis::isUnshardable(axis::AxisSymbol symbol) {
  return axisConstraints.isLocal(symbol);
}

ShardyLogicalAxisAnalysis::TensorAxesToPartitionAxes
ShardyLogicalAxisAnalysis::excludeUnshardable(
    const TensorAxesToPartitionAxes &axes) {
  TensorAxesToPartitionAxes filtered;
  filtered.reserve(axes.size());
  for (const auto &dimSymbols : axes) {
    auto &kept = filtered.emplace_back();
    for (axis::AxisSymbol symbol : dimSymbols) {
      if (!isUnshardable(symbol)) {
        kept.push_back(symbol);
      }
    }
  }
  return filtered;
}

llvm::SmallVector<axis::AxisSymbol>
ShardyLogicalAxisAnalysis::excludeUnshardable(
    llvm::ArrayRef<axis::AxisSymbol> symbols) {
  llvm::SmallVector<axis::AxisSymbol> kept;
  for (axis::AxisSymbol symbol : symbols) {
    if (!isUnshardable(symbol)) {
      kept.push_back(symbol);
    }
  }
  return kept;
}

std::optional<ShardyLogicalAxisAnalysis::TensorAxesToPartitionAxes>
ShardyLogicalAxisAnalysis::getTensorPartitionDims(OpResult result) {
  return getTensorPartitionDims(result.getOwner(), /*isLHS=*/true,
                                result.getResultNumber());
}

std::optional<ShardyLogicalAxisAnalysis::TensorAxesToPartitionAxes>
ShardyLogicalAxisAnalysis::getTensorPartitionDims(OpOperand &use) {
  return getTensorPartitionDims(use.getOwner(), /*isLHS=*/false,
                                use.getOperandNumber());
}

std::optional<ShardyLogicalAxisAnalysis::TensorAxesToPartitionAxes>
ShardyLogicalAxisAnalysis::getTensorPartitionDims(BlockArgument arg) {
  auto it = argToPartitioningAxes.find(arg);
  if (it == argToPartitioningAxes.end()) {
    return std::nullopt;
  }
  for (int i = 0; i < it->second.size(); ++i) {
    it->second[i] = axisConstraints.resolve(it->second[i]);
  }
  return it->second;
}

std::optional<ShardyLogicalAxisAnalysis::TensorAxesToPartitionAxes>
ShardyLogicalAxisAnalysis::getProducerTensorPartitionDims(Value value) {
  if (auto arg = dyn_cast<BlockArgument>(value)) {
    return getTensorPartitionDims(arg);
  }
  return getTensorPartitionDims(cast<OpResult>(value));
}

// Whether two SSA factors denote the same axis factor. Axis ops without side
// effects (factor, segment, product, and physical mesh axis lookups) are
// values: two such ops with equivalent operands are interchangeable, and CSE
// may merge any subset of them. Only declarative ops (a logical or
// device-local axis declaration) carry identity of their own.
static bool areEquivalentFactors(Value lhs, Value rhs) {
  if (lhs == rhs) {
    return true;
  }
  auto lhsResult = dyn_cast<OpResult>(lhs);
  auto rhsResult = dyn_cast<OpResult>(rhs);
  if (!lhsResult || !rhsResult ||
      lhsResult.getResultNumber() != rhsResult.getResultNumber() ||
      !isMemoryEffectFree(lhsResult.getOwner()) ||
      !isMemoryEffectFree(rhsResult.getOwner())) {
    return false;
  }
  return OperationEquivalence::isEquivalentTo(
      lhsResult.getOwner(), rhsResult.getOwner(),
      [](Value a, Value b) { return success(areEquivalentFactors(a, b)); },
      /*markEquivalent=*/nullptr, OperationEquivalence::IgnoreLocations);
}

// Whether two SSA factors may anchor one unified logical axis. Equivalent
// factors may. A local class is one device-local axis however many anchors it
// merged, so it admits any number of device-local anchors of the same extent.
// The members of a class are tensor dimensions that unify, which holds for a
// local axis laid on several of an operator's tensors. A one-sided dimension
// (see describeByShardyRule) gets a fresh local axis of its own instead. A
// mesh-backed anchor must be the only one.
bool ShardyLogicalAxisAnalysis::areCompatibleAnchors(axis::AxisSymbol symbol,
                                                     Value lhs, Value rhs) {
  auto lhsType = cast<axis::AxisFactorType>(lhs.getType());
  auto rhsType = cast<axis::AxisFactorType>(rhs.getType());
  auto isDeviceLocal = [](axis::AxisFactorType type) {
    return isa<DeviceLocalAxisType>(type.getAxisType());
  };
  // Both anchor one symbol, whose meets already required equal extents.
  assert(lhsType.getExtent() == rhsType.getExtent() &&
         "anchors of one class have its extent");
  return areEquivalentFactors(lhs, rhs) ||
         (axisConstraints.isLocal(symbol) && isDeviceLocal(lhsType) &&
          isDeviceLocal(rhsType));
}

LogicalResult
ShardyLogicalAxisAnalysis::assignLogicalAxis(axis::AxisSymbol symbol,
                                             Value factor) {
  llvm::SmallVector<axis::AxisSymbol> resolved =
      axisConstraints.resolve(symbol);
  if (resolved.size() != 1) {
    sdy_func->emitError()
        << "cannot anchor a factored logical axis to one SSA factor";
    valid = false;
    return failure();
  }

  axis::AxisSymbol resolvedSymbol = resolved.front();

  // Two symbols our union-find never connected (e.g. a function argument's
  // own symbol and the symbol reached by walking through the yielded
  // result's producer chain -- the yield carries no sharding rule, so
  // buildUnion() never propagates a merge through it) can both be anchored
  // here to the same frozen SSA factor. That shared anchor is ground truth
  // from an earlier pass that they are the same logical axis, so try
  // unioning them now instead of immediately treating it as a conflict.
  if (auto existingIt = factorToLogicalAxis.find(factor);
      existingIt != factorToLogicalAxis.end() &&
      !(existingIt->second == resolvedSymbol)) {
    axis::AxisSymbol existingSymbol = existingIt->second;
    // The shared anchor already makes them one axis, local or not, so the
    // local edge rule, which separates operator and tensor digits, doesn't
    // apply.
    axisConstraints.partialMeetNoLocalize({existingSymbol}, {resolvedSymbol},
                                          /*applyLocalEdgeBreaks=*/false);
    llvm::SmallVector<axis::AxisSymbol> mergedExisting =
        axisConstraints.resolve(existingSymbol);
    llvm::SmallVector<axis::AxisSymbol> mergedNew =
        axisConstraints.resolve(resolvedSymbol);
    if (mergedExisting.size() == 1 && mergedNew.size() == 1 &&
        mergedExisting.front() == mergedNew.front()) {
      resolvedSymbol = mergedNew.front();
      existingIt->second = resolvedSymbol;
    }
  }

  auto [symbolIt, insertedSymbol] =
      logicalAxisToFactor.try_emplace(resolvedSymbol, factor);
  auto [factorIt, insertedFactor] =
      factorToLogicalAxis.try_emplace(factor, resolvedSymbol);
  if ((!insertedSymbol &&
       !areCompatibleAnchors(resolvedSymbol, symbolIt->second, factor)) ||
      (!insertedFactor && !(factorIt->second == resolvedSymbol))) {
    sdy_func->emitError() << "conflicting logical axis and SSA factor "
                          << "assignment";
    valid = false;
    return failure();
  }
  return success();
}

Value ShardyLogicalAxisAnalysis::getLogicalAxis(axis::AxisSymbol symbol) const {
  auto it = logicalAxisToFactor.find(symbol);
  return it == logicalAxisToFactor.end() ? Value() : it->second;
}

std::optional<axis::AxisSymbol>
ShardyLogicalAxisAnalysis::getOrCreateSymbolForFactor(
    TypedValue<axis::AxisFactorType> factor) {
  auto factorIt = factorToLogicalAxis.find(factor);
  if (factorIt != factorToLogicalAxis.end()) {
    return factorIt->second;
  }
  axis::AxisSymbol symbol =
      axis::AxisSymbol::create(factor.getType().getExtent());
  if (failed(assignLogicalAxis(symbol, factor))) {
    return std::nullopt;
  }
  // A device-local axis is never sharded across the mesh; local symbols are
  // materialized as device-local axes.
  if (isa<DeviceLocalAxisType>(factor.getType().getAxisType())) {
    axisConstraints.localize({symbol});
  }
  return factorToLogicalAxis.find(factor)->second;
}

std::optional<ShardyLogicalAxisAnalysis::TensorAxesToPartitionAxes>
ShardyLogicalAxisAnalysis::getTensorPartitionDimsFromPartitioningAxes(
    Operation *op) {
  ValueRange partitioningAxes;
  if (auto globalToLocal = dyn_cast<DistributedCastGlobalToLocalOp>(op)) {
    partitioningAxes = globalToLocal.getPartitioningAxes();
  } else if (auto localToGlobal =
                 dyn_cast<DistributedCastLocalToGlobalOp>(op)) {
    partitioningAxes = localToGlobal.getPartitioningAxes();
  } else {
    partitioningAxes = cast<AnchorPartitioningOp>(op).getPartitioningAxes();
  }

  TensorAxesToPartitionAxes mapping;
  mapping.reserve(partitioningAxes.size());
  for (Value partitioningAxis : partitioningAxes) {
    auto factorGroup =
        dyn_cast<TypedValue<axis::FactorGroupType>>(partitioningAxis);
    if (!factorGroup) {
      return std::nullopt;
    }
    FailureOr<SmallVector<TypedValue<axis::AxisFactorType>>> factors =
        axis::getProductProvenanceFactors(factorGroup);
    if (failed(factors)) {
      return std::nullopt;
    }

    // A factor group may represent several logical axes. Preserve that basis
    // rather than assigning a single symbol to the group itself.
    SmallVector<axis::AxisSymbol> dimensionSymbols;
    dimensionSymbols.reserve(factors->size());
    for (TypedValue<axis::AxisFactorType> factor : *factors) {
      std::optional<axis::AxisSymbol> symbol =
          getOrCreateSymbolForFactor(factor);
      if (!symbol) {
        return std::nullopt;
      }
      dimensionSymbols.push_back(*symbol);
    }
    mapping.push_back(axisConstraints.resolve(dimensionSymbols));
  }
  return mapping;
}

void ShardyLogicalAxisAnalysis::buildRecord(Operation *op,
                                            OperatorChoice choice) {
  auto axisSymbols = instantiateAxes(axisConstraints, choice.description,
                                     choice.axisMap, choice.chosen);
  auto [recordIt, inserted] = records.try_emplace(
      op, OperatorRecord{std::move(choice), std::move(axisSymbols)});
  assert(inserted && "an op gets one record");
  (void)inserted;
  const OperatorRecord &record = recordIt->second;
  addTensorOverlaps(axisConstraints, record.choice.description,
                    record.axisSymbols);
}

std::optional<ShardyLogicalAxisAnalysis::TensorAxesToPartitionAxes>
ShardyLogicalAxisAnalysis::getFrozenArgumentAxes(Operation *func,
                                                 BlockArgument arg) {
  auto function = dyn_cast<DistributedFunctionOp>(func);
  if (!function) {
    // A pinned argument's anchor states its whole layout, local digits
    // included, as a converted function's metadata does. Only an anchor in
    // the argument's own block counts: ConvertMain hoists just that block's
    // axis metadata to module scope, so a nested anchor's axes could not be
    // the function's partitioning axes.
    if (arg.hasOneUse()) {
      auto anchor = dyn_cast<AnchorPartitioningOp>(*arg.user_begin());
      if (anchor && anchor->getBlock() == arg.getOwner()) {
        return getTensorPartitionDimsFromPartitioningAxes(anchor);
      }
    }
    return std::nullopt;
  }
  IndexedTensorShardingAttr sharding =
      function.getArgumentShardings().getShardings()[arg.getArgNumber()];
  TensorAxesToPartitionAxes dims;
  for (DenseI64ArrayAttr dimAxes : sharding.getDimPartitioningAxes()) {
    SmallVector<axis::AxisSymbol> dimSymbols;
    for (int64_t idx : dimAxes.asArrayRef()) {
      auto factorGroup = cast<TypedValue<axis::FactorGroupType>>(
          function.getPartitioningAxes()[idx]);
      auto factors = axis::getProductProvenanceFactors(factorGroup);
      if (failed(factors)) {
        return std::nullopt;
      }
      for (TypedValue<axis::AxisFactorType> factor : *factors) {
        std::optional<axis::AxisSymbol> symbol =
            getOrCreateSymbolForFactor(factor);
        if (!symbol) {
          return std::nullopt;
        }
        dimSymbols.push_back(*symbol);
      }
    }
    dims.push_back(axisConstraints.resolve(dimSymbols));
  }
  return dims;
}

void ShardyLogicalAxisAnalysis::buildInitialSymbolsFor(
    Operation *func, PropagationState &state) {
  // For each tensor argument, add a partitioning dimension per
  // tensor axis.
  Block &bodyBlock = func->getRegion(0).front();
  for (BlockArgument arg : bodyBlock.getArguments()) {
    auto tensorType = dyn_cast_or_null<RankedTensorType>(arg.getType());
    if (!tensorType) {
      continue;
    }

    // A converted function's arguments and pinned arguments have frozen
    // axes, so they start from exactly those factors, as a cast's would.
    if (auto anchored = getFrozenArgumentAxes(func, arg)) {
      axisConstraints.overlap(flattenNested(*anchored));
      argToPartitioningAxes[arg] = std::move(*anchored);
      continue;
    }

    TensorAxesToPartitionAxes dims;
    dims.reserve(tensorType.getRank());
    for (int64_t dimIdx = 0; dimIdx < tensorType.getRank(); ++dimIdx) {
      if (tensorType.isDynamicDim(dimIdx)) {
        sdy_func->emitError()
            << "function argument tensor at position " << arg.getArgNumber()
            << " has a dynamic dimension at index " << dimIdx
            << "; axis analysis requires static-ranked arguments";
        valid = false;
        return;
      }
      llvm::SmallVector<axis::AxisSymbol> dimSymbols;
      dimSymbols.push_back(axis::AxisSymbol::create(
          static_cast<uint64_t>(tensorType.getDimSize(dimIdx))));
      dims.push_back(std::move(dimSymbols));
    }
    axisConstraints.overlap(flattenNested(dims));
    argToPartitioningAxes[arg] = std::move(dims);
  }

  // For each direct op in the entry block, settle reshards, casts and anchors
  // now, and note the describable ops for a record at their visit.
  for (Operation &opRef : bodyBlock.getOperations()) {
    Operation *op = &opRef;

    if (isReshardPoint(op)) {
      FailureOr<llvm::SmallVector<bool>> reshardedDims =
          getReshardPointBrokenDims(op);
      if (failed(reshardedDims)) {
        valid = false;
        return;
      }
      auto type = cast<RankedTensorType>(op->getResult(0).getType());
      assert(type.hasStaticShape() && op->getOperand(0).getType() == type &&
             "a reshard point keeps its static tensor type");
      auto &lhs_list = reshardLHSSymbols[op];
      auto &rhs_list = reshardRHSSymbols[op];
      for (auto [dimIdx, resharded] : llvm::enumerate(*reshardedDims)) {
        axis::AxisSymbol lhs_sym = axis::AxisSymbol::create(
            static_cast<uint64_t>(type.getDimSize(dimIdx)));
        lhs_list.push_back(lhs_sym);
        rhs_list.push_back(resharded
                               ? axis::AxisSymbol::create(lhs_sym.getExtent())
                               : lhs_sym);
      }
      axisConstraints.overlap(lhs_list);
      axisConstraints.overlap(rhs_list);
    } else if (isa<DistributedCastGlobalToLocalOp,
                   DistributedCastLocalToGlobalOp, AnchorPartitioningOp>(op)) {
      // Their partitioning_axes are ground truth for the tensors they bind. An
      // anchor is a same-scope identity marker, exactly like the two casts.
      auto mapping = getTensorPartitionDimsFromPartitioningAxes(op);
      if (!mapping) {
        op->emitError() << "failed to recover partitioning axes from tensor "
                           "view cast or anchor";
        valid = false;
        continue;
      }
      axisConstraints.overlap(flattenNested(*mapping));
    } else if (isa<CallOpInterface>(op)) {
      // A call has no symbols of its own: it shares its callee's argument and
      // return symbols (see getTensorPartitionDimsForCall).
    } else if (isa<stablehlo::OptimizationBarrierOp>(op)) {
      // A barrier has no symbols of its own either: each result shares its
      // operand's (see getBarrierOperand).
    } else if (FailureOr<GrammarDescription> description = recognize(op);
               succeeded(description)) {
      state.pending.try_emplace(op, std::move(*description));
    } else if (auto collective_op = dyn_cast<sdy::CollectiveOpInterface>(op)) {
      // TBD whether this is a real problem
      collective_op.emitWarning(
          "Analysis called on non-reshard collective operation");
    } else if (isNoncomputationalOp(op)) {
      // These values form materialization boundaries, so analysis deliberately
      // records no logical axes for them.
    } else if (isa<func::ReturnOp, DistributedYieldOp>(op)) {
      // do nothing.
    } else {
#ifndef NDEBUG
      op->emitRemark("Operation has no operator description: possible "
                     "to-be-implemented");
#endif
    }
  }
}

// Returns, per dimension of one operand or result, the symbols of the operator
// axes laid on it, majormost first.
ShardyLogicalAxisAnalysis::TensorAxesToPartitionAxes
ShardyLogicalAxisAnalysis::getTensorPartitionDims(const OperatorRecord &record,
                                                  bool isLHS, int valueIdx) {
  TensorAxesToPartitionAxes mapping;
  for (const auto &dimSymbols : getDimSymbols(
           record.choice.description, record.axisSymbols, isLHS, valueIdx)) {
    mapping.push_back(axisConstraints.resolve(dimSymbols));
  }
  return mapping;
}

std::optional<ShardyLogicalAxisAnalysis::TensorAxesToPartitionAxes>
ShardyLogicalAxisAnalysis::getReshardPointPartitionDims(Operation *reshard,
                                                        bool isLHS) {
  // A reshard point the analysis did not visit (one nested in a region) has no
  // symbols and so no mapping.
  auto &symbolMap = isLHS ? reshardRHSSymbols : reshardLHSSymbols;
  auto symbolIt = symbolMap.find(reshard);
  if (symbolIt == symbolMap.end()) {
    return std::nullopt;
  }
  TensorAxesToPartitionAxes mapping;
  mapping.resize(symbolIt->second.size());
  for (auto [dim, sym] : llvm::enumerate(symbolIt->second)) {
    mapping[dim] = axisConstraints.resolve(sym);
  }
  return mapping;
}

std::optional<ShardyLogicalAxisAnalysis::TensorAxesToPartitionAxes>
ShardyLogicalAxisAnalysis::getTensorPartitionDims(Operation *op, bool isLHS,
                                                  int valueIdx) {
  if (isa<DistributedCastGlobalToLocalOp, DistributedCastLocalToGlobalOp,
          AnchorPartitioningOp>(op)) {
    return getTensorPartitionDimsFromPartitioningAxes(op);
  }
  if (isReshardPoint(op)) {
    return getReshardPointPartitionDims(op, isLHS);
  }
  // A localized DistributedCall is a call like any other: its operands and
  // results carry the callee's argument and result axes, and are bound to
  // the surrounding global values by the casts around it.
  if (auto call = dyn_cast<CallOpInterface>(op)) {
    return getTensorPartitionDimsForCall(call, isLHS, valueIdx);
  }
  // Both sides of a barrier's pair are the operand as its producer sees it:
  // read live while the analysis runs, then from the snapshot, since
  // clustering may rewire the operand to a kernel the analysis doesn't know.
  // A barrier nested in another op's region gets no mapping, as any nested op.
  if (isa<stablehlo::OptimizationBarrierOp>(op)) {
    if (auto it = barrierAxes.find(op); it != barrierAxes.end()) {
      std::optional<TensorAxesToPartitionAxes> axes = it->second[valueIdx];
      if (axes)
        for (auto &dimension : *axes)
          dimension = axisConstraints.resolve(dimension);
      return axes;
    }
    if (!llvm::is_contained(analyzedFuncs, op->getParentOp()))
      return std::nullopt;
    return getProducerTensorPartitionDims(op->getOperand(valueIdx));
  }

  if (auto it = records.find(op); it != records.end()) {
    return getTensorPartitionDims(it->second, isLHS, valueIdx);
  }

  return std::nullopt;
}

std::optional<ShardyLogicalAxisAnalysis::TensorAxesToPartitionAxes>
ShardyLogicalAxisAnalysis::getTensorPartitionDimsForCall(CallOpInterface call,
                                                         bool isLHS,
                                                         int valueIdx) {
  if (!isLHS) {
    return getTensorPartitionDims(getCalleeArgument(call, valueIdx));
  }
  return getProducerTensorPartitionDims(getCalleeReturnedValue(call, valueIdx));
}

static void mergeProducedAndConsumedAxes(
    const ShardyLogicalAxisAnalysis::TensorAxesToPartitionAxes &producerMapping,
    const ShardyLogicalAxisAnalysis::TensorAxesToPartitionAxes &consumerMapping,
    axis::IncrementalAxisConstraints &axisConstraints) {
  for (auto [prod_dim_factors, cons_dim_factors] :
       llvm::zip_equal(producerMapping, consumerMapping)) {
    axisConstraints.partialMeetNoLocalize(prod_dim_factors, cons_dim_factors);
  }
}

// Binds each reduced symbol of a materialized reduction to the factor its
// collective reduces over, so that the producer's reduced dimensions and the
// collective share one axis.
//
// Materialize reads the producer's result through a CastGlobalToLocal and
// reduces over one factor per shardable reduced symbol (getReductionAxes, in
// order). No cast or anchor carries those factors, since the reduced
// dimensions are on the producer's operands, not on its result. Unbound, a
// later pass such as clustering gives the operands a fresh axis for the same
// symbol, and a plan can then hold that axis on the mesh while the collective
// reduces over its own, local one: the partial sum is never reduced.
void ShardyLogicalAxisAnalysis::anchorReductionCollectives() {
  for (Operation *func : analyzedFuncs) {
    for (auto collective :
         func->getRegion(0).front().getOps<DistributedCollectiveOp>()) {
      if (collective.getReductionGroups().empty())
        continue;
      auto localCast = collective.getInputObject()
                           .getDefiningOp<DistributedCastGlobalToLocalOp>();
      if (!localCast)
        continue;
      // Only a producer with a record reduces; a kernel's result, once
      // clustered, carries its axes on the kernel instead.
      auto producer = dyn_cast<OpResult>(localCast.getInput());
      if (!producer || !records.contains(producer.getOwner()))
        continue;
      llvm::SmallVector<axis::AxisSymbol> reducedSymbols =
          excludeUnshardable(getReductionAxes(producer));
      llvm::SmallVector<TypedValue<axis::AxisFactorType>> reducedFactors;
      for (Value group : collective.getReductionGroups()) {
        FailureOr<SmallVector<TypedValue<axis::AxisFactorType>>> factors =
            axis::getProductProvenanceFactors(
                cast<TypedValue<axis::FactorGroupType>>(group));
        assert(succeeded(factors) &&
               "a materialized reduction group is a product of factors");
        llvm::append_range(reducedFactors, *factors);
      }
      assert(reducedSymbols.size() == reducedFactors.size() &&
             "a materialized reduction reduces one factor per reduced symbol");
      for (auto [symbol, factor] :
           llvm::zip_equal(reducedSymbols, reducedFactors)) {
        if (failed(assignLogicalAxis(symbol, factor)))
          return;
      }
    }
  }
}

void ShardyLogicalAxisAnalysis::validateLogicalAxisAssignments() {
  // Insertion-ordered, so a class that merged several anchors keeps the first
  // one assigned, which follows the analysis's walk of the IR.
  llvm::MapVector<axis::AxisSymbol, Value> resolvedSymbolToFactor;
  for (const auto &[symbol, factor] : logicalAxisToFactor) {
    llvm::SmallVector<axis::AxisSymbol> resolved =
        axisConstraints.resolve(symbol);
    if (resolved.size() != 1) {
      sdy_func->emitError()
          << "factored logical axis cannot have one SSA factor anchor";
      valid = false;
      return;
    }

    axis::AxisSymbol resolvedSymbol = resolved.front();
    auto [it, inserted] =
        resolvedSymbolToFactor.try_emplace(resolvedSymbol, factor);
    if (!inserted &&
        !areCompatibleAnchors(resolvedSymbol, it->second, factor)) {
      sdy_func->emitError()
          << "unified logical axis has distinct SSA factor anchors "
          << it->second << " and " << factor;
      valid = false;
      return;
    }
  }

  // A local class is materialized as a device-local axis, so an anchor on a
  // shardable or physical factor contradicts it. A class with anchors of both
  // kinds was rejected above, so the kept anchor's kind is the class's.
  for (const auto &[symbol, factor] : resolvedSymbolToFactor) {
    auto factorType = cast<axis::AxisFactorType>(factor.getType());
    if (axisConstraints.isLocal(symbol) &&
        !isa<DeviceLocalAxisType>(factorType.getAxisType())) {
      sdy_func->emitError()
          << "device-local logical axis is anchored to the shardable factor "
          << factor;
      valid = false;
      return;
    }
  }

  // Future lookups use resolved symbols, so retain anchors under the same
  // canonical keys used by partitioning and kernel construction.
  logicalAxisToFactor = std::move(resolvedSymbolToFactor);
  for (auto &[factor, symbol] : factorToLogicalAxis) {
    symbol = axisConstraints.resolve(symbol).front();
  }
}

static bool isSettledUpFront(Operation *op) {
  return isReshardPoint(op) ||
         isa<DistributedCastGlobalToLocalOp, DistributedCastLocalToGlobalOp,
             AnchorPartitioningOp>(op);
}

std::optional<std::pair<Operation *, Value>>
ShardyLogicalAxisAnalysis::resolveProducer(Value value,
                                           const PropagationState &state) {
  if (auto arg = dyn_cast<BlockArgument>(value)) {
    if (!argToPartitioningAxes.contains(arg)) {
      return std::nullopt;
    }
    return std::pair<Operation *, Value>{nullptr, value};
  }
  auto result = cast<OpResult>(value);
  Operation *op = result.getOwner();
  if (auto call = dyn_cast<CallOpInterface>(op)) {
    return resolveProducer(
        getCalleeReturnedValue(call, result.getResultNumber()), state);
  }
  if (isa<stablehlo::OptimizationBarrierOp>(op)) {
    return resolveProducer(getBarrierOperand(result), state);
  }
  if (state.pending.contains(op)) {
    return std::pair<Operation *, Value>{op, value};
  }
  if (isSettledUpFront(op)) {
    return std::pair<Operation *, Value>{nullptr, value};
  }
  return std::nullopt;
}

std::optional<Operation *>
ShardyLogicalAxisAnalysis::resolveConsumer(OpOperand &use,
                                           const PropagationState &state) {
  Operation *owner = use.getOwner();
  // A use inside a nested region is read by an op the analysis gave no
  // symbols, so it is not an endpoint.
  if (!state.position.contains(owner)) {
    return std::nullopt;
  }
  if (auto call = dyn_cast<CallOpInterface>(owner)) {
    BlockArgument arg = getCalleeArgument(call, use.getOperandNumber());
    if (!argToPartitioningAxes.contains(arg)) {
      return std::nullopt;
    }
    return nullptr;
  }
  // A barrier's operand is not an endpoint: the edges run from the barrier's
  // results, which resolve to the operand's producer.
  if (isa<stablehlo::OptimizationBarrierOp>(owner)) {
    return std::nullopt;
  }
  if (state.pending.contains(owner)) {
    return owner;
  }
  if (isSettledUpFront(owner)) {
    return nullptr;
  }
  return std::nullopt;
}

// The visit-order weight of an op: bytes of its largest tensor, then total
// elements over its tensors.
static std::pair<uint64_t, uint64_t> getTensorWeight(Operation *op) {
  uint64_t maxBytes = 0, totalElements = 0;
  auto addTensor = [&](Type type) {
    std::optional<double> bytes = staticTensorBytes(type);
    if (!bytes) {
      return;
    }
    maxBytes = std::max(maxBytes, static_cast<uint64_t>(*bytes));
    totalElements += cast<RankedTensorType>(type).getNumElements();
  };
  for (Type type : op->getOperandTypes()) {
    addTensor(type);
  }
  for (Type type : op->getResultTypes()) {
    addTensor(type);
  }
  return {maxBytes, totalElements};
}

/**
 * Decides when two axes are equivalent. Shardy has already (mostly) inserted
 * communication ops where necessary, but works on a physical mesh, so its
 * choices collide accidentally onto the same physical axis. Here every symbol
 * without a propagation dependency stays distinct.
 *
 * Propagation is choose-then-merge in one order over the described ops of all
 * analyzed functions:
 *  - An operator is visited once. Its chosen string is its base string,
 *    instantiated on fresh symbols; it then merges each edge to an already
 *    settled neighbour. Conflict-free stretches merge and conflicting ones
 *    stay distinct (a break, which Materialize turns into a collective), so
 *    the heaviest operators keep their axes shared with their neighbours and a
 *    break lands on a lighter one.
 *  - An edge merges exactly once, when its second endpoint settles, with
 *    producer and consumer in their own roles whichever side was visited last.
 *    Edges between endpoints settled up front merge before the first visit;
 *    a visit merges its own edges largest tensor first, so a conflict between
 *    them breaks the smaller tensor.
 *  - Reshards, casts, anchors, block arguments and callee arguments are
 *    settled up front. A call has no symbols of its own: it reads its callee's
 *    argument and return symbols. Nor has an optimization barrier: each result
 *    reads its operand's.
 *  - The order is descending weight (bytes of the largest tensor, then total
 *    elements), then block position. A callee's body is a subgraph replicated
 *    at every call site with identical entry and exit shardings, so each
 *    operator's weight is multiplied by its function's call count. That
 *    approximates inlining the callee and unifying the copies without doing
 *    so.
 *
 * Symbols that would sit twice on one operation or tensor are never merged;
 * the constraint structure rejects it (see overlap).
 */
void ShardyLogicalAxisAnalysis::propagate(PropagationState &state) {
  unsigned position = 0;
  for (Operation *func : analyzedFuncs) {
    for (Operation &op : func->getRegion(0).front()) {
      state.position[&op] = position++;
    }
  }
  // Edges follow block order: producers by position (arguments first), and
  // each producer's uses by consumer position, then operand number.
  auto addEdges = [&](Value producer) {
    std::optional<std::pair<Operation *, Value>> source =
        resolveProducer(producer, state);
    if (!source) {
      return;
    }
    // Use-list order is arbitrary; consumers go in block order.
    llvm::SmallVector<OpOperand *> uses = llvm::map_to_vector(
        producer.getUses(), [](OpOperand &use) { return &use; });
    llvm::sort(uses, [&](OpOperand *lhs, OpOperand *rhs) {
      return std::pair(state.position.lookup(lhs->getOwner()),
                       lhs->getOperandNumber()) <
             std::pair(state.position.lookup(rhs->getOwner()),
                       rhs->getOperandNumber());
    });
    for (OpOperand *usePtr : uses) {
      OpOperand &use = *usePtr;
      std::optional<Operation *> consumerOp = resolveConsumer(use, state);
      if (!consumerOp) {
        continue;
      }
      unsigned index = state.edges.size();
      state.edges.push_back(
          {producer, &use, source->second, source->first, *consumerOp});
      for (Operation *op : {source->first, *consumerOp}) {
        if (op) {
          state.edgesOf[op].push_back(index);
        }
      }
    }
  };
  for (Operation *func : analyzedFuncs) {
    Block &body = func->getRegion(0).front();
    for (BlockArgument arg : body.getArguments()) {
      addEdges(arg);
    }
    for (Operation &op : body) {
      for (OpResult result : op.getResults()) {
        addEdges(result);
      }
    }
  }
  for (PropagationEdge &edge : state.edges) {
    if (state.isSettled(edge.producerOp) && state.isSettled(edge.consumerOp)) {
      mergeEdge(edge);
    }
  }
  for (Operation *op : getVisitOrder(state)) {
    visitOperator(state, op);
    // An engine failure ends the analysis; the remaining ops stay unvisited.
    if (!valid) {
      return;
    }
  }
  assert(state.settled.size() == state.pending.size() &&
         "every described op is visited");
}

llvm::SmallVector<Operation *>
ShardyLogicalAxisAnalysis::getVisitOrder(const PropagationState &state) {
  llvm::DenseMap<Operation *, uint64_t> callCounts = getCallCounts();
  struct Visit {
    std::pair<uint64_t, uint64_t> weight;
    unsigned position;
    Operation *op;
  };
  llvm::SmallVector<Visit> order;
  for (const auto &[op, description] : state.pending) {
    auto [bytes, elements] = getTensorWeight(op);
    uint64_t count = callCounts.at(op->getParentOp());
    order.push_back(
        {{bytes * count, elements * count}, state.position.at(op), op});
  }
  llvm::sort(order, [](const Visit &lhs, const Visit &rhs) {
    if (lhs.weight != rhs.weight) {
      return lhs.weight > rhs.weight;
    }
    return lhs.position < rhs.position;
  });
  return llvm::map_to_vector(order,
                             [](const Visit &visit) { return visit.op; });
}

// How many times each analyzed function runs per execution of the main
// function: one for main, and for a callee the sum over its call sites of the
// caller's count. Calls are unconditional, so every call in a top-level body
// counts.
llvm::DenseMap<Operation *, uint64_t>
ShardyLogicalAxisAnalysis::getCallCounts() {
  llvm::DenseMap<Operation *, llvm::SmallVector<Operation *>> callers;
  for (Operation *func : analyzedFuncs) {
    for (CallOpInterface call :
         func->getRegion(0).front().getOps<CallOpInterface>()) {
      callers[resolveCallee(call)].push_back(func);
    }
  }
  llvm::DenseMap<Operation *, uint64_t> counts;
  llvm::DenseSet<Operation *> inProgress;
  auto count = [&](auto &self, Operation *func) -> uint64_t {
    if (func == sdy_func) {
      return counts[func] = 1;
    }
    if (auto it = counts.find(func); it != counts.end()) {
      return it->second;
    }
    bool inserted = inProgress.insert(func).second;
    assert(inserted && "the call graph is acyclic");
    (void)inserted;
    uint64_t total = 0;
    for (Operation *caller : callers.lookup(func)) {
      total += self(self, caller);
    }
    inProgress.erase(func);
    return counts[func] = total;
  };
  for (Operation *func : analyzedFuncs) {
    count(count, func);
  }
  return counts;
}

llvm::SmallVector<NeighbourTensor>
ShardyLogicalAxisAnalysis::getNeighbourTensors(
    const PropagationState &state, llvm::ArrayRef<unsigned> edgeIndices,
    Operation *op) {
  llvm::SmallVector<NeighbourTensor> neighbours;
  for (unsigned index : edgeIndices) {
    const PropagationEdge &edge = state.edges[index];
    bool opIsConsumer = edge.consumerOp == op;
    int64_t tensor = opIsConsumer
                         ? edge.use->getOperandNumber()
                         : cast<OpResult>(edge.producerEnd).getResultNumber();
    std::optional<TensorAxesToPartitionAxes> digits =
        opIsConsumer ? getProducerTensorPartitionDims(edge.producer)
                     : getTensorPartitionDims(*edge.use);
    assert(digits && "an edge joins two mapped tensors");
    Type type =
        opIsConsumer ? edge.use->get().getType() : edge.producerEnd.getType();
    std::optional<double> bytes = staticTensorBytes(type);
    assert(bytes && "a described op's tensors are statically shaped");
    neighbours.push_back({!opIsConsumer, tensor, *bytes, std::move(*digits)});
  }
  return neighbours;
}

namespace {

// The state of the neighbours' digits in `solution`, as a string on the key's
// axes (labelExtents): each neighbour dimension's digits are identified with
// the key axes laid on that dimension.
//
// A dimension never mixes peeled axes, which the key doesn't see, with key
// axes: a kind's peelBatch peels every axis of a dimension or none. A dimension
// of peeled axes has nothing to bind.
CanonicalString projectNeighbours(axis::IncrementalAxisConstraints &solution,
                                  const Neighbourhood &hood,
                                  llvm::ArrayRef<uint64_t> labelExtents) {
  llvm::SmallVector<DigitBinding> bindings;
  for (const NeighbourTensor &neighbour : hood.tensors) {
    llvm::ArrayRef<sdy::DimMappingAttr> dimMappings =
        hood.description.axes.getMappings(neighbour.isResult)[neighbour.tensor]
            .getDimMappings();
    assert(neighbour.digits.size() == dimMappings.size() &&
           "an edge joins two tensors of one rank");
    for (auto [dimMapping, digits] :
         llvm::zip_equal(dimMappings, neighbour.digits)) {
      DigitBinding binding;
      for (int64_t axis : dimMapping.getFactorIndices()) {
        if (!hood.axisMap[axis].peeled) {
          binding.labels.push_back(hood.axisMap[axis].index);
        }
      }
      assert((binding.labels.empty() ||
              binding.labels.size() == dimMapping.getFactorIndices().size()) &&
             "a dimension never mixes peeled and key axes");
      if (binding.labels.empty() && !dimMapping.getFactorIndices().empty()) {
        continue;
      }
      binding.digits = digits;
      bindings.push_back(std::move(binding));
    }
  }
  return StringDomain::project(solution, labelExtents, bindings);
}

// The description with its axes cut where the neighbours' digits fall: every
// settled neighbour of a tensor dimension contributes its digit extents, and
// the axes are cut at the union of their boundaries. If the cuts don't nest
// within an axis, the description stays as it is and its axes are coarser
// than the digits.
RefinedAxes refineByNeighbours(const GrammarDescription &description,
                               llvm::ArrayRef<NeighbourTensor> neighbours) {
  llvm::SmallVector<llvm::SmallVector<DigitLists>> digits[2];
  for (bool isResult : {false, true}) {
    for (sdy::TensorMappingAttr mapping :
         description.axes.getMappings(isResult)) {
      digits[isResult].emplace_back(mapping.getRank());
    }
  }
  for (const NeighbourTensor &neighbour : neighbours) {
    auto &dims = digits[neighbour.isResult][neighbour.tensor];
    for (auto [dim, dimDigits] : llvm::zip_equal(dims, neighbour.digits)) {
      llvm::SmallVector<int64_t> extents;
      for (axis::AxisSymbol digit : dimDigits) {
        if (digit.getExtent() != 1) {
          extents.push_back(digit.getExtent());
        }
      }
      dim.push_back(std::move(extents));
    }
  }
  FailureOr<RefinedAxes> refined =
      refineAxesByAll(description, digits[false], digits[true]);
  if (succeeded(refined)) {
    return std::move(*refined);
  }
  RefinedAxes unrefined{description, {}};
  for (int64_t axis : llvm::seq<int64_t>(0, description.axes.getNumAxes())) {
    unrefined.split.push_back({axis});
  }
  return unrefined;
}

// Whether `string` has a label for every key axis, with its full extent.
bool stringFitsKey(const CanonicalString &string,
                   llvm::ArrayRef<uint64_t> labelExtents) {
  if (string.getLabels().size() != labelExtents.size()) {
    return false;
  }
  for (auto [index, label] : llvm::enumerate(string.getLabels())) {
    if (label != index || string.getLabelExtent(index) != labelExtents[index]) {
      return false;
    }
  }
  return true;
}

// The extents each coarse axis of `refined` became, as a recorded choice
// stores them.
llvm::SmallVector<llvm::SmallVector<int64_t>>
getRefinedExtents(const RefinedAxes &refined) {
  return llvm::map_to_vector(
      refined.split, [&](llvm::ArrayRef<int64_t> pieces) {
        return llvm::map_to_vector(pieces, [&](int64_t piece) {
          return refined.description.axes.getAxisExtent(piece);
        });
      });
}

} // namespace

bool ShardyLogicalAxisAnalysis::choosesDerivedString(Operation *op) const {
  auto it = records.find(op);
  if (!deriveOperators || it == records.end())
    return false;
  const OperatorChoice &choice = it->second.choice;
  if (getGrammarRegistry(op->getContext())
          .getRules(choice.description.kind.getValue())
          .empty())
    return false;
  DerivationCache::Access derivation =
      getDerivationCache(op->getContext()).use();
  InternedKey key = internKey(derivation, op, choice.description);
  return choice.chosen != getBaseString(derivation, key.id);
}

ShardyLogicalAxisAnalysis::OperatorChoice ShardyLogicalAxisAnalysis::makeChoice(
    GrammarDescription description, llvm::SmallVector<KeyAxisRef> axisMap,
    CanonicalString chosen, const CanonicalString &incoming,
    ShardingChoiceAttr record) {
  bool tightens = !StringDomain::dominates(chosen, incoming);
  return OperatorChoice{std::move(description), std::move(axisMap),
                        std::move(chosen), tightens, record};
}

LogicalResult ShardyLogicalAxisAnalysis::verifyCoverage() {
  bool covered = true;
  // Walked in block order, so the diagnostics come out in program order.
  for (Operation *func : analyzedFuncs) {
    func->walk([&](Operation *op) {
      auto it = records.find(op);
      if (it == records.end()) {
        return;
      }
      const OperatorRecord &record = it->second;
      const OperatorChoice &choice = record.choice;
      if (choice.tightens) {
        op->emitRemark("operator choice tightened the incoming state");
      }

      // The op's own tensors in their final state, projected like the
      // neighbours' at the visit.
      llvm::SmallVector<NeighbourTensor> tensors;
      for (bool isResult : {false, true}) {
        for (int64_t tensor : llvm::seq<int64_t>(
                 0, choice.description.axes.getMappings(isResult).size())) {
          tensors.push_back({isResult, tensor, /*bytes=*/0,
                             getTensorPartitionDims(record, isResult, tensor)});
        }
      }
      llvm::ArrayRef<CanonicalString::Label> labels = choice.chosen.getLabels();
      assert(llvm::equal(labels, llvm::seq<size_t>(0, labels.size())) &&
             "a chosen string labels every key axis");
      llvm::SmallVector<uint64_t> labelExtents = llvm::map_to_vector(
          llvm::seq<size_t>(0, labels.size()),
          [&](size_t label) { return choice.chosen.getLabelExtent(label); });
      CanonicalString finalState = projectNeighbours(
          axisConstraints,
          Neighbourhood{choice.description, choice.axisMap, tensors},
          labelExtents);
      if (!StringDomain::dominates(choice.chosen, finalState)) {
        op->emitError("final state is not dominated by the chosen string");
        covered = false;
      }
    });
  }
  return success(covered);
}

ShardyLogicalAxisAnalysis::OperatorChoice ShardyLogicalAxisAnalysis::baseChoice(
    const GrammarDescription &description,
    llvm::ArrayRef<NeighbourTensor> neighbours) {
  llvm::SmallVector<KeyAxisRef> identity = llvm::map_to_vector(
      llvm::seq<int64_t>(0, description.axes.getNumAxes()),
      [](int64_t axis) { return KeyAxisRef::keyAxis(axis); });
  llvm::SmallVector<uint64_t> extents(description.axes.getAxisExtents());
  CanonicalString incoming = projectNeighbours(
      axisConstraints, Neighbourhood{description, identity, neighbours},
      extents);
  return makeChoice(description, std::move(identity),
                    StringDomain::terminal(description), incoming,
                    ShardingChoiceAttr());
}

std::optional<ShardyLogicalAxisAnalysis::OperatorChoice>
ShardyLogicalAxisAnalysis::replayChoice(
    Operation *op, const GrammarDescription &description,
    ShardingChoiceAttr recorded, llvm::ArrayRef<NeighbourTensor> neighbours) {
  llvm::SmallVector<llvm::SmallVector<int64_t>> pieces;
  for (DenseI64ArrayAttr axisPieces : recorded.getAxes()) {
    pieces.emplace_back(axisPieces.asArrayRef());
  }
  FailureOr<RefinedAxes> refined = refineAxesToExtents(description, pieces);
  if (failed(refined)) {
    op->emitError() << kShardingChoiceAttrName
                    << " axes do not refine this operator's axes";
    valid = false;
    return std::nullopt;
  }
  CanonicalString chosen = getChosenString(recorded);
  InternedKey key;
  {
    DerivationCache::Access derivation =
        getDerivationCache(op->getContext()).use();
    key = internRootKey(derivation, op, refined->description);
    if (!stringFitsKey(chosen, key.extents)) {
      op->emitError() << kShardingChoiceAttrName
                      << " string does not fit this operator's key axes";
      valid = false;
      return std::nullopt;
    }
    // A recorded string is replayed only if the operator could have derived
    // it: the base string, or a member of its frontier. The frontier is looked
    // up only when the string is not the base string. It is the decimated
    // frontier the unit's plan is later chosen from (choosePlan), so a string
    // recorded under another decimation threshold may be refused.
    if (chosen != getBaseString(derivation, key.id)) {
      FailureOr<llvm::ArrayRef<ParetoEntry>> frontier =
          lookupFrontier(derivation, op, key.id);
      if (failed(frontier)) {
        valid = false;
        return std::nullopt;
      }
      if (llvm::none_of(*frontier, [&](const ParetoEntry &entry) {
            return entry.value == chosen;
          })) {
        op->emitError() << kShardingChoiceAttrName
                        << " string is not derivable for this operator";
        valid = false;
        return std::nullopt;
      }
    }
  }
  Neighbourhood hood{refined->description, key.axisMap, neighbours};
  CanonicalString incoming =
      projectNeighbours(axisConstraints, hood, key.extents);
  return makeChoice(std::move(refined->description), std::move(key.axisMap),
                    std::move(chosen), incoming, ShardingChoiceAttr());
}

std::optional<ShardyLogicalAxisAnalysis::OperatorChoice>
ShardyLogicalAxisAnalysis::selectChoice(
    Operation *op, const GrammarDescription &description,
    llvm::ArrayRef<NeighbourTensor> neighbours) {
  RefinedAxes refined = refineByNeighbours(description, neighbours);
  InternedKey key;
  FailureOr<llvm::ArrayRef<ParetoEntry>> frontier = failure();
  {
    DerivationCache::Access derivation =
        getDerivationCache(op->getContext()).use();
    key = internRootKey(derivation, op, refined.description);
    frontier = lookupFrontier(derivation, op, key.id);
  }
  if (failed(frontier)) {
    valid = false;
    return std::nullopt;
  }
  Neighbourhood hood{refined.description, key.axisMap, neighbours};
  CanonicalString incoming =
      projectNeighbours(axisConstraints, hood, key.extents);
  size_t index =
      selectString(axisConstraints, *frontier, incoming, hood, meshPrimes);
  CanonicalString chosen = (*frontier)[index].value;
  ShardingChoiceAttr record =
      makeShardingChoice(op->getContext(), getRefinedExtents(refined), chosen);
  return makeChoice(std::move(refined.description), std::move(key.axisMap),
                    std::move(chosen), incoming, record);
}

// Chooses the string `op`'s record is instantiated from.
//
// - The base path: the base string of the description, for a kind without
//   rules or when operators aren't derived.
// - The replay path: an op already carrying a ShardingChoiceAttr takes the
//   recorded string on the recorded refinement, with no selection. Each
//   analysis build sees different IR (casts, reshards), so selecting again
//   could pick another string than the one earlier passes already acted on.
// - The select path: otherwise the string comes from the op's derivation
//   frontier, and is recorded by writeChoices.
std::optional<ShardyLogicalAxisAnalysis::OperatorChoice>
ShardyLogicalAxisAnalysis::chooseString(
    PropagationState &state, Operation *op,
    llvm::ArrayRef<NeighbourTensor> neighbours) {
  const GrammarDescription &description = state.pending.find(op)->second;
  bool derive = deriveOperators && !getGrammarRegistry(op->getContext())
                                        .getRules(description.kind.getValue())
                                        .empty();
  if (!derive) {
    return baseChoice(description, neighbours);
  }
  if (auto recorded =
          op->getAttrOfType<ShardingChoiceAttr>(kShardingChoiceAttrName)) {
    return replayChoice(op, description, recorded, neighbours);
  }
  return selectChoice(op, description, neighbours);
}

void ShardyLogicalAxisAnalysis::writeChoices() const {
  for (const auto &[op, record] : records) {
    ShardingChoiceAttr choice = record.choice.record;
    // An op can already carry its record when a pass reuses an analysis that
    // an earlier pass preserved and wrote. A preserved analysis may only hold
    // ops that pass left in place: records exist only for derived ops, and
    // Materialize erases only reshards. A pass that erases derived ops must
    // not preserve the analysis.
    if (choice && !op->hasAttr(kShardingChoiceAttrName)) {
      op->setAttr(kShardingChoiceAttrName, choice);
    }
  }
}

// Visits one operator: chooses its string, builds its record, and merges its
// edges to the settled neighbours.
void ShardyLogicalAxisAnalysis::visitOperator(PropagationState &state,
                                              Operation *op) {
  llvm::SmallVector<unsigned> ready;
  for (unsigned index : state.edgesOf[op]) {
    const PropagationEdge &edge = state.edges[index];
    Operation *neighbour =
        edge.producerOp == op ? edge.consumerOp : edge.producerOp;
    assert(neighbour != op && "an edge joins two operators");
    if (!edge.merged && state.isSettled(neighbour)) {
      ready.push_back(index);
    }
  }
  // The visit's edges merge largest tensor first, ties in edge order: the edge
  // merged later keeps a conflict, so the break lands on the smaller tensor.
  // An edge that becomes ready at a later visit still merges after these. The
  // selection sandbox merges the neighbours in this order too.
  auto edgeBytes = [&](unsigned index) {
    std::optional<double> bytes =
        staticTensorBytes(state.edges[index].producer.getType());
    assert(bytes && "a described op's tensors are statically shaped");
    return *bytes;
  };
  llvm::stable_sort(ready, [&](unsigned lhs, unsigned rhs) {
    return edgeBytes(lhs) > edgeBytes(rhs);
  });

  llvm::SmallVector<NeighbourTensor> neighbours =
      getNeighbourTensors(state, ready, op);
  std::optional<OperatorChoice> choice = chooseString(state, op, neighbours);
  if (!choice) {
    return;
  }
  buildRecord(op, std::move(*choice));
  for (unsigned index : ready) {
    mergeEdge(state.edges[index]);
  }
  state.settled.insert(op);
}

void ShardyLogicalAxisAnalysis::mergeEdge(PropagationEdge &edge) {
  assert(!edge.merged && "an edge merges once");
  edge.merged = true;
  std::optional<TensorAxesToPartitionAxes> producerMapping =
      getProducerTensorPartitionDims(edge.producer);
  std::optional<TensorAxesToPartitionAxes> consumerMapping =
      getTensorPartitionDims(*edge.use);
  assert(producerMapping && consumerMapping &&
         producerMapping->size() == consumerMapping->size() &&
         "an edge joins two mapped tensors of one rank");
  mergeProducedAndConsumedAxes(*producerMapping, *consumerMapping,
                               axisConstraints);
}

static StringRef
getConflictName(axis::IncrementalAxisConstraints::MergeConflict conflict) {
  using MergeConflict = axis::IncrementalAxisConstraints::MergeConflict;
  switch (conflict) {
  case MergeConflict::Overlap:
    return "overlap";
  case MergeConflict::Order:
    return "order";
  case MergeConflict::Unaligned:
    return "unaligned";
  case MergeConflict::Local:
    return "local";
  case MergeConflict::None:
    break;
  }
  llvm_unreachable("a break has a conflict");
}

// The digits of a resolved string that meet the stretch of `extent` digits
// whose minor-most has stride `stride`, major-first. A digit that straddles a
// bound of the stretch is included whole.
static llvm::SmallVector<axis::AxisSymbol>
getStretchDigits(llvm::ArrayRef<axis::AxisSymbol> symbols, uint64_t stride,
                 uint64_t extent) {
  llvm::SmallVector<uint64_t> extents = llvm::map_to_vector(
      symbols, [](axis::AxisSymbol symbol) { return symbol.getExtent(); });
  llvm::SmallVector<axis::AxisSymbol> digits;
  for (auto [symbol, digitStride] :
       llvm::zip_equal(symbols, axis::digitStrides(extents))) {
    if (symbol.getExtent() != 1 && digitStride < stride * extent &&
        digitStride * symbol.getExtent() > stride) {
      digits.push_back(symbol);
    }
  }
  return digits;
}

void ShardyLogicalAxisAnalysis::printBreakReport(llvm::raw_ostream &os) {
  // One line per break, e.g.
  //   break reason=overlap func=@main from=stablehlo.transpose#0
  //     to=stablehlo.add(1) tensor=tensor<8x8xf32> dim=0 stride=1
  //     from-digits=8 to-digits=8 from-loc=loc(...) to-loc=loc(...)
  // For an edge, `from` is the produced value (`op#result`, `arg#N`) and `to`
  // is the use (`op(operand)`). For a reshard point, `from` is its input use
  // and `to` its result value. The digits are each side's extents in the
  // stretch, major-first, with `L` marking a local digit. Reading the final
  // solution changes nothing: `conflicts` only plans a meet, and `resolve` only
  // canonicalizes.
  unsigned numBreaks = 0;
  auto printDigits = [&](llvm::ArrayRef<axis::AxisSymbol> digits) {
    llvm::interleave(
        digits, os,
        [&](axis::AxisSymbol digit) {
          os << digit.getExtent() << (isUnshardable(digit) ? "L" : "");
        },
        "x");
  };
  auto printBreak = [&](StringRef reason, Value tensor, StringRef from,
                        StringRef to, Location fromLoc, Location toLoc,
                        unsigned dim, uint64_t stride, uint64_t extent,
                        llvm::ArrayRef<axis::AxisSymbol> fromString,
                        llvm::ArrayRef<axis::AxisSymbol> toString) {
    llvm::SmallVector<axis::AxisSymbol> fromDigits =
        getStretchDigits(fromString, stride, extent);
    llvm::SmallVector<axis::AxisSymbol> toDigits =
        getStretchDigits(toString, stride, extent);
    ++numBreaks;
    Operation *func = tensor.getParentBlock()->getParentOp();
    os << "break reason=" << reason << " func=@"
       << cast<SymbolOpInterface>(func).getName() << " from=" << from
       << " to=" << to << " tensor=" << tensor.getType() << " dim=" << dim
       << " stride=" << stride << " from-digits=";
    printDigits(fromDigits);
    os << " to-digits=";
    printDigits(toDigits);
    os << " from-loc=" << fromLoc << " to-loc=" << toLoc << "\n";
  };
  auto describeValue = [](Value value) {
    if (auto arg = dyn_cast<BlockArgument>(value)) {
      return ("arg#" + llvm::Twine(arg.getArgNumber())).str();
    }
    auto result = cast<OpResult>(value);
    return (result.getOwner()->getName().getStringRef() + "#" +
            llvm::Twine(result.getResultNumber()))
        .str();
  };
  auto describeUse = [](OpOperand &use) {
    return (use.getOwner()->getName().getStringRef() + "(" +
            llvm::Twine(use.getOperandNumber()) + ")")
        .str();
  };

  os << "===== Break report: @" << cast<SymbolOpInterface>(sdy_func).getName()
     << " =====\n";
  // Walks the edges mergeEdge merged, by consumer in block order, and reads
  // each dimension's still-distinct stretches off the final solution.
  for (Operation *func : analyzedFuncs) {
    for (Operation &op : func->getRegion(0).front()) {
      for (OpOperand &use : op.getOpOperands()) {
        std::optional<TensorAxesToPartitionAxes> producerMapping =
            getProducerTensorPartitionDims(use.get());
        std::optional<TensorAxesToPartitionAxes> consumerMapping =
            getTensorPartitionDims(use);
        if (!producerMapping || !consumerMapping) {
          continue;
        }
        for (auto [dim, producerDim, consumerDim] :
             llvm::enumerate(*producerMapping, *consumerMapping)) {
          for (const axis::IncrementalAxisConstraints::ConflictRange &range :
               axisConstraints.conflicts(producerDim, consumerDim)) {
            printBreak(getConflictName(range.conflict), use.get(),
                       describeValue(use.get()), describeUse(use),
                       use.get().getLoc(), op.getLoc(), dim, range.stride,
                       range.extent, axisConstraints.resolve(producerDim),
                       axisConstraints.resolve(consumerDim));
          }
        }
      }
      // A reshard point gives its input and result their own symbols up front
      // (see buildInitialSymbolsFor), so its sides never conflict in a merge.
      // A dimension is broken if they still resolve differently, i.e. no
      // later merge joined them.
      if (!isReshardPoint(&op)) {
        continue;
      }
      const DimToSymbol &lhsSymbols = reshardLHSSymbols.at(&op);
      const DimToSymbol &rhsSymbols = reshardRHSSymbols.at(&op);
      OpOperand &input = op.getOpOperand(0);
      Value result = op.getResult(0);
      for (auto [dim, lhs, rhs] : llvm::enumerate(lhsSymbols, rhsSymbols)) {
        llvm::SmallVector<axis::AxisSymbol> lhsDigits =
            axisConstraints.resolve(lhs);
        llvm::SmallVector<axis::AxisSymbol> rhsDigits =
            axisConstraints.resolve(rhs);
        if (lhsDigits == rhsDigits) {
          continue;
        }
        printBreak("reshard-point", result, describeUse(input),
                   describeValue(result), op.getLoc(), op.getLoc(), dim,
                   /*stride=*/1, lhs.getExtent(), lhsDigits, rhsDigits);
      }
    }
  }
  os << "===== End break report: " << numBreaks << " breaks =====\n";
}

// Prints one symbol as its resolved SSA factor name, falling back to a
// synthetic "aN" name when no factor has been assigned yet (e.g. mid-rewrite).
static void printAxisSymbol(llvm::raw_ostream &os,
                            ShardyLogicalAxisAnalysis &axisAnalysis,
                            axis::AxisSymbol symbol) {
  if (Value factor = axisAnalysis.getLogicalAxis(symbol)) {
    factor.printAsOperand(os, OpPrintingFlags());
  } else {
    os << "a" << symbol.getId();
  }
  if (axisAnalysis.isUnshardable(symbol)) {
    os << "(unshardable)";
  }
}

// Prints a "list of lists" of axis symbols, one bracketed group per tensor
// dimension, e.g. " [%ax1, %ax2] [%ax3]".
static void printAxesPerDimension(
    llvm::raw_ostream &os, ShardyLogicalAxisAnalysis &axisAnalysis,
    llvm::ArrayRef<llvm::SmallVector<axis::AxisSymbol>> axesPerDim) {
  for (const auto &dimSymbols : axesPerDim) {
    os << " [";
    llvm::interleaveComma(dimSymbols, os, [&](const axis::AxisSymbol &symbol) {
      printAxisSymbol(os, axisAnalysis, symbol);
    });
    os << "]";
  }
}

void dumpValueAxes(llvm::raw_ostream &os, Block *block,
                   ShardyLogicalAxisAnalysis &axisAnalysis) {
  os << "===== Logical Axes per Value =====\n";
  for (BlockArgument arg : block->getArguments()) {
    auto axes = axisAnalysis.getTensorPartitionDims(arg);
    if (!axes) {
      continue;
    }
    arg.printAsOperand(os, OpPrintingFlags());
    os << " :";
    printAxesPerDimension(os, axisAnalysis, *axes);
    os << "\n";
  }
  for (Operation &op : block->getOperations()) {
    for (OpResult result : op.getResults()) {
      auto axes = axisAnalysis.getTensorPartitionDims(result);
      if (!axes) {
        continue;
      }
      result.printAsOperand(os, OpPrintingFlags());
      os << " :";
      printAxesPerDimension(os, axisAnalysis, *axes);
      os << "\n";
    }
  }
  os << "===== End Logical Axes per Value =====\n";
}

void dumpOperationAxes(llvm::raw_ostream &os, Block *block,
                       ShardyLogicalAxisAnalysis &axisAnalysis) {
  os << "===== Logical Axes per Operation =====\n";
  for (Operation &op : block->getOperations()) {
    auto axes = axisAnalysis.getPartitioningAxes(&op);
    op.print(os, OpPrintingFlags().skipRegions());
    os << " :";
    printAxesPerDimension(os, axisAnalysis, axes);
    os << "\n";
  }
  os << "===== End Logical Axes per Operation =====\n";
}

TypedValue<axis::AxisFactorType>
createLogicalAxisFactor(axis::AxisSymbol symbol,
                        ShardyLogicalAxisAnalysis &axisAnalysis,
                        OpBuilder &builder, Location loc) {
  Value axisValue;
  if (axisAnalysis.isUnshardable(symbol)) {
    axisValue =
        builder.create<DeviceLocalAxisOp>(loc, symbol.getExtent()).getAxis();
  } else {
    axisValue =
        builder.create<LogicalMeshAxesOp>(loc, symbol.getExtent()).getAxis();
  }
  return axis::viewAxisAsFactor(axisValue, builder, loc);
}

TypedValue<axis::AxisFactorType> getOrCreateLogicalAxisFactor(
    axis::AxisSymbol symbol, ShardyLogicalAxisAnalysis &axisAnalysis,
    OpBuilder &builder, Location loc,
    llvm::DenseMap<axis::AxisSymbol, TypedValue<axis::AxisFactorType>>
        &symbolToFactor) {
  if (auto it = symbolToFactor.find(symbol); it != symbolToFactor.end()) {
    return it->second;
  }
  TypedValue<axis::AxisFactorType> factor;
  if (Value anchored = axisAnalysis.getLogicalAxis(symbol)) {
    factor = cast<TypedValue<axis::AxisFactorType>>(anchored);
  } else {
    factor = createLogicalAxisFactor(symbol, axisAnalysis, builder, loc);
  }
  symbolToFactor[symbol] = factor;
  return factor;
}
} // namespace mlir::enzyme::distributed