// Replaces the device-id ops of an exported program with a rank argument, for
// backends that reject `stablehlo.partition_id` and `stablehlo.replica_id`
// (Neuron).
//
// The pass runs on the output of distributed-to-stablehlo, a public @main that
// enters the manual per-device @main_per_device through
// @SPMDFullToShardShape. It reads only func and stablehlo ops and the module's
// partition and replica counts, so other producers of that form can use it.
//
// The rank enters as data, the way every other argument does:
// - @main takes a trailing tensor<Nxui32> tiled one element per device, which
//   an executor fills with iota(N);
// - @main_per_device takes the trailing tensor<1xui32> that is its device's
//   element and reshapes it once to the scalar a partition_id produced;
// - each callee that reads the rank, directly or through its own callees,
//   takes that scalar as a trailing argument.
// Both entry arguments carry `distributed.device_rank`, which tells an
// executor what to feed them. A module without partition_id gets no argument.
//
// With one replica (every export), replica_id is the constant 0.

#include "src/enzyme_ad/jax/Passes/Distributed/DistributedToStablehlo.h"
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/SymbolTable.h"
#include "stablehlo/dialect/StablehloOps.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"

#include <string>

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_DISTRIBUTEDRANKARGUMENTPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

// Marks the argument of @main and of @main_per_device that holds the rank.
constexpr llvm::StringLiteral kDeviceRankAttrName = "distributed.device_rank";

// @main_per_device and the one call that enters it from the public @main.
struct EntryCall {
  func::FuncOp perDevice;
  func::CallOp call;
};

// Finds @main_per_device and its one call, which must sit in @main.
FailureOr<EntryCall> findEntryCall(ModuleOp module) {
  auto perDevice = module.lookupSymbol<func::FuncOp>(kPerDeviceEntryName);
  if (!perDevice)
    return module.emitError()
           << "expected a func.func @" << kPerDeviceEntryName
           << " called from a global-shaped @main, as distributed-to-stablehlo "
              "exports it";

  std::optional<SymbolTable::UseRange> uses =
      SymbolTable::getSymbolUses(perDevice, module);
  func::CallOp call;
  if (uses && llvm::hasSingleElement(*uses))
    call = dyn_cast<func::CallOp>(uses->begin()->getUser());
  auto describeExpected = [](InFlightDiagnostic diagnostic) {
    diagnostic << "expected exactly one reference to @" << kPerDeviceEntryName
               << ": a func.call in @" << kEntryFunctionName;
    return diagnostic;
  };
  if (!call)
    return describeExpected(perDevice.emitError());
  auto caller = call->getParentOfType<func::FuncOp>();
  if (!caller || caller.getSymName() != kEntryFunctionName)
    return describeExpected(call.emitError());
  return EntryCall{perDevice, call};
}

// The functions the entry reaches through func.call, itself included.
llvm::SmallPtrSet<Operation *, 16>
getReachable(func::FuncOp entry, SymbolTableCollection &symbols) {
  llvm::SmallPtrSet<Operation *, 16> reachable;
  SmallVector<func::FuncOp> worklist{entry};
  reachable.insert(entry);
  while (!worklist.empty()) {
    func::FuncOp function = worklist.pop_back_val();
    function.walk([&](func::CallOp call) {
      auto callee = symbols.lookupNearestSymbolFrom<func::FuncOp>(
          call, call.getCalleeAttr());
      assert(callee && "the func.call verifier resolves its callee");
      if (reachable.insert(callee).second)
        worklist.push_back(callee);
    });
  }
  return reachable;
}

// The functions that need the rank: those holding a partition_id, in any
// nested region, and every caller of one, transitively. Each must be reached
// from `entry` and referenced only by func.call, since each of its references
// gains the rank as an operand.
FailureOr<llvm::SmallSetVector<func::FuncOp, 8>>
getRankReaders(ModuleOp module, func::FuncOp entry) {
  SymbolTableCollection symbols;
  llvm::SmallPtrSet<Operation *, 16> reachable = getReachable(entry, symbols);
  auto describeReader = [](InFlightDiagnostic diagnostic, func::FuncOp reader) {
    diagnostic << "expected @" << reader.getSymName()
               << ", which reads the device rank, ";
    return diagnostic;
  };

  llvm::SmallSetVector<func::FuncOp, 8> readers;
  for (auto function : module.getOps<func::FuncOp>()) {
    WalkResult found = function.walk(
        [](stablehlo::PartitionIdOp) { return WalkResult::interrupt(); });
    if (!found.wasInterrupted())
      continue;
    if (!reachable.contains(function))
      return describeReader(function.emitError(), function)
             << "to be reached from @" << kPerDeviceEntryName
             << " through func.call";
    readers.insert(function);
  }

  // `readers` grows while it is walked, which visits each caller once.
  for (size_t index = 0; index < readers.size(); ++index) {
    func::FuncOp function = readers[index];
    if (function == entry)
      continue;
    std::optional<SymbolTable::UseRange> uses =
        SymbolTable::getSymbolUses(function, module);
    assert(uses && "findEntryCall saw every symbol use in the module");
    for (const SymbolTable::SymbolUse &use : *uses) {
      auto call = dyn_cast<func::CallOp>(use.getUser());
      if (!call)
        return describeReader(use.getUser()->emitError(), function)
               << "to be referenced only by func.call";
      auto caller = call->getParentOfType<func::FuncOp>();
      if (!caller || !reachable.contains(caller))
        return describeReader(call.emitError(), function)
               << "to be called only from functions that @"
               << kPerDeviceEntryName << " reaches through func.call";
      readers.insert(caller);
    }
  }
  return readers;
}

// Appends the rank argument to `function`, replaces its partition_ids with the
// scalar rank, and passes the scalar on to the calls of `readers`.
void addRankArgument(func::FuncOp function, bool isEntry,
                     const llvm::SmallSetVector<func::FuncOp, 8> &readers) {
  OpBuilder builder(function.getContext());
  Location loc = function.getLoc();
  auto scalarType =
      RankedTensorType::get({}, builder.getIntegerType(32, false));
  Type argumentType =
      isEntry ? RankedTensorType::get({1}, scalarType.getElementType())
              : scalarType;
  DictionaryAttr argumentAttrs =
      isEntry ? builder.getDictionaryAttr(builder.getNamedAttr(
                    kDeviceRankAttrName, builder.getUnitAttr()))
              : DictionaryAttr();
  unsigned index = function.getNumArguments();
  (void)function.insertArgument(index, argumentType, argumentAttrs, loc);

  Value rank = function.getArgument(index);
  if (isEntry) {
    builder.setInsertionPointToStart(&function.front());
    rank = stablehlo::ReshapeOp::create(builder, loc, scalarType, rank);
  }

  SmallVector<stablehlo::PartitionIdOp> partitionIds;
  function.walk([&](Operation *op) {
    if (auto partitionId = dyn_cast<stablehlo::PartitionIdOp>(op)) {
      partitionIds.push_back(partitionId);
      return;
    }
    auto call = dyn_cast<func::CallOp>(op);
    if (call && llvm::any_of(readers, [&](func::FuncOp reader) {
          return reader.getSymName() == call.getCallee();
        }))
      call.getOperandsMutable().append(rank);
  });
  for (stablehlo::PartitionIdOp partitionId : partitionIds) {
    partitionId.replaceAllUsesWith(rank);
    partitionId.erase();
  }
}

// Gives @main the global rank argument, tiled one element per device, and
// enters it into the per-device program as every other argument enters.
void addGlobalRankArgument(func::CallOp call, int64_t deviceCount) {
  auto main = call->getParentOfType<func::FuncOp>();
  OpBuilder builder(call);
  Location loc = call.getLoc();
  Type elementType = builder.getIntegerType(32, false);
  auto globalType = RankedTensorType::get({deviceCount}, elementType);
  auto localType = RankedTensorType::get({1}, elementType);
  std::string sharding = "{devices=[" + std::to_string(deviceCount) + "]<=[" +
                         std::to_string(deviceCount) + "]}";

  NamedAttribute attrs[] = {
      builder.getNamedAttr(kDeviceRankAttrName, builder.getUnitAttr()),
      builder.getNamedAttr(kShardingAttrName, builder.getStringAttr(sharding)),
  };
  unsigned index = main.getNumArguments();
  (void)main.insertArgument(index, globalType, builder.getDictionaryAttr(attrs),
                            loc);

  Value annotated = createShardingCustomCall(
      builder, loc, "Sharding", main.getArgument(index), globalType, sharding);
  Value local = createShardingCustomCall(builder, loc, "SPMDFullToShardShape",
                                         annotated, localType, kManualSharding);
  call.getOperandsMutable().append(local);
}

// With one replica, every replica_id reads 0.
void replaceReplicaIds(ModuleOp module) {
  SmallVector<stablehlo::ReplicaIdOp> replicaIds;
  module.walk([&](stablehlo::ReplicaIdOp replicaId) {
    replicaIds.push_back(replicaId);
  });
  for (stablehlo::ReplicaIdOp replicaId : replicaIds) {
    OpBuilder builder(replicaId);
    auto zero = stablehlo::ConstantOp::create(
        builder, replicaId.getLoc(),
        DenseElementsAttr::get(
            replicaId.getType(),
            builder.getIntegerAttr(replicaId.getType().getElementType(), 0)));
    replicaId.replaceAllUsesWith(zero.getResult());
    replicaId.erase();
  }
}

struct DistributedRankArgumentPass
    : public impl::DistributedRankArgumentPassBase<
          DistributedRankArgumentPass> {
  using DistributedRankArgumentPassBase::DistributedRankArgumentPassBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    auto partitions = module->getAttrOfType<IntegerAttr>("mhlo.num_partitions");
    if (!partitions || partitions.getInt() <= 0) {
      module.emitError() << "expected a positive integer 'mhlo.num_partitions'";
      return signalPassFailure();
    }
    auto replicas = module->getAttrOfType<IntegerAttr>("mhlo.num_replicas");
    if (replicas && replicas.getInt() > 1) {
      module.emitError() << "expected one replica, found 'mhlo.num_replicas' = "
                         << replicas.getInt();
      return signalPassFailure();
    }
    FailureOr<EntryCall> entry = findEntryCall(module);
    if (failed(entry))
      return signalPassFailure();
    FailureOr<llvm::SmallSetVector<func::FuncOp, 8>> readers =
        getRankReaders(module, entry->perDevice);
    if (failed(readers))
      return signalPassFailure();

    // A second rank argument would leave an executor two to feed.
    if (!readers->empty() &&
        llvm::any_of(entry->perDevice.getArguments(), [&](BlockArgument arg) {
          return entry->perDevice.getArgAttr(arg.getArgNumber(),
                                             kDeviceRankAttrName);
        })) {
      entry->perDevice.emitError()
          << "expected no partition_id in a module whose @"
          << kPerDeviceEntryName << " already takes the device rank";
      return signalPassFailure();
    }

    replaceReplicaIds(module);
    if (readers->empty())
      return;
    for (func::FuncOp function : *readers)
      addRankArgument(function, function == entry->perDevice, *readers);
    addGlobalRankArgument(entry->call, partitions.getInt());
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
