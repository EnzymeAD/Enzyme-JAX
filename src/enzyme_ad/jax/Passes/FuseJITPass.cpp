#include "Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/RegionKindInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/RegionUtils.h"
#include "src/enzyme_ad/jax/BlockOpOrder.h"
#include "src/enzyme_ad/jax/Dialect/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Ops.h"
#include "src/enzyme_ad/jax/Implementations/WhileLoopInfo.h"
#include "src/enzyme_ad/jax/Passes/JITCallOrdering.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/raw_ostream.h"
#include <iterator>
#include <limits>
#include <optional>

#define DEBUG_TYPE "fuse-jit"

namespace mlir {
namespace enzyme {

#define GEN_PASS_DEF_FUSEJITPASS
#include "src/enzyme_ad/jax/Passes/Passes.h.inc"

namespace {

// A group of JIT calls to replace with one call, grown one call at a time:
// which wrappers to combine, how their input and output buffers map to the
// fused call, and which ops must move before the calls. Every member moves to
// the first one; a call that cannot join leaves the group unchanged.
struct JITFusionInfo {
  LogicalResult tryAppend(enzymexla::JITCallOp call, LLVM::LLVMFuncOp func,
                          bool hoistPureOps, BlockOpOrder &blockOrder);

  SmallVector<enzymexla::JITCallOp> fusionCalls;
  SmallVector<LLVM::LLVMFuncOp> fusionFuncs;
  SmallVector<Value> fusedArgs;
  SmallVector<Attribute> operandLayouts;
  SmallVector<SmallVector<unsigned>> callOperandSlots;
  SmallVector<Value> fusedReturns;
  DenseMap<Value, unsigned> resultSlotMap;
  // Fused slot of each unaliased, load-only input, shared by all its readers.
  DenseMap<Value, unsigned> readOnlyArgs;
  llvm::SetVector<Operation *> opsToMove;
};

constexpr llvm::StringLiteral FusedNamePrefix = "fused__";
// Set by lower-comm-to-jit on its wrappers.
constexpr llvm::StringLiteral CommWrapperAttrName = "enzymexla.comm";

static LogicalResult validateSingleBlockWrapper(LLVM::LLVMFuncOp func) {
  // Body cloning below copies one block and supplies its own terminator.
  return success(llvm::hasSingleElement(func.getBody()));
}

static std::string buildFusedName(ArrayRef<enzymexla::JITCallOp> fusionCalls) {
  // Ordered callee names distinguish different wrapper sequences.
  std::string fusedName = FusedNamePrefix.str();
  llvm::raw_string_ostream os(fusedName);

  for (auto [idx, call] : llvm::enumerate(fusionCalls)) {
    if (idx != 0)
      os << "_";
    enzymexla::JITCallOp jitCall = call;
    os << jitCall.getFn().getRootReference().getValue();
  }

  return fusedName;
}

static FailureOr<LLVM::LLVMFuncOp>
lookupFusionFunction(ModuleOp module, enzymexla::JITCallOp call) {
  // Backend config is opaque, and argument/result attrs need slot remapping.
  if (!call.getBackendConfig().empty() || call.getArgAttrsAttr() ||
      call.getResAttrsAttr())
    return failure();

  // Fusion currently supports single-block, pointer-only, void wrappers.
  StringRef fnName = call.getFn().getRootReference().getValue();
  auto func = module.lookupSymbol<LLVM::LLVMFuncOp>(fnName);
  if (!func || func.empty())
    return failure();
  if (failed(validateSingleBlockWrapper(func)))
    return failure();
  if (func.getNumArguments() < call.getNumOperands())
    return failure();
  auto funcType = func.getFunctionType();
  if (funcType.isVarArg() ||
      !isa<LLVM::LLVMVoidType>(funcType.getReturnType()) ||
      llvm::any_of(funcType.getParams(),
                   [](Type type) { return !isa<LLVM::LLVMPointerType>(type); }))
    return failure();
  return func;
}

static std::string getAvailableFusedName(ModuleOp module, StringRef baseName) {
  // TODO: Reuse duplicates only with a key for wrapper order and fused slot
  // mappings; the callee names alone do not determine the fused ABI.
  std::string fusedName = baseName.str();
  unsigned suffix = 0;
  while (module.lookupSymbol<LLVM::LLVMFuncOp>(fusedName)) {
    fusedName = (baseName + "_" + Twine(++suffix)).str();
  }
  return fusedName;
}

static FailureOr<int64_t> findAliasedOperandIndex(enzymexla::JITCallOp call,
                                                  unsigned resultIdx) {
  auto numResults = call.getNumResults();
  for (auto alias : call.getOutputOperandAliases()
                        .getAsRange<stablehlo::OutputOperandAliasAttr>()) {
    if (numResults > 1 && alias.getOutputTupleIndices().front() != resultIdx) {
      continue;
    }
    return alias.getOperandIndex();
  }
  return failure();
}

// Only this call's additions are staged; a rejected extension changes no state.
struct JITFusionExtension {
  SmallVector<Value> newArgs;
  SmallVector<Attribute> operandLayouts;
  DenseMap<Value, unsigned> readOnlyArgs;
  SmallVector<unsigned> operandSlots;
  SmallVector<unsigned> resultSlots;
  SmallVector<Operation *> opsToMove;
};

// Returns the op defining `value` if it is at or after `op` in `op`'s block,
// and null if `value` is already available before `op`. `value` must be used
// in `op`'s block, which has SSA dominance, so any other definition is
// available.
static Operation *getLaterDefiningOp(Value value, Operation *op,
                                     BlockOpOrder &blockOrder) {
  Operation *defOp = value.getDefiningOp();
  if (!defOp || defOp->getBlock() != op->getBlock() ||
      blockOrder.isBeforeInBlock(defOp, op))
    return nullptr;
  return defOp;
}

// Collects the effect-free ops after `firstOp` that compute `value`, so they
// can move above `firstOp`. Fails if that computation reads a result of a
// group member: the dependency would have to stay between the calls.
static LogicalResult
collectHoistableOps(Value value, Operation *firstOp, const JITFusionInfo &info,
                    llvm::SmallPtrSetImpl<Operation *> &newOps,
                    SmallVectorImpl<Operation *> &opsToMove,
                    BlockOpOrder &blockOrder) {
  SmallVector<Value> worklist{value};
  while (!worklist.empty()) {
    Value current = worklist.pop_back_val();
    if (info.resultSlotMap.contains(current))
      return failure();
    Operation *defOp = getLaterDefiningOp(current, firstOp, blockOrder);
    if (!defOp)
      continue;
    if (!isMemoryEffectFree(defOp))
      return failure();
    if (info.opsToMove.contains(defOp) || !newOps.insert(defOp).second)
      continue;
    opsToMove.push_back(defOp);
    llvm::append_range(worklist, defOp->getOperands());
    visitUsedValuesDefinedAbove(defOp->getRegions(), [&](OpOperand *operand) {
      worklist.push_back(operand->get());
    });
  }
  return success();
}

static LogicalResult validateFusionExtension(enzymexla::JITCallOp call,
                                             LLVM::LLVMFuncOp wrapperFunc,
                                             const JITFusionInfo &info,
                                             bool hoistPureOps,
                                             JITFusionExtension &extension,
                                             BlockOpOrder &blockOrder) {
  // Members move to the first one. The first call's own operands are already
  // available before it.
  Operation *firstOp =
      info.fusionCalls.empty() ? call : info.fusionCalls.front();
  auto layouts = dyn_cast_or_null<ArrayAttr>(call.getOperandLayoutsAttr());
  if (call.getOperandLayoutsAttr() &&
      (!layouts || layouts.size() != call.getNumOperands()))
    return failure();
  // Keep unspecified layouts distinct from explicitly laid-out calls.
  if (!info.fusionCalls.empty()) {
    enzymexla::JITCallOp firstCall = info.fusionCalls.front();
    if (static_cast<bool>(layouts) !=
        static_cast<bool>(firstCall.getOperandLayoutsAttr()))
      return failure();
  }

  SmallVector<unsigned> aliasedOperands;
  for (unsigned resultIdx = 0; resultIdx < call.getNumResults(); ++resultIdx) {
    FailureOr<int64_t> aliasedOperand =
        findAliasedOperandIndex(call, resultIdx);
    // This ABI maps each result to an aliased input slot. Separate result
    // storage would need an explicit output slot in the fused ABI.
    if (failed(aliasedOperand))
      return failure();
    aliasedOperands.push_back(aliasedOperand.value());
  }

  SmallPtrSet<Operation *, 8> newOps;
  for (auto [operandIdx, operand] : llvm::enumerate(call.getInputs())) {
    // Internal results reuse their producer's storage slot.
    auto source = info.resultSlotMap.find(operand);
    if (source != info.resultSlotMap.end()) {
      extension.operandSlots.push_back(source->second);
      continue;
    }

    // Only share unaliased, load-only inputs. Writable or unknown uses keep
    // their (call, operand index) slot, even with the same initializer.
    bool readOnly =
        !llvm::is_contained(aliasedOperands, operandIdx) &&
        llvm::all_of(wrapperFunc.getArgument(operandIdx).getUsers(),
                     [](Operation *op) { return isa<LLVM::LoadOp>(op); });
    if (readOnly) {
      auto existing = info.readOnlyArgs.find(operand);
      if (existing != info.readOnlyArgs.end()) {
        extension.operandSlots.push_back(existing->second);
        continue;
      }
      auto staged = extension.readOnlyArgs.find(operand);
      if (staged != extension.readOnlyArgs.end()) {
        extension.operandSlots.push_back(staged->second);
        continue;
      }
    }

    if (hoistPureOps) {
      // Inputs computed between the calls move above the group.
      if (failed(collectHoistableOps(operand, firstOp, info, newOps,
                                     extension.opsToMove, blockOrder)))
        return failure();
    } else if (Operation *defOp =
                   getLaterDefiningOp(operand, firstOp, blockOrder)) {
      // MPI request initializers may be placed next to later calls. Only
      // operand-free constants can move; a late computed input ends the group.
      if (!isa<stablehlo::ConstantOp>(defOp) || defOp->getNumOperands() != 0)
        return failure();
      if (!info.opsToMove.contains(defOp) && newOps.insert(defOp).second)
        extension.opsToMove.push_back(defOp);
    }
    unsigned slot = info.fusedArgs.size() + extension.newArgs.size();
    extension.operandSlots.push_back(slot);
    extension.newArgs.push_back(operand);
    if (layouts)
      extension.operandLayouts.push_back(layouts[operandIdx]);
    if (readOnly)
      extension.readOnlyArgs[operand] = slot;
  }

  // Each fused pointer slot has one layout. This also checks reused read-only
  // operands and producer/result slots reached by an internal dependency.
  if (layouts) {
    for (auto [operandIdx, slot] : llvm::enumerate(extension.operandSlots)) {
      Attribute slotLayout =
          slot < info.fusedArgs.size()
              ? info.operandLayouts[slot]
              : extension.operandLayouts[slot - info.fusedArgs.size()];
      if (layouts[operandIdx] != slotLayout)
        return failure();
    }
  }

  for (unsigned operandIdx : aliasedOperands)
    extension.resultSlots.push_back(extension.operandSlots[operandIdx]);

  // Inputs and any appended result pointers cover a prefix of wrapper args.
  unsigned mappedArgs = call.getNumOperands() + call.getNumResults();
  for (BlockArgument arg : wrapperFunc.getArguments()) {
    if (arg.getArgNumber() >= mappedArgs && !arg.use_empty())
      return failure();
  }
  return success();
}

// Records a validated call and its slots in `info`.
static void commitFusionExtension(JITFusionInfo &info,
                                  enzymexla::JITCallOp call,
                                  LLVM::LLVMFuncOp func,
                                  JITFusionExtension &extension) {
  info.fusionCalls.push_back(call);
  info.fusionFuncs.push_back(func);
  info.callOperandSlots.push_back(std::move(extension.operandSlots));
  llvm::append_range(info.fusedArgs, extension.newArgs);
  llvm::append_range(info.operandLayouts, extension.operandLayouts);
  info.readOnlyArgs.insert(extension.readOnlyArgs.begin(),
                           extension.readOnlyArgs.end());
  info.opsToMove.insert_range(extension.opsToMove);
  for (auto [resultIdx, result] : llvm::enumerate(call.getResults()))
    info.resultSlotMap[result] = extension.resultSlots[resultIdx];
}

LogicalResult JITFusionInfo::tryAppend(enzymexla::JITCallOp call,
                                       LLVM::LLVMFuncOp func, bool hoistPureOps,
                                       BlockOpOrder &blockOrder) {
  JITFusionExtension extension;
  if (failed(validateFusionExtension(call, func, *this, hoistPureOps, extension,
                                     blockOrder)))
    return failure();
  commitFusionExtension(*this, call, func, extension);
  return success();
}

// Chooses the fused call's results. Fails if the group is unobservable: no
// member has effects and no result is used outside the group.
static LogicalResult collectFusedReturns(JITFusionInfo &info) {
  SmallPtrSet<Operation *, 8> memberOps;
  for (enzymexla::JITCallOp call : info.fusionCalls)
    memberOps.insert(call.getOperation());
  auto isEscaping = [&](Value result) {
    return llvm::any_of(result.getUsers(), [&](Operation *user) {
      return !memberOps.contains(user);
    });
  };

  bool hasEffects = false;
  bool hasEscapingUse = false;
  for (enzymexla::JITCallOp call : info.fusionCalls) {
    hasEffects |= !isMemoryEffectFree(call);
    hasEscapingUse |= llvm::any_of(call.getResults(), isEscaping);
  }
  if (!hasEffects && !hasEscapingUse)
    return failure();

  // Return escaping values first, then retain each written storage slot once.
  DenseSet<unsigned> returnedSlots;
  for (enzymexla::JITCallOp call : info.fusionCalls) {
    for (Value result : call.getResults()) {
      if (isEscaping(result)) {
        info.fusedReturns.push_back(result);
        returnedSlots.insert(info.resultSlotMap.lookup(result));
      }
    }
  }
  for (enzymexla::JITCallOp call : info.fusionCalls) {
    for (Value result : call.getResults()) {
      if (returnedSlots.insert(info.resultSlotMap.lookup(result)).second)
        info.fusedReturns.push_back(result);
    }
  }
  return success();
}

// Queues `related` for the dependency walk if it is a JIT call in `block` that
// has not been seen yet.
static void addRelatedCall(enzymexla::JITCallOp related, Block *block,
                           llvm::SmallPtrSetImpl<Operation *> &seenCalls,
                           SmallVectorImpl<enzymexla::JITCallOp> &worklist) {
  if (related && related->getBlock() == block &&
      seenCalls.insert(related.getOperation()).second)
    worklist.push_back(related);
}

static JITFusionInfo collectDependencyFusionInfo(enzymexla::JITCallOp seedCall,
                                                 BlockOpOrder &blockOrder) {
  // Collect the same-block component connected by direct JIT result/operand
  // edges. Unrelated calls are excluded even when they are adjacent.
  Block *block = seedCall->getBlock();
  SmallVector<enzymexla::JITCallOp> worklist;
  worklist.push_back(seedCall);
  SmallPtrSet<Operation *, 8> seenCalls;
  seenCalls.insert(seedCall.getOperation());

  // Follow only direct JIT result-to-operand edges within the seed block.
  while (!worklist.empty()) {
    enzymexla::JITCallOp call = worklist.pop_back_val();
    for (Value operand : call.getInputs())
      addRelatedCall(operand.getDefiningOp<enzymexla::JITCallOp>(), block,
                     seenCalls, worklist);
    for (Value result : call.getResults())
      for (Operation *user : result.getUsers())
        addRelatedCall(dyn_cast<enzymexla::JITCallOp>(user), block, seenCalls,
                       worklist);
  }

  if (seenCalls.size() < 2 || mayBeGraphRegion(*block->getParent()))
    return JITFusionInfo();
  SmallVector<enzymexla::JITCallOp> components;
  for (Operation *op : seenCalls)
    components.push_back(cast<enzymexla::JITCallOp>(op));
  llvm::sort(components,
             [&](enzymexla::JITCallOp lhs, enzymexla::JITCallOp rhs) {
               return blockOrder.isBeforeInBlock(lhs, rhs);
             });

  // Split the component into runs of consecutive members that can all move to
  // the run's first call. A run ends before an outside op with effects, a
  // member whose inputs are computed after the run's first call, or a member
  // that cannot be fused. Results used by later runs become fused results.
  ModuleOp module = seedCall->getParentOfType<ModuleOp>();
  std::optional<JITFusionInfo> group;
  auto containsSeed = [&] {
    return llvm::is_contained(group->fusionCalls, seedCall);
  };
  for (auto [idx, call] : llvm::enumerate(components)) {
    FailureOr<LLVM::LLVMFuncOp> func = lookupFusionFunction(module, call);
    if (group) {
      Operation *prev = components[idx - 1];
      bool crossesEffect = llvm::any_of(
          llvm::make_range(std::next(prev->getIterator()), call->getIterator()),
          [](Operation &op) { return !isMemoryEffectFree(&op); });
      if (failed(func) || crossesEffect ||
          failed(group->tryAppend(call, func.value(),
                                  /*hoistPureOps=*/false, blockOrder))) {
        if (containsSeed())
          break;
        group.reset();
      }
    }
    if (!group && succeeded(func)) {
      group.emplace();
      if (failed(group->tryAppend(call, func.value(), /*hoistPureOps=*/false,
                                  blockOrder)))
        group.reset();
    }
  }

  if (!group || !containsSeed() || group->fusionCalls.size() < 2 ||
      failed(collectFusedReturns(*group)))
    return JITFusionInfo();
  return std::move(*group);
}

// Adjacent fusion is restricted to comm wrappers for now. Dropping this check
// extends it to every JIT call.
static bool isAdjacentFusionCandidate(LLVM::LLVMFuncOp func) {
  return func->hasAttr(CommWrapperAttrName);
}

// Collects the run of candidate calls starting at `firstCall`, crossing ops
// without memory effects. Fusing keeps the calls in program order, so XLA
// cannot reorder them relative to each other. Inputs computed between the
// calls are hoisted above the run. `resume` is set to the op where the
// scan for the next run should continue.
static JITFusionInfo collectAdjacentFusionInfo(enzymexla::JITCallOp firstCall,
                                               Operation *&resume,
                                               BlockOpOrder &blockOrder) {
  JITFusionInfo info;
  resume = firstCall->getNextNode();
  if (mayBeGraphRegion(*firstCall->getParentRegion()))
    return info;

  ModuleOp module = firstCall->getParentOfType<ModuleOp>();
  Operation *op = firstCall;
  for (; op && !op->hasTrait<OpTrait::IsTerminator>(); op = op->getNextNode()) {
    auto call = dyn_cast<enzymexla::JITCallOp>(op);
    FailureOr<LLVM::LLVMFuncOp> func = failure();
    if (call)
      func = lookupFusionFunction(module, call);
    if (failed(func) || !isAdjacentFusionCandidate(func.value())) {
      // A run must start at a candidate. Effects may only be crossed when
      // their JIT bodies join the run.
      if (op == firstCall.getOperation() || !isMemoryEffectFree(op))
        break;
      continue;
    }

    if (failed(info.tryAppend(call, func.value(), /*hoistPureOps=*/true,
                              blockOrder)))
      break;
  }

  // The op that ended the run may start the next one.
  if (!info.fusionCalls.empty())
    resume = op;
  if (info.fusionCalls.size() < 2 || failed(collectFusedReturns(info)))
    return JITFusionInfo();
  return info;
}

static void mapCallInputs(LLVM::LLVMFuncOp wrapperFunc,
                          LLVM::LLVMFuncOp fusedFunc,
                          ArrayRef<unsigned> operandSlots, IRMapping &mapping) {
  // Bind source wrapper arguments to their physical fused pointers.
  for (auto [argIdx, slot] : llvm::enumerate(operandSlots))
    mapping.map(wrapperFunc.getArgument(argIdx), fusedFunc.getArgument(slot));
}

static void mapCallResults(enzymexla::JITCallOp call,
                           LLVM::LLVMFuncOp wrapperFunc,
                           LLVM::LLVMFuncOp fusedFunc,
                           const DenseMap<Value, unsigned> &resultSlotMap,
                           IRMapping &mapping) {
  // JIT results name their aliased operand pointers, not LLVM return values.
  for (auto [resultIdx, result] : llvm::enumerate(call.getResults())) {
    auto slot = resultSlotMap.find(result);
    assert(slot != resultSlotMap.end() && "fusion mapping was not validated");
    Value mappedResult = fusedFunc.getArgument(slot->second);

    // Map an appended result pointer when the wrapper ABI contains one.
    unsigned wrapperArgIdx = call.getNumOperands() + resultIdx;
    if (wrapperArgIdx < wrapperFunc.getNumArguments())
      mapping.map(wrapperFunc.getArgument(wrapperArgIdx), mappedResult);
  }
}

// Purity is preserved only when every original call declares it.
static UnitAttr
getFusedSideEffectFreeAttr(ArrayRef<enzymexla::JITCallOp> fusionCalls) {
  if (llvm::all_of(fusionCalls, [](enzymexla::JITCallOp call) {
        return static_cast<bool>(call.getXlaSideEffectFreeAttr());
      })) {
    enzymexla::JITCallOp firstCall = fusionCalls.front();
    return UnitAttr::get(firstCall.getContext());
  }
  return UnitAttr();
}

LogicalResult rewriteFusion(RewriterBase &rewriter, JITFusionInfo &fusionInfo,
                            BlockOpOrder &blockOrder) {
  SmallVector<enzymexla::JITCallOp> &fusionCalls = fusionInfo.fusionCalls;
  // The matched call may be any group member. Anchor on the first call, since
  // collection checked dominance and effects against it.
  enzymexla::JITCallOp firstCall = fusionCalls.front();
  auto module = firstCall->getParentOfType<ModuleOp>();
  SmallVector<LLVM::LLVMFuncOp> &fusionFuncs = fusionInfo.fusionFuncs;
  SmallVector<Value> &fusedArgs = fusionInfo.fusedArgs;
  SmallVector<Value> &fusedReturns = fusionInfo.fusedReturns;
  const DenseMap<Value, unsigned> &resultSlotMap = fusionInfo.resultSlotMap;

  // Collection has completed all checks; no IR moves on a failed match.
  // Hoisted ops keep their relative order so that they stay well-formed.
  SmallVector<Operation *> opsToMove = fusionInfo.opsToMove.takeVector();
  llvm::sort(opsToMove, [&](Operation *lhs, Operation *rhs) {
    return blockOrder.isBeforeInBlock(lhs, rhs);
  });
  for (Operation *op : opsToMove)
    rewriter.moveOpBefore(op, firstCall);

  // The JIT wrapper ABI passes every tensor or scalar buffer as !llvm.ptr.
  SmallVector<Type> llvmArgTypes(
      fusedArgs.size(), LLVM::LLVMPointerType::get(rewriter.getContext()));

  std::string fusedName =
      getAvailableFusedName(module, buildFusedName(fusionCalls));

  // Clone wrapper bodies in block order into one LLVM function.
  {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(fusionFuncs.front());

    auto funcType = LLVM::LLVMFunctionType::get(
        LLVM::LLVMVoidType::get(rewriter.getContext()), llvmArgTypes);
    // TODO: Merge or recompute function and argument attrs for all cloned
    // wrappers. Map argument attrs through callOperandSlots; missing effect
    // summaries must remain conservative.
    auto fusedFunc = rewriter.create<LLVM::LLVMFuncOp>(firstCall.getLoc(),
                                                       fusedName, funcType);
    // Retain the CommWrapperAttr so that fused call stays a candidate for
    // later adjacent fusion
    if (llvm::all_of(fusionFuncs, [](LLVM::LLVMFuncOp func) {
          return func->hasAttr(CommWrapperAttrName);
        }))
      fusedFunc->setAttr(CommWrapperAttrName, rewriter.getUnitAttr());

    Block *fusedBlock = fusedFunc.addEntryBlock(rewriter);
    rewriter.setInsertionPointToEnd(fusedBlock);

    for (size_t i = 0; i < fusionCalls.size(); ++i) {
      auto call = fusionCalls[i];
      auto wrapperFunc = fusionFuncs[i];
      // Wrapper arguments are reused SSA keys, so each clone needs a fresh map.
      IRMapping mapping;

      mapCallInputs(wrapperFunc, fusedFunc, fusionInfo.callOperandSlots[i],
                    mapping);
      mapCallResults(call, wrapperFunc, fusedFunc, resultSlotMap, mapping);

      for (auto &op : wrapperFunc.front().without_terminator())
        rewriter.clone(op, mapping);
    }

    rewriter.create<LLVM::ReturnOp>(firstCall.getLoc(), ValueRange{});
  }

  // Retained results include unused outputs needed to preserve input aliases.
  SmallVector<Type> fusedResultTypes;
  fusedResultTypes.reserve(fusedReturns.size());
  for (Value result : fusedReturns)
    fusedResultTypes.push_back(result.getType());

  // Express retained results as aliases of the fused argument list.
  SmallVector<Attribute> fusedOutputAliases;
  fusedOutputAliases.reserve(fusedReturns.size());
  for (auto [resultIdx, result] : llvm::enumerate(fusedReturns)) {
    auto sourceIt = resultSlotMap.find(result);
    assert(sourceIt != resultSlotMap.end() &&
           "fusion mapping was not validated");

    SmallVector<int64_t> outputTupleIndices;
    if (fusedReturns.size() != 1)
      outputTupleIndices.push_back(static_cast<int64_t>(resultIdx));
    fusedOutputAliases.push_back(stablehlo::OutputOperandAliasAttr::get(
        rewriter.getContext(), outputTupleIndices,
        static_cast<int64_t>(sourceIt->second), {}));
  }

  // Replace the group with one JIT call preserving its results and aliases.
  // Outside users between the group members must see the fused results.
  rewriter.setInsertionPoint(firstCall);
  auto newCall = rewriter.create<enzymexla::JITCallOp>(
      firstCall.getLoc(), fusedResultTypes,
      mlir::FlatSymbolRefAttr::get(rewriter.getContext(), fusedName), fusedArgs,
      StringAttr::get(rewriter.getContext(), ""),
      /*operand_layouts=*/firstCall.getOperandLayoutsAttr()
          ? rewriter.getArrayAttr(fusionInfo.operandLayouts)
          : nullptr,
      /*arg_attrs=*/nullptr,
      /*res_attrs=*/nullptr,
      /*output_operand_aliases=*/rewriter.getArrayAttr(fusedOutputAliases),
      getFusedSideEffectFreeAttr(fusionCalls));

  // The fused call must stay ordered if any of its members had to be.
  if (llvm::any_of(fusionCalls, [](enzymexla::JITCallOp call) {
        return call->hasAttr(kRequireJITOrderingAttrName);
      }))
    newCall->setAttr(kRequireJITOrderingAttrName, rewriter.getUnitAttr());

  // Replace external users before removing the original SSA producers.
  for (auto [idx, result] : llvm::enumerate(fusedReturns))
    rewriter.replaceAllUsesWith(result, newCall.getResult(idx));

  // Erase consumers before producers so internal SSA uses disappear first.
  for (enzymexla::JITCallOp call : llvm::reverse(fusionCalls)) {
    assert(call->use_empty() && "fusion call still has uses after rewrite");
    rewriter.eraseOp(call);
  }

  return success();
}

// fuses SSA-connected calls
struct FuseDAG : public OpRewritePattern<enzymexla::JITCallOp> {
  BlockOpOrder &blockOrder;
  FuseDAG(MLIRContext *context, BlockOpOrder &blockOrder)
      : OpRewritePattern<enzymexla::JITCallOp>(context),
        blockOrder(blockOrder) {}
  void initialize() { setHasBoundedRewriteRecursion(); }

  LogicalResult matchAndRewrite(enzymexla::JITCallOp jitCallOp,
                                PatternRewriter &rewriter) const override {
    JITFusionInfo fusionInfo =
        collectDependencyFusionInfo(jitCallOp, blockOrder);
    if (fusionInfo.fusionCalls.size() < 2)
      return failure();
    return rewriteFusion(rewriter, fusionInfo, blockOrder);
  }
};

constexpr llvm::StringLiteral LoopNamePrefix = "loop__";

// An integer that is `scale * iv + offset` in the induction variable of a loop.
struct AffineIndex {
  int64_t scale = 0;
  int64_t offset = 0;

  bool operator==(const AffineIndex &other) const {
    return scale == other.scale && offset == other.offset;
  }
};

// What a pointer argument of the callee of a jit_call in a while loop points to
// at each iteration.
struct LoopOperand {
  enum class Kind {
    // `value`, which does not change over the iterations.
    Invariant,
    // The buffer of the carried value `carried`.
    Carried,
    // The integer `index`.
    Index,
  };
  Kind kind = Kind::Invariant;
  Value value;
  unsigned carried = 0;
  // For a buffer, the position of its first element, in elements.
  AffineIndex index;
  // The layout of the whole buffer, row-major if the call has no layouts.
  Attribute layout;
};

// A while loop around a jit_call, to replace with one call to a function
// running the loop.
struct JITLoopInfo {
  int64_t start;
  int64_t limit;
  int64_t step;
  enzymexla::JITCallOp call;
  LLVM::LLVMFuncOp func;
  SmallVector<LoopOperand> operands;
  // Whether an operand points into a buffer of another shape than its own.
  bool reshapesBuffers = false;
  // For each result of the call, the carried value it updates in place.
  SmallVector<unsigned> updatedCarried;
  // For each result of the loop, its value if the call does not update it.
  SmallVector<Value> unchanged;
  // Ops of the body computing invariant operands of the call.
  llvm::SetVector<Operation *> opsToHoist;
};

// When a pointer is accessed, as positions in the block of a function.
struct PointerAccesses {
  static constexpr unsigned kNever = std::numeric_limits<unsigned>::max();

  // The position after the last op reading the pointer, 0 if there is none.
  unsigned readsEnd = 0;
  // The position of the first op that may write through the pointer.
  unsigned firstWrite = kNever;
};

// Adds the accesses through `pointer`, an argument of a function whose ops have
// the positions `positions`, to `accesses`. A use whose effect is unknown
// counts as a write.
static void collectAccesses(BlockArgument pointer,
                            const DenseMap<Operation *, unsigned> &positions,
                            PointerAccesses &accesses) {
  Block *body = pointer.getOwner();
  SmallVector<Value> worklist{pointer};
  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    for (Operation *user : value.getUsers()) {
      if (auto view = dyn_cast<ViewLikeOpInterface>(user);
          view && view.getViewSource() == value && isMemoryEffectFree(user)) {
        llvm::append_range(worklist, user->getResults());
        continue;
      }

      SmallVector<MemoryEffects::EffectInstance> effects;
      if (auto iface = dyn_cast<MemoryEffectOpInterface>(user))
        iface.getEffects(effects);
      bool accessesValue = false;
      bool onlyReads = true;
      for (const MemoryEffects::EffectInstance &effect : effects) {
        accessesValue |= effect.getValue() == value;
        // An effect on no value in particular may be on this pointer.
        if (!effect.getValue() || effect.getValue() == value)
          onlyReads &= isa<MemoryEffects::Read>(effect.getEffect());
      }

      unsigned position = positions.lookup(body->findAncestorOpInBlock(*user));
      accesses.readsEnd = std::max(accesses.readsEnd, position + 1);
      // Without an effect on it, the pointer may escape through the op.
      if (!accessesValue || !onlyReads)
        accesses.firstWrite = std::min(accesses.firstWrite, position);
    }
  }
}

// Returns `value` as an affine function of the induction variable, if it is
// one with constant coefficients.
static std::optional<AffineIndex> getAffineIndex(Value value,
                                                 WhileLoopInfo &info) {
  Value outer = value;
  isDirectlyInvariant(info.getOp(), value, outer);
  APInt constant;
  if (matchPattern(outer, m_ConstantInt(&constant)))
    return AffineIndex{0, constant.getSExtValue()};

  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!type || !type.getElementType().isInteger() || !type.hasStaticShape() ||
      type.getNumElements() != 1)
    return std::nullopt;
  auto index = info.getAffineIndexInfo(value);
  if (!index)
    return std::nullopt;
  return AffineIndex{index->scale.getSExtValue(), index->offset.getSExtValue()};
}

// Returns the position in a row-major buffer of type `type` of the first
// element of the slice of shape `sizes` at `starts`, if the slice is contiguous
// and in bounds at every iteration.
static std::optional<AffineIndex>
getContiguousSliceIndex(RankedTensorType type, ArrayRef<int64_t> sizes,
                        ValueRange starts, WhileLoopInfo &info) {
  if (!type.hasStaticShape())
    return std::nullopt;
  int64_t firstIV = *info.getConstantStart();
  int64_t lastIV =
      firstIV + (info.getConstantNumIters() - 1) * *info.getConstantStep();

  AffineIndex result;
  int64_t stride = 1;
  bool isInnerFull = true;
  for (int64_t dim = type.getRank() - 1; dim >= 0; --dim) {
    int64_t dimSize = type.getDimSize(dim);
    if (sizes[dim] != 1 && !isInnerFull)
      return std::nullopt;
    if (sizes[dim] != dimSize) {
      isInnerFull = false;
      std::optional<AffineIndex> start = getAffineIndex(starts[dim], info);
      if (!start)
        return std::nullopt;
      // stablehlo clamps the start of a slice that is out of bounds.
      for (int64_t iv : {firstIV, lastIV}) {
        int64_t position = start->scale * iv + start->offset;
        if (position < 0 || position > dimSize - sizes[dim])
          return std::nullopt;
      }
      result.scale += start->scale * stride;
      result.offset += start->offset * stride;
    }
    stride *= dimSize;
  }
  return result;
}

static Value stripReshapes(Value value) {
  while (auto reshape = value.getDefiningOp<stablehlo::ReshapeOp>())
    value = reshape.getOperand();
  return value;
}

static Attribute getRowMajorLayout(MLIRContext *context, int64_t rank) {
  auto minorToMajor = llvm::to_vector(llvm::reverse(llvm::seq(rank)));
  return DenseIntElementsAttr::get(
      RankedTensorType::get({rank}, IndexType::get(context)), minorToMajor);
}

// Returns what the operand `operandIdx` of `loop.call` is at each iteration, or
// nullopt if the loop cannot provide it.
static std::optional<LoopOperand>
getLoopOperand(unsigned operandIdx, WhileLoopInfo &info, JITLoopInfo &loop) {
  Value operand = loop.call.getInputs()[operandIdx];
  LoopOperand result;
  MLIRContext *context = loop.call.getContext();
  auto getRank = [](Value value) {
    auto type = dyn_cast<RankedTensorType>(value.getType());
    return type ? type.getRank() : 0;
  };
  Attribute rowMajorLayout = getRowMajorLayout(context, getRank(operand));
  auto layouts = cast_or_null<ArrayAttr>(loop.call.getOperandLayoutsAttr());
  result.layout = layouts ? layouts[operandIdx] : rowMajorLayout;

  SmallVector<Operation *> chain;
  if (info.getInvariance().isConstantAcrossIterations(operand, result.value,
                                                      chain)) {
    if (!result.value)
      result.value = operand;
    loop.opsToHoist.insert_range(chain);
    return result;
  }

  if (std::optional<AffineIndex> index = getAffineIndex(operand, info)) {
    // Every use must be a load that the integer can replace.
    Type type = getElementTypeOrSelf(operand.getType());
    if (llvm::all_of(
            loop.func.getArgument(operandIdx).getUsers(), [&](Operation *user) {
              auto load = dyn_cast<LLVM::LoadOp>(user);
              return load && !load.getVolatile_() && load.getType() == type;
            })) {
      result.kind = LoopOperand::Kind::Index;
      result.index = *index;
      return result;
    }
  }

  Value buffer = stripReshapes(operand);
  if (auto slice = buffer.getDefiningOp<stablehlo::DynamicSliceOp>()) {
    buffer = slice.getOperand();
    Type elementType = getElementTypeOrSelf(buffer.getType());
    // The elements of narrower integers are packed.
    if (!elementType.isIntOrFloat() ||
        elementType.getIntOrFloatBitWidth() % 8 != 0)
      return std::nullopt;
    std::optional<AffineIndex> index = getContiguousSliceIndex(
        cast<RankedTensorType>(buffer.getType()), slice.getSliceSizes(),
        slice.getStartIndices(), info);
    if (!index)
      return std::nullopt;
    result.index = *index;
  }
  if (buffer != operand) {
    // Only in a row-major buffer is a slice or a reshape the same memory.
    if (result.layout != rowMajorLayout)
      return std::nullopt;
    result.layout = getRowMajorLayout(context, getRank(buffer));
    loop.reshapesBuffers = true;
  }

  if (isDirectlyInvariant(info.getOp(), buffer, result.value))
    return result;
  auto carried = dyn_cast<BlockArgument>(buffer);
  if (!carried || carried.getOwner() != &info.getOp().getBody().front())
    return std::nullopt;
  result.kind = LoopOperand::Kind::Carried;
  result.carried = carried.getArgNumber();
  return result;
}

// Returns the result of `loop.call` that updates the carried value `carried` in
// place, `yielded` being its next value. The operand of `loop.call` it starts
// from becomes a carried one if it is a slice of the initial value that no
// earlier iteration updates.
static std::optional<unsigned> getInPlaceUpdate(unsigned carried, Value yielded,
                                                WhileLoopInfo &info,
                                                JITLoopInfo &loop) {
  AffineIndex index;
  int64_t numElements =
      cast<RankedTensorType>(yielded.getType()).getNumElements();
  Value updated = stripReshapes(yielded);
  if (auto update = updated.getDefiningOp<stablehlo::DynamicUpdateSliceOp>()) {
    if (update.getOperand() != info.getOp().getBody().getArgument(carried))
      return std::nullopt;
    RankedTensorType updateType = update.getUpdate().getType();
    std::optional<AffineIndex> sliceIndex =
        getContiguousSliceIndex(update.getType(), updateType.getShape(),
                                update.getStartIndices(), info);
    if (!sliceIndex)
      return std::nullopt;
    index = *sliceIndex;
    numElements = updateType.getNumElements();
    updated = stripReshapes(update.getUpdate());
  }

  auto result = dyn_cast<OpResult>(updated);
  if (!result || result.getOwner() != loop.call)
    return std::nullopt;
  // The call must update the elements it is given.
  FailureOr<int64_t> operandIdx =
      findAliasedOperandIndex(loop.call, result.getResultNumber());
  if (failed(operandIdx))
    return std::nullopt;
  LoopOperand &operand = loop.operands[*operandIdx];
  if (!(operand.index == index) ||
      cast<RankedTensorType>(result.getType()).getNumElements() != numElements)
    return std::nullopt;
  if (operand.kind == LoopOperand::Kind::Invariant &&
      operand.value == info.getOp().getOperands()[carried] &&
      std::abs(index.scale * loop.step) >= numElements) {
    operand.kind = LoopOperand::Kind::Carried;
    operand.carried = carried;
  }
  if (operand.kind != LoopOperand::Kind::Carried || operand.carried != carried)
    return std::nullopt;
  return result.getResultNumber();
}

// Checks that every operand of `loop.call` holding a carried value can point to
// the buffer updated in place: the original call has a buffer per operand, so
// the operands that are only read see no write of the same iteration.
static LogicalResult checkCarriedAccesses(const JITLoopInfo &loop) {
  enzymexla::JITCallOp call = loop.call;
  LLVM::LLVMFuncOp func = loop.func;
  DenseMap<Operation *, unsigned> positions;
  for (auto [i, op] : llvm::enumerate(func.front()))
    positions[&op] = i;

  // What the operands pointing to the same buffer have to agree with.
  struct Update {
    unsigned firstWrite;
    Attribute layout;
    Type pointerType;
  };
  llvm::SmallDenseMap<unsigned, Update> updates;
  llvm::SmallDenseSet<unsigned> writtenOperands;
  for (auto [resultIdx, carried] : llvm::enumerate(loop.updatedCarried)) {
    unsigned operandIdx = *findAliasedOperandIndex(call, resultIdx);
    PointerAccesses accesses;
    collectAccesses(func.getArgument(operandIdx), positions, accesses);
    unsigned resultArg = call.getNumOperands() + resultIdx;
    if (resultArg < func.getNumArguments()) {
      if (func.getArgument(resultArg).getType() !=
          func.getArgument(operandIdx).getType())
        return failure();
      collectAccesses(func.getArgument(resultArg), positions, accesses);
    }
    updates[carried] = {accesses.firstWrite, loop.operands[operandIdx].layout,
                        func.getArgument(operandIdx).getType()};
    writtenOperands.insert(operandIdx);
  }

  for (auto [operandIdx, operand] : llvm::enumerate(loop.operands)) {
    if (operand.kind != LoopOperand::Kind::Carried ||
        writtenOperands.contains(operandIdx))
      continue;
    auto update = updates.find(operand.carried);
    if (update == updates.end())
      return failure();
    const auto &[firstWrite, layout, pointerType] = update->second;
    PointerAccesses accesses;
    collectAccesses(func.getArgument(operandIdx), positions, accesses);
    if (accesses.firstWrite != PointerAccesses::kNever ||
        accesses.readsEnd > firstWrite || operand.layout != layout ||
        func.getArgument(operandIdx).getType() != pointerType)
      return failure();
  }
  return success();
}

// Whether the stack allocations of `func` can be made once for all iterations.
static bool hasOnlyStaticAllocas(LLVM::LLVMFuncOp func) {
  return llvm::all_of(func.front(), [](Operation &op) {
    if (auto alloca = dyn_cast<LLVM::AllocaOp>(op))
      return matchPattern(alloca.getArraySize(), m_Constant());
    if (auto alloca = dyn_cast<memref::AllocaOp>(op))
      return alloca->getNumOperands() == 0;
    return true;
  });
}

static FailureOr<JITLoopInfo> matchJITLoop(enzymexla::JITCallOp call) {
  auto whileOp = dyn_cast<stablehlo::WhileOp>(call->getParentOp());
  if (!whileOp || call->getBlock() != &whileOp.getBody().front())
    return failure();

  // TODO: Enzyme cannot checkpoint an scf.for updating the buffers of a
  // jit_region.
  if (auto checkpointing =
          whileOp->getAttrOfType<BoolAttr>("enzyme.enable_checkpointing");
      checkpointing && checkpointing.getValue())
    return failure();

  WhileLoopInfo info(whileOp);
  if (failed(info.computeInfo()) || !info.isValid() || !info.isConstant() ||
      *info.getConstantStep() <= 0 || info.getConstantNumIters() <= 0)
    return failure();

  // Nothing but the call may have effects.
  auto hasEffects = [&](Operation &op) {
    return &op != call.getOperation() && !isMemoryEffectFree(&op);
  };
  if (llvm::any_of(whileOp.getCond().front(), hasEffects) ||
      llvm::any_of(whileOp.getBody().front(), hasEffects))
    return failure();

  FailureOr<LLVM::LLVMFuncOp> func =
      lookupFusionFunction(whileOp->getParentOfType<ModuleOp>(), call);
  if (failed(func) || !hasOnlyStaticAllocas(*func))
    return failure();
  auto layouts = dyn_cast_or_null<ArrayAttr>(call.getOperandLayoutsAttr());
  if (call.getOperandLayoutsAttr() &&
      (!layouts || layouts.size() != call.getNumOperands()))
    return failure();
  if (llvm::any_of(whileOp.getResultTypes(), [](Type type) {
        auto tensor = dyn_cast<RankedTensorType>(type);
        return !tensor || !tensor.hasStaticShape();
      }))
    return failure();
  // The arguments after the operands and the results are not mapped.
  unsigned mappedArgs = call.getNumOperands() + call.getNumResults();
  if (llvm::any_of(func->getArguments(), [&](BlockArgument arg) {
        return arg.getArgNumber() >= mappedArgs && !arg.use_empty();
      }))
    return failure();

  JITLoopInfo loop;
  loop.start = *info.getConstantStart();
  loop.limit = *info.getConstantLimit();
  loop.step = *info.getConstantStep();
  loop.call = call;
  loop.func = *func;
  for (unsigned i = 0, e = call.getNumOperands(); i < e; ++i) {
    std::optional<LoopOperand> operand = getLoopOperand(i, info, loop);
    if (!operand)
      return failure();
    loop.operands.push_back(*operand);
  }

  // Each result of the call has to be the next value of the carried value it
  // starts from: the call would otherwise need a new buffer per iteration.
  constexpr unsigned kNotCarried = std::numeric_limits<unsigned>::max();
  loop.updatedCarried.assign(call.getNumResults(), kNotCarried);
  loop.unchanged.assign(whileOp.getNumResults(), Value());
  Operation *terminator = whileOp.getBody().front().getTerminator();
  for (auto [i, yielded] : llvm::enumerate(terminator->getOperands())) {
    if (i == info.getArgNumber() ||
        isDirectlyInvariant(whileOp, yielded, loop.unchanged[i]))
      continue;
    std::optional<unsigned> result = getInPlaceUpdate(i, yielded, info, loop);
    if (!result || loop.updatedCarried[*result] != kNotCarried)
      return failure();
    loop.updatedCarried[*result] = i;
  }
  if (llvm::is_contained(loop.updatedCarried, kNotCarried) ||
      failed(checkCarriedAccesses(loop)))
    return failure();
  return loop;
}

// Creates `index` for the induction variable `iv`, as an integer of type
// `type`.
static Value createAffineIndex(OpBuilder &builder, Location loc,
                               AffineIndex index, Value iv, Type type) {
  Value scale = arith::ConstantIndexOp::create(builder, loc, index.scale);
  Value offset = arith::ConstantIndexOp::create(builder, loc, index.offset);
  Value scaled = arith::MulIOp::create(builder, loc, iv, scale);
  Value sum = arith::AddIOp::create(builder, loc, scaled, offset);
  return arith::IndexCastOp::create(builder, loc, type, sum);
}

// Creates the function running `loop`. `operandArgs` gives the argument of the
// function for each operand of the call that is a buffer.
static LLVM::LLVMFuncOp createLoopFunction(RewriterBase &rewriter,
                                           const JITLoopInfo &loop,
                                           ArrayRef<unsigned> operandArgs,
                                           ArrayRef<Type> argTypes,
                                           ArrayRef<NamedAttribute> loopAttrs) {
  OpBuilder::InsertionGuard guard(rewriter);
  enzymexla::JITCallOp call = loop.call;
  LLVM::LLVMFuncOp func = loop.func;
  Location loc = call->getParentOp()->getLoc();
  MLIRContext *context = rewriter.getContext();

  rewriter.setInsertionPoint(func);
  std::string name =
      getAvailableFusedName(func->getParentOfType<ModuleOp>(),
                            (LoopNamePrefix + func.getSymName()).str());
  auto loopFunc = LLVM::LLVMFuncOp::create(
      rewriter, loc, name,
      LLVM::LLVMFunctionType::get(LLVM::LLVMVoidType::get(context), argTypes));
  if (func->hasAttr(CommWrapperAttrName))
    loopFunc->setAttr(CommWrapperAttrName, rewriter.getUnitAttr());

  Block *entry = loopFunc.addEntryBlock(rewriter);
  rewriter.setInsertionPointToEnd(entry);
  Value start = arith::ConstantIndexOp::create(rewriter, loc, loop.start);
  Value limit = arith::ConstantIndexOp::create(rewriter, loc, loop.limit);
  Value step = arith::ConstantIndexOp::create(rewriter, loc, loop.step);
  auto forOp = scf::ForOp::create(rewriter, loc, start, limit, step);
  for (NamedAttribute attr : loopAttrs)
    forOp->setAttr(attr.getName(), attr.getValue());
  LLVM::ReturnOp::create(rewriter, loc, ValueRange{});

  rewriter.setInsertionPoint(forOp.getBody()->getTerminator());
  Value iv = forOp.getInductionVar();
  IRMapping mapping;
  // Stand-ins for the pointers to integers, until their loads are replaced.
  SmallVector<std::pair<LLVM::PoisonOp, Value>> indexPointers;
  for (auto [i, operand] : llvm::enumerate(loop.operands)) {
    Value pointer;
    Type pointerType = func.getArgument(i).getType();
    Type elementType = getElementTypeOrSelf(call.getInputs()[i].getType());
    if (operand.kind == LoopOperand::Kind::Index) {
      auto poison = LLVM::PoisonOp::create(rewriter, loc, pointerType);
      indexPointers.emplace_back(
          poison,
          createAffineIndex(rewriter, loc, operand.index, iv, elementType));
      pointer = poison;
    } else {
      pointer = loopFunc.getArgument(operandArgs[i]);
      if (!(operand.index == AffineIndex())) {
        Value index = createAffineIndex(rewriter, loc, operand.index, iv,
                                        rewriter.getI64Type());
        pointer = LLVM::GEPOp::create(rewriter, loc, pointerType, elementType,
                                      pointer, ValueRange{index});
      }
    }
    mapping.map(func.getArgument(i), pointer);
  }
  for (unsigned i = 0, e = call.getNumResults(); i < e; ++i) {
    unsigned resultArg = call.getNumOperands() + i;
    if (resultArg < func.getNumArguments())
      mapping.map(
          func.getArgument(resultArg),
          mapping.lookup(func.getArgument(*findAliasedOperandIndex(call, i))));
  }

  for (Operation &op : func.front().without_terminator()) {
    Operation *clone = rewriter.clone(op, mapping);
    // A stack allocation in the loop would last until the function returns.
    if (auto alloca = dyn_cast<LLVM::AllocaOp>(clone)) {
      rewriter.moveOpBefore(alloca.getArraySize().getDefiningOp(), forOp);
      rewriter.moveOpBefore(alloca, forOp);
    } else if (isa<memref::AllocaOp>(clone)) {
      rewriter.moveOpBefore(clone, forOp);
    }
  }

  for (auto [pointer, index] : indexPointers) {
    for (Operation *load : llvm::make_early_inc_range(pointer->getUsers()))
      rewriter.replaceOp(load, index);
    rewriter.eraseOp(pointer);
  }
  return loopFunc;
}

// Replaces the while loop around `loop.call` with one call.
static void rewriteJITLoop(RewriterBase &rewriter, JITLoopInfo &loop) {
  enzymexla::JITCallOp call = loop.call;
  auto whileOp = cast<stablehlo::WhileOp>(call->getParentOp());
  Location loc = whileOp.getLoc();
  rewriter.setInsertionPoint(whileOp);

  // Recompute the invariant operands before the loop.
  IRMapping hoisted;
  for (auto [arg, init] :
       llvm::zip_equal(whileOp.getBody().getArguments(), whileOp.getOperands()))
    hoisted.map(arg, init);
  for (Operation &op : whileOp.getBody().front())
    if (loop.opsToHoist.contains(&op))
      rewriter.clone(op, hoisted);

  // The new call has an operand per updated carried value, then one per
  // operand that does not change.
  SmallVector<Value> inputs;
  SmallVector<Attribute> layouts;
  SmallVector<Attribute> aliases;
  SmallVector<Type> resultTypes;
  SmallVector<Type> argTypes;
  llvm::SmallDenseMap<unsigned, unsigned> carriedArgs;
  for (auto [i, carried] : llvm::enumerate(loop.updatedCarried)) {
    carriedArgs[carried] = i;
    inputs.push_back(whileOp.getOperands()[carried]);
    unsigned operandIdx = *findAliasedOperandIndex(call, i);
    layouts.push_back(loop.operands[operandIdx].layout);
    argTypes.push_back(loop.func.getArgument(operandIdx).getType());
    resultTypes.push_back(inputs.back().getType());
    SmallVector<int64_t> outputIndices;
    if (loop.updatedCarried.size() != 1)
      outputIndices.push_back(i);
    aliases.push_back(stablehlo::OutputOperandAliasAttr::get(
        rewriter.getContext(), outputIndices, i, /*operandTupleIndices=*/{}));
  }
  SmallVector<unsigned> operandArgs;
  for (auto [i, operand] : llvm::enumerate(loop.operands)) {
    switch (operand.kind) {
    case LoopOperand::Kind::Invariant:
      operandArgs.push_back(inputs.size());
      inputs.push_back(hoisted.lookupOrDefault(operand.value));
      layouts.push_back(operand.layout);
      argTypes.push_back(loop.func.getArgument(i).getType());
      break;
    case LoopOperand::Kind::Carried:
      operandArgs.push_back(carriedArgs.lookup(operand.carried));
      break;
    case LoopOperand::Kind::Index:
      operandArgs.push_back(0);
      break;
    }
  }

  // The attributes for Enzyme still apply to the loop.
  SmallVector<NamedAttribute> loopAttrs;
  for (NamedAttribute attr : whileOp->getDiscardableAttrs())
    if (attr.getName().getValue().starts_with("enzyme."))
      loopAttrs.push_back(attr);
  LLVM::LLVMFuncOp loopFunc =
      createLoopFunction(rewriter, loop, operandArgs, argTypes, loopAttrs);

  auto newCall = enzymexla::JITCallOp::create(
      rewriter, loc, resultTypes, FlatSymbolRefAttr::get(loopFunc), inputs,
      rewriter.getStringAttr(""),
      /*operand_layouts=*/call.getOperandLayoutsAttr() || loop.reshapesBuffers
          ? rewriter.getArrayAttr(layouts)
          : nullptr,
      /*arg_attrs=*/nullptr,
      /*res_attrs=*/nullptr,
      /*output_operand_aliases=*/rewriter.getArrayAttr(aliases),
      call.getXlaSideEffectFreeAttr());
  if (call->hasAttr(kRequireJITOrderingAttrName))
    newCall->setAttr(kRequireJITOrderingAttrName, rewriter.getUnitAttr());

  SmallVector<Value> results = loop.unchanged;
  for (auto [i, carried] : llvm::enumerate(loop.updatedCarried))
    results[carried] = newCall.getResult(i);
  for (auto [i, result] : llvm::enumerate(results)) {
    if (result)
      continue;
    // Only the induction variable has no value yet.
    auto type = cast<RankedTensorType>(whileOp.getResult(i).getType());
    int64_t numIters = llvm::divideCeil(loop.limit - loop.start, loop.step);
    result = stablehlo::ConstantOp::create(
        rewriter, loc, type,
        DenseElementsAttr::get(
            type, rewriter.getIntegerAttr(type.getElementType(),
                                          loop.start + numIters * loop.step)));
  }
  rewriter.replaceOp(whileOp, results);
}

// Moves a while loop with a constant number of iterations into the function its
// only jit_call calls. The carried values must be updated in place by the call,
// whole or by a slice at an index affine in the induction variable.
struct FuseStableHLOWhile : public OpRewritePattern<enzymexla::JITCallOp> {
  using OpRewritePattern<enzymexla::JITCallOp>::OpRewritePattern;
  void initialize() { setHasBoundedRewriteRecursion(); }

  LogicalResult matchAndRewrite(enzymexla::JITCallOp call,
                                PatternRewriter &rewriter) const override {
    FailureOr<JITLoopInfo> loop = matchJITLoop(call);
    if (failed(loop))
      return failure();
    rewriteJITLoop(rewriter, *loop);
    return success();
  }
};

static void fuseAdjacent(ModuleOp module) {
  SmallVector<Block *> blocks;
  module.walk([&](Block *block) { blocks.push_back(block); });

  BlockOpOrder blockOrder;
  IRRewriter rewriter(module.getContext(), &blockOrder);
  for (Block *block : blocks) {
    Operation *op = block->empty() ? nullptr : &block->front();
    while (op) {
      auto call = dyn_cast<enzymexla::JITCallOp>(op);
      if (!call) {
        op = op->getNextNode();
        continue;
      }
      // `resume` is never a member or a hoisted op, so it survives the rewrite.
      Operation *resume = nullptr;
      JITFusionInfo fusionInfo =
          collectAdjacentFusionInfo(call, resume, blockOrder);
      if (fusionInfo.fusionCalls.size() >= 2) {
        rewriter.setInsertionPoint(call);
        (void)rewriteFusion(rewriter, fusionInfo, blockOrder);
      }
      op = resume;
    }
  }
}

struct FuseJITPass : public impl::FuseJITPassBase<FuseJITPass> {
  using FuseJITPassBase::FuseJITPassBase;

  void runOnOperation() override {
    MLIRContext *context = &getContext();

    if (dag || fuse_stablehlo) {
      BlockOpOrder blockOrder;
      RewritePatternSet patterns(context);
      if (dag)
        patterns.add<FuseDAG>(context, blockOrder);
      if (fuse_stablehlo)
        patterns.add<FuseStableHLOWhile>(context);
      GreedyRewriteConfig config;
      config.setUseTopDownTraversal(top_down);
      config.setListener(&blockOrder);
      if (failed(applyPatternsGreedily(getOperation(), std::move(patterns),
                                       config)))
        return signalPassFailure();
    }

    if (adjacent)
      fuseAdjacent(getOperation());
  }
};

} // namespace

} // namespace enzyme
} // namespace mlir
