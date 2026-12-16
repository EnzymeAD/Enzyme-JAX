#include "Passes.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/RegionKindInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/RegionUtils.h"
#include "src/enzyme_ad/jax/BlockOpOrder.h"
#include "src/enzyme_ad/jax/Dialect/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Ops.h"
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

// Calls `fn` with each wrapper argument that is bound to a fused slot, and
// that slot: inputs through `operandSlots`, appended result pointers through
// `resultSlotMap`.
static void
forEachMappedWrapperArg(enzymexla::JITCallOp call, LLVM::LLVMFuncOp wrapperFunc,
                        ArrayRef<unsigned> operandSlots,
                        const DenseMap<Value, unsigned> &resultSlotMap,
                        function_ref<void(BlockArgument, unsigned)> fn) {
  for (auto [argIdx, slot] : llvm::enumerate(operandSlots))
    fn(wrapperFunc.getArgument(argIdx), slot);

  // JIT results name their aliased operand pointers, not LLVM return values.
  for (auto [resultIdx, result] : llvm::enumerate(call.getResults())) {
    auto slot = resultSlotMap.find(result);
    assert(slot != resultSlotMap.end() && "fusion mapping was not validated");
    // Only map an appended result pointer when the wrapper ABI contains one.
    unsigned wrapperArgIdx = call.getNumOperands() + resultIdx;
    if (wrapperArgIdx < wrapperFunc.getNumArguments())
      fn(wrapperFunc.getArgument(wrapperArgIdx), slot->second);
  }
}

// Types each fused slot as the pointer type of the wrapper arguments bound to
// it. Slots whose wrappers disagree on the address space, or that no wrapper
// argument uses, take the default address space.
static SmallVector<Type> computeFusedArgTypes(const JITFusionInfo &info,
                                              MLIRContext *context) {
  auto defaultType = LLVM::LLVMPointerType::get(context);
  SmallVector<Type> types(info.fusedArgs.size());
  for (auto [call, wrapperFunc, operandSlots] : llvm::zip_equal(
           info.fusionCalls, info.fusionFuncs, info.callOperandSlots)) {
    forEachMappedWrapperArg(call, wrapperFunc, operandSlots, info.resultSlotMap,
                            [&](BlockArgument arg, unsigned slot) {
                              if (!types[slot])
                                types[slot] = arg.getType();
                              else if (types[slot] != arg.getType())
                                types[slot] = defaultType;
                            });
  }
  for (Type &type : types)
    if (!type)
      type = defaultType;
  return types;
}

// Binds the wrapper arguments to their fused pointers. A fused pointer in a
// different address space is cast at the current insertion point.
static void mapWrapperArgs(RewriterBase &rewriter, enzymexla::JITCallOp call,
                           LLVM::LLVMFuncOp wrapperFunc,
                           LLVM::LLVMFuncOp fusedFunc,
                           ArrayRef<unsigned> operandSlots,
                           const DenseMap<Value, unsigned> &resultSlotMap,
                           IRMapping &mapping) {
  forEachMappedWrapperArg(call, wrapperFunc, operandSlots, resultSlotMap,
                          [&](BlockArgument arg, unsigned slot) {
                            Value fusedArg = fusedFunc.getArgument(slot);
                            if (fusedArg.getType() != arg.getType())
                              fusedArg = rewriter.create<LLVM::AddrSpaceCastOp>(
                                  arg.getLoc(), arg.getType(), fusedArg);
                            mapping.map(arg, fusedArg);
                          });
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

  // The JIT wrapper ABI passes every tensor or scalar buffer as a pointer.
  SmallVector<Type> llvmArgTypes =
      computeFusedArgTypes(fusionInfo, rewriter.getContext());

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

      mapWrapperArgs(rewriter, call, wrapperFunc, fusedFunc,
                     fusionInfo.callOperandSlots[i], resultSlotMap, mapping);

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

    if (dag) {
      BlockOpOrder blockOrder;
      RewritePatternSet patterns(context);
      patterns.add<FuseDAG>(context, blockOrder);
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
