//===- JITRegionToJITCall.cpp ---------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Async/IR/Async.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/RegionUtils.h"

#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"

#include "src/enzyme_ad/jax/Dialect/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Ops.h"
#include "src/enzyme_ad/jax/Passes/Passes.h"

#include <limits>
#include <optional>

#define DEBUG_TYPE "jit-region-to-jit-call"

namespace mlir::enzyme {
#define GEN_PASS_DEF_JITREGIONTOJITCALLPASS
#include "src/enzyme_ad/jax/Passes/Passes.h.inc"
} // namespace mlir::enzyme

using namespace mlir;

namespace {

// When a buffer of a jit_region is accessed, as positions in the block of the
// region.
struct BufferAccesses {
  static constexpr unsigned kNever = std::numeric_limits<unsigned>::max();

  // The position after the last op reading the buffer, 0 if there is none.
  unsigned readsEnd = 0;
  // The position of the first op that may write the buffer.
  unsigned firstWrite = kNever;

  bool isWritten() const { return firstWrite != kNever; }
};

} // namespace

// Whether `op` only starts work that may still run when later ops do.
static bool isAsync(Operation *op) {
  return llvm::any_of(op->getResultTypes(), [](Type type) {
    return isa<gpu::AsyncTokenType, async::TokenType, async::ValueType,
               async::GroupType>(type);
  });
}

// Collects the accesses to `buffer`, an argument of `body`, whose ops have the
// positions `positions`. A use whose effect on the buffer is unknown counts as
// a write.
static BufferAccesses
collectAccesses(BlockArgument buffer, Block *body,
                const DenseMap<Operation *, unsigned> &positions) {
  BufferAccesses accesses;
  SmallVector<Value> worklist{buffer};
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
        // An effect on no value in particular may be on this buffer.
        if (!effect.getValue() || effect.getValue() == value)
          onlyReads &= isa<MemoryEffects::Read>(effect.getEffect());
      }

      Operation *top = body->findAncestorOpInBlock(*user);
      unsigned position = positions.lookup(top);
      accesses.readsEnd =
          std::max(accesses.readsEnd,
                   isAsync(top) ? BufferAccesses::kNever : position + 1);
      // Without an effect on it, the buffer may escape through the op.
      if (!accessesValue || !onlyReads)
        accesses.firstWrite = std::min(accesses.firstWrite, position);
    }
  }
  return accesses;
}

// Merges the buffers of `region` holding the same input: a buffer the region
// only reads is replaced by another one that is not written until after these
// reads. Returns whether this left buffers of `region` unused.
//
// Reading the input from the buffer it is updated in keeps the input from being
// an operand of the jit_call both on its own and aliased to a result, which
// would need a copy of it.
static bool mergeInputs(enzymexla::JITRegionOp region) {
  Block *body = region.getBodyBlock();
  llvm::MapVector<Value, SmallVector<unsigned>> inputsOf;
  for (auto [i, input] : llvm::enumerate(region.getInputs()))
    inputsOf[input].push_back(i);

  DenseMap<Operation *, unsigned> positions;
  for (auto [i, op] : llvm::enumerate(*body))
    positions[&op] = i;

  auto layouts = dyn_cast_or_null<ArrayAttr>(region.getOperandLayoutsAttr());
  auto canHold = [&](unsigned into, unsigned from) {
    return body->getArgument(into).getType() ==
               body->getArgument(from).getType() &&
           (!layouts || layouts[into] == layouts[from]);
  };

  BitVector merged(region.getInputs().size());
  BitVector grown(region.getInputs().size());
  for (auto &[input, indices] : inputsOf) {
    if (indices.size() < 2)
      continue;
    SmallVector<BufferAccesses> accesses;
    for (unsigned i : indices)
      accesses.push_back(
          collectAccesses(body->getArgument(i), body, positions));

    for (auto [from, fromIndex] : llvm::enumerate(indices)) {
      if (accesses[from].isWritten() ||
          body->getArgument(fromIndex).use_empty())
        continue;
      // Prefer a buffer that is written: it has to stay.
      std::optional<unsigned> into;
      for (auto [i, index] : llvm::enumerate(indices)) {
        if (i == from || merged[index] || !canHold(index, fromIndex) ||
            accesses[from].readsEnd > accesses[i].firstWrite)
          continue;
        if (!into || (accesses[i].isWritten() && !accesses[*into].isWritten()))
          into = i;
      }
      if (!into)
        continue;
      unsigned intoIndex = indices[*into];
      body->getArgument(fromIndex).replaceAllUsesWith(
          body->getArgument(intoIndex));
      accesses[*into].readsEnd =
          std::max(accesses[*into].readsEnd, accesses[from].readsEnd);
      merged.set(fromIndex);
      grown.set(intoIndex);
    }
  }
  if (merged.none())
    return false;

  // What the attributes of a buffer state about its accesses does not cover
  // the ones it got from another buffer.
  if (ArrayAttr argAttrs = region.getArgAttrsAttr()) {
    SmallVector<Attribute> newAttrs(argAttrs.getValue());
    for (unsigned i : grown.set_bits()) {
      NamedAttrList attrs(cast<DictionaryAttr>(newAttrs[i]));
      attrs.erase(LLVM::LLVMDialect::getWriteOnlyAttrName());
      attrs.erase(LLVM::LLVMDialect::getReadnoneAttrName());
      attrs.erase("enzymexla.memory_effects");
      newAttrs[i] = attrs.getDictionary(region.getContext());
    }
    region.setArgAttrsAttr(ArrayAttr::get(region.getContext(), newAttrs));
  }
  return true;
}

namespace {

struct JITRegionToJITCallPass
    : public mlir::enzyme::impl::JITRegionToJITCallPassBase<
          JITRegionToJITCallPass> {
  using mlir::enzyme::impl::JITRegionToJITCallPassBase<
      JITRegionToJITCallPass>::JITRegionToJITCallPassBase;

  // Runs the gpu_wrappers of `fn` on the stream XLA runs the jit_call on, as
  // lower-kernel does for kernel_calls: convert-parallel-to-gpu1 gives the
  // stream an async.execute waits on to the launches it contains, and
  // lower-jit only compiles a call for the device when it uses that stream.
  static void runOnStream(func::FuncOp fn) {
    SmallVector<enzymexla::GPUWrapperOp> wrappers;
    fn.walk([&](enzymexla::GPUWrapperOp wrapper) {
      if (!wrapper->getParentOfType<async::ExecuteOp>() && wrapper->use_empty())
        wrappers.push_back(wrapper);
    });
    if (wrappers.empty())
      return;

    OpBuilder builder = OpBuilder::atBlockBegin(&fn.getBody().front());
    Value stream = enzymexla::GetStreamOp::create(
        builder, fn.getLoc(), gpu::AsyncTokenType::get(fn.getContext()));
    Value token = enzymexla::StreamToTokenOp::create(
        builder, fn.getLoc(), async::TokenType::get(fn.getContext()), stream);
    for (enzymexla::GPUWrapperOp wrapper : wrappers) {
      builder.setInsertionPoint(wrapper);
      auto execute = async::ExecuteOp::create(
          builder, wrapper.getLoc(), TypeRange(), ValueRange(token),
          ValueRange(), [](OpBuilder &b, Location loc, ValueRange) {
            async::YieldOp::create(b, loc, ValueRange());
          });
      wrapper->moveBefore(execute.getBody()->getTerminator());
    }
  }

  // Replaces `region` by a jit_call of a new function holding its body. The
  // block arguments of the region, its buffers, become the arguments of the
  // function.
  LogicalResult outlineJITRegion(enzymexla::JITRegionOp region,
                                 SymbolTable &symbolTable) {
    Block *body = region.getBodyBlock();

    // The function is isolated from above: the constants the body uses are
    // cloned into it, anything else defined above is not supported.
    llvm::SetVector<Value> captured;
    getUsedValuesDefinedAbove(region.getBody(), captured);
    for (Value value : captured) {
      Operation *def = value.getDefiningOp();
      if (!def || !matchPattern(def, m_Constant()))
        return region.emitError(
                   "cannot outline a jit_region using a non-constant value "
                   "defined above it: ")
               << value;
    }

    auto parent = region->getParentOfType<FunctionOpInterface>();
    std::string name =
        ((parent ? parent.getName() : StringRef("jit_region")) + "_jit_region")
            .str();

    OpBuilder builder(getOperation().getBodyRegion());
    builder.setInsertionPointToEnd(getOperation().getBody());
    auto fn = func::FuncOp::create(
        builder, region.getLoc(), name,
        builder.getFunctionType(body->getArgumentTypes(), {}));
    fn.setPrivate();
    if (ArrayAttr argAttrs = region.getArgAttrsAttr())
      fn.setArgAttrsAttr(argAttrs);
    symbolTable.insert(fn);

    fn.getBody().takeBody(region.getBody());
    Block &entry = fn.getBody().front();

    builder.setInsertionPointToStart(&entry);
    IRMapping mapping;
    for (Value value : captured) {
      Operation *clone = builder.clone(*value.getDefiningOp(), mapping);
      replaceAllUsesInRegionWith(
          value, clone->getResult(cast<OpResult>(value).getResultNumber()),
          fn.getBody());
    }

    Operation *yield = entry.getTerminator();
    builder.setInsertionPoint(yield);
    func::ReturnOp::create(builder, yield->getLoc());
    yield->erase();
    runOnStream(fn);

    builder.setInsertionPoint(region);
    auto call = enzymexla::JITCallOp::create(
        builder, region.getLoc(), region.getResultTypes(),
        SymbolRefAttr::get(fn.getSymNameAttr()), region.getInputs(),
        /*backend_config=*/builder.getStringAttr(""),
        region.getOperandLayoutsAttr(), region.getOperandAttrsAttr(),
        region.getResultAttrsAttr(), region.getOutputOperandAliasesAttr(),
        region.getXlaSideEffectFreeAttr());
    call->setDiscardableAttrs(region->getDiscardableAttrDictionary());

    region.replaceAllUsesWith(call.getResults());
    region.erase();
    return success();
  }

  void runOnOperation() override {
    SymbolTable symbolTable(getOperation());

    SmallVector<Operation *> mergedRegions;
    getOperation().walk([&](enzymexla::JITRegionOp region) {
      if (mergeInputs(region))
        mergedRegions.push_back(region);
    });

    // Drops the unused buffers, with their inputs and results.
    RewritePatternSet patterns(&getContext());
    enzymexla::JITRegionOp::getCanonicalizationPatterns(patterns,
                                                        &getContext());
    if (mlir::failed(applyOpPatternsGreedily(
            mergedRegions, std::move(patterns),
            GreedyRewriteConfig().setStrictness(
                GreedyRewriteStrictness::ExistingAndNewOps))))
      return signalPassFailure();

    SmallVector<enzymexla::JITRegionOp> regions;
    getOperation().walk(
        [&](enzymexla::JITRegionOp region) { regions.push_back(region); });

    bool failed = false;
    for (enzymexla::JITRegionOp region : regions) {
      failed |= mlir::failed(outlineJITRegion(region, symbolTable));
    }

    if (failed)
      signalPassFailure();
  }
};

} // namespace
