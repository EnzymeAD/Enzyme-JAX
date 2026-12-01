#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/LLVMIR/FunctionCallUtils.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "src/enzyme_ad/jax/Dialect/Tessera/Dialect.h"
#include "src/enzyme_ad/jax/Passes/Tessera/Passes.h"
#include "src/enzyme_ad/jax/Passes/Tessera/PropertyPropagation.h"
#include "src/enzyme_ad/jax/Passes/Tessera/RuleAST.h"

namespace mlir {
namespace enzyme {
namespace tessera {
#define GEN_PASS_DEF_TESSERAGPUOFFLOADINGPASS
#include "src/enzyme_ad/jax/Passes/Tessera/Passes.h.inc"
} // namespace tessera
} // namespace enzyme
} // namespace mlir

using namespace mlir;
using namespace mlir::enzyme;
using namespace mlir::enzyme::tessera;

namespace {
struct TesseraGPUOffloadingPass
    : public enzyme::tessera::impl::TesseraGPUOffloadingPassBase<
          TesseraGPUOffloadingPass> {
  using TesseraGPUOffloadingPassBase::TesseraGPUOffloadingPassBase;
  static bool canMerge(GuardOp guard, GuardOp next) {
    if (guard->getNumResults() || next->getNumResults() ||
        guard.getCond() != next.getCond())
      return false;
    std::optional<Cond> cond =
        parseConditionText(guard.getCond(), guard.getLoc());
    if (!cond)
      return false;
    llvm::StringSet<> vars;
    collectVars(*cond, vars);
    for (const auto &var : vars)
      if (guard.getArgForName(var.getKey()) != next.getArgForName(var.getKey()))
        return false;
    return true;
  }

  static void appendRegion(RewriterBase &rewriter, Region &into, Region &from) {
    Block &dst = into.front();
    rewriter.eraseOp(dst.getTerminator());
    rewriter.inlineBlockBefore(&from.front(), &dst, dst.end());
  }

  // Merge the "then" regions and the "else" regions when merging guards.
  static void mergeGuards(RewriterBase &rewriter, GuardOp guard, GuardOp next) {
    appendRegion(rewriter, guard.getThenRegion(), next.getThenRegion());
    appendRegion(rewriter, guard.getElseRegion(), next.getElseRegion());
  }

  struct Buffer {
    Value bytes;          // largest size any call uses
    Value dev;            // the device copy, set by placeCopies
    bool written = false; // whether any call writes it
    SmallVector<std::pair<CallOp, unsigned>> uses; // operands to switch
  };

  // Keep track of arguments of a call that need buffers on the device.
  static void collectBuffers(RewriterBase &rewriter, GuardOp guard, CallOp call,
                             llvm::MapVector<Value, Buffer> &buffers) {
    auto calleeAttr = call.getCalleeAttr();
    if (!calleeAttr)
      return;
    ModuleOp module = call->getParentOfType<ModuleOp>();
    auto callee = SymbolTable::lookupSymbolIn(module, calleeAttr);
    auto define = dyn_cast_or_null<tessera::DefineOp>(callee);
    if (!define)
      return;
    auto name = define->getAttrOfType<StringAttr>("tessera.original_name");
    if (!name)
      return;
    Location loc = call.getLoc();
    Type i32 = rewriter.getI32Type();
    SmallVector<Value> host(call.getOperands());
    SmallVector<Type> sizeTypes{i32};
    llvm::append_range(sizeTypes, call.getOperandTypes());

    for (unsigned i = 0, e = host.size(); i < e; ++i) {
      std::optional<ArgDirection> dir = define.getDevMode(i);
      if (!dir)
        continue;
      rewriter.setInsertionPoint(guard);
      FailureOr<LLVM::LLVMFuncOp> sizeFn = LLVM::lookupOrCreateFn(
          rewriter, module, (name.getValue() + "_bytes").str(), sizeTypes,
          rewriter.getI64Type());
      if (failed(sizeFn))
        return;
      SmallVector<Value> sizeArgs{LLVM::ConstantOp::create(
          rewriter, loc, i32, rewriter.getI32IntegerAttr(i))};
      llvm::append_range(sizeArgs, host);
      Value bytes =
          LLVM::CallOp::create(rewriter, loc, *sizeFn, sizeArgs).getResult();

      Buffer &buf = buffers[host[i]];
      buf.bytes = buf.bytes
                      ? LLVM::UMaxOp::create(rewriter, loc, buf.bytes, bytes)
                      : bytes;
      buf.written |= *dir != ArgDirection::in;
      buf.uses.push_back({call, i});
    }
  }

  // If some argument needed for a size computation cannot be computed before
  // the region, put copies directly around call instead of around region.
  static void insertCopiesAroundCall(RewriterBase &rewriter, CallOp call) {
    auto calleeAttr = call.getCalleeAttr();
    if (!calleeAttr)
      return;
    ModuleOp module = call->getParentOfType<ModuleOp>();
    auto callee = SymbolTable::lookupSymbolIn(module, calleeAttr);
    auto define = dyn_cast_or_null<tessera::DefineOp>(callee);
    if (!define)
      return;
    auto name = define->getAttrOfType<StringAttr>("tessera.original_name");
    if (!name)
      return;
    Location loc = call.getLoc();
    Type i32 = rewriter.getI32Type();
    SmallVector<Value> host(call.getOperands());
    SmallVector<Type> sizeTypes{i32};
    llvm::append_range(sizeTypes, call.getOperandTypes());

    for (unsigned i = 0, e = host.size(); i < e; ++i) {
      std::optional<ArgDirection> dir = define.getDevMode(i);
      if (!dir)
        continue;
      rewriter.setInsertionPoint(call);
      FailureOr<LLVM::LLVMFuncOp> sizeFn = LLVM::lookupOrCreateFn(
          rewriter, module, (name.getValue() + "_bytes").str(), sizeTypes,
          rewriter.getI64Type());
      if (failed(sizeFn))
        return;
      SmallVector<Value> sizeArgs{LLVM::ConstantOp::create(
          rewriter, loc, i32, rewriter.getI32IntegerAttr(i))};
      llvm::append_range(sizeArgs, host);
      Value bytes =
          LLVM::CallOp::create(rewriter, loc, *sizeFn, sizeArgs).getResult();
      Value dev =
          ToDeviceOp::create(rewriter, loc, host[i].getType(), host[i], bytes);
      rewriter.modifyOpInPlace(call, [&] { call->setOperand(i, dev); });

      rewriter.setInsertionPointAfter(call);
      if (*dir != ArgDirection::in) {
        FromDeviceOp from =
            FromDeviceOp::create(rewriter, loc, host[i], dev, bytes);
        rewriter.setInsertionPointAfter(from);
      }

      FreeDeviceOp::create(rewriter, loc, dev);
    }
  }

  // Insert copies for each buffer in a region. If a buffer is used multiple
  // times, only allocate once, with the maximum number of bytes needed for that
  // buffer within the regions. To_device ops come first, before the calls, and
  // from_device and free_device come after the calls.
  static void placeCopies(RewriterBase &rewriter, GuardOp guard,
                          llvm::MapVector<Value, Buffer> &buffers) {
    Block &body = guard.getThenRegion().front();
    Location loc = guard.getLoc();
    rewriter.setInsertionPointToStart(&body);
    for (auto &[host, buf] : buffers) {
      Value dev =
          ToDeviceOp::create(rewriter, loc, host.getType(), host, buf.bytes);
      buf.dev = dev;
      for (auto &use : buf.uses) {
        rewriter.modifyOpInPlace(
            use.first, [&] { use.first->setOperand(use.second, dev); });
      }
    }
    rewriter.setInsertionPoint(body.getTerminator());
    for (auto &[host, buf] : buffers) {
      if (buf.written)
        FromDeviceOp::create(rewriter, loc, host, buf.dev, buf.bytes);
      FreeDeviceOp::create(rewriter, loc, buf.dev);
    }
  }

  // Whether every call operand in the guard's then region is defined outside
  // it, so sizes can be computed before the guard.
  static bool sizesComputableBefore(GuardOp guard) {
    Region &region = guard.getThenRegion();
    for (CallOp call : region.getOps<CallOp>())
      for (Value v : call.getOperands())
        if (region.isAncestor(v.getParentRegion()))
          return false;
    return true;
  }

  // Add gpu.profitable condition to guard, passing in the total bytes of all
  // buffers.
  static void requireProfitable(RewriterBase &rewriter, GuardOp guard,
                                const llvm::MapVector<Value, Buffer> &buffers) {
    Location loc = guard.getLoc();
    rewriter.setInsertionPoint(guard);
    Value total = LLVM::ConstantOp::create(rewriter, loc, rewriter.getI64Type(),
                                           rewriter.getI64IntegerAttr(0));
    for (auto &[host, buf] : buffers) {
      total = LLVM::AddOp::create(rewriter, loc, total, buf.bytes); // copied in
      if (buf.written)
        total =
            LLVM::AddOp::create(rewriter, loc, total, buf.bytes); // and back
    }

    rewriter.modifyOpInPlace(guard, [&] {
      guard.setCond(
          ("(" + guard.getCond() + ") && gpu.profitable(tessera_bytes)").str());
      SmallVector<Attribute> names(guard.getArgNames().getValue());
      names.push_back(rewriter.getStringAttr("tessera_bytes"));
      guard.setArgNamesAttr(rewriter.getArrayAttr(names));
      guard.getArgsMutable().append(total);
    });
  }

  void runOnOperation() override {
    SmallVector<GuardOp> guards;
    getOperation()->walk([&](GuardOp guard) { guards.push_back(guard); });

    IRRewriter rewriter(&getContext());
    SmallPtrSet<Operation *, 8> eraseable;
    for (GuardOp guard : guards) {
      if (eraseable.contains(guard))
        continue;
      SmallVector<Operation *> effectFreeOps;
      bool guardChain = true;
      Operation *curr = guard->getNextNode();
      while (guardChain && curr) {
        if (auto guardNext = dyn_cast<GuardOp>(curr)) {
          if (canMerge(guard, guardNext)) {
            for (Operation *op : effectFreeOps)
              op->moveBefore(guard);
            effectFreeOps.clear();
            mergeGuards(rewriter, guard, guardNext);
            eraseable.insert(guardNext);
          } else {
            guardChain = false;
          }
        } else if (isMemoryEffectFree(curr)) {
          effectFreeOps.push_back(curr);
        } else {
          guardChain = false;
        }
        curr = curr->getNextNode();
      }
    }
    for (Operation *op : eraseable)
      rewriter.eraseOp(op);
    guards.clear();
    getOperation()->walk([&](GuardOp guard) { guards.push_back(guard); });
    for (GuardOp guard : guards) {
      auto callOps = llvm::to_vector(guard.getThenRegion().getOps<CallOp>());
      if (sizesComputableBefore(guard)) {
        llvm::MapVector<Value, Buffer> buffers;
        for (CallOp call : callOps)
          collectBuffers(rewriter, guard, call, buffers);
        if (buffers.empty())
          continue;
        placeCopies(rewriter, guard, buffers);
        requireProfitable(rewriter, guard, buffers);
      } else {
        for (CallOp call : callOps)
          insertCopiesAroundCall(rewriter, call);
      }
    }
  }
};
} // namespace
