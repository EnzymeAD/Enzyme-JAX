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
    : public enzyme::tessera::impl::TesseraGPUOffloadingPassBase<TesseraGPUOffloadingPass> {
  using TesseraGPUOffloadingPassBase::TesseraGPUOffloadingPassBase;
        static bool canMerge(GuardOp guard, GuardOp next) {
            if (guard->getNumResults() || next->getNumResults() || guard.getCond() != next.getCond())
                return false;
            std::optional<Cond> cond = parseConditionText(guard.getCond(), guard.getLoc());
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

        static void mergeGuards(RewriterBase &rewriter, GuardOp guard, GuardOp next) {
            appendRegion(rewriter, guard.getThenRegion(), next.getThenRegion());
            appendRegion(rewriter, guard.getElseRegion(), next.getElseRegion());
        }

        static void insertCopies(RewriterBase &rewriter, CallOp call) {
            auto calleeAttr = call.getCalleeAttr();
            if (!calleeAttr)
                return;
            ModuleOp module = call->getParentOfType<ModuleOp>();
            auto callee = SymbolTable::lookupSymbolIn(module, calleeAttr);
            auto define = dyn_cast_or_null<tessera::DefineOp>(callee);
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
                    rewriter, call->getParentOfType<ModuleOp>(),
                    (name.getValue() + "_bytes").str(), sizeTypes, rewriter.getI64Type());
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
                    FromDeviceOp from = FromDeviceOp::create(rewriter, loc, host[i], dev, bytes);
                    rewriter.setInsertionPointAfter(from);
                }

                FreeDeviceOp::create(rewriter, loc, dev);
            }
        }


        void runOnOperation() override {
            SmallVector<GuardOp> guards;
            getOperation()->walk([&](GuardOp guard) { guards.push_back(guard); });

            IRRewriter rewriter(&getContext());
            SmallPtrSet<Operation *, 8> eraseable;
            for (GuardOp guard : guards) {
                if (eraseable.contains(guard))
                    continue;
                SmallVector<Operation *> memorylessOps;
                bool guardChain = true;
                Operation *curr = guard->getNextNode();
                while (guardChain && curr) {
                    if (auto guardNext = dyn_cast<GuardOp>(curr)) {
                        if (canMerge(guard, guardNext)) {
                            for (Operation *op : memorylessOps)
                                op->moveBefore(guard);
                            memorylessOps.clear();
                            mergeGuards(rewriter, guard, guardNext);
                            eraseable.insert(guardNext);
                        } else {
                            guardChain = false;
                        }
                    } else if (isMemoryEffectFree(curr)) {
                        memorylessOps.push_back(curr);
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
                // find the tessera.calls in the then regions
                Region &thenRegion = guard.getThenRegion();
                for (Block &b : thenRegion) {
                    for (Operation &op : b) {
                        if (auto call = dyn_cast<tessera::CallOp>(op)) {
                            insertCopies(rewriter, call);
                        }
                    }
                }
            }
        }
    };
}
