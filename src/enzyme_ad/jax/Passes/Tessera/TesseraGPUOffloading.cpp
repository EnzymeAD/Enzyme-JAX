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
        }
    };
}
