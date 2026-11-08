#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "shardy/dialect/sdy/ir/constants.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_STRIPSHARDYPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

// A Shardy annotation attribute: anything in the sdy namespace except an
// operator's sharding rule, which the axis analysis reads.
bool isStrippedAttrName(StringRef name) {
  return name.starts_with("sdy.") && name != mlir::sdy::kShardingRuleAttr;
}

bool hasStrippedAttr(ArrayRef<NamedAttribute> attrs) {
  return llvm::any_of(attrs, [](NamedAttribute attr) {
    return isStrippedAttrName(attr.getName());
  });
}

SmallVector<NamedAttribute>
withoutStrippedAttrs(ArrayRef<NamedAttribute> attrs) {
  return llvm::to_vector(
      llvm::make_filter_range(attrs, [](NamedAttribute attr) {
        return !isStrippedAttrName(attr.getName());
      }));
}

void stripAttrs(Operation *op) {
  SmallVector<NamedAttribute> discardable =
      llvm::to_vector(op->getDiscardableAttrs());
  if (hasStrippedAttr(discardable))
    op->setDiscardableAttrs(withoutStrippedAttrs(discardable));
  auto function = dyn_cast<FunctionOpInterface>(op);
  if (!function)
    return;
  for (unsigned index = 0; index < function.getNumArguments(); ++index) {
    ArrayRef<NamedAttribute> attrs = function.getArgAttrs(index);
    if (hasStrippedAttr(attrs))
      function.setArgAttrs(index, withoutStrippedAttrs(attrs));
  }
  for (unsigned index = 0; index < function.getNumResults(); ++index) {
    ArrayRef<NamedAttribute> attrs = function.getResultAttrs(index);
    if (hasStrippedAttr(attrs))
      function.setResultAttrs(index, withoutStrippedAttrs(attrs));
  }
}

bool isShardyOp(Operation *op) {
  return isa_and_nonnull<mlir::sdy::SdyDialect>(op->getDialect());
}

// Shardy ops the pipeline knows how to drop: annotations that are identities
// on their operand, the mesh they refer to, and Shardy's constant. A
// propagation barrier is dropped without becoming a break in the pipeline.
bool isStrippableOp(Operation *op) {
  return isa<mlir::sdy::MeshOp, mlir::sdy::ShardingConstraintOp,
             mlir::sdy::ReshardOp, mlir::sdy::PropagationBarrierOp,
             mlir::sdy::ShardingGroupOp, mlir::sdy::ConstantOp>(op);
}

void stripOp(Operation *op) {
  if (auto constant = dyn_cast<mlir::sdy::ConstantOp>(op)) {
    OpBuilder builder(constant);
    auto replacement = builder.create<stablehlo::ConstantOp>(
        constant.getLoc(), constant.getValue());
    constant.getResult().replaceAllUsesWith(replacement.getResult());
  } else if (auto constraint = dyn_cast<mlir::sdy::ShardingConstraintOp>(op)) {
    constraint.getResult().replaceAllUsesWith(constraint.getInput());
  } else if (auto reshard = dyn_cast<mlir::sdy::ReshardOp>(op)) {
    reshard.getResult().replaceAllUsesWith(reshard.getInput());
  } else if (auto barrier = dyn_cast<mlir::sdy::PropagationBarrierOp>(op)) {
    barrier.getResult().replaceAllUsesWith(barrier.getInput());
  }
  op->erase();
}

// The first Shardy op the strip can't drop, outermost first, if any.
Operation *findUnsupportedShardyOp(ModuleOp moduleOp) {
  Operation *unsupported = nullptr;
  moduleOp.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (isShardyOp(op) && !isStrippableOp(op)) {
      unsupported = op;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return unsupported;
}

// Removes every Shardy op and annotation but operator sharding rules, so the
// distributed pipeline takes no layout decision from Shardy. Any other Shardy
// op (a manual computation, a collective, a named computation) only has a
// meaning under Shardy's partitioner and is rejected.
struct StripShardyPass : public impl::StripShardyPassBase<StripShardyPass> {
  using StripShardyPassBase::StripShardyPassBase;

  void runOnOperation() override {
    ModuleOp moduleOp = getOperation();
    if (Operation *unsupported = findUnsupportedShardyOp(moduleOp)) {
      unsupported->emitOpError()
          << "is not supported by the distributed pipeline, which accepts "
             "only Shardy meshes, sharding annotations and constants";
      signalPassFailure();
      return;
    }

    moduleOp.walk([&](Operation *op) {
      if (isShardyOp(op)) {
        stripOp(op);
        return;
      }
      stripAttrs(op);
    });
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
