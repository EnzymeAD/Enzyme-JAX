#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/CallInterfaces.h"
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

template <typename NamedAttrRange>
bool hasStrippedAttr(NamedAttrRange &&attrs) {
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

// Per-value attributes are an array of dictionaries, one per argument or
// result of a function or a call; null when there are none.
bool hasStrippedValueAttr(ArrayAttr perValue) {
  return perValue && llvm::any_of(perValue, [](Attribute dictionary) {
           return hasStrippedAttr(cast<DictionaryAttr>(dictionary).getValue());
         });
}

// The per-value attributes without Shardy annotations, or null once every
// dictionary is empty. Printers omit an all-empty array, so keeping one would
// make the IR differ from its own round trip.
ArrayAttr withoutStrippedValueAttrs(ArrayAttr perValue) {
  MLIRContext *context = perValue.getContext();
  SmallVector<Attribute> dictionaries =
      llvm::map_to_vector(perValue, [&](Attribute dictionary) {
        return cast<Attribute>(DictionaryAttr::get(
            context,
            withoutStrippedAttrs(cast<DictionaryAttr>(dictionary).getValue())));
      });
  if (llvm::all_of(dictionaries, [](Attribute dictionary) {
        return cast<DictionaryAttr>(dictionary).empty();
      }))
    return nullptr;
  return ArrayAttr::get(context, dictionaries);
}

bool hasStrippedValueAttrs(ArgAndResultAttrsOpInterface op) {
  return hasStrippedValueAttr(op.getArgAttrsAttr()) ||
         hasStrippedValueAttr(op.getResAttrsAttr());
}

void stripAttrs(Operation *op) {
  SmallVector<NamedAttribute> discardable =
      llvm::to_vector(op->getDiscardableAttrs());
  if (hasStrippedAttr(discardable))
    op->setDiscardableAttrs(withoutStrippedAttrs(discardable));
  auto valueAttrs = dyn_cast<ArgAndResultAttrsOpInterface>(op);
  if (!valueAttrs)
    return;
  if (hasStrippedValueAttr(valueAttrs.getArgAttrsAttr())) {
    if (ArrayAttr kept =
            withoutStrippedValueAttrs(valueAttrs.getArgAttrsAttr()))
      valueAttrs.setArgAttrsAttr(kept);
    else
      valueAttrs.removeArgAttrsAttr();
  }
  if (hasStrippedValueAttr(valueAttrs.getResAttrsAttr())) {
    if (ArrayAttr kept =
            withoutStrippedValueAttrs(valueAttrs.getResAttrsAttr()))
      valueAttrs.setResAttrsAttr(kept);
    else
      valueAttrs.removeResAttrsAttr();
  }
}

bool isShardyOp(Operation *op) {
  return isa_and_nonnull<mlir::sdy::SdyDialect>(op->getDialect());
}

bool carriesStrippedAttr(Operation *op) {
  if (hasStrippedAttr(op->getDiscardableAttrs()))
    return true;
  auto valueAttrs = dyn_cast<ArgAndResultAttrsOpInterface>(op);
  return valueAttrs && hasStrippedValueAttrs(valueAttrs);
}

// A call to an external declaration whose shardings, on the call or on the
// declaration, are a contract with a function the pipeline cannot reshard.
// Stripping them would silently change that function's expected layout.
bool isShardedExternalCall(Operation *op, SymbolTableCollection &symbols) {
  auto call = dyn_cast<CallOpInterface>(op);
  if (!call)
    return false;
  auto callee = dyn_cast_or_null<FunctionOpInterface>(
      call.resolveCallableInTable(&symbols));
  if (!callee || !callee.isExternal())
    return false;
  return hasStrippedValueAttrs(call) || hasStrippedValueAttrs(callee);
}

// Shardy ops the pipeline knows how to drop: annotations that are identities
// on their operand, the mesh they refer to, and Shardy's constant. Reshards
// and propagation barriers are dropped unless distributed-convert-shardy-breaks
// has already turned them into reshard points.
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

// The first op under `root` matching `predicate`, outermost first, if any.
Operation *findFirstOp(Operation *root,
                       function_ref<bool(Operation *)> predicate) {
  Operation *found = nullptr;
  root->walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (!predicate(op))
      return WalkResult::advance();
    found = op;
    return WalkResult::interrupt();
  });
  return found;
}

// Removes every Shardy op and annotation but operator sharding rules, so the
// distributed pipeline takes no layout decision from Shardy. Any other Shardy
// op (a manual computation, a collective, a named computation) only has a
// meaning under Shardy's partitioner and is rejected, as are shardings on a
// call to an external declaration.
struct StripShardyPass : public impl::StripShardyPassBase<StripShardyPass> {
  using StripShardyPassBase::StripShardyPassBase;

  void runOnOperation() override {
    ModuleOp moduleOp = getOperation();
    Operation *unsupported = findFirstOp(moduleOp, [](Operation *op) {
      return isShardyOp(op) && !isStrippableOp(op);
    });
    if (unsupported) {
      unsupported->emitOpError()
          << "is not supported by the distributed pipeline, which accepts "
             "only Shardy meshes, sharding annotations and constants";
      signalPassFailure();
      return;
    }

    SymbolTableCollection symbols;
    Operation *externalCall = findFirstOp(moduleOp, [&](Operation *op) {
      return isShardedExternalCall(op, symbols);
    });
    if (externalCall) {
      externalCall->emitOpError()
          << "calls an external function with Shardy shardings on its "
             "arguments or results; freezing the sharding contract of a "
             "function the distributed pipeline cannot reshard is not "
             "supported";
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

Operation *findShardyIR(Operation *root) {
  return findFirstOp(root, [](Operation *op) {
    return isShardyOp(op) || carriesStrippedAttr(op);
  });
}

} // namespace mlir::enzyme::distributed
