#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/ir/utils.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_CONVERTSHARDYBREAKSPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

// Per dimension, whether resharding from `source` to `target` changes its
// sharding. Only the dimension shardings' axis refs count; replicated and
// unreduced axes and priorities don't. Returns nullopt, meaning every dimension
// breaks, when the comparison can't be made per dimension: no source sharding,
// different meshes, or an open dimension, whose sharding propagation would
// still decide.
std::optional<SmallVector<bool>>
changedDims(mlir::sdy::TensorShardingAttr source,
            mlir::sdy::TensorShardingAttr target) {
  auto isOpen = [](mlir::sdy::DimensionShardingAttr dimSharding) {
    return !dimSharding.getIsClosed();
  };
  if (!source || source.getMeshOrRef() != target.getMeshOrRef() ||
      llvm::any_of(source.getDimShardings(), isOpen) ||
      llvm::any_of(target.getDimShardings(), isOpen))
    return std::nullopt;
  return llvm::map_to_vector(
      llvm::zip_equal(source.getDimShardings(), target.getDimShardings()),
      [](auto dimShardings) {
        auto [sourceDim, targetDim] = dimShardings;
        return sourceDim.getAxes() != targetDim.getAxes();
      });
}

// A Shardy break and the dimensions its reshard point will break; nullopt
// breaks every dimension.
struct ShardyBreak {
  Operation *op;
  std::optional<SmallVector<bool>> brokenDims;
};

// Converts Shardy breaks into reshard points; see ConvertShardyBreaksPass in
// Passes.td.
struct ConvertShardyBreaksPass
    : public impl::ConvertShardyBreaksPassBase<ConvertShardyBreaksPass> {
  using ConvertShardyBreaksPassBase::ConvertShardyBreaksPassBase;

  void runOnOperation() override {
    // Every comparison is made before any rewrite, since a reshard whose
    // operand is another Shardy break reads that break's sharding.
    SmallVector<ShardyBreak> breaks;
    WalkResult walk = getOperation().walk([&](Operation *op) {
      if (!isa<mlir::sdy::ReshardOp, mlir::sdy::PropagationBarrierOp>(op))
        return WalkResult::advance();
      Value input = op->getOperand(0);
      auto type = dyn_cast<RankedTensorType>(input.getType());
      if (!type || !type.hasStaticShape()) {
        op->emitOpError() << "cannot become a reshard point, which needs a "
                             "statically shaped tensor";
        return WalkResult::interrupt();
      }
      std::optional<SmallVector<bool>> brokenDims;
      if (auto reshard = dyn_cast<mlir::sdy::ReshardOp>(op)) {
        // A barrier is an identity on its operand's sharding, so a reshard
        // of one compares against the sharding behind it.
        Value behindBarriers = input;
        while (
            auto barrier =
                behindBarriers.getDefiningOp<mlir::sdy::PropagationBarrierOp>())
          behindBarriers = barrier.getInput();
        mlir::sdy::TensorShardingAttr source =
            mlir::sdy::getSharding(behindBarriers);
        brokenDims = changedDims(source, reshard.getSharding());
      }
      breaks.push_back({op, std::move(brokenDims)});
      return WalkResult::advance();
    });
    if (walk.wasInterrupted())
      return signalPassFailure();

    // Breaks are rewritten in walk order, so an operand that is itself a Shardy
    // break has already been replaced by its reshard point.
    for (ShardyBreak &shardyBreak : breaks) {
      OpBuilder builder(shardyBreak.op);
      Location loc = shardyBreak.op->getLoc();
      Value input = shardyBreak.op->getOperand(0);
      Value reshardPoint =
          shardyBreak.brokenDims
              ? buildReshardPoint(builder, loc, input, *shardyBreak.brokenDims)
              : buildReshardPointBreakingEveryDimension(builder, loc, input);
      shardyBreak.op->getResult(0).replaceAllUsesWith(reshardPoint);
      shardyBreak.op->erase();
    }
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
