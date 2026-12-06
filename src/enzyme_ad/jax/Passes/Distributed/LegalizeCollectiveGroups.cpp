// distributed-legalize-collective-groups: rewrites an exported per-device
// program's collectives whose groups the mesh's runtime does not run
// (CollectiveCost.h, "Groups the runtime does not run") into chains of
// single-digit collectives the runtime does run. See the pass's description
// in Passes.td.
//
// A collective over a product group of digits D_1 .. D_m, major first (the
// order an ascending device-id listing enumerates them), is the same as one
// collective per digit:
//   - all_reduce: one all_reduce per digit, in any order;
//   - all_gather: one all_gather per digit on the gathered dimension, minor
//     digit first, so the dimension ends up indexed [D_1, ..., D_m, shard];
//   - reduce_scatter: one reduce_scatter per digit on the scattered
//     dimension, major digit first, the reverse;
//   - all_to_all: the split dimension expanded to [D_1, ..., D_m, rest] and
//     one unit dimension per digit inserted before the concat dimension; the
//     all_to_all over D_i splits its block dimension and concatenates into
//     its unit dimension, so a device receives from each member of the group
//     the block that member held at the device's own digits, as the original
//     op delivers it.
// Each step is a footprint over its one digit, so a step whose group the rule
// rejects comes out realized over its enclosing ring, and is emitted by the
// builders the decomposer's lowering uses (CollectivePrimitiveBuilders.h).

#include "src/enzyme_ad/jax/Dialect/Distributed/CollectiveCost.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GatherScatter.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/MeshCostMetadata.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/CollectivePrimitiveBuilders.h"
#include "src/enzyme_ad/jax/Passes/Distributed/HloCollectiveDecoding.h"
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"
#include "src/enzyme_ad/jax/Utils.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringMap.h"

#include <set>
#include <string>
#include <vector>

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_LEGALIZECOLLECTIVEGROUPSPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

// The single-digit steps an op's group decomposes into, in emission order,
// or why it can't be rewritten.
struct Chain {
  std::vector<PrimitiveStep> steps;
  std::string reason;
};

StepAtom stepAtomOf(const MeshDigit &digit) {
  return {digit.axis, 0, static_cast<uint64_t>(digit.extent),
          static_cast<uint64_t>(digit.stride)};
}

// The digits every group of `decoded` is the product of, major first, or the
// reason there are none. A group's devices must be listed in ascending
// device-id order, the order a product of digits enumerates them major first,
// since the chain orders members that way.
//
// Empty when nothing moves (every group a single device).
std::optional<SmallVector<StepAtom>>
commonDigits(const DecodedCommunication &decoded,
             ArrayRef<PhysicalCommAxisType> axes, int64_t deviceCount,
             std::string &reason) {
  if (llvm::all_of(decoded.groups, [](const DecodedGroup &group) {
        return group.devices.size() < 2;
      }))
    return SmallVector<StepAtom>{};
  const DecodedGroup &first = decoded.groups.front();
  std::set<int64_t> covered;
  for (const DecodedGroup &group : decoded.groups) {
    if (!group.regular) {
      reason = "a group is no product of mesh digits";
      return std::nullopt;
    }
    if (group.digits != first.digits) {
      reason = "its groups vary on different digits";
      return std::nullopt;
    }
    if (!llvm::is_sorted(group.devices)) {
      reason = "a group does not list its devices in ascending order";
      return std::nullopt;
    }
    covered.insert(group.devices.begin(), group.devices.end());
  }
  if ((int64_t)covered.size() != deviceCount ||
      (int64_t)(decoded.groups.size() * first.devices.size()) != deviceCount) {
    reason = "its groups do not hold every device once";
    return std::nullopt;
  }
  // A digit's device-id stride ranks it; the decoder lists digits by axis.
  SmallVector<MeshDigit> digits(first.digits);
  auto idStride = [&](const MeshDigit &digit) {
    return digit.stride * axes[digit.axis].getIdStride();
  };
  llvm::stable_sort(digits, [&](const MeshDigit &a, const MeshDigit &b) {
    return idStride(a) > idStride(b);
  });
  return llvm::map_to_vector(digits, stepAtomOf);
}

// The chain for `op`, of `kind`, over `digits` (major first), with
// `payload` per-device bytes moving into it.
Chain planChain(Operation *op, StringRef kind, ArrayRef<StepAtom> digits,
                int64_t payload, const MeshCostParams &params) {
  Chain chain;
  SmallVector<StepAtom> order(digits);
  if (kind == "all_gather")
    std::reverse(order.begin(), order.end());
  for (const StepAtom &digit : order) {
    std::vector<StepAtom> atoms{digit};
    PrimitiveStep step;
    if (kind == "all_reduce")
      step = allReduceFootprint(atoms, payload, params);
    else if (kind == "reduce_scatter")
      step = reduceScatterFootprint(atoms, payload, params);
    else if (kind == "all_gather")
      step = allGatherFootprint(atoms, payload, params);
    else
      step = allToAllFootprint(atoms, payload, params);
    payload = step.payloadOut;
    // A step on a Line axis, or on a ring the rule does not run, has no
    // enclosing collective to carry it.
    if (step.realization == Realization::Direct &&
        !admitsGroup(atoms, params)) {
      chain.reason = "no ring the runtime runs encloses its digit (axis " +
                     std::to_string(digit.axis) + ", stride " +
                     std::to_string(digit.stride) + ", extent " +
                     std::to_string(digit.extent) + ")";
      return chain;
    }
    chain.steps.push_back(std::move(step));
  }

  // Slots no device fills hold the reduction's identity.
  bool fillsSlots = llvm::any_of(chain.steps, [](const PrimitiveStep &step) {
    return step.realization == Realization::EnclosingSlots;
  });
  if (fillsSlots && (kind == "all_reduce" || kind == "reduce_scatter")) {
    Region &body = op->getRegion(0);
    stablehlo::ReduceOpKind reduction =
        stablehlo::classifyReduceBlockKind(body.front());
    if (reduction == stablehlo::ReduceOpKind::Unknown ||
        !hasReductionIdentity(op->getOperandTypes(), reduction)) {
      chain.reason = "its reduction has no identity to fill the enclosing "
                     "ring's other slots";
      chain.steps.clear();
    }
  }
  return chain;
}

// `operand`'s part of `op` as `chain`'s collectives.
Value buildChain(OpBuilder &builder, Operation *op, Value operand,
                 Type resultType, const Chain &chain,
                 ArrayRef<PhysicalCommAxisType> axes) {
  Location loc = op->getLoc();
  Value current = operand;
  if (auto allReduce = dyn_cast<stablehlo::AllReduceOp>(op)) {
    for (const PrimitiveStep &step : chain.steps)
      current = buildAllReduceStep(builder, loc, current, step, axes,
                                   allReduce.getComputation());
    return current;
  }
  if (auto scatter = dyn_cast<stablehlo::ReduceScatterOp>(op)) {
    for (const PrimitiveStep &step : chain.steps)
      current = buildReduceScatterStep(builder, loc, current, step,
                                       scatter.getScatterDimension(), axes,
                                       scatter.getComputation());
    return current;
  }
  if (auto gather = dyn_cast<stablehlo::AllGatherOp>(op)) {
    for (const PrimitiveStep &step : chain.steps)
      current = buildAllGatherStep(builder, loc, current, step,
                                   gather.getAllGatherDim(), axes);
    return current;
  }

  // all_to_all on the digit shape of the file comment: the split dimension
  // as [D_1, ..., D_m, rest] and, when the concat dimension is another one,
  // m unit dimensions before it. Step i splits and concatenates its own
  // digit's dimension (the same one when split and concat coincide).
  auto allToAll = cast<stablehlo::AllToAllOp>(op);
  int64_t splitDimension = allToAll.getSplitDimension();
  int64_t concatDimension = allToAll.getConcatDimension();
  ArrayRef<int64_t> shape =
      cast<RankedTensorType>(operand.getType()).getShape();
  int64_t groupSize = 1;
  for (const PrimitiveStep &step : chain.steps)
    groupSize *= static_cast<int64_t>(step.atoms.front().extent);
  SmallVector<int64_t> digitShape;
  int64_t splitStart = 0, concatStart = 0;
  for (auto [dimension, size] : llvm::enumerate(shape)) {
    if ((int64_t)dimension == splitDimension) {
      splitStart = digitShape.size();
      for (const PrimitiveStep &step : chain.steps)
        digitShape.push_back(static_cast<int64_t>(step.atoms.front().extent));
      digitShape.push_back(size / groupSize);
    } else if ((int64_t)dimension == concatDimension) {
      concatStart = digitShape.size();
      digitShape.append(chain.steps.size(), 1);
      digitShape.push_back(size);
    } else {
      digitShape.push_back(size);
    }
  }
  if (splitDimension == concatDimension)
    concatStart = splitStart;
  current = reshapeToDigits(builder, loc, operand, digitShape);
  for (auto [index, step] : llvm::enumerate(chain.steps))
    current = buildAllToAllStep(builder, loc, current, step, splitStart + index,
                                concatStart + index, axes);
  return reshapeToDigits(builder, loc, current,
                         cast<RankedTensorType>(resultType).getShape());
}

// Records the channel-carrying ops a builder inserts, so they can be given
// handles that don't collide with the module's own.
struct ChannelRecorder : public OpBuilder::Listener {
  SmallVector<Operation *> inserted;
  void notifyOperationInserted(Operation *op,
                               OpBuilder::InsertPoint previous) override {
    if (op->getAttrOfType<stablehlo::ChannelHandleAttr>("channel_handle"))
      inserted.push_back(op);
  }
};

struct LegalizeCollectiveGroupsPass
    : public impl::LegalizeCollectiveGroupsPassBase<
          LegalizeCollectiveGroupsPass> {
  using LegalizeCollectiveGroupsPassBase::LegalizeCollectiveGroupsPassBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    FailureOr<PhysicalMeshOp> mesh = findUniquePhysicalMesh(module);
    if (failed(mesh))
      return signalPassFailure(); // Diagnostic already emitted.
    MeshCostParams params = meshCostParamsFromPhysicalMesh(*mesh);
    SmallVector<PhysicalCommAxisType> axes = getPhysicalAxes(*mesh);
    int64_t deviceCount = getDenseDeviceCount(axes);

    SmallVector<Operation *> grouped;
    int64_t permutes = 0;
    int64_t largestHandle = 0;
    module.walk([&](Operation *op) {
      if (auto handle =
              op->getAttrOfType<stablehlo::ChannelHandleAttr>("channel_handle"))
        largestHandle = std::max(largestHandle, handle.getHandle());
      if (isa<stablehlo::AllReduceOp, stablehlo::AllGatherOp,
              stablehlo::ReduceScatterOp, stablehlo::AllToAllOp>(op))
        grouped.push_back(op);
      else if (isa<stablehlo::CollectivePermuteOp>(op))
        ++permutes;
    });

    int64_t rewritten = 0, left = 0;
    ChannelRecorder recorder;
    OpBuilder builder(&getContext(), &recorder);
    if (params.groupRule) {
      for (Operation *op : grouped) {
        FailureOr<DecodedCommunication> decoded =
            decodeHloCommunication(op, *mesh, params);
        if (failed(decoded))
          return signalPassFailure();
        std::string reason;
        std::optional<SmallVector<StepAtom>> digits =
            commonDigits(*decoded, axes, deviceCount, reason);
        if (digits &&
            admitsGroup(std::vector<StepAtom>(digits->begin(), digits->end()),
                        params))
          continue;
        Chain chain;
        if (digits)
          chain = planChain(op, decoded->kind, *digits, decoded->bytes, params);
        else
          chain.reason = reason;
        if (chain.steps.empty()) {
          // At the location alone: emitting on the op would print it.
          emitWarning(op->getLoc())
              << "distributed-legalize-collective-groups: left "
              << decoded->kind
              << " whose group the runtime does not run: " << chain.reason;
          ++left;
          continue;
        }
        builder.setInsertionPoint(op);
        for (auto [operand, result] :
             llvm::zip_equal(op->getOperands(), op->getResults()))
          result.replaceAllUsesWith(
              buildChain(builder, op, operand, result.getType(), chain, axes));
        // Fresh handles above every existing one, of the op's own channel
        // type: the builders' handles come from a process-wide counter that
        // knows nothing of this module.
        auto channel =
            op->getAttrOfType<stablehlo::ChannelHandleAttr>("channel_handle");
        for (Operation *inserted : recorder.inserted)
          inserted->setAttr("channel_handle",
                            stablehlo::ChannelHandleAttr::get(
                                &getContext(), ++largestHandle,
                                channel ? channel.getType() : 0));
        recorder.inserted.clear();
        op->erase();
        ++rewritten;
      }
    }

    if (summary)
      emitRemark(module.getLoc())
          << "distributed-legalize-collective-groups: rewrote " << rewritten
          << ", left " << left << ", permutes " << permutes;
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
