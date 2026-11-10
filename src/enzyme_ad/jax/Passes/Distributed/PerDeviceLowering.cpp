#include "llvm/ADT/SetVector.h"

#include <variant>
#include <vector>

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ShardyKernelLowering.h"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_PERDEVICELOWERINGPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

using Kind = SlotFactor::Kind;

//===----------------------------------------------------------------------===//
// Layout helpers
//===----------------------------------------------------------------------===//

// Whether some dimension lists a device-local factor of extent above 1 before a
// physical factor of extent above 1. Shardy and the exported tiled HloSharding
// both give each device one contiguous block per dimension, which cannot
// express that strided layout.
bool hasInterleavedDimension(ArrayRef<SlotFactors> dimensionFactors) {
  return llvm::any_of(dimensionFactors, [](const SlotFactors &factors) {
    InterleavingScan scan;
    for (const SlotFactor &factor : factors) {
      if (factor.kind == Kind::DeviceLocal)
        scan.visitDeviceLocal(factor.extent);
      else if (factor.kind == Kind::Physical)
        scan.visitPhysical(factor.extent);
    }
    return scan.isInterleaved();
  });
}

bool hasInterleavedTensor(const KernelReading &reading,
                          IndexedTensorShardingPerValueAttr shardings) {
  return llvm::any_of(
      shardings.getShardings(), [&](IndexedTensorShardingAttr sharding) {
        return hasInterleavedDimension(getShardingFactors(reading, sharding));
      });
}

// The product of the extents of each dimension's physical factors: how much
// the dimension divides by on one device.
SmallVector<int64_t> physicalExtents(ArrayRef<SlotFactors> dimensionFactors) {
  SmallVector<int64_t> extents;
  for (const SlotFactors &factors : dimensionFactors) {
    int64_t extent = 1;
    for (const SlotFactor &factor : factors)
      if (factor.kind == Kind::Physical)
        extent *= factor.extent;
    extents.push_back(extent);
  }
  return extents;
}

// The type of a device's tensor of a value of type `global`, which divides
// each dimension by `extents`.
RankedTensorType perDeviceType(RankedTensorType global,
                               ArrayRef<int64_t> extents) {
  SmallVector<int64_t> shape;
  for (auto [size, extent] : llvm::zip_equal(global.getShape(), extents)) {
    assert(size % extent == 0 && "a dimension divides by its physical factors");
    shape.push_back(size / extent);
  }
  return RankedTensorType::get(shape, global.getElementType());
}

// Whether `factor` is a factor of a physical axis with extent above 1, which
// divides a device's tensor or is reduced by a collective. Device-local factors
// stay inside a device.
bool isPhysicalFactor(TypedValue<axis::AxisFactorType> factor) {
  return axis::getFactorExtent(factor) > 1 &&
         isa<PhysicalCommAxisType>(factor.getType().getAxisType());
}

// The product of the physical factors of `group` with extent above 1, built at
// module scope.
Value physicalOnlyGroup(OpBuilder &builder, Location loc, Value group) {
  axis::IsolatedScopeGuard isolatedScope(builder);
  FailureOr<SmallVector<TypedValue<axis::AxisFactorType>>> factors =
      axis::getProductProvenanceFactors(
          cast<TypedValue<axis::FactorGroupType>>(group));
  assert(succeeded(factors) && "a partitioning slot is an axis.product");
  SmallVector<TypedValue<axis::AxisFactorType>> physical;
  for (TypedValue<axis::AxisFactorType> factor : *factors)
    if (isPhysicalFactor(factor))
      physical.push_back(factor);
  return axis::viewFactorsAsProduct(physical, builder, loc);
}

// The base-case entry of the grammar kind `op` is an instance of, or null when
// no registered recognizer matches `op` or the matched kind has no base case.
// The first matching recognizer decides.
const GrammarKindEntry *getBaseCaseEntry(Operation *op) {
  std::optional<GrammarDescription> description = recognizeRegistered(op);
  if (!description)
    return nullptr;
  const GrammarKindEntry *entry =
      getGrammarRegistry(op->getContext()).lookup(description->kind.getValue());
  return entry->lower ? entry : nullptr;
}

//===----------------------------------------------------------------------===//
// Phase 0: reading
//===----------------------------------------------------------------------===//

// What phase 0 reads of one kernel.
struct KernelPlan {
  DistributedKernelOp kernel;
  KernelReading reading;
  TermAssignment assignment;
  // The kernel's registered base-case operator, if any. It lowers the kernel in
  // place of Shardy, under `baseCaseAssignment`.
  Operation *baseCaseOp = nullptr;
  const GrammarKindEntry *baseCase = nullptr;
  TermAssignment baseCaseAssignment;
};

// What phase 0 reads of one cast, anchor or call: for each tensor operand and
// result, the physical extent of each dimension, which the lowering divides the
// tensor by (empty for an operand that is not a tensor).
struct AnchorPlan {
  PartitioningAnchorOpInterface anchor;
  SmallVector<SmallVector<int64_t>> operandExtents;
  SmallVector<SmallVector<int64_t>> resultExtents;
};

// What phase 0 reads of one edge collective.
struct CollectivePlan {
  DistributedCollectiveOp collective;
  CollectiveLayouts layouts;
  // The body of the one reduction group over physical digits, which the
  // rebuilt collective carries. Null when no physical digit is reduced.
  Region *reductionBody = nullptr;
};

// One op phase 0 read: a kernel, an edge collective, or a cast, anchor or call.
using PlannedOp = std::variant<KernelPlan, CollectivePlan, AnchorPlan>;

// Everything the rewrite needs, in program order and read before any op
// changes.
using Readings = std::vector<PlannedOp>;

// Reports an error on `op` and returns false if a tensor it takes or yields is
// not ranked, since the per-device lowering types tensors by their dimensions.
// Partitioning axes operands are skipped, and a call also checks its callee's
// results.
bool checkRankedTensors(Operation *op) {
  bool ranked =
      llvm::all_of(op->getOperandTypes(),
                   llvm::IsaPred<axis::FactorGroupType, RankedTensorType>) &&
      llvm::all_of(op->getResultTypes(), llvm::IsaPred<RankedTensorType>);
  if (auto call = dyn_cast<DistributedCallOp>(op)) {
    auto callee = SymbolTable::lookupNearestSymbolFrom<DistributedFunctionOp>(
        call, call.getCalleeAttr());
    assert(callee && "a call names a distributed function");
    ranked &= llvm::all_of(callee.getFunctionType().getResults(),
                           llvm::IsaPred<RankedTensorType>);
  }
  if (!ranked)
    op->emitError() << "the per-device lowering reads ranked tensors only";
  return ranked;
}

// Reports an error on `op` if one of `shardings` has a dimension that Shardy
// and the exported HloSharding can't express. A non-splat constant gets its
// own message, since its literal would need permuting, which this pass doesn't
// do.
bool checkTiling(Operation *op, const KernelReading &reading,
                 ArrayRef<IndexedTensorShardingPerValueAttr> shardings) {
  if (llvm::none_of(shardings, [&](IndexedTensorShardingPerValueAttr perValue) {
        return hasInterleavedTensor(reading, perValue);
      }))
    return true;
  auto constant = dyn_cast<stablehlo::ConstantOp>(op);
  if (constant && !constant.getValue().isSplat())
    op->emitError() << "this constant's literal would have to be permuted to "
                       "tile it with a device-local factor major to a "
                       "physical one; the per-device lowering doesn't "
                       "reorder constants";
  else
    (void)emitInterleavedLayoutError(op);
  return false;
}

// Whether the operands of `op` that are the kernel's block arguments, and the
// results of `op` that the kernel yields, have the sharding the kernel declares
// for them. `opAssignment` is `op`'s own assignment.
bool agreesWithKernel(Operation *op, const TermAssignment &opAssignment,
                      const KernelPlan &plan) {
  DistributedKernelOp kernel = plan.kernel;
  Operation *yield = kernel.getBody().front().getTerminator();
  for (auto [operand, input] :
       llvm::zip_equal(op->getOperands(), opAssignment.inputs))
    if (auto argument = dyn_cast<BlockArgument>(operand))
      if (!sameTensorAssignment(
              input, plan.assignment.inputs[argument.getArgNumber()]))
        return false;
  for (auto [result, output] :
       llvm::zip_equal(op->getResults(), opAssignment.outputs))
    for (OpOperand &use : result.getUses())
      if (use.getOwner() == yield &&
          !sameTensorAssignment(
              output, plan.assignment.outputs[use.getOperandNumber()]))
        return false;
  return true;
}

// Reads a kernel's assignment and, if it holds one, its base-case operator.
// Reports an error and returns false for anything the per-device lowering
// can't lower.
bool readKernel(DistributedKernelOp kernel, Readings &readings) {
  if (!checkRankedTensors(kernel))
    return false;
  FailureOr<KernelReading> reading = meshFromKernel(kernel);
  if (failed(reading))
    return false;
  bool ok =
      checkTiling(kernel, *reading,
                  {kernel.getArgumentShardings(), kernel.getOutputShardings()});
  // RefinePartitioningSlots annotates ops nested in the body's regions too.
  kernel.getBody().walk([&](Operation *op) {
    SmallVector<IndexedTensorShardingPerValueAttr> shardings;
    for (StringRef name :
         {"distributed.argument_shardings", "distributed.output_shardings"})
      if (auto attr =
              op->getAttrOfType<IndexedTensorShardingPerValueAttr>(name))
        shardings.push_back(attr);
    ok &= checkTiling(op, *reading, shardings);
  });
  if (!ok)
    return false;

  FailureOr<TermAssignment> assignment = assignmentFromIR(kernel, *reading);
  if (failed(assignment))
    return false;
  KernelPlan plan{kernel, std::move(*reading), std::move(*assignment)};

  // A base case is lowered only when its operator is the kernel's sole body op,
  // since this pass doesn't split kernels.
  Block &body = kernel.getBody().front();
  for (Operation &op : body.without_terminator()) {
    const GrammarKindEntry *entry = getBaseCaseEntry(&op);
    if (!entry)
      continue;
    if (!llvm::hasSingleElement(body.without_terminator())) {
      op.emitError() << "a registered base-case operator must be alone in its "
                        "kernel; the per-device lowering doesn't split "
                        "kernels";
      return false;
    }
    FailureOr<TermAssignment> opAssignment =
        assignmentFromIR(&op, plan.reading);
    if (failed(opAssignment))
      return false;
    if (entry->admits && !entry->admits(&op, *opAssignment)) {
      op.emitError() << "the base case of this operator doesn't admit its "
                        "assignment, for instance a transformed dimension "
                        "held by a mesh digit; the search must make it local";
      return false;
    }
    // The base case builds at the operator's own assignment, while the kernel's
    // operands and results take their per-device types from the kernel's. The
    // two must agree.
    if (!agreesWithKernel(&op, *opAssignment, plan)) {
      op.emitError() << "the sharding of this operator differs from its "
                        "kernel's at the kernel's arguments or results";
      return false;
    }
    plan.baseCaseOp = &op;
    plan.baseCase = entry;
    plan.baseCaseAssignment = std::move(*opAssignment);
  }
  readings.push_back(std::move(plan));
  return true;
}

// Whether `group` has a physical factor of extent above 1. Device-local factors
// don't count, since the kernel producing the operand has already reduced them.
bool hasPhysicalFactor(Value group) {
  FailureOr<SmallVector<TypedValue<axis::AxisFactorType>>> factors =
      axis::getProductProvenanceFactors(
          cast<TypedValue<axis::FactorGroupType>>(group));
  assert(succeeded(factors) && "a reduction group is an axis.product");
  return llvm::any_of(*factors, isPhysicalFactor);
}

// The body of the one reduction group of `collective` that reduces over
// physical digits, which the rebuilt collective carries. Reports an error on
// `collective` and returns null if there are several such groups or the body
// isn't one that stablehlo::classifyReduceBlockKind recognizes.
Region *getCarriedReductionBody(DistributedCollectiveOp collective) {
  Region *carried = nullptr;
  for (auto [group, body] : llvm::zip_equal(collective.getReductionGroups(),
                                            collective.getReductionBodies())) {
    if (!hasPhysicalFactor(group))
      continue;
    if (carried) {
      collective.emitError() << "the per-device lowering carries one "
                                "reduction group per collective";
      return nullptr;
    }
    carried = &body;
  }
  assert(carried && "a reduced digit comes from a physical reduction group");
  if (stablehlo::classifyReduceBlockKind(carried->front()) ==
      stablehlo::ReduceOpKind::Unknown) {
    collective.emitError()
        << "the reduction body of this collective isn't a known associative "
           "reduction, so the per-device lowering can't carry it";
    return nullptr;
  }
  return carried;
}

bool readCollective(DistributedCollectiveOp collective, Readings &readings) {
  FailureOr<CollectiveLayouts> layouts = collectiveLayouts(collective);
  if (failed(layouts))
    return false;
  // A reduction over device-local factors alone leaves no digit to carry.
  Region *reductionBody = nullptr;
  if (!layouts->reducedDigits.empty()) {
    reductionBody = getCarriedReductionBody(collective);
    if (!reductionBody)
      return false;
  }
  readings.push_back(
      CollectivePlan{collective, std::move(*layouts), reductionBody});
  return true;
}

// Reads what a cast, anchor or call declares for its tensors: the factors
// must be readable, and each dimension must be tiled as one block, as the
// lowering retypes a tensor by its physical factors only.
bool readAnchor(PartitioningAnchorOpInterface anchor, Readings &readings) {
  Operation *op = anchor;
  if (!checkRankedTensors(op))
    return false;
  bool ok = true;
  // The physical extents of each dimension of the tensor `binding` describes.
  auto read = [&](FailureOr<Binding> binding) {
    assert(succeeded(binding) &&
           "an anchor op declares a binding for its tensor");
    FailureOr<SmallVector<SlotFactors>> factors = resolveBinding(*binding);
    if (failed(factors) || hasInterleavedDimension(*factors)) {
      if (succeeded(factors))
        (void)emitInterleavedLayoutError(op);
      ok = false;
      return SmallVector<int64_t>();
    }
    return physicalExtents(*factors);
  };
  AnchorPlan plan{anchor, {}, {}};
  for (OpOperand &operand : op->getOpOperands())
    plan.operandExtents.push_back(
        isa<RankedTensorType>(operand.get().getType())
            ? read(anchor.getBindingInfoForOperand(operand))
            : SmallVector<int64_t>());
  for (OpResult result : op->getResults())
    plan.resultExtents.push_back(read(anchor.getBindingInfoForResult(result)));
  if (!ok)
    return false;
  readings.push_back(std::move(plan));
  return true;
}

bool readModule(ModuleOp module, Readings &readings) {
  bool ok = true;
  module.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (auto kernel = dyn_cast<DistributedKernelOp>(op)) {
      ok &= readKernel(kernel, readings);
      return WalkResult::skip();
    }
    if (auto collective = dyn_cast<DistributedCollectiveOp>(op))
      ok &= readCollective(collective, readings);
    else if (isa<DistributedCastGlobalToLocalOp, DistributedCastLocalToGlobalOp,
                 AnchorPartitioningOp, DistributedCallOp>(op))
      ok &= readAnchor(cast<PartitioningAnchorOpInterface>(op), readings);
    return WalkResult::advance();
  });
  return ok;
}

//===----------------------------------------------------------------------===//
// Phase 1: rewriting
//===----------------------------------------------------------------------===//

// Rewrites, in program order, the ops that phase 0 read. A producer comes
// before its consumers, so when an op is rewritten every tensor it takes is
// already at its per-device type, and it retypes only the values it defines.
class ModuleRewriter {
public:
  ModuleRewriter(const ShardyKernelLoweringOptions &shardyOptions)
      : shardyOptions(shardyOptions) {}

  bool rewrite(const Readings &readings) {
    bool ok = true;
    for (const PlannedOp &planned : readings) {
      if (auto *kernel = std::get_if<KernelPlan>(&planned))
        ok &= rewriteKernel(*kernel);
      else if (auto *collective = std::get_if<CollectivePlan>(&planned))
        ok &= rewriteCollective(*collective);
      else
        rewriteAnchor(std::get<AnchorPlan>(planned));
    }
    return ok;
  }

private:
  const ShardyKernelLoweringOptions &shardyOptions;

  // Narrows each partitioning axes operand of `op` to its physical factors,
  // since a device's tensor is divided by those alone.
  void keepPhysicalFactors(Operation *op, MutableOperandRange axes) {
    OpBuilder builder(op);
    SmallVector<Value> physical;
    for (Value group : OperandRange(axes))
      physical.push_back(physicalOnlyGroup(builder, op->getLoc(), group));
    axes.assign(physical);
  }

  void rewriteAnchor(const AnchorPlan &plan) {
    Operation *op = plan.anchor;
    if (auto toLocal = dyn_cast<DistributedCastGlobalToLocalOp>(op)) {
      keepPhysicalFactors(op, toLocal.getPartitioningAxesMutable());
      toLocal.getOutput().setType(
          perDeviceType(cast<RankedTensorType>(toLocal.getInput().getType()),
                        plan.operandExtents[0]));
    } else if (auto toGlobal = dyn_cast<DistributedCastLocalToGlobalOp>(op)) {
      keepPhysicalFactors(op, toGlobal.getPartitioningAxesMutable());
    } else if (auto anchorOp = dyn_cast<AnchorPartitioningOp>(op)) {
      keepPhysicalFactors(op, anchorOp.getPartitioningAxesMutable());
      anchorOp.getOutput().setType(anchorOp.getInput().getType());
    } else {
      rewriteCall(cast<DistributedCallOp>(op), plan.resultExtents);
    }
  }

  // A call's results are the callee's global results divided over the call's
  // physical factors.
  void rewriteCall(DistributedCallOp call,
                   ArrayRef<SmallVector<int64_t>> resultExtents) {
    auto callee = SymbolTable::lookupNearestSymbolFrom<DistributedFunctionOp>(
        call, call.getCalleeAttr());
    assert(callee && "a call names a distributed function");
    for (auto [index, result] : llvm::enumerate(call.getResults()))
      result.setType(perDeviceType(
          cast<RankedTensorType>(callee.getFunctionType().getResult(index)),
          resultExtents[index]));
    keepPhysicalFactors(call, call.getPartitioningAxesMutable());
  }

  // Replaces every slot by an empty product at module scope. The slot count
  // stays, so the sharding attributes' indices remain valid, and a kernel with
  // no partitioning is what the rest of the pipeline treats as local.
  void emptyKernelSlots(DistributedKernelOp kernel) {
    OpBuilder builder(kernel);
    axis::IsolatedScopeGuard isolatedScope(builder);
    Value empty = axis::viewFactorsAsProduct(
        SmallVector<TypedValue<axis::AxisFactorType>>(), builder,
        kernel.getLoc());
    SmallVector<Value> slots(kernel.getPartitioningAxes().size(), empty);
    kernel.getPartitioningAxesMutable().assign(slots);
  }

  // Lowers the one registered operator of the kernel through its base case,
  // at the kernel's per-device types.
  bool lowerBaseCase(DistributedKernelOp kernel, const KernelPlan &plan) {
    Block &body = kernel.getBody().front();
    for (auto [argument, operand] :
         llvm::zip_equal(body.getArguments(), kernel.getArguments()))
      argument.setType(operand.getType());
    Operation *op = plan.baseCaseOp;
    Operation *previous = op->getPrevNode();
    OpBuilder builder(op);
    PhysicalMeshOp mesh = getAssignmentMesh(op, plan.baseCaseAssignment);
    LoweringContext context{
        builder, op->getLoc(),
        decodeDeviceCoordinates(builder, op->getLoc(),
                                plan.baseCaseAssignment.mesh.digits,
                                getPhysicalAxes(mesh))};
    FailureOr<SmallVector<Value>> outputs = plan.baseCase->lower(
        context, op, plan.baseCaseAssignment, op->getOperands());
    if (failed(outputs)) {
      // `lower` has reported its error. Erase the ops it and the coordinate
      // decoding built, leaving `op` in place.
      while (op->getPrevNode() != previous)
        op->getPrevNode()->erase();
      return false;
    }
    for (auto [result, output] : llvm::zip_equal(op->getResults(), *outputs))
      result.replaceAllUsesWith(output);
    op->erase();
    return true;
  }

  bool rewriteKernel(const KernelPlan &plan) {
    DistributedKernelOp kernel = plan.kernel;
    for (auto [result, output] :
         llvm::zip_equal(kernel.getResults(), plan.assignment.outputs))
      result.setType(getLocalType(
          output, cast<RankedTensorType>(result.getType()).getElementType()));
    bool lowered =
        plan.baseCaseOp
            ? lowerBaseCase(kernel, plan)
            : succeeded(lowerKernelBodyThroughShardy(kernel, shardyOptions));
    if (!lowered)
      return false;
    emptyKernelSlots(kernel);

    // The lowered body's arguments and yields must have the per-device types of
    // the kernel's operands and results. The verifier checks them against the
    // body's global types through all of the kernel's factors, not only the
    // physical ones, so a producer that leaves an operand at another type can
    // pass verification and only fail here.
    Block &body = kernel.getBody().front();
    for (auto [argument, operand] :
         llvm::zip_equal(body.getArguments(), kernel.getArguments()))
      if (argument.getType() != operand.getType()) {
        kernel.emitError() << "this kernel's operand of type "
                           << operand.getType()
                           << " doesn't match the per-device type "
                           << argument.getType()
                           << " of its lowered body's argument";
        return false;
      }
    for (auto [yielded, result] : llvm::zip_equal(
             body.getTerminator()->getOperands(), kernel.getResults()))
      if (yielded.getType() != result.getType()) {
        kernel.emitError() << "this kernel's result of type "
                           << result.getType() << " doesn't match the type "
                           << yielded.getType() << " its lowered body yields";
        return false;
      }
    return true;
  }

  // Replaces the collective with a relayout that moves its input layout to its
  // output layout and reduces over its reduced digits, or with its input when
  // neither is needed. A reduction over device-local factors alone has no
  // digits here, since the kernel producing the operand already reduced them.
  bool rewriteCollective(const CollectivePlan &plan) {
    DistributedCollectiveOp collective = plan.collective;
    const CollectiveLayouts &layouts = plan.layouts;
    auto await =
        cast<DistributedAwait>(*collective.getAsyncHandle().user_begin());
    Value input = collective.getInputObject();
    Value moved = input;
    if (!sameTensorAssignment(layouts.input, layouts.output) ||
        !layouts.reducedDigits.empty()) {
      Type elementType =
          cast<RankedTensorType>(input.getType()).getElementType();
      assert(input.getType() == getLocalType(layouts.input, elementType) &&
             "the collective's input is already at its per-device type");
      auto mesh = *resolveSymbolOpFromAttr<PhysicalMeshOp>(collective,
                                                           layouts.mesh.symbol);
      OpBuilder builder(collective);
      std::optional<RelayoutReduction> reduction;
      if (!layouts.reducedDigits.empty())
        reduction.emplace(layouts.reducedDigits, *plan.reductionBody);
      FailureOr<Value> relaid = buildRelayoutCollective(
          builder, collective.getLoc(), mesh, layouts.mesh, layouts.input,
          layouts.output, input, getLocalType(layouts.output, elementType),
          reduction);
      if (failed(relaid))
        return false;
      moved = *relaid;
    }
    await.getValue().replaceAllUsesWith(moved);

    llvm::SetVector<Operation *> axisOps;
    for (Value operand : collective->getOperands())
      if (Operation *definition = operand.getDefiningOp())
        axisOps.insert(definition);
    await->erase();
    collective->erase();
    eraseUnusedAxisOps(axisOps.getArrayRef());
    return true;
  }
};

struct PerDeviceLoweringPass
    : public impl::PerDeviceLoweringPassBase<PerDeviceLoweringPass> {
  using PerDeviceLoweringPassBase::PerDeviceLoweringPassBase;

  void runOnOperation() override {
    // Read everything first: a collective's layouts come from the casts around
    // it, which the rewrite retypes.
    Readings readings;
    if (!readModule(getOperation(), readings))
      return signalPassFailure();

    ShardyKernelLoweringOptions shardyOptions;
    shardyOptions.verifyShardyLowering = verifyShardyLowering;
    shardyOptions.dumpShardyModules = dumpShardyModules;
    shardyOptions.dumpLoweredModules = dumpLoweredModules;
    if (!ModuleRewriter(shardyOptions).rewrite(readings))
      signalPassFailure();
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
