#include "mlir/Support/DebugStringHelper.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringExtras.h"

#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Transforms/RegionUtils.h"
#include "stablehlo/dialect/StablehloOps.h"

#include <deque>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <variant>
#include <vector>

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/ChunkAttribute.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/ChunkAxis.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/CostCache.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/LocalTile.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweredCommunication.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/NormalizedCollective.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/TermLowering.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ChunkClasses.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ChunkExpansion.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ChunkItems.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"
#include "src/enzyme_ad/jax/Passes/Distributed/PerDeviceLowering.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ShardyKernelLowering.h"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_PERDEVICELOWERINGPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

using Kind = SlotFactor::Kind;

//===----------------------------------------------------------------------===//
// Layout helpers
//===----------------------------------------------------------------------===//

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

} // namespace

DistributedKernelOp buildLocalKernel(OpBuilder &builder, Location loc,
                                     ValueRange operands, TypeRange resultTypes,
                                     Attribute tag) {
  MLIRContext *context = builder.getContext();
  auto emptyShardings = [&](TypeRange types) {
    return IndexedTensorShardingPerValueAttr::get(
        context, llvm::map_to_vector(types, [&](Type type) {
          return buildEmptyShardingForType(context, type);
        }));
  };
  auto kernel = builder.create<DistributedKernelOp>(
      loc, resultTypes, operands, ValueRange(),
      emptyShardings(operands.getTypes()), emptyShardings(resultTypes));
  if (tag)
    kernel->setAttr(kDerivationTermAttrName, tag);
  Block *body = new Block();
  kernel.getBody().push_back(body);
  for (Value operand : operands)
    body->addArgument(operand.getType(), loc);
  return kernel;
}

const GrammarKindEntry *getRegisteredBaseCase(Operation *op) {
  std::optional<GrammarDescription> description = recognizeRegistered(op);
  if (!description)
    return nullptr;
  return getGrammarRegistry(op->getContext())
      .lookup(description->kind.getValue());
}

namespace {

//===----------------------------------------------------------------------===//
// Phase 0: reading
//===----------------------------------------------------------------------===//

// A body op that a base case lowers in place of Shardy, with the assignment it
// lowers at. In a term kernel, also a transpose of the term's glue, which has
// no base case (null `entry`) and is emitted on the local tile directly.
struct RewrittenOp {
  Operation *op;
  const GrammarKindEntry *entry;
  TermAssignment assignment;
};

// What phase 0 reads of one kernel.
struct KernelPlan {
  DistributedKernelOp kernel;
  KernelReading reading;
  TermAssignment assignment;
  // The body ops whose base case lowers them, in program order. The rest of the
  // body goes through Shardy. In a term kernel, every body op.
  std::vector<RewrittenOp> rewritten;
  // Whether the kernel is a term kernel (isTermKernel), lowered without Shardy.
  bool isTermKernel = false;
  // The kernel's chunk item, verified, when it is an item of a chunk run.
  std::optional<ChunkItem> chunk;
};

// What phase 0 reads of one cast, anchor or call: for each tensor operand and
// result, the physical extent of each dimension, which the lowering divides the
// tensor by (empty for an operand that is not a tensor).
struct AnchorPlan {
  PartitioningAnchorOpInterface anchor;
  SmallVector<SmallVector<int64_t>> operandExtents;
  SmallVector<SmallVector<int64_t>> resultExtents;
  // For an entry boundary cast with a strided layout: the factors of each
  // dimension of its global tensor, which phase 1 re-lays out. Empty otherwise.
  SmallVector<SlotFactors> boundaryView;
  // For a strided exit cast: the epilogue that the export hoists after it.
  std::optional<HoistableEpilogue> epilogue;
};

// What phase 0 reads of one edge collective.
struct CollectivePlan {
  DistributedCollectiveOp collective;
  CollectiveLayouts layouts;
  // The body of the one reduction group over physical digits, which the
  // rebuilt collective carries. Null when no physical digit is reduced.
  Region *reductionBody = nullptr;
  // The chunk item its Await carries, verified, when the edge is an item of a
  // chunk run.
  std::optional<ChunkItem> chunk;
};

// One op phase 0 read: a kernel, an edge collective, or a cast, anchor or call.
using PlannedOp = std::variant<KernelPlan, CollectivePlan, AnchorPlan>;

// Everything the rewrite needs, in program order and read before any op
// changes.
using Readings = std::vector<PlannedOp>;

} // namespace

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

namespace {

//===----------------------------------------------------------------------===//
// Classifying body ops
//===----------------------------------------------------------------------===//
//
// A tensor is strided when a dimension lists a device-local digit major to a
// mesh digit, so a device's elements are not one contiguous block of that
// dimension. Shardy tiles every dimension as contiguous blocks over its
// physical factors, which is also how a device's tile is laid out in natural
// local order.
//
// An op is relabel-invariant when, in its sharding rule:
// - no dimension that holds a mesh digit maps to several factors;
// - every factor that maps to a dimension holding a mesh digit is pass-through
//   or a reduction (not need-replication or permutation, which would need index
//   offsets or halo exchange);
// - each such factor has the same ordered slot list on every dimension it maps
//   to.
// An optimization barrier has no sharding rule. It passes each value through,
// so it is relabel-invariant when each result lists its operand's slots.
//
// Shardy's lowering of a relabel-invariant op on the contiguous view computes
// the device's tile of the strided op, so such an op is left to Shardy. Any
// other strided op is lowered by its base case, or rejected.
//
// Whether the op is relabel-invariant or rewritten, each value must be declared
// with the same slot lists by its producer and by each consumer (including the
// kernel's results) whenever either declaration is strided, so that both sides
// enumerate a device's elements in the same order. This also holds across a
// kernel boundary to or from a cast, anchor or call (see checkEdgeLayouts).

constexpr StringLiteral kArgumentShardings = "distributed.argument_shardings";
constexpr StringLiteral kOutputShardings = "distributed.output_shardings";

// The per-value shardings an op declares under one attribute, with the factors
// of each dimension of each, resolved once.
struct DeclaredShardings {
  ArrayRef<IndexedTensorShardingAttr> shardings;
  SmallVector<SmallVector<SlotFactors>> factors;

  bool isStrided() const {
    return llvm::any_of(factors, [](ArrayRef<SlotFactors> dimensions) {
      return hasInterleavedDimension(dimensions);
    });
  }

  bool holdsDigit() const {
    return llvm::any_of(factors, [](ArrayRef<SlotFactors> dimensions) {
      return llvm::any_of(dimensions, distributed::holdsDigit);
    });
  }
};

DeclaredShardings
readDeclaredShardings(IndexedTensorShardingPerValueAttr attribute,
                      const KernelReading &reading) {
  DeclaredShardings declared;
  if (!attribute)
    return declared;
  declared.shardings = attribute.getShardings();
  for (IndexedTensorShardingAttr sharding : declared.shardings)
    declared.factors.push_back(getShardingFactors(reading, sharding));
  return declared;
}

// What an op declares for its operands and results.
struct OpShardings {
  DeclaredShardings operands;
  DeclaredShardings results;

  bool isStrided() const { return operands.isStrided() || results.isStrided(); }
  bool holdsDigit() const {
    return operands.holdsDigit() || results.holdsDigit();
  }
};

// What a kernel's body ops, and the kernel itself, declare, each resolved once
// however many consumers read it.
class DeclarationCache {
public:
  DeclarationCache(DistributedKernelOp kernel, const KernelReading &reading)
      : kernel(kernel), reading(reading),
        kernelArguments(
            readDeclaredShardings(kernel.getArgumentShardings(), reading)),
        kernelResults(
            readDeclaredShardings(kernel.getOutputShardings(), reading)) {}

  const KernelReading &getReading() const { return reading; }
  DistributedKernelOp getKernel() const { return kernel; }
  const DeclaredShardings &getKernelResults() const { return kernelResults; }

  // What a body op declares.
  const OpShardings &get(Operation *op) {
    std::unique_ptr<OpShardings> &entry = byOp[op];
    if (!entry)
      entry = std::make_unique<OpShardings>(
          OpShardings{readDeclaredShardings(
                          op->getAttrOfType<IndexedTensorShardingPerValueAttr>(
                              kArgumentShardings),
                          reading),
                      readDeclaredShardings(
                          op->getAttrOfType<IndexedTensorShardingPerValueAttr>(
                              kOutputShardings),
                          reading)});
    return *entry;
  }

  // The sharding, and its factors, that the producer of `value` declares for
  // it: a body op's output sharding, or the kernel's argument sharding for a
  // block argument. Null sharding when the producer declares none.
  std::pair<IndexedTensorShardingAttr, ArrayRef<SlotFactors>>
  getProducerDeclaration(Value value) {
    if (auto argument = dyn_cast<BlockArgument>(value)) {
      if (argument.getOwner() != &kernel.getBody().front())
        return {};
      unsigned index = argument.getArgNumber();
      return {kernelArguments.shardings[index], kernelArguments.factors[index]};
    }
    auto result = cast<OpResult>(value);
    const DeclaredShardings &results = get(result.getOwner()).results;
    if (results.shardings.empty())
      return {};
    assert(result.getResultNumber() < results.shardings.size() &&
           "an op declares a sharding for each result");
    return {results.shardings[result.getResultNumber()],
            results.factors[result.getResultNumber()]};
  }

private:
  DistributedKernelOp kernel;
  const KernelReading &reading;
  DeclaredShardings kernelArguments;
  DeclaredShardings kernelResults;
  // Boxed so that a reference stays valid as the map grows.
  DenseMap<Operation *, std::unique_ptr<OpShardings>> byOp;
};

// Whether `value`, which a consumer declares with `declared` (its factors are
// `declaredFactors`), is declared the same way by its producer, or neither
// declaration is strided.
bool linesUpWithProducer(Value value, IndexedTensorShardingAttr declared,
                         ArrayRef<SlotFactors> declaredFactors,
                         DeclarationCache &cache) {
  auto [produced, producedFactors] = cache.getProducerDeclaration(value);
  if (!produced || produced.getDimPartitioningAxes().equals(
                       declared.getDimPartitioningAxes()))
    return true;
  return !hasInterleavedDimension(declaredFactors) &&
         !hasInterleavedDimension(producedFactors);
}

// Reports an error on `op` and returns false if an operand of it is declared
// differently than by its producer, with either declaration strided.
bool checkOperandsLineUp(Operation *op, const OpShardings &shardings,
                         DeclarationCache &cache) {
  if (shardings.operands.shardings.empty())
    return true;
  assert(shardings.operands.shardings.size() == op->getNumOperands() &&
         "a body op declares a sharding for each operand");
  for (auto [index, operand] : llvm::enumerate(op->getOperands())) {
    if (!linesUpWithProducer(operand, shardings.operands.shardings[index],
                             shardings.operands.factors[index], cache)) {
      op->emitError() << "operand " << index
                      << " of this operator declares a different partitioning "
                         "than its producer, so one device's tiles don't line "
                         "up";
      return false;
    }
  }
  return true;
}

// Reports an error on the kernel's terminator and returns false if a value it
// yields is declared differently than the kernel's result, with either
// declaration strided.
bool checkYieldLinesUp(DistributedYieldOp yield, DeclarationCache &cache) {
  const DeclaredShardings &results = cache.getKernelResults();
  for (auto [index, value] : llvm::enumerate(yield.getReturns())) {
    if (!linesUpWithProducer(value, results.shardings[index],
                             results.factors[index], cache)) {
      yield.emitError() << "value " << index
                        << " yielded by this kernel is declared with a "
                           "different partitioning than the kernel's result, "
                           "so one device's tiles don't line up";
      return false;
    }
  }
  return true;
}

// Reports an error on `use`'s owner and returns false if the value `use` reads
// is declared differently by the cast, anchor, call or kernel that produces
// it, with either declaration strided. The two declare their tensor by
// bindings of axes, so they are compared as layouts. Edges through a
// collective are left to its own layouts.
bool checkEdgeLayouts(OpOperand &use) {
  Value value = use.get();
  auto type = dyn_cast<RankedTensorType>(value.getType());
  auto producer =
      dyn_cast_or_null<PartitioningAnchorOpInterface>(value.getDefiningOp());
  auto consumer = dyn_cast<PartitioningAnchorOpInterface>(use.getOwner());
  if (!type || !producer || !consumer)
    return true;
  FailureOr<Binding> produced =
      producer.getBindingInfoForResult(cast<OpResult>(value));
  FailureOr<Binding> consumed = consumer.getBindingInfoForOperand(use);
  assert(succeeded(produced) && succeeded(consumed) &&
         "an anchor op declares a binding for its tensor");
  FailureOr<SmallVector<SlotFactors>> producedFactors =
      resolveBinding(*produced);
  FailureOr<SmallVector<SlotFactors>> consumedFactors =
      resolveBinding(*consumed);
  if (failed(producedFactors) || failed(consumedFactors))
    return false;
  if (!hasInterleavedDimension(*producedFactors) &&
      !hasInterleavedDimension(*consumedFactors))
    return true;
  FailureOr<bool> same =
      haveSameLayout(use.getOwner(), *producedFactors, *consumedFactors, type);
  if (failed(same))
    return false;
  if (!*same)
    use.getOwner()->emitError()
        << "operand " << use.getOperandNumber()
        << " of this operator is declared with a different partitioning than "
           "its producer declares, so one device's tiles don't line up";
  return *same;
}

// A dimension of one of an op's tensors, that a factor of its sharding rule
// maps to.
struct FactorDimension {
  IndexedTensorShardingAttr sharding;
  int64_t dimension;
  bool holdsDigit;

  ArrayRef<int64_t> getSlots() const {
    return sharding.getDimPartitioningAxes()[dimension].asArrayRef();
  }
};

// Calls `visit(mapping, sharding, factors)` for each operand and result of the
// rule, with the sharding the op declares for it and that sharding's factors.
template <typename Visit>
void forEachMappedTensor(sdy::OpShardingRuleAttr rule,
                         const OpShardings &shardings, Visit visit) {
  assert(shardings.operands.shardings.size() == rule.getNumOperands() &&
         shardings.results.shardings.size() == rule.getNumResults() &&
         "a body op declares a sharding for each operand and result");
  for (auto [index, sharding] : llvm::enumerate(shardings.operands.shardings))
    visit(rule.getOperandMapping(index), sharding,
          shardings.operands.factors[index]);
  for (auto [index, sharding] : llvm::enumerate(shardings.results.shardings))
    visit(rule.getResultMapping(index), sharding,
          shardings.results.factors[index]);
}

// The dimensions that `factor` maps to across `op`'s operands and results.
SmallVector<FactorDimension> getFactorDimensions(sdy::OpShardingRuleAttr rule,
                                                 int64_t factor,
                                                 const OpShardings &shardings) {
  SmallVector<FactorDimension> dimensions;
  forEachMappedTensor(
      rule, shardings,
      [&](sdy::TensorMappingAttr mapping, IndexedTensorShardingAttr sharding,
          ArrayRef<SlotFactors> factors) {
        assert(mapping.getRank() == factors.size() &&
               "a sharding declares each dimension of its tensor");
        for (auto [dimension, dimMapping] :
             llvm::enumerate(mapping.getDimMappings()))
          if (llvm::is_contained(dimMapping.getFactorIndices(), factor))
            dimensions.push_back(
                {sharding, (int64_t)dimension, holdsDigit(factors[dimension])});
      });
  return dimensions;
}

// Reports an error on `op` and returns false if a dimension of it that maps to
// several factors of its sharding rule holds a mesh digit.
bool checkSingleFactorDimensions(Operation *op, sdy::OpShardingRuleAttr rule,
                                 const OpShardings &shardings) {
  bool ok = true;
  forEachMappedTensor(
      rule, shardings,
      [&](sdy::TensorMappingAttr mapping, IndexedTensorShardingAttr,
          ArrayRef<SlotFactors> factors) {
        for (auto [dimension, dimMapping] :
             llvm::enumerate(mapping.getDimMappings()))
          if (ok && dimMapping.getFactorIndices().size() > 1 &&
              holdsDigit(factors[dimension])) {
            op->emitError()
                << "this operator's dimension " << dimension
                << " maps to several factors of its sharding rule and holds a "
                   "mesh digit; the per-device lowering has no base case for "
                   "it";
            ok = false;
          }
      });
  return ok;
}

// Reports an error on `barrier` and returns false if a result of it declares a
// different partitioning than its operand of the same position. Each such pair
// acts as one pass-through factor per dimension (see the section comment).
bool checkBarrierRelabelInvariant(stablehlo::OptimizationBarrierOp barrier,
                                  const OpShardings &shardings) {
  for (auto [index, operand, result] : llvm::enumerate(
           shardings.operands.shardings, shardings.results.shardings))
    if (operand.getDimPartitioningAxes() != result.getDimPartitioningAxes()) {
      barrier.emitError() << "result " << index
                          << " of this barrier declares a different "
                             "partitioning than its operand, so one device's "
                             "tiles don't line up";
      return false;
    }
  return true;
}

// Reports an error on `op` and returns false unless Shardy's lowering of the
// strided `op` gives each device its tile of it (see the section comment).
bool checkRelabelInvariant(Operation *op, const OpShardings &shardings) {
  if (auto barrier = dyn_cast<stablehlo::OptimizationBarrierOp>(op))
    return checkBarrierRelabelInvariant(barrier, shardings);
  sdy::OpShardingRuleAttr rule = getOrSynthesizeOpShardingRule(op).rule;
  if (!rule) {
    op->emitError() << "the per-device lowering has no sharding rule for this "
                       "operator, so it can't tell whether its tiles line up";
    return false;
  }
  if (!checkSingleFactorDimensions(op, rule, shardings))
    return false;

  for (int64_t factor = 0; factor < rule.getNumFactors(); ++factor) {
    SmallVector<FactorDimension> dimensions =
        getFactorDimensions(rule, factor, shardings);
    const auto *held = llvm::find_if(
        dimensions, [](const FactorDimension &d) { return d.holdsDigit; });
    if (held == dimensions.end())
      continue;
    if (!rule.isPassThroughFactor(factor) && !rule.isReductionFactor(factor)) {
      op->emitError() << "this operator's dimension " << held->dimension
                      << " is position-dependent and holds a mesh digit; the "
                         "per-device lowering has no base case for it";
      return false;
    }
    for (const FactorDimension &dimension : dimensions)
      if (dimension.getSlots() != held->getSlots()) {
        op->emitError()
            << "dimensions of this operator that its sharding rule maps to "
               "one factor declare different partitionings, so one device's "
               "tiles don't line up";
        return false;
      }
  }
  return true;
}

// The assignment `op`'s shardings declare. Reports an error and fails if it
// can't be read or `entry`, when there is one, doesn't admit it.
FailureOr<TermAssignment> readAdmittedAssignment(Operation *op,
                                                 const GrammarKindEntry *entry,
                                                 const KernelPlan &plan) {
  // The attributes come from an earlier pass, but IR written by hand may lack
  // them. Phase 1 and assignmentFromIR rely on both being present.
  for (StringRef name : {kArgumentShardings, kOutputShardings})
    if (!op->getAttrOfType<IndexedTensorShardingPerValueAttr>(name)) {
      op->emitError() << "this operator is lowered by its base case, which "
                         "needs its "
                      << name << " attribute";
      return failure();
    }
  FailureOr<TermAssignment> assignment = assignmentFromIR(op, plan.reading);
  if (failed(assignment))
    return failure();
  if (entry && failed(checkBaseCaseAdmits(*entry, op, *assignment)))
    return failure();
  return assignment;
}

// The slots that `op`'s sharding attribute `name` declares unreduced, tensor
// by tensor. readAdmittedAssignment has checked that the attribute is present.
SmallVector<int64_t> getUnreducedSlots(Operation *op, StringRef name) {
  SmallVector<int64_t> slots;
  for (IndexedTensorShardingAttr sharding :
       op->getAttrOfType<IndexedTensorShardingPerValueAttr>(name)
           .getShardings())
    llvm::append_range(slots, sharding.getUnreducedAxes().asArrayRef());
  return slots;
}

// Records `op` as lowered by `entry`, at the assignment its shardings declare.
// Reports an error and returns false if the entry doesn't admit the
// assignment, or a result declares an unreduced axis that no operand declares
// (or, for an entry that creates partials, that the op doesn't reduce over).
//
// Outside a term kernel, the manual computation around the base case declares
// the op's unreduced axes (wrapInManualComputation), so a base case may carry a
// partial value through to its consumers, as an op Shardy lowers does. Like
// Shardy, the lowering trusts these declarations: carrying a partial through is
// right only for an op linear in that operand. Most base cases can't create a
// partial: that needs every device but one along the axis to contribute zero,
// a mask their `lower` doesn't build. An entry with createsPartials builds it
// for the axes it reduces over a mesh digit of (getReducedSlots); a
// device-local digit has no other device to sum with.
bool recordRewritten(Operation *op, const GrammarKindEntry *entry,
                     KernelPlan &plan) {
  FailureOr<TermAssignment> assignment =
      readAdmittedAssignment(op, entry, plan);
  if (failed(assignment))
    return false;
  SmallVector<int64_t> carried = getUnreducedSlots(op, kArgumentShardings);
  if (entry && entry->createsPartials)
    llvm::append_range(carried, getReducedSlots(op, plan.reading.slots));
  for (int64_t slot : getUnreducedSlots(op, kOutputShardings))
    if (!llvm::is_contained(carried, slot)) {
      if (entry && entry->createsPartials)
        op->emitError() << "this operator is lowered by its base case, which "
                           "creates a partial value only over the axes it "
                           "reduces over on the mesh: a result is unreduced "
                           "over axis "
                        << slot
                        << ", which it doesn't reduce over on the mesh and no "
                           "operand carries";
      else
        op->emitError() << "this operator is lowered by its base case, which "
                           "can carry a partial value through but can't "
                           "create one: a result is unreduced over axis "
                        << slot << ", which no operand is";
      return false;
    }
  plan.rewritten.push_back({op, entry, std::move(*assignment)});
  return true;
}

// The dimensions of the first result that `shardings` lists as held by a mesh
// digit.
SmallVector<int64_t> getHeldResultDimensions(const OpShardings &shardings) {
  SmallVector<int64_t> dimensions;
  if (shardings.results.factors.empty())
    return dimensions;
  for (auto [dimension, factors] :
       llvm::enumerate(shardings.results.factors.front()))
    if (holdsDigit(factors))
      dimensions.push_back(dimension);
  return dimensions;
}

// The base case that lowers `op` in place of Shardy, or null when Shardy
// lowers it:
// - An ordinary registered kind (dft) lowers its op when it is strided or
//   directly in the kernel's body.
// - A lowering-only entry (reshape, non-splat constant, iota, dynamic_slice,
//   slice, gather, scatter) lowers an op that holds a mesh digit and either
//   has a partial result the entry must make or combine itself (one it
//   reduces over, for slice, gather and scatter; any, for the others) or
//   holds dimensions that the entry says Shardy doesn't lower correctly on
//   every mesh (selectsLoweringOnlyBaseCase). A gather or scatter that
//   reduces over a mesh digit communicates, so it is lowered only as its
//   kernel's term.
//   Shardy's own lowering of these ops checks no alignment (reshape), is right
//   only on meshes numbered row-major (constant, iota, a gather's mask and a
//   scatter's index shift and identity fill), keeps the global slice sizes
//   (dynamic_slice), or has no mask for a slice that reduces over a mesh digit
//   (slice).
//   ChunkClasses' kernelChunkRejection makes the same choice, so that pricing
//   a chunk matches its lowering.
const GrammarKindEntry *selectBaseCase(Operation *op,
                                       const OpShardings &shardings,
                                       const KernelReading &reading,
                                       bool topLevel) {
  if (const GrammarKindEntry *registered = getRegisteredBaseCase(op))
    return shardings.isStrided() || topLevel ? registered : nullptr;
  const GrammarKindEntry *entry =
      getGrammarRegistry(op->getContext()).lookupLoweringOnlyEntry(op);
  if (!entry || !shardings.holdsDigit())
    return nullptr;
  return selectsLoweringOnlyBaseCase(*entry, op, reading.slots,
                                     getHeldResultDimensions(shardings))
             ? entry
             : nullptr;
}

// Classifies one body op of `plan`'s kernel. Reports an error and returns false
// for an op the per-device lowering can't lower. Otherwise the op is either:
// - recorded for a base case (see selectBaseCase; a program-form term always
//   is). It must sit directly in the kernel's body, since the device
//   coordinates its code reads are hoisted only out of that block; or
// - left to Shardy, which a strided op may be only if it is relabel-invariant.
//   An op nested in a region with a base case is left to Shardy only if the
//   base case admits its assignment and reads no device coordinates on it:
//   on a contiguous assignment, GrammarKindEntry::retypeOnContiguous; on a
//   strided one, also GrammarKindEntry::relabelInvariant.
bool readBodyOp(Operation *op, KernelPlan &plan, DeclarationCache &cache) {
  const OpShardings &shardings = cache.get(op);
  if (!checkOperandsLineUp(op, shardings, cache))
    return false;
  bool strided = shardings.isStrided();
  bool topLevel = op->getBlock() == &plan.kernel.getBody().front();

  // A program-form term's Shardy rule serves propagation only, not lowering,
  // so its base case lowers it wherever it sits.
  const GrammarKindEntry *entry =
      isa<TermOp>(op) ? getRegisteredBaseCase(op)
                      : selectBaseCase(op, shardings, plan.reading, topLevel);
  if (!entry)
    return !strided || checkRelabelInvariant(op, shardings);
  if (!topLevel && entry->retypeOnContiguous &&
      (!strided || entry->relabelInvariant))
    return succeeded(readAdmittedAssignment(op, entry, plan)) &&
           (!strided || checkRelabelInvariant(op, shardings));
  if (!topLevel) {
    op->emitError() << "this operator's base case must be lowered directly in "
                       "its kernel's body, not nested in a region, so that "
                       "the device coordinates it reads can be hoisted";
    return false;
  }
  return recordRewritten(op, entry, plan);
}

} // namespace

bool isKernelTerm(Operation *op) {
  return isa<TermOp>(op) || hasTerminalFactors(op);
}

bool isTermKernel(DistributedKernelOp kernel) {
  unsigned terms = 0;
  for (Operation &op : kernel.getBody().front().without_terminator()) {
    if (isKernelTerm(&op))
      ++terms;
    else if (!isa<stablehlo::ReshapeOp, stablehlo::TransposeOp>(op))
      return false;
  }
  return terms == 1;
}

Operation *getKernelTerm(DistributedKernelOp kernel) {
  assert(isTermKernel(kernel) && "only a term kernel has a term");
  for (Operation &op : kernel.getBody().front().without_terminator())
    if (isKernelTerm(&op))
      return &op;
  llvm_unreachable("a term kernel holds a term");
}

const GrammarKindEntry *getKernelTermEntry(Operation *term) {
  assert(isKernelTerm(term) && "only a kernel term has a term's base case");
  if (isa<TermOp>(term))
    return getRegisteredBaseCase(term);
  return getGrammarRegistry(term->getContext()).lookupLoweringOnlyEntry(term);
}

std::string getKindName(Operation *op) {
  if (auto term = dyn_cast<GrammarTermOp>(op))
    return term.getKind().str();
  if (auto term = dyn_cast<TermOp>(op))
    return term.getKind().str();
  return op->getName().getStringRef().str();
}

namespace {

// Records one body op of a term kernel at its assignment: the term with its
// kind's base case, a reshape with the reshape entry, a transpose with none.
// Reports an error and returns false where the op's tiles don't line up with
// its producer's, its base case doesn't admit its assignment, or it declares
// unreduced axes. A strided transpose must be relabel-invariant, so that
// transposing a device's tile gives its tile of the result.
bool readTermKernelOp(Operation *op, KernelPlan &plan,
                      DeclarationCache &cache) {
  const OpShardings &shardings = cache.get(op);
  if (!checkOperandsLineUp(op, shardings, cache))
    return false;
  const GrammarKindEntry *entry = nullptr;
  if (isKernelTerm(op))
    entry = getKernelTermEntry(op);
  else if (isa<stablehlo::ReshapeOp>(op))
    entry = getGrammarRegistry(op->getContext()).lookupLoweringOnlyEntry(op);
  else if (shardings.isStrided() && !checkRelabelInvariant(op, shardings))
    return false;
  if (!recordRewritten(op, entry, plan))
    return false;
  // Term kernels refuse partial values. Their direct lowering and its pricing
  // read only the assignment, in which a digit a tensor is partial over looks
  // the same as one it is replicated over, and nothing checks that the term's
  // pieces, cut at its collectives, stay right on partial inputs.
  if (!getUnreducedSlots(op, kArgumentShardings).empty() ||
      !getUnreducedSlots(op, kOutputShardings).empty()) {
    op->emitError() << "this operator is lowered in a term kernel, which "
                       "doesn't carry unreduced axes";
    return false;
  }
  return true;
}

// Reads a kernel's assignment and classifies its body ops. Reports an error and
// returns false for anything the per-device lowering can't lower. A term
// kernel is read for the direct lowering only with `directTermKernels`;
// otherwise its term goes through the manual-computation carrier like any
// other base case. `programMesh` is as for resolvePhysicalMesh.
bool readKernel(DistributedKernelOp kernel, Readings &readings,
                bool directTermKernels,
                PhysicalMeshOp programMesh = PhysicalMeshOp()) {
  if (kernel->hasAttr(kDerivationUnitAttrName)) {
    kernel.emitError() << "the per-device lowering has no lowering for a "
                          "derivation unit yet";
    return false;
  }
  if (!checkRankedTensors(kernel))
    return false;
  FailureOr<KernelReading> reading =
      meshFromKernel(kernel, readSlotFactors, programMesh);
  if (failed(reading))
    return false;
  FailureOr<TermAssignment> assignment = assignmentFromIR(kernel, *reading);
  if (failed(assignment))
    return false;
  KernelPlan plan{kernel, std::move(*reading), std::move(*assignment), {}};
  DeclarationCache cache(kernel, plan.reading);

  // The edges into and out of the kernel, from and to casts, anchors and calls.
  bool ok = true;
  for (OpOperand &operand : kernel->getOpOperands())
    ok &= checkEdgeLayouts(operand);
  for (OpResult result : kernel->getResults())
    for (OpOperand &use : result.getUses())
      if (!isa<DistributedKernelOp>(use.getOwner()))
        ok &= checkEdgeLayouts(use);

  plan.isTermKernel = directTermKernels && isTermKernel(kernel);
  if (plan.isTermKernel) {
    for (Operation &op : kernel.getBody().front().without_terminator())
      ok &= readTermKernelOp(&op, plan, cache);
  } else {
    // RefinePartitioningSlots annotates ops nested in the body's regions too.
    kernel.getBody().walk(
        [&](Operation *op) { ok &= readBodyOp(op, plan, cache); });
  }
  ok &= checkYieldLinesUp(
      cast<DistributedYieldOp>(kernel.getBody().front().getTerminator()),
      cache);
  if (!ok)
    return false;
  readings.push_back(std::move(plan));
  return true;
}

} // namespace

// Whether `group` has a physical factor of extent above 1. Device-local factors
// don't count, since the kernel producing the operand has already reduced them.
static bool hasPhysicalFactor(Value group, SlotResolver resolve) {
  FailureOr<SlotFactors> factors = resolve(group);
  assert(succeeded(factors) && "collectiveLayouts already read this group");
  return llvm::any_of(*factors, [](const SlotFactor &factor) {
    return factor.kind == SlotFactor::Kind::Physical && factor.extent > 1;
  });
}

Region *getCarriedReductionBody(DistributedCollectiveOp collective,
                                SlotResolver resolve) {
  Region *carried = nullptr;
  for (auto [group, body] : llvm::zip_equal(collective.getReductionGroups(),
                                            collective.getReductionBodies())) {
    if (!hasPhysicalFactor(group, resolve))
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

namespace {

DistributedAwait getAwait(DistributedCollectiveOp collective) {
  return cast<DistributedAwait>(*collective.getAsyncHandle().user_begin());
}

bool readCollective(DistributedCollectiveOp collective, Readings &readings,
                    PhysicalMeshOp programMesh) {
  FailureOr<CollectiveLayouts> layouts =
      collectiveLayouts(collective, readSlotFactors, programMesh);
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

// Reports an error on the strided entry argument cast `cast` and returns false
// if the export can't hoist the view change its argument needs, by the rule of
// findPrologues in the export: the argument must reach exactly one cast (each
// strided cast gets its own view, so it can't share one with another), and the
// argument and the ops computing the cast's value must be used only by it.
bool checkStridedPrologue(DistributedCastGlobalToLocalOp cast) {
  Block &body = *cast->getBlock();
  HoistableSlice slice = getHoistableSlice(cast.getInput(), body);
  BlockArgument argument = getSoleArgumentSource(slice);
  assert(argument && "an entry boundary cast reads exactly one argument");
  llvm::SmallPtrSet<Operation *, 8> members(slice.ops.begin(), slice.ops.end());
  unsigned casts = 0;
  for (auto other : body.getOps<DistributedCastGlobalToLocalOp>())
    if (getSoleArgumentSource(getHoistableSlice(other.getInput(), body)) ==
        argument) {
      members.insert(other);
      ++casts;
    }
  auto usedOnlyByMembers = [&](Value value) {
    return llvm::all_of(value.getUsers(), [&](Operation *user) {
      return members.contains(user);
    });
  };
  if (casts > 1 || !usedOnlyByMembers(argument) ||
      !llvm::all_of(slice.ops, [&](Operation *op) {
        return llvm::all_of(op->getResults(), usedOnlyByMembers);
      })) {
    cast->emitError() << "a strided argument of the entry function is also "
                         "used by another cast or at its global type inside "
                         "it, which the export can't express";
    return false;
  }
  return true;
}

// Plans the view change of an entry boundary cast with a strided layout.
// `factors` are those of the cast's global side: the operand of a
// CastGlobalToLocal, or the result of a CastLocalToGlobal. Casts without a
// strided layout record nothing.
//
// Reports an error on `castOp` and returns false when the view can't express
// the layout:
// - a replication factor above 1 is listed;
// - an entry argument is also used elsewhere (see checkStridedPrologue);
// - an exit cast's global value is used by anything other than the return, or
//   is returned more than once, so the export can't hoist its epilogue.
bool readBoundaryView(Operation *castOp, SmallVector<SlotFactors> factors,
                      AnchorPlan &plan) {
  if (!isEntryBoundaryCast(castOp) || !hasInterleavedDimension(factors))
    return true;
  auto toGlobal = dyn_cast<DistributedCastLocalToGlobalOp>(castOp);
  for (const SlotFactors &dimension : factors)
    for (const SlotFactor &factor : dimension)
      if (factor.kind == SlotFactor::Kind::Replication && factor.extent > 1) {
        castOp->emitError() << "a strided boundary cast of the entry function "
                               "can't list a replication factor, which the "
                               "per-device lowering's re-layout doesn't model";
        return false;
      }
  if (auto toLocal = dyn_cast<DistributedCastGlobalToLocalOp>(castOp))
    if (!checkStridedPrologue(toLocal))
      return false;
  if (toGlobal) {
    HoistableEpilogue epilogue = getHoistableEpilogue(
        toGlobal.getOutput(), toGlobal->getBlock()->getTerminator());
    if (epilogue.escapes || epilogue.returns.size() > 1) {
      castOp->emitError()
          << "a strided result of the entry function is also "
             "used inside it, or returned more than once, which "
             "the export can't express";
      return false;
    }
    plan.epilogue = std::move(epilogue);
  }
  plan.boundaryView = std::move(factors);
  return true;
}

// Reads what a cast, anchor or call declares for its tensors, which must have
// readable factors. The lowering retypes a tensor by its physical factors
// alone, so a strided layout is fine here.
//
// An entry boundary cast with a strided layout also records the factors of its
// global tensor in the plan (see readBoundaryView). The exported HloSharding
// can't express a strided layout, so phase 1 re-lays out that tensor around the
// cast with buildPhysicalMajorView.
bool readAnchor(PartitioningAnchorOpInterface anchor, Readings &readings) {
  Operation *op = anchor;
  if (!checkRankedTensors(op))
    return false;
  bool ok = true;
  AnchorPlan plan{anchor, {}, {}, {}, std::nullopt};
  // The factors of the cast's global side, which a boundary view re-lays out.
  SmallVector<SlotFactors> globalFactors;
  // The physical extents of each dimension of the tensor `binding` describes.
  // With `isGlobalSide`, the factors are also kept in `globalFactors`.
  auto read = [&](FailureOr<Binding> binding, bool isGlobalSide) {
    assert(succeeded(binding) &&
           "an anchor op declares a binding for its tensor");
    FailureOr<SmallVector<SlotFactors>> factors = resolveBinding(*binding);
    if (failed(factors)) {
      ok = false;
      return SmallVector<int64_t>();
    }
    if (isGlobalSide)
      globalFactors = *factors;
    return physicalExtents(*factors);
  };
  for (OpOperand &operand : op->getOpOperands())
    plan.operandExtents.push_back(
        isa<RankedTensorType>(operand.get().getType())
            ? read(anchor.getBindingInfoForOperand(operand),
                   isa<DistributedCastGlobalToLocalOp>(op))
            : SmallVector<int64_t>());
  for (OpResult result : op->getResults())
    plan.resultExtents.push_back(read(anchor.getBindingInfoForResult(result),
                                      isa<DistributedCastLocalToGlobalOp>(op)));
  if (!ok || !readBoundaryView(op, std::move(globalFactors), plan))
    return false;
  readings.push_back(std::move(plan));
  return true;
}

// Reads the chunk item `op` carries, if any, into `chunk`. Reports an error
// and returns false when the item names a digit `op` can't be chunked along.
bool readChunkItem(Operation *op, std::optional<ChunkItem> &chunk) {
  std::optional<ChunkItem> item = getChunkItem(op);
  if (!item)
    return true;
  if (failed(verifyChunkItem(op, *item)))
    return false;
  chunk = std::move(item);
  return true;
}

// `programMesh` is as for resolvePhysicalMesh.
bool readModule(ModuleOp module, Readings &readings,
                PhysicalMeshOp programMesh) {
  bool ok = true;
  module.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (auto kernel = dyn_cast<DistributedKernelOp>(op)) {
      ok &= readKernel(kernel, readings, /*directTermKernels=*/true,
                       programMesh) &&
            readChunkItem(kernel, std::get<KernelPlan>(readings.back()).chunk);
      return WalkResult::skip();
    }
    if (auto collective = dyn_cast<DistributedCollectiveOp>(op))
      ok &= readCollective(collective, readings, programMesh) &&
            readChunkItem(getAwait(collective),
                          std::get<CollectivePlan>(readings.back()).chunk);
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

// Where the glue folded into a term's first run exports its outputs. Maps a
// term input to the index, among that run's results, of the output of the
// glue chain that feeds the input.
using GlueOutputs = std::map<unsigned, unsigned>;

// Maps `read`, recorded off a cut whose first run holds glue folded in before
// the term, to what the same cut without the glue records.
//
// The run exports each glue chain's output (its result index in `glueOutputs`)
// for later readers of the corresponding term input; the cut without glue
// reads that input directly. Each of the run's other results sits later than
// in the cut without glue by the number of glue outputs below it. Other reads
// are unchanged.
RecordedRead translateGluedRead(RecordedRead read,
                                const GlueOutputs &glueOutputs) {
  if (read.kind != RecordedRead::Kind::PieceOutput || read.index != 0)
    return read;
  unsigned below = 0;
  for (auto [input, result] : glueOutputs) {
    if (result == read.result)
      return {RecordedRead::Kind::TermInput, input, 0, ""};
    below += result < read.result;
  }
  read.result -= below;
  return read;
}

// A term kernel the manifest tagged, as check-lowered-units reads it back
// after the rewrite.
struct SplicedTerm {
  // The tag: the unit's position among the module's units, and the term's
  // index in its plan.
  int64_t unit;
  int64_t term;
  std::string kind;
  // The term kernel's, which every piece and glue kernel shares.
  Location loc;
  // The assignment the term was lowered at, printed (printTermAssignment).
  std::string assignment;
  // Per piece of the term's cut, in order, its run kernel, its collective or
  // its communication op.
  SmallVector<Operation *> pieces;
  // The term's per-device inputs: glue kernel results or the term kernel's
  // operands.
  SmallVector<Value> inputs;
  // The term's per-device outputs, as its pieces produce them.
  SmallVector<Value> outputs;
  // The number of reshapes and transposes around the term in glue kernels of
  // their own, which the check doesn't compare. Glue folded into a run is
  // compared with that run.
  size_t glueOps;
  // A run the glue around the term folded into (spliceTermKernel), with its
  // module as spliced and as emitted without the glue. Shared, so that a
  // spliced term stays copyable.
  struct GluedRun {
    size_t piece;
    std::shared_ptr<OwningOpRef<ModuleOp>> glued, unglued;
  };
  SmallVector<GluedRun, 2> gluedRuns;
  // Where the glue folded into the term's first run puts its outputs
  // (translateGluedRead); empty when no glue before the term folded.
  GlueOutputs glueOutputs;
  // A chunk copy's partition id, which its runs read as their last operand;
  // null for an unchunked term, whose runs read one in their bodies.
  Value partitionId;
};

// A chunked item, as check-lowered-units compares it: the sub-event each of
// its copies must be, and the copies the expansion emitted, read back from
// the IR after the rewrite.
struct ExpandedItem {
  enum class Kind { Kernel, TermKernel, Edge };
  Kind kind;
  // The item's attribute and location, kept since the rewrite erases its op.
  ChunkItem item;
  Location loc;
  // The group of consecutive items of its run it was expanded with.
  int64_t group = -1;
  // One chunk of the item as the cost path prices it (ChunkPricer::perChunk):
  // an ordinary kernel's module text key at the chunk's placement, an edge's
  // collective normal form at the chunk's payload (empty when the chunk
  // moves nothing), or a term kernel's term lowered on the chunk mesh, as a
  // unit entry records a term.
  std::string form;
  std::optional<CostCache::UnitEntry::Term> term;
  // A term kernel's runs holding folded glue, as the copies share them.
  SmallVector<SplicedTerm::GluedRun, 2> gluedRuns;
  // A term kernel's tag (its unit and term, -1 when untagged), and its
  // term's kind and printed assignment before chunking, which
  // check-lowered-units compares with the unit's priced term.
  int64_t unit = -1, termIndex = -1;
  std::string termKind, wholeAssignment;

  struct Copy {
    int64_t chunk;
    // A kernel's copy, an edge's collective (none when it moves nothing), or
    // a term's runs and collectives in order.
    SmallVector<Operation *> pieces;
    // The first and last op the copy built, glue and partition id included.
    Operation *first = nullptr, *last = nullptr;
    // The partition id the copy's kernels read, when they read one.
    Value partitionId;
    // A term kernel's copy, as the check compares a spliced term.
    std::optional<SplicedTerm> term;
  };
  std::vector<Copy> copies;
};

// Transposes in term kernels, for the pass's statistics.
struct TermTransposeCounts {
  // Among the glue ops around terms.
  size_t glue = 0;
  // In the terms' runs emitted without their glue, as a unit's terms are
  // priced.
  size_t priced = 0;
  // In what the term kernels became: their run and glue kernels.
  size_t lowered = 0;
};

size_t countTransposes(Operation *op) {
  size_t count = 0;
  op->walk([&](stablehlo::TransposeOp) { ++count; });
  return count;
}

// The ops nested in `module` other than reshapes and transposes, counted by
// name. Glue is reshapes and transposes, and folding it into a run rewrites
// only those, so a run with its glue folded in has the same counts as the run
// emitted without it.
std::map<StringRef, size_t> countNonViewOps(ModuleOp module) {
  std::map<StringRef, size_t> counts;
  module->walk([&](Operation *op) {
    if (op != module && !isa<stablehlo::ReshapeOp, stablehlo::TransposeOp>(op))
      ++counts[op->getName().getStringRef()];
  });
  return counts;
}

//===----------------------------------------------------------------------===//
// Term kernel glue
//===----------------------------------------------------------------------===//
//
// A term kernel's glue is the reshapes and transposes around its term. The
// rewrite either folds a side's glue into the term's run next to it or emits
// it as a local kernel of its own (see ModuleRewriter's term kernels), and
// pricing prices both as emitted (buildTermKernelPieces).

// Whether `ops` form a chain: each op has one operand and one result, each
// reads the one before it, and each result but the last is read only by the
// next op. No later op reads an intermediate value of a chain, so LocalTile
// may fold it away while emitting.
bool isChain(ArrayRef<RewrittenOp> ops) {
  for (auto [index, op] : llvm::enumerate(ops)) {
    if (op.op->getNumOperands() != 1 || op.op->getNumResults() != 1)
      return false;
    if (index > 0 && op.op->getOperand(0) != ops[index - 1].op->getResult(0))
      return false;
    if (index + 1 < ops.size() && !op.op->getResult(0).hasOneUse())
      return false;
  }
  return true;
}

// Emits one glue op of a term kernel on the device's tile `input`, lowered
// on `mesh`.
// - A reshape goes through its entry's base case, given `coordinates`.
// - A transpose permutes the tile's dimensions as it permutes the global
//   ones, which gives the device's tile of its result (readTermKernelOp
//   checks a strided one is relabel-invariant).
//
// With `compose`, a transpose goes through a LocalTile, so it composes with
// a transpose the tile was reshaped from, and one that moves only extent-1
// dimensions of the tile (a held dimension's slice of one, say) becomes a
// reshape. Only glue gets that reshape form; the term's own transposes stay
// as the search priced them. Pass `compose` only for a chain (isChain),
// since composing may erase intermediate values that other glue reads.
FailureOr<Value> emitGlue(OpBuilder &builder, const RewrittenOp &glue,
                          PhysicalMeshOp mesh, ArrayRef<Value> coordinates,
                          Value input, bool compose) {
  Operation *op = glue.op;
  auto localType = getLocalType(
      glue.assignment.outputs.front(),
      cast<RankedTensorType>(op->getResult(0).getType()).getElementType());
  LoweringContext context{builder, op->getLoc(),
                          SmallVector<Value>(coordinates), mesh};
  if (auto transpose = dyn_cast<stablehlo::TransposeOp>(op)) {
    assert(llvm::equal(localType.getShape(),
                       applyPermutation(
                           cast<RankedTensorType>(input.getType()).getShape(),
                           transpose.getPermutation())) &&
           "a term kernel's transpose permutes whole local dimensions");
    if (!compose)
      return Value(builder.create<stablehlo::TransposeOp>(
          op->getLoc(), localType, input, transpose.getPermutation()));
    LocalTile tile(context, input);
    if (movesOnlyUnitDimensions(tile.getShape(), transpose.getPermutation()))
      tile.reshape(localType.getShape());
    else
      tile.transpose(transpose.getPermutation());
    return tile.get();
  }
  FailureOr<SmallVector<Value>> outputs =
      glue.entry->lower(context, op, glue.assignment, input);
  if (failed(outputs))
    return failure();
  assert(outputs->front().getType() == localType &&
         "a reshape's base case returns its local tile");
  return outputs->front();
}

// The values `glue` reads from outside itself, and the values of it that ops
// outside it read, each in order.
struct GlueBoundary {
  llvm::SetVector<Value> read;
  SmallVector<Value> yielded;
};

GlueBoundary getGlueBoundary(ArrayRef<RewrittenOp> glue) {
  llvm::SmallPtrSet<Operation *, 8> inGlue;
  for (const RewrittenOp &op : glue)
    inGlue.insert(op.op);
  GlueBoundary boundary;
  for (const RewrittenOp &op : glue) {
    for (Value operand : op.op->getOperands())
      if (!inGlue.contains(operand.getDefiningOp()))
        boundary.read.insert(operand);
    for (Value result : op.op->getResults())
      if (llvm::any_of(result.getUsers(),
                       [&](Operation *user) { return !inGlue.contains(user); }))
        boundary.yielded.push_back(result);
  }
  return boundary;
}

// The device's tile type of `value`, a result of an op of `glue`.
RankedTensorType getGlueResultType(ArrayRef<RewrittenOp> glue, Value value) {
  const RewrittenOp &producer =
      *llvm::find_if(glue, [&](const RewrittenOp &op) {
        return op.op == value.getDefiningOp();
      });
  return getLocalType(producer.assignment.outputs.front(),
                      cast<RankedTensorType>(value.getType()).getElementType());
}

// Emits `glue` at `builder` on the device's tiles, lowered on `mesh` with the
// device's `coordinates`. `mapping` maps each value the glue reads to its
// tile, and receives each glue result's. Fails, with the error emitted, when a
// reshape's base case does.
LogicalResult emitGlueOps(OpBuilder &builder, ArrayRef<RewrittenOp> glue,
                          PhysicalMeshOp mesh, ArrayRef<Value> coordinates,
                          IRMapping &mapping) {
  bool compose = isChain(glue);
  for (const RewrittenOp &op : glue) {
    FailureOr<Value> emitted =
        emitGlue(builder, op, mesh, coordinates,
                 mapping.lookup(op.op->getOperand(0)), compose);
    if (failed(emitted))
      return failure();
    mapping.map(op.op->getResult(0), *emitted);
  }
  return success();
}

// Where a term kernel's glue sits around its term. `ops` is the kernel's body
// in program order.
struct TermGlueShape {
  const RewrittenOp *term;
  ArrayRef<RewrittenOp> before, after;
  // Per term operand, the glue ops leading to it from a kernel argument, in
  // order (empty when the term reads the argument directly). None when the
  // glue before the term isn't such chains, each value read once.
  std::optional<SmallVector<SmallVector<const RewrittenOp *>>> chains;
  // Whether the glue after the term is a chain from its one result.
  bool afterIsChain;
};

TermGlueShape getTermGlueShape(ArrayRef<RewrittenOp> ops) {
  const RewrittenOp *term = llvm::find_if(
      ops, [](const RewrittenOp &op) { return isKernelTerm(op.op); });
  size_t termIndex = term - ops.begin();
  TermGlueShape shape{term, ops.take_front(termIndex),
                      ops.drop_front(termIndex + 1), std::nullopt, false};
  llvm::DenseMap<Operation *, const RewrittenOp *> glueOf;
  for (const RewrittenOp &op : shape.before)
    glueOf[op.op] = &op;
  SmallVector<SmallVector<const RewrittenOp *>> chains;
  size_t onChains = 0;
  bool isChains = true;
  for (Value operand : term->op->getOperands()) {
    SmallVector<const RewrittenOp *> &chain = chains.emplace_back();
    for (Value value = operand; Operation *producer = value.getDefiningOp();
         value = producer->getOperand(0)) {
      const RewrittenOp *glue = glueOf.lookup(producer);
      if (!glue || producer->getNumOperands() != 1 || !value.hasOneUse()) {
        isChains = false;
        break;
      }
      chain.push_back(glue);
    }
    std::reverse(chain.begin(), chain.end());
    onChains += chain.size();
  }
  // Folded glue reads each term input where its chain starts, so two chains
  // starting at one value couldn't be told apart.
  llvm::SmallPtrSet<Value, 4> starts;
  for (auto [operand, chain] : llvm::zip(term->op->getOperands(), chains))
    isChains &=
        starts
            .insert(chain.empty() ? operand : chain.front()->op->getOperand(0))
            .second;
  if (isChains && onChains == shape.before.size())
    shape.chains = std::move(chains);
  Operation *termOp = term->op;
  shape.afterIsChain =
      shape.after.empty() ||
      (termOp->getNumResults() == 1 && termOp->getResult(0).hasOneUse() &&
       shape.after.front().op->getOperand(0) == termOp->getResult(0) &&
       isChain(shape.after));
  return shape;
}

// Which of a term kernel's glue folds into the term's run next to it, given
// `cut`, the term cut without glue:
// - before the term, each chain (TermGlueShape::chains) whose term input the
//   first piece reads, when that piece is a run. The other chains stay a
//   local kernel of their own;
// - after it, the chain from the term's result, when the last piece is a run.
struct GlueFolds {
  // Per term input, whether its chain before the term folds; empty when the
  // glue before the term isn't chains.
  SmallVector<bool> chains;
  // Whether some chain before the term folds.
  bool before = false;
  bool after = false;
};

GlueFolds getGlueFolds(const TermGlueShape &shape, const TermPieces &cut) {
  auto isRun = [](const TermPiece &piece) {
    return std::holds_alternative<TermPiece::Run>(piece.content);
  };
  GlueFolds folds;
  if (shape.chains && isRun(cut.pieces.front()))
    for (auto [input, chain] : llvm::enumerate(*shape.chains)) {
      bool foldsChain =
          !chain.empty() &&
          llvm::is_contained(cut.pieces.front().reads,
                             Source(TermInputSource{(unsigned)input}));
      folds.chains.push_back(foldsChain);
      folds.before |= foldsChain;
    }
  folds.after =
      shape.afterIsChain && !shape.after.empty() && isRun(cut.pieces.back());
  return folds;
}

// The glue before `shape`'s term that `folds` leaves unfolded, in program
// order: a local kernel of its own in the lowering.
std::vector<RewrittenOp> getUnfoldedBefore(const TermGlueShape &shape,
                                           const GlueFolds &folds) {
  llvm::SmallPtrSet<const RewrittenOp *, 8> folded;
  if (shape.chains)
    for (auto [chain, foldsChain] : llvm::zip(*shape.chains, folds.chains))
      if (foldsChain)
        folded.insert(chain.begin(), chain.end());
  std::vector<RewrittenOp> unfolded;
  for (const RewrittenOp &op : shape.before)
    if (!folded.contains(&op))
      unfolded.push_back(op);
  return unfolded;
}

// The number of results of `piece`, a run.
[[maybe_unused]] unsigned runResultCount(const TermPiece &piece) {
  return std::get<TermPiece::Run>(piece.content)
      .kernel.get()
      .lookupSymbol<func::FuncOp>("kernel")
      .getNumResults();
}

// Where `glued`, a cut with glue folded into its first run, puts the glue's
// outputs: per term input, the run's result that a later piece or an output
// reads where `plain`, the same term cut without the glue, reads that input.
// A term input nothing after the first run reads has none.
GlueOutputs findGlueOutputs(const TermPieces &plain, const TermPieces &glued) {
  GlueOutputs outputs;
  auto find = [&](ArrayRef<Source> plainReads, ArrayRef<Source> gluedReads) {
    for (auto [plainRead, gluedRead] : llvm::zip(plainReads, gluedReads)) {
      auto *input = std::get_if<TermInputSource>(&plainRead);
      auto *output = std::get_if<PieceOutputSource>(&gluedRead);
      if (input && output && output->piece == 0)
        outputs.emplace(input->index, output->result);
    }
  };
  for (auto [plainPiece, gluedPiece] :
       llvm::drop_begin(llvm::zip(plain.pieces, glued.pieces)))
    find(plainPiece.reads, gluedPiece.reads);
  find(plain.outputs, glued.outputs);
  return outputs;
}

// Whether each of `glueOutputs` is, in `glued`'s first run, a view
// (reshapes and transposes) of the argument the run reads its term input
// at.
[[maybe_unused]] bool areViewsOfInputs(const TermPieces &glued,
                                       const GlueOutputs &glueOutputs) {
  const TermPiece &first = glued.pieces.front();
  auto kernel = std::get<TermPiece::Run>(first.content)
                    .kernel.get()
                    .lookupSymbol<func::FuncOp>("kernel");
  Operation *terminator = kernel.getBody().front().getTerminator();
  return llvm::all_of(glueOutputs, [&](auto output) {
    auto [input, result] = output;
    Value value = terminator->getOperand(result);
    while (Operation *producer = value.getDefiningOp()) {
      if (!isa<stablehlo::ReshapeOp, stablehlo::TransposeOp>(producer))
        return false;
      value = producer->getOperand(0);
    }
    auto argument = cast<BlockArgument>(value);
    return first.reads[argument.getArgNumber()] ==
           Source(TermInputSource{input});
  });
}

// Whether every output of `cut` is a result of its last piece, the one glue
// after the term folds into.
[[maybe_unused]] bool comesFromLastPiece(const TermPieces &cut) {
  return llvm::all_of(cut.outputs, [&](const Source &source) {
    auto *output = std::get_if<PieceOutputSource>(&source);
    return output && output->piece + 1 == cut.pieces.size();
  });
}

// Whether `glued`, a cut of a term with glue folded in, has the same
// pieces as `plain`, the cut without it, reading the same sources and with
// the same outputs once its reads are translated (translateGluedRead), so
// that the two differ only in what their runs compute.
bool haveSamePieces(const TermPieces &plain, const TermPieces &glued,
                    const GlueOutputs &glueOutputs) {
  auto recorded = [](ArrayRef<Source> sources) {
    return llvm::map_to_vector(sources, recordSource);
  };
  auto translated = [&](ArrayRef<Source> sources) {
    return llvm::map_to_vector(sources, [&](const Source &source) {
      return translateGluedRead(recordSource(source), glueOutputs);
    });
  };
  if (plain.pieces.size() != glued.pieces.size() ||
      recorded(plain.outputs) != translated(glued.outputs))
    return false;
  for (auto [piece, gluedPiece] : llvm::zip_equal(plain.pieces, glued.pieces))
    if (piece.content.index() != gluedPiece.content.index() ||
        recorded(piece.reads) != translated(gluedPiece.reads))
      return false;
  return true;
}

// Whether each run of one cut has the same non-view ops (countNonViewOps) as
// the same run of the other; the cuts have the same pieces.
bool haveSameNonViewOps(const TermPieces &one, const TermPieces &other) {
  for (auto [piece, otherPiece] : llvm::zip_equal(one.pieces, other.pieces)) {
    auto *run = std::get_if<TermPiece::Run>(&piece.content);
    if (run && countNonViewOps(*run->kernel) !=
                   countNonViewOps(
                       *std::get<TermPiece::Run>(otherPiece.content).kernel))
      return false;
  }
  return true;
}

// Lowers `shape`'s term on `mesh`, emitting around it in its function the
// glue of each side that `folds` marks, and cuts the result at its cut
// points. The function takes one tile per term input: where its chain
// starts when that chain folds, else the term's own input. `emitDeviceIds`
// is as for lowerTermPerDevice.
FailureOr<TermPieces> cutWithGlue(const TermGlueShape &shape, GlueFolds folds,
                                  PhysicalMeshOp mesh, bool emitDeviceIds) {
  const RewrittenOp &term = *shape.term;
  auto emitChain = [&](ArrayRef<const RewrittenOp *> chain,
                       LoweringContext &context,
                       Value input) -> FailureOr<Value> {
    Value value = input;
    for (const RewrittenOp *op : chain) {
      FailureOr<Value> emitted =
          emitGlue(context.builder, *op, mesh, context.deviceCoordinates, value,
                   /*compose=*/true);
      if (failed(emitted))
        return failure();
      value = *emitted;
    }
    return value;
  };
  // Per term input, the glue chain emitted before it: none unless that
  // chain folds.
  auto chainOf = [&](size_t input) -> ArrayRef<const RewrittenOp *> {
    if (!folds.before || !folds.chains[input])
      return {};
    return (*shape.chains)[input];
  };
  // TermGlue holds function_refs, which don't own their callables, so the
  // closures are locals that stay alive through the lowering.
  auto emitBefore = [&](LoweringContext &context,
                        ValueRange inputs) -> FailureOr<SmallVector<Value>> {
    SmallVector<Value> termInputs;
    for (auto [index, input] : llvm::enumerate(inputs)) {
      FailureOr<Value> emitted = emitChain(chainOf(index), context, input);
      if (failed(emitted))
        return failure();
      termInputs.push_back(*emitted);
    }
    return termInputs;
  };
  auto emitAfter = [&](LoweringContext &context,
                       ValueRange outputs) -> FailureOr<SmallVector<Value>> {
    if (!folds.after)
      return SmallVector<Value>(outputs);
    SmallVector<const RewrittenOp *> chain = llvm::map_to_vector(
        shape.after, [](const RewrittenOp &op) { return &op; });
    FailureOr<Value> emitted = emitChain(chain, context, outputs.front());
    if (failed(emitted))
      return failure();
    return SmallVector<Value>{*emitted};
  };
  TermGlue glue{{}, emitBefore, emitAfter};
  for (auto [index, operand] : llvm::enumerate(term.op->getOperands())) {
    ArrayRef<const RewrittenOp *> chain = chainOf(index);
    const TensorAssignment &tensor = chain.empty()
                                         ? term.assignment.inputs[index]
                                         : chain.front()->assignment.inputs[0];
    Value read = chain.empty() ? operand : chain.front()->op->getOperand(0);
    glue.inputTypes.push_back(getLocalType(
        tensor, cast<RankedTensorType>(read.getType()).getElementType()));
  }
  FailureOr<LoweredTerm> lowered = lowerTermPerDevice(
      *term.entry, term.op, term.assignment, mesh, &glue, emitDeviceIds);
  if (failed(lowered))
    return failure();
  return cutAtCollectives(std::move(*lowered));
}

// A term kernel's term cut as the rewrite emits it, with the glue that folds
// inside its runs.
struct GluedTermCut {
  GlueFolds folds;
  TermPieces pieces;
  // The cut without the glue when some glue folds, for check-lowered-units.
  std::optional<TermPieces> unglued;
  // Where the glue folded before the term puts its outputs in `pieces`'
  // first run (translateGluedRead).
  GlueOutputs glueOutputs;
};

// Folds the glue of `shape` into `plain`, its term's cut without glue lowered
// on `mesh`, by recutting the term with the glue emitted around it when
// either side folds (getGlueFolds). The rewrite emits this cut and pricing
// prices it, so the runs priced are the runs emitted. `emitDeviceIds` is as
// for lowerTermPerDevice. Fails, with the error emitted, when the term's or a
// reshape's base case does.
FailureOr<GluedTermCut> foldTermGlue(const TermGlueShape &shape,
                                     TermPieces plain, PhysicalMeshOp mesh,
                                     bool emitDeviceIds) {
  GluedTermCut cut{
      getGlueFolds(shape, plain), std::move(plain), std::nullopt, {}};
  const GlueFolds &folds = cut.folds;
  TermPieces &pieces = cut.pieces;
  assert((!folds.after || comesFromLastPiece(pieces)) &&
         "every kind produces its output in its last piece");
  if (!folds.before && !folds.after)
    return cut;
  FailureOr<TermPieces> glued = cutWithGlue(shape, folds, mesh, emitDeviceIds);
  if (failed(glued))
    return failure();
  GlueOutputs &glueOutputs = cut.glueOutputs;
  if (folds.before)
    glueOutputs = findGlueOutputs(pieces, *glued);
  assert(llvm::all_of(glueOutputs,
                      [&](auto output) {
                        return llvm::count_if(glueOutputs, [&](auto other) {
                                 return other.second == output.second;
                               }) == 1;
                      }) &&
         "each glued term input has a first-run result of its own");
  assert((!folds.before ||
          (areViewsOfInputs(*glued, glueOutputs) &&
           runResultCount(glued->pieces.front()) ==
               runResultCount(pieces.pieces.front()) + glueOutputs.size())) &&
         "the first run exports each glue output, a view of the term "
         "input it glues, besides its own results");
  assert(haveSamePieces(pieces, *glued, glueOutputs) &&
         "glue folds only into a first run that reads the term inputs it "
         "glues, which exports the glue's outputs to their later readers, "
         "or into a last run that produces the term's outputs");
  assert(haveSameNonViewOps(pieces, *glued) &&
         "folding glue adds and removes only reshapes and transposes");
  cut.unglued = std::move(pieces);
  pieces = std::move(*glued);
  return cut;
}

// Rewrites, in program order, the ops that phase 0 read. A producer comes
// before its consumers, so when an op is rewritten every tensor it takes is
// already at its per-device type, and it retypes only the values it defines.
class ModuleRewriter {
public:
  // A non-null `splicedTerms` receives each tagged term kernel's pieces, and
  // a non-null `expandedItems` each chunked item's sub-event, priced by
  // `subEventQuery`, and copies. `programMesh` is as for resolvePhysicalMesh.
  ModuleRewriter(const ShardyKernelLoweringOptions &shardyOptions,
                 PhysicalMeshOp programMesh = PhysicalMeshOp(),
                 std::vector<SplicedTerm> *splicedTerms = nullptr,
                 std::vector<ExpandedItem> *expandedItems = nullptr,
                 KernelCostQuery *subEventQuery = nullptr)
      : shardyOptions(shardyOptions), programMesh(programMesh),
        splicedTerms(splicedTerms), expandedItems(expandedItems),
        subEventQuery(subEventQuery) {
    assert(!expandedItems == !subEventQuery &&
           "chunked items are recorded with a query to price their chunks");
  }

  const TermTransposeCounts &getTermTransposeCounts() const {
    return transposeCounts;
  }

  // The join kernels the expansion of chunked items built.
  ArrayRef<Operation *> getChunkJoins() const { return chunkJoins; }

  bool rewrite(const Readings &readings) {
    if (llvm::any_of(readings, hasChunkItem))
      return rewriteWithChunks(readings);
    bool ok = true;
    for (const PlannedOp &planned : readings)
      ok &= rewriteOne(planned);
    return ok;
  }

  // Whether `planned` is an item of a chunk run.
  static bool hasChunkItem(const PlannedOp &planned) {
    if (auto *kernel = std::get_if<KernelPlan>(&planned))
      return kernel->chunk.has_value();
    if (auto *collective = std::get_if<CollectivePlan>(&planned))
      return collective->chunk.has_value();
    return false;
  }

private:
  const ShardyKernelLoweringOptions &shardyOptions;
  PhysicalMeshOp programMesh;

  bool rewriteOne(const PlannedOp &planned) {
    if (auto *kernel = std::get_if<KernelPlan>(&planned))
      return rewriteKernel(*kernel);
    if (auto *collective = std::get_if<CollectivePlan>(&planned))
      return rewriteCollective(*collective);
    rewriteAnchor(std::get<AnchorPlan>(planned));
    return true;
  }

  std::vector<SplicedTerm> *splicedTerms;
  std::vector<ExpandedItem> *expandedItems;
  KernelCostQuery *subEventQuery;
  SmallVector<Operation *> chunkJoins;
  TermTransposeCounts transposeCounts;

  // Narrows each partitioning axes operand of `op` to its physical factors,
  // since a device's tensor is divided by those alone.
  void keepPhysicalFactors(Operation *op, MutableOperandRange axes) {
    OpBuilder builder(op);
    SmallVector<Value> physical;
    for (Value group : OperandRange(axes))
      physical.push_back(physicalOnlyGroup(builder, op->getLoc(), group));
    axes.assign(physical);
  }

  // Gives the entry's return and the epilogue ops after the cast the declared
  // view of the cast's global value. The cast itself yields the physical-major
  // view, which the rest of the function doesn't use.
  void restoreDeclaredView(DistributedCastLocalToGlobalOp cast,
                           const AnchorPlan &plan) {
    Operation *yield = cast->getBlock()->getTerminator();
    Value global = cast.getOutput();
    OpBuilder builder(cast->getNextNode());
    Value view =
        buildPhysicalMajorView(builder, cast.getLoc(), global,
                               plan.boundaryView, /*toPhysicalMajor=*/false);
    global.replaceUsesWithIf(view, [&](OpOperand &use) {
      return use.getOwner() == yield ||
             plan.epilogue->ops.contains(use.getOwner());
    });
  }

  void rewriteAnchor(const AnchorPlan &plan) {
    Operation *op = plan.anchor;
    if (auto toLocal = dyn_cast<DistributedCastGlobalToLocalOp>(op)) {
      if (!plan.boundaryView.empty()) {
        OpBuilder builder(op);
        Value view = buildPhysicalMajorView(
            builder, op->getLoc(), toLocal.getInput(), plan.boundaryView,
            /*toPhysicalMajor=*/true);
        toLocal.getInputMutable().assign(view);
      }
      keepPhysicalFactors(op, toLocal.getPartitioningAxesMutable());
      toLocal.getOutput().setType(
          perDeviceType(cast<RankedTensorType>(toLocal.getInput().getType()),
                        plan.operandExtents[0]));
    } else if (auto toGlobal = dyn_cast<DistributedCastLocalToGlobalOp>(op)) {
      if (!plan.boundaryView.empty())
        restoreDeclaredView(toGlobal, plan);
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

  // The slots, as indices into the kernel's partitioning axes, that some
  // dimension of `shardings` lists and that have a physical factor of extent
  // above 1: the ones a manual computation over those shardings divides by.
  SmallVector<int64_t>
  getManualSlots(const KernelReading &reading,
                 ArrayRef<IndexedTensorShardingPerValueAttr> shardings) {
    llvm::SmallSetVector<int64_t, 8> manual;
    for (IndexedTensorShardingPerValueAttr perValue : shardings)
      for (IndexedTensorShardingAttr sharding : perValue.getShardings())
        for (DenseI64ArrayAttr slots : sharding.getDimPartitioningAxes())
          for (int64_t slot : slots.asArrayRef())
            if (holdsDigit(reading.slots[slot]))
              manual.insert(slot);
    SmallVector<int64_t> sorted = manual.takeVector();
    llvm::sort(sorted);
    return sorted;
  }

  // `shardings` with every slot outside `keep` removed from its dimensions. A
  // slot outside `keep` has no physical factor above 1, so a manual computation
  // doesn't divide by it.
  IndexedTensorShardingPerValueAttr
  keepSlots(IndexedTensorShardingPerValueAttr shardings,
            ArrayRef<int64_t> keep) {
    MLIRContext *context = shardings.getContext();
    SmallVector<IndexedTensorShardingAttr> kept;
    for (IndexedTensorShardingAttr sharding : shardings.getShardings()) {
      SmallVector<DenseI64ArrayAttr> dimensions;
      for (DenseI64ArrayAttr slots : sharding.getDimPartitioningAxes()) {
        SmallVector<int64_t> keptSlots;
        llvm::copy_if(
            slots.asArrayRef(), std::back_inserter(keptSlots),
            [&](int64_t slot) { return llvm::is_contained(keep, slot); });
        dimensions.push_back(DenseI64ArrayAttr::get(context, keptSlots));
      }
      kept.push_back(IndexedTensorShardingAttr::get(
          context, dimensions, sharding.getUnreducedAxes()));
    }
    return IndexedTensorShardingPerValueAttr::get(context, kept);
  }

  // Replaces `rewritten.op` by a manual computation over the same operands and
  // shardings, whose body is the base case's per-device code at natural local
  // types. Shardy inlines it with the rest of the kernel, so the base case's
  // op sits among ops Shardy lowers. If the base case fails, the op stays.
  bool wrapInManualComputation(const RewrittenOp &rewritten,
                               const KernelReading &reading) {
    Operation *op = rewritten.op;
    Location loc = op->getLoc();
    auto argumentShardings = cast<IndexedTensorShardingPerValueAttr>(
        op->getAttr(kArgumentShardings));
    auto outputShardings =
        cast<IndexedTensorShardingPerValueAttr>(op->getAttr(kOutputShardings));
    SmallVector<int64_t> manualSlots =
        getManualSlots(reading, {argumentShardings, outputShardings});

    OpBuilder builder(op);
    auto manual = builder.create<DistributedManualComputationOp>(
        loc, op->getResultTypes(), op->getOperands(),
        builder.getDenseI64ArrayAttr(manualSlots),
        keepSlots(argumentShardings, manualSlots),
        keepSlots(outputShardings, manualSlots));
    SmallVector<Type> localTypes;
    for (auto [operand, input] :
         llvm::zip_equal(op->getOperands(), rewritten.assignment.inputs))
      localTypes.push_back(getLocalType(
          input, cast<RankedTensorType>(operand.getType()).getElementType()));
    Block *body =
        builder.createBlock(&manual.getBody(), {}, localTypes,
                            SmallVector<Location>(localTypes.size(), loc));
    OpBuilder bodyBuilder = OpBuilder::atBlockBegin(body);
    PhysicalMeshOp mesh =
        getAssignmentMesh(op, rewritten.assignment, programMesh);
    LoweringContext context{
        bodyBuilder, loc,
        decodeDeviceCoordinates(bodyBuilder, loc,
                                rewritten.assignment.mesh.digits,
                                getPhysicalAxes(mesh)),
        mesh};
    FailureOr<SmallVector<Value>> outputs = rewritten.entry->lower(
        context, op, rewritten.assignment, body->getArguments());
    if (failed(outputs)) {
      // `lower` has reported its error.
      manual.erase();
      return false;
    }
    // Shardy can't lower the collectives, and the axis ops they name, or the
    // StableHLO communication that a communicating base case emits; only a
    // term kernel cuts them out.
    if (llvm::any_of(*body, [](Operation &emitted) {
          return !isLocalComputeOp(&emitted) || isHloCommunication(&emitted);
        })) {
      op->emitError() << "this operator's base case communicates, so it must "
                         "be lowered as a term kernel";
      manual.erase();
      return false;
    }
    bodyBuilder.create<DistributedYieldOp>(loc, TypeRange{}, *outputs);
    op->replaceAllUsesWith(manual.getOutputs());
    op->erase();
    return true;
  }

  //===--------------------------------------------------------------------===//
  // Term kernels
  //===--------------------------------------------------------------------===//
  //
  // A term kernel becomes, in place and in this order:
  // - a local kernel holding the glue before the term, unless it folds into
  //   the term's first run;
  // - the term's pieces, as cutAtCollectives returns them: each run a local
  //   kernel whose body is the run's module, each collective and
  //   communication op at function level, every piece reading what its
  //   `reads` name;
  // - a local kernel holding the glue after the term, unless it folds into
  //   the term's last run.
  //
  // Folded glue is emitted in the term's own function, where its transposes
  // compose with the term's (LocalTile). Glue folds into the term's piece next
  // to it (getGlueFolds) when that piece is a run, since a transpose doesn't
  // compose across a collective, and:
  // - before the term, the glue is one chain per term operand starting at a
  //   kernel argument, and each chain whose term input the run reads folds
  //   into it. A later piece reading such an input then reads the chain's
  //   output from that run instead. The chains the run doesn't read stay a
  //   glue kernel of their own;
  // - after the term, the glue is one chain from its one result.
  // The cut with the glue folded in then has the same pieces, reading the
  // same values up to that change (translateGluedRead), as the cut without it
  // (haveSamePieces). Glue that doesn't fold is a local kernel of its own.
  // foldTermGlue builds this cut for both the rewrite and pricing
  // (buildTermKernelPieces), so a term kernel's price covers the runs emitted.
  //
  // Every other run kernel is exactly the module the search priced. A folded
  // one is the module the term kernel's own price covers; the unit's price
  // covers the term without glue, which check-lowered-units compares against
  // through the term emitted without glue (`unglued`). A local kernel has no
  // slots and declares no partitioning, so the rest of the pipeline treats it
  // as trivially local.

  // Emits `glue`, ops of a term kernel's body that run before or after the
  // term, as one local kernel before `builder`'s insertion point, lowered on
  // `mesh` and reading `partitionId` as its partition id when one is given.
  // `local` maps each body value read from outside `glue` to its per-device
  // value; the values that ops outside `glue` read are mapped to the kernel's
  // results. Fails, with the error emitted, when a reshape's base case does.
  bool spliceGlue(OpBuilder &builder, ArrayRef<RewrittenOp> glue,
                  const KernelPlan &plan, PhysicalMeshOp mesh,
                  Value partitionId, IRMapping &local, Attribute tag) {
    if (glue.empty())
      return true;
    GlueBoundary boundary = getGlueBoundary(glue);
    llvm::SetVector<Value> &read = boundary.read;
    SmallVector<Value> &yielded = boundary.yielded;
    SmallVector<Type> resultTypes =
        llvm::map_to_vector(yielded, [&](Value value) -> Type {
          return getGlueResultType(glue, value);
        });

    Location loc = plan.kernel->getLoc();
    DistributedKernelOp kernel = buildLocalKernel(
        builder, loc,
        llvm::map_to_vector(read,
                            [&](Value value) { return local.lookup(value); }),
        resultTypes, tag);
    Block *body = &kernel.getBody().front();
    OpBuilder bodyBuilder = OpBuilder::atBlockBegin(body);
    IRMapping mapping;
    mapping.map(read.getArrayRef(), body->getArguments());
    // Every glue op lowers on the kernel's mesh, so one decoding serves them
    // all. It is erased again below when no glue op reads it.
    SmallVector<Value> coordinates = decodeDeviceCoordinates(
        bodyBuilder, loc, plan.assignment.mesh.digits, getPhysicalAxes(mesh));
    SmallVector<Operation *> decoding =
        llvm::map_to_vector(*body, [](Operation &op) { return &op; });
    if (failed(emitGlueOps(bodyBuilder, glue, mesh, coordinates, mapping)))
      return false;
    for (Operation *op : llvm::reverse(decoding))
      if (op->use_empty())
        op->erase();
    transposeCounts.lowered += countTransposes(kernel);
    bodyBuilder.create<DistributedYieldOp>(
        loc, TypeRange{}, llvm::map_to_vector(yielded, [&](Value value) {
          return mapping.lookup(value);
        }));
    if (partitionId)
      hoistPartitionId(kernel, partitionId);
    local.map(yielded, kernel.getResults());
    return true;
  }

  // The per-device value at function level of what `source` names, for a
  // term whose inputs are `inputs` and whose pieces so far yielded
  // `pieceResults`. A copied op (a constant, an iota) is cloned before
  // `builder`'s insertion point. `source` must not be the partition id, which
  // only runs read, inside their kernels.
  Value resolveSource(OpBuilder &builder, const Source &source,
                      ValueRange inputs,
                      ArrayRef<SmallVector<Value>> pieceResults) {
    if (auto *input = std::get_if<TermInputSource>(&source))
      return inputs[input->index];
    if (auto *output = std::get_if<PieceOutputSource>(&source))
      return pieceResults[output->piece][output->result];
    if (auto *copied = std::get_if<CopiedOpSource>(&source))
      return builder.clone(*copied->value.getOwner())
          ->getResult(copied->value.getResultNumber());
    llvm_unreachable("only a run reads the partition id");
  }

  // Splices one run of a term as a local kernel reading `reads`, its body the
  // run's module, with the partition id read in the body, where a kernel
  // lowered through Shardy reads it too, or, when one is given, as its last
  // operand `partitionId`.
  DistributedKernelOp spliceRun(OpBuilder &builder, Location loc,
                                TermPiece::Run &run, ArrayRef<Source> reads,
                                ValueRange inputs,
                                ArrayRef<SmallVector<Value>> pieceResults,
                                Value partitionId, Attribute tag) {
    auto function = run.kernel->lookupSymbol<func::FuncOp>("kernel");
    SmallVector<Value> operands;
    for (const Source &source : reads)
      if (!std::holds_alternative<PartitionIdSource>(source))
        operands.push_back(
            resolveSource(builder, source, inputs, pieceResults));
    DistributedKernelOp kernel = buildLocalKernel(
        builder, loc, operands, function.getResultTypes(), tag);
    Block *body = &kernel.getBody().front();
    OpBuilder bodyBuilder = OpBuilder::atBlockBegin(body);
    IRMapping mapping;
    auto bodyArguments = body->getArguments().begin();
    for (auto [argument, source] :
         llvm::zip_equal(function.getArguments(), reads))
      mapping.map(argument,
                  std::holds_alternative<PartitionIdSource>(source)
                      ? Value(bodyBuilder.create<stablehlo::PartitionIdOp>(loc))
                      : Value(*bodyArguments++));
    Block &runBody = function.getBody().front();
    for (Operation &op : runBody.without_terminator())
      bodyBuilder.clone(op, mapping);
    bodyBuilder.create<DistributedYieldOp>(
        loc, TypeRange{},
        llvm::map_to_vector(
            runBody.getTerminator()->getOperands(),
            [&](Value value) { return mapping.lookup(value); }));
    if (partitionId)
      hoistPartitionId(kernel, partitionId);
    return kernel;
  }

  // Splices one collective of a term and its await at function level, reading
  // `input`, and returns the spliced collective. A collective lowered on a
  // chunk mesh is rebuilt on `programMesh` without its chunk-axis atoms.
  DistributedCollectiveOp spliceCollective(OpBuilder &builder,
                                           TermPiece::Collective &piece,
                                           PhysicalMeshOp loweringMesh,
                                           PhysicalMeshOp programMesh,
                                           Value input, Attribute tag) {
    if (getChunkAxis(loweringMesh)) {
      CollectiveAndAwait built = buildWithoutChunkAxis(
          builder, piece.op.getLoc(), piece.op, getPhysicalAxes(loweringMesh),
          programMesh, input);
      if (tag)
        built.await->setAttr(kDerivationTermAttrName, tag);
      return built.collective;
    }
    IRMapping mapping;
    mapping.map(piece.op.getInputObject(), input);
    // The axis operands are cloned from the term's scratch module under an
    // IsolatedScopeGuard: at module scope when the nearest isolated op is the
    // module, otherwise (inside a func) right before the collective. They name
    // the mesh by symbol, which the scratch module's copy shares.
    {
      axis::IsolatedScopeGuard isolatedScope(builder);
      for (Value operand : piece.op->getOperands()) {
        [[maybe_unused]] LogicalResult cloned =
            cloneCapturedDefinition(builder, mapping, operand, piece.op);
        assert(succeeded(cloned) &&
               "a collective's axis operands are defined by axis ops");
      }
    }
    auto collective =
        cast<DistributedCollectiveOp>(builder.clone(*piece.op, mapping));
    Operation *await = builder.clone(*piece.await, mapping);
    // The tag of a collective sits on its await (kDerivationTermAttrName).
    if (tag)
      await->setAttr(kDerivationTermAttrName, tag);
    return collective;
  }

  // Splices one communication op of a term at function level, reading
  // `reads`, with a channel handle of its own: XLA pairs the ops that share a
  // channel as one exchange, and a chunked term splices the same op once per
  // copy.
  Operation *spliceCommunication(OpBuilder &builder,
                                 TermPiece::Communication &piece,
                                 ArrayRef<Source> reads, ValueRange inputs,
                                 ArrayRef<SmallVector<Value>> pieceResults) {
    IRMapping mapping;
    for (auto [operand, source] :
         llvm::zip_equal(piece.op->getOperands(), reads))
      mapping.map(operand,
                  resolveSource(builder, source, inputs, pieceResults));
    Operation *spliced = builder.clone(*piece.op, mapping);
    assignFreshChannel(spliced);
    return spliced;
  }

  // Splices `pieces`, lowered on `loweringMesh`, before `builder`'s insertion
  // point, in their order, reading the term's per-device `inputs`, and returns
  // the term's outputs. Runs read `partitionId` when one is given.
  // `pieceOps` receives each piece's run kernel, collective or communication
  // op.
  SmallVector<Value> spliceTerm(OpBuilder &builder, Location loc,
                                TermPieces &pieces, ValueRange inputs,
                                PhysicalMeshOp loweringMesh,
                                PhysicalMeshOp programMesh, Value partitionId,
                                Attribute tag,
                                SmallVectorImpl<Operation *> &pieceOps) {
    SmallVector<SmallVector<Value>> pieceResults;
    for (TermPiece &piece : pieces.pieces) {
      if (auto *run = std::get_if<TermPiece::Run>(&piece.content)) {
        DistributedKernelOp kernel =
            spliceRun(builder, loc, *run, piece.reads, inputs, pieceResults,
                      partitionId, tag);
        pieceOps.push_back(kernel);
        pieceResults.emplace_back(kernel.getResults());
        continue;
      }
      if (auto *communication =
              std::get_if<TermPiece::Communication>(&piece.content)) {
        Operation *spliced = spliceCommunication(
            builder, *communication, piece.reads, inputs, pieceResults);
        pieceOps.push_back(spliced);
        pieceResults.emplace_back(spliced->getResults());
        continue;
      }
      assert(piece.reads.size() == 1 && "a collective reads its input");
      Value input =
          resolveSource(builder, piece.reads.front(), inputs, pieceResults);
      DistributedCollectiveOp collective = spliceCollective(
          builder, std::get<TermPiece::Collective>(piece.content), loweringMesh,
          programMesh, input, tag);
      pieceOps.push_back(collective);
      pieceResults.push_back({getAwait(collective).getValue()});
    }
    return llvm::map_to_vector(pieces.outputs, [&](const Source &source) {
      return resolveSource(builder, source, inputs, pieceResults);
    });
  }

  // A term kernel lowered and cut (see the section comment), ready to be
  // spliced once, or once per chunk.
  struct LoweredTermKernel {
    const RewrittenOp *term;
    // The glue before the term that doesn't fold, spliced as a kernel of its
    // own, and all the glue after it.
    std::vector<RewrittenOp> before;
    ArrayRef<RewrittenOp> after;
    // Per term operand, the glue chain before it that folds; empty for a
    // chain that doesn't, and when none does.
    SmallVector<SmallVector<const RewrittenOp *>> chains;
    // Whether some chain before the term folds into its first run, and
    // whether the glue after it folds into its last.
    bool foldBefore, foldAfter;
    TermPieces pieces;
    // The cut without the glue when some glue folds, for check-lowered-units.
    std::optional<TermPieces> unglued;
    // Where the glue folded before the term puts its outputs in `pieces`'
    // first run (translateGluedRead).
    GlueOutputs glueOutputs;
  };

  // Lowers the term of `plan`'s term kernel on `mesh` and cuts it, with the
  // glue folded in where it folds. Fails, with the error emitted, when the
  // term's or a reshape's base case does.
  FailureOr<LoweredTermKernel> lowerTermKernel(const KernelPlan &plan,
                                               PhysicalMeshOp mesh) {
    ArrayRef<RewrittenOp> ops = plan.rewritten;
    const RewrittenOp *term = llvm::find_if(
        ops, [](const RewrittenOp &op) { return isKernelTerm(op.op); });
    FailureOr<LoweredTerm> lowered =
        lowerTermPerDevice(*term->entry, term->op, term->assignment, mesh,
                           /*glue=*/nullptr, /*emitDeviceIds=*/true);
    if (failed(lowered))
      return failure();
    TermPieces pieces = cutAtCollectives(std::move(*lowered));
    for (TermPiece &piece : pieces.pieces)
      if (auto *run = std::get_if<TermPiece::Run>(&piece.content))
        transposeCounts.priced += countTransposes(*run->kernel);
    for (const RewrittenOp &op : ops)
      transposeCounts.glue += isa<stablehlo::TransposeOp>(op.op);

    TermGlueShape shape = getTermGlueShape(ops);
    FailureOr<GluedTermCut> cut =
        foldTermGlue(shape, std::move(pieces), mesh, /*emitDeviceIds=*/true);
    if (failed(cut))
      return failure();
    const GlueFolds &folds = cut->folds;
    // Only the chains that fold; the rest is spliced as a glue kernel.
    SmallVector<SmallVector<const RewrittenOp *>> chains;
    if (folds.before)
      for (auto [chain, foldsChain] : llvm::zip(*shape.chains, folds.chains))
        chains.push_back(foldsChain ? chain
                                    : SmallVector<const RewrittenOp *>());
    std::vector<RewrittenOp> unfoldedBefore = getUnfoldedBefore(shape, folds);
    return LoweredTermKernel{term,
                             std::move(unfoldedBefore),
                             shape.after,
                             std::move(chains),
                             folds.before,
                             folds.after,
                             std::move(cut->pieces),
                             std::move(cut->unglued),
                             std::move(cut->glueOutputs)};
  }

  // What splicing a lowered term kernel built.
  struct SplicedTermKernel {
    // Per result of the kernel, its per-device value.
    SmallVector<Value> results;
    // Per piece of the term's cut, its run kernel, collective or
    // communication op.
    SmallVector<Operation *> pieceOps;
    // The term's per-device inputs and outputs.
    SmallVector<Value> termInputs, termOutputs;
  };

  // Splices `lowered`, the term kernel of `plan` lowered on `mesh`, before
  // `builder`'s insertion point, reading `operands` in place of the kernel's.
  // Every kernel it builds reads `partitionId` as its partition id when one is
  // given. Fails, with the error emitted, when a reshape's base case does.
  FailureOr<SplicedTermKernel>
  spliceLoweredTermKernel(OpBuilder &builder, const KernelPlan &plan,
                          LoweredTermKernel &lowered, PhysicalMeshOp mesh,
                          ValueRange operands, Value partitionId) {
    DistributedKernelOp kernel = plan.kernel;
    Block &body = kernel.getBody().front();
    Attribute tag = kernel->getAttr(kDerivationTermAttrName);
    IRMapping local;
    local.map(body.getArguments(), operands);
    if (!spliceGlue(builder, lowered.before, plan, mesh, partitionId, local,
                    tag))
      return failure();
    SplicedTermKernel spliced;
    // A term input whose glue folded is read where its chain starts.
    for (auto [index, operand] :
         llvm::enumerate(lowered.term->op->getOperands())) {
      bool folded = lowered.foldBefore && !lowered.chains[index].empty();
      spliced.termInputs.push_back(local.lookup(
          folded ? lowered.chains[index].front()->op->getOperand(0) : operand));
    }
    const RewrittenOp &last =
        lowered.foldAfter ? lowered.after.back() : *lowered.term;
    spliced.termOutputs = spliceTerm(
        builder, kernel.getLoc(), lowered.pieces, spliced.termInputs, mesh,
        getAssignmentMesh(kernel, plan.assignment, programMesh), partitionId,
        tag, spliced.pieceOps);
    local.map(last.op->getResults(), spliced.termOutputs);
    for (Operation *piece : spliced.pieceOps)
      if (isa<DistributedKernelOp>(piece))
        transposeCounts.lowered += countTransposes(piece);
    if (!lowered.foldAfter && !spliceGlue(builder, lowered.after, plan, mesh,
                                          partitionId, local, tag))
      return failure();
    spliced.results = llvm::map_to_vector(
        body.getTerminator()->getOperands(),
        [&](Value yielded) { return local.lookup(yielded); });
    return spliced;
  }

  // Replaces a term kernel by its glue kernels and its term's pieces (see the
  // section comment). Fails, with the error emitted, when the term's or a
  // reshape's base case does.
  bool spliceTermKernel(const KernelPlan &plan) {
    DistributedKernelOp kernel = plan.kernel;
    PhysicalMeshOp mesh =
        getAssignmentMesh(kernel, plan.assignment, programMesh);
    FailureOr<LoweredTermKernel> lowered = lowerTermKernel(plan, mesh);
    if (failed(lowered))
      return false;
    OpBuilder builder(kernel);
    FailureOr<SplicedTermKernel> spliced =
        spliceLoweredTermKernel(builder, plan, *lowered, mesh,
                                kernel.getArguments(), /*partitionId=*/{});
    if (failed(spliced))
      return false;
    if (isa_and_nonnull<DenseI64ArrayAttr>(
            kernel->getAttr(kDerivationTermAttrName)) &&
        splicedTerms)
      splicedTerms->push_back(
          describeSplicedTerm(plan, *lowered, *spliced, gluedRunsOf(*lowered)));
    for (auto [result, splicedResult] :
         llvm::zip_equal(kernel.getResults(), spliced->results)) {
      assert(splicedResult.getType() == result.getType() &&
             "a term kernel's pieces yield its per-device results");
      result.replaceAllUsesWith(splicedResult);
    }
    kernel.erase();
    return true;
  }

  // The term kernel of `plan`, lowered as `lowered` and spliced as
  // `spliced`, as check-lowered-units reads it back, with `gluedRuns` its runs
  // holding folded glue. A kernel the manifest didn't tag has unit and term
  // -1.
  static SplicedTerm
  describeSplicedTerm(const KernelPlan &plan, const LoweredTermKernel &lowered,
                      const SplicedTermKernel &spliced,
                      SmallVector<SplicedTerm::GluedRun, 2> gluedRuns) {
    DistributedKernelOp kernel = plan.kernel;
    auto tag = dyn_cast_or_null<DenseI64ArrayAttr>(
        kernel->getAttr(kDerivationTermAttrName));
    return SplicedTerm{
        tag ? tag[0] : -1,
        tag ? tag[1] : -1,
        getKindName(lowered.term->op),
        kernel.getLoc(),
        mlir::debugString(
            printTermAssignment(kernel.getContext(), lowered.term->assignment)),
        spliced.pieceOps,
        spliced.termInputs,
        spliced.termOutputs,
        lowered.before.size() + (lowered.foldAfter ? 0 : lowered.after.size()),
        std::move(gluedRuns),
        lowered.glueOutputs};
  }

  static void reportOperandMismatch(DistributedKernelOp kernel, Type actual,
                                    Type perDevice) {
    kernel.emitError() << "this kernel's operand of type " << actual
                       << " doesn't match the per-device type " << perDevice
                       << " of its lowered body's argument";
  }

  bool rewriteKernel(const KernelPlan &plan) {
    DistributedKernelOp kernel = plan.kernel;
    for (auto [result, output] :
         llvm::zip_equal(kernel.getResults(), plan.assignment.outputs))
      result.setType(getLocalType(
          output, cast<RankedTensorType>(result.getType()).getElementType()));
    if (plan.isTermKernel) {
      // The pieces read the operands as they are, so a mistyped one would
      // only surface as a verifier failure on some spliced op.
      for (auto [operand, input] :
           llvm::zip_equal(kernel.getArguments(), plan.assignment.inputs)) {
        Type localType = getLocalType(
            input, cast<RankedTensorType>(operand.getType()).getElementType());
        if (operand.getType() != localType) {
          reportOperandMismatch(kernel, operand.getType(), localType);
          return false;
        }
      }
      return spliceTermKernel(plan);
    }
    for (const RewrittenOp &rewritten : plan.rewritten)
      if (!wrapInManualComputation(rewritten, plan.reading))
        return false;
    if (failed(
            lowerKernelBodyThroughShardy(kernel, shardyOptions, programMesh)))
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
        reportOperandMismatch(kernel, operand.getType(), argument.getType());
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
      auto mesh =
          *resolvePhysicalMesh(collective, layouts.mesh.symbol, programMesh);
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
      // The relaid collective keeps its place in the search's order
      // (distributed-check-order).
      if (Attribute order = await->getAttr(kOrderAttrName))
        if (auto built = moved.getDefiningOp<DistributedAwait>())
          built->setAttr(kOrderAttrName, order);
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

  //===--------------------------------------------------------------------===//
  // Chunked items
  //===--------------------------------------------------------------------===//
  //
  // An item of a chunk run (ChunkAttribute.h) is lowered once, on a chunk
  // mesh (ChunkAxis.h) whose chunk axis, of the item's chunk count `k`, holds
  // its chunk digits (getChunkDigits), one mesh digit each, and the result is
  // emitted once per chunk (ChunkExpansion.h):
  // - an ordinary kernel through the cost path's own lowering
  //   (lowerKernelOnScratch), at the reading holding its digits' slot factors
  //   on the chunk axis;
  // - a term kernel through its base cases, with every body op's assignment
  //   holding the class digit at that tensor's own place: the term's places
  //   come from its kind (termChunkAt), and the glue's follow the slot
  //   factors of the term's input and output digits, since a manifested
  //   term kernel gives one plan digit different slots on its two sides;
  // - an edge collective as the relayout between its layouts with the digits
  //   held on the chunk axis.
  // Copy `j` reads the partition id `id·k + j`, so it decodes the device's
  // own coordinates and chunk coordinate `j`; the copies share one text. A
  // collective lowered on a chunk mesh is rebuilt on the program's mesh
  // without its chunk-axis atoms, which are no-ops: one chunk's collective at
  // the chunk's payload.
  //
  // A count below the digit's extent splits the digit, which the chunk-class
  // rules treat as whole. Holding only its major part preserves what those
  // rules read: which factor holds the digit, and that every tensor holds it
  // at the same position of its global order. So:
  // - a term kernel's base cases admit the same inputs as for a whole digit,
  //   and are asked again in builds with assertions;
  // - an ordinary kernel's lowering asks its own;
  // - a term kernel's glue, which the rules don't judge, holds the digit at
  //   the same position on both sides, so its reshapes' digit sequences agree.
  //   The glue must be a chain on each side of the term, and each glue
  //   sharding must list the digit's slot, for its places to be followed.

  // A chunk mesh of `count` for an item on `mesh`. verifyChunkItem checked the
  // device bound at the count.
  static std::shared_ptr<OwningOpRef<PhysicalMeshOp>>
  buildChunkMesh(PhysicalMeshOp mesh, int64_t count) {
    FailureOr<OwningOpRef<PhysicalMeshOp>> chunkMesh =
        withChunkAxis(mesh, count);
    assert(succeeded(chunkMesh) && "the chunk count is within the bound");
    return std::make_shared<OwningOpRef<PhysicalMeshOp>>(std::move(*chunkMesh));
  }

  // Erases the op defining `value` when nothing reads it, then, in turn, the
  // ops defining its operands that nothing else reads: a copy's partition id
  // when none of its kernels reads it.
  static void eraseIfUnused(Value value) {
    Operation *op = value.getDefiningOp();
    if (!op || !op->use_empty())
      return;
    SmallVector<Value> operands(op->getOperands());
    op->erase();
    for (Value operand : operands)
      eraseIfUnused(operand);
  }

  // The partition id copy `copy` of `count` reads, built before `builder`'s
  // insertion point.
  static Value buildCopyPartitionId(OpBuilder &builder, Location loc,
                                    int64_t count, int64_t copy) {
    Value partitionId = builder.create<stablehlo::PartitionIdOp>(loc);
    return buildChunkPartitionId(builder, loc, partitionId, count, copy);
  }

  // Starts the record of a chunked item for check-lowered-units, when it
  // runs, and returns its index among the records.
  std::optional<size_t> recordItem(ExpandedItem::Kind kind,
                                   const ChunkItem &chunk, Location loc) {
    if (!expandedItems)
      return std::nullopt;
    expandedItems->push_back(ExpandedItem{kind, chunk, loc});
    return expandedItems->size() - 1;
  }

  // Runs `build`, which emits copy `copy` of an item before `builder`'s
  // insertion point and fills in the copy's pieces, then keeps the copy in
  // the item's record `recorded`, when there is one.
  FailureOr<SmallVector<Value>> recordCopy(
      OpBuilder &builder, std::optional<size_t> recorded, int64_t copy,
      function_ref<FailureOr<SmallVector<Value>>(ExpandedItem::Copy &)> build) {
    Block *block = builder.getInsertionBlock();
    Block::iterator point = builder.getInsertionPoint();
    Operation *previous =
        point == block->begin() ? nullptr : &*std::prev(point);
    ExpandedItem::Copy record{copy};
    FailureOr<SmallVector<Value>> results = build(record);
    if (failed(results) || !recorded)
      return results;
    Block::iterator end = builder.getInsertionPoint();
    Operation *first = previous ? previous->getNextNode()
                                : (block->empty() ? nullptr : &block->front());
    Operation *atEnd = end == block->end() ? nullptr : &*end;
    if (first != atEnd) {
      record.first = first;
      record.last = &*std::prev(end);
    }
    (*expandedItems)[*recorded].copies.push_back(std::move(record));
    return results;
  }

  // The geometry of each tensor of `tensors` at its place in `places`.
  static SmallVector<std::optional<ChunkGeometry>>
  geometriesOf(ArrayRef<TensorAssignment> tensors,
               ArrayRef<std::optional<DigitPlace>> places) {
    SmallVector<std::optional<ChunkGeometry>> geometries;
    for (auto [tensor, place] : llvm::zip_equal(tensors, places))
      geometries.push_back(
          place ? std::optional<ChunkGeometry>(getChunkGeometry(tensor, *place))
                : std::nullopt);
    return geometries;
  }

  // The item's operands, results and their per-device types for a kernel.
  static void describeKernelItem(ChunkedItem &item, const KernelPlan &plan) {
    DistributedKernelOp kernel = plan.kernel;
    item.anchor = kernel;
    item.ops = {kernel};
    item.item = *plan.chunk;
    for (auto [operand, input] : llvm::zip_equal(kernel.getArgumentsMutable(),
                                                 plan.assignment.inputs)) {
      item.operands.push_back(&operand);
      item.operandTypes.push_back(getLocalType(
          input,
          cast<RankedTensorType>(operand.get().getType()).getElementType()));
    }
    for (auto [result, output] :
         llvm::zip_equal(kernel.getResults(), plan.assignment.outputs)) {
      item.results.push_back(result);
      item.resultTypes.push_back(getLocalType(
          output, cast<RankedTensorType>(result.getType()).getElementType()));
    }
  }

  // An ordinary kernel's item (see the section comment). Fails, with an error
  // emitted, when its chunk can't be lowered.
  FailureOr<ChunkedItem> lowerChunkedKernel(const KernelPlan &plan) {
    DistributedKernelOp kernel = plan.kernel;
    const ChunkItem &chunk = *plan.chunk;
    int64_t count = chunk.count();
    auto outputShardings = kernel.getOutputShardings().getShardings();
    std::optional<SmallVector<KernelSlotFactor>> factors =
        getChunkFactors(plan.reading, outputShardings.front(),
                        getChunkDigits(plan.assignment.outputs.front(), chunk));
    assert(factors && "verifyChunkItem found the digits' slot factors");
    std::shared_ptr<OwningOpRef<PhysicalMeshOp>> chunkMesh = buildChunkMesh(
        getAssignmentMesh(kernel, plan.assignment, programMesh), count);
    KernelReading onChunkAxis =
        readingOnChunkAxis(plan.reading, *factors, **chunkMesh);
    FailureOr<ScratchKernel> scratch =
        lowerKernelOnScratch(**chunkMesh, kernel, onChunkAxis, shardyOptions);
    if (failed(scratch))
      return failure();

    ChunkedItem item;
    describeKernelItem(item, plan);
    // Each tile's chunks start at its place of the major chunk digit, and
    // verifyChunkItem checked that the others follow it there.
    auto placesOf = [&](ArrayRef<IndexedTensorShardingAttr> shardings) {
      return llvm::map_to_vector(shardings, [&](auto sharding) {
        return getFactorDigit(plan.reading, sharding, factors->front());
      });
    };
    item.operandChunks =
        geometriesOf(plan.assignment.inputs,
                     placesOf(kernel.getArgumentShardings().getShardings()));
    item.resultChunks =
        geometriesOf(plan.assignment.outputs, placesOf(outputShardings));
    std::optional<size_t> recorded =
        recordItem(ExpandedItem::Kind::Kernel, chunk, kernel.getLoc());
    if (recorded) {
      FailureOr<std::string> form =
          subEventQuery->kernelModuleKey(kernel, onChunkAxis, **chunkMesh);
      if (failed(form))
        return failure();
      (*expandedItems)[*recorded].form = std::move(*form);
    }
    auto lowered = std::make_shared<ScratchKernel>(std::move(*scratch));
    item.emit = [this, lowered, chunkMesh, kernel, count,
                 recorded](OpBuilder &builder, int64_t copy,
                           ValueRange inputs) -> FailureOr<SmallVector<Value>> {
      return recordCopy(builder, recorded, copy,
                        [&](ExpandedItem::Copy &record) {
                          return emitKernelCopy(builder, *lowered, kernel,
                                                count, copy, inputs, record);
                        });
    };
    return item;
  }

  // Emits copy `copy` of `count` of the ordinary kernel `kernel`, lowered on
  // its chunk mesh as `lowered`, reading `inputs`, and fills in `record`.
  static FailureOr<SmallVector<Value>>
  emitKernelCopy(OpBuilder &builder, ScratchKernel &lowered,
                 DistributedKernelOp kernel, int64_t count, int64_t copy,
                 ValueRange inputs, ExpandedItem::Copy &record) {
    DistributedKernelOp chunkKernel = lowered.kernel;
    Location loc = kernel.getLoc();
    SmallVector<Value> operands(inputs);
    // The lowering hoisted a partition id it reads into a last argument.
    if (chunkKernel.getArguments().size() > inputs.size()) {
      record.partitionId = buildCopyPartitionId(builder, loc, count, copy);
      operands.push_back(record.partitionId);
    }
    assert(llvm::equal(ValueRange(operands).getTypes(),
                       chunkKernel.getArguments().getTypes()) &&
           "a whole tile's chunk has the chunk lowering's type");
    // A body reading a value defined outside the kernel reads a copy of its
    // definition made before the copy.
    IRMapping mapping;
    llvm::SetVector<Value> captured;
    getUsedValuesDefinedAbove(chunkKernel.getBody(), captured);
    for (Value value : captured)
      if (failed(cloneCapturedDefinition(builder, mapping, value, kernel)))
        return failure();
    DistributedKernelOp copied = buildLocalKernel(
        builder, loc, operands, chunkKernel.getResultTypes(), Attribute());
    Block &source = chunkKernel.getBody().front();
    Block &body = copied.getBody().front();
    mapping.map(source.getArguments(), body.getArguments());
    OpBuilder bodyBuilder = OpBuilder::atBlockEnd(&body);
    for (Operation &op : source)
      bodyBuilder.clone(op, mapping);
    record.pieces = {copied};
    return SmallVector<Value>(copied.getResults());
  }

  // A term kernel's item (see the section comment). Each chunk digit is
  // followed on its own, and every op holds them together. Fails, with an
  // error emitted, when
  // - a chunk digit on a tensor of its term is a dimension's remainder,
  //   which no slot holds, so the glue can't follow it;
  // - its glue isn't a chain on each side of the term;
  // - a glue sharding doesn't list the slot holding a digit on its side;
  // - a tile of the kernel doesn't hold the digits one after another
  //   (chunkAdjacencyRejection), so its chunks aren't one slice of it;
  // - the chunk can't be lowered.
  FailureOr<ChunkedItem> lowerChunkedTermKernel(const KernelPlan &plan) {
    DistributedKernelOp kernel = plan.kernel;
    const KernelReading &reading = plan.reading;
    const ChunkItem &chunk = *plan.chunk;
    int64_t count = chunk.count();
    PhysicalMeshOp mesh =
        getAssignmentMesh(kernel, plan.assignment, programMesh);
    const RewrittenOp &term =
        *llvm::find_if(plan.rewritten, [](const RewrittenOp &op) {
          return isKernelTerm(op.op);
        });
    // verifyChunkItem accepts a chunk only of a distributed.Term's kernel.
    auto termOp = cast<TermOp>(term.op);
    auto shardingsOf = [](Operation *op, bool isOutput) {
      return op
          ->getAttrOfType<IndexedTensorShardingPerValueAttr>(
              isOutput ? kOutputShardings : kArgumentShardings)
          .getShardings();
    };

    // The term's chunk members, at the term's places of the kernel's chunk
    // digits.
    SmallVector<ChunkDigit> digits =
        getChunkDigits(plan.assignment.outputs.front(), chunk);
    std::optional<SmallVector<KernelSlotFactor>> outputFactors =
        getChunkFactors(reading,
                        kernel.getOutputShardings().getShardings().front(),
                        digits);
    assert(outputFactors && "verifyChunkItem found the digits' slot factors");
    SmallVector<DigitPlace> termPlaces;
    for (KernelSlotFactor factor : *outputFactors) {
      std::optional<DigitPlace> place =
          getFactorDigit(reading, shardingsOf(termOp, true).front(), factor);
      assert(place && "verifyChunkItem found the term's places of the digits");
      termPlaces.push_back(*place);
    }
    std::variant<SmallVector<TermChunk>, std::string> termMembers =
        getTermChunkMembers(*term.entry, termOp, termOp.getRoles(),
                            termOp.getParamsAttr(), term.assignment, mesh,
                            termPlaces, digits);
    assert(std::holds_alternative<SmallVector<TermChunk>>(termMembers) &&
           "verifyChunkItem accepted the term's chunk");
    const SmallVector<TermChunk> &members =
        std::get<SmallVector<TermChunk>>(termMembers);

    // Per member, the slot factor of its class digit on every body value,
    // followed from each term tensor through the glue on its side.
    SmallVector<llvm::DenseMap<Value, KernelSlotFactor>> factorOf(
        members.size());
    auto factorAt = [&](bool isOutput, size_t position,
                        DigitPlace place) -> std::optional<KernelSlotFactor> {
      std::optional<KernelSlotFactor> factor = getDigitFactor(
          reading, shardingsOf(termOp, isOutput)[position], place);
      if (!factor)
        emitChunkError(kernel)
            << "a chunk digit on " << (isOutput ? "output " : "input ")
            << position
            << " of the kernel's term is its dimension's remainder, which no "
               "slot holds, so the glue around the term can't follow it";
      return factor;
    };
    // The members' factors on the term's tensor `position`, or failure with
    // an error emitted.
    auto factorsAt = [&](bool isOutput, size_t position)
        -> FailureOr<SmallVector<std::optional<KernelSlotFactor>>> {
      SmallVector<std::optional<KernelSlotFactor>> factors;
      for (const TermChunk &member : members) {
        std::optional<DigitPlace> place =
            (isOutput ? member.outputs : member.inputs)[position];
        std::optional<KernelSlotFactor> factor;
        if (place && !(factor = factorAt(isOutput, position, *place)))
          return failure();
        factors.push_back(factor);
      }
      return factors;
    };
    auto record = [&](Value value,
                      ArrayRef<std::optional<KernelSlotFactor>> factors) {
      for (auto [map, factor] : llvm::zip_equal(factorOf, factors))
        if (factor)
          map[value] = *factor;
    };
    // Each side's glue is a chain: from a kernel argument to a term input,
    // and from a term output to the kernel's yield, each value read once.
    llvm::DenseSet<Value> onChains;
    auto chainRejected = [&]() {
      emitChunkError(kernel)
          << "the kernel's glue isn't a chain on each side of its term, "
             "which its chunk's glue places follow";
      return failure();
    };
    for (size_t position = 0; position < termOp->getNumOperands(); ++position) {
      FailureOr<SmallVector<std::optional<KernelSlotFactor>>> factors =
          factorsAt(/*isOutput=*/false, position);
      if (failed(factors))
        return failure();
      for (Value value = termOp->getOperand(position);;) {
        if (!onChains.insert(value).second || !value.hasOneUse())
          return chainRejected();
        record(value, *factors);
        Operation *producer = value.getDefiningOp();
        if (!producer)
          break;
        value = producer->getOperand(0);
      }
    }
    for (size_t position = 0; position < termOp->getNumResults(); ++position) {
      FailureOr<SmallVector<std::optional<KernelSlotFactor>>> factors =
          factorsAt(/*isOutput=*/true, position);
      if (failed(factors))
        return failure();
      for (Value value = termOp->getResult(position);;) {
        if (!onChains.insert(value).second || !value.hasOneUse())
          return chainRejected();
        record(value, *factors);
        Operation *user = *value.getUsers().begin();
        if (isa<DistributedYieldOp>(user))
          break;
        value = user->getResult(0);
      }
    }
    for (const RewrittenOp &op : plan.rewritten)
      if (&op != &term && !onChains.contains(op.op->getResult(0)))
        return chainRejected();

    // Per member, the place of its class digit on a body value whose
    // sharding is `sharding`, or none when the value doesn't carry it. A
    // value on a chunked chain whose sharding doesn't list a member's slot
    // factor is an error, reported once; `unlisted` records it.
    bool unlisted = false;
    auto placesOf = [&](Value value, IndexedTensorShardingAttr sharding) {
      SmallVector<std::optional<DigitPlace>> places;
      for (const llvm::DenseMap<Value, KernelSlotFactor> &map : factorOf) {
        auto found = map.find(value);
        std::optional<DigitPlace> place;
        if (found != map.end()) {
          place = getFactorDigit(reading, sharding, found->second);
          if (!place && !unlisted) {
            emitChunkError(kernel)
                << "a sharding of the kernel's glue doesn't list the slot "
                   "that holds a chunk digit on the term's side of it";
            unlisted = true;
          }
        }
        places.push_back(place);
      }
      return places;
    };
    // The members with their places on an op's tensors: per tensor, each
    // member's place.
    auto membersAt = [&](ArrayRef<SmallVector<std::optional<DigitPlace>>>
                             inputs,
                         ArrayRef<SmallVector<std::optional<DigitPlace>>>
                             outputs) {
      SmallVector<TermChunk> placed;
      for (auto [index, member] : llvm::enumerate(members)) {
        TermChunk &at = placed.emplace_back(TermChunk{member.extent, {}, {}});
        for (ArrayRef<std::optional<DigitPlace>> places : inputs)
          at.inputs.push_back(places[index]);
        for (ArrayRef<std::optional<DigitPlace>> places : outputs)
          at.outputs.push_back(places[index]);
      }
      return placed;
    };

    // Every body op's assignment, and the kernel's, with the chunk digits
    // taken (the last perhaps in part) and held on the chunk axis.
    std::shared_ptr<OwningOpRef<PhysicalMeshOp>> chunkMesh =
        buildChunkMesh(mesh, count);
    size_t chunkAxis = *getChunkAxis(**chunkMesh);
    auto chunkAt = [&](TermAssignment assignment, ArrayRef<TermChunk> placed) {
      SmallVector<TermChunk> taken = takeChunkDigits(assignment, placed);
      return chunkTermAssignment(assignment, taken, chunkAxis);
    };
    auto chunked = std::make_shared<KernelPlan>(
        KernelPlan{kernel, reading, {}, {}, /*isTermKernel=*/true, chunk});
    for (const RewrittenOp &op : plan.rewritten) {
      SmallVector<TermChunk> placed = members;
      if (&op != &term)
        placed = membersAt(
            {placesOf(op.op->getOperand(0), shardingsOf(op.op, false).front())},
            {placesOf(op.op->getResult(0), shardingsOf(op.op, true).front())});
      if (unlisted)
        return failure();
      TermAssignment assignment = chunkAt(op.assignment, placed);
      assert((!op.entry || !op.entry->admits ||
              op.entry->admits(op.op, assignment)) &&
             "a base case admits the chunk of a split digit");
      chunked->rewritten.push_back({op.op, op.entry, std::move(assignment)});
    }
    Block &body = kernel.getBody().front();
    SmallVector<SmallVector<std::optional<DigitPlace>>> kernelInputs,
        kernelOutputs;
    for (auto [argument, sharding] : llvm::zip_equal(
             body.getArguments(), kernel.getArgumentShardings().getShardings()))
      kernelInputs.push_back(placesOf(argument, sharding));
    for (auto [yielded, sharding] :
         llvm::zip_equal(body.getTerminator()->getOperands(),
                         kernel.getOutputShardings().getShardings()))
      kernelOutputs.push_back(placesOf(yielded, sharding));
    if (unlisted)
      return failure();
    // The expansion slices the kernel's tiles, so each holds the chunk digits
    // as one contiguous range, as its first output does.
    for (auto [isOutput, tensors, places] :
         {std::make_tuple(false, ArrayRef(plan.assignment.inputs),
                          ArrayRef(kernelInputs)),
          std::make_tuple(true, ArrayRef(plan.assignment.outputs),
                          ArrayRef(kernelOutputs))})
      for (auto [position, tensor, tensorPlaces] :
           llvm::enumerate(tensors, places))
        if (std::optional<std::string> rejection =
                chunkAdjacencyRejection(tensor, tensorPlaces, digits))
          return emitChunkError(kernel)
                 << "the kernel isn't an independent chunk along the digit: "
                 << (isOutput ? "output " : "input ") << position << " "
                 << *rejection;
    chunked->assignment =
        chunkAt(plan.assignment, membersAt(kernelInputs, kernelOutputs));

    FailureOr<LoweredTermKernel> lowered =
        lowerTermKernel(*chunked, **chunkMesh);
    if (failed(lowered))
      return failure();

    ChunkedItem item;
    describeKernelItem(item, plan);
    // Each tile's chunks start at its place of the major chunk digit.
    auto majorPlaces =
        [](ArrayRef<SmallVector<std::optional<DigitPlace>>> places) {
          return llvm::map_to_vector(
              places, [](ArrayRef<std::optional<DigitPlace>> perMember) {
                return perMember.front();
              });
        };
    item.operandChunks =
        geometriesOf(plan.assignment.inputs, majorPlaces(kernelInputs));
    item.resultChunks =
        geometriesOf(plan.assignment.outputs, majorPlaces(kernelOutputs));
    SmallVector<Type> copyTypes;
    for (auto [operand, input] :
         llvm::zip_equal(kernel.getArguments(), chunked->assignment.inputs))
      copyTypes.push_back(getLocalType(
          input, cast<RankedTensorType>(operand.getType()).getElementType()));
    auto loweredKernel =
        std::make_shared<LoweredTermKernel>(std::move(*lowered));
    std::optional<size_t> recorded =
        recordItem(ExpandedItem::Kind::TermKernel, chunk, kernel.getLoc());
    if (recorded) {
      ExpandedItem &expanded = (*expandedItems)[*recorded];
      if (auto tag = dyn_cast_or_null<DenseI64ArrayAttr>(
              kernel->getAttr(kDerivationTermAttrName))) {
        expanded.unit = tag[0];
        expanded.termIndex = tag[1];
      }
      expanded.termKind = termOp.getKind().str();
      expanded.wholeAssignment = mlir::debugString(
          printTermAssignment(kernel.getContext(), term.assignment));
      if (failed(recordTermSubEvent(expanded, *loweredKernel, **chunkMesh)))
        return failure();
    }
    item.emit = [this, chunked, loweredKernel, chunkMesh, copyTypes, count,
                 recorded](OpBuilder &builder, int64_t copy,
                           ValueRange inputs) -> FailureOr<SmallVector<Value>> {
      return recordCopy(
          builder, recorded, copy,
          [&](ExpandedItem::Copy &record) -> FailureOr<SmallVector<Value>> {
            DistributedKernelOp kernel = chunked->kernel;
            assert(llvm::equal(inputs.getTypes(), copyTypes) &&
                   "a whole tile's chunk has the chunk lowering's type");
            Value partitionId =
                buildCopyPartitionId(builder, kernel.getLoc(), count, copy);
            // Each chunk copy would add the term kernel's transposes to the
            // statistic, so the count is taken once, as for an unchunked
            // kernel.
            size_t loweredTransposes = transposeCounts.lowered;
            FailureOr<SplicedTermKernel> spliced =
                spliceLoweredTermKernel(builder, *chunked, *loweredKernel,
                                        **chunkMesh, inputs, partitionId);
            if (failed(spliced))
              return failure();
            if (copy > 0)
              transposeCounts.lowered = loweredTransposes;
            if (recorded) {
              record.partitionId =
                  partitionId.use_empty() ? Value() : partitionId;
              record.pieces = spliced->pieceOps;
              record.term =
                  describeSplicedTerm(*chunked, *loweredKernel, *spliced,
                                      (*expandedItems)[*recorded].gluedRuns);
              record.term->partitionId = record.partitionId;
            }
            eraseIfUnused(partitionId);
            return std::move(spliced->results);
          });
    };
    return item;
  }

  // Fills in `expanded`'s sub-event: the term of the chunked term kernel
  // `lowered`, lowered on `chunkMesh` as the cost path lowers one chunk of
  // it (lns::ChunkPricer), and the runs with folded glue its copies share.
  // Fails with errors emitted.
  LogicalResult recordTermSubEvent(ExpandedItem &expanded,
                                   const LoweredTermKernel &lowered,
                                   PhysicalMeshOp chunkMesh) {
    const RewrittenOp &term = *lowered.term;
    std::shared_ptr<const CostCache::UnitEntry::Cut> cut;
    if (failed(subEventQuery->lowerTerm(*term.entry, term.op, term.assignment,
                                        /*dumpStem=*/"",
                                        /*parts=*/nullptr, &cut, chunkMesh)))
      return failure();
    CostCache::UnitEntry::Term priced;
    priced.kind = getKindName(term.op);
    priced.assignment = mlir::debugString(
        printTermAssignment(term.op->getContext(), term.assignment));
    priced.cut = std::move(cut);
    expanded.term = std::move(priced);
    expanded.gluedRuns = gluedRunsOf(lowered);
    return success();
  }

  // The runs of `lowered`'s cut that hold folded glue, each with its module
  // as spliced and as cut without the glue, copied.
  static SmallVector<SplicedTerm::GluedRun, 2>
  gluedRunsOf(const LoweredTermKernel &lowered) {
    const TermPieces &pieces = lowered.pieces;
    // The two cuts' pieces correspond one to one (haveSamePieces), so an
    // index names the same run in each. A single run holding the glue of
    // both sides is listed once.
    auto module = [](const TermPieces &cut, size_t index) {
      ModuleOp run =
          *std::get<TermPiece::Run>(cut.pieces[index].content).kernel;
      return std::make_shared<OwningOpRef<ModuleOp>>(run.clone());
    };
    SmallVector<SplicedTerm::GluedRun, 2> runs;
    auto add = [&](size_t index) {
      runs.push_back(
          {index, module(pieces, index), module(*lowered.unglued, index)});
    };
    if (lowered.foldBefore)
      add(0);
    if (lowered.foldAfter && (!lowered.foldBefore || pieces.pieces.size() > 1))
      add(pieces.pieces.size() - 1);
    return runs;
  }

  // An edge collective's item (see the section comment). Fails, with an error
  // emitted, when its chunk's collective can't be built.
  FailureOr<ChunkedItem> lowerChunkedEdge(const CollectivePlan &plan) {
    DistributedCollectiveOp collective = plan.collective;
    DistributedAwait await = getAwait(collective);
    const CollectiveLayouts &layouts = plan.layouts;
    const ChunkItem &chunk = *plan.chunk;
    int64_t count = chunk.count();
    auto mesh =
        *resolvePhysicalMesh(collective, layouts.mesh.symbol, programMesh);
    std::optional<SmallVector<TermChunk>> members = getEdgeChunkMembers(
        layouts.input, layouts.output, getChunkDigits(layouts.output, chunk));
    assert(members &&
           "verifyChunkItem found the digits unmoved on both layouts");

    TermAssignment whole{layouts.mesh, {layouts.input}, {layouts.output}};
    std::shared_ptr<OwningOpRef<PhysicalMeshOp>> chunkMesh =
        buildChunkMesh(mesh, count);
    // The chunk digits are appended as the last mesh digits, so the
    // reduction's digit indices stay valid.
    SmallVector<TermChunk> taken = takeChunkDigits(whole, *members);
    TermAssignment chunked =
        chunkTermAssignment(whole, taken, *getChunkAxis(**chunkMesh));
    Type elementType =
        cast<RankedTensorType>(collective.getInputObject().getType())
            .getElementType();
    RankedTensorType inputType =
        getLocalType(chunked.inputs.front(), elementType);
    RankedTensorType outputType =
        getLocalType(chunked.outputs.front(), elementType);

    std::optional<RelayoutReduction> reduction;
    if (!layouts.reducedDigits.empty())
      reduction.emplace(layouts.reducedDigits, *plan.reductionBody);
    std::optional<size_t> recorded =
        recordItem(ExpandedItem::Kind::Edge, chunk, await.getLoc());
    if (recorded) {
      FailureOr<std::string> form = chunkCollectiveForm(
          **chunkMesh, chunked, elementType, collective.getLoc(), reduction);
      if (failed(form))
        return failure();
      (*expandedItems)[*recorded].form = std::move(*form);
    }

    // The chunk's collective, built on the chunk mesh in scratch IR; none
    // when the edge moves nothing.
    std::shared_ptr<LoweredTerm> scratch;
    if (!sameTensorAssignment(layouts.input, layouts.output) ||
        !layouts.reducedDigits.empty()) {
      FailureOr<LoweredTerm> built = emitOnScratch(
          **chunkMesh, chunked.mesh.digits, inputType, collective.getLoc(),
          [&](LoweringContext &context,
              ValueRange inputs) -> FailureOr<SmallVector<Value>> {
            FailureOr<Value> moved = buildRelayoutCollective(
                context.builder, context.loc, **chunkMesh, chunked.mesh,
                chunked.inputs.front(), chunked.outputs.front(), inputs[0],
                outputType, reduction);
            if (failed(moved))
              return failure();
            return SmallVector<Value>{*moved};
          });
      if (failed(built))
        return failure();
      scratch = std::make_shared<LoweredTerm>(std::move(*built));
    }

    ChunkedItem item;
    item.anchor = await;
    item.ops = {collective, await};
    item.item = chunk;
    item.isCollective = true;
    item.operands = {&collective.getInputObjectMutable()};
    item.operandTypes = {getLocalType(layouts.input, elementType)};
    item.operandChunks = {
        getChunkGeometry(layouts.input, *members->front().inputs.front())};
    item.results = {await.getValue()};
    item.resultTypes = {getLocalType(layouts.output, elementType)};
    item.resultChunks = {getChunkGeometry(layouts.output, chunk.place)};
    item.emit = [this, scratch, chunkMesh, mesh, inputType,
                 loc = await.getLoc(),
                 recorded](OpBuilder &builder, int64_t copy,
                           ValueRange inputs) -> FailureOr<SmallVector<Value>> {
      return recordCopy(
          builder, recorded, copy,
          [&](ExpandedItem::Copy &record) -> FailureOr<SmallVector<Value>> {
            Value input = inputs.front();
            assert(input.getType() == inputType &&
                   "a whole tile's chunk has the chunk collective's type");
            if (!scratch)
              return SmallVector<Value>{input};
            DistributedCollectiveOp source;
            scratch->function.walk(
                [&](DistributedCollectiveOp op) { source = op; });
            CollectiveAndAwait built = buildWithoutChunkAxis(
                builder, loc, source, getPhysicalAxes(**chunkMesh), mesh,
                input);
            record.pieces = {built.collective};
            return SmallVector<Value>{built.await.getValue()};
          });
    };
    return item;
  }

  // The normal form of one chunk's collective as the cost path plans it
  // (lns::ChunkPricer): the collective between the layouts of `chunked`, on
  // `chunkMesh`, without its chunk-axis atoms; empty when it moves nothing.
  // Fails with an error emitted when it can't be built.
  static FailureOr<std::string>
  chunkCollectiveForm(PhysicalMeshOp chunkMesh, const TermAssignment &chunked,
                      Type elementType, Location loc,
                      const std::optional<RelayoutReduction> &reduction) {
    FailureOr<std::optional<NormalizedCollective>> form = collectiveFromLayouts(
        chunkMesh, chunked.mesh, chunked.inputs.front(),
        chunked.outputs.front(), elementType, loc, reduction);
    if (failed(form))
      return failure();
    if (!*form)
      return std::string();
    return describeNormalizedCollective(
        withoutChunkAxis(std::move(**form), *getChunkAxis(chunkMesh)));
  }

  // The chunked item of `planned`, lowered, or none when it is no item.
  FailureOr<std::optional<ChunkedItem>>
  lowerChunkedItem(const PlannedOp &planned) {
    auto lift = [](FailureOr<ChunkedItem> item)
        -> FailureOr<std::optional<ChunkedItem>> {
      if (failed(item))
        return failure();
      return std::optional<ChunkedItem>(std::move(*item));
    };
    if (auto *kernel = std::get_if<KernelPlan>(&planned);
        kernel && kernel->chunk)
      return lift(kernel->isTermKernel ? lowerChunkedTermKernel(*kernel)
                                       : lowerChunkedKernel(*kernel));
    if (auto *collective = std::get_if<CollectivePlan>(&planned);
        collective && collective->chunk)
      return lift(lowerChunkedEdge(*collective));
    return std::optional<ChunkedItem>();
  }

  // Rewrites the readings that are no chunked item, and expands those that
  // are, in groups of consecutive items of one run in one block.
  bool rewriteWithChunks(const Readings &readings) {
    // Every item is lowered and the runs checked before anything changes.
    std::vector<ChunkedItem> items;
    SmallVector<int64_t> itemOf;
    for (const PlannedOp &planned : readings) {
      FailureOr<std::optional<ChunkedItem>> item = lowerChunkedItem(planned);
      if (failed(item))
        return false;
      itemOf.push_back(*item ? (int64_t)items.size() : -1);
      if (*item)
        items.push_back(std::move(**item));
    }
    assert((!expandedItems || expandedItems->size() == items.size()) &&
           "every chunked item is recorded, in order");
    if (failed(checkChunkRuns(items)))
      return false;

    ChunkExpander expander(items);
    // An anchor that only passes chunks through is neither rewritten nor
    // parts the items around it.
    auto isPassedThrough = [&](size_t index) {
      auto *anchor = std::get_if<AnchorPlan>(&readings[index]);
      return anchor && expander.isTransparent(anchor->anchor);
    };
    bool ok = true;
    int64_t groups = 0;
    for (size_t index = 0; index < readings.size();) {
      if (isPassedThrough(index)) {
        ++index;
        continue;
      }
      if (itemOf[index] < 0) {
        ok &= rewriteOne(readings[index++]);
        continue;
      }
      const ChunkedItem &first = items[itemOf[index]];
      SmallVector<const ChunkedItem *> group{&first};
      for (++index; index < readings.size(); ++index) {
        if (isPassedThrough(index))
          continue;
        if (itemOf[index] < 0)
          break;
        const ChunkedItem &next = items[itemOf[index]];
        if (next.item.run != first.item.run ||
            next.ops.front()->getBlock() != first.ops.front()->getBlock())
          break;
        group.push_back(&next);
      }
      // The records are kept in the order of the items.
      if (expandedItems)
        for (const ChunkedItem *item : group)
          (*expandedItems)[item - items.data()].group = groups;
      ++groups;
      if (failed(expander.expand(group)))
        return false;
    }
    expander.eraseExpanded();
    chunkJoins.assign(expander.getJoins().begin(), expander.getJoins().end());
    return ok;
  }
};

//===----------------------------------------------------------------------===//
// check-lowered-units
//===----------------------------------------------------------------------===//

using RecordedPiece = CostCache::UnitEntry::Piece;

// What check-lowered-units found, for the pass's statistics.
struct CheckCounts {
  size_t termsChecked = 0;
  size_t unitsSkipped = 0;
  size_t chunkItemsChecked = 0;
};

// The (count, chunk) of a chunk copy's partition id `id * count + chunk`
// (buildChunkPartitionId); none when `value` isn't of that form.
std::optional<std::pair<int64_t, int64_t>> readCopyPartitionId(Value value) {
  auto add = value.getDefiningOp<stablehlo::AddOp>();
  auto scaled = add ? add.getLhs().getDefiningOp<stablehlo::MulOp>() : nullptr;
  APInt count, chunk;
  if (!scaled || !scaled.getLhs().getDefiningOp<stablehlo::PartitionIdOp>() ||
      !matchPattern(scaled.getRhs(), m_ConstantInt(&count)) ||
      !matchPattern(add.getRhs(), m_ConstantInt(&chunk)))
    return std::nullopt;
  return std::make_pair((int64_t)count.getZExtValue(),
                        (int64_t)chunk.getZExtValue());
}

// A chunked item as the check's messages name it.
std::string describeChunkItem(const ExpandedItem &item) {
  return "the chunk item of run " + std::to_string(item.item.run) +
         " at stage " + std::to_string(item.item.stage) + ", position " +
         std::to_string(item.item.position);
}

// Compares each spliced term with the term of the entry its unit was
// manifested from (see the pass description). The lowered side is read back
// from the IR rather than from the cut the rewrite spliced, so that a wrong
// operand, a dropped piece or a changed kernel body all show.
class LoweredUnitsCheck {
public:
  // `mutations` (mutate-lowered-units) are applied in order, one each: those
  // named `chunk-...` to the chunked items, the others to the checked terms.
  LoweredUnitsCheck(ModuleOp module, ArrayRef<StringRef> mutations)
      : module(module), simplifier(module.getContext()) {
    for (StringRef mutation : mutations)
      (mutation.starts_with("chunk-") ? chunkMutations : this->mutations)
          .push_back(mutation);
  }

  // Reports every mismatch, every priced term no lowered term was compared
  // with, and a remark per unit. `record` is the manifest's, none when it kept
  // no entries. Fails when a term mismatches or goes uncompared, or a kernel's
  // module can't be built.
  // A chunked term kernel among `expanded` is compared here by its kind and
  // its assignment before chunking; runChunks compares its copies with its
  // sub-events.
  LogicalResult run(ArrayRef<SplicedTerm> spliced,
                    ArrayRef<ExpandedItem> expanded,
                    const std::optional<CostCache::ManifestedUnits> &record,
                    CheckCounts &counts) {
    std::map<int64_t, SmallVector<const SplicedTerm *>> byUnit;
    for (const SplicedTerm &term : spliced)
      byUnit[term.unit].push_back(&term);
    std::map<int64_t, SmallVector<const ExpandedItem *>> chunkedByUnit;
    for (const ExpandedItem &item : expanded)
      if (item.unit >= 0) {
        chunkedByUnit[item.unit].push_back(&item);
        byUnit[item.unit];
      }
    bool ok = true;
    for (auto &[unit, terms] : byUnit) {
      ArrayRef<const ExpandedItem *> chunkedTerms = chunkedByUnit[unit];
      // A unit numbered past the record's units was manifested before the run
      // that kept the record (a run that finds no units records none), so it
      // has no entry.
      const CostCache::ManifestedUnits::Unit *manifested =
          record && unit < static_cast<int64_t>(record->units.size())
              ? &record->units[unit]
              : nullptr;
      auto remark = [&] {
        return emitRemark(module.getLoc())
               << "check-lowered-units: unit " << unit << ": ";
      };
      if (!manifested || !manifested->entry) {
        ++counts.unitsSkipped;
        remark() << "no priced entry was kept, so its "
                 << terms.size() + chunkedTerms.size()
                 << " terms are not compared";
        continue;
      }
      const CostCache::UnitEntry &entry = *manifested->entry;
      std::set<unsigned> compared;
      size_t checked = 0, glueOps = 0, gluedRuns = 0;
      for (const SplicedTerm *term : terms) {
        auto pricedIndex = manifested->pricedTerms.find(term->term);
        assert(pricedIndex != manifested->pricedTerms.end() &&
               "a tagged term kernel stands for a priced term of its unit");
        CostCache::UnitEntry::Term priced = entry.terms[pricedIndex->second];
        assert(priced.kind == term->kind && priced.cut &&
               "a fixed or segment plan's kind term records its pieces");
        if (applyMutation(*term, priced))
          continue;
        FailureOr<SmallVector<std::string>> mismatches = compare(*term, priced);
        if (failed(mismatches))
          return failure();
        compared.insert(pricedIndex->second);
        ++checked;
        glueOps += term->glueOps;
        gluedRuns += term->gluedRuns.size();
        if (mismatches->empty())
          continue;
        ok = false;
        mlir::emitError(term->loc)
            << "check-lowered-units: unit " << unit << "'s term " << term->term
            << " (" << term->kind << ") is not lowered as it was priced: "
            << llvm::join(*mismatches, "; ");
      }
      for (const ExpandedItem *item : chunkedTerms) {
        auto pricedIndex = manifested->pricedTerms.find(item->termIndex);
        assert(pricedIndex != manifested->pricedTerms.end() &&
               "a tagged term kernel stands for a priced term of its unit");
        CostCache::UnitEntry::Term priced = entry.terms[pricedIndex->second];
        applyChunkAssignmentMutation(priced);
        compared.insert(pricedIndex->second);
        ++checked;
        SmallVector<std::string> mismatches;
        if (priced.kind != item->termKind)
          mismatches.push_back("it is a " + item->termKind + ", priced a " +
                               priced.kind);
        else if (priced.assignment != item->wholeAssignment)
          mismatches.push_back("its assignment is " + item->wholeAssignment +
                               ", priced " + priced.assignment);
        if (mismatches.empty())
          continue;
        ok = false;
        mlir::emitError(item->loc)
            << "check-lowered-units: unit " << unit << "'s chunked term "
            << item->termIndex << " (" << item->termKind
            << ") is not lowered as it was priced: "
            << llvm::join(mismatches, "; ");
      }
      counts.termsChecked += checked;
      // A priced kind term whose lowering was not compared would let a unit
      // pass with part of its plan unchecked.
      for (auto [index, priced] : llvm::enumerate(entry.terms)) {
        if (isRelayout(priced.kind) || compared.count(index))
          continue;
        ok = false;
        emitError(module.getLoc())
            << "check-lowered-units: unit " << unit << "'s priced term "
            << index << " (" << priced.kind
            << ") has no lowered term compared with it";
      }
      InFlightDiagnostic unitRemark = remark();
      unitRemark << checked << " terms compared with their priced plan; "
                 << glueOps << " glue ops outside the comparison";
      if (gluedRuns > 0)
        unitRemark << "; " << gluedRuns
                   << " runs hold folded glue and are compared through their "
                      "term emitted without it";
    }
    return success(ok);
  }

  // Compares each chunked item's copies with its sub-events, and the order
  // of each group's copies with chunk-major order (see the pass
  // description). Reports every mismatch; fails when one is found or a
  // kernel's module can't be built.
  // `joins` are the join kernels the expansion built.
  LogicalResult runChunks(MutableArrayRef<ExpandedItem> items,
                          ArrayRef<Operation *> joins, CheckCounts &counts) {
    applyChunkMutations(items);
    bool ok = true;
    std::map<int64_t, SmallVector<const ExpandedItem *>> groups;
    for (const ExpandedItem &item : items) {
      groups[item.group].push_back(&item);
      FailureOr<SmallVector<std::string>> mismatches = compareCopies(item);
      if (failed(mismatches))
        return failure();
      ++counts.chunkItemsChecked;
      if (mismatches->empty())
        continue;
      ok = false;
      mlir::emitError(item.loc)
          << "check-lowered-units: " << describeChunkItem(item)
          << " is not lowered as its sub-events: "
          << llvm::join(*mismatches, "; ");
    }
    for (auto &[group, members] : groups) {
      SmallVector<std::string> mismatches = compareOrder(members, joins);
      if (mismatches.empty())
        continue;
      ok = false;
      mlir::emitError(members.front()->loc)
          << "check-lowered-units: the copies of run "
          << members.front()->item.run
          << " are not in chunk-major order: " << llvm::join(mismatches, "; ");
    }
    return success(ok);
  }

  // Fails, with an error per problem, unless every communication op of the
  // module (each one spliced from a term) has device ids that agree with its
  // summary on the program mesh (checkCommunicationIds) and a channel handle
  // of its own.
  LogicalResult checkCommunication() {
    SmallVector<Operation *> communication;
    module.walk([&](Operation *op) {
      if (op->hasAttr(kCommunicationAttrName))
        communication.push_back(op);
    });
    if (communication.empty())
      return success();
    if (failed(resolveSetup()))
      return failure();
    bool ok = true;
    llvm::DenseMap<int64_t, Operation *> byChannel;
    for (Operation *op : communication) {
      if (std::optional<std::string> mismatch =
              checkCommunicationIds(op, setup->mesh)) {
        ok = false;
        op->emitError() << "check-lowered-units: the device ids disagree "
                           "with the communication summary: "
                        << *mismatch;
      }
      // A missing channel is one of checkCommunicationIds's mismatches.
      auto channel =
          op->getAttrOfType<stablehlo::ChannelHandleAttr>("channel_handle");
      if (channel && !byChannel.try_emplace(channel.getHandle(), op).second) {
        ok = false;
        op->emitError() << "check-lowered-units: two communication ops share "
                           "the channel handle "
                        << channel.getHandle();
      }
    }
    return success(ok);
  }

private:
  // The partition id `copy` of `item` reads in the IR: an ordinary kernel's
  // last operand, or the value a term copy's runs read last.
  static Value readPartitionIdOf(const ExpandedItem &item,
                                 const ExpandedItem::Copy &copy) {
    if (item.kind == ExpandedItem::Kind::Kernel)
      return cast<DistributedKernelOp>(copy.pieces.front())
          .getArguments()
          .back();
    return copy.partitionId;
  }

  // Applies `chunk-assignment`, when it is among the chunk mutations, to
  // `priced`, a chunked term's priced term.
  void applyChunkAssignmentMutation(CostCache::UnitEntry::Term &priced) {
    auto found = llvm::find(chunkMutations, "chunk-assignment");
    if (found == chunkMutations.end())
      return;
    priced.assignment += " (mutated)";
    chunkMutations.erase(found);
  }

  // Applies the chunk mutations other than `chunk-assignment`, each to the
  // first of `items` it applies to, breaking the IR or the record:
  // - `chunk-count` forgets an item's last copy;
  // - `chunk-swap` moves a copy 0 after its copy 1, where nothing reads it in
  //   between;
  // - `chunk-partition` gives an ordinary kernel's copy 0 the partition id of
  //   copy 1;
  // - `chunk-late-edge` moves an edge's copy 0 past the next kernel copy,
  //   when that copy doesn't read it.
  void applyChunkMutations(MutableArrayRef<ExpandedItem> items) {
    auto copyOf = [](ExpandedItem &item,
                     int64_t chunk) -> ExpandedItem::Copy * {
      auto found = llvm::find_if(item.copies, [&](const auto &copy) {
        return copy.chunk == chunk && copy.first;
      });
      return found == item.copies.end() ? nullptr : &*found;
    };
    auto rangeOf = [](const ExpandedItem::Copy &copy) {
      SmallVector<Operation *> ops;
      for (Operation *op = copy.first;; op = op->getNextNode()) {
        ops.push_back(op);
        if (op == copy.last)
          return ops;
      }
    };
    // The first op in the block after `copy` that reads one of its results.
    auto firstReader = [&](const ExpandedItem::Copy &copy) -> Operation * {
      SmallVector<Operation *> ops = rangeOf(copy);
      Operation *first = nullptr;
      for (Operation *op : ops)
        for (Operation *user : op->getUsers()) {
          Operation *reader =
              copy.first->getBlock()->findAncestorOpInBlock(*user);
          if (reader && !llvm::is_contained(ops, reader) &&
              (!first || reader->isBeforeInBlock(first)))
            first = reader;
        }
      return first;
    };
    auto kernelCopyStartingAt =
        [&](Operation *op) -> const ExpandedItem::Copy * {
      for (const ExpandedItem &item : items)
        if (item.kind != ExpandedItem::Kind::Edge)
          for (const ExpandedItem::Copy &copy : item.copies)
            if (copy.first == op)
              return &copy;
      return nullptr;
    };
    for (StringRef mutation : chunkMutations) {
      if (mutation == "chunk-assignment")
        continue;
      for (ExpandedItem &item : items) {
        ExpandedItem::Copy *zero = copyOf(item, 0), *one = copyOf(item, 1);
        if (mutation == "chunk-count" && item.copies.size() > 1) {
          item.copies.pop_back();
          break;
        }
        if (mutation == "chunk-swap" && zero && one) {
          Operation *reader = firstReader(*zero);
          if (reader && !one->last->isBeforeInBlock(reader))
            continue;
          Operation *after = one->last;
          for (Operation *op : rangeOf(*zero)) {
            op->moveAfter(after);
            after = op;
          }
          break;
        }
        if (mutation == "chunk-partition" &&
            item.kind == ExpandedItem::Kind::Kernel && zero &&
            zero->partitionId) {
          auto add =
              readPartitionIdOf(item, *zero).getDefiningOp<stablehlo::AddOp>();
          OpBuilder builder(add);
          add->setOperand(
              1, builder.create<stablehlo::ConstantOp>(
                     add.getLoc(), DenseIntElementsAttr::get(
                                       cast<RankedTensorType>(add.getType()),
                                       APInt(getElementTypeOrSelf(add.getType())
                                                 .getIntOrFloatBitWidth(),
                                             1))));
          break;
        }
        if (mutation == "chunk-late-edge" &&
            item.kind == ExpandedItem::Kind::Edge && zero) {
          // The first kernel copy after the edge's copy, when it doesn't
          // read the edge's copy.
          const ExpandedItem::Copy *passed = nullptr;
          for (Operation *op = zero->last->getNextNode(); op && !passed;
               op = op->getNextNode())
            passed = kernelCopyStartingAt(op);
          Operation *reader = firstReader(*zero);
          if (!passed || (reader && !passed->last->isBeforeInBlock(reader)))
            continue;
          Operation *after = passed->last;
          for (Operation *op : rangeOf(*zero)) {
            op->moveAfter(after);
            after = op;
          }
          break;
        }
      }
    }
    chunkMutations.clear();
  }

  // What differs between `item`'s copies and its sub-events: one copy per
  // chunk, each reading its chunk's partition id where it reads one, and each
  // the item's sub-event.
  FailureOr<SmallVector<std::string>> compareCopies(const ExpandedItem &item) {
    SmallVector<std::string> mismatches;
    int64_t count = item.item.count();
    if ((int64_t)item.copies.size() != count)
      mismatches.push_back(
          "it is lowered as " + std::to_string(item.copies.size()) +
          " copies, priced as " + std::to_string(count) + " sub-events");
    std::set<int64_t> chunks;
    for (const ExpandedItem::Copy &copy : item.copies) {
      std::string name = "chunk " + std::to_string(copy.chunk);
      if (!chunks.insert(copy.chunk).second)
        mismatches.push_back(name + " is lowered twice");
      if (copy.partitionId &&
          readCopyPartitionId(readPartitionIdOf(item, copy)) !=
              std::make_pair(count, copy.chunk))
        mismatches.push_back(name + " doesn't read the partition id id * " +
                             std::to_string(count) + " + " +
                             std::to_string(copy.chunk));
      switch (item.kind) {
      case ExpandedItem::Kind::Kernel: {
        FailureOr<std::string> form =
            textKeyOf(cast<DistributedKernelOp>(copy.pieces.front()));
        if (failed(form))
          return failure();
        if (*form != item.form)
          mismatches.push_back(name +
                               "'s kernel module differs from the priced one");
        break;
      }
      case ExpandedItem::Kind::Edge: {
        if (copy.pieces.empty() != item.form.empty()) {
          mismatches.push_back(name + (copy.pieces.empty()
                                           ? " moves nothing, priced as a "
                                             "collective"
                                           : " is a collective, priced as "
                                             "moving nothing"));
          break;
        }
        if (copy.pieces.empty())
          break;
        FailureOr<std::string> form =
            normalFormOf(cast<DistributedCollectiveOp>(copy.pieces.front()));
        if (failed(form))
          return failure();
        if (*form != item.form)
          mismatches.push_back(name + "'s normal form is\n" + *form +
                               "priced\n" + item.form);
        break;
      }
      case ExpandedItem::Kind::TermKernel: {
        FailureOr<SmallVector<std::string>> termMismatches =
            compare(*copy.term, *item.term);
        if (failed(termMismatches))
          return failure();
        for (const std::string &mismatch : *termMismatches)
          mismatches.push_back(name + ": " + mismatch);
        break;
      }
      }
    }
    return mismatches;
  }

  // What breaks chunk-major order among `members`, the items of one group,
  // whose copies sit in one block. The expected order is rebuilt from the
  // items' attributes and from what each copy reads in the IR, and the
  // copies must be in exactly that order:
  // - kernels (ordinary and term) take turns stage by stage, and within a
  //   stage step by step over the largest count `K` of the stage: an item of
  //   `k` chunks takes its turn at every `K / k`-th step, by position;
  // - a copy whose turn comes before what it reads is there waits, in turn
  //   order, and the item's later copies wait behind it;
  // - after each kernel copy, and before the first, every edge copy whose
  //   input is there follows at once, then the joins whose chunks are all
  //   there, then every waiting copy that is ready. A copy reading a tile
  //   whole through a join is ready once the join is built, which matters
  //   for a reader the same sweep would otherwise reach first.
  // A term kernel's copy, whose pieces are one sub-event, must also be
  // contiguous. An edge's copy that moves nothing emits no op and takes no
  // place in the order.
  SmallVector<std::string> compareOrder(ArrayRef<const ExpandedItem *> members,
                                        ArrayRef<Operation *> joins) {
    struct Placed {
      const ExpandedItem *item;
      const ExpandedItem::Copy *copy;
      size_t first, last;
    };
    SmallVector<Placed> placed;
    llvm::DenseMap<Operation *, size_t> position;
    for (const ExpandedItem *item : members)
      for (const ExpandedItem::Copy &copy : item->copies) {
        if (!copy.first)
          continue;
        if (position.empty())
          for (auto [index, op] : llvm::enumerate(*copy.first->getBlock()))
            position[&op] = index;
        placed.push_back(
            {item, &copy, position.at(copy.first), position.at(copy.last)});
      }
    llvm::sort(placed, [](const Placed &one, const Placed &other) {
      return one.first < other.first;
    });
    auto name = [](const Placed &copy) {
      return "chunk " + std::to_string(copy.copy->chunk) + " of " +
             describeChunkItem(*copy.item);
    };

    // The copies each copy reads, directly or through splits, regroupings
    // and anchors.
    llvm::DenseMap<Operation *, size_t> copyOf;
    for (auto [index, copy] : llvm::enumerate(placed))
      for (Operation *op = copy.copy->first;; op = op->getNextNode()) {
        copyOf[op] = index;
        if (op == copy.copy->last)
          break;
      }
    // A copy reading a tile whole through a join reads the join, which is
    // built once its chunks are all there, after the edge copies they
    // release.
    llvm::DenseMap<Operation *, size_t> joinOf;
    for (Operation *join : joins)
      if (position.count(join))
        joinOf.try_emplace(join, joinOf.size());
    struct Reads {
      SmallVector<size_t> copies, joins;
    };
    auto readsOf = [&](SmallVector<Value> pending, Operation *self) {
      Reads reads;
      llvm::DenseSet<Operation *> visited;
      while (!pending.empty()) {
        Operation *op = pending.pop_back_val().getDefiningOp();
        // Nothing before the group's first copy is a copy.
        if (!op || !position.count(op) ||
            position.at(op) < placed.front().first ||
            !visited.insert(op).second)
          continue;
        if (auto join = joinOf.find(op); join != joinOf.end() && op != self) {
          reads.joins.push_back(join->second);
          continue;
        }
        auto found = copyOf.find(op);
        if (found == copyOf.end())
          llvm::append_range(pending, op->getOperands());
        else if (placed[found->second].copy->first != self)
          reads.copies.push_back(found->second);
      }
      return reads;
    };
    SmallVector<Reads> reads;
    for (const Placed &copy : placed) {
      SmallVector<Value> pending;
      for (Operation *op = copy.copy->first;; op = op->getNextNode()) {
        op->walk([&](Operation *nested) {
          llvm::append_range(pending, nested->getOperands());
        });
        if (op == copy.copy->last)
          break;
      }
      reads.push_back(readsOf(std::move(pending), copy.copy->first));
    }
    SmallVector<Reads> joinReads(joinOf.size());
    for (auto [join, index] : joinOf)
      joinReads[index] = readsOf(SmallVector<Value>(join->getOperands()), join);

    SmallVector<std::string> mismatches;
    for (auto [index, copy] : llvm::enumerate(placed))
      if (copy.item->kind == ExpandedItem::Kind::TermKernel &&
          index + 1 < placed.size() && placed[index + 1].first <= copy.last)
        mismatches.push_back(name(placed[index + 1]) + " is emitted inside " +
                             name(copy));

    // The expected order. A copy with no op (or none recorded) counts as
    // emitted from the start.
    std::map<std::pair<const ExpandedItem *, int64_t>, size_t> placedAt;
    for (auto [index, copy] : llvm::enumerate(placed))
      placedAt[{copy.item, copy.copy->chunk}] = index;
    SmallVector<size_t> expected;
    llvm::DenseSet<size_t> emitted;
    auto emit = [&](const ExpandedItem *item, int64_t chunk) {
      auto found = placedAt.find({item, chunk});
      if (found == placedAt.end() || !emitted.insert(found->second).second)
        return;
      expected.push_back(found->second);
    };
    llvm::DenseSet<size_t> built;
    auto isMet = [&](const Reads &needs) {
      return llvm::all_of(needs.copies,
                          [&](size_t read) { return emitted.count(read); }) &&
             llvm::all_of(needs.joins,
                          [&](size_t join) { return built.count(join); });
    };
    auto isReady = [&](const ExpandedItem *item, int64_t chunk) {
      auto found = placedAt.find({item, chunk});
      return found == placedAt.end() || isMet(reads[found->second]);
    };
    SmallVector<const ExpandedItem *> kernels, edges;
    for (const ExpandedItem *item : members)
      (item->kind == ExpandedItem::Kind::Edge ? edges : kernels)
          .push_back(item);
    auto byPlace = [](const ExpandedItem *one, const ExpandedItem *other) {
      return std::make_pair(one->item.stage, one->item.position) <
             std::make_pair(other->item.stage, other->item.position);
    };
    llvm::stable_sort(kernels, byPlace);
    llvm::stable_sort(edges, byPlace);
    SmallVector<std::pair<const ExpandedItem *, int64_t>> turns;
    for (auto stage = kernels.begin(); stage != kernels.end();) {
      auto end = std::find_if(stage, kernels.end(), [&](auto *item) {
        return item->item.stage != (*stage)->item.stage;
      });
      int64_t steps = 1;
      for (const ExpandedItem *item : llvm::make_range(stage, end))
        steps = std::max(steps, item->item.count());
      for (int64_t step = 0; step < steps; ++step)
        for (const ExpandedItem *item : llvm::make_range(stage, end))
          if (int64_t period = steps / item->item.count(); step % period == 0)
            turns.push_back({item, step / period});
      stage = end;
    }
    llvm::DenseMap<const ExpandedItem *, int64_t> nextEdgeCopy;
    std::deque<std::pair<const ExpandedItem *, int64_t>> waiting;
    auto isWaiting = [&](const ExpandedItem *item) {
      return llvm::any_of(waiting,
                          [&](const auto &turn) { return turn.first == item; });
    };
    auto settle = [&] {
      for (bool progress = true; progress;) {
        progress = false;
        for (bool edgeProgress = true; edgeProgress;) {
          edgeProgress = false;
          for (const ExpandedItem *edge : edges) {
            int64_t &copy = nextEdgeCopy[edge];
            if (copy == edge->item.count() || !isReady(edge, copy))
              continue;
            emit(edge, copy++);
            edgeProgress = true;
          }
        }
        for (size_t join = 0; join < joinReads.size(); ++join)
          if (!built.count(join) && isMet(joinReads[join])) {
            built.insert(join);
            progress = true;
          }
        for (auto turn = waiting.begin(); turn != waiting.end();) {
          bool earlier = llvm::any_of(
              llvm::make_range(waiting.begin(), turn),
              [&](const auto &other) { return other.first == turn->first; });
          if (earlier || !isReady(turn->first, turn->second)) {
            ++turn;
            continue;
          }
          emit(turn->first, turn->second);
          turn = waiting.erase(turn);
          progress = true;
        }
      }
    };
    settle();
    for (auto [item, chunk] : turns) {
      if (!isReady(item, chunk) || isWaiting(item)) {
        waiting.push_back({item, chunk});
        continue;
      }
      emit(item, chunk);
      settle();
    }
    // What never became ready (a copy reading a later one) closes the order,
    // so that it shows as a difference.
    for (auto [index, copy] : llvm::enumerate(placed))
      if (!emitted.count(index))
        expected.push_back(index);

    for (auto [index, actual] : llvm::enumerate(placed))
      if (expected[index] != index) {
        mismatches.push_back(name(actual) +
                             " is emitted where chunk-major "
                             "order puts " +
                             name(placed[expected[index]]));
        break;
      }
    return mismatches;
  }

  // Applies the next of `mutations` to `term`, to its lowered IR or to
  // `priced`, and returns whether `term` is to be left uncompared. A mutation
  // that needs a piece `term` doesn't have passes on to the next term.
  bool applyMutation(const SplicedTerm &term,
                     CostCache::UnitEntry::Term &priced) {
    if (mutations.empty())
      return false;
    StringRef mutation = mutations.front();
    auto firstPiece = [&](auto isWanted) {
      return llvm::find_if(term.pieces, isWanted);
    };
    auto isRun = [](Operation *piece) {
      return isa<DistributedKernelOp>(piece);
    };
    // A copy of the priced cut, whose pieces a mutation changes.
    auto mutatedCut = [&] {
      auto cut = std::make_shared<CostCache::UnitEntry::Cut>(*priced.cut);
      priced.cut = cut;
      return cut;
    };
    bool skip = false;
    if (mutation == "skip") {
      skip = true;
    } else if (mutation == "assignment") {
      priced.assignment += " (mutated)";
    } else if (mutation == "reads") {
      mutatedCut()->pieces.front().reads.push_back(
          {RecordedRead::Kind::TermInput, /*index=*/99, 0, ""});
    } else if (mutation == "pieces") {
      mutatedCut()->pieces.pop_back();
    } else if (mutation == "outputs") {
      mutatedCut()->outputs.front() = {RecordedRead::Kind::TermInput,
                                       /*index=*/99, 0, ""};
    } else if (mutation == "kind") {
      RecordedPiece &first = mutatedCut()->pieces.front();
      first.kind = first.kind == RecordedPiece::Kind::Run
                       ? RecordedPiece::Kind::Collective
                       : RecordedPiece::Kind::Run;
    } else if (mutation == "collective") {
      auto isCollective = [](const RecordedPiece &piece) {
        return piece.kind == RecordedPiece::Kind::Collective;
      };
      if (llvm::none_of(priced.cut->pieces, isCollective))
        return false;
      llvm::find_if(mutatedCut()->pieces, isCollective)->form += "(mutated)\n";
    } else if (mutation == "communication") {
      auto isCommunication = [](const RecordedPiece &piece) {
        return piece.kind == RecordedPiece::Kind::Communication;
      };
      if (llvm::none_of(priced.cut->pieces, isCommunication))
        return false;
      llvm::find_if(mutatedCut()->pieces, isCommunication)->form +=
          " (mutated)";
    } else if (mutation == "communication-ids") {
      auto communication = firstPiece([](Operation *piece) {
        return piece->hasAttr(kCommunicationAttrName);
      });
      if (communication == term.pieces.end() || failed(resolveSetup()))
        return false;
      // The whole physical axes the summary names no digit of, so that the
      // retargeted pair crosses an undeclared axis.
      CommunicationSummary summary = *readCommunicationSummary(*communication);
      SmallVector<MeshDigit> axes;
      for (auto [index, axis] : llvm::enumerate(getPhysicalAxes(setup->mesh)))
        if (llvm::none_of(summary.digits, [&](const CrossedDigit &crossed) {
              return crossed.digit.axis == index;
            }))
          axes.push_back(MeshDigit{index, 1, (int64_t)axis.getExtent()});
      if (failed(
              retargetFirstPairOffSummary(*communication, setup->mesh, axes)))
        return false;
    } else if (mutation == "communication-channel") {
      auto communication = firstPiece([](Operation *piece) {
        return piece->hasAttr(kCommunicationAttrName);
      });
      if (communication == term.pieces.end())
        return false;
      stablehlo::ChannelHandleAttr other;
      module.walk([&](Operation *op) {
        if (op != *communication && op->hasAttr(kCommunicationAttrName))
          other =
              op->getAttrOfType<stablehlo::ChannelHandleAttr>("channel_handle");
      });
      if (!other)
        return false;
      cast<stablehlo::CollectivePermuteOp>(*communication)
          .setChannelHandleAttr(other);
    } else if (mutation == "run") {
      auto isPricedRun = [](const RecordedPiece &piece) {
        return piece.kind == RecordedPiece::Kind::Run;
      };
      if (llvm::none_of(priced.cut->pieces, isPricedRun))
        return false;
      llvm::find_if(mutatedCut()->pieces, isPricedRun)->form += "(mutated)";
    } else if (mutation == "glued") {
      if (term.gluedRuns.empty())
        return false;
      auto function =
          (*term.gluedRuns.front().glued)->lookupSymbol<func::FuncOp>("kernel");
      Operation *ret = function.getBody().front().getTerminator();
      OpBuilder builder(ret);
      ret->setOperand(0, builder.create<stablehlo::NegOp>(ret->getLoc(),
                                                          ret->getOperand(0)));
    } else if (mutation == "outside") {
      auto run = firstPiece(isRun);
      if (run == term.pieces.end() || (*run)->getNumOperands() == 0)
        return false;
      OpBuilder builder(*run);
      Value read = (*run)->getOperand(0);
      (*run)->setOperand(
          0, builder.create<stablehlo::NegOp>((*run)->getLoc(), read));
    } else {
      assert(mutation == "lowering" && "the pass checks mutate-lowered-units");
      auto run = firstPiece(isRun);
      if (run == term.pieces.end())
        return false;
      Operation *yield =
          cast<DistributedKernelOp>(*run).getBody().front().getTerminator();
      OpBuilder builder(yield);
      yield->setOperand(0, builder.create<stablehlo::NegOp>(
                               yield->getLoc(), yield->getOperand(0)));
    }
    mutations.erase(mutations.begin());
    return skip;
  }

  // The kind of a lowered piece: a run kernel, a collective or a
  // communication op.
  static RecordedPiece::Kind kindOf(Operation *piece) {
    if (isa<DistributedKernelOp>(piece))
      return RecordedPiece::Kind::Run;
    if (isa<DistributedCollectiveOp>(piece))
      return RecordedPiece::Kind::Collective;
    assert(piece->hasAttr(kCommunicationAttrName) &&
           "a term's pieces are runs, collectives and communication ops");
    return RecordedPiece::Kind::Communication;
  }

  static std::string describeKind(RecordedPiece::Kind kind) {
    switch (kind) {
    case RecordedPiece::Kind::Run:
      return "run";
    case RecordedPiece::Kind::Collective:
      return "collective";
    case RecordedPiece::Kind::Communication:
      return "communication op";
    }
    llvm_unreachable("unknown piece kind");
  }

  // What differs between `term`'s lowered pieces and `priced`.
  FailureOr<SmallVector<std::string>>
  compare(const SplicedTerm &term, const CostCache::UnitEntry::Term &priced) {
    SmallVector<std::string> mismatches;
    assert(!priced.assignment.empty() &&
           "a fixed or segment plan's kind term records its assignment");
    if (priced.assignment != term.assignment)
      mismatches.push_back("its assignment is " + term.assignment +
                           ", priced " + priced.assignment);
    ArrayRef<RecordedPiece> pricedPieces = priced.cut->pieces;
    if (term.pieces.size() != pricedPieces.size()) {
      mismatches.push_back(
          "it is lowered as " + std::to_string(term.pieces.size()) +
          " pieces, priced as " + std::to_string(pricedPieces.size()));
      return mismatches;
    }
    for (auto [index, piece, pricedPiece] :
         llvm::enumerate(term.pieces, pricedPieces)) {
      std::string name = "piece " + std::to_string(index);
      auto kernel = dyn_cast<DistributedKernelOp>(piece);
      RecordedPiece::Kind kind = kindOf(piece);
      if (kind != pricedPiece.kind) {
        mismatches.push_back(name + " is a " + describeKind(kind) +
                             ", priced a " + describeKind(pricedPiece.kind));
        continue;
      }
      std::optional<SmallVector<RecordedRead>> reads = readsOf(term, index);
      if (reads)
        for (RecordedRead &read : *reads)
          read = translateGluedRead(read, term.glueOutputs);
      if (!reads)
        mismatches.push_back(name + " reads a value from outside its term");
      else if (!llvm::equal(*reads, pricedPiece.reads))
        mismatches.push_back(name + " reads " + describeRecordedReads(*reads) +
                             ", priced " +
                             describeRecordedReads(pricedPiece.reads));
      const SplicedTerm::GluedRun *glued =
          llvm::find_if(term.gluedRuns, [&](const SplicedTerm::GluedRun &run) {
            return run.piece == index;
          });
      if (kernel && glued != term.gluedRuns.end()) {
        // The lowered run is the priced one with glue folded in: it must be
        // the run spliced with the glue, and the term emitted without glue
        // must give the priced run.
        FailureOr<std::string> lowered = textKeyOf(kernel);
        FailureOr<std::string> withGlue = textKeyOf(**glued->glued);
        FailureOr<std::string> withoutGlue = textKeyOf(**glued->unglued);
        if (failed(lowered) || failed(withGlue) || failed(withoutGlue))
          return failure();
        if (*lowered != *withGlue)
          mismatches.push_back(name + "'s kernel module differs from the one "
                                      "spliced with its glue");
        if (*withoutGlue != pricedPiece.form)
          mismatches.push_back(name + "'s kernel module without its glue "
                                      "differs from the priced one");
        if (countNonViewOps(**glued->glued) !=
            countNonViewOps(**glued->unglued))
          mismatches.push_back(name + "'s kernel module with its glue "
                                      "differs from the one without it in "
                                      "more than reshapes and transposes");
        continue;
      }
      if (kind == RecordedPiece::Kind::Communication) {
        std::string form = describeCommunication(piece);
        if (form != pricedPiece.form)
          mismatches.push_back(name + " is " + form + ", priced " +
                               pricedPiece.form);
        continue;
      }
      FailureOr<std::string> form =
          kernel ? textKeyOf(kernel)
                 : normalFormOf(cast<DistributedCollectiveOp>(piece));
      if (failed(form))
        return failure();
      if (*form != pricedPiece.form)
        mismatches.push_back(
            kernel ? name + "'s kernel module differs from the priced one"
                   : name + "'s normal form is\n" + *form + "priced\n" +
                         pricedPiece.form);
    }
    std::optional<SmallVector<RecordedRead>> outputs =
        sourcesOf(term, term.outputs, term.pieces.size());
    if (outputs)
      for (RecordedRead &output : *outputs)
        output = translateGluedRead(output, term.glueOutputs);
    if (!outputs)
      mismatches.push_back("an output is a value from outside its term");
    else if (!llvm::equal(*outputs, priced.cut->outputs))
      mismatches.push_back("its outputs are " +
                           describeRecordedReads(*outputs) + ", priced " +
                           describeRecordedReads(priced.cut->outputs));
    return mismatches;
  }

  // Where each of `values` comes from as a unit entry records it, among
  // `term`'s inputs, the results of its first `before` pieces and copied ops;
  // none when one is a value from outside those.
  std::optional<SmallVector<RecordedRead>>
  sourcesOf(const SplicedTerm &term, ValueRange values, size_t before) {
    auto sourceOf = [&](Value value) -> std::optional<RecordedRead> {
      if (term.partitionId && value == term.partitionId)
        return RecordedRead{RecordedRead::Kind::PartitionId, 0, 0, ""};
      for (auto [input, inputValue] : llvm::enumerate(term.inputs))
        if (value == inputValue)
          return RecordedRead{RecordedRead::Kind::TermInput,
                              static_cast<unsigned>(input), 0, ""};
      Operation *producer = value.getDefiningOp();
      if (!producer)
        return std::nullopt;
      for (auto [earlier, piece] :
           llvm::enumerate(ArrayRef(term.pieces).take_front(before))) {
        auto collective = dyn_cast<DistributedCollectiveOp>(piece);
        if (producer == (collective ? getAwait(collective) : piece))
          return RecordedRead{RecordedRead::Kind::PieceOutput,
                              static_cast<unsigned>(earlier),
                              cast<OpResult>(value).getResultNumber(), ""};
      }
      if (producer->getNumOperands() == 0)
        return RecordedRead{RecordedRead::Kind::CopiedOp, 0,
                            cast<OpResult>(value).getResultNumber(),
                            describeCopiedOp(producer)};
      return std::nullopt;
    };
    SmallVector<RecordedRead> sources;
    for (Value value : values) {
      std::optional<RecordedRead> source = sourceOf(value);
      if (!source)
        return std::nullopt;
      sources.push_back(std::move(*source));
    }
    return sources;
  }

  // What piece `index` of `term` reads, as a unit entry records it; none
  // when it reads a value from outside the term.
  std::optional<SmallVector<RecordedRead>> readsOf(const SplicedTerm &term,
                                                   size_t index) {
    Operation *piece = term.pieces[index];
    auto kernel = dyn_cast<DistributedKernelOp>(piece);
    auto collective = dyn_cast<DistributedCollectiveOp>(piece);
    Value collectiveInput = collective ? collective.getInputObject() : Value();
    // A communication op reads its operands.
    ValueRange operands = kernel       ? ValueRange(kernel.getArguments())
                          : collective ? ValueRange(collectiveInput)
                                       : piece->getOperands();
    std::optional<SmallVector<RecordedRead>> reads =
        sourcesOf(term, operands, index);
    if (!reads)
      return std::nullopt;
    // A run reads the partition id in its body (spliceRun), or a chunk
    // copy's as its last operand, and pricing lists it last.
    if (kernel &&
        !kernel.getBody().front().getOps<stablehlo::PartitionIdOp>().empty())
      reads->push_back({RecordedRead::Kind::PartitionId, 0, 0, ""});
    return reads;
  }

  // The text key of `kernel`'s module as distributed-annotate-kernel-latency
  // computes it at the pipeline's end, on a copy: its partition id hoisted,
  // its body module built and simplified.
  FailureOr<std::string> textKeyOf(DistributedKernelOp kernel) {
    if (failed(resolveSetup()))
      return failure();
    OpBuilder builder(kernel);
    auto copy = cast<DistributedKernelOp>(builder.clone(*kernel));
    size_t numArguments = copy.getArguments().size();
    hoistPartitionId(copy);
    Operation *hoisted = copy.getArguments().size() > numArguments
                             ? copy.getArguments().back().getDefiningOp()
                             : nullptr;
    FailureOr<ModuleOp> built = buildKernelBodyModule(copy);
    copy.erase();
    if (hoisted)
      hoisted->erase();
    if (failed(built))
      return failure();
    OwningOpRef<ModuleOp> kernelModule(*built);
    if (failed(simplifier(*kernelModule)))
      return failure();
    return kernelTextKey(*setup->backend, setup->target, *kernelModule);
  }

  // The text key of a run's module as pricing computes it, on a copy.
  FailureOr<std::string> textKeyOf(ModuleOp run) {
    if (failed(resolveSetup()))
      return failure();
    OwningOpRef<ModuleOp> copy(run.clone());
    if (failed(simplifier(*copy)))
      return failure();
    return kernelTextKey(*setup->backend, setup->target, *copy);
  }

  FailureOr<std::string> normalFormOf(DistributedCollectiveOp collective) {
    if (failed(resolveSetup()))
      return failure();
    std::string reason;
    std::optional<NormalizedCollective> form =
        normalizeCollective(collective, getPhysicalAxes(setup->mesh), reason);
    assert(form && "a base case emits atomic collectives, which normalize");
    return describeNormalizedCollective(*form);
  }

  // The module's mesh and cost backend, as pricing resolved them, once.
  LogicalResult resolveSetup() {
    if (setup)
      return success();
    FailureOr<CostSetup> resolved = resolveCostSetup(module);
    if (failed(resolved))
      return failure();
    setup = std::move(*resolved);
    return success();
  }

  ModuleOp module;
  SmallVector<StringRef> mutations, chunkMutations;
  KernelModuleSimplifier simplifier;
  std::optional<CostSetup> setup;
};

} // namespace

FailureOr<TermKernelPieces> buildTermKernelPieces(DistributedKernelOp kernel,
                                                  const KernelReading &reading,
                                                  PhysicalMeshOp mesh,
                                                  TermPieces cut) {
  FailureOr<TermAssignment> kernelAssignment =
      assignmentFromIR(kernel, reading);
  if (failed(kernelAssignment))
    return failure();
  // The body's ops as the lowering reads them (readTermKernelOp), so that
  // pricing refuses what the lowering refuses.
  KernelPlan plan{kernel, reading, *kernelAssignment, {}};
  DeclarationCache cache(kernel, plan.reading);
  bool ok = true;
  Block &body = kernel.getBody().front();
  for (Operation &op : body.without_terminator())
    ok &= readTermKernelOp(&op, plan, cache);
  if (!ok)
    return failure();
  TermGlueShape shape = getTermGlueShape(plan.rewritten);
  FailureOr<GluedTermCut> glued =
      foldTermGlue(shape, std::move(cut), mesh, /*emitDeviceIds=*/false);
  if (failed(glued))
    return failure();
  const GlueFolds &folds = glued->folds;
  const RewrittenOp &term = *shape.term;
  // The device's tile type of a value glue reads: a kernel argument, a term
  // result, or a result of glue before the term read by glue after it.
  auto tileType = [&](Value value) -> Type {
    auto elementType = cast<RankedTensorType>(value.getType()).getElementType();
    if (auto argument = dyn_cast<BlockArgument>(value))
      return getLocalType(kernelAssignment->inputs[argument.getArgNumber()],
                          elementType);
    if (value.getDefiningOp() != term.op)
      return getGlueResultType(shape.before, value);
    return getLocalType(
        term.assignment.outputs[cast<OpResult>(value).getResultNumber()],
        elementType);
  };
  // The glue of one side as a local kernel's body, reading `boundary.read`.
  auto buildGlueKernel =
      [&](ArrayRef<RewrittenOp> glue,
          const GlueBoundary &boundary) -> FailureOr<OwningOpRef<ModuleOp>> {
    SmallVector<Type> inputTypes = llvm::map_to_vector(boundary.read, tileType);
    FailureOr<LoweredTerm> emitted = emitOnScratch(
        mesh, kernelAssignment->mesh.digits, inputTypes, kernel.getLoc(),
        [&](LoweringContext &context,
            ValueRange inputs) -> FailureOr<SmallVector<Value>> {
          IRMapping mapping;
          mapping.map(boundary.read.getArrayRef(), inputs);
          if (failed(emitGlueOps(context.builder, glue, mesh,
                                 context.deviceCoordinates, mapping)))
            return failure();
          return llvm::map_to_vector(boundary.yielded, [&](Value value) {
            return mapping.lookup(value);
          });
        });
    if (failed(emitted))
      return failure();
    emitted->meshCopy->erase();
    return std::move(emitted->module);
  };

  // Where each body value the pieces read comes from, filled side by side
  // with the glue kernels in emission order.
  using Kind = TermKernelValue::Kind;
  llvm::DenseMap<Value, TermKernelValue> valueOf;
  for (BlockArgument argument : body.getArguments())
    valueOf[argument] = {Kind::Argument, argument.getArgNumber()};
  auto valueAt = [&](Value value) {
    assert(valueOf.count(value) && "glue and the term read earlier values");
    return valueOf.at(value);
  };
  auto valuesOf = [&](ValueRange values) {
    return llvm::map_to_vector(values, valueAt);
  };
  TermKernelPieces pieces;
  pieces.termCut = std::move(glued->pieces);
  std::vector<RewrittenOp> unfoldedBefore = getUnfoldedBefore(shape, folds);
  if (!unfoldedBefore.empty()) {
    GlueBoundary boundary = getGlueBoundary(unfoldedBefore);
    FailureOr<OwningOpRef<ModuleOp>> module =
        buildGlueKernel(unfoldedBefore, boundary);
    if (failed(module))
      return failure();
    pieces.before = std::move(*module);
    pieces.beforeReads = valuesOf(boundary.read.getArrayRef());
    for (auto [result, value] : llvm::enumerate(boundary.yielded))
      valueOf[value] = {Kind::GlueBefore, (unsigned)result};
  }
  for (auto [index, operand] : llvm::enumerate(term.op->getOperands())) {
    bool folded = folds.before && folds.chains[index];
    Value read =
        folded ? (*shape.chains)[index].front()->op->getOperand(0) : operand;
    pieces.termOperands.push_back(valueAt(read));
  }
  for (OpResult result : term.op->getResults())
    valueOf[result] = {Kind::TermResult, result.getResultNumber()};
  if (folds.after) {
    valueOf[shape.after.back().op->getResult(0)] = {Kind::TermResult, 0};
  } else if (!shape.after.empty()) {
    GlueBoundary boundary = getGlueBoundary(shape.after);
    FailureOr<OwningOpRef<ModuleOp>> module =
        buildGlueKernel(shape.after, boundary);
    if (failed(module))
      return failure();
    pieces.after = std::move(*module);
    pieces.afterReads = valuesOf(boundary.read.getArrayRef());
    for (auto [result, value] : llvm::enumerate(boundary.yielded))
      valueOf[value] = {Kind::GlueAfter, (unsigned)result};
  }
  pieces.results = valuesOf(body.getTerminator()->getOperands());
  return pieces;
}

LogicalResult lowerKernelPerDevice(DistributedKernelOp kernel,
                                   const ShardyKernelLoweringOptions &options) {
  Readings readings;
  // The caller reads the lowered kernel back, so a term kernel stays one
  // kernel here, its term in the carrier.
  if (!readKernel(kernel, readings, /*directTermKernels=*/false))
    return failure();
  return success(ModuleRewriter(options).rewrite(readings));
}

namespace {

struct PerDeviceLoweringPass
    : public impl::PerDeviceLoweringPassBase<PerDeviceLoweringPass> {
  using PerDeviceLoweringPassBase::PerDeviceLoweringPassBase;

  void countTermTransposes(const ModuleRewriter &rewriter) {
    const TermTransposeCounts &counts = rewriter.getTermTransposeCounts();
    numGlueTransposes += counts.glue;
    numPricedTermTransposes += counts.priced;
    numLoweredTermTransposes += counts.lowered;
  }

  void runOnOperation() override {
    SmallVector<StringRef> mutations;
    if (!mutateLoweredUnits.empty())
      StringRef(mutateLoweredUnits).split(mutations, ',');
    if (!mutations.empty() && !checkLoweredUnits) {
      emitError(getOperation().getLoc())
          << "distributed-per-device-lowering: mutate-lowered-units goes only "
             "with check-lowered-units, whose comparisons it breaks";
      return signalPassFailure();
    }
    for (StringRef mutation : mutations)
      if (!llvm::is_contained({"lowering", "assignment", "reads", "pieces",
                               "outputs", "kind", "collective", "communication",
                               "communication-ids", "communication-channel",
                               "run", "glued", "outside", "skip",
                               "chunk-assignment", "chunk-count", "chunk-swap",
                               "chunk-partition", "chunk-late-edge"},
                              mutation)) {
        emitError(getOperation().getLoc())
            << "distributed-per-device-lowering: mutate-lowered-units lists "
               "`lowering`, `assignment`, `reads`, `pieces`, `outputs`, "
               "`kind`, `collective`, `communication`, `communication-ids`, "
               "`communication-channel`, "
               "`run`, `glued`, `outside`, `skip`, "
               "`chunk-assignment`, `chunk-count`, `chunk-swap`, "
               "`chunk-partition` and `chunk-late-edge`, not `"
            << mutation << "`";
        return signalPassFailure();
      }
    // Taken before anything can fail, so that no path leaves the manifest's
    // record behind.
    CostCache &cache = getCostCache(&getContext());
    std::optional<CostCache::ManifestedUnits> record;
    if (checkLoweredUnits)
      record = cache.takeManifestedUnits(getOperation());

    // A chunk mesh exists only in one kernel's lowering module (ChunkAxis.h).
    WalkResult markedMesh = getOperation().walk([](PhysicalMeshOp mesh) {
      if (!mesh->hasAttr(kChunkAxisAttrName))
        return WalkResult::advance();
      mesh.emitError() << "a program's mesh can't carry " << kChunkAxisAttrName
                       << ", which marks a kernel's chunk mesh";
      return WalkResult::interrupt();
    });
    if (markedMesh.wasInterrupted())
      return signalPassFailure();

    PhysicalMeshOp programMesh = getProgramMesh(getOperation());

    // Read everything first: a collective's layouts come from the casts around
    // it, which the rewrite retypes.
    Readings readings;
    if (!readModule(getOperation(), readings, programMesh))
      return signalPassFailure();

    ShardyKernelLoweringOptions shardyOptions;
    shardyOptions.verifyShardyLowering = verifyShardyLowering;
    shardyOptions.dumpShardyModules = dumpShardyModules;
    shardyOptions.dumpLoweredModules = dumpLoweredModules;
    if (!checkLoweredUnits) {
      ModuleRewriter rewriter(shardyOptions, programMesh);
      bool rewritten = rewriter.rewrite(readings);
      countTermTransposes(rewriter);
      if (!rewritten)
        signalPassFailure();
      return;
    }

    // A chunked item's sub-events are priced as the cost path prices one
    // chunk, at the module's cost setup.
    std::optional<KernelCostQuery> subEventQuery;
    if (llvm::any_of(readings, ModuleRewriter::hasChunkItem)) {
      FailureOr<CostSetup> setup = resolveCostSetup(getOperation());
      if (failed(setup))
        return signalPassFailure();
      subEventQuery.emplace(std::move(*setup));
    }
    std::vector<SplicedTerm> spliced;
    std::vector<ExpandedItem> expanded;
    ModuleRewriter rewriter(shardyOptions, programMesh, &spliced,
                            subEventQuery ? &expanded : nullptr,
                            subEventQuery ? &*subEventQuery : nullptr);
    bool rewritten = rewriter.rewrite(readings);
    countTermTransposes(rewriter);
    if (!rewritten)
      return signalPassFailure();
    CheckCounts counts;
    LoweredUnitsCheck check(getOperation(), mutations);
    LogicalResult checked = check.run(spliced, expanded, record, counts);
    LogicalResult communicationChecked = check.checkCommunication();
    LogicalResult chunksChecked =
        check.runChunks(expanded, rewriter.getChunkJoins(), counts);
    numTermsChecked += counts.termsChecked;
    numUnitsSkipped += counts.unitsSkipped;
    numChunkItemsChecked += counts.chunkItemsChecked;
    if (failed(checked) || failed(communicationChecked) ||
        failed(chunksChecked))
      return signalPassFailure();
    // distributed-report-lowered-units counts what fusion did to the spliced
    // collectives.
    CostCache::SplicedCollectives splicedRecord;
    for (const SplicedTerm &term : spliced)
      splicedRecord[term.unit][term.term] =
          llvm::count_if(term.pieces, [](Operation *piece) {
            return isa<DistributedCollectiveOp>(piece);
          });
    cache.setSplicedCollectives(getOperation(), std::move(splicedRecord));
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
