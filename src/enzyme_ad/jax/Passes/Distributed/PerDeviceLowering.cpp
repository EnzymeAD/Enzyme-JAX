#include "llvm/ADT/SetVector.h"

#include <memory>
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
// physical factor of extent above 1: a device's elements are then not one
// contiguous block of the dimension. Such a layout needs checking wherever the
// lowering reads a device's tile as a block, and the exported HloSharding of a
// boundary tensor can't express it.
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

// The base case of an ordinary registered grammar kind that `op` is an
// instance of (dft), or null.
const GrammarKindEntry *getRegisteredBaseCase(Operation *op) {
  std::optional<GrammarDescription> description = recognizeRegistered(op);
  if (!description)
    return nullptr;
  const GrammarKindEntry *entry =
      getGrammarRegistry(op->getContext()).lookup(description->kind.getValue());
  return entry->lower ? entry : nullptr;
}

// The base case that lowers a strided `op` in place of Shardy, or null: an
// ordinary registered kind's, or else a lowering-only one (reshape).
const GrammarKindEntry *getBaseCaseEntry(Operation *op) {
  if (const GrammarKindEntry *entry = getRegisteredBaseCase(op))
    return entry;
  return getGrammarRegistry(op->getContext()).lookupLoweringOnlyEntry(op);
}

//===----------------------------------------------------------------------===//
// Phase 0: reading
//===----------------------------------------------------------------------===//

// A body op that a base case lowers in place of Shardy, with the assignment it
// lowers at.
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
  // body goes through Shardy.
  std::vector<RewrittenOp> rewritten;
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

//===----------------------------------------------------------------------===//
// Classifying body ops
//===----------------------------------------------------------------------===//
//
// A tensor is strided when a dimension lists a device-local digit major to a
// mesh digit, so a device's elements are not one contiguous block of that
// dimension. Shardy tiles every dimension as contiguous blocks over its physical
// factors, which is also how a device's tile is laid out in natural local order.
//
// An op is relabel-invariant when, in its sharding rule:
// - no dimension that holds a mesh digit maps to several factors;
// - every factor that maps to a dimension holding a mesh digit is pass-through
//   or a reduction (not need-replication or permutation, which would need index
//   offsets or halo exchange);
// - each such factor has the same ordered slot list on every dimension it maps
//   to.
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

// Whether a dimension with these factors is held by a mesh digit.
bool holdsDigit(const SlotFactors &factors) {
  return llvm::any_of(factors, [](const SlotFactor &factor) {
    return factor.kind == Kind::Physical && factor.extent > 1;
  });
}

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

// Reports an error on `op` and returns false unless Shardy's lowering of the
// strided `op` gives each device its tile of it (see the section comment).
bool checkRelabelInvariant(Operation *op, const OpShardings &shardings) {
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

// Records `op` as lowered by `entry`, at the assignment its shardings declare.
// Reports an error and returns false if the entry doesn't admit the
// assignment, or the op declares unreduced axes, which the manual computation
// around the base case can't carry.
bool recordRewritten(Operation *op, const GrammarKindEntry *entry,
                     KernelPlan &plan) {
  // The attributes come from an earlier pass, but IR written by hand may lack
  // them. Phase 1 and assignmentFromIR rely on both being present.
  for (StringRef name : {kArgumentShardings, kOutputShardings})
    if (!op->getAttrOfType<IndexedTensorShardingPerValueAttr>(name)) {
      op->emitError() << "this operator is lowered by its base case, which "
                         "needs its "
                      << name << " attribute";
      return false;
    }
  for (StringRef name : {kArgumentShardings, kOutputShardings})
    for (IndexedTensorShardingAttr sharding :
         cast<IndexedTensorShardingPerValueAttr>(op->getAttr(name))
             .getShardings())
      if (!sharding.getUnreducedAxes().empty()) {
        op->emitError() << "this operator is lowered by its base case, which "
                           "doesn't carry unreduced axes";
        return false;
      }
  FailureOr<TermAssignment> assignment = assignmentFromIR(op, plan.reading);
  if (failed(assignment))
    return false;
  if (entry->admits && !entry->admits(op, *assignment)) {
    op->emitError() << (entry->admitsRejection.empty()
                            ? "the base case of this operator doesn't admit "
                              "its assignment, for instance a transformed "
                              "dimension held by a mesh digit; the search "
                              "must make it local"
                            : entry->admitsRejection);
    return false;
  }
  plan.rewritten.push_back({op, entry, std::move(*assignment)});
  return true;
}

// Classifies one body op of `plan`'s kernel. Reports an error and returns false
// for an op the per-device lowering can't lower. Otherwise the op is either
// recorded for its base case or left to Shardy:
// - Not strided: only an ordinary registered kind (such as dft) directly in the
//   kernel's body keeps its base case; everything else is left to Shardy.
// - Strided with a base case (a registered kind, or reshape): the base case is
//   used. The op must sit directly in the kernel's body, because the device
//   coordinates its code reads are hoisted only out of that block.
// - Strided without a base case: the op must be relabel-invariant, and is left
//   to Shardy.
bool readBodyOp(Operation *op, KernelPlan &plan, DeclarationCache &cache) {
  const OpShardings &shardings = cache.get(op);
  if (!checkOperandsLineUp(op, shardings, cache))
    return false;
  bool topLevel = op->getBlock() == &plan.kernel.getBody().front();

  if (!shardings.isStrided()) {
    const GrammarKindEntry *entry =
        topLevel ? getRegisteredBaseCase(op) : nullptr;
    return !entry || recordRewritten(op, entry, plan);
  }

  const GrammarKindEntry *entry = getBaseCaseEntry(op);
  if (entry) {
    if (!topLevel) {
      op->emitError() << "this operator's base case must be lowered directly "
                         "in its kernel's body, not nested in a region, so "
                         "that the device coordinates it reads can be hoisted";
      return false;
    }
    return recordRewritten(op, entry, plan);
  }
  // A dense literal with a strided layout would have to be permuted, which this
  // pass doesn't do.
  auto constant = dyn_cast<stablehlo::ConstantOp>(op);
  if (constant && !constant.getValue().isSplat()) {
    op->emitError() << "this constant's literal would have to be permuted to "
                       "tile it with a device-local factor major to a "
                       "physical one; the per-device lowering doesn't "
                       "reorder constants";
    return false;
  }
  return checkRelabelInvariant(op, shardings);
}

// Reads a kernel's assignment and classifies its body ops. Reports an error and
// returns false for anything the per-device lowering can't lower.
bool readKernel(DistributedKernelOp kernel, Readings &readings) {
  if (!checkRankedTensors(kernel))
    return false;
  FailureOr<KernelReading> reading = meshFromKernel(kernel);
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

  // RefinePartitioningSlots annotates ops nested in the body's regions too.
  kernel.getBody().walk(
      [&](Operation *op) { ok &= readBodyOp(op, plan, cache); });
  ok &= checkYieldLinesUp(
      cast<DistributedYieldOp>(kernel.getBody().front().getTerminator()),
      cache);
  if (!ok)
    return false;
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

// Reads what a cast, anchor or call declares for its tensors, which must have
// readable factors. The lowering retypes a tensor by its physical factors alone,
// so a strided layout is fine here. Only an entry boundary cast must be tiled as
// one block, because the exported HloSharding can't express a strided layout.
bool readAnchor(PartitioningAnchorOpInterface anchor, Readings &readings) {
  Operation *op = anchor;
  if (!checkRankedTensors(op))
    return false;
  bool ok = true;
  bool boundary = isEntryBoundaryCast(op);
  // The physical extents of each dimension of the tensor `binding` describes.
  auto read = [&](FailureOr<Binding> binding) {
    assert(succeeded(binding) &&
           "an anchor op declares a binding for its tensor");
    FailureOr<SmallVector<SlotFactors>> factors = resolveBinding(*binding);
    if (failed(factors) || (boundary && hasInterleavedDimension(*factors))) {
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
    PhysicalMeshOp mesh = getAssignmentMesh(op, rewritten.assignment);
    LoweringContext context{
        bodyBuilder, loc,
        decodeDeviceCoordinates(bodyBuilder, loc,
                                rewritten.assignment.mesh.digits,
                                getPhysicalAxes(mesh))};
    FailureOr<SmallVector<Value>> outputs = rewritten.entry->lower(
        context, op, rewritten.assignment, body->getArguments());
    if (failed(outputs)) {
      // `lower` has reported its error.
      manual.erase();
      return false;
    }
    bodyBuilder.create<DistributedYieldOp>(loc, TypeRange{}, *outputs);
    op->replaceAllUsesWith(manual.getOutputs());
    op->erase();
    return true;
  }

  bool rewriteKernel(const KernelPlan &plan) {
    DistributedKernelOp kernel = plan.kernel;
    for (auto [result, output] :
         llvm::zip_equal(kernel.getResults(), plan.assignment.outputs))
      result.setType(getLocalType(
          output, cast<RankedTensorType>(result.getType()).getElementType()));
    for (const RewrittenOp &rewritten : plan.rewritten)
      if (!wrapInManualComputation(rewritten, plan.reading))
        return false;
    if (failed(lowerKernelBodyThroughShardy(kernel, shardyOptions)))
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
