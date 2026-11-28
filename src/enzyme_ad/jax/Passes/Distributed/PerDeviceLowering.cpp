#include "llvm/ADT/SetVector.h"

#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "stablehlo/dialect/StablehloOps.h"

#include <memory>
#include <variant>
#include <vector>

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/TermLowering.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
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

// The base case of an ordinary registered grammar kind that `op` is an
// instance of (dft), or null.
const GrammarKindEntry *getRegisteredBaseCase(Operation *op) {
  std::optional<GrammarDescription> description = recognizeRegistered(op);
  if (!description)
    return nullptr;
  return getGrammarRegistry(op->getContext())
      .lookup(description->kind.getValue());
}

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
  if (entry && entry->admits && !entry->admits(op, *assignment)) {
    op->emitError() << (entry->admitsRejection.empty()
                            ? "the base case of this operator doesn't admit "
                              "its assignment, for instance a transformed "
                              "dimension held by a mesh digit; the search "
                              "must make it local"
                            : entry->admitsRejection);
    return failure();
  }
  return assignment;
}

// Records `op` as lowered by `entry`, at the assignment its shardings declare.
// Reports an error and returns false if the entry doesn't admit the
// assignment, or the op declares unreduced axes, which the manual computation
// around the base case can't carry.
bool recordRewritten(Operation *op, const GrammarKindEntry *entry,
                     KernelPlan &plan) {
  // A missing attribute is reported by readAdmittedAssignment below.
  for (StringRef name : {kArgumentShardings, kOutputShardings})
    if (auto shardings =
            op->getAttrOfType<IndexedTensorShardingPerValueAttr>(name))
      for (IndexedTensorShardingAttr sharding : shardings.getShardings())
        if (!sharding.getUnreducedAxes().empty()) {
          op->emitError() << "this operator is lowered by its base case, "
                             "which doesn't carry unreduced axes";
          return false;
        }
  FailureOr<TermAssignment> assignment =
      readAdmittedAssignment(op, entry, plan);
  if (failed(assignment))
    return false;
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
// - A lowering-only entry (reshape, non-splat constant, iota) lowers an op
//   that holds a mesh digit, unless the entry says Shardy lowers its held
//   dimensions correctly on any mesh. Shardy's own lowering of these ops
//   checks no alignment (reshape) and is right only on meshes numbered
//   row-major (constant, iota).
const GrammarKindEntry *
selectBaseCase(Operation *op, const OpShardings &shardings, bool topLevel) {
  if (const GrammarKindEntry *registered = getRegisteredBaseCase(op))
    return shardings.isStrided() || topLevel ? registered : nullptr;
  const GrammarKindEntry *entry =
      getGrammarRegistry(op->getContext()).lookupLoweringOnlyEntry(op);
  if (!entry || !shardings.holdsDigit())
    return nullptr;
  if (!entry->needsBaseCase ||
      entry->needsBaseCase(op, getHeldResultDimensions(shardings)))
    return entry;
  return nullptr;
}

// Classifies one body op of `plan`'s kernel. Reports an error and returns false
// for an op the per-device lowering can't lower. Otherwise the op is either:
// - recorded for a base case (see selectBaseCase; a program-form term always
//   is). It must sit directly in the kernel's body, since the device
//   coordinates its code reads are hoisted only out of that block; or
// - left to Shardy, which a strided op may be only if it is relabel-invariant,
//   and a contiguous reshape nested in a region only if its base case admits
//   its assignment.
bool readBodyOp(Operation *op, KernelPlan &plan, DeclarationCache &cache) {
  const OpShardings &shardings = cache.get(op);
  if (!checkOperandsLineUp(op, shardings, cache))
    return false;
  bool strided = shardings.isStrided();
  bool topLevel = op->getBlock() == &plan.kernel.getBody().front();

  // A program-form term has no Shardy rule to fall back on, so its base case
  // lowers it wherever it sits.
  const GrammarKindEntry *entry = isa<TermOp>(op)
                                      ? getRegisteredBaseCase(op)
                                      : selectBaseCase(op, shardings, topLevel);
  if (!entry)
    return !strided || checkRelabelInvariant(op, shardings);
  // A contiguous reshape's base case reads no device coordinates, and once the
  // entry admits its assignment, Shardy's retype emits the same code.
  if (!topLevel && !strided && isa<stablehlo::ReshapeOp>(op))
    return succeeded(readAdmittedAssignment(op, entry, plan));
  if (!topLevel) {
    op->emitError() << "this operator's base case must be lowered directly in "
                       "its kernel's body, not nested in a region, so that "
                       "the device coordinates it reads can be hoisted";
    return false;
  }
  return recordRewritten(op, entry, plan);
}

// Whether `kernel` is a term kernel: its body is one TermOp and the reshapes
// and transposes that convert views around it (ManifestUnits'
// buildTermKernel). The per-device lowering cuts such a kernel at the term's
// collectives, as pricing does, instead of running Shardy on it.
bool isTermKernel(DistributedKernelOp kernel) {
  unsigned terms = 0;
  for (Operation &op : kernel.getBody().front().without_terminator()) {
    if (isa<TermOp>(op))
      ++terms;
    else if (!isa<stablehlo::ReshapeOp, stablehlo::TransposeOp>(op))
      return false;
  }
  return terms == 1;
}

// Records one body op of a term kernel at its assignment: the term with its
// kind's base case, a reshape with the reshape entry, a transpose with none.
// Reports an error and returns false where the op's tiles don't line up with
// its producer's, or its base case doesn't admit its assignment. A strided
// transpose must be relabel-invariant, so that transposing a device's tile
// gives its tile of the result.
bool readTermKernelOp(Operation *op, KernelPlan &plan,
                      DeclarationCache &cache) {
  const OpShardings &shardings = cache.get(op);
  if (!checkOperandsLineUp(op, shardings, cache))
    return false;
  const GrammarKindEntry *entry = nullptr;
  if (isa<TermOp>(op))
    entry = getRegisteredBaseCase(op);
  else if (isa<stablehlo::ReshapeOp>(op))
    entry = getGrammarRegistry(op->getContext()).lookupLoweringOnlyEntry(op);
  else if (shardings.isStrided() && !checkRelabelInvariant(op, shardings))
    return false;
  return recordRewritten(op, entry, plan);
}

// Reads a kernel's assignment and classifies its body ops. Reports an error and
// returns false for anything the per-device lowering can't lower. A term
// kernel is read for the direct lowering only with `directTermKernels`;
// otherwise its term goes through the manual-computation carrier like any
// other base case.
bool readKernel(DistributedKernelOp kernel, Readings &readings,
                bool directTermKernels) {
  if (kernel->hasAttr(kDerivationUnitAttrName)) {
    kernel.emitError() << "the per-device lowering has no lowering for a "
                          "derivation unit yet";
    return false;
  }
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

bool readModule(ModuleOp module, Readings &readings) {
  bool ok = true;
  module.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (auto kernel = dyn_cast<DistributedKernelOp>(op)) {
      ok &= readKernel(kernel, readings, /*directTermKernels=*/true);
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
    PhysicalMeshOp mesh = getAssignmentMesh(op, rewritten.assignment);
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
    // Shardy can't lower the collectives, and the axis ops they name, that a
    // communicating base case emits; only a term kernel cuts them out.
    if (llvm::any_of(*body, [](Operation &emitted) {
          return !isa_and_nonnull<stablehlo::StablehloDialect>(
              emitted.getDialect());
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
  // - a local kernel holding the glue before the term, if any;
  // - the term's pieces, as cutAtCollectives returns them for pricing: each run
  //   a local kernel whose body is the run's module, each collective at
  //   function level, every piece reading what its `reads` name;
  // - a local kernel holding the glue after the term, if any.
  // The glue has kernels of its own so that each run kernel is exactly the
  // module the search priced. A local kernel has no slots and declares no
  // partitioning, so the rest of the pipeline treats it as trivially local.

  // Builds a local kernel before `builder`'s insertion point, reading
  // `operands` and returning `resultTypes`, with an empty body block whose
  // arguments have the operands' types. `tag` is the manifest's term tag, or
  // null.
  DistributedKernelOp buildLocalKernel(OpBuilder &builder, Location loc,
                                       ValueRange operands,
                                       TypeRange resultTypes, Attribute tag) {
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

  // Emits one glue op of a term kernel on the device's tile, mapping its
  // operand through `mapping`. A reshape goes through its entry's base case,
  // given `coordinates`; a transpose permutes the tile's dimensions as it
  // permutes the global ones, which gives the device's tile of its result
  // (readTermKernelOp checks a strided one is relabel-invariant).
  FailureOr<Value> emitGlue(OpBuilder &builder, const RewrittenOp &glue,
                            ArrayRef<Value> coordinates, IRMapping &mapping) {
    Operation *op = glue.op;
    Value input = mapping.lookup(op->getOperand(0));
    auto localType = getLocalType(
        glue.assignment.outputs.front(),
        cast<RankedTensorType>(op->getResult(0).getType()).getElementType());
    if (auto transpose = dyn_cast<stablehlo::TransposeOp>(op)) {
      assert(llvm::equal(localType.getShape(),
                         applyPermutation(
                             cast<RankedTensorType>(input.getType()).getShape(),
                             transpose.getPermutation())) &&
             "a term kernel's transpose permutes whole local dimensions");
      return Value(builder.create<stablehlo::TransposeOp>(
          op->getLoc(), localType, input, transpose.getPermutation()));
    }
    LoweringContext context{builder, op->getLoc(),
                            SmallVector<Value>(coordinates),
                            getAssignmentMesh(op, glue.assignment)};
    FailureOr<SmallVector<Value>> outputs =
        glue.entry->lower(context, op, glue.assignment, input);
    if (failed(outputs))
      return failure();
    assert(outputs->front().getType() == localType &&
           "a reshape's base case returns its local tile");
    return outputs->front();
  }

  // Emits `glue`, ops of a term kernel's body that run before or after the
  // term, as one local kernel before `builder`'s insertion point. `local` maps
  // each body value read from outside `glue` to its per-device value; the
  // values that ops outside `glue` read are mapped to the kernel's results.
  // Fails, with the error emitted, when a reshape's base case does.
  bool spliceGlue(OpBuilder &builder, ArrayRef<RewrittenOp> glue,
                  const KernelPlan &plan, IRMapping &local, Attribute tag) {
    if (glue.empty())
      return true;
    llvm::SmallPtrSet<Operation *, 8> inGlue;
    for (const RewrittenOp &op : glue)
      inGlue.insert(op.op);
    llvm::SetVector<Value> read;
    SmallVector<Value> yielded;
    for (const RewrittenOp &op : glue) {
      for (Value operand : op.op->getOperands())
        if (!inGlue.contains(operand.getDefiningOp()))
          read.insert(operand);
      for (Value result : op.op->getResults())
        if (llvm::any_of(result.getUsers(), [&](Operation *user) {
              return !inGlue.contains(user);
            }))
          yielded.push_back(result);
    }
    SmallVector<Type> resultTypes;
    for (Value value : yielded) {
      const RewrittenOp &producer =
          *llvm::find_if(glue, [&](const RewrittenOp &op) {
            return op.op == value.getDefiningOp();
          });
      resultTypes.push_back(getLocalType(
          producer.assignment.outputs.front(),
          cast<RankedTensorType>(value.getType()).getElementType()));
    }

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
        bodyBuilder, loc, plan.assignment.mesh.digits,
        getPhysicalAxes(getAssignmentMesh(plan.kernel, plan.assignment)));
    SmallVector<Operation *> decoding =
        llvm::map_to_vector(*body, [](Operation &op) { return &op; });
    for (const RewrittenOp &op : glue) {
      FailureOr<Value> emitted =
          emitGlue(bodyBuilder, op, coordinates, mapping);
      if (failed(emitted))
        return false;
      mapping.map(op.op->getResult(0), *emitted);
    }
    for (Operation *op : llvm::reverse(decoding))
      if (op->use_empty())
        op->erase();
    bodyBuilder.create<DistributedYieldOp>(
        loc, TypeRange{}, llvm::map_to_vector(yielded, [&](Value value) {
          return mapping.lookup(value);
        }));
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
  // lowered through Shardy reads it too.
  SmallVector<Value> spliceRun(OpBuilder &builder, Location loc,
                               TermPiece::Run &run, ArrayRef<Source> reads,
                               ValueRange inputs,
                               ArrayRef<SmallVector<Value>> pieceResults,
                               Attribute tag) {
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
    return SmallVector<Value>(kernel.getResults());
  }

  // Splices one collective of a term and its await at function level, reading
  // `input`, and returns the await's result.
  Value spliceCollective(OpBuilder &builder, TermPiece::Collective &piece,
                         Value input, Attribute tag) {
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
    builder.clone(*piece.op, mapping);
    Operation *await = builder.clone(*piece.await, mapping);
    // The tag of a collective sits on its await (kDerivationTermAttrName).
    if (tag)
      await->setAttr(kDerivationTermAttrName, tag);
    return mapping.lookup(piece.await.getValue());
  }

  // Splices `pieces` before `builder`'s insertion point, in their order,
  // reading the term's per-device `inputs`, and returns the term's outputs.
  SmallVector<Value> spliceTerm(OpBuilder &builder, Location loc,
                                TermPieces &pieces, ValueRange inputs,
                                Attribute tag) {
    SmallVector<SmallVector<Value>> pieceResults;
    for (TermPiece &piece : pieces.pieces) {
      if (auto *run = std::get_if<TermPiece::Run>(&piece.content)) {
        pieceResults.push_back(spliceRun(builder, loc, *run, piece.reads,
                                         inputs, pieceResults, tag));
        continue;
      }
      assert(piece.reads.size() == 1 && "a collective reads its input");
      Value input =
          resolveSource(builder, piece.reads.front(), inputs, pieceResults);
      pieceResults.push_back({spliceCollective(
          builder, std::get<TermPiece::Collective>(piece.content), input,
          tag)});
    }
    return llvm::map_to_vector(pieces.outputs, [&](const Source &source) {
      return resolveSource(builder, source, inputs, pieceResults);
    });
  }

  // Replaces a term kernel by its glue kernels and its term's pieces (see the
  // section comment). Fails, with the error emitted, when the term's or a
  // reshape's base case does.
  bool spliceTermKernel(const KernelPlan &plan) {
    DistributedKernelOp kernel = plan.kernel;
    ArrayRef<RewrittenOp> ops = plan.rewritten;
    const RewrittenOp *term = llvm::find_if(
        ops, [](const RewrittenOp &op) { return isa<TermOp>(op.op); });
    FailureOr<LoweredTerm> lowered =
        lowerTermPerDevice(*term->entry, term->op, term->assignment,
                           getAssignmentMesh(term->op, term->assignment));
    if (failed(lowered))
      return false;
    TermPieces pieces =
        cutAtCollectives(std::move(*lowered), Placement::Latest);

    Block &body = kernel.getBody().front();
    Attribute tag = kernel->getAttr(kDerivationTermAttrName);
    OpBuilder builder(kernel);
    IRMapping local;
    local.map(body.getArguments(), kernel.getArguments());
    size_t termIndex = term - ops.begin();
    if (!spliceGlue(builder, ops.take_front(termIndex), plan, local, tag))
      return false;
    SmallVector<Value> termInputs =
        llvm::map_to_vector(term->op->getOperands(),
                            [&](Value value) { return local.lookup(value); });
    local.map(term->op->getResults(),
              spliceTerm(builder, kernel.getLoc(), pieces, termInputs, tag));
    if (!spliceGlue(builder, ops.drop_front(termIndex + 1), plan, local, tag))
      return false;

    for (auto [result, yielded] : llvm::zip_equal(
             kernel.getResults(), body.getTerminator()->getOperands())) {
      Value spliced = local.lookup(yielded);
      assert(spliced.getType() == result.getType() &&
             "a term kernel's pieces yield its per-device results");
      result.replaceAllUsesWith(spliced);
    }
    kernel.erase();
    return true;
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

} // namespace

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
