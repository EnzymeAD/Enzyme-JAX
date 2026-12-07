#include "Utilities.h"

#include "GrammarKinds/GatherScatter.h"
#include "GrammarRegistry.h"

#include "src/enzyme_ad/jax/Dialect/Ops.h"
#include "src/enzyme_ad/jax/Utils.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/IR/AttrTypeSubElements.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Transforms/RegionUtils.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/ir/utils.h"
#include "shardy/dialect/sdy/transforms/propagation/op_sharding_rule_builder.h"
#include "shardy/dialect/sdy/transforms/propagation/op_sharding_rule_registry.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetVector.h"

#include <functional>

namespace mlir::enzyme::distributed {

LogicalResult emitInterleavedLayoutError(Operation *op) {
  return op->emitError() << "expected the physical factors of each dimension "
                            "to be major to its device-local factors";
}

using namespace ::mlir::enzyme::axis;

namespace {

::mlir::Region *
buildSyntheticReductionBody(::mlir::stablehlo::ReduceOpKind reductionKind,
                            ::mlir::Type elementType,
                            std::shared_ptr<::mlir::Region> &storage) {
  if (!elementType ||
      reductionKind == ::mlir::stablehlo::ReduceOpKind::Unknown) {
    return nullptr;
  }

  auto context = elementType.getContext();
  storage = std::make_shared<::mlir::Region>();
  ::mlir::Block *block = new ::mlir::Block();
  storage->push_back(block);

  auto scalarTensorType = ::mlir::RankedTensorType::get({}, elementType);
  auto loc = ::mlir::UnknownLoc::get(context);
  block->addArgument(scalarTensorType, loc);
  block->addArgument(scalarTensorType, loc);

  ::mlir::OpBuilder builder(context);
  builder.setInsertionPointToStart(block);
  auto lhs = block->getArgument(0);
  auto rhs = block->getArgument(1);
  ::mlir::Value result = ::mlir::stablehlo::CreateReductionOpGeneral(
      builder, loc, reductionKind, lhs, rhs);

  builder.create<::mlir::stablehlo::ReturnOp>(loc, result);
  return storage.get();
}

} // namespace

Operation *lookupSymbolInEnclosingScopes(Operation *from,
                                         FlatSymbolRefAttr symRef) {
  if (!from || !symRef) {
    return nullptr;
  }

  for (auto *scope = from; scope; scope = scope->getParentOp()) {
    if (!scope->hasTrait<OpTrait::SymbolTable>()) {
      continue;
    }
    if (auto *op = SymbolTable::lookupSymbolIn(scope, symRef)) {
      return op;
    }
  }

  return nullptr;
}

std::optional<DenseNumberingFault>
findDenseNumberingFault(ArrayRef<PhysicalCommAxisType> physicalAxes) {
  SmallVector<size_t> byIdStride =
      llvm::to_vector(llvm::seq<size_t>(0, physicalAxes.size()));
  llvm::stable_sort(byIdStride, [&](size_t lhs, size_t rhs) {
    return physicalAxes[lhs].getIdStride() < physicalAxes[rhs].getIdStride();
  });
  uint64_t count = 1;
  for (size_t index : byIdStride) {
    PhysicalCommAxisType axis = physicalAxes[index];
    if (axis.getExtent() == 1)
      continue;
    if (axis.getIdStride() != count)
      return DenseNumberingFault{index, count};
    count *= axis.getExtent();
  }
  return std::nullopt;
}

bool numbersDevicesDensely(ArrayRef<PhysicalCommAxisType> physicalAxes) {
  return !findDenseNumberingFault(physicalAxes).has_value();
}

uint64_t getDenseDeviceCount(ArrayRef<PhysicalCommAxisType> physicalAxes) {
  assert(numbersDevicesDensely(physicalAxes) &&
         "expected the physical axes to number devices densely");
  uint64_t count = 1;
  for (PhysicalCommAxisType axis : physicalAxes)
    count *= axis.getExtent();
  return count;
}

PhysicalMeshOp getProgramMesh(ModuleOp moduleOp) {
  auto meshes = moduleOp.getOps<PhysicalMeshOp>();
  return llvm::hasSingleElement(meshes) ? *meshes.begin() : PhysicalMeshOp();
}

FailureOr<PhysicalMeshOp> resolvePhysicalMesh(Operation *from,
                                              FlatSymbolRefAttr symbol,
                                              PhysicalMeshOp programMesh) {
  if (programMesh && symbol &&
      symbol.getAttr() == programMesh.getSymNameAttr() &&
      SymbolTable::getNearestSymbolTable(from) == programMesh->getParentOp())
    return programMesh;
  return resolveSymbolOpFromAttr<PhysicalMeshOp>(from, symbol);
}

FailureOr<PhysicalMeshOp> findUniquePhysicalMesh(ModuleOp moduleOp) {
  if (!moduleOp) {
    return failure();
  }

  unsigned physicalMeshCount = 0;
  PhysicalMeshOp physicalMesh;
  for (PhysicalMeshOp meshOp : moduleOp.getOps<PhysicalMeshOp>()) {
    ++physicalMeshCount;
    if (physicalMeshCount == 1) {
      physicalMesh = meshOp;
    }
    if (physicalMeshCount > 1) {
      moduleOp.emitError()
          << "expected exactly one distributed physical mesh in module, found "
          << physicalMeshCount;
      return failure();
    }
  }

  if (physicalMeshCount == 0) {
    moduleOp.emitError()
        << "expected exactly one distributed physical mesh in module, found 0";
    return failure();
  }

  return physicalMesh;
}

bool isAxisAlgebraOp(Operation *op) {
  return isa<axis::AxisDialect>(op->getDialect()) ||
         isa<GetPhysicalMeshAxesOp, ReplicationAxisOp>(op);
}

void eraseUnusedAxisOps(ArrayRef<Operation *> candidates) {
  // An op is only erased once it has no uses, so no live op refers to an erased
  // one and no erased op is ever re-inserted into `pending`.
  llvm::SetVector<Operation *> pending(candidates.begin(), candidates.end());
  while (!pending.empty()) {
    Operation *op = pending.pop_back_val();
    if (!isAxisAlgebraOp(op) || !op->use_empty())
      continue;
    for (Value operand : op->getOperands())
      if (Operation *definition = operand.getDefiningOp())
        pending.insert(definition);
    op->erase();
  }
}

GetPhysicalMeshAxesOp buildGetPhysicalMeshAxes(OpBuilder &builder, Location loc,
                                               PhysicalMeshOp physicalMesh) {
  SmallVector<Type> axisTypes;
  for (Attribute axisAttr : physicalMesh.getAxesAttr()) {
    axisTypes.push_back(cast<TypeAttr>(axisAttr).getValue());
  }
  return builder.create<GetPhysicalMeshAxesOp>(
      loc, axisTypes, FlatSymbolRefAttr::get(physicalMesh.getSymNameAttr()));
}

SmallVector<uint64_t> getPrimeFactors(uint64_t extent) {
  SmallVector<uint64_t> primes;
  for (uint64_t divisor = 2; divisor <= extent / divisor; ++divisor) {
    for (; extent % divisor == 0; extent /= divisor)
      primes.push_back(divisor);
  }
  if (extent > 1)
    primes.push_back(extent);
  return primes;
}

SmallVector<uint64_t> getPrimeDigitStrides(uint64_t extent) {
  return axis::digitStrides(getPrimeFactors(extent));
}

SmallVector<uint64_t> getMeshPrimes(PhysicalMeshOp physicalMesh) {
  SmallVector<uint64_t> primes;
  for (Attribute axisAttr : physicalMesh.getAxesAttr())
    llvm::append_range(primes,
                       getPrimeFactors(cast<PhysicalCommAxisType>(
                                           cast<TypeAttr>(axisAttr).getValue())
                                           .getExtent()));
  llvm::sort(primes);
  primes.erase(llvm::unique(primes), primes.end());
  return primes;
}

::llvm::SmallVector<TypedValue<::mlir::enzyme::axis::AxisFactorType>>
filterOutReplicationFactors(
    TypedValueArrayRef<::mlir::enzyme::axis::AxisFactorType> factors) {
  llvm::SmallVector<TypedValue<::mlir::enzyme::axis::AxisFactorType>>
      filteredFactors;
  for (auto factor : factors) {
    // type of factor should wrap replication axis if it is a replication factor
    auto factorType =
        cast<::mlir::enzyme::axis::AxisFactorType>(factor.getType());
    ::mlir::Type axisType = factorType.getAxisType();
    if (!isa<::mlir::enzyme::distributed::ReplicationAxisType>(axisType)) {
      filteredFactors.push_back(factor);
    }
  }
  return filteredFactors;
}

// `rule` with `factors` made need-replication: the op runs whole along their
// dimensions. Shardy requires each factor to have one type, so `factors` may
// hold only reduction and pass-through factors; reduction ones leave the
// reduction list, so no partial results need combining.
static ::mlir::sdy::OpShardingRuleAttr
replicateFactors(::mlir::sdy::OpShardingRuleAttr rule,
                 ::llvm::ArrayRef<int64_t> factors) {
  assert(llvm::all_of(factors,
                      [&](int64_t factor) {
                        return rule.isReductionFactor(factor) ||
                               rule.isPassThroughFactor(factor);
                      }) &&
         "only reduction and pass-through factors can be made "
         "need-replication");
  llvm::SmallVector<int64_t> needReplication(rule.getNeedReplicationFactors());
  llvm::append_range(needReplication, factors);
  llvm::sort(needReplication);
  needReplication.erase(llvm::unique(needReplication), needReplication.end());
  llvm::SmallVector<int64_t> reduction;
  for (int64_t factor : rule.getReductionFactors())
    if (!llvm::is_contained(factors, factor))
      reduction.push_back(factor);
  return ::mlir::sdy::OpShardingRuleAttr::get(
      rule.getContext(), rule.getFactorSizes(), rule.getOperandMappings(),
      rule.getResultMappings(), reduction, needReplication,
      rule.getPermutationFactors(), rule.getBlockedPropagationFactors(),
      rule.isCustom());
}

// `rule` with the reduction factors `factors` made pass-through, so that no
// edge combines partial results over them.
static ::mlir::sdy::OpShardingRuleAttr
passThroughFactors(::mlir::sdy::OpShardingRuleAttr rule,
                   ::llvm::ArrayRef<int64_t> factors) {
  assert(llvm::all_of(
             factors,
             [&](int64_t factor) { return rule.isReductionFactor(factor); }) &&
         "only reduction factors are made pass-through");
  llvm::SmallVector<int64_t> reduction;
  for (int64_t factor : rule.getReductionFactors())
    if (!llvm::is_contained(factors, factor))
      reduction.push_back(factor);
  return ::mlir::sdy::OpShardingRuleAttr::get(
      rule.getContext(), rule.getFactorSizes(), rule.getOperandMappings(),
      rule.getResultMappings(), reduction, rule.getNeedReplicationFactors(),
      rule.getPermutationFactors(), rule.getBlockedPropagationFactors(),
      rule.isCustom());
}

// The dimensions along which `op` moves elements to other positions while
// keeping the dimension's size, or picks elements by their position in the
// whole tensor:
// - those of a pad with nonzero low, high or interior padding;
// - those of a dynamic_update_slice where the update is smaller than the
//   operand;
// - the rotated dimension of an enzymexla.rotate;
// - dimensionX and dimensionY of an enzymexla.update_without_corners, which
//   compares positions against its global corner bounds.
// Empty for every other op.
static ::llvm::SmallVector<int64_t>
getDataMovingDimensions(::mlir::Operation *op) {
  ::llvm::SmallVector<int64_t> dimensions;
  if (auto pad = dyn_cast<::mlir::stablehlo::PadOp>(op)) {
    for (auto [dimension, low, high, interior] :
         llvm::enumerate(pad.getEdgePaddingLow(), pad.getEdgePaddingHigh(),
                         pad.getInteriorPadding()))
      if (low != 0 || high != 0 || interior != 0)
        dimensions.push_back(dimension);
  } else if (auto update =
                 dyn_cast<::mlir::stablehlo::DynamicUpdateSliceOp>(op)) {
    for (auto [dimension, operandSize, updateSize] :
         llvm::enumerate(update.getOperand().getType().getShape(),
                         update.getUpdate().getType().getShape()))
      if (operandSize != updateSize)
        dimensions.push_back(dimension);
  } else if (auto rotate = dyn_cast<::mlir::enzymexla::RotateOp>(op)) {
    dimensions.push_back(rotate.getDimension());
  } else if (auto corners =
                 dyn_cast<::mlir::enzymexla::UpdateWithoutCornersOp>(op)) {
    dimensions.push_back(corners.getDimensionX());
    dimensions.push_back(corners.getDimensionY());
  }
  return dimensions;
}

// `rule` with every pass-through factor of `op`'s data-moving dimensions made
// need-replication.
//
// Our readers take pass-through to mean that each device computes its own
// block with no communication, and the per-device lowering emits the op on
// local blocks unchanged, so a dimension the op moves data along, or reads
// positions along, must not be pass-through. Shardy's rules for pad and
// dynamic_update_slice already mark these dimensions kPermutation, so for them
// this only guards against a rule that marks one pass-through. The registered
// rules of enzymexla.rotate (a factor is kPermutation only where a dimension's
// size changes) and enzymexla.update_without_corners (pointwise) bring their
// dimensions in pass-through, and this makes them need-replication.
//
// For every such op the data-moving dimensions index the tensor operands
// (pad's operand, dynamic_update_slice's operand and update, rotate's
// operand, update_without_corners' operand and update), and every other
// operand is a scalar, so a dimension is looked up in each operand of a
// higher rank.
static ::mlir::sdy::OpShardingRuleAttr
replicateDataMovingFactors(::mlir::Operation *op,
                           ::mlir::sdy::OpShardingRuleAttr rule) {
  ::llvm::SmallVector<int64_t> factors;
  for (int64_t dimension : getDataMovingDimensions(op))
    for (::mlir::sdy::TensorMappingAttr mapping : rule.getOperandMappings())
      if (dimension < mapping.getRank())
        for (int64_t factor :
             mapping.getDimMappings()[dimension].getFactorIndices())
          if (rule.isPassThroughFactor(factor))
            factors.push_back(factor);
  if (factors.empty())
    return rule;
  return replicateFactors(rule, factors);
}

// The operand dimensions a gather reads at positions its indices give: the
// collapsed ones, and indexed ones the slice doesn't cover whole.
static ::llvm::SmallVector<int64_t>
getIndexedDimensions(::mlir::stablehlo::GatherOp gather) {
  ::mlir::stablehlo::GatherDimensionNumbersAttr dimensionNumbers =
      gather.getDimensionNumbers();
  ::llvm::SmallVector<int64_t> indexed(
      dimensionNumbers.getCollapsedSliceDims());
  ::llvm::ArrayRef<int64_t> operandShape =
      gather.getOperand().getType().getShape();
  for (int64_t dimension : dimensionNumbers.getStartIndexMap())
    if (gather.getSliceSizes()[dimension] != operandShape[dimension])
      indexed.push_back(dimension);
  return indexed;
}

// The input dimensions a scatter writes at positions its indices give: the
// inserted ones, and indexed ones the update window doesn't cover whole. Every
// input and update has the same shape, so the first ones stand for all.
static ::llvm::SmallVector<int64_t>
getIndexedDimensions(::mlir::stablehlo::ScatterOp scatter) {
  ::mlir::stablehlo::ScatterDimensionNumbersAttr dimensionNumbers =
      scatter.getScatterDimensionNumbers();
  ::llvm::SmallVector<int64_t> indexed(
      dimensionNumbers.getInsertedWindowDims());
  ::llvm::ArrayRef<int64_t> inputShape =
      cast<RankedTensorType>(scatter.getInputs().front().getType()).getShape();
  ::llvm::ArrayRef<int64_t> updateShape =
      cast<RankedTensorType>(scatter.getUpdates().front().getType()).getShape();
  // The input dimensions that are neither inserted nor batching map in order
  // to the update window dimensions.
  ::llvm::ArrayRef<int64_t> windowDims = dimensionNumbers.getUpdateWindowDims();
  int64_t window = 0;
  for (int64_t dimension : ::llvm::seq<int64_t>(0, inputShape.size())) {
    if (::llvm::is_contained(dimensionNumbers.getInsertedWindowDims(),
                             dimension) ||
        ::llvm::is_contained(dimensionNumbers.getInputBatchingDims(),
                             dimension))
      continue;
    int64_t updateDimension = windowDims[window++];
    if (::llvm::is_contained(dimensionNumbers.getScatterDimsToOperandDims(),
                             dimension) &&
        updateShape[updateDimension] != inputShape[dimension])
      indexed.push_back(dimension);
  }
  return indexed;
}

// The factors of `rule`, a gather's or scatter's rule, that its base case
// lowers from the layout on any mesh (GrammarKinds/Gather.cpp, Scatter.cpp):
// - a gather's collapsed dimensions that its start indices index, where the
//   factor is a reduction, when addition has an identity on its element type
//   (hasReductionIdentity; f8E8M0FNU has no zero);
// - a scatter's inserted window dimensions that its indices index, where the
//   factor is pass-through;
// - a scatter's reduction factors on no input dimension (its index batch
//   dimensions), which Shardy's rule makes reductions only for a combiner it
//   recognizes.
static ::llvm::SmallVector<int64_t>
getBaseCaseFactors(::mlir::Operation *op,
                   ::mlir::sdy::OpShardingRuleAttr rule) {
  // The gather's operand and the scatter's first input are operand 0.
  ::mlir::sdy::TensorMappingAttr mapping = rule.getOperandMapping(0);
  ::llvm::SmallVector<int64_t> factors;
  auto addIndexed = [&](::llvm::ArrayRef<int64_t> collapsedDims,
                        ::llvm::ArrayRef<int64_t> indexMap,
                        ::mlir::sdy::FactorType type) {
    for (int64_t dimension : collapsedDims)
      if (::llvm::is_contained(indexMap, dimension))
        for (int64_t factor :
             mapping.getDimMappings()[dimension].getFactorIndices())
          if (rule.getFactorType(factor) == type)
            factors.push_back(factor);
  };
  if (auto gather = dyn_cast<::mlir::stablehlo::GatherOp>(op)) {
    ::mlir::stablehlo::GatherDimensionNumbersAttr numbers =
        gather.getDimensionNumbers();
    if (hasReductionIdentity(gather->getResultTypes(),
                             ::mlir::stablehlo::ReduceOpKind::Add))
      addIndexed(numbers.getCollapsedSliceDims(), numbers.getStartIndexMap(),
                 ::mlir::sdy::FactorType::kReduction);
  } else if (auto scatter = dyn_cast<::mlir::stablehlo::ScatterOp>(op)) {
    ::mlir::stablehlo::ScatterDimensionNumbersAttr numbers =
        scatter.getScatterDimensionNumbers();
    addIndexed(numbers.getInsertedWindowDims(),
               numbers.getScatterDimsToOperandDims(),
               ::mlir::sdy::FactorType::kPassThrough);
    for (int64_t factor : rule.getReductionFactors())
      if (::llvm::none_of(mapping.getDimMappings(),
                          [&](::mlir::sdy::DimMappingAttr dimension) {
                            return ::llvm::is_contained(
                                dimension.getFactorIndices(), factor);
                          }))
        factors.push_back(factor);
  }
  return factors;
}

// `rule` with the factors of a gather's or scatter's indexed operand
// dimensions, and its reduction factors, made need-replication, except those
// its base case lowers (getBaseCaseFactors).
//
// Shardy's lowering of these factors reads the device's position:
// - a held indexed dimension shifts the indices by the device's offset, and a
//   gather also masks the rows the device doesn't own (a scatter relies on
//   out-of-bounds updates being dropped);
// - a gather's held reduction factor (an operand dimension sliced to 1) keeps
//   only the device that owns the slice;
// - a scatter's held reduction factor (its index batch dimension) fills every
//   device but one with the combiner's identity.
// Those positions are right only on a contiguous layout over a mesh numbered
// row-major, and the per-device lowering hands Shardy other layouts too. The
// factors left shardable need no position (whole offset or update window
// dimensions, index batch and explicit batch dimensions), or are lowered by
// the op's base case, which reads positions from the layout on any mesh.
// Holding one selects the base case: a gather's or a scatter's held reduction
// factor, which getOrSynthesizeOpShardingRule then makes a terminal factor,
// makes it reduce over a mesh digit (selectsLoweringOnlyBaseCase), and a
// scatter's held indexed dimension is held on its result (needsBaseCase).
//
// The indexed dimensions come from the op's dimension numbers rather than the
// rule's factor types, so a custom rule can't open them: one that makes a
// gather's indexed collapsed dimension pass-through would let it be held on
// the result too, which the base case doesn't lower. Partially
// sliced non-indexed dimensions stay closed through the factor types of
// Shardy's own rule.
static ::mlir::sdy::OpShardingRuleAttr
replicateIndexedFactors(::mlir::Operation *op,
                        ::mlir::sdy::OpShardingRuleAttr rule) {
  ::llvm::SmallVector<int64_t> indexed;
  if (auto gather = dyn_cast<::mlir::stablehlo::GatherOp>(op))
    indexed = getIndexedDimensions(gather);
  else if (auto scatter = dyn_cast<::mlir::stablehlo::ScatterOp>(op))
    indexed = getIndexedDimensions(scatter);
  else
    return rule;
  ::llvm::SmallVector<int64_t> lowered = getBaseCaseFactors(op, rule);
  ::mlir::sdy::TensorMappingAttr mapping = rule.getOperandMapping(0);
  ::llvm::SmallVector<int64_t> factors;
  auto close = [&](int64_t factor) {
    if (!::llvm::is_contained(lowered, factor))
      factors.push_back(factor);
  };
  for (int64_t dimension : indexed)
    for (int64_t factor :
         mapping.getDimMappings()[dimension].getFactorIndices())
      if (rule.isReductionFactor(factor) || rule.isPassThroughFactor(factor))
        close(factor);
  for (int64_t factor : rule.getReductionFactors())
    close(factor);
  if (factors.empty())
    return rule;
  return replicateFactors(rule, factors);
}

// The pass-through factors of `rule` on dimensions that `op` computes over as a
// whole, though Shardy's rule lets them be sharded:
// - an rng_bit_generator's output, since every device would draw the same
//   numbers from the one replicated state;
// - those named by `entry`, the op's lowering-only base case (null if it has
//   none), through GrammarKindEntry::wholeFactors, such as a solver's problem
//   dimensions.
//
// Shardy also lists CompactWyHelper and InvertDiagBlocks{Lower,Upper}Triangular
// as pointwise, but their operand layouts aren't documented in Shardy, XLA or
// JAX, so their rules are left as Shardy builds them.
static ::llvm::SmallVector<int64_t>
getWholeTensorFactors(::mlir::Operation *op, const GrammarKindEntry *entry,
                      ::mlir::sdy::OpShardingRuleAttr rule) {
  if (isa<::mlir::stablehlo::RngBitGeneratorOp>(op)) {
    ::llvm::SmallVector<int64_t> factors;
    for (::mlir::sdy::DimMappingAttr dimension :
         rule.getResultMappings()[1].getDimMappings())
      for (int64_t factor : dimension.getFactorIndices())
        if (rule.isPassThroughFactor(factor))
          factors.push_back(factor);
    return factors;
  }
  if (entry && entry->wholeFactors)
    return entry->wholeFactors(op, rule);
  return {};
}

// The kind of reduction `reduceOp`'s reducer performs, restricting `rule` to
// match. The reduction factors stay splittable only for a reducer of an
// associative kind that classifyReduceBlockKind recognizes, which is what the
// collective lowerings carry; floating-point reassociation is accepted. Any
// other reducer, including one that captures a value from outside its region,
// gets its reduction factors made need-replication, so the reduce runs whole
// along the reduced dimensions.
static ::mlir::stablehlo::ReduceOpKind
classifyReduceAndRestrictRule(::mlir::stablehlo::ReduceOp reduceOp,
                              ::mlir::sdy::OpShardingRuleAttr &rule) {
  ::mlir::stablehlo::ReduceOpKind kind =
      ::mlir::stablehlo::CheckCommonReduceOp(reduceOp).kind;
  if (kind == ::mlir::stablehlo::ReduceOpKind::Unknown)
    rule = replicateFactors(rule, rule.getReductionFactors());
  return kind;
}

// The kind of reduction `scatter`'s combiner performs, restricting `rule` to
// match: the kind of the combiner's one associative op over its two arguments
// (classifyReduceBlockKind). The base case reduces over a held index batch
// dimension by filling every device but one with the combiner's identity, so
// the reduction factors are made need-replication when the kind has no
// identity on some input's element type (hasReductionIdentity): combiners this
// doesn't classify (overwrite, variadic), and complex max and min.
static ::mlir::stablehlo::ReduceOpKind
classifyScatterAndRestrictRule(::mlir::stablehlo::ScatterOp scatter,
                               ::mlir::sdy::OpShardingRuleAttr &rule) {
  ::mlir::stablehlo::ReduceOpKind kind =
      ::mlir::stablehlo::classifyReduceBlockKind(
          scatter.getUpdateComputation().front());
  if (!rule.getReductionFactors().empty() &&
      !hasReductionIdentity(scatter.getInputs().getTypes(), kind))
    rule = replicateFactors(rule, rule.getReductionFactors());
  return kind;
}

// `op`'s rule before the restrictions getOrSynthesizeOpShardingRule applies,
// from the first source that has one:
// - a custom rule on the op: the frontend's statement about this op, which
//   Shardy reads the same way;
// - `entry`, the op's lowering-only base case, when it builds the rule itself
//   (GrammarKindEntry::shardingRule);
// - Shardy: a rule left on the op, else its registry's.
// A rule on the op that isn't custom is Shardy's registry output, so it ranks
// below the entry's rule.
static ::mlir::sdy::OpShardingRuleAttr
getBaseShardingRule(::mlir::Operation *op, const GrammarKindEntry *entry) {
  auto ruleOnOp = op->getAttrOfType<::mlir::sdy::OpShardingRuleAttr>(
      ::mlir::sdy::kShardingRuleAttr);
  if (ruleOnOp && ruleOnOp.isCustom())
    return ruleOnOp;
  if (entry && entry->shardingRule)
    return entry->shardingRule(op);
  // Don't write the rule onto the op: reading a rule must leave the IR as is.
  return ::mlir::sdy::getOrCreateShardingRule(
      op, /*conservativePropagation=*/false, /*setShardingRuleOnOp=*/false);
}

OpShardingRuleAndReductionKind
getOrSynthesizeOpShardingRule(::mlir::Operation *op) {
  // Calls, collectives and local/global boundary ops (casts, anchors,
  // kernels) have no rule of their own: their axes are carried explicitly, or
  // come from the callee. They are never sharded or clustered as computation.
  if (!op ||
      isa<::mlir::CallOpInterface, PartitioningAnchorOpInterface,
          DistributedCollectiveOp, DistributedAwait>(op) ||
      isReshardPoint(op)) {
    return {};
  }
  // A term's Shardy rule (TermOp::getShardingRule) serves Shardy's own
  // propagation only; the distributed passes read its roles through
  // recognize(), which keeps its reduce kinds and custom-terminal axes.
  if (isa<TermOp>(op))
    return {};

  const GrammarKindEntry *entry =
      getGrammarRegistry(op->getContext()).lookupLoweringOnlyEntry(op);

  // The rule only says which factors are reductions. How partial results are
  // combined comes from the op: a reduce uses its own body (max, min, ...), a
  // scatter its combiner, and every other op with a reduction factor
  // (dot_general's contraction) sums.
  if (auto shardingRule = getBaseShardingRule(op, entry)) {
    // A pad, dynamic_update_slice, rotate or update_without_corners can't run
    // block by block along a dimension it moves data or reads positions along.
    shardingRule = replicateDataMovingFactors(op, shardingRule);
    // Nor can a gather or scatter along a dimension it indexes, except those
    // its base case lowers.
    shardingRule = replicateIndexedFactors(op, shardingRule);
    // Nor can an rng_bit_generator's output or a solver's matrices.
    if (::llvm::SmallVector<int64_t> whole =
            getWholeTensorFactors(op, entry, shardingRule);
        !whole.empty())
      shardingRule = replicateFactors(shardingRule, whole);
    ::mlir::stablehlo::ReduceOpKind reductionKind =
        ::mlir::stablehlo::ReduceOpKind::Add;
    std::shared_ptr<::mlir::Region> reductionBody;
    if (auto reduceOp = dyn_cast<::mlir::stablehlo::ReduceOp>(op)) {
      reductionKind = classifyReduceAndRestrictRule(reduceOp, shardingRule);
      reductionBody = std::make_shared<::mlir::Region>();
      ::mlir::IRMapping regionMapper;
      reduceOp.getRegion().cloneInto(reductionBody.get(), regionMapper);
    } else if (auto scatter = dyn_cast<::mlir::stablehlo::ScatterOp>(op)) {
      reductionKind = classifyScatterAndRestrictRule(scatter, shardingRule);
    }
    // The base case reduces over its terminal factors itself. Only those the
    // restrictions above left reductions stay shardable.
    ::llvm::SmallVector<int64_t> terminal;
    if (entry && entry->terminalFactors)
      for (int64_t factor : entry->terminalFactors(op, shardingRule))
        if (shardingRule.isReductionFactor(factor))
          terminal.push_back(factor);
    if (!terminal.empty())
      shardingRule = passThroughFactors(shardingRule, terminal);
    OpShardingRuleAndReductionKind result(shardingRule, reductionKind,
                                          std::move(reductionBody));
    result.terminalFactors = std::move(terminal);
    return result;
  }

  // Rule registry missing some cases for us, so we construct our own
  ::mlir::sdy::OpShardingRuleAttr synthesizedRule;
  ::mlir::stablehlo::ReduceOpKind reductionKind =
      ::mlir::stablehlo::ReduceOpKind::Add;
  std::shared_ptr<::mlir::Region> reductionBody;
  if (isa<::mlir::stablehlo::ConstantOp, ::mlir::sdy::ConstantOp>(op)) {
    // Constants are pointwise over their single result tensor shape.
    Value result = op->getResult(0);
    synthesizedRule = ::mlir::sdy::OpShardingRuleBuilder(op)
                          .addPointwise(::mlir::sdy::getTensorShape(result))
                          .build();
  } else if (auto iotaOp = dyn_cast<::mlir::stablehlo::IotaOp>(op)) {
    // TODO: once pattern-based lowering can shard an iota with device offsets,
    // make the iota dimension pass-through like the others.
    //
    // Shardy registers no rule for iota. Sharding along the iota dimension
    // isn't supported yet, so it is a need-replication factor, which
    // ShardyLogicalAxisAnalysis localizes as a device-local axis together with
    // every dimension it unifies with. Every other dimension is pointwise.
    int64_t iotaDimension = iotaOp.getIotaDimension();
    auto factorType = [&](int64_t dimension) {
      return dimension == iotaDimension
                 ? ::mlir::sdy::FactorType::kNeedReplication
                 : ::mlir::sdy::FactorType::kPassThrough;
    };
    synthesizedRule =
        ::mlir::sdy::OpShardingRuleBuilder(op)
            .addPointwise(::mlir::sdy::getTensorShape(iotaOp.getResult()),
                          factorType)
            .build();
  } else if (auto reduceOp = dyn_cast<::mlir::stablehlo::ReduceOp>(op)) {
    // Reductions can be split on any non-reduce dimension and require a
    // reduction factor on the dimensions being reduced, restricted by
    // classifyReduceAndRestrictRule.
    reductionBody = std::make_shared<::mlir::Region>();
    ::mlir::IRMapping regionMapper;
    reduceOp.getRegion().cloneInto(reductionBody.get(), regionMapper);
    auto inputType =
        dyn_cast<RankedTensorType>(reduceOp.getOperand(0).getType());
    auto resultType =
        dyn_cast<RankedTensorType>(reduceOp.getResult(0).getType());
    if (!inputType || !resultType) {
      return {};
    }

    auto builder = ::mlir::sdy::OpShardingRuleBuilder(op);
    int64_t resultDimIdx = 0;
    for (int64_t inputDimIdx = 0; inputDimIdx < inputType.getRank();
         ++inputDimIdx) {
      if (inputType.isDynamicDim(inputDimIdx)) {
        return {};
      }

      bool isReductionDim =
          llvm::is_contained(reduceOp.getDimensions(), inputDimIdx);
      int64_t resultDim = ::mlir::sdy::kNullDim;
      if (!isReductionDim) {
        if (resultDimIdx >= resultType.getRank() ||
            resultType.isDynamicDim(resultDimIdx)) {
          return {};
        }
        resultDim = resultDimIdx++;
      }

      builder.addFactor({inputDimIdx, ::mlir::sdy::kNullDim}, {resultDim},
                        inputType.getDimSize(inputDimIdx),
                        isReductionDim ? ::mlir::sdy::FactorType::kReduction
                                       : ::mlir::sdy::FactorType::kPassThrough);
    }

    if (resultDimIdx != resultType.getRank()) {
      return {};
    }

    synthesizedRule = builder.build();
    reductionKind = classifyReduceAndRestrictRule(reduceOp, synthesizedRule);
  }
  if (!synthesizedRule) {
    return {};
  }
  return {synthesizedRule, reductionKind, std::move(reductionBody)};
}

std::shared_ptr<::mlir::Region>
buildReductionBody(::mlir::stablehlo::ReduceOpKind kind,
                   ::mlir::Type elementType) {
  std::shared_ptr<::mlir::Region> body;
  buildSyntheticReductionBody(kind, elementType, body);
  return body;
}

bool hasTerminalFactors(::mlir::Operation *op) {
  const GrammarKindEntry *entry =
      getGrammarRegistry(op->getContext()).lookupLoweringOnlyEntry(op);
  return entry && entry->terminalFactors &&
         !getOrSynthesizeOpShardingRule(op).terminalFactors.empty();
}

::mlir::Region *OpShardingRuleAndReductionKind::getReductionBody(
    ::mlir::Type elementType) const {
  if (reductionBody) {
    return reductionBody.get();
  }
  return buildSyntheticReductionBody(reductionKind, elementType, reductionBody);
}

bool isReshardPoint(::mlir::Operation *op) {
  auto customCall = dyn_cast<::mlir::stablehlo::CustomCallOp>(op);
  return customCall && customCall.getCallTargetName() == kReshardPointTarget;
}

::mlir::Value buildReshardPoint(::mlir::OpBuilder &builder,
                                ::mlir::Location loc, ::mlir::Value input,
                                ::llvm::ArrayRef<bool> brokenDims) {
  auto type = cast<RankedTensorType>(input.getType());
  assert(type.hasStaticShape() && "a reshard point needs a static shape");
  assert(brokenDims.size() == static_cast<size_t>(type.getRank()) &&
         "expected one entry per dimension");
  MLIRContext *context = builder.getContext();
  // Operand dimension d maps to factor d. The result shares that factor when
  // d passes through and takes a fresh factor, numbered from the rank on, when
  // d is broken.
  ::llvm::SmallVector<int64_t> factorSizes(type.getShape());
  ::llvm::SmallVector<::mlir::sdy::DimMappingAttr> operandDims, resultDims;
  for (auto [dim, broken] : ::llvm::enumerate(brokenDims)) {
    int64_t operandFactor = dim;
    int64_t resultFactor = operandFactor;
    if (broken) {
      resultFactor = factorSizes.size();
      factorSizes.push_back(type.getDimSize(dim));
    }
    operandDims.push_back(
        ::mlir::sdy::DimMappingAttr::get(context, {operandFactor}));
    resultDims.push_back(
        ::mlir::sdy::DimMappingAttr::get(context, {resultFactor}));
  }
  auto rule = ::mlir::sdy::OpShardingRuleAttr::get(
      context, factorSizes,
      {::mlir::sdy::TensorMappingAttr::get(context, operandDims)},
      {::mlir::sdy::TensorMappingAttr::get(context, resultDims)},
      /*reductionFactors=*/{}, /*needReplicationFactors=*/{},
      /*permutationFactors=*/{}, /*blockedPropagationFactors=*/{},
      /*isCustomRule=*/true);
  auto reshardPoint = builder.create<::mlir::stablehlo::CustomCallOp>(
      loc, TypeRange{type}, ValueRange{input});
  reshardPoint.setCallTargetName(kReshardPointTarget);
  reshardPoint->setAttr(::mlir::sdy::kShardingRuleAttr, rule);
  return reshardPoint.getResult(0);
}

::mlir::Value buildReshardPointBreakingEveryDimension(
    ::mlir::OpBuilder &builder, ::mlir::Location loc, ::mlir::Value input) {
  int64_t rank = cast<RankedTensorType>(input.getType()).getRank();
  return buildReshardPoint(builder, loc, input,
                           ::llvm::SmallVector<bool>(rank, true));
}

::mlir::FailureOr<::llvm::SmallVector<bool>>
getReshardPointBrokenDims(::mlir::Operation *op) {
  assert(isReshardPoint(op) && "expected a reshard point");
  auto fail = [&](const ::llvm::Twine &message) {
    op->emitError() << kReshardPointTarget << ": " << message;
    return ::mlir::failure();
  };
  if (op->getNumOperands() != 1 || op->getNumResults() != 1) {
    return fail("expected exactly one operand and one result");
  }
  auto type = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!type || !type.hasStaticShape() || op->getOperand(0).getType() != type) {
    return fail("expected a statically shaped tensor operand whose type "
                "equals the result's");
  }
  auto rule = op->getAttrOfType<::mlir::sdy::OpShardingRuleAttr>(
      ::mlir::sdy::kShardingRuleAttr);
  if (!rule) {
    return fail("expected an sdy.sharding_rule naming the broken dimensions");
  }
  // Each dimension maps to one factor per side. A pass-through factor sits on
  // the same dimension of both sides and a broken dimension's two factors
  // appear nowhere else, so Shardy couples exactly the pass-through
  // dimensions across the op.
  auto operandDims = rule.getOperandMapping(0).getDimMappings();
  auto resultDims = rule.getResultMapping(0).getDimMappings();
  ::llvm::SmallVector<int64_t> operandFactors, resultFactors;
  ::llvm::DenseMap<int64_t, int64_t> factorUses;
  for (auto [operandDim, resultDim] :
       llvm::zip_equal(operandDims, resultDims)) {
    if (operandDim.getFactorIndices().size() != 1 ||
        resultDim.getFactorIndices().size() != 1) {
      return fail("expected each dimension to map to exactly one factor");
    }
    operandFactors.push_back(operandDim.getFactorIndices().front());
    resultFactors.push_back(resultDim.getFactorIndices().front());
    ++factorUses[operandFactors.back()];
    ++factorUses[resultFactors.back()];
  }
  ::llvm::SmallVector<bool> broken;
  for (auto [operandFactor, resultFactor] :
       llvm::zip_equal(operandFactors, resultFactors)) {
    bool isBroken = operandFactor != resultFactor;
    bool wellPlaced = isBroken ? factorUses[operandFactor] == 1 &&
                                     factorUses[resultFactor] == 1
                               : factorUses[operandFactor] == 2;
    if (!wellPlaced) {
      return fail("expected each factor on one dimension, either shared by "
                  "both sides or private to one side");
    }
    broken.push_back(isBroken);
  }
  if (!rule.getReductionFactors().empty() ||
      !rule.getNeedReplicationFactors().empty() ||
      !rule.getPermutationFactors().empty()) {
    return fail("expected only pass-through factors");
  }
  return broken;
}

CollectiveAndAwait
createCollectiveAndAwait(::mlir::OpBuilder &builder, ::mlir::Location loc,
                         ::mlir::Value inputObject, ::mlir::Value inputMesh,
                         ::mlir::Value outputMesh,
                         ::mlir::ValueRange reductionGroups,
                         ::mlir::Value mapping, ::mlir::Type outputType) {
  OperationState state(loc, DistributedCollectiveOp::getOperationName());
  state.addOperands(inputObject);
  state.addOperands(inputMesh);
  state.addOperands(outputMesh);
  state.addOperands(reductionGroups);
  state.addOperands(mapping);
  state.addTypes(::mlir::enzyme::distributed::AsynchHandleType::get(
      builder.getContext(), outputType));
  state.addAttribute("output_type", ::mlir::TypeAttr::get(outputType));
  for (size_t i = 0; i < reductionGroups.size(); ++i) {
    state.addRegion();
  }
  auto collective = cast<DistributedCollectiveOp>(builder.create(state));
  auto await = builder.create<DistributedAwait>(loc, outputType,
                                                collective.getAsyncHandle());
  return {collective, await};
}

bool isTriviallyLocalKernel(DistributedKernelOp kernelOp) {
  Block &body = kernelOp.getBody().front();
  for (auto [operand, blockArg] :
       llvm::zip(kernelOp.getArguments(), body.getArguments())) {
    if (operand.getType() != blockArg.getType()) {
      return false;
    }
  }
  auto yieldOp = cast<DistributedYieldOp>(body.getTerminator());
  for (auto [result, yieldOperand] :
       llvm::zip(kernelOp.getResults(), yieldOp.getReturns())) {
    if (result.getType() != yieldOperand.getType()) {
      return false;
    }
  }
  return true;
}

IndexedTensorShardingAttr buildEmptyShardingForType(::mlir::MLIRContext *ctx,
                                                    ::mlir::Type type) {
  auto emptyAxes = DenseI64ArrayAttr::get(ctx, ArrayRef<int64_t>{});
  SmallVector<DenseI64ArrayAttr> dimPartitioningAxes;
  if (auto rankedType = dyn_cast<RankedTensorType>(type)) {
    dimPartitioningAxes.append(rankedType.getRank(), emptyAxes);
  }
  return IndexedTensorShardingAttr::get(ctx, dimPartitioningAxes, emptyAxes);
}

SmallVector<Value> blockValuesReadBy(Operation *op, Block &block) {
  // Clustering calls this on every op its searches visit, so an op without
  // regions only filters its operands.
  if (op->getNumRegions() == 0) {
    SmallVector<Value> values;
    for (Value operand : op->getOperands())
      if (operand.getParentBlock() == &block)
        values.push_back(operand);
    return values;
  }
  llvm::SetVector<Value> values;
  op->walk<WalkOrder::PreOrder>([&](Operation *nested) {
    for (Value operand : nested->getOperands())
      if (operand.getParentBlock() == &block)
        values.insert(operand);
  });
  return values.takeVector();
}

SmallVector<Operation *> blockReadersOf(Operation *op, Block &block) {
  SmallVector<Operation *> readers;
  for (Operation *user : op->getUsers()) {
    if (user->getBlock() == &block)
      readers.push_back(user);
    else if (Operation *reader = block.findAncestorOpInBlock(*user))
      readers.push_back(reader);
  }
  return readers;
}

LogicalResult cloneCapturedDefinition(OpBuilder &builder, IRMapping &mapping,
                                      Value value, Operation *errorAnchor) {
  if (mapping.contains(value))
    return success();
  Operation *definingOp = value.getDefiningOp();
  if (!definingOp)
    return errorAnchor->emitError()
           << "kernel body captures a value with no defining op (an outer "
              "block argument), which cannot be inlined into a standalone "
              "module";
  for (Value operand : definingOp->getOperands())
    if (failed(cloneCapturedDefinition(builder, mapping, operand, errorAnchor)))
      return failure();
  builder.clone(*definingOp, mapping);
  return success();
}

// Calls `visit` on `op` and on each op nested in it that sees the symbols of
// the table holding `op`: the walk doesn't enter a nested symbol table, whose
// ops name its own symbols.
static void forEachOpInScope(Operation *op,
                             function_ref<void(Operation *)> visit) {
  op->walk<WalkOrder::PreOrder>([&](Operation *nested) {
    visit(nested);
    return nested->hasTrait<OpTrait::SymbolTable>() ? WalkResult::skip()
                                                    : WalkResult::advance();
  });
}

// Calls `fn` with the root name of each symbol reference in the attributes of
// the ops forEachOpInScope visits. Only the root is a symbol of the enclosing
// table, so a reference's nested names (@other::@x) are skipped.
static void forEachReferencedName(Operation *op,
                                  function_ref<void(StringAttr)> fn) {
  forEachOpInScope(op, [&](Operation *nested) {
    nested->getAttrDictionary().walk<WalkOrder::PreOrder>(
        [&](SymbolRefAttr ref) {
          fn(ref.getRootReference());
          return WalkResult::skip();
        });
  });
}

// Points each symbol reference in `ops`, within the scope forEachOpInScope
// gives, whose root `newNames` maps at the mapped name. Each reference is
// rewritten once, so a new name that is also an old one isn't redirected
// twice.
static void
renameSymbolReferences(ArrayRef<Operation *> ops,
                       const DenseMap<StringAttr, StringAttr> &newNames) {
  if (newNames.empty())
    return;
  AttrTypeReplacer replacer;
  replacer.addReplacement(
      [&](SymbolRefAttr ref)
          -> std::optional<std::pair<Attribute, WalkResult>> {
        Attribute replacement = ref;
        auto it = newNames.find(ref.getRootReference());
        if (it != newNames.end())
          replacement =
              SymbolRefAttr::get(it->second, ref.getNestedReferences());
        return std::make_pair(replacement, WalkResult::skip());
      });
  for (Operation *op : ops)
    forEachOpInScope(op, [&](Operation *nested) {
      replacer.replaceElementsIn(nested, /*replaceAttrs=*/true,
                                 /*replaceLocs=*/false,
                                 /*replaceTypes=*/false);
    });
}

void copyReferencedSymbols(ModuleOp module, ArrayRef<Operation *> roots,
                           Operation *source) {
  // Built on the first name, since most cut modules name no symbol.
  std::optional<SymbolTable> programSymbols, moduleSymbols;
  llvm::DenseSet<StringAttr> seen;
  DenseMap<StringAttr, StringAttr> newNames;
  SmallVector<Operation *> scanned(roots), worklist(roots);
  while (!worklist.empty()) {
    forEachReferencedName(worklist.pop_back_val(), [&](StringAttr name) {
      if (!seen.insert(name).second)
        return;
      if (!programSymbols) {
        programSymbols.emplace(SymbolTable::getNearestSymbolTable(source));
        moduleSymbols.emplace(module);
      }
      Operation *symbol = programSymbols->lookup(name);
      if (!symbol)
        return;
      Operation *copy = symbol->clone();
      if (StringAttr copyName = moduleSymbols->insert(copy); copyName != name)
        newNames[name] = copyName;
      worklist.push_back(copy);
      scanned.push_back(copy);
    });
  }
  renameSymbolReferences(scanned, newNames);
}

FailureOr<ModuleOp> buildKernelBodyModule(DistributedKernelOp kernelOp,
                                          bool copySymbols) {
  OpBuilder builder(kernelOp.getContext());
  auto module = ModuleOp::create(kernelOp.getLoc());

  Block &kernelBody = kernelOp.getBody().front();
  auto yield = cast<DistributedYieldOp>(kernelBody.getTerminator());

  auto fnType = builder.getFunctionType(kernelBody.getArgumentTypes(),
                                        yield.getOperandTypes());
  auto func =
      func::FuncOp::create(builder, kernelOp.getLoc(), "kernel", fnType);
  module.push_back(func);

  Block *entry = func.addEntryBlock();
  IRMapping mapping;
  mapping.map(kernelBody.getArguments(), entry->getArguments());
  builder.setInsertionPointToStart(entry);

  // Captures, including those used from nested regions, are materialized by
  // cloneCapturedDefinition (see its comment) ahead of the body.
  llvm::SetVector<Value> captured;
  getUsedValuesDefinedAbove(kernelOp.getBody(), captured);
  bool ok = llvm::all_of(captured, [&](Value value) {
    return succeeded(
        cloneCapturedDefinition(builder, mapping, value, kernelOp));
  });
  if (ok)
    for (Operation &op : kernelBody.without_terminator())
      builder.clone(op, mapping);

  SmallVector<Value> results;
  if (ok)
    for (Value value : yield.getReturns())
      results.push_back(mapping.lookup(value));
  if (!ok) {
    module.erase();
    return failure();
  }

  builder.create<func::ReturnOp>(kernelOp.getLoc(), results);
  if (copySymbols)
    copyReferencedSymbols(module, {func}, kernelOp);
  return module;
}

// Step 2 of spliceKernelBodyModule: copies the functions of patchedModule
// other than @kernel into the module containing kernelOp, whose body is
// already @kernel's.
static void spliceSiblingFunctions(DistributedKernelOp kernelOp,
                                   ModuleOp patchedModule) {
  SmallVector<func::FuncOp> siblings = llvm::filter_to_vector(
      patchedModule.getOps<func::FuncOp>(),
      [](func::FuncOp fn) { return fn.getSymName() != "kernel"; });
  if (siblings.empty())
    return;

  // DistributedKernelOp is only ever created inside a module in this
  // pipeline (buildDistributedSearchLoweringPipeline runs on a ModuleOp),
  // so this is an invariant to assert, not a case to fail on.
  auto containingModule = kernelOp->getParentOfType<ModuleOp>();
  assert(containingModule &&
         "DistributedKernelOp expected to live inside a module");
  SymbolTable containingSymbols(containingModule);

  // A sibling equal to the containing module's function of its name is
  // usually the copy buildKernelBodyModule made of that function, so it binds
  // to that function instead of being inserted again. It can do so only while
  // every sibling it names binds too: an inserted one may be renamed, and then
  // the references to it change.
  llvm::DenseSet<StringAttr> names, reused;
  for (func::FuncOp sibling : siblings) {
    names.insert(sibling.getSymNameAttr());
    auto existing =
        containingSymbols.lookup<func::FuncOp>(sibling.getSymNameAttr());
    if (existing &&
        OperationEquivalence::isEquivalentTo(
            sibling, existing, OperationEquivalence::Flags::IgnoreLocations))
      reused.insert(sibling.getSymNameAttr());
  }
  for (bool changed = true; changed;) {
    changed = false;
    for (func::FuncOp sibling : siblings) {
      if (!reused.contains(sibling.getSymNameAttr()))
        continue;
      bool namesInserted = false;
      forEachReferencedName(sibling, [&](StringAttr name) {
        namesInserted |= names.contains(name) && !reused.contains(name);
      });
      if (namesInserted) {
        reused.erase(sibling.getSymNameAttr());
        changed = true;
      }
    }
  }

  // Siblings are inserted first and references rewritten afterwards in one
  // simultaneous pass: an inserted sibling's new name (@x_1) may equal another
  // sibling's original name.
  DenseMap<StringAttr, StringAttr> newNames;
  SmallVector<Operation *> rewritten = llvm::map_to_vector(
      kernelOp.getBody().front(), [](Operation &op) { return &op; });
  for (func::FuncOp sibling : siblings) {
    if (reused.contains(sibling.getSymNameAttr()))
      continue;
    Operation *clone = sibling->clone();
    newNames[sibling.getSymNameAttr()] = containingSymbols.insert(clone);
    rewritten.push_back(clone);
  }
  renameSymbolReferences(rewritten, newNames);
}

LogicalResult spliceKernelBodyModule(DistributedKernelOp kernelOp,
                                     ModuleOp patchedModule) {
  SymbolTable patchedSymbols(patchedModule);
  auto patchedKernelFn = patchedSymbols.lookup<func::FuncOp>("kernel");
  if (!patchedKernelFn || patchedKernelFn.isDeclaration()) {
    return kernelOp.emitError() << "patched kernel module has no defined "
                                   "'kernel' function to splice in";
  }

  Block &kernelBody = kernelOp.getBody().front();
  auto oldYield = cast<DistributedYieldOp>(kernelBody.getTerminator());
  Block &patchedBody = patchedKernelFn.getBody().front();
  auto patchedReturn = cast<func::ReturnOp>(patchedBody.getTerminator());

  auto kernelArgTypes = llvm::to_vector(kernelBody.getArgumentTypes());
  auto patchedArgTypes = llvm::to_vector(patchedBody.getArgumentTypes());
  if (kernelArgTypes != patchedArgTypes) {
    return kernelOp.emitError()
           << "patched 'kernel' function's argument types do not match "
              "this kernel's body: expected ("
           << kernelArgTypes << "), got (" << patchedArgTypes << ")";
  }
  auto yieldTypes = llvm::to_vector(oldYield.getOperandTypes());
  auto patchedReturnTypes = llvm::to_vector(patchedReturn.getOperandTypes());
  if (yieldTypes != patchedReturnTypes) {
    return kernelOp.emitError()
           << "patched 'kernel' function's result types do not match "
              "this kernel's body: expected ("
           << yieldTypes << "), got (" << patchedReturnTypes << ")";
  }

  // Block arguments are the kernel body's own -- they stay put -- while the
  // patched function's block arguments are only a mapping key to reach them.
  IRMapping mapping;
  mapping.map(patchedBody.getArguments(), kernelBody.getArguments());

  // A value can only be used by ops later in the same straight-line block,
  // so erasing back-to-front never leaves a dangling use behind.
  while (!kernelBody.empty()) {
    kernelBody.back().erase();
  }

  OpBuilder builder(kernelOp.getContext());
  builder.setInsertionPointToStart(&kernelBody);
  for (Operation &op : patchedBody.without_terminator()) {
    builder.clone(op, mapping);
  }
  SmallVector<Value> yieldOperands = llvm::map_to_vector(
      patchedReturn.getOperands(), [&](Value v) { return mapping.lookup(v); });
  builder.create<DistributedYieldOp>(kernelOp.getLoc(), yieldOperands);

  spliceSiblingFunctions(kernelOp, patchedModule);
  return success();
}

bool isLocalComputeOp(Operation *op) {
  return isa_and_present<stablehlo::StablehloDialect>(op->getDialect()) ||
         isa<::mlir::enzymexla::TridiagonalSolveOp>(op);
}

bool isHoistable(Operation *op) {
  return isa_and_present<stablehlo::StablehloDialect>(op->getDialect()) &&
         op->getNumRegions() == 0 && isMemoryEffectFree(op) &&
         !isa<stablehlo::PartitionIdOp, stablehlo::ReplicaIdOp,
              stablehlo::AllGatherOp, stablehlo::AllToAllOp,
              stablehlo::CollectivePermuteOp, stablehlo::CollectiveBroadcastOp,
              stablehlo::CustomCallOp, stablehlo::RngOp>(op);
}

HoistableSlice getHoistableSlice(Value root, Block &body) {
  HoistableSlice slice;
  llvm::SmallPtrSet<Operation *, 8> seen;
  SmallVector<Value> worklist{root};
  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    Operation *producer = value.getDefiningOp();
    if (!producer || producer->getBlock() != &body || !isHoistable(producer)) {
      slice.sources.insert(value);
      continue;
    }
    if (!seen.insert(producer).second)
      continue;
    if (producer->getNumOperands() == 0) {
      slice.clonedOps.push_back(producer);
      continue;
    }
    slice.ops.push_back(producer);
    llvm::append_range(worklist, producer->getOperands());
  }
  auto isBefore = [](Operation *lhs, Operation *rhs) {
    return lhs->isBeforeInBlock(rhs);
  };
  llvm::sort(slice.ops, isBefore);
  llvm::sort(slice.clonedOps, isBefore);
  return slice;
}

BlockArgument getSoleArgumentSource(const HoistableSlice &slice) {
  if (slice.sources.size() != 1)
    return nullptr;
  return dyn_cast<BlockArgument>(slice.sources[0]);
}

HoistableEpilogue getHoistableEpilogue(Value castOutput, Operation *yield) {
  HoistableEpilogue slice;
  SmallVector<Value> worklist{castOutput};
  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    for (OpOperand &use : value.getUses()) {
      Operation *user = use.getOwner();
      if (user == yield)
        slice.returns.push_back(&use);
      else if (!isHoistable(user))
        slice.escapes = true;
      else if (slice.ops.insert(user))
        llvm::append_range(worklist, user->getResults());
    }
  }
  return slice;
}

FailureOr<SmallVector<std::optional<unsigned>>>
getDonatedArguments(FunctionOpInterface function) {
  SmallVector<std::optional<unsigned>> donated(function.getNumResults());
  for (unsigned argument : llvm::seq(function.getNumArguments())) {
    Attribute attribute =
        function.getArgAttr(argument, kAliasingOutputAttrName);
    if (!attribute)
      continue;
    auto result = dyn_cast<IntegerAttr>(attribute);
    int64_t index = result && result.getType().isSignlessInteger()
                        ? result.getValue().getSExtValue()
                        : -1;
    if (index < 0 || index >= int64_t(donated.size()) || donated[index])
      return function.emitError()
             << "argument " << argument << "'s " << kAliasingOutputAttrName
             << " must name a result no other argument names";
    donated[index] = argument;
  }
  return donated;
}

bool isEntryBoundaryCast(Operation *op) {
  auto function = dyn_cast_or_null<DistributedFunctionOp>(op->getParentOp());
  if (!function || function.getSymName() != kEntryFunctionName)
    return false;
  Block &body = function.getBody().front();
  if (auto toLocal = dyn_cast<DistributedCastGlobalToLocalOp>(op))
    return static_cast<bool>(
        getSoleArgumentSource(getHoistableSlice(toLocal.getInput(), body)));
  if (auto toGlobal = dyn_cast<DistributedCastLocalToGlobalOp>(op))
    return !getHoistableEpilogue(toGlobal.getOutput(), body.getTerminator())
                .returns.empty();
  return false;
}

void computeRelayoutPermutation(RankedTensorType type,
                                ArrayRef<DimReorder> reorders, bool forward,
                                SmallVectorImpl<int64_t> &splitShape,
                                SmallVectorImpl<int64_t> &permutation) {
  DenseMap<int64_t, const DimReorder *> byDim;
  for (const DimReorder &r : reorders)
    byDim[r.dim] = &r;

  int64_t offset = 0;
  for (int64_t d = 0; d < type.getRank(); ++d) {
    auto it = byDim.find(d);
    if (it == byDim.end()) {
      splitShape.push_back(type.getDimSize(d));
      permutation.push_back(offset++);
      continue;
    }
    const DimReorder &r = *it->second;
    size_t n = r.extents.size();
    // Source view order of this dim's split pieces.
    SmallVector<int64_t> srcExtents;
    if (forward) {
      srcExtents.assign(r.extents.begin(), r.extents.end());
    } else {
      for (int64_t pos : r.newPositions)
        srcExtents.push_back(r.extents[pos]);
    }
    for (int64_t e : srcExtents)
      splitShape.push_back(e);
    splitShape.push_back(r.remainder);
    // Destination piece k is source piece newPositions[k] when forward, and
    // otherwise the source piece i with newPositions[i] == k.
    for (size_t k = 0; k < n; ++k) {
      if (forward) {
        permutation.push_back(offset + r.newPositions[k]);
      } else {
        auto pos = llvm::find(r.newPositions, static_cast<int64_t>(k));
        permutation.push_back(offset + (pos - r.newPositions.begin()));
      }
    }
    permutation.push_back(offset + n);
    offset += n + 1;
  }
}

Value buildRelayout(OpBuilder &builder, Location loc, Value tensor,
                    ArrayRef<DimReorder> reorders, bool forward) {
  auto type = cast<RankedTensorType>(tensor.getType());
  SmallVector<int64_t> splitShape, permutation;
  computeRelayoutPermutation(type, reorders, forward, splitShape, permutation);

  auto elem = type.getElementType();
  Value split = builder.create<stablehlo::ReshapeOp>(
      loc, RankedTensorType::get(splitShape, elem), tensor);
  SmallVector<int64_t> transposedShape;
  for (int64_t src : permutation)
    transposedShape.push_back(splitShape[src]);
  Value transposed = builder.create<stablehlo::TransposeOp>(
      loc, RankedTensorType::get(transposedShape, elem), split, permutation);
  return builder.create<stablehlo::ReshapeOp>(loc, type, transposed);
}

Value transposeBy(OpBuilder &builder, Location loc, Value value,
                  ArrayRef<int64_t> permutation) {
  if (isIdentityPermutation(permutation))
    return value;
  auto type = cast<RankedTensorType>(value.getType());
  return builder.create<stablehlo::TransposeOp>(
      loc, type.clone(applyPermutation(type.getShape(), permutation)), value,
      builder.getDenseI64ArrayAttr(permutation));
}

Value reshapeTo(OpBuilder &builder, Location loc, Value value,
                ArrayRef<int64_t> shape) {
  auto type = cast<RankedTensorType>(value.getType());
  if (type.getShape() == shape)
    return value;
  return builder.create<stablehlo::ReshapeOp>(loc, type.clone(shape), value);
}

} // namespace mlir::enzyme::distributed
