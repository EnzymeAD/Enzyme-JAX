#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/Solver.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"
#include "src/enzyme_ad/jax/Dialect/Ops.h"

#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/StringSwitch.h"

#include <limits>

namespace mlir::enzyme::distributed {

namespace {

std::optional<SolverRoutine> getRoutineNamed(StringRef routine) {
  return llvm::StringSwitch<std::optional<SolverRoutine>>(routine)
      .Case("syevd", SolverRoutine::SymmetricEigen)
      .Case("heevd", SolverRoutine::SymmetricEigen)
      .Case("potrf", SolverRoutine::Cholesky)
      .Case("getrf", SolverRoutine::LU)
      .Case("geqrf", SolverRoutine::QR)
      .Case("orgqr", SolverRoutine::HouseholderProduct)
      .Case("ungqr", SolverRoutine::HouseholderProduct)
      .Case("trsm", SolverRoutine::TriangularSolve)
      .Case("gtsv", SolverRoutine::TridiagonalSolve)
      .Case("gtsv2", SolverRoutine::TridiagonalSolve)
      .Default(std::nullopt);
}

// The routine a custom call target names, from the target alone.
std::optional<SolverRoutine> getRoutineOfTarget(StringRef target) {
  if (target == "Eigh")
    return SolverRoutine::SymmetricEigen;
  if (target == "Cholesky")
    return SolverRoutine::Cholesky;
  if (!target.consume_back("_ffi"))
    return std::nullopt;
  // A LAPACK target names its element type with one letter.
  if (target.consume_front("lapack_")) {
    if (target.empty() || !StringRef("sdcz").contains(target.front()))
      return std::nullopt;
    return getRoutineNamed(target.drop_front());
  }
  for (StringRef library :
       {"cusolver_", "hipsolver_", "cusparse_", "hipsparse_"})
    if (target.consume_front(library))
      return getRoutineNamed(target);
  return std::nullopt;
}

// Whether `call`'s operands have the ranks `routine` reads (ComputeCost and
// the batch count): operand 0 a batch of problems, and the right-hand sides
// or reflector coefficients where the routine takes them.
bool hasRoutineOperands(stablehlo::CustomCallOp call, SolverRoutine routine) {
  auto hasRank = [&](unsigned operand, int64_t rank) {
    if (operand >= call.getNumOperands())
      return false;
    auto type = dyn_cast<RankedTensorType>(call.getOperand(operand).getType());
    return type && type.getRank() >= rank;
  };
  if (!hasRank(0, getProblemRank(routine)))
    return false;
  switch (routine) {
  case SolverRoutine::HouseholderProduct:
    return hasRank(1, 1);
  case SolverRoutine::TriangularSolve:
    return hasRank(1, 2);
  case SolverRoutine::TridiagonalSolve:
    return hasRank(3, 2);
  default:
    return true;
  }
}

// The call's `num_batch_dims` frontend attribute, or null.
Attribute getNumBatchDimsAttribute(Operation *op) {
  auto frontend = op->getAttrOfType<DictionaryAttr>("mhlo.frontend_attributes");
  return frontend ? frontend.get("num_batch_dims") : nullptr;
}

// Whether every operand and result of `op` is a ranked tensor.
bool hasRankedTensorsOnly(Operation *op) {
  return llvm::all_of(
      llvm::concat<const Type>(op->getOperandTypes(), op->getResultTypes()),
      [](Type type) { return isa<RankedTensorType>(type); });
}

// The pass-through factors of every non-batch dimension of `op`'s operands and
// results: a batched call computes each problem whole, though the Shardy rules
// JAX attaches call those dimensions pass-through.
SmallVector<int64_t> solverWholeFactors(Operation *op,
                                        sdy::OpShardingRuleAttr rule) {
  int64_t batchCount = getSolverBatchCount(op);
  SmallVector<int64_t> factors;
  for (sdy::TensorMappingAttr mapping :
       llvm::concat<const sdy::TensorMappingAttr>(rule.getOperandMappings(),
                                                  rule.getResultMappings()))
    for (sdy::DimMappingAttr dimension : mapping.getDimMappings().drop_front(
             std::min<int64_t>(batchCount, mapping.getRank())))
      for (int64_t factor : dimension.getFactorIndices())
        if (rule.isPassThroughFactor(factor))
          factors.push_back(factor);
  return factors;
}

// Admits an assignment that holds only batch dimensions, each the same way on
// every operand and result, so a device's tensors are the whole problems of
// one block of the batch.
bool solverAdmits(Operation *op, const TermAssignment &assignment) {
  int64_t batchCount = getSolverBatchCount(op);
  const TensorAssignment &first = assignment.inputs.front();
  for (const TensorAssignment &tensor : llvm::concat<const TensorAssignment>(
           assignment.inputs, assignment.outputs)) {
    int64_t rank = tensor.dims.size();
    for (int64_t dimension = 0; dimension < rank; ++dimension) {
      if (dimension >= batchCount ? holdsDimension(tensor, dimension)
                                  : getDimensionHolding(tensor, dimension) !=
                                        getDimensionHolding(first, dimension))
        return false;
    }
  }
  return true;
}

// The same call on the device's tensors, at their local types. The Shardy rule
// and the sharding attributes describe the global op, so they are dropped.
// Every other attribute (backend config, layouts, aliases) depends only on the
// ranks, which are unchanged: an FFI call reads its sizes from its buffers.
FailureOr<SmallVector<Value>> solverLower(LoweringContext &context,
                                          Operation *op,
                                          const TermAssignment &assignment,
                                          ValueRange localInputs) {
  SmallVector<Type> localTypes;
  for (auto [tensor, result] :
       llvm::zip_equal(assignment.outputs, op->getResults()))
    localTypes.push_back(getLocalType(
        tensor, cast<RankedTensorType>(result.getType()).getElementType()));
  SmallVector<NamedAttribute> attributes;
  for (NamedAttribute attribute : op->getAttrs()) {
    StringRef name = attribute.getName().strref();
    if (!name.starts_with("sdy.") && !name.starts_with("distributed.") &&
        name != "mhlo.sharding")
      attributes.push_back(attribute);
  }
  Operation *local =
      context.builder.create(context.loc, op->getName().getIdentifier(),
                             localInputs, localTypes, attributes);
  return SmallVector<Value>(local->getResults());
}

} // namespace

std::optional<SolverRoutine> getSolverRoutine(Operation *op) {
  if (isa<enzymexla::TridiagonalSolveOp>(op))
    return SolverRoutine::TridiagonalSolve;
  auto call = dyn_cast<stablehlo::CustomCallOp>(op);
  if (!call)
    return std::nullopt;
  std::optional<SolverRoutine> routine =
      getRoutineOfTarget(call.getCallTargetName());
  if (!routine || !hasRoutineOperands(call, *routine))
    return std::nullopt;
  return routine;
}

bool isBatchedCustomCall(Operation *op) {
  if (!isa<stablehlo::CustomCallOp>(op) || !hasRankedTensorsOnly(op))
    return false;
  return getNumBatchDimsAttribute(op) || getSolverRoutine(op);
}

int64_t getSolverBatchCount(Operation *op) {
  std::optional<SolverRoutine> routine = getSolverRoutine(op);
  int64_t limit = std::numeric_limits<int64_t>::max();
  for (Type type :
       llvm::concat<const Type>(op->getOperandTypes(), op->getResultTypes()))
    limit = std::min(limit, cast<RankedTensorType>(type).getRank());
  if (routine)
    limit = std::min(
        limit, cast<RankedTensorType>(op->getOperand(0).getType()).getRank() -
                   getProblemRank(*routine));
  Attribute attribute = getNumBatchDimsAttribute(op);
  if (!attribute)
    return limit;
  auto text = dyn_cast<StringAttr>(attribute);
  int64_t count;
  if (!text || text.getValue().getAsInteger(10, count) || count < 0 ||
      count > limit)
    return 0;
  return count;
}

int64_t getProblemRank(SolverRoutine routine) {
  return routine == SolverRoutine::TridiagonalSolve ? 1 : 2;
}

bool computesEigenvectors(Operation *call) {
  auto config = call->getAttrOfType<DictionaryAttr>("mhlo.backend_config");
  auto mode = config ? config.getAs<IntegerAttr>("mode") : nullptr;
  return !mode || mode.getValue().getZExtValue() != 'N';
}

void registerSolverKind(GrammarRegistry &registry) {
  GrammarKindEntry entry;
  entry.admits = solverAdmits;
  entry.lower = solverLower;
  entry.wholeFactors = solverWholeFactors;
  entry.retypeOnContiguous = true;
  entry.relabelInvariant = true;
  entry.admitsRejection =
      "this batched custom call holds one of its problem dimensions, or a "
      "batch dimension differently on its operands and results, but it "
      "computes each problem whole on one device; the search must keep its "
      "non-batch dimensions local";
  registry.registerLoweringOnlyEntry(
      [](Operation *op) { return isBatchedCustomCall(op); }, std::move(entry));
}

} // namespace mlir::enzyme::distributed
