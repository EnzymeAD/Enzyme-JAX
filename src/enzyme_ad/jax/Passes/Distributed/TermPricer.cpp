#include "src/enzyme_ad/jax/Passes/Distributed/TermPricer.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Support/DebugStringHelper.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/UnitPlan.h"

namespace mlir::enzyme::distributed {

TermPricer::TermPricer(CostSetup setup) : query(std::move(setup)) {}

TermAssignment
TermPricer::allLocalAssignment(const PropagationKey &key,
                               ArrayRef<int64_t> batchExtents) const {
  const CostSetup &setup = query.getSetup();
  TermAssignment assignment;
  assignment.mesh.symbol =
      FlatSymbolRefAttr::get(PhysicalMeshOp(setup.mesh).getSymNameAttr());
  for (auto [axis, type] : llvm::enumerate(getPhysicalAxes(setup.mesh)))
    assignment.mesh.digits.push_back(
        MeshDigit{axis, /*stride=*/1, static_cast<int64_t>(type.getExtent())});

  OperatorAxesAttr roles = key.getRoles();
  auto layOut = [&](sdy::TensorMappingAttr mapping) {
    TensorAssignment tensor;
    for (sdy::DimMappingAttr dimension : mapping.getDimMappings()) {
      SmallVector<int64_t> &digits = tensor.dims.emplace_back();
      for (int64_t axis : dimension.getFactorIndices())
        digits.push_back(roles.getAxisExtents()[axis]);
    }
    for (int64_t extent : batchExtents)
      tensor.dims.push_back({extent});
    tensor.layout.assign(assignment.mesh.digits.size(), std::nullopt);
    tensor.localOrder = getNaturalLocalOrder(tensor.dims, tensor.layout);
    return tensor;
  };
  for (sdy::TensorMappingAttr mapping : roles.getMappings(/*isResult=*/false))
    assignment.inputs.push_back(layOut(mapping));
  for (sdy::TensorMappingAttr mapping : roles.getMappings(/*isResult=*/true))
    assignment.outputs.push_back(layOut(mapping));
  return assignment;
}

TermAssignment TermPricer::holdingBatchDigit(const PropagationKey &key,
                                             size_t meshDigit) const {
  ArrayRef<PhysicalCommAxisType> axes = getPhysicalAxes(query.getSetup().mesh);
  assert(meshDigit < axes.size() && "the mesh has no such digit");
  int64_t extent = axes[meshDigit].getExtent();
  TermAssignment assignment = allLocalAssignment(key, {extent});
  for (TensorAssignment &tensor :
       llvm::concat<TensorAssignment>(assignment.inputs, assignment.outputs)) {
    int64_t batchDimension = tensor.dims.size() - 1;
    tensor.layout[meshDigit] = DigitPlace{batchDimension, 0};
    tensor.localOrder = getNaturalLocalOrder(tensor.dims, tensor.layout);
  }
  return assignment;
}

std::optional<TermAssignment>
TermPricer::holdingRoleDigit(const PropagationKey &key,
                             size_t meshDigit) const {
  ArrayRef<PhysicalCommAxisType> axes = getPhysicalAxes(query.getSetup().mesh);
  assert(meshDigit < axes.size() && "the mesh has no such digit");
  TermAssignment assignment = allLocalAssignment(key);
  size_t roleDimensions = assignment.inputs.front().dims.size();
  for (size_t dimension = 0; dimension < roleDimensions; ++dimension) {
    ArrayRef<int64_t> digits = assignment.inputs.front().dims[dimension];
    for (size_t digit = 0; digit < digits.size(); ++digit) {
      if (digits[digit] != axes[meshDigit].getExtent())
        continue;
      for (TensorAssignment &tensor : llvm::concat<TensorAssignment>(
               assignment.inputs, assignment.outputs)) {
        tensor.layout[meshDigit] = DigitPlace{static_cast<int64_t>(dimension),
                                              static_cast<int64_t>(digit)};
        tensor.localOrder = getNaturalLocalOrder(tensor.dims, tensor.layout);
      }
      return assignment;
    }
  }
  return std::nullopt;
}

FailureOr<double> TermPricer::priceAllLocal(DerivationCache::Access &derivation,
                                            KeyId key,
                                            std::optional<Location> loc) {
  return price(derivation, key,
               allLocalAssignment(derivation.expander.key(key)), loc);
}

FailureOr<double> TermPricer::price(DerivationCache::Access &derivation,
                                    KeyId id, const TermAssignment &assignment,
                                    std::optional<Location> maybeLoc) {
  const PropagationKey &key = derivation.expander.key(id);
  MLIRContext *context = key.getKind().getContext();
  Location loc = maybeLoc.value_or(UnknownLoc::get(context));
  if (key.getKind() == "relayout")
    return emitError(loc) << "relayout terms are priced by the collective memo";
  CostCache &cache = getCostCache(context);
  const CostSetup &setup = query.getSetup();
  std::string cacheKey =
      sha256Hex("term " + std::to_string(id) + "\n" +
                mlir::debugString(printTermAssignment(context, assignment)) +
                "\n" + setup.backend->name().str() + "\n" +
                setup.target.cacheKey() + "\n" + meshStridesKey(setup));

  std::optional<CostCache::TermEntry> entry = cache.lookupTerm(cacheKey);
  if (!entry) {
    CostCache::TermEntry computed;
    ErrorCollector errors(context, "the term can't be priced");
    FailureOr<double> latency = [&]() -> FailureOr<double> {
      const GrammarKindEntry *kind =
          getGrammarRegistry(context).lookup(key.getKind().getValue());
      if (!kind || !kind->lower)
        return emitError(UnknownLoc::get(context))
               << "kind " << key.getKind() << " has no base-case lowering";

      Instance instance = buildInstance(key.getSpec());
      // A dft's base case reads its batch from its roles, so it is lowered on
      // a copy with the batched roles.
      size_t roleDimensions =
          key.getRoles().getMappings(false)[0].getDimMappings().size();
      SmallVector<int64_t> batchExtents;
      for (ArrayRef<int64_t> digits :
           ArrayRef(assignment.inputs.front().dims).drop_front(roleDimensions))
        batchExtents.push_back(getDimensionSize(digits));
      OpBuilder builder(context);
      OwningOpRef<func::FuncOp> scratch =
          builder.create<func::FuncOp>(UnknownLoc::get(context), "scratch_term",
                                       builder.getFunctionType({}, {}));
      builder.setInsertionPointToStart(scratch->addEntryBlock());
      FailureOr<Operation *> op =
          prepareLoweringOp(builder, instance.term, batchExtents, assignment,
                            UnknownLoc::get(context));
      if (failed(op))
        return failure();
      return query.lowerTerm(*kind, *op, assignment,
                             /*dumpStem=*/"term-" + std::to_string(id));
    }();
    if (succeeded(latency))
      computed.latency = *latency;
    else
      computed.rejection = errors.str();
    cache.insertTerm(cacheKey, computed);
    entry = std::move(computed);
  }
  if (!entry->latency)
    return emitError(loc) << "term can't be priced: " << entry->rejection;
  return *entry->latency;
}

} // namespace mlir::enzyme::distributed
