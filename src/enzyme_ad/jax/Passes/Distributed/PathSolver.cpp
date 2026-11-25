#include "src/enzyme_ad/jax/Passes/Distributed/PathSolver.h"

namespace mlir::enzyme::distributed::lns {

FailureOr<FlatPlanPrice> priceFlatPlan(KernelCostQuery &query,
                                       const PlacedFlatPlan &placed) {
  const MaterializedPlan &materialized = placed.materialized;
  FailureOr<std::vector<CostCache::UnitEntry::Term>> terms =
      query.priceTerms(placed.op, materialized, "flat-plan");
  if (failed(terms))
    return failure();

  // Every term of a plan works on the contract's element type and mesh.
  Type elementType =
      getElementTypes(materialized.loweringOps.front()).first.front();
  const TermMesh &mesh = materialized.plan.assignments.front().mesh;
  FailureOr<double> enter = query.priceRelayout(
      placed.enter.first, placed.enter.second, mesh, elementType, placed.op);
  if (failed(enter))
    return failure();
  FailureOr<double> leave = query.priceRelayout(
      placed.leave.first, placed.leave.second, mesh, elementType, placed.op);
  if (failed(leave))
    return failure();

  FlatPlanPrice price;
  price.terms = std::move(*terms);
  for (ArrayRef<size_t> run : placed.runTerms) {
    double latency = 0;
    for (size_t term : run)
      latency += price.terms[term].latency;
    price.runs.push_back(latency);
  }
  for (size_t term : placed.changeTerms)
    price.changes.push_back(price.terms[term].latency);
  price.enter = *enter;
  price.leave = *leave;
  price.total = price.enter + price.leave;
  for (const CostCache::UnitEntry::Term &term : price.terms)
    price.total += term.latency;
  return price;
}

} // namespace mlir::enzyme::distributed::lns
