// Reports, after collective fusion, how many of each unit's term collectives
// no longer stand as the per-device lowering spliced them
// (check-lowered-units in distributed-search-lowering-pipeline).

#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/CostCache.h"

#include <map>

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_REPORTLOWEREDUNITSPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

struct ReportLoweredUnitsPass
    : public impl::ReportLoweredUnitsPassBase<ReportLoweredUnitsPass> {
  using ReportLoweredUnitsPassBase::ReportLoweredUnitsPassBase;

  void runOnOperation() override {
    std::optional<CostCache::SplicedCollectives> record =
        getCostCache(&getContext()).takeSplicedCollectives(getOperation());
    if (!record)
      return;
    // Fusion builds its collective and await anew, without the tag, and
    // dropping an identity collective removes it, so a term collective whose
    // await still carries the tag was neither. The two can't be told apart
    // here.
    std::map<std::pair<int64_t, int64_t>, unsigned> surviving;
    getOperation()->walk([&](DistributedAwait await) {
      if (auto tag =
              await->getAttrOfType<DenseI64ArrayAttr>(kDerivationTermAttrName))
        ++surviving[{tag[0], tag[1]}];
    });
    for (const auto &[unit, terms] : *record) {
      unsigned spliced = 0, replaced = 0;
      for (const auto &[term, collectives] : terms) {
        unsigned left = surviving[{unit, term}];
        assert(left <= collectives &&
               "the passes after the per-device lowering add no tagged await");
        spliced += collectives;
        replaced += collectives - left;
      }
      if (spliced == 0)
        continue;
      emitRemark(getOperation().getLoc())
          << "check-lowered-units: unit " << unit << ": " << replaced << " of "
          << spliced << " term collectives fused or dropped";
    }
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
