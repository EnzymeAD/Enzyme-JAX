#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_COLLECTIVE_FRONTIER_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_COLLECTIVE_FRONTIER_H

#include "CollectiveCost.h"

#include <cstdint>
#include <vector>

namespace mlir::enzyme::distributed {

// Values describing a collective's cost as an expression over a binding, with
// no IR in them. CollectiveMemo.h builds and evaluates them; CostCache.h stores
// them. See CollectiveMemo.h for how they are used.

// An exact non-negative fraction, kept reduced.
struct Rational {
  int64_t numerator = 0;
  int64_t denominator = 1;

  bool operator==(const Rational &other) const {
    return numerator == other.numerator && denominator == other.denominator;
  }
};

// One primitive of a plan, stated over the mesh digits of the collective's mask
// (the digit indices of the canonical mask the frontier was built from)
// instead of physical axes, so it can be priced under any assignment of digits
// to axes.
//
// A step other than a permute crosses one axis: its `digits` must share an axis
// at the binding, and it is priced by calling the kind's footprint over a group
// of `groupExtent`, so the algorithm the footprint picks (N9) is chosen at the
// binding, not frozen at the sample. A permute may span axes; `rounds` and
// `volumePerPayload` are parallel to `digits` and give 1 and the step's volume
// to each digit whose axis the permute crosses. Digits of a permute that share
// an axis are counted once.
struct SymbolicStep {
  PrimitiveKind kind;
  std::vector<size_t> digits;
  // The step's input payload as a fraction of the collective's input tile.
  Rational payloadMultiplier;
  // Not a permute: the product of the digits' extents.
  uint64_t groupExtent = 1;
  // A permute: per-port bytes on the digit's axis per byte of the step's input
  // payload, and rounds on that axis.
  std::vector<int64_t> rounds;
  std::vector<double> volumePerPayload;

  bool operator==(const SymbolicStep &other) const {
    return kind == other.kind && digits == other.digits &&
           payloadMultiplier == other.payloadMultiplier &&
           groupExtent == other.groupExtent && rounds == other.rounds &&
           volumePerPayload == other.volumePerPayload;
  }
};

// A conjugation (a gather or all-reduce run on an idle digit of the same
// extent after a swap) is only offered by plan() when the idle digit's axis has
// strictly more bandwidth than the digit it stands in for. The plan is legal at
// a binding only if `faster`'s axis is strictly faster than `slower`'s.
struct ConjugationGuard {
  size_t faster, slower;

  bool operator==(const ConjugationGuard &other) const {
    return faster == other.faster && slower == other.slower;
  }
};

struct SymbolicPlan {
  std::vector<SymbolicStep> steps;
  std::vector<ConjugationGuard> guards;

  bool operator==(const SymbolicPlan &other) const {
    return steps == other.steps && guards == other.guards;
  }
};

// The distinct plans the decomposer returned over the sample a mask was built
// from. A collective costs the cheapest plan of its frontier that is legal at
// its binding.
using Frontier = std::vector<SymbolicPlan>;

// The parameters a plan is priced under: which axis each mask digit sits on,
// and each axis's per-round latency (ns) and port bandwidth (bytes/ns), plus
// the launch latency of any primitive that moves data (ns).
struct CostBinding {
  std::vector<size_t> axisOf;
  std::vector<int64_t> lambda;
  std::vector<double> beta;
  int64_t launch = 0;
};

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_COLLECTIVE_FRONTIER_H
