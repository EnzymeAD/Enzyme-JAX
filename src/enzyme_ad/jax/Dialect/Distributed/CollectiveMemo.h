#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_COLLECTIVE_MEMO_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_COLLECTIVE_MEMO_H

#include "CollectiveDecomposer.h"
#include "CollectiveFrontier.h"
#include "CostCache.h"
#include "NormalizedCollective.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace mlir::enzyme::distributed {

// A memoised cost for collectives described only by their structure.
//
// A collective's cost depends on which digits move where and how big they are,
// on the network it runs over (a CostBinding) and on its payload, but not on
// which SSA values or axes carry it. The memo therefore keys a collective by
// its identity-free Mask, stores for each mask the Frontier of plans the exact
// decomposer (plan()) returned over a designed sample of bindings and
// payloads, and prices the collective at a binding and payload as the
// cheapest plan of the frontier. plan() stays the reference and the path the
// lowering takes; the memo only answers "what would plan() cost here" without
// planning again.
//
// Why a frontier is enough
// ------------------------
// A permute costs a launch plus the summed round latencies of its crossed axes
// plus the largest transfer over them, linear in the payload. Any other step
// crosses one axis and is priced by its kind's footprint over its group at the
// binding, which keeps the algorithm choice inside a footprint (N9, a minimum
// of two forms) exact. What the memo stores is the chain: its step kinds,
// groups and payload fractions. The chain changes with the binding and payload
// regime (a peel against a flat all-reduce, Bruck against pairwise, a path
// closure against a half-split), but a small number of chains covers them. A
// chain that conjugates onto an idle digit carries the bandwidth order plan()
// requires of that conjugation and is skipped at a binding that violates it.
//
// Where the frontier is not trusted
// ---------------------------------
// With several reduced digits, or a free digit that a conjugation can swap
// onto, the sampled frontier can miss a chain, so such masks (see
// isGreedyClass) are priced by greedyPrice(), the decomposer's narrowest
// budget (PlanBudget::kOrder = 1) at the binding. Elsewhere the error is a
// target that the distributed-check-collective-memo pass measures against
// plan(); it is not bounded.

enum class RoleKind { Replicate, Reduced, Tile, Mesh, Piece };

// Where a digit goes or comes from, with no identities: `index` is a tile
// atom of Mask::tiles (Tile) or a digit of Mask::digits (Mesh); a Piece has
// `index` = the piece and `position` = the place within its side.
struct MaskRole {
  RoleKind kind = RoleKind::Replicate;
  size_t index = 0;
  size_t position = 0;

  bool operator==(const MaskRole &other) const {
    return kind == other.kind && index == other.index &&
           position == other.position;
  }
};

// A mesh digit (an atom of a physical axis). The binding says which axis it is
// on.
struct MaskDigit {
  uint64_t extent = 1;
  MaskRole in, out;
};

// An atom of the per-device input or output tile. `partner` is the digit
// (Mesh) or tile atom of the other side (Tile) it is paired with, or
// Replicate; absent for a tile atom of a piece, which has `place` instead.
struct MaskTile {
  bool isInput = false;
  uint64_t extent = 1;
  std::optional<MaskRole> partner;
  std::optional<MaskRole> place;
};

// One side-factor of a piece: a digit or a tile atom.
struct MaskFactor {
  bool isMesh = false;
  size_t index = 0;
  bool operator==(const MaskFactor &other) const {
    return isMesh == other.isMesh && index == other.index;
  }
};

// An indivisible stretch (see IndivisiblePiece), major-first on each side.
struct MaskPiece {
  std::vector<MaskFactor> lhs, rhs;
  uint64_t extent = 1;
};

// The identity-free description of an atomic collective. Digits and tile atoms
// are numbered; only equality of labels is meaningful, which canonical()
// exploits.
struct Mask {
  std::vector<MaskDigit> digits;
  std::vector<MaskTile> tiles;
  std::vector<MaskPiece> pieces;
  ReductionKind reduction = ReductionKind::None;
  int64_t elementBytes = 1;
  // The payload's elements modulo divisibilityModulus(): which products of
  // extents the payload divides by decides which steps are legal.
  int64_t divisibility = 0;
};

using Key = std::string;

// The product of the digit extents (lcm'd with the tile extents). A chain of
// shrinking steps needs the payload to divide by the product of the extents it
// has divided by so far, so its residue modulo the product, not the lcm,
// decides which steps are legal.
int64_t divisibilityModulus(const Mask &mask);

// The mask of `collective`, without what communicates nothing so that a
// collective and the mask of a search move that differ only by it share a key:
// tile atoms relabeled device-locally (their extents come from the tensor's
// shape), a digit feeding itself, and a replicated digit of extent 2, which a
// conjugation never wins on.
Mask maskFromNormalized(const NormalizedCollective &collective);

// `mask` relabeled canonically, and the digit renumbering that did it.
struct CanonicalMask {
  Mask mask;
  // Canonical digit i is digit digitOrder[i] of the mask passed in.
  std::vector<size_t> digitOrder;
  Key key;
};

// Digits ordered by (extent, in role kind, out role kind) with ties broken to
// minimize the key (every order of tied digits is tried up to six digits, the
// given order beyond), tile atoms and pieces numbered by first use.
CanonicalMask canonicalize(const Mask &mask);
Key canonical(const Mask &mask);

// Masks the sampled frontier can miss, priced by greedyPrice(): two or more
// reduced digits, a replicated digit of extent 4 or more, more than five
// digits.
bool isGreedyClass(const Mask &mask);

// The binding of `collective` under `params`, with digits numbered as in
// maskFromNormalized(collective).
CostBinding bindingOf(const NormalizedCollective &collective,
                      const MeshCostParams &params);

// What the decomposer under the narrowest budget (PlanBudget::kOrder = 1)
// says the collective costs at `binding` and payload `payloadBytes`, in ns.
// nullopt when it cannot be planned.
std::optional<int64_t> greedyPrice(const Mask &mask, const CostBinding &binding,
                                   int64_t payloadBytes);

// The plan() of `mask` at `binding` and payload `payloadBytes` as a symbolic
// plan over the digits of `mask`; nullopt when it cannot be planned.
std::optional<SymbolicPlan>
sampledPlan(const Mask &mask, const CostBinding &binding, int64_t payloadBytes);

// The frontier of `mask` from plan() at 8 bindings (the default mesh and seven
// drawn from generic link classes with a fixed seed) times 3 payload decades.
// The steps name digits of `mask`; pass a canonical mask to store the result.
Frontier buildFrontier(const Mask &mask);

// The cheapest plan of `frontier` at `binding` and payload `payloadBytes`
// (ns), skipping plans that are not legal there: a conjugation onto a digit
// whose axis is not faster, or digits of one step on one axis that the binding
// places on several. nullopt when no plan applies.
std::optional<int64_t> evaluate(const Frontier &frontier,
                                const CostBinding &binding,
                                int64_t payloadBytes);

// The memo over a CostCache for one cost target. Counts what it was asked, so
// a user can report hit rates; the counters are not thread safe, one memo per
// thread of use.
class CollectiveMemo {
public:
  struct Stats {
    // Frontier-class lookups answered by the cache, and lookups that built a
    // frontier.
    uint64_t hits = 0;
    uint64_t builds = 0;
    // Prices answered by greedyPrice().
    uint64_t greedyPrices = 0;
    // Plans summed over built frontiers, and the largest frontier built.
    uint64_t builtPlans = 0;
    uint64_t largestFrontier = 0;
  };

  CollectiveMemo(CostCache &cache, std::string target)
      : cache(cache), target(std::move(target)) {}

  // The cost of `mask` at `binding` (digits numbered as in `mask`) and
  // payload: greedyPrice() for the greedy class, else the memoised frontier, or
  // greedyPrice() when no plan of the frontier is legal at the binding.
  // nullopt when it cannot be planned.
  std::optional<int64_t> price(const Mask &mask, const CostBinding &binding,
                               int64_t payloadBytes);

  // The memoised frontier under `key`, evaluated at `binding`, whose digits
  // are numbered as the canonical mask's. nullopt when nothing is memoised
  // under `key`.
  std::optional<int64_t> evaluate(const Key &key, const CostBinding &binding,
                                  int64_t payloadBytes);

  const Stats &stats() const { return counters; }

private:
  CostCache &cache;
  std::string target;
  Stats counters;
};

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_COLLECTIVE_MEMO_H
