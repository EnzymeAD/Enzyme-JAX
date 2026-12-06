#include "CollectiveDecomposer.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/ErrorHandling.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <tuple>
#include <utility>

namespace mlir::enzyme::distributed {

namespace {

// The units of work the DP orders (D7). Each unit owns one atom, except the
// permute group, which owns every atom of the pure permutation cycles.
enum class UnitKind {
  Slice,
  Gather,
  TileToTile,
  AllReduce,
  ReduceScatter,
  Permute,
  // The scatter half of a peel (D17): a reduce-scatter against the atom's own
  // coordinate, with no output digit to place. Unlike ReduceScatter it has a
  // single stage (pending, done) because nothing follows it within the same
  // unit; the Gather unit that closes the peel is a separate unit depending
  // on it (D12).
  SelfScatter,
};

struct Unit {
  UnitKind kind;
  std::vector<StepAtom> atoms;
  // Extent of the (single) atom; unused by Permute.
  uint64_t extent;
  // Units that must have communicated (stage >= 1) before this unit's
  // dependent step may start (D12). For TileToTile and ReduceScatter units the
  // dependent steps are the direct exchange and the pending slice; their first
  // half (gather, all-reduce) never waits. Indices are into the unit's UnitSet
  // when built and into the assembled unit vector once a combination of
  // variants has been assembled.
  std::vector<size_t> after;
  // For a Permute unit, which of its atoms each atom takes its digit from
  // (permuteSources); swapFootprint reads it to tell whether the runtime runs
  // the permute.
  std::vector<size_t> sources = {};

  // The stage at which the unit has nothing left to do. Slice, Gather,
  // AllReduce and Permute have stages {pending, done}. TileToTile and
  // ReduceScatter add the intermediate {communicated, slice pending}: the
  // gather (resp. all-reduce) of the alternative that ends in a free slice,
  // which is then the only way forward from that stage.
  uint8_t finalStage() const {
    return kind == UnitKind::TileToTile || kind == UnitKind::ReduceScatter ? 2
                                                                           : 1;
  }
};

// One way of realizing a component, with its internal dependencies.
using UnitSet = std::vector<Unit>;

// A realization of a component: its units, and the mesh atoms it borrows for
// a conjugation (D16). Two chosen variants must not borrow the same atom.
struct Variant {
  UnitSet units;
  std::vector<size_t> borrowed;
};

// A group of mesh atoms decomposed together (D11, D13). Components share
// nothing but the payload and the borrowed atoms, so their units are
// independent DP dimensions. `variants` lists alternative realizations; exactly
// one is used per plan, and the first is always the half-split.
struct Component {
  std::vector<Variant> variants;
};

StepAtom stepAtomOf(const MeshAtom &atom) {
  return {atom.axis, atom.atom, atom.extent, atom.stride};
}

// Index of the mesh atom `label` names.
size_t meshIndexOf(const NormalizedCollective &collective,
                   const AtomLabel &label) {
  assert(label.space == AtomSpace::Mesh && "a mesh partner names a mesh atom");
  for (size_t i = 0; i < collective.meshAtoms.size(); ++i)
    if (collective.meshAtoms[i].axis == label.axis &&
        collective.meshAtoms[i].atom == label.atom)
      return i;
  llvm_unreachable("mesh partner is not an atom of the collective");
}

// True for the rows whose cost depends on a mesh partner's role, which the
// role pair alone does not determine. classify() labels them Permute (or
// ReduceThenPermute for a reduced atom), or PieceMember for an atom of an
// indivisible piece.
bool isMeshCoupled(const MeshAtom &atom) {
  RolePair pair = classify(atom);
  return pair == RolePair::Permute || pair == RolePair::ReduceThenPermute ||
         pair == RolePair::PieceMember;
}

// D9: the log-round reduction algorithms need an associative and commutative
// body of a recognized kind.
bool checkReductionKind(const NormalizedCollective &collective,
                        const MeshAtom &atom, std::string &failureReason) {
  assert(collective.reductionKind != ReductionKind::None &&
         "a reduced atom implies a reduction body");
  if (collective.reductionKind != ReductionKind::Unknown)
    return true;
  failureReason = "unsupported reduction body on mesh" +
                  std::to_string(atom.axis) + "." + std::to_string(atom.atom) +
                  " (not a single recognized associative operation)";
  return false;
}

// The half-split of a mesh-coupled component (D11): every atom (in = P,
// out = Q) becomes a first half by P followed by a second half by Q, with the
// atom holding replicated data in between. The first halves are ordinary
// units; each second half is a free slice that waits for the digit it places
// (D12).
//
// With `fuse`, an atom whose first half releases a digit (P is Tile or Mesh)
// and whose second half places one (Q is Tile or Mesh) is one TileToTile unit,
// and a reduced atom placing a digit (Q is Mesh) is one ReduceScatter unit
// (D14). The digit they place must be local, so they wait for its source's
// unit exactly as the slice would.
//
// A piece atom (D18) gathers its input digit like a Tile or Mesh one; its slice
// waits for the gathers of every mesh atom on the piece's input side, since the
// digit it places exists only once the whole input side is local. A component
// with a piece is never fused.
bool halfSplit(const NormalizedCollective &collective,
               const std::vector<size_t> &members, bool fuse, UnitSet &set,
               std::string &failureReason) {
  // Atom index -> the unit of its first half (or fused exchange).
  std::map<size_t, size_t> mainUnit;
  for (size_t i : members) {
    const MeshAtom &atom = collective.meshAtoms[i];
    bool places = atom.out.kind != AtomRole::Replicate;
    UnitKind kind;
    switch (atom.in.kind) {
    case AtomRole::Reduced:
      if (!checkReductionKind(collective, atom, failureReason))
        return false;
      kind = fuse && places ? UnitKind::ReduceScatter : UnitKind::AllReduce;
      break;
    case AtomRole::Tile:
    case AtomRole::Mesh:
      kind = fuse && places ? UnitKind::TileToTile : UnitKind::Gather;
      break;
    case AtomRole::Piece:
      assert(!fuse && "a component with a piece is not fused");
      kind = UnitKind::Gather;
      break;
    case AtomRole::Replicate:
      continue;
    }
    mainUnit[i] = set.size();
    set.push_back({kind, {stepAtomOf(atom)}, atom.extent, {}});
  }
  for (size_t i : members) {
    const MeshAtom &atom = collective.meshAtoms[i];
    if (atom.out.kind == AtomRole::Replicate)
      continue;
    // A digit that came from another atom must be local by the time it is
    // placed. An input tile digit is local from the start.
    std::vector<size_t> sourceLocal;
    if (atom.out.kind == AtomRole::Mesh) {
      auto it = mainUnit.find(meshIndexOf(collective, atom.out.partner));
      assert(it != mainUnit.end() &&
             "a digit that moves between atoms is gathered by its source");
      sourceLocal.push_back(it->second);
    } else if (atom.out.kind == AtomRole::Piece) {
      assert(!fuse && "a component with a piece is not fused");
      for (const AtomLabel &label :
           collective.pieces[atom.out.place->piece].lhs) {
        if (label.space != AtomSpace::Mesh)
          continue;
        size_t source = meshIndexOf(collective, label);
        // The atom's own gather is pushed once below, not here.
        if (source != i)
          sourceLocal.push_back(mainUnit.at(source));
      }
    }
    auto own = mainUnit.find(i);
    if (own != mainUnit.end()) {
      Unit &main = set[own->second];
      if (main.kind == UnitKind::TileToTile ||
          main.kind == UnitKind::ReduceScatter) {
        main.after = std::move(sourceLocal);
        continue;
      }
      // The atom must have released its own digit (or finished reducing).
      sourceLocal.push_back(own->second);
    }
    set.push_back({UnitKind::Slice,
                   {stepAtomOf(atom)},
                   atom.extent,
                   std::move(sourceLocal)});
  }
  return true;
}

// The path closure of a non-pure mesh-coupled component (D15). Data flows
// along the component's mesh links from a start atom s (whose output is a
// tile digit or a replicate) through atoms that hand their digit on, to an end
// atom e (whose input is reduced, a tile digit or a replicate). Once e holds
// no digit, the whole path is one cyclic shift of atom contents: every atom
// takes its source's digit and s takes e's empty content. That is one permute,
// followed by the free slice of s's tile digit when s's output is a tile atom.
//
// e is emptied first: an all-reduce when it is reduced, a gather when its own
// digit goes to the output tile, nothing when its input is replicated.
void pathClosure(const NormalizedCollective &collective,
                 const std::vector<size_t> &members, UnitSet &set) {
  size_t start = members.front(), end = members.front();
  for (size_t i : members) {
    const MeshAtom &atom = collective.meshAtoms[i];
    if (atom.out.kind != AtomRole::Mesh)
      start = i;
    if (atom.in.kind != AtomRole::Mesh)
      end = i;
  }
  const MeshAtom &s = collective.meshAtoms[start];
  const MeshAtom &e = collective.meshAtoms[end];
  assert(s.out.kind != AtomRole::Mesh && e.in.kind != AtomRole::Mesh &&
         "a non-pure component is a path with a start and an end");

  std::vector<size_t> dependency;
  switch (e.in.kind) {
  case AtomRole::Reduced:
    set.push_back({UnitKind::AllReduce, {stepAtomOf(e)}, e.extent, {}});
    dependency.push_back(set.size() - 1);
    break;
  case AtomRole::Tile:
    set.push_back({UnitKind::Gather, {stepAtomOf(e)}, e.extent, {}});
    dependency.push_back(set.size() - 1);
    break;
  case AtomRole::Replicate:
    break;
  case AtomRole::Mesh:
    llvm_unreachable("the end of a path hands no digit on");
  case AtomRole::Piece:
    llvm_unreachable("a component with a piece has no path closure");
  }
  std::vector<StepAtom> atoms;
  for (size_t i : members)
    atoms.push_back(stepAtomOf(collective.meshAtoms[i]));
  std::vector<size_t> sources = permuteSources(collective, atoms);
  set.push_back(
      {UnitKind::Permute, std::move(atoms), 0, dependency, std::move(sources)});
  if (s.out.kind == AtomRole::Tile)
    set.push_back(
        {UnitKind::Slice, {stepAtomOf(s)}, s.extent, {set.size() - 1}});
}

// The mesh atom a step on `atom` can be conjugated onto (D16): an atom of the
// same extent that holds no digit and has no role of its own, on an axis with
// strictly more bandwidth. Returns the fastest such atom (ties to the lowest
// index), or meshAtoms.size() when there is none.
size_t conjugationTarget(const NormalizedCollective &collective,
                         const MeshCostParams &params, const StepAtom &atom) {
  size_t best = collective.meshAtoms.size();
  for (size_t i = 0; i < collective.meshAtoms.size(); ++i) {
    const MeshAtom &candidate = collective.meshAtoms[i];
    if (candidate.in.kind != AtomRole::Replicate ||
        candidate.out.kind != AtomRole::Replicate ||
        candidate.extent != atom.extent ||
        params.bandwidth[candidate.axis] <= params.bandwidth[atom.axis])
      continue;
    if (best == collective.meshAtoms.size() ||
        params.bandwidth[candidate.axis] >
            params.bandwidth[collective.meshAtoms[best].axis])
      best = i;
  }
  return best;
}

// `base` with unit `u` (a gather or all-reduce on atom A) run on atom
// `target` instead: a swap permute of A and `target` first, then the step on
// `target`. The target holds no digit, so after the step both atoms are empty
// again, exactly as after the unconjugated step, and no swap back is needed.
Variant conjugate(const Variant &base, size_t u, const MeshAtom &target,
                  size_t targetIndex) {
  // Unit u becomes two units (swap, then the step), shifting later indices.
  auto newIndex = [&](size_t old) { return old < u ? old : old + 1; };
  Variant result;
  result.borrowed = {targetIndex};
  for (size_t i = 0; i < base.units.size(); ++i) {
    Unit unit = base.units[i];
    for (size_t &dep : unit.after)
      dep = newIndex(dep);
    if (i == u) {
      result.units.push_back({UnitKind::Permute,
                              {unit.atoms.front(), stepAtomOf(target)},
                              0,
                              {},
                              /*sources=*/{1, 0}});
      unit.atoms = {stepAtomOf(target)};
      unit.after.push_back(u);
    }
    result.units.push_back(std::move(unit));
  }
  return result;
}

// Appends to `component` one variant per gather or all-reduce unit of its
// first variant that has a conjugation target (D16). At most one unit is
// conjugated per variant.
void addConjugations(const NormalizedCollective &collective,
                     const MeshCostParams &params, Component &component) {
  const Variant base = component.variants.front();
  for (size_t u = 0; u < base.units.size(); ++u) {
    const Unit &unit = base.units[u];
    if (unit.kind != UnitKind::Gather && unit.kind != UnitKind::AllReduce)
      continue;
    size_t target = conjugationTarget(collective, params, unit.atoms.front());
    if (target == collective.meshAtoms.size())
      continue;
    component.variants.push_back(
        conjugate(base, u, collective.meshAtoms[target], target));
  }
}

// Whether a per-device payload of `elements` splits evenly into `extent`
// shards (D3).
bool dividesBy(int64_t elements, uint64_t extent) {
  return elements % static_cast<int64_t>(extent) == 0;
}

// An O(1) estimate of a unit's own isolated duration at a payload of
// `elements`, using the footprint the unit would run with when ready (the
// fused reading for TileToTile and ReduceScatter units, D14). It only ranks
// component variants against each other (see variantGain); the DP never uses
// it to cost a step.
double estimatedIsolatedCost(const Unit &unit, int64_t elements,
                             int64_t elementBytes,
                             const MeshCostParams &params) {
  int64_t payload = elements * elementBytes;
  switch (unit.kind) {
  case UnitKind::Slice:
    return 0.0;
  case UnitKind::Gather:
    return allGatherFootprint(unit.atoms, payload, params).isolatedDuration();
  // A shrunk payload may no longer divide by the extent. Then the
  // all-to-all and the reduce-scatter fall back to the gather and the
  // all-reduce their units also offer.
  case UnitKind::TileToTile:
    return dividesBy(elements, unit.extent)
               ? allToAllFootprint(unit.atoms, payload, params)
                     .isolatedDuration()
               : allGatherFootprint(unit.atoms, payload, params)
                     .isolatedDuration();
  case UnitKind::AllReduce:
    return allReduceFootprint(unit.atoms, payload, params).isolatedDuration();
  case UnitKind::ReduceScatter:
  case UnitKind::SelfScatter:
    return dividesBy(elements, unit.extent)
               ? reduceScatterFootprint(unit.atoms, payload, params)
                     .isolatedDuration()
               : allReduceFootprint(unit.atoms, payload, params)
                     .isolatedDuration();
  case UnitKind::Permute:
    return swapFootprint(unit.atoms, payload, params, unit.sources)
        .isolatedDuration();
  }
  llvm_unreachable("covered switch");
}

// Sum of the estimated durations of `units`, applying each unit's effect on
// the running payload (D3) after it. Units run in dependency order (D12),
// lowest index first among the ready ones, so a fused exchange is costed at
// the payload its source's gather leaves. This is the variant's cost in
// isolation and ignores how it interleaves with other components.
double variantOwnCost(const UnitSet &units, int64_t elements,
                      int64_t elementBytes, const MeshCostParams &params) {
  double total = 0;
  std::vector<bool> done(units.size(), false);
  for (size_t step = 0; step < units.size(); ++step) {
    size_t next = 0;
    while (done[next] || !llvm::all_of(units[next].after,
                                       [&](size_t dep) { return done[dep]; }))
      ++next;
    done[next] = true;
    const Unit &unit = units[next];
    total += estimatedIsolatedCost(unit, elements, elementBytes, params);
    int64_t extent = static_cast<int64_t>(unit.extent);
    switch (unit.kind) {
    case UnitKind::Gather:
      elements *= extent;
      break;
    case UnitKind::Slice:
    case UnitKind::SelfScatter:
    case UnitKind::ReduceScatter:
      // An estimate only: a split the count doesn't divide by leaves it as
      // is rather than truncating it.
      if (dividesBy(elements, unit.extent))
        elements /= extent;
      break;
    case UnitKind::TileToTile:
    case UnitKind::AllReduce:
    case UnitKind::Permute:
      break;
    }
  }
  return total;
}

// The extent of a variant's SelfScatter unit (D17), or 1 if it has none: the
// factor by which it shrinks the shared payload for the other components.
// Every other variant kind (D15, D16) leaves the shared payload alone.
uint64_t shrinkFactorOf(const UnitSet &units) {
  for (const Unit &unit : units)
    if (unit.kind == UnitKind::SelfScatter)
      return unit.extent;
  return 1;
}

// How much cheaper the neutral-tier units (AllReduce, TileToTile, Permute:
// their duration scales with the payload although they do not change it, D3)
// of the other components' baseline variants are at `elements / shrinkBy`
// than at `elements`.
double otherNeutralSavings(const std::vector<Component> &components,
                           size_t excluded, int64_t elements, uint64_t shrinkBy,
                           int64_t elementBytes, const MeshCostParams &params) {
  double savings = 0;
  for (size_t c = 0; c < components.size(); ++c) {
    if (c == excluded)
      continue;
    for (const Unit &unit : components[c].variants.front().units) {
      if (unit.kind != UnitKind::AllReduce &&
          unit.kind != UnitKind::TileToTile && unit.kind != UnitKind::Permute)
        continue;
      savings +=
          estimatedIsolatedCost(unit, elements, elementBytes, params) -
          estimatedIsolatedCost(unit, elements / static_cast<int64_t>(shrinkBy),
                                elementBytes, params);
    }
  }
  return savings;
}

// An O(1) estimate of how much better `variant` is than its component's
// baseline, used only to choose which non-baseline variants survive when
// PlanBudget::kVariant must drop some.
//
//   gain = (1 - 1/e) * (time the other components' neutral-tier units save
//                       by running at the payload the variant shrinks to)
//          - (the variant's own cost over the baseline's)
//
// The first term exists only for a peel (D17), whose scatter opens a window
// of smaller payload; the (1 - 1/e) factor is the usual fraction of that
// window a greedy schedule fills. The second term is the difference of the
// two variants' summed isolated durations, which covers extra latency and the
// pending gather's volume and also prices D15's permute and D16's swap. D15 and
// D16 leave the shared payload alone, so for them the gain is exactly the
// locally cheaper choice, which is what the exact search would also prefer.
double variantGain(const std::vector<Component> &components, size_t component,
                   const Variant &baseline, const Variant &variant,
                   int64_t elements, int64_t elementBytes,
                   const MeshCostParams &params) {
  uint64_t shrinkBy = shrinkFactorOf(variant.units);
  double benefit = 0;
  if (shrinkBy > 1)
    benefit = (1.0 - 1.0 / std::exp(1.0)) *
              otherNeutralSavings(components, component, elements, shrinkBy,
                                  elementBytes, params);
  return benefit -
         (variantOwnCost(variant.units, elements, elementBytes, params) -
          variantOwnCost(baseline.units, elements, elementBytes, params));
}

// Keeps the baseline (index 0) and the `kVariant` non-baseline variants of
// component `index` with the highest gain, in their original order.
void keepBestVariants(std::vector<Component> &components, size_t index,
                      int64_t elements, int64_t elementBytes,
                      const MeshCostParams &params, size_t kVariant) {
  Component &component = components[index];
  if (component.variants.size() <= kVariant + 1)
    return;
  std::vector<double> gain(component.variants.size(), 0.0);
  for (size_t i = 1; i < component.variants.size(); ++i)
    gain[i] =
        variantGain(components, index, component.variants.front(),
                    component.variants[i], elements, elementBytes, params);
  std::vector<size_t> ranked;
  for (size_t i = 1; i < component.variants.size(); ++i)
    ranked.push_back(i);
  llvm::stable_sort(ranked,
                    [&](size_t a, size_t b) { return gain[a] > gain[b]; });
  ranked.resize(kVariant);
  llvm::sort(ranked);
  std::vector<Variant> kept;
  kept.push_back(std::move(component.variants.front()));
  for (size_t i : ranked)
    kept.push_back(std::move(component.variants[i]));
  component.variants = std::move(kept);
}

// Splits the mesh atoms into components of units, or reports why the
// collective is outside the supported rows.
//
// Atoms with no mesh partner have a dedicated row of their own; a (Reduced,
// Replicate) atom's row is also offered a peel (D17) unless
// `options.peelVariants` is off. Atoms tied by mesh partners or by a shared
// piece form connected components (D11, D18): one made only of (Mesh, Mesh)
// atoms is a set of permutation cycles, and all cycles share one permute unit
// (D5); any other component is half-split (D11) and, unless
// `options.relayVariants` is off or the component has a piece, also offered as
// a path closure (D15) and conjugations (D16). Components are ordered by their
// first atom, with the permute component last.
// The variant lists are trimmed so that their product stays within
// kMaxVariantCombinations, keeping the earliest variants of the earliest
// components.
bool buildComponents(const NormalizedCollective &collective,
                     const MeshCostParams &params, const PlanOptions &options,
                     std::vector<Component> &components,
                     std::string &failureReason) {
  auto single = [&](UnitKind kind, const MeshAtom &atom) {
    Component component;
    component.variants.push_back(
        {UnitSet{{kind, {stepAtomOf(atom)}, atom.extent, {}}}, {}});
    if (options.relayVariants)
      addConjugations(collective, params, component);
    components.push_back(std::move(component));
  };

  // A (Reduced, Replicate) atom's component: the flat all-reduce (D8), plus a
  // peel (D17) when it is offered and the element count divides by the atom's
  // extent.
  // The peel is a second variant beside the flat one, exactly like the relay
  // variants mesh-coupled components get, so plan() searches both and keeps
  // whichever is cheaper.
  auto singleAllReduce = [&](const MeshAtom &atom) {
    Component component;
    component.variants.push_back(
        {UnitSet{{UnitKind::AllReduce, {stepAtomOf(atom)}, atom.extent, {}}},
         {}});
    if (options.peelVariants &&
        dividesBy(collective.payloadElements(), atom.extent)) {
      UnitSet peel;
      peel.push_back(
          {UnitKind::SelfScatter, {stepAtomOf(atom)}, atom.extent, {}});
      peel.push_back({UnitKind::Gather, {stepAtomOf(atom)}, atom.extent, {0}});
      component.variants.push_back({std::move(peel), {}});
    }
    if (options.relayVariants)
      addConjugations(collective, params, component);
    components.push_back(std::move(component));
  };

  // Union-find over the mesh-coupled atoms, joined by mesh partners and by
  // membership in one piece.
  size_t numAtoms = collective.meshAtoms.size();
  std::vector<size_t> parent(numAtoms);
  for (size_t i = 0; i < numAtoms; ++i)
    parent[i] = i;
  auto find = [&](size_t x) {
    while (parent[x] != x)
      x = parent[x] = parent[parent[x]];
    return x;
  };
  // Piece index -> the first mesh atom seen in it.
  std::map<size_t, size_t> pieceRepresentative;
  for (size_t i = 0; i < numAtoms; ++i) {
    const MeshAtom &atom = collective.meshAtoms[i];
    if (!isMeshCoupled(atom))
      continue;
    for (const MeshAtomRole *role : {&atom.in, &atom.out}) {
      if (role->kind == AtomRole::Mesh)
        parent[find(i)] = find(meshIndexOf(collective, role->partner));
      if (role->kind == AtomRole::Piece) {
        auto [it, first] =
            pieceRepresentative.try_emplace(role->place->piece, i);
        if (!first)
          parent[find(i)] = find(it->second);
      }
    }
  }
  std::map<size_t, std::vector<size_t>> members;
  for (size_t i = 0; i < numAtoms; ++i)
    if (isMeshCoupled(collective.meshAtoms[i]))
      members[find(i)].push_back(i);
  auto hasPiece = [&](const std::vector<size_t> &group) {
    return llvm::any_of(group, [&](size_t j) {
      const MeshAtom &member = collective.meshAtoms[j];
      return member.in.kind == AtomRole::Piece ||
             member.out.kind == AtomRole::Piece;
    });
  };

  std::vector<StepAtom> permuted;
  std::set<size_t> emitted;
  for (size_t i = 0; i < numAtoms; ++i) {
    const MeshAtom &atom = collective.meshAtoms[i];
    switch (classify(atom)) {
    case RolePair::NoOp:
      break;
    case RolePair::LocalSlice:
      single(UnitKind::Slice, atom);
      break;
    case RolePair::AllGather:
      single(UnitKind::Gather, atom);
      break;
    case RolePair::TileToTile:
      single(UnitKind::TileToTile, atom);
      break;
    case RolePair::AllReduce:
      if (!checkReductionKind(collective, atom, failureReason))
        return false;
      singleAllReduce(atom);
      break;
    case RolePair::ReduceScatter:
      if (!checkReductionKind(collective, atom, failureReason))
        return false;
      single(UnitKind::ReduceScatter, atom);
      break;
    case RolePair::PieceMember:
    case RolePair::ReduceThenPermute:
    case RolePair::Permute: {
      const std::vector<size_t> &group = members.at(find(i));
      bool pure = llvm::all_of(group, [&](size_t j) {
        const MeshAtom &member = collective.meshAtoms[j];
        return member.in.kind == AtomRole::Mesh &&
               member.out.kind == AtomRole::Mesh;
      });
      if (pure) {
        permuted.push_back(stepAtomOf(atom));
        break;
      }
      if (!emitted.insert(find(i)).second)
        break;
      // A component with a piece has only the plain half-split (D18).
      bool relay = options.relayVariants && !hasPiece(group);
      Component component;
      component.variants.push_back({});
      if (!halfSplit(collective, group, relay, component.variants.front().units,
                     failureReason))
        return false;
      if (relay) {
        Variant closure;
        pathClosure(collective, group, closure.units);
        component.variants.push_back(std::move(closure));
        addConjugations(collective, params, component);
      }
      components.push_back(std::move(component));
      break;
    }
    }
  }
  if (!permuted.empty()) {
    UnitSet set;
    std::vector<size_t> sources = permuteSources(collective, permuted);
    set.push_back(
        {UnitKind::Permute, std::move(permuted), 0, {}, std::move(sources)});
    components.push_back({{{std::move(set), {}}}});
  }

  // With a finite PlanBudget::kVariant, drop the lowest-gain non-baseline
  // variants of every component first; the prefix cap below then only backstops
  // the product. Otherwise this step does nothing.
  if (options.budget && options.budget->kVariant != PlanBudget::kUnlimited)
    for (size_t c = 0; c < components.size(); ++c)
      keepBestVariants(components, c, collective.payloadElements(),
                       collective.elementBytes, params,
                       options.budget->kVariant);

  // Keep the product of the variant counts within the cap. The first variant
  // of every component (the half-split) always stays, so no collective becomes
  // unsupported.
  size_t product = 1;
  for (Component &component : components) {
    size_t allowed = std::max<size_t>(1, kMaxVariantCombinations / product);
    if (component.variants.size() > allowed)
      component.variants.resize(allowed);
    product *= component.variants.size();
  }

  // Tile atoms must be moved by a mesh atom, relabeled to the other side's
  // tile, or relabeled as part of a piece; anything else (e.g. output data
  // drawn from nowhere) has no primitive here.
  for (const TileAtom &tile : collective.tileAtoms) {
    assert(!(tile.place && tile.partner) &&
           "a tile atom is relabeled by a piece or by a partner, not both");
    bool ok = tile.place.has_value() ||
              (tile.partner.has_value() &&
               (tile.partner->space == AtomSpace::Mesh ||
                tile.partner->space ==
                    (tile.isInput ? AtomSpace::OutTile : AtomSpace::InTile)));
    if (!ok) {
      failureReason = std::string("unsupported ") +
                      (tile.isInput ? "input" : "output") + " tile atom " +
                      std::to_string(tile.dim) + "." +
                      std::to_string(tile.atom) +
                      " (partner is not a mesh atom or the other tile, and it "
                      "is in no indivisible piece)";
      return false;
    }
  }
  return true;
}

// Concatenates the chosen variant of every component into one unit vector,
// shifting each unit's dependencies to the assembled indices.
std::vector<Unit> assemble(const std::vector<Component> &components,
                           const std::vector<size_t> &choice) {
  std::vector<Unit> units;
  for (size_t c = 0; c < components.size(); ++c) {
    size_t offset = units.size();
    for (Unit unit : components[c].variants[choice[c]].units) {
      for (size_t &dep : unit.after)
        dep += offset;
      units.push_back(std::move(unit));
    }
  }
  return units;
}

// Size class of a candidate step by its payload factor g = out / in: shrink
// (g < 1), neutral (g == 1) or expand (g > 1). Declared in tier order.
enum class SizeTier { Shrink, Neutral, Expand };

SizeTier sizeTierOf(const PrimitiveStep &step) {
  if (step.payloadOut < step.payloadIn)
    return SizeTier::Shrink;
  if (step.payloadOut > step.payloadIn)
    return SizeTier::Expand;
  return SizeTier::Neutral;
}

// Smith's-rule score of a shrink or expand step; lower runs first.
//
// A chain of independent steps whose costs are proportional to the payload
// they see is cheapest ordered by c / (1 - g), where c is the cost per unit of
// input payload and g the payload factor: swapping neighbours i, j saves
// exactly when c_i (1 - g_j) < c_j (1 - g_i). Here c is transferTime /
// payloadIn, the payload-proportional part of the step's duration (N3, N7);
// latency is left out because it does not scale with payload, which is where
// the exchange argument stops holding. For the footprints of CollectiveCost.h
// the extent cancels (reduce-scatter: c = (n - 1) / (n BW), 1 - g = (n - 1) /
// n; all-gather: c = (n - 1) / BW, 1 - g = -(n - 1)), leaving 1 / BW for a
// shrink and -1 / BW for an expand. A shrink therefore runs the fastest axis
// first and an expand the slowest first, while the payload is still small.
//
// Undefined for a neutral step (g == 1), which never reaches it.
double softScore(const PrimitiveStep &step) {
  double g = static_cast<double>(step.payloadOut) / step.payloadIn;
  double c = step.transferTime / step.payloadIn;
  return c / (1.0 - g);
}

// Neutral steps leave the payload alone, so no order among them changes any
// other step's cost (D3). Reductions go first: they are the ones with peel and
// round options.
int neutralRank(PrimitiveKind kind) {
  return kind == PrimitiveKind::AllReduce ? 0 : 1;
}

// The units `candidate` advances: those whose stage differs from `state`. One
// unit for an ordinary step, several for a grouped one.
std::vector<size_t> candidateUnits(const DecomposerState &state,
                                   const CandidateStep &candidate) {
  std::vector<size_t> advanced;
  for (size_t i = 0; i < state.stage.size(); ++i)
    if (state.stage[i] != candidate.next.stage[i])
      advanced.push_back(i);
  assert(!advanced.empty() && "a candidate step advances at least one unit");
  return advanced;
}

// Symmetry dedupe: of the candidates whose units are interchangeable, keeps
// the first.
//
// A step whose units have no dependencies (D12) and are depended on by no
// other unit cannot be told apart from another such step by anything later in
// the chain, so when their (kind, axis, extent) footprints and unit kinds also
// match (the same bandwidth class, N1), running either first costs the same.
// On a ring or line axis an atom's stride also sets its price (R3), so it
// joins the footprint there.
// Only branches are dropped: the other units stay at their stage and
// candidates() offers them again once the representative has run, so no chain
// is lost. This removes the factorial blow-up on symmetric meshes.
//
// It is exact, but among cost-tied chains it can return a different one than
// the unpruned search (which keeps the earliest enumerated candidate), so it
// only runs under a PlanBudget, where the search is inexact anyway.
void dedupeInterchangeable(const std::vector<Unit> &units,
                           const DecomposerState &state,
                           const MeshCostParams &params,
                           std::vector<CandidateStep> &candidates) {
  std::set<size_t> dependedOn;
  for (const Unit &unit : units)
    dependedOn.insert(unit.after.begin(), unit.after.end());

  // Step kind, atoms (axis, extent, and stride on a ring or line axis, zero
  // on a switch), and the kinds of the advanced units: a tile-to-tile gather
  // (followed by a free slice) is not interchangeable with a plain gather on
  // the same atoms.
  using AtomFootprint = std::tuple<size_t, uint64_t, uint64_t>;
  using Footprint = std::tuple<PrimitiveKind, std::vector<AtomFootprint>,
                               std::vector<UnitKind>>;
  std::set<Footprint> seen;
  std::vector<CandidateStep> kept;
  for (CandidateStep &candidate : candidates) {
    std::vector<size_t> advanced = candidateUnits(state, candidate);
    if (llvm::all_of(advanced, [&](size_t unit) {
          return units[unit].after.empty() && !dependedOn.count(unit);
        })) {
      std::vector<AtomFootprint> atoms;
      for (const StepAtom &atom : candidate.step.atoms) {
        bool onSwitch = params.topology[atom.axis] == AxisTopology::Switch;
        atoms.emplace_back(atom.axis, atom.extent, onSwitch ? 0 : atom.stride);
      }
      llvm::sort(atoms);
      std::vector<UnitKind> unitKinds;
      for (size_t unit : advanced)
        unitKinds.push_back(units[unit].kind);
      llvm::sort(unitKinds);
      if (!seen.emplace(candidate.step.kind, std::move(atoms),
                        std::move(unitKinds))
               .second)
        continue;
    }
    kept.push_back(std::move(candidate));
  }
  candidates = std::move(kept);
}

// Which grouped steps (D1, D8) ChainSearch::candidates offers besides the
// single-unit ones.
enum class Grouping {
  // Single-unit steps only.
  Off,
  // Every subset of the units that can take part in one step kind on one axis,
  // while at most kMaxSubsetPool units are ready; beyond that, the maximal
  // group only.
  Subsets,
};

// Most ready units of one (step kind, axis) whose every subset is offered as a
// grouped step. A pool of r units has 2^r - r - 1 subsets of two or more, so
// the limit bounds the offer at 11 groups.
constexpr size_t kMaxSubsetPool = 4;

// DP over DecomposerState (D6, D7), exact unless a PlanBudget is given, in
// which case the heuristic step orderer (orderCandidates) prunes each state's
// candidates and, for a finite kOrder, rollout() builds the chain on top of
// the pruned DP. Candidate generation is separate from the recursion so a
// filter can rank or truncate candidates.
class ChainSearch {
public:
  ChainSearch(const std::vector<Unit> &units, int64_t payloadElements,
              int64_t elementBytes, const MeshCostParams &params,
              const CandidateFilter &filter, Grouping grouping,
              const PlanBudget *budget = nullptr)
      : units(units), payloadElements(payloadElements),
        elementBytes(elementBytes), params(params), filter(filter),
        grouping(grouping), budget(budget),
        maxStates(budget ? budget->maxStates : PlanBudget::kUnlimited) {}

  // True once solve() expanded more than `maxStates` distinct states and gave
  // up; the returned cost and any extracted chain are then meaningless.
  bool budgetExceeded() const { return exceeded; }

  DecomposerState initialState() const {
    return {std::vector<uint8_t>(units.size(), 0)};
  }

  // Per-device elements in `state` (D3).
  int64_t elementsOf(const DecomposerState &state) const {
    int64_t divisor = 1, factor = 1;
    for (size_t i = 0; i < units.size(); ++i) {
      uint8_t stage = state.stage[i];
      int64_t e = units[i].extent;
      switch (units[i].kind) {
      case UnitKind::Slice:
        if (stage == 1)
          divisor *= e;
        break;
      case UnitKind::Gather:
        if (stage == 1)
          factor *= e;
        break;
      case UnitKind::TileToTile:
        if (stage >= 1)
          factor *= e;
        if (stage == 2)
          divisor *= e;
        break;
      case UnitKind::ReduceScatter:
        if (stage == 2)
          divisor *= e;
        break;
      case UnitKind::SelfScatter:
        if (stage == 1)
          divisor *= e;
        break;
      case UnitKind::AllReduce:
      case UnitKind::Permute:
        break;
      }
    }
    // candidates() offers a dividing step only where it divides the element
    // count it runs on (D3).
    assert(payloadElements * factor % divisor == 0 &&
           "slices exceed the tile payload");
    return payloadElements * factor / divisor;
  }

  // Bytes of a payload of `elements`, the volume footprints are costed on.
  int64_t bytesOf(int64_t elements) const { return elements * elementBytes; }

  bool finished(const DecomposerState &state) const {
    for (size_t i = 0; i < units.size(); ++i)
      if (state.stage[i] != units[i].finalStage())
        return false;
    return true;
  }

  // True when every unit `unit` waits for has communicated (D12).
  bool dependenciesDone(const DecomposerState &state, const Unit &unit) const {
    return llvm::all_of(unit.after,
                        [&](size_t dep) { return state.stage[dep] >= 1; });
  }

  // The steps available in `state`. A pending free step (D2) is returned
  // alone; otherwise there is one candidate per way to advance each unit,
  // followed by the grouped steps (see addGroupedCandidates) when grouping is
  // on. Singles come first so that, with strict comparison in solve, a tie
  // keeps the chain the search finds without grouping. Empty when every unit
  // is at its final stage, and in a dead end (see solve). Under a budget the
  // orderer keeps the top `keep` (see orderCandidates).
  std::vector<CandidateStep> candidates(const DecomposerState &state,
                                        size_t keep) const {
    int64_t elements = elementsOf(state);
    int64_t payload = bytesOf(elements);
    std::vector<CandidateStep> result;
    for (size_t i = 0; i < units.size(); ++i) {
      const Unit &unit = units[i];
      bool sliceReady = (unit.kind == UnitKind::Slice && state.stage[i] == 0 &&
                         dependenciesDone(state, unit)) ||
                        ((unit.kind == UnitKind::TileToTile ||
                          unit.kind == UnitKind::ReduceScatter) &&
                         state.stage[i] == 1 && dependenciesDone(state, unit));
      if (!sliceReady)
        continue;
      // A pending slice is forced (D2), so one the element count no longer
      // divides by is a dead end.
      if (!dividesBy(elements, unit.extent))
        return {};
      DecomposerState next = advance(state, i, unit.finalStage());
      int64_t sliced = bytesOf(elementsOf(next));
      return {{localSliceFootprint(unit.atoms, payload, sliced, params),
               std::move(next)}};
    }
    // Each unit's steps, in the order a unit's own options are offered: the
    // exchange before the gather or all-reduce that replaces it.
    for (size_t i = 0; i < units.size(); ++i) {
      if (state.stage[i] != 0)
        continue;
      for (PrimitiveKind kind :
           {PrimitiveKind::AllToAll, PrimitiveKind::ReduceScatter,
            PrimitiveKind::AllGather, PrimitiveKind::AllReduce,
            PrimitiveKind::Permute})
        if (stageViaStep(state, i, kind) && groupDivides(kind, {i}, elements))
          result.push_back(makeStep(state, kind, {i}, payload));
    }
    if (grouping != Grouping::Off)
      addGroupedCandidates(state, elements, payload, result);
    if (result.size() > 1) {
      // The caller's filter runs first, since it says which primitives are
      // allowed at all and the orderer only ranks what is allowed.
      if (filter) {
        filter(state, result);
        assert(!result.empty() &&
               "the candidate filter dropped every candidate");
      }
      if (budget)
        orderCandidates(state, payload, result, keep);
    }
    return result;
  }

  // Least summed isolated duration from `state` to completion. Every term is
  // an already-integer nanosecond count, so this sum, and the comparisons
  // choosing the cheapest option, are exact.
  int64_t solve(const DecomposerState &state) {
    if (auto it = memo.find(state); it != memo.end())
      return it->second.cost;
    if (exceeded || memo.size() >= maxStates) {
      exceeded = true;
      return std::numeric_limits<int64_t>::max();
    }
    std::vector<CandidateStep> options = candidates(state, dpWidth());
    // No candidates with units unfinished is a dead end: a dividing step the
    // element count no longer divides by. Only a peel's divisor (D17) is
    // backed by no digit, so only a chain with a peel can get here. The
    // branch is infeasible, and the flat all-reduce variant of the same atom
    // covers its order.
    assert((!options.empty() || finished(state) || hasPeel()) &&
           "a chain without a peel dead-ends");
    Entry best{finished(state) ? 0 : std::numeric_limits<int64_t>::max(), 0};
    for (size_t i = 0; i < options.size(); ++i) {
      int64_t restCost = solve(options[i].next);
      // restCost may already be the "exceeded/infeasible" sentinel; adding
      // to it would overflow, so it propagates as-is instead.
      int64_t cost = restCost == std::numeric_limits<int64_t>::max()
                         ? restCost
                         : options[i].step.isolatedDuration() + restCost;
      // Strict comparison keeps the earlier candidate on ties, breaking
      // them deterministically by candidate order.
      if (cost < best.cost)
        best = {cost, i};
    }
    memo.emplace(state, best);
    return best.cost;
  }

  // The chain achieving solve(initialState()).
  std::vector<PrimitiveStep> extractChain() {
    std::vector<PrimitiveStep> chain;
    DecomposerState state = initialState();
    solve(state);
    while (true) {
      std::vector<CandidateStep> options = candidates(state, dpWidth());
      if (options.empty()) {
        assert(finished(state) && "the cheapest chain ends in a dead end");
        return chain;
      }
      size_t choice = memo.at(state).choice;
      chain.push_back(options[choice].step);
      state = options[choice].next;
    }
  }

  // The chain plan() takes under a budget with a finite kOrder, built one step
  // at a time: at each state, every candidate the orderer keeps before
  // truncating to kOrder is priced as its duration plus solve() from the state
  // it leads to, and the cheapest is taken (ties to the higher-ranked one).
  // Fills `chain` and returns its cost, or the infeasible sentinel when every
  // option of some state is infeasible or the state limit was hit.
  //
  // Why not the DP's own chain: no ranking key orders a group's saved launches
  // against the transfer of the route a single step opens. A gather that makes
  // an all-to-all ready, taken alone, lets that all-to-all move a small
  // payload; a wide gather group saves launches but moves more. Which wins
  // flips with the payload, latency-bound against transfer-bound, so only
  // pricing both continuations tells them apart.
  //
  // Never costlier than solve(initialState()): the DP's candidate list at a
  // state is a prefix of the options here, so its own choice is always one of
  // them, and by induction along the chain the rollout costs at most what the
  // DP does.
  int64_t rollout(std::vector<PrimitiveStep> &chain) {
    constexpr int64_t infeasible = std::numeric_limits<int64_t>::max();
    chain.clear();
    DecomposerState state = initialState();
    int64_t total = 0;
    while (!finished(state)) {
      std::vector<CandidateStep> options =
          candidates(state, PlanBudget::kUnlimited);
      if (options.empty())
        return infeasible;
      // A free slice or a lone candidate is taken without pricing.
      size_t choice = 0;
      if (options.size() > 1) {
        int64_t best = infeasible;
        for (size_t i = 0; i < options.size(); ++i) {
          int64_t rest = solve(options[i].next);
          if (rest == infeasible)
            continue;
          int64_t cost = options[i].step.isolatedDuration() + rest;
          if (cost < best) {
            best = cost;
            choice = i;
          }
        }
        if (exceeded || best == infeasible)
          return infeasible;
      }
      total += options[choice].step.isolatedDuration();
      chain.push_back(options[choice].step);
      state = options[choice].next;
    }
    return total;
  }

private:
  // How many candidates solve() keeps per state.
  size_t dpWidth() const {
    return budget ? budget->kOrder : PlanBudget::kUnlimited;
  }

  struct Entry {
    int64_t cost;
    size_t choice;
  };

  // The stage unit `i`, still at stage 0, reaches by taking part in a step of
  // `kind`; nullopt when it cannot take part in one in `state`. A group of one
  // is the single-unit step, so this is the one place that says which unit
  // kinds a step kind advances. Readiness matters only for the steps that
  // place a digit (all-to-all, reduce-scatter) or wait on a peel (D17): a
  // tile-to-tile unit's gather and a reduce-scatter unit's all-reduce never
  // wait for the unit's dependencies.
  std::optional<uint8_t> stageViaStep(const DecomposerState &state, size_t i,
                                      PrimitiveKind kind) const {
    const Unit &unit = units[i];
    bool ready = dependenciesDone(state, unit);
    switch (unit.kind) {
    case UnitKind::Slice:
      // Slices are consumed as free steps (D2).
      return std::nullopt;
    case UnitKind::Gather:
      return kind == PrimitiveKind::AllGather && ready ? std::optional(1)
                                                       : std::nullopt;
    case UnitKind::TileToTile:
      if (kind == PrimitiveKind::AllToAll && ready)
        return 2;
      return kind == PrimitiveKind::AllGather ? std::optional(1) : std::nullopt;
    case UnitKind::AllReduce:
      return kind == PrimitiveKind::AllReduce && ready ? std::optional(1)
                                                       : std::nullopt;
    case UnitKind::SelfScatter:
      return kind == PrimitiveKind::ReduceScatter && ready ? std::optional(1)
                                                           : std::nullopt;
    case UnitKind::ReduceScatter:
      if (kind == PrimitiveKind::ReduceScatter && ready)
        return 2;
      return kind == PrimitiveKind::AllReduce ? std::optional(1) : std::nullopt;
    case UnitKind::Permute:
      return kind == PrimitiveKind::Permute && ready ? std::optional(1)
                                                     : std::nullopt;
    }
    llvm_unreachable("covered switch");
  }

  // Whether unit `i` may join a grouped step of `kind`: it must take part in
  // one, and a peel (D17) stays single-atom, so neither its scatter nor its
  // closing gather groups. Readiness is what keeps a dependent unit out of an
  // all-to-all or reduce-scatter group: a ready unit's dependencies are
  // already past stage 0, so no member waits for another. Gathers and
  // all-reduces never wait, so dependent units may share those groups.
  bool mayGroup(const DecomposerState &state, size_t i,
                PrimitiveKind kind) const {
    const Unit &unit = units[i];
    return kind != PrimitiveKind::Permute &&
           unit.kind != UnitKind::SelfScatter && !closesPeel(unit) &&
           stageViaStep(state, i, kind);
  }

  bool closesPeel(const Unit &unit) const {
    return llvm::any_of(unit.after, [&](size_t dep) {
      return units[dep].kind == UnitKind::SelfScatter;
    });
  }

  // Whether `group` as one step of `kind` splits the per-device `elements`
  // evenly: an all-to-all or reduce-scatter divides by the product of its
  // members' extents (D3), which is not implied by each member dividing.
  bool groupDivides(PrimitiveKind kind, const std::vector<size_t> &group,
                    int64_t elements) const {
    if (kind != PrimitiveKind::AllToAll && kind != PrimitiveKind::ReduceScatter)
      return true;
    uint64_t product = 1;
    for (size_t member : group)
      product *= units[member].extent;
    return dividesBy(elements, product);
  }

  // A largest group of `pool` that divides `elements` as a step of `kind`.
  // Greedy would miss groups: with extents [4, 2, 2] and elements divisible by
  // 4 but not 8, taking the 4 first rejects both 2s, yet {2, 2} divides. So
  // this is an exact branch and bound over the pool (at most kMaxLiveUnits
  // units), taking earlier units first so ties are deterministic. A kind with
  // no divisibility requirement takes the whole pool.
  std::vector<size_t> maximalGroup(PrimitiveKind kind,
                                   const std::vector<size_t> &pool,
                                   int64_t elements) const {
    if (groupDivides(kind, pool, elements))
      return pool;
    std::vector<size_t> best, current;
    growGroup(kind, pool, 0, elements, current, best);
    return best;
  }

  void growGroup(PrimitiveKind kind, const std::vector<size_t> &pool,
                 size_t next, int64_t elements, std::vector<size_t> &current,
                 std::vector<size_t> &best) const {
    if (current.size() > best.size())
      best = current;
    // Even taking every remaining unit cannot beat the best so far.
    if (current.size() + (pool.size() - next) <= best.size())
      return;
    for (size_t k = next; k < pool.size(); ++k) {
      current.push_back(pool[k]);
      if (groupDivides(kind, current, elements))
        growGroup(kind, pool, k + 1, elements, current, best);
      current.pop_back();
    }
  }

  // The groups of at least two units of `pool` to offer as steps of `kind`:
  // every legal subset for a small pool, else the maximal group.
  std::vector<std::vector<size_t>> groupsOf(PrimitiveKind kind,
                                            const std::vector<size_t> &pool,
                                            int64_t elements) const {
    std::vector<std::vector<size_t>> groups;
    if (pool.size() > kMaxSubsetPool) {
      std::vector<size_t> maximal = maximalGroup(kind, pool, elements);
      if (maximal.size() >= 2)
        groups.push_back(std::move(maximal));
      return groups;
    }
    for (size_t mask = 1; mask < (size_t{1} << pool.size()); ++mask) {
      std::vector<size_t> group;
      for (size_t k = 0; k < pool.size(); ++k)
        if (mask >> k & 1)
          group.push_back(pool[k]);
      if (group.size() >= 2 && groupDivides(kind, group, elements))
        groups.push_back(std::move(group));
    }
    return groups;
  }

  // Appends the steps that advance several units of one kind on one physical
  // axis at once (D1, D8): all-gather of Gather and TileToTile units (0 to 1),
  // all-to-all of TileToTile units (0 to 2), all-reduce of AllReduce and
  // ReduceScatter units (0 to 1), and reduce-scatter of ReduceScatter units
  // (0 to 2). The footprints already price a step over several atoms of one
  // axis (N1, N6), so a group is one launch where its members alone are one
  // each. On a ring or line axis only groups whose atoms form a contiguous run
  // are offered, the progressions the footprints price (R2).
  void addGroupedCandidates(const DecomposerState &state, int64_t elements,
                            int64_t payload,
                            std::vector<CandidateStep> &result) const {
    for (PrimitiveKind kind :
         {PrimitiveKind::AllGather, PrimitiveKind::AllToAll,
          PrimitiveKind::AllReduce, PrimitiveKind::ReduceScatter}) {
      std::map<size_t, std::vector<size_t>> poolByAxis;
      for (size_t i = 0; i < units.size(); ++i)
        if (state.stage[i] == 0 && mayGroup(state, i, kind))
          poolByAxis[units[i].atoms.front().axis].push_back(i);
      for (const auto &[axis, pool] : poolByAxis) {
        if (pool.size() < 2)
          continue;
        for (const std::vector<size_t> &group : groupsOf(kind, pool, elements))
          if (params.topology[axis] == AxisTopology::Switch ||
              isContiguousRun(atomsOf(group)))
            result.push_back(makeStep(state, kind, group, payload));
      }
    }
  }

  // A candidate's place in the orderer's ranking, compared lexicographically,
  // lower first:
  //   - its tier score (softScore, or neutralRank in the neutral tier);
  //   - minus the time a group saves over its members (zero for a single
  //     step);
  //   - its index in the candidate list, so ties keep enumeration order;
  //   - zero, except one for a contested group (contestedRank).
  // A contested group takes its contester's first three fields, so it sorts
  // directly after the contester and ahead of the contester's ties.
  using RankKey = std::tuple<double, int64_t, size_t, int>;

  // The heuristic step orderer, applied to a state's candidate list under a
  // PlanBudget.
  //   1. Keep only the lowest nonempty size tier (shrink, neutral, expand).
  //      This is the exchange argument's cross-class order: shrinks help every
  //      later step, neutral steps do not affect any, expands hurt them. The
  //      argument holds only for steps that commute, so two kinds of
  //      higher-tier step stay:
  //      - a grouped step that a lowest-tier step contests, by advancing one
  //        of its members another way (contestedRank);
  //      - a step that makes a waiting unit ready (D12), which may let that
  //        unit join a group; it ranks after the tier.
  //   2. Rank within the tier: by softScore for shrink and expand, reductions
  //      first for neutral. Ties keep enumeration order.
  //   3. Rank grouped steps (D1, D8) by the time they save, which the tier
  //      order and soft score leave out (groupRank).
  //   4. Drop interchangeable duplicates.
  //   5. Keep the top `keep`: kOrder for solve(), every survivor for the
  //      rollout, which prices each one instead of trusting the ranking.
  //
  // Known weakness of the ranking alone: a step that makes a waiting unit
  // ready ranks after the whole tier, so solve() never weighs it against a
  // wide gather group in the tier. The rollout covers this at each step it
  // takes; the pruned DP's own chain, which plan() falls back to when the
  // rollout exceeds maxStates, does not.
  void orderCandidates(const DecomposerState &state, int64_t payload,
                       std::vector<CandidateStep> &candidates,
                       size_t keep) const {
    SizeTier lowest = SizeTier::Expand;
    for (const CandidateStep &candidate : candidates)
      lowest = std::min(lowest, sizeTierOf(candidate.step));
    auto tierScore = [&](const PrimitiveStep &step) {
      return lowest == SizeTier::Neutral ? double(neutralRank(step.kind))
                                         : softScore(step);
    };
    std::vector<std::vector<size_t>> advanced;
    for (const CandidateStep &candidate : candidates)
      advanced.push_back(candidateUnits(state, candidate));
    // Unset for a candidate the tier restriction drops.
    std::vector<std::optional<RankKey>> keys(candidates.size());
    for (size_t i = 0; i < candidates.size(); ++i) {
      if (sizeTierOf(candidates[i].step) != lowest)
        continue;
      auto [score, minusSaved] =
          advanced[i].size() == 1
              ? std::pair(tierScore(candidates[i].step), int64_t(0))
              : groupRank(state, candidates[i], advanced[i], payload,
                          tierScore);
      keys[i] = RankKey(score, minusSaved, i, 0);
    }
    // Only lowest-tier candidates contest a group, so every contested rank is
    // taken before any is added to `keys`.
    std::vector<std::optional<RankKey>> contested(candidates.size());
    for (size_t i = 0; i < candidates.size(); ++i)
      if (!keys[i] && advanced[i].size() > 1)
        contested[i] = contestedRank(advanced, keys, i);
    for (size_t i = 0; i < candidates.size(); ++i)
      if (contested[i])
        keys[i] = contested[i];
    for (size_t i = 0; i < candidates.size(); ++i)
      if (!keys[i] && readiesAUnit(candidates[i].next, advanced[i]))
        keys[i] =
            RankKey(std::numeric_limits<double>::infinity(), int64_t(0), i, 0);
    std::vector<size_t> order;
    for (size_t i = 0; i < candidates.size(); ++i)
      if (keys[i])
        order.push_back(i);
    llvm::stable_sort(order,
                      [&](size_t a, size_t b) { return *keys[a] < *keys[b]; });
    std::vector<CandidateStep> sorted;
    for (size_t i : order)
      sorted.push_back(std::move(candidates[i]));
    candidates = std::move(sorted);
    dedupeInterchangeable(units, state, params, candidates);
    keep = std::max<size_t>(1, keep);
    if (candidates.size() > keep)
      candidates.resize(keep);
  }

  // The first two rank fields of a lowest-tier grouped candidate: the tier
  // score of its best-ranked member and minus the time it saves over its
  // members run back to back.
  //
  // Neither the soft score nor the neutral rank sees a group: its members
  // share one axis, so its soft score is theirs (the extent cancels), and its
  // kind is theirs. What a group buys is mostly launches, the latency that
  // softScore leaves out. So:
  //   - a group ranks with its best member, scored as candidates() offers that
  //     member alone (the same footprint at the same payload, so the scores
  //     compare equal), and ahead of it by the saving;
  //   - a gather or reduce-scatter group moves what its members together move,
  //     so its saving is the launches and rounds it drops;
  //   - a group whose algorithm choice costs more than it saves ranks after
  //     its members.
  //
  // This approximates the exact search's choice (solve over the groups
  // addGroupedCandidates offers) between a group and its members as separate
  // steps, pricing both with makeStep. The regret harness
  // (CollectiveDecomposerRegretTest.cpp) bounds how far the two drift apart.
  template <typename TierScore>
  std::pair<double, int64_t>
  groupRank(const DecomposerState &state, const CandidateStep &candidate,
            const std::vector<size_t> &group, int64_t payload,
            TierScore tierScore) const {
    PrimitiveKind kind = candidate.step.kind;
    double score = std::numeric_limits<double>::infinity();
    for (size_t member : group)
      score = std::min(
          score, tierScore(makeStep(state, kind, {member}, payload).step));
    int64_t saved = separately(state, kind, group, payload) -
                    candidate.step.isolatedDuration();
    return {score, -saved};
  }

  // The rank of grouped candidate `g` above the lowest tier, or nullopt when
  // the tier restriction may drop it.
  //
  // The tier order holds for steps that commute, and a higher-tier group that
  // waits loses nothing: it is offered again once the lower tiers have run.
  // It does not hold when a lowest-tier step advances one of the group's
  // members another way (a tile-to-tile unit's all-to-all against its gather
  // in a gather group, a reduce-scatter against its all-reduce half in an
  // all-reduce group), since that step takes the group away. Such a group
  // ranks just after the best-ranked of those steps (the contester): the
  // contester keeps its place, which the tier order argues for, and the group
  // stays within reach of a wider budget instead of being dropped.
  std::optional<RankKey>
  contestedRank(const std::vector<std::vector<size_t>> &advanced,
                const std::vector<std::optional<RankKey>> &keys,
                size_t g) const {
    std::optional<size_t> contester;
    for (size_t c = 0; c < keys.size(); ++c) {
      if (!keys[c] || c == g)
        continue;
      bool shares = llvm::any_of(advanced[c], [&](size_t unit) {
        return llvm::is_contained(advanced[g], unit);
      });
      if (shares && (!contester || *keys[c] < *keys[*contester]))
        contester = c;
    }
    if (!contester)
      return std::nullopt;
    RankKey key = *keys[*contester];
    std::get<3>(key) = 1;
    return key;
  }

  // Whether a step that advanced `advanced` into `next` made a unit ready that
  // waits for one of them (D12).
  bool readiesAUnit(const DecomposerState &next,
                    const std::vector<size_t> &advanced) const {
    for (size_t i = 0; i < units.size(); ++i)
      if (next.stage[i] == 0 &&
          llvm::any_of(
              units[i].after,
              [&](size_t dep) { return llvm::is_contained(advanced, dep); }) &&
          dependenciesDone(next, units[i]))
        return true;
    return false;
  }

  // Summed duration of `members` each run alone as a step of `kind`, one after
  // another from `payload`, each on the payload the previous leaves.
  int64_t separately(const DecomposerState &state, PrimitiveKind kind,
                     const std::vector<size_t> &members,
                     int64_t payload) const {
    int64_t total = 0;
    for (size_t member : members) {
      PrimitiveStep alone = makeStep(state, kind, {member}, payload).step;
      total += alone.isolatedDuration();
      payload = alone.payloadOut;
    }
    return total;
  }

  // The atoms of `group`'s units.
  std::vector<StepAtom> atomsOf(const std::vector<size_t> &group) const {
    std::vector<StepAtom> atoms;
    for (size_t member : group)
      llvm::append_range(atoms, units[member].atoms);
    return atoms;
  }

  // `group` run as one step of `kind`: a single unit's step is a group of
  // one. A multi-unit step's atoms are major-first, the order the members'
  // digits take in the step's replica groups.
  CandidateStep makeStep(const DecomposerState &state, PrimitiveKind kind,
                         const std::vector<size_t> &group,
                         int64_t payload) const {
    std::vector<StepAtom> atoms = atomsOf(group);
    DecomposerState next = state;
    for (size_t member : group)
      next.stage[member] = *stageViaStep(state, member, kind);
    if (group.size() > 1)
      llvm::sort(atoms, [](const StepAtom &a, const StepAtom &b) {
        return a.atom < b.atom;
      });
    switch (kind) {
    case PrimitiveKind::AllGather:
      return {allGatherFootprint(atoms, payload, params), std::move(next)};
    case PrimitiveKind::AllToAll:
      return {allToAllFootprint(atoms, payload, params), std::move(next)};
    case PrimitiveKind::AllReduce:
      return {allReduceFootprint(atoms, payload, params), std::move(next)};
    case PrimitiveKind::ReduceScatter:
      return {reduceScatterFootprint(atoms, payload, params), std::move(next)};
    case PrimitiveKind::Permute:
      assert(group.size() == 1 && "a permute step is one unit");
      return {
          swapFootprint(atoms, payload, params, units[group.front()].sources),
          std::move(next)};
    case PrimitiveKind::LocalSlice:
      break;
    }
    llvm_unreachable("local slices are free steps built by candidates()");
  }

  static DecomposerState advance(DecomposerState state, size_t unit,
                                 uint8_t stage) {
    state.stage[unit] = stage;
    return state;
  }

  bool hasPeel() const {
    return llvm::any_of(units, [](const Unit &unit) {
      return unit.kind == UnitKind::SelfScatter;
    });
  }

  const std::vector<Unit> &units;
  int64_t payloadElements;
  int64_t elementBytes;
  const MeshCostParams &params;
  const CandidateFilter &filter;
  Grouping grouping;
  // Set under a PlanBudget: candidates() then orders and prunes candidates
  // (orderCandidates) and solve() stops after budget->maxStates states.
  const PlanBudget *budget;
  size_t maxStates;
  bool exceeded = false;
  // One entry per distinct state expanded so far, which is what maxStates
  // bounds.
  std::map<DecomposerState, Entry> memo;
};

// Plans one variant combination's `units` into `chain` and returns its cost,
// or nullopt when the search exceeds the budget's state limit. A dead end
// returns the infeasible sentinel, and `chain` then holds no valid chain.
//   - Without a budget, or with an unlimited kOrder, the chain is the DP's own.
//   - With a finite kOrder it is the rollout's. Every option's completion adds
//     its subtree to the memo, so the rollout can exceed a state limit that
//     the pruned DP alone fits in; its chain is then the pruned DP's, and the
//     limit is reported only when that also exceeds it.
std::optional<int64_t> planUnits(const std::vector<Unit> &units,
                                 const NormalizedCollective &collective,
                                 const MeshCostParams &params,
                                 const PlanOptions &options,
                                 std::vector<PrimitiveStep> &chain) {
  Grouping grouping = options.groupedSteps ? Grouping::Subsets : Grouping::Off;
  const PlanBudget *budget = options.budget ? &*options.budget : nullptr;
  auto makeSearch = [&] {
    return ChainSearch(units, collective.payloadElements(),
                       collective.elementBytes, params, options.filter,
                       grouping, budget);
  };
  if (budget && budget->kOrder != PlanBudget::kUnlimited) {
    ChainSearch search = makeSearch();
    int64_t cost = search.rollout(chain);
    if (!search.budgetExceeded()) {
#ifndef NDEBUG
      ChainSearch pruned = makeSearch();
      int64_t prunedCost = pruned.solve(pruned.initialState());
      assert((pruned.budgetExceeded() || cost <= prunedCost) &&
             "the rollout costs more than the pruned DP alone");
#endif
      return cost;
    }
  }
  // A fresh search, since an exceeded rollout leaves memo entries priced
  // without the subtrees it gave up on.
  ChainSearch search = makeSearch();
  int64_t cost = search.solve(search.initialState());
  if (search.budgetExceeded())
    return std::nullopt;
  // A dead-ended combination has no chain to extract.
  if (cost != std::numeric_limits<int64_t>::max())
    chain = search.extractChain();
  return cost;
}

// The mesh atom `label` names, as an index into collective.meshAtoms.
size_t meshIndexOfLabel(const NormalizedCollective &collective,
                        const AtomLabel &label) {
  for (size_t i = 0; i < collective.meshAtoms.size(); ++i)
    if (collective.meshAtoms[i].axis == label.axis &&
        collective.meshAtoms[i].atom == label.atom)
      return i;
  llvm_unreachable("a mesh partner names a mesh atom of the collective");
}

} // namespace

std::optional<std::vector<PrimitiveStep>>
plan(const NormalizedCollective &collective, const MeshCostParams &params,
     std::string &failureReason, const PlanOptions &options) {
  std::vector<Component> components;
  if (!buildComponents(collective, params, options, components, failureReason))
    return std::nullopt;

  // Components are independent but share the payload, so their variants are
  // chosen jointly: one exact search per combination, cheapest chain wins
  // (ties keep the earlier combination). buildComponents keeps the number of
  // combinations within kMaxVariantCombinations.
  size_t combinations = 1;
  for (const Component &component : components)
    combinations *= component.variants.size();
  assert(combinations <= kMaxVariantCombinations &&
         "component variant lists exceed the combination cap");

  std::optional<std::vector<PrimitiveStep>> best;
  std::string oversizeReason;
  int64_t bestCost = std::numeric_limits<int64_t>::max();
  for (size_t combination = 0; combination < combinations; ++combination) {
    std::vector<size_t> choice;
    size_t rest = combination;
    for (const Component &component : components) {
      choice.push_back(rest % component.variants.size());
      rest /= component.variants.size();
    }
    // Two components cannot conjugate onto the same atom (D16).
    std::set<size_t> borrowed;
    bool conflict = false;
    for (size_t c = 0; c < components.size(); ++c)
      for (size_t atom : components[c].variants[choice[c]].borrowed)
        conflict |= !borrowed.insert(atom).second;
    if (conflict)
      continue;
    std::vector<Unit> units = assemble(components, choice);
    if (units.size() > kMaxLiveUnits) {
      oversizeReason = "too many units of work (" +
                       std::to_string(units.size()) + ") for the exact search";
      continue;
    }
    std::vector<PrimitiveStep> chain;
    std::optional<int64_t> cost =
        planUnits(units, collective, params, options, chain);
    if (!cost) {
      failureReason = "search budget exceeded (more than " +
                      std::to_string(options.budget->maxStates) +
                      " decomposer states)";
      return std::nullopt;
    }
    if (*cost < bestCost) {
      bestCost = *cost;
      best = std::move(chain);
    }
  }
  if (!best) {
    // Every combination was skipped or dead-ended. The first variants never
    // conflict and, holding no peel, never dead-end, so the only cause is the
    // unit limit.
    assert(!oversizeReason.empty() &&
           "no chain found, though the first variants never dead-end");
    failureReason = oversizeReason;
    return std::nullopt;
  }
  failureReason.clear();
#ifndef NDEBUG
  std::string why;
  assert(verifyChainRealizesCollective(collective, *best, why) &&
         "decomposition does not realize the collective");
#endif
  return best;
}

std::optional<ChainDigitModel>
ChainDigitModel::create(const NormalizedCollective &collective,
                        std::string &why) {
  ChainDigitModel model(collective);
  if (!model.setup(why))
    return std::nullopt;
  return model;
}

bool verifyChainRealizesCollective(const NormalizedCollective &collective,
                                   const std::vector<PrimitiveStep> &chain,
                                   std::string &why) {
  std::optional<ChainDigitModel> model =
      ChainDigitModel::create(collective, why);
  if (!model)
    return false;
  for (size_t i = 0; i < chain.size(); ++i)
    if (!model->apply(chain[i], why)) {
      why = "step " + std::to_string(i) + " (" + toString(chain[i].kind) +
            "): " + why;
      return false;
    }
  return model->checkFinal(why);
}

// Digit of the mesh atom `label`, or kNone when absent.
int ChainDigitModel::meshDigit(const AtomLabel &label) const {
  if (label.space != AtomSpace::Mesh)
    return kNone;
  for (size_t i = 0; i < collective->meshAtoms.size(); ++i)
    if (collective->meshAtoms[i].axis == label.axis &&
        collective->meshAtoms[i].atom == label.atom)
      return static_cast<int>(i);
  return kNone;
}

size_t ChainDigitModel::meshIndex(const AtomLabel &label) const {
  int digit = meshDigit(label);
  assert(digit != kNone && "a mesh partner names a mesh atom");
  return static_cast<size_t>(digit);
}

// Index in tileAtoms of the input (`isInput`) or output tile atom `label`
// names, or nullopt when there is none.
std::optional<size_t> ChainDigitModel::findTileAtom(const AtomLabel &label,
                                                    bool isInput) const {
  for (size_t i = 0; i < collective->tileAtoms.size(); ++i) {
    const TileAtom &tile = collective->tileAtoms[i];
    if (tile.isInput == isInput && tile.dim == label.axis &&
        tile.atom == label.atom)
      return i;
  }
  return std::nullopt;
}

int ChainDigitModel::inTileDigit(const AtomLabel &label) const {
  if (label.space != AtomSpace::InTile)
    return kNone;
  std::optional<size_t> index = findTileAtom(label, /*isInput=*/true);
  return index ? static_cast<int>(collective->meshAtoms.size() + *index)
               : kNone;
}

// The digit that a role brings to (out) an atom, or kNone.
int ChainDigitModel::digitOfOutRole(const MeshAtomRole &role) const {
  switch (role.kind) {
  case AtomRole::Tile:
    return inTileDigit(role.partner);
  case AtomRole::Mesh:
    return meshDigit(role.partner);
  case AtomRole::Replicate:
  case AtomRole::Reduced:
    return kNone;
  case AtomRole::Piece:
    return pieceOutDigits[role.place->piece][role.place->position];
  }
  llvm_unreachable("covered switch");
}

bool ChainDigitModel::isLocal(int digit) const {
  return llvm::is_contained(localDigits, digit);
}

int64_t ChainDigitModel::localPayload() const {
  int64_t bytes = elementBytes;
  for (int digit : localDigits)
    bytes *= extents[digit];
  // A self-scattered atom (D17) holds a shard of the payload keyed by its
  // own coordinate, not a tracked digit, so it is a divisor alongside the
  // local digits rather than one of them.
  for (size_t x = 0; x < selfScattered.size(); ++x)
    if (selfScattered[x])
      bytes /= extents[x];
  return bytes;
}

bool ChainDigitModel::setup(std::string &why) {
  size_t numMesh = collective->meshAtoms.size();
  size_t numTile = collective->tileAtoms.size();
  size_t numDigits = numMesh + numTile;
  for (const IndivisiblePiece &piece : collective->pieces)
    numDigits += piece.rhs.size();
  extents.assign(numDigits, 1);
  occupant.assign(numMesh, kNone);
  requiredOccupant.assign(numMesh, kNone);
  reductionPending.assign(numMesh, false);
  selfScattered.assign(numMesh, false);

  int64_t inputElements = 1;
  for (size_t i = 0; i < numMesh; ++i)
    extents[i] = collective->meshAtoms[i].extent;
  for (size_t i = 0; i < numTile; ++i) {
    const TileAtom &tile = collective->tileAtoms[i];
    extents[numMesh + i] = tile.extent;
    if (tile.isInput) {
      localDigits.push_back(static_cast<int>(numMesh + i));
      inputElements *= tile.extent;
    }
  }
  assert(collective->payloadBytes % inputElements == 0);
  elementBytes = collective->payloadBytes / inputElements;

  // A piece's output digits are fresh; each takes the extent of the atom it
  // stands for. Its input digits are the mesh and input tile digits above.
  int next = static_cast<int>(numMesh + numTile);
  relabeled.assign(collective->pieces.size(), false);
  for (const IndivisiblePiece &piece : collective->pieces) {
    std::vector<int> &in = pieceInDigits.emplace_back();
    for (const AtomLabel &label : piece.lhs)
      in.push_back(label.space == AtomSpace::Mesh ? meshDigit(label)
                                                  : inTileDigit(label));
    std::vector<int> &out = pieceOutDigits.emplace_back();
    for (const AtomLabel &label : piece.rhs) {
      extents[next] = label.space == AtomSpace::Mesh
                          ? collective->meshAtoms[meshIndex(label)].extent
                          : outTileAtom(label).extent;
      out.push_back(next++);
    }
  }

  for (size_t i = 0; i < numMesh; ++i) {
    const MeshAtom &atom = collective->meshAtoms[i];
    if (atom.in.kind == AtomRole::Reduced) {
      if (collective->reductionKind == ReductionKind::None ||
          collective->reductionKind == ReductionKind::Unknown) {
        why = "reduction body is not a recognized associative kind";
        return false;
      }
      reductionPending[i] = true;
    }
    // An input digit that goes nowhere (replicated away) carries no data.
    if (atom.in.kind == AtomRole::Tile || atom.in.kind == AtomRole::Mesh ||
        atom.in.kind == AtomRole::Piece)
      occupant[i] = static_cast<int>(i);
    requiredOccupant[i] = digitOfOutRole(atom.out);
  }
  int64_t outputElements = 1;
  for (size_t i = 0; i < numTile; ++i) {
    const TileAtom &tile = collective->tileAtoms[i];
    if (tile.isInput)
      continue;
    outputElements *= tile.extent;
    int digit = kNone;
    if (tile.place)
      digit = pieceOutDigits[tile.place->piece][tile.place->position];
    else if (tile.partner)
      digit = tile.partner->space == AtomSpace::Mesh
                  ? meshDigit(*tile.partner)
                  : inTileDigit(*tile.partner);
    if (digit == kNone) {
      why = "output tile atom without a supported source";
      return false;
    }
    outputDigits.push_back(digit);
  }
  expectedFinalPayload = elementBytes * outputElements;
  inputDigits = localDigits;
  // Pieces whose input digits are all local from the start relabel up front.
  for (size_t k = 0; k < pieceInDigits.size(); ++k)
    relabelIfComplete(k);
  return true;
}

const TileAtom &ChainDigitModel::outTileAtom(const AtomLabel &label) const {
  assert(label.space == AtomSpace::OutTile && "expected an output tile label");
  std::optional<size_t> index = findTileAtom(label, /*isInput=*/false);
  assert(index && "label names no output tile atom of the collective");
  return collective->tileAtoms[*index];
}

size_t ChainDigitModel::dimensionOf(int digit) const {
  auto it = llvm::find(localDigits, digit);
  assert(it != localDigits.end() && "the digit is not local");
  return static_cast<size_t>(it - localDigits.begin());
}

// The place on a piece's input side of the mesh digit `digit`, if it has one.
// Only mesh digits are gathered into the tile with such a place: a piece's
// input tile digits start local and are never placed on a mesh atom.
std::optional<PiecePlace> ChainDigitModel::gatheredPiecePlace(int digit) const {
  if (static_cast<size_t>(digit) >= collective->meshAtoms.size())
    return std::nullopt;
  const MeshAtomRole &in = collective->meshAtoms[digit].in;
  return in.kind == AtomRole::Piece ? in.place : std::nullopt;
}

size_t ChainDigitModel::insertPosition(int digit) const {
  if (std::optional<PiecePlace> place = gatheredPiecePlace(digit)) {
    // Next to the nearest local digit of the same piece: after the closest
    // one before it in lhs order, else before the closest one after it.
    const std::vector<int> &in = pieceInDigits[place->piece];
    size_t position = place->position;
    for (size_t j = position; j-- > 0;)
      if (isLocal(in[j]))
        return dimensionOf(in[j]) + 1;
    for (size_t j = position + 1; j < in.size(); ++j)
      if (isLocal(in[j]))
        return dimensionOf(in[j]);
    return localDigits.size();
  }
  auto outputPosition = [&](int d) {
    return static_cast<size_t>(llvm::find(outputDigits, d) -
                               outputDigits.begin());
  };
  size_t target = outputPosition(digit);
  if (target == outputDigits.size())
    return localDigits.size();
  size_t position = 0;
  for (size_t i = 0; i < localDigits.size(); ++i)
    if (outputPosition(localDigits[i]) < target)
      position = i + 1;
  return position;
}

// The index of the mesh atom a step atom names.
bool ChainDigitModel::findMeshAtom(const StepAtom &atom, size_t &index,
                                   std::string &why) const {
  for (size_t i = 0; i < collective->meshAtoms.size(); ++i) {
    const MeshAtom &candidate = collective->meshAtoms[i];
    if (candidate.axis == atom.axis && candidate.atom == atom.atom) {
      if (candidate.extent != atom.extent) {
        why = "atom extent differs from the collective's";
        return false;
      }
      index = i;
      return true;
    }
  }
  why = "atom is not a mesh atom of the collective";
  return false;
}

// The mesh atoms of a step the model has accepted or will accept, in the
// step's atom order.
std::vector<size_t>
ChainDigitModel::stepMeshAtoms(const PrimitiveStep &step) const {
  std::vector<size_t> meshAtoms;
  for (const StepAtom &atom : step.atoms) {
    size_t x;
    std::string why;
    bool found = findMeshAtom(atom, x, why);
    assert(found && "the step's atom is a mesh atom of the collective");
    (void)found;
    meshAtoms.push_back(x);
  }
  return meshAtoms;
}

std::vector<int>
ChainDigitModel::digitsToPlace(const PrimitiveStep &step) const {
  switch (step.kind) {
  case PrimitiveKind::LocalSlice:
  case PrimitiveKind::AllToAll:
  case PrimitiveKind::ReduceScatter: {
    std::vector<int> digits;
    for (size_t x : stepMeshAtoms(step))
      if (requiredOccupant[x] != kNone)
        digits.push_back(requiredOccupant[x]);
    assert((digits.empty() || digits.size() == step.atoms.size()) &&
           "a grouped step places a digit on every atom");
    return digits;
  }
  case PrimitiveKind::AllGather:
  case PrimitiveKind::AllReduce:
  case PrimitiveKind::Permute:
    return {};
  }
  llvm_unreachable("covered switch");
}

std::vector<int>
ChainDigitModel::digitsToGather(const PrimitiveStep &step) const {
  if (step.kind != PrimitiveKind::AllGather &&
      step.kind != PrimitiveKind::AllToAll)
    return {};
  std::vector<int> digits;
  for (size_t x : stepMeshAtoms(step))
    if (occupant[x] != kNone)
      digits.push_back(occupant[x]);
  assert((digits.empty() || digits.size() == step.atoms.size()) &&
         "a grouped step gathers a digit from every atom");
  return digits;
}

// Moves `digit` from its mesh atom into the tile. Only the piece the digit
// belongs to can become complete, so only it is checked for a relabel (D18).
void ChainDigitModel::gatherIntoTile(int digit) {
  std::optional<PiecePlace> place = gatheredPiecePlace(digit);
  localDigits.insert(localDigits.begin() + insertPosition(digit), digit);
  if (place)
    relabelIfComplete(place->piece);
}

bool ChainDigitModel::isPendingPieceInput(int digit) const {
  for (size_t k = 0; k < pieceInDigits.size(); ++k)
    if (!relabeled[k] && llvm::is_contained(pieceInDigits[k], digit))
      return true;
  return false;
}

// Relabels piece `k` if its input digits are all local and it has not been
// relabeled: its input digits leave local() and its output digits take the
// lowest position they held, in rhs order. The payload is unchanged, as both
// sides multiply to the piece's extent. The relabel is recorded for
// relabels().
void ChainDigitModel::relabelIfComplete(size_t k) {
  if (relabeled[k] || !llvm::all_of(pieceInDigits[k],
                                    [&](int digit) { return isLocal(digit); }))
    return;
  PieceRelabel relabel{k, {}, {}};
  for (int digit : pieceInDigits[k])
    relabel.lhsPositions.push_back(dimensionOf(digit));
  size_t at = *std::min_element(relabel.lhsPositions.begin(),
                                relabel.lhsPositions.end());
  relabel.rhsDigits = pieceOutDigits[k];
  for (int digit : pieceInDigits[k])
    llvm::erase(localDigits, digit);
  localDigits.insert(localDigits.begin() + at, pieceOutDigits[k].begin(),
                     pieceOutDigits[k].end());
  relabeled[k] = true;
  lastRelabels.push_back(std::move(relabel));
}

bool ChainDigitModel::apply(const PrimitiveStep &step, std::string &why) {
  lastRelabels.clear();
  if (step.payloadIn != localPayload()) {
    why = "payload in is " + std::to_string(step.payloadIn) + ", expected " +
          std::to_string(localPayload());
    return false;
  }
  if (!applySemantics(step, why))
    return false;
  if (step.payloadOut != localPayload()) {
    why = "payload out is " + std::to_string(step.payloadOut) + ", expected " +
          std::to_string(localPayload());
    return false;
  }
  return true;
}

bool ChainDigitModel::applySemantics(const PrimitiveStep &step,
                                     std::string &why) {
  if (step.kind == PrimitiveKind::Permute)
    return applyPermute(step, why);
  if (step.atoms.empty()) {
    why = "a step names no atoms";
    return false;
  }
  std::vector<size_t> meshAtoms;
  for (const StepAtom &atom : step.atoms) {
    size_t x;
    if (!findMeshAtom(atom, x, why))
      return false;
    meshAtoms.push_back(x);
  }
  if (meshAtoms.size() == 1)
    return applyToAtom(step.kind, meshAtoms.front(), why);
  if (!checkGroupedStep(step.kind, meshAtoms, why))
    return false;
  for (size_t x : meshAtoms)
    if (!applyToAtom(step.kind, x, why))
      return false;
  return true;
}

// The preconditions of a step over several atoms that the atom-by-atom
// application cannot see: one collective places only digits that were local
// before it starts, whereas applying atoms one at a time would let a later
// atom place a digit an earlier atom just gathered. Slices and peels (D17) are
// single-atom steps.
bool ChainDigitModel::checkGroupedStep(PrimitiveKind kind,
                                       const std::vector<size_t> &meshAtoms,
                                       std::string &why) const {
  if (kind == PrimitiveKind::LocalSlice) {
    why = "a local slice has exactly one atom";
    return false;
  }
  if (kind != PrimitiveKind::AllToAll && kind != PrimitiveKind::ReduceScatter)
    return true;
  for (size_t x : meshAtoms)
    if (requiredOccupant[x] == kNone || !isLocal(requiredOccupant[x])) {
      why = "the digit the output needs on the atom is not local";
      return false;
    }
  return true;
}

// Applies a step of `kind` over the single mesh atom `x`.
bool ChainDigitModel::applyToAtom(PrimitiveKind kind, size_t x,
                                  std::string &why) {
  int required = requiredOccupant[x];
  switch (kind) {
  case PrimitiveKind::AllGather:
    if (occupant[x] != kNone) {
      gatherIntoTile(occupant[x]);
      occupant[x] = kNone;
      return true;
    }
    if (selfScattered[x]) {
      // Closes a peel (D17): the scattered shard belongs to no digit, so
      // restoring the atom to fully replicated only clears the marker.
      selfScattered[x] = false;
      return true;
    }
    why = "gathers an atom that holds no digit";
    return false;
  case PrimitiveKind::LocalSlice:
    if (occupant[x] != kNone) {
      why = "slices onto an atom that still holds a digit";
      return false;
    }
    if (reductionPending[x]) {
      why = "slices onto an atom whose reduction has not run";
      return false;
    }
    return place(x, required, why);
  case PrimitiveKind::AllToAll: {
    if (occupant[x] == kNone) {
      why = "all-to-all on an atom that holds no digit";
      return false;
    }
    // The gathered digit's position is taken while the placed one is still
    // local, as the lowering's operand has both dimensions.
    gatherIntoTile(occupant[x]);
    occupant[x] = kNone;
    return place(x, required, why);
  }
  case PrimitiveKind::AllReduce:
    // The atom then holds replicated data; an output that needs a tile
    // digit on it must be followed by a slice.
    return consumeReduction(x, why);
  case PrimitiveKind::ReduceScatter:
    if (required == kNone) {
      // A (Reduced, Replicate) atom needs no output tile digit, so this is
      // the scatter half of a peel (D17): the atom holds a shard of the
      // payload keyed by its own coordinate until a matching all-gather
      // closes it.
      if (!consumeReduction(x, why))
        return false;
      selfScattered[x] = true;
      return true;
    }
    return consumeReduction(x, why) && place(x, required, why);
  case PrimitiveKind::Permute:
    llvm_unreachable("permutes are handled above");
  }
  llvm_unreachable("covered switch");
}

// Sums the reduced atom `x`'s digit away. Each reduced atom is consumed by
// exactly one step.
bool ChainDigitModel::consumeReduction(size_t x, std::string &why) {
  if (!reductionPending[x]) {
    why = "reduces an atom that is not reduced, or reduces it twice";
    return false;
  }
  reductionPending[x] = false;
  return true;
}

// Moves the tile digit `digit` onto mesh atom `x`.
bool ChainDigitModel::place(size_t x, int digit, std::string &why) {
  if (digit == kNone || !isLocal(digit)) {
    why = "the digit the output needs on the atom is not local";
    return false;
  }
  if (extents[digit] != collective->meshAtoms[x].extent) {
    why = "digit and atom extents differ";
    return false;
  }
  llvm::erase(localDigits, digit);
  occupant[x] = digit;
  return true;
}

// A permute moves the contents of atoms (their digit, or nothing, and their
// pending reduction) among the atoms it names, so every atom of the step
// must have equal extent to its source. Two readings:
//   - The atoms are a union of complete mesh-linked components: every mesh
//     partner of an atom is in the step. The step is the collective's own
//     movement. A cycle shifts each atom's content to the atom that takes its
//     digit. A path (see the path closure) shifts along the path and its
//     start atom takes the content of its end atom, which is what closes the
//     path into a cycle.
//   - The atoms are exactly two atoms, at least one without a mesh link. The
//     step swaps their contents; it is how a step is run on a different atom
//     (conjugation), so the digit or pending reduction that a later step
//     finds on an atom is whatever the swap put there.
bool ChainDigitModel::applyPermute(const PrimitiveStep &step,
                                   std::string &why) {
  std::set<size_t> inStep;
  for (const StepAtom &atom : step.atoms) {
    size_t x;
    if (!findMeshAtom(atom, x, why))
      return false;
    inStep.insert(x);
  }
  bool closed = true, linked = true;
  for (size_t x : inStep) {
    const MeshAtom &atom = collective->meshAtoms[x];
    bool hasLink = false;
    for (const MeshAtomRole *role : {&atom.in, &atom.out})
      if (role->kind == AtomRole::Mesh) {
        hasLink = true;
        closed &= inStep.count(meshIndex(role->partner)) > 0;
      }
    linked &= hasLink;
  }
  if (closed && linked)
    return applyComponentPermute(inStep, why);
  if (inStep.size() == 2)
    return applySwap(inStep, why);
  why = "permute atoms are neither complete components nor a swap";
  return false;
}

bool ChainDigitModel::applyComponentPermute(const std::set<size_t> &inStep,
                                            std::string &why) {
  std::vector<int> renamed = occupant;
  for (size_t x : inStep) {
    const MeshAtom &atom = collective->meshAtoms[x];
    if (reductionPending[x]) {
      why = "permutes an atom whose reduction has not run";
      return false;
    }
    if (selfScattered[x]) {
      // A self-scattered atom (D17) is never part of a mesh-linked
      // component in a plan() output; its content is a payload shard, not
      // a digit a component permute can shift.
      why = "permutes a self-scattered atom";
      return false;
    }
    size_t source;
    if (atom.out.kind == AtomRole::Mesh) {
      source = meshIndex(atom.out.partner);
    } else {
      // The start of a path takes the content of the path's end.
      source = x;
      while (collective->meshAtoms[source].in.kind == AtomRole::Mesh)
        source = meshIndex(collective->meshAtoms[source].in.partner);
    }
    renamed[x] = occupant[source];
  }
  occupant = renamed;
  return true;
}

bool ChainDigitModel::applySwap(const std::set<size_t> &inStep,
                                std::string &why) {
  size_t x = *inStep.begin(), y = *std::next(inStep.begin());
  if (collective->meshAtoms[x].extent != collective->meshAtoms[y].extent) {
    why = "swaps atoms of different extents";
    return false;
  }
  std::swap(occupant[x], occupant[y]);
  bool pending = reductionPending[x];
  reductionPending[x] = reductionPending[y];
  reductionPending[y] = pending;
  bool scattered = selfScattered[x];
  selfScattered[x] = selfScattered[y];
  selfScattered[y] = scattered;
  return true;
}

bool ChainDigitModel::checkFinal(std::string &why) const {
  for (size_t x = 0; x < reductionPending.size(); ++x)
    if (reductionPending[x]) {
      why = "mesh" + std::to_string(collective->meshAtoms[x].axis) + "." +
            std::to_string(collective->meshAtoms[x].atom) + " is never reduced";
      return false;
    }
  for (size_t x = 0; x < selfScattered.size(); ++x)
    if (selfScattered[x]) {
      why = "mesh" + std::to_string(collective->meshAtoms[x].axis) + "." +
            std::to_string(collective->meshAtoms[x].atom) +
            " is scattered onto itself but never gathered back";
      return false;
    }
  for (size_t x = 0; x < occupant.size(); ++x)
    if (occupant[x] != requiredOccupant[x]) {
      why = "mesh" + std::to_string(collective->meshAtoms[x].axis) + "." +
            std::to_string(collective->meshAtoms[x].atom) +
            " ends holding the wrong digit";
      return false;
    }
  if (std::set<int>(localDigits.begin(), localDigits.end()) !=
      std::set<int>(outputDigits.begin(), outputDigits.end())) {
    why = "the local tile ends with the wrong digits";
    return false;
  }
  if (localPayload() != expectedFinalPayload) {
    why = "final payload " + std::to_string(localPayload()) +
          " differs from the output tile size " +
          std::to_string(expectedFinalPayload);
    return false;
  }
  return true;
}

std::vector<size_t> permuteSources(const NormalizedCollective &collective,
                                   ArrayRef<StepAtom> atoms) {
  SmallVector<size_t> meshIndices;
  for (const StepAtom &atom : atoms)
    meshIndices.push_back(meshIndexOfLabel(
        collective, AtomLabel{AtomSpace::Mesh, atom.axis, atom.atom}));

  auto positionOf = [&](size_t meshIdx) -> std::optional<size_t> {
    for (size_t i = 0; i < meshIndices.size(); ++i)
      if (meshIndices[i] == meshIdx)
        return i;
    return std::nullopt;
  };

  // A component permute: every mesh partner of every atom in the step is
  // also in the step (a complete permutation cycle or path closure, D5/D15).
  bool closed = true, linked = true;
  for (size_t meshIdx : meshIndices) {
    const MeshAtom &atom = collective.meshAtoms[meshIdx];
    bool hasLink = false;
    for (const MeshAtomRole *role : {&atom.in, &atom.out})
      if (role->kind == AtomRole::Mesh) {
        hasLink = true;
        closed &=
            positionOf(meshIndexOfLabel(collective, role->partner)).has_value();
      }
    linked &= hasLink;
  }

  std::vector<size_t> source(atoms.size());
  if (closed && linked) {
    for (size_t i = 0; i < meshIndices.size(); ++i) {
      const MeshAtom &atom = collective.meshAtoms[meshIndices[i]];
      size_t sourceMeshIdx;
      if (atom.out.kind == AtomRole::Mesh) {
        sourceMeshIdx = meshIndexOfLabel(collective, atom.out.partner);
      } else {
        // This atom's out role isn't a mesh link, so it's a path's start
        // (D15): it takes the content of the path's end, found by walking
        // the chain of `in` links.
        sourceMeshIdx = meshIndices[i];
        while (collective.meshAtoms[sourceMeshIdx].in.kind == AtomRole::Mesh)
          sourceMeshIdx = meshIndexOfLabel(
              collective, collective.meshAtoms[sourceMeshIdx].in.partner);
      }
      std::optional<size_t> pos = positionOf(sourceMeshIdx);
      assert(pos && "a component permute's source atom must be in the step");
      source[i] = *pos;
    }
  } else {
    // D16's conjugation swap: two atoms, at least one with no mesh link of
    // its own, that simply trade contents.
    assert(atoms.size() == 2 &&
           "a permute step that is not a closed, mesh-linked component must "
           "be a two-atom swap");
    source = {1, 0};
  }
  return source;
}

int64_t totalDuration(ArrayRef<PrimitiveStep> chain) {
  int64_t total = 0;
  for (const PrimitiveStep &step : chain)
    total += step.isolatedDuration();
  return total;
}

int64_t CollectivePlan::totalDuration() const {
  return distributed::totalDuration(chain);
}

std::optional<CollectivePlan>
planCollective(DistributedCollectiveOp collective,
               ArrayRef<PhysicalCommAxisType> meshAxisTypes,
               const MeshCostParams &params, std::string &failureReason,
               const PlanOptions &options) {
  std::optional<NormalizedCollective> normalized =
      normalizeCollective(collective, meshAxisTypes, failureReason);
  if (!normalized)
    return std::nullopt;
  std::optional<std::vector<PrimitiveStep>> chain =
      plan(*normalized, params, failureReason, options);
  if (!chain)
    return std::nullopt;
  // normalizeCollective established the single Await user.
  auto await = cast<DistributedAwait>(*collective->getUsers().begin());
  return CollectivePlan{collective,
                        await,
                        collective.getInputObject(),
                        await.getValue(),
                        std::move(*normalized),
                        std::move(*chain)};
}

} // namespace mlir::enzyme::distributed
