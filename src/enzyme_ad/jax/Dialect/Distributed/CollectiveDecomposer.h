#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_COLLECTIVE_DECOMPOSER_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_COLLECTIVE_DECOMPOSER_H

#include "CollectiveCost.h"
#include "NormalizedCollective.h"

#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace mlir::enzyme::distributed {

// Decomposes an atomic distributed.Collective into a chain of primitive
// collectives (PrimitiveStep, see CollectiveCost.h) chosen by isolated
// duration.
//
// plan() works on a NormalizedCollective and MeshCostParams only, so it has no
// MLIR values in it. planCollective() is the thin IR-facing wrapper that also
// reports where the chain attaches to the surrounding program.
//
// Supported collectives
// ---------------------
// Rows of the normal form (see RolePair) per mesh atom:
//   (Reduced, Replicate)              all-reduce, or a peel (D17) around
//                                     other units' cheaper-at-smaller-payload
//                                     work
//   (Reduced, Tile)                   reduce-scatter, or all-reduce + local
//                                     slice
//   (Replicate, Tile)                 local slice
//   (Tile, Replicate)                 all-gather
//   (Tile, Tile)                      all-to-all, or all-gather + local slice
//   (Mesh, Mesh) in pure cycles       collective permute
//   (Replicate, Replicate), or a mesh atom feeding itself: nothing
// Every other row with a Mesh role, (Reduced, Mesh), (Replicate, Mesh),
// (Tile, Mesh), (Mesh, Tile), (Mesh, Replicate) and a (Mesh, Mesh) atom whose
// component is not a pure cycle, is mesh-coupled: its cost depends on the
// partner atoms' roles. Mesh-coupled components are decomposed by the
// half-split (D11), which is the baseline every collective supports, and are
// also offered cheaper variants: fused exchanges (D14), a path closure (D15)
// and a conjugation onto a faster axis (D16). A mesh atom with a Piece role
// (PieceMember) is mesh-coupled to the rest of its piece and only half-split
// (D18). Tile atoms paired only with tile atoms of the other side are
// device-local relabelings and cost nothing. Not decomposed, and reported by
// plan() as a failure with a reason:
//   - reductions whose body is not a single recognized associative operation
//     (D9).
//   - collectives with more than kMaxLiveUnits units (D7).
//   - tile atoms whose partner is neither a mesh atom nor the other side's
//     tile, and that are in no piece.
//
// Decomposition assumptions
// -------------------------
// They extend the network model N1..N9 of CollectiveCost.h. Each names the
// labels it depends on.
//   D1  A gather, all-to-all or slice runs on one physical axis (N1, N5: only
//       a permute spans axes) and steps are not split into rounds. A step is
//       one mesh atom's, or, with PlanOptions::groupedSteps (the default), a
//       gather or all-to-all may advance several atoms of one axis at once: the
//       footprint is priced over the product of their extents (N2, N6), so a
//       group pays one launch and at most the sum of its members' rounds. A
//       group is offered only where, for an all-to-all or reduce-scatter, the
//       element count divides by the product of the extents (D3). Only units
//       that are ready (D12) join an all-to-all or reduce-scatter group, so no
//       member places a digit another member still gathers; a gather or
//       all-reduce never waits, so dependent units may share those groups. With
//       at most four eligible units of one kind on one axis, every subset is a
//       candidate alongside the single atoms, since a slice run between two
//       steps shrinks the second one's payload. With more, only the single
//       atoms and the largest dividing group are offered, to keep the
//       candidate count linear. Under a PlanBudget the orderer ranks these
//       groups by the time they save (see PlanBudget::kOrder). Slices are never
//       grouped, and a peel (D17) stays single-atom. On a ring or line axis
//       a group is offered only when its atoms form a contiguous run of
//       strides (R2); with more than four eligible units, a maximal group
//       that is not a contiguous run is dropped and no contiguous sub-run is
//       offered in its place.
//   D2  Local slices communicate nothing, only shrink the payload, so they
//       are applied as soon as they are available and never branch. Tile
//       atoms paired with tile atoms of the other side are relabelings of
//       local layout, which is not costed.
//   D3  Payload tracking: a slice on extent e divides the per-device payload
//       by e, a gather multiplies it by e, an all-to-all, an all-reduce and a
//       permute keep it. The payload before a step therefore depends only on
//       which steps were done, not on their order (N7: size is the only cost
//       input). It is counted in elements, and bytes are derived only for
//       footprints. A step that splits its tile into extent-many shards (a
//       slice, reduce-scatter or peel scatter, and an all-to-all, though it
//       keeps the count) is offered only where the element count divides by
//       the extent, so no step's per-device count is fractional.
//   D4  Tile-to-tile atoms choose between one all-to-all and a gather
//       followed by the (free) slice. Both are DP branches, not a choice
//       made inside a footprint, because their payload effects on the other
//       atoms' steps differ (N9 applies only within one footprint).
//   D5  All (Mesh, Mesh) atoms of nontrivial cycles form one permute step.
//       Its change fraction per atom is permuteSwapChangeFraction(extent):
//       an atom's digit is replaced by another atom's digit of equal extent,
//       so it changes for all devices whose two digits differ (N5). Every
//       permute the decomposer builds is priced by swapFootprint, which
//       realizes it as exchanges when the mesh's runtime rejects its pairs;
//       each Permute unit carries the sources that decides this.
//   D6  The objective is the sum of the steps' isolated durations. Steps of
//       one chain are treated as strictly sequential and not overlapped
//       with each other (N3: no sharing between steps). Because payload
//       depends only on the done set (D3), the minimum over orders is an
//       exact dynamic program over the per-atom stage.
//   D7  The DP state is one stage per unit of work (a slice, gather,
//       tile-to-tile atom or the permute group). Tile-to-tile atoms have an
//       intermediate stage, gathered with the slice pending, and the pending
//       slice is a free step available immediately (D2). A collective with
//       more than kMaxLiveUnits units is reported as unsupported rather than
//       searched. Reduce-scatter atoms have the same three stages as
//       tile-to-tile atoms (see D10).
//   D8  Every reduced atom is its own unit, (Reduced, Replicate) an all-reduce
//       and (Reduced, Tile) a reduce-scatter onto that atom's tile atom (N1,
//       N5). Each is a single-axis step and several reduced atoms are ordered
//       by the DP like any other units (D6). With PlanOptions::groupedSteps
//       (the default), the all-reduces (or reduce-scatters) of several atoms of
//       one axis may also be one step over the product of their extents, under
//       the same readiness and divisibility rules as D1; a (Reduced, Tile)
//       atom's all-reduce half joins an all-reduce group. A reduce-scatter
//       divides the payload by its extent like a slice (D3) but costs time; an
//       all-reduce keeps the payload. Combining values is free (N8).
//   D9  Only reductions whose body is a single recognized associative and
//       commutative kind (add, min, max, mul, and, or, xor) are decomposed,
//       because the log-round algorithms combine partial results in an
//       arbitrary order (N2). Other bodies make plan() fail.
//   D10 A (Reduced, Tile) atom also offers an all-reduce followed by the free
//       local slice (D2) as a DP branch, in the way gather + slice is one for
//       tile-to-tile atoms (D4). It is offered so the checker and the
//       print pass can exercise it, but it is never cheaper: an
//       all-reduce moves about twice the volume of a reduce-scatter (N9's
//       formulas) in no fewer rounds, so a cost-minimizing search never
//       selects it.
//   D11 Mesh atoms tied together by mesh partners form a connected component.
//       A component of only (Mesh, Mesh) atoms is a set of permutation cycles
//       (D5). Any other component is half-split: an atom with roles (in = P,
//       out = Q) becomes a first half by P (all-reduce for Reduced, all-gather
//       for Tile or Mesh, nothing for Replicate) that leaves the atom holding
//       replicated data, then a free local slice (D2) placing Q (nothing for
//       Replicate). This can move more data than a dedicated move of the
//       digit would, but it uses only the primitives above.
//   D12 A unit may depend on other units. A half-split slice waits for its own
//       atom's first half and, when its output digit comes from a partner atom,
//       for the partner's first half, so that the digit is local by then.
//       Dependencies restrict the DP's orders (D6) but do not change costs.
//       A gather can therefore raise the payload above its initial value
//       before the slice that consumes it lowers it again (D3).
//   D13 Components share only the payload (and, see D16, the atoms they
//       borrow). Each lists alternative variants (sets of units), and plan()
//       searches every combination of one variant per component and keeps the
//       cheapest chain. The first variant is the half-split, which is what
//       keeps every collective supported; when the product of the variant
//       counts would exceed kMaxVariantCombinations, later variants of later
//       components are dropped, so the bound holds in release builds too.
//   D14 Fused exchange. In a half-split, an atom that gathers its own digit
//       (in is Tile or Mesh) and then slices a digit onto itself (out is Tile
//       or Mesh) is a TileToTile unit: besides gather + slice it may run one
//       all-to-all on its axis, which keeps the payload where the gather
//       would multiply it by the extent (D4 applies unchanged). A reduced atom
//       placing a digit (out is Mesh) is likewise a ReduceScatter unit. The
//       digit an exchange or slice places on the atom must already be local,
//       so it waits for the unit of the atom that owns that digit; this
//       needs only that unit to have communicated (D12), by gather or by
//       exchange. An exchange placing a digit that came from another atom
//       therefore follows that atom's gather. The atom's own gather does not
//       wait.
//   D15 Path closure. A component that is not a pure cycle is one path along
//       its mesh links: data flows from a start atom s (out is Tile or
//       Replicate) through atoms that hand their digit on to an end atom e
//       (in is Reduced, Tile or Replicate). When e holds nothing, every atom
//       takes its source's digit and s takes e's empty content, which is one
//       cyclic shift of the atoms' contents: a single permute over the whole
//       path with change fraction permuteSwapChangeFraction(extent) on each
//       atom (D5, N5), not the S (n - 1) of a gather. Before it, e is emptied
//       (all-reduce for Reduced, gather for Tile, nothing for Replicate); after
//       it, a free slice places s's tile digit. The permute is a variant of
//       the component beside the half-split, so it is used only when cheaper.
//       A network where a message may not cross several axes at once
//       (replacing N5) would change the permute's cost, not its validity.
//   D16 Conjugation. A gather or all-reduce on atom A of a slow axis may run
//       on an atom M instead when M has the same extent, holds no digit and
//       has no role (in and out are Replicate), and its axis has strictly
//       more bandwidth (a different bandwidth class, N1). A swap permute of A
//       and M moves A's digit or pending reduction onto M, the step runs on M,
//       and since M then holds nothing and A holds M's empty content, both
//       atoms are in the state the unconjugated step would have left and no
//       swap back is needed. The step costs what it costs on M's axis; the
//       swap crosses both axes (N5) and moves the payload at that moment.
//       Each variant conjugates one unit, the fastest such M is chosen, and
//       two components never borrow the same M. Steps that leave a digit on the
//       atom (all-to-all, reduce-scatter, slices) are not conjugated: after
//       the swap they would place the digit of the atom whose content moved,
//       which the chain checker cannot tell from the step alone.
//   D17 Peel. A (Reduced, Replicate) atom offers a second variant besides the
//       flat all-reduce (D8): reduce-scatter the atom against its own mesh
//       coordinate (a SelfScatter unit, the same footprint as an ordinary
//       reduce-scatter of extent n, D3) and, once every other unit that
//       benefits from the shrunk payload has run, an all-gather (a Gather
//       unit depending on the scatter, D12) that restores full replication.
//       No tile atom is involved, unlike a real reduce-scatter row: every
//       tile digit is already spent on some other role by atomization, so
//       none has capacity to spare the way a conjugation's borrowed atom does
//       (D16); the atom's own coordinate plays that role instead, and the
//       chain checker tracks it as a payload divisor rather than a digit,
//       since no digit the collective's map names is involved. Between the
//       two steps the shared payload (D3, D6) is smaller, so the DP may
//       schedule other units' cheaper-at-smaller-payload work in the gap;
//       a hierarchical multi-axis all-reduce is exactly this ordering.
//       Offered only when the atom's extent divides the element count, and
//       its scatter only while the current element count still divides by
//       the extent (D3). The peel's divisor is backed by no digit, so after
//       it a later step's extent may no longer divide either. An order that
//       reaches such a step is a dead end the search discards as infeasible;
//       the flat all-reduce variant has no such divisor, so a plan always
//       exists.
//   D18 Pieces. The atoms of an indivisible piece (NormalizedCollective::
//       pieces) relate several digits as a whole, so they are planned
//       together: the atoms of one piece are one component (joined with
//       whatever their mesh partners join them to), half-split (D11) with
//       fuse, path closure and conjugation off. A mesh atom whose input digit
//       is in a piece gathers it; a mesh atom whose output digit is in a piece
//       slices it, after its own first half (D12) and the gathers of every
//       mesh atom on the piece's input side, so that the whole input side is
//       local by then. Between the two, the device relabels the piece: once
//       every input digit of the piece is local, their row-major product is
//       reread as the piece's output digits (a reshape, plus a transpose when
//       the input digits are not adjacent). The relabel communicates nothing
//       and is no step of the chain; the chain model (ChainDigitModel) applies
//       it implicitly and reports it so the lowering can emit it. Gathers and
//       slices are priced as any other (D3, D6), so a piece costs one gather
//       per input-side mesh atom; a mesh-only piece is gathered and sliced
//       like any other piece.

// Per-unit progress of the decomposition. Two states with equal stages are
// equal for the purposes of every later decision (D3), so it is the memo key.
struct DecomposerState {
  std::vector<uint8_t> stage;
  bool operator<(const DecomposerState &other) const {
    return stage < other.stage;
  }
  bool operator==(const DecomposerState &other) const {
    return stage == other.stage;
  }
};

// One available next step and the state it leads to.
struct CandidateStep {
  PrimitiveStep step;
  DecomposerState next;
};

// Hook applied to the candidate list of every state that has more than one
// candidate, before the DP expands it. It may reorder or truncate the list but
// must keep it non-empty. A state whose only choice is a free step (D2) is
// not offered to the hook. The default (no hook) expands every candidate, which
// makes plan() the exact minimum.
using CandidateFilter =
    std::function<void(const DecomposerState &, std::vector<CandidateStep> &)>;

// Bounds the search with a heuristic step orderer and state limit. Every field
// defaults to kUnlimited, so a caller can bound just one axis. An unset
// PlanOptions::budget runs the exact search with none of these mechanisms,
// which differs from a budget with every field unlimited: that one still
// applies the size-tier restriction and symmetry dedupe (see kOrder).
struct PlanBudget {
  static constexpr size_t kUnlimited = std::numeric_limits<size_t>::max();

  // How many candidate steps each decomposer state with more than one keeps,
  // after the orderer has:
  //   - restricted them to the lowest nonempty size-class tier (shrink,
  //     neutral, expand), keeping the higher-tier steps whose order the tiers
  //     do not settle: a grouped step that a lowest-tier step takes a member
  //     from, and a step that makes a waiting unit ready;
  //   - ranked the survivors by the Smith's-rule soft score, with a grouped
  //     step ahead of the steps it replaces by the time (mostly launches) it
  //     saves over them.
  // kOrder = 1 is the narrowest DP (values below 1 act as 1). kOrder =
  // kUnlimited still applies the tier restriction, which is never optional once
  // a budget is supplied, but otherwise keeps every candidate; that reproduces
  // the exact DP's cost on every case the tier order is valid for.
  //
  // A finite kOrder does not take the pruned DP's chain as is. The chain is
  // built by a rollout: at each state, every candidate the orderer keeps
  // before truncation is completed by the pruned DP, and the cheapest
  // completion's step is taken. The ranking cannot weigh a group's saved
  // launches against the transfer of the route a single step opens, since
  // which wins depends on the payload; pricing the completions can. The DP's
  // own choice is always among the options, so the rollout never costs more
  // than the pruned DP alone. Even kOrder = 1 therefore looks one step ahead
  // rather than being purely greedy: its completions are single-candidate
  // DPs, but the first step is chosen among all the survivors.
  //
  // Also gates symmetry dedupe: candidates whose units are independent of
  // every other live unit (D12) and share an identical (kind, atoms)
  // footprint are interchangeable, so only one representative is kept. This
  // never changes the optimal cost but can change which of several cost-tied
  // chains plan() returns, so it only runs under a budget.
  size_t kOrder = kUnlimited;

  // For each component with more than kVariant non-baseline variants (D13;
  // the baseline, index 0, is always kept), rank the rest by an O(1) gain
  // estimate and keep only the top kVariant. kVariant = kUnlimited leaves
  // the kMaxVariantCombinations prefix cap in buildComponents as the only
  // limit.
  size_t kVariant = kUnlimited;

  // Fail plan() (nullopt + a reason) once ChainSearch::solve() has expanded
  // more than this many distinct DP states, instead of continuing to search
  // exactly. With a finite kOrder the limit applies to the rollout and, when
  // the rollout exceeds it, again to the pruned DP that replaces it, so a
  // variant combination can expand up to twice this many states. kMaxLiveUnits
  // (a static precheck on unit count) still applies unconditionally as the
  // coarser fallback.
  size_t maxStates = kUnlimited;
};

struct PlanOptions {
  CandidateFilter filter;
  // Offer the variants that beat the half-split for mesh-coupled components
  // (D14 to D16). Off, mesh-coupled components are only half-split with plain
  // gathers and slices, which lets tests pin the baseline.
  bool relayVariants = true;
  // Offer the peel (D17) alongside the flat all-reduce for a (Reduced,
  // Replicate) atom. Off, such an atom is only ever a flat all-reduce, which
  // lets tests pin that baseline.
  bool peelVariants = true;
  // Offer steps that advance several units of one kind on one physical axis
  // at once (D1, D8), besides the single-unit steps. Off, plan() returns the
  // chains of single-atom steps. Pricing and lowering must plan with the same
  // options so that the lowered chain is the priced one.
  bool groupedSteps = true;
  // Unset (default): plan() runs the exact search. Set: the search is bounded
  // by the heuristic step orderer and limits in PlanBudget.
  std::optional<PlanBudget> budget;
};

// Most combinations of component variants (see D13) plan() searches.
constexpr size_t kMaxVariantCombinations = 64;

// The most units of work (see D7) plan() accepts. The memoized state space
// grows up to 3^units, so a collective near this limit can take very long to
// search exactly. TODO: replace with a state budget once the heuristic step
// orderer bounds the branching.
constexpr size_t kMaxLiveUnits = 20;

// The chain realizing `collective` with the least summed isolated duration
// (D6), in execution order. An empty chain means the collective moves nothing
// between devices. Returns nullopt and sets `failureReason` for
// collectives outside the supported rows. Debug builds assert that the chain
// passes verifyChainRealizesCollective.
std::optional<std::vector<PrimitiveStep>>
plan(const NormalizedCollective &collective, const MeshCostParams &params,
     std::string &failureReason, const PlanOptions &options = {});

// Symbolically executes `chain` and checks that it realizes `collective`,
// independently of how plan() searched.
//
// The model tracks where each data digit lives. Digits are the input mesh
// atoms whose data varies along them (roles Tile, Mesh and Piece), the input
// tile atoms, and a fresh digit for each output atom of an indivisible piece.
// A digit is either held on a mesh atom (its coordinate selects which
// piece a device has) or local to the tile. Gathers move a digit from a mesh
// atom into the tile, slices move a required tile digit onto a free mesh atom,
// an all-to-all does both on one atom, and a permute moves the contents of
// atoms: either the collective's own permutation cycles and paths (a path
// closes into a cycle through its empty end atom), or a swap of two atoms that
// runs a step on another atom instead (D16). The digit a slice or all-to-all
// places on atom `a` is the one the collective's output role for `a`
// requires: an input tile digit, or, for a Mesh(m) role, the digit that
// started on input atom m, which must already be local (a gather of m moved
// it there). A gather of an atom whose input role is Mesh releases that
// atom's own digit the same way as for a Tile role.
//
// A piece (D18) relates its input digits to its output digits as a whole. The
// model relabels a piece, replacing its input digits in the tile by its output
// digits, once every input digit is local, whether from the start or after the
// gathers of its Piece-role mesh atoms. A slice or all-to-all may then place a
// piece's output digit on an atom, and a gather of that atom returns it.
//
// A reduced input atom carries no digit; its digit is summed away by exactly
// one all-reduce (the atom then holds replicated data, and a slice may follow)
// or reduce-scatter (the atom then holds the tile digit its output role
// requires). A reduction step on an atom that is not reduced, or that was
// already reduced, fails, as does a chain that leaves a reduced atom
// unreduced or a collective whose reduction body is not a recognized kind.
//
// A reduce-scatter whose atom needs no output tile digit (a (Reduced,
// Replicate) atom's peel, D17) instead marks the atom self-scattered: it
// holds a shard keyed by its own coordinate, belonging to no digit the
// collective's map names, so it is tracked as a payload divisor rather than
// with the digit machinery above. A later all-gather of that atom closes the
// peel and clears the marker instead of moving a digit into the tile; an
// ordinary gather that finds no occupant and no open peel fails, as does a
// component permute over a self-scattered atom (it is never part of a
// mesh-linked component in practice, and has no digit to shift). A swap
// carries the marker like a pending reduction. A self-scattered atom left
// open at the end of the chain fails.
//
// The chain passes if every step's preconditions hold, each step's payloads
// equal the independently recomputed tile size, and the final placement equals
// the collective's required placement (which also drops digits replicated away
// and requires the right output tile). Returns false and sets `why` otherwise.
bool verifyChainRealizesCollective(const NormalizedCollective &collective,
                                   const std::vector<PrimitiveStep> &chain,
                                   std::string &why);

// A piece relabel the chain model applied (D18): piece `piece`'s input digits
// were all local and were replaced by its output digits.
struct PieceRelabel {
  size_t piece;
  // Position in the model's local() of each input digit of the piece, in the
  // piece's lhs order, just before the relabel. The output digits take the
  // lowest of these positions, in rhs order. When the positions are not
  // consecutive and increasing, realizing the relabel needs a transpose that
  // makes them so before the reshape.
  std::vector<size_t> lhsPositions;
  // The output digits, in the piece's rhs order. A digit's extent is fixed, so
  // ChainDigitModel::extent gives them whenever they are needed.
  std::vector<int> rhsDigits;
};

// The symbolic model behind verifyChainRealizesCollective, applied one step at
// a time. The collective lowering shares it to view a chain's tensor with one
// dimension per local digit.
//
// Digits are indexed mesh atoms first, then tile atoms in
// NormalizedCollective::tileAtoms order, then one fresh digit per atom on the
// output side of each piece (D18), piece by piece in rhs order; a piece's
// output digits exist only once it is relabeled. The local digits are an
// ordered list, major-first in the row-major order of the per-device payload:
//   - initially the input tile atoms, in (dim, atom) order;
//   - a slice, reduce-scatter or all-to-all removes the digit it places
//     (digitsToPlace) wherever it sits;
//   - a gather or all-to-all inserts the digits it gathers (digitsToGather) at
//     insertPosition;
//   - an all-reduce, a permute and both halves of a peel (D17) leave the list
//     unchanged;
//   - a piece whose input digits have all become local is relabeled at once:
//     they are removed and its output digits inserted at the lowest position
//     they held (PieceRelabel). This happens on creation for a piece with an
//     all-local input side and otherwise right after the gather or all-to-all
//     that completes it; relabels() lists the relabels of the latest create()
//     or apply().
// outputOrder is the order the output tile needs: the sources of the output
// tile atoms in (dim, atom) order. Inserting each gathered digit after the
// local digits that precede it there means a chain whose surviving input
// digits already agree with that order ends in it, whatever order the steps
// run in. Only a device-local relabeling of input digits leaves a different
// order behind.
class ChainDigitModel {
public:
  // The model before the chain's first step. Returns nullopt and sets `why`
  // when no chain can realize `collective`: its reduction body is not a
  // recognized kind, or an output tile atom has no supported source.
  // `collective` must outlive the model.
  static std::optional<ChainDigitModel>
  create(const NormalizedCollective &collective, std::string &why);

  const std::vector<int> &local() const { return localDigits; }
  const std::vector<int> &outputOrder() const { return outputDigits; }
  // The local digits of the input tile, before any relabel: the layout of the
  // chain's input.
  const std::vector<int> &inputOrder() const { return inputDigits; }
  uint64_t extent(int digit) const { return extents[digit]; }
  // The piece relabels the latest create() or apply() performed, in order.
  const std::vector<PieceRelabel> &relabels() const { return lastRelabels; }

  // Whether `digit` is an input digit of a piece that has not been relabeled.
  // Such a digit is only a part of its piece's row-major index until the
  // relabel, so it cannot be split.
  bool isPendingPieceInput(int digit) const;
  // Position of the local digit `digit` in local().
  size_t dimensionOf(int digit) const;
  // Where a gathered `digit` joins local(). A digit on a piece's input side
  // goes next to the closest local digit of the same piece, keeping the
  // piece's lhs order, or minor-most when none of them is local. Any other
  // digit goes after the last local digit that precedes it in outputOrder, and
  // minor-most when it is outside outputOrder.
  size_t insertPosition(int digit) const;
  // The digits a slice, all-to-all or reduce-scatter moves out of the tile
  // onto the step's atoms, one per atom in the step's atom order; empty for
  // every other step, and for a peel's reduce-scatter. A digit depends only on
  // its atom's output role.
  std::vector<int> digitsToPlace(const PrimitiveStep &step) const;
  // The digits a gather or all-to-all brings into the tile, one per atom in
  // the step's atom order: the one each atom holds now. Empty for every other
  // step, and for a gather that closes a peel.
  std::vector<int> digitsToGather(const PrimitiveStep &step) const;

  // Checks `step`'s preconditions and payloads and advances the model. A step
  // over several atoms (D1, D8) places only digits that were local before it
  // and moves its payload once. On failure returns false, sets `why`, and
  // leaves the model unusable.
  bool apply(const PrimitiveStep &step, std::string &why);
  // Checks the state after the last step against the collective's required
  // placement. The local digits are compared as a set: their order is the
  // lowering's to fix with one transpose.
  bool checkFinal(std::string &why) const;

private:
  explicit ChainDigitModel(const NormalizedCollective &collective)
      : collective(&collective) {}

  bool setup(std::string &why);
  int meshDigit(const AtomLabel &label) const;
  size_t meshIndex(const AtomLabel &label) const;
  int inTileDigit(const AtomLabel &label) const;
  std::optional<size_t> findTileAtom(const AtomLabel &label,
                                     bool isInput) const;
  const TileAtom &outTileAtom(const AtomLabel &label) const;
  std::optional<PiecePlace> gatheredPiecePlace(int digit) const;
  int digitOfOutRole(const MeshAtomRole &role) const;
  bool findMeshAtom(const StepAtom &atom, size_t &index,
                    std::string &why) const;
  std::vector<size_t> stepMeshAtoms(const PrimitiveStep &step) const;
  bool isLocal(int digit) const;
  int64_t localPayload() const;
  void gatherIntoTile(int digit);
  void relabelIfComplete(size_t k);
  bool applySemantics(const PrimitiveStep &step, std::string &why);
  bool checkGroupedStep(PrimitiveKind kind,
                        const std::vector<size_t> &meshAtoms,
                        std::string &why) const;
  bool applyToAtom(PrimitiveKind kind, size_t x, std::string &why);
  bool consumeReduction(size_t x, std::string &why);
  bool place(size_t x, int digit, std::string &why);
  bool applyPermute(const PrimitiveStep &step, std::string &why);
  bool applyComponentPermute(const std::set<size_t> &inStep, std::string &why);
  bool applySwap(const std::set<size_t> &inStep, std::string &why);

  static constexpr int kNone = -1;

  const NormalizedCollective *collective;
  std::vector<uint64_t> extents;
  // The digit each mesh atom holds now, and the one it must hold at the end.
  std::vector<int> occupant, requiredOccupant;
  // Reduced input atoms whose digit has not been summed away yet.
  std::vector<bool> reductionPending;
  // Mesh atoms currently holding a peel's scattered shard (D17), keyed by
  // their own coordinate rather than a digit in `occupant` or `localDigits`.
  std::vector<bool> selfScattered;
  std::vector<int> localDigits, outputDigits, inputDigits;
  // Per piece (D18): the digits of its input side in lhs order, the fresh
  // digits of its output side in rhs order, and whether it has been relabeled.
  std::vector<std::vector<int>> pieceInDigits, pieceOutDigits;
  std::vector<bool> relabeled;
  std::vector<PieceRelabel> lastRelabels;
  int64_t elementBytes = 1;
  int64_t expectedFinalPayload = 0;
};

// Which atom of a permute step over `atoms` each atom takes its digit from,
// as positions in `atoms`: a swap of two atoms (D16) trades them; a
// component's cycle or path closure (D5, D15) is read from the collective's
// mesh roles, an atom with an output role Mesh(m) taking m's digit and a
// path's start taking its end's. The step's atoms alone don't carry this.
std::vector<size_t> permuteSources(const NormalizedCollective &collective,
                                   ArrayRef<StepAtom> atoms);

// The sum of the isolated durations of `chain`, in ns.
int64_t totalDuration(ArrayRef<PrimitiveStep> chain);

// The decomposition of one distributed.Collective together with the SSA values
// it attaches to. The chain is strictly sequential, so these two ports and the
// step order are the only dependencies a whole-program scheduler needs:
//
//   inputPort   feeds the first step (the collective's input_object operand;
//               it is defined outside the chain).
//   resultPort  is produced by the last step (the Await's result; every use
//               of it depends on the last step finishing).
//
// An empty chain communicates nothing: resultPort is inputPort, up to a
// device-local relabeling of the tile's digits. The handle
// between `collective` and `await` is internal to the chain and has no
// consumers other than `await`.
struct CollectivePlan {
  DistributedCollectiveOp collective;
  DistributedAwait await;
  Value inputPort;
  Value resultPort;
  // The normal form the chain was planned from.
  NormalizedCollective normalized;
  std::vector<PrimitiveStep> chain;

  // Exact: a sum of already-integer nanosecond step durations.
  int64_t totalDuration() const;
};

// Normalizes `collective` and decomposes it. Returns nullopt and sets
// `failureReason` if it cannot be normalized (see normalizeCollective) or is
// outside the supported rows (see plan).
std::optional<CollectivePlan>
planCollective(DistributedCollectiveOp collective,
               ArrayRef<PhysicalCommAxisType> meshAxisTypes,
               const MeshCostParams &params, std::string &failureReason,
               const PlanOptions &options = {});

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_COLLECTIVE_DECOMPOSER_H
