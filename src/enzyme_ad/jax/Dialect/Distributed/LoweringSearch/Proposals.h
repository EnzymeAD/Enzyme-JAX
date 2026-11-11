#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERINGSEARCH_PROPOSALS_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERINGSEARCH_PROPOSALS_H

#include "src/enzyme_ad/jax/Dialect/Distributed/CollectiveCost.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/CollectiveMemo.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Charges.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/ExploreKey.h"

#include <map>
#include <optional>

namespace mlir::enzyme::distributed {

// The candidates an explore key tries: an application of the key (a rule step)
// together with the layouts of the mesh digits around one of its relayouts.
//
// A rule step is a chain of occurrences, and a relayout in it is the only place
// where the layout can change on the way, so the layout the relayout produces
// (its output side, which is decided) and the layout it is applied to (its
// input side, which follows from the key's input) split the chain into the
// stages that become child keys.
//
// Layouts here are over an application's slots. A relayout's tensors hold
// the step's internal digits, which no key axis names, so the key's sub-digits
// cannot describe them.

// A star piece of an application: one prime piece of the operator's index
// space, followed through the step. Each side of the key names it by the
// sub-digit it holds on that side, when that sub-digit is on an axis of the
// side. Digits of one star that don't agree in extent are never paired, so a
// slot's members always share its extent.
struct Slot {
  uint64_t extent;
  std::optional<SubDigit> input, output;
  // The index of the application's class the slot is in.
  size_t classIndex;
  // The star's leader among the step's digits (see pairedDigitStars).
  unsigned leader;
  // The piece's index within the digits of the star that carry it. With the
  // leader, this finds the slot's digit on any tensor of the step.
  size_t piece;

  StarPiece star() const { return {leader, piece}; }
};

struct ApplicationSlots {
  SmallVector<Slot> slots;
};

// The slots of `application`, input members first. A slot belongs to the class
// that holds its members.
ApplicationSlots slotsOf(BottomUpExpander &expander,
                         const Application &application);

// Per mesh digit of an explore key, the slot it holds or none.
using SlotLayout = SmallVector<std::optional<unsigned>>;

// The layouts on either side of one relayout of an application.
struct BreakPair {
  // The relayout's occurrence index in the application's step.
  unsigned relayout;
  SlotLayout in, out;
};

// The relayout of one application a proposal is made for.
//
// `input` is the relayout's input side, which is derived: a mesh digit that
// holds a sub-digit at the key's input holds the star of that sub-digit at the
// relayout's input, whether the stage before it carries the star or the stage
// delivers it there. A mesh digit whose star is not on the relayout's tensors
// (not even as batch) holds nothing there.
//
// `outputEnd` is the slot of each mesh digit's sub-digit at the key's output.
struct BreakSite {
  const ExploreKey &key;
  const StageEvents &events;
  const Application &application;
  const ApplicationSlots &slots;
  unsigned relayout;
  SlotLayout input, outputEnd;

  // The fewest events a mesh digit needs through the application's own stages
  // (StageEvents), or kImpossible when a stage cannot carry it.
  //   - `toBreak`: the stages before the relayout, from the digit's sub-digit
  //     at the key's input to the slot it holds at the relayout's input
  //     (`input` is derived, so this does not depend on the layout proposed).
  //   - `fromBreak`: the stages after it, from the slot the digit holds at the
  //     relayout's output (nullopt for none) to its sub-digit at the key's
  //     output.
  unsigned toBreak(size_t meshDigit) const;
  unsigned fromBreak(size_t meshDigit, std::optional<unsigned> slot) const;
};

// The slots a relayout's output side may hold, ascending.
using SlotMask = SmallVector<unsigned>;

// Which slots may be held at a relayout's output: a list of masks, with no
// repeats.
class MaskProposal {
public:
  virtual ~MaskProposal() = default;
  virtual StringRef name() const = 0;
  virtual SmallVector<SlotMask> propose(const BreakSite &site) const = 0;
};

// Where the mesh digits go in a mask: one slot of the mask at most per mesh
// digit, of the digit's extent, or none.
class PlacementPolicy {
public:
  virtual ~PlacementPolicy() = default;
  virtual StringRef name() const = 0;
  virtual SlotLayout place(const BreakSite &site,
                           const SlotMask &mask) const = 0;
};

const MaskProposal *lookupMaskProposal(StringRef name);
SmallVector<StringRef> maskProposalNames();
const PlacementPolicy *lookupPlacementPolicy(StringRef name);
SmallVector<StringRef> placementPolicyNames();

// The total, over the mesh digits, of the fewest events each one needs through
// the application's stages around the relayout: from its sub-digit at the
// key's input to its slot at the relayout's input, and from its slot at the
// relayout's output to its sub-digit at the key's output. Nullopt when some
// digit has no such event.
//
// This is the whole count, not the part beyond the key's own ends. Each
// stage's events come from the application's own stage matrices, so a digit
// that holds no slot costs what the stages charge for dropping it, and is
// impossible where they cannot.
std::optional<unsigned> excessOf(const BreakSite &site, const SlotLayout &out);

// One candidate of a key.
struct Candidate {
  StepRef step;
  BreakPair breakPair;
  unsigned excess;
};

// What a key's proposals are decided from.
struct ProposalOptions {
  // How many of the key's applications, in the charges' order, are expanded.
  unsigned applications = 3;
  // How many of the ranked survivors are chosen.
  unsigned layouts = 2;
  // The price of one unit of communication in the charge frontiers that order
  // the applications.
  Cost linkPrice = 2.0;
  // The charge frontiers that order the applications: their depth, policy and
  // size.
  ChargeDepth depth = ChargeDepth::Recursive;
  const FrontierPolicy *frontierPolicy = nullptr;
  unsigned frontierSize = 8;
  const MaskProposal *masks = nullptr;
  const PlacementPolicy *placement = nullptr;
};

// The collective that takes a relayout's input layout to its output layout, in
// the form the collective memo prices.
struct RelayoutCollective {
  Mask mask;
  // The explore key's mesh digit of each digit of `mask`.
  SmallVector<size_t> meshDigits;
  // The per-device bytes of the input tile.
  int64_t payloadBytes;
};

// The collective of the relayout that `pair` describes in the step `step`,
// over the mesh digits of extents `meshExtents`. A slot is one piece of the
// data that moves: the mesh digit holding it at the input (or the input tile,
// when none does) sends it to the mesh digit holding it at the output (or the
// output tile).
RelayoutCollective relayoutCollectiveOf(BottomUpExpander &expander,
                                        StepRef step,
                                        const ApplicationSlots &slots,
                                        ArrayRef<uint64_t> meshExtents,
                                        const BreakPair &pair);

// The target a relayout's price is taken at.
struct SurrogateTarget {
  CollectiveMemo &memo;
  const MeshCostParams &params;
  // The physical axes of the mesh, which samples() binds the key's mesh digits
  // to.
  ArrayRef<PhysicalCommAxisType> axes;
};

// The price in ns of `mask` with its digit `i` on the physical axis
// `binding[meshDigits[i]]`, where `binding` is indexed by the explore key's
// mesh digits; infinite when it cannot be planned.
double priceCollective(const SurrogateTarget &target, const Mask &mask,
                       ArrayRef<size_t> meshDigits, int64_t payloadBytes,
                       ArrayRef<size_t> binding);

struct Proposals {
  // The key's applications, charge order, with their estimates; the first
  // `applications` of them are expanded.
  SmallVector<std::pair<StepRef, ChargeEstimate>> applications;
  // The slots of each expanded application, by step index.
  std::map<unsigned, ApplicationSlots> slots;
  // Candidates of the expanded applications, once each.
  SmallVector<Candidate> pool;
  // The least excess over the pool; unset when it is empty.
  std::optional<unsigned> minimumExcess;
  struct Scored {
    Candidate candidate;
    // The mean over the key's samples of what the relayout costs, in ns;
    // infinite when a sample cannot be planned.
    double surrogate;
  };
  // The candidates at the least excess, ranked by `surrogate`.
  SmallVector<Scored> survivors;
  // The first `layouts` survivors.
  SmallVector<Scored> chosen;
};

// The candidates of `key`, which must be canonical. They are built in order:
//   - applications, ordered by charge at the key's held sub-digits;
//   - for each relayout of the expanded applications, the masks and placements
//     that make the pool, deduplicated;
//   - the survivors: the pool's candidates at the least excess, ranked by the
//     relayout's price at the key's samples.
// The charge frontiers are priced by `pricer`, which must be the same for every
// call.
Proposals proposeBreaks(DerivationCache::Access &derivation,
                        MLIRContext *context, const ExploreKey &key,
                        const ProposalOptions &options, const Pricer &pricer,
                        const SurrogateTarget &target);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERINGSEARCH_PROPOSALS_H
