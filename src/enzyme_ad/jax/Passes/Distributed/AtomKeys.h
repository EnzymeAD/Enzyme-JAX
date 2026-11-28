#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_ATOM_KEYS_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_ATOM_KEYS_H

#include "src/enzyme_ad/jax/Dialect/Distributed/CollectiveCost.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationExpander.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"

#include <map>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <vector>

// Canonical value keys of pricing atoms, computed from values before any IR.
//
// An atom is a non-relayout term at an assignment, or a relayout between two
// tensor assignments. Its key keeps what its price reads and drops what it
// doesn't, so every member of an orbit of equally priced atoms shares one key:
// - a kernel reads its local tile, never which mesh digit holds a digit;
// - a communication reads, per link class, how many of its digits do what,
//   and its payload, never which digit of an axis or which of two equal-link
//   axes carries it.
//
// The keys are exact under the collective model's assumptions: every axis is
// fully connected so strides don't matter (N1, CollectiveCost.h), steps don't
// contend (N3), and a backend prices a kernel's op kinds and shapes, never the
// partition-id constants that decode a device's coordinates. A ring or torus
// model, per-device contention or such a kernel price breaks them; each
// reduction therefore has a Check mode for the pricer that uses the key.
//
// Every mesh numbers its devices densely (PhysicalMeshOp's verifier), so
// distinct mesh digits decode distinct device coordinates. That two placements
// of a term's digits on different mesh digits lower to kernels of equal price
// remains an assumption: the decodes differ (`id % 4` against `(id / 4) % 4`
// on a [<4,4>, <4,1>] mesh) and the canonicalizer may fold them differently.
// atom-key=check and path-term-key=check guard it.
namespace mlir::enzyme::distributed::lns {

// How one reduction of a key is applied.
enum class KeyReduction {
  // The positional content stays in the key.
  Off,
  // The reduction is applied.
  On,
  // As On for the key; the pricer reading it also prices by the positional
  // key and compares the two.
  Check,
};

// `atom-key` option values: "on", "off" and "check". Returns nullopt for any
// other text.
std::optional<KeyReduction> parseKeyReduction(StringRef text);

// The reductions a key applies. Each is On by default.
struct AtomKeyOptions {
  // Term keys: held batch digits contribute only through the local shape.
  // Relayout keys: tensor digits are named by first appearance, and a mesh
  // digit holding the same digit, or nothing, on both sides folds into one
  // free status.
  KeyReduction batchLabels = KeyReduction::On;
  // Digits of one physical axis are interchangeable: a term's held role
  // digits name no mesh digit, and a relayout's and a mask's records are
  // sorted within their axis.
  KeyReduction sameAxis = KeyReduction::On;
  // Physical axes of one link class are interchangeable, and a term's
  // communicating digit names its holder's link class rather than its axis.
  KeyReduction linkClass = KeyReduction::On;
  // A relayout's payload is its key's size alone; Off puts it in the form too.
  KeyReduction payloadParameter = KeyReduction::On;

  // Every reduction Off: keys by position.
  static AtomKeyOptions positional() {
    return {KeyReduction::Off, KeyReduction::Off, KeyReduction::Off,
            KeyReduction::Off};
  }
};

// An atom's key: a form, and the payload in bytes it moves (0 for terms,
// which have no payload parameter). Integers only, so keys compare and hash by
// value; a KeyId and an element type enter by their interned identity, which
// holds within one context.
struct AtomKey {
  std::vector<int64_t> form;
  int64_t size = 0;

  bool operator<(const AtomKey &other) const {
    return std::tie(form, size) < std::tie(other.form, other.size);
  }
  bool operator==(const AtomKey &other) const {
    return form == other.form && size == other.size;
  }
};

// Per physical axis of a mesh, its link class: the index of the first axis
// with equal bandwidth, round latency and digit extents in a term mesh.
using LinkClasses = SmallVector<size_t>;

// The link classes of `mesh`'s physical axes at `params`, which has one entry
// per physical axis. Axes carrying no digit of `mesh` have an empty digit list.
LinkClasses linkClassesOf(const MeshCostParams &params, const TermMesh &mesh);

// What a digit of a term's tensor is to the term's kind.
enum class DigitRole : uint8_t {
  // A digit of a batch dimension, or of a role dimension's pure-batch axis.
  Batch,
  // A digit of an operator axis whose sharding type is Free or Localize.
  Role,
  // A digit overlapping an operator axis whose sharding type is Reduce or
  // Communicate: holding it communicates over its mesh digit.
  CommunicatingRole,
};

// Per tensor position (inputs, then outputs), per dimension, per digit.
using TermDigitRoles = SmallVector<SmallVector<SmallVector<DigitRole>>>;

// Where a digit of a term's tensor lies among the term's operator axes.
struct DigitOnAxes {
  // Whether the digit's dimension is past the roles' own: a batch dimension,
  // on no operator axis.
  bool inBatchDimension = false;
  // The operator axes whose index ranges the digit's own overlaps within its
  // dimension, major-first.
  SmallVector<int64_t> axes;
  // When the digit lies inside one operator axis and nests in it (its stride
  // in the dimension is a multiple of the axis's): its stride within it.
  std::optional<uint64_t> strideInAxis;
};

// Per dimension and digit of `tensor` (the tensor at `position` among the
// inputs or outputs of a term with `roles`), where the digit lies among the
// operator axes. A digit and an operator axis are ranges of the dimension's
// index space, and the digit lies on the axes whose ranges its own overlaps.
SmallVector<SmallVector<DigitOnAxes>>
digitAxesOf(OperatorAxesAttr roles, bool isOutput, int64_t position,
            const TensorAssignment &tensor);

// The digit roles of `assignment`, a term's assignment whose tensors lay out
// `roles`' dimensions first, any further dimension being a batch dimension.
// `shardingTypes` has one entry per operator axis of `roles` (shardingTypesOf),
// and `batchAxes` lists the operator axes that are pure batch. A digit lies on
// the operator axes whose index ranges its own overlaps within its dimension;
// it communicates when one of them does, and is batch when all are batch.
TermDigitRoles termDigitRoles(OperatorAxesAttr roles,
                              ArrayRef<AxisShardingType> shardingTypes,
                              ArrayRef<int64_t> batchAxes,
                              const TermAssignment &assignment);

// termDigitRoles of `term`'s own roles at `assignment`: `entry`'s sharding
// types (shardingTypesOf), with the axes its peelBatch peels as batch, so a
// term whose roles spell out its batch dimensions keys them as batch.
TermDigitRoles termDigitRolesOf(const GrammarKindEntry &entry,
                                GrammarTermOp term,
                                const TermAssignment &assignment);

// The key of the non-relayout term of `key` at `assignment`, whose digits have
// `digitRoles`. Its form holds:
// - the KeyId (kind, parameters, roles and element types, batch peeled);
// - per tensor position, its dims' digit extents, its local shape in local
//   order, and whether that order is the natural one (the order itself when
//   it isn't);
// - per held role digit, in (tensor position, dimension, digit) order: its
//   place, its extent and its holder's first-appearance label among the held
//   role digits, which tells which digits share a holder and nothing about
//   which mesh digit it is;
// - for the communicating digits, their holders' positions in a canonical
//   order of those holders by link class, then axis, as relayoutAtomKey
//   orders mesh digits: it keeps which holders share a physical axis, since
//   collectives over one axis group into one step, and their link classes.
// Held batch digits contribute nothing beyond the local shape. No mesh digit
// index, stride or physical axis appears under the default options.
AtomKey termAtomKey(KeyId key, const TermDigitRoles &digitRoles,
                    const TermAssignment &assignment,
                    const LinkClasses &linkClasses,
                    const AtomKeyOptions &options = {});

// The key of relaying a tensor of `elementType` from `from` to `to` on
// `termMesh`; the two tensors have the same dims. Per mesh digit, a status:
// free when it holds the same digit, or nothing, on both sides, else what
// `from` and `to` hold there, each a digit named by first appearance with its
// extent, or nothing. A digit that only gains a holding is a free slice by
// itself but keeps its status: where the slices fall decides the payload of the
// other steps. The statuses are grouped by link class and ordered canonically
// within it, so permuting one axis's digits, or two axes of one class, leaves
// the key alone. The form also holds the element type and whether each side has
// its natural local order, but not the tensor's other digits: the decomposer
// reads mesh atoms and the payload, and a tile atom paired only with tile atoms
// is free. The size is the payload, `from`'s local tile in bytes, so relayouts
// of one pattern on tensors of different shapes share a form.
AtomKey relayoutAtomKey(const TensorAssignment &from,
                        const TensorAssignment &to, const TermMesh &termMesh,
                        Type elementType, const LinkClasses &linkClasses,
                        const AtomKeyOptions &options = {});

// One mask digit of a unit: the mesh digit it is, and the positions the
// contract's input and output hold on it, if any.
struct MaskDigitCell {
  size_t meshDigit;
  std::optional<int64_t> input, output;
};

// A mesh digit outside a unit's mask that holds a batch digit, the same on
// both ends, at `place` of the contract's input.
struct FrozenBatchDigit {
  size_t meshDigit;
  DigitPlace place;
};

// A unit's mask at its contract, up to swaps of same-axis digits and of
// equal-link axes.
struct MaskKey {
  std::string operatorShape;
  std::vector<int64_t> cells;
  // Per canonical slot, the index into the asking unit's mask digits it
  // holds: the slots are the mask digits in the key's order.
  SmallVector<size_t> slotOf;

  bool operator<(const MaskKey &other) const {
    return std::tie(operatorShape, cells) <
           std::tie(other.operatorShape, other.cells);
  }
};

// The key of a unit whose operator is `operatorShape` (batch extents
// included) on `termMesh`, with mask digits `cells` and frozen batch `batch`.
// Per physical axis, its digits of extent 2 or more each give a record: a
// mask digit its two positions, a batch digit its place. Records are sorted
// within an axis and axes within a link class, as in relayoutAtomKey. Batch
// places are kept under every option: which batch digit a unit freezes
// decides its local tiles.
MaskKey maskKey(StringRef operatorShape, const TermMesh &termMesh,
                ArrayRef<MaskDigitCell> cells, ArrayRef<FrozenBatchDigit> batch,
                const LinkClasses &linkClasses,
                const AtomKeyOptions &options = {});

// What the dense path's canonical keys would merge, counted at its existing
// miss sites without changing any price, plan or cache: each set holds the
// canonical keys met, and its size against the miss count says how many
// misses a canonical key would have saved. Each key keeps the first price
// met under it, and a later miss of the key priced differently (beyond
// pricesAgree) counts as a conflict, which shows the canonical key merges
// atoms that price differently. No pricing or search decision reads the
// counters; they are only reported.
struct DenseKeyCounters {
  // Whether the miss sites count at all: computing keys costs CPU on every
  // miss, so the counters are off unless a search asks for them
  // (FrontierOptions::keyCounters).
  bool enabled = false;
  // TermPricer's positional memo misses, and per miss its termAtomKey with
  // its latency, the text keys of the kernel modules its lowering priced, and
  // its latency. A miss answered by the CostCache's term level, or under
  // TermKey::On and Check by another term with the same termAtomKey, lowers
  // nothing for the request, so its kernel texts aren't known: `kernelTexts`
  // undercounts by those. Under TermKey::On and Check a miss counts the
  // canonical key's price, so `termConflicts` stays 0 (Check fails on a
  // disagreement instead); only TermKey::Off can record conflicts.
  size_t terms = 0;
  std::map<AtomKey, double> termSignatures;
  size_t termConflicts = 0;
  std::set<std::string> kernelTexts;
  std::set<double> termLatencies;
  // PathPricing's relayout price misses over every link setting, and per
  // setting (an index into `settings`) its relayoutAtomKey's form, and form
  // with size with its price. Under RelayoutKey::On a miss's price is its
  // ChangePattern's, priced from the form of the first relayout met with the
  // pattern, so a conflict count of zero holds only as far as the pattern key
  // does (RelayoutKey::Check validates that).
  size_t relayoutPatterns = 0;
  std::set<std::pair<size_t, std::vector<int64_t>>> relayoutForms;
  std::map<std::pair<size_t, AtomKey>, double> relayoutAtoms;
  size_t relayoutConflicts = 0;
  // Per setting, the ChangePatterns of the misses, as (context, labels)
  // (RelayoutKey::On and Check only). A pattern already orders same-axis mask
  // digits canonically, so this counts the patterns priced; a unit above
  // kMaxSameAxisDigits mask digits (PathSolver.cpp) keeps positional
  // patterns, so there it counts positional ones.
  std::set<std::pair<size_t, std::vector<int64_t>>> relayoutSameAxisPatterns;
  std::vector<std::string> settings;

  // The index of the setting `paramsKey` (meshParamsKey) in `settings`.
  size_t settingIndex(const std::string &paramsKey);
  // Records a term miss priced at `latency` under `signature`.
  void termPriced(AtomKey signature, double latency);
  // Records a relayout miss at `setting` priced at `price` under `key`.
  void relayoutPriced(size_t setting, AtomKey key, double price);
};

// Sizes of a DenseKeyCounters and of a MaskFrontiers' frontier counts.
struct DenseKeyCounts {
  size_t terms = 0;
  size_t termSignatures = 0;
  size_t kernelTexts = 0;
  size_t termLatencies = 0;
  size_t relayoutPatterns = 0;
  size_t relayoutForms = 0;
  size_t relayoutAtoms = 0;
  size_t relayoutSameAxisPatterns = 0;
  size_t termConflicts = 0;
  size_t relayoutConflicts = 0;
  // Frontiers built, and the distinct maskKeys of their solving units.
  size_t frontierKeys = 0;
  size_t maskKeys = 0;
};

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_ATOM_KEYS_H
