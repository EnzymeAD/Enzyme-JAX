#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_ATOM_KEYS_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_ATOM_KEYS_H

#include "src/enzyme_ad/jax/Dialect/Distributed/CollectiveCost.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationExpander.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/UnitPlan.h"

#include <optional>
#include <string>
#include <tuple>
#include <vector>

// Canonical value keys of pricing atoms, computed from values before any IR.
//
// An atom is a non-relayout term at an assignment, with the glue of its
// kernel when it is a unit's term (UnitTerm), or a relayout between two tensor
// assignments. Its key keeps what its price reads and drops what it doesn't,
// so every member of an orbit of equally priced atoms shares one key:
// - a kernel reads its local tile, never which mesh digit holds a digit;
// - a communication reads, per link class, how many of its digits do what,
//   and its payload, never which digit of a switch axis or which of two
//   equal-link axes carries it.
//
// The keys are exact under the collective model's assumptions:
// - a switch axis connects every pair of its devices in one hop, so its
//   digits' strides don't matter (N1, CollectiveCost.h). On a ring or line
//   axis they do: a key keeps that axis's digits in mesh order and records
//   the stride of each digit it lists there;
// - steps don't contend (N3);
// - a backend prices a kernel's op kinds and shapes, never the partition-id
//   constants that decode a device's coordinates.
// Per-device contention or such a kernel price breaks them; each reduction
// therefore has a Check mode for the pricer that uses the key.
//
// Every mesh numbers its devices densely (PhysicalMeshOp's verifier), so
// distinct mesh digits decode distinct device coordinates. That two placements
// of a term's digits on different mesh digits lower to kernels of equal price
// remains an assumption: the decodes differ (`id % 4` against `(id / 4) % 4`
// on a [<4,4>, <4,1>] mesh) and the canonicalizer may fold them differently.
// atom-key=check guards it.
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
  // digit holding the same digit, or nothing, on both sides is free, and a
  // free status records whether it holds a digit.
  KeyReduction batchLabels = KeyReduction::On;
  // Digits of one switch axis are interchangeable: a term's held role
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

// Per physical axis of a mesh, its link class and whether its digits are
// interchangeable.
struct LinkClasses {
  // Per axis, the index of the first axis with equal topology, bandwidth,
  // round latency and digit extents in a term mesh.
  SmallVector<size_t> classOf;
  // Per axis, whether it is a switch axis, whose digits a key may permute.
  SmallVector<bool> isSwitch;
};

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
// index or physical axis appears under the default options, and a stride only
// for a communicating holder on a ring or line axis.
//
// A non-null `unitTerm` is the term as its unit's plan builds its kernel, at
// the same assignment, and the key is the kernel's, glue included:
// - per side, whether the kernel's view differs from the term's, and if so
//   the kernel's view as the places of the term's own digits, which names the
//   glue's reshapes and transposes whatever the plan digits are called;
// - on a side with glue, held batch digits are listed like held role digits,
//   since the glue's tiles in the kernel's view depend on which digits are
//   held, not on the term's local shape alone.
AtomKey termAtomKey(KeyId key, const TermDigitRoles &digitRoles,
                    const TermAssignment &assignment,
                    const LinkClasses &linkClasses,
                    const AtomKeyOptions &options = {},
                    const UnitTerm *unitTerm = nullptr);

// The key of relaying a tensor of `elementType` from `from` to `to` on
// `termMesh`; the two tensors have the same dims. Per mesh digit, a status:
// free when it holds the same digit, or nothing, on both sides, else what
// `from` and `to` hold there, each a digit named by first appearance with its
// extent, or nothing. A free status records whether it holds a digit, since a
// mesh digit holding nothing can carry a slower axis's gather (see the
// conjugation in CollectiveDecomposer.h); which digit it holds stays out of the
// key. A digit that only gains a holding is a free slice by itself but keeps
// its status: where the slices fall decides the payload of the other steps. The
// statuses are grouped by link class and ordered canonically within it, so
// permuting one switch axis's digits, or two axes of one class,
// leaves the key alone. The form also holds the element type and whether each
// side has its natural local order, but not the tensor's other digits: the
// decomposer reads mesh atoms and the payload, and a tile atom paired only with
// tile atoms is free. The size is the payload, `from`'s local tile in bytes, so
// relayouts of one pattern on tensors of different shapes share a form.
AtomKey relayoutAtomKey(const TensorAssignment &from,
                        const TensorAssignment &to, const TermMesh &termMesh,
                        Type elementType, const LinkClasses &linkClasses,
                        const AtomKeyOptions &options = {});

// Whether relayoutAtomKey can key a relayout from `from` to `to`: only when
// both sides have one factoring, since the key names a digit by its place. The
// relayout kind also relays between two factorings of a dimension, as a nested
// fft split's 3*2 against 2*3, where one place names different digits on the
// two sides.
bool hasRelayoutAtomKey(const TensorAssignment &from,
                        const TensorAssignment &to);

// An exact key of relaying a tensor of `elementType` from `from` to `to` on
// `termMesh`, for a relayout without an atom key: the element type, each mesh
// digit, and each side's dims, holdings and local order by position, nothing
// relabelled. Relayouts on one mesh with equal keys are the same relayout; the
// mesh's symbol isn't part of the key.
std::vector<int64_t> exactRelayoutKey(const TensorAssignment &from,
                                      const TensorAssignment &to,
                                      const TermMesh &termMesh,
                                      Type elementType);

// One mask digit of a unit: the mesh digit it is, and the positions the
// contract's input and output hold on it, if any.
struct MaskDigitCell {
  size_t meshDigit;
  std::optional<int64_t> input, output;
};

// A unit's mask at its contract, up to swaps of digits of one switch axis and
// of equal-link axes.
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
// included) on `termMesh`, with mask digits `cells`. Per physical axis, its
// digits of extent 2 or more each give a record: a mask digit its two
// positions, any other digit a mark that it holds none. Records are sorted
// within a switch axis and axes within a link class, as in relayoutAtomKey.
MaskKey maskKey(StringRef operatorShape, const TermMesh &termMesh,
                ArrayRef<MaskDigitCell> cells, const LinkClasses &linkClasses,
                const AtomKeyOptions &options = {});

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_ATOM_KEYS_H
