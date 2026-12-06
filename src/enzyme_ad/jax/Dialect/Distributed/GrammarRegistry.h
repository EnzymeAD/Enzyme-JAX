#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_GRAMMAR_REGISTRY_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_GRAMMAR_REGISTRY_H

#include "CollectiveCost.h"
#include "DerivationIR.h"
#include "Dialect.h"
#include "NormalizedCollective.h"
#include "OperatorImport.h"
#include "src/enzyme_ad/jax/Utils.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/StringMap.h"

#include <deque>
#include <functional>
#include <variant>

namespace mlir::enzyme::distributed {

// How an op may be sharded along one of its operator axes in its base case,
// before any rewrite rule applies.
//
// Propagation and derivation only ask whether an axis is shardable. The
// shardable variants differ in what lowering has to do:
// - Parallel (`⊗ I`): each device computes its own block, with no
//   communication.
// - Reduce: each device computes a partial result, and a reduction collective
//   combines them.
// - Custom: shardable only through derivation, i.e. some rewrite rule.
// - CustomTerminal: the kind's lowering entry handles communication over this
//   axis, or over any combination of the op's CustomTerminal axes. Rules may
//   still rewrite the op further.
// Parallel and Reduce let lowering skip derivation altogether.
class AxisSignature {
public:
  enum class Kind { Local, Parallel, Reduce, Custom, CustomTerminal };

  static AxisSignature local() { return AxisSignature(Kind::Local); }
  static AxisSignature parallel() { return AxisSignature(Kind::Parallel); }
  static AxisSignature reduce(stablehlo::ReduceOpKind reduceKind) {
    return AxisSignature(Kind::Reduce, reduceKind);
  }
  static AxisSignature custom() { return AxisSignature(Kind::Custom); }
  static AxisSignature customTerminal() {
    return AxisSignature(Kind::CustomTerminal);
  }

  Kind getKind() const { return kind; }
  bool isLocal() const { return kind == Kind::Local; }
  bool isShardable() const { return !isLocal(); }
  // Shardable by the base case itself, without any rewrite rule.
  bool isBaseShardable() const { return isShardable() && kind != Kind::Custom; }

  // How partial results combine. Unknown for a reduction whose body doesn't
  // classify; its body then comes from the op itself at lowering time.
  stablehlo::ReduceOpKind getReduceKind() const {
    assert(kind == Kind::Reduce && "only a Reduce axis has a reduce kind");
    return reduceKind;
  }

  bool operator==(const AxisSignature &other) const {
    return kind == other.kind && reduceKind == other.reduceKind;
  }

private:
  explicit AxisSignature(Kind kind, stablehlo::ReduceOpKind reduceKind =
                                        stablehlo::ReduceOpKind::Unknown)
      : kind(kind), reduceKind(reduceKind) {}

  Kind kind;
  stablehlo::ReduceOpKind reduceKind;
};

// An op's base case: one AxisSignature per operator axis.
struct BaseSignature {
  SmallVector<AxisSignature> axes;

  bool isShardable(int64_t axis) const { return axes[axis].isShardable(); }
};

// Prints `parallel`, `local`, `reduce(add)`, `custom` or `custom-terminal`.
llvm::raw_ostream &operator<<(llvm::raw_ostream &os,
                              const AxisSignature &signature);

// Whether `kind` is in the reserved `sdy.` namespace of Shardy-described ops.
bool isShardyKind(StringRef kind);

// The kind of a relayout, the grammar's built-in term that moves digits
// between layouts without computing.
inline constexpr StringLiteral kRelayoutKind = "relayout";
inline bool isRelayout(StringRef kind) { return kind == kRelayoutKind; }

// An op described as a grammar operator, without rewriting it.
struct GrammarDescription {
  // A registered grammar kind, or for an op described through its Shardy rule,
  // `sdy.<op name>`. The `sdy.` namespace is reserved for those, so the two
  // never collide.
  StringAttr kind;
  OperatorAxesAttr axes;
  DictionaryAttr params;
  // One AxisSignature per operator axis of `axes`.
  BaseSignature signature;
};

// A description together with the operand and result types of the op it
// describes: what a key is made from at the boundary between program IR and
// derivations.
struct TypedDescription {
  GrammarDescription description;
  SmallVector<Type> operandTypes;
  SmallVector<Type> resultTypes;
};

// The utilities below produce a new description with different operator axes.
// They do not modify the described op or any IR. Anything outside the
// description that refers to its axes (per-axis analysis state, a result mapped
// back onto the op) must go through the returned axis map, and `params` must
// never name an axis by index.

// A description with its axes renumbered by first appearance: operands, then
// results, dimensions in order, digits major-first. Tensors, dimensions, digit
// order, extents, kind and params are unchanged; the signature is permuted
// with the axes. Descriptions that differ only in axis numbering canonicalize
// alike.
struct CanonicalizedAxes {
  GrammarDescription description;
  // perm[axis] is the canonical number of `axis`.
  SmallVector<int64_t> perm;
};
CanonicalizedAxes canonicalizeAxes(const GrammarDescription &description);

// A description with its axes split at given digit boundaries, which is how a
// factoring imposed from outside (e.g. propagation's incoming strings) reaches
// the description.
struct RefinedAxes {
  GrammarDescription description;
  // split[axis] lists the axes `axis` became, major-first. Pieces of one axis
  // are numbered consecutively, in the order of the axes they came from.
  SmallVector<SmallVector<int64_t>> split;
};
// `operandDigits` and `resultDigits` give, per tensor and dimension, the digit
// extents to split at, major-first; they must multiply to the dimension's size.
// An axis is split everywhere it occurs, at the union of the boundaries that
// fall inside it on any of its dimensions, and each piece keeps its signature.
// Fails if those boundaries don't nest within the axis: each must divide the
// next larger one and the axis's extent.
FailureOr<RefinedAxes>
refineAxes(const GrammarDescription &description,
           ArrayRef<SmallVector<SmallVector<int64_t>>> operandDigits,
           ArrayRef<SmallVector<SmallVector<int64_t>>> resultDigits);
// The same where a dimension may be given several digit lists, each a
// factoring it must be cut at (one per neighbour that settled it). The axes
// are cut at the union of their boundaries, and fail if those don't nest.
using DigitLists = SmallVector<SmallVector<int64_t>>;
FailureOr<RefinedAxes>
refineAxesByAll(const GrammarDescription &description,
                ArrayRef<SmallVector<DigitLists>> operandDigits,
                ArrayRef<SmallVector<DigitLists>> resultDigits);

// The same split given directly: `pieces[axis]` lists the extents `axis`
// becomes, major-first. A split has extents of at least 2, and an axis left
// whole is its own single extent. Fails if a list doesn't multiply to the
// axis's extent, or `pieces` doesn't cover the description's axes.
FailureOr<RefinedAxes>
refineAxesToExtents(const GrammarDescription &description,
                    ArrayRef<SmallVector<int64_t>> pieces);

// Describes ops of some pattern as a registered grammar kind, or returns
// nullopt. A recognizer leaves the description's signature empty; recognize()
// fills it in from the kind's entry.
using GrammarRecognizer =
    std::function<std::optional<GrammarDescription>(Operation *op)>;

// A rewrite rule on one grammar kind: an ordinary C++ pattern on a term of
// that kind in derivation IR, which builds the rewritten operator through a
// DerivationBuilder.
//
// A rule only enumerates its choices (e.g. Cooley-Tukey's factor pairs); it
// never picks one. The derivation engine makes one step per choice and a
// traversal decides which steps to take. No step's IR is kept: whatever needs
// it applies the rule again, so `apply` must be deterministic: the same term,
// choice and builder state give the same ops in the same order.
//
// Rules see terms of keys, whose batch is peeled. Every term a rule builds
// must be of a registered kind, and the factors a rule uses must cut each
// root at nesting boundaries. Changing a tensor's factoring takes a relayout
// term onto axes distinct from its input's, fresh ones or existing ones.
//
// Tensors a term needs held alike along a dimension must carry the same
// atoms there: the term names that dimension with a single operator axis
// on each. The rule gets there by relaying one operand onto its partner's
// atoms, or several onto common fresh atoms. Segment plans can hold only
// shared atoms alike, so distinct axes paired by position are not enough.
struct DerivationRule {
  std::string name;
  // Every admissible choice for `term`, most preferred first. Choices come
  // from the rule's own conditions and the boundaries between the term's
  // operator axes, never from the mesh. Rules only see a key's instance, so
  // these are the key's axis boundaries.
  std::function<SmallVector<Attribute>(GrammarTermOp term)> splits;
  // Builds `term` for one of its choices from its input tensors, with the
  // builder's insertion point before the term. Returns one tensor per output
  // position, holding the same digits as the term's tensor there; the caller
  // replaces and erases the term, which `apply` leaves alone.
  std::function<SmallVector<DerivationTensor>(
      DerivationBuilder &builder, GrammarTermOp term, Attribute choice)>
      apply;
  // Tie classes over the terms `apply` builds for `choice`, as indices in the
  // order `apply` builds them. Terms of one class must have equal keys; they
  // share one derivation and one joint layout. A tie only narrows the plans a
  // search proposes; it has no effect on which plans are legal. Null means no
  // ties.
  std::function<SmallVector<SmallVector<unsigned>>(GrammarTermOp term,
                                                   Attribute choice)>
      ties;
  // The decimation level of `choice`, one of splits(term). A derivation tree
  // enumerated at a stride (a power of two) keeps only the choices
  // isKeptAtStride admits, which thins a key with very many choices to a
  // spread of them. Level 0 is kept at every stride; any other level is the
  // largest stride the choice is kept at, so levels are powers of two too.
  // Null means every choice is level 0.
  std::function<unsigned(GrammarTermOp term, Attribute choice)> level;
};

// Whether a rule choice of decimation level `level` is kept at `stride`.
inline bool isKeptAtStride(unsigned level, unsigned stride) {
  return level == 0 || stride <= level;
}

// Identifies a rule within its GrammarRegistry.
using RuleId = unsigned;

// A kind's roles with its pure batch (`⊗ I`) operator axes taken out: the
// operator that remains once those axes are treated like a tensor's batch.
struct PeeledBatch {
  // The outer operator axes that are pure batch.
  SmallVector<int64_t> batchAxes;
  // The roles without the batch axes, and without the logical dimensions left
  // with no axis; the remaining axes keep their order.
  OperatorAxesAttr innerRoles;
  DictionaryAttr innerParams;
  // innerAxes[inner axis] is the outer operator axis it came from.
  SmallVector<int64_t> innerAxes;
};

// What a grammar operator does along one of its operator axes when the axis is
// held by a mesh digit. The search reads these per-axis sharding types through
// shardingTypesOf: the kind's shardingTypes hook, or deriveShardingTypes when
// it has none.
// - Free: the digit stays held with no communication.
// - Localize: the digit can't stay held through the operator, so the axis must
//   be local and a layout change is needed around the operator.
// - Reduce: the digit is held on partial results, combined by a reduction.
// - Communicate: the operator itself communicates over the digit.
struct AxisShardingType {
  enum class Kind { Free, Localize, Reduce, Communicate };

  static AxisShardingType free() { return AxisShardingType(Kind::Free); }
  static AxisShardingType localize() {
    return AxisShardingType(Kind::Localize);
  }
  static AxisShardingType reduce(stablehlo::ReduceOpKind reduceKind) {
    return AxisShardingType(Kind::Reduce, reduceKind);
  }
  static AxisShardingType communicate() {
    return AxisShardingType(Kind::Communicate);
  }

  Kind kind;
  // Meaningful for Reduce only.
  stablehlo::ReduceOpKind reduceKind;

  bool operator==(const AxisShardingType &other) const {
    return kind == other.kind && reduceKind == other.reduceKind;
  }

private:
  explicit AxisShardingType(Kind kind, stablehlo::ReduceOpKind reduceKind =
                                           stablehlo::ReduceOpKind::Unknown)
      : kind(kind), reduceKind(reduceKind) {}
};

// Prints `free`, `localize`, `reduce(add)` or `communicate`.
llvm::raw_ostream &operator<<(llvm::raw_ostream &os,
                              const AxisShardingType &shardingType);

// The default sharding types of a base signature: parallel -> Free, local ->
// Localize, reduce -> Reduce(kind), custom-terminal -> Communicate. A custom
// axis is shardable only through derivation, so it has no base-case sharding
// type and counts as Localize. A kind whose operator these defaults don't
// describe supplies its own shardingTypes hook.
SmallVector<AxisShardingType>
deriveShardingTypes(const BaseSignature &signature);

// One mesh digit of a term's assignment: a digit of a physical axis of the
// term's mesh.
struct MeshDigit {
  // Index of the physical axis in the mesh's axis order.
  size_t axis;
  // Stride of the digit within its physical axis (a device's coordinate on the
  // digit is (axis coordinate / stride) % extent).
  int64_t stride;
  int64_t extent;

  bool operator==(const MeshDigit &other) const {
    return axis == other.axis && stride == other.stride &&
           extent == other.extent;
  }
};

// A mesh digit a lowered communication op crosses, with the fraction of the
// mesh's devices whose coordinate on it changes.
struct CrossedDigit {
  MeshDigit digit;
  double share;
};

// What a StableHLO communication op that a base case emits sends, declared by
// the helper that builds it (LoweredCommunication.h). Pricing reads only this,
// never the op's device ids.
//
// The fields are the permute pattern's: a digit is crossed when a device's
// coordinate on it changes. Other patterns would give the digits a meaning of
// their own.
struct CommunicationSummary {
  // Only Permute has a helper.
  PrimitiveKind pattern;
  // Real mesh digits; a shift lists its group major first.
  SmallVector<CrossedDigit> digits;
  // Per device.
  int64_t bytesIn;
  int64_t bytesOut;
};

// The mesh a term is assigned on: a PhysicalMesh symbol and digits covering
// each of its physical axes whole, in physical axis order and major-first
// within an axis. A digit that no tensor holds is unheld everywhere (every
// tensor is replicated or reduced over it), so the digits are the same for
// every op on the mesh. A digit's physical
// axis is (symbol, axis).
struct TermMesh {
  FlatSymbolRefAttr symbol;
  SmallVector<MeshDigit> digits;
};

// Where a mesh digit sits on a tensor: digit `digit` (major-first) of
// dimension `dimension`, indexing TensorAssignment::dims.
struct DigitPlace {
  int64_t dimension;
  int64_t digit;
};

inline bool operator==(DigitPlace lhs, DigitPlace rhs) {
  return lhs.dimension == rhs.dimension && lhs.digit == rhs.digit;
}

inline bool operator!=(DigitPlace lhs, DigitPlace rhs) { return !(lhs == rhs); }

// One tensor's assignment.
struct TensorAssignment {
  // dims[dimension] = the extents of the dimension's digits, major to minor.
  // They multiply to the dimension's global size, and fix each digit's weight
  // (see getDigitWeight): 2*2*4 and 4*2*2 are different tensors.
  SmallVector<SmallVector<int64_t>> dims;
  // Per mesh digit of the term, where the tensor holds it; nullopt if the
  // tensor doesn't hold it (the tensor is replicated or reduced over it).
  SmallVector<std::optional<DigitPlace>> layout;
  // The digits a device's local tensor consists of (those no mesh digit holds),
  // as places: localOrder[local dimension] = the digits of that local
  // dimension, major to minor. A dimension whose digits are all held is an
  // empty entry, of extent 1. Every digit of `dims` appears exactly once across
  // `layout` and `localOrder`.
  SmallVector<SmallVector<DigitPlace>> localOrder;
};

// The extent of the digit at `place`.
int64_t getDigitExtent(const TensorAssignment &tensor, DigitPlace place);

// The extents of the digits at `places`, in order, as digitStrides takes them.
SmallVector<uint64_t> getDigitExtents(const TensorAssignment &tensor,
                                      ArrayRef<DigitPlace> places);

// The product of the extents of the digits of `place`'s dimension that are
// minor to it: the stride of the digit within the dimension.
int64_t getDigitWeight(const TensorAssignment &tensor, DigitPlace place);

// The weights that make buildIndexFromDigits give a tensor's index along
// `dimension`: each digit of the dimension at its weight within it, all others
// at zero. The returned function holds a reference to `tensor`, which must
// outlive it.
inline auto getDimensionWeights(const TensorAssignment &tensor,
                                int64_t dimension) {
  return [&tensor, dimension](DigitPlace place) -> int64_t {
    return place.dimension == dimension ? getDigitWeight(tensor, place) : 0;
  };
}

// The index of the mesh digit that holds the digit at `place`, or nullopt when
// the digit stays in the device's local tensor.
std::optional<size_t> getHoldingMeshDigit(const TensorAssignment &tensor,
                                          DigitPlace place);

// Whether a mesh digit holds any digit of `dimension`.
bool holdsDimension(const TensorAssignment &tensor, int64_t dimension);

// Per mesh digit, the extent and stride of the digit of `dimension` that
// `tensor` holds on it, or nullopt where it holds none of them. Two tensors
// whose holdings of a dimension compare equal give each device the same block
// of it, since a local tile keeps the unheld digits in natural order.
SmallVector<std::optional<std::pair<int64_t, int64_t>>>
getDimensionHolding(const TensorAssignment &tensor, int64_t dimension);

// The natural local order of a tensor with digits `dims` held at `layout`:
// one local dimension per logical dimension, its unheld digits in digit order.
SmallVector<SmallVector<DigitPlace>>
getNaturalLocalOrder(ArrayRef<SmallVector<int64_t>> dims,
                     ArrayRef<std::optional<DigitPlace>> layout);

// The size of a dimension with digits of the given extents: their product.
int64_t getDimensionSize(ArrayRef<int64_t> digitExtents);

// The global type of the tensor, and the type of one device's local tensor,
// with element type `elementType`. The local shape is the product of the
// extents of each local dimension's digits.
RankedTensorType getGlobalType(const TensorAssignment &tensor,
                               Type elementType);
RankedTensorType getLocalType(const TensorAssignment &tensor, Type elementType);

// An op's full assignment: the mesh digits it uses and, per tensor position
// (see OperatorAxesAttr), how each tensor is laid out on them.
struct TermAssignment {
  TermMesh mesh;
  SmallVector<TensorAssignment> inputs;
  SmallVector<TensorAssignment> outputs;
};

// The element types of `op`'s inputs and outputs, per tensor position. A
// GrammarTermOp's inputs are its tensor operands (its other operands are axes),
// and its outputs are term_outputs; their element types are on the tensor
// nodes that define them.
std::pair<SmallVector<Type>, SmallVector<Type>> getElementTypes(Operation *op);

// The physical mesh `assignment` names. parseTermAssignment resolved the
// symbol, so it is a PhysicalMesh. `programMesh` is as for resolvePhysicalMesh.
PhysicalMeshOp getAssignmentMesh(Operation *op,
                                 const TermAssignment &assignment,
                                 PhysicalMeshOp programMesh = PhysicalMeshOp());

// The mesh's physical axis types, in physical order.
SmallVector<PhysicalCommAxisType> getPhysicalAxes(PhysicalMeshOp mesh);

// Reads a TermAssignment from `attribute`, the discardable attribute a test
// harness puts on a term, validating it against the physical mesh it names.
// Emits an error on `op` and fails for anything the base-case helpers
// (getLocalType, partsByLowering) would assert on. The attribute is a
// dictionary:
//
//   {mesh = @sym,
//    digits = [array<i64: axis, stride, extent>, ...],
//    inputs = [<tensor>, ...], outputs = [<tensor>, ...]}
//   <tensor> = {dims = [array<i64: extents major to minor>, ...],
//               layout = [array<i64: dimension, digit> | array<i64>, ...],
//               local = [array<i64: dimension, digit, ...>, ...]}
//
// - `digits` list the mesh digits, each physical axis's digits major-first.
// - `layout` has one entry per mesh digit: the place that holds it, or an
//   empty array if the tensor doesn't.
// - `local` is optional and defaults to getNaturalLocalOrder; each entry is
//   one local dimension's places, flattened as (dimension, digit) pairs.
FailureOr<TermAssignment> parseTermAssignment(Operation *op,
                                              DictionaryAttr attribute);

// Prints `assignment` in the attribute format above, so parseTermAssignment
// reads back the same assignment. `local` is always written, even when it is
// the natural order.
DictionaryAttr printTermAssignment(MLIRContext *context,
                                   const TermAssignment &assignment);

// A device's coordinate on each of `digits`, as `tensor<i64>` values decoded
// from stablehlo.partition_id: (id / (idStride * stride)) % extent, where
// `physicalAxes` are the mesh's axis types in physical order.
SmallVector<Value>
decodeDeviceCoordinates(OpBuilder &builder, Location loc,
                        ArrayRef<MeshDigit> digits,
                        ArrayRef<PhysicalCommAxisType> physicalAxes);

// What a base case's `lower` builds with. A lower that emits collectives
// materialises the mesh's axis values itself, with GetPhysicalMeshAxes on
// `assignment.mesh.symbol`.
struct LoweringContext {
  OpBuilder &builder;
  Location loc;
  // Per mesh digit of the assignment, this device's coordinate on it as a
  // `tensor<i64>` scalar (see decodeDeviceCoordinates).
  SmallVector<Value> deviceCoordinates;
  // The physical mesh the assignment names. The caller supplies it because the
  // op may sit in a function with no mesh symbol in scope (a plan's
  // materialized terms).
  PhysicalMeshOp mesh;
  // Whether communication helpers (LoweredCommunication.h) build device ids.
  // Only a lowering that runs sets it; pricing lowerings leave ids out, since
  // nothing priced reads them and the table grows with the device count.
  bool emitDeviceIds = false;
};

// One priced piece of a base case's cost.
struct Part {
  // A local StableHLO operator, keyed like the cost cache: its kind, operand
  // and result shapes and element types, and the attributes that decide its
  // cost. Plain data; regions aren't recorded.
  struct Kernel {
    // The op's name.
    std::string kind;
    SmallVector<SmallVector<int64_t>> operandShapes;
    SmallVector<Type> operandElementTypes;
    SmallVector<SmallVector<int64_t>> resultShapes;
    SmallVector<Type> resultElementTypes;
    // The op's attributes (an fft's length, a dot_general's contracting
    // dimensions, an iota's dimension).
    DictionaryAttr attributes;
  };
  // A StableHLO communication op a helper emitted, priced from its summary
  // alone (LoweredCommunication.h).
  struct Communication {
    // The op's name.
    std::string kind;
    SmallVector<Type> operandTypes;
    SmallVector<Type> resultTypes;
    CommunicationSummary summary;
  };
  std::variant<Kernel, NormalizedCollective, Communication> content;
};

// One line per kernel part: its op name, operand and result types, and
// attributes, which together are everything its price depends on. A
// collective prints `part collective` with its element width, followed by its
// normal form on the lines after. A communication op prints `part
// communication` and describeCommunication's text.
std::string printPart(const Part &part);

// What a kind's `verify` checks, independent of which op carries the term.
struct GrammarVerifyInput {
  OperatorAxesAttr roles;
  DictionaryAttr params;
  // The element types of each input and output tensor position.
  ArrayRef<Type> inputElementTypes, outputElementTypes;
  // Whether each tensor also has batch dimensions beside the kind's own role
  // dimensions, each spelled as both-sided axes in the roles (TermOp). Most
  // kinds' own dimensions come first and the batch after; a rotate's batch may
  // also come before its rotated dimension. A GrammarTermOp's roles hold only
  // the kind's own dimensions, its batch being on its tensors.
  bool hasBatchDimensions;
  // Starts an error on the op that carries the term.
  function_ref<InFlightDiagnostic()> emitError;
};

// One grammar operator kind, covering both compute and communication
// operators. Its hooks name inputs and outputs by tensor position (see
// OperatorAxesAttr), whether or not a tensor is bound there.
struct GrammarKindEntry {
  std::function<BaseSignature(OperatorAxesAttr axes, DictionaryAttr params)>
      getBaseSignature;
  // Which of a term's operator axes are pure batch for this kind. Null when
  // none ever are. A peeled axis must lie on exactly the outputs that depend
  // on an input carrying it, as a term's batch does.
  std::function<PeeledBatch(OperatorAxesAttr roles, DictionaryAttr params)>
      peelBatch;
  // Kind-specific checks, run by the verifiers of GrammarTermOp and TermOp
  // after their own. Null when the kind has none. Reports errors through
  // `input.emitError`, never asserts: parsed IR reaches it. Diagnostics name
  // tensor positions with getTensorPositionName.
  std::function<LogicalResult(const GrammarVerifyInput &input)> verify;
  // Per output tensor position, the input tensor positions it depends on. Null
  // when every output depends on every input.
  // - It must over-approximate the kind's true dependence: an output's batch
  //   is exactly the batch of the inputs it depends on, so under-declaring
  //   would mix batch slices.
  // - Each of the kind's rules must give its outputs exactly this dependence
  //   (preservesDependence), or the rewritten outputs' batch would
  //   differ from the term's.
  // - It must be total on any roles and params, since the term verifier
  //   calls it before the kind's `verify`, and must not change when peelBatch
  //   peels or the axes are renumbered, since keys ask it about their inner
  //   roles.
  std::function<SmallVector<SmallVector<int64_t>>(OperatorAxesAttr roles,
                                                  DictionaryAttr params)>
      dependence;
  // Pairs (input dimension, output dimension) of the kind's one input and one
  // output tensor whose elements coincide. Each dimension is in at most one
  // pair, and paired dimensions have equal extent. The step graph links their
  // digits (DigitLink). Null for a kind that pairs nothing.
  std::function<SmallVector<std::pair<int64_t, int64_t>>(
      OperatorAxesAttr roles)>
      pairedDimensions;
  // Pairs (input dimension, output dimension) of the kind's one input and one
  // output tensor whose digits correspond one for one, the input's digit i
  // becoming the output's digit i, whether or not their elements coincide: a
  // dft's transformed dimension takes its digits through the transform in
  // place. Each dimension is in at most one pair, and paired dimensions have
  // equal extent. Null means pairedDimensions, which these extend.
  // These are for lineage and layout structure, never chunk independence:
  // a chunk along a dft's transformed dimension would split elements the
  // transform mixes, so chunking reads pairedDimensions.
  std::function<SmallVector<std::pair<int64_t, int64_t>>(
      OperatorAxesAttr roles)>
      alignedDimensions;
  // Sharding types per operator axis, from the roles and params. Null means
  // deriveShardingTypes of the kind's base signature (see shardingTypesOf).
  std::function<SmallVector<AxisShardingType>(OperatorAxesAttr roles,
                                              DictionaryAttr params)>
      shardingTypes;
  // The params derivation reads, for a kind some of whose params reach only
  // lowering (a dft's direction). Null means every param. A key whose params
  // differ from these is derived as its twin, the same key with these params
  // (BottomUpExpander::derivationTwin), which requires of the kind:
  // - its rules list the same choices with the same levels on the key as on
  //   the twin, and build the same IR for each up to the dropped params;
  // - each term a rule builds has a key whose twin is the twin's term's key;
  // - its base signature doesn't read the dropped params.
  // The key's set is then the twin's, step for step and entry for entry.
  std::function<DictionaryAttr(DictionaryAttr params)> derivationParams;
  // Extent conditions beyond the signature under which the base case lowers
  // `op` at `assignment`. Null means always.
  std::function<bool(Operation *op, const TermAssignment &assignment)> admits;
  // Emits `op`'s per-device code at `assignment`, from the local input values
  // to the local outputs. `op` is a program op that recognize() describes or a
  // GrammarTermOp; it is read, not modified. Every kind has one (registerEntry
  // asserts it), and its terms are lowered and priced through it
  // (lowerTermPerDevice). The emission rules, which builds with assertions
  // check after each emission (emitOnScratch, lowerTermPerDevice):
  // - The inputs and outputs are one device's tiles, of the assignment's local
  //   types (getLocalType); layouts between the base case's own collectives
  //   may use any local order.
  // - It reads the device position only through
  //   LoweringContext::deviceCoordinates, never a partition id of its own.
  // - It emits only local computation (isLocalComputeOp: StableHLO, or the
  //   tridiagonal kind's enzymexla solve), atomic collectives
  //   (buildRelayoutCollective: one DistributedCollective with its one
  //   DistributedAwait) and the axis ops they name, at the top level of the
  //   builder's block; their regions hold only StableHLO, and a collective's
  //   read nothing from above.
  // - It emits StableHLO communication (isHloCommunication) only through a
  //   helper of LoweredCommunication.h, which declares the op in a summary,
  //   and only at the top level, never in a region, so that the cut makes it
  //   a piece of its own rather than pricing it as a local kernel. The
  //   summary names only digits of the assignment's mesh, none on a chunk
  //   axis.
  std::function<FailureOr<SmallVector<Value>>(
      LoweringContext &context, Operation *op, const TermAssignment &assignment,
      ValueRange localInputs)>
      lower;
  // The parts `op` costs at `assignment`, written by hand without building IR
  // in the program. Null reads them off `lower` instead (see partsOf).
  std::function<FailureOr<SmallVector<Part, 4>>(
      Operation *op, const TermAssignment &assignment)>
      parts;
  // What the per-device lowering reports on an op whose `admits` is false.
  // Empty means the default message.
  std::string admitsRejection;
  // For a lowering-only entry: whether an op that holds a mesh digit needs
  // this entry as its base case, given the held dimensions of its first result
  // (empty when only operands hold one). Null means every such op needs it.
  // Ops that don't need it are left to Shardy.
  std::function<bool(Operation *op, ArrayRef<int64_t> heldDimensions)>
      needsBaseCase;
  // For a lowering-only entry: whether `lower` builds partial results itself
  // when its op reduces over a mesh digit an operand holds, giving each element
  // one contributing device (by a mask or an identity fill), so that the
  // edge's reduction counts it once. The op's results may then declare
  // unreduced axes that it reduces over a mesh digit of (getReducedSlots)
  // rather than carries.
  bool createsPartials = false;
  // For a lowering-only entry: whether `lower` reads no device coordinates.
  // Then, on a contiguous assignment the entry admits, Shardy's retype emits
  // the same code as `lower`, so the op may sit nested in a region of its
  // kernel. Base cases that read coordinates can't be lowered there, since
  // the coordinates can't be hoisted out of the region.
  bool retypeOnContiguous = false;
  // For an entry with retypeOnContiguous: whether `lower` reads no device
  // coordinates on any assignment it admits, strided ones included, since it
  // computes each device's block the same way wherever the block sits. A
  // nested op of such an entry may then be strided too, as long as it is
  // relabel-invariant, so Shardy's retype on the contiguous view gives each
  // device its tile.
  bool relabelInvariant = false;
  // For a lowering-only entry: the pass-through factors of `rule`, `op`'s
  // Shardy rule, along dimensions `op` computes over as a whole, which
  // getOrSynthesizeOpShardingRule makes need-replication. Shardy calls them
  // pass-through only to guide its propagation. Null when there are none.
  std::function<SmallVector<int64_t>(Operation *op,
                                     sdy::OpShardingRuleAttr rule)>
      wholeFactors;
  // For a lowering-only entry: the reduction factors of `rule`, `op`'s Shardy
  // rule, that `lower` reduces over itself, emitting whatever collectives the
  // assignment needs (terminal factors), such as a gather's indexed collapsed
  // dimension. getOrSynthesizeOpShardingRule makes them pass-through, so no
  // edge reduces the op's result over them, and recognize() describes them as
  // CustomTerminal, so no chunk runs along them. An op with a terminal factor
  // is clustered alone with its glue and lowered as a term kernel
  // (isKernelTerm), cut at its collectives. Null when there are none.
  std::function<SmallVector<int64_t>(Operation *op,
                                     sdy::OpShardingRuleAttr rule)>
      terminalFactors;
  // For a lowering-only entry: builds `op`'s sharding rule in place of the one
  // Shardy's registry gives it (getOrSynthesizeOpShardingRule lists the order
  // of sources). If the function itself is null, Shardy's rule is used. If it
  // returns a null rule, Shardy's registry is not asked: the op gets
  // getOrSynthesizeOpShardingRule's synthetic rule where it has one
  // (constants, iota, reduce) and is otherwise left undescribed.
  std::function<sdy::OpShardingRuleAttr(Operation *op)> shardingRule;
  // Reads a frontend's tag of this kind, a `stablehlo.composite` named
  // `enzyme.distributed.<kind>` whose version distributed-import-operators
  // has checked, into the term it imports as, or declines it with the
  // condition it fails; the pass then inlines the tag's decomposition. The
  // tag is parsed IR, so it checks everything the term's verifier would. Null
  // for a kind no frontend tags.
  std::function<Reading(stablehlo::CompositeOp tag)> readTag;
  // Matches a plain HLO op as a term of this kind for
  // distributed-import-operators, which asks every kind's matcher about every
  // op. Returns nullopt for an op that doesn't resemble the kind (left alone
  // silently), or a reading: taken, or declined as a near-miss the pass warns
  // about. At most one kind's matcher may answer for an op. Null for a kind
  // matched on no HLO op.
  std::function<std::optional<Reading>(Operation *op)> matchOperation;
};

// Whether two assignments of one tensor are identical: digits, held places and
// local order.
bool sameTensorAssignment(const TensorAssignment &lhs,
                          const TensorAssignment &rhs);

// Whether two assignments name the same mesh and digits and agree on every
// tensor (see sameTensorAssignment).
bool sameTermAssignment(const TermAssignment &lhs, const TermAssignment &rhs);

// The Kernel part of an operator of kind `kind` (an op name) with the given
// operand and result tensor types and attributes. partsByLowering builds the
// Kernel of each emitted op this way, so a hand-written part with the same
// fields compares equal to it.
Part::Kernel makeKernel(StringRef kind, TypeRange operandTypes,
                        TypeRange resultTypes, DictionaryAttr attributes);

// Builds the i64 tensor of type `indexType` (the local shape) holding, for each
// element of a device's local tensor, the weighted sum of the tensor's digits:
// each digit contributes its value times `weightOf(place)`.
//
// - A held digit's value is this device's coordinate on its mesh digit.
// - A local digit's value is read off the element's position along its local
//   dimension.
// - Digits of weight 0 are skipped, and a local dimension with no digit of
//   non-zero weight gets no position.
//
// With the row-major stride weights this is the global flat index. With the
// weights of one dimension it is the global index along that dimension.
Value buildIndexFromDigits(LoweringContext &context,
                           const TensorAssignment &tensor,
                           RankedTensorType indexType,
                           function_ref<int64_t(DigitPlace)> weightOf);

// Appends one Kernel per op that buildIndexFromDigits emits, in emission order,
// without building IR. It is written apart from the builder so that comparing a
// kind's parts with its lowering catches drift between the two.
void appendIndexParts(MLIRContext *context, const TensorAssignment &tensor,
                      RankedTensorType indexType,
                      function_ref<int64_t(DigitPlace)> weightOf,
                      SmallVectorImpl<Part> &parts);

// Where elements at given positions along one dimension of a tensor sit on
// this device (see buildOwnedPosition).
struct OwnedPosition {
  // i1, of the positions' shape: whether this device's tile holds the element,
  // its coordinate matching on every mesh digit that holds a digit of the
  // dimension.
  Value owned;
  // Of the positions' type: the element's position along the dimension in the
  // device's tile. Where `owned` is false, it is the position the owning
  // device reads, so it is in range on every device.
  Value local;
};

// The inverse of buildIndexFromDigits along one dimension: splits `global`, an
// integer tensor of positions along `dimension` of `tensor`, each in
// [0, dimension size), into its digits, compares the held ones with the
// device's coordinates and recomposes the local ones. Works on any layout,
// strided ones included. The arithmetic is in `global`'s element type, which
// must hold the dimension's size. `tensor` must keep the dimension's local
// digits in natural order, as an op's assignment read from IR does.
OwnedPosition buildOwnedPosition(LoweringContext &context,
                                 const TensorAssignment &tensor,
                                 int64_t dimension, Value global);

// Runs `entry`'s kind-specific `verify`, which must be set, on `term`.
LogicalResult verifyGrammarKind(GrammarTermOp term,
                                const GrammarKindEntry &entry);

// The entry's sharding types for `roles`: its shardingTypes hook, or
// deriveShardingTypes of its base signature.
SmallVector<AxisShardingType> shardingTypesOf(const GrammarKindEntry &entry,
                                              OperatorAxesAttr roles,
                                              DictionaryAttr params);

// The entry's aligned dimensions for `roles`: its alignedDimensions hook, or
// else its pairedDimensions, or none.
SmallVector<std::pair<int64_t, int64_t>>
alignedDimensionsOf(const GrammarKindEntry &entry, OperatorAxesAttr roles);

// Reads parts off lowering. Lowers `op` (a program op or a GrammarTermOp) with
// `entry.lower` into scratch IR on local-typed inputs, in a module holding a
// copy of the assignment's PhysicalMesh. Returns what readParts reads off the
// emitted ops.
//
// A `lower` read this way must emit atomic collectives (each one a single
// DistributedCollective with its one DistributedAwait), since each is priced as
// one normalized collective.
//
// Fails if the lowering fails or the mesh symbol doesn't resolve. A collective
// that can't be normalized fails with an error at `op`'s location giving the
// reason.
FailureOr<SmallVector<Part, 4>>
partsByLowering(const GrammarKindEntry &entry, Operation *op,
                const TermAssignment &assignment);

// The parts of the ops a `lower` emitted, in order: a Communication per op
// carrying a communication summary, a Kernel per other StableHLO op and the
// normal form of each distributed collective; other ops (axis values, awaits)
// aren't priced. A collective that can't be normalized fails with an
// error at `loc` giving the reason.
FailureOr<SmallVector<Part, 4>>
readParts(iterator_range<Block::iterator> emitted,
          ArrayRef<PhysicalCommAxisType> physicalAxes, Location loc);

// The parts of `op` at `assignment`: the entry's hand-written `parts`, or
// those read off its lowering (partsByLowering) when it has none.
FailureOr<SmallVector<Part, 4>> partsOf(const GrammarKindEntry &entry,
                                        Operation *op,
                                        const TermAssignment &assignment);

// Reads the parts off any emission: what `emit` builds from the local inputs
// in scratch IR (emitOnScratch) whose function's arguments have
// `localInputTypes`. `emit` follows the same rules as a `lower`.
// - `digits` are the mesh digits that the device coordinates handed to `emit`
//   (LoweringContext::deviceCoordinates) are decoded for.
// - `loc` is the location of every scratch op, including those `emit` builds
//   (LoweringContext::loc), and of every error.
// - Builds with assertions check that the scratch IR verifies.
FailureOr<SmallVector<Part, 4>> partsOfScratchEmission(
    PhysicalMeshOp mesh, ArrayRef<MeshDigit> digits, TypeRange localInputTypes,
    Location loc,
    function_ref<FailureOr<SmallVector<Value>>(LoweringContext &, ValueRange)>
        emit);

// The grammar kinds known in one MLIRContext, keyed by GrammarTerm kind. The
// DistributedDialect owns it and registers the built-in kinds; any other code
// may register more through the dialect.
class GrammarRegistry {
public:
  // Registering a kind twice, a kind without a `lower`, or a kind in the
  // `sdy.` namespace (reserved for ops described through their Shardy rule),
  // is a programming error.
  void registerEntry(StringRef kind, GrammarKindEntry entry);

  // The entry for `kind`, or null if no such kind is registered.
  const GrammarKindEntry *lookup(StringRef kind) const;

  // The registered kinds, sorted.
  SmallVector<StringRef> getKinds() const;

  // Recognizers are tried in registration order; the first match wins.
  void registerRecognizer(GrammarRecognizer recognizer);
  ArrayRef<GrammarRecognizer> getRecognizers() const { return recognizers; }

  // Registers a base case that only the per-device lowering knows, for an op
  // the search describes through a sharding rule in Shardy's form.
  //
  // The entry is not a registered kind or recognizer:
  // - no recognize() or term can name the entry;
  // - the entry has no base signature and is never priced;
  // - `recognizes` picks the ops the entry lowers;
  // - `admits`, `admitsRejection` and `lower` give its lowering;
  // - `needsBaseCase` is set when some ops holding a mesh digit are left to
  //   Shardy;
  // - `wholeFactors` is set when Shardy's rule lets the op be sharded along
  //   dimensions it can't run block by block;
  // - `shardingRule` is set when the entry builds the op's rule itself.
  using LoweringOnlyRecognizer = std::function<bool(Operation *op)>;
  void registerLoweringOnlyEntry(LoweringOnlyRecognizer recognizes,
                                 GrammarKindEntry entry);

  // The entry of the first lowering-only registration that recognizes `op`, or
  // null.
  const GrammarKindEntry *lookupLoweringOnlyEntry(Operation *op) const;

  // Rules attach to registered kinds only, so registering one on any other
  // kind (including a `sdy.` kind) is a programming error.
  RuleId registerRule(StringRef kind, DerivationRule rule);

  // The rules registered on `kind`, in registration order.
  ArrayRef<RuleId> getRules(StringRef kind) const;
  const DerivationRule &getRule(RuleId rule) const { return rules[rule]; }
  size_t getNumRules() const { return rules.size(); }

private:
  llvm::StringMap<GrammarKindEntry> entries;
  SmallVector<GrammarRecognizer> recognizers;
  // A deque keeps the entries' addresses stable across registrations.
  std::deque<std::pair<LoweringOnlyRecognizer, GrammarKindEntry>>
      loweringOnlyEntries;
  // Indexed by RuleId.
  SmallVector<DerivationRule> rules;
  llvm::StringMap<SmallVector<RuleId>> rulesByKind;
};

// Per output tensor position of an operator of `kind` with `roles`, the input
// tensor positions it depends on: the kind's declared dependence, or every
// input for a kind without one or without a registry entry.
SmallVector<SmallVector<int64_t>> getDependence(MLIRContext *context,
                                                StringRef kind,
                                                OperatorAxesAttr roles,
                                                DictionaryAttr params);

// Names a tensor position in diagnostics, `input 0` or `output 1`, for the
// term's verifier and the kinds' `verify`.
std::string getTensorPositionName(bool isOutput, int64_t tensorPosition);

// The registry of the DistributedDialect, which must be loaded in `context`.
GrammarRegistry &getGrammarRegistry(MLIRContext *context);

// Describes a program (HLO) op as a grammar operator, the one place an op's
// operator axes and base signature come from:
// - the first registered recognizer that matches;
// - otherwise the op's Shardy sharding rule, as operator axes of kind
//   `sdy.<op name>`.
// Fails for an op with neither, with a tensor that isn't statically shaped, or
// with a rule that leaves a factor no dimension to describe (see below).
// Requires the DistributedDialect to be loaded.
//
// A Shardy rule may size a factor from one side only (slice, pad, concat), or
// from neither (a strided convolution's window), so some dimension's extents
// multiply to something other than its size. Such a dimension becomes a
// `local` axis, so the op is realized by resharding around it:
// - if the dimension maps a single factor that no correctly sized dimension
//   maps, that factor is resized to the dimension and made local;
// - otherwise a new `local` axis is appended after the rule's factors, so
//   that the first axes still line up with the rule, and the dimension's
//   factors are made local too.
// A rule written on the op can leave a factor only in mismatched dimensions
// that map several factors; recognize() then fails.
FailureOr<GrammarDescription> recognize(Operation *op);

// The first registered recognizer's description of `op`, with its base
// signature, or nullopt when none matches. Unlike recognize(), this does not
// fall back to the op's Shardy rule.
std::optional<GrammarDescription> recognizeRegistered(Operation *op);

// Warns on `op` when its sharding rule leaves a factor describing no
// dimension, which makes recognize() fail. Only a rule written on the op is
// expected to. Like the warning below, this is
// separate from recognize() and called once per op by the first consumer.
void warnIfRuleLeavesFactorsUndescribed(Operation *op);

// A custom Shardy rule (JAX custom_partitioning, for one) does not say how its
// reduction factors combine, so recognize() describes them as additions.
// Warns on `op` when that is the case. Descriptions are queried repeatedly, so
// this is separate from recognize() and called once per op by the first
// consumer.
void warnIfCustomRuleReductionsAreAdditions(Operation *op);

// recognize(op) together with the op's operand and result types.
FailureOr<TypedDescription> describe(Operation *op);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_GRAMMAR_REGISTRY_H
