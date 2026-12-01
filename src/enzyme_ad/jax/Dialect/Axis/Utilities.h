#ifndef ENZYME_AD_JAX_DIALECT_AXIS_UTILITIES_H
#define ENZYME_AD_JAX_DIALECT_AXIS_UTILITIES_H

#include <cstdint>
#include <utility>

#include "Dialect.h"

#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"

#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir::enzyme::axis {
template <typename T> using TypedValueArrayRef = llvm::ArrayRef<TypedValue<T>>;

struct SplitExtentSlice {
  size_t extentIdx;
  uint64_t subExtent;
  uint64_t stride;
};

// Parses a type-annotated variadic operand list as:
// (%arg1 : type1, %arg2 : type2, ..., %argN : typeN) or ()
// The parenthesized empty form disambiguates an empty list from the next
// operation's result definition.
::mlir::ParseResult parseVariadicWithTypes(
    ::mlir::OpAsmParser &parser,
    llvm::SmallVectorImpl<::mlir::OpAsmParser::UnresolvedOperand> &operands,
    llvm::SmallVectorImpl<::mlir::Type> &types);

void printVariadicWithTypes(::mlir::OpAsmPrinter &printer,
                            ::mlir::Operation *op,
                            ::mlir::OperandRange operands,
                            ::mlir::TypeRange types);

// Utility for casting with better error reporting
template <typename T>
TypedValue<T> castTypedValue(::mlir::Value value, llvm::StringRef expectedType);

// Utility for casting a list of values with better error reporting
template <typename T>
llvm::SmallVector<TypedValue<T>>
castTypedValueList(ValueRange values, llvm::StringRef expectedType);

template <typename T>
TypedValue<T> castTypedValue(::mlir::Value value,
                             llvm::StringRef expectedType) {
  if (auto typed = dyn_cast<TypedValue<T>>(value)) {
    return typed;
  }
  std::string typeString;
  llvm::raw_string_ostream os(typeString);
  value.getType().print(os);
  os.flush();
  llvm::errs() << "castTypedValue failed: expected " << expectedType
               << ", got value type " << typeString << "\n";
  llvm_unreachable("invalid typed value cast");
}

template <typename T>
llvm::SmallVector<TypedValue<T>>
castTypedValueList(ValueRange values, llvm::StringRef expectedType) {
  llvm::SmallVector<TypedValue<T>> typedValues;
  typedValues.reserve(values.size());
  for (Value value : values) {
    typedValues.push_back(castTypedValue<T>(value, expectedType));
  }
  return typedValues;
}

// Returns the static extent for any canonical axis SSA value.
int64_t getAxisExtent(::mlir::TypedValue<AxisTypeInterface> axis);

int getAxisDimIndex(::mlir::TypedValue<ShapeAxisType> axis);

// Returns the static extent for any factor SSA value.
int64_t getFactorExtent(::mlir::TypedValue<AxisFactorType> factor);

// Returns the static stride for any factor SSA value.
int64_t getFactorStride(::mlir::TypedValue<AxisFactorType> factor);

// Returns the defining op for a canonical axis SSA value.
::mlir::FailureOr<::mlir::Operation *> getAxisProvenanceOp(::mlir::Value axis);

// Resolves the source canonical axis used to produce a factor value.
::mlir::FailureOr<::mlir::TypedValue<AxisTypeInterface>>
getFactorProvenanceAxis(::mlir::TypedValue<AxisFactorType> factor);

// Returns the factor list used to build a factor-product SSA value.
::mlir::FailureOr<llvm::SmallVector<::mlir::TypedValue<AxisFactorType>>>
getProductProvenanceFactors(::mlir::TypedValue<FactorGroupType> factorProduct);

// Returns the product of extents for a factor-product SSA value.
::mlir::FailureOr<uint64_t>
getFactorGroupExtent(::mlir::TypedValue<FactorGroupType> factorProduct);

// Uses the type-specific axis equivalence semantics to check
// structural / logical equivalence of axes
bool areAxesEquivalent(::mlir::TypedValue<AxisTypeInterface> lhs,
                       ::mlir::TypedValue<AxisTypeInterface> rhs);

// Uses the type-specific disjointness logic to check if
// two axes may be assigned to the same space (they are disjoint)
// or if they "interfere" in some way (they are not disjoint).
// Equivalent axes may still be disjoint. Example: replication axes
// can be structurally idential / from the same IR node but can be
// reused.
bool areAxesDisjoint(::mlir::TypedValue<AxisTypeInterface> lhs,
                     ::mlir::TypedValue<AxisTypeInterface> rhs);

// Checks that factors are pairwise non-overlapping for one source axis.
bool arePairwiseFactorsDisjoint(
    ::mlir::TypedValue<AxisFactorType> lhsFactor,
    ::mlir::TypedValue<AxisFactorType> rhsFactor,
    ::mlir::TypedValue<AxisTypeInterface> lhsProvenanceAxis = nullptr,
    ::mlir::TypedValue<AxisTypeInterface> rhsProvenanceAxis = nullptr);

// Checks that factors are pairwise non-overlapping for one source axis.
bool areFactorsDisjoint(TypedValueArrayRef<AxisFactorType> factors);

// Returns true when two factor lists cover the same index space modulo
// permutation order. This checks multiset equality over factor metadata and
// provenance-axis equivalence, but does not require matching list order.
bool areFactorIndexSpacesEqual(TypedValueArrayRef<AxisFactorType> lhsFactors,
                               TypedValueArrayRef<AxisFactorType> rhsFactors);

// Returns true when two factor lists are structurally equal in-order.
// This requires equal length and pairwise equality of
// (provenance-axis equivalence, extent, stride) at each position.
bool areFactorListsStructurallyEqual(
    TypedValueArrayRef<AxisFactorType> lhsFactors,
    TypedValueArrayRef<AxisFactorType> rhsFactors,
    bool respectShapeTypes = true);

// Checks that factors cover an axis exactly and therefore are disjoint.
bool areFactorsComplete(::mlir::TypedValue<AxisTypeInterface> axis,
                        TypedValueArrayRef<AxisFactorType> factors);

// Small utlity for extracting all factors from one or more factor groups.
// Fails if any group is not traceable to an axis.product (e.g. a block
// argument), rather than assuming its caller already verified that.
::mlir::FailureOr<llvm::SmallVector<::mlir::TypedValue<AxisFactorType>>>
flattenGroupsToFactors(TypedValueArrayRef<FactorGroupType> factorGroups);

// Shortcut for calling distjoint on a flattened factor list. Fails under the
// same condition as flattenGroupsToFactors.
::mlir::FailureOr<bool>
areFactorGroupsDisjoint(TypedValueArrayRef<FactorGroupType> factorGroups);

// Given a shapeType with a known rank, returns a list of canonical axes for
// each dimension of that shape. Use a builder without an insertion point and
// an unknown location for ephemeral axes.
llvm::SmallVector<::mlir::TypedValue<AxisTypeInterface>>
createAxesForRankedShape(::mlir::Type shapeType, ::mlir::OpBuilder &builder,
                         ::mlir::Location loc);

// Creates a new subfactor from a given factor with the same axis,
// the given extent, and the given stride within the factor
// (total stride: product of substride and original)
::mlir::TypedValue<AxisFactorType>
createSubfactor(::mlir::TypedValue<AxisFactorType> factor, int64_t extent,
                int64_t strideWithinFactor, ::mlir::OpBuilder &builder,
                ::mlir::Location loc);

// Creates a single factor for each axis, with full extent and stride 1.
llvm::SmallVector<::mlir::TypedValue<AxisFactorType>>
viewAxesAsFactors(::mlir::ValueRange axes, ::mlir::OpBuilder &builder,
                  ::mlir::Location loc);
llvm::SmallVector<::mlir::TypedValue<AxisFactorType>>
viewAxesAsFactors(TypedValueArrayRef<AxisTypeInterface> axes,
                  ::mlir::OpBuilder &builder, ::mlir::Location loc);
TypedValue<AxisFactorType> viewAxisAsFactor(::mlir::Value axis,
                                            ::mlir::OpBuilder &builder,
                                            ::mlir::Location loc);
// Creates one factor-group product from an existing list of factors.
::mlir::TypedValue<FactorGroupType>
viewFactorsAsProduct(::mlir::ValueRange factors, ::mlir::OpBuilder &builder,
                     ::mlir::Location loc);
::mlir::TypedValue<FactorGroupType>
viewFactorsAsProduct(TypedValueArrayRef<AxisFactorType> factors,
                     ::mlir::OpBuilder &builder, ::mlir::Location loc);
// Single-factor convenience overload: wraps one factor as its own
// one-factor product (the shape callers building a partitioning-axes
// operand from a single already-resolved factor repeatedly need).
::mlir::TypedValue<FactorGroupType>
viewFactorsAsProduct(::mlir::TypedValue<AxisFactorType> factor,
                     ::mlir::OpBuilder &builder, ::mlir::Location loc);

// Rebuilds `group` with every extent-1 factor removed.
// The ressult is unchanged if there are no extent 1 factors.
// May produce an empty product.
::mlir::TypedValue<FactorGroupType>
dropUnitFactors(::mlir::TypedValue<FactorGroupType> group,
                ::mlir::OpBuilder &builder);

// Creates a full major-first factorization for one axis from major-first
// extents. Strides are inferred.
llvm::SmallVector<::mlir::TypedValue<AxisFactorType>>
factorAxisByExtents(::mlir::Value axis, llvm::ArrayRef<int64_t> extents,
                    ::mlir::OpBuilder &builder, ::mlir::Location loc);

// Redirects `builder` to insert into a private scratch block for this
// guard's lifetime, and erases everything still in that block (via the
// block's own destructor) once the guard goes out of scope -- regardless of
// which exit path was taken. Call keep() on any value that should survive
// (become a detached, standalone value again, exactly as if this guard had
// never existed) before the guard is destroyed.
//
// This is for callers whose builder has no meaningful insertion point of its
// own (detached, ephemeral bookkeeping -- e.g. search-time scratch axis
// arithmetic, or a pure verifier computation): everything created here is
// meant to end up either kept as a free-floating value or discarded, never
// inserted into real IR. If a function's builder already points at a real,
// persistent destination block, don't route it through this guard -- ops
// created there are already properly owned from the moment they're built;
// track and selectively erase unconfirmed ones directly instead (see
// replaceAxisFactors for that pattern).
//
// A kept value must not depend (through its own operands) on anything else
// created in this scope that was not also kept: block teardown drops all
// internal references in one shot and doesn't know to preserve
// cross-references among discarded ops. This is a non-issue for axis-factor
// arithmetic specifically, since every AxisFactorOp's "axis" operand always
// resolves directly to its root axis (see createSubfactor), never to another
// (possibly-discarded) factor.
class TemporaryOpGuard {
  ::mlir::OpBuilder::InsertionGuard insertionGuard;
  ::mlir::Block scratch;

public:
  explicit TemporaryOpGuard(::mlir::OpBuilder &builder)
      : insertionGuard(builder) {
    builder.setInsertionPointToEnd(&scratch);
  }

  // Detaches `value`'s defining op from the scratch block (without erasing
  // it) so it survives this guard's destruction. No-op if `value` wasn't
  // actually created in this scope (e.g. a pass-through value already owned
  // elsewhere before the guard existed).
  template <typename ValT> ValT keep(ValT value) {
    if (::mlir::Operation *op = value.getDefiningOp();
        op && op->getBlock() == &scratch)
      op->remove();
    return value;
  }
};

// RAII: moves `builder` to the start of the module body when the nearest
// enclosing op that is isolated from above is the module; otherwise leaves it
// in place. The insertion point is restored on destruction. Use around
// axis::Axis*Op/DeviceLocalAxis/LogicalMeshAxes creation calls made through a
// builder that's otherwise positioned locally (e.g. right before the real,
// tensor-valued op it's building axis metadata for).
//
// - Module-level pipeline IR keeps axis-algebra ops at the start of the module
//   body by convention. That body is a graph region, so ops may be built there
//   in any order.
// - Inside an op isolated from above, such as a func.func, values from outside
//   can't be used, so the builder stays where it is. That body is ordered, so
//   ops built across several guarded stretches must come in dependency order.
// Derivation IR keeps axis ops in its func.func container and doesn't use this
// guard.
class IsolatedScopeGuard {
  ::mlir::OpBuilder::InsertionGuard insertionGuard;

public:
  explicit IsolatedScopeGuard(::mlir::OpBuilder &builder)
      : insertionGuard(builder) {
    ::mlir::Operation *scope = builder.getInsertionBlock()->getParentOp();
    while (!scope->hasTrait<::mlir::OpTrait::IsIsolatedFromAbove>())
      scope = scope->getParentOp();
    if (auto moduleOp = ::mlir::dyn_cast<::mlir::ModuleOp>(scope))
      builder.setInsertionPointToStart(&moduleOp.getBodyRegion().front());
  }
};

// Subtracts subtrahend factors from a factor-group and returns the remaining
// factors in major-first order. Subtrahend factors must be representable as
// factors of the minuend index space.
::mlir::FailureOr<llvm::SmallVector<::mlir::TypedValue<AxisFactorType>>>
subtractSpace(::mlir::TypedValue<FactorGroupType> minuend,
              llvm::ArrayRef<::mlir::TypedValue<AxisFactorType>> subtrahend,
              ::mlir::OpBuilder &builder);

::mlir::FailureOr<llvm::SmallVector<::mlir::TypedValue<AxisFactorType>>>
subtractSpace(llvm::ArrayRef<::mlir::TypedValue<AxisFactorType>> minuend,
              llvm::ArrayRef<::mlir::TypedValue<AxisFactorType>> subtrahend,
              ::mlir::OpBuilder &builder);

// The fewest factors covering the digits of `space`, a set of factors holding
// no digit twice: on each root, every maximal run of touching factors becomes
// one factor. This is a canonical form of the space.
// - Order doesn't matter. The result is major-first on each root, with roots
//   in order of first appearance.
// - A run that one given factor already spans is that factor: the first of
//   them placed in a block, else the first. Other runs are new factors created
//   through `builder`.
// - Extent-1 factors hold no digit and are left out.
// The cuts on each root must form a divisibility chain.
llvm::SmallVector<::mlir::TypedValue<AxisFactorType>>
coalesceFactorSpace(TypedValueArrayRef<AxisFactorType> space,
                    ::mlir::OpBuilder &builder, ::mlir::Location loc);

// The digits of all `spaces` together, in coalesceFactorSpace's form. The
// spaces may share digits.
llvm::SmallVector<::mlir::TypedValue<AxisFactorType>>
unionFactorSpaces(llvm::ArrayRef<TypedValueArrayRef<AxisFactorType>> spaces,
                  ::mlir::OpBuilder &builder, ::mlir::Location loc);

// One stretch of two factorings of the same index space, as slices of each
// side's factors (`extentIdx` indexes the lists given to alignExtents).
struct ExtentPiece {
  llvm::SmallVector<SplitExtentSlice> lhs, rhs;

  // The stretch is one digit on both sides. Otherwise it is an indivisible
  // unit with at least two slices on each side, such as 3*2 against 2*3.
  bool aligned() const { return lhs.size() == 1 && rhs.size() == 1; }
  uint64_t extent() const;
};

// Where alignExtents ends an indivisible unit. Aligned pieces are kept whole
// under both: 4 against 4 is one aligned 4.
enum class Alignment {
  // At the first position after its start that both sides can cut at, so
  // each indivisible unit is minimal.
  MinimalUnits,
  // Once both sides' next whole extents can close it, so a unit may take in
  // digits the sides share after it: 3*8 against 2*2*6 is one indivisible 24.
  // Its pieces are unions of MinimalUnits' and need fewer cuts. A caller that
  // sees every cut on an axis falls back to it when minimal units cut one axis
  // at borders that don't nest.
  Greedy,
};

// Aligns two factorings (extents major-first, equal products) of one index
// space into pieces, major-first. Each piece is
// - aligned: one digit of both sides, as coarse as it can be; or
// - an indivisible unit: a stretch with no position inside it that both
//   sides can cut at, as 2*3 against 3*2.
// Under Alignment::MinimalUnits 3*8 against 2*2*6 is an indivisible 12 (3*4
// against 2*2*3) and then an aligned 2.
// Extent-1 entries cover no digits and appear in no piece.
llvm::SmallVector<ExtentPiece>
alignExtents(llvm::ArrayRef<uint64_t> lhs, llvm::ArrayRef<uint64_t> rhs,
             Alignment alignment = Alignment::MinimalUnits);

// The stride of each digit of a major-first factoring: the product of the
// extents minor to it.
llvm::SmallVector<uint64_t> digitStrides(llvm::ArrayRef<uint64_t> extents);

// Splits each lhs/rhs factor-group mapping pair into maximal one-to-one
// submappings where possible, and indivisible units where not possible
// (alignExtents with Alignment::Greedy). The map alone doesn't show the cuts
// the mesh and reduction groups make, so minimal units could lock in cuts that
// collective atomization later can't nest with them. The outputs are always
// populated with the computed split mapping. The return value is true only if
// every produced mapping pair is fully atomic on both sides.
bool splitDivisibleMappings(
    llvm::ArrayRef<::mlir::TypedValue<FactorGroupType>> lhs,
    llvm::ArrayRef<::mlir::TypedValue<FactorGroupType>> rhs,
    llvm::SmallVector<::mlir::TypedValue<FactorGroupType>> &lhs_out,
    llvm::SmallVector<::mlir::TypedValue<FactorGroupType>> &rhs_out,
    ::mlir::OpBuilder &builder);

// Recursively refreshes result types of user ops after a type-changing edit.
// This utility only performs in-place result-type updates. Propogation
// assumes that type changes are determined entirely by local op information
// and the types of the direct operands: no traversal to other ops is considered
// when marking users for update.
::mlir::LogicalResult
propagateResultTypeChanges(::llvm::ArrayRef<::mlir::Operation *> initialUsers);

// Replaces all uses of `from` with `to`, then propagates result-type updates
// through impacted users only when the replacement crosses a type boundary.
::mlir::LogicalResult replaceAndTypePropagate(::mlir::Value from,
                                              ::mlir::Value to);

// Finds every axis.factor op that takes `axis` as its operand, regardless of
// each factor's own extent or stride -- this does not assume `axis` is
// currently represented by a single full-extent, unit-stride factor, only
// that it has at least one. Pure query: does not mutate the IR. Call this
// before building any new axis.factor referencing `axis`, since a
// newly-built factor would itself become a use of `axis` and be picked up
// here too. Fails with a diagnostic if `axis` has no factor at all.
::mlir::FailureOr<llvm::SmallVector<AxisFactorOp>>
findAxisFactors(::mlir::TypedValue<AxisTypeInterface> axis);

// Re-projects one axis's factorization from `oldFactors` onto a new basis
// `newFactors`, rewriting every axis.product that uses an old factor in
// place. The two lists must cover the same total extent. Where their
// granularities don't align as whole units, both sides are further split
// (via alignExtents, as splitDivisibleMappings aligns two
// independently-factored sides) to find a common refinement, so a single old
// factor may end up replaced by one or more new sub-factors. Each axis.product
// using an old factor has that operand spliced out and the corresponding new
// sub-factor(s) spliced in; every other operand is left untouched. The old
// factors' users must be products in a block: each replaced product is erased
// once its uses are redirected.
// `oldFactors` should come from findAxisFactors, called before any of
// `newFactors` were built (see its comment for why). Builds new ops at
// `builder`'s current insertion point, which the caller must choose to dominate
// every use. Fails with a diagnostic if an old factor is consumed by anything
// other than axis.product, has no axis.product use at all, or if the two sides'
// granularities can't be reconciled (an old factor would need to be merged
// with part of another to align with the new basis).
::mlir::LogicalResult
replaceAxisFactors(TypedValueArrayRef<AxisFactorType> oldFactors,
                   TypedValueArrayRef<AxisFactorType> newFactors,
                   ::mlir::OpBuilder &builder);

// One digit of an axis's index space that no cut divides further.
struct AxisAtom {
  uint64_t extent;
  uint64_t stride;
};

// Partitions the indices 0..extent-1 of a mixed-radix index space into the
// groups whose members differ only in `digits`, which must be distinct digits
// of that space. For example, extent 4 with the digit of extent 2 and stride 2
// gives [[0, 2], [1, 3]].
// - Groups are ordered by their smallest index.
// - Within a group, members enumerate `digits` major-first: the first digit is
//   the most significant.
llvm::SmallVector<llvm::SmallVector<uint64_t>>
groupIndicesByDigits(uint64_t extent, llvm::ArrayRef<AxisAtom> digits);

// Cuts an axis of `axisExtent` at each stride in `cuts` and returns the pieces
// between consecutive cuts as atoms, major-first (the row-major order of a
// reshape of the axis). `cuts` may be unsorted and contain duplicates; the
// boundaries 1 and `axisExtent` are implicit.
//
// A factor whose two boundaries (see getFactorCuts) are both cuts is then a
// contiguous run of atoms, found with getFactorAtomRange. Cutting at the
// boundaries of every factor over an axis therefore expresses all of them on
// one shared basis.
//
// Fails if the cuts are not a divisibility chain (2 and 3 on an axis of 6),
// since the pieces are then not digits of a mixed-radix index.
::mlir::FailureOr<llvm::SmallVector<AxisAtom>>
applyCutsSorted(uint64_t axisExtent, llvm::ArrayRef<uint64_t> cuts);

// The cut strides at a factor's minor (`low`) and major (`high`) border.
struct FactorCuts {
  uint64_t low;
  uint64_t high;
};
inline FactorCuts getFactorCuts(uint64_t extent, uint64_t stride) {
  return {stride, stride * extent};
}

// A run of `count` consecutive atoms starting at `first`, major-first.
struct AtomRange {
  size_t first;
  size_t count;
};

// The run of `atoms` (major-first) that a factor of the given extent and
// stride covers. Both of the factor's cuts must have been passed to
// applyCutsSorted. An extent-1 factor covers no atoms.
AtomRange getFactorAtomRange(llvm::ArrayRef<AxisAtom> atoms, uint64_t extent,
                             uint64_t stride);

// A factor over one of a caller-numbered set of axes. The axes are only
// numbers here: callers decide what counts as the same axis (for example,
// whether an input and an output tensor dimension share one).
struct AtomFactor {
  size_t axis;
  uint64_t extent;
  uint64_t stride;
};
using AtomFactorGroup = llvm::SmallVector<AtomFactor>;
// Two groups that must decompose identically (see
// computeCommonAtomsAndMappingSplits).
struct AtomFactorPair {
  AtomFactorGroup lhs, rhs;
};

// The atoms of several axes, on which every factor given to
// computeCommonAtoms is a contiguous run.
class CommonAtoms {
public:
  explicit CommonAtoms(llvm::SmallVector<llvm::SmallVector<AxisAtom>> perAxis)
      : perAxis(std::move(perAxis)) {}

  llvm::ArrayRef<AxisAtom> atomsOf(size_t axis) const { return perAxis[axis]; }

  // The run of atomsOf(factor.axis) the factor covers.
  AtomRange rangeOf(const AtomFactor &factor) const {
    return getFactorAtomRange(perAxis[factor.axis], factor.extent,
                              factor.stride);
  }

  // The extents of the atoms `group` covers, in the group's order (which is
  // major-first).
  llvm::SmallVector<uint64_t> extentsOf(const AtomFactorGroup &group) const;

private:
  llvm::SmallVector<llvm::SmallVector<AxisAtom>> perAxis;
};

// Expresses all `factors` on one shared basis: each axis (with extent
// `axisExtents[axis]`) is cut at every factor boundary over it. Fails when
// some axis's boundaries do not nest (see applyCutsSorted).
::mlir::FailureOr<CommonAtoms>
computeCommonAtoms(llvm::ArrayRef<uint64_t> axisExtents,
                   llvm::ArrayRef<AtomFactor> factors);

// The pieces (alignExtents) of one pair over its sides' atoms: a slice's
// `extentIdx` is a position in the atoms the side's group covers (the order
// of CommonAtoms::extentsOf), and every slice is one whole atom.
using PairAtomPieces = llvm::SmallVector<ExtentPiece>;

// Whether any piece of any pair is indivisible (not one atom to one atom).
inline bool hasIndivisiblePiece(llvm::ArrayRef<PairAtomPieces> pairPieces) {
  return llvm::any_of(pairPieces, [](const PairAtomPieces &pieces) {
    return !llvm::all_of(
        pieces, [](const ExtentPiece &piece) { return piece.aligned(); });
  });
}

// computeCommonAtoms over the factors of `pairs` and `otherFactors`, where
// each pair's lhs and rhs group are also cut at the borders of their common
// pieces (alignExtents over the two sides' atoms), so that every piece is a
// run of whole atoms on both sides. An aligned piece is then one atom to one
// atom. An indivisible piece (3*2 against 2*3) keeps several atoms per side.
//
// The two requirements interact, since cutting an atom to line up one pair
// can break another pair or force more cuts elsewhere. Cuts are only ever
// added, so this iterates to the coarsest basis satisfying both. The pieces
// are aligned with Alignment::MinimalUnits, or, when their cuts on some axis
// don't nest, with Alignment::Greedy for every pair. Fails when the factors'
// own cuts on some axis do not nest, when a pair's sides have unequal extent
// products, or when neither alignment's cuts nest. When `pairPieces` is given
// it receives every pair's pieces at the fixpoint, in pair order.
::mlir::FailureOr<CommonAtoms> computeCommonAtomsAndMappingSplits(
    llvm::ArrayRef<uint64_t> axisExtents, llvm::ArrayRef<AtomFactorPair> pairs,
    llvm::ArrayRef<AtomFactor> otherFactors = {},
    llvm::SmallVector<PairAtomPieces> *pairPieces = nullptr);

// Atoms of factor values, numbered across their roots, sorted and without
// duplicates. Two factors share a digit exactly when their atom sets meet.
using AtomSet = llvm::SmallVector<size_t>;

// The atoms of collectAtoms: the set each list covers, and every atom's
// extent. Atom ids ascend major-first within a root, so the set of a single
// factor lists its atoms in order.
struct CollectedAtoms {
  llvm::SmallVector<AtomSet> sets;
  llvm::SmallVector<uint64_t> extents;
};

// The atoms each list of factor values covers, on the common atoms of every
// factor given (computeCommonAtoms over their roots). Roots are told apart by
// their type's axis equivalence, so equal factors of one root give equal
// sets, and a whole axis contains every factor of it. Every factor must be an
// axis.factor result. Fails when some root's cuts don't nest.
::mlir::FailureOr<CollectedAtoms>
collectAtoms(llvm::ArrayRef<::mlir::ValueRange> factorLists);

bool atomSetContains(const AtomSet &set, const AtomSet &subset);
bool areAtomSetsDisjoint(const AtomSet &lhs, const AtomSet &rhs);
AtomSet atomSetMinus(const AtomSet &lhs, const AtomSet &rhs);
AtomSet atomSetUnion(const AtomSet &lhs, const AtomSet &rhs);

// some filtering / predicate utilities
template <typename T> using Predicate = std::function<bool(T)>;

template <typename T> Predicate<T> predNot(Predicate<T> pred) {
  return [pred](T val) { return !pred(val); };
}

// If respectShapeTypes is true, then identity includes
// matching shape/tensor types. Otherwise, any factors
// over different shapes but on the same rank, stride,
// and extent are considered identity. This is useful
// for certain maps between different tensor types.
Predicate<std::pair<::mlir::TypedValue<FactorGroupType>,
                    ::mlir::TypedValue<FactorGroupType>>>
predGroupPairIsIdentity(bool respectShapeTypes = true);

// From a list of factors known to be from the same axis,
// creates a list of (extent, stride) pairs indicating the maximum factor
// ranges. Ranges are guaranteed to be returned in major-first order.
llvm::SmallVector<std::pair<int64_t, int64_t>>
build_max_factors(TypedValueArrayRef<AxisFactorType> factors);
llvm::SmallVector<std::pair<int64_t, int64_t>>
build_max_factors(ValueRange factors);

} // namespace mlir::enzyme::axis

#endif // ENZYME_AD_JAX_DIALECT_AXIS_UTILITIES_H
