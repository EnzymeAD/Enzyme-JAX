#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERINGSEARCH_STRUCTURE_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERINGSEARCH_STRUCTURE_H

#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationCache.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Opinion.h"

#include "llvm/ADT/IntEqClasses.h"

#include <limits>
#include <map>
#include <optional>
#include <tuple>
#include <unordered_map>

namespace mlir::enzyme::distributed {

// A prime piece of one axis of a key, the unit the lowering search places
// mesh digits on. It is addressed by its stride, which does not depend on
// how the rest of the axis is factored, so applications that cut the axis in
// different places still name the same piece the same way.
//
// An axis has the prime pieces its opinion gives it (see Opinion): the
// canonical ones, getPrimeFactors(e) nondecreasing major-first, unless the
// unit's symbols say otherwise. A step's atom (one of the pieces its cuts
// leave) is a run of those pieces when its borders fall on theirs. Otherwise
// (mixed radix, such as the atoms 3*4 of an axis of 12, whose canonical pieces
// are 2*2*3) the atom's own primes, nondecreasing major-first, are its pieces;
// they are only guaranteed to be pieces of this atom, though one may coincide
// with another application's piece.
struct SubDigit {
  // The key axis.
  size_t axis;
  uint64_t stride;
  uint64_t extent;

  bool operator==(const SubDigit &other) const {
    return axis == other.axis && stride == other.stride &&
           extent == other.extent;
  }
  bool operator<(const SubDigit &other) const {
    return std::tie(axis, stride, extent) <
           std::tie(other.axis, other.stride, other.extent);
  }

  // As `<axis>:<extent>@<stride>`.
  void print(raw_ostream &os) const {
    os << axis << ":" << extent << "@" << stride;
  }
};

// What a root star does at one occurrence of a step.
struct OccurrenceRole {
  enum class Kind {
    // The star's digits are not on the occurrence's tensors.
    Idle,
    // The occurrence's tensors carry them outside its key's axes.
    Batch,
    // Some of the occurrence's key axes hold them.
    Used,
  };
  Kind kind = Kind::Idle;
  // Used: how many of the occurrence's key axes hold the star's digits,
  // capped at 2, and the AxisSignature::Kinds of those axes as a bit set
  // (bit k for Kind k).
  unsigned uses = 0;
  unsigned signatureKinds = 0;

  bool operator==(const OccurrenceRole &other) const {
    return kind == other.kind && uses == other.uses &&
           signatureKinds == other.signatureKinds;
  }
};

// One role per occurrence of the step, in IR order.
using RoleTuple = SmallVector<OccurrenceRole>;

// A run of adjacent SubDigits of one key axis, major-first.
using Run = SmallVector<SubDigit>;

// The sub-digits of one application that its root stars give the same role
// tuple.
struct Class {
  RoleTuple role;
  // Per key axis, its runs of members, major-first. Input and output axes
  // of the key are in one class when their digits share a star.
  SmallVector<SmallVector<Run>> members;
};

// One rule step of a key, as the lowering search sees it.
struct Application {
  StepRef step;
  // In order of the first member on the key's first axis that has one.
  SmallVector<Class> classes;
  // The step's relayout occurrences, by occurrence index: the only places a
  // layout can change, so the stages of the application lie between them.
  SmallVector<unsigned> breaks;
};

// The kind name of a relayout, which moves digits between layouts without
// computing.
inline constexpr StringLiteral kRelayoutKind = "relayout";

// The sub-digits of each atom of key axis `axis`, read as `opinion`, whose
// atoms have the given extents (major-first): see SubDigit. An atom of extent 1
// has none.
SmallVector<SmallVector<SubDigit>>
subDigitsOfAtoms(size_t axis, const AxisOpinion &opinion,
                 ArrayRef<uint64_t> atomExtents);

// The sub-digits of each atom of key axis `axis` of the step whose graph is
// `graph`, for a key read as `opinion`.
SmallVector<SmallVector<SubDigit>>
atomSubDigits(const StepGraph &graph, const Opinion &opinion, size_t axis);

// The sub-digits of key axis `axis` read as `opinion`, major-first.
SmallVector<SubDigit> opinionSubDigits(size_t axis, const AxisOpinion &opinion);

// The primes of each digit of `graph`, major-first, for a key read as
// `opinion`: an atom of the key's axes has the primes of its sub-digits. A
// digit that is not an atom takes those of the first atom in its star (see
// pairedDigitStars, `stars`) of its own extent, so that the pieces of a star,
// matched by index across its digits, agree in prime; one with no such atom
// has its own, nondecreasing. A digit's primes are the pieces its states
// stand for.
SmallVector<SmallVector<uint64_t>>
digitPrimesOf(const StepGraph &graph, const llvm::IntEqClasses &stars,
              const Opinion &opinion);

// The opinion that `occurrence` of a step induces on its key: per axis, the
// primes of its digits in turn. `primes` are the step's digit primes
// (digitPrimesOf).
Opinion childOpinionOf(const StepGraph::Occurrence &occurrence,
                       ArrayRef<SmallVector<uint64_t>> primes);

// The key axes that tensors carry on each side, in order of first appearance.
struct KeySides {
  SmallVector<size_t> inputs, outputs;
};

KeySides keySidesOf(OperatorAxesAttr roles);

// The indexes of the rule steps of `key` among its steps.
SmallVector<unsigned> ruleStepIndexesOf(BottomUpExpander &expander, KeyId key);

// The digits of a step's graph joined into stars: the digits that one piece of
// the operator's index space takes through the step. Paired dimensions (a dft's
// or a relayout's input and output dimensions) join their digits. A digit that
// several occurrences share is already one digit. Query with findLeader().
llvm::IntEqClasses pairedDigitStars(BottomUpExpander &expander,
                                    const StepGraph &graph);

// A dense matrix of event counts, row-major, with kImpossible where no
// events can achieve the transition.
class EventMatrix {
public:
  static constexpr unsigned kImpossible = std::numeric_limits<unsigned>::max();

  EventMatrix() = default;
  EventMatrix(size_t rows, size_t columns)
      : columns(columns), events(rows * columns, kImpossible) {}

  size_t numRows() const { return columns == 0 ? 0 : events.size() / columns; }
  size_t numColumns() const { return columns; }
  unsigned &at(size_t row, size_t column) {
    return events[row * columns + column];
  }
  unsigned at(size_t row, size_t column) const {
    return events[row * columns + column];
  }

  // The min-plus product: the fewest events over the two matrices in turn,
  // through any state between them.
  EventMatrix compose(const EventMatrix &next) const;

  bool operator==(const EventMatrix &other) const {
    return columns == other.columns && events == other.events;
  }

private:
  size_t columns = 0;
  SmallVector<unsigned> events;
};

// The event table of a key: the fewest events a mesh digit needs over the
// key's operator when it holds one sub-digit (or none) of the input and one
// of the output, as the fewest over all of the key's derivations.
//
// A key axis on the input side contributes its sub-digits as rows, one on the
// output side as columns; an axis on both sides is in both. Rows and columns
// are major-first within an axis, axes in order of first appearance on the
// side, and a final row and column stand for none: the mesh digit holds no
// sub-digit there (it is replicated, or holds a digit of the batch the key
// peeled). The sub-digits of an axis are those its opinion gives it together
// with those the key's applications give it (see SubDigit).
struct Table {
  static constexpr unsigned kImpossible = EventMatrix::kImpossible;

  SmallVector<SubDigit> inputs, outputs;
  // (inputs.size() + 1) x (outputs.size() + 1).
  EventMatrix events;

  size_t noneInput() const { return inputs.size(); }
  size_t noneOutput() const { return outputs.size(); }
  // The row of the input sub-digit `held` (the none row for nullopt); nullopt
  // when the key's input has no such sub-digit.
  std::optional<size_t> rowOf(const std::optional<SubDigit> &held) const {
    return indexOf(inputs, held, noneInput());
  }
  // The column of the output sub-digit `held`, likewise.
  std::optional<size_t> columnOf(const std::optional<SubDigit> &held) const {
    return indexOf(outputs, held, noneOutput());
  }
  unsigned at(size_t input, size_t output) const {
    return events.at(input, output);
  }

private:
  static std::optional<size_t> indexOf(ArrayRef<SubDigit> list,
                                       const std::optional<SubDigit> &held,
                                       size_t none) {
    if (!held)
      return none;
    const SubDigit *found = llvm::find(list, *held);
    if (found == list.end())
      return std::nullopt;
    return found - list.begin();
  }
};

// The event table of `key`'s base step alone, over the rows and columns of
// `shape` (the key's table). A pair of ends costs 0 events exactly when the
// base step holds them as they are.
Table baseStepTable(const Table &shape, const PropagationKey &key);

// The sum of two event counts, kImpossible when either is.
unsigned addEvents(unsigned lhs, unsigned rhs);

class StructureCache;

// A star piece of a step (see pairedDigitStars): the star's leader and the
// index of the piece within the digits that carry it. It names the same piece
// on every tensor of the step.
using StarPiece = std::pair<unsigned, size_t>;

// The events a mesh digit needs in the stages of one application on either
// side of one of its relayouts: the products of the stage's occurrence
// matrices over the step's states (as minInApplication composes them), unlike
// a key's table, which is the fewest over all of the key's derivations. A
// digit that a stage cannot carry, or that it can only carry as batch, cannot
// be introduced by it.
class StageEvents {
public:
  // `opinion` is the one the application's key is read as.
  StageEvents(DerivationCache::Access &derivation, StructureCache &structures,
              const Application &application, const Opinion &opinion,
              unsigned relayout);

  // The fewest events through the stages before the relayout, from the key's
  // input sub-digit `input` (nullopt for none) to `piece` on the relayout's
  // input tensor (nullopt for none). kImpossible when no events can.
  unsigned toBreak(std::optional<SubDigit> input,
                   std::optional<StarPiece> piece) const;
  // The fewest events through the stages after the relayout, from `piece` on
  // the relayout's output tensor to the key's output sub-digit `output`.
  unsigned fromBreak(std::optional<StarPiece> piece,
                     std::optional<SubDigit> output) const;

private:
  // The state of none in `before` and `after`, which are over the states of the
  // application's step.
  unsigned none;
  EventMatrix before, after;
  // The states of the key's sub-digits that the step's atoms are made of.
  std::map<SubDigit, unsigned> subDigitStates;
  // The states of the star pieces on the relayout's input and output tensors.
  std::map<StarPiece, unsigned> beforeStates, afterStates;
};

// A summary of the rule steps of a key.
struct Structure {
  // The key's rule steps, base step excluded.
  size_t applicationCount = 0;
  // At most kSelectedPerRule applications of each rule, in step order.
  SmallVector<Application> selected;
};

// The most applications of one rule that a Structure keeps.
inline constexpr unsigned kSelectedPerRule = 3;
// The most classes a selected application may have; more is a fatal error.
inline constexpr unsigned kMaxClasses = 6;

// The structures of the keys of one expander, memoised on a KeyId and the
// opinion it is read as. It lives on the DistributedDialect beside the
// DerivationCache, whose expander it reads; callers pass their access to that
// cache, which holds its lock for them.
class StructureCache {
public:
  // The structure of `key` read as `opinion`, built on first use. References
  // stay valid for the life of the cache.
  const Structure &structure(DerivationCache::Access &derivation, KeyId key,
                             const Opinion &opinion);

  // The event table of `key` read as `opinion`, over all of its derivations
  // including the applications structure() does not select. Built on first use
  // together with those of the keys its applications use (each read as the
  // opinion the application's digits give it), and without their structures.
  // The key's kind must be a registered grammar kind: only those have a
  // signature to build a base step from. A key that reaches itself is a fatal
  // error.
  const Table &table(DerivationCache::Access &derivation, KeyId key,
                     const Opinion &opinion);

private:
  Table buildTable(DerivationCache::Access &derivation, KeyId key,
                   const Opinion &opinion);

  std::map<std::pair<KeyId, Opinion>, Structure> memo;
  std::map<std::pair<KeyId, Opinion>, Table> tables;
  // The keys whose tables are being built, innermost last.
  SmallVector<KeyId> tabling;
};

// Every application of `key` read as `opinion`, in step order, built the way
// structure() builds the ones it selects.
SmallVector<Application> allApplications(BottomUpExpander &expander, KeyId key,
                                         const Opinion &opinion);

// The cache of the DistributedDialect, which must be loaded in `context`.
StructureCache &getStructureCache(MLIRContext *context);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERINGSEARCH_STRUCTURE_H
