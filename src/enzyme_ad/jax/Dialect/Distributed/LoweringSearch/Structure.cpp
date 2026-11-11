#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Structure.h"

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"

#include "llvm/ADT/IntEqClasses.h"

#include <map>
#include <set>

namespace mlir::enzyme::distributed {

namespace {

// The digits of a step are joined into stars by a union-find (see
// joinPairedDigits). A star is the digits that one piece of the operator's
// index space takes through the step, such as a dft block's input digit, its
// output digit on the middle axis, and the output digit it becomes after the
// relayout. A star that holds a digit of the step's external axes is a root
// star; it stands for the key's digits it holds. Digits that two tensors or
// occurrences share are one node already, so only the kind pairings below
// join them. Stars are never compressed, so findLeader() is always valid.
using DigitStars = llvm::IntEqClasses;

// Kind names the structure treats specially.
constexpr StringLiteral kDftKind = "dft";

// Whether the kind's roles pair input dimension i with output dimension i,
// digit for digit: a dft's transformed dimensions, and a relayout's, which
// moves each dimension's digits to the same dimension of another layout.
bool pairsDimensions(StringRef kind) {
  return kind == kDftKind || kind == kRelayoutKind;
}

// The digits of `occurrence`'s axes in `dimension`, major-first.
SmallVector<DigitId> digitsOfDimension(const StepGraph::Occurrence &occurrence,
                                       sdy::DimMappingAttr dimension) {
  SmallVector<DigitId> digits;
  for (int64_t axis : dimension.getFactorIndices())
    llvm::append_range(digits, occurrence.axes[axis]);
  return digits;
}

// Joins the digits the occurrence's kind pairs, by aligning each input
// dimension's digits with its output dimension's.
void joinPairedDigits(DigitStars &stars, const StepGraph &graph,
                      const StepGraph::Occurrence &occurrence,
                      const PropagationKey &key) {
  if (!pairsDimensions(key.getKind().getValue()))
    return;
  OperatorAxesAttr roles = key.getRoles();
  ArrayRef<sdy::DimMappingAttr> inputDims =
      roles.getMappings(/*isResult=*/false).front().getDimMappings();
  ArrayRef<sdy::DimMappingAttr> outputDims =
      roles.getMappings(/*isResult=*/true).front().getDimMappings();
  assert(inputDims.size() == outputDims.size() &&
         "a paired kind has the same number of input and output dimensions");
  auto extentsOf = [&](ArrayRef<DigitId> digits) {
    return llvm::map_to_vector(
        digits, [&](DigitId digit) { return graph.digitExtents[digit]; });
  };
  for (auto [inputDim, outputDim] : llvm::zip_equal(inputDims, outputDims)) {
    SmallVector<DigitId> input = digitsOfDimension(occurrence, inputDim);
    SmallVector<DigitId> output = digitsOfDimension(occurrence, outputDim);
    for (const axis::ExtentPiece &piece :
         axis::alignExtents(extentsOf(input), extentsOf(output))) {
      DigitId anchor = input[piece.lhs.front().extentIdx];
      for (const axis::SplitExtentSlice &slice : piece.lhs)
        stars.join(anchor, input[slice.extentIdx]);
      for (const axis::SplitExtentSlice &slice : piece.rhs)
        stars.join(anchor, output[slice.extentIdx]);
    }
  }
}

// The AxisSignature::Kind bit in OccurrenceRole::signatureKinds.
unsigned signatureKindBit(const AxisSignature &signature) {
  return 1u << static_cast<unsigned>(signature.getKind());
}

// The role at `occurrence` of the star whose leader is `root`.
OccurrenceRole roleAt(BottomUpExpander &expander, const StepGraph &graph,
                      DigitStars &stars, DigitId root,
                      const StepGraph::Occurrence &occurrence) {
  auto inStar = [&](DigitId digit) { return stars.findLeader(digit) == root; };
  ArrayRef<AxisSignature> signatures =
      expander.key(occurrence.key).getSpec().description.signature.axes;
  OccurrenceRole role;
  for (auto [axis, digits] : llvm::enumerate(occurrence.axes)) {
    if (!llvm::any_of(digits, inStar))
      continue;
    ++role.uses;
    role.signatureKinds |= signatureKindBit(signatures[axis]);
  }
  if (role.uses != 0) {
    role.kind = OccurrenceRole::Kind::Used;
    role.uses = std::min(role.uses, 2u);
    return role;
  }
  for (int64_t index = 0, count = occurrence.tensorIndices.size();
       index < count; ++index)
    if (llvm::any_of(replicatedDigits(graph, occurrence, index), inStar)) {
      role.kind = OccurrenceRole::Kind::Batch;
      return role;
    }
  return role;
}

// The role of the star whose leader is `root` at every occurrence of the step.
RoleTuple roleTupleOf(BottomUpExpander &expander, const StepGraph &graph,
                      DigitStars &stars, DigitId root) {
  return llvm::map_to_vector(
      graph.occurrences, [&](const StepGraph::Occurrence &occurrence) {
        return roleAt(expander, graph, stars, root, occurrence);
      });
}

// Whether an atom of extent `extent` and stride `stride` starts and ends where
// canonical atoms do, so that it is a run of them.
bool fallsOnBorders(ArrayRef<axis::AxisAtom> canonical, uint64_t extent,
                    uint64_t stride) {
  auto isBorder = [&](uint64_t border) {
    return llvm::any_of(canonical, [&](axis::AxisAtom atom) {
      return atom.stride == border || atom.stride * atom.extent == border;
    });
  };
  return isBorder(stride) && isBorder(stride * extent);
}

// The canonical atoms of an axis of extent `extent`: its prime factors,
// nondecreasing major-first.
SmallVector<axis::AxisAtom> canonicalAtoms(uint64_t extent) {
  FailureOr<SmallVector<axis::AxisAtom>> atoms = axis::applyCutsSorted(
      extent, axis::digitStrides(getPrimeFactors(extent)));
  assert(succeeded(atoms) && "prime strides are a divisibility chain");
  return *atoms;
}

} // namespace

// The sub-digits of each atom of key axis `axis`, whose extent is `extent`
// and whose atoms have the given extents (major-first): see SubDigit.
SmallVector<SmallVector<SubDigit>>
subDigitsOfAtoms(size_t axis, uint64_t extent, ArrayRef<uint64_t> atomExtents) {
  SmallVector<axis::AxisAtom> canonical = canonicalAtoms(extent);
  SmallVector<uint64_t> atomStrides = axis::digitStrides(atomExtents);

  SmallVector<SmallVector<SubDigit>> subDigits;
  for (auto [atomExtent, atomStride] :
       llvm::zip_equal(atomExtents, atomStrides)) {
    SmallVector<SubDigit> &pieces = subDigits.emplace_back();
    if (fallsOnBorders(canonical, atomExtent, atomStride)) {
      axis::AtomRange range =
          axis::getFactorAtomRange(canonical, atomExtent, atomStride);
      for (axis::AxisAtom atom :
           ArrayRef(canonical).slice(range.first, range.count))
        pieces.push_back({axis, atom.stride, atom.extent});
      continue;
    }
    SmallVector<uint64_t> primes = getPrimeFactors(atomExtent);
    for (auto [prime, stride] :
         llvm::zip_equal(primes, axis::digitStrides(primes)))
      pieces.push_back({axis, atomStride * stride, prime});
  }
  return subDigits;
}

llvm::IntEqClasses pairedDigitStars(BottomUpExpander &expander,
                                    const StepGraph &graph) {
  DigitStars stars(graph.digitExtents.size());
  for (const StepGraph::Occurrence &occurrence : graph.occurrences)
    joinPairedDigits(stars, graph, occurrence, expander.key(occurrence.key));
  return stars;
}

// The sub-digits of each atom of key axis `axis` of the step whose graph is
// `graph`.
SmallVector<SmallVector<SubDigit>> atomSubDigits(const StepGraph &graph,
                                                 ArrayRef<int64_t> axisExtents,
                                                 size_t axis) {
  SmallVector<uint64_t> atomExtents =
      llvm::map_to_vector(graph.external[axis], [&](DigitId digit) {
        return graph.digitExtents[digit];
      });
  return subDigitsOfAtoms(axis, axisExtents[axis], atomExtents);
}

namespace {

// The step's classes: the sub-digits of the key's axes grouped by the role
// tuple of their atom's root star.
SmallVector<Class> classesOf(BottomUpExpander &expander, StepRef step,
                             const StepGraph &graph, DigitStars &stars) {
  ArrayRef<int64_t> axisExtents =
      expander.key(step.key).getRoles().getAxisExtents();
  SmallVector<Class> classes;
  DenseMap<DigitId, RoleTuple> roleTuples;
  for (auto [axis, digits] : llvm::enumerate(graph.external)) {
    SmallVector<SmallVector<SubDigit>> subDigits =
        atomSubDigits(graph, axisExtents, axis);
    std::optional<size_t> previousClass;
    for (auto [digit, pieces] : llvm::zip_equal(digits, subDigits)) {
      // An atom of extent 1 has no pieces and belongs to no class.
      if (pieces.empty())
        continue;
      DigitId root = stars.findLeader(digit);
      auto cached = roleTuples.find(root);
      if (cached == roleTuples.end())
        cached =
            roleTuples
                .try_emplace(root, roleTupleOf(expander, graph, stars, root))
                .first;
      const RoleTuple &role = cached->second;
      auto found = llvm::find_if(
          classes, [&](const Class &cls) { return cls.role == role; });
      if (found == classes.end()) {
        found = classes.insert(classes.end(), Class{role, {}});
        found->members.resize(axisExtents.size());
      }
      size_t classIndex = found - classes.begin();
      SmallVector<Run> &runs = found->members[axis];
      for (SubDigit piece : pieces) {
        if (previousClass != classIndex || runs.empty())
          runs.emplace_back();
        runs.back().push_back(piece);
        previousClass = classIndex;
      }
    }
  }
  return classes;
}

// The application of one rule step, whose graph is `graph`: its classes and
// breaks.
Application buildApplication(BottomUpExpander &expander, StepRef step,
                             const StepGraph &graph) {
  DigitStars stars = pairedDigitStars(expander, graph);

  Application application;
  application.step = step;
  application.classes = classesOf(expander, step, graph, stars);
  for (auto [index, occurrence] : llvm::enumerate(graph.occurrences))
    if (expander.key(occurrence.key).getKind() == kRelayoutKind)
      application.breaks.push_back(index);
  return application;
}

// The role tuple of each sub-digit an application's classes hold.
using RoleOf = std::map<SubDigit, const RoleTuple *>;

RoleOf roleOfSubDigits(const Application &application) {
  RoleOf roles;
  for (const Class &cls : application.classes)
    for (const SmallVector<Run> &runs : cls.members)
      for (const Run &run : runs)
        for (SubDigit digit : run)
          roles[digit] = &cls.role;
  return roles;
}

// The number of sub-digits whose role tuple differs between two applications,
// one an application lacks counting as different. Zero exactly when the two
// do the same to every sub-digit, so they build the same child keys.
size_t labelledDistance(const RoleOf &lhs, const RoleOf &rhs) {
  size_t distance = 0;
  for (const auto &[digit, role] : lhs) {
    auto other = rhs.find(digit);
    distance += other == rhs.end() || *other->second != *role;
  }
  for (const auto &entry : rhs)
    distance += lhs.count(entry.first) == 0;
  return distance;
}

// Up to this many applications, the covering is exact.
constexpr size_t kMaxExactApplications = 48;

// Selects at most kSelectedPerRule applications of one rule that cover its
// applications as tightly as possible: the ones nearest to the others, in the
// number of sub-digits that two applications treat differently. The distance
// counts sub-digits on the key's input and output axes alike.
//
// Returns indexes into `applications`, ascending. A rule with few enough
// applications is taken whole; up to kMaxExactApplications the covering is
// exact, and beyond that it is farthest-first from the most central one.
// Ties, including farthest-first ties, go to the earlier application in the
// order passed; structure() sorts them by ascending choice integers, so the
// result does not depend on the engine's step order.
SmallVector<size_t> selectApplications(ArrayRef<Application> applications) {
  size_t count = applications.size();
  if (count <= kSelectedPerRule)
    return llvm::to_vector(llvm::seq<size_t>(0, count));

  SmallVector<RoleOf> roles =
      llvm::map_to_vector(applications, roleOfSubDigits);
  SmallVector<size_t> distances(count * count);
  for (size_t lhs = 0; lhs < count; ++lhs)
    for (size_t rhs = 0; rhs < count; ++rhs)
      distances[lhs * count + rhs] = labelledDistance(roles[lhs], roles[rhs]);
  auto distance = [&](size_t lhs, size_t rhs) {
    return distances[lhs * count + rhs];
  };
  // The distance from application `from` to the nearest of `centers`.
  auto nearest = [&](size_t from, ArrayRef<size_t> centers) {
    size_t best = std::numeric_limits<size_t>::max();
    for (size_t center : centers)
      best = std::min(best, distance(from, center));
    return best;
  };

  SmallVector<size_t> selected;
  if (count <= kMaxExactApplications) {
    // The centers with the least covering radius, then the least total
    // distance to the nearest center; the first in step order among equals.
    std::pair<size_t, size_t> bestCover = {std::numeric_limits<size_t>::max(),
                                           0};
    SmallVector<size_t> current;
    auto enumerate = [&](auto &&self, size_t first) -> void {
      if (current.size() == kSelectedPerRule) {
        std::pair<size_t, size_t> cover = {0, 0};
        for (size_t from = 0; from < count; ++from) {
          size_t near = nearest(from, current);
          cover = {std::max(cover.first, near), cover.second + near};
        }
        if (cover < bestCover) {
          bestCover = cover;
          selected = current;
        }
        return;
      }
      for (size_t next = first; next < count; ++next) {
        current.push_back(next);
        self(self, next + 1);
        current.pop_back();
      }
    };
    enumerate(enumerate, 0);
    return selected;
  }

  // Farthest-first from the most central application.
  auto total = [&](size_t from) {
    size_t sum = 0;
    for (size_t other = 0; other < count; ++other)
      sum += distance(from, other);
    return sum;
  };
  size_t central = 0;
  for (size_t index = 1; index < count; ++index)
    if (total(index) < total(central))
      central = index;
  selected.push_back(central);
  while (selected.size() < kSelectedPerRule) {
    std::optional<size_t> farthest;
    for (size_t index = 0; index < count; ++index) {
      if (llvm::is_contained(selected, index))
        continue;
      if (!farthest || nearest(index, selected) > nearest(*farthest, selected))
        farthest = index;
    }
    selected.push_back(*farthest);
  }
  llvm::sort(selected);
  return selected;
}

// A selected application with more than kMaxClasses classes is a fatal error,
// as there is no fallback for merging classes. Unselected applications are not
// checked here; a consumer that expands one checks the classes it reads.
void checkClassCount(const Application &application) {
  if (application.classes.size() > kMaxClasses)
    llvm::report_fatal_error(
        "not yet implemented: coarsening a structure with more than " +
        Twine(kMaxClasses) + " classes (found " +
        Twine(application.classes.size()) + ")");
}

//===----------------------------------------------------------------------===//
// Event tables
//
// A mesh digit's journey through a key is a path of states. In an application
// the states are the prime pieces of the step's digits (its own atoms and the
// digits internal to its chain of occurrences) and none. Each occurrence's
// key table, translated into those states, says what that occurrence costs the
// digit; the product along the chain is the application's table, and a key's
// table is the elementwise least over its base step and all applications.
//===----------------------------------------------------------------------===//

// The canonical sub-digits of key axis `axis`, major-first.
SmallVector<SubDigit> canonicalSubDigits(size_t axis, uint64_t extent) {
  return llvm::map_to_vector(canonicalAtoms(extent), [&](axis::AxisAtom atom) {
    return SubDigit{axis, atom.stride, atom.extent};
  });
}

// Sorts the sub-digits of one axis major-first and drops repeats.
void sortAndUnique(SmallVector<SubDigit> &subDigits) {
  llvm::sort(subDigits, [](const SubDigit &lhs, const SubDigit &rhs) {
    return std::tie(rhs.stride, lhs.extent) < std::tie(lhs.stride, rhs.extent);
  });
  subDigits.erase(llvm::unique(subDigits), subDigits.end());
}

// A table over `axisSubDigits` (per key axis, major-first) with every entry
// impossible.
Table makeTable(const KeySides &sides,
                ArrayRef<SmallVector<SubDigit>> axisSubDigits) {
  Table table;
  for (size_t axis : sides.inputs)
    llvm::append_range(table.inputs, axisSubDigits[axis]);
  for (size_t axis : sides.outputs)
    llvm::append_range(table.outputs, axisSubDigits[axis]);
  table.events = EventMatrix(table.inputs.size() + 1, table.outputs.size() + 1);
  return table;
}

// The (row, column) pairs of `table` that a CustomTerminal kind pairs: input
// dimension i's digits with output dimension i's, digit for digit (as the
// stars pair them), where an indivisible stretch pairs all of its digits.
std::set<std::pair<size_t, size_t>> pairedDigits(const Table &table,
                                                 OperatorAxesAttr roles) {
  assert(roles.getMappings(false).size() == 1 &&
         roles.getMappings(true).size() == 1 &&
         "a paired kind has one input and one output");
  auto digitsOfDimension = [&](ArrayRef<SubDigit> subDigits,
                               sdy::DimMappingAttr dimension) {
    SmallVector<size_t> indexes;
    for (int64_t axis : dimension.getFactorIndices())
      for (auto [index, subDigit] : llvm::enumerate(subDigits))
        if (subDigit.axis == static_cast<size_t>(axis))
          indexes.push_back(index);
    return indexes;
  };
  auto extentsOf = [](ArrayRef<SubDigit> subDigits, ArrayRef<size_t> indexes) {
    return llvm::map_to_vector(
        indexes, [&](size_t index) { return subDigits[index].extent; });
  };
  std::set<std::pair<size_t, size_t>> pairs;
  for (auto [inputDimension, outputDimension] :
       llvm::zip_equal(roles.getMappings(false).front().getDimMappings(),
                       roles.getMappings(true).front().getDimMappings())) {
    SmallVector<size_t> rows = digitsOfDimension(table.inputs, inputDimension);
    SmallVector<size_t> columns =
        digitsOfDimension(table.outputs, outputDimension);
    for (const axis::ExtentPiece &piece : axis::alignExtents(
             extentsOf(table.inputs, rows), extentsOf(table.outputs, columns)))
      for (const axis::SplitExtentSlice &row : piece.lhs)
        for (const axis::SplitExtentSlice &column : piece.rhs)
          pairs.insert({rows[row.extentIdx], columns[column.extentIdx]});
  }
  return pairs;
}

// Fills `table` with the base step's events, from the key's AxisSignatures:
// - Local: no sub-digit can be held at either end;
// - Parallel: the same sub-digit can be held at both ends for free, and
//   nothing else can (including holding none against a sub-digit);
// - CustomTerminal: a paired sub-digit costs nothing, any other pair 1,
//   including to or from none.
// Holding none throughout is free.
void fillBaseStep(Table &table, const PropagationKey &key) {
  ArrayRef<AxisSignature> signatures = key.getSpec().description.signature.axes;
  bool pairsCustomTerminal = false;
  for (const AxisSignature &signature : signatures) {
    switch (signature.getKind()) {
    case AxisSignature::Kind::Local:
    case AxisSignature::Kind::Parallel:
      break;
    case AxisSignature::Kind::CustomTerminal:
      pairsCustomTerminal = true;
      break;
    case AxisSignature::Kind::Reduce:
    case AxisSignature::Kind::Custom:
      llvm::report_fatal_error(
          "not yet implemented: event tables of a key with a reduce or custom "
          "axis");
    }
  }
  std::set<std::pair<size_t, size_t>> paired;
  if (pairsCustomTerminal)
    paired = pairedDigits(table, key.getRoles());

  auto kindAt = [&](ArrayRef<SubDigit> subDigits, size_t index) {
    return signatures[subDigits[index].axis].getKind();
  };
  for (size_t row = 0; row <= table.noneInput(); ++row) {
    for (size_t column = 0; column <= table.noneOutput(); ++column) {
      bool rowIsNone = row == table.noneInput();
      bool columnIsNone = column == table.noneOutput();
      unsigned &events = table.events.at(row, column);
      if (rowIsNone && columnIsNone) {
        events = 0;
        continue;
      }
      std::optional<AxisSignature::Kind> rowKind, columnKind;
      if (!rowIsNone)
        rowKind = kindAt(table.inputs, row);
      if (!columnIsNone)
        columnKind = kindAt(table.outputs, column);
      if (rowKind == AxisSignature::Kind::Local ||
          columnKind == AxisSignature::Kind::Local)
        continue;
      if (rowKind == AxisSignature::Kind::Parallel ||
          columnKind == AxisSignature::Kind::Parallel) {
        if (!rowIsNone && !columnIsNone &&
            table.inputs[row] == table.outputs[column])
          events = 0;
        continue;
      }
      events = paired.count({row, column}) ? 0 : 1;
    }
  }
}

// The states a mesh digit can be in over one application's step: each prime
// piece of each of the step's digits, and none. A piece is addressed like a
// SubDigit within its digit: the digit's own primes, nondecreasing
// major-first, at the strides they give each other.
class StepStates {
public:
  explicit StepStates(const StepGraph &graph) : graph(graph) {
    for (uint64_t extent : graph.digitExtents) {
      SmallVector<uint64_t> primes = getPrimeFactors(extent);
      firstState.push_back(count);
      count += primes.size();
      pieceStrides.push_back(axis::digitStrides(primes));
      piecePrimes.push_back(std::move(primes));
    }
  }

  unsigned none() const { return count; }
  unsigned size() const { return count + 1; }
  size_t numPieces(DigitId digit) const { return piecePrimes[digit].size(); }
  unsigned state(DigitId digit, size_t piece) const {
    return firstState[digit] + piece;
  }

  // The state of `subDigit`, a sub-digit of a key axis whose atoms are
  // `axisDigits`, if it is a piece of one of them. A mixed-radix axis can
  // have sub-digits that straddle atoms, which no state stands for.
  std::optional<unsigned> stateOf(ArrayRef<DigitId> axisDigits,
                                  SubDigit subDigit) const {
    SmallVector<uint64_t> atomExtents = llvm::map_to_vector(
        axisDigits, [&](DigitId digit) { return graph.digitExtents[digit]; });
    for (auto [digit, atomStride] :
         llvm::zip_equal(axisDigits, axis::digitStrides(atomExtents))) {
      uint64_t atomExtent = graph.digitExtents[digit];
      if (subDigit.stride < atomStride ||
          subDigit.stride >= atomStride * atomExtent ||
          subDigit.stride % atomStride != 0)
        continue;
      uint64_t localStride = subDigit.stride / atomStride;
      for (size_t piece = 0; piece < numPieces(digit); ++piece)
        if (pieceStrides[digit][piece] == localStride &&
            piecePrimes[digit][piece] == subDigit.extent)
          return state(digit, piece);
      return std::nullopt;
    }
    return std::nullopt;
  }

private:
  const StepGraph &graph;
  unsigned count = 0;
  SmallVector<unsigned> firstState;
  SmallVector<SmallVector<uint64_t>> piecePrimes, pieceStrides;
};

// The states of the digits that `occurrence` carries as batch on both its
// input and its output tensor.
SmallVector<unsigned> batchStatesOf(const StepStates &states,
                                    const StepGraph &graph,
                                    const StepGraph::Occurrence &occurrence) {
  assert(occurrence.tensorIndices.size() == 2 &&
         "an occurrence in a chain has one input and one output");
  axis::AtomSet inputBatch = replicatedDigits(graph, occurrence, 0);
  axis::AtomSet outputBatch = replicatedDigits(graph, occurrence, 1);
  SmallVector<unsigned> batch;
  for (DigitId digit : inputBatch)
    if (llvm::is_contained(outputBatch, digit))
      for (size_t piece = 0; piece < states.numPieces(digit); ++piece)
        batch.push_back(states.state(digit, piece));
  return batch;
}

// The table of an occurrence's key, and whether the key has rule steps.
struct OccurrenceTable {
  const Table &table;
  bool hasRules;
};

// What `occurrence` costs a mesh digit between any two states of the step:
// its key's table with the sub-digits translated into states, a digit it
// carries as batch passing unchanged, and everything else impossible.
//
// A sub-digit of the key that no state stands for is dropped. For a key with
// rule steps this is a layout that holds a sub-digit that an application's
// cuts split, which is unavailable to that application. A key without rule
// steps has only canonical sub-digits, which the digits of its axes always
// translate while their primes are nondecreasing major-first, so a drop there
// is a bug.
//
// Batch states pass through at 0 only: they are not mapped through the key's
// none row or column.
EventMatrix occurrenceMatrix(const StepStates &states, const StepGraph &graph,
                             const StepGraph::Occurrence &occurrence,
                             OccurrenceTable child) {
  const Table &key = child.table;
  auto translate = [&](ArrayRef<SubDigit> subDigits) {
    SmallVector<std::optional<unsigned>> translated =
        llvm::map_to_vector(subDigits, [&](SubDigit subDigit) {
          std::optional<unsigned> state =
              states.stateOf(occurrence.axes[subDigit.axis], subDigit);
          assert((state || child.hasRules) &&
                 "a key without rule steps translates all of its sub-digits");
          return state;
        });
    translated.push_back(states.none());
    return translated;
  };
  SmallVector<std::optional<unsigned>> rows = translate(key.inputs);
  SmallVector<std::optional<unsigned>> columns = translate(key.outputs);

  EventMatrix matrix(states.size(), states.size());
  for (auto [row, from] : llvm::enumerate(rows))
    for (auto [column, to] : llvm::enumerate(columns))
      if (from && to)
        matrix.at(*from, *to) =
            std::min(matrix.at(*from, *to), key.at(row, column));
  for (unsigned state : batchStatesOf(states, graph, occurrence))
    matrix.at(state, state) = 0;
  return matrix;
}

// Lowers each entry of `table` to the fewest events the application gives:
// the product of the tables of its occurrences, in IR order, from the states
// of the step's input digits to those of its output digits. `occurrenceTables`
// are the tables of the occurrences' keys, in occurrence order.
void minInApplication(Table &table, const KeySides &sides,
                      const StepGraph &graph,
                      ArrayRef<SmallVector<SmallVector<SubDigit>>> external,
                      ArrayRef<OccurrenceTable> occurrenceTables) {
  assert(graph.inputs.size() == 1 && graph.outputs.size() == 1 &&
         "a step with an occurrence chain has one input and one output");
  assert(
      graph.occurrences.front().tensorIndices.front() == graph.inputs.front() &&
      graph.occurrences.back().tensorIndices.back() == graph.outputs.front() &&
      "the occurrences run from the step's input to its output");
  for (size_t index = 1; index < graph.occurrences.size(); ++index)
    assert(graph.occurrences[index - 1].tensorIndices.back() ==
               graph.occurrences[index].tensorIndices.front() &&
           "each occurrence's output is the next one's input");
  StepStates states(graph);
  // The step's external digit pieces on one side with the table index and
  // state of each, then none.
  auto endpoints = [&](ArrayRef<size_t> axes, ArrayRef<SubDigit> subDigits) {
    SmallVector<std::pair<size_t, unsigned>> found;
    for (size_t axis : axes)
      for (auto [digit, pieces] :
           llvm::zip_equal(graph.external[axis], external[axis])) {
        assert(pieces.size() == states.numPieces(digit) &&
               "an atom's sub-digits are its digit's prime pieces");
        for (auto [piece, subDigit] : llvm::enumerate(pieces)) {
          const SubDigit *held = llvm::find(subDigits, subDigit);
          assert(held != subDigits.end() && "the table holds every sub-digit");
          found.emplace_back(held - subDigits.begin(),
                             states.state(digit, piece));
        }
      }
    found.emplace_back(subDigits.size(), states.none());
    return found;
  };
  auto rows = endpoints(sides.inputs, table.inputs);
  auto columns = endpoints(sides.outputs, table.outputs);

  EventMatrix path(rows.size(), states.size());
  for (auto [row, endpoint] : llvm::enumerate(rows))
    path.at(row, endpoint.second) = 0;
  for (auto [occurrence, occurrenceTable] :
       llvm::zip_equal(graph.occurrences, occurrenceTables))
    path = path.compose(
        occurrenceMatrix(states, graph, occurrence, occurrenceTable));

  for (auto [row, rowEndpoint] : llvm::enumerate(rows))
    for (auto [column, columnEndpoint] : llvm::enumerate(columns)) {
      unsigned &events =
          table.events.at(rowEndpoint.first, columnEndpoint.first);
      events = std::min(events, path.at(row, columnEndpoint.second));
    }
}

// The tables of the keys of `graph`'s occurrences, in occurrence order.
SmallVector<OccurrenceTable>
occurrenceTablesOf(StructureCache &structures,
                   DerivationCache::Access &derivation,
                   const StepGraph &graph) {
  return llvm::map_to_vector(
      graph.occurrences, [&](const StepGraph::Occurrence &occurrence) {
        return OccurrenceTable{
            structures.table(derivation, occurrence.key),
            !ruleStepIndexesOf(derivation.expander, occurrence.key).empty()};
      });
}

// The product of the occurrence matrices of `occurrences`, in order, over the
// states of the step: the identity when there are none.
EventMatrix stageMatrix(const StepStates &states, const StepGraph &graph,
                        ArrayRef<StepGraph::Occurrence> occurrences,
                        ArrayRef<OccurrenceTable> occurrenceTables) {
  EventMatrix product(states.size(), states.size());
  for (unsigned state = 0; state < states.size(); ++state)
    product.at(state, state) = 0;
  for (auto [occurrence, occurrenceTable] :
       llvm::zip_equal(occurrences, occurrenceTables))
    product = product.compose(
        occurrenceMatrix(states, graph, occurrence, occurrenceTable));
  return product;
}

} // namespace

StageEvents::StageEvents(DerivationCache::Access &derivation,
                         StructureCache &structures,
                         const Application &application, unsigned relayout) {
  BottomUpExpander &expander = derivation.expander;
  const StepGraph &graph = expander.graph(application.step);
  ArrayRef<int64_t> axisExtents =
      expander.key(application.step.key).getRoles().getAxisExtents();
  StepStates states(graph);
  none = states.none();

  // The states of the key's sub-digits that the step's atoms are made of.
  for (size_t axis = 0; axis < axisExtents.size(); ++axis)
    for (auto [digit, pieces] : llvm::zip_equal(
             graph.external[axis], atomSubDigits(graph, axisExtents, axis)))
      for (auto [piece, subDigit] : llvm::enumerate(pieces))
        subDigitStates.try_emplace(subDigit, states.state(digit, piece));

  // The states of the star pieces on the relayout's two tensors.
  llvm::IntEqClasses stars = pairedDigitStars(expander, graph);
  auto addStarPieces = [&](unsigned tensor,
                           std::map<StarPiece, unsigned> &pieces) {
    for (DigitId digit : graph.tensors[tensor])
      for (size_t piece = 0; piece < states.numPieces(digit); ++piece) {
        [[maybe_unused]] auto [found, fresh] = pieces.try_emplace(
            {stars.findLeader(digit), piece}, states.state(digit, piece));
        assert(fresh && "a star piece has one digit per tensor");
      }
  };
  const StepGraph::Occurrence &occurrence = graph.occurrences[relayout];
  addStarPieces(occurrence.tensorIndices.front(), beforeStates);
  addStarPieces(occurrence.tensorIndices.back(), afterStates);

  SmallVector<OccurrenceTable> occurrenceTables =
      occurrenceTablesOf(structures, derivation, graph);
  ArrayRef<StepGraph::Occurrence> occurrences = graph.occurrences;
  before = stageMatrix(states, graph, occurrences.take_front(relayout),
                       ArrayRef(occurrenceTables).take_front(relayout));
  after = stageMatrix(states, graph, occurrences.drop_front(relayout + 1),
                      ArrayRef(occurrenceTables).drop_front(relayout + 1));
}

unsigned StageEvents::toBreak(std::optional<SubDigit> input,
                              std::optional<StarPiece> piece) const {
  unsigned row = none, column = none;
  if (input) {
    auto found = subDigitStates.find(*input);
    if (found == subDigitStates.end())
      return EventMatrix::kImpossible;
    row = found->second;
  }
  if (piece) {
    auto found = beforeStates.find(*piece);
    if (found == beforeStates.end())
      return EventMatrix::kImpossible;
    column = found->second;
  }
  return before.at(row, column);
}

unsigned StageEvents::fromBreak(std::optional<StarPiece> piece,
                                std::optional<SubDigit> output) const {
  unsigned row = none, column = none;
  if (piece) {
    auto found = afterStates.find(*piece);
    if (found == afterStates.end())
      return EventMatrix::kImpossible;
    row = found->second;
  }
  if (output) {
    auto found = subDigitStates.find(*output);
    if (found == subDigitStates.end())
      return EventMatrix::kImpossible;
    column = found->second;
  }
  return after.at(row, column);
}

Table baseStepTable(const Table &shape, const PropagationKey &key) {
  Table base;
  base.inputs = shape.inputs;
  base.outputs = shape.outputs;
  base.events = EventMatrix(shape.inputs.size() + 1, shape.outputs.size() + 1);
  fillBaseStep(base, key);
  return base;
}

unsigned addEvents(unsigned lhs, unsigned rhs) {
  return lhs == Table::kImpossible || rhs == Table::kImpossible
             ? Table::kImpossible
             : lhs + rhs;
}

KeySides keySidesOf(OperatorAxesAttr roles) {
  auto axesOf = [&](bool isResult) {
    SmallVector<size_t> axes;
    for (sdy::TensorMappingAttr mapping : roles.getMappings(isResult))
      for (sdy::DimMappingAttr dimension : mapping.getDimMappings())
        for (int64_t axis : dimension.getFactorIndices())
          if (!llvm::is_contained(axes, axis))
            axes.push_back(axis);
    return axes;
  };
  return {axesOf(false), axesOf(true)};
}

SmallVector<unsigned> ruleStepIndexesOf(BottomUpExpander &expander, KeyId key) {
  SmallVector<unsigned> indexes;
  for (auto [index, step] : llvm::enumerate(expander.steps(key)))
    if (!step.isBase())
      indexes.push_back(index);
  return indexes;
}

EventMatrix EventMatrix::compose(const EventMatrix &next) const {
  assert(columns == next.numRows() && "matrices compose over the same states");
  EventMatrix product(numRows(), next.columns);
  for (size_t row = 0, rows = numRows(); row < rows; ++row)
    for (size_t middle = 0; middle < columns; ++middle) {
      unsigned head = at(row, middle);
      if (head == kImpossible)
        continue;
      for (size_t column = 0; column < next.columns; ++column) {
        unsigned total = addEvents(head, next.at(middle, column));
        product.at(row, column) = std::min(product.at(row, column), total);
      }
    }
  return product;
}

Table StructureCache::buildTable(DerivationCache::Access &derivation,
                                 KeyId key) {
  BottomUpExpander &expander = derivation.expander;
  const PropagationKey &propagationKey = expander.key(key);
  assert(getGrammarRegistry(propagationKey.getKind().getContext())
             .lookup(propagationKey.getKind().getValue()) &&
         "tables are only built for registered kinds");
  OperatorAxesAttr roles = propagationKey.getRoles();
  ArrayRef<int64_t> axisExtents = roles.getAxisExtents();
  KeySides sides = keySidesOf(roles);

  SmallVector<const StepGraph *> graphs =
      expander.graphs(key, ruleStepIndexesOf(expander, key));
  // Per application, per key axis, the sub-digits of each atom.
  SmallVector<SmallVector<SmallVector<SmallVector<SubDigit>>>> externals;
  SmallVector<SmallVector<SubDigit>> axisSubDigits;
  for (size_t axis = 0; axis < axisExtents.size(); ++axis)
    axisSubDigits.push_back(canonicalSubDigits(axis, axisExtents[axis]));
  for (const StepGraph *graph : graphs) {
    auto &external = externals.emplace_back();
    for (size_t axis = 0; axis < axisExtents.size(); ++axis) {
      external.push_back(atomSubDigits(*graph, axisExtents, axis));
      for (const SmallVector<SubDigit> &pieces : external.back())
        llvm::append_range(axisSubDigits[axis], pieces);
    }
  }
  for (SmallVector<SubDigit> &subDigits : axisSubDigits)
    sortAndUnique(subDigits);

  Table table = makeTable(sides, axisSubDigits);
  fillBaseStep(table, propagationKey);
  for (auto [graph, external] : llvm::zip_equal(graphs, externals))
    minInApplication(table, sides, *graph, external,
                     occurrenceTablesOf(*this, derivation, *graph));
  return table;
}

const Table &StructureCache::table(DerivationCache::Access &derivation,
                                   KeyId key) {
  auto found = tables.find(key);
  if (found != tables.end())
    return found->second;
  if (llvm::is_contained(tabling, key))
    llvm::report_fatal_error("the table of a key reaches the key itself");
  tabling.push_back(key);
  Table built = buildTable(derivation, key);
  tabling.pop_back();
  return tables.emplace(key, std::move(built)).first->second;
}

SmallVector<Application> allApplications(BottomUpExpander &expander,
                                         KeyId key) {
  SmallVector<unsigned> indexes = ruleStepIndexesOf(expander, key);
  SmallVector<const StepGraph *> graphs = expander.graphs(key, indexes);
  return llvm::map_to_vector(
      llvm::zip_equal(indexes, graphs), [&](auto indexAndGraph) {
        auto [index, graph] = indexAndGraph;
        return buildApplication(expander, StepRef{key, index}, *graph);
      });
}

const Structure &StructureCache::structure(DerivationCache::Access &derivation,
                                           KeyId key) {
  auto found = memo.find(key);
  if (found != memo.end())
    return found->second;

  BottomUpExpander &expander = derivation.expander;
  // Per rule, its applications paired with the integers of the step's choice
  // (empty when the choice is not an integer array).
  using Entry = std::pair<SmallVector<int64_t>, Application>;
  std::map<RuleId, std::vector<Entry>> byRule;
  SmallVector<unsigned> ruleStepIndexes = ruleStepIndexesOf(expander, key);
  SmallVector<const StepGraph *> graphs = expander.graphs(key, ruleStepIndexes);
  for (auto [index, graph] : llvm::zip_equal(ruleStepIndexes, graphs)) {
    const Step &step = expander.step(StepRef{key, index});
    SmallVector<int64_t> choice;
    if (auto integers = dyn_cast<DenseI64ArrayAttr>(step.choice))
      choice = llvm::to_vector(integers.asArrayRef());
    byRule[*step.rule].emplace_back(
        std::move(choice),
        buildApplication(expander, StepRef{key, index}, *graph));
  }

  Structure structure;
  structure.applicationCount = ruleStepIndexes.size();
  for (auto &[rule, entries] : byRule) {
    // Ties in the selection go to the lower choice (ascending, lexicographic),
    // so the selection doesn't depend on how the engine orders its steps.
    llvm::stable_sort(entries, [](const Entry &lhs, const Entry &rhs) {
      return lhs.first < rhs.first;
    });
    SmallVector<Application> applications;
    for (Entry &entry : entries)
      applications.push_back(std::move(entry.second));
    for (size_t index : selectApplications(applications)) {
      checkClassCount(applications[index]);
      structure.selected.push_back(std::move(applications[index]));
    }
  }
  llvm::sort(structure.selected,
             [](const Application &lhs, const Application &rhs) {
               return lhs.step.index < rhs.step.index;
             });
  return memo.emplace(key, std::move(structure)).first->second;
}

StructureCache &getStructureCache(MLIRContext *context) {
  auto *dialect = context->getLoadedDialect<DistributedDialect>();
  assert(dialect && "the distributed dialect must be loaded");
  return dialect->getStructureCache();
}

} // namespace mlir::enzyme::distributed
