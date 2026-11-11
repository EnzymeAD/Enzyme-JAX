#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Structure.h"

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"

#include "llvm/ADT/IntEqClasses.h"

#include <map>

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
constexpr StringLiteral kRelayoutKind = "relayout";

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

// The sub-digits of each atom of key axis `axis`, whose extent is `extent`
// and whose atoms have the given extents (major-first): see SubDigit.
SmallVector<SmallVector<SubDigit>>
subDigitsOfAtoms(size_t axis, uint64_t extent, ArrayRef<uint64_t> atomExtents) {
  SmallVector<uint64_t> canonicalExtents = getPrimeFactors(extent);
  FailureOr<SmallVector<axis::AxisAtom>> canonical =
      axis::applyCutsSorted(extent, axis::digitStrides(canonicalExtents));
  assert(succeeded(canonical) && "prime strides are a divisibility chain");
  SmallVector<uint64_t> atomStrides = axis::digitStrides(atomExtents);

  SmallVector<SmallVector<SubDigit>> subDigits;
  for (auto [atomExtent, atomStride] :
       llvm::zip_equal(atomExtents, atomStrides)) {
    SmallVector<SubDigit> &pieces = subDigits.emplace_back();
    if (fallsOnBorders(*canonical, atomExtent, atomStride)) {
      axis::AtomRange range =
          axis::getFactorAtomRange(*canonical, atomExtent, atomStride);
      for (axis::AxisAtom atom :
           ArrayRef(*canonical).slice(range.first, range.count))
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

// The step's classes: the sub-digits of the key's axes grouped by the role
// tuple of their atom's root star.
SmallVector<Class> classesOf(BottomUpExpander &expander, StepRef step,
                             const StepGraph &graph, DigitStars &stars) {
  ArrayRef<int64_t> axisExtents =
      expander.key(step.key).getRoles().getAxisExtents();
  SmallVector<Class> classes;
  DenseMap<DigitId, RoleTuple> roleTuples;
  for (auto [axis, digits] : llvm::enumerate(graph.external)) {
    SmallVector<uint64_t> atomExtents = llvm::map_to_vector(
        digits, [&](DigitId digit) { return graph.digitExtents[digit]; });
    SmallVector<SmallVector<SubDigit>> subDigits =
        subDigitsOfAtoms(axis, axisExtents[axis], atomExtents);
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
  DigitStars stars(graph.digitExtents.size());
  for (const StepGraph::Occurrence &occurrence : graph.occurrences)
    joinPairedDigits(stars, graph, occurrence, expander.key(occurrence.key));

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
// checked: nothing reads their classes.
void checkClassCount(const Application &application) {
  if (application.classes.size() > kMaxClasses)
    llvm::report_fatal_error(
        "not yet implemented: coarsening a structure with more than " +
        Twine(kMaxClasses) + " classes (found " +
        Twine(application.classes.size()) + ")");
}

} // namespace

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
  SmallVector<unsigned> ruleStepIndexes;
  for (auto [index, step] : llvm::enumerate(expander.steps(key)))
    if (!step.isBase())
      ruleStepIndexes.push_back(index);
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
