#include "DerivationStrings.h"

#include "src/enzyme_ad/jax/Dialect/Axis/IncrementalAxisConstraints.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <tuple>

namespace mlir::enzyme::distributed {
namespace {

using axis::AxisSymbol;
using axis::IncrementalAxisConstraints;
using Label = CanonicalString::Label;
using Overlap = CanonicalString::Overlap;

// Drops extent-1 pieces, which can't be sharded, and coalesces adjacent local
// pieces.
SmallVector<StringPiece> normalizePieces(ArrayRef<StringPiece> pieces) {
  SmallVector<StringPiece> result;
  for (const StringPiece &piece : pieces) {
    if (piece.extent == 1)
      continue;
    if (!piece.stringClass && !result.empty() && !result.back().stringClass)
      result.back().extent *= piece.extent;
    else
      result.push_back(piece);
  }
  return result;
}

// Each class's canonical number, in order of first appearance.
DenseMap<unsigned, unsigned>
numberClasses(ArrayRef<SmallVector<StringPiece>> pieces) {
  DenseMap<unsigned, unsigned> numbers;
  for (ArrayRef<StringPiece> labelPieces : pieces)
    for (const StringPiece &piece : labelPieces)
      if (piece.stringClass)
        numbers.try_emplace(*piece.stringClass, numbers.size());
  return numbers;
}

// See CanonicalString::get.
bool classesAreWellFormed(ArrayRef<SmallVector<StringPiece>> pieces) {
  DenseMap<unsigned, uint64_t> extents;
  for (ArrayRef<StringPiece> labelPieces : pieces) {
    llvm::SmallSet<unsigned, 4> seen;
    for (const StringPiece &piece : labelPieces) {
      if (!piece.stringClass)
        continue;
      if (!seen.insert(*piece.stringClass).second)
        return false;
      auto [it, inserted] =
          extents.try_emplace(*piece.stringClass, piece.extent);
      if (!inserted && it->second != piece.extent)
        return false;
    }
  }
  return true;
}

// Adds strings to a solution and reads strings back from it. Strings connect
// only through their labels: each string's classes get fresh symbols.
class StringWorkspace {
public:
  explicit StringWorkspace(IncrementalAxisConstraints &constraints)
      : constraints(constraints) {}

  // Adds the string's constraints on its labels.
  void add(const CanonicalString &value) {
    SmallVector<SmallVector<AxisSymbol>> pieceSymbols = instantiate(value);
    for (auto [index, label] : llvm::enumerate(value.getLabels()))
      if (!pieceSymbols[index].empty())
        constraints.meet({labelSymbol(label, value.getLabelExtent(index))},
                         pieceSymbols[index]);
  }

  // One symbol per piece of the string, per label: one per class, shared by
  // the class's pieces, and a local one per local piece. The string's overlaps
  // are added, but no label is identified with its pieces.
  SmallVector<SmallVector<AxisSymbol>>
  instantiate(const CanonicalString &value) {
    DenseMap<unsigned, AxisSymbol> classSymbols;
    SmallVector<SmallVector<AxisSymbol>> pieceSymbols =
        instantiatePieces(value, classSymbols);
    // A value's overlaps go in before its meets: a meet pairing two
    // overlapping digits localizes them instead of merging, while an overlap
    // added after the merge would name one symbol twice.
    for (auto [lhs, rhs] : value.getOverlaps())
      constraints.overlap({classSymbols.at(lhs), classSymbols.at(rhs)});
    // Local pieces too: canonical overlaps don't mention them, but merging one
    // with another piece of its label would repeat a digit in the label.
    for (ArrayRef<AxisSymbol> symbols : pieceSymbols)
      constraints.overlap(symbols);
    return pieceSymbols;
  }

  // The symbol of a label of the given extent, if it has one: a unit label has
  // none.
  std::optional<AxisSymbol> addLabel(Label label, uint64_t extent) {
    if (extent == 1)
      return std::nullopt;
    return labelSymbol(label, extent);
  }

  // Identifies `label` with `digits`, major-first, whose symbols are shared
  // across calls, so a digit named twice identifies what it is named for.
  void identify(Label label, ArrayRef<DigitId> digits,
                ArrayRef<uint64_t> digitExtents) {
    // A label with no pieces (extent 1) has no symbol and nothing to identify.
    auto it = labels.find(label);
    if (it == labels.end()) {
      assert(llvm::all_of(
                 digits,
                 [&](DigitId digit) { return digitExtents[digit] == 1; }) &&
             "a unit label's digits are unit");
      return;
    }
    SmallVector<AxisSymbol> symbols;
    for (DigitId digit : digits)
      if (digitExtents[digit] != 1)
        symbols.push_back(digitSymbol(digit, digitExtents[digit]));
    constraints.meet({it->second}, symbols);
  }

  // The string the constraints leave on `targets` of the workspace's labels.
  CanonicalString readBack(ArrayRef<Label> targets) {
    return read(targets, labels);
  }
  // The string the constraints leave on `digits`.
  CanonicalString readBackDigits(ArrayRef<DigitId> digits) {
    return read(digits, digitSymbols);
  }

private:
  AxisSymbol labelSymbol(Label label, uint64_t extent) {
    return getOrCreate(labels, label, extent);
  }
  AxisSymbol digitSymbol(DigitId digit, uint64_t extent) {
    return getOrCreate(digitSymbols, digit, extent);
  }
  static AxisSymbol getOrCreate(DenseMap<size_t, AxisSymbol> &symbols,
                                size_t name, uint64_t extent) {
    auto it = symbols.find(name);
    if (it != symbols.end())
      return it->second;
    AxisSymbol symbol = AxisSymbol::create(extent);
    symbols.try_emplace(name, symbol);
    return symbol;
  }

  // One symbol per piece: one per class, shared by the class's pieces, and a
  // local one per local piece. A class's symbols are fresh, so strings connect
  // only through their labels.
  SmallVector<SmallVector<AxisSymbol>>
  instantiatePieces(const CanonicalString &value,
                    DenseMap<unsigned, AxisSymbol> &classSymbols) {
    SmallVector<SmallVector<AxisSymbol>> result;
    for (size_t index = 0; index < value.getLabels().size(); ++index) {
      SmallVector<AxisSymbol> &symbols = result.emplace_back();
      for (const StringPiece &piece : value.getPieces(index)) {
        if (!piece.stringClass) {
          AxisSymbol local = AxisSymbol::create(piece.extent);
          constraints.localize({local});
          symbols.push_back(local);
          continue;
        }
        auto [it, inserted] =
            classSymbols.try_emplace(*piece.stringClass, AxisSymbol());
        if (inserted)
          it->second = AxisSymbol::create(piece.extent);
        symbols.push_back(it->second);
      }
    }
    return result;
  }

  CanonicalString read(ArrayRef<size_t> names,
                       const DenseMap<size_t, AxisSymbol> &symbols) {
    SmallVector<Label> resultLabels(names);
    SmallVector<SmallVector<StringPiece>> pieces;
    DenseMap<AxisSymbol, unsigned> rootClasses;
    SmallVector<AxisSymbol> roots;
    for (size_t name : names) {
      SmallVector<StringPiece> &labelPieces = pieces.emplace_back();
      // Unit labels and digits get no symbol, and read back with no pieces.
      auto it = symbols.find(name);
      if (it == symbols.end())
        continue;
      for (AxisSymbol root : constraints.resolve(it->second)) {
        if (constraints.isLocal(root)) {
          labelPieces.push_back({root.getExtent(), std::nullopt});
          continue;
        }
        auto [classIt, inserted] =
            rootClasses.try_emplace(root, rootClasses.size());
        if (inserted)
          roots.push_back(root);
        labelPieces.push_back({root.getExtent(), classIt->second});
      }
    }

    SmallVector<Overlap> overlaps;
    for (auto [rootClass, root] : llvm::enumerate(roots))
      for (AxisSymbol other : constraints.overlapping(root)) {
        auto it = rootClasses.find(other);
        if (it != rootClasses.end() && it->second > rootClass)
          overlaps.emplace_back(rootClass, it->second);
      }
    return CanonicalString::get(std::move(resultLabels), std::move(pieces),
                                overlaps);
  }

  IncrementalAxisConstraints &constraints;
  DenseMap<size_t, AxisSymbol> labels;
  DenseMap<size_t, AxisSymbol> digitSymbols;
};

// What a string's rank compares first: its local extent, merges and overlaps.
std::tuple<uint64_t, size_t, size_t> rankOf(const CanonicalString &value) {
  uint64_t localExtent = 1;
  size_t numPieces = 0;
  llvm::SmallSet<unsigned, 8> classes;
  for (size_t index = 0; index < value.getLabels().size(); ++index)
    for (const StringPiece &piece : value.getPieces(index)) {
      if (!piece.stringClass) {
        localExtent = llvm::SaturatingMultiply(localExtent, piece.extent);
        continue;
      }
      ++numPieces;
      classes.insert(*piece.stringClass);
    }
  return {localExtent, numPieces - classes.size(), value.getOverlaps().size()};
}

// Lays out a string's pieces as comparable numbers, local before class 0.
SmallVector<uint64_t> structureOf(const CanonicalString &value) {
  SmallVector<uint64_t> structure;
  for (auto [index, label] : llvm::enumerate(value.getLabels())) {
    structure.push_back(label);
    for (const StringPiece &piece : value.getPieces(index)) {
      structure.push_back(piece.extent);
      structure.push_back(piece.stringClass ? *piece.stringClass + 1 : 0);
    }
  }
  for (auto [lhs, rhs] : value.getOverlaps()) {
    structure.push_back(lhs);
    structure.push_back(rhs);
  }
  return structure;
}

} // namespace

CanonicalString
CanonicalString::get(SmallVector<Label> labels,
                     SmallVector<SmallVector<StringPiece>> pieces,
                     ArrayRef<Overlap> overlaps) {
  assert(labels.size() == pieces.size() && "pieces per label");
  SmallVector<size_t> order(labels.size());
  std::iota(order.begin(), order.end(), 0);
  llvm::sort(order,
             [&](size_t lhs, size_t rhs) { return labels[lhs] < labels[rhs]; });

  CanonicalString result;
  for (size_t index : order) {
    assert((result.labels.empty() || result.labels.back() < labels[index]) &&
           "labels must be distinct");
    result.labels.push_back(labels[index]);
    result.pieces.push_back(normalizePieces(pieces[index]));
  }
  assert(classesAreWellFormed(result.pieces) && "malformed classes");

  DenseMap<unsigned, unsigned> numbers = numberClasses(result.pieces);
  for (SmallVector<StringPiece> &labelPieces : result.pieces)
    for (StringPiece &piece : labelPieces)
      if (piece.stringClass)
        piece.stringClass = numbers.at(*piece.stringClass);

  for (ArrayRef<StringPiece> labelPieces : result.pieces)
    for (auto [position, piece] : llvm::enumerate(labelPieces))
      if (piece.stringClass)
        for (const StringPiece &other : labelPieces.drop_front(position + 1))
          if (other.stringClass)
            result.overlaps.push_back(
                std::minmax(*piece.stringClass, *other.stringClass));

  for (auto [lhs, rhs] : overlaps) {
    auto lhsNumber = numbers.find(lhs), rhsNumber = numbers.find(rhs);
    if (lhsNumber == numbers.end() || rhsNumber == numbers.end())
      continue;
    assert(lhsNumber->second != rhsNumber->second &&
           "a class overlapping itself is local");
    result.overlaps.push_back(
        std::minmax(lhsNumber->second, rhsNumber->second));
  }
  // Classes of coprime extent can share no mesh atom, so their overlap forbids
  // nothing; keeping it would give one string two forms. Classes of unequal
  // extent sharing a factor can still share an atom, so their overlaps stay.
  // Factoring keeps a class's extent a divisor and merges pair equal extents,
  // so coprime classes stay coprime through later meets.
  DenseMap<unsigned, uint64_t> classExtents;
  for (ArrayRef<StringPiece> labelPieces : result.pieces)
    for (const StringPiece &piece : labelPieces)
      if (piece.stringClass)
        classExtents.try_emplace(*piece.stringClass, piece.extent);
  llvm::erase_if(result.overlaps, [&](const Overlap &overlap) {
    return std::gcd(classExtents.at(overlap.first),
                    classExtents.at(overlap.second)) == 1;
  });

  llvm::sort(result.overlaps);
  result.overlaps.erase(
      std::unique(result.overlaps.begin(), result.overlaps.end()),
      result.overlaps.end());
  return result;
}

ShardingChoiceAttr
makeShardingChoice(MLIRContext *context,
                   ArrayRef<SmallVector<int64_t>> refinedExtents,
                   const CanonicalString &chosen) {
  Builder builder(context);
  SmallVector<DenseI64ArrayAttr> axes =
      llvm::map_to_vector(refinedExtents, [&](ArrayRef<int64_t> extents) {
        return builder.getDenseI64ArrayAttr(extents);
      });
  SmallVector<int64_t> labels;
  SmallVector<DenseI64ArrayAttr> pieces;
  for (size_t index = 0; index < chosen.getLabels().size(); ++index) {
    labels.push_back(chosen.getLabels()[index]);
    SmallVector<int64_t> flat;
    for (const StringPiece &piece : chosen.getPieces(index)) {
      flat.push_back(piece.extent);
      flat.push_back(piece.stringClass ? int64_t(*piece.stringClass) : -1);
    }
    pieces.push_back(builder.getDenseI64ArrayAttr(flat));
  }
  SmallVector<int64_t> overlaps;
  for (auto [lhs, rhs] : chosen.getOverlaps())
    overlaps.append({lhs, rhs});
  return ShardingChoiceAttr::get(context, axes,
                                 builder.getDenseI64ArrayAttr(labels), pieces,
                                 builder.getDenseI64ArrayAttr(overlaps));
}

namespace {

// The pieces of a ShardingChoiceAttr's labels, from their flat
// (extent, class) pairs.
SmallVector<SmallVector<StringPiece>>
readPieces(ArrayRef<DenseI64ArrayAttr> flatPieces) {
  SmallVector<SmallVector<StringPiece>> pieces;
  for (DenseI64ArrayAttr flat : flatPieces) {
    SmallVector<StringPiece> &labelPieces = pieces.emplace_back();
    for (unsigned i = 0; i < flat.size(); i += 2) {
      std::optional<unsigned> stringClass;
      if (flat[i + 1] >= 0)
        stringClass = flat[i + 1];
      labelPieces.push_back({static_cast<uint64_t>(flat[i]), stringClass});
    }
  }
  return pieces;
}

// Whether the product of `extents` fits an int64.
bool productFits(ArrayRef<int64_t> extents) {
  int64_t product = 1;
  for (int64_t extent : extents)
    if (llvm::MulOverflow(product, extent, product))
      return false;
  return true;
}

} // namespace

// Everything a choice can be checked for without its operator, so that
// getChosenString and the refinement read it without re-checking, and no
// product of extents overflows.
LogicalResult ShardingChoiceAttr::verify(
    function_ref<InFlightDiagnostic()> emitError,
    ArrayRef<DenseI64ArrayAttr> axes, DenseI64ArrayAttr labels,
    ArrayRef<DenseI64ArrayAttr> pieces, DenseI64ArrayAttr overlaps) {
  for (auto [axis, extents] : llvm::enumerate(axes)) {
    // A single piece of extent 1 is an operator axis of extent 1, which stays
    // an axis; any other piece is a split of an axis and has extent above 1.
    bool unitAxis = extents.size() == 1 && extents[0] == 1;
    if (extents.empty() ||
        (!unitAxis && llvm::any_of(extents.asArrayRef(),
                                   [](int64_t extent) { return extent < 2; })))
      return emitError() << "refined axes of axis " << axis
                         << " must be a single extent 1 or extents of at "
                            "least 2";
    if (!productFits(extents.asArrayRef()))
      return emitError() << "refined axes of axis " << axis
                         << " have a product that overflows";
  }
  if (labels.size() != static_cast<int64_t>(pieces.size()))
    return emitError() << "expected one pieces list per label, got "
                       << labels.size() << " labels and " << pieces.size()
                       << " lists";
  if (llvm::any_of(labels.asArrayRef(),
                   [](int64_t label) { return label < 0; }))
    return emitError() << "labels must not be negative";
  SmallVector<int64_t> sortedLabels(labels.asArrayRef());
  llvm::sort(sortedLabels);
  if (llvm::adjacent_find(sortedLabels) != sortedLabels.end())
    return emitError() << "labels must be distinct";
  for (auto [label, list] : llvm::zip_equal(labels.asArrayRef(), pieces)) {
    if (list.size() % 2 != 0)
      return emitError() << "pieces of label " << label
                         << " must be (extent, class) pairs";
    SmallVector<int64_t> extents;
    for (unsigned i = 0; i < list.size(); i += 2) {
      if (list[i] < 2)
        return emitError() << "a piece of label " << label
                           << " must have extent of at least 2";
      // Classes are narrowed to unsigned (see readPieces), so a larger value
      // would wrap and merge distinct classes.
      if (list[i + 1] < -1 ||
          list[i + 1] >= std::numeric_limits<int32_t>::max())
        return emitError() << "a piece of label " << label << " has class "
                           << list[i + 1]
                           << ", expected -1 (local) or a class number";
      extents.push_back(list[i]);
    }
    if (!productFits(extents))
      return emitError() << "pieces of label " << label
                         << " have a product that overflows";
  }
  SmallVector<SmallVector<StringPiece>> decoded = readPieces(pieces);
  if (!classesAreWellFormed(decoded))
    return emitError() << "classes must have one extent each and at most one "
                          "piece per label";
  DenseSet<int64_t> classes;
  for (ArrayRef<StringPiece> labelPieces : decoded)
    for (const StringPiece &piece : labelPieces)
      if (piece.stringClass)
        classes.insert(*piece.stringClass);
  if (overlaps.size() % 2 != 0)
    return emitError() << "overlaps must be pairs of classes";
  for (unsigned i = 0; i < overlaps.size(); i += 2)
    if (overlaps[i] == overlaps[i + 1] || !classes.contains(overlaps[i]) ||
        !classes.contains(overlaps[i + 1]))
      return emitError() << "overlaps must join two distinct classes that "
                            "have pieces";
  return success();
}

CanonicalString getChosenString(ShardingChoiceAttr choice) {
  ArrayRef<int64_t> labels = choice.getLabels().asArrayRef();
  SmallVector<Overlap> overlaps;
  ArrayRef<int64_t> flat = choice.getOverlaps().asArrayRef();
  for (unsigned i = 0; i < flat.size(); i += 2)
    overlaps.push_back(
        {static_cast<unsigned>(flat[i]), static_cast<unsigned>(flat[i + 1])});
  return CanonicalString::get(SmallVector<Label>(labels),
                              readPieces(choice.getPieces()), overlaps);
}

uint64_t CanonicalString::getLabelExtent(size_t index) const {
  uint64_t extent = 1;
  for (const StringPiece &piece : pieces[index])
    extent *= piece.extent;
  return extent;
}

void CanonicalString::print(raw_ostream &os) const {
  if (labels.empty()) {
    os << "[]";
    return;
  }
  llvm::interleaveComma(
      llvm::seq<size_t>(0, labels.size()), os, [&](size_t index) {
        os << labels[index] << ":[";
        llvm::interleave(
            pieces[index], os,
            [&](const StringPiece &piece) {
              if (piece.stringClass)
                os << "c" << *piece.stringClass << "=" << piece.extent;
              else
                os << "L=" << piece.extent;
            },
            " ");
        os << "]";
      });
  if (overlaps.empty())
    return;
  os << " overlaps ";
  llvm::interleaveComma(overlaps, os, [&](const Overlap &overlap) {
    os << "c" << overlap.first << "/c" << overlap.second;
  });
}

llvm::raw_ostream &operator<<(llvm::raw_ostream &os,
                              const CanonicalString &value) {
  value.print(os);
  return os;
}

namespace {

// The base string on `roles`' axes; see StringDomain::terminal.
CanonicalString terminalString(StringRef kind, OperatorAxesAttr roles,
                               llvm::function_ref<bool(int64_t)> isShardable) {
  size_t numAxes = roles.getNumAxes();
  SmallVector<Overlap> overlaps;
  if (isShardyKind(kind)) {
    for (unsigned axis = 0; axis < numAxes; ++axis)
      for (unsigned other = axis + 1; other < numAxes; ++other)
        overlaps.emplace_back(axis, other);
  } else {
    for (bool isResult : {false, true})
      for (sdy::TensorMappingAttr mapping : roles.getMappings(isResult)) {
        SmallVector<int64_t> axes;
        for (sdy::DimMappingAttr dim : mapping.getDimMappings())
          llvm::append_range(axes, dim.getFactorIndices());
        for (auto [position, axis] : llvm::enumerate(axes))
          for (int64_t other : ArrayRef(axes).drop_front(position + 1))
            overlaps.emplace_back(axis, other);
      }
  }

  SmallVector<Label> labels;
  SmallVector<SmallVector<StringPiece>> pieces;
  for (auto [axis, extent] : llvm::enumerate(roles.getAxisExtents())) {
    labels.push_back(axis);
    pieces.push_back(
        {{static_cast<uint64_t>(extent),
          isShardable(axis) ? std::optional<unsigned>(axis) : std::nullopt}});
  }
  return CanonicalString::get(std::move(labels), std::move(pieces), overlaps);
}

} // namespace

CanonicalString StringDomain::terminal(const PropagationKey &key) {
  return terminalString(
      key.getKind().getValue(), key.getRoles(),
      [&](int64_t axis) { return key.isBaseShardable(axis); });
}

CanonicalString StringDomain::terminal(const GrammarDescription &description) {
  assert(description.signature.axes.size() == description.axes.getNumAxes() &&
         "a described op has a signature entry per axis");
  return terminalString(
      description.kind.getValue(), description.axes, [&](int64_t axis) {
        return description.signature.axes[axis].isBaseShardable();
      });
}

SmallVector<SmallVector<AxisSymbol>>
StringDomain::instantiate(IncrementalAxisConstraints &solution,
                          const Value &value) {
  return StringWorkspace(solution).instantiate(value);
}

MirroredConstraints mirror(IncrementalAxisConstraints &solution,
                           ArrayRef<AxisSymbol> symbols) {
  MirroredConstraints result;
  SmallVector<AxisSymbol> roots;
  for (AxisSymbol root : solution.resolve(symbols)) {
    auto [it, inserted] = result.mirrorOf.try_emplace(root, AxisSymbol());
    if (!inserted)
      continue;
    it->second = AxisSymbol::create(root.getExtent());
    roots.push_back(root);
    if (solution.isLocal(root))
      result.constraints.localize({it->second});
  }
  for (AxisSymbol root : roots)
    for (AxisSymbol other : solution.overlapping(root)) {
      auto it = result.mirrorOf.find(other);
      if (it != result.mirrorOf.end())
        result.constraints.overlap({result.mirrorOf.at(root), it->second});
    }
  return result;
}

CanonicalString StringDomain::project(IncrementalAxisConstraints &solution,
                                      ArrayRef<uint64_t> labelExtents,
                                      ArrayRef<DigitBinding> bindings) {
  // Each binding's digits as current roots, unit roots dropped like unit
  // digits elsewhere.
  SmallVector<SmallVector<AxisSymbol>> bindingRoots;
  SmallVector<AxisSymbol> allRoots;
  for (const DigitBinding &binding : bindings) {
    SmallVector<AxisSymbol> &roots = bindingRoots.emplace_back();
    for (AxisSymbol root : solution.resolve(binding.digits))
      if (root.getExtent() != 1)
        roots.push_back(root);
    llvm::append_range(allRoots, roots);
  }
  MirroredConstraints mirrored = mirror(solution, allRoots);

  StringWorkspace workspace(mirrored.constraints);
  SmallVector<Label> labels;
  SmallVector<std::optional<AxisSymbol>> labelSymbols;
  for (auto [label, extent] : llvm::enumerate(labelExtents)) {
    labels.push_back(label);
    labelSymbols.push_back(workspace.addLabel(label, extent));
  }

  SmallVector<SmallVector<AxisSymbol>> boundLabels;
  for (const DigitBinding &binding : bindings) {
    SmallVector<AxisSymbol> &bound = boundLabels.emplace_back();
    for (Label label : binding.labels) {
      assert(label < labelSymbols.size() && "a binding names a known label");
      if (labelSymbols[label])
        bound.push_back(*labelSymbols[label]);
    }
  }
  // Every overlap goes in before any meet, as in StringWorkspace::instantiate:
  // two labels of one dimension that other dimensions identify must localize,
  // which an overlap added after their merge couldn't express.
  for (ArrayRef<AxisSymbol> bound : boundLabels)
    mirrored.constraints.overlap(bound);

  for (auto [roots, bound] : llvm::zip_equal(bindingRoots, boundLabels)) {
    SmallVector<AxisSymbol> mirroredDigits = llvm::map_to_vector(
        roots, [&](AxisSymbol root) { return mirrored.mirrorOf.at(root); });
    assert(llvm::product_of(llvm::map_range(
               bound, [](AxisSymbol symbol) { return symbol.getExtent(); })) ==
               llvm::product_of(llvm::map_range(
                   mirroredDigits,
                   [](AxisSymbol symbol) { return symbol.getExtent(); })) &&
           "a binding's labels and digits cover the same extent");
    if (!bound.empty())
      mirrored.constraints.meet(bound, mirroredDigits);
  }
  return workspace.readBack(labels);
}

CanonicalString StringDomain::relabel(const CanonicalString &value,
                                      ArrayRef<SmallVector<DigitId>> axisDigits,
                                      ArrayRef<uint64_t> digitExtents) {
  IncrementalAxisConstraints solution;
  StringWorkspace workspace(solution);
  workspace.add(value);
  SmallVector<DigitId> digits;
  for (auto [axis, digitsOfAxis] : llvm::enumerate(axisDigits)) {
    workspace.identify(axis, digitsOfAxis, digitExtents);
    llvm::append_range(digits, digitsOfAxis);
  }
  llvm::sort(digits);
  digits.erase(std::unique(digits.begin(), digits.end()), digits.end());
  return workspace.readBackDigits(digits);
}

CanonicalString StringDomain::overlap(ArrayRef<DigitId> digits,
                                      ArrayRef<uint64_t> digitExtents) {
  SmallVector<Label> labels(digits);
  SmallVector<SmallVector<StringPiece>> pieces;
  SmallVector<Overlap> overlaps;
  for (auto [index, digit] : llvm::enumerate(digits)) {
    pieces.push_back({{digitExtents[digit], static_cast<unsigned>(index)}});
    for (unsigned other = 0; other < index; ++other)
      overlaps.emplace_back(other, index);
  }
  return CanonicalString::get(std::move(labels), std::move(pieces), overlaps);
}

CanonicalString StringDomain::combine(const CanonicalString &lhs,
                                      const CanonicalString &rhs) {
  IncrementalAxisConstraints solution;
  StringWorkspace workspace(solution);
  workspace.add(lhs);
  workspace.add(rhs);
  return workspace.readBack(axis::atomSetUnion(axis::AtomSet(lhs.getLabels()),
                                               axis::AtomSet(rhs.getLabels())));
}

CanonicalString StringDomain::hide(const CanonicalString &value,
                                   ArrayRef<DigitId> digits) {
  SmallVector<Label> labels;
  SmallVector<SmallVector<StringPiece>> pieces;
  for (auto [index, label] : llvm::enumerate(value.getLabels())) {
    if (llvm::is_contained(digits, label))
      continue;
    labels.push_back(label);
    pieces.emplace_back(value.getPieces(index));
  }
  return CanonicalString::get(std::move(labels), std::move(pieces),
                              value.getOverlaps());
}

CanonicalString StringDomain::finish(const CanonicalString &value,
                                     ArrayRef<SmallVector<DigitId>> external) {
  SmallVector<Label> labels;
  SmallVector<SmallVector<StringPiece>> pieces;
  for (auto [axis, digits] : llvm::enumerate(external)) {
    labels.push_back(axis);
    SmallVector<StringPiece> &axisPieces = pieces.emplace_back();
    for (DigitId digit : digits) {
      const Label *position = llvm::lower_bound(value.getLabels(), digit);
      assert(position != value.getLabels().end() && *position == digit &&
             "finish needs every external digit");
      llvm::append_range(axisPieces,
                         value.getPieces(position - value.getLabels().begin()));
    }
  }
  return CanonicalString::get(std::move(labels), std::move(pieces),
                              value.getOverlaps());
}

bool StringDomain::dominates(const CanonicalString &lhs,
                             const CanonicalString &rhs) {
  assert(lhs.getLabels() == rhs.getLabels() &&
         "dominance compares strings on the same labels");
  return lhs == rhs || combine(lhs, rhs) == rhs;
}

bool StringDomain::rankLess(const CanonicalString &lhs,
                            const CanonicalString &rhs) {
  auto lhsRank = rankOf(lhs), rhsRank = rankOf(rhs);
  if (lhsRank != rhsRank)
    return lhsRank < rhsRank;
  return structureOf(lhs) < structureOf(rhs);
}

} // namespace mlir::enzyme::distributed
