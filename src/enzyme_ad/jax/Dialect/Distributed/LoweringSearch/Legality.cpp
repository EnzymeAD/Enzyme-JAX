#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Legality.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"

namespace mlir::enzyme::distributed {

namespace {

// A piece of a key axis held by a mesh digit's class.
struct HeldPiece {
  uint64_t stride;
  uint64_t extent;
  unsigned stringClass;
};

} // namespace

// Builds the string of the ends. One class per mesh digit holding a sub-digit,
// with a piece for each sub-digit it holds. Classes of distinct mesh digits
// overlap, and stretches of an axis that no mesh digit holds are local
// (classless).
std::optional<CanonicalString>
endsString(ArrayRef<CanonicalString::Label> labels,
           ArrayRef<int64_t> axisExtents, const EndLayout &in,
           const EndLayout &out) {
  assert(in.size() == out.size() && "both layouts range over the mesh digits");
  // The held pieces of each label, with the class (mesh digit) holding each.
  SmallVector<SmallVector<HeldPiece>> held(labels.size());
  auto add = [&](SubDigit subDigit, unsigned stringClass) {
    const auto *label = llvm::lower_bound(labels, subDigit.axis);
    assert(label != labels.end() && *label == subDigit.axis &&
           "a held sub-digit is on a labelled axis");
    SmallVector<HeldPiece> &pieces = held[label - labels.begin()];
    for (const HeldPiece &piece : pieces)
      if (piece.stride == subDigit.stride && piece.extent == subDigit.extent &&
          piece.stringClass == stringClass)
        return;
    pieces.push_back({subDigit.stride, subDigit.extent, stringClass});
  };
  for (unsigned digit = 0; digit < in.size(); ++digit) {
    if (in[digit])
      add(*in[digit], digit);
    if (out[digit])
      add(*out[digit], digit);
  }

  SmallVector<SmallVector<StringPiece>> pieces;
  for (auto [index, label] : llvm::enumerate(labels)) {
    SmallVector<HeldPiece> &axisHeld = held[index];
    // Major-first.
    llvm::sort(axisHeld, [](const HeldPiece &lhs, const HeldPiece &rhs) {
      return lhs.stride > rhs.stride;
    });
    SmallVector<StringPiece> &axisPieces = pieces.emplace_back();
    uint64_t remaining = axisExtents[label];
    for (const HeldPiece &piece : axisHeld) {
      uint64_t span = piece.stride * piece.extent;
      // A piece must lie inside what the pieces above it left, so two mesh
      // digits can't hold the same stretch.
      if (remaining % span != 0)
        return std::nullopt;
      if (remaining / span != 1)
        axisPieces.push_back({remaining / span, std::nullopt});
      axisPieces.push_back({piece.extent, piece.stringClass});
      remaining = piece.stride;
    }
    if (remaining != 1)
      axisPieces.push_back({remaining, std::nullopt});
  }
  // A class that holds two pieces of one label would overlap itself.
  for (const SmallVector<StringPiece> &axisPieces : pieces) {
    SmallVector<unsigned> seen;
    for (const StringPiece &piece : axisPieces) {
      if (!piece.stringClass)
        continue;
      if (llvm::is_contained(seen, *piece.stringClass))
        return std::nullopt;
      seen.push_back(*piece.stringClass);
    }
  }
  // The classes of distinct mesh digits overlap.
  SmallVector<CanonicalString::Overlap> overlaps;
  for (unsigned first = 0; first < in.size(); ++first)
    for (unsigned second = first + 1; second < in.size(); ++second)
      overlaps.emplace_back(first, second);
  return CanonicalString::get(llvm::to_vector(labels), std::move(pieces),
                              overlaps);
}

ParetoDerivationEngine &
Legality::engineOver(DerivationCache::Access &derivation) {
  if (!engine) {
    ParetoOptions options;
    options.maxSetSize = 0;
    engine.emplace(derivation.expander, options);
  }
  return *engine;
}

FailureOr<ArrayRef<ParetoEntry>>
Legality::table(DerivationCache::Access &derivation, KeyId key, Location loc) {
  return engineOver(derivation).set(key, loc);
}

FailureOr<bool> Legality::admits(DerivationCache::Access &derivation, KeyId key,
                                 const EndLayout &in, const EndLayout &out,
                                 Location loc) {
  assert(in.size() == out.size() && "both layouts range over the mesh digits");
  Ends ends;
  for (auto [held, delivered] : llvm::zip_equal(in, out))
    if (held || delivered)
      ends.emplace_back(held, delivered);
  llvm::sort(ends);
  auto found = memo.find({key, ends});
  if (found != memo.end())
    return found->second;

  FailureOr<ArrayRef<ParetoEntry>> strings = table(derivation, key, loc);
  if (failed(strings))
    return failure();
  // Every string of a key is on the same labels.
  ArrayRef<CanonicalString::Label> labels = strings->front().value.getLabels();
  ArrayRef<int64_t> axisExtents =
      derivation.expander.key(key).getRoles().getAxisExtents();
  EndLayout sortedIn, sortedOut;
  for (auto [held, delivered] : ends) {
    sortedIn.push_back(held);
    sortedOut.push_back(delivered);
  }
  std::optional<CanonicalString> wanted =
      endsString(labels, axisExtents, sortedIn, sortedOut);
  bool admitted =
      wanted && llvm::any_of(*strings, [&](const ParetoEntry &entry) {
        return StringDomain::dominates(entry.value, *wanted);
      });
  memo.emplace(std::make_pair(key, std::move(ends)), admitted);
  return admitted;
}

Legality &getLegality(MLIRContext *context) {
  auto *dialect = context->getLoadedDialect<DistributedDialect>();
  assert(dialect && "the distributed dialect must be loaded");
  return dialect->getLegality();
}

} // namespace mlir::enzyme::distributed
