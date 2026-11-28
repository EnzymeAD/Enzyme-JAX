#include "CollectiveMemo.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <map>
#include <memory>
#include <numeric>
#include <tuple>

namespace mlir::enzyme::distributed {

namespace {

// Whether maskFromNormalized leaves `atom` out.
bool isDroppedFromMask(const MeshAtom &atom) {
  // A replicated digit may be the swap target of a conjugation (D16), which
  // pays off from extent 3 up.
  if (atom.in.kind == AtomRole::Replicate &&
      atom.out.kind == AtomRole::Replicate)
    return atom.extent < 3;
  return classify(atom) == RolePair::NoOp;
}

} // namespace

int64_t divisibilityModulus(const Mask &mask) {
  int64_t modulus = 1;
  for (const MaskDigit &digit : mask.digits)
    modulus *= static_cast<int64_t>(digit.extent);
  for (const MaskTile &tile : mask.tiles)
    modulus = std::lcm(modulus, static_cast<int64_t>(tile.extent));
  return modulus;
}

Mask maskFromNormalized(const NormalizedCollective &collective) {
  Mask mask;
  mask.reduction = collective.reductionKind;
  mask.elementBytes = collective.elementBytes;

  // Digit of each kept mesh atom, by (axis, atom).
  std::map<std::pair<size_t, size_t>, size_t> digitOf;
  for (const MeshAtom &atom : collective.meshAtoms) {
    if (isDroppedFromMask(atom))
      continue;
    digitOf.emplace(std::pair{atom.axis, atom.atom}, mask.digits.size());
    mask.digits.push_back({atom.extent, {}, {}});
  }
  // Tile atoms paired with a tile atom of the other side are device-local
  // relabelings: they cost nothing and their extents come from the tensor's
  // shape, so they are left out of the mask.
  auto isLocalRelabel = [](const TileAtom &tile) {
    return tile.partner && (tile.partner->space == AtomSpace::InTile ||
                            tile.partner->space == AtomSpace::OutTile);
  };
  std::map<std::tuple<bool, size_t, size_t>, size_t> tileOf;
  for (const TileAtom &tile : collective.tileAtoms) {
    if (isLocalRelabel(tile))
      continue;
    tileOf.emplace(std::tuple{tile.isInput, tile.dim, tile.atom},
                   mask.tiles.size());
    mask.tiles.push_back(
        {tile.isInput, tile.extent, std::nullopt, std::nullopt});
  }

  auto labelRole = [&](const AtomLabel &label) -> MaskRole {
    switch (label.space) {
    case AtomSpace::Mesh:
      return {RoleKind::Mesh, digitOf.at({label.axis, label.atom}), 0};
    case AtomSpace::InTile:
    case AtomSpace::OutTile:
      return {
          RoleKind::Tile,
          tileOf.at({label.space == AtomSpace::InTile, label.axis, label.atom}),
          0};
    case AtomSpace::Replicate:
      return {RoleKind::Replicate, 0, 0};
    case AtomSpace::MidTile:
      llvm_unreachable("a collective's normal form has no mid tile");
    }
    llvm_unreachable("unknown AtomSpace");
  };
  auto meshRole = [&](const MeshAtomRole &role) -> MaskRole {
    switch (role.kind) {
    case AtomRole::Reduced:
      return {RoleKind::Reduced, 0, 0};
    case AtomRole::Replicate:
      return {RoleKind::Replicate, 0, 0};
    case AtomRole::Tile:
    case AtomRole::Mesh:
      return labelRole(role.partner);
    case AtomRole::Piece:
      return {RoleKind::Piece, role.place->piece, role.place->position};
    }
    llvm_unreachable("unknown AtomRole");
  };

  for (const MeshAtom &atom : collective.meshAtoms) {
    if (isDroppedFromMask(atom))
      continue;
    MaskDigit &digit = mask.digits[digitOf.at({atom.axis, atom.atom})];
    digit.in = meshRole(atom.in);
    digit.out = meshRole(atom.out);
  }
  for (const TileAtom &tile : collective.tileAtoms) {
    if (isLocalRelabel(tile))
      continue;
    MaskTile &masked =
        mask.tiles[tileOf.at({tile.isInput, tile.dim, tile.atom})];
    if (tile.partner)
      masked.partner = labelRole(*tile.partner);
    if (tile.place)
      masked.place =
          MaskRole{RoleKind::Piece, tile.place->piece, tile.place->position};
  }
  for (const IndivisiblePiece &piece : collective.pieces) {
    MaskPiece &masked = mask.pieces.emplace_back();
    masked.extent = piece.extent;
    auto factors = [&](const std::vector<AtomLabel> &side,
                       std::vector<MaskFactor> &out) {
      for (const AtomLabel &label : side) {
        MaskRole role = labelRole(label);
        out.push_back({role.kind == RoleKind::Mesh, role.index});
      }
    };
    factors(piece.lhs, masked.lhs);
    factors(piece.rhs, masked.rhs);
  }
  mask.divisibility = collective.payloadElements() % divisibilityModulus(mask);
  return mask;
}

//===----------------------------------------------------------------------===//
// Canonical form
//===----------------------------------------------------------------------===//

namespace {

void writeRole(llvm::raw_ostream &os, const MaskRole &role) {
  switch (role.kind) {
  case RoleKind::Replicate:
    os << "-";
    break;
  case RoleKind::Reduced:
    os << "r";
    break;
  case RoleKind::Tile:
    os << "t" << role.index;
    break;
  case RoleKind::Mesh:
    os << "m" << role.index;
    break;
  case RoleKind::Piece:
    os << "p" << role.index << "." << role.position;
    break;
  }
}

Key serialize(const Mask &mask) {
  Key key;
  llvm::raw_string_ostream os(key);
  os << "b" << mask.elementBytes << " r" << static_cast<int>(mask.reduction)
     << " c" << mask.divisibility << " D";
  for (const MaskDigit &digit : mask.digits) {
    os << " " << digit.extent << ":";
    writeRole(os, digit.in);
    os << ">";
    writeRole(os, digit.out);
  }
  os << " T";
  for (const MaskTile &tile : mask.tiles) {
    os << " " << (tile.isInput ? "i" : "o") << tile.extent;
    if (tile.partner) {
      os << "=";
      writeRole(os, *tile.partner);
    }
    if (tile.place) {
      os << "@";
      writeRole(os, *tile.place);
    }
  }
  os << " P";
  for (const MaskPiece &piece : mask.pieces) {
    os << " ";
    for (const MaskFactor &factor : piece.lhs)
      os << (factor.isMesh ? "m" : "t") << factor.index << ",";
    os << "|";
    for (const MaskFactor &factor : piece.rhs)
      os << (factor.isMesh ? "m" : "t") << factor.index << ",";
  }
  return key;
}

// `mask` with digit p of the result being digit order[p] of the input, and tile
// atoms and pieces numbered by first use: through the digits' in then out
// roles, then through the factors of the pieces so numbered.
Mask relabel(const Mask &mask, ArrayRef<size_t> order) {
  constexpr size_t kUnassigned = static_cast<size_t>(-1);
  std::vector<size_t> digitLabel(mask.digits.size());
  for (auto [position, original] : llvm::enumerate(order))
    digitLabel[original] = position;
  std::vector<size_t> tileLabel(mask.tiles.size(), kUnassigned);
  std::vector<size_t> pieceLabel(mask.pieces.size(), kUnassigned);
  std::vector<size_t> tileByLabel, pieceByLabel;
  auto assignTile = [&](size_t tile) {
    if (tileLabel[tile] != kUnassigned)
      return;
    tileLabel[tile] = tileByLabel.size();
    tileByLabel.push_back(tile);
  };
  auto assignPiece = [&](size_t piece) {
    if (pieceLabel[piece] != kUnassigned)
      return;
    pieceLabel[piece] = pieceByLabel.size();
    pieceByLabel.push_back(piece);
  };
  for (size_t original : order)
    for (const MaskRole *role :
         {&mask.digits[original].in, &mask.digits[original].out}) {
      if (role->kind == RoleKind::Tile)
        assignTile(role->index);
      if (role->kind == RoleKind::Piece)
        assignPiece(role->index);
    }
  // A piece no digit names holds only tile atoms. It is numbered by its shape
  // (extent and factors, the digits' labels and the tile atoms' sides and
  // extents) so that its number does not depend on the input order; pieces of
  // equal shape keep the input order.
  auto shapeOf = [&](const MaskPiece &piece) {
    std::vector<uint64_t> shape = {piece.extent, piece.lhs.size()};
    for (const auto *side : {&piece.lhs, &piece.rhs})
      for (const MaskFactor &factor : *side) {
        shape.push_back(factor.isMesh);
        shape.push_back(factor.isMesh ? digitLabel[factor.index]
                                      : 2 * mask.tiles[factor.index].extent +
                                            mask.tiles[factor.index].isInput);
      }
    return shape;
  };
  std::vector<size_t> unnamed;
  for (size_t piece = 0; piece < mask.pieces.size(); ++piece)
    if (pieceLabel[piece] == kUnassigned)
      unnamed.push_back(piece);
  std::stable_sort(unnamed.begin(), unnamed.end(), [&](size_t a, size_t b) {
    return shapeOf(mask.pieces[a]) < shapeOf(mask.pieces[b]);
  });
  for (size_t piece : unnamed)
    assignPiece(piece);
  for (size_t piece : std::vector<size_t>(pieceByLabel))
    for (const auto *side : {&mask.pieces[piece].lhs, &mask.pieces[piece].rhs})
      for (const MaskFactor &factor : *side)
        if (!factor.isMesh)
          assignTile(factor.index);
  // A tile atom no digit or piece names (none for a mask from
  // maskFromNormalized) comes last, in the given order.
  for (size_t tile = 0; tile < mask.tiles.size(); ++tile)
    assignTile(tile);

  auto mapRole = [&](MaskRole role) {
    switch (role.kind) {
    case RoleKind::Tile:
      role.index = tileLabel[role.index];
      break;
    case RoleKind::Mesh:
      role.index = digitLabel[role.index];
      break;
    case RoleKind::Piece:
      role.index = pieceLabel[role.index];
      break;
    case RoleKind::Replicate:
    case RoleKind::Reduced:
      break;
    }
    return role;
  };
  Mask result;
  result.reduction = mask.reduction;
  result.elementBytes = mask.elementBytes;
  result.divisibility = mask.divisibility;
  for (size_t original : order) {
    MaskDigit digit = mask.digits[original];
    digit.in = mapRole(digit.in);
    digit.out = mapRole(digit.out);
    result.digits.push_back(digit);
  }
  for (size_t tile : tileByLabel) {
    MaskTile masked = mask.tiles[tile];
    if (masked.partner)
      masked.partner = mapRole(*masked.partner);
    if (masked.place)
      masked.place = mapRole(*masked.place);
    result.tiles.push_back(masked);
  }
  for (size_t piece : pieceByLabel) {
    MaskPiece masked = mask.pieces[piece];
    for (auto *side : {&masked.lhs, &masked.rhs})
      for (MaskFactor &factor : *side)
        factor.index =
            factor.isMesh ? digitLabel[factor.index] : tileLabel[factor.index];
    result.pieces.push_back(masked);
  }
  return result;
}

// Most digits whose tied orders canonicalize tries exhaustively.
constexpr size_t kMaxPermutedDigits = 6;

} // namespace

CanonicalMask canonicalize(const Mask &mask) {
  auto colorOf = [&](size_t digit) {
    const MaskDigit &masked = mask.digits[digit];
    return std::tuple(masked.extent, static_cast<int>(masked.in.kind),
                      static_cast<int>(masked.out.kind));
  };
  std::vector<size_t> base(mask.digits.size());
  std::iota(base.begin(), base.end(), 0);
  std::stable_sort(base.begin(), base.end(),
                   [&](size_t a, size_t b) { return colorOf(a) < colorOf(b); });

  CanonicalMask best;
  bool haveBest = false;
  auto consider = [&](const std::vector<size_t> &order) {
    Mask relabeled = relabel(mask, order);
    Key key = serialize(relabeled);
    if (haveBest && key >= best.key)
      return;
    haveBest = true;
    best = {std::move(relabeled), order, std::move(key)};
  };

  if (base.size() > kMaxPermutedDigits) {
    consider(base);
    return best;
  }
  // Every order of each run of equally colored digits.
  std::vector<std::pair<size_t, size_t>> runs;
  for (size_t begin = 0; begin < base.size();) {
    size_t end = begin + 1;
    while (end < base.size() && colorOf(base[end]) == colorOf(base[begin]))
      ++end;
    runs.push_back({begin, end});
    begin = end;
  }
  std::vector<size_t> order = base;
  auto permuteRun = [&](auto &&self, size_t run) -> void {
    if (run == runs.size()) {
      consider(order);
      return;
    }
    auto [begin, end] = runs[run];
    std::sort(order.begin() + begin, order.begin() + end);
    do {
      self(self, run + 1);
    } while (std::next_permutation(order.begin() + begin, order.begin() + end));
  };
  permuteRun(permuteRun, 0);
  return best;
}

Key canonical(const Mask &mask) { return canonicalize(mask).key; }

bool isGreedyClass(const Mask &mask) {
  size_t reduced = 0;
  for (const MaskDigit &digit : mask.digits) {
    if (digit.in.kind == RoleKind::Reduced)
      ++reduced;
    if (digit.in.kind == RoleKind::Replicate &&
        digit.out.kind == RoleKind::Replicate && digit.extent >= 4)
      return true;
  }
  return reduced >= 2 || mask.digits.size() > 5;
}

//===----------------------------------------------------------------------===//
// Instantiation: a mask at a binding and payload as input to plan()
//===----------------------------------------------------------------------===//

namespace {

struct Instance {
  NormalizedCollective collective;
  MeshCostParams params;
  // The (axis, atom) each digit became.
  std::vector<std::pair<size_t, size_t>> atomOfDigit;
};

Instance instantiate(const Mask &mask, const CostBinding &binding,
                     int64_t payloadBytes) {
  size_t numDigits = mask.digits.size();
  assert(binding.axisOf.size() == numDigits);
  size_t numAxes = binding.lambda.size();
  assert(binding.beta.size() == numAxes);

  Instance instance{{},
                    MeshCostParams(std::vector<uint64_t>(numAxes, 1),
                                   binding.beta, binding.lambda,
                                   binding.launch),
                    {}};
  // Digits of an axis are its atoms, major-first in digit order.
  std::vector<size_t> atomsOnAxis(numAxes, 0);
  instance.atomOfDigit.resize(numDigits);
  for (size_t digit = 0; digit < numDigits; ++digit) {
    size_t axis = binding.axisOf[digit];
    assert(axis < numAxes);
    instance.atomOfDigit[digit] = {axis, atomsOnAxis[axis]++};
    instance.params.axisExtents[axis] *= mask.digits[digit].extent;
  }
  std::vector<uint64_t> strideOfDigit(numDigits);
  for (size_t digit = 0; digit < numDigits; ++digit) {
    uint64_t stride = 1;
    for (size_t later = digit + 1; later < numDigits; ++later)
      if (binding.axisOf[later] == binding.axisOf[digit])
        stride *= mask.digits[later].extent;
    strideOfDigit[digit] = stride;
  }

  // Tile atoms get one dimension each on their side, in mask order.
  std::vector<size_t> tileDim(mask.tiles.size());
  size_t nextInputDim = 0, nextOutputDim = 0;
  for (const auto &[index, tile] : llvm::enumerate(mask.tiles))
    tileDim[index] = tile.isInput ? nextInputDim++ : nextOutputDim++;
  auto tileLabel = [&](size_t tile) {
    return AtomLabel{mask.tiles[tile].isInput ? AtomSpace::InTile
                                              : AtomSpace::OutTile,
                     tileDim[tile], 0};
  };
  auto digitLabel = [&](size_t digit) {
    return AtomLabel{AtomSpace::Mesh, instance.atomOfDigit[digit].first,
                     instance.atomOfDigit[digit].second};
  };
  auto atomRole = [&](const MaskRole &role) -> MeshAtomRole {
    switch (role.kind) {
    case RoleKind::Reduced:
      return {AtomRole::Reduced};
    case RoleKind::Replicate:
      return {AtomRole::Replicate};
    case RoleKind::Tile:
      return {AtomRole::Tile, tileLabel(role.index)};
    case RoleKind::Mesh:
      return {AtomRole::Mesh, digitLabel(role.index)};
    case RoleKind::Piece:
      return {AtomRole::Piece, {}, PiecePlace{role.index, role.position}};
    }
    llvm_unreachable("unknown RoleKind");
  };

  NormalizedCollective &collective = instance.collective;
  collective.reductionKind = mask.reduction;
  collective.elementBytes = mask.elementBytes;
  collective.payloadBytes = payloadBytes;
  std::vector<size_t> digitsByAtom(numDigits);
  std::iota(digitsByAtom.begin(), digitsByAtom.end(), 0);
  std::sort(digitsByAtom.begin(), digitsByAtom.end(), [&](size_t a, size_t b) {
    return instance.atomOfDigit[a] < instance.atomOfDigit[b];
  });
  for (size_t digit : digitsByAtom) {
    const MaskDigit &masked = mask.digits[digit];
    collective.meshAtoms.push_back({instance.atomOfDigit[digit].first,
                                    instance.atomOfDigit[digit].second,
                                    masked.extent, strideOfDigit[digit],
                                    atomRole(masked.in), atomRole(masked.out)});
  }
  // Input-tile atoms first, then output-tile atoms.
  for (bool isInput : {true, false})
    for (const auto &[index, tile] : llvm::enumerate(mask.tiles)) {
      if (tile.isInput != isInput)
        continue;
      TileAtom atom{isInput,     tileDim[index], 0,
                    tile.extent, std::nullopt,   std::nullopt};
      if (tile.partner) {
        const MaskRole &partner = *tile.partner;
        switch (partner.kind) {
        case RoleKind::Mesh:
          atom.partner = digitLabel(partner.index);
          break;
        case RoleKind::Tile:
          atom.partner = tileLabel(partner.index);
          break;
        case RoleKind::Replicate:
          atom.partner = AtomLabel{AtomSpace::Replicate, 0, 0};
          break;
        case RoleKind::Reduced:
        case RoleKind::Piece:
          llvm_unreachable("a tile atom is not paired with this role");
        }
      }
      if (tile.place)
        atom.place = PiecePlace{tile.place->index, tile.place->position};
      collective.tileAtoms.push_back(atom);
    }
  for (const MaskPiece &masked : mask.pieces) {
    IndivisiblePiece &piece = collective.pieces.emplace_back();
    piece.extent = masked.extent;
    auto labels = [&](const std::vector<MaskFactor> &side,
                      std::vector<AtomLabel> &out) {
      for (const MaskFactor &factor : side)
        out.push_back(factor.isMesh ? digitLabel(factor.index)
                                    : tileLabel(factor.index));
    };
    labels(masked.lhs, piece.lhs);
    labels(masked.rhs, piece.rhs);
  }
  return instance;
}

Rational reduced(int64_t numerator, int64_t denominator) {
  int64_t divisor = std::gcd(numerator, denominator);
  return {numerator / divisor, denominator / divisor};
}

// `chain` as a plan over the digits of `instance`. Every step of a chain that
// plan() produces has a launch plus whole rounds, so a permute's rounds are the
// crossed axes' and the other steps are priced from their group alone.
SymbolicPlan symbolicPlanOf(const std::vector<PrimitiveStep> &chain,
                            const Instance &instance,
                            const CostBinding &binding, int64_t inputPayload) {
  auto digitOfAtom = [&](const StepAtom &atom) {
    auto it = llvm::find(instance.atomOfDigit, std::pair{atom.axis, atom.atom});
    assert(it != instance.atomOfDigit.end());
    return static_cast<size_t>(it - instance.atomOfDigit.begin());
  };
  auto isIdle = [&](const StepAtom &atom) {
    for (const MeshAtom &meshAtom : instance.collective.meshAtoms)
      if (meshAtom.axis == atom.axis && meshAtom.atom == atom.atom)
        return meshAtom.in.kind == AtomRole::Replicate &&
               meshAtom.out.kind == AtomRole::Replicate;
    llvm_unreachable("a step atom is a mesh atom");
  };
  SymbolicPlan plan;
  for (const PrimitiveStep &step : chain) {
    if (step.kind == PrimitiveKind::LocalSlice ||
        (step.latency == 0 && step.transferTime == 0))
      continue;
    assert(step.payloadIn > 0 && "a communicating step moves a payload");
    SymbolicStep symbolic;
    symbolic.kind = step.kind;
    symbolic.payloadMultiplier = reduced(step.payloadIn, inputPayload);
    [[maybe_unused]] int64_t roundLatency = step.latency - binding.launch;
    for (const StepAtom &atom : step.atoms) {
      symbolic.digits.push_back(digitOfAtom(atom));
      symbolic.groupExtent *= atom.extent;
    }
    if (step.kind == PrimitiveKind::Permute) {
      [[maybe_unused]] int64_t crossedLatency = 0;
      std::vector<bool> crossed(binding.lambda.size());
      for (const StepAtom &atom : step.atoms)
        if (step.volume[atom.axis] > 0 && !crossed[atom.axis]) {
          crossed[atom.axis] = true;
          crossedLatency += binding.lambda[atom.axis];
        }
      assert(crossedLatency == roundLatency &&
             "a permute pays one round per axis it crosses");
      for (const StepAtom &atom : step.atoms) {
        symbolic.rounds.push_back(crossed[atom.axis] ? 1 : 0);
        symbolic.volumePerPayload.push_back(
            crossed[atom.axis] ? step.volume[atom.axis] / step.payloadIn : 0.0);
      }
      // A swap with an idle digit is a conjugation (D16).
      if (step.atoms.size() == 2 &&
          isIdle(step.atoms[1]) != isIdle(step.atoms[0])) {
        bool targetSecond = isIdle(step.atoms[1]);
        plan.guards.push_back({digitOfAtom(step.atoms[targetSecond ? 1 : 0]),
                               digitOfAtom(step.atoms[targetSecond ? 0 : 1])});
      }
    } else {
      assert(llvm::all_of(step.atoms,
                          [&](const StepAtom &other) {
                            return other.axis == step.atoms.front().axis;
                          }) &&
             "a step other than a permute crosses one axis");
      assert(roundLatency > 0 && "a step that moves data pays a round");
    }
    plan.steps.push_back(std::move(symbolic));
  }
  return plan;
}

// A small deterministic generator, so a frontier does not depend on the
// standard library's distributions.
class SampleRandom {
public:
  uint64_t next() {
    state += 0x9e3779b97f4a7c15ull;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }
  size_t below(size_t bound) { return next() % bound; }
  // Uniform in [0, 1).
  double unit() { return (next() >> 11) * (1.0 / 9007199254740992.0); }

private:
  uint64_t state = 0x5eed1de5;
};

struct LinkClass {
  // Bytes per ns and ns per round.
  double bandwidth;
  double roundLatency;
};

// Chip-to-chip, torus, ring and scale-out links.
constexpr LinkClass kLinkClasses[] = {
    {725.0, 2000.0}, {274.9, 5000.0}, {68.7, 10000.0}, {50.0, 15000.0}};
constexpr int64_t kLaunchLatencies[] = {2000, 5000, 15000};
constexpr size_t kBindingSamples = 8;
// Per-device input tile bytes of the three payload decades.
constexpr int64_t kPayloadSamples[] = {128, 64 * 1024, 4 * 1024 * 1024};

std::vector<CostBinding> sampleBindings(size_t numDigits) {
  SampleRandom random;
  std::vector<CostBinding> bindings;
  for (size_t sample = 0; sample < kBindingSamples; ++sample) {
    CostBinding binding;
    size_t numAxes = 0;
    for (size_t digit = 0; digit < numDigits; ++digit) {
      // The first half of the sample keeps digits on axes of their own; the
      // second half lets a digit join an earlier digit's axis.
      if (sample >= kBindingSamples / 2 && digit > 0 && random.below(2))
        binding.axisOf.push_back(binding.axisOf[random.below(digit)]);
      else
        binding.axisOf.push_back(numAxes++);
    }
    if (sample == 0) {
      // The mesh defaults.
      binding.lambda.assign(numAxes, MeshCostParams::kDefaultRoundLatency);
      binding.beta.assign(numAxes, MeshCostParams::kDefaultBandwidth);
      binding.launch = MeshCostParams::kDefaultLaunchLatency;
    } else {
      for (size_t axis = 0; axis < numAxes; ++axis) {
        const LinkClass &link = kLinkClasses[random.below(4)];
        // Log-uniform jitter of a factor up to 1.65 either way.
        binding.beta.push_back(link.bandwidth *
                               std::exp(0.5 * (2 * random.unit() - 1)));
        binding.lambda.push_back(std::max<int64_t>(
            1, std::llround(link.roundLatency *
                            std::exp(0.5 * (2 * random.unit() - 1)))));
      }
      binding.launch = kLaunchLatencies[random.below(3)];
    }
    bindings.push_back(std::move(binding));
  }
  return bindings;
}

// The smallest payload of at least `targetBytes` whose element count is
// `mask`'s divisibility class and a multiple of its input tile, or nullopt when
// no payload is both.
std::optional<int64_t> samplePayloadBytes(const Mask &mask,
                                          int64_t targetBytes) {
  int64_t modulus = divisibilityModulus(mask);
  int64_t inputElements = 1;
  for (const MaskTile &tile : mask.tiles)
    if (tile.isInput)
      inputElements *= tile.extent;
  int64_t targetElements =
      std::max<int64_t>(1, targetBytes / mask.elementBytes);
  int64_t residue = mask.divisibility;
  int64_t above = std::max<int64_t>(0, targetElements - residue);
  int64_t elements = residue + modulus * ((above + modulus - 1) / modulus);
  // The elements that are in the class repeat every `modulus`; a multiple of
  // the input tile among them recurs within `inputElements` steps.
  for (int64_t step = 0; step < inputElements; ++step, elements += modulus)
    if (elements > 0 && elements % inputElements == 0)
      return elements * mask.elementBytes;
  return std::nullopt;
}

} // namespace

std::optional<int64_t> greedyPrice(const Mask &mask, const CostBinding &binding,
                                   int64_t payloadBytes) {
  Instance instance = instantiate(mask, binding, payloadBytes);
  PlanOptions options;
  options.budget = PlanBudget{};
  options.budget->kOrder = 1;
  std::string failureReason;
  std::optional<std::vector<PrimitiveStep>> chain =
      plan(instance.collective, instance.params, failureReason, options);
  if (!chain)
    return std::nullopt;
  return totalDuration(*chain);
}

std::optional<SymbolicPlan> sampledPlan(const Mask &mask,
                                        const CostBinding &binding,
                                        int64_t payloadBytes) {
  Instance instance = instantiate(mask, binding, payloadBytes);
  std::string failureReason;
  std::optional<std::vector<PrimitiveStep>> chain =
      plan(instance.collective, instance.params, failureReason);
  if (!chain)
    return std::nullopt;
  return symbolicPlanOf(*chain, instance, binding, payloadBytes);
}

Frontier buildFrontier(const Mask &mask) {
  Frontier frontier;
  for (const CostBinding &binding : sampleBindings(mask.digits.size()))
    for (int64_t targetBytes : kPayloadSamples) {
      std::optional<int64_t> sampled = samplePayloadBytes(mask, targetBytes);
      if (!sampled)
        continue;
      std::optional<SymbolicPlan> symbolic =
          sampledPlan(mask, binding, *sampled);
      if (symbolic && !llvm::is_contained(frontier, *symbolic))
        frontier.push_back(std::move(*symbolic));
    }
  return frontier;
}

namespace {

// The footprint of `step` over one axis at `binding` with input payload
// `payloadIn`.
PrimitiveStep singleAxisFootprint(const SymbolicStep &step, size_t axis,
                                  const CostBinding &binding,
                                  int64_t payloadIn) {
  MeshCostParams params({step.groupExtent}, {binding.beta[axis]},
                        {binding.lambda[axis]}, binding.launch);
  std::vector<StepAtom> atoms = {{0, 0, step.groupExtent, 1}};
  switch (step.kind) {
  case PrimitiveKind::AllReduce:
    return allReduceFootprint(atoms, payloadIn, params);
  case PrimitiveKind::ReduceScatter:
    return reduceScatterFootprint(atoms, payloadIn, params);
  case PrimitiveKind::AllGather:
    return allGatherFootprint(atoms, payloadIn, params);
  case PrimitiveKind::AllToAll:
    return allToAllFootprint(atoms, payloadIn, params);
  case PrimitiveKind::Permute:
  case PrimitiveKind::LocalSlice:
    break;
  }
  llvm_unreachable("a symbolic step is a permute or crosses one axis");
}

// `plan` at `binding` and payload, or nullopt when it is not legal there: a
// conjugation onto an axis that is not faster, or a step other than a permute
// whose digits the binding spreads over several axes.
std::optional<int64_t> priceOf(const SymbolicPlan &plan,
                               const CostBinding &binding,
                               int64_t payloadBytes) {
  for (const ConjugationGuard &guard : plan.guards)
    if (binding.beta[binding.axisOf[guard.faster]] <=
        binding.beta[binding.axisOf[guard.slower]])
      return std::nullopt;
  int64_t total = 0;
  for (const SymbolicStep &step : plan.steps) {
    int64_t payloadIn = payloadBytes * step.payloadMultiplier.numerator /
                        step.payloadMultiplier.denominator;
    if (step.kind != PrimitiveKind::Permute) {
      size_t axis = binding.axisOf[step.digits.front()];
      if (llvm::any_of(step.digits, [&](size_t digit) {
            return binding.axisOf[digit] != axis;
          }))
        return std::nullopt;
      total += singleAxisFootprint(step, axis, binding, payloadIn)
                   .isolatedDuration();
      continue;
    }
    // Rounds and volume on each axis the permute's digits sit on.
    std::map<size_t, std::pair<int64_t, double>> perAxis;
    for (size_t i = 0; i < step.digits.size(); ++i) {
      auto &[rounds, volume] = perAxis[binding.axisOf[step.digits[i]]];
      rounds = std::max(rounds, step.rounds[i]);
      volume = std::max(volume, step.volumePerPayload[i]);
    }
    int64_t latency = binding.launch;
    double transfer = 0;
    for (const auto &[axis, roundsAndVolume] : perAxis) {
      latency += roundsAndVolume.first * binding.lambda[axis];
      transfer = std::max(transfer, roundsAndVolume.second * payloadIn /
                                        binding.beta[axis]);
    }
    total += latency + std::llround(transfer);
  }
  return total;
}

} // namespace

std::optional<int64_t> evaluate(const Frontier &frontier,
                                const CostBinding &binding,
                                int64_t payloadBytes) {
  std::optional<int64_t> best;
  for (const SymbolicPlan &plan : frontier) {
    std::optional<int64_t> cost = priceOf(plan, binding, payloadBytes);
    if (cost && (!best || *cost < *best))
      best = cost;
  }
  return best;
}

CostBinding bindingOf(const NormalizedCollective &collective,
                      const MeshCostParams &params) {
  CostBinding binding;
  binding.launch = params.launchLatency;
  std::map<size_t, size_t> axisOfPhysical;
  for (const MeshAtom &atom : collective.meshAtoms) {
    if (isDroppedFromMask(atom))
      continue;
    auto [it, fresh] =
        axisOfPhysical.try_emplace(atom.axis, axisOfPhysical.size());
    if (fresh) {
      binding.lambda.push_back(params.roundLatency[atom.axis]);
      binding.beta.push_back(params.bandwidth[atom.axis]);
    }
    binding.axisOf.push_back(it->second);
  }
  return binding;
}

std::optional<int64_t> CollectiveMemo::price(const Mask &mask,
                                             const CostBinding &binding,
                                             int64_t payloadBytes) {
  assert(payloadBytes % mask.elementBytes == 0 &&
         (payloadBytes / mask.elementBytes) % divisibilityModulus(mask) ==
             mask.divisibility &&
         "the payload must be in the mask's divisibility class");
  if (isGreedyClass(mask)) {
    ++counters.greedyPrices;
    return greedyPrice(mask, binding, payloadBytes);
  }
  CanonicalMask canonicalMask = canonicalize(mask);
  CostBinding canonicalBinding = binding;
  for (auto [position, original] : llvm::enumerate(canonicalMask.digitOrder))
    canonicalBinding.axisOf[position] = binding.axisOf[original];
  std::shared_ptr<const Frontier> frontier =
      cache.lookupCollectiveFrontier(target, canonicalMask.key);
  if (frontier) {
    ++counters.hits;
  } else {
    Frontier built = buildFrontier(canonicalMask.mask);
    ++counters.builds;
    counters.builtPlans += built.size();
    counters.largestFrontier =
        std::max<uint64_t>(counters.largestFrontier, built.size());
    frontier = cache.insertCollectiveFrontier(target, canonicalMask.key,
                                              std::move(built));
  }
  std::optional<int64_t> priced =
      distributed::evaluate(*frontier, canonicalBinding, payloadBytes);
  if (priced)
    return priced;
  // Every plan of the frontier is illegal at this binding.
  ++counters.greedyPrices;
  return greedyPrice(mask, binding, payloadBytes);
}

std::optional<int64_t> CollectiveMemo::evaluate(const Key &key,
                                                const CostBinding &binding,
                                                int64_t payloadBytes) {
  std::shared_ptr<const Frontier> frontier =
      cache.lookupCollectiveFrontier(target, key);
  if (!frontier)
    return std::nullopt;
  ++counters.hits;
  return distributed::evaluate(*frontier, binding, payloadBytes);
}

} // namespace mlir::enzyme::distributed
