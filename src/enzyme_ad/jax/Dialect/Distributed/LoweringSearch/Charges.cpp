#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Charges.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"

#include <deque>
#include <set>

namespace mlir::enzyme::distributed {

ItemIndex::ItemIndex(const BlameSummary &summary, Cost linkPrice)
    : itemsOf(summary.support.size()) {
  auto add = [&](ArrayRef<BlameItem> items, Cost scale) {
    for (const BlameItem &item : items) {
      SmallVector<unsigned> &bits = bitsOf.emplace_back();
      for (unsigned bit : item.mask.set_bits()) {
        itemsOf[bit].push_back(amounts.size());
        bits.push_back(bit);
      }
      amounts.push_back(scale * item.amount);
    }
  };
  add(summary.compute, 1);
  add(summary.communication, linkPrice);
}

namespace {

//===----------------------------------------------------------------------===//
// Scores and pools
//
// The score of a candidate at a level is defined as the least overhead over the
// sets of supported sub-digits of extent 2 that hold the level's counts. It is
// computed greedily, and `check-greedy` compares that with exact enumeration.
// Overhead is a coverage function (an item is paid once if any held sub-digit
// meets it), and each greedy round adds the sub-digit of least marginal
// overhead. The picks are nested in the level, so one run gives every level of
// its shape:
//   - inputs only, or outputs only: j picks from that side;
//   - both: j rounds, each picking the best input and then the best output.
// A pool is found the same way with each sub-digit forced into the first pick.
//===----------------------------------------------------------------------===//

enum class Shape { Inputs, Outputs, Both };

Shape shapeOf(Level level) {
  if (level.outputs == 0)
    return Shape::Inputs;
  return level.inputs == 0 ? Shape::Outputs : Shape::Both;
}

// The unforced greedy run of a shape. A forced run of the same shape is cut
// short against it once their held sets agree.
struct GreedyReference {
  ArrayRef<SubDigitMask> sets;
  ArrayRef<Cost> costs;
};

// The overheads after each round of the greedy picks from the sub-digits in
// `pickable`, with `forced`, if any, picked first. The run ends at the first
// of:
//   - a round in which a side of `shape` has nothing left to pick, so the
//     length is the deepest level of the shape reached;
//   - a round whose overhead exceeds `limit`, since overheads only grow;
//   - `maxRounds` rounds.
// Empty if `forced` is on a side `shape` does not hold. If `sets` is given, it
// receives the held set after each round. Once the held set matches
// `reference`'s after the same round, the picks coincide from there on, so the
// reference's remaining overheads are appended instead.
SmallVector<Cost> greedyRun(const ItemIndex &index, const HoldSpace &space,
                            Shape shape, const SubDigitMask &pickable,
                            std::optional<unsigned> forced, Cost limit,
                            unsigned maxRounds,
                            SmallVectorImpl<SubDigitMask> *sets = nullptr,
                            const GreedyReference *reference = nullptr) {
  auto sideOf = [&](unsigned bit) {
    return bit < space.numInputs ? Shape::Inputs : Shape::Outputs;
  };
  if (forced && shape != Shape::Both && sideOf(*forced) != shape)
    return {};
  SubDigitMask held(pickable.size());
  // The sub-digits left to pick on each side, in bit order so that a tie in
  // marginal overhead goes to the lowest bit.
  SmallVector<unsigned> inputsLeft, outputsLeft;
  for (unsigned bit : pickable.set_bits())
    (sideOf(bit) == Shape::Inputs ? inputsLeft : outputsLeft).push_back(bit);
  SmallVector<char> paid(index.amounts.size(), false);
  SmallVector<Cost> costs;
  Cost current = 0;
  // A bit's marginal is summed over its unpaid items in item order, and again
  // only once one of its items is paid.
  SmallVector<Cost> marginals(pickable.size(), 0);
  SmallVector<char> stale(pickable.size(), true);
  auto marginalOf = [&](unsigned bit) {
    if (stale[bit]) {
      Cost marginal = 0;
      for (unsigned item : index.itemsOf[bit])
        if (!paid[item])
          marginal += index.amounts[item];
      marginals[bit] = marginal;
      stale[bit] = false;
    }
    return marginals[bit];
  };
  auto pickFrom = [&](Shape side, std::optional<unsigned> force) {
    SmallVectorImpl<unsigned> &left =
        side == Shape::Inputs ? inputsLeft : outputsLeft;
    SmallVectorImpl<unsigned>::iterator chosen = left.end();
    Cost chosenMarginal = 0;
    if (force) {
      chosen = llvm::find(left, *force);
      chosenMarginal = marginalOf(*force);
    } else {
      for (auto it = left.begin(); it != left.end(); ++it) {
        Cost marginal = marginalOf(*it);
        if (chosen == left.end() || marginal < chosenMarginal) {
          chosen = it;
          chosenMarginal = marginal;
        }
      }
    }
    if (chosen == left.end())
      return false;
    unsigned bit = *chosen;
    for (unsigned item : index.itemsOf[bit])
      if (!paid[item]) {
        paid[item] = true;
        for (unsigned affected : index.bitsOf[item])
          stale[affected] = true;
      }
    held.set(bit);
    left.erase(chosen);
    current += chosenMarginal;
    return true;
  };

  for (bool first = true;; first = false) {
    std::optional<unsigned> force = first ? forced : std::nullopt;
    bool ok = true;
    if (shape == Shape::Both) {
      // The forced sub-digit takes its own side's pick of the first round.
      std::optional<unsigned> forcedInput, forcedOutput;
      if (force)
        (sideOf(*force) == Shape::Inputs ? forcedInput : forcedOutput) = force;
      ok = pickFrom(Shape::Inputs, forcedInput) &&
           pickFrom(Shape::Outputs, forcedOutput);
    } else {
      ok = pickFrom(shape, force);
    }
    if (!ok || current > limit)
      break;
    costs.push_back(current);
    if (sets)
      sets->push_back(held);
    if (costs.size() >= maxRounds)
      break;
    size_t round = costs.size() - 1;
    if (reference && round < reference->sets.size() &&
        reference->sets[round] == held) {
      costs.append(reference->costs.begin() +
                       std::min(costs.size(), reference->costs.size()),
                   reference->costs.end());
      break;
    }
  }
  return costs;
}

// The sub-digits of `summary` a level's sets may hold, of those `allowed`.
SubDigitMask pickableOf(const BlameSummary &summary, const HoldSpace &space,
                        const SubDigitMask &allowed) {
  SubDigitMask pickable = summary.support;
  pickable &= space.eligible;
  pickable &= allowed;
  return pickable;
}

// The level of `shape` that holds `count` sub-digits on each side it holds.
Level levelOf(Shape shape, unsigned count) {
  switch (shape) {
  case Shape::Inputs:
    return {count, 0};
  case Shape::Outputs:
    return {0, count};
  case Shape::Both:
    return {count, count};
  }
  llvm_unreachable("covered switch");
}

// Overload of levelScoreWithin that reuses an index already built over
// `summary`'s items.
std::optional<Cost> levelScoreWithin(const BlameSummary &summary,
                                     const ItemIndex &index,
                                     const HoldSpace &space, Level level,
                                     const SubDigitMask &allowed) {
  Shape shape = shapeOf(level);
  unsigned count = shape == Shape::Outputs ? level.outputs : level.inputs;
  SmallVector<Cost> costs =
      greedyRun(index, space, shape, pickableOf(summary, space, allowed),
                std::nullopt, std::numeric_limits<Cost>::infinity(), count);
  if (costs.size() < count)
    return std::nullopt;
  return costs[count - 1];
}

//===----------------------------------------------------------------------===//
// Policies
//
// A policy seats candidates at one level from their standings there. The
// candidates that score at the level are the only ones it may seat.
//===----------------------------------------------------------------------===//

SmallVector<unsigned> scoredCandidates(ArrayRef<LevelStanding> standings) {
  SmallVector<unsigned> scored;
  for (auto [index, standing] : llvm::enumerate(standings))
    if (standing.score)
      scored.push_back(index);
  return scored;
}

// Groups the scored candidates by identical pool and keeps each group's least
// score (the lowest index on a tie). Returns one leader per group, in the order
// the groups first appear.
SmallVector<unsigned> poolLeaders(ArrayRef<LevelStanding> standings) {
  SmallVector<unsigned> leaders;
  llvm::DenseMap<SubDigitMask, size_t> position;
  for (unsigned index : scoredCandidates(standings)) {
    auto [same, inserted] =
        position.try_emplace(standings[index].pool, leaders.size());
    if (inserted)
      leaders.push_back(index);
    else if (*standings[index].score < *standings[leaders[same->second]].score)
      leaders[same->second] = index;
  }
  return leaders;
}

// Every candidate that scores is a seat.
class AllPolicy : public FrontierPolicy {
public:
  StringRef name() const override { return "all"; }

  SmallVector<unsigned> seat(ArrayRef<BlameSummary>, ArrayRef<ItemIndex>,
                             ArrayRef<LevelStanding> standings, Level, unsigned,
                             Cost, const HoldSpace &) const override {
    return scoredCandidates(standings);
  }
};

// The `size` pool leaders with the least scores.
class StrictPolicy : public FrontierPolicy {
public:
  StringRef name() const override { return "strict"; }

  SmallVector<unsigned> seat(ArrayRef<BlameSummary>, ArrayRef<ItemIndex>,
                             ArrayRef<LevelStanding> standings, Level,
                             unsigned size, Cost,
                             const HoldSpace &) const override {
    SmallVector<unsigned> leaders = poolLeaders(standings);
    llvm::stable_sort(leaders, [&](unsigned lhs, unsigned rhs) {
      return *standings[lhs].score < *standings[rhs].score;
    });
    leaders.resize(std::min<size_t>(size, leaders.size()));
    llvm::sort(leaders);
    return leaders;
  }
};

// A seat whose score exceeds a leader's by this many tolerances has an
// affinity to it below e^-kNegligibleTolerances, which is taken as 0.
constexpr double kNegligibleTolerances = 20;

// Pool leaders chosen to cover one another's regions. Seat U serves leader T
// with an affinity: how well U does when held to sub-digits of T's pool,
// relative to T's own score. Each leader's weight is how near its score is to
// the best. Seats are picked greedily, each round taking the one that adds the
// most weighted coverage, up to `size`.
//
// Most of the affinity matrix needs no greedy run:
//   - U against itself is 1, and U far worse than T is 0;
//   - when U's own best set at the level lies in T's pool, a greedy run held to
//     the pool makes the same picks, so U's score within it is its own score;
//   - U's run depends on T only through the sub-digits of T's pool that U
//     supports, and leaders often share them.
class SoftCoverPolicy : public FrontierPolicy {
public:
  StringRef name() const override { return "soft-cover"; }

  SmallVector<unsigned> seat(ArrayRef<BlameSummary> candidates,
                             ArrayRef<ItemIndex> indexes,
                             ArrayRef<LevelStanding> standings, Level level,
                             unsigned size, Cost tolerance,
                             const HoldSpace &space) const override {
    SmallVector<unsigned> leaders = poolLeaders(standings);
    Cost best = *standings[leaders.front()].score;
    for (unsigned leader : leaders)
      best = std::min(best, *standings[leader].score);
    auto decay = [&](Cost excess) {
      return tolerance > 0 ? std::exp(-excess / tolerance)
                           : (excess <= 0 ? 1.0 : 0.0);
    };
    size_t count = leaders.size();
    SmallVector<double> quality;
    for (unsigned leader : leaders)
      quality.push_back(decay(*standings[leader].score - best));
    // affinity[u][t]: how well leader u serves leader t.
    SmallVector<SmallVector<double>> affinity(count,
                                              SmallVector<double>(count, 0.0));
    for (size_t u = 0; u < count; ++u) {
      const unsigned seatIndex = leaders[u];
      const LevelStanding &server = standings[seatIndex];
      // U's score within each distinct set of sub-digits it may pick from.
      llvm::DenseMap<SubDigitMask, std::optional<Cost>> scoreWithin;
      for (size_t t = 0; t < count; ++t) {
        const LevelStanding &served = standings[leaders[t]];
        if (u == t) {
          affinity[u][t] = 1;
          continue;
        }
        // A seat far worse than t's own score serves it negligibly.
        if (tolerance > 0 &&
            *server.score - *served.score > kNegligibleTolerances * tolerance)
          continue;
        std::optional<Cost> within;
        if (!server.picks.test(served.pool)) {
          within = server.score;
        } else {
          SubDigitMask pickable =
              pickableOf(candidates[seatIndex], space, served.pool);
          auto [found, inserted] = scoreWithin.try_emplace(pickable);
          if (inserted)
            found->second =
                levelScoreWithin(candidates[seatIndex], indexes[seatIndex],
                                 space, level, served.pool);
          within = found->second;
        }
        if (within)
          affinity[u][t] = decay(std::max<Cost>(0, *within - *served.score));
      }
    }

    SmallVector<double> covered(count, 0.0);
    SmallVector<unsigned> seats;
    SmallVector<bool> picked(count, false);
    while (seats.size() < size) {
      double bestGain = 0;
      std::optional<size_t> bestLeader;
      for (size_t u = 0; u < count; ++u) {
        if (picked[u])
          continue;
        double gain = 0;
        for (size_t t = 0; t < count; ++t)
          gain += quality[t] * std::max(0.0, affinity[u][t] - covered[t]);
        if (gain > bestGain + 1e-12) {
          bestGain = gain;
          bestLeader = u;
        }
      }
      if (!bestLeader)
        break;
      picked[*bestLeader] = true;
      seats.push_back(leaders[*bestLeader]);
      for (size_t t = 0; t < count; ++t)
        covered[t] = std::max(covered[t], affinity[*bestLeader][t]);
    }
    llvm::sort(seats);
    return seats;
  }
};

const SmallVector<std::unique_ptr<FrontierPolicy>> &policies() {
  static const SmallVector<std::unique_ptr<FrontierPolicy>> registered = [] {
    SmallVector<std::unique_ptr<FrontierPolicy>> all;
    all.push_back(std::make_unique<SoftCoverPolicy>());
    all.push_back(std::make_unique<StrictPolicy>());
    all.push_back(std::make_unique<AllPolicy>());
    return all;
  }();
  return registered;
}

//===----------------------------------------------------------------------===//
// Composition
//
// A rule step is a chain of occurrences from the key's input tensor to its
// output tensor. A candidate of the key applies one step and chooses, for each
// occurrence that reads the input tensor or writes the output tensor, a seat of
// that occurrence's key's frontier. The candidate's items are:
//
//   - the rule's compute overhead: what the occurrences cost together over the
//     key's all-local cost, on every sub-digit the base step cannot hold;
//   - the chosen seats' items, restricted to the side the occurrence touches,
//     remapped to the key's sub-digits and scaled by how many times the
//     occurrence runs;
//   - per relayout, one communication item over every sub-digit not carried
//     through it as batch: a relayout is where the layout changes, so holding
//     any of them pays its exchange once.
//
// Its support is the sub-digits that every occurrence using them can hold. An
// occurrence that batches a sub-digit, or does not touch it, does not use it.
// An occurrence between the ends chooses no seat and adds no end. Relayouts
// there still pay their exchanges, and all-Parallel stages (a twiddle) hold
// every sub-digit.
//===----------------------------------------------------------------------===//

// Marks a table bit with no counterpart in the step's key.
constexpr int kNoBit = -1;

// An occurrence that reads the step's input tensor or writes its output
// tensor, and how its key's sub-digits correspond to the step's key's.
struct EndOccurrence {
  unsigned occurrence;
  // How the step's digits make the occurrence's key read its axes.
  Opinion opinion;
  bool readsInput, writesOutput;
  // How many times the occurrence runs over the key's operand: the extent of
  // the digits its tensors carry as batch.
  uint64_t batch;
  // Per bit of the occurrence's key's table, the bit of the step's key it is a
  // piece of on the side the occurrence touches, or kNoBit.
  SmallVector<int> keyBit;
  // The (occurrence bit, key bit) pairs of the sub-digits the occurrence uses.
  SmallVector<std::pair<unsigned, unsigned>> uses;
};

// A relayout of the step: its exchange is paid once by any sub-digit in `mask`,
// the ones that take part in it.
struct RelayoutExchange {
  SubDigitMask mask;
  Cost amount;
};

// What a rule step contributes to every candidate that applies it, whatever
// seats it chooses.
struct ApplicationFacts {
  // The key's sub-digits the step has a piece for. The others cannot be held
  // by the step.
  SubDigitMask held;
  // The sub-digits an end occurrence uses without a corresponding sub-digit of
  // its own key to hold: no seat can support them.
  SubDigitMask blocked;
  SmallVector<EndOccurrence> ends;
  // The overhead of the step's occurrences over the key's all-local cost.
  Cost ruleAmount = 0;
  SmallVector<RelayoutExchange> exchanges;
};

// A piece of a root atom: its bit and the star it travels with.
struct RootPiece {
  unsigned bit;
  bool isOutput;
  unsigned leader;
  // The index of the piece in its atom, and the atom's piece count.
  size_t index, count;
  SubDigit subDigit;
};

// How many times `occurrence` runs: the extent of the digits its input tensor
// carries as batch.
uint64_t batchExtentOf(const StepGraph &graph,
                       const StepGraph::Occurrence &occurrence) {
  uint64_t extent = 1;
  for (DigitId digit : replicatedDigits(graph, occurrence, 0))
    extent *= graph.digitExtents[digit];
  return extent;
}

// Whether the star with leader `leader` is carried through `relayout` as batch
// on both its tensors, so that it moves with no exchange.
bool passesAsBatch(const llvm::IntEqClasses &stars, const StepGraph &graph,
                   const StepGraph::Occurrence &relayout, unsigned leader) {
  auto inStar = [&](DigitId digit) {
    return stars.findLeader(digit) == leader;
  };
  for (const auto &digits : relayout.axes)
    if (llvm::any_of(digits, inStar))
      return false;
  return llvm::any_of(replicatedDigits(graph, relayout, 0), inStar) &&
         llvm::any_of(replicatedDigits(graph, relayout, 1), inStar);
}

// An occurrence's key table and the sub-digits of its key's axes' atoms.
struct ChildPieces {
  const Table &table;
  // Per key axis of the occurrence's key, per atom (the digits of
  // StepGraph::Occurrence::axes), the sub-digits.
  SmallVector<SmallVector<SmallVector<SubDigit>>> axes;
};

ChildPieces childPiecesOf(DerivationCache::Access &derivation,
                          StructureCache &structures, const StepGraph &graph,
                          const StepGraph::Occurrence &occurrence,
                          const Opinion &opinion) {
  ChildPieces child{structures.table(derivation, occurrence.key, opinion), {}};
  for (auto [axis, digits] : llvm::enumerate(occurrence.axes)) {
    SmallVector<uint64_t> extents = llvm::map_to_vector(
        digits, [&](DigitId digit) { return graph.digitExtents[digit]; });
    child.axes.push_back(subDigitsOfAtoms(axis, opinion[axis], extents));
  }
  return child;
}

// How `occurrence` uses a root piece: whether it touches the piece's star and,
// of its key's table on the piece's side, the bit of the sub-digit that is the
// same piece of the same extent. A differently factored digit has no such
// sub-digit.
struct PieceUse {
  bool touched = false;
  std::optional<unsigned> childBit;
};

PieceUse useOf(const llvm::IntEqClasses &stars,
               const StepGraph::Occurrence &occurrence,
               const ChildPieces &child, const RootPiece &piece) {
  PieceUse use;
  ArrayRef<SubDigit> list =
      piece.isOutput ? child.table.outputs : child.table.inputs;
  unsigned offset = piece.isOutput ? child.table.inputs.size() : 0;
  for (auto [axis, digits] : llvm::enumerate(occurrence.axes))
    for (auto [atom, digit] : llvm::enumerate(digits)) {
      if (stars.findLeader(digit) != piece.leader)
        continue;
      use.touched = true;
      const SmallVector<SubDigit> &pieces = child.axes[axis][atom];
      if (pieces.size() != piece.count ||
          pieces[piece.index].extent != piece.subDigit.extent)
        continue;
      const SubDigit *found = llvm::find(list, pieces[piece.index]);
      if (found != list.end() && !use.childBit)
        use.childBit = offset + (found - list.begin());
    }
  return use;
}

// The sub-digits the base step of `key` holds: those on its Parallel axes. A
// Local axis cannot be held and a CustomTerminal one only by a rule.
SubDigitMask baseSupportOf(const PropagationKey &key, const Table &table) {
  SubDigitMask support(table.inputs.size() + table.outputs.size());
  unsigned bit = 0;
  for (ArrayRef<SubDigit> list :
       {ArrayRef(table.inputs), ArrayRef(table.outputs)})
    for (SubDigit subDigit : list) {
      switch (
          key.getSpec().description.signature.axes[subDigit.axis].getKind()) {
      case AxisSignature::Kind::Parallel:
        support.set(bit);
        break;
      case AxisSignature::Kind::Local:
      case AxisSignature::Kind::CustomTerminal:
        break;
      case AxisSignature::Kind::Reduce:
      case AxisSignature::Kind::Custom:
        llvm::report_fatal_error(
            "not yet implemented: charges of a key with a reduce or custom "
            "axis");
      }
      ++bit;
    }
  return support;
}

// Whether every axis of `key` is Parallel, so that its base step holds every
// sub-digit.
bool isAllParallel(const PropagationKey &key) {
  return llvm::all_of(key.getSpec().description.signature.axes,
                      [](const AxisSignature &axis) {
                        return axis.getKind() == AxisSignature::Kind::Parallel;
                      });
}

// The base candidates of `key`: its term with every mesh digit local, which
// carries no items.
SmallVector<BlameSummary> baseCandidatesOf(BottomUpExpander &expander,
                                           KeyId key, const Table &table) {
  SubDigitMask support = baseSupportOf(expander.key(key), table);
  SmallVector<BlameSummary> candidates;
  for (auto [index, step] : llvm::enumerate(expander.steps(key)))
    if (step.isBase())
      candidates.push_back(
          {support,
           {},
           {},
           SmallVector<CommunicationCoefficient>(support.size()),
           StepRef{key, static_cast<unsigned>(index)}});
  return candidates;
}

ApplicationFacts applicationFacts(DerivationCache::Access &derivation,
                                  StructureCache &structures, KeyId key,
                                  const Opinion &opinion,
                                  const StepGraph &graph, const Table &table,
                                  const Pricer &pricer) {
  BottomUpExpander &expander = derivation.expander;
  assert(graph.inputs.size() == 1 && graph.outputs.size() == 1 &&
         "a step with an occurrence chain has one input and one output");
  llvm::IntEqClasses stars = pairedDigitStars(expander, graph);
  size_t numBits = table.inputs.size() + table.outputs.size();

  // The step's pieces of the key's sub-digits.
  ApplicationFacts facts;
  facts.held = SubDigitMask(numBits);
  facts.blocked = SubDigitMask(numBits);
  SmallVector<RootPiece> pieces;
  SmallVector<SmallVector<uint64_t>> digitPrimes =
      digitPrimesOf(graph, stars, opinion);
  for (auto [axis, digits] : llvm::enumerate(graph.external)) {
    SmallVector<SmallVector<SubDigit>> atoms =
        atomSubDigits(graph, opinion, axis);
    for (auto [digit, atom] : llvm::zip_equal(digits, atoms))
      for (auto [index, subDigit] : llvm::enumerate(atom))
        for (bool isOutput : {false, true}) {
          ArrayRef<SubDigit> list = isOutput ? table.outputs : table.inputs;
          const SubDigit *found = llvm::find(list, subDigit);
          if (found == list.end())
            continue;
          unsigned bit =
              (isOutput ? table.inputs.size() : 0) + (found - list.begin());
          facts.held.set(bit);
          pieces.push_back({bit, isOutput, stars.findLeader(digit), index,
                            atom.size(), subDigit});
        }
  }

  Cost occurrencesCost = 0;
  for (auto [index, occurrence] : llvm::enumerate(graph.occurrences)) {
    const PropagationKey &occurrenceKey = expander.key(occurrence.key);
    assert(occurrence.tensorIndices.size() == 2 &&
           "an occurrence in a chain has one input and one output");
    uint64_t batch = batchExtentOf(graph, occurrence);
    occurrencesCost += batch * pricer(derivation, occurrence.key);

    if (occurrenceKey.getKind() == kRelayoutKind) {
      SubDigitMask mask(numBits);
      mask.set();
      for (const RootPiece &piece : pieces)
        if (passesAsBatch(stars, graph, occurrence, piece.leader))
          mask.reset(piece.bit);
      facts.exchanges.push_back(
          {std::move(mask), static_cast<Cost>(volumeOf(occurrenceKey)) *
                                static_cast<Cost>(batch)});
      continue;
    }

    bool readsInput = occurrence.tensorIndices.front() == graph.inputs.front();
    bool writesOutput =
        occurrence.tensorIndices.back() == graph.outputs.front();
    if (!readsInput && !writesOutput) {
      if (!isAllParallel(occurrenceKey))
        llvm::report_fatal_error(
            "not yet implemented: charges of a step with an interior stage "
            "that is not all-Parallel");
      continue;
    }

    Opinion childOpinion = childOpinionOf(occurrence, digitPrimes);
    ChildPieces child =
        childPiecesOf(derivation, structures, graph, occurrence, childOpinion);
    EndOccurrence end;
    end.occurrence = index;
    end.opinion = std::move(childOpinion);
    end.readsInput = readsInput;
    end.writesOutput = writesOutput;
    end.batch = batch;
    end.keyBit.assign(child.table.inputs.size() + child.table.outputs.size(),
                      kNoBit);
    for (const RootPiece &piece : pieces) {
      if (!(piece.isOutput ? writesOutput : readsInput))
        continue;
      PieceUse use = useOf(stars, occurrence, child, piece);
      if (!use.touched)
        continue;
      if (!use.childBit) {
        facts.blocked.set(piece.bit);
        continue;
      }
      end.keyBit[*use.childBit] = piece.bit;
      end.uses.emplace_back(*use.childBit, piece.bit);
    }
    facts.ends.push_back(std::move(end));
  }
  facts.ruleAmount =
      std::max<Cost>(0, occurrencesCost - pricer(derivation, key));
  return facts;
}

// The bits of `mask`, a mask over an end occurrence's key's table, in the
// step's key's table; those with no counterpart are dropped.
SubDigitMask remap(const SubDigitMask &mask, ArrayRef<int> keyBit,
                   size_t numBits) {
  SubDigitMask result(numBits);
  for (unsigned bit : mask.set_bits())
    if (keyBit[bit] != kNoBit)
      result.set(keyBit[bit]);
  return result;
}

// Adds `amount` over `mask` to `items`, merging it into the item with the same
// mask. Empty masks and zero amounts are dropped.
void addItem(SmallVector<BlameItem> &items, SubDigitMask mask, Cost amount) {
  if (mask.none() || amount == 0)
    return;
  BlameItem *same = llvm::find_if(
      items, [&](const BlameItem &item) { return item.mask == mask; });
  if (same != items.end())
    same->amount += amount;
  else
    items.push_back({std::move(mask), amount});
}

// Merges items until at most `limit` remain. Each merge takes the pair whose
// union overcounts least: a sub-digit of one item outside the other is charged
// at that item's amount. The union carries the sum of the two amounts. A held
// set that met either item meets the union, so a coarsened list never charges
// less. Unions of masks inside the support stay inside it.
void coarsen(SmallVector<BlameItem> &items, unsigned limit) {
  auto outside = [](const SubDigitMask &mask, const SubDigitMask &other) {
    SubDigitMask difference = mask;
    difference.reset(other);
    return static_cast<Cost>(difference.count());
  };
  while (items.size() > limit) {
    size_t first = 0, second = 1;
    Cost least = std::numeric_limits<Cost>::infinity();
    for (size_t i = 0; i < items.size(); ++i)
      for (size_t j = i + 1; j < items.size(); ++j) {
        Cost overcount =
            items[i].amount * outside(items[j].mask, items[i].mask) +
            items[j].amount * outside(items[i].mask, items[j].mask);
        if (overcount < least) {
          least = overcount;
          first = i;
          second = j;
        }
      }
    items[first].mask |= items[second].mask;
    items[first].amount += items[second].amount;
    items.erase(items.begin() + second);
    // The union can equal another item's mask.
    for (size_t other = 0; other < items.size(); ++other)
      if (other != first && items[other].mask == items[first].mask) {
        items[first].amount += items[other].amount;
        items.erase(items.begin() + other);
        break;
      }
  }
}

// The candidate that applies `step` and chooses `chosen[i]` for the i-th end
// occurrence. `notBase` is every sub-digit the key's base step cannot hold.
BlameSummary compose(const ApplicationFacts &facts,
                     ArrayRef<const BlameSummary *> chosen, StepRef step,
                     const SubDigitMask &notBase, unsigned maxItems) {
  size_t numBits = facts.held.size();
  BlameSummary candidate{facts.held, {}, {}, {}, step};
  candidate.coefficients.assign(numBits, {});
  candidate.support.reset(facts.blocked);
  for (auto [end, seat] : llvm::zip_equal(facts.ends, chosen))
    for (auto [childBit, keyBit] : end.uses)
      if (!seat->support[childBit])
        candidate.support.reset(keyBit);
  const SubDigitMask &support = candidate.support;

  auto restricted = [&](SubDigitMask mask) {
    mask &= support;
    return mask;
  };
  addItem(candidate.compute, restricted(notBase), facts.ruleAmount);
  for (const RelayoutExchange &exchange : facts.exchanges) {
    addItem(candidate.communication, restricted(exchange.mask),
            exchange.amount);
    for (unsigned bit : restricted(exchange.mask).set_bits()) {
      candidate.coefficients[bit].volume += exchange.amount;
      candidate.coefficients[bit].latency += 1;
    }
  }
  for (auto [end, seat] : llvm::zip_equal(facts.ends, chosen)) {
    for (const BlameItem &item : seat->compute)
      addItem(candidate.compute,
              restricted(remap(item.mask, end.keyBit, numBits)),
              item.amount * end.batch);
    for (const BlameItem &item : seat->communication)
      addItem(candidate.communication,
              restricted(remap(item.mask, end.keyBit, numBits)),
              item.amount * end.batch);
    for (auto [childBit, keyBit] : llvm::enumerate(end.keyBit))
      if (keyBit != kNoBit && support[keyBit]) {
        candidate.coefficients[keyBit].volume +=
            seat->coefficients[childBit].volume * end.batch;
        candidate.coefficients[keyBit].latency +=
            seat->coefficients[childBit].latency;
      }
  }
  coarsen(candidate.compute, maxItems);
  coarsen(candidate.communication, maxItems);
  return candidate;
}

// Per level, the standing of `summary` there, reusing `index` built over it.
std::map<Level, LevelStanding>
greedyStandingsOf(const BlameSummary &summary, const ItemIndex &index,
                  const HoldSpace &space, Cost tolerance, unsigned maxInputs,
                  unsigned maxOutputs) {
  std::map<Level, LevelStanding> standings;
  SubDigitMask pickable =
      pickableOf(summary, space, ~SubDigitMask(summary.support.size()));
  for (Shape shape : {Shape::Inputs, Shape::Outputs, Shape::Both}) {
    unsigned limit = shape == Shape::Inputs ? maxInputs
                     : shape == Shape::Outputs
                         ? maxOutputs
                         : std::min(maxInputs, maxOutputs);
    SmallVector<SubDigitMask> sets;
    SmallVector<Cost> costs =
        greedyRun(index, space, shape, pickable, std::nullopt,
                  std::numeric_limits<Cost>::infinity(), limit, &sets);
    costs.resize(std::min<size_t>(costs.size(), limit));
    // The shape's standings by held count minus one.
    SmallVector<LevelStanding> shapeStandings(costs.size());
    for (auto [index, score] : llvm::enumerate(costs)) {
      shapeStandings[index].score = score;
      shapeStandings[index].pool = sets[index];
      shapeStandings[index].picks = sets[index];
    }
    for (unsigned bit : pickable.set_bits()) {
      if (costs.empty())
        break;
      GreedyReference reference{sets, costs};
      SmallVector<Cost> forcedCosts = greedyRun(
          index, space, shape, pickable, bit, costs.back() + tolerance + 1e-9,
          costs.size(), nullptr, &reference);
      for (auto [index, cost] : llvm::enumerate(forcedCosts)) {
        if (index >= costs.size())
          break;
        LevelStanding &standing = shapeStandings[index];
        if (cost <= *standing.score + tolerance + 1e-9)
          standing.pool.set(bit);
      }
    }
    for (auto [index, standing] : llvm::enumerate(shapeStandings))
      standings[levelOf(shape, index + 1)] = std::move(standing);
  }
  return standings;
}

} // namespace

std::map<Level, LevelStanding>
greedyStandings(const BlameSummary &summary, const HoldSpace &space,
                Cost tolerance, unsigned maxInputs, unsigned maxOutputs) {
  return greedyStandingsOf(summary, ItemIndex(summary, space.linkPrice), space,
                           tolerance, maxInputs, maxOutputs);
}

std::optional<Cost> levelScoreWithin(const BlameSummary &summary,
                                     const HoldSpace &space, Level level,
                                     const SubDigitMask &allowed) {
  return levelScoreWithin(summary, ItemIndex(summary, space.linkPrice), space,
                          level, allowed);
}

std::map<Level, LevelStanding>
exactStandings(const BlameSummary &summary, const HoldSpace &space,
               Cost tolerance, unsigned maxInputs, unsigned maxOutputs) {
  size_t numBits = summary.support.size();
  SubDigitMask pickable = pickableOf(summary, space, ~SubDigitMask(numBits));
  SmallVector<unsigned> inputs, outputs;
  for (unsigned bit : pickable.set_bits())
    (bit < space.numInputs ? inputs : outputs).push_back(bit);

  // The sets of `count` bits of `bits`.
  auto choose = [](ArrayRef<unsigned> bits, unsigned count) {
    SmallVector<SmallVector<unsigned>> sets;
    for (uint64_t pattern = 0; pattern < (1ull << bits.size()); ++pattern) {
      if (static_cast<unsigned>(llvm::popcount(pattern)) != count)
        continue;
      SmallVector<unsigned> set;
      for (unsigned index = 0; index < bits.size(); ++index)
        if (pattern >> index & 1)
          set.push_back(bits[index]);
      sets.push_back(std::move(set));
    }
    return sets;
  };

  std::map<Level, LevelStanding> standings;
  auto standLevel = [&](Level level) {
    if (level.inputs > inputs.size() || level.outputs > outputs.size() ||
        level.inputs > maxInputs || level.outputs > maxOutputs)
      return;
    std::optional<Cost> least;
    SmallVector<std::optional<Cost>> leastWith(numBits);
    for (const auto &inputSet : choose(inputs, level.inputs))
      for (const auto &outputSet : choose(outputs, level.outputs)) {
        SubDigitMask held(numBits);
        for (unsigned bit : inputSet)
          held.set(bit);
        for (unsigned bit : outputSet)
          held.set(bit);
        Cost cost = blameOf(summary, held, space.linkPrice);
        if (!least || cost < *least)
          least = cost;
        for (unsigned bit : held.set_bits())
          if (!leastWith[bit] || cost < *leastWith[bit])
            leastWith[bit] = cost;
      }
    if (!least)
      return;
    LevelStanding &standing = standings[level];
    standing.score = least;
    standing.pool = SubDigitMask(numBits);
    for (unsigned bit : pickable.set_bits())
      if (leastWith[bit] && *leastWith[bit] <= *least + tolerance + 1e-9)
        standing.pool.set(bit);
  };
  for (unsigned count = 1; count <= std::max(inputs.size(), outputs.size());
       ++count)
    for (Level level : {Level{count, 0}, Level{0, count}, Level{count, count}})
      standLevel(level);
  return standings;
}

namespace {

SubDigitMask heldMaskOf(const ChargeFrontier &frontier,
                        ArrayRef<SubDigit> heldInputs,
                        ArrayRef<SubDigit> heldOutputs, unsigned &outside) {
  SubDigitMask held(frontier.inputs.size() + frontier.outputs.size());
  auto add = [&](ArrayRef<SubDigit> list, ArrayRef<SubDigit> subDigits,
                 unsigned offset) {
    for (SubDigit subDigit : subDigits) {
      const SubDigit *found = llvm::find(list, subDigit);
      if (found == list.end())
        ++outside;
      else
        held.set(offset + (found - list.begin()));
    }
  };
  add(frontier.inputs, heldInputs, 0);
  add(frontier.outputs, heldOutputs, frontier.inputs.size());
  return held;
}

// The estimate of `summary` for the held sub-digits `held`, of which `outside`
// more have no bit in the frontier.
ChargeEstimate estimateOf(const ChargeFrontier &frontier,
                          const BlameSummary &summary, const SubDigitMask &held,
                          unsigned outside) {
  SubDigitMask unsupported = held;
  unsupported.reset(summary.support);
  // Items lie inside the support, so the unsupported sub-digits add nothing.
  return {outside + static_cast<unsigned>(unsupported.count()),
          blameOf(summary, held, frontier.space.linkPrice)};
}

} // namespace

const FrontierPolicy *lookupFrontierPolicy(StringRef name) {
  for (const auto &policy : policies())
    if (policy->name() == name)
      return policy.get();
  return nullptr;
}

SmallVector<StringRef> frontierPolicyNames() {
  return llvm::map_to_vector(policies(),
                             [](const auto &policy) { return policy->name(); });
}

uint64_t volumeOf(const PropagationKey &key) {
  OperatorAxesAttr roles = key.getRoles();
  uint64_t volume = 1;
  for (size_t axis : keySidesOf(roles).inputs)
    volume *= roles.getAxisExtents()[axis];
  return volume;
}

Pricer elementPricer() {
  return Pricer{"element",
                [](DerivationCache::Access &derivation, KeyId key) -> Cost {
                  return static_cast<Cost>(
                      volumeOf(derivation.expander.key(key)));
                },
                nullptr};
}

Cost blameOf(const BlameSummary &summary, const SubDigitMask &held,
             Cost linkPrice) {
  Cost total = 0;
  for (const BlameItem &item : summary.compute)
    if (item.mask.anyCommon(held))
      total += item.amount;
  for (const BlameItem &item : summary.communication)
    if (item.mask.anyCommon(held))
      total += linkPrice * item.amount;
  return total;
}

ChargeEstimate estimate(const ChargeFrontier &frontier,
                        const BlameSummary &summary,
                        ArrayRef<SubDigit> heldInputs,
                        ArrayRef<SubDigit> heldOutputs) {
  unsigned outside = 0;
  SubDigitMask held = heldMaskOf(frontier, heldInputs, heldOutputs, outside);
  return estimateOf(frontier, summary, held, outside);
}

ChargeEstimate estimate(const ChargeFrontier &frontier,
                        ArrayRef<SubDigit> heldInputs,
                        ArrayRef<SubDigit> heldOutputs) {
  unsigned outside = 0;
  SubDigitMask held = heldMaskOf(frontier, heldInputs, heldOutputs, outside);
  std::optional<ChargeEstimate> best;
  auto consider = [&](unsigned candidate) {
    ChargeEstimate estimated =
        estimateOf(frontier, frontier.candidates[candidate], held, outside);
    if (!best || estimated < *best)
      best = estimated;
  };
  for (const auto &[level, seats] : frontier.seats)
    for (unsigned seat : seats)
      consider(seat);
  // Without a seat at any level, no candidate holds anything, so each has the
  // same estimate and the base candidate stands for all of them.
  if (!best)
    consider(0);
  assert(best && "a frontier has a candidate");
  return *best;
}

ChargeFrontier ChargeCache::build(DerivationCache::Access &derivation,
                                  KeyId key, const Opinion &opinion,
                                  ChargeDepth depth,
                                  const FrontierPolicy &policy, unsigned size,
                                  Cost linkPrice, const Pricer &pricer,
                                  const ChargeTuning &tuning) {
  BottomUpExpander &expander = derivation.expander;
  const Table &table = structures.table(derivation, key, opinion);
  ChargeFrontier result;
  result.inputs = table.inputs;
  result.outputs = table.outputs;
  result.local = pricer(derivation, key);
  result.tolerance = tuning.toleranceFraction * result.local;
  result.space.numInputs = table.inputs.size();
  result.space.linkPrice = linkPrice;
  result.space.eligible =
      SubDigitMask(table.inputs.size() + table.outputs.size());
  // Only the opinion's own sub-digits of extent 2 are held, not the pieces an
  // application's cuts add to the table.
  SmallVector<SubDigit> opinionDigits;
  for (size_t axis = 0; axis < opinion.size(); ++axis)
    llvm::append_range(opinionDigits, opinionSubDigits(axis, opinion[axis]));
  for (auto [bit, subDigit] : llvm::enumerate(
           llvm::concat<const SubDigit>(table.inputs, table.outputs)))
    if (subDigit.extent == 2 && llvm::is_contained(opinionDigits, subDigit))
      result.space.eligible.set(bit);

  result.candidates = baseCandidatesOf(expander, key, table);
  SubDigitMask notBase = baseSupportOf(expander.key(key), table);
  notBase.flip();

  // Storage for the base candidates of the root depth, which stay valid while
  // pointers to them are held.
  std::deque<BlameSummary> rootBases;
  SmallVector<unsigned> ruleIndexes = ruleStepIndexesOf(expander, key);
  SmallVector<const StepGraph *> graphs = expander.graphs(key, ruleIndexes);
  for (auto [stepIndex, graph] : llvm::zip_equal(ruleIndexes, graphs)) {
    ApplicationFacts facts = applicationFacts(derivation, structures, key,
                                              opinion, *graph, table, pricer);

    // The candidates each end occurrence chooses among: at the root depth only
    // its key's base candidate, which needs no frontier. Otherwise the seats of
    // the levels on the side the occurrence touches, each candidate once.
    SmallVector<SmallVector<const BlameSummary *>> choices;
    for (const EndOccurrence &end : facts.ends) {
      KeyId child = graph->occurrences[end.occurrence].key;
      if (depth == ChargeDepth::Root) {
        rootBases.push_back(
            baseCandidatesOf(expander, child,
                             structures.table(derivation, child, end.opinion))
                .front());
        choices.push_back({&rootBases.back()});
        continue;
      }
      const ChargeFrontier &frontier =
          entry(derivation, child, end.opinion, depth, policy, size, linkPrice,
                pricer, tuning);
      std::set<unsigned> seated;
      for (const auto &[level, seats] : frontier.seats) {
        bool wanted = (end.readsInput && end.writesOutput) ||
                      (end.readsInput && level.outputs == 0) ||
                      (end.writesOutput && level.inputs == 0);
        if (wanted)
          seated.insert(seats.begin(), seats.end());
      }
      // A child that holds nothing at any level on this side still takes part,
      // as its first candidate (a base), which supports nothing there. Offering
      // it keeps the application composable, and a parent built on a child's
      // base is dominated in overhead by the child's own base.
      if (seated.empty())
        seated.insert(0);
      choices.emplace_back();
      for (unsigned seat : seated)
        choices.back().push_back(&frontier.candidates[seat]);
    }

    // Every choice of one candidate per end occurrence.
    SmallVector<size_t> chosen(facts.ends.size(), 0);
    StepRef step{key, static_cast<unsigned>(stepIndex)};
    while (true) {
      SmallVector<const BlameSummary *> seats;
      for (auto [end, options] : llvm::zip_equal(chosen, choices))
        seats.push_back(options[end]);
      result.candidates.push_back(
          compose(facts, seats, step, notBase, tuning.maxItems));

      size_t position = 0;
      while (position < chosen.size() &&
             ++chosen[position] == choices[position].size())
        chosen[position++] = 0;
      if (position == chosen.size())
        break;
    }
  }

  // The levels some candidate can reach, and each candidate's standing at them.
  SubDigitMask reachable(result.space.eligible.size());
  for (const BlameSummary &candidate : result.candidates)
    reachable |= candidate.support;
  reachable &= result.space.eligible;
  unsigned maxInputs = 0, maxOutputs = 0;
  for (unsigned bit : reachable.set_bits())
    ++(bit < result.space.numInputs ? maxInputs : maxOutputs);
  SmallVector<ItemIndex> indexes;
  for (const BlameSummary &candidate : result.candidates)
    indexes.emplace_back(candidate, linkPrice);
  std::map<Level, SmallVector<LevelStanding>> standings;
  for (auto [index, candidate] : llvm::enumerate(result.candidates))
    for (auto &[level, standing] :
         greedyStandingsOf(candidate, indexes[index], result.space,
                           result.tolerance, maxInputs, maxOutputs)) {
      SmallVector<LevelStanding> &atLevel = standings[level];
      atLevel.resize(result.candidates.size());
      atLevel[index] = std::move(standing);
    }
  for (auto &[level, atLevel] : standings) {
    Cost best = std::numeric_limits<Cost>::infinity();
    for (const LevelStanding &standing : atLevel)
      if (standing.score)
        best = std::min(best, *standing.score);
    result.best[level] = best;
    result.seats[level] =
        policy.seat(result.candidates, indexes, atLevel, level, size,
                    result.tolerance, result.space);
  }
  return result;
}

const ChargeFrontier &
ChargeCache::entry(DerivationCache::Access &derivation, KeyId key,
                   const Opinion &opinion, ChargeDepth depth,
                   const FrontierPolicy &policy, unsigned size, Cost linkPrice,
                   const Pricer &pricer, const ChargeTuning &tuning) {
  assert(size >= 1 && "a frontier holds at least one seat");
  assert(tuning.maxItems >= 1 && "a list keeps at least one item");
  MemoKey memoKey{pricer.identity,     key,  opinion,   depth,
                  policy.name().str(), size, linkPrice, tuning};
  auto found = memo.find(memoKey);
  if (found != memo.end())
    return found->second;
  if (llvm::is_contained(charging, key))
    llvm::report_fatal_error("the charges of a key reach the key itself");
  charging.push_back(key);
  ChargeFrontier built = build(derivation, key, opinion, depth, policy, size,
                               linkPrice, pricer, tuning);
  charging.pop_back();
  if (pricer.failed()) {
    discarded.push_back(std::move(built));
    return discarded.back();
  }
  return memo.emplace(std::move(memoKey), std::move(built)).first->second;
}

const ChargeFrontier &ChargeCache::frontier(
    DerivationCache::Access &derivation, KeyId key, const Opinion &opinion,
    ChargeDepth depth, const FrontierPolicy &policy, unsigned size,
    Cost linkPrice, const Pricer &pricer, const ChargeTuning &tuning) {
  return entry(derivation, key, opinion, depth, policy, size, linkPrice, pricer,
               tuning);
}

SmallVector<std::pair<StepRef, ChargeEstimate>> ChargeCache::orderApplications(
    DerivationCache::Access &derivation, KeyId key, const Opinion &opinion,
    ChargeDepth depth, const FrontierPolicy &policy, unsigned size,
    Cost linkPrice, const Pricer &pricer, ArrayRef<SubDigit> heldInputs,
    ArrayRef<SubDigit> heldOutputs, const ChargeTuning &tuning) {
  const ChargeFrontier &built = entry(derivation, key, opinion, depth, policy,
                                      size, linkPrice, pricer, tuning);
  unsigned outside = 0;
  SubDigitMask held = heldMaskOf(built, heldInputs, heldOutputs, outside);
  SmallVector<std::pair<StepRef, ChargeEstimate>> ordered;
  for (const BlameSummary &candidate : built.candidates) {
    if (derivation.expander.step(candidate.origin).isBase())
      continue;
    ChargeEstimate cost = estimateOf(built, candidate, held, outside);
    auto found = llvm::find_if(ordered, [&](const auto &known) {
      return known.first.index == candidate.origin.index;
    });
    if (found == ordered.end())
      ordered.emplace_back(candidate.origin, cost);
    else if (cost < found->second)
      found->second = cost;
  }
  llvm::stable_sort(ordered, [](const auto &lhs, const auto &rhs) {
    return lhs.second < rhs.second;
  });
  return ordered;
}

ChargeCache &getChargeCache(MLIRContext *context) {
  auto *dialect = context->getLoadedDialect<DistributedDialect>();
  assert(dialect && "the distributed dialect must be loaded");
  return dialect->getChargeCache();
}

} // namespace mlir::enzyme::distributed
