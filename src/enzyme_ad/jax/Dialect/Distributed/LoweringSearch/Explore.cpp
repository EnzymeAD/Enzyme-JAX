#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Explore.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"

#include <cmath>

namespace mlir::enzyme::distributed {

namespace {

// The most child-plan combinations one candidate prices.
constexpr size_t kMaxCombinations = 4096;

//===----------------------------------------------------------------------===//
// Holds along a step
//
// A step is a chain of occurrences over tensors C[0] .. C[n]: occurrence i
// takes C[i] to C[i + 1]. A mesh digit holds at most one prime piece of one of
// a tensor's digits. Which piece, on each tensor, is decided from the layouts
// of a candidate:
//   - C[0] and C[n] hold what the key's ends hold;
//   - up to the relayout's input, tensors hold the break's input side, so the
//     first occurrence is the one that delivers a digit the key's input holds
//     elsewhere;
//   - from the relayout's output to C[n - 1], they hold the break's output
//     side, so the last occurrence delivers the key's output.
// A child key's ends are then the holds at the two tensors of its occurrence.
//===----------------------------------------------------------------------===//

struct HeldPiece {
  DigitId digit;
  size_t piece;

  bool operator==(const HeldPiece &other) const {
    return digit == other.digit && piece == other.piece;
  }
  bool operator!=(const HeldPiece &other) const { return !(*this == other); }
};
using Hold = std::optional<HeldPiece>;

// The piece of a step's external digit that `subDigit`, a sub-digit of one of
// the key's axes, is, if it is one.
Hold pieceOfSubDigit(const StepGraph &graph, const Opinion &opinion,
                     const SubDigit &subDigit) {
  SmallVector<SmallVector<SubDigit>> atoms =
      atomSubDigits(graph, opinion, subDigit.axis);
  for (auto [digit, pieces] :
       llvm::zip_equal(graph.external[subDigit.axis], atoms))
    for (auto [piece, candidate] : llvm::enumerate(pieces))
      if (candidate == subDigit)
        return HeldPiece{digit, piece};
  return std::nullopt;
}

// The piece that `slot` is on `tensor`, a tensor index of the step's graph,
// whose digits have primes `digitPrimes`. `uncarryable` is set, and nullopt
// returned, when the slot's star has no such piece on the tensor or has
// several.
Hold pieceOfSlot(const StepGraph &graph, const llvm::IntEqClasses &stars,
                 ArrayRef<SmallVector<uint64_t>> digitPrimes, const Slot &slot,
                 unsigned tensor, bool &uncarryable) {
  Hold found;
  for (DigitId digit : graph.tensors[tensor]) {
    if (stars.findLeader(digit) != slot.leader)
      continue;
    const SmallVector<uint64_t> &primes = digitPrimes[digit];
    if (slot.piece >= primes.size() || primes[slot.piece] != slot.extent)
      continue;
    if (found) {
      uncarryable = true;
      return std::nullopt;
    }
    found = HeldPiece{digit, slot.piece};
  }
  uncarryable |= !found;
  return found;
}

// What a mesh digit holds at one tensor of a child's occurrence.
struct ChildHold {
  enum class Kind { None, Key, Batch };
  Kind kind = Kind::None;
  SubDigit subDigit{};
  HeldPiece batch{};
};

// `hold` as seen by `occurrence` at its tensor `position` (0 input, 1
// output): a sub-digit of the occurrence's key, or a batch digit the key does
// not see. Nullopt when the occurrence cannot describe it.
std::optional<ChildHold>
childHoldOf(const StepGraph &graph, const StepGraph::Occurrence &occurrence,
            ArrayRef<SmallVector<SmallVector<SubDigit>>> pieces,
            unsigned position, const Hold &hold) {
  ChildHold result;
  if (!hold)
    return result;
  for (auto [axis, digits] : llvm::enumerate(occurrence.axes))
    for (auto [atom, digit] : llvm::enumerate(digits)) {
      if (digit != hold->digit)
        continue;
      if (hold->piece >= pieces[axis][atom].size())
        return std::nullopt;
      result.kind = ChildHold::Kind::Key;
      result.subDigit = pieces[axis][atom][hold->piece];
      return result;
    }
  if (llvm::is_contained(replicatedDigits(graph, occurrence, position),
                         hold->digit)) {
    result.kind = ChildHold::Kind::Batch;
    result.batch = *hold;
    return result;
  }
  return std::nullopt;
}

//===----------------------------------------------------------------------===//
// Base step
//===----------------------------------------------------------------------===//

// Whether the base step holds the key's ends as they are.
bool baseStepHolds(const Table &table, const Table &base,
                   const ExploreKey &key) {
  for (size_t digit = 0; digit < key.numMeshDigits(); ++digit) {
    std::optional<size_t> row = table.rowOf(key.in[digit]);
    std::optional<size_t> column = table.columnOf(key.out[digit]);
    if (!row || !column || base.at(*row, *column) != 0)
      return false;
  }
  return true;
}

// The assignment of the key's base term with its mesh digits on the physical
// axes `binding` gives, laid out as `key` holds them. Each tensor's dimension
// is cut into digits at the held sub-digits. Nullopt when a held sub-digit
// does not cut its axis.
//
// The kernel's latency does not depend on which physical axes the mesh digits
// are on, only on what each device holds.
std::optional<TermAssignment> baseAssignment(const PropagationKey &propagation,
                                             const ExploreKey &key,
                                             const MeshBinding &binding,
                                             FlatSymbolRefAttr mesh) {
  TermAssignment assignment;
  assignment.mesh.symbol = mesh;
  std::map<size_t, int64_t> nextStride;
  for (size_t digit = 0; digit < key.numMeshDigits(); ++digit) {
    int64_t extent = key.meshExtents[digit];
    int64_t &stride = nextStride.try_emplace(binding[digit], 1).first->second;
    assignment.mesh.digits.push_back({binding[digit], stride, extent});
    stride *= extent;
  }

  OperatorAxesAttr roles = propagation.getRoles();
  bool failed = false;
  auto layOut = [&](sdy::TensorMappingAttr mapping,
                    ArrayRef<std::optional<SubDigit>> held) {
    TensorAssignment tensor;
    tensor.layout.assign(key.numMeshDigits(), std::nullopt);
    for (auto [dimension, mappedDimension] :
         llvm::enumerate(mapping.getDimMappings())) {
      SmallVector<int64_t> &digits = tensor.dims.emplace_back();
      for (int64_t axis : mappedDimension.getFactorIndices()) {
        // The held sub-digits of the axis, most significant first.
        SmallVector<std::pair<SubDigit, size_t>> onAxis;
        for (size_t digit = 0; digit < held.size(); ++digit)
          if (held[digit] && held[digit]->axis == static_cast<size_t>(axis))
            onAxis.emplace_back(*held[digit], digit);
        llvm::sort(onAxis, [](const auto &lhs, const auto &rhs) {
          return lhs.first.stride > rhs.first.stride;
        });
        int64_t remaining = roles.getAxisExtents()[axis];
        size_t before = digits.size();
        for (auto [subDigit, digit] : onAxis) {
          int64_t top = subDigit.stride * subDigit.extent;
          if (top > remaining || remaining % top != 0) {
            failed = true;
            return tensor;
          }
          if (remaining / top > 1)
            digits.push_back(remaining / top);
          tensor.layout[digit] =
              DigitPlace{static_cast<int64_t>(dimension),
                         static_cast<int64_t>(digits.size())};
          digits.push_back(subDigit.extent);
          remaining = subDigit.stride;
        }
        if (remaining > 1 || digits.size() == before)
          digits.push_back(remaining);
      }
    }
    tensor.localOrder = getNaturalLocalOrder(tensor.dims, tensor.layout);
    return tensor;
  };
  assignment.inputs.push_back(
      layOut(roles.getMappings(/*isResult=*/false).front(), key.in));
  assignment.outputs.push_back(
      layOut(roles.getMappings(/*isResult=*/true).front(), key.out));
  if (failed)
    return std::nullopt;
  return assignment;
}

//===----------------------------------------------------------------------===//
// Frontier selection
//===----------------------------------------------------------------------===//

// The worst-case ratio between two plans' prices over the samples: how badly
// one is at a sample where the other is good. Plans that agree everywhere are
// at 0. A sample where either price is infinite, or the cheaper is zero, makes
// the distance infinite.
double distanceBetween(ArrayRef<double> lhs, ArrayRef<double> rhs) {
  double worst = 0;
  for (auto [left, right] : llvm::zip_equal(lhs, rhs)) {
    if (left == right)
      continue;
    double least = std::min(left, right);
    if (std::isinf(left) || std::isinf(right) || least <= 0)
      return INFINITY;
    worst = std::max(worst, std::abs(left - right) / least);
  }
  return worst;
}

// Each plan's score: the mean over the samples of its priceRatio to the least
// price any plan has at the sample, `launch` being the target's launch latency.
// Each sample thus weighs how far a plan is from the best there, independent of
// the sample's scale. A sample where no plan can be planned is left out. The
// score is infinite when the plan cannot be planned at a sample that another
// plan can, and when every sample is left out.
SmallVector<double> planScores(ArrayRef<SmallVector<double>> prices,
                               double launch) {
  size_t numSamples = prices.front().size();
  SmallVector<double> best(numSamples, INFINITY);
  for (const SmallVector<double> &row : prices)
    for (auto [least, price] : llvm::zip_equal(best, row))
      least = std::min(least, price);
  SmallVector<double> scores;
  for (const SmallVector<double> &row : prices)
    scores.push_back(meanPriceRatio(row, best, launch));
  return scores;
}

// The plans a frontier keeps, ascending by score among them, from each plan's
// prices at the key's samples (all rows the same length, at least one finite
// entry per row):
//   - the winner at every sample (ties to the lower score, then the earlier
//     plan); when they are more than `size`, the `size` farthest apart by
//     distanceBetween, starting from the most frequent winner;
//   - then, if there is room, plans whose score is within `band` of the lowest
//     kept score, farthest from those kept first.
SmallVector<size_t> selectPlans(ArrayRef<SmallVector<double>> prices,
                                double launch, unsigned size, double band) {
  size_t numPlans = prices.size();
  if (numPlans == 0)
    return {};
  size_t numSamples = prices.front().size();
  SmallVector<double> scores = planScores(prices, launch);
  SmallVector<size_t> order = llvm::to_vector(llvm::seq<size_t>(0, numPlans));
  llvm::stable_sort(
      order, [&](size_t lhs, size_t rhs) { return scores[lhs] < scores[rhs]; });
  auto position = [&](size_t plan) {
    return llvm::find(order, plan) - order.begin();
  };

  std::map<size_t, unsigned> wins;
  for (size_t sample = 0; sample < numSamples; ++sample) {
    std::optional<size_t> best;
    for (size_t plan : order)
      if (std::isfinite(prices[plan][sample]) &&
          (!best || prices[plan][sample] < prices[*best][sample]))
        best = plan;
    if (best)
      ++wins[*best];
  }
  SmallVector<size_t> kept = llvm::to_vector(llvm::make_first_range(wins));
  llvm::sort(kept, [&](size_t lhs, size_t rhs) {
    return position(lhs) < position(rhs);
  });

  if (kept.size() > size) {
    // The seed is the most frequent winner, the first of them among equals.
    size_t seed = *llvm::max_element(
        kept, [&](size_t lhs, size_t rhs) { return wins[lhs] < wins[rhs]; });
    SmallVector<size_t> chosen{seed};
    SmallVector<double> nearest = llvm::map_to_vector(kept, [&](size_t plan) {
      return distanceBetween(prices[plan], prices[seed]);
    });
    while (chosen.size() < size) {
      size_t farthest = llvm::max_element(nearest) - nearest.begin();
      if (nearest[farthest] <= 0)
        break;
      chosen.push_back(kept[farthest]);
      for (auto [index, plan] : llvm::enumerate(kept))
        nearest[index] =
            std::min(nearest[index],
                     distanceBetween(prices[plan], prices[kept[farthest]]));
    }
    kept = chosen;
  } else if (kept.size() < size) {
    double limit = INFINITY;
    double cheapest = INFINITY;
    for (size_t plan : kept)
      cheapest = std::min(cheapest, scores[plan]);
    if (std::isfinite(cheapest))
      limit = band * cheapest;
    SmallVector<size_t> rest;
    for (size_t plan : order)
      if (!llvm::is_contained(kept, plan) && scores[plan] <= limit)
        rest.push_back(plan);
    SmallVector<double> nearest = llvm::map_to_vector(rest, [&](size_t plan) {
      double nearestKept = INFINITY;
      for (size_t member : kept)
        nearestKept = std::min(nearestKept,
                               distanceBetween(prices[plan], prices[member]));
      return nearestKept;
    });
    while (kept.size() < size && !rest.empty()) {
      size_t farthest = llvm::max_element(nearest) - nearest.begin();
      if (nearest[farthest] <= 0)
        break;
      size_t added = rest[farthest];
      kept.push_back(added);
      for (auto [index, plan] : llvm::enumerate(rest))
        nearest[index] = std::min(nearest[index],
                                  distanceBetween(prices[plan], prices[added]));
      nearest[farthest] = 0;
    }
  }
  llvm::sort(kept, [&](size_t lhs, size_t rhs) {
    return position(lhs) < position(rhs);
  });
  return kept;
}

} // namespace

double priceSummary(const Summary &summary, const SurrogateTarget &target,
                    const MeshBinding &binding, Volume volume) {
  double total = summary.kernels * volume.batch;
  for (const SummaryCollective &collective : summary.collectives)
    total += priceCollective(target, collective.mask, collective.meshDigits,
                             collective.payloadBytes, binding,
                             Volume{volume.batch * collective.batch});
  return total;
}

ExploreOptions defaultExploreOptions() {
  ExploreOptions options;
  options.proposals.frontierPolicy = lookupFrontierPolicy("soft-cover");
  options.proposals.masks = lookupMaskProposal("class-patterns");
  options.proposals.placement = lookupPlacementPolicy("greedy");
  return options;
}

ExploreCache::ExploreCache(ExploreTarget target, ExploreOptions options)
    : target(std::move(target)), options(std::move(options)) {
  assert(this->options.proposals.frontierPolicy &&
         this->options.proposals.masks && this->options.proposals.placement &&
         "the options name their policies");
}

FailureOr<const ExploreFrontier *>
ExploreCache::explore(DerivationCache::Access &derivation,
                      const ExploreKey &key, Location loc) {
  assert(key == canonicalExploreKey(key) &&
         "the frontier's mesh digits are in canonical order");
  auto found = memo.find(key);
  if (found != memo.end())
    return &found->second;
  if (llvm::is_contained(exploring, key))
    llvm::report_fatal_error("an explore key reaches itself");
  exploring.push_back(key);
  FailureOr<const ExploreFrontier *> built = build(derivation, key, loc);
  exploring.pop_back();
  return built;
}

Summary ExploreCache::summaryOf(const FramePlan &plan) const {
  Summary summary;
  summary.kernels = plan.kernel;
  if (plan.relayout)
    summary.collectives.push_back(*plan.relayout);
  for (const ChildPlan &child : plan.children) {
    const Summary &inner = memo.at(child.key)[child.index].summary;
    summary.kernels += inner.kernels * child.batch;
    for (const SummaryCollective &collective : inner.collectives) {
      SummaryCollective renamed = collective;
      renamed.batch *= child.batch;
      for (size_t &digit : renamed.meshDigits)
        digit = child.parentDigit[digit];
      summary.collectives.push_back(std::move(renamed));
    }
  }
  return summary;
}

FailureOr<const ExploreFrontier *>
ExploreCache::build(DerivationCache::Access &derivation, const ExploreKey &key,
                    Location loc) {
  BottomUpExpander &expander = derivation.expander;
  MLIRContext *context = loc.getContext();
  SmallVector<MeshBinding> bindings = samples(key, target.collectives.axes);
  SmallVector<Volume> classes =
      volumeClasses(target.collectives, tileBytesOf(expander, key));
  SmallVector<VolumeSample> sampled = volumeSamples(bindings, classes);
  volumes.emplace(key, classes);
  std::vector<PricedPlan> plans;

  if (!bindings.empty()) {
    const PropagationKey &propagation = expander.key(key.key);
    const Table &table =
        getStructureCache(context).table(derivation, key.key, key.opinion);
    if (baseStepHolds(table, baseStepTable(table, propagation), key))
      if (std::optional<TermAssignment> assignment =
              baseAssignment(propagation, key, bindings.front(), target.mesh)) {
        FailureOr<double> price =
            target.priceTerm(derivation, key.key, *assignment, loc);
        if (failed(price))
          return failure();
        PricedPlan base;
        base.plan.step = StepRef{key.key, 0};
        base.plan.kernel = *price;
        for (const VolumeSample &sample : sampled)
          base.prices.push_back(*price * sample.volume.batch);
        plans.push_back(std::move(base));
      }

    if (!ruleStepIndexesOf(expander, key.key).empty()) {
      Proposals proposals =
          proposeBreaks(derivation, context, key, options.proposals,
                        target.chargePricer, target.collectives);
      if (target.chargePricer.failed()) {
        std::string reason = std::move(*target.chargePricer.failure);
        target.chargePricer.failure->clear();
        return emitError(loc)
               << "the all-local price of a key that explore needs can't be "
                  "taken: "
               << reason;
      }
      for (const Proposals::Scored &scored : proposals.chosen)
        if (failed(
                expandCandidate(derivation, key, sampled,
                                proposals.slots.at(scored.candidate.step.index),
                                scored.candidate, plans, loc)))
          return failure();
    }
  }

  SmallVector<SmallVector<double>> prices = llvm::map_to_vector(
      plans, [](const PricedPlan &plan) { return plan.prices; });
  ExploreFrontier frontier;
  SmallVector<double> scores;
  if (!prices.empty())
    scores = planScores(prices, target.collectives.params.launchLatency);
  for (size_t index :
       selectPlans(prices, target.collectives.params.launchLatency,
                   options.frontierSize, options.band))
    frontier.push_back(
        {std::move(plans[index].plan), Summary{}, scores[index]});
  for (FrontierEntry &entry : frontier)
    entry.summary = summaryOf(entry.plan);
  return &memo.emplace(key, std::move(frontier)).first->second;
}

LogicalResult ExploreCache::expandCandidate(
    DerivationCache::Access &derivation, const ExploreKey &key,
    ArrayRef<VolumeSample> samples, const ApplicationSlots &slots,
    const Candidate &candidate, std::vector<PricedPlan> &plans, Location loc) {
  BottomUpExpander &expander = derivation.expander;
  StepRef step = candidate.step;
  BreakPair pair = candidate.breakPair;
  const StepGraph &graph = expander.graph(step);
  size_t count = graph.occurrences.size();
  size_t relayout = pair.relayout;
  for (auto [index, occurrence] : llvm::enumerate(graph.occurrences))
    if (index != relayout &&
        expander.key(occurrence.key).getKind() == kRelayoutKind)
      llvm::report_fatal_error(
          "not yet implemented: exploring a step with more than one relayout");

  llvm::IntEqClasses stars = pairedDigitStars(expander, graph);
  SmallVector<SmallVector<uint64_t>> digitPrimes =
      digitPrimesOf(graph, stars, key.opinion);
  SmallVector<unsigned> chain{graph.occurrences.front().tensorIndices.front()};
  for (const StepGraph::Occurrence &occurrence : graph.occurrences)
    chain.push_back(occurrence.tensorIndices.back());

  // holds[tensor][mesh digit] is the piece the mesh digit holds on that tensor,
  // or nullopt when it holds none. A layout slot that is not exactly one piece
  // of a tensor it is held on makes the candidate uncarryable.
  size_t numDigits = key.numMeshDigits();
  SmallVector<SmallVector<Hold>> holds(count + 1, SmallVector<Hold>(numDigits));
  bool uncarryable = false;
  auto slotHold = [&](const SlotLayout &layout, size_t tensor,
                      size_t digit) -> Hold {
    if (!layout[digit])
      return std::nullopt;
    return pieceOfSlot(graph, stars, digitPrimes, slots.slots[*layout[digit]],
                       chain[tensor], uncarryable);
  };
  for (size_t digit = 0; digit < numDigits; ++digit) {
    for (size_t tensor = 0; tensor <= count; ++tensor) {
      Hold &hold = holds[tensor][digit];
      if (tensor == 0 || tensor == count) {
        const std::optional<SubDigit> &end =
            tensor == 0 ? key.in[digit] : key.out[digit];
        if (end) {
          hold = pieceOfSubDigit(graph, key.opinion, *end);
          if (!hold)
            return success();
        }
      } else {
        hold = slotHold(tensor <= relayout ? pair.in : pair.out, tensor, digit);
      }
    }
    // A break at a key's end must keep the end's layout, or the candidate is
    // skipped.
    if (relayout == 0 && slotHold(pair.in, 0, digit) != holds[0][digit])
      return success();
    if (relayout + 1 == count &&
        slotHold(pair.out, count, digit) != holds[count][digit])
      return success();
  }
  if (uncarryable)
    return success();

  // The child keys, entered only where some derivation admits their ends.
  struct Child {
    unsigned occurrence;
    ChildExploreKey key;
    const ExploreFrontier *frontier;
    // The occurrence's batch elements per device.
    int64_t batch;
    // Per plan of the frontier, its price at each sample.
    SmallVector<SmallVector<double>> prices;
  };
  SmallVector<Child, 4> children;
  Legality &legality = getLegality(loc.getContext());
  for (size_t index = 0; index < count; ++index) {
    if (index == relayout)
      continue;
    const StepGraph::Occurrence &occurrence = graph.occurrences[index];
    // The opinion the step's digits give the child's axes.
    Opinion childOpinion = childOpinionOf(occurrence, digitPrimes);
    SmallVector<SmallVector<SmallVector<SubDigit>>> pieces;
    for (auto [axis, digits] : llvm::enumerate(occurrence.axes)) {
      SmallVector<uint64_t> extents = llvm::map_to_vector(
          digits, [&](DigitId digit) { return graph.digitExtents[digit]; });
      pieces.push_back(subDigitsOfAtoms(axis, childOpinion[axis], extents));
    }
    SmallVector<std::optional<ChildEnds>> ends(numDigits);
    // The batch elements a device holds for the occurrence: its batch digits'
    // elements over the mesh digits that hold them.
    int64_t localBatch = 1;
    for (DigitId digit : replicatedDigits(graph, occurrence, 0))
      localBatch *= graph.digitExtents[digit];
    for (size_t digit = 0; digit < numDigits; ++digit) {
      std::optional<ChildHold> in =
          childHoldOf(graph, occurrence, pieces, 0, holds[index][digit]);
      std::optional<ChildHold> out =
          childHoldOf(graph, occurrence, pieces, 1, holds[index + 1][digit]);
      if (!in || !out)
        return success();
      if (in->kind == ChildHold::Kind::Batch ||
          out->kind == ChildHold::Kind::Batch) {
        // A digit the occurrence carries as batch is not in its sub-problem's
        // mesh, provided both ends carry the same batch digit; otherwise the
        // candidate is skipped.
        if (in->kind != out->kind || !(in->batch == out->batch))
          return success();
        assert(localBatch % static_cast<int64_t>(key.meshExtents[digit]) == 0 &&
               "a mesh digit divides the batch it holds");
        localBatch /= static_cast<int64_t>(key.meshExtents[digit]);
        continue;
      }
      ChildEnds held;
      auto place = [&](const ChildHold &hold,
                       std::optional<SubDigit> &end) -> bool {
        if (hold.kind != ChildHold::Kind::Key)
          return true;
        if (hold.subDigit.extent != key.meshExtents[digit])
          return false;
        end = hold.subDigit;
        return true;
      };
      if (!place(*in, held.in) || !place(*out, held.out))
        return success();
      ends[digit] = held;
    }
    ChildExploreKey childKey =
        childExploreKey(occurrence.key, childOpinion, key.meshExtents, ends);
    FailureOr<bool> admitted = legality.admits(
        derivation, childKey.key.key, childKey.key.in, childKey.key.out, loc);
    if (failed(admitted))
      return failure();
    if (!*admitted)
      return success();
    FailureOr<const ExploreFrontier *> frontier =
        explore(derivation, childKey.key, loc);
    if (failed(frontier))
      return failure();
    if ((*frontier)->empty())
      return success();
    children.push_back({static_cast<unsigned>(index),
                        std::move(childKey),
                        *frontier,
                        localBatch,
                        {}});
  }

  // The relayout and each child plan priced at each sample.
  RelayoutCollective collective =
      relayoutCollectiveOf(expander, step, slots, key.meshExtents, pair);
  bool moves = !collective.mask.digits.empty();
  SmallVector<double> relayoutPrices =
      llvm::map_to_vector(samples, [&](const VolumeSample &sample) {
        return moves ? priceCollective(target.collectives, collective.mask,
                                       collective.meshDigits,
                                       collective.payloadBytes, sample.binding,
                                       sample.volume)
                     : 0.0;
      });
  size_t combinations = 1;
  for (Child &child : children) {
    combinations *= child.frontier->size();
    for (const FrontierEntry &entry : *child.frontier) {
      SmallVector<double> &row = child.prices.emplace_back();
      for (const VolumeSample &sample : samples) {
        MeshBinding childBinding =
            llvm::map_to_vector(child.key.parentDigit, [&](size_t parent) {
              return sample.binding[parent];
            });
        row.push_back(priceSummary(entry.summary, target.collectives,
                                   childBinding,
                                   Volume{sample.volume.batch * child.batch}));
      }
    }
  }
  if (combinations > kMaxCombinations)
    llvm::report_fatal_error(
        "not yet implemented: more child plan combinations than " +
        Twine(kMaxCombinations));

  // Every combination of one frontier plan per child. A child's plan prices
  // the same whichever plans the others use, so a combination is a sum.
  SmallVector<size_t> choice(children.size(), 0);
  for (size_t combination = 0; combination < combinations; ++combination) {
    PricedPlan priced;
    priced.plan.step = step;
    priced.plan.breaks.push_back(pair);
    if (moves)
      priced.plan.relayout = SummaryCollective{
          collective.mask, collective.meshDigits, collective.payloadBytes};
    priced.prices = relayoutPrices;
    for (auto [child, selected] : llvm::zip_equal(children, choice)) {
      priced.plan.children.push_back({child.occurrence, child.key.key,
                                      static_cast<unsigned>(selected),
                                      child.key.parentDigit, child.batch});
      for (auto [total, price] :
           llvm::zip_equal(priced.prices, child.prices[selected]))
        total += price;
    }
    if (llvm::any_of(priced.prices,
                     [](double price) { return std::isfinite(price); }))
      plans.push_back(std::move(priced));
    for (size_t index = children.size(); index-- > 0;) {
      if (++choice[index] < children[index].frontier->size())
        break;
      choice[index] = 0;
    }
  }
  return success();
}

double ExploreCache::partsPrice(const FramePlan &plan,
                                const MeshBinding &binding,
                                Volume volume) const {
  double total = plan.kernel * volume.batch;
  if (plan.relayout)
    total += priceCollective(target.collectives, plan.relayout->mask,
                             plan.relayout->meshDigits,
                             plan.relayout->payloadBytes, binding, volume);
  for (const ChildPlan &child : plan.children) {
    MeshBinding childBinding = llvm::map_to_vector(
        child.parentDigit, [&](size_t parent) { return binding[parent]; });
    total += partsPrice(memo.at(child.key)[child.index].plan, childBinding,
                        Volume{volume.batch * child.batch});
  }
  return total;
}

namespace {
// Whether two prices of the same plan agree up to rounding.
bool pricesAgree(double first, double second) {
  double scale = std::max({std::abs(first), std::abs(second), 1.0});
  return first == second || std::abs(first - second) <= 1e-9 * scale;
}
} // namespace

LogicalResult ExploreCache::checkEntryPrice(const ExploreKey &key, size_t index,
                                            const MeshBinding &binding,
                                            Volume volume, double price,
                                            Location loc) const {
  double parts = partsPrice(memo.at(key)[index].plan, binding, volume);
  if (pricesAgree(price, parts))
    return success();
  return emitError(loc) << "check-unit-prices: U of plan " << index << " is "
                        << price << " at batch " << volume.batch
                        << " but its parts price " << parts;
}

FailureOr<size_t> ExploreCache::checkU(Location loc, int64_t batch) {
  size_t checked = 0;
  for (const auto &[key, frontier] : memo) {
    SmallVector<Volume> checkedVolumes = volumes.at(key);
    if (batch > 1)
      checkedVolumes.push_back(Volume{batch});
    SmallVector<VolumeSample> sampled =
        volumeSamples(samples(key, target.collectives.axes), checkedVolumes);
    for (auto [index, entry] : llvm::enumerate(frontier))
      for (auto [sample, point] : llvm::enumerate(sampled)) {
        double summarised = priceSummary(entry.summary, target.collectives,
                                         point.binding, point.volume);
        double parts = partsPrice(entry.plan, point.binding, point.volume);
        if (!pricesAgree(summarised, parts))
          return emitError(loc)
                 << "check-u: U of plan " << index << " at sample " << sample
                 << " (batch " << point.volume.batch << ") is " << summarised
                 << " but its parts price " << parts;
        ++checked;
      }
  }
  return checked;
}

} // namespace mlir::enzyme::distributed
