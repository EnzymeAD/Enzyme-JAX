#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERINGSEARCH_CHARGES_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERINGSEARCH_CHARGES_H

#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Structure.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallBitVector.h"

#include <cmath>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <typeinfo>

namespace mlir::enzyme::distributed {

// Charge frontiers estimate what holding mesh digits at the ends of a key
// costs the key's operator, with no mask and no mesh. Each candidate is one
// derivation of the key, and its overhead is itemized by the end sub-digits
// that force it ("blame"), so that holding a set of sub-digits is priced
// without counting overhead several of them force more than once.
//
// - A sub-digit no derivation can hold is outside every candidate's support.
//   A consumer counts the held sub-digits a candidate does not support apart
//   from its cost.
// - Candidates are built exhaustively over the key's applications and, at the
//   recursive depth, over every choice of a seat of the frontier of each
//   occurrence that touches an end. A policy decides which candidates are
//   seats, per level, at every key.
// - A level is a count of held sub-digits at the inputs and at the outputs.
//   A candidate's score at a level is the least overhead of holding that many
//   supported sub-digits, and its pool is the sub-digits that some set within
//   tolerance of that score holds. Policies seat candidates by score and pool.

using Cost = double;

// Prices a key at its all-local cost, under the caller's access to the
// derivation cache that the key belongs to. The access is a parameter so that a
// pricer can outlive any one access.
//
// Charge frontiers are memoised under `identity`, which must name everything
// the prices depend on, so two pricers with the same identity price alike.
//
// A pricer that cannot price a key returns 0 and records why in `failure`
// (set only by pricers that can fail; the charges themselves cannot fail). The
// ChargeCache does not memoise a frontier built while a failure is recorded,
// and whoever asked for the frontier reads and clears the failure.
struct Pricer {
  std::string identity;
  std::function<Cost(DerivationCache::Access &, KeyId)> price;
  std::shared_ptr<std::string> failure;

  Cost operator()(DerivationCache::Access &derivation, KeyId key) const {
    return price(derivation, key);
  }
  bool failed() const { return failure && !failure->empty(); }
};

// A set of the sub-digits of a key's table, one bit per sub-digit: the inputs
// in table order, then the outputs.
using SubDigitMask = llvm::SmallBitVector;

// An overhead that is paid once if any held sub-digit is in `mask`.
struct BlameItem {
  SubDigitMask mask;
  Cost amount;
};

// The communication a sub-digit takes part in.
struct CommunicationCoefficient {
  // The elements the relayouts exchange, scaled by how often they run.
  Cost volume = 0;
  // The number of relayouts, each one collective however often it runs.
  Cost latency = 0;
};

// One derivation of a key and the overhead it carries over the key's all-local
// cost, itemized. Holding a set S of sub-digits costs
//   compute items meeting S + link price * communication items meeting S.
struct BlameSummary {
  // The sub-digits this derivation can hold. Every item's mask lies inside it.
  SubDigitMask support;
  // The communication items are the derivation's own relayout exchanges and its
  // chosen seats', so they are its tree-level communication.
  SmallVector<BlameItem> compute, communication;
  // Per sub-digit, a coarse proxy for the communication it takes part in: the
  // sum, over every relayout of the derivation (its own and its chosen seats',
  // remapped) whose tensors carry the sub-digit other than as batch on both
  // sides, of the relayout's volume and of one latency. It guides where a
  // sub-digit is placed within a derivation; it is not part of the overhead
  // above, and nothing prices from it.
  SmallVector<CommunicationCoefficient> coefficients;
  // The base step, or the rule step this candidate applies.
  StepRef origin;
};

// A summary's items at the link price, indexed by the sub-digits they meet, so
// that the marginal overhead of a sub-digit is a sum over its items.
struct ItemIndex {
  SmallVector<Cost> amounts;
  // Per item, the sub-digits its mask contains.
  SmallVector<SmallVector<unsigned>> bitsOf;
  // Per bit, the items whose mask contains it.
  SmallVector<SmallVector<unsigned>> itemsOf;

  ItemIndex(const BlameSummary &summary, Cost linkPrice);
};

// A count of held sub-digits at the inputs and at the outputs. A frontier keeps
// (j, 0), (0, j) and (j, j) for j from 1.
struct Level {
  unsigned inputs = 0, outputs = 0;

  bool operator<(const Level &other) const {
    return std::tie(inputs, outputs) < std::tie(other.inputs, other.outputs);
  }
  bool operator==(const Level &other) const {
    return inputs == other.inputs && outputs == other.outputs;
  }
};

// What a level's sets are drawn from.
struct HoldSpace {
  // The table bits below this are inputs.
  unsigned numInputs = 0;
  // The sub-digits of extent 2 that the key's opinion gives its axes, which are
  // the ones ever held.
  SubDigitMask eligible;
  Cost linkPrice = 1;
};

// One candidate's standing at a level.
struct LevelStanding {
  // The least overhead over the supported sets of the level, none if the
  // candidate supports no set of it.
  std::optional<Cost> score;
  // The sub-digits d whose least overhead over the sets of the level that
  // contain d is within the tolerance of the score.
  SubDigitMask pool;
  // The set of the level that attains the score, the first of the pool's sets.
  SubDigitMask picks;
};

struct ChargeFrontier {
  // The end sub-digits the masks index: the rows and columns of the key's event
  // table, except the none row and column.
  SmallVector<SubDigit> inputs, outputs;
  // The key's all-local price under the pricer.
  Cost local = 0;
  HoldSpace space;
  // The pool tolerance and softness of seating, a fraction of `local`.
  Cost tolerance = 0;
  // The base step first, then for each rule step in step order, one per choice
  // of a seat for each of the occurrences that touch an end. A candidate is
  // named by its index here.
  SmallVector<BlameSummary> candidates;
  // Per level, the least score over every candidate. A level no candidate has a
  // score at is absent.
  std::map<Level, Cost> best;
  // Per level, the candidates that parent frontiers may choose, ascending.
  std::map<Level, SmallVector<unsigned>> seats;
};

// How candidates are seated. Policies are registered by name.
class FrontierPolicy {
public:
  virtual ~FrontierPolicy() = default;
  virtual StringRef name() const = 0;
  // The seats among `candidates` at `level`: indices of candidates whose
  // standing in `standings` has a score, at most `size` of them unless the
  // policy keeps everything. `tolerance` is the softness of the policy.
  // `indexes[i]` is the item index of `candidates[i]`.
  virtual SmallVector<unsigned> seat(ArrayRef<BlameSummary> candidates,
                                     ArrayRef<ItemIndex> indexes,
                                     ArrayRef<LevelStanding> standings,
                                     Level level, unsigned size, Cost tolerance,
                                     const HoldSpace &space) const = 0;
};

// The policy registered under `name`, or null.
const FrontierPolicy *lookupFrontierPolicy(StringRef name);
// The registered names, in registration order.
SmallVector<StringRef> frontierPolicyNames();

// How far below a key's applications the candidates recurse.
enum class ChargeDepth {
  // Every occurrence that touches an end chooses among the seats of its key's
  // frontier.
  Recursive,
  // Such an occurrence offers only its key's base candidate.
  Root,
};

// The number of elements of the tensor on the input side of `key`. The element
// pricer prices every key at this.
uint64_t volumeOf(const PropagationKey &key);

// Prices every key, a relayout included, at its element count.
Pricer elementPricer();

// The least overhead of holding `level`'s counts of supported sub-digits of
// `allowed`, by greedy marginal cost; none if there is no such set.
std::optional<Cost> levelScoreWithin(const BlameSummary &summary,
                                     const HoldSpace &space, Level level,
                                     const SubDigitMask &allowed);

// The standing of `summary` at every level up to `maxInputs` and `maxOutputs`
// held, by greedy marginal cost. Levels with no score are left out.
std::map<Level, LevelStanding>
greedyStandings(const BlameSummary &summary, const HoldSpace &space,
                Cost tolerance, unsigned maxInputs, unsigned maxOutputs);

// The same by enumerating every set of each level. It exists to check the
// greedy standings, and is exponential in the supported sub-digits.
std::map<Level, LevelStanding>
exactStandings(const BlameSummary &summary, const HoldSpace &space,
               Cost tolerance, unsigned maxInputs, unsigned maxOutputs);

// The overhead of `summary` when the sub-digits in `held` are held.
Cost blameOf(const BlameSummary &summary, const SubDigitMask &held,
             Cost linkPrice);

// What holding a set of sub-digits costs, compared lexicographically: how many
// of them the derivation cannot hold, then the overhead of the rest.
struct ChargeEstimate {
  unsigned unsupported = 0;
  Cost cost = 0;

  bool operator<(const ChargeEstimate &other) const {
    return std::tie(unsupported, cost) <
           std::tie(other.unsupported, other.cost);
  }
};

// The estimate of one candidate. A held sub-digit the frontier has no bit for
// is unsupported.
ChargeEstimate estimate(const ChargeFrontier &frontier,
                        const BlameSummary &summary,
                        ArrayRef<SubDigit> heldInputs,
                        ArrayRef<SubDigit> heldOutputs);

// The least estimate over the frontier's seats at every level, or over every
// candidate if no level has one.
ChargeEstimate estimate(const ChargeFrontier &frontier,
                        ArrayRef<SubDigit> heldInputs,
                        ArrayRef<SubDigit> heldOutputs);

// Knobs of how frontiers are built that rarely change.
struct ChargeTuning {
  // The most items in a candidate's compute list, and in its communication
  // list. Past it, the two items whose union overcounts least are merged.
  unsigned maxItems = 16;
  // The pool tolerance and the softness of seating, as a fraction of a key's
  // all-local price.
  double toleranceFraction = 0.25;

  bool operator<(const ChargeTuning &other) const {
    return std::tie(maxItems, toleranceFraction) <
           std::tie(other.maxItems, other.toleranceFraction);
  }
};

// The charge frontiers of the keys of one expander, built on first use and
// memoised on (key, opinion, depth, policy, size, link price, tuning).
//
// Callers pass their access to the derivation cache. The memo keys on the
// pricer's identity.
class ChargeCache {
public:
  explicit ChargeCache(StructureCache &structures) : structures(structures) {}

  // The frontier of `key` read as `opinion` (see Opinion), with `size` seats
  // per level for the policies that bound them. References stay valid for the
  // life of the cache.
  //
  // The key's kind must be a registered grammar kind, and a key that reaches
  // itself is a fatal error.
  const ChargeFrontier &frontier(DerivationCache::Access &derivation, KeyId key,
                                 const Opinion &opinion, ChargeDepth depth,
                                 const FrontierPolicy &policy, unsigned size,
                                 Cost linkPrice, const Pricer &pricer,
                                 const ChargeTuning &tuning = {});

  // The applications (rule steps) of `key` read as `opinion` with the least
  // estimate over their own candidates at the held sub-digits, ascending; ties
  // in step order.
  SmallVector<std::pair<StepRef, ChargeEstimate>> orderApplications(
      DerivationCache::Access &derivation, KeyId key, const Opinion &opinion,
      ChargeDepth depth, const FrontierPolicy &policy, unsigned size,
      Cost linkPrice, const Pricer &pricer, ArrayRef<SubDigit> heldInputs,
      ArrayRef<SubDigit> heldOutputs, const ChargeTuning &tuning = {});

  // Calls `visit` on every frontier built so far, including those of the child
  // keys that the requested ones recursed through.
  void forEachFrontier(
      llvm::function_ref<void(const ChargeFrontier &)> visit) const {
    for (const auto &[memoKey, built] : memo)
      visit(built);
  }

private:
  using MemoKey = std::tuple<std::string, KeyId, Opinion, ChargeDepth,
                             std::string, unsigned, Cost, ChargeTuning>;

  const ChargeFrontier &entry(DerivationCache::Access &derivation, KeyId key,
                              const Opinion &opinion, ChargeDepth depth,
                              const FrontierPolicy &policy, unsigned size,
                              Cost linkPrice, const Pricer &pricer,
                              const ChargeTuning &tuning);
  ChargeFrontier build(DerivationCache::Access &derivation, KeyId key,
                       const Opinion &opinion, ChargeDepth depth,
                       const FrontierPolicy &policy, unsigned size,
                       Cost linkPrice, const Pricer &pricer,
                       const ChargeTuning &tuning);

  StructureCache &structures;
  std::map<MemoKey, ChargeFrontier> memo;
  // Frontiers built while their pricer had failed: handed out, not memoised.
  std::deque<ChargeFrontier> discarded;
  // The keys whose frontiers are being built, innermost last.
  SmallVector<KeyId> charging;
};

// The cache of the DistributedDialect, which must be loaded in `context`.
ChargeCache &getChargeCache(MLIRContext *context);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERINGSEARCH_CHARGES_H
