#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERINGSEARCH_CHARGES_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERINGSEARCH_CHARGES_H

#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Structure.h"

#include "llvm/ADT/SmallBitVector.h"

#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <string>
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
//   seats, at every key.

using Cost = double;

// Prices a key at its all-local cost.
using Pricer = std::function<Cost(KeyId)>;

// A set of the sub-digits of a key's table, one bit per sub-digit: the inputs
// in table order, then the outputs.
using SubDigitMask = llvm::SmallBitVector;

// An overhead that is paid once if any held sub-digit is in `mask`.
struct BlameItem {
  SubDigitMask mask;
  Cost amount;
};

// One derivation of a key and the overhead it carries over the key's all-local
// cost, itemized. Holding a set S of sub-digits costs
//   compute items meeting S + link price * communication items meeting S.
struct BlameSummary {
  // The sub-digits this derivation can hold. Every item's mask lies inside it.
  SubDigitMask support;
  SmallVector<BlameItem> compute, communication;
  // The base step, or the rule step this candidate applies.
  StepRef origin;
};

struct ChargeFrontier {
  // The end sub-digits the masks index: the rows and columns of the key's event
  // table, except the none row and column.
  SmallVector<SubDigit> inputs, outputs;
  // The key's all-local price under the pricer.
  Cost local = 0;
  // The price of one unit of communication, which the items are summed at.
  Cost linkPrice = 1;
  // The base step first, then for each rule step in step order, one per choice
  // of a seat for each of the occurrences that touch an end. A candidate is
  // named by its index here.
  SmallVector<BlameSummary> candidates;
  // The indices of the candidates that later builds may choose, ascending.
  SmallVector<unsigned> seats;
};

// How candidates are seated. Policies are registered by name.
class FrontierPolicy {
public:
  virtual ~FrontierPolicy() = default;
  virtual StringRef name() const = 0;
  // The seats among `candidates`, which are not empty, at frontier size `size`.
  virtual SmallVector<unsigned> seats(ArrayRef<BlameSummary> candidates,
                                      unsigned size) const = 0;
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

// Prices every key, a relayout included, at its element count. It reads
// `expander`, so it is usable while the caller's access to the derivation
// cache is held.
Pricer elementPricer(BottomUpExpander &expander);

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

// The least estimate over the frontier's seats.
ChargeEstimate estimate(const ChargeFrontier &frontier,
                        ArrayRef<SubDigit> heldInputs,
                        ArrayRef<SubDigit> heldOutputs);

// The charge frontiers of the keys of one expander, built on first use and
// memoised on (key, depth, policy, size, link price).
//
// Callers pass their access to the derivation cache. The memo does not key on
// the Pricer, so every call for the life of the cache must pass the same one.
// The pricer is identified by the type of its callable (each lambda has its
// own), and a call with a different one is a fatal error.
class ChargeCache {
public:
  explicit ChargeCache(StructureCache &structures) : structures(structures) {}

  // The frontier of `key`, with `size` seats per level for the policies that
  // bound them. References stay valid for the life of the cache.
  //
  // The key's kind must be a registered grammar kind, and a key that reaches
  // itself is a fatal error.
  const ChargeFrontier &frontier(DerivationCache::Access &derivation, KeyId key,
                                 ChargeDepth depth,
                                 const FrontierPolicy &policy, unsigned size,
                                 Cost linkPrice, const Pricer &pricer);

  // The key's applications (rule steps) with the least estimate over their own
  // candidates at the held sub-digits, ascending; ties in step order.
  SmallVector<std::pair<StepRef, ChargeEstimate>>
  orderApplications(DerivationCache::Access &derivation, KeyId key,
                    ChargeDepth depth, const FrontierPolicy &policy,
                    unsigned size, Cost linkPrice, const Pricer &pricer,
                    ArrayRef<SubDigit> heldInputs,
                    ArrayRef<SubDigit> heldOutputs);

private:
  using MemoKey = std::tuple<KeyId, ChargeDepth, std::string, unsigned, Cost>;

  const ChargeFrontier &entry(DerivationCache::Access &derivation, KeyId key,
                              ChargeDepth depth, const FrontierPolicy &policy,
                              unsigned size, Cost linkPrice,
                              const Pricer &pricer);
  ChargeFrontier build(DerivationCache::Access &derivation, KeyId key,
                       ChargeDepth depth, const FrontierPolicy &policy,
                       unsigned size, Cost linkPrice, const Pricer &pricer);

  StructureCache &structures;
  // The callable type of the pricer of the first call, null before it.
  const std::type_info *pricerType = nullptr;
  std::map<MemoKey, ChargeFrontier> memo;
  // The keys whose frontiers are being built, innermost last.
  SmallVector<KeyId> charging;
};

// The cache of the DistributedDialect, which must be loaded in `context`.
ChargeCache &getChargeCache(MLIRContext *context);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_LOWERINGSEARCH_CHARGES_H
