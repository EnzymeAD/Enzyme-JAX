#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_COST_CACHE_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_COST_CACHE_H

#include "CollectiveCost.h"
#include "CollectiveFrontier.h"

#include "mlir/IR/MLIRContext.h"
#include "llvm/ADT/StringMap.h"

#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace mlir {
class Operation;
} // namespace mlir

namespace mlir::enzyme::distributed {

// Defined in LoweringSearch/ExploreKey.h, which this header doesn't include.
struct ExploreKey;

// Exact, context-wide memo of what a cost backend and the collective cost model
// returned, so the search and the annotate pass price an identical kernel or
// collective once. It holds values only: plain strings, numbers and collective
// steps, never IR owned by a context, so a hit can't refer to IR that was
// destroyed. The code that computes the keys and fills the maps lives with its
// users (Passes/Distributed/KernelCostQuery.h, AnnotateKernelLatency.cpp).
//
// Keys are opaque strings; callers hash what determines a result into them.
// Each map has its own mutex around lookups and inserts. A caller computes a
// missing value outside the lock, so two threads may both compute one entry;
// the first insert wins and the entries are equal. The cache lives on the
// DistributedDialect, so entries last as long as the context.
class CostCache {
public:
  // What the structural kernel level maps a kernel's key to: the text key of
  // its simplified local module, or the diagnostic with which pricing the
  // kernel was rejected. Exactly one is set.
  struct StructuralEntry {
    std::optional<std::string> textKey;
    std::string rejection;
  };

  // A backend's output for one simplified local module.
  struct AnnotatedKernel {
    // The annotated module printed without locations.
    std::string moduleText;
    // The sum of distributed.latency over @kernel's top-level ops, in
    // nanoseconds.
    double latency;
  };

  // A collective's cost in nanoseconds and the plan it is the cost of, or why
  // it can't be planned. The key determines the plan, so the steps are kept
  // beside the cost rather than keyed on their own.
  struct CollectiveEntry {
    std::optional<int64_t> cost;
    // The decomposer's steps in chain order; `cost` is the sum of their
    // isolated durations. Null when the collective can't be planned. Shared
    // so that a cache hit doesn't copy them.
    std::shared_ptr<const std::vector<PrimitiveStep>> steps;
    std::string unplannable;
  };

  // A derivation unit's plan and its price, or why it has none (a fixed plan
  // from choosePlan in UnitPlan.h, a sparse plan from the sparse deriver).
  struct UnitEntry {
    // What a term reads: an operand of the unit's op, by position, or an
    // earlier term of the plan, by index into `terms`.
    struct Read {
      enum class Kind { Operand, Term };
      Kind kind;
      unsigned index;

      bool operator==(const Read &other) const {
        return kind == other.kind && index == other.index;
      }
    };
    // One piece of a kind term cut at its collectives and communication ops:
    // a run of local ops, a collective or a communication op, with what it
    // reads (TermLowering.h).
    struct Piece {
      // Where a value the piece reads comes from (TermLowering's Source).
      struct Read {
        enum class Kind { TermInput, PartitionId, PieceOutput, CopiedOp };
        Kind kind;
        // The term input, or the piece, by its index; 0 otherwise.
        unsigned index = 0;
        // The piece's or the copied op's result; 0 otherwise.
        unsigned result = 0;
        // A copied op (a constant, an iota) printed without locations
        // (describeCopiedOp); empty otherwise.
        std::string copiedOp;

        bool operator==(const Read &other) const {
          return kind == other.kind && index == other.index &&
                 result == other.result && copiedOp == other.copiedOp;
        }
      };
      enum class Kind { Run, Collective, Communication };
      Kind kind;
      // For a run, in the order of its kernel's arguments, the partition id
      // last; for a collective, its input; for a communication op, its
      // operands.
      std::vector<Read> reads;
      // A run's text key (kernelTextKey of its simplified module), a
      // collective's normal form (describeNormalizedCollective), or a
      // communication op's describeCommunication.
      std::string form;
      // Nanoseconds: a run's annotated latency, a collective's cost, or a
      // communication op's step's isolated duration.
      double latency = 0;
      // A run's per-device argument and result bytes, as its kernel module
      // declares them; 0 for other pieces.
      double touchedBytes = 0;
      // A collective's plan (CollectiveEntry::steps), or a communication op's
      // one step (priceCommunication); null for a run.
      std::shared_ptr<const std::vector<PrimitiveStep>> steps;
    };
    // A kind term's pieces in emission order, and where each of the term's
    // outputs comes from. The pieces' price is the collectives' latencies,
    // then the runs', each summed in emission order.
    struct Cut {
      std::vector<Piece> pieces;
      std::vector<Piece::Read> outputs;
    };
    // One term of the plan, in IR order.
    struct Term {
      // The plan's term kind.
      std::string kind;
      // Its TermAssignment, printed (printTermAssignment); empty for a sparse
      // plan's relayout.
      std::string assignment;
      // Its input and output tensors in the short form of
      // describeTensorPlacement, `<input> -> <output>`; for a sparse plan's
      // term, every input and output.
      std::string placement;
      // Nanoseconds: a relayout's collective cost; any other term's kernel's
      // cost, its glue included (KernelCostQuery::priceUnitTerm), or for a
      // term whose plan the manifest can't lower, the term's alone.
      double latency = 0;
      // A relayout's collective plan (CollectiveEntry::steps); null for
      // other terms and for a relayout that moves nothing.
      std::shared_ptr<const std::vector<PrimitiveStep>> steps;
      // What the term waits on, set for a sparse plan, whose derivation may
      // read several operands or branch; empty for a term that reads nothing.
      // Either every term of a plan has reads or none does. None for a
      // chain: each term reads the one before it, the first the unit's
      // operand.
      std::optional<std::vector<Read>> reads;
      // The pieces of a kind term's kernel, glue included, as the per-device
      // lowering emits them (KernelCost::pieces). Their latencies sum to
      // `latency`, and the rollout reads them as the term's events.
      // - A term priced alone has its own cut here.
      // - Null when the kernel is one kernel module: one event of `latency`.
      // Set for a fixed plan's terms and for a sparse unit's.
      std::shared_ptr<const Cut> pieces;
      // A kind term's own cut at its collectives (cutAtCollectives), emitted
      // at its own assignment without its kernel's glue, so its latencies
      // need not sum to `latency`. check-lowered-units compares the term's
      // lowering with it. Set for:
      // - a fixed plan's terms;
      // - the terms of the entries the manifest records
      //   (record-unit-entries): a given segment plan's, and the sparse
      //   source's, which take the cuts of the manifest's own pricing of the
      //   plan (addCuts).
      // Null for other terms. Shared so that a cache hit doesn't copy it.
      std::shared_ptr<const Cut> cut;
    };
    // Where the plan came from. An explored unit has no terms and no refined
    // key: its plan is entry `exploreEntry` of the frontier of `exploreKey`,
    // and `latency` is that entry's price at the unit's binding. A sparse
    // unit has no refined key either: its plan is `segmentPlan`, and its
    // terms are the plan's ends, terms and handoffs (lns::PricedPlan).
    enum class Source { Fixed, Explored, Sparse };
    Source source = Source::Fixed;
    // The canonical explore key of an explored unit, in the context's
    // DerivationCache.
    std::shared_ptr<const ExploreKey> exploreKey;
    // The index of the chosen entry in that key's frontier.
    std::optional<size_t> exploreEntry;
    // The plan's refined key in the context's DerivationCache and the index
    // of its string in the key's frontier, which give its derivation
    // (ParetoDerivationEngine::derivation); no index for the base string,
    // whose derivation is the base step.
    unsigned key = 0;
    std::optional<unsigned> frontierIndex;
    std::vector<Term> terms;
    // A sparse unit's segment plan, in formatSegmentPlan's form.
    std::shared_ptr<const std::string> segmentPlan;
    // Set on a plan search's answer kept for the unit (keepSearchAnswer).
    bool keptBySearch = false;
    // A sparse unit's most mask digits replicated and most bytes held per
    // device, on a tensor of its plan other than its ends (lns::PricedPlan).
    size_t peakReplication = 0;
    int64_t peakBytes = 0;
    // The plan's price: the sum of the terms' latencies for a fixed or sparse
    // plan, the frontier entry's price for an explored one. Empty when
    // the unit was rejected.
    std::optional<double> latency;
    // Why the unit has no plan or no price; set exactly when `latency` is
    // empty.
    std::string rejection;
    // Set on a rejected sparse unit that can't plan at its contract: its
    // budget is below its unreplicated tile, so no layout fits, or
    // getDerivationUnit can't express the contract. This is a refusal,
    // distinct from a price that failed.
    bool refused = false;
  };

  // A key's base term priced at one assignment (TermPricer.h), or why it
  // couldn't be. Exactly one is set.
  struct TermEntry {
    // Nanoseconds.
    std::optional<double> latency;
    std::string rejection;
  };

  // Structural kernel level: a key over a kernel's fingerprint, canonical
  // slots, backend and target, to its text key or rejection.
  std::optional<StructuralEntry> lookupStructural(llvm::StringRef key);
  void insertStructural(llvm::StringRef key, StructuralEntry entry);

  // Text level: a key over the backend, target and simplified local module
  // text, to the backend's annotated module and its latency.
  std::optional<AnnotatedKernel> lookupAnnotated(llvm::StringRef textKey);
  void insertAnnotated(llvm::StringRef textKey, AnnotatedKernel entry);
  // Only the latency of the entry, without copying its module text.
  std::optional<double> lookupAnnotatedLatency(llvm::StringRef textKey);

  // Exact collective level: a collective's cost under the exact planner, or
  // why it can't be planned.
  std::optional<CollectiveEntry> lookupCollective(llvm::StringRef key);
  void insertCollective(llvm::StringRef key, CollectiveEntry entry);

  // Collective memo level: the frontier of symbolic plans of an identity-free
  // collective mask (see CollectiveMemo.h), under the mask's canonical key and
  // the cost target of the memo that built it. The frontier does not depend on
  // the payload or on any one binding, so every collective with this key
  // shares it. A lookup returns null when nothing is stored; an insert returns
  // the stored entry (the first insert wins).
  std::shared_ptr<const Frontier>
  lookupCollectiveFrontier(llvm::StringRef target, llvm::StringRef key);
  std::shared_ptr<const Frontier>
  insertCollectiveFrontier(llvm::StringRef target, llvm::StringRef key,
                           Frontier frontier);

  // Unit level: a key over a unit's fingerprint, its contract with its mesh
  // digits' identity, the backend, target, mesh cost parameters and plan
  // source, to its plan and price. Mesh identity stays in the key: a plan's
  // relayouts are collectives, whose price depends on which physical axes they
  // cross.
  std::optional<UnitEntry> lookupUnit(llvm::StringRef key);
  // Inserts `entry` unless `key` already holds one, which is kept.
  void insertUnit(llvm::StringRef key, UnitEntry entry);
  // Inserts `entry`, a plan search's answer for the unit, replacing any entry
  // already held under `key`, and counts it in numSearchAnswersKept.
  void keepSearchAnswer(llvm::StringRef key, UnitEntry entry);
  // How many unit entries plan searches in this context have kept. A unit
  // whose entry a later solve-mode query finds not kept by a search, while
  // this is nonzero, likely had its key changed after the search.
  size_t numSearchAnswersKept() const { return searchAnswersKept; }

  // Term level: a key over a propagation key and a base-case assignment of it,
  // the backend and the target, to the base case's price (TermPricer).
  std::optional<TermEntry> lookupTerm(llvm::StringRef key);
  void insertTerm(llvm::StringRef key, TermEntry entry);

  // What check-lowered-units keeps about a module, from one pass to a later
  // one on the same module, in two records keyed by the module's address,
  // which is never read through. In distributed-search-lowering-pipeline:
  // - distributed-manifest-units sets the ManifestedUnits whenever it runs
  //   with record-unit-entries, empty when the module has no units;
  //   distributed-per-device-lowering takes them, before it reads the module,
  //   and compares its term kernels with them;
  // - distributed-per-device-lowering sets the SplicedCollectives once its
  //   check passes; distributed-report-lowered-units takes them and compares
  //   them with what fusion left.
  // A record a failed or unfinished pipeline leaves stays until a pass sets
  // or takes the same record for a module at the same address.
  struct ManifestedUnits {
    // A unit, by its number (the first element of kDerivationTermAttrName).
    // Units an earlier manifest run numbered have no entry.
    struct Unit {
      // The priced entry the unit was manifested from; none when it had none.
      std::optional<UnitEntry> entry;
      // With an entry: per term of the manifested plan other than a relayout
      // (the second element of the tag), the index in `entry->terms` of the
      // term it was priced as. That is the term itself for a fixed plan, the
      // term after the plan's input ends for a segment plan.
      std::map<int64_t, unsigned> pricedTerms;
    };
    std::vector<Unit> units;
  };
  // Per unit, per term, the number of the term's collectives that the
  // per-device lowering spliced.
  using SplicedCollectives = std::map<int64_t, std::map<int64_t, unsigned>>;
  // Keeps a record for `module`, replacing the one kept for it.
  void setManifestedUnits(Operation *module, ManifestedUnits units);
  void setSplicedCollectives(Operation *module, SplicedCollectives spliced);
  // The record kept for `module`, removed from the cache; none if none was.
  std::optional<ManifestedUnits> takeManifestedUnits(Operation *module);
  std::optional<SplicedCollectives> takeSplicedCollectives(Operation *module);

private:
  template <typename Entry> struct Level {
    std::mutex mutex;
    llvm::StringMap<Entry> entries;

    std::optional<Entry> lookup(llvm::StringRef key) {
      std::lock_guard<std::mutex> lock(mutex);
      auto it = entries.find(key);
      if (it == entries.end())
        return std::nullopt;
      return it->second;
    }
    void insert(llvm::StringRef key, Entry entry) {
      std::lock_guard<std::mutex> lock(mutex);
      entries.try_emplace(key, std::move(entry));
    }
    void replace(llvm::StringRef key, Entry entry) {
      std::lock_guard<std::mutex> lock(mutex);
      entries.insert_or_assign(key, std::move(entry));
    }
  };

  Level<StructuralEntry> structural;
  Level<AnnotatedKernel> annotated;
  Level<CollectiveEntry> collectives;
  Level<std::shared_ptr<const Frontier>> collectiveFrontiers;
  Level<UnitEntry> units;
  Level<TermEntry> terms;
  std::atomic<size_t> searchAnswersKept = 0;
  std::mutex recordsMutex;
  std::map<Operation *, ManifestedUnits> manifested;
  std::map<Operation *, SplicedCollectives> spliced;
};

// The cache of the DistributedDialect, which must be loaded in `context`.
CostCache &getCostCache(MLIRContext *context);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_COST_CACHE_H
