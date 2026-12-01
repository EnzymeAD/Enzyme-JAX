#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_ATOM_LEDGER_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_ATOM_LEDGER_H

#include "src/enzyme_ad/jax/Passes/Distributed/AtomKeys.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace mlir::enzyme::distributed {
class PricingFaults;
} // namespace mlir::enzyme::distributed

namespace mlir::enzyme::distributed::lns {

// Exact prices of atoms by their canonical keys (AtomKeys.h), at one cost
// setup and one link setting: the query's. Each price-distinct atom is priced
// once:
// - a term on a key miss: a unit's term through its kernel (priceUnitTerm),
//   any other alone through its lowering (priceKindTerm);
// - a relayout's normal form on a form miss, from scratch IR (relayoutForm),
//   then priced at every payload asked for by re-running the decomposer on
//   the kept form with the asking payload (priceForm), never building IR
//   again: the decomposer may choose another algorithm at another payload,
//   so a price is never scaled.
//
// A relayout between two factorings of its tensor (relayoutAtomKey keys one
// factoring) has no atom key: it is priced from its own form and kept under
// its exact key (exactRelayoutKey), so only the same relayout meets it again.
// Its form is never shared, so Check has nothing to compare for it.
//
// A kept form leaves out the tile atoms a relayout only relabels tile to
// tile (withoutLocalRelabels in AtomLedger.cpp).
//
// Under Check (any reduction of `options` set to Check), every keyed hit and
// every payload re-price also prices the asking atom by its positional key (the
// Check reductions Off), a relayout from its own form, and compares the two
// with pricesAgree; so does a new form against the form it was kept from. A
// difference fails that request, emitting nothing, and is kept in
// checkFailure for the caller to report, and as a pricing fault of the setup
// (PricingFaults::pricingFaults), which no caller can lose. A price is stored
// only once its check has passed.
//
// Not thread-safe; valid while the query lives.
class AtomLedger {
public:
  AtomLedger(KernelCostQuery &query, AtomKeyOptions options = {});

  // The exact price of the non-relayout `term`, of kind `entry` and interned
  // as `key`, at `assignment`, lowered on a miss. With a non-null `unitTerm`,
  // the term as its unit's plan builds its kernel, the price is the kernel's,
  // glue included (priceUnitTerm), and the key tells its glue apart
  // (termAtomKey); otherwise it is the term's alone (priceKindTerm). Fails,
  // with errors emitted, when it can't be priced, or under Check, emitting
  // nothing, on a difference.
  FailureOr<double> priceTerm(const GrammarKindEntry &entry, GrammarTermOp term,
                              KeyId key, const TermAssignment &assignment,
                              const UnitTerm *unitTerm = nullptr);

  // The exact price of relaying a tensor of `elementType` from `from` to `to`
  // on `termMesh`; 0 when nothing moves. A non-null `steps` receives the
  // primitive steps on this relayout's own mesh digits, from its own form:
  // a ledger entry's steps are another relayout's. Fails as priceTerm, with
  // errors at `op`.
  FailureOr<double> priceRelayout(
      const TensorAssignment &from, const TensorAssignment &to,
      const TermMesh &termMesh, Type elementType, Operation *op,
      std::shared_ptr<const std::vector<PrimitiveStep>> *steps = nullptr);

  // The price already kept for this atom's canonical key, if any: what
  // priceTerm or priceRelayout would return without pricing anything. A
  // relayout without an atom key is looked up by its exact key.
  std::optional<double> knownTerm(const GrammarKindEntry &entry,
                                  GrammarTermOp term, KeyId key,
                                  const TermAssignment &assignment,
                                  const UnitTerm *unitTerm = nullptr) const;
  std::optional<double> knownRelayout(const TensorAssignment &from,
                                      const TensorAssignment &to,
                                      const TermMesh &termMesh,
                                      Type elementType) const;

  // First-time work by atom type, and the requests answered from the ledger
  // and compared under Check.
  struct Stats {
    size_t termMisses = 0;
    size_t relayoutFormMisses = 0;
    size_t relayoutSizeMisses = 0;
    size_t hits = 0;
    size_t checks = 0;
  } stats;

  // The check difference that failed the last price request, if any; each
  // request clears it.
  const std::optional<std::string> &checkFailure() const {
    return firstCheckFailure;
  }

private:
  // Compares `price`, the atom's canonical-key price, with its price by its
  // positional key (priced on first request). A difference fails and is kept
  // in checkFailure.
  LogicalResult checkTerm(const GrammarKindEntry &entry, GrammarTermOp term,
                          const AtomKey &positionalKey,
                          const TermAssignment &assignment,
                          const UnitTerm *unitTerm, double price);
  // The price of `term` at `assignment` lowered afresh, as priceTerm defines
  // it; a lowered module of a term priced alone is dumped under `dumpStem`.
  FailureOr<double> lowerTerm(const GrammarKindEntry &entry, GrammarTermOp term,
                              const TermAssignment &assignment,
                              const UnitTerm *unitTerm,
                              llvm::StringRef dumpStem);
  LogicalResult checkRelayout(const TensorAssignment &from,
                              const TensorAssignment &to,
                              const TermMesh &termMesh, Type elementType,
                              Operation *op, double price);
  // priceRelayout for a relayout without an atom key: from its exact key's
  // entry, else from its own form, which is then kept under that key.
  FailureOr<double> priceUnkeyedRelayout(
      const TensorAssignment &from, const TensorAssignment &to,
      const TermMesh &termMesh, Type elementType, Operation *op,
      std::shared_ptr<const std::vector<PrimitiveStep>> *steps);
  // priceRelayout on a form miss: builds the form from scratch IR, keeps it
  // without its local relabels and prices it, with `steps` when asked, since
  // the form is this relayout's own.
  FailureOr<double>
  priceNewForm(const TensorAssignment &from, const TensorAssignment &to,
               const TermMesh &termMesh, Type elementType, Operation *op,
               const AtomKey &key,
               std::shared_ptr<const std::vector<PrimitiveStep>> *steps);
  // The setup's pricing-fault record, which keeps the ledger's check
  // differences as faults; looked up on first use.
  PricingFaults &faultSource();
  // Whether a Check comparison finds `price` and `own` to agree, unless the
  // atom key check is forced to disagree.
  bool agree(double price, double own);
  // Keeps `message` as the request's check failure and as a pricing fault of
  // the setup, and fails.
  LogicalResult fail(std::string message);

  KernelCostQuery &query;
  AtomKeyOptions options;
  // `options` with every Check reduction Off: the key a check prices by.
  AtomKeyOptions positional;
  bool checking;
  std::map<AtomKey, double> termPrices;
  std::map<AtomKey, double> relayoutPrices;
  // Prices of relayouts without an atom key, by exactRelayoutKey.
  std::map<std::vector<int64_t>, double> unkeyedRelayoutPrices;
  // Per relayout form, the normal form built for its first relayout; none
  // when nothing moves.
  std::map<std::vector<int64_t>, std::optional<NormalizedCollective>> forms;
  // Under Check, prices by positional key.
  std::map<AtomKey, double> positionalTermPrices;
  std::map<AtomKey, double> positionalRelayoutPrices;
  std::optional<std::string> firstCheckFailure;
  std::shared_ptr<PricingFaults> faultRecord;
};

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_ATOM_LEDGER_H
