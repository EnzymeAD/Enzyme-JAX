#include "src/enzyme_ad/jax/Passes/Distributed/AtomLedger.h"

#include "src/enzyme_ad/jax/Passes/Distributed/PricingFaults.h"

#include "llvm/Support/FormatVariadic.h"

namespace mlir::enzyme::distributed::lns {

namespace {

KeyReduction positionalOf(KeyReduction reduction) {
  return reduction == KeyReduction::Check ? KeyReduction::Off : reduction;
}

std::string formatPrice(double price) {
  return llvm::formatv("{0:f3}", price).str();
}

// `form` without its tile atoms relabelled tile to tile. Such a relabelling is
// device local and free, but its extents are the tensor's other digits, which a
// relayout's key doesn't record: kept, they would belong to the first
// relayout of the form, and the decomposer reads the input tile's element
// count off them, which another payload of the form needn't be a multiple
// of. What remains are the moved digits the key records, whose product
// divides every payload of the form.
NormalizedCollective withoutLocalRelabels(NormalizedCollective form) {
  llvm::erase_if(form.tileAtoms, [](const TileAtom &tile) {
    return tile.partner && (tile.partner->space == AtomSpace::InTile ||
                            tile.partner->space == AtomSpace::OutTile);
  });
  return form;
}

} // namespace

AtomLedger::AtomLedger(KernelCostQuery &query, AtomKeyOptions options)
    : query(query), options(options),
      positional{positionalOf(options.batchLabels),
                 positionalOf(options.sameAxis),
                 positionalOf(options.linkClass),
                 positionalOf(options.payloadParameter)},
      checking(llvm::is_contained({options.batchLabels, options.sameAxis,
                                   options.linkClass, options.payloadParameter},
                                  KeyReduction::Check)) {}

PricingFaults &AtomLedger::faultSource() {
  if (!faultRecord)
    faultRecord = getPricingFaults(query.getSetup());
  return *faultRecord;
}

bool AtomLedger::agree(double price, double own) {
  return pricesAgree(price, own) &&
         !faultSource().forcesFault(PricingCheck::AtomKey);
}

LogicalResult AtomLedger::fail(std::string message) {
  faultSource().notePricingFault(message);
  if (!firstCheckFailure)
    firstCheckFailure = std::move(message);
  return failure();
}

FailureOr<double> AtomLedger::lowerTerm(const GrammarKindEntry &entry,
                                        GrammarTermOp term,
                                        const TermAssignment &assignment,
                                        const UnitTerm *unitTerm,
                                        llvm::StringRef dumpStem) {
  if (!unitTerm)
    return query.priceKindTerm(entry, term, assignment, dumpStem);
  FailureOr<KernelCost> cost = query.priceUnitTerm(*unitTerm, assignment);
  if (failed(cost))
    return failure();
  return *cost->latency;
}

FailureOr<double> AtomLedger::priceTerm(const GrammarKindEntry &entry,
                                        GrammarTermOp term, KeyId key,
                                        const TermAssignment &assignment,
                                        const UnitTerm *unitTerm) {
  firstCheckFailure.reset();
  LinkClasses linkClasses =
      linkClassesOf(query.getMeshParams(), assignment.mesh);
  TermDigitRoles digitRoles = termDigitRolesOf(entry, term, assignment);
  AtomKey atomKey =
      termAtomKey(key, digitRoles, assignment, linkClasses, options, unitTerm);
  auto positionalKey = [&] {
    return termAtomKey(key, digitRoles, assignment, linkClasses, positional,
                       unitTerm);
  };
  if (auto found = termPrices.find(atomKey); found != termPrices.end()) {
    ++stats.hits;
    if (checking && failed(checkTerm(entry, term, positionalKey(), assignment,
                                     unitTerm, found->second)))
      return failure();
    return found->second;
  }
  ++stats.termMisses;
  FailureOr<double> price =
      lowerTerm(entry, term, assignment, unitTerm,
                /*dumpStem=*/"atom-term-" + std::to_string(key));
  if (failed(price))
    return failure();
  termPrices.emplace(std::move(atomKey), *price);
  if (checking)
    positionalTermPrices.emplace(positionalKey(), *price);
  return *price;
}

LogicalResult AtomLedger::checkTerm(const GrammarKindEntry &entry,
                                    GrammarTermOp term,
                                    const AtomKey &positionalKey,
                                    const TermAssignment &assignment,
                                    const UnitTerm *unitTerm, double price) {
  ++stats.checks;
  auto found = positionalTermPrices.find(positionalKey);
  double own;
  if (found != positionalTermPrices.end()) {
    own = found->second;
  } else {
    FailureOr<double> priced = lowerTerm(entry, term, assignment, unitTerm,
                                         /*dumpStem=*/"atom-term-check");
    if (failed(priced))
      return failure();
    own = *priced;
    positionalTermPrices.emplace(positionalKey, own);
  }
  if (agree(price, own))
    return success();
  return fail("atom key check: a term costs " + formatPrice(price) +
              " by its canonical key but " + formatPrice(own) +
              " by its positional key");
}

FailureOr<double> AtomLedger::priceRelayout(
    const TensorAssignment &from, const TensorAssignment &to,
    const TermMesh &termMesh, Type elementType, Operation *op,
    std::shared_ptr<const std::vector<PrimitiveStep>> *steps) {
  firstCheckFailure.reset();
  if (!hasRelayoutAtomKey(from, to))
    return priceUnkeyedRelayout(from, to, termMesh, elementType, op, steps);
  const MeshCostParams &params = query.getMeshParams();
  LinkClasses linkClasses = linkClassesOf(params, termMesh);
  AtomKey key =
      relayoutAtomKey(from, to, termMesh, elementType, linkClasses, options);

  auto found = relayoutPrices.find(key);
  auto form = forms.find(key.form);
  if (found == relayoutPrices.end() && form == forms.end())
    return priceNewForm(from, to, termMesh, elementType, op, key, steps);

  // A hit, or a size miss: the kept form re-planned at this payload.
  double price = 0;
  if (found != relayoutPrices.end()) {
    ++stats.hits;
    price = found->second;
  } else {
    ++stats.relayoutSizeMisses;
    if (form->second) {
      NormalizedCollective resized = *form->second;
      resized.payloadBytes = key.size;
      FailureOr<double> priced = priceForm(resized, params, op);
      if (failed(priced))
        return failure();
      price = *priced;
    }
  }
  if (checking &&
      failed(checkRelayout(from, to, termMesh, elementType, op, price)))
    return failure();
  relayoutPrices.try_emplace(key, price);
  // A kept form's mesh atoms are another relayout's, so steps come from this
  // relayout's own form.
  if (steps &&
      failed(query.priceRelayout(from, to, termMesh, elementType, op, steps)))
    return failure();
  return price;
}

FailureOr<double> AtomLedger::priceUnkeyedRelayout(
    const TensorAssignment &from, const TensorAssignment &to,
    const TermMesh &termMesh, Type elementType, Operation *op,
    std::shared_ptr<const std::vector<PrimitiveStep>> *steps) {
  std::vector<int64_t> key = exactRelayoutKey(from, to, termMesh, elementType);
  if (auto found = unkeyedRelayoutPrices.find(key);
      found != unkeyedRelayoutPrices.end()) {
    ++stats.hits;
    if (steps &&
        failed(query.priceRelayout(from, to, termMesh, elementType, op, steps)))
      return failure();
    return found->second;
  }
  ++stats.relayoutFormMisses;
  FailureOr<double> price =
      query.priceRelayout(from, to, termMesh, elementType, op, steps);
  if (failed(price))
    return failure();
  unkeyedRelayoutPrices.emplace(std::move(key), *price);
  return *price;
}

FailureOr<double> AtomLedger::priceNewForm(
    const TensorAssignment &from, const TensorAssignment &to,
    const TermMesh &termMesh, Type elementType, Operation *op,
    const AtomKey &key,
    std::shared_ptr<const std::vector<PrimitiveStep>> *steps) {
  ++stats.relayoutFormMisses;
  const MeshCostParams &params = query.getMeshParams();
  FailureOr<std::optional<NormalizedCollective>> built =
      query.relayoutForm(from, to, termMesh, elementType, op);
  if (failed(built))
    return failure();
  std::optional<NormalizedCollective> kept;
  double price = 0;
  if (*built) {
    kept = withoutLocalRelabels(**built);
    FailureOr<double> priced = priceForm(*kept, params, op, steps);
    if (failed(priced))
      return failure();
    price = *priced;
  }
  if (checking) {
    // The kept form drops the relabelled tile atoms; the relayout's own form
    // is its price by its positional key.
    ++stats.checks;
    double own = 0;
    if (*built) {
      FailureOr<double> priced = priceForm(**built, params, op);
      if (failed(priced))
        return failure();
      own = *priced;
    }
    if (!agree(price, own))
      return fail("atom key check: a relayout costs " + formatPrice(price) +
                  " by its kept form but " + formatPrice(own) +
                  " by its own form");
    positionalRelayoutPrices.emplace(
        relayoutAtomKey(from, to, termMesh, elementType,
                        linkClassesOf(params, termMesh), positional),
        own);
  }
  forms.emplace(key.form, std::move(kept));
  relayoutPrices.emplace(key, price);
  return price;
}

LogicalResult AtomLedger::checkRelayout(const TensorAssignment &from,
                                        const TensorAssignment &to,
                                        const TermMesh &termMesh,
                                        Type elementType, Operation *op,
                                        double price) {
  ++stats.checks;
  AtomKey positionalKey = relayoutAtomKey(
      from, to, termMesh, elementType,
      linkClassesOf(query.getMeshParams(), termMesh), positional);
  auto found = positionalRelayoutPrices.find(positionalKey);
  double own;
  if (found != positionalRelayoutPrices.end()) {
    own = found->second;
  } else {
    // From the relayout's own form, so a payload re-price is compared with
    // the form its own tensors give.
    FailureOr<double> priced =
        query.priceRelayout(from, to, termMesh, elementType, op);
    if (failed(priced))
      return failure();
    own = *priced;
    positionalRelayoutPrices.emplace(std::move(positionalKey), own);
  }
  if (agree(price, own))
    return success();
  return fail("atom key check: a relayout costs " + formatPrice(price) +
              " by its canonical key but " + formatPrice(own) +
              " by its own form");
}

std::optional<double> AtomLedger::knownTerm(const GrammarKindEntry &entry,
                                            GrammarTermOp term, KeyId key,
                                            const TermAssignment &assignment,
                                            const UnitTerm *unitTerm) const {
  AtomKey atomKey = termAtomKey(
      key, termDigitRolesOf(entry, term, assignment), assignment,
      linkClassesOf(query.getMeshParams(), assignment.mesh), options, unitTerm);
  auto found = termPrices.find(atomKey);
  if (found == termPrices.end())
    return std::nullopt;
  return found->second;
}

std::optional<double> AtomLedger::knownRelayout(const TensorAssignment &from,
                                                const TensorAssignment &to,
                                                const TermMesh &termMesh,
                                                Type elementType) const {
  if (!hasRelayoutAtomKey(from, to)) {
    auto found = unkeyedRelayoutPrices.find(
        exactRelayoutKey(from, to, termMesh, elementType));
    if (found == unkeyedRelayoutPrices.end())
      return std::nullopt;
    return found->second;
  }
  AtomKey key =
      relayoutAtomKey(from, to, termMesh, elementType,
                      linkClassesOf(query.getMeshParams(), termMesh), options);
  auto found = relayoutPrices.find(key);
  if (found == relayoutPrices.end())
    return std::nullopt;
  return found->second;
}

} // namespace mlir::enzyme::distributed::lns
