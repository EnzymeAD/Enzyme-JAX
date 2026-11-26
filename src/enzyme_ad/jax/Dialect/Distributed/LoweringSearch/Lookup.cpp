#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Lookup.h"

#include "mlir/Support/DebugStringHelper.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Legality.h"

#include <cmath>

namespace mlir::enzyme::distributed {

namespace {

// The key's kind and roles followed by its mesh digits, on one line.
std::string describeKey(DerivationCache::Access &derivation,
                        const ExploreKey &key) {
  std::string text;
  llvm::raw_string_ostream os(text);
  derivation.expander.key(key.key).print(os);
  if (key.numMeshDigits() != 0) {
    os << " with ";
    llvm::interleave(
        llvm::seq<size_t>(0, key.numMeshDigits()), os,
        [&](size_t digit) {
          os << "digit " << digit << " extent " << key.meshExtents[digit]
             << " in ";
          if (key.in[digit])
            key.in[digit]->print(os);
          else
            os << "none";
          os << " out ";
          if (key.out[digit])
            key.out[digit]->print(os);
          else
            os << "none";
        },
        ", ");
  }
  return text;
}

} // namespace

FailureOr<UnitQuery> unitQuery(DerivationCache::Access &derivation,
                               Operation *op, const TermAssignment &contract,
                               const KernelReading *reading) {
  FailureOr<TypedDescription> described = describe(op);
  if (failed(described))
    return failure();
  InternedKey interned = internKey(derivation, op, described->description);
  [[maybe_unused]] StringAttr kind =
      derivation.expander.key(interned.id).getKind();
  assert(getGrammarRegistry(kind.getContext()).lookup(kind.getValue()) &&
         "a unit's operator is of a grammar kind");
  Opinion opinion = opinionOfUnit(
      op, reading, described->description, interned.axisMap,
      derivation.expander.key(interned.id).getRoles().getAxisExtents());
  FailureOr<ChildExploreKey> read =
      exploreKeyOfContract(op, described->description, interned.id,
                           interned.axisMap, contract, opinion);
  if (failed(read))
    return failure();
  ExploreKey &key = read->key;
  FailureOr<bool> admitted =
      getLegality(op->getContext())
          .admits(derivation, key.key, key.in, key.out, op->getLoc());
  if (failed(admitted))
    return failure();
  std::string contractText =
      mlir::debugString(printTermAssignment(op->getContext(), contract));
  if (!*admitted)
    return op->emitError() << "unit query: no derivation admits the ends of "
                           << describeKey(derivation, key)
                           << " read from the contract " << contractText;

  UnitQuery query{
      std::move(key),         std::move(read->parentDigit), {}, {}, {}, {},
      std::move(contractText)};
  for (size_t digit : query.meshDigitOf)
    query.binding.push_back(contract.mesh.digits[digit].axis);

  // Mesh digits the key leaves out are the batch digits, which split the peeled
  // batch extent across devices.
  int64_t batch = 1;
  for (auto [axis, extent] : llvm::zip_equal(
           interned.axisMap, described->description.axes.getAxisExtents()))
    if (axis.peeled)
      batch *= extent;
  for (auto [index, digit] : llvm::enumerate(contract.mesh.digits))
    if (!llvm::is_contained(query.meshDigitOf, index)) {
      assert(batch % digit.extent == 0 &&
             "the digits that hold the batch divide it");
      batch /= digit.extent;
    }
  query.volume = Volume{batch};
  auto batchDimensions = [&](bool result) {
    SmallVector<bool> peeled;
    for (sdy::DimMappingAttr dimension :
         described->description.axes.getMappings(result)[0].getDimMappings())
      peeled.push_back(
          llvm::all_of(dimension.getFactorIndices(), [&](int64_t factor) {
            return interned.axisMap[factor].peeled;
          }));
    return peeled;
  };
  query.inputBatchDimension = batchDimensions(false);
  query.outputBatchDimension = batchDimensions(true);
  return query;
}

LogicalResult checkUnitQueryDigits(const UnitQuery &query,
                                   const TermAssignment &contract,
                                   Operation *op) {
  const TensorAssignment &input = contract.inputs.front();
  const TensorAssignment &output = contract.outputs.front();
  for (auto [digit, contractDigit] : llvm::enumerate(query.meshDigitOf)) {
    int64_t extent = contract.mesh.digits[contractDigit].extent;
    bool heldIn = input.layout[contractDigit].has_value();
    bool heldOut = output.layout[contractDigit].has_value();
    if (static_cast<int64_t>(query.key.meshExtents[digit]) != extent ||
        query.key.in[digit].has_value() != heldIn ||
        query.key.out[digit].has_value() != heldOut)
      return op->emitError() << "check-unit-prices: key digit " << digit
                             << " does not match contract digit "
                             << contractDigit << " in " << query.contractText;
  }
  auto holdsBatch = [](const std::optional<DigitPlace> &place,
                       ArrayRef<bool> batchDimension) {
    return place && batchDimension[place->dimension];
  };
  for (auto [index, digit] : llvm::enumerate(contract.mesh.digits))
    if (digit.extent != 1 && !llvm::is_contained(query.meshDigitOf, index) &&
        !(holdsBatch(input.layout[index], query.inputBatchDimension) &&
          holdsBatch(output.layout[index], query.outputBatchDimension)))
      return op->emitError()
             << "check-unit-prices: contract digit " << index
             << " is left out of the key but does not hold a batch dimension "
                "at both ends in "
             << query.contractText;
  return success();
}

FailureOr<Lookup> lookup(ExploreCache &cache,
                         DerivationCache::Access &derivation,
                         const UnitQuery &query, Location loc) {
  FailureOr<const ExploreFrontier *> frontier =
      cache.explore(derivation, query.key, loc);
  if (failed(frontier))
    return failure();
  if ((*frontier)->empty())
    return emitError(loc) << "lookup: the frontier of "
                          << describeKey(derivation, query.key)
                          << " is empty, so no plan prices the unit at the "
                          << "contract " << query.contractText;
  const SurrogateTarget &collectives = cache.getTarget().collectives;
  std::optional<Lookup> best;
  for (auto [index, entry] : llvm::enumerate(**frontier)) {
    double price =
        priceSummary(entry.summary, collectives, query.binding, query.volume);
    if (std::isfinite(price) && (!best || price < best->price))
      best = Lookup{price, index};
  }
  if (!best)
    return emitError(loc) << "lookup: no plan of the frontier of "
                          << describeKey(derivation, query.key)
                          << " can be priced at the binding of the contract "
                          << query.contractText;
  return *best;
}

} // namespace mlir::enzyme::distributed
