#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Opinion.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"

namespace mlir::enzyme::distributed {

AxisOpinion opinionOfPrimes(ArrayRef<uint64_t> primes) {
  AxisOpinion runs;
  for (uint64_t prime : primes) {
    if (!runs.empty() && runs.back().prime == prime)
      ++runs.back().count;
    else
      runs.push_back({prime, 1});
  }
  return runs;
}

SmallVector<uint64_t> primesOf(const AxisOpinion &axis) {
  SmallVector<uint64_t> primes;
  for (const PrimeRun &run : axis)
    primes.append(run.count, run.prime);
  return primes;
}

Opinion canonicalOpinion(ArrayRef<int64_t> axisExtents) {
  return llvm::map_to_vector(axisExtents, [](int64_t extent) {
    return opinionOfPrimes(getPrimeFactors(extent));
  });
}

llvm::hash_code hash_value(const Opinion &opinion) {
  llvm::hash_code hash = llvm::hash_value(opinion.size());
  for (const AxisOpinion &axis : opinion) {
    hash = llvm::hash_combine(hash, axis.size());
    for (const PrimeRun &run : axis)
      hash = llvm::hash_combine(hash, run.prime, run.count);
  }
  return hash;
}

void printOpinion(raw_ostream &os, const Opinion &opinion, StringRef indent) {
  for (auto [index, axis] : llvm::enumerate(opinion)) {
    if (index != 0)
      os << "\n";
    os << indent << "opinion axis " << index << ": ";
    if (axis.empty())
      os << "[]";
    for (const PrimeRun &run : axis) {
      os << "[" << run.prime;
      if (run.count != 1)
        os << "^" << run.count;
      os << "]";
    }
  }
}

namespace {

// How a tensor dimension reads one of its operator axes.
struct AxisReading {
  // The axis's primes, major-first.
  SmallVector<uint64_t> primes;
  // Whether some of them come from symbols. The dimension's local remainder is
  // no symbol: nothing imposed an opinion on it, so a piece of it is cut at the
  // axis borders and has canonical primes.
  bool hasSymbols = false;
};

// The primes of the symbols that the slot factors in `slotIndices` cut a
// dimension into, major-first, and the extent of the dimension's local
// remainder, which follows them.
std::pair<SmallVector<uint64_t>, uint64_t>
symbolPrimes(ArrayRef<SlotFactors> slots, DenseI64ArrayAttr slotIndices,
             int64_t size) {
  SmallVector<uint64_t> primes;
  int64_t partitioned = 1;
  for (int64_t slotIndex : slotIndices.asArrayRef())
    for (const SlotFactor &factor : slots[slotIndex]) {
      if (factor.kind == SlotFactor::Kind::Replication)
        continue;
      llvm::append_range(primes, getPrimeFactors(factor.extent));
      partitioned *= factor.extent;
    }
  assert(size % partitioned == 0 &&
         "a dimension is divisible by its partitioning factors");
  return {primes, static_cast<uint64_t>(size / partitioned)};
}

// The reading of each of `axisExtents` (major-first axes of one dimension) from
// the dimension's symbol primes followed by its remainder: an axis takes
// consecutive symbol primes, then the rest of its extent from the remainder.
// Nullopt when an axis border falls inside a symbol's primes.
std::optional<SmallVector<AxisReading>>
readAxes(ArrayRef<uint64_t> primes, uint64_t remainder,
         ArrayRef<int64_t> axisExtents) {
  SmallVector<AxisReading> readings;
  size_t next = 0;
  for (int64_t extent : axisExtents) {
    AxisReading &reading = readings.emplace_back();
    uint64_t product = 1;
    while (product < static_cast<uint64_t>(extent) && next < primes.size()) {
      product *= primes[next];
      reading.primes.push_back(primes[next++]);
      reading.hasSymbols = true;
    }
    if (product > static_cast<uint64_t>(extent) || extent % product != 0)
      return std::nullopt;
    uint64_t piece = extent / product;
    if (remainder % piece != 0)
      return std::nullopt;
    llvm::append_range(reading.primes, getPrimeFactors(piece));
    remainder /= piece;
  }
  if (next != primes.size() || remainder != 1)
    return std::nullopt;
  return readings;
}

} // namespace

Opinion opinionOfUnit(Operation *op, const KernelReading *reading,
                      const GrammarDescription &description,
                      ArrayRef<KeyAxisRef> axisMap,
                      ArrayRef<int64_t> keyExtents) {
  Opinion opinion = canonicalOpinion(keyExtents);
  auto argumentShardings = op->getAttrOfType<IndexedTensorShardingPerValueAttr>(
      "distributed.argument_shardings");
  auto outputShardings = op->getAttrOfType<IndexedTensorShardingPerValueAttr>(
      "distributed.output_shardings");
  if (!reading || !argumentShardings || !outputShardings)
    return opinion;
  ArrayRef<SlotFactors> slots = reading->slots;

  ArrayRef<int64_t> axisExtents = description.axes.getAxisExtents();
  SmallVector<bool> hasSymbols(keyExtents.size(), false);
  for (bool isResult : {false, true}) {
    IndexedTensorShardingPerValueAttr shardings =
        isResult ? outputShardings : argumentShardings;
    TypeRange types = isResult ? TypeRange(op->getResultTypes())
                               : TypeRange(op->getOperandTypes());
    for (auto [mapping, sharding, type] :
         llvm::zip_equal(description.axes.getMappings(isResult),
                         shardings.getShardings(), types)) {
      ArrayRef<int64_t> shape = cast<RankedTensorType>(type).getShape();
      for (auto [dimension, slotIndices, size] :
           llvm::zip_equal(mapping.getDimMappings(),
                           sharding.getDimPartitioningAxes(), shape)) {
        ArrayRef<int64_t> axes = dimension.getFactorIndices();
        SmallVector<int64_t> extents = llvm::map_to_vector(
            axes, [&](int64_t axis) { return axisExtents[axis]; });
        auto [primes, remainder] = symbolPrimes(slots, slotIndices, size);
        std::optional<SmallVector<AxisReading>> readings =
            readAxes(primes, remainder, extents);
        // Propagation's factor merge cuts symbols at every operator axis
        // border, so no symbol straddles two axes.
        assert(readings && "an operator axis border falls inside a symbol");
        for (auto [axis, reading] : llvm::zip_equal(axes, *readings)) {
          KeyAxisRef ref = axisMap[axis];
          if (ref.peeled || !reading.hasSymbols)
            continue;
          AxisOpinion read = opinionOfPrimes(reading.primes);
          // Propagation couples an operator axis across a unit's tensors, so
          // every tensor carrying it reads the same symbols. IR where they
          // differ (e.g. a reshape whose shardings imply different per-device
          // element counts) broke propagation upstream.
          assert((!hasSymbols[ref.index] || opinion[ref.index] == read) &&
                 "an operator axis has different symbols at two of its "
                 "tensors");
          hasSymbols[ref.index] = true;
          opinion[ref.index] = std::move(read);
        }
      }
    }
  }
  return opinion;
}

} // namespace mlir::enzyme::distributed
