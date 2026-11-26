#include "src/enzyme_ad/jax/Passes/Distributed/LnsCharges.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/MeshCostMetadata.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsEvents.h"
#include "src/enzyme_ad/jax/Passes/Distributed/PathSolver.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/Support/Debug.h"

#include <cassert>

#define DEBUG_TYPE "charge-store"

namespace mlir::enzyme::distributed::lns {

namespace {

// Whether `comm` pays a launch. CollectiveCost gives a step that moves nothing
// (a local slice, an identity permute) no latency at all, so its shares carry
// no launch.
bool hasLaunch(const CommEvent &comm) { return comm.latency != 0; }

Charge scaled(const Charge &charge, double factor) {
  return {charge.launches * factor, charge.rounds * factor,
          charge.bytes * factor};
}

} // namespace

ChargeStore::ChargeStore(const CostSetup &setup, const Machine &machine,
                         const StoreOptions &options)
    : setup(setup), machine(machine), options(options),
      median(atMedianLink(meshCostParamsFromPhysicalMesh(setup.mesh))),
      roundLatency(medianRoundLatency(machine)) {}

unsigned ChargeStore::meshDigitOf(const FlatPlanUnit &unit,
                                  size_t contractDigit) const {
  const distributed::MeshDigit &digit =
      unit.contract.mesh.digits[contractDigit];
  for (unsigned meshDigit : llvm::seq<unsigned>(machine.digitLevel.size()))
    if (machine.digitLevel[meshDigit] == digit.axis &&
        machine.digitStride[meshDigit] == static_cast<uint64_t>(digit.stride))
      return meshDigit;
  llvm_unreachable("a mask digit is a prime mesh digit of the machine");
}

double ChargeStore::medianSeconds(const Charge &charge, int64_t tile) const {
  return charge.launches * machine.launchLatency +
         shareSeconds(machine, machine.medianLink(),
                      GroupShare{0, charge.rounds, charge.bytes * tile});
}

FailureOr<Witness> ChargeStore::buildWitness(const GuideStore &store,
                                             const FlatPlanUnit &released,
                                             size_t degree, const Layout &lin,
                                             const Layout &lout) {
  double start = processSeconds();
  FlatPlanUnit stand = standIn(released, degree, lin, lout);
  PathPricing &pricing = pricingAt(setup, median, options.relayoutKey);
  // Within the unreplicated tile no mask digit replicates, so a cell's charge
  // doesn't depend on the other cells.
  FailureOr<Priced> priced =
      store.price(stand, pricing, tileBudget(stand, 0), /*level=*/1);
  ++statistics.solves;
  if (failed(priced))
    return failure();
  // The pool's members replicate nothing, and its cheapest ones, placed, are
  // in every mask's own alphabet, so a plan within the unreplicated tile
  // exists.
  assert(priced->plan && "a stand-in has a plan within its tile");
  FailureOr<std::vector<CostCache::UnitEntry::Term>> terms =
      solvedPlanTerms(stand, *priced->plan, pricing, median);
  if (failed(terms))
    return failure();
  [[maybe_unused]] double total = 0;
  for (const CostCache::UnitEntry::Term &term : *terms)
    total += term.latency;
  assert(pricesAgree(total, priced->cost) &&
         "a witness's terms sum to its solved price");

  Witness witness;
  witness.lin = lin;
  witness.lout = lout;
  witness.tile = unreplicatedTile(stand);
  witness.digits.resize(degree);
  // Mask digit g of the stand-in is group g, on its own mesh digit.
  SmallVector<unsigned> binding;
  for (size_t contractDigit : stand.maskDigits)
    binding.push_back(meshDigitOf(stand, contractDigit));
  double kernel = 0;
  for (const CostCache::UnitEntry::Term &term : *terms) {
    if (term.kind == "run") {
      kernel += term.latency;
      continue;
    }
    witness.relayoutSeconds += term.latency;
    assert(term.steps && "summaryTerms prices relayouts with their steps");
    for (auto [chainIndex, step] : llvm::enumerate(*term.steps)) {
      CommEvent comm = commEventOf(machine, step, chainIndex);
      if (!hasLaunch(comm))
        continue;
      // The stand-in's cut mesh digits hold nothing in every run, so a step
      // that moves data should move it on some mask digit. One that doesn't is
      // charged its launch alone.
      SmallVector<GroupShare> shares = groupShares(
          machine, comm, binding, [&](unsigned) { return roundLatency; });
      if (shares.empty()) {
        witness.unsharedLaunches += 1;
        continue;
      }
      for (const GroupShare &share : shares) {
        Charge &charge = witness.digits[share.group];
        charge.launches += 1.0 / shares.size();
        charge.rounds += share.rounds;
        charge.bytes += share.bytes / witness.tile;
      }
    }
  }
  witness.kernelPerTileByte = kernel / witness.tile;
  ++statistics.witnesses;
  statistics.buildSeconds += processSeconds() - start;
  return witness;
}

FailureOr<GuideStore *> ChargeStore::storeOf(const FlatPlanUnit &unit) {
  double start = processSeconds();
  FailureOr<GuideStore *> store = GuideStore::get(unit, setup, options);
  statistics.storeSeconds += processSeconds() - start;
  return store;
}

FailureOr<const Witness *> ChargeStore::baseCaseOf(const GuideStore &store,
                                                   const FlatPlanUnit &released,
                                                   const std::string &shape,
                                                   const Cell &cell) {
  auto found = baseCases.find({shape, cell});
  if (found != baseCases.end())
    return &found->second;
  FailureOr<Witness> witness =
      buildWitness(store, released, /*degree=*/1, {cell.first}, {cell.second});
  if (failed(witness))
    return failure();
  const Witness &kept =
      baseCases.emplace(std::make_pair(shape, cell), std::move(*witness))
          .first->second;
  statistics.baseCases = baseCases.size();
  return &kept;
}

FailureOr<const ChargeStore::DegreeReading *>
ChargeStore::readingOf(const FlatPlanUnit &unit, const FlatPlanUnit &released,
                       const std::string &shape) {
  size_t degree = unit.maskDigits.size();
  auto found = readings.find({shape, degree});
  if (found != readings.end())
    return &found->second;

  [[maybe_unused]] double start = processSeconds();
  [[maybe_unused]] ChargeStats before = statistics;
  FailureOr<GuideStore *> store = storeOf(unit);
  if (failed(store))
    return failure();
  DegreeReading built;
  // Degree 1's seeds are the base cases of their own cells, solved once.
  for (auto &[lin, lout] : familyMasks(released, degree)) {
    if (degree == 1) {
      FailureOr<const Witness *> seed =
          baseCaseOf(**store, released, shape, {lin[0], lout[0]});
      if (failed(seed))
        return failure();
      built.witnesses.push_back(**seed);
      continue;
    }
    FailureOr<Witness> witness =
        buildWitness(**store, released, degree, lin, lout);
    if (failed(witness))
      return failure();
    built.witnesses.push_back(std::move(*witness));
  }

  // The cells' means, field by field.
  Reading &reading = built.reading;
  std::map<Cell, size_t> counts;
  for (const Witness &witness : built.witnesses) {
    reading.kernelPerTileByte += witness.kernelPerTileByte;
    reading.unsharedLaunches += witness.unsharedLaunches;
    for (auto [digit, charge] : llvm::enumerate(witness.digits)) {
      Cell cell{witness.lin[digit], witness.lout[digit]};
      Charge &sum = reading.cells[cell];
      sum.launches += charge.launches;
      sum.rounds += charge.rounds;
      sum.bytes += charge.bytes;
      ++counts[cell];
    }
  }
  double witnesses = built.witnesses.size();
  reading.kernelPerTileByte /= witnesses;
  reading.unsharedLaunches /= witnesses;
  for (auto &[cell, sum] : reading.cells)
    sum = scaled(sum, 1.0 / counts[cell]);

  // F: the witnesses' communication time over their cells' base cases' time,
  // each at the median link and the witness's tile; 1 when the base cases
  // communicate nothing.
  double witnessed = 0, based = 0;
  for (const Witness &witness : built.witnesses)
    for (auto [digit, charge] : llvm::enumerate(witness.digits)) {
      FailureOr<const Witness *> base = baseCaseOf(
          **store, released, shape, {witness.lin[digit], witness.lout[digit]});
      if (failed(base))
        return failure();
      witnessed += medianSeconds(charge, witness.tile);
      based += medianSeconds((*base)->digits.front(), witness.tile);
    }
  reading.factor = based > 0 ? witnessed / based : 1;

  ++statistics.readings;
  LLVM_DEBUG(
      llvm::dbgs() << "charge store: degree " << degree << " read from "
                   << built.witnesses.size() << " witnesses with "
                   << statistics.solves - before.solves << " solves in "
                   << processSeconds() - start << " s, of which guide stores "
                   << statistics.storeSeconds - before.storeSeconds << " s\n");
  return &readings.emplace(std::make_pair(shape, degree), std::move(built))
              .first->second;
}

FailureOr<UnitCharges> ChargeStore::read(const FlatPlanUnit &unit) {
  FlatPlanUnit released = releasedUnit(unit);
  std::string shape = shapeKeyOf(released).text;
  FailureOr<const DegreeReading *> degree = readingOf(unit, released, shape);
  if (failed(degree))
    return failure();
  const Reading &reading = (*degree)->reading;

  int64_t tile = unreplicatedTile(unit);
  // The guide store, looked up once and only when a base case is missing.
  GuideStore *store = nullptr;
  UnitCharges charges;
  charges.kernel = reading.kernelPerTileByte * tile;
  charges.unsharedLaunches = reading.unsharedLaunches;
  for (auto [digit, contractDigit] : llvm::enumerate(unit.maskDigits)) {
    UnitCharges::Digit &entry = charges.digits.emplace_back();
    entry.meshDigit = meshDigitOf(unit, contractDigit);
    entry.cell = {unit.lin[digit], unit.lout[digit]};
    auto witnessed = reading.cells.find(entry.cell);
    if (witnessed != reading.cells.end()) {
      entry.charge = witnessed->second;
    } else {
      if (!store) {
        FailureOr<GuideStore *> got = storeOf(unit);
        if (failed(got))
          return failure();
        store = *got;
      }
      FailureOr<const Witness *> base =
          baseCaseOf(*store, released, shape, entry.cell);
      if (failed(base))
        return failure();
      entry.charge = scaled((*base)->digits.front(), reading.factor);
      entry.base = true;
    }
    entry.charge.bytes *= tile;
  }
  ++statistics.reads;
  return charges;
}

double
ChargeStore::exposed(const UnitCharges &charges,
                     function_ref<Link(unsigned meshDigit)> linkOf) const {
  double launchCount = charges.unsharedLaunches;
  double seconds = 0;
  for (const UnitCharges::Digit &digit : charges.digits) {
    launchCount += digit.charge.launches;
    seconds +=
        shareSeconds(machine, linkOf(digit.meshDigit),
                     GroupShare{0, digit.charge.rounds, digit.charge.bytes});
  }
  return launchCount * machine.launchLatency + seconds;
}

const ChargeStore::DegreeReading *
ChargeStore::degreeReading(const std::string &shape, size_t degree) const {
  auto found = readings.find({shape, degree});
  return found == readings.end() ? nullptr : &found->second;
}

const Witness *ChargeStore::baseCase(const std::string &shape,
                                     const Cell &cell) const {
  auto found = baseCases.find({shape, cell});
  return found == baseCases.end() ? nullptr : &found->second;
}

} // namespace mlir::enzyme::distributed::lns
