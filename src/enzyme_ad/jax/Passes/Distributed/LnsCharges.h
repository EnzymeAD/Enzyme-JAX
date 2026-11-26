#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSCHARGES_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSCHARGES_H

#include "src/enzyme_ad/jax/Dialect/Distributed/FlatPlan.h"
#include "src/enzyme_ad/jax/Passes/Distributed/GuideStore.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMachine.h"

#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

// The charge store: an estimate of a derived operator's price at any mask,
// read from the guide store's plans of a few fixed masks instead of a solve per
// mask.
//
// - A witness is the guide store's level-1 plan of one seed-family mask's
//   stand-in, at the median link on every axis, within the stand-in's
//   unreplicated tile so that no mask digit replicates. Its relayout steps are
//   split over its mask digits with groupShares, each mask digit its own
//   group, into a link-free charge per mask digit; its kernel and its bytes
//   are kept per byte of its tile.
// - A reading of an operator shape at one degree averages its witnesses'
//   charges per cell, a cell being what a mask digit holds at the input and
//   at the output. A cell no witness has takes its base case, the degree-1
//   stand-in of that cell solved the same way, scaled by F: the degree's
//   witnessed communication over its cells' base cases, at the median link.
// - Stand-ins without a plan. A seed whose stand-in has no level-1 plan within
//   its unreplicated tile is not a witness, so its cells take base cases. A
//   base case without one is solved again within doubled budgets, up to the
//   store's `baseDoublings`, and then carries replication; F reads only the
//   base cases solved within their tile. A degree with no witness takes its
//   kernel from its seeds' cells' base cases.
// - Unreadable units. A unit whose cell has no base case even widened, or
//   whose degree has neither a witness nor a base case, has no estimate.
//   Every such answer is kept, as every reading and base case is, since each
//   is a function of its key.
// - A unit is read as its reading's kernel per tile byte times its own tile,
//   and per mask digit its cell's charge with bytes times that tile. Its
//   batch, outside the mask, enters through the tile alone. Its charges are
//   priced at any links by `exposed`.
//
// Known limits: the witnesses replicate nothing, so neither does the
// estimate, and the kernel is linear in the tile whatever runs a mask's plan
// needs.
namespace mlir::enzyme::distributed::lns {

// What one mask digit holds at the input and at the output.
using Cell = std::pair<std::optional<Position>, std::optional<Position>>;

// One mask digit's communication: the collective launches it is charged, its
// rounds and its bytes. In a witness or a reading the bytes are per byte of
// the tile.
struct Charge {
  double launches = 0;
  double rounds = 0;
  double bytes = 0;

  bool operator==(const Charge &other) const {
    return launches == other.launches && rounds == other.rounds &&
           bytes == other.bytes;
  }
};

// The charges of one stand-in's plan.
struct Witness {
  Layout lin, lout;
  // The stand-in's unreplicated tile in bytes, which the per-byte fields
  // divide by.
  int64_t tile = 0;
  double kernelPerTileByte = 0;
  // The budget doublings past the unreplicated tile its plan needed: 0 for
  // every seed, and for a base case solved within its tile.
  int doublings = 0;
  // Per mask digit of the stand-in.
  SmallVector<Charge> digits;
  // Launches of steps that move data on no mask digit.
  double unsharedLaunches = 0;
  // Nanoseconds: its relayout terms at the median link.
  double relayoutSeconds = 0;
};

// The witnesses of one (operator shape, degree) read as one table.
struct Reading {
  // Per witnessed cell, the mean of its witnesses' charges, field by field.
  std::map<Cell, Charge> cells;
  double kernelPerTileByte = 0;
  double unsharedLaunches = 0;
  // F: the witnesses' communication time over that of their cells' base
  // cases, at the median link. It scales the base case of a cell no witness
  // has.
  double factor = 1;
};

// A unit read through the store: link-free, absolute charges.
struct UnitCharges {
  struct Digit {
    // The machine's mesh digit (Machine::digitLevel's index) the mask digit
    // lies on.
    unsigned meshDigit;
    Cell cell;
    // Bytes are absolute: per tile byte times the unit's tile.
    Charge charge;
    // Whether the charge is F times the cell's base case.
    bool base = false;
  };
  // Nanoseconds.
  double kernel = 0;
  // Per mask digit of the unit.
  SmallVector<Digit> digits;
  double unsharedLaunches = 0;
};

struct ChargeStats {
  // Readings built: one per (shape, degree) read.
  size_t readings = 0;
  // Stand-ins solved and charged, seeds and base cases alike, each once.
  size_t witnesses = 0;
  // Seeds whose stand-in has no plan within its tile, and so no witness,
  // counted once per seed.
  size_t seedsWithoutPlan = 0;
  // Cells with a base case, degree 1's seeds included, widened or not.
  size_t baseCases = 0;
  // GuideStore::price calls.
  size_t solves = 0;
  // `read` calls that gave charges.
  size_t reads = 0;
  // `read` calls that found the unit unreadable.
  size_t unreadable = 0;
  // Process seconds solving and charging witnesses, GuideStore::get excluded.
  double buildSeconds = 0;
  // Process seconds in GuideStore::get.
  double storeSeconds = 0;
};

// The witnesses, readings and base cases of every operator shape read on one
// machine, built on first need. A reading or base case whose build fails is
// not kept, so a later read builds it again; one found to have no plan is
// kept as such.
class ChargeStore {
public:
  // `machine` is built from `setup`'s mesh. A base case without a plan within
  // its tile is widened up to `baseDoublings` doublings (the search's
  // unit-budget-doublings); below 0, not at all.
  ChargeStore(const CostSetup &setup, const Machine &machine,
              const StoreOptions &options, int baseDoublings);

  // `unit`'s charges, building its (shape, degree)'s reading and the base
  // cases its unwitnessed cells need. None when the unit is unreadable: an
  // unwitnessed cell has no base case even widened, or its degree has no
  // reading. Fails, with an error at the unit's op, when a guide store's
  // build, a price or a plan's terms do.
  //
  // Takes the context's DerivationCache, so the caller must not hold it.
  FailureOr<std::optional<UnitCharges>> read(const FlatPlanUnit &unit);

  // Nanoseconds `charges` expose: every launch, and each mask digit's rounds
  // and bytes on the link `linkOf` gives its mesh digit (shareSeconds). The
  // kernel is not included.
  double exposed(const UnitCharges &charges,
                 llvm::function_ref<Link(unsigned meshDigit)> linkOf) const;

  // The witnesses and reading of (`shape`'s text, `degree`), when built and
  // readable.
  struct DegreeReading {
    std::vector<Witness> witnesses;
    Reading reading;
  };
  const DegreeReading *degreeReading(const std::string &shape,
                                     size_t degree) const;
  // The base case of `cell` for `shape`'s text, when built with a plan.
  const Witness *baseCase(const std::string &shape, const Cell &cell) const;
  const ChargeStats &stats() const { return statistics; }

private:
  // `unit`'s (shape, degree) reading, `released` its releasedUnit and `shape`
  // its shape key's text; null when the degree has neither a witness nor a
  // base case.
  FailureOr<const DegreeReading *> readingOf(const FlatPlanUnit &unit,
                                             const FlatPlanUnit &released,
                                             const std::string &shape);
  // The base case of `cell`: the degree-1 stand-in of that cell, built on
  // first need from `store` within its tile, else within doubled budgets up
  // to `baseDoublings`. A degree-1 seed is the base case of its own cell when
  // solved within its tile. Null when no budget has a plan.
  FailureOr<const Witness *> baseCaseOf(const GuideStore &store,
                                        const FlatPlanUnit &released,
                                        const std::string &shape,
                                        const Cell &cell);
  // The witness of the mask (lin, lout) of `degree`, from `store`, the guide
  // store of `released`'s shape, within its unreplicated tile times
  // 2^`doublings`; none when its stand-in has no level-1 plan there.
  FailureOr<std::optional<Witness>>
  buildWitness(const GuideStore &store, const FlatPlanUnit &released,
               size_t degree, const Layout &lin, const Layout &lout,
               int doublings);
  // GuideStore::get of `unit`, timed into storeSeconds.
  FailureOr<GuideStore *> storeOf(const FlatPlanUnit &unit);
  // The machine's mesh digit of the contract mesh digit `contractDigit` of
  // `unit`: the one on the same physical axis at the same stride.
  unsigned meshDigitOf(const FlatPlanUnit &unit, size_t contractDigit) const;
  // Nanoseconds `charge` takes on the median link at `tile` bytes.
  double medianSeconds(const Charge &charge, int64_t tile) const;

  CostSetup setup;
  Machine machine;
  StoreOptions options;
  int baseDoublings;
  // The guide store's first link setting: the median link on every axis.
  MeshCostParams median;
  // Its round latency, at which a step's rounds are read.
  double roundLatency;
  std::map<std::pair<std::string, size_t>, DegreeReading> readings;
  std::map<std::pair<std::string, Cell>, Witness> baseCases;
  // The answers that something has no plan.
  std::set<std::pair<std::string, size_t>> unreadableDegrees;
  std::set<std::pair<std::string, Cell>> baseCasesWithoutPlan;
  ChargeStats statistics;
};

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSCHARGES_H
