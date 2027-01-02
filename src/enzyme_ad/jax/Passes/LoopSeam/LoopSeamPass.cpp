//===- LoopSeamPass.cpp - The LoopSeam passes -----------------------------===//
//===----------------------------------------------------------------------===//
//
// For each recovered loop, the pass builds, checks and costs candidate plans,
// selects a legal one (selectPlan) and rewrites the loop under a run-time
// guard. The source loop runs instead when the trip count is invalid, the
// byte ranges overlap, or the device memory cannot be allocated.
//
//===----------------------------------------------------------------------===//

#include "src/enzyme_ad/jax/Passes/LoopSeam/LoopSeam.h"
#include "src/enzyme_ad/jax/Passes/LoopSeam/LoopSeamEmit.h"

#include "mlir/Dialect/Affine/Analysis/LoopAnalysis.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Async/IR/Async.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include "src/enzyme_ad/jax/Dialect/Dialect.h"
#include "src/enzyme_ad/jax/Passes/Passes.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MathExtras.h"

#include <chrono>
#include <limits>

namespace mlir {
namespace enzyme {
#define GEN_PASS_DEF_TESTLOOPSEAMANALYSISPASS
#define GEN_PASS_DEF_LOOPSEAMPASS
#include "src/enzyme_ad/jax/Passes/Passes.h.inc"
} // namespace enzyme
} // namespace mlir

using namespace mlir;
using namespace mlir::enzyme;
using namespace mlir::enzyme::loopseam;

//===----------------------------------------------------------------------===//
// Candidates and plans
//===----------------------------------------------------------------------===//

std::string mlir::enzyme::loopseam::Candidate::describe() const {
  std::string s;
  llvm::raw_string_ostream os(s);
  switch (iota) {
  case Construction::G:
    if (speculative) {
      os << "G whole domain in speculative bands of " << horizon;
      if (protocol == Protocol::Graph)
        os << ", graph";
    } else if (slabRows == 0)
      os << "G whole domain (the original)";
    else
      os << "G slabs of " << slabRows << " rows";
    break;
  case Construction::L2:
    os << "L2 slabs of " << slabRows << " rows, band " << band
       << ", backpressure " << backpressure << ", "
       << (protocol == Protocol::Graph ? "graph" : "stream");
    if (protocol == Protocol::Graph && !slabOrder)
      os << " without slab order";
    if (speculative)
      os << ", in speculative bands of " << horizon;
    break;
  case Construction::R:
    os << "R k=" << k << " tile ";
    llvm::interleave(tile, os, "x");
    os << " threads " << threads;
    break;
  case Construction::RL2:
    os << "RL2 R k=" << k << " tile ";
    llvm::interleave(tile, os, "x");
    os << " threads " << threads << " in L2 slabs of " << slabRows
       << " rows, band " << band << " band kernels, backpressure "
       << backpressure << ", "
       << (protocol == Protocol::Graph ? "graph" : "stream");
    if (protocol == Protocol::Graph && !slabOrder)
      os << " without slab order";
    break;
  }
  return s;
}

std::string mlir::enzyme::loopseam::Candidate::options() const {
  std::string s;
  llvm::raw_string_ostream os(s);
  auto blocks = [&]() {
    os << " k=" << k << " tile=";
    llvm::interleave(tile, os, ",");
    os << " threads=" << threads;
  };
  auto order = [&]() {
    os << " slab-rows=" << slabRows << " band=" << band;
    if (protocol == Protocol::Graph)
      os << " backpressure=" << (backpressure ? backpressure : -1)
         << " protocol=graph slab-order=" << (slabOrder ? 1 : 0);
    else
      os << " protocol=stream";
  };
  switch (iota) {
  case Construction::G:
    if (speculative) {
      os << "construction=G horizon=" << horizon;
      if (protocol == Protocol::Graph)
        os << " protocol=graph";
    } else if (slabRows == 0)
      os << "construction=none";
    else
      os << "construction=G slab-rows=" << slabRows;
    break;
  case Construction::L2:
    os << "construction=L2";
    order();
    if (speculative)
      os << " horizon=" << horizon;
    break;
  case Construction::R:
    os << "construction=R";
    blocks();
    break;
  case Construction::RL2:
    os << "construction=RL2";
    blocks();
    order();
    break;
  }
  return s;
}

std::string mlir::enzyme::loopseam::Plan::options() const {
  std::string s = sigma.options();
  const SpeculationPlan *sp = speculation();
  if (sp && ((arrangement.skewed && arrangement.protocol == Protocol::Graph) ||
             sp->wholeGraph))
    s += " capture-after=" + std::to_string(sp->captureAfter);
  if (sp && sp->plainOverSlabs)
    s += " plain-bands=slabs";
  return s;
}

/// Return the first out-of-range option, or an empty string on success.
static std::string checkOptions(const Options &o) {
  // Cap enumeration inputs before building plans.
  const int64_t most = int64_t(1) << 20;
  auto range = [&](StringRef name, int64_t v, int64_t lo,
                   int64_t hi) -> std::string {
    if (v >= lo && v <= hi)
      return "";
    return (name + " must be between " + Twine(lo) + " and " + Twine(hi) +
            ", not " + Twine(v))
        .str();
  };
  std::string why;
  auto check = [&](std::string w) {
    if (why.empty())
      why = std::move(w);
  };
  check(range("slab-rows", o.slabRows, 0, INT32_MAX));
  check(range("band", o.band, 0, most));
  check(range("backpressure", o.backpressure, -1, INT32_MAX));
  check(range("slab-order", o.slabOrder, -1, 1));
  check(range("k", o.depth, 0, most));
  check(range("threads", o.threads, 0, most));
  for (int64_t v : o.tile)
    check(range("every tile extent", v, 1, most));
  check(range("horizon", o.horizon, 0, most));
  check(range("l2-bytes", o.l2Bytes, 0, INT64_MAX));
  check(range("max-shared-bytes", o.maxSharedBytes, 0, INT64_MAX));
  check(range("flat-block-threads", o.flatBlockThreads, 0, most));
  check(range("capture-after", o.captureAfter, -1, INT64_MAX));
  if (!llvm::is_contained({"auto", "whole", "slabs"}, o.plainBands))
    check("plain-bands must be auto, whole or slabs, not " + o.plainBands);
  return why;
}

/// Sets a speculative plan's captureAfter and plainOverSlabs from the options.
static void applyCaptureOption(Plan &plan, const Options &o) {
  if (auto *sp = std::get_if<SpeculationPlan>(&plan.control)) {
    if (o.captureAfter >= 0)
      sp->captureAfter = o.captureAfter;
    const LaunchPlan &p = plan.arrangement;
    sp->plainOverSlabs =
        o.plainBands == "slabs" && p.skewed && p.protocol == Protocol::Graph;
  }
}

//===----------------------------------------------------------------------===//
// Shared facts
//===----------------------------------------------------------------------===//

/// Candidate slab sizes in rows.
static SmallVector<int64_t> slabSizesFor(const LoopInfo &L, const Options &o) {
  SmallVector<int64_t> slabSizes;
  if (o.slabRows > 0) {
    slabSizes.push_back(o.slabRows);
    return slabSizes;
  }
  const Kernel &k0 = L.kernels[0];
  int64_t rows = k0.extents[0];
  int64_t reach = 0;
  for (const Dependence &d : L.deps)
    reach = std::max({reach, std::abs(d.minOuter), std::abs(d.maxOuter)});
  auto consider = [&](int64_t rowsPerSlab) {
    if (rowsPerSlab >= reach && rowsPerSlab >= 8 && rowsPerSlab <= rows / 2)
      slabSizes.push_back(rowsPerSlab);
  };
  if (k0.planeRows > 0)
    for (int64_t planes = 1; planes <= 8; ++planes)
      consider(planes * k0.planeRows);
  else
    for (int64_t rowsPerSlab = 8; rowsPerSlab <= rows / 2; rowsPerSlab *= 2)
      consider(rowsPerSlab);
  return slabSizes;
}

SmallVector<Candidate, 0>
mlir::enzyme::loopseam::enumerateCandidates(const LoopInfo &L, const Target &t,
                                            const Options &o) {
  SmallVector<Candidate, 0> out;
  auto add = [&](Candidate c) { out.push_back(c); };
  auto chooseOrder = [&](Candidate &c, const LoopInfo &view) {
    if (c.protocol == Protocol::Graph)
      c.slabOrder =
          o.slabOrder >= 0 ? o.slabOrder == 1 : keepsSlabOrder(view, t, c);
  };

  Candidate original;
  add(original);
  if (!L.supported())
    return out;

  if (L.guarded) {
    if (!o.speculate)
      return out;
    if (o.construction == "auto" || o.construction == "G") {
      SmallVector<int64_t> horizons = o.horizon > 0
                                          ? SmallVector<int64_t>{o.horizon}
                                          : SmallVector<int64_t>{4, 8, 16, 32};
      SmallVector<Protocol> protocols;
      if (o.protocol != "graph")
        protocols.push_back(Protocol::Stream);
      if (o.protocol != "stream" && t.graphs)
        protocols.push_back(Protocol::Graph);
      for (Protocol p : protocols)
        for (int64_t h : horizons) {
          Candidate c;
          c.speculative = true;
          c.horizon = h;
          c.protocol = p;
          c.unboundedAsked = p == Protocol::Graph && o.protocol == "graph";
          add(c);
        }
    }
    // A speculative band is one skewed band in graphs, one or more on streams.
    if (o.construction == "auto" || o.construction == "L2") {
      LoopInfo view = slabView(L);
      SmallVector<int64_t> bands = o.band > 0
                                       ? SmallVector<int64_t>{o.band}
                                       : SmallVector<int64_t>{2, 4, 8, 16};
      SmallVector<Protocol> protocols;
      if (o.protocol != "graph")
        protocols.push_back(Protocol::Stream);
      if (o.protocol != "stream" && t.graphs)
        protocols.push_back(Protocol::Graph);
      for (int64_t rowsPerSlab : slabSizesFor(view, o))
        for (int64_t band : bands)
          for (Protocol p : protocols) {
            SmallVector<int64_t> pressures = {0};
            if (p == Protocol::Graph)
              pressures = o.backpressure != 0
                              ? SmallVector<int64_t>{std::max<int64_t>(
                                    0, o.backpressure)}
                              : SmallVector<int64_t>{0, 2, 3, 4};
            SmallVector<int64_t> horizons;
            if (o.horizon > 0)
              horizons.push_back(o.horizon);
            else if (p == Protocol::Graph)
              horizons.push_back(band);
            else
              for (int64_t times : {1, 2, 4, 8})
                if (band * times >= 4 && band * times <= 64)
                  horizons.push_back(band * times);
            for (int64_t w : pressures)
              for (int64_t h : horizons) {
                Candidate c;
                c.iota = Construction::L2;
                c.speculative = true;
                c.horizon = h;
                c.slabRows = rowsPerSlab;
                c.band = band;
                c.protocol = p;
                c.backpressure = w;
                c.unboundedAsked = o.backpressure < 0;
                chooseOrder(c, view);
                add(c);
              }
          }
    }
    return out;
  }

  auto wants = [&](StringRef name) {
    return o.construction == "auto" || o.construction == name;
  };
  const Kernel &k0 = L.kernels[0];
  SmallVector<int64_t> slabSizes = slabSizesFor(L, o);

  if (wants("G") && o.construction == "G")
    for (int64_t rowsPerSlab : slabSizes) {
      Candidate c;
      c.iota = Construction::G;
      c.slabRows = rowsPerSlab;
      add(c);
    }

  if (wants("L2")) {
    SmallVector<int64_t> bands = o.band > 0
                                     ? SmallVector<int64_t>{o.band}
                                     : SmallVector<int64_t>{2, 4, 6, 8, 12};
    SmallVector<Protocol> protocols;
    if (o.protocol != "graph")
      protocols.push_back(Protocol::Stream);
    if (o.protocol != "stream" && t.graphs)
      protocols.push_back(Protocol::Graph);
    for (int64_t rowsPerSlab : slabSizes)
      for (int64_t band : bands)
        for (Protocol p : protocols) {
          SmallVector<int64_t> pressures;
          if (p == Protocol::Stream)
            pressures = {0};
          else if (o.backpressure != 0)
            pressures = {std::max<int64_t>(0, o.backpressure)};
          else
            pressures = {0, 2, 3, 4};
          for (int64_t w : pressures) {
            Candidate c;
            c.iota = Construction::L2;
            c.slabRows = rowsPerSlab;
            c.band = band;
            c.backpressure = w;
            c.unboundedAsked = o.backpressure < 0;
            c.protocol = p;
            chooseOrder(c, L);
            add(c);
          }
        }
  }

  bool regions = wants("RL2");
  auto addRegions = [&](const Candidate &r) {
    SmallVector<int64_t> slabs;
    if (o.slabRows > 0)
      slabs.push_back(o.slabRows);
    else if (!r.tile.empty()) {
      int64_t layer = r.tile.back() * (k0.planeRows ? k0.planeRows : 1);
      slabs = {layer, 2 * layer};
    }
    SmallVector<int64_t> bands = o.band > 0 ? SmallVector<int64_t>{o.band}
                                            : SmallVector<int64_t>{2, 4, 6, 8};
    SmallVector<Protocol> protocols;
    if (o.protocol != "graph")
      protocols.push_back(Protocol::Stream);
    if (o.protocol != "stream" && t.graphs)
      protocols.push_back(Protocol::Graph);
    for (int64_t rowsPerSlab : slabs)
      for (int64_t band : bands)
        for (Protocol p : protocols) {
          // Serial stream bands default to two band kernels.
          if (p == Protocol::Stream && o.band <= 0 && band != 2)
            continue;
          SmallVector<int64_t> pressures = {0};
          if (p == Protocol::Graph)
            pressures =
                o.backpressure != 0
                    ? SmallVector<int64_t>{std::max<int64_t>(0, o.backpressure)}
                    : SmallVector<int64_t>{0, 2, 3, 4};
          for (int64_t w : pressures) {
            Candidate c = r;
            c.iota = Construction::RL2;
            c.slabRows = rowsPerSlab;
            c.band = band;
            c.protocol = p;
            c.backpressure = w;
            c.unboundedAsked = o.backpressure < 0;
            chooseOrder(c, L);
            add(c);
          }
        }
  };

  if (wants("R") || regions) {
    SmallVector<int64_t> cells = cellExtents(k0);
    SmallVector<SmallVector<int64_t>> tiles;
    if (!o.tile.empty()) {
      tiles.push_back(SmallVector<int64_t>(o.tile.begin(), o.tile.end()));
    } else {
      // Divisors of the innermost extent in [16, 48] avoid partial tiles.
      SmallVector<int64_t> xs = {32, 16};
      if (cells[0] <= 128)
        xs.push_back(cells[0]);
      for (int64_t x = 16; x <= 48; ++x)
        if (cells[0] % x == 0 && !llvm::is_contained(xs, x))
          xs.push_back(x);
      auto addTile = [&](SmallVector<int64_t> tile) {
        if (!llvm::is_contained(tiles, tile))
          tiles.push_back(tile);
      };
      for (int64_t x : xs) {
        SmallVector<int64_t> tile = {std::min(x, cells[0])};
        if (cells.size() == 1) {
          addTile(tile);
          continue;
        }
        for (int64_t y : {4, 6, 8, 2, 3, 5, 7}) {
          SmallVector<int64_t> t2 = tile;
          t2.push_back(std::min<int64_t>(y, cells[1]));
          if (cells.size() == 2) {
            addTile(t2);
            continue;
          }
          for (int64_t z : {2, 4, 1, 3, 5, 6}) {
            SmallVector<int64_t> t3 = t2;
            t3.push_back(std::min<int64_t>(z, cells[2]));
            addTile(t3);
          }
        }
      }
    }
    // With the state in L2, saved launches can outweigh deeper recomputation.
    SmallVector<int64_t> depths = o.depth > 0 ? SmallVector<int64_t>{o.depth}
                                  : stateFitsInL2(L, t)
                                      ? SmallVector<int64_t>{2, 3, 4}
                                      : SmallVector<int64_t>{2};
    // The producer radius in cells, as buildTemporalPlan derives it.
    SmallVector<int64_t> radius(cells.size(), 0);
    for (const ReadSource &s : L.carry.reads)
      if (s.write) {
        SmallVector<int64_t> off = cellOffset(k0, s.offset.offset);
        for (unsigned d = 0; d < radius.size() && d < off.size(); ++d)
          radius[d] = std::max(radius[d], std::abs(off[d]));
      }
    for (auto &tile : tiles)
      for (int64_t depth : depths) {
        Candidate c;
        c.iota = Construction::R;
        c.k = depth;
        c.tile = tile;
        // `first` is the cell count of the halo-expanded first level.
        int64_t core = 1, first = 1;
        for (auto [d, v] : llvm::enumerate(tile)) {
          core *= v;
          first *= v + 2 * (depth - 1) * (d < radius.size() ? radius[d] : 0);
        }
        SmallVector<int64_t> threads;
        if (o.threads > 0) {
          threads.push_back(o.threads);
        } else {
          threads.push_back(
              std::min<int64_t>(llvm::alignTo(core, 32), t.maxThreads));
          int64_t passes = (first + t.maxThreads - 1) / t.maxThreads;
          int64_t even = std::min<int64_t>(
              llvm::alignTo((first + passes - 1) / passes, 32), t.maxThreads);
          if (even > threads.front())
            threads.push_back(even);
        }
        for (int64_t n : threads) {
          c.threads = n;
          if (wants("R"))
            add(c);
          if (regions)
            addRegions(c);
        }
      }
  }
  return out;
}

static Plan buildPlan(const LoopInfo &L, const Candidate &c, const Target &t) {
  Plan plan;
  if (c.speculative)
    plan = buildSpeculationPlan(L, c, t);
  else if (c.iota == Construction::R)
    plan = buildTemporalPlan(L, c, t);
  else if (c.iota == Construction::RL2)
    plan = buildTemporalRegionPlan(L, c, t);
  else
    plan = buildLaunchPlan(L, c, t);
  chooseState(L, plan);
  return plan;
}

SmallVector<Plan, 0> mlir::enzyme::loopseam::planCandidates(const LoopInfo &L,
                                                            const Target &t,
                                                            const Options &o) {
  SmallVector<Plan, 0> plans;
  // Plans with the same realizationKey share one simulation.
  SupplyCache cache;
  SmallVector<Candidate, 0> candidates = enumerateCandidates(L, t, o);
  plans.reserve(candidates.size());
  // A check left with no obligations lends its storage to the next plan.
  CheckResult spare;
  for (const Candidate &c : candidates) {
    Plan plan = buildPlan(L, c, t);
    plan.original = plans.empty();
    applyCaptureOption(plan, o);
    plan.check = std::move(spare);
    checkPlan(L, t, plan, &cache, /*evidence=*/false);
    plan.check.dropDischarged();
    if (plan.legal() && L.supported()) {
      plan.costUs = estimateCost(L, t, plan);
      // captureAfter is priced against plainOverSlabs, so it is set second. The
      // realization and the emitter read both, so a change is checked again.
      if (auto *sp = std::get_if<SpeculationPlan>(&plan.control)) {
        bool overSlabs = sp->plainOverSlabs;
        int64_t after = sp->captureAfter;
        if (o.plainBands == "auto")
          sp->plainOverSlabs = plainBandsOverSlabs(L, t, plan);
        if (o.captureAfter < 0)
          sp->captureAfter = graphCaptureBands(L, t, plan);
        if (sp->plainOverSlabs != overSlabs || sp->captureAfter != after) {
          checkPlan(L, t, plan, &cache, /*evidence=*/false);
          plan.check.dropDischarged();
        }
      }
    }
    if (plan.check.obligations.empty()) {
      spare = std::move(plan.check);
      plan.check = CheckResult();
    }
    plans.push_back(std::move(plan));
  }
  return plans;
}

static double workingSet(const Plan &p) { return p.arrangement.liveBytes; }

/// Among admitted plans within tieBand of the lowest `cost`, the one with the
/// smallest `tie` (working set by default), then the lowest cost. In automatic
/// mode, null unless it beats the source loop by selectMargin.
static const Plan *choose(const Target &t, ArrayRef<Plan> plans,
                          StringRef construction,
                          function_ref<double(const Plan &)> cost,
                          function_ref<bool(const Plan &)> allow = nullptr,
                          function_ref<double(const Plan &)> tie = nullptr) {
  if (!tie)
    tie = workingSet;
  auto admitted = [&](const Plan &p) {
    if (!p.legal() || p.original || (allow && !allow(p)))
      return false;
    const Candidate &c = p.sigma;
    if (c.protocol == Protocol::Graph && c.backpressure == 0 &&
        (c.iota == Construction::L2 || c.iota == Construction::RL2) &&
        !c.unboundedAsked)
      return false;
    if (construction == "G")
      return c.iota == Construction::G && (c.slabRows != 0 || c.speculative);
    if (construction == "L2")
      return c.iota == Construction::L2;
    if (construction == "R")
      return c.iota == Construction::R;
    if (construction == "RL2")
      return c.iota == Construction::RL2;
    return true;
  };
  const Plan *lowest = nullptr;
  for (const Plan &p : plans)
    if (admitted(p) && (!lowest || cost(p) < cost(*lowest)))
      lowest = &p;
  if (!lowest)
    return nullptr;
  const Plan *best = lowest;
  for (const Plan &p : plans)
    if (admitted(p) && cost(p) <= (1 + t.tieBand) * cost(*lowest) &&
        (tie(p) < tie(*best) ||
         (tie(p) == tie(*best) && cost(p) < cost(*best))))
      best = &p;
  if (construction == "auto" &&
      cost(*best) > (1 - t.selectMargin) * cost(plans.front()))
    return nullptr;
  return best;
}

/// The constant logical iteration count, an upper bound for a guarded loop.
static std::optional<int64_t> constantIterations(const LoopInfo &L) {
  std::optional<int64_t> H;
  if (L.form == LoopForm::DoWhile) {
    if (L.tripCount)
      H = getConstantIntValue(L.tripCount);
  } else if (auto sf = dyn_cast<scf::ForOp>(L.loop)) {
    std::optional<int64_t> lb = getConstantIntValue(sf.getLowerBound());
    std::optional<int64_t> ub = getConstantIntValue(sf.getUpperBound());
    if (lb && ub && *lb < *ub && (*lb >= 0 || !sf.getUnsignedCmp()))
      H = *ub - *lb;
  } else if (auto af = dyn_cast<affine::AffineForOp>(L.loop)) {
    if (std::optional<uint64_t> n = affine::getConstantTripCount(af))
      if (*n <= (uint64_t(1) << 40))
        H = (int64_t)*n;
  }
  if (!H || *H <= 0 || *H > (int64_t(1) << 40))
    return std::nullopt;
  return *H * L.unroll;
}

namespace {
struct Selection {
  const Plan *plan = nullptr;
  std::optional<RunTimeChoice> choice;
  std::optional<int64_t> iterations; // when known at compile time
  /// For speculation, `firstWin` is the first sampled run length at which a
  /// plan beats the source loop (0 if none), `lastRun` the largest sample, and
  /// `worstLoss` the pick's largest slowdown relative to each sample's best.
  int64_t firstWin = 0, lastRun = 0;
  bool lastIsTripCount = false;
  double worstLoss = 0;
};
} // namespace

/// Picks the speculative plan with the smallest worstLoss over the samples
/// from firstWin on, or all if none wins and a construction was requested.
static Selection selectSpeculation(const LoopInfo &L, const Target &t,
                                   ArrayRef<Plan> plans,
                                   StringRef construction) {
  Selection s;
  if (construction != "auto" && construction != "G" && construction != "L2")
    return s;
  const Plan &original = plans.front();
  auto taken = [&](const Plan &p) {
    if (!p.legal() || p.original || !p.sigma.speculative)
      return false;
    if (construction == "G" && p.sigma.iota != Construction::G)
      return false;
    if (construction == "L2" && p.sigma.iota != Construction::L2)
      return false;
    return p.sigma.iota == Construction::G ||
           p.sigma.protocol != Protocol::Graph || p.sigma.backpressure != 0 ||
           p.sigma.unboundedAsked;
  };
  // The estimates do not rank a whole-domain graph against bands over slabs.
  bool slabsCompete = llvm::any_of(plans, [&](const Plan &p) {
    return taken(p) && p.sigma.iota == Construction::L2;
  });
  SmallVector<std::pair<const Plan *, RunCost>> bands;
  for (const Plan &p : plans) {
    if (!taken(p))
      continue;
    if (p.sigma.iota == Construction::G &&
        p.sigma.protocol == Protocol::Graph && !p.sigma.unboundedAsked &&
        slabsCompete)
      continue;
    bands.push_back({&p, estimateRun(L, t, p, original)});
  }
  if (bands.empty())
    return s;
  RunCost source = estimateRun(L, t, original, original);
  std::optional<int64_t> tripCount = constantIterations(L);
  s.lastRun = tripCount ? *tripCount : int64_t(1) << 20;
  s.lastIsTripCount = tripCount.has_value();
  SmallVector<int64_t> runs;
  for (int64_t T = 1; T < s.lastRun; T = std::max(T + 1, T + T / 50))
    runs.push_back(T);
  runs.push_back(s.lastRun);
  auto best = [&](int64_t T) {
    double b = std::numeric_limits<double>::infinity();
    for (const auto &band : bands)
      b = std::min(b, band.second.at(T));
    return b;
  };
  ArrayRef<int64_t> considered = runs;
  const int64_t *win = llvm::find_if(
      considered, [&](int64_t T) { return best(T) < source.at(T); });
  if (win == considered.end()) {
    if (construction == "auto")
      return s;
  } else {
    s.firstWin = *win;
    considered = considered.drop_front(win - considered.begin());
  }
  const std::pair<const Plan *, RunCost> *pick = nullptr;
  for (const auto &band : bands) {
    double loss = 0;
    for (int64_t T : considered)
      loss = std::max(loss, band.second.at(T) / best(T) - 1);
    if (!pick || loss < s.worstLoss - 1e-9 ||
        (loss <= s.worstLoss + 1e-9 &&
         band.second.fixedUs < pick->second.fixedUs)) {
      pick = &band;
      s.worstLoss = loss;
    }
  }
  if (construction == "auto" &&
      pick->second.at(s.lastRun) > (1 - t.selectMargin) * source.at(s.lastRun))
    return s;
  s.plan = pick->first;
  return s;
}

/// Automatic mode ranks by whole-run cost if the trip count is a constant,
/// else per iteration. A plan with one-time costs must beat the best plan
/// without them by selectMargin. With an unknown count, the run-time choice
/// compares whole-run estimates with that plan or the source loop.
static Selection selectPlan(const LoopInfo &L, const Target &t,
                            ArrayRef<Plan> plans, StringRef construction) {
  if (L.guarded)
    return selectSpeculation(L, t, plans, construction);
  Selection s;
  auto perIteration = [](const Plan &p) { return p.costUs; };
  if (construction != "auto") {
    s.plan = choose(t, plans, construction, perIteration);
    return s;
  }
  const Plan &original = plans.front();
  auto run = [&](const Plan &p) { return estimateRun(L, t, p, original); };
  if (!L.guarded)
    s.iterations = constantIterations(L);
  if (s.iterations) {
    int64_t T = *s.iterations;
    auto atT = [&](const Plan &p) { return run(p).at(T); };
    s.plan = choose(t, plans, construction, atT);
    if (s.plan && run(*s.plan).hasOneTimeCost())
      if (const Plan *other =
              choose(t, plans, construction, atT,
                     [&](const Plan &p) { return !run(p).hasOneTimeCost(); }))
        if (s.plan->costUs > (1 - t.selectMargin) * other->costUs ||
            atT(*s.plan) > (1 - t.selectMargin) * atT(*other))
          s.plan = other;
    return s;
  }
  s.plan =
      choose(t, plans, construction, perIteration, nullptr, [&](const Plan &p) {
        RunCost r = run(p);
        return r.fixedUs + r.setupUs;
      });
  if (!s.plan)
    return s;
  RunCost planRun = run(*s.plan);
  if (!planRun.hasOneTimeCost())
    return s;
  const Plan *other =
      choose(t, plans, construction, perIteration,
             [&](const Plan &p) { return !run(p).hasOneTimeCost(); });
  if (!other)
    other = &original;
  if (!other->original &&
      s.plan->costUs > (1 - t.selectMargin) * other->costUs) {
    s.plan = other;
    return s;
  }
  s.choice = RunTimeChoice{other, planRun, run(*other)};
  return s;
}

static std::string describeChoice(const RunTimeChoice &c) {
  // Between firstWin and lastLoss, the iterations outside full bands decide.
  const int64_t limit = int64_t(1) << 20;
  int64_t firstWin = 0, lastLoss = 0;
  for (int64_t T = 1; T <= limit; ++T) {
    if (c.planRun.at(T) < c.otherRun.at(T)) {
      if (!firstWin)
        firstWin = T;
    } else {
      lastLoss = T;
    }
  }
  std::string s;
  llvm::raw_string_ostream os(s);
  os << (c.other->original ? "the original" : c.other->describe())
     << " when its estimated run is shorter";
  if (lastLoss == limit)
    os << " (no break-even up to T = 2^20)";
  else if (firstWin == lastLoss + 1)
    os << " (the chosen plan from T = " << firstWin << " on)";
  else
    os << " (the chosen plan first at T = " << firstWin << ", at every T from "
       << lastLoss + 1 << " on)";
  return s;
}

//===----------------------------------------------------------------------===//
// Replacement
//===----------------------------------------------------------------------===//

LoopEmitter::LoopEmitter(LoopInfo &L)
    : L(L), ctx(L.loop->getContext()), loc(L.loop->getLoc()) {
  P[0] = L.bases[L.state[0]];
  P[1] = L.bases[L.state[1]];
  body = L.form == LoopForm::DoWhile ? &cast<scf::WhileOp>(L.loop).getBefore()
                                     : &L.loop->getRegion(0);
}

void LoopEmitter::prepare(OpBuilder &b) {
  Arith a{b, loc};
  Value lb, ub;
  auto less = arith::CmpIPredicate::slt;
  if (L.form == LoopForm::DoWhile) {
    // Rematerialize the constant trip count defined inside the source loop.
    tripCount = L.tripCount;
    if (L.loop->isAncestor(tripCount.getParentRegion()->getParentOp()))
      tripCount = b.clone(*tripCount.getDefiningOp())->getResult(0);
    H = tripCount;
    if (!tripCount.getType().isIndex())
      H = arith::IndexCastUIOp::create(b, loc, b.getIndexType(), tripCount);
  } else if (auto sf = dyn_cast<scf::ForOp>(L.loop)) {
    lb = sf.getLowerBound();
    ub = sf.getUpperBound();
    if (sf.getUnsignedCmp())
      less = arith::CmpIPredicate::ult;
  } else {
    auto af = cast<affine::AffineForOp>(L.loop);
    lb = affine::AffineApplyOp::create(b, loc, af.getLowerBoundMap(),
                                       af.getLowerBoundOperands());
    ub = affine::AffineApplyOp::create(b, loc, af.getUpperBoundMap(),
                                       af.getUpperBoundOperands());
  }
  if (lb)
    H = a.sub(ub, lb);
  countValid = a.cmp(arith::CmpIPredicate::sgt, H, a.idx(0));
  if (lb)
    countValid = a.andi(a.cmp(less, lb, ub), countValid);
  if (tripCount && !tripCount.getType().isIndex()) {
    Value roundTrip =
        arith::IndexCastUIOp::create(b, loc, tripCount.getType(), H);
    countValid = a.andi(countValid,
                        a.cmp(arith::CmpIPredicate::eq, tripCount, roundTrip));
  }
  T = H;
  if (L.unroll > 1) {
    Value unroll = a.idx(L.unroll);
    T = a.mul(H, unroll);
    Value recovered = arith::DivUIOp::create(b, loc, T, unroll);
    countValid =
        a.allOf({countValid, a.cmp(arith::CmpIPredicate::sgt, T, a.idx(0)),
                 a.cmp(arith::CmpIPredicate::eq, recovered, H)});
  }
}

Value LoopEmitter::buildGuard(OpBuilder &b) {
  Arith a{b, loc};
  Value guard = countValid;
  if (L.disjointProven)
    return guard;
  note("byte ranges checked at run time");
  SmallVector<bool> written(L.bases.size(), false);
  for (unsigned s : L.state)
    written[s] = true;
  for (const Kernel &k : L.kernels)
    for (const Access &acc : k.accesses)
      if (acc.write)
        written[acc.base] = true;
  Type i64 = b.getI64Type();
  auto addr = [&](unsigned base, int64_t off) -> Value {
    Value p = LLVM::PtrToIntOp::create(b, loc, i64, L.bases[base]);
    return arith::AddIOp::create(b, loc, p,
                                 arith::ConstantIntOp::create(b, loc, off, 64));
  };
  for (unsigned x = 0; x < L.bases.size(); ++x)
    for (unsigned y = x + 1; y < L.bases.size(); ++y) {
      if (!written[x] && !written[y])
        continue;
      auto [xlo, xhi] = L.byteRange[x];
      auto [ylo, yhi] = L.byteRange[y];
      Value xEnd = addr(x, xhi);
      Value before = a.cmp(arith::CmpIPredicate::ule, xEnd, addr(y, ylo));
      Value yEnd = addr(y, yhi);
      Value after = a.cmp(arith::CmpIPredicate::ule, yEnd, addr(x, xlo));
      guard = a.andi(guard, a.ori(before, after));
    }
  return guard;
}

/// The loop's results as its last iteration's host code computes them, with
/// every error query replaced by one query after the new launches.
FailureOr<SmallVector<Value>> LoopEmitter::exitResults(OpBuilder &b) {
  Arith a{b, loc};
  SmallVector<Value> results;
  bool hasResults = L.loop->getNumResults() > 0;
  if (!hasResults && L.errorQueries.empty())
    return results;
  Value err;
  if (!L.errorQueries.empty()) {
    note("one error query after the launches");
    err = b.clone(*L.errorQueries.front())->getResult(0);
  }

  IRMapping map;
  Block *from = nullptr;
  Operation *terminator = nullptr;
  if (auto w = dyn_cast<scf::WhileOp>(L.loop)) {
    from = &w.getBefore().front();
    Value counter = from->getArgument(0);
    Value tc = tripCount;
    Value one =
        tc.getType().isIndex()
            ? a.idx(1)
            : arith::ConstantIntOp::create(b, loc, tc.getType(), 1).getResult();
    Value last = a.sub(tc, one);
    map.map(counter, last);
  } else {
    from = &L.loop->getRegion(0).front();
    Value iv = from->getArgument(0);
    Value lb;
    if (auto sf = dyn_cast<scf::ForOp>(L.loop)) {
      lb = sf.getLowerBound();
    } else {
      auto af = cast<affine::AffineForOp>(L.loop);
      lb = affine::AffineApplyOp::create(b, loc, af.getLowerBoundMap(),
                                         af.getLowerBoundOperands());
    }
    Value lastHost = a.sub(H, a.idx(1));
    map.map(iv, a.add(lb, lastHost));
    if (L.stateArg[0]) {
      map.map(from->getArgument(1 + *L.stateArg[0]), bufAt(b, lastHost));
      map.map(from->getArgument(1 + *L.stateArg[1]),
              bufAt(b, a.add(lastHost, a.idx(1))));
    }
  }
  terminator = from->getTerminator();
  auto isQuery = [&](Operation *op) {
    auto call = dyn_cast<LLVM::CallOp>(op);
    return call && llvm::any_of(L.errorQueries, [&](Operation *q) {
             return cast<LLVM::CallOp>(q).getCallee() == call.getCallee();
           });
  };
  SmallVector<Operation *> clones;
  for (Operation &op : from->without_terminator()) {
    if (isa<enzymexla::GPUWrapperOp>(op)) {
      if (!op.use_empty())
        return failure();
      continue;
    }
    if (isQuery(&op)) {
      map.map(op.getResult(0), err);
      continue;
    }
    clones.push_back(b.clone(op, map));
  }
  SmallVector<Operation *> launches, queries;
  for (Operation *op : clones)
    op->walk([&](Operation *inner) {
      if (isa<enzymexla::GPUWrapperOp>(inner))
        launches.push_back(inner);
      else if (isQuery(inner))
        queries.push_back(inner);
    });
  for (Operation *q : queries) {
    q->getResult(0).replaceAllUsesWith(err);
    q->erase();
  }
  for (Operation *l : launches) {
    if (!l->use_empty())
      return failure();
    l->erase();
  }
  // Drop the copy already emitted by the plan's carry readback.
  if (const auto &readback = L.carry.readback)
    if (Operation *copy = map.lookupOrNull(readback->op))
      copy->erase();
  // Drop host output, which emitAndReplace runs again after the launches.
  for (Operation *o : L.hostOutputs)
    if (Operation *c = map.lookupOrNull(o)) {
      if (!c->use_empty())
        return failure();
      c->erase();
    }
  ValueRange yielded;
  if (auto cond = dyn_cast<scf::ConditionOp>(terminator))
    yielded = cond.getArgs();
  else
    yielded = terminator->getOperands();
  if (hasResults)
    for (Value v : yielded)
      results.push_back(map.lookupOrDefault(v));
  return results;
}

/// Fold through arith and affine.apply producers to a constant, or return null.
static Attribute constantOf(Value v, unsigned depth = 0) {
  Attribute attr;
  if (matchPattern(v, m_Constant(&attr)))
    return attr;
  Operation *op = v.getDefiningOp();
  if (!op || depth > 32 ||
      (op->getName().getDialectNamespace() != "arith" &&
       !isa<affine::AffineApplyOp>(op)))
    return {};
  SmallVector<Attribute> operands;
  for (Value o : op->getOperands()) {
    operands.push_back(constantOf(o, depth + 1));
    if (!operands.back())
      return {};
  }
  SmallVector<OpFoldResult> folded;
  if (failed(op->fold(operands, folded)) ||
      folded.size() != op->getNumResults())
    return {};
  OpFoldResult r = folded[cast<OpResult>(v).getResultNumber()];
  if (auto a = dyn_cast<Attribute>(r))
    return a;
  return constantOf(cast<Value>(r), depth + 1);
}

static bool runsNever(scf::ForOp op) {
  auto lb = dyn_cast_or_null<IntegerAttr>(constantOf(op.getLowerBound()));
  auto ub = dyn_cast_or_null<IntegerAttr>(constantOf(op.getUpperBound()));
  if (!lb || !ub)
    return false;
  return op.getUnsignedCmp() ? ub.getValue().ule(lb.getValue())
                             : ub.getValue().sle(lb.getValue());
}

/// Folds constant host branches and erases zero-trip host loops, outside GPU
/// wrappers, so dead launches leave no module without serialization targets.
static void dropDeadBranches(Block &block) {
  for (Operation &op : llvm::make_early_inc_range(block)) {
    if (isa<enzymexla::GPUWrapperOp>(op))
      continue;
    if (auto forOp = dyn_cast<scf::ForOp>(&op); forOp && runsNever(forOp)) {
      for (auto [res, init] :
           llvm::zip(forOp.getResults(), forOp.getInitArgs()))
        res.replaceAllUsesWith(init);
      forOp->erase();
      continue;
    }
    auto ifOp = dyn_cast<scf::IfOp>(&op);
    auto cond =
        ifOp ? dyn_cast_or_null<BoolAttr>(constantOf(ifOp.getCondition()))
             : BoolAttr();
    if (!cond) {
      for (Region &r : op.getRegions())
        for (Block &inner : r)
          dropDeadBranches(inner);
      continue;
    }
    Region &live =
        cond.getValue() ? ifOp.getThenRegion() : ifOp.getElseRegion();
    if (!live.empty()) {
      Block &from = live.front();
      dropDeadBranches(from);
      Operation *yield = from.getTerminator();
      for (auto [res, v] : llvm::zip(ifOp.getResults(), yield->getOperands()))
        res.replaceAllUsesWith(v);
      yield->erase();
      block.getOperations().splice(ifOp->getIterator(), from.getOperations());
    }
    ifOp->erase();
  }
}

/// A whole-domain plan in source order is the source loop, never emitted.
LogicalResult LoopEmitter::emitRun(OpBuilder &b, const Plan &plan) {
  note("control after every iteration");
  if (plan.temporal())
    return emitTemporalSteps(b, plan);
  if (plan.readback)
    return emitObservedSteps(b, plan);
  const LaunchPlan &p = plan.arrangement;
  if (p.slabRows <= 0)
    return failure();
  return emitArrangement(
      b, p, Value(), T,
      [&](OpBuilder &x, unsigned j, Value tIndex, Value slab, Value stream) {
        launchSource(x, p, j, tIndex, slab, stream);
      });
}

Value LoopEmitter::runCost(OpBuilder &b, const RunCost &r) {
  Arith a{b, loc};
  Type f64 = b.getF64Type();
  auto real = [&](Value n) -> Value {
    Value i = arith::IndexCastUIOp::create(b, loc, b.getI64Type(), n);
    return arith::UIToFPOp::create(b, loc, f64, i);
  };
  auto num = [&](double v) -> Value {
    return arith::ConstantOp::create(b, loc, b.getF64FloatAttr(v));
  };
  Value K = a.idx(r.bandIters);
  Value q = arith::DivUIOp::create(b, loc, a.sub(T, a.idx(r.lead)), K);
  Value inBands = a.mul(q, K);
  Value rest = a.sub(T, inBands);
  Value banded = a.cmp(arith::CmpIPredicate::ugt, q, a.idx(0));
  Value fixed = num(r.fixedUs);
  Value setup = num(r.setupUs);
  Value total =
      arith::AddFOp::create(b, loc, fixed, a.select(banded, setup, num(0)));
  Value bandSteps = real(inBands);
  total = arith::AddFOp::create(
      b, loc, total, arith::MulFOp::create(b, loc, bandSteps, num(r.bandUs)));
  Value restSteps = real(rest);
  return arith::AddFOp::create(
      b, loc, total, arith::MulFOp::create(b, loc, restSteps, num(r.restUs)));
}

LogicalResult mlir::enzyme::loopseam::emitAndReplace(
    LoopInfo &L, const Plan &plan, const Target &t, const RunTimeChoice *choice,
    SmallVectorImpl<std::string> *emitted) {
  if (!L.supported() || !plan.legal() || plan.original)
    return failure();
  // A plan changed after its check is not built.
  if (plan.checkedKey != planKey(plan) ||
      (choice && !choice->other->original &&
       choice->other->checkedKey != planKey(*choice->other)))
    return failure();
  auto launchesOnly = [](const Plan &p) { return !p.speculation(); };
  if (choice && (!launchesOnly(plan) ||
                 (!choice->other->original &&
                  (!launchesOnly(*choice->other) || !choice->other->legal()))))
    return failure();
  LoopEmitter e(L);
  Location loc = e.loc;
  // Build before the source loop so a failed rewrite can erase its operations.
  Operation *before = L.loop->getPrevNode();
  auto rollBack = [&]() {
    while (Operation *op = L.loop->getPrevNode()) {
      if (op == before)
        break;
      op->erase();
    }
  };
  OpBuilder b(L.loop);
  e.prepare(b);
  Value guard = e.buildGuard(b);
  if (Value acquired = e.acquire(b, plan, guard)) {
    e.note("device memory taken before the guard");
    guard = arith::AndIOp::create(b, loc, guard, acquired);
  }
  // Against the source loop, planWins is ANDed into the guard, so its value
  // does not matter where T is invalid.
  auto planWins = [&](OpBuilder &x) -> Value {
    return arith::CmpFOp::create(x, loc, arith::CmpFPredicate::OLT,
                                 e.runCost(x, choice->planRun),
                                 e.runCost(x, choice->otherRun));
  };
  if (choice && choice->other->original) {
    e.note("run-time choice against the source loop");
    guard = arith::AndIOp::create(b, loc, guard, planWins(b));
  }
  auto ifOp = scf::IfOp::create(b, loc, L.loop->getResultTypes(), guard,
                                /*withElseRegion=*/true);
  auto atEnd = [](Block *blk) {
    if (!blk->empty() && blk->back().hasTrait<OpTrait::IsTerminator>())
      return OpBuilder(&blk->back());
    return OpBuilder::atBlockEnd(blk);
  };
  OpBuilder tb = atEnd(ifOp.thenBlock());
  auto emitLaunches = [&](OpBuilder &x, const Plan &p) -> LogicalResult {
    if (p.speculation())
      return failure();
    return e.emitRun(x, p);
  };
  FailureOr<SmallVector<Value>> results = failure();
  if (plan.speculation()) {
    results = e.emitSpeculation(tb, plan);
  } else {
    LogicalResult built = failure();
    if (choice && !choice->other->original) {
      e.note("run-time choice between two plans");
      auto pick = scf::IfOp::create(tb, loc, planWins(tb),
                                    /*withElseRegion=*/true);
      OpBuilder pb(pick.thenBlock()->getTerminator());
      OpBuilder ob(pick.elseBlock()->getTerminator());
      if (succeeded(emitLaunches(pb, plan)))
        built = emitLaunches(ob, *choice->other);
    } else {
      built = emitLaunches(tb, plan);
    }
    if (succeeded(built))
      results = e.exitResults(tb);
    if (succeeded(results) && !L.hostOutputs.empty()) {
      e.note("host output run again after the loop");
      Operation *again = tb.clone(*L.loop);
      SmallVector<Operation *> launches;
      again->walk([&](enzymexla::GPUWrapperOp w) { launches.push_back(w); });
      for (Operation *w : launches) {
        if (!w->use_empty()) {
          results = failure();
          break;
        }
        w->erase();
      }
    }
  }
  if (failed(results)) {
    rollBack();
    return failure();
  }
  if (L.loop->getNumResults())
    scf::YieldOp::create(tb, loc, *results);
  dropDeadBranches(*ifOp.thenBlock());

  OpBuilder eb = atEnd(ifOp.elseBlock());
  L.loop->moveBefore(eb.getInsertionBlock(), eb.getInsertionPoint());
  if (L.loop->getNumResults()) {
    OpBuilder yb = OpBuilder::atBlockEnd(ifOp.elseBlock());
    auto yield = scf::YieldOp::create(yb, loc, L.loop->getResults());
    for (auto [from, to] : llvm::zip(L.loop->getResults(), ifOp.getResults()))
      from.replaceAllUsesExcept(to, yield);
  }
  ifOp->setAttr("loop_seam.candidate", b.getStringAttr(plan.describe()));
  if (choice)
    ifOp->setAttr("loop_seam.instead",
                  b.getStringAttr(choice->other->original
                                      ? "the original"
                                      : choice->other->describe()));
  OpBuilder after(ifOp->getBlock(), std::next(ifOp->getIterator()));
  e.release(after);
  if (emitted)
    emitted->assign(e.emitted.begin(), e.emitted.end());
  return success();
}

//===----------------------------------------------------------------------===//
// Passes
//===----------------------------------------------------------------------===//

namespace {

/// Parses loop-seam options written as "key=value ...", for the test pass.
static LogicalResult parseOptions(StringRef text, Options &o,
                                  std::string &error) {
  SmallVector<StringRef> words;
  text.split(words, ' ', -1, /*KeepEmpty=*/false);
  for (StringRef w : words) {
    auto [key, value] = w.split('=');
    auto number = [&](int64_t &v) {
      if (value.getAsInteger(10, v))
        error = ("not a number: " + w).str();
    };
    if (key == "construction")
      o.construction = value.str();
    else if (key == "backend")
      o.backend = value.str();
    else if (key == "protocol")
      o.protocol = value.str();
    else if (key == "slab-rows")
      number(o.slabRows);
    else if (key == "band")
      number(o.band);
    else if (key == "backpressure")
      number(o.backpressure);
    else if (key == "slab-order")
      number(o.slabOrder);
    else if (key == "k")
      number(o.depth);
    else if (key == "threads")
      number(o.threads);
    else if (key == "horizon")
      number(o.horizon);
    else if (key == "l2-bytes")
      number(o.l2Bytes);
    else if (key == "max-shared-bytes")
      number(o.maxSharedBytes);
    else if (key == "flat-block-threads")
      number(o.flatBlockThreads);
    else if (key == "capture-after")
      number(o.captureAfter);
    else if (key == "plain-bands")
      o.plainBands = value.str();
    else if (key == "speculate")
      o.speculate = value != "false" && value != "0";
    else if (key == "tile") {
      SmallVector<StringRef> parts;
      value.split(parts, ',');
      o.tile.clear();
      for (StringRef p : parts) {
        int64_t v;
        if (p.getAsInteger(10, v)) {
          error = ("not a tile: " + w).str();
          break;
        }
        o.tile.push_back(v);
      }
    } else {
      error = ("unknown option: " + w).str();
    }
    if (!error.empty())
      return failure();
  }
  error = checkOptions(o);
  return failure(!error.empty());
}

struct TestLoopSeamAnalysisPass
    : public enzyme::impl::TestLoopSeamAnalysisPassBase<
          TestLoopSeamAnalysisPass> {
  using TestLoopSeamAnalysisPassBase::TestLoopSeamAnalysisPassBase;

  /// Checks and prints the first non-original candidate that `plan` allows.
  void checkOnePlan(const LoopInfo &L) {
    raw_ostream &os = llvm::outs();
    Options o;
    std::string error;
    if (failed(parseOptions(plan, o, error))) {
      os << "  plan: cannot read '" << plan << "': " << error << "\n";
      return;
    }
    Target t = getTarget(L, o);
    SmallVector<Candidate, 0> candidates = enumerateCandidates(L, t, o);
    if (candidates.size() < 2) {
      os << "  plan: no candidate for '" << plan << "'\n";
      return;
    }
    Plan p = buildPlan(L, candidates[1], t);
    applyCaptureOption(p, o);
    os << "  plan: " << p.describe() << "\n";
    if (!nearMiss.empty())
      os << "  near miss " << nearMiss << ": "
         << (applyNearMiss(L, p, nearMiss) ? "applied" : "does not apply")
         << "\n";
    checkPlan(L, t, p);
    if (p.legal()) {
      os << "  verdict: accepted\n";
    } else {
      os << "  verdict: rejected\n";
      for (const Obligation &ob : p.check.obligations)
        if (ob.status == Obligation::Failed)
          os << "  failed " << describeObligation(L, ob) << "\n";
    }
    if (obligations)
      for (const Obligation &ob : p.check.obligations)
        os << "  obligation " << describeObligation(L, ob) << "\n";
    for (int64_t T : steps) {
      printRealization(L, realize(L, p, T), os);
      if (p.speculation())
        printRealization(L, realize(L, p, T, /*exits=*/true), os);
    }
  }

  void runOnOperation() override {
    auto loops = recoverLoops(getOperation());
    for (auto &L : loops) {
      printLoopInfo(*L, llvm::outs());
      if (carries && L->supported())
        printSourceModel(*L, llvm::outs());
      if (!plan.empty() && L->supported())
        checkOnePlan(*L);
      if (!candidates || !L->supported())
        continue;
      Options o;
      Target t = getTarget(*L, o);
      SmallVector<Plan, 0> plans = planCandidates(*L, t, o);
      llvm::outs() << "  candidates on "
                   << (t.name.empty() ? "unknown" : t.name) << ": "
                   << plans.size() << "\n";
      llvm::outs() << "    original: "
                   << llvm::format("%.1f", plans.front().costUs)
                   << " us per logical iteration\n";
      for (Construction kind : {Construction::G, Construction::L2,
                                Construction::R, Construction::RL2}) {
        if (kind == Construction::G && !L->guarded)
          continue;
        const Plan *firstIllegal = nullptr;
        for (const Plan &p : plans)
          if (p.sigma.iota == kind && !p.original && !p.legal()) {
            firstIllegal = &p;
            break;
          }
        StringRef construction = kind == Construction::L2    ? "L2"
                                 : kind == Construction::R   ? "R"
                                 : kind == Construction::RL2 ? "RL2"
                                                             : "G";
        const Plan *best = choose(t, plans, construction,
                                  [](const Plan &p) { return p.costUs; });
        StringRef name =
            kind == Construction::G ? StringRef("speculative") : construction;
        if (best)
          llvm::outs() << "    best " << name << ": " << best->describe()
                       << ", " << llvm::format("%.1f", best->costUs) << " us\n";
        else if (firstIllegal)
          llvm::outs() << "    no legal " << name << ": "
                       << firstIllegal->describe() << ": "
                       << firstIllegal->violations.front() << "\n";
      }
      Selection s = selectPlan(*L, t, plans, "auto");
      if (s.iterations)
        llvm::outs() << "    logical iterations: " << *s.iterations
                     << ", known at compile time\n";
      if (s.plan)
        llvm::outs() << "    chosen: " << s.plan->describe() << "\n";
      else
        llvm::outs() << "    chosen: the original\n";
      if (L->guarded && s.lastRun) {
        std::string upTo = (s.lastIsTripCount ? "the trip count " : "") +
                           std::to_string(s.lastRun) +
                           (s.lastIsTripCount ? "" : " (trip count unknown)");
        if (!s.firstWin)
          llvm::outs() << "    speculation: no band length beats the source "
                          "loop on runs of up to "
                       << upTo << " logical iterations\n";
        if (s.plan) {
          RunCost r = estimateRun(*L, t, *s.plan, plans.front());
          llvm::outs() << "    a stop inside a band: about "
                       << llvm::format("%.0f", r.fixedUs) << " us\n";
          llvm::outs() << "    band length: loses at most "
                       << llvm::format("%.1f", 100 * s.worstLoss)
                       << "% to the best one on runs of "
                       << (s.firstWin ? s.firstWin : 1) << " to " << upTo
                       << " logical iterations\n";
        }
      }
      if (s.choice) {
        const RunCost &r = s.choice->planRun;
        llvm::outs() << "    one-time cost: "
                     << llvm::format("%.0f", r.fixedUs + r.setupUs)
                     << " us; per iteration " << llvm::format("%.1f", r.bandUs)
                     << " us in full bands of " << r.bandIters << ", "
                     << llvm::format("%.1f", r.restUs) << " us outside\n";
        llvm::outs() << "    instead: " << describeChoice(*s.choice) << "\n";
      }
    }
  }
};

struct LoopSeamPass : public enzyme::impl::LoopSeamPassBase<LoopSeamPass> {
  using LoopSeamPassBase::LoopSeamPassBase;

  /// Appends the loop, its carry, its plans and the chosen plan to `report`.
  void writeReport(const LoopInfo &L, const Target &t, ArrayRef<Plan> plans,
                   const Selection &s) {
    std::error_code ec;
    llvm::raw_fd_ostream os(report, ec, llvm::sys::fs::OF_Append);
    if (ec) {
      L.loop->emitWarning() << "loop-seam: cannot write the report to "
                            << report << ": " << ec.message();
      return;
    }
    std::string loop = SymbolTable::getSymbolName(L.func).str() + ":" +
                       std::to_string(L.indexInFunc);
    os << "loop\t" << loop << "\ttarget=" << (t.name.empty() ? "?" : t.name)
       << "\titerations="
       << (s.iterations ? std::to_string(*s.iterations) : "?")
       << "\tguarded=" << (L.guarded ? 1 : 0) << "\n";
    for (unsigned i = 0; i < L.source.events.size(); ++i)
      os << "event\t" << loop << "\t" << describeEvent(L, i) << "\n";
    for (unsigned i = 0; i < L.source.uses.size(); ++i)
      os << "carry\t" << loop << "\t" << describeUse(L, i) << "\n";
    for (const Plan &p : plans) {
      if (!p.legal()) {
        os << "rejected\t" << loop << "\t" << p.options() << "\t";
        llvm::interleave(p.violations, os, " | ");
        os << "\t" << p.describe() << "\n";
        continue;
      }
      const Plan *other = s.choice ? s.choice->other : nullptr;
      StringRef role = &p == s.plan            ? "chosen"
                       : &p == other           ? "instead"
                       : p.original && !s.plan ? "chosen"
                                               : "-";
      RunCost r = estimateRun(L, t, p, plans.front());
      os << "plan\t" << loop << "\t" << role << "\t" << p.options() << "\t"
         << llvm::format("%.4f", p.costUs) << "\t"
         << llvm::format("%.2f", r.fixedUs) << "\t"
         << llvm::format("%.2f", r.setupUs) << "\t" << r.lead << "\t"
         << r.bandIters << "\t" << llvm::format("%.4f", r.bandUs) << "\t"
         << llvm::format("%.4f", r.restUs) << "\t"
         << llvm::format("%.0f", workingSet(p)) << "\t" << p.describe() << "\n";
    }
    if (!s.plan)
      return;
    // Plans keep only failed obligations, so check again for all of them.
    Plan full = *s.plan;
    full.violations.clear();
    checkPlan(L, t, full);
    for (const Obligation &o : full.check.obligations) {
      os << "obligation\t" << loop << "\t" << o.name() << "\t";
      llvm::interleave(o.by, os, ", ");
      os << "\t";
      SmallVector<std::string, 4> basis;
      for (StringRef f : o.facts)
        basis.push_back(f.str());
      for (StringRef g : o.guards)
        basis.push_back(("guard: " + g).str());
      llvm::interleave(basis, os, "; ");
      os << "\t" << o.what << "\n";
    }
    int64_t period = 1;
    if (std::optional<unsigned> u = L.source.firstUse(UseKind::Observe))
      period = L.source.events[L.source.uses[*u].event].period;
    int64_t T = std::max<int64_t>(9, 3 * period + 1);
    std::string text;
    llvm::raw_string_ostream ts(text);
    printRealization(L, realize(L, *s.plan, T), ts);
    for (StringRef line : llvm::split(StringRef(text).rtrim(), '\n'))
      os << "supply\t" << loop << "\t" << line.trim() << "\n";
  }

  void runOnOperation() override {
    Options o;
    o.backend = backend;
    o.construction = construction;
    o.slabRows = slabRows;
    o.band = band;
    o.backpressure = backpressure;
    o.slabOrder = slabOrder;
    o.protocol = protocol;
    o.depth = depth;
    o.tile.assign(tile.begin(), tile.end());
    o.threads = threads;
    o.l2Bytes = l2Bytes;
    o.l2Fraction = l2Fraction;
    o.maxSharedBytes = maxSharedBytes;
    o.speculate = speculate;
    o.horizon = horizon;
    o.flatBlockThreads = flatBlockThreads;
    o.captureAfter = captureAfter;
    o.plainBands = plainBands;
    if (o.construction == "none")
      return;
    if (!llvm::is_contained({"auto", "G", "L2", "R", "RL2"}, o.construction)) {
      getOperation()->emitError()
          << "loop-seam: unknown construction '" << o.construction << "'";
      return signalPassFailure();
    }
    if (o.slabOrder < -1 || o.slabOrder > 1) {
      getOperation()->emitError()
          << "loop-seam: slab-order must be 1, 0 or -1, not " << o.slabOrder;
      return signalPassFailure();
    }
    if (std::string why = checkOptions(o); !why.empty()) {
      getOperation()->emitError() << "loop-seam: " << why;
      return signalPassFailure();
    }

    bool chooses = o.construction != "auto" || o.backend != "rocm";

    // Recover each loop just before its rewrite, which changes later loops'
    // inputs. findLoops runs once, so loops from rewrites are not visited.
    using Clock = std::chrono::steady_clock;
    auto ms = [](Clock::time_point from, Clock::time_point to) {
      return std::chrono::duration<double, std::milli>(to - from).count();
    };
    for (const LoopSite &site : findLoops(getOperation())) {
      auto t0 = Clock::now();
      std::unique_ptr<LoopInfo> L = recoverLoop(site);
      auto t1 = Clock::now();
      std::string loopName = SymbolTable::getSymbolName(L->func).str() + ":" +
                             std::to_string(L->indexInFunc);
      auto reportUntouched = [&](StringRef why) {
        if (report.empty())
          return;
        std::error_code ec;
        llvm::raw_fd_ostream os(report, ec, llvm::sys::fs::OF_Append);
        if (!ec)
          os << "untouched\t" << loopName << "\t" << why << "\n";
      };
      if (!L->supported()) {
        reportUntouched(L->rejections.front());
        if (verbose)
          L->loop->emitRemark()
              << "loop-seam: not transformed: " << L->rejections.front();
        continue;
      }
      if (!chooses) {
        StringRef why = "the automatic choice is calibrated on CUDA GPUs "
                        "only; name a construction";
        reportUntouched(why);
        if (verbose)
          L->loop->emitRemark() << "loop-seam: not transformed: " << why;
        continue;
      }
      Target t = getTarget(*L, o);
      SmallVector<Plan, 0> plans = planCandidates(*L, t, o);
      auto t2 = Clock::now();
      Selection s = selectPlan(*L, t, plans, o.construction);
      auto t3 = Clock::now();
      if (!report.empty())
        writeReport(*L, t, plans, s);
      auto reportBuild = [&](StringRef what, StringRef plan, StringRef detail,
                             Clock::time_point t4) {
        if (report.empty())
          return;
        std::error_code ec;
        llvm::raw_fd_ostream os(report, ec, llvm::sys::fs::OF_Append);
        if (ec)
          return;
        int64_t legal = llvm::count_if(
            plans, [](const Plan &p) { return p.legal() && !p.original; });
        os << what << "\t" << loopName << "\t" << plan << "\t" << detail
           << "\n";
        os << "time\t" << loopName
           << "\trecover_ms=" << llvm::format("%.2f", ms(t0, t1))
           << "\tcandidates=" << plans.size() - 1 << "\tlegal=" << legal
           << "\tplan_ms=" << llvm::format("%.2f", ms(t1, t2))
           << "\tselect_ms=" << llvm::format("%.2f", ms(t2, t3))
           << "\temit_ms=" << llvm::format("%.2f", ms(t3, t4)) << "\n";
      };
      const Plan *chosen = s.plan;
      const RunTimeChoice *choice = s.choice ? &*s.choice : nullptr;
      if (!chosen) {
        reportBuild("built", "the original", "", Clock::now());
        if (verbose) {
          auto diag = L->loop->emitRemark()
                      << "loop-seam: no candidate beats the original";
          for (const Plan &p : plans)
            if (!p.legal()) {
              diag << "; " << p.describe() << ": " << p.violations.front();
              break;
            }
        }
        continue;
      }
      Location loc = L->loop->getLoc();
      std::string what = chosen->describe();
      double cost = chosen->costUs, original = plans.front().costUs;
      std::string instead = choice && verbose ? describeChoice(*choice) : "";
      SmallVector<std::string> emitted;
      if (failed(emitAndReplace(*L, *chosen, t, choice, &emitted))) {
        reportBuild("not-built", what, "the rewrite could not be built",
                    Clock::now());
        emitRemark(loc) << "loop-seam: could not build " << what;
        continue;
      }
      reportBuild("built", what, llvm::join(emitted, ";"), Clock::now());
      if (verbose) {
        auto diag = emitRemark(loc)
                    << "loop-seam: built " << what << " ("
                    << llvm::formatv("{0:F1}", cost).str()
                    << " us per logical iteration, original "
                    << llvm::formatv("{0:F1}", original).str() << ")";
        if (s.iterations)
          diag << " for " << *s.iterations << " logical iterations";
        if (choice)
          diag << "; instead " << instead;
      }
    }
  }
};

} // namespace
