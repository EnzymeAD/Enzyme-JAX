//===- CostModel.cpp - LoopSeam cost estimates ----------------------------===//
//===----------------------------------------------------------------------===//
//
// Launch, memory, recomputation and control costs of legal plans, per
// logical iteration and per run. Parameters are calibrated on measured
// schedules.
//
//===----------------------------------------------------------------------===//

#include "src/enzyme_ad/jax/Passes/LoopSeam/LoopSeam.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <vector>

using namespace mlir;
using namespace mlir::enzyme;
using namespace mlir::enzyme::loopseam;

//===----------------------------------------------------------------------===//
// Target
//===----------------------------------------------------------------------===//

Target mlir::enzyme::loopseam::getTarget(const LoopInfo &L, const Options &o) {
  Target t;
  if (!L.kernels.empty())
    if (auto a = L.kernels[0].launch->getAttrOfType<StringAttr>("target_cpu"))
      t.name = a.getValue().str();
  StringRef n = t.name;
  // Multiprocessor resources (CUDA programming guide, compute capabilities).
  t.threadsPerSM = 2048;
  t.sharedBytesPerSM = 164 * 1024;
  t.sharedBytesReservedPerBlock = 1024;
  t.blocksPerSM = 32;
  t.registersPerSM = 64 * 1024;
  t.registerGranule = 8;
  t.bandRegisters = 2;
  t.bandRegistersPerLoad = 3;
  t.bandRegistersPerLevel = 8;
  if (n == "sm_120" || n == "sm_121") {
    t.l2Bytes = 96ll << 20;
    t.sms = 170;
    t.dramBytesPerUs = 1.16e6;
    t.l2BytesPerUs = 4.6e6;
    t.threadsPerSM = 1536;
    t.sharedBytesPerSM = 100 * 1024;
    t.launchGapUs = 1.0;
  } else if (n == "sm_90" || n == "sm_100" || n == "sm_103") {
    t.l2Bytes = 50ll << 20;
    t.sms = 132;
    t.dramBytesPerUs = 2.8e6;
    t.l2BytesPerUs = 6.0e6;
    t.sharedBytesPerSM = 228 * 1024;
  } else if (n == "sm_80" || n == "sm_87") {
    t.l2Bytes = 40ll << 20;
    t.sms = 108;
    t.dramBytesPerUs = 1.4e6;
    t.l2BytesPerUs = 4.0e6;
  } else if (n == "sm_89") {
    t.l2Bytes = 72ll << 20;
    t.sms = 128;
    t.dramBytesPerUs = 0.9e6;
    t.l2BytesPerUs = 3.0e6;
    t.threadsPerSM = 1536;
    t.sharedBytesPerSM = 100 * 1024;
  } else {
    t.l2Bytes = 32ll << 20;
    t.sms = 80;
    t.dramBytesPerUs = 0.8e6;
    t.l2BytesPerUs = 2.0e6;
  }
  t.launchUs = 4.1;
  t.graphNodeUs = 0.21;
  t.dramFewStreamsBytesPerUs = 1.32 * t.dramBytesPerUs;
  t.dramManyStreamsBytesPerUs = 1.25 * t.dramBytesPerUs;
  t.l2BytesPerUs *= 1.48;
  t.dramLatencyUs = 0.33;
  t.l2LatencyUs = 0.037;
  t.blockUs = 0.00048 * 170 / t.sms;
  t.issuePerUs = 11500;
  t.syncUs = 0.016;
  t.sharedReadUs = 0.0008;
  t.l2LoadUs = 0.13;
  t.graphNodeLatencyUs = 0.30;
  t.graphEdgeLatencyUs = 0.125;
  t.instrPerOp = 2.2;
  t.instrPerThread = 12;
  // reactant-clang supplies it from POLYGEIST_GPU_KERNEL_BLOCK_SIZE.
  t.flatBlockThreads = std::max<int64_t>(0, o.flatBlockThreads);
  t.memOverlap = 0.65;
  t.memOverlapExponent = 4.7;
  t.missStart = 0.58;
  t.missFull = 1.51;
  t.missExponent = 1.17;
  t.sourceLag = 2.7;
  t.bandKernelLag = 2.14;
  t.narrowWindow = 1.03;
  t.narrowWindowBandKernel = 1.37;
  t.fillExponentStream = 0.45;
  t.streamScale = 1.13;
  t.streamGapUs = 1.68;
  // The edge cost is that of graphs in slab order. Graphs of many
  // independent launches cost more per edge.
  t.graphFixedUs = 200;
  t.graphLaunchSetupUs = 2.2;
  t.graphEdgeSetupUs = 2.45;
  t.crossingUs = 8.0;
  t.allocChunkBytes = 2 << 20;
  t.allocChunkUs = 70;
  t.allocBytesPerUs = 5.0e5;
  t.serialInstrUs = 0.001;
  t.selectMargin = 0.05;
  // Narrow, as the working set does not reflect the cost of R or speculation.
  t.tieBand = 0.01;
  // CUDA can use dynamic shared memory above 48 KiB, up to the opt-in limit.
  t.maxSharedBytes = 48 * 1024;
  if (o.backend == "cuda") {
    if (n == "sm_120" || n == "sm_121" || n == "sm_89")
      t.maxSharedBytes = 99 * 1024;
    else if (n == "sm_90" || n == "sm_100" || n == "sm_103")
      t.maxSharedBytes = 227 * 1024;
    else if (n == "sm_80" || n == "sm_87")
      t.maxSharedBytes = 163 * 1024;
  }
  t.maxThreads = 1024;
  t.graphs = o.backend == "cuda" || o.backend == "rocm";
  // gpu_try_alloc lowers for the same two runtimes.
  t.deviceMemory = t.graphs;
  if (o.l2Bytes > 0)
    t.l2Bytes = o.l2Bytes;
  if (o.maxSharedBytes > 0)
    t.maxSharedBytes = o.maxSharedBytes;
  t.l2Fraction = o.l2Fraction;
  return t;
}

//===----------------------------------------------------------------------===//
// Quantities of the source loop
//===----------------------------------------------------------------------===//

int64_t mlir::enzyme::loopseam::stateBytes(const LoopInfo &L) {
  return L.rangeBytes(L.state[0]).value_or(INT64_MAX);
}

int64_t mlir::enzyme::loopseam::bytesPerIteration(const LoopInfo &L) {
  int64_t total = 0;
  for (const Kernel &k : L.kernels) {
    int64_t instances = 1;
    for (int64_t e : k.extents)
      instances *= e;
    for (const Access &a : k.accesses)
      total += instances * a.elemBytes;
  }
  return total;
}

bool mlir::enzyme::loopseam::stateFitsInL2(const LoopInfo &L, const Target &t) {
  double bytes = 0;
  for (unsigned base = 0; base < L.byteRange.size(); ++base) {
    std::optional<int64_t> span = L.rangeBytes(base);
    if (!span)
      return false;
    bytes += *span;
  }
  return bytes <= t.l2Fraction * t.l2Bytes;
}

namespace {

/// Operations in the kernel body, those of nested loops counted once.
int64_t opsPerInstance(const Kernel &k) {
  int64_t n = 0;
  affine::AffineParallelOp par = k.par;
  par.getBody()->walk([&](Operation *) { ++n; });
  return n;
}

double instrPerInstance(const Target &t, const Kernel &k) {
  return t.instrPerOp * opsPerInstance(k) + t.instrPerThread;
}

int64_t loweredBlockThreads(const Target &t, const Kernel &k) {
  int64_t threads = 128;
  if (k.launchDims.size() == 6)
    threads = k.launchDims[3] * k.launchDims[4] * k.launchDims[5];
  if (t.flatBlockThreads > 0 && threads > t.flatBlockThreads)
    threads = t.flatBlockThreads;
  return std::max<int64_t>(1, threads);
}

double loadsPerThread(const Kernel &k) {
  return std::max<double>(
      1, llvm::count_if(k.accesses, [](const Access &a) { return !a.write; }));
}

/// Concurrent DRAM streams.
double streamsOf(const Kernel &k) {
  std::map<std::pair<unsigned, bool>, SmallVector<int64_t>> csts;
  for (const Access &a : k.accesses)
    csts[{a.base, a.write}].push_back(a.cst);
  double n = 0;
  for (auto &[key, v] : csts) {
    llvm::sort(v);
    n += 1;
    for (unsigned i = 1; i < v.size(); ++i)
      n += v[i] - v[i - 1] > 65536;
  }
  return n;
}

//===----------------------------------------------------------------------===//
// Memory model
//===----------------------------------------------------------------------===//
//
// L2 traffic is the sectors that each row of instances along the innermost
// cell dimension covers, halo rows once per block. DRAM traffic is the bytes
// an iteration touches, once per iteration without reuse, once per band when
// a band's live values fit in L2, and more as they near capacity (missShare).

/// An access's byte offset, linear over the cell space innermost first, then
/// over the IVs of nested loops it uses, with their trip counts in `nested`.
struct CellForm {
  SmallVector<int64_t> coeff;
  int64_t cst = 0, elemBytes = 1;
  bool linear = false;
  SmallVector<int64_t> nested;
};

CellForm cellForm(const Kernel &k, const Access &a) {
  CellForm f;
  f.elemBytes = std::max<int64_t>(1, a.elemBytes);
  unsigned n = k.extents.size();
  bool nested = !a.linear && !a.nested.empty() && a.nestedCoeff.size() == n;
  ArrayRef<int64_t> coeff =
      nested ? ArrayRef<int64_t>(a.nestedCoeff) : ArrayRef<int64_t>(a.coeff);
  f.cst = nested ? a.nestedCst : a.cst;
  f.linear = (a.linear || nested) && n > 0 && coeff.size() == n;
  if (!f.linear)
    return f;
  if (k.planeRows) {
    // The last two cells split the outer IV as row + planeRows * plane.
    unsigned nd = n + 1;
    f.coeff.assign(nd, 0);
    f.coeff[nd - 2] = coeff[0];
    f.coeff[nd - 1] = coeff[0] * k.planeRows;
    for (unsigned d = 0; d + 2 < nd; ++d)
      f.coeff[d] = coeff[n - 1 - d];
  } else {
    f.coeff.assign(n, 0);
    for (unsigned d = 0; d < n; ++d)
      f.coeff[d] = coeff[n - 1 - d];
  }
  if (nested)
    for (auto [c, steps] : a.nested) {
      f.coeff.push_back(c);
      f.nested.push_back(std::max<int64_t>(1, std::llround(steps)));
    }
  return f;
}

SmallVector<int64_t> formExtents(const Kernel &k, const CellForm &f) {
  SmallVector<int64_t> cells = cellExtents(k);
  cells.append(f.nested.begin(), f.nested.end());
  return cells;
}

int64_t floorDivision(int64_t a, int64_t b) {
  return a >= 0 ? a / b : -((-a + b - 1) / b);
}

/// Sectors of `s` bytes that the bytes [lo, hi) touch.
int64_t sectorsOf(int64_t lo, int64_t hi, int64_t s) {
  if (hi <= lo)
    return 0;
  return floorDivision(hi - 1, s) - floorDivision(lo, s) + 1;
}

/// Group same-direction accesses to one buffer when their linear offset
/// forms differ only by a constant, so overlapping sectors are counted once.
struct RowGroup {
  CellForm form; // with the constant of the first access
  SmallVector<int64_t> csts;
  /// Without a linear form, the times the access runs per instance.
  double runs = 1;
};

SmallVector<RowGroup> rowGroups(const Kernel &k, ArrayRef<unsigned> accesses) {
  SmallVector<RowGroup> groups;
  SmallVector<std::pair<unsigned, bool>> keys; // base, store
  for (unsigned ai : accesses) {
    const Access &a = k.accesses[ai];
    CellForm f = cellForm(k, a);
    bool found = false;
    for (auto [gi, g] : llvm::enumerate(groups)) {
      if (keys[gi] != std::make_pair(a.base, a.write) || !g.form.linear ||
          !f.linear || g.form.coeff != f.coeff ||
          g.form.nested != f.nested || g.form.elemBytes != f.elemBytes)
        continue;
      g.csts.push_back(f.cst);
      found = true;
      break;
    }
    if (found)
      continue;
    RowGroup g;
    g.form = f;
    g.csts.push_back(f.cst);
    if (!f.linear)
      g.runs = a.runs;
    groups.push_back(g);
    keys.push_back({a.base, a.write});
  }
  return groups;
}

/// Count sectors touched by n row instances starting at x0, averaged over
/// alignments induced by the other dimensions.
double rowSectors(const RowGroup &g, int64_t x0, int64_t n, int64_t s) {
  const CellForm &f = g.form;
  double accesses = g.csts.size();
  if (n <= 0)
    return 0;
  if (!f.linear)
    return n * accesses;
  int64_t c = f.coeff[0];
  if (c == 0)
    return accesses;
  if (std::abs(c) >= s)
    return n * accesses;
  int64_t step = s;
  for (unsigned d = 1; d < f.coeff.size(); ++d) {
    int64_t r = std::abs(f.coeff[d]) % s;
    step = std::gcd(step, r ? r : s);
  }
  double total = 0;
  int64_t offsets = s / step;
  SmallVector<std::pair<int64_t, int64_t>> ranges;
  for (int64_t j = 0; j < offsets; ++j) {
    int64_t r = ((g.csts.front() + j * step) % s + s) % s;
    ranges.clear();
    for (int64_t cst : g.csts) {
      int64_t base = r + (cst - g.csts.front());
      int64_t a = base + c * x0, b = base + c * (x0 + n - 1);
      ranges.push_back({std::min(a, b), std::max(a, b) + f.elemBytes});
    }
    llvm::sort(ranges);
    // Ranges whose sectors meet share them.
    int64_t lo = ranges.front().first, hi = ranges.front().second;
    for (auto [rlo, rhi] : llvm::drop_begin(ranges)) {
      if (floorDivision(rlo, s) <= floorDivision(hi - 1, s)) {
        hi = std::max(hi, rhi);
        continue;
      }
      total += sectorsOf(lo, hi, s);
      lo = rlo;
      hi = rhi;
    }
    total += sectorsOf(lo, hi, s);
  }
  return total / offsets;
}

/// The byte range [lo, hi) of a linear form over dimensions of extents
/// `cells`, and the share of it that its sectors of `s` bytes cover.
std::tuple<int64_t, int64_t, double> formRange(const CellForm &f,
                                               ArrayRef<int64_t> cells,
                                               int64_t s) {
  int64_t lo = f.cst, hi = f.cst + f.elemBytes, pitch = 0;
  for (auto [d, coeff] : llvm::enumerate(f.coeff)) {
    int64_t span = coeff * (cells[d] - 1);
    lo += std::min<int64_t>(0, span);
    hi += std::max<int64_t>(0, span);
    if (d > 0 && coeff && (!pitch || std::abs(coeff) < pitch))
      pitch = std::abs(coeff);
  }
  RowGroup one;
  one.form = f;
  one.csts.push_back(f.cst);
  double density =
      pitch ? std::min(1.0, rowSectors(one, 0, cells[0], s) * s / pitch) : 1.0;
  return {lo, hi, density};
}

/// L2 bytes per logical iteration of the source kernels, or of `kernel` alone.
double sourceL2Bytes(const LoopInfo &L, const Target &t,
                     std::optional<unsigned> kernel = std::nullopt) {
  double total = 0;
  for (auto [j, k] : llvm::enumerate(L.kernels)) {
    if (kernel && j != *kernel)
      continue;
    SmallVector<int64_t> cells = cellExtents(k);
    if (cells.empty())
      continue;
    double rows = 1;
    for (unsigned d = 1; d < cells.size(); ++d)
      rows *= cells[d];
    SmallVector<unsigned> all;
    for (unsigned ai = 0; ai < k.accesses.size(); ++ai)
      all.push_back(ai);
    // A group in nested loops takes the sectors of all the bytes it touches.
    for (const RowGroup &g : rowGroups(k, all)) {
      if (g.form.nested.empty()) {
        total += rows * g.runs * rowSectors(g, 0, cells[0], t.sectorBytes);
        continue;
      }
      auto [lo, hi, density] =
          formRange(g.form, formExtents(k, g.form), t.sectorBytes);
      SmallVector<int64_t> csts(g.csts);
      llvm::sort(csts);
      int64_t from = INT64_MIN, to = INT64_MIN;
      double bytes = 0;
      for (int64_t c : csts) {
        int64_t a = lo + (c - g.form.cst), b = hi + (c - g.form.cst);
        if (a <= to) {
          to = std::max(to, b);
          continue;
        }
        if (to > from)
          bytes += (to - from) * density;
        from = a;
        to = b;
      }
      bytes += (to - from) * density;
      total += bytes / t.sectorBytes;
    }
  }
  return total * t.sectorBytes;
}

/// DRAM bytes of an iteration when no value stays in L2 between iterations,
/// over the (base, store) pairs `counts` selects, with `kernel` only its
/// accesses. Each pair's bytes count once, at the share their sectors cover.
double uniqueBytes(const LoopInfo &L, const Target &t,
                   llvm::function_ref<bool(unsigned base, bool store)> counts,
                   std::optional<unsigned> kernel = std::nullopt) {
  int64_t s = t.sectorBytes;
  double total = 0;
  for (unsigned base = 0; base < L.bases.size(); ++base)
    for (bool store : {false, true}) {
      if (!counts(base, store))
        continue;
      SmallVector<std::tuple<int64_t, int64_t, double>> ranges;
      for (auto [j, k] : llvm::enumerate(L.kernels)) {
        if (kernel && j != *kernel)
          continue;
        for (auto [ai, a] : llvm::enumerate(k.accesses)) {
          if (a.base != base || a.write != store)
            continue;
          CellForm f = cellForm(k, a);
          SmallVector<int64_t> cells = formExtents(k, f);
          if (!f.linear || cells.size() != f.coeff.size()) {
            double instances = 1;
            for (int64_t e : k.extents)
              instances *= e;
            total += instances * std::max<int64_t>(1, a.elemBytes);
            continue;
          }
          ranges.push_back(formRange(f, cells, s));
        }
      }
      if (ranges.empty())
        continue;
      llvm::sort(ranges);
      auto [lo, hi, density] = ranges.front();
      for (auto [rlo, rhi, rdensity] : llvm::drop_begin(ranges)) {
        if (rlo <= hi) {
          hi = std::max(hi, rhi);
          density = std::max(density, rdensity);
          continue;
        }
        total += (hi - lo) * density;
        lo = rlo;
        hi = rhi;
        density = rdensity;
      }
      total += (hi - lo) * density;
    }
  return total;
}

double uniqueBytes(const LoopInfo &L, const Target &t) {
  return uniqueBytes(L, t, [](unsigned, bool) { return true; });
}

/// L2 bytes of a band kernel per logical iteration. Below level k, halo rows
/// that run into the next plane count in full.
double bandKernelL2Bytes(const LoopInfo &L, const Target &t,
                         const TemporalPlan &p) {
  const Kernel &k = L.kernels[0];
  unsigned nd = p.cellExt.size();
  if (nd == 0 || p.tile.size() != nd || (int64_t)p.halo.size() <= p.k)
    return 0;
  int64_t s = t.sectorBytes;
  SmallVector<int64_t> tiles(nd);
  for (unsigned d = 0; d < nd; ++d)
    tiles[d] = (p.cellExt[d] + p.tile[d] - 1) / p.tile[d];
  DenseSet<unsigned> forwarded;
  for (const ReadSource &r : L.carry.reads)
    if (r.write)
      forwarded.insert(r.access);
  double total = 0;
  for (int64_t j = 1; j <= p.k; ++j) {
    bool core = j == p.k;
    double rows = 1;
    for (unsigned d = 1; d < nd; ++d) {
      int64_t h = p.halo[j][d], sum = 0;
      bool runsOn = k.planeRows && d == nd - 2 && !core;
      for (int64_t i = 0; i < tiles[d]; ++i) {
        int64_t lo = i * p.tile[d] - h, hi = (i + 1) * p.tile[d] + h;
        sum += runsOn ? hi - lo
                      : std::max<int64_t>(0, std::min(hi, p.cellExt[d]) -
                                                 std::max<int64_t>(lo, 0));
      }
      rows *= sum;
    }
    SmallVector<unsigned> global;
    for (auto [ai, a] : llvm::enumerate(k.accesses))
      if (a.write ? core
                  : j == 1 || L.roles[a.base] != BaseRole::State ||
                        !forwarded.contains(ai))
        global.push_back(ai);
    int64_t h = p.halo[j][0];
    for (const RowGroup &g : rowGroups(k, global)) {
      double xs = 0;
      for (int64_t i = 0; i < tiles[0]; ++i) {
        int64_t lo = std::max<int64_t>(0, i * p.tile[0] - h);
        int64_t hi = std::min(p.cellExt[0], (i + 1) * p.tile[0] + h);
        xs += rowSectors(g, lo, hi - lo, s);
      }
      total += xs * rows;
    }
  }
  return total * s / p.k;
}

/// AsEmitted charges a barrier between levels and active warps per pass.
/// Whole charges full warps and per-pass barriers for skewed-band calibration.
enum class PassBilling { Whole, AsEmitted };

double activeWarpShare(const TemporalPlan &p, int64_t cells, int64_t q) {
  int64_t threads = std::max<int64_t>(1, p.threads);
  int64_t left = std::min(threads, cells - q * threads);
  return left > 0 ? (double)((left + 31) / 32) / ((threads + 31) / 32) : 0;
}

/// Count passes over each level in units of all block warps.
double bandKernelPasses(const TemporalPlan &p,
                        PassBilling billing = PassBilling::Whole) {
  double passes = 0;
  for (int64_t j = 1; j <= p.k && j < (int64_t)p.halo.size(); ++j) {
    int64_t cells = 1;
    for (unsigned d = 0; d < p.tile.size(); ++d)
      cells *= p.tile[d] + 2 * p.halo[j][d];
    int64_t n = (cells + p.threads - 1) / std::max<int64_t>(1, p.threads);
    if (billing == PassBilling::Whole) {
      passes += n;
      continue;
    }
    for (int64_t q = 0; q < n; ++q)
      passes += activeWarpShare(p, cells, q);
  }
  return passes;
}

int64_t bandKernelBlocksPerSM(const LoopInfo &L, const Target &t,
                              const TemporalPlan &p) {
  int64_t threads = std::max<int64_t>(1, p.threads);
  int64_t byThreads = t.threadsPerSM / threads;
  int64_t byShared =
      t.sharedBytesPerSM / (p.sharedBytes + t.sharedBytesReservedPerBlock);
  int64_t g = std::max<int64_t>(1, t.registerGranule);
  int64_t lanes = (threads + 31) / 32 * 32;
  int64_t cap = t.registersPerSM / lanes / g * g;
  double need = t.bandRegisters +
                t.bandRegistersPerLoad * loadsPerThread(L.kernels[0]) +
                t.bandRegistersPerLevel * std::max<int64_t>(0, p.k - 2);
  int64_t regs = std::min<int64_t>((int64_t)std::ceil(need / g) * g, cap);
  int64_t byRegisters =
      regs > 0 ? t.registersPerSM / (lanes * regs) : t.blocksPerSM;
  return std::max<int64_t>(
      1, std::min({byThreads, byShared, byRegisters, (int64_t)t.blocksPerSM}));
}

/// Barrier, input and instruction time of a band kernel's levels with
/// `warps` resident per multiprocessor. With one resident block, level 1
/// waits at least for its reads at the multiprocessor's share of L2 bandwidth.
double bandPassesUs(const LoopInfo &L, const Target &t, const TemporalPlan &p,
                    double warps, bool inL2,
                    PassBilling billing = PassBilling::Whole) {
  const Kernel &k = L.kernels[0];
  double instr = instrPerInstance(t, k), reads = loadsPerThread(k), us = 0;
  double inputBytes = 0;
  for (const Access &a : k.accesses)
    if (!a.write)
      inputBytes += std::max<int64_t>(1, a.elemBytes);
  double burstUs = 0;
  if (warps <= (p.threads + 31) / 32)
    burstUs = warps * 32 * inputBytes /
              (t.l2BytesPerUs / std::max<int64_t>(1, t.sms));
  for (int64_t j = 1; j <= p.k && j < (int64_t)p.halo.size(); ++j) {
    int64_t cells = 1;
    for (unsigned d = 0; d < p.tile.size(); ++d)
      cells *= p.tile[d] + 2 * p.halo[j][d];
    double passes = (cells + p.threads - 1) / std::max<int64_t>(1, p.threads);
    double inputs = j == 1
                        ? std::max(inL2 ? t.l2LoadUs : t.dramLatencyUs, burstUs)
                        : warps * reads * t.sharedReadUs;
    if (billing == PassBilling::Whole) {
      us += passes * (t.syncUs + inputs + warps * instr / t.issuePerUs);
      continue;
    }
    double work = 0;
    for (int64_t q = 0; q < (int64_t)passes; ++q)
      work += activeWarpShare(p, cells, q);
    us += (j < p.k ? t.syncUs : 0) + passes * inputs +
          work * warps * instr / t.issuePerUs;
  }
  return us;
}

/// Lower bound for an isolated launch from its resident block waves.
double aloneUs(const LoopInfo &L, const Target &t, const TemporalPlan &p,
               double blocks, bool inL2,
               PassBilling billing = PassBilling::Whole) {
  double perSM = bandKernelBlocksPerSM(L, t, p);
  return std::ceil(blocks / (perSM * t.sms)) *
         bandPassesUs(L, t, p, perSM * ((p.threads + 31) / 32), inL2, billing);
}

/// What one logical iteration of a schedule asks of the device.
struct Load {
  double l2Bytes = 0, dramBytes = 0;
  double warpInstr = 0; // warp instructions issued
  double blocks = 0;    // blocks scheduled
  double inflight = 0;  // bytes the resident warps have in flight (0: plenty)
  double streams = 2;   // regions of DRAM read and written at once
};

double dramPeak(const Target &t, double streams) {
  double x = streams <= 2
                 ? 0
                 : std::min(1.0, std::log2(streams / 2) / std::log2(19.0));
  return t.dramFewStreamsBytesPerUs +
         x * (t.dramManyStreamsBytesPerUs - t.dramFewStreamsBytesPerUs);
}

double overlapUs(const Target &t, double l2Us, double dramUs) {
  double hi = std::max(l2Us, dramUs), lo = std::min(l2Us, dramUs);
  return hi > 0
             ? hi + t.memOverlap * lo * std::pow(lo / hi, t.memOverlapExponent)
             : 0;
}

/// The largest of a load's memory, issue and block scheduling times, as warps
/// hide each other's waits.
double loadUs(const Target &t, const Load &w) {
  double l2Rate = t.l2BytesPerUs, dramRate = dramPeak(t, w.streams);
  if (w.inflight > 0) {
    l2Rate = std::min(l2Rate, w.inflight / t.l2LatencyUs);
    dramRate = std::min(dramRate, w.inflight / t.dramLatencyUs);
  }
  double mem = overlapUs(t, w.l2Bytes / l2Rate, w.dramBytes / dramRate);
  double issue = w.warpInstr / (t.issuePerUs * t.sms);
  return std::max({mem, issue, w.blocks * t.blockUs});
}

double missShare(const Target &t, double live);

/// DRAM bytes of one logical iteration of the source kernels in source order,
/// with no value kept in L2 between iterations. Stores count once per base.
/// Kernel j's loads of a base count once, at missShare of the footprints of
/// kernels i to j - 1 when i is the last kernel before j to touch the base.
double sourceDramBytes(const LoopInfo &L, const Target &t) {
  if (stateFitsInL2(L, t))
    return 0;
  double bytes =
      uniqueBytes(L, t, [](unsigned, bool store) { return store; });
  unsigned m = L.kernels.size();
  SmallVector<double> footprint(m);
  for (unsigned j = 0; j < m; ++j)
    footprint[j] =
        uniqueBytes(L, t, [](unsigned, bool) { return true; }, j);
  SmallVector<std::optional<unsigned>> touched(L.bases.size());
  for (unsigned j = 0; j < m; ++j) {
    for (unsigned base = 0; base < L.bases.size(); ++base) {
      double loads = uniqueBytes(
          L, t, [&](unsigned b, bool store) { return b == base && !store; },
          j);
      if (loads <= 0)
        continue;
      double share = 1;
      if (std::optional<unsigned> i = touched[base]) {
        double live = 0;
        for (unsigned k = *i; k < j; ++k)
          live += footprint[k];
        share = missShare(t, live);
      }
      bytes += loads * share;
    }
    for (const Access &a : L.kernels[j].accesses)
      touched[a.base] = j;
  }
  return bytes;
}

/// Add the blocks and instructions of `k` over the whole domain to `w`.
void addKernel(const Target &t, const Kernel &k, Load &w) {
  double instances = 1;
  for (int64_t e : k.extents)
    instances *= e;
  int64_t threads = loweredBlockThreads(t, k);
  double blocks = std::ceil(instances / threads);
  double warpsPerBlock = (threads + 31) / 32;
  w.blocks += blocks;
  w.warpInstr += blocks * warpsPerBlock * instrPerInstance(t, k);
  double resident =
      std::min<double>(t.threadsPerSM / threads, t.blocksPerSM) *
      warpsPerBlock;
  w.inflight =
      std::min(w.inflight, t.sms * resident * loadsPerThread(k) * 128.0);
  w.streams = std::max(w.streams, streamsOf(k));
}

/// One logical iteration of the source kernels over the whole domain.
Load sourceLoad(const LoopInfo &L, const Target &t) {
  Load w;
  w.l2Bytes = sourceL2Bytes(L, t);
  w.dramBytes = sourceDramBytes(L, t);
  w.inflight = std::numeric_limits<double>::infinity();
  for (const Kernel &k : L.kernels)
    addKernel(t, k, w);
  return w;
}

/// Kernel `j` of one logical iteration over the whole domain, alone.
Load kernelLoad(const LoopInfo &L, const Target &t, unsigned j) {
  Load w;
  w.l2Bytes = sourceL2Bytes(L, t, j);
  if (!stateFitsInL2(L, t))
    w.dramBytes = uniqueBytes(L, t, [](unsigned, bool) { return true; }, j);
  w.inflight = std::numeric_limits<double>::infinity();
  addKernel(t, L.kernels[j], w);
  return w;
}

/// The least time of one instance of `k`, whose instructions form a
/// dependent chain, those of nested loops once per step (Kernel::ops).
double chainUs(const Target &t, const Kernel &k) {
  return (t.instrPerOp * k.ops + t.instrPerThread) * t.serialInstrUs;
}

/// The sum over the source kernels of how far chainUs exceeds the kernel's
/// load time, as in stream order or a chain of launches nothing else runs.
double chainExcessUs(const LoopInfo &L, const Target &t) {
  double excess = 0;
  for (auto [j, k] : llvm::enumerate(L.kernels))
    excess +=
        std::max(0.0, chainUs(t, k) - loadUs(t, kernelLoad(L, t, j)));
  return excess;
}

/// Device work per logical iteration of a band kernel over `tiles` tiles.
Load bandLoad(const LoopInfo &L, const Target &t, const TemporalPlan &p,
              double tiles, PassBilling billing = PassBilling::Whole) {
  const Kernel &k = L.kernels[0];
  Load w;
  w.l2Bytes = bandKernelL2Bytes(L, t, p);
  double warpsPerBlock = (p.threads + 31) / 32;
  w.blocks = tiles / p.k;
  w.warpInstr =
      w.blocks * warpsPerBlock * bandKernelPasses(p, billing) *
      instrPerInstance(t, k);
  w.inflight = t.sms * bandKernelBlocksPerSM(L, t, p) * warpsPerBlock *
               loadsPerThread(k) * 128.0;
  w.streams = streamsOf(k);
  return w;
}

/// The share of `live` bytes kept for reuse that L2 cannot hold.
double missShare(const Target &t, double live) {
  double C = (double)t.l2Bytes, shift = t.l2Fraction - 0.7;
  double lo = (t.missStart + shift) * C, hi = (t.missFull + shift) * C;
  if (hi <= lo)
    return live > lo ? 1.0 : 0.0;
  return std::pow(std::clamp((live - lo) / (hi - lo), 0.0, 1.0),
                  t.missExponent);
}

/// Device work of a skewed band. Each slab has `phases` launches covering
/// `iters` logical iterations and `versions` state versions. `writeBytes`
/// are a version's state stores, `readBytes` its loads and other stores.
/// `load` is the rest of the device work per logical iteration.
struct Skewed {
  const LaunchPlan *p = nullptr;
  double phases = 1, iters = 1, versions = 1, readBytes = 0, writeBytes = 0;
  Load load;
  double blockUs = 0;    // one block of a launch, alone on its multiprocessor
  double blocks = 0;     // blocks of one launch
  double slots = 0;      // blocks resident at once on the device
  double aloneUs = 0;    // a launch that runs alone, at least
  bool barriers = false; // the kernel has barriers within each block
};

/// One launch of a graph band, as the simulation sees it.
struct BandNode {
  double sharedUs = 0;   // memory and block scheduling, with the whole device
  double issueUs = 0;    // instructions, on all multiprocessors
  double minUs = 0;      // its waves of resident blocks, one block's time each
  double share = 1;      // the most of the multiprocessors its blocks use
  double saturation = 1; // memory bandwidth share per multiprocessor share
};

/// A launch that carries `part` of an iteration's load `w`.
BandNode bandNode(const Target &t, const Load &w, const Skewed &k,
                  double part) {
  BandNode n;
  double dramRate = dramPeak(t, w.streams);
  double l2Us = w.l2Bytes * part / t.l2BytesPerUs;
  double dramUs = w.dramBytes * part / dramRate;
  n.sharedUs =
      std::max(overlapUs(t, l2Us, dramUs), w.blocks * part * t.blockUs);
  n.issueUs = w.warpInstr * part / (t.issuePerUs * t.sms);
  double blocks = std::max(1.0, k.blocks), slots = std::max(1.0, k.slots);
  n.share = std::min(1.0, blocks / slots);
  n.minUs = std::ceil(blocks / slots) * k.blockUs;
  double need = dramUs >= l2Us ? dramRate * t.dramLatencyUs
                               : t.l2BytesPerUs * t.l2LatencyUs;
  n.saturation = w.inflight > 0 ? w.inflight / need : 1e9;
  return n;
}

/// The simulated time of one captured band of `phases` phase steps over the
/// slabs, with the plan's edges as emitBand captures them. Running nodes
/// share the multiprocessors, each using at most `share`, and the memory
/// bandwidth as their bytes in flight allow. Each takes at least `minUs`.
double simulateBand(const Target &t, const LaunchPlan &p, int64_t phases,
                    unsigned kernels, const BandNode &node) {
  int64_t S = std::max<int64_t>(1, p.slabs), n = phases * S;
  if (n <= 0 || p.edges.size() < kernels)
    return 0;
  std::vector<SmallVector<int64_t, 8>> next(n);
  std::vector<int64_t> waits(n, 0), inEdges;
  for (int64_t q = 0; q < phases; ++q)
    for (auto [dq, sigma] : p.edges[q % kernels]) {
      int64_t pq = q - dq;
      if (pq < 0 || pq >= phases)
        continue;
      for (int64_t s = 0; s < S; ++s) {
        int64_t ps = s + sigma;
        if (ps < 0 || ps >= S || (pq == q && ps == s))
          continue;
        next[pq * S + ps].push_back(q * S + s);
        ++waits[q * S + s];
      }
    }
  inEdges = waits;
  auto latency = [&](int64_t i) {
    return t.graphNodeLatencyUs + t.graphEdgeLatencyUs * inEdges[i];
  };
  using Start = std::pair<double, int64_t>;
  std::priority_queue<Start, std::vector<Start>, std::greater<Start>> pending;
  for (int64_t i = 0; i < n; ++i)
    if (!waits[i])
      pending.push({t.graphNodeLatencyUs, i});
  SmallVector<std::pair<int64_t, double>> running; // node, share of it left
  double now = 0;
  for (int64_t done = 0; done < n;) {
    while (!pending.empty() && pending.top().first <= now) {
      running.push_back({pending.top().second, 1.0});
      pending.pop();
    }
    if (running.empty()) {
      if (pending.empty())
        break; // only a cycle of edges, which legal plans do not have
      now = pending.top().first;
      continue;
    }
    // Launches that each fill part of the device fill less than their sum.
    double r = running.size(), demand = r * node.share;
    double used = node.share >= 1
                      ? std::min(1.0, demand)
                      : demand / std::cbrt(1 + demand * demand * demand);
    double share = node.share * used / demand;
    double memory = std::min(1.0, share * node.saturation);
    memory *= std::min(1.0, 1.0 / (r * memory));
    double whole = std::max({node.sharedUs > 0 ? node.sharedUs / memory : 0,
                             node.issueUs / share, node.minUs});
    double left = 1;
    for (auto &[i, work] : running)
      left = std::min(left, work);
    double dt = left * whole;
    if (!pending.empty())
      dt = std::min(dt, pending.top().first - now);
    now += dt;
    for (auto &[i, work] : running)
      work -= whole > 0 ? dt / whole : work;
    for (auto *it = running.begin(); it != running.end();) {
      if (it->second > 1e-9) {
        ++it;
        continue;
      }
      for (int64_t j : next[it->first])
        if (--waits[j] == 0)
          pending.push({now + latency(j), j});
      ++done;
      it = running.erase(it);
    }
  }
  return now;
}

/// Slabs a phase step runs ahead of the next one without the slab order.
double unorderedLag(int64_t backpressure, double slabs) {
  return backpressure > 0 ? (double)backpressure : slabs;
}

double skewedCost(const LoopInfo &L, const Target &t, const Skewed &k,
                  bool fits) {
  const LaunchPlan &p = *k.p;
  double S = std::max<int64_t>(1, p.slabs);
  double slabBytes = (double)stateBytes(L) * p.slabRows /
                     std::max<int64_t>(1, L.kernels[0].extents[0]);
  bool graph = p.protocol == Protocol::Graph;
  // Slabs a phase runs ahead of the next one.
  double lagCap = k.barriers ? t.bandKernelLag : t.sourceLag;
  double lag = !graph               ? 1.0
               : !p.slabOrder       ? unorderedLag(p.backpressure, S)
               : p.backpressure > 0 ? std::min<double>(p.backpressure, lagCap)
                                    : lagCap;
  // `readBytes` go to DRAM once per band and again per later version at
  // readMiss, the miss share of lag + 1 slabs of every phase.
  double v = k.versions;
  double readMiss = missShare(t, k.phases * (lag + 1) * slabBytes);
  // The last version in each of the two state buffers is written back. An
  // earlier one is too unless L2 still holds it when the version two later
  // overwrites it, `apart` phases later (writeMiss).
  double apart = 2 * k.phases / std::max(1.0, v);
  double writeMiss = missShare(t, k.phases * (apart * lag + 1) * slabBytes);
  double dram = fits ? 0
                     : (k.readBytes * (1 + readMiss * (v - 1)) +
                        k.writeBytes * (std::min(v, 2.0) +
                                        std::max(0.0, v - 2) * writeMiss)) /
                           k.iters;
  Load w = k.load;
  w.dramBytes = dram;
  double nodes = k.phases * S / k.iters;
  if (graph) {
    // Replays of the band are serial.
    double band = simulateBand(t, p, k.phases, L.kernels.size(),
                               bandNode(t, w, k, k.iters / (k.phases * S)));
    double narrow =
        p.backpressure > 0 && p.backpressure <= 2
            ? (k.barriers ? t.narrowWindowBandKernel : t.narrowWindow)
            : 1.0;
    return std::max(nodes * t.graphNodeUs, band / k.iters) * narrow;
  }
  double throughput = loadUs(t, w);
  if (k.barriers && k.slots > 0) {
    double waves = std::ceil(k.blocks / k.slots);
    throughput /= std::pow(k.blocks / (waves * k.slots), t.fillExponentStream);
  }
  // Long kernels hide part of the launch overhead.
  return std::max(nodes * std::max(t.launchUs, k.aloneUs),
                  throughput * t.streamScale + nodes * t.streamGapUs);
}

/// One logical iteration of the source kernels as `launches` stream launches.
double sourceOrderUs(const LoopInfo &L, const Target &t, double launches) {
  return std::max(launches * t.launchUs,
                  loadUs(t, sourceLoad(L, t)) + chainExcessUs(L, t) +
                      launches * t.launchGapUs);
}

/// A device copy of `bytes`, which reads and writes them once.
double copyUs(const LoopInfo &L, const Target &t, double bytes) {
  Load w;
  w.l2Bytes = 2 * bytes;
  w.dramBytes = stateFitsInL2(L, t) ? 0 : 2 * bytes;
  return std::max(t.launchUs, loadUs(t, w));
}

/// Source kernels in skewed bands, one phase per kernel and iteration.
Skewed sourceInBands(const LoopInfo &L, const Target &t, const LaunchPlan &p,
                     double reads, double writes) {
  double m = L.kernels.size();
  Skewed k;
  k.p = &p;
  k.phases = p.band * m;
  k.iters = p.band;
  k.versions = p.band;
  k.readBytes = reads;
  k.writeBytes = writes;
  k.load = sourceLoad(L, t);
  const Kernel &k0 = L.kernels[0];
  int64_t threads = loweredBlockThreads(t, k0);
  k.blockUs =
      t.l2LoadUs + (threads + 31) / 32 * instrPerInstance(t, k0) / t.issuePerUs;
  k.blocks = k.load.blocks / (m * std::max<int64_t>(1, p.slabs));
  k.slots = std::min<double>(t.threadsPerSM / threads, t.blocksPerSM) * t.sms;
  return k;
}

/// Band kernels in skewed bands over slabs of whole tile layers.
Skewed bandKernelsInBands(const LoopInfo &L, const Target &t,
                          const TemporalPlan &kernel, const LaunchPlan &r,
                          const TileLayers &layers, double reads, double writes,
                          bool fits) {
  Skewed k;
  k.p = &r;
  k.phases = r.band;
  k.iters = r.band * kernel.k;
  k.versions = r.band;
  k.readBytes = reads;
  k.writeBytes = writes;
  k.blockUs = bandPassesUs(L, t, kernel, (kernel.threads + 31) / 32, true);
  k.blocks = 1;
  for (unsigned d = 0; d + 1 < kernel.tile.size(); ++d)
    k.blocks *= (kernel.cellExt[d] + kernel.tile[d] - 1) / kernel.tile[d];
  k.blocks *= layers.layersPerSlab;
  k.slots = (double)bandKernelBlocksPerSM(L, t, kernel) * t.sms;
  k.aloneUs = aloneUs(L, t, kernel, k.blocks, fits);
  k.barriers = true;
  double tiles = 1;
  for (unsigned d = 0; d < kernel.tile.size(); ++d)
    tiles *= (kernel.cellExt[d] + kernel.tile[d] - 1) / kernel.tile[d];
  k.load = bandLoad(L, t, kernel, tiles);
  return k;
}

/// A temporal kernel over the whole domain, per logical iteration. With a
/// launch gap, the host issues the next launch while the kernel runs.
double temporalWholeUs(const LoopInfo &L, const Target &t,
                       const TemporalPlan &tp, double unique, bool fits) {
  double blocks = 1;
  for (unsigned d = 0; d < tp.tile.size(); ++d)
    blocks *= (tp.cellExt[d] + tp.tile[d] - 1) / tp.tile[d];
  Load w = bandLoad(L, t, tp, blocks, PassBilling::AsEmitted);
  w.dramBytes = fits ? 0 : unique / tp.k;
  double exec = std::max(
      loadUs(t, w),
      aloneUs(L, t, tp, blocks, fits, PassBilling::AsEmitted) / tp.k);
  if (t.launchGapUs > 0)
    return std::max(exec + t.launchGapUs / tp.k, t.launchUs / tp.k);
  return exec + t.launchUs / tp.k;
}

/// Device time per logical iteration of the plan, without host control.
double arrangementUs(const LoopInfo &L, const Target &t, const Plan &plan) {
  auto state = [&](unsigned base) { return L.roles[base] == BaseRole::State; };
  double reads = uniqueBytes(
      L, t, [&](unsigned base, bool store) { return !store || !state(base); });
  double writes = uniqueBytes(
      L, t, [&](unsigned base, bool store) { return store && state(base); });
  double unique = reads + writes;
  double m = L.kernels.size();
  bool fits = stateFitsInL2(L, t);
  const TemporalPlan *tp = plan.temporal();
  const LaunchPlan &p = plan.arrangement;
  if (p.skewed)
    return skewedCost(
        L, t,
        tp ? bandKernelsInBands(L, t, *tp, p, plan.layers, reads, writes, fits)
           : sourceInBands(L, t, p, reads, writes),
        fits);
  if (tp)
    return temporalWholeUs(L, t, *tp, unique, fits);
  return sourceOrderUs(L, t, m * (p.slabRows ? p.slabs : 1));
}

/// Costs of a speculative run.
struct SpeculationParts {
  double iterUs = 0;    // an iteration of a band
  double bandUs = 0;    // readback and publication costs for a band
  double restoreUs = 0; // the checkpoint copied back
  double replayUs = 0;  // a replayed iteration
};

SpeculationParts speculationParts(const LoopInfo &L, const Target &t,
                                  const Plan &plan) {
  const SpeculationPlan &sp = *plan.speculation();
  double m = L.kernels.size();
  SpeculationParts s;
  s.replayUs = sourceOrderUs(L, t, m);
  s.restoreUs = copyUs(L, t, sp.checkpointBytes);
  // By rotation a band keeps its entry version without a copy.
  s.bandUs = t.crossingUs;
  if (!plan.arrangement.skewed) {
    // A record copy per iteration, or with the records in place one per band.
    if (plan.state.recordsInPlace) {
      s.iterUs = sourceOrderUs(L, t, m);
      s.bandUs += copyUs(L, t, L.readbackBytes);
    } else {
      s.iterUs = sourceOrderUs(L, t, m + 1);
    }
    // In a replayed graph each launch waits for the one before it.
    if (sp.wholeGraph)
      s.iterUs = std::max(m * t.graphNodeUs,
                          loadUs(t, sourceLoad(L, t)) + chainExcessUs(L, t) +
                              m * (t.graphNodeLatencyUs +
                                   t.graphEdgeLatencyUs));
    return s;
  }
  s.iterUs = arrangementUs(slabView(L), t, plan);
  if (L.sinkBegin < L.kernels.size()) {
    LoopInfo sinks = L;
    sinks.kernels.erase(sinks.kernels.begin(),
                        sinks.kernels.begin() + L.sinkBegin);
    double n = sinks.kernels.size();
    bool graph = plan.arrangement.protocol == Protocol::Graph;
    double perLaunch = graph ? t.graphNodeUs : t.launchUs;
    s.iterUs += std::max(n * perLaunch, loadUs(t, sourceLoad(sinks, t)));
    // In a graph, later slab launches run beside the sinks' chains, so only
    // the last iteration's chains extend the band.
    if (graph)
      s.bandUs += chainExcessUs(sinks, t);
    else
      s.iterUs += chainExcessUs(sinks, t);
  }
  for (unsigned base : L.privateBases)
    s.bandUs += copyUs(L, t, L.rangeBytes(base).value_or(0));
  return s;
}

} // namespace

//===----------------------------------------------------------------------===//
// Estimates
//===----------------------------------------------------------------------===//

/// The slab order chains each phase step's launches over the slabs, which
/// sets the band's time when the first phase step waits for DRAM.
bool mlir::enzyme::loopseam::keepsSlabOrder(const LoopInfo &L, const Target &t,
                                            const Candidate &c) {
  int64_t rows = L.kernels.empty() ? 0 : L.kernels[0].extents[0];
  if (c.iota != Construction::RL2 || c.slabRows <= 0 || rows <= 0 ||
      stateFitsInL2(L, t))
    return true;
  double slabs = std::ceil((double)rows / c.slabRows);
  double phases = c.band;
  double slabBytes = (double)stateBytes(L) * c.slabRows / rows;
  // The read window of skewedCost, lag + 1 slabs of every phase.
  double window =
      phases * (unorderedLag(c.backpressure, slabs) + 1) * slabBytes;
  return missShare(t, window) > 0;
}

double mlir::enzyme::loopseam::estimateCost(const LoopInfo &L, const Target &t,
                                            const Plan &plan) {
  // estimateRun prices speculative rollback.
  if (const SpeculationPlan *sp = plan.speculation()) {
    SpeculationParts s = speculationParts(L, t, plan);
    return s.iterUs + s.bandUs / std::max<int64_t>(1, sp->horizon);
  }

  double device = arrangementUs(L, t, plan);
  const StateChoices &s = plan.state;
  if (plan.temporal() && s.cycle > 0) {
    double banded = (double)s.cycleBands * plan.temporal()->k;
    device =
        (banded * device +
         (s.cycle - banded) * sourceOrderUs(L, t, (double)L.kernels.size())) /
        s.cycle;
  }
  if (const auto &readback = L.carry.readback)
    return device + t.crossingUs / readback->period;
  return L.guarded ? device + t.crossingUs : device;
}

/// The plan's bands without the graph, as emitSpeculation runs them, over
/// the whole domain or with `overSlabs` the skewed arrangement on a stream.
static Plan plainBands(const Plan &plan, bool overSlabs) {
  Plan plain = plan;
  plain.sigma.protocol = Protocol::Stream;
  if (auto *sp = std::get_if<SpeculationPlan>(&plain.control))
    sp->wholeGraph = false;
  if (overSlabs && plan.arrangement.skewed) {
    plain.sigma.backpressure = 0;
    plain.arrangement.protocol = Protocol::Stream;
    plain.arrangement.backpressure = 0;
    plain.arrangement.edges.clear();
    return plain;
  }
  plain.arrangement = LaunchPlan();
  plain.sigma.iota = Construction::G;
  plain.sigma.slabRows = 0;
  return plain;
}

static Plan plainBands(const Plan &plan) {
  const SpeculationPlan *sp = plan.speculation();
  return plainBands(plan, sp && sp->plainOverSlabs);
}

bool mlir::enzyme::loopseam::plainBandsOverSlabs(const LoopInfo &L,
                                                 const Target &t,
                                                 const Plan &plan) {
  const LaunchPlan &p = plan.arrangement;
  if (!plan.speculation() || !p.skewed || p.protocol != Protocol::Graph)
    return false;
  return estimateCost(L, t, plainBands(plan, true)) <
         estimateCost(L, t, plainBands(plan, false));
}

/// The one-time cost of capturing a speculative band into a graph.
static double speculativeCaptureUs(const LoopInfo &L, const Target &t,
                            const Plan &plan) {
  const LaunchPlan &p = plan.arrangement;
  const SpeculationPlan *sp = plan.speculation();
  // Over the whole domain, a chain of the band's launches.
  if (sp && sp->wholeGraph) {
    int64_t launches = sp->horizon * (int64_t)L.kernels.size();
    return t.graphFixedUs + launches * t.graphLaunchSetupUs +
           (launches - 1) * t.graphEdgeSetupUs;
  }
  LoopInfo v = slabView(L);
  auto [launches, edges] = capturedGraphSize(v, p);
  int64_t sinks = L.kernels.size() - v.kernels.size();
  launches += p.band * sinks;
  if (sinks > 0)
    edges += p.band * (sinks - 1 + (int64_t)p.sinkWaits.size());
  return t.graphFixedUs + launches * t.graphLaunchSetupUs +
         edges * t.graphEdgeSetupUs;
}

/// Host time to allocate `buffers` and free them (Target::allocChunkBytes).
static double allocationUs(const Target &t,
                           ArrayRef<SpeculationBuffer> buffers) {
  if (t.allocChunkBytes <= 0)
    return 0;
  double us = 0;
  int64_t shared = 0;
  for (const SpeculationBuffer &buffer : buffers) {
    if (buffer.bytes < t.allocChunkBytes) {
      shared += buffer.bytes;
      continue;
    }
    us += t.allocChunkUs + buffer.bytes / t.allocBytesPerUs;
  }
  int64_t chunks = (shared + t.allocChunkBytes - 1) / t.allocChunkBytes;
  return us + chunks * t.allocChunkUs;
}

int64_t mlir::enzyme::loopseam::graphCaptureBands(const LoopInfo &L,
                                                  const Target &t,
                                                  const Plan &plan) {
  const SpeculationPlan *sp = plan.speculation();
  if (!sp || ((!plan.arrangement.skewed ||
               plan.arrangement.protocol != Protocol::Graph) &&
              !sp->wholeGraph))
    return 0;
  double saved =
      sp->horizon * (estimateCost(L, t, plainBands(plan)) - plan.costUs);
  const int64_t never = int64_t(1) << 40;
  if (saved <= 0)
    return never;
  double bands = std::ceil(2 * speculativeCaptureUs(L, t, plan) / saved);
  return bands < (double)never ? (int64_t)bands : never;
}

double RunCost::at(int64_t T) const {
  int64_t q = T > lead ? (T - lead) / bandIters : 0;
  int64_t inBands = q * bandIters;
  return fixedUs + (q > 0 ? setupUs : 0) + inBands * bandUs +
         (T - inBands) * restUs;
}

RunCost mlir::enzyme::loopseam::estimateRun(const LoopInfo &L, const Target &t,
                                            const Plan &plan,
                                            const Plan &original) {
  RunCost r;
  r.bandUs = r.restUs = plan.costUs;
  if (const SpeculationPlan *sp = plan.speculation()) {
    // As emitSpeculation runs it, a stop inside a band finishes the band,
    // restores the checkpoint and replays the iterations before the stop.
    // With the stop equally likely at any iteration, that costs bandUs / 2,
    // h / 2 speculative and h / 2 replayed iterations, and the restore.
    SpeculationParts s = speculationParts(L, t, plan);
    double h = std::max<int64_t>(1, sp->horizon);
    r.fixedUs = s.bandUs / 2 + h / 2 * (s.iterUs + s.replayUs) + s.restoreUs;
    // Budget one checkpoint fill and one final copyback.
    r.fixedUs += 2 * s.restoreUs;
    r.fixedUs += allocationUs(t, speculationBuffers(L, plan));
    if (plan.arrangement.skewed && plan.state.fillCopies)
      for (unsigned base : L.privateBases)
        if (base != L.readbackBase)
          r.fixedUs += h * copyUs(L, t, L.rangeBytes(base).value_or(0));
    // A first band that waits for its first decision reads it back once more
    // and over slabs runs over the whole domain, charged beyond the cost of
    // the other bands, the plain bands before the capture over a graph.
    const LaunchPlan &p = plan.arrangement;
    bool graph = (p.skewed && p.protocol == Protocol::Graph) || sp->wholeGraph;
    if (plan.state.firstAlone) {
      r.fixedUs += t.crossingUs;
      if (p.skewed && (!graph || sp->plainOverSlabs)) {
        double others =
            graph ? estimateCost(L, t, plainBands(plan)) : plan.costUs;
        r.fixedUs +=
            h * std::max(0.0,
                         estimateCost(L, t, plainBands(plan, false)) - others);
      }
    }
    // setupUs is two captures, one per entry buffer.
    if (graph) {
      r.lead = captureStart(plan);
      r.bandIters = sp->horizon;
      r.setupUs = 2 * speculativeCaptureUs(L, t, plan);
      r.restUs = estimateCost(L, t, plainBands(plan));
    }
    return r;
  }
  // As in emitTemporalSteps, bands of k leave at least one iteration and
  // come in pairs when k is even, or skewed in groups of `band`.
  const TemporalPlan *tp = plan.temporal();
  const LaunchPlan &p = plan.arrangement;
  if (tp) {
    r.lead = 1;
    r.bandIters = p.skewed ? p.band * tp->k : (tp->k % 2 ? tp->k : 2 * tp->k);
    r.restUs = original.costUs;
    if (!p.skewed && plan.state.cycle > 0) {
      r.lead = 0;
      r.bandIters = plan.state.cycle;
    }
  }
  if (!p.skewed || p.protocol != Protocol::Graph)
    return r;
  // A captured graph as emitSkewedSteps builds it. Source iterations left
  // over run as plain launches of the same slabs.
  if (!tp) {
    Candidate plain = plan.sigma;
    plain.protocol = Protocol::Stream;
    plain.backpressure = 0;
    r.restUs = estimateCost(L, t, buildLaunchPlan(L, plain, t));
    r.bandIters = p.band;
  }
  r.fixedUs = t.graphFixedUs;
  auto [launches, edges] = capturedGraphSize(L, p);
  r.setupUs = launches * t.graphLaunchSetupUs + edges * t.graphEdgeSetupUs;
  return r;
}
