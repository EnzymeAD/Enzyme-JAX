//===- TemporalBlocking.cpp - R_k: k logical iterations per thread block --===//
//===----------------------------------------------------------------------===//
//
// Each R_k thread block advances one tile by k logical iterations. Block
// barriers sit outside the domain guards so every thread reaches them.
//
//===----------------------------------------------------------------------===//

#include "src/enzyme_ad/jax/Passes/LoopSeam/LoopSeam.h"
#include "src/enzyme_ad/jax/Passes/LoopSeam/LoopSeamEmit.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "src/enzyme_ad/jax/Dialect/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Ops.h"

#include <functional>
#include <set>

using namespace mlir;
using namespace mlir::enzyme;
using namespace mlir::enzyme::loopseam;

//===----------------------------------------------------------------------===//
// Plan
//===----------------------------------------------------------------------===//

SmallVector<int64_t> TemporalPlan::boxLo(unsigned w, int64_t j) const {
  SmallVector<int64_t> lo;
  for (unsigned d = 0; d < cellExt.size(); ++d)
    lo.push_back(readLo[w][d] - halo[j + 1][d]);
  return lo;
}

SmallVector<int64_t> TemporalPlan::boxSize(unsigned w, int64_t j) const {
  SmallVector<int64_t> size;
  for (unsigned d = 0; d < cellExt.size(); ++d)
    size.push_back(tile[d] + 2 * halo[j + 1][d] + readHi[w][d] - readLo[w][d]);
  return size;
}

Plan mlir::enzyme::loopseam::buildTemporalPlan(const LoopInfo &L,
                                               const Candidate &c,
                                               const Target &t) {
  Plan plan;
  plan.sigma = c;
  TemporalPlan p;
  p.tile = c.tile;
  p.threads = c.threads;
  p.k = c.k;
  if (L.kernels.size() != 1 || c.k < 2) {
    plan.node = p;
    return plan;
  }
  const Kernel &k = L.kernels[0];
  p.cellExt = cellExtents(k);
  unsigned n = p.cellExt.size();
  unsigned na = k.accesses.size();
  p.radius.assign(n, 0);
  p.feeds.assign(na, false);
  p.readLo.assign(na, SmallVector<int64_t>(n, INT64_MAX));
  p.readHi.assign(na, SmallVector<int64_t>(n, INT64_MIN));
  for (const ReadSource &s : L.carry.reads) {
    if (!s.write)
      continue;
    SmallVector<int64_t> off = cellOffset(k, s.offset.offset);
    unsigned w = *s.write;
    p.feeds[w] = true;
    for (unsigned d = 0; d < n; ++d) {
      p.radius[d] = std::max(p.radius[d], std::abs(off[d]));
      p.readLo[w][d] = std::min(p.readLo[w][d], off[d]);
      p.readHi[w][d] = std::max(p.readHi[w][d], off[d]);
    }
  }
  p.halo.resize(c.k + 1);
  for (int64_t j = 1; j <= c.k; ++j) {
    p.halo[j].assign(n, 0);
    for (unsigned d = 0; d < n; ++d)
      p.halo[j][d] = (c.k - j) * p.radius[d];
  }
  p.slotsPerWrite.assign(na, 0);
  if (c.tile.size() != n) {
    plan.node = p;
    return plan;
  }
  for (unsigned w = 0; w < na; ++w) {
    if (!p.feeds[w])
      continue;
    for (int64_t j = 1; j < c.k; ++j) {
      int64_t cells = 1;
      for (int64_t v : p.boxSize(w, j))
        cells *= v;
      p.slotsPerWrite[w] = std::max(p.slotsPerWrite[w], cells);
    }
  }
  // Budget 16-byte alignment for packing into dynamic shared memory.
  int64_t perLevel = 0;
  for (unsigned w = 0; w < na; ++w)
    perLevel += llvm::alignTo(p.slotsPerWrite[w] * k.accesses[w].elemBytes, 16);
  p.sharedBytes = perLevel * (c.k > 2 ? 2 : 1);
  plan.node = p;
  return plan;
}

/// Plan RL2, skewed R_k launches over slabs of whole tile layers.
Plan mlir::enzyme::loopseam::buildTemporalRegionPlan(const LoopInfo &L,
                                                     const Candidate &c,
                                                     const Target &t) {
  Plan plan = buildTemporalPlan(L, c, t);
  TileLayers &p = plan.layers;
  LaunchPlan &r = plan.arrangement;
  r.slabRows = c.slabRows;
  r.skewed = true;
  r.band = c.band;
  r.protocol = c.protocol;
  r.backpressure = c.backpressure;
  r.slabOrder = c.slabOrder;
  const TemporalPlan &tp = *plan.temporal();
  unsigned nd = tp.cellExt.size();
  if (L.kernels.size() != 1 || nd == 0 || c.tile.size() != nd ||
      tp.halo.size() < 2 || c.tile[nd - 1] < 1)
    return plan;
  const Kernel &k = L.kernels[0];
  int64_t rows = k.extents[0];
  p.layers = (tp.cellExt[nd - 1] + c.tile[nd - 1] - 1) / c.tile[nd - 1];
  p.layerRows = c.tile[nd - 1] * (k.planeRows ? k.planeRows : 1);
  if (c.slabRows > 0 && c.slabRows % p.layerRows == 0) {
    p.layersPerSlab = c.slabRows / p.layerRows;
    r.slabs = (p.layers + p.layersPerSlab - 1) / p.layersPerSlab;
    p.lastLayers = p.layers - (r.slabs - 1) * p.layersPerSlab;
    r.tailRows = rows - (r.slabs - 1) * c.slabRows;
  }
  const SmallVector<int64_t> &h = tp.halo[1];
  int64_t haloRows =
      k.planeRows ? h[nd - 2] + k.planeRows * h[nd - 1] : h[nd - 1];
  int64_t producerRows = 0;
  for (const ReadSource &s : L.carry.reads)
    if (s.write && !s.offset.offset.empty())
      producerRows = std::max(producerRows, std::abs(s.offset.offset[0]));
  for (const Dependence &d : L.deps)
    producerRows =
        std::max({producerRows, std::abs(d.minOuter), std::abs(d.maxOuter)});
  p.reachRows = haloRows + producerRows;
  if (p.layersPerSlab > 0) {
    bool graph = r.protocol == Protocol::Graph;
    double slab = (double)stateBytes(L) * c.slabRows / rows;
    if (graph && r.backpressure == 0)
      r.liveBytes = (double)stateBytes(L) * (r.band + 1);
    else
      r.liveBytes = 2.0 * (r.band + (graph ? r.backpressure : 1)) * slab;
    if (graph) {
      int64_t n =
          std::min((p.reachRows + c.slabRows - 1) / c.slabRows, r.slabs - 1);
      std::set<std::pair<int64_t, int64_t>> edges;
      for (int64_t sigma = -n; sigma <= n; ++sigma)
        edges.insert({1, sigma});
      if (r.slabOrder)
        edges.insert({0, -1});
      if (r.backpressure > 0)
        edges.insert({-1, -r.backpressure});
      r.edges.resize(1);
      r.edges[0].assign(edges.begin(), edges.end());
    }
  }
  return plan;
}

//===----------------------------------------------------------------------===//
// Construction
//===----------------------------------------------------------------------===//

/// Arrangement step `b` is band kernel `b`, logical iterations
/// [b * k, (b + 1) * k). Bands alternate buffers, so the state ends in its
/// source buffer for odd `k` or an even band count.
LogicalResult LoopEmitter::emitTemporalSteps(OpBuilder &b, const Plan &plan) {
  const TemporalPlan &tp = *plan.temporal();
  const LaunchPlan &r = plan.arrangement;
  const TileLayers &p = plan.layers;
  const StateChoices &s = plan.state;
  if (s.publishDelay != 0 || s.reversePublish || s.tailSteps < 1)
    return failure();
  if (s.cycle > 0 && !r.skewed)
    return emitTemporalCycles(b, plan);
  if (r.skewed && (p.layersPerSlab <= 0 || r.slabs < 1))
    return failure();
  note(r.skewed ? "temporal kernel over tile layers"
                : "temporal kernel, whole domain");
  Arith a{b, loc};
  Value k = a.idx(tp.k);
  Value bands = arith::DivUIOp::create(b, loc, a.sub(T, a.idx(s.tailSteps)), k);
  if (s.evenBands && tp.k % 2 == 0)
    bands = a.sub(bands, arith::RemUIOp::create(b, loc, bands, a.idx(2)));
  auto publish = [&](OpBuilder &x, Value version, Value buffer) {
    const CarryReadback &readback = *plan.readback;
    Arith xa{x, loc};
    Value period = xa.idx(readback.period);
    Value rem = arith::RemUIOp::create(x, loc, version, period);
    auto observed = scf::IfOp::create(
        x, loc, xa.cmp(arith::CmpIPredicate::eq, rem, xa.idx(0)), false);
    OpBuilder ob(observed.thenBlock()->getTerminator());
    emitCarryReadback(ob, readback, buffer);
  };
  if (plan.readback)
    note("publish the carry from its current representation at each host "
         "readback");
  bool built = true;
  auto launch = [&](OpBuilder &x, unsigned, Value band, Value slab,
                    Value stream) {
    Arith xa{x, loc};
    Value t0 = xa.mul(band, slab ? xa.idx(tp.k) : k);
    Value in = bufAt(x, band);
    Value out = s.outputToOther ? bufAt(x, xa.add(band, xa.idx(1))) : in;
    Value u0 = in, u1 = in;
    if (s.unwritten == StateChoices::Unwritten::BufferOfVersion) {
      u0 = bufAt(x, t0);
      u1 = bufAt(x, xa.add(t0, xa.idx(1)));
    }
    auto one = [&](OpBuilder &y, int64_t layers) {
      Arith ya{y, loc};
      Value first = slab ? ya.mul(slab, ya.idx(p.layersPerSlab)) : Value();
      auto kernel = [&](OpBuilder &z) {
        if (failed(emitTemporalKernel(z, tp, in, out, u0, u1, first, layers)))
          built = false;
      };
      if (stream)
        onStream(y, stream, kernel);
      else
        kernel(y);
    };
    if (!slab || p.lastLayers == p.layersPerSlab) {
      one(x, slab ? p.layersPerSlab : 0);
      // Observed bands cover the whole domain (R).
      if (plan.readback)
        publish(x, xa.add(t0, k),
                s.publish == StateChoices::Publish::BandOutput
                    ? out
                    : bufAt(x, xa.add(t0, k)));
      return;
    }
    note("fewer layers in the last slab");
    auto last = scf::IfOp::create(
        x, loc, xa.cmp(arith::CmpIPredicate::eq, slab, xa.idx(r.slabs - 1)),
        /*withElseRegion=*/true);
    OpBuilder lb(last.thenBlock()->getTerminator());
    one(lb, p.lastLayers);
    OpBuilder eb(last.elseBlock()->getTerminator());
    one(eb, p.layersPerSlab);
  };
  if (failed(emitArrangement(b, r, Value(), bands, launch)) || !built)
    return failure();
  note("source iterations after the bands");
  auto rest = scf::ForOp::create(b, loc, a.mul(bands, k), T, a.idx(1));
  OpBuilder rb(rest.getBody()->getTerminator());
  cloneLaunch(rb, 0, rest.getInductionVar(), Value());
  if (plan.readback) {
    Arith ra{rb, loc};
    Value version = ra.add(rest.getInductionVar(), ra.idx(1));
    publish(rb, version, bufAt(rb, version));
  }
  return success();
}

LogicalResult LoopEmitter::emitTemporalCycles(OpBuilder &b, const Plan &plan) {
  const TemporalPlan &tp = *plan.temporal();
  const StateChoices &s = plan.state;
  if (!plan.readback || s.cycle <= 0 || s.cycleBands < 0 || s.tailSteps < 1)
    return failure();
  note("temporal kernel in cycles of the observation period");
  Arith a{b, loc};
  Value k = a.idx(tp.k);
  Value period = a.idx(s.cycle);
  bool built = true;
  // With `n` known to be zero, create no band kernel, so that folding the
  // band loop cannot leave an unreferenced kernel module.
  auto run = [&](OpBuilder &x, Value start, Value n, Value end) {
    Arith xa{x, loc};
    if (std::optional<int64_t> c = getConstantIntValue(n); c && *c == 0) {
      auto steps = scf::ForOp::create(x, loc, start, end, xa.idx(1));
      OpBuilder sb(steps.getBody()->getTerminator());
      cloneLaunch(sb, 0, steps.getInductionVar(), Value());
      return;
    }
    auto bands = scf::ForOp::create(x, loc, xa.idx(0), n, xa.idx(1));
    {
      OpBuilder lb(bands.getBody()->getTerminator());
      Arith la{lb, loc};
      Value index = la.add(start, bands.getInductionVar());
      Value t0 = la.add(start, la.mul(bands.getInductionVar(), k));
      Value in = bufAt(lb, index);
      Value out = bufAt(lb, la.add(index, la.idx(1)));
      Value u0 = bufAt(lb, t0);
      Value u1 = bufAt(lb, la.add(t0, la.idx(1)));
      if (failed(emitTemporalKernel(lb, tp, in, out, u0, u1)))
        built = false;
    }
    auto steps =
        scf::ForOp::create(x, loc, xa.add(start, xa.mul(n, k)), end, xa.idx(1));
    OpBuilder sb(steps.getBody()->getTerminator());
    cloneLaunch(sb, 0, steps.getInductionVar(), Value());
  };
  Value cycles = arith::DivUIOp::create(b, loc, T, period);
  auto loop = scf::ForOp::create(b, loc, a.idx(0), cycles, a.idx(1));
  {
    OpBuilder cb(loop.getBody()->getTerminator());
    Arith ca{cb, loc};
    Value start = ca.mul(loop.getInductionVar(), period);
    Value end = ca.add(start, period);
    run(cb, start, ca.idx(s.cycleBands), end);
    emitCarryReadback(cb, *plan.readback, bufAt(cb, end));
  }
  note("source iterations after the cycles");
  Value from = a.mul(cycles, period);
  Value steps = a.sub(T, from);
  Value tail = a.idx(s.tailSteps);
  Value bands = arith::DivUIOp::create(b, loc, a.sub(steps, tail), k);
  if (s.evenBands && tp.k % 2 == 0)
    bands = a.sub(bands, arith::RemUIOp::create(b, loc, bands, a.idx(2)));
  bands =
      a.select(a.cmp(arith::CmpIPredicate::uge, steps, tail), bands, a.idx(0));
  run(b, from, bands, T);
  return success(built);
}

/// State reads with an in-domain producer use `in` at level 1, then shared
/// memory. Other state reads use `u0` (the band's first version t0) or
/// `u1` (t0 + 1) by parity. Level `k` stores to `out`.
LogicalResult LoopEmitter::emitTemporalKernel(OpBuilder &b,
                                              const TemporalPlan &p, Value in,
                                              Value out, Value u0, Value u1,
                                              Value firstLayer,
                                              int64_t layers) {
  const Kernel &k = L.kernels[0];
  unsigned nd = p.cellExt.size();
  SmallVector<int64_t> tiles;
  for (unsigned d = 0; d < nd; ++d)
    tiles.push_back((p.cellExt[d] + p.tile[d] - 1) / p.tile[d]);
  if (layers > 0)
    tiles[nd - 1] = layers;
  Arith a{b, loc};
  SmallVector<Value> dims;
  for (unsigned d = 0; d < 3; ++d)
    dims.push_back(a.idx(d < nd ? tiles[d] : 1));
  dims.push_back(a.idx(p.threads));
  dims.push_back(a.idx(1));
  dims.push_back(a.idx(1));
  auto w = enzymexla::GPUWrapperOp::create(b, loc, dims);
  w->setDiscardableAttrs(k.launch->getDiscardableAttrDictionary());
  retagLaunch(w, /*barrier=*/true, p.threads);

  OpBuilder kb(w.getRegion().front().getTerminator());
  auto grid = affine::AffineParallelOp::create(
      kb, loc, TypeRange(), ArrayRef<arith::AtomicRMWKind>(), tiles);
  OpBuilder gb(grid.getBody()->getTerminator());
  // Levels j - 1 and j need separate arrays, so k > 2 alternates two.
  unsigned slots = p.k > 2 ? 2 : 1;
  SmallVector<SmallVector<Value>> shared(k.accesses.size());
  for (auto [wi, acc] : llvm::enumerate(k.accesses)) {
    if (!p.feeds[wi])
      continue;
    for (unsigned s = 0; s < slots; ++s) {
      auto alloca = memref::AllocaOp::create(
          gb, loc, MemRefType::get({p.slotsPerWrite[wi]}, acc.elemType));
      alloca.setAlignment(acc.elemBytes);
      shared[wi].push_back(alloca);
    }
  }
  auto block = affine::AffineParallelOp::create(
      gb, loc, TypeRange(), ArrayRef<arith::AtomicRMWKind>(),
      ArrayRef<int64_t>{p.threads});
  OpBuilder tb(block.getBody()->getTerminator());
  Arith ta{tb, loc};
  Value tid = block.getIVs()[0];
  SmallVector<Value> origin;
  for (unsigned d = 0; d < nd; ++d) {
    Value tileIndex = ta.toI32(grid.getIVs()[d]);
    if (layers > 0 && d == nd - 1)
      tileIndex = ta.add(tileIndex, ta.toI32(firstLayer));
    origin.push_back(ta.mul(tileIndex, ta.i32(p.tile[d])));
  }
  IRMapping constants;
  rematerialize(tb, k.launch, constants);
  auto available = [&](const IRMapping &map, Value v) {
    return map.contains(v) || !body->isAncestor(v.getParentRegion());
  };
  // Clone pure wrapper setup. Rebuild views at each access.
  enzymexla::GPUWrapperOp source = k.launch;
  affine::AffineParallelOp sourcePar = k.par;
  for (Operation &op : source.getRegion().front().without_terminator()) {
    if (&op == sourcePar.getOperation() ||
        isa<enzymexla::Pointer2MemrefOp>(op) ||
        op.getName().getStringRef() ==
            "llvm.intr.experimental.noalias.scope.decl")
      continue;
    if (op.getNumRegions() || !llvm::all_of(op.getOperands(), [&](Value v) {
          return available(constants, v);
        }))
      return failure();
    tb.clone(op, constants);
  }

  DenseMap<unsigned, const ReadSource *> sourceOf;
  for (const ReadSource &s : L.carry.reads)
    sourceOf[s.access] = &s;
  affine::AffineParallelOp par = k.par;
  auto ivsOfPar = par.getIVs();

  for (int64_t j = 1; j <= p.k; ++j) {
    SmallVector<int64_t> size;
    int64_t cells = 1;
    for (unsigned d = 0; d < nd; ++d) {
      size.push_back(p.tile[d] + 2 * p.halo[j][d]);
      cells *= size.back();
    }
    auto loop =
        scf::ForOp::create(tb, loc, tid, ta.idx(cells), ta.idx(p.threads));
    OpBuilder lb(loop.getBody()->getTerminator());
    Arith la{lb, loc};
    Value h = la.toI32(loop.getInductionVar());
    SmallVector<Value> rel, cell;
    int64_t stride = 1;
    for (unsigned d = 0; d < nd; ++d) {
      Value q = la.divs(h, la.i32(stride));
      if (d + 1 < nd)
        q = la.rems(q, la.i32(size[d]));
      stride *= size[d];
      rel.push_back(la.sub(q, la.i32(p.halo[j][d])));
      cell.push_back(la.add(origin[d], rel.back()));
    }
    auto ivsOf = [&](Arith &x, ArrayRef<Value> cl) {
      SmallVector<Value> ivs;
      if (k.planeRows) {
        // The cell is (inner IVs reversed, row in plane, plane).
        Value row = x.add(cl[nd - 2], x.mul(cl[nd - 1], x.i32(k.planeRows)));
        ivs.push_back(row);
        for (int d = (int)nd - 3; d >= 0; --d)
          ivs.push_back(cl[d]);
      } else {
        for (int d = (int)nd - 1; d >= 0; --d)
          ivs.push_back(cl[d]);
      }
      return ivs;
    };
    auto inDomain = [&](Arith &x, ArrayRef<Value> ivs) {
      SmallVector<Value> conds;
      for (auto [d, iv] : llvm::enumerate(ivs)) {
        conds.push_back(x.ge(iv, x.i32(0)));
        conds.push_back(x.lt(iv, x.i32(k.extents[d])));
      }
      return x.allOf(conds);
    };
    SmallVector<Value> ivs = ivsOf(la, cell);
    Value inside = inDomain(la, ivs);
    if (j == p.k) {
      // In a flattened launch, a row past a plane's end is a row of the next
      // plane, which another tile owns but earlier levels compute as halo.
      SmallVector<Value> conds = {inside};
      for (unsigned d = 0; d < nd; ++d) {
        conds.push_back(la.ge(cell[d], la.i32(0)));
        conds.push_back(la.lt(cell[d], la.i32(p.cellExt[d])));
      }
      inside = la.allOf(conds);
    }
    auto valid = scf::IfOp::create(lb, loc, inside, false);
    OpBuilder vb(valid.thenBlock()->getTerminator());

    IRMapping map = constants;
    {
      Arith va{vb, loc};
      for (auto [d, iv] : llvm::enumerate(ivsOfPar))
        map.map(iv, va.toIndex(ivs[d]));
    }
    auto elemIndex = [&](Arith &x, const Access &acc, ArrayRef<Value> at) {
      Value v = x.idx(acc.cst / acc.elemBytes);
      for (auto [d, coeff] : llvm::enumerate(acc.coeff))
        if (coeff)
          v = x.add(v, x.mul(x.toIndex(at[d]), x.idx(coeff / acc.elemBytes)));
      return v;
    };
    auto viewOf = [&](OpBuilder &x, Value ptr, const Access &acc) -> Value {
      return enzymexla::Pointer2MemrefOp::create(
          x, loc, MemRefType::get({ShapedType::kDynamic}, acc.elemType), ptr);
    };
    auto sharedIndex = [&](Arith &x, unsigned wi, int64_t level,
                           ArrayRef<Value> at) {
      SmallVector<int64_t> lo = p.boxLo(wi, level);
      SmallVector<int64_t> sz = p.boxSize(wi, level);
      Value v = x.i32(0);
      int64_t st = 1;
      for (unsigned d = 0; d < nd; ++d) {
        v = x.add(v, x.mul(x.sub(at[d], x.i32(lo[d])), x.i32(st)));
        st *= sz[d];
      }
      return x.toIndex(v);
    };
    auto slotOf = [&](int64_t level) {
      return (unsigned)((level - 1) % slots);
    };
    auto unwrittenFor = [&](const Access &acc) {
      return (j - 1 + acc.parity) % 2 == 0 ? u0 : u1;
    };
    DenseMap<Operation *, unsigned> indexOfAccess;
    for (auto [ai, acc] : llvm::enumerate(k.accesses))
      indexOfAccess[acc.op] = ai;

    std::function<LogicalResult(Block &, OpBuilder &)> cloneBlock =
        [&](Block &from, OpBuilder &to) -> LogicalResult {
      for (Operation &op : from.without_terminator()) {
        if (op.getName().getStringRef() ==
                "llvm.intr.experimental.noalias.scope.decl" ||
            isa<enzymexla::Pointer2MemrefOp>(op))
          continue;
        Arith x{to, op.getLoc()};
        if (auto ld = dyn_cast<affine::AffineLoadOp>(op)) {
          unsigned ai = indexOfAccess.lookup(&op);
          const Access &acc = k.accesses[ai];
          Value value;
          if (L.roles[acc.base] != BaseRole::State) {
            value = memref::LoadOp::create(to, loc,
                                           viewOf(to, L.bases[acc.base], acc),
                                           ValueRange{elemIndex(x, acc, ivs)});
          } else {
            const ReadSource *src = sourceOf.lookup(ai);
            if (!src || src->ambiguous)
              return failure();
            if (!src->write) {
              value = memref::LoadOp::create(
                  to, loc, viewOf(to, unwrittenFor(acc), acc),
                  ValueRange{elemIndex(x, acc, ivs)});
            } else {
              SmallVector<Value> prod;
              for (auto [d, iv] : llvm::enumerate(ivs))
                prod.push_back(x.add(iv, x.i32(src->offset.offset[d])));
              auto exists = scf::IfOp::create(to, loc, TypeRange{acc.elemType},
                                              inDomain(x, prod), true);
              {
                OpBuilder eb = OpBuilder::atBlockEnd(exists.thenBlock());
                Arith ea{eb, loc};
                Value v;
                if (j == 1) {
                  v = memref::LoadOp::create(
                      eb, loc, viewOf(eb, in, acc),
                      ValueRange{elemIndex(ea, acc, ivs)});
                } else {
                  SmallVector<int64_t> dc = cellOffset(k, src->offset.offset);
                  SmallVector<Value> at;
                  for (unsigned d = 0; d < nd; ++d)
                    at.push_back(ea.add(rel[d], ea.i32(dc[d])));
                  v = memref::LoadOp::create(
                      eb, loc, shared[*src->write][slotOf(j - 1)],
                      ValueRange{sharedIndex(ea, *src->write, j - 1, at)});
                }
                scf::YieldOp::create(eb, loc, v);
              }
              {
                OpBuilder eb = OpBuilder::atBlockEnd(exists.elseBlock());
                Arith ea{eb, loc};
                Value v = memref::LoadOp::create(
                    eb, loc, viewOf(eb, unwrittenFor(acc), acc),
                    ValueRange{elemIndex(ea, acc, ivs)});
                scf::YieldOp::create(eb, loc, v);
              }
              value = exists.getResult(0);
            }
          }
          map.map(ld.getResult(), value);
          continue;
        }
        if (auto st = dyn_cast<affine::AffineStoreOp>(op)) {
          unsigned ai = indexOfAccess.lookup(&op);
          const Access &acc = k.accesses[ai];
          if (L.roles[acc.base] != BaseRole::State || acc.parity != 1)
            return failure();
          Value v = map.lookupOrDefault(st.getValueToStore());
          if (j == p.k) {
            memref::StoreOp::create(to, loc, v, viewOf(to, out, acc),
                                    ValueRange{elemIndex(x, acc, ivs)});
            continue;
          }
          if (!p.feeds[ai])
            continue;
          SmallVector<int64_t> lo = p.boxLo(ai, j);
          SmallVector<int64_t> sz = p.boxSize(ai, j);
          SmallVector<Value> conds;
          for (unsigned d = 0; d < nd; ++d) {
            conds.push_back(x.ge(rel[d], x.i32(lo[d])));
            conds.push_back(x.lt(rel[d], x.i32(lo[d] + sz[d])));
          }
          auto inBox = scf::IfOp::create(to, loc, x.allOf(conds), false);
          OpBuilder sb(inBox.thenBlock()->getTerminator());
          Arith sa{sb, loc};
          memref::StoreOp::create(sb, loc, v, shared[ai][slotOf(j)],
                                  ValueRange{sharedIndex(sa, ai, j, rel)});
          continue;
        }
        if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
          bool withElse = !ifOp.getElseRegion().empty();
          auto clone = scf::IfOp::create(
              to, op.getLoc(), ifOp.getResultTypes(),
              map.lookupOrDefault(ifOp.getCondition()), withElse);
          auto fill = [&](Block &src, Block *dst) -> LogicalResult {
            if (!dst->empty() && dst->back().hasTrait<OpTrait::IsTerminator>())
              dst->back().erase();
            OpBuilder db = OpBuilder::atBlockEnd(dst);
            if (failed(cloneBlock(src, db)))
              return failure();
            // Views rebuilt at each access cannot be yielded.
            if (!llvm::all_of(src.getTerminator()->getOperands(),
                              [&](Value v) { return available(map, v); }))
              return failure();
            db.clone(*src.getTerminator(), map);
            return success();
          };
          if (failed(fill(ifOp.getThenRegion().front(), clone.thenBlock())))
            return failure();
          if (withElse &&
              failed(fill(ifOp.getElseRegion().front(), clone.elseBlock())))
            return failure();
          for (auto [from, toV] :
               llvm::zip(ifOp.getResults(), clone.getResults()))
            map.map(from, toV);
          continue;
        }
        if (op.getNumRegions())
          return failure();
        if (!llvm::all_of(op.getOperands(),
                          [&](Value v) { return available(map, v); }))
          return failure();
        to.clone(op, map);
      }
      return success();
    };
    if (failed(cloneBlock(*par.getBody(), vb)))
      return failure();
    if (j < p.k)
      enzymexla::BarrierOp::create(tb, loc,
                                   ValueRange{tid, ta.idx(0), ta.idx(0)});
  }
  return success();
}
