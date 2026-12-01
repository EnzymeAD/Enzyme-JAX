//===- RegionLaunch.cpp - G and L2: launches over slabs -------------------===//
//===----------------------------------------------------------------------===//
//
// G launches in source order, and L2 skews slabs across iterations for L2
// reuse. Every launch uses the buffers of its logical iteration. A slab
// launch shifts its outer IV to the source row, so the body and its guards
// are unchanged. R and RL2 launch band kernels through these arrangements.
//
//===----------------------------------------------------------------------===//

#include "src/enzyme_ad/jax/Passes/LoopSeam/LoopSeam.h"
#include "src/enzyme_ad/jax/Passes/LoopSeam/LoopSeamEmit.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Async/IR/Async.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "src/enzyme_ad/jax/Dialect/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Ops.h"

#include <set>

using namespace mlir;
using namespace mlir::enzyme;
using namespace mlir::enzyme::loopseam;

static int64_t floorDiv(int64_t a, int64_t b) {
  return a >= 0 ? a / b : -((-a + b - 1) / b);
}
static int64_t ceilDiv(int64_t a, int64_t b) { return -floorDiv(-a, b); }

//===----------------------------------------------------------------------===//
// Plans
//===----------------------------------------------------------------------===//

int64_t mlir::enzyme::loopseam::phaseDistance(const LoopInfo &L,
                                              const Dependence &d) {
  return (int64_t)d.distance * L.kernels.size() + d.consumerKernel -
         d.producerKernel;
}

std::pair<int64_t, int64_t>
mlir::enzyme::loopseam::slabOffsets(const Dependence &d, int64_t rows) {
  return {floorDiv(d.minOuter, rows), ceilDiv(d.maxOuter, rows)};
}

LoopInfo mlir::enzyme::loopseam::slabView(const LoopInfo &L) {
  LoopInfo v = L;
  v.kernels.truncate(L.sinkBegin);
  auto isPrivate = [&](unsigned base) {
    return llvm::is_contained(L.privateBases, base);
  };
  v.deps.clear();
  for (const Dependence &d : L.deps) {
    if (d.producerKernel >= L.sinkBegin || d.consumerKernel >= L.sinkBegin)
      continue;
    if (d.distance > 0 && !d.bases.empty() && llvm::all_of(d.bases, isPrivate))
      continue;
    v.deps.push_back(d);
  }
  return v;
}

Plan mlir::enzyme::loopseam::buildLaunchPlan(const LoopInfo &L,
                                             const Candidate &c,
                                             const Target &t) {
  Plan plan;
  plan.sigma = c;
  LaunchPlan p;
  int64_t rows = L.kernels.empty() ? 0 : L.kernels[0].extents[0];
  if (c.slabRows > 0 && rows > 0) {
    p.slabRows = c.slabRows;
    p.slabs = ceilDiv(rows, c.slabRows);
    p.tailRows = rows - (p.slabs - 1) * c.slabRows;
  }
  p.skewed = c.iota == Construction::L2;
  p.band = c.band;
  p.protocol = c.protocol;
  if (p.skewed && p.protocol == Protocol::Stream && L.carry.readback)
    p.band = std::min(p.band, L.carry.readback->period);
  p.backpressure = c.backpressure;
  p.slabOrder = c.slabOrder;
  if (p.skewed && p.slabRows > 0) {
    // Two versions of each live slab. A graph without capacity edges keeps
    // one whole-domain version per band step plus the input.
    double slab = (double)stateBytes(L) * p.slabRows / rows;
    if (p.protocol == Protocol::Graph && p.backpressure == 0)
      p.liveBytes = (double)stateBytes(L) * (p.band + 1);
    else
      p.liveBytes =
          2.0 *
          (p.band + (p.protocol == Protocol::Graph ? p.backpressure : 1)) *
          slab;
  }
  if (p.skewed && p.protocol == Protocol::Graph && p.slabRows > 0) {
    unsigned m = L.kernels.size();
    p.edges.resize(m);
    for (unsigned j = 0; j < m; ++j) {
      std::set<std::pair<int64_t, int64_t>> edges;
      for (const Dependence &d : L.deps) {
        if (d.consumerKernel != j)
          continue;
        auto [lo, hi] = slabOffsets(d, p.slabRows);
        lo = std::max(lo, -(p.slabs - 1));
        hi = std::min(hi, p.slabs - 1);
        for (int64_t sigma = lo; sigma <= hi; ++sigma)
          edges.insert({phaseDistance(L, d), sigma});
      }
      if (p.slabOrder)
        edges.insert({0, -1});
      if (p.backpressure > 0)
        edges.insert({-1, -p.backpressure});
      p.edges[j].assign(edges.begin(), edges.end());
    }
  }
  plan.arrangement = p;
  return plan;
}

/// Counts intra-band slab launches and edges, excluding whole-domain sinks.
std::pair<int64_t, int64_t>
mlir::enzyme::loopseam::capturedGraphSize(const LoopInfo &L,
                                          const LaunchPlan &p) {
  int64_t m = L.kernels.size();
  int64_t phases = p.band * m;
  int64_t edges = 0;
  for (int64_t q = 0; q < phases && !p.edges.empty(); ++q)
    for (auto [dq, sigma] : p.edges[q % m])
      if (q - dq >= 0 && q - dq < phases)
        edges += std::max<int64_t>(0, p.slabs - std::abs(sigma));
  return {phases * p.slabs, edges};
}

//===----------------------------------------------------------------------===//
// Shared pieces of the constructions
//===----------------------------------------------------------------------===//

void mlir::enzyme::loopseam::retagLaunch(Operation *launch, bool barrier,
                                         int64_t threads) {
  auto old = launch->getAttrOfType<ArrayAttr>("passthrough");
  if (!old && !barrier)
    return;
  Builder b(launch->getContext());
  SmallVector<Attribute> kept;
  if (old)
    for (Attribute a : old) {
      if (auto s = dyn_cast<StringAttr>(a);
          s && barrier &&
          (s.getValue() == "nosync" || s.getValue() == "nofree"))
        continue;
      if (auto kv = dyn_cast<ArrayAttr>(a); kv && kv.size() == 2)
        if (auto key = dyn_cast<StringAttr>(kv[0]);
            key && (key.getValue() == "polygeist.host_symbol" ||
                    (barrier && key.getValue() == "nvvm.maxntid")))
          continue;
      kept.push_back(a);
    }
  if (barrier && threads > 0)
    kept.push_back(b.getArrayAttr({b.getStringAttr("nvvm.maxntid"),
                                   b.getStringAttr(std::to_string(threads))}));
  launch->setAttr("passthrough", b.getArrayAttr(kept));
}

Value LoopEmitter::bufAt(OpBuilder &b, Value tIndex, const Rotation *rotation) {
  Arith a{b, loc};
  Value even =
      a.cmp(arith::CmpIPredicate::eq,
            arith::RemUIOp::create(b, loc, tIndex, a.idx(2)), a.idx(0));
  Value evenBuffer = P[0];
  if (rotation) {
    Value first = a.cmp(arith::CmpIPredicate::eq, tIndex, rotation->start);
    evenBuffer =
        LLVM::SelectOp::create(b, loc, first, rotation->entry, rotation->next);
  }
  return LLVM::SelectOp::create(b, loc, even, evenBuffer, P[1]);
}

void LoopEmitter::rematerialize(OpBuilder &b, Operation *tmpl, IRMapping &map) {
  tmpl->walk([&](Operation *op) {
    for (Value v : op->getOperands()) {
      Operation *def = v.getDefiningOp();
      if (!def || map.contains(v) ||
          !body->isAncestor(def->getParentRegion()) || tmpl->isAncestor(def))
        continue;
      if (def->hasTrait<OpTrait::ConstantLike>())
        b.clone(*def, map);
    }
  });
}

enzymexla::GPUWrapperOp LoopEmitter::cloneLaunch(OpBuilder &b, unsigned j,
                                                 Value tIndex, Value slabOffset,
                                                 int64_t slabRows,
                                                 const IRMapping *bases,
                                                 const Rotation *rotation) {
  Arith a{b, loc};
  const Kernel &k = L.kernels[j];
  IRMapping map;
  map.map(L.stateValue[0], bufAt(b, tIndex, rotation));
  map.map(L.stateValue[1], bufAt(b, a.add(tIndex, a.idx(1)), rotation));
  if (bases)
    for (auto [from, to] : bases->getValueMap())
      map.map(from, to);
  rematerialize(b, k.launch, map);
  auto w = cast<enzymexla::GPUWrapperOp>(b.clone(*k.launch, map));
  if (!slabOffset)
    return w;
  retagLaunch(w, /*barrier=*/false, 0);
  auto par = cast<affine::AffineParallelOp>(
      *llvm::find_if(w.getRegion().front(), [](Operation &op) {
        return isa<affine::AffineParallelOp>(op);
      }));
  SmallVector<AffineExpr> ubs;
  for (auto [d, e] : llvm::enumerate(k.extents))
    ubs.push_back(getAffineConstantExpr(d == 0 ? slabRows : e, ctx));
  par.setUpperBounds(ValueRange(), AffineMap::get(0, 0, ubs, ctx));
  OpBuilder ib = OpBuilder::atBlockBegin(par.getBody());
  Value iv0 = par.getIVs()[0];
  auto shift = AffineMap::get(
      1, 1, getAffineDimExpr(0, ctx) + getAffineSymbolExpr(0, ctx));
  Value row = affine::AffineApplyOp::create(ib, loc, shift,
                                            ValueRange{iv0, slabOffset});
  iv0.replaceAllUsesExcept(row, row.getDefiningOp());
  if (k.launchDims.size() != 6)
    return w;
  OpBuilder db(w);
  Arith da{db, loc};
  ArrayRef<int64_t> dims = k.launchDims;
  int64_t gx = dims[0], gy = dims[1], bx = dims[3];
  if (k.planeRows && slabRows % gx == 0) {
    note("slab of planes");
    w->setOperand(1, da.idx(slabRows / gx));
    return w;
  }
  // Rebuild explicit grid and block loops so that GPU lowering keeps the
  // source block shape for the slab.
  bool rowsInY = gy == k.extents[0] && gx * bx == k.extents.back();
  bool rowsInX = gy == 1 && gx == k.extents[0] && bx == k.extents.back();
  if (k.extents.size() != 2 || dims[2] != 1 || dims[4] != 1 || dims[5] != 1 ||
      !(rowsInY || rowsInX)) {
    note(gy == 1 ? "slab of flat rows" : "slab of rows, launch kept");
    if (gy == 1)
      w->setOperand(0, da.idx(slabRows));
    return w;
  }
  note(rowsInY ? "slab of rows in grid y" : "slab of rows in grid x");
  OpBuilder pb(par);
  SmallVector<int64_t> gridExtents = rowsInY
                                         ? SmallVector<int64_t>{gx, slabRows}
                                         : SmallVector<int64_t>{slabRows};
  auto grid = affine::AffineParallelOp::create(
      pb, loc, TypeRange(), ArrayRef<arith::AtomicRMWKind>(), gridExtents);
  OpBuilder gb(grid.getBody()->getTerminator());
  auto block = affine::AffineParallelOp::create(
      gb, loc, TypeRange(), ArrayRef<arith::AtomicRMWKind>(),
      ArrayRef<int64_t>{bx});
  Block *inner = block.getBody();
  inner->getOperations().splice(
      inner->getTerminator()->getIterator(), par.getBody()->getOperations(),
      par.getBody()->begin(), par.getBody()->getTerminator()->getIterator());
  Value thread = block.getIVs()[0];
  Value column = thread;
  if (rowsInY) {
    OpBuilder cb = OpBuilder::atBlockBegin(inner);
    auto map = AffineMap::get(
        2, 0, getAffineDimExpr(0, ctx) * bx + getAffineDimExpr(1, ctx));
    column = affine::AffineApplyOp::create(
        cb, loc, map, ValueRange{grid.getIVs()[0], thread});
  }
  iv0.replaceAllUsesWith(grid.getIVs().back());
  par.getIVs()[1].replaceAllUsesWith(column);
  par.erase();
  SmallVector<int64_t> launch = rowsInY ? SmallVector<int64_t>{gx, slabRows, 1}
                                        : SmallVector<int64_t>{slabRows, 1, 1};
  for (auto [i, v] : llvm::enumerate(launch))
    w->setOperand(i, da.idx(v));
  return w;
}

void LoopEmitter::onStream(OpBuilder &b, Value stream,
                           function_ref<void(OpBuilder &)> launch) {
  Value token = enzymexla::StreamToTokenOp::create(
      b, loc, async::TokenType::get(ctx), stream);
  auto exec = async::ExecuteOp::create(b, loc, TypeRange(), ValueRange{token},
                                       ValueRange());
  Block *execBody = exec.getBody();
  if (execBody->empty() ||
      !execBody->back().hasTrait<OpTrait::IsTerminator>()) {
    OpBuilder yb = OpBuilder::atBlockEnd(execBody);
    async::YieldOp::create(yb, loc, ValueRange());
  }
  OpBuilder eb(execBody->getTerminator());
  launch(eb);
}

void LoopEmitter::launchSource(OpBuilder &b, const LaunchPlan &p, unsigned j,
                               Value tIndex, Value slab, Value stream,
                               const IRMapping *bases,
                               const Rotation *rotation) {
  if (!slab) {
    if (!stream) {
      cloneLaunch(b, j, tIndex, Value(), 0, bases, rotation);
      return;
    }
    onStream(b, stream, [&](OpBuilder &y) {
      cloneLaunch(y, j, tIndex, Value(), 0, bases, rotation);
    });
    return;
  }
  Arith a{b, loc};
  Value off = a.mul(slab, a.idx(p.slabRows));
  auto one = [&](OpBuilder &x, int64_t rows) {
    if (!stream) {
      cloneLaunch(x, j, tIndex, off, rows, bases, rotation);
      return;
    }
    onStream(x, stream, [&](OpBuilder &y) {
      cloneLaunch(y, j, tIndex, off, rows, bases, rotation);
    });
  };
  if (p.tailRows == p.slabRows) {
    one(b, p.slabRows);
    return;
  }
  note("shorter last slab");
  auto last = scf::IfOp::create(
      b, loc, a.cmp(arith::CmpIPredicate::eq, slab, a.idx(p.slabs - 1)),
      /*withElseRegion=*/true);
  OpBuilder tb(last.thenBlock()->getTerminator());
  one(tb, p.tailRows);
  OpBuilder eb(last.elseBlock()->getTerminator());
  one(eb, p.slabRows);
}

void LoopEmitter::emitCarryReadback(OpBuilder &b,
                                    const CarryReadback &readback, Value source) {
  auto copy = cast<enzymexla::MemcpyOp>(readback.op);
  IRMapping map;
  Value view = enzymexla::Pointer2MemrefOp::create(
      b, copy.getLoc(), copy.getSource().getType(), source);
  map.map(copy.getSource(), view);
  map.map(copy.getSize(), Arith{b, loc}.idx(readback.bytes));
  b.clone(*copy.getOperation(), map);
}

/// Each full `hostEvery` interval is its own arrangement, so no skewed band
/// spans the readback of its final version. The rest has no readback.
LogicalResult LoopEmitter::emitObservedSteps(OpBuilder &b, const Plan &plan) {
  const CarryReadback &readback = *plan.readback;
  const LaunchPlan &p = plan.arrangement;
  auto launch = [&](OpBuilder &x, unsigned j, Value tIndex, Value slab,
                    Value stream) {
    launchSource(x, p, j, tIndex, slab, stream);
  };
  note("publish the carry at each host readback");
  if (plan.state.hostEvery <= 0)
    return failure();
  Arith a{b, loc};
  Value period = a.idx(plan.state.hostEvery);
  Value full = arith::DivUIOp::create(b, loc, T, period);
  Value rest = arith::RemUIOp::create(b, loc, T, period);
  auto intervals = scf::ForOp::create(b, loc, a.idx(0), full, a.idx(1));
  OpBuilder ib(intervals.getBody()->getTerminator());
  Arith ia{ib, loc};
  Value first = ia.mul(intervals.getInductionVar(), period);
  if (failed(emitArrangement(ib, p, first, period, launch)))
    return failure();
  Value observed = ia.add(first, period);
  emitCarryReadback(ib, readback, bufAt(ib, observed));

  auto tail = scf::IfOp::create(
      b, loc, a.cmp(arith::CmpIPredicate::ne, rest, a.idx(0)), false);
  OpBuilder tb(tail.thenBlock()->getTerminator());
  Value tailStart = Arith{tb, loc}.mul(full, period);
  return emitArrangement(tb, p, tailStart, rest, launch);
}

//===----------------------------------------------------------------------===//
// The arrangement
//===----------------------------------------------------------------------===//

LogicalResult
LoopEmitter::emitArrangement(OpBuilder &b, const LaunchPlan &p, Value first,
                             Value steps, SlabLaunch launch,
                             function_ref<void(OpBuilder &, Value)> afterStep) {
  if (p.skewed) {
    if (afterStep || (first && p.protocol == Protocol::Graph))
      return failure();
    return emitSkewedSteps(b, p, first, steps, launch);
  }
  note(p.slabRows <= 0 ? "source order, whole domain" : "source order, slabs");
  if (afterStep)
    note("source order, after each step");
  Arith a{b, loc};
  auto tLoop = scf::ForOp::create(b, loc, a.idx(0), steps, a.idx(1));
  OpBuilder tb(tLoop.getBody()->getTerminator());
  Arith ta{tb, loc};
  Value step = tLoop.getInductionVar();
  for (unsigned j = 0; j < L.kernels.size(); ++j) {
    Value at = first ? ta.add(first, step) : step;
    if (p.slabRows <= 0) {
      launch(tb, j, at, Value(), Value());
      continue;
    }
    auto sLoop =
        scf::ForOp::create(tb, loc, ta.idx(0), ta.idx(p.slabs), ta.idx(1));
    OpBuilder sb(sLoop.getBody()->getTerminator());
    launch(sb, j, at, sLoop.getInductionVar(), Value());
  }
  if (afterStep)
    afterStep(tb, step);
  return success();
}

//===----------------------------------------------------------------------===//
// Time-skewed bands
//===----------------------------------------------------------------------===//

/// Wave `w` launches kernel `j` of step `i` on slab `w - q`, where phase
/// `q = i * m + j`. Slab `s` of phase `q` is capture node `q * slabs + s`,
/// and sink nodes follow. The first sink of a step waits for the last slab
/// of each `p.sinkWaits` kernel, whose slab-order edges cover the earlier
/// slabs, and each later sink for the previous one.
void LoopEmitter::emitBand(OpBuilder &b, const LaunchPlan &p, Value t0,
                           Value bandIters, Value stream, Value table,
                           SlabLaunch launch) {
  Arith a{b, loc};
  unsigned total = L.kernels.size();
  unsigned m = p.slabKernels ? p.slabKernels : total;
  int64_t nslab = p.slabs;
  Value waves = a.add(a.idx(nslab - 1), a.mul(bandIters, a.idx(m)));
  auto wLoop = scf::ForOp::create(b, loc, a.idx(0), waves, a.idx(1));
  OpBuilder wb(wLoop.getBody()->getTerminator());
  Arith wa{wb, loc};
  auto iLoop = scf::ForOp::create(wb, loc, wa.idx(0), bandIters, wa.idx(1));
  OpBuilder ib(iLoop.getBody()->getTerminator());
  Arith ia{ib, loc};
  Value i = iLoop.getInductionVar();
  for (unsigned j = 0; j < m; ++j) {
    Value q = ia.add(ia.mul(i, ia.idx(m)), ia.idx(j));
    Value s = ia.sub(wLoop.getInductionVar(), q);
    Value inRange = ia.andi(ia.ge(s, ia.idx(0)), ia.lt(s, ia.idx(nslab)));
    auto guard = scf::IfOp::create(ib, loc, inRange, /*withElse=*/false);
    OpBuilder gb(guard.thenBlock()->getTerminator());
    Arith ga{gb, loc};
    Value tIndex = ga.add(t0, i);
    if (!table) {
      launch(gb, j, tIndex, s, stream);
      continue;
    }
    int64_t phases = p.band * m;
    SmallVector<Value> ids;
    for (auto [dq, sigma] : p.edges[j]) {
      Value qp = ga.sub(q, ga.idx(dq));
      Value sp = ga.add(s, ga.idx(sigma));
      Value valid = ga.allOf({ga.ge(qp, ga.idx(0)), ga.lt(qp, ga.idx(phases)),
                              ga.ge(sp, ga.idx(0)), ga.lt(sp, ga.idx(nslab))});
      Value id = ga.add(ga.mul(qp, ga.idx(nslab)), sp);
      ids.push_back(ga.select(valid, id, ga.idx(-1)));
    }
    enzymexla::GPUCaptureDependenciesOp::create(gb, loc, stream, table, ids);
    launch(gb, j, tIndex, s, stream);
    enzymexla::GPUCaptureRecordOp::create(gb, loc, stream, table,
                                          ga.add(ga.mul(q, ga.idx(nslab)), s));
  }
  if (m == total)
    return;
  note("kernels after the slabs of a step");
  // The iteration whose last slab ran in this wave, if any.
  Value done = wa.sub(wLoop.getInductionVar(), wa.idx(m - 1 + nslab - 1));
  Value whole = wa.cmp(arith::CmpIPredicate::eq,
                       wa.rems(done, wa.idx(m)), wa.idx(0));
  Value ended = wa.divs(done, wa.idx(m));
  auto finished = scf::IfOp::create(
      wb, loc,
      wa.allOf({wa.ge(done, wa.idx(0)), whole, wa.lt(ended, bandIters)}), false);
  OpBuilder fb(finished.thenBlock()->getTerminator());
  Arith fa{fb, loc};
  Value tIndex = fa.add(t0, ended);
  int64_t sinkBase = p.band * m * nslab;
  int64_t sinks = total - m;
  for (unsigned j = m; j < total; ++j) {
    if (!table) {
      launch(fb, j, tIndex, Value(), stream);
      continue;
    }
    SmallVector<Value> deps;
    if (j == m) {
      for (unsigned w : p.sinkWaits) {
        Value phase = fa.add(fa.mul(ended, fa.idx(m)), fa.idx(w));
        deps.push_back(fa.add(fa.mul(phase, fa.idx(nslab)), fa.idx(nslab - 1)));
      }
    } else {
      deps.push_back(fa.add(fa.idx(sinkBase),
                            fa.add(fa.mul(ended, fa.idx(sinks)),
                                   fa.idx(j - 1 - m))));
    }
    enzymexla::GPUCaptureDependenciesOp::create(fb, loc, stream, table, deps);
    launch(fb, j, tIndex, Value(), stream);
    enzymexla::GPUCaptureRecordOp::create(
        fb, loc, stream, table,
        fa.add(fa.idx(sinkBase),
               fa.add(fa.mul(ended, fa.idx(sinks)), fa.idx(j - m))));
  }
}

Value LoopEmitter::captureBand(OpBuilder &b, const LaunchPlan &p,
                               Value stream, SlabLaunch launch) {
  auto ptr = LLVM::LLVMPointerType::get(ctx);
  Arith ca{b, loc};
  unsigned total = L.kernels.size();
  unsigned m = p.slabKernels ? p.slabKernels : total;
  int64_t nodes = p.band * m * p.slabs + p.band * (total - m);
  Value count = LLVM::ConstantOp::create(b, loc, b.getI64Type(),
                                         b.getI64IntegerAttr(nodes));
  Value table = LLVM::AllocaOp::create(b, loc, ptr, ptr, count);
  Value null = LLVM::ZeroOp::create(b, loc, ptr);
  auto clear = scf::ForOp::create(b, loc, ca.idx(0), ca.idx(nodes), ca.idx(1));
  {
    OpBuilder ib(clear.getBody()->getTerminator());
    Value at = LLVM::GEPOp::create(
        ib, loc, ptr, ptr, table,
        ValueRange{arith::IndexCastOp::create(ib, loc, ib.getI64Type(),
                                              clear.getInductionVar())});
    LLVM::StoreOp::create(ib, loc, null, at);
  }
  auto capture = enzymexla::GPUGraphCaptureOp::create(b, loc, stream);
  {
    OpBuilder gb(capture.getRegion().front().getTerminator());
    Arith ga{gb, loc};
    emitBand(gb, p, ga.idx(0), ga.idx(p.band), stream, table, launch);
  }
  return capture.getGraph();
}

LogicalResult LoopEmitter::emitSkewedSteps(OpBuilder &b, const LaunchPlan &p,
                                           Value first, Value steps,
                                           SlabLaunch launch) {
  Arith a{b, loc};
  Value band = a.idx(p.band);
  Value full = arith::DivUIOp::create(b, loc, steps, band);
  Value rem = arith::RemUIOp::create(b, loc, steps, band);
  Value fullIters = a.mul(full, band);
  Value start = first ? first : a.idx(0);
  note("skewed bands, shorter last band");
  if (p.protocol == Protocol::Stream) {
    note("skewed bands, stream");
    auto bandLoop = scf::ForOp::create(b, loc, a.idx(0), full, a.idx(1));
    {
      OpBuilder bb(bandLoop.getBody()->getTerminator());
      Arith ba{bb, loc};
      emitBand(bb, p, ba.add(start, ba.mul(bandLoop.getInductionVar(), band)),
               band, Value(), Value(), launch);
    }
    auto tail = scf::IfOp::create(
        b, loc, a.cmp(arith::CmpIPredicate::ugt, rem, a.idx(0)), false);
    OpBuilder tb(tail.thenBlock()->getTerminator());
    Arith ta{tb, loc};
    emitBand(tb, p, ta.add(start, fullIters), rem, Value(), Value(), launch);
    return success();
  }
  if (first)
    return failure();

  note("skewed bands, graph");
  // Full bands hold an even number of steps, so they start on the same
  // buffers and replay one graph. From a stream, capture or replay failure
  // on, bands launch directly. Runtime errors pending before it stay pending.
  auto ptr = LLVM::LLVMPointerType::get(ctx);
  Type i1 = b.getI1Type();
  Value null = LLVM::ZeroOp::create(b, loc, ptr);
  auto exists = [&](OpBuilder &x, Value v) -> Value {
    return LLVM::ICmpOp::create(x, loc, LLVM::ICmpPredicate::ne, v, null);
  };
  auto negate = [&](OpBuilder &x, Value v) -> Value {
    return arith::XOrIOp::create(x, loc, v,
                                 arith::ConstantIntOp::create(x, loc, 1, 1));
  };
  // Synchronize prior work before using the non-blocking stream.
  Value created = enzymexla::GPUStreamCreateOp::create(b, loc, ptr);
  Value haveCreated = exists(b, created);
  Value haveStream;
  {
    auto sync = scf::IfOp::create(b, loc, TypeRange{i1}, haveCreated,
                                  /*withElseRegion=*/true);
    OpBuilder sb = OpBuilder::atBlockEnd(sync.thenBlock());
    Value done = enzymexla::GPUDeviceSynchronizeOp::create(sb, loc, i1);
    scf::YieldOp::create(sb, loc, done);
    OpBuilder eb = OpBuilder::atBlockEnd(sync.elseBlock());
    scf::YieldOp::create(eb, loc, arith::ConstantIntOp::create(eb, loc, 0, 1)
                                      .getResult());
    haveStream = sync.getResult(0);
    auto drop = scf::IfOp::create(
        b, loc, a.andi(haveCreated, negate(b, haveStream)), false);
    OpBuilder db(drop.thenBlock()->getTerminator());
    enzymexla::GPUStreamDestroyOp::create(db, loc, created);
  }
  Value stream = a.select(haveStream, created, null);
  auto hasFull = scf::IfOp::create(
      b, loc, a.cmp(arith::CmpIPredicate::ugt, full, a.idx(0)), false);
  {
    OpBuilder fb(hasFull.thenBlock()->getTerminator());
    auto captured = scf::IfOp::create(fb, loc, TypeRange{ptr}, haveStream,
                                      /*withElseRegion=*/true);
    {
      OpBuilder cb = OpBuilder::atBlockEnd(captured.thenBlock());
      scf::YieldOp::create(cb, loc, captureBand(cb, p, stream, launch));
    }
    {
      OpBuilder eb = OpBuilder::atBlockEnd(captured.elseBlock());
      scf::YieldOp::create(eb, loc, null);
    }
    Value graph = captured.getResult(0);
    Value haveGraph = exists(fb, graph);
    Arith fa{fb, loc};
    auto bands = scf::ForOp::create(fb, loc, fa.idx(0), full, fa.idx(1),
                                    ValueRange{haveGraph});
    {
      OpBuilder lb = OpBuilder::atBlockEnd(bands.getBody());
      Value useGraph = bands.getRegionIterArg(0);
      auto replay = scf::IfOp::create(lb, loc, TypeRange{i1}, useGraph,
                                      /*withElseRegion=*/true);
      {
        OpBuilder rb = OpBuilder::atBlockEnd(replay.thenBlock());
        scf::YieldOp::create(
            rb, loc,
            enzymexla::GPUGraphLaunchOp::create(rb, loc, i1, graph, stream)
                .getResult());
        OpBuilder nb = OpBuilder::atBlockEnd(replay.elseBlock());
        scf::YieldOp::create(nb, loc, useGraph);
      }
      Value launched = replay.getResult(0);
      auto plain = scf::IfOp::create(lb, loc, negate(lb, launched), false);
      {
        OpBuilder pb(plain.thenBlock()->getTerminator());
        Arith pa{pb, loc};
        emitBand(pb, p, pa.mul(bands.getInductionVar(), band), band, stream,
                 Value(), launch);
      }
      scf::YieldOp::create(lb, loc, launched);
    }
    auto release = scf::IfOp::create(fb, loc, haveGraph, false);
    OpBuilder rb(release.thenBlock()->getTerminator());
    enzymexla::GPUGraphDestroyOp::create(rb, loc, graph);
  }
  auto tail = scf::IfOp::create(
      b, loc, a.cmp(arith::CmpIPredicate::ugt, rem, a.idx(0)), false);
  {
    OpBuilder tb(tail.thenBlock()->getTerminator());
    emitBand(tb, p, fullIters, rem, stream, Value(), launch);
  }
  {
    auto done = scf::IfOp::create(b, loc, haveStream, false);
    OpBuilder db(done.thenBlock()->getTerminator());
    enzymexla::GPUStreamSynchronizeOp::create(db, loc, stream);
    enzymexla::GPUStreamDestroyOp::create(db, loc, stream);
  }
  return success();
}
