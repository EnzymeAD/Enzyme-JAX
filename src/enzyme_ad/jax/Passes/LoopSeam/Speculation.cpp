//===- Speculation.cpp - Speculative bands across an exit decision --------===//
//===----------------------------------------------------------------------===//
//
// Speculation launches iterations in bands and reads a band's exit decisions
// back together. If a buffer allocation fails, the source loop runs.
//
// Realizer::speculation in Realize.cpp restates these rules for the checks,
// which see only that copy, and estimateRun and graphCaptureBands price
// them. A change must reach all of them, as no lit test compares them.
//
//  1. Bands start at multiples of the even horizon h and run min(h, N - t0)
//     iterations for trip count N. The realization, not knowing N, runs the
//     band holding a stop for h iterations.
//  2. The checkpoint memory is filled from buffer 0 once before band 0, so
//     its slots no iteration writes match buffer 0. With firstAlone, the
//     fill follows iteration 0 and happens only if the run goes on.
//  3. A band keeps its entry version in its entry buffer and writes its later
//     even versions, if any, to the other of buffer 0 and the checkpoint
//     memory, where the next band then starts. Odd versions use buffer 1.
//  4. With firstAlone, band 0 runs iteration 0 and reads its decision before
//     the rest of the band, which it skips if that decision ends the run.
//     All of band 0 runs over the whole domain and is never captured.
//  5. Over a graph, a full band from captureStart on replays the graph
//     captured once for its entry buffer. Other bands run as plain launches
//     over the whole domain, or with plainOverSlabs over the slabs on the
//     default stream. No graph is used after a refused capture or replay.
//  6. The band holding the stop runs to its end. If the stop precedes its
//     last iteration, the entry version is copied back to buffer 0 if it is
//     in the checkpoint memory, and the source kernels replay the band
//     through the stop. After the bands, the last even version goes back
//     likewise.
//
//===----------------------------------------------------------------------===//

#include "src/enzyme_ad/jax/Passes/LoopSeam/LoopSeam.h"
#include "src/enzyme_ad/jax/Passes/LoopSeam/LoopSeamEmit.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "src/enzyme_ad/jax/Dialect/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Ops.h"

using namespace mlir;
using namespace mlir::enzyme;
using namespace mlir::enzyme::loopseam;

/// Plans whole-domain (G) or skewed slab (L2) speculation. L2 runs an
/// iteration's slabView kernels before its whole-domain sinks.
Plan mlir::enzyme::loopseam::buildSpeculationPlan(const LoopInfo &L,
                                                  const Candidate &c,
                                                  const Target &t) {
  Plan plan;
  if (c.iota == Construction::L2) {
    LoopInfo view = slabView(L);
    plan = buildLaunchPlan(view, c, t);
    LaunchPlan &a = plan.arrangement;
    if (view.kernels.size() < L.kernels.size()) {
      unsigned m = view.kernels.size();
      a.slabKernels = m;
      // The first sink waits for the last slab of each phase in sinkWaits.
      // Slab-order edges make that slab wait for the rest of its phase.
      SmallVector<bool> sinkReads(L.bases.size(), false);
      for (unsigned j = m; j < L.kernels.size(); ++j)
        for (const Access &x : L.kernels[j].accesses)
          if (!x.write)
            sinkReads[x.base] = true;
      for (unsigned j = 0; j < m; ++j)
        if (j == m - 1 ||
            llvm::any_of(L.kernels[j].accesses, [&](const Access &x) {
              return x.write && sinkReads[x.base];
            }))
          a.sinkWaits.push_back(j);
      std::pair<int64_t, int64_t> order = {0, -1};
      if (a.edges.size() == m)
        for (unsigned j : a.sinkWaits)
          if (!llvm::is_contained(a.edges[j], order)) {
            a.edges[j].push_back(order);
            llvm::sort(a.edges[j]);
          }
    }
  }
  plan.sigma = c;
  SpeculationPlan p;
  p.horizon = c.horizon;
  // Without a bounded state, checkpointBytes stays 0, which the checks reject.
  if (L.hasState)
    if (std::optional<int64_t> bytes = L.rangeBytes(L.state[0])) {
      p.checkpointLo = L.byteRange[L.state[0]].first;
      p.checkpointBytes = *bytes;
    }
  p.recordBytes = L.readbackBytes;
  p.wholeGraph = c.iota == Construction::G && c.protocol == Protocol::Graph;
  plan.control = p;
  return plan;
}

static MemRefType deviceBytes(MLIRContext *ctx) {
  return MemRefType::get({ShapedType::kDynamic}, IntegerType::get(ctx, 8),
                         MemRefLayoutAttrInterface(),
                         IntegerAttr::get(IntegerType::get(ctx, 64), 1));
}

/// Bytes of one copy of `base`, or 0 if unbounded. The checks reject 0.
static int64_t spanOf(const LoopInfo &L, unsigned base) {
  return L.rangeBytes(base).value_or(0);
}

/// The records hold a band's decisions and, in a skewed plan, serve as the
/// readback base's per-iteration copies.
SmallVector<SpeculationBuffer>
mlir::enzyme::loopseam::speculationBuffers(const LoopInfo &L,
                                           const Plan &plan) {
  SmallVector<SpeculationBuffer> buffers;
  const SpeculationPlan *sp = plan.speculation();
  if (!sp)
    return buffers;
  buffers.push_back(
      {SpeculationBuffer::Records, 0, sp->horizon * sp->recordBytes});
  buffers.push_back({SpeculationBuffer::Checkpoint, 0, sp->checkpointBytes});
  if (plan.arrangement.skewed)
    for (unsigned base : L.privateBases)
      if (base != L.readbackBase)
        buffers.push_back(
            {SpeculationBuffer::Copies, base, sp->horizon * spanOf(L, base)});
  return buffers;
}

Value LoopEmitter::acquire(OpBuilder &b, const Plan &plan, Value when) {
  SmallVector<SpeculationBuffer> buffers = speculationBuffers(L, plan);
  if (buffers.empty())
    return Value();
  auto devicePtr = LLVM::LLVMPointerType::get(ctx, 1);
  auto taking = scf::IfOp::create(
      b, loc, SmallVector<Type>(buffers.size(), devicePtr), when,
      /*withElseRegion=*/true);
  {
    OpBuilder tb = OpBuilder::atBlockEnd(taking.thenBlock());
    Arith ta{tb, loc};
    SmallVector<Value> taken;
    for (const SpeculationBuffer &buffer : buffers)
      taken.push_back(enzymexla::GPUTryAllocOp::create(tb, loc, devicePtr,
                                                       ta.idx(buffer.bytes)));
    scf::YieldOp::create(tb, loc, taken);
    OpBuilder eb = OpBuilder::atBlockEnd(taking.elseBlock());
    Value none = LLVM::ZeroOp::create(eb, loc, devicePtr);
    scf::YieldOp::create(eb, loc, SmallVector<Value>(buffers.size(), none));
  }
  Arith a{b, loc};
  Value null = LLVM::ZeroOp::create(b, loc, devicePtr);
  Value all;
  for (auto [buffer, p] : llvm::zip(buffers, taking.getResults())) {
    if (buffer.kind == SpeculationBuffer::Records)
      records = p;
    else if (buffer.kind == SpeculationBuffer::Checkpoint)
      scratch = p;
    else
      privateCopies.push_back({buffer.base, p});
    Value ok = LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::ne, p, null);
    all = all ? a.andi(all, ok) : ok;
  }
  return all;
}

void LoopEmitter::release(OpBuilder &b) {
  SmallVector<Value> taken = {records, scratch};
  for (auto [base, copies] : privateCopies)
    taken.push_back(copies);
  for (Value p : taken) {
    if (!p)
      continue;
    Value view =
        enzymexla::Pointer2MemrefOp::create(b, loc, deviceBytes(ctx), p);
    gpu::DeallocOp::create(b, loc, Type(), ValueRange(), view);
  }
}

FailureOr<SmallVector<Value>> LoopEmitter::cloneHostCode(OpBuilder &kb,
                                                         Value iv,
                                                         ValueRange args,
                                                         Value recorded) {
  Block *loopBody = &L.loop->getRegion(0).front();
  Value hostDst = cast<enzymexla::MemcpyOp>(L.readback).getTarget();
  IRMapping map;
  map.map(loopBody->getArgument(0), iv);
  for (auto [from, to] : llvm::zip(loopBody->getArguments().drop_front(), args))
    map.map(from, to);
  SmallVector<Operation *> clones;
  for (Operation &op : loopBody->without_terminator())
    clones.push_back(kb.clone(op, map));
  SmallVector<Operation *> drop, loads;
  for (Operation *op : clones)
    op->walk([&](Operation *inner) {
      if (isa<enzymexla::GPUWrapperOp, enzymexla::MemcpyOp>(inner))
        drop.push_back(inner);
      else if (recorded && isa<affine::AffineLoadOp, memref::LoadOp>(inner) &&
               inner->getOperand(0) == hostDst)
        loads.push_back(inner);
    });
  for (Operation *ld : loads) {
    ld->getResult(0).replaceAllUsesWith(recorded);
    ld->erase();
  }
  for (Operation *op : drop) {
    if (!op->use_empty())
      return failure();
    op->erase();
  }
  SmallVector<Value> next;
  for (Value v : loopBody->getTerminator()->getOperands())
    next.push_back(map.lookupOrDefault(v));
  return next;
}

/// Skewed bands overlap iterations, so each iteration writes its own copy of
/// every private base, the decision included. Graph replay runs on the
/// default stream to order it with the copies back and the host readback.
FailureOr<SmallVector<Value>> LoopEmitter::emitSpeculation(OpBuilder &b,
                                                           const Plan &plan) {
  const SpeculationPlan *control = plan.speculation();
  const LaunchPlan &arrangement = plan.arrangement;
  bool slabs = arrangement.skewed;
  bool inPlace = plan.state.recordsInPlace;
  if (!control || plan.temporal() || (!slabs && arrangement.slabRows > 0))
    return failure();
  if (!plan.state.checkpointRotation)
    return failure();
  const SpeculationPlan &sp = *control;
  if (!records || !scratch)
    return failure();
  Arith a{b, loc};
  auto devicePtr = LLVM::LLVMPointerType::get(ctx, 1);
  ValueRange inits;
  Value lb;
  if (auto sf = dyn_cast<scf::ForOp>(L.loop)) {
    inits = sf.getInitArgs();
    lb = sf.getLowerBound();
  } else {
    auto af = cast<affine::AffineForOp>(L.loop);
    inits = af.getInits();
    lb = affine::AffineApplyOp::create(b, loc, af.getLowerBoundMap(),
                                       af.getLowerBoundOperands());
  }
  auto readback = cast<enzymexla::MemcpyOp>(L.readback);
  Value hostDst = readback.getTarget();
  auto srcType = cast<MemRefType>(readback.getSource().getType());
  Type elem = srcType.getElementType();
  int64_t eb = sp.recordBytes;
  int64_t h = sp.horizon;
  int64_t lo = sp.checkpointLo;
  int64_t ckBytes = sp.checkpointBytes;
  auto copy = [&](OpBuilder &x, Value dst, Value src, Value bytes) {
    enzymexla::MemcpyOp::create(x, loc, Type(), ValueRange(), dst, src, bytes);
  };
  auto moved = [&](OpBuilder &x, Value base, Value offset, Type like) -> Value {
    Value at = arith::IndexCastOp::create(x, loc, x.getI64Type(), offset);
    Value p = LLVM::GEPOp::create(x, loc, base.getType(), x.getI8Type(), base,
                                  ValueRange{at});
    if (p.getType() != like)
      p = LLVM::AddrSpaceCastOp::create(x, loc, like, p);
    return p;
  };
  auto bytesAt = [&](OpBuilder &x, Value base, int64_t offset) -> Value {
    Value p = base;
    if (offset) {
      // GEP constant indices have 32 bits, so the offset goes in as a value.
      Value at = LLVM::ConstantOp::create(x, loc, x.getI64Type(),
                                          x.getI64IntegerAttr(offset));
      p = LLVM::GEPOp::create(x, loc, LLVM::LLVMPointerType::get(ctx),
                              x.getI8Type(), base,
                              ArrayRef<LLVM::GEPArg>{LLVM::GEPArg(at)});
    }
    return enzymexla::Pointer2MemrefOp::create(x, loc, deviceBytes(ctx), p);
  };
  Value srcView = enzymexla::Pointer2MemrefOp::create(b, loc, srcType,
                                                      L.bases[L.readbackBase]);
  Value scratchView =
      enzymexla::Pointer2MemrefOp::create(b, loc, deviceBytes(ctx), scratch);
  Value hostRecords =
      memref::AllocaOp::create(b, loc, MemRefType::get({h}, elem));

  SmallVector<std::pair<unsigned, Value>> copies(privateCopies);
  if (slabs)
    copies.push_back({L.readbackBase, records});
  auto privateBases = [&](OpBuilder &x, Value tIndex, Value origin,
                          IRMapping &map) {
    Arith xa{x, loc};
    Value slot = xa.sub(tIndex, origin);
    for (auto [base, buffer] : copies) {
      int64_t span = spanOf(L, base);
      int64_t baseLo = L.byteRange[base].first;
      Value offset = xa.sub(xa.mul(slot, xa.idx(span)), xa.idx(baseLo));
      map.map(L.bases[base], moved(x, buffer, offset, L.bases[base].getType()));
    }
  };
  auto launchFrom = [&](Value origin, const Rotation *rotation) {
    return [&, origin, rotation](OpBuilder &x, unsigned j, Value tIndex,
                                 Value slab, Value stream) {
      IRMapping map;
      privateBases(x, tIndex, origin, map);
      launchSource(x, arrangement, j, tIndex, slab, stream, &map, rotation);
    };
  };

  bool overGraph =
      (slabs && arrangement.protocol == Protocol::Graph) || sp.wholeGraph;
  if (sp.wholeGraph && !inPlace)
    return failure();
  auto ptr = LLVM::LLVMPointerType::get(ctx);
  Value noGraph = LLVM::ZeroOp::create(b, loc, ptr);
  // Plain bands run `whole` or `onStream`. checkSourceReach checks the
  // skewed order of every slab plan, graph plans included.
  LaunchPlan whole;
  LaunchPlan onStream = arrangement;
  onStream.protocol = Protocol::Stream;
  bool plainOverSlabs = slabs && sp.plainOverSlabs;

  // One fill per run suffices because every iteration writes the same bytes
  // (writesFixed) and reads only bytes it wrote first (replayable).
  if (slabs && plan.state.fillCopies && !privateCopies.empty()) {
    note("private copies filled from their bases");
    auto fill = scf::ForOp::create(b, loc, a.idx(0), a.idx(h), a.idx(1));
    OpBuilder fb(fill.getBody()->getTerminator());
    Arith fa{fb, loc};
    for (auto [base, buffer] : privateCopies) {
      int64_t span = spanOf(L, base);
      Value to = moved(fb, buffer, fa.mul(fill.getInductionVar(), fa.idx(span)),
                       devicePtr);
      Value dst =
          enzymexla::Pointer2MemrefOp::create(fb, loc, deviceBytes(ctx), to);
      Value src = bytesAt(fb, L.bases[base], L.byteRange[base].first);
      copy(fb, dst, src, fa.idx(span));
    }
  }

  // Rules 2, 3 and 6.
  note("checkpoint by rotation");
  auto isEvenBuffer = [&](OpBuilder &x, Value buffer) -> Value {
    return LLVM::ICmpOp::create(x, loc, LLVM::ICmpPredicate::eq, buffer, P[0]);
  };
  auto negate = [&](OpBuilder &x, Value v) -> Value {
    return arith::XOrIOp::create(x, loc, v,
                                 arith::ConstantIntOp::create(x, loc, 1, 1));
  };
  auto recordAt = [&](OpBuilder &rb, Value i) {
    Arith ra{rb, loc};
    Value slot = LLVM::GEPOp::create(
        rb, loc, devicePtr, rb.getI8Type(), records,
        ValueRange{arith::IndexCastOp::create(rb, loc, rb.getI64Type(),
                                              ra.mul(i, ra.idx(eb)))});
    copy(rb, enzymexla::Pointer2MemrefOp::create(rb, loc, srcType, slot),
         srcView, ra.idx(eb));
  };
  // A whole-domain band from `origin`. `rotation` is null before the bands.
  auto wholeFrom = [&](Value origin, const Rotation *rotation) {
    return [&, origin, rotation](OpBuilder &x, unsigned j, Value tIndex,
                                 Value slab, Value stream) {
      IRMapping map;
      if (inPlace) {
        Arith xa{x, loc};
        Value base = L.bases[L.readbackBase];
        map.map(base,
                moved(x, records, xa.mul(xa.sub(tIndex, origin), xa.idx(eb)),
                      base.getType()));
      }
      launchSource(x, whole, j, tIndex, slab, stream, &map, rotation);
    };
  };

  // Rule 4. Buffer 0 still holds F^0. This host code only sets goesOn, and
  // the band loop evaluates iteration 0 again.
  Value goesOn;
  if (plan.state.firstAlone) {
    note("the first iteration alone, its decision read first");
    auto first = wholeFrom(a.idx(0), nullptr);
    function_ref<void(OpBuilder &, Value)> record = nullptr;
    if (!inPlace)
      record = recordAt;
    if (failed(emitArrangement(b, whole, a.idx(0), a.idx(1), first, record)))
      return failure();
    Value firstRecord =
        memref::AllocaOp::create(b, loc, MemRefType::get({1}, elem));
    copy(b, firstRecord,
         enzymexla::Pointer2MemrefOp::create(b, loc, srcType, records),
         a.idx(eb));
    Value recorded =
        memref::LoadOp::create(b, loc, firstRecord, ValueRange{a.idx(0)});
    FailureOr<SmallVector<Value>> next = cloneHostCode(b, lb, inits, recorded);
    if (failed(next))
      return failure();
    goesOn = a.andi((*next)[L.activeArg],
                    a.cmp(arith::CmpIPredicate::ult, a.idx(1), T));
    auto fill = scf::IfOp::create(b, loc, goesOn, false);
    OpBuilder fb(fill.thenBlock()->getTerminator());
    Arith fa{fb, loc};
    copy(fb, scratchView, bytesAt(fb, P[0], lo), fa.idx(ckBytes));
  } else {
    copy(b, scratchView, bytesAt(b, P[0], lo), a.idx(ckBytes));
  }
  Value third = moved(b, scratch, a.sub(a.idx(0), a.idx(lo)), P[0].getType());

  // The band loop carries t0, the graphs for entry buffer 0 and the
  // checkpoint memory (null until captured), `live`, `cur` and the args.
  SmallVector<Value> initVals = {a.idx(0), noGraph, noGraph,
                                 arith::ConstantIntOp::create(b, loc, 1, 1),
                                 P[0]};
  llvm::append_range(initVals, inits);
  SmallVector<Type> types = llvm::to_vector(ValueRange(initVals).getTypes());
  auto bands = scf::WhileOp::create(b, loc, types, initVals);
  {
    Block *before = b.createBlock(&bands.getBefore(), {}, types,
                                  SmallVector<Location>(types.size(), loc));
    OpBuilder bb = OpBuilder::atBlockEnd(before);
    Arith ba{bb, loc};
    Value t0 = before->getArgument(0);
    Value more = ba.andi(ba.cmp(arith::CmpIPredicate::ult, t0, T),
                         before->getArgument(5 + L.activeArg));
    scf::ConditionOp::create(bb, loc, more, before->getArguments());
  }
  Block *after = b.createBlock(&bands.getAfter(), {}, types,
                               SmallVector<Location>(types.size(), loc));
  OpBuilder db = OpBuilder::atBlockEnd(after);
  Arith da{db, loc};
  Value t0 = after->getArgument(0);
  Value graphA = after->getArgument(1), graphC = after->getArgument(2);
  Value live = after->getArgument(3);
  Value cur = after->getArgument(4);
  ValueRange args = after->getArguments().drop_front(5);
  Value band = arith::MinUIOp::create(db, loc, da.sub(T, t0), da.idx(h));
  // Rule 4.
  Value skip, atStart;
  if (goesOn) {
    atStart = da.cmp(arith::CmpIPredicate::eq, t0, da.idx(0));
    skip = da.select(atStart, da.idx(1), da.idx(0));
    band = da.select(da.andi(atStart, negate(db, goesOn)), da.idx(1), band);
  }

  note("speculative bands");
  Value other =
      LLVM::SelectOp::create(db, loc, isEvenBuffer(db, cur), third, P[0]);
  Rotation rotation{t0, cur, other};
  Value isA = isEvenBuffer(db, cur);
  Value graphIn = LLVM::SelectOp::create(db, loc, isA, graphA, graphC);
  Value graphOut = graphIn, liveOut = live;
  auto recordBack = [&](OpBuilder &x) {
    Arith xa{x, loc};
    Value last = xa.mul(xa.sub(band, xa.idx(1)), xa.idx(eb));
    Value dst = bytesAt(x, L.bases[L.readbackBase], 0);
    Value src = enzymexla::Pointer2MemrefOp::create(
        x, loc, deviceBytes(ctx), moved(x, records, last, devicePtr));
    copy(x, dst, src, xa.idx(eb));
  };
  auto wholeBand = [&](OpBuilder &x) -> LogicalResult {
    Arith xa{x, loc};
    Value from = skip ? xa.add(t0, skip) : t0;
    Value steps = skip ? xa.sub(band, skip) : band;
    auto launch = wholeFrom(t0, &rotation);
    auto recordSkipped = [&](OpBuilder &rb, Value i) {
      recordAt(rb, skip ? Arith{rb, loc}.add(i, skip) : i);
    };
    function_ref<void(OpBuilder &, Value)> record = nullptr;
    if (!inPlace)
      record = recordSkipped;
    if (failed(emitArrangement(x, whole, from, steps, launch, record)))
      return failure();
    if (inPlace) {
      note("decisions written into their records");
      recordBack(x);
    }
    return success();
  };
  auto writeBack = [&](OpBuilder &x) {
    Arith xa{x, loc};
    Value last = xa.sub(band, xa.idx(1));
    for (auto [base, buffer] : copies) {
      int64_t span = spanOf(L, base);
      int64_t baseLo = L.byteRange[base].first;
      Value from = moved(x, buffer, xa.mul(last, xa.idx(span)), devicePtr);
      Value dst = bytesAt(x, L.bases[base], baseLo);
      Value src =
          enzymexla::Pointer2MemrefOp::create(x, loc, deviceBytes(ctx), from);
      copy(x, dst, src, xa.idx(span));
    }
  };
  auto skewed = [&](OpBuilder &x) -> LogicalResult {
    auto launch = launchFrom(t0, &rotation);
    if (failed(emitArrangement(x, onStream, t0, band, launch)))
      return failure();
    writeBack(x);
    return success();
  };
  auto slabBand = [&](OpBuilder &x) -> LogicalResult {
    if (!goesOn)
      return skewed(x);
    auto first = scf::IfOp::create(x, loc, atStart, /*withElseRegion=*/true);
    OpBuilder fb(first.thenBlock()->getTerminator());
    if (failed(wholeBand(fb)))
      return failure();
    OpBuilder sb(first.elseBlock()->getTerminator());
    return skewed(sb);
  };
  if (!slabs && !overGraph) {
    if (failed(wholeBand(db)))
      return failure();
  } else if (!overGraph) {
    if (failed(slabBand(db)))
      return failure();
  } else {
    if (plainOverSlabs)
      note("speculative bands, graph captured after bands over slabs on the "
           "stream");
    else
      note("speculative bands, graph captured after bands over the whole "
           "domain");
    Value full = da.cmp(arith::CmpIPredicate::eq, band, da.idx(h));
    Value null = LLVM::ZeroOp::create(db, loc, ptr);
    auto isNull = [&](OpBuilder &x, Value v) -> Value {
      return LLVM::ICmpOp::create(x, loc, LLVM::ICmpPredicate::eq, v, null);
    };
    // Capture when due (rules 4 and 5).
    Value due = da.allOf({live, isNull(db, graphIn), full,
                          da.ge(t0, da.idx(captureStart(plan)))});
    auto capture = scf::IfOp::create(db, loc, TypeRange{ptr}, due,
                                     /*withElseRegion=*/true);
    {
      OpBuilder cb = OpBuilder::atBlockEnd(capture.thenBlock());
      Value created = enzymexla::GPUStreamCreateOp::create(cb, loc, ptr);
      Value haveStream =
          LLVM::ICmpOp::create(cb, loc, LLVM::ICmpPredicate::ne, created, null);
      auto captured = scf::IfOp::create(cb, loc, TypeRange{ptr}, haveStream,
                                        /*withElseRegion=*/true);
      {
        OpBuilder gb = OpBuilder::atBlockEnd(captured.thenBlock());
        Arith ga{gb, loc};
        Value zero = ga.idx(0);
        Rotation fromZero{zero, cur, other};
        Value g;
        if (slabs) {
          auto launch = launchFrom(zero, &fromZero);
          g = captureBand(gb, arrangement, created, launch);
        } else {
          note("bands over the whole domain captured into a graph");
          auto inRecords = wholeFrom(zero, &fromZero);
          auto onCreated = [&](OpBuilder &y, unsigned j, Value tIndex,
                               Value slab, Value) {
            inRecords(y, j, tIndex, slab, created);
          };
          auto capturing =
              enzymexla::GPUGraphCaptureOp::create(gb, loc, created);
          OpBuilder in(capturing.getRegion().front().getTerminator());
          if (failed(emitArrangement(in, whole, Value(), Arith{in, loc}.idx(h),
                                     onCreated)))
            return failure();
          g = capturing.getGraph();
        }
        enzymexla::GPUStreamDestroyOp::create(gb, loc, created);
        scf::YieldOp::create(gb, loc, g);
        OpBuilder eb = OpBuilder::atBlockEnd(captured.elseBlock());
        scf::YieldOp::create(eb, loc, null);
      }
      scf::YieldOp::create(cb, loc, captured.getResult(0));
      OpBuilder kb = OpBuilder::atBlockEnd(capture.elseBlock());
      scf::YieldOp::create(kb, loc, graphIn);
    }
    graphOut = capture.getResult(0);
    Value refused = da.andi(due, isNull(db, graphOut));
    Value usable = da.allOf(
        {full, live, negate(db, isNull(db, graphOut)), negate(db, refused)});
    auto replay = scf::IfOp::create(db, loc, TypeRange{db.getI1Type()}, usable,
                                    /*withElseRegion=*/true);
    {
      OpBuilder rb = OpBuilder::atBlockEnd(replay.thenBlock());
      Value nullStream = LLVM::ZeroOp::create(rb, loc, ptr);
      scf::YieldOp::create(rb, loc,
                           enzymexla::GPUGraphLaunchOp::create(
                               rb, loc, rb.getI1Type(), graphOut, nullStream)
                               .getResult());
      OpBuilder nb = OpBuilder::atBlockEnd(replay.elseBlock());
      scf::YieldOp::create(
          nb, loc, arith::ConstantIntOp::create(nb, loc, 0, 1).getResult());
    }
    Value replayed = replay.getResult(0);
    auto split = scf::IfOp::create(db, loc, replayed, /*withElseRegion=*/true);
    {
      OpBuilder yb(split.thenBlock()->getTerminator());
      if (slabs)
        writeBack(yb);
      else
        recordBack(yb);
      OpBuilder nb(split.elseBlock()->getTerminator());
      if (failed(plainOverSlabs ? slabBand(nb) : wholeBand(nb)))
        return failure();
    }
    // Rule 5. After a refused capture or replay, `live` stays false.
    Value replayRefused = da.andi(usable, negate(db, replayed));
    liveOut = da.andi(live, negate(db, da.ori(refused, replayRefused)));
  }
  Value graphAOut = LLVM::SelectOp::create(db, loc, isA, graphOut, graphA);
  Value graphCOut = LLVM::SelectOp::create(db, loc, isA, graphC, graphOut);
  Value curOut = LLVM::SelectOp::create(
      db, loc, da.cmp(arith::CmpIPredicate::uge, band, da.idx(2)), other, cur);
  copy(db, hostRecords,
       enzymexla::Pointer2MemrefOp::create(db, loc, srcType, records),
       da.mul(band, da.idx(eb)));

  SmallVector<Value> skInit(args.begin(), args.end());
  skInit.push_back(band); // the first iteration whose flag drops, or band
  auto sk = scf::ForOp::create(db, loc, da.idx(0), band, da.idx(1), skInit);
  {
    Block *skBody = sk.getBody();
    OpBuilder kb = OpBuilder::atBlockBegin(skBody);
    if (!skBody->empty() && skBody->back().hasTrait<OpTrait::IsTerminator>())
      kb.setInsertionPoint(&skBody->back());
    Arith ka{kb, loc};
    Value i = sk.getInductionVar();
    ValueRange cur = sk.getRegionIterArgs().drop_back();
    Value stop = sk.getRegionIterArgs().back();
    Value recorded =
        memref::LoadOp::create(kb, loc, hostRecords, ValueRange{i});
    FailureOr<SmallVector<Value>> next =
        cloneHostCode(kb, ka.add(lb, ka.add(t0, i)), cur, recorded);
    if (failed(next))
      return failure();
    Value was = cur[L.activeArg], is = (*next)[L.activeArg];
    Value dropped = ka.andi(
        ka.andi(was, ka.cmp(arith::CmpIPredicate::eq, is,
                            arith::ConstantIntOp::create(kb, loc, 0, 1))),
        ka.cmp(arith::CmpIPredicate::eq, stop, band));
    next->push_back(ka.select(dropped, i, stop));
    scf::YieldOp::create(kb, loc, *next);
  }
  Value stop = sk.getResults().back();

  note("restore and replay");
  // Rule 6.
  Value early =
      da.cmp(arith::CmpIPredicate::ult, stop, da.sub(band, da.idx(1)));
  auto replay = scf::IfOp::create(db, loc, early, false);
  {
    OpBuilder pb(replay.thenBlock()->getTerminator());
    Arith pa{pb, loc};
    auto back = scf::IfOp::create(
        pb, loc,
        LLVM::ICmpOp::create(pb, loc, LLVM::ICmpPredicate::ne, cur, P[0]),
        false);
    OpBuilder kb(back.thenBlock()->getTerminator());
    Arith ka{kb, loc};
    copy(kb, bytesAt(kb, P[0], lo), scratchView, ka.idx(ckBytes));
    auto again = scf::ForOp::create(pb, loc, pa.idx(0), pa.add(stop, pa.idx(1)),
                                    pa.idx(1));
    OpBuilder gb(again.getBody()->getTerminator());
    Arith ga{gb, loc};
    for (unsigned j = 0; j < L.kernels.size(); ++j)
      cloneLaunch(gb, j, ga.add(t0, again.getInductionVar()), Value());
  }
  curOut = LLVM::SelectOp::create(db, loc, early, P[0], curOut);
  SmallVector<Value> nextBand = {da.add(t0, band), graphAOut, graphCOut,
                                 liveOut, curOut};
  llvm::append_range(nextBand, sk.getResults().drop_back());
  scf::YieldOp::create(db, loc, nextBand);

  b.setInsertionPointAfter(bands);
  if (overGraph)
    for (Value graph : {bands.getResult(1), bands.getResult(2)}) {
      auto release = scf::IfOp::create(
          b, loc,
          LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::ne, graph, noGraph),
          false);
      OpBuilder rb(release.thenBlock()->getTerminator());
      enzymexla::GPUGraphDestroyOp::create(rb, loc, graph);
    }
  // Rule 6.
  {
    auto back =
        scf::IfOp::create(b, loc,
                          LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::ne,
                                               bands.getResult(4), P[0]),
                          false);
    OpBuilder kb(back.thenBlock()->getTerminator());
    Arith ka{kb, loc};
    copy(kb, bytesAt(kb, P[0], lo), scratchView, ka.idx(ckBytes));
  }
  copy(b, hostDst, srcView, a.idx(eb));
  // Run the remaining host code with the activity flag clear.
  note("host code after the exit");
  auto rest = scf::ForOp::create(b, loc, bands.getResult(0), T, a.idx(1),
                                 bands.getResults().drop_front(5));
  {
    Block *restBody = rest.getBody();
    OpBuilder kb = OpBuilder::atBlockBegin(restBody);
    if (!restBody->empty() &&
        restBody->back().hasTrait<OpTrait::IsTerminator>())
      kb.setInsertionPoint(&restBody->back());
    Arith ka{kb, loc};
    FailureOr<SmallVector<Value>> next =
        cloneHostCode(kb, ka.add(lb, rest.getInductionVar()),
                      rest.getRegionIterArgs(), Value());
    if (failed(next))
      return failure();
    scf::YieldOp::create(kb, loc, *next);
  }
  return SmallVector<Value>(rest.getResults());
}
