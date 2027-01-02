//===- Realize.cpp - The realization of a plan ----------------------------===//
//===----------------------------------------------------------------------===//
//
// realize models the emitted run of T iterations, under the Plan::state that
// chooseState sets, as segments with the versions each needs, writes and
// publishes. Legality.cpp and Obligations.cpp check the order within segments.
//
//===----------------------------------------------------------------------===//

#include "src/enzyme_ad/jax/Passes/LoopSeam/LoopSeam.h"

#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/CheckedArithmetic.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
using namespace mlir::enzyme;
using namespace mlir::enzyme::loopseam;

//===----------------------------------------------------------------------===//
// State choices
//===----------------------------------------------------------------------===//

void mlir::enzyme::loopseam::chooseState(const LoopInfo &L, Plan &plan) {
  StateChoices &s = plan.state;
  s = StateChoices();
  plan.readback.reset();
  std::optional<unsigned> observe = L.source.firstUse(UseKind::Observe);
  // Rule 4 in Speculation.cpp.
  if (plan.speculation())
    s.firstAlone = !L.extraFirstSafe;
  if (plan.speculation() && L.readback && L.readbackBase < L.byteRange.size() &&
      L.byteRange[L.readbackBase] ==
          std::pair<int64_t, int64_t>(0, L.readbackBytes))
    s.recordsInPlace = true;
  if (!observe || !L.carry.readback || plan.speculation())
    return;
  int64_t period = L.source.events[L.source.uses[*observe].event].period;
  const TemporalPlan *tp = plan.temporal();
  if (!tp) {
    plan.readback = L.carry.readback;
    s.hostEvery = period;
    return;
  }
  if (plan.arrangement.skewed)
    return;
  plan.readback = L.carry.readback;
  if (tp->k >= 2 && period % tp->k != 0) {
    int64_t q = period / tp->k;
    // An even q for even k starts the source iterations from the right buffer.
    if (tp->k % 2 == 0)
      q -= q % 2;
    // At q == 0 cycles stay off, and the observation checks reject the period.
    if (q > 0) {
      s.cycle = period;
      s.cycleBands = q;
    }
  }
}

//===----------------------------------------------------------------------===//
// The run as segments
//===----------------------------------------------------------------------===//

namespace {

Buf bufAt(int64_t i) { return i % 2 == 0 ? Buf::A : Buf::B; }

const char *bufName(Buf b) {
  switch (b) {
  case Buf::A:
    return "buffer 0";
  case Buf::B:
    return "buffer 1";
  case Buf::C:
    return "the checkpoint memory";
  }
  return "";
}

/// `entry` and `older` are the first uses reading F^t and F^(t - 1) at
/// written slots. `unwritten` lists reads needing initial contents, parity 1
/// for F^(t - 1). `observe` is the first Observe use.
struct Reads {
  std::optional<unsigned> entry, older;
  SmallVector<std::pair<unsigned, unsigned>, 2> unwritten; // (use, parity)
  std::optional<unsigned> observe;
  unsigned observeEvent = 0;
  int64_t period = 0;
};

Reads readsOf(const LoopInfo &L) {
  Reads r;
  const SourceModel &S = L.source;
  for (auto [i, u] : llvm::enumerate(S.uses)) {
    if (u.kind == UseKind::Observe && !r.observe) {
      r.observe = i;
      r.observeEvent = u.event;
      r.period = S.events[u.event].period;
    }
    if (u.kind != UseKind::Compute)
      continue;
    if (u.unwritten || u.edge)
      r.unwritten.push_back({(unsigned)i, u.delta == -1 ? 1u : 0u});
    if (u.unwritten)
      continue;
    if (u.delta == 0 && !r.entry)
      r.entry = i;
    if (u.delta == -1 && !r.older)
      r.older = i;
  }
  return r;
}

struct Realizer {
  const LoopInfo &L;
  const Plan &plan;
  const StateChoices &s;
  int64_t T;
  bool exits;
  Reads u;
  Realization r;
  /// Publications with the index of the segment each attaches to.
  SmallVector<std::pair<size_t, Publication>> pending;
  /// Compress same-kind segments into runs (Segment::count).
  bool runs = true;

  Realizer(const LoopInfo &L, const Plan &plan, int64_t T, bool exits)
      : L(L), plan(plan), s(plan.state), T(T), exits(exits), u(readsOf(L)) {
    r.T = T;
    r.exits = exits;
    r.plan = &plan;
  }

  Segment &add(Segment seg) {
    r.segments.push_back(std::move(seg));
    return r.segments.back();
  }

  /// Adds the needs of iteration t, with F^t in `cur` and F^(t - 1) in `other`.
  void reads(Segment &seg, Buf cur, Buf other, int64_t t, StringRef via) {
    if (u.entry)
      seg.needs.push_back({Origin::Produce, cur, t, u.entry, via.str()});
    if (u.older)
      seg.needs.push_back({Origin::Produce, other, t - 1, u.older, via.str()});
    for (auto [use, parity] : u.unwritten)
      seg.needs.push_back(
          {Origin::Initial, parity ? other : cur, t - parity, use, via.str()});
  }

  /// Publish F^v from buf after the latest segment plus delay segments.
  void publish(int64_t v, Buf buf, int64_t delay = 0, bool emitted = true,
               StringRef why = "") {
    if (!u.observe || r.segments.empty())
      return;
    Publication p;
    p.event = u.observeEvent;
    p.use = *u.observe;
    p.version = v;
    p.buf = buf;
    p.emitted = emitted;
    p.why = why.str();
    pending.push_back({r.segments.size() - 1 + delay, p});
  }
  bool observed(int64_t v) const {
    return u.observe && u.period > 0 && v >= 1 && v <= T && v % u.period == 0;
  }

  //===--------------------------------------------------------------------===//
  // Segment constructors
  //===--------------------------------------------------------------------===//

  Segment sourceStep(int64_t t, StringRef what) {
    Segment seg;
    seg.kind = Segment::Source;
    seg.t0 = t;
    seg.t1 = t + 1;
    seg.name = (what + " " + Twine(t)).str();
    Buf cur = bufAt(t), other = bufAt(t + 1);
    reads(seg, cur, other, t, "its reads");
    seg.writes.push_back({other, t + 1});
    return seg;
  }

  Segment skewedBand(int64_t t0, int64_t n, StringRef what) {
    Segment seg;
    seg.kind = Segment::SkewedBand;
    seg.t0 = t0;
    seg.t1 = t0 + n;
    seg.name = (what + " [" + Twine(t0) + ", " + Twine(t0 + n) + ")").str();
    Buf cur = bufAt(t0), other = bufAt(t0 + 1);
    reads(seg, cur, other, t0, "its first iteration");
    for (int64_t t = t0; t < t0 + n; ++t)
      seg.writes.push_back({bufAt(t + 1), t + 1});
    return seg;
  }

  /// Replay q, which uses the buffers of the band captured from iteration 0.
  Segment replay(int64_t q, int64_t n, int64_t k, StringRef what) {
    Segment seg;
    seg.kind = Segment::Replay;
    seg.t0 = q * n * k;
    seg.t1 = seg.t0 + n * k;
    seg.name = (what + " " + Twine(q) + " [" + Twine(seg.t0) + ", " +
                Twine(seg.t1) + ")")
                   .str();
    if (k == 1) {
      reads(seg, Buf::A, Buf::B, seg.t0, "the captured first iteration");
    } else {
      if (u.entry)
        seg.needs.push_back({Origin::Produce, Buf::A, seg.t0, u.entry,
                             "level 1 of the captured first band kernel"});
      unwrittenLevels(seg, 0, seg.t0, Buf::A,
                      "of the captured first band kernel");
    }
    for (int64_t i = 0; i < n; ++i)
      seg.writes.push_back({bufAt(i + 1), seg.t0 + (i + 1) * k});
    if (q == 0)
      seg.boundary = "stream to the captured band: one band captured from "
                     "logical iteration 0 and replayed per band";
    return seg;
  }

  /// Adds the unwritten-slot needs at levels 1 to k of a band run as
  /// iteration t0 on the buffers of the band from `captured`.
  void unwrittenLevels(Segment &seg, int64_t captured, int64_t t0, Buf in,
                       StringRef what) {
    const TemporalPlan &tp = *plan.temporal();
    for (auto [use, parity] : u.unwritten)
      for (int64_t j = 1; j <= tp.k; ++j) {
        Buf buf = s.unwritten == StateChoices::Unwritten::BufferOfVersion
                      ? bufAt(captured + j - 1 + parity)
                      : in;
        seg.needs.push_back({Origin::Initial, buf, t0 + j - 1 - (int64_t)parity,
                             use,
                             (what.empty() ? "level " + Twine(j)
                                           : "level " + Twine(j) + " " + what)
                                 .str()});
      }
  }

  /// Band kernel b of a sequence from logical iteration `start`.
  Segment temporalBand(int64_t start, int64_t b, StringRef what) {
    int64_t k = plan.temporal()->k;
    int64_t t0 = start + b * k;
    Buf in = bufAt(start + b);
    Buf out = s.outputToOther ? bufAt(start + b + 1) : in;
    Segment seg;
    seg.kind = Segment::TemporalBand;
    seg.t0 = t0;
    seg.t1 = t0 + k;
    seg.name = (what + " [" + Twine(t0) + ", " + Twine(t0 + k) + ")").str();
    if (u.entry)
      seg.needs.push_back({Origin::Produce, in, t0, u.entry, "level 1"});
    unwrittenLevels(seg, t0, t0, in, "");
    seg.writes.push_back({out, t0 + k});
    seg.inPlace = in == out;
    return seg;
  }

  /// RL2 stream band covering band kernels [first, first + n).
  Segment kernelBand(int64_t first, int64_t n) {
    int64_t k = plan.temporal()->k;
    Segment seg;
    seg.kind = Segment::SkewedBand;
    seg.t0 = first * k;
    seg.t1 = (first + n) * k;
    seg.name = ("RL2 band of band kernels [" + Twine(seg.t0) + ", " +
                Twine(seg.t1) + ")")
                   .str();
    if (u.entry)
      seg.needs.push_back(
          {Origin::Produce, bufAt(first), seg.t0, u.entry, "level 1"});
    unwrittenLevels(seg, seg.t0, seg.t0, bufAt(first),
                    "of its first band kernel");
    for (int64_t b = first; b < first + n; ++b)
      seg.writes.push_back({bufAt(b + 1), (b + 1) * k});
    return seg;
  }

  /// The next band's entry buffer, by rule 3 in Speculation.cpp.
  Buf nextEntry(Buf cur, int64_t len) const {
    if (!s.checkpointRotation || len < 2)
      return cur;
    return cur == Buf::A ? Buf::C : Buf::A;
  }

  /// Speculative band q from entry buffer `cur`, by rule 3.
  Segment speculativeBand(int64_t q, int64_t t0, int64_t len, Buf cur) {
    Buf other = s.checkpointRotation ? (cur == Buf::A ? Buf::C : Buf::A) : cur;
    Segment seg;
    seg.kind = Segment::Speculative;
    seg.t0 = t0;
    seg.t1 = t0 + len;
    seg.name = ("speculative band " + Twine(q) + " [" + Twine(t0) + ", " +
                Twine(t0 + len) + ")")
                   .str();
    reads(seg, cur, Buf::B, t0, "its first iteration");
    for (int64_t i = 0; i < len; ++i) {
      int64_t v = t0 + i + 1;
      seg.writes.push_back({v % 2 ? Buf::B : other, v});
    }
    seg.needs.push_back({Origin::Checkpoint, cur, t0, std::nullopt,
                         "the band's checkpoint until its decisions are "
                         "read"});
    if (q == 0)
      seg.boundary = "whole run to speculative bands: the checkpoint's "
                     "memory takes turns with buffer 0";
    return seg;
  }

  //===--------------------------------------------------------------------===//
  // Runs
  //===--------------------------------------------------------------------===//

  Segment copy(const RunOf &run, int64_t i) {
    switch (run.kind) {
    case RunOf::None:
      break;
    case RunOf::SourceSteps:
      return sourceStep(run.first + i, run.what);
    case RunOf::SkewedBands:
      return skewedBand(run.first + i * run.n, run.n, run.what);
    case RunOf::Replays:
      return replay(run.index + i, run.n, run.k, run.what);
    case RunOf::TemporalBands:
      return temporalBand(run.first, run.index + i, run.what);
    case RunOf::KernelBands:
      return kernelBand((run.index + i) * run.n, run.n);
    case RunOf::SpeculativeBands: {
      int64_t q = run.index + i;
      Buf cur = i % 2 ? nextEntry(run.buf, run.n) : run.buf;
      return speculativeBand(q, q * run.n, run.n, cur);
    }
    }
    return Segment();
  }

  /// `run` from its copy `by` on.
  RunOf from(RunOf run, int64_t by) const {
    switch (run.kind) {
    case RunOf::None:
      break;
    case RunOf::SourceSteps:
      run.first += by;
      break;
    case RunOf::SkewedBands:
      run.first += by * run.n;
      break;
    case RunOf::Replays:
    case RunOf::TemporalBands:
    case RunOf::KernelBands:
      run.index += by;
      break;
    case RunOf::SpeculativeBands:
      run.index += by;
      if (by % 2)
        run.buf = nextEntry(run.buf, run.n);
      break;
    }
    return run;
  }

  /// The first j in [i, count) whose end version end0 + j * stride is
  /// observed, or count. Multiples of the period repeat modulo stride.
  int64_t nextObserved(int64_t end0, int64_t stride, int64_t i,
                       int64_t count) const {
    if (!u.observe || u.period <= 0 || stride <= 0)
      return count;
    int64_t p = u.period;
    int64_t lo = std::max<int64_t>(1, end0 + i * stride);
    int64_t hi = std::min(T, end0 + (count - 1) * stride);
    if (lo > hi)
      return count;
    int64_t v = lo % p == 0 ? lo : lo + (p - lo % p);
    for (int64_t tries = 0; tries <= stride && v <= hi; ++tries) {
      if ((v - end0) % stride == 0)
        return (v - end0) / stride;
      if (v > hi - p)
        break;
      v += p;
    }
    return count;
  }

  /// Adds `count` copies of `run`, split after each copy ending at an observed
  /// version and passed to `atEnd`. The next publishDelay copies stay single.
  void addRun(const RunOf &run, int64_t count,
              function_ref<void(int64_t, const Segment &)> atEnd = nullptr) {
    if (count <= 0)
      return;
    Segment first = copy(run, 0);
    int64_t stride = first.t1 - first.t0;
    int64_t end0 = first.t1;
    int64_t singles = 0;
    for (int64_t i = 0; i < count;) {
      int64_t j = atEnd ? nextObserved(end0, stride, i, count) : count;
      int64_t stop = j < count ? j + 1 : count;
      if (singles > 0) {
        stop = i + 1;
        --singles;
      } else if (!runs) {
        stop = i + 1;
      }
      RunOf piece = from(run, i);
      Segment seg = i == 0 ? std::move(first) : copy(piece, 0);
      seg.count = stop - i;
      seg.stride = stride;
      seg.run = piece;
      add(std::move(seg));
      int64_t end = end0 + (stop - 1) * stride;
      if (atEnd && observed(end)) {
        atEnd(end,
              stop - i > 1 ? copy(piece, stop - i - 1) : r.segments.back());
        singles = std::max<int64_t>(0, s.publishDelay);
      }
      i = stop;
    }
  }

  //===--------------------------------------------------------------------===//
  // The constructions
  //===--------------------------------------------------------------------===//

  /// emitArrangement of the source kernels over [first, first + steps).
  void sourceSteps(int64_t first, int64_t steps) {
    const LaunchPlan &p = plan.arrangement;
    if (!p.skewed) {
      RunOf run{RunOf::SourceSteps};
      run.first = first;
      run.what = p.slabRows > 0 ? "G iteration" : "iteration";
      addRun(run, steps);
      return;
    }
    int64_t band = std::max<int64_t>(1, p.band);
    int64_t full = steps / band, rem = steps % band;
    RunOf run{RunOf::SkewedBands};
    run.first = first;
    run.n = band;
    run.what = "L2 band";
    addRun(run, full);
    if (rem)
      add(skewedBand(first + full * band, rem, "L2 band"));
  }

  int64_t bandsIn(int64_t steps) const {
    int64_t k = plan.temporal()->k;
    if (steps < s.tailSteps || k < 1)
      return 0;
    int64_t nb = (steps - s.tailSteps) / k;
    if (s.evenBands && k % 2 == 0)
      nb -= nb % 2;
    return nb;
  }

  /// Source iterations [from, T) after any bands, fewer than 2 * k + tailSteps.
  /// With `published`, observed versions publish from the source's buffers.
  void tail(int64_t from, bool afterBands, bool published) {
    for (int64_t t = from; t < T; ++t) {
      Segment &seg = add(sourceStep(t, "source iteration"));
      if (t == from && afterBands)
        seg.boundary = "bands to the source iterations (the iterations "
                       "after the bands run as in the source)";
      if (published && observed(t + 1))
        publish(t + 1, bufAt(t + 1));
    }
  }

  void sourceNode() {
    const LaunchPlan &p = plan.arrangement;
    if (p.skewed && p.protocol == Protocol::Graph) {
      int64_t band = std::max<int64_t>(1, p.band);
      int64_t full = T / band, rem = T % band;
      RunOf run{RunOf::Replays};
      run.n = band;
      run.what = "L2 replay";
      addRun(run, full, [&](int64_t v, const Segment &) {
        publish(v, bufAt(v), 0, false,
                "a host point between graph replays is not built");
      });
      if (rem) {
        add(skewedBand(full * band, rem, "L2 band"));
        r.segments.back().boundary =
            "captured bands to the stream: the rest on the stream, after "
            "the replays";
        if (observed(T))
          publish(T, bufAt(T), 0, false,
                  "a host point between graph replays is not built");
      }
      return;
    }
    int64_t H = s.hostEvery;
    if (H <= 0) {
      sourceSteps(0, T);
      return;
    }
    int64_t full = T / H, rest = T % H;
    for (int64_t m = 0; m < full; ++m) {
      sourceSteps(m * H, H);
      int64_t v = (m + 1) * H;
      Publication p;
      if (!u.observe)
        continue;
      // Publish the interval's final version, as in emitObservedSteps.
      p.event = u.observeEvent;
      p.use = *u.observe;
      p.version = v;
      p.buf = bufAt(v);
      pending.push_back({r.segments.size() - 1, p});
    }
    if (rest)
      sourceSteps(full * H, rest);
  }

  void temporalWhole() {
    int64_t k = plan.temporal()->k;
    RunOf bands{RunOf::TemporalBands};
    bands.what = "R band";
    if (s.cycle > 0) {
      int64_t P = s.cycle, q = s.cycleBands;
      int64_t full = T / P;
      for (int64_t m = 0; m < full; ++m) {
        int64_t start = m * P;
        bands.first = start;
        addRun(bands, q);
        RunOf steps{RunOf::SourceSteps};
        steps.first = start + q * k;
        steps.what = "source iteration";
        size_t at = r.segments.size();
        addRun(steps, P - q * k);
        if (q > 0 && at < r.segments.size())
          r.segments[at].boundary = "bands to the source iterations of the "
                                    "cycle";
        publish(start + P, bufAt(start + P));
      }
      int64_t from = full * P;
      int64_t nb = bandsIn(T - from);
      bands.first = from;
      addRun(bands, nb);
      tail(from + nb * k, nb > 0, /*published=*/false);
      return;
    }
    int64_t nb = bandsIn(T);
    if (plan.readback)
      addRun(bands, nb, [&](int64_t v, const Segment &last) {
        publish(v,
                s.publish == StateChoices::Publish::BandOutput
                    ? last.writes.back().first
                    : bufAt(v),
                s.publishDelay);
      });
    else
      addRun(bands, nb);
    tail(nb * k, nb > 0, (bool)plan.readback);
  }

  /// RL2 runs band kernels as the phase steps of skewed bands.
  void temporalLayers() {
    const LaunchPlan &p = plan.arrangement;
    int64_t k = plan.temporal()->k;
    int64_t B = std::max<int64_t>(1, p.band);
    int64_t nbk = bandsIn(T);
    int64_t full = nbk / B, rem = nbk % B;
    bool graph = p.protocol == Protocol::Graph;
    RunOf run{graph ? RunOf::Replays : RunOf::KernelBands};
    run.n = B;
    run.k = k;
    run.what = "RL2 replay";
    addRun(run, full, [&](int64_t v, const Segment &) {
      publish(v, bufAt(v / k), 0, false,
              "a host point between skewed bands of band kernels is not "
              "built");
    });
    if (rem) {
      add(kernelBand(full * B, rem));
      if (graph)
        r.segments.back().boundary =
            "captured bands to the stream: the rest of the band kernels on "
            "the stream";
    }
    // A version inside a skewed band has no host publication point.
    tail(nbk * k, nbk > 0, /*published=*/false);
  }

  /// Band 0 after iteration 0 ran alone (rule 4). Buffer 0 still holds the
  /// checkpoint F^0, which iteration 0 does not write.
  Segment restOfFirstBand(int64_t len) {
    Segment seg;
    seg.kind = Segment::Speculative;
    seg.t0 = 1;
    seg.t1 = len;
    seg.name =
        ("speculative band 0 after its first iteration [1, " + Twine(len) + ")")
            .str();
    reads(seg, Buf::B, Buf::A, 1, "its first iteration");
    Buf other = s.checkpointRotation ? Buf::C : Buf::A;
    for (int64_t v = 2; v <= len; ++v)
      seg.writes.push_back({v % 2 ? Buf::B : other, v});
    seg.needs.push_back({Origin::Checkpoint, Buf::A, 0, std::nullopt,
                         "the band's checkpoint until its decisions are "
                         "read"});
    seg.boundary = "the first iteration to the rest of band 0: its decision "
                   "said go on, and the checkpoint's memory takes turns with "
                   "buffer 0";
    return seg;
  }

  /// emitSpeculation's run, following the rules at the top of Speculation.cpp.
  void speculation() {
    const SpeculationPlan &sp = *plan.speculation();
    int64_t h = std::max<int64_t>(1, sp.horizon);
    // Rule 4.
    bool alone = s.firstAlone;
    size_t aloneAt = r.segments.size();
    if (alone) {
      Segment &one = add(sourceStep(0, "the first iteration alone"));
      one.boundary = "whole run to its first iteration alone: its decision "
                     "is read before the checkpoint and the rest of band 0";
      if (T == 1)
        return;
    }
    Segment fill;
    fill.kind = Segment::CopyBack;
    fill.name = "fill the checkpoint memory from buffer 0";
    fill.to = Buf::C;
    fill.from = Buf::A;
    add(fill);
    // Rule 5. Plain and replayed bands rotate the checkpoint alike.
    int64_t full = T / h;
    RunOf bands{RunOf::SpeculativeBands};
    bands.n = h;
    bands.buf = Buf::A;
    const LaunchPlan &p = plan.arrangement;
    int64_t whole = full;
    if ((p.skewed && p.protocol == Protocol::Graph) || sp.wholeGraph) {
      int64_t start = captureStart(plan);
      whole = std::min<int64_t>(full, start / h + (start % h != 0));
    }
    if (alone && whole > 0) {
      add(restOfFirstBand(h));
      addRun(from(bands, 1), whole - 1);
    } else {
      addRun(bands, whole);
    }
    if (whole < full) {
      size_t at = r.segments.size();
      addRun(from(bands, whole), full - whole);
      if (whole > 0)
        r.segments[at].boundary =
            (Twine(p.skewed && sp.plainOverSlabs
                       ? "speculative bands over slabs on the stream"
                       : "whole-domain speculative bands") +
             " to the captured band: the bands from here replay the graph "
             "captured for the storage they start from")
                .str();
    }
    Buf cur = full % 2 ? nextEntry(Buf::A, h) : Buf::A;
    int64_t t0 = full * h;
    // The partial last band (rule 1), or the rest of band 0 (rule 4).
    auto lastBand = [&](int64_t len) {
      if (alone && full == 0)
        return restOfFirstBand(len);
      return speculativeBand(full, t0, len, cur);
    };
    if (t0 < T) {
      if (!exits) {
        int64_t len = T - t0;
        add(lastBand(len));
        cur = nextEntry(cur, len);
      } else {
        // Rule 6. A replay of band 0 also reruns iteration 0.
        Segment &seg = add(lastBand(h));
        seg.discarded = true;
        if (alone && full == 0)
          r.segments[aloneAt].discarded = true;
        if (cur != Buf::A) {
          Segment back;
          back.kind = Segment::CopyBack;
          back.name = "restore the checkpoint into buffer 0";
          back.to = Buf::A;
          back.from = cur;
          back.needs.push_back({Origin::Checkpoint, cur, t0, std::nullopt,
                                "the checkpoint restored"});
          add(back);
        }
        for (int64_t t = t0; t < T; ++t) {
          Segment &step = add(sourceStep(t, "replay"));
          if (t == t0)
            step.boundary = "speculative band to the replay: the source "
                            "iterations up to the stop run again";
        }
        cur = Buf::A;
      }
    }
    if (cur != Buf::A) {
      Segment back;
      back.kind = Segment::CopyBack;
      back.name = "the last even version back to buffer 0";
      back.to = Buf::A;
      back.from = cur;
      add(back);
    }
  }

  Realization run() {
    if (T <= 0)
      return std::move(r);
    if (plan.speculation())
      speculation();
    else if (!plan.temporal())
      sourceNode();
    else if (plan.arrangement.skewed)
      temporalLayers();
    else
      temporalWhole();
    int64_t rank = 0;
    for (auto &[at, p] : pending) {
      size_t i = std::min(at, r.segments.size() - 1);
      p.rank = rank++;
      r.segments[i].publishes.push_back(p);
    }
    if (s.reversePublish) {
      SmallVector<Publication *> all;
      for (Segment &seg : r.segments)
        for (Publication &p : seg.publishes)
          all.push_back(&p);
      for (size_t i = 0; i + 1 < all.size(); i += 2)
        std::swap(all[i]->rank, all[i + 1]->rank);
    }
    return std::move(r);
  }
};

} // namespace

Realization mlir::enzyme::loopseam::realize(const LoopInfo &L, const Plan &plan,
                                            int64_t T, bool exits) {
  return Realizer(L, plan, T, exits).run();
}

Segment mlir::enzyme::loopseam::copyOf(const LoopInfo &L, const Realization &r,
                                       const Segment &seg, int64_t i) {
  Segment c;
  if (i == 0 || seg.count <= 1 || !r.plan) {
    c = seg;
  } else {
    Realizer z(L, *r.plan, r.T, r.exits);
    c = z.copy(seg.run, i);
  }
  c.count = 1;
  c.stride = 0;
  c.publishes.clear();
  return c;
}

//===----------------------------------------------------------------------===//
// The iteration counts a check covers
//===----------------------------------------------------------------------===//

/// Launches repeat every unit = k * band iterations (at least a horizon for
/// speculation), buffer assignments every two units. All counts up to
/// D = 5 * unit + tailSteps + 2 cover the entry, both assignments and the tail.
/// For each period q of an observation, host point or cycle, m * q + r for
/// m in [1, 4] and r in [0, D] cover the first boundary, both period
/// parities and the tail after it. Longer remainders repeat these layouts.
std::optional<SmallVector<int64_t, 0>>
mlir::enzyme::loopseam::checkCounts(const LoopInfo &L, const Plan &plan,
                                    int64_t *needed) {
  if (needed)
    *needed = -1;
  const TemporalPlan *tp = plan.temporal();
  const LaunchPlan &p = plan.arrangement;
  const SpeculationPlan *sp = plan.speculation();
  const StateChoices &s = plan.state;
  std::optional<int64_t> unit =
      llvm::checkedMul<int64_t>(std::max<int64_t>(1, tp ? tp->k : 1),
                                std::max<int64_t>(1, p.skewed ? p.band : 1));
  if (unit && sp)
    unit = std::max<int64_t>(*unit, sp->horizon);
  std::optional<int64_t> D =
      unit ? llvm::checkedMul<int64_t>(5, *unit) : std::nullopt;
  if (D)
    D = llvm::checkedAdd<int64_t>(*D, std::max<int64_t>(0, s.tailSteps) + 2);
  if (!D)
    return std::nullopt;
  SmallVector<int64_t, 3> periods;
  if (std::optional<unsigned> o = L.source.firstUse(UseKind::Observe))
    periods.push_back(L.source.events[L.source.uses[*o].event].period);
  periods.push_back(s.hostEvery);
  periods.push_back(s.cycle);
  llvm::erase_if(periods, [](int64_t q) { return q <= 0; });
  llvm::sort(periods);
  periods.erase(std::unique(periods.begin(), periods.end()), periods.end());
  std::optional<int64_t> n =
      llvm::checkedMul<int64_t>(4 * (int64_t)periods.size(), *D + 1);
  if (n)
    n = llvm::checkedAdd<int64_t>(*n, *D);
  if (!n)
    return std::nullopt;
  if (needed)
    *needed = *n;
  if (*n > maxCheckCounts)
    return std::nullopt;
  // Reserve one horizon of arithmetic headroom for speculative work after T.
  int64_t margin = sp ? std::max<int64_t>(1, sp->horizon) : 0;
  SmallVector<int64_t, 0> counts;
  counts.reserve(*n);
  for (int64_t T = 1; T <= *D; ++T)
    counts.push_back(T);
  for (int64_t q : periods)
    for (int64_t m = 1; m <= 4; ++m)
      for (int64_t r = 0; r <= *D; ++r) {
        std::optional<int64_t> T = llvm::checkedMul<int64_t>(m, q);
        if (T)
          T = llvm::checkedAdd<int64_t>(*T, r);
        if (T)
          T = llvm::checkedAdd<int64_t>(*T, margin);
        if (!T) {
          if (needed)
            *needed = -1;
          return std::nullopt;
        }
        if (*T - margin > *D)
          counts.push_back(*T - margin);
      }
  llvm::sort(counts);
  counts.erase(std::unique(counts.begin(), counts.end()), counts.end());
  return counts;
}

//===----------------------------------------------------------------------===//
// Printing and plan identity
//===----------------------------------------------------------------------===//

void mlir::enzyme::loopseam::printRealization(const LoopInfo &L,
                                              const Realization &r,
                                              raw_ostream &os) {
  os << "    T = " << r.T << (r.exits ? ", stops on the decision" : "")
     << ":\n";
  auto line = [&](const Segment &seg, ArrayRef<Publication> publishes) {
    os << "      " << seg.name;
    if (seg.kind == Segment::CopyBack)
      os << ": " << bufName(seg.to) << " <- " << bufName(seg.from);
    if (!seg.boundary.empty())
      os << " {switch: " << seg.boundary << "}";
    for (const Need &n : seg.needs) {
      os << "; needs ";
      switch (n.origin) {
      case Origin::Produce:
        os << bufName(n.buf) << " = F^" << n.version;
        break;
      case Origin::Initial:
        os << "initial contents of F^" << n.version << " in " << bufName(n.buf);
        break;
      case Origin::Checkpoint:
        os << bufName(n.buf) << " keeps F^" << n.version;
        break;
      }
      if (n.use)
        os << " (u" << *n.use << ")";
    }
    if (!seg.writes.empty()) {
      os << "; writes";
      for (auto [b, v] : seg.writes)
        os << " " << bufName(b) << " = F^" << v;
    }
    if (seg.inPlace)
      os << "; in place";
    if (seg.discarded)
      os << "; discarded by the replay";
    for (const Publication &p : publishes) {
      os << "; publishes F^" << p.version << " from " << bufName(p.buf)
         << " to e" << p.event;
      if (!p.emitted)
        os << " (not built: " << p.why << ")";
    }
    os << "\n";
  };
  for (const Segment &seg : r.segments) {
    int64_t n = seg.count;
    if (n <= 1) {
      line(seg, seg.publishes);
      continue;
    }
    auto show = [&](int64_t i) {
      if (i == 0)
        line(seg, i == n - 1 ? ArrayRef<Publication>(seg.publishes)
                             : ArrayRef<Publication>());
      else
        line(copyOf(L, r, seg, i), i == n - 1
                                       ? ArrayRef<Publication>(seg.publishes)
                                       : ArrayRef<Publication>());
    };
    if (n <= 12) {
      for (int64_t i = 0; i < n; ++i)
        show(i);
      continue;
    }
    for (int64_t i = 0; i < 3; ++i)
      show(i);
    os << "      ... " << n - 6 << " more like these\n";
    for (int64_t i = n - 3; i < n; ++i)
      show(i);
  }
}

int64_t mlir::enzyme::loopseam::captureStart(const Plan &plan) {
  const SpeculationPlan *sp = plan.speculation();
  if (!sp)
    return 0;
  int64_t bands = std::max<int64_t>(0, sp->captureAfter);
  if (plan.state.firstAlone)
    bands = std::max<int64_t>(1, bands);
  int64_t h = std::max<int64_t>(1, sp->horizon);
  if (std::optional<int64_t> at = llvm::checkedMul(bands, h))
    return *at;
  return std::numeric_limits<int64_t>::max();
}

uint64_t mlir::enzyme::loopseam::planKey(const Plan &plan) {
  uint64_t key = 0x9e3779b97f4a7c15ull;
  auto add = [&](std::initializer_list<int64_t> xs) {
    for (int64_t x : xs) {
      key ^= (uint64_t)x * 0xff51afd7ed558ccdull;
      key = ((key << 27) | (key >> 37)) * 0xc4ceb9fe1a85ec53ull;
    }
  };
  auto list = [&](ArrayRef<int64_t> xs) {
    add({(int64_t)xs.size()});
    for (int64_t x : xs)
      add({x});
  };
  const Candidate &c = plan.sigma;
  add({(int)c.iota, c.slabRows, c.threads, c.k, c.band, c.backpressure,
       (int)c.protocol, c.slabOrder, c.unboundedAsked, c.speculative, c.horizon,
       plan.original});
  list(c.tile);
  const StateChoices &s = plan.state;
  add({s.hostEvery, (int)s.publish, s.publishDelay, (int)s.unwritten,
       s.outputToOther, s.tailSteps, s.evenBands, s.cycle, s.cycleBands,
       s.checkpointRotation, s.reversePublish, s.fillCopies, s.firstAlone,
       s.recordsInPlace});
  add({(bool)plan.readback});
  if (plan.readback)
    add({(int64_t)(intptr_t)plan.readback->op, plan.readback->period,
         plan.readback->bytes});
  const LaunchPlan &p = plan.arrangement;
  add({p.slabRows, p.slabs, p.tailRows, p.skewed, p.band, (int)p.protocol,
       p.backpressure, p.slabOrder, p.slabKernels});
  add({(int64_t)p.edges.size()});
  for (const auto &edges : p.edges) {
    add({(int64_t)edges.size()});
    for (auto [dq, sigma] : edges)
      add({dq, sigma});
  }
  add({(int64_t)p.sinkWaits.size()});
  for (unsigned w : p.sinkWaits)
    add({w});
  const TemporalPlan *tp = plan.temporal();
  add({(bool)tp});
  if (tp) {
    add({tp->threads, tp->k, tp->sharedBytes});
    for (ArrayRef<int64_t> xs :
         {ArrayRef<int64_t>(tp->tile), ArrayRef<int64_t>(tp->cellExt),
          ArrayRef<int64_t>(tp->radius), ArrayRef<int64_t>(tp->slotsPerWrite)})
      list(xs);
    for (const auto *levels : {&tp->halo, &tp->readLo, &tp->readHi}) {
      add({(int64_t)levels->size()});
      for (const auto &level : *levels)
        list(level);
    }
    add({(int64_t)tp->feeds.size()});
    for (bool f : tp->feeds)
      add({f});
  }
  const TileLayers &t = plan.layers;
  add({t.layers, t.layerRows, t.layersPerSlab, t.lastLayers, t.reachRows});
  // planCandidates changes captureAfter and plainOverSlabs, then rechecks.
  const SpeculationPlan *sp = plan.speculation();
  add({(bool)sp});
  if (sp)
    add({sp->horizon, sp->checkpointLo, sp->checkpointBytes, sp->recordBytes,
         sp->captureAfter, sp->wholeGraph, sp->plainOverSlabs});
  key ^= key >> 33;
  key *= 0xff51afd7ed558ccdull;
  key ^= key >> 33;
  return key;
}
