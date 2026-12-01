//===- Obligations.cpp - The obligations of a plan and their validators ---===//
//===----------------------------------------------------------------------===//
//
// obligationsFor derives a plan's obligations from its levels and the carry's
// uses, grouped as below. Legality.cpp checks the levels, and checkSupplies
// simulates realizations and checks halos, boxes, edges, templates and guards.
//
//   L1  Cover source instances with the required bodies.
//   L2  Supply the source's read versions, including recomputed inputs.
//   L3  Keep bases disjoint and values live through their last read.
//   L4  Validate resources, backend, counts and construction options.
//   L5  Enforce dependences and ensure barriers and waits make progress.
//   L6  Publish each observed version once in order and preserve final
//       buffers, decisions, results, errors and output.
//
//===----------------------------------------------------------------------===//

#include "src/enzyme_ad/jax/Passes/LoopSeam/LoopSeam.h"

#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/CheckedArithmetic.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
using namespace mlir::enzyme;
using namespace mlir::enzyme::loopseam;

//===----------------------------------------------------------------------===//
// The ledger
//===----------------------------------------------------------------------===//

bool CheckResult::accepted() const {
  return llvm::all_of(obligations, [](const Obligation &o) {
    return o.status == Obligation::Discharged;
  });
}

const Obligation *CheckResult::firstFailure() const {
  for (const Obligation &o : obligations)
    if (o.status == Obligation::Failed)
      return &o;
  return nullptr;
}

static unsigned bucketOf(StringRef key) {
  unsigned h = key.size() * 7;
  if (key.size() > 3)
    h += (unsigned char)key[3] * 3;
  if (!key.empty())
    h += (unsigned char)key.back();
  return h % 64;
}

/// Returns the earliest match. A missing use on either side matches any use.
Obligation *CheckResult::find(StringRef key, std::optional<unsigned> use) {
  Obligation *found = nullptr;
  for (int i = latest[bucketOf(key)]; i >= 0;
       i = obligations[i].earlierInBucket) {
    Obligation &o = obligations[i];
    if (key == o.key && (!o.use || !use || *o.use == *use))
      found = &o;
  }
  return found;
}

Obligation &CheckResult::add(StringRef key, std::optional<unsigned> use) {
  assert(obligations.size() < INT16_MAX && "too many obligations");
  int16_t &last = latest[bucketOf(key)];
  Obligation &o = obligations.emplace_back();
  o.key = key;
  o.use = use;
  o.earlierInBucket = last;
  last = obligations.size() - 1;
  return o;
}

void CheckResult::clear(bool withEvidence) {
  obligations.clear();
  latest.fill(-1);
  evidence = withEvidence;
}

void CheckResult::dropDischarged() {
  llvm::erase_if(obligations, [](const Obligation &o) {
    return o.status == Obligation::Discharged;
  });
  latest.fill(-1);
  for (auto [i, o] : llvm::enumerate(obligations)) {
    int16_t &last = latest[bucketOf(o.key)];
    o.earlierInBucket = last;
    last = i;
  }
}

std::string Obligation::name() const {
  std::string s = key.str();
  if (use && (key == keys::Observe || key == keys::Bind))
    s += "#u" + std::to_string(*use);
  return s;
}

static Duty dutyOf(StringRef key) {
  if (key.size() >= 2 && key[0] == 'L' && key[1] >= '1' && key[1] <= '6')
    return Duty(key[1] - '1');
  return Duty::L4;
}

void mlir::enzyme::loopseam::failObligation(CheckResult &r, StringRef key,
                                            Verdict verdict, StringRef by,
                                            const Twine &witness,
                                            std::optional<unsigned> use) {
  Obligation *o = r.find(key, use);
  if (!o) {
    o = &r.add(key, use);
    o->duty = dutyOf(key);
    o->what = "(an obligation the plan does not list)";
  }
  if (o->status == Obligation::Failed) {
    if (!llvm::is_contained(o->by, by))
      o->also.push_back(
          (verdictName(verdict) + ": " + o->name() + ": " + witness).str());
    return;
  }
  o->status = Obligation::Failed;
  o->verdict = verdict;
  o->by.assign({by});
  o->facts.clear();
  o->guards.clear();
  o->witness = witness.str();
}

void mlir::enzyme::loopseam::dischargeObligation(CheckResult &r, StringRef key,
                                                 StringRef by,
                                                 ArrayRef<StringRef> facts,
                                                 ArrayRef<StringRef> guards,
                                                 std::optional<unsigned> use) {
  Obligation *o = r.find(key, use);
  if (!o || o->status == Obligation::Failed)
    return;
  o->status = Obligation::Discharged;
  if (!r.evidence)
    return;
  if (!llvm::is_contained(o->by, by))
    o->by.push_back(by);
  for (StringRef f : facts)
    if (!f.empty() && !llvm::is_contained(o->facts, f))
      o->facts.push_back(f);
  for (StringRef g : guards)
    if (!llvm::is_contained(o->guards, g))
      o->guards.push_back(g);
}

void mlir::enzyme::loopseam::obligationsFor(const LoopInfo &L,
                                            const Plan &plan, CheckResult &r) {
  r.clear(r.evidence);
  r.obligations.reserve(32);
  auto add = [&](StringRef key, const char *what,
                 std::optional<unsigned> use = std::nullopt) {
    if (r.find(key, use))
      return;
    Obligation &o = r.add(key, use);
    o.duty = dutyOf(key);
    o.what = what;
  };
  const TemporalPlan *tp = plan.temporal();
  const LaunchPlan &p = plan.arrangement;
  const SpeculationPlan *sp = plan.speculation();
  bool graph =
      (p.skewed && p.protocol == Protocol::Graph) || (sp && sp->wholeGraph);
  const SourceModel &S = L.source;

  add(keys::Iterations, "the run covers every logical iteration once");
  add(keys::Entry, "every part of the run starts from the versions its first "
                   "reads need, in the buffers it reads them from");
  if (llvm::any_of(S.uses, [](const Use &u) { return u.unwritten || u.edge; }))
    add(keys::Unwritten, "the slots no iteration writes are read from the "
                         "buffer that holds them in the source");
  add(keys::Alias, "the bases do not overlap");
  add(keys::Count, "the loop runs at least once and its counts are "
                   "representable");
  add(keys::Template, "the options are values the construction accepts");
  for (auto [i, u] : llvm::enumerate(S.uses)) {
    switch (u.kind) {
    case UseKind::Observe:
      add(keys::Observe,
          "every observed version reaches the host once, in source order",
          (unsigned)i);
      add(keys::Published,
          "a published version is not overwritten before "
          "the host reads it",
          (unsigned)i);
      break;
    case UseKind::Bind:
      add(keys::Bind,
          u.base   ? "after the loop a base outside the state holds the last "
                     "value the loop writes to each byte, and its entry "
                     "contents elsewhere"
          : u.role ? "after the loop the other buffer holds F^(T - 1)"
                   : "after the loop the buffer of version T holds F^T",
          (unsigned)i);
      break;
    case UseKind::Control:
      add(keys::Control,
          "the decision of every iteration is the source's, "
          "and the loop stops where the source stops",
          (unsigned)i);
      break;
    case UseKind::Compute:
      break;
    }
  }
  add(keys::Results, "the loop's results are those its last iteration "
                     "computes");
  if (!L.errorQueries.empty())
    add(keys::Errors, "launch errors are seen as on the failure path of the "
                      "source");
  if (!L.hostOutputs.empty())
    add(keys::Output, "host output is printed in source order");

  if (!tp) {
    add(keys::SourceBody, "a launch runs the source body on source "
                          "coordinates and the buffers of its iteration");
    if (p.slabRows > 0)
      add(keys::Slabs, "the slabs partition the outer dimension of every "
                       "kernel");
    if (!p.skewed)
      add(keys::SourceOrder, "the launches run in source order");
    else
      add(keys::Reach, "the skewed order runs the producer of every read and "
                       "every earlier reader of a buffer before the read and "
                       "the next write");
  } else {
    add(keys::TemporalBody, "every level runs a clone of the pointwise source "
                            "body");
    add(keys::Tiles, "the tiles cover the cell space and each core cell is "
                     "stored by one block");
    add(keys::Effects, "a band writes nothing the source does not");
    add(keys::Forward, "every state read has one producer one iteration "
                       "back, or reads slots no iteration writes");
    add(keys::Halo, "every level computes the instances the next level "
                    "reads");
    add(keys::Box, "the shared copy of each level covers the reads of the "
                   "next");
    add(keys::BlockOutput, "no block overwrites what another block of the "
                           "launch may still read");
    add(keys::SharedLevels, "a level's shared copy is overwritten only after "
                            "the next level read it");
    add(keys::Resources, "threads, shared memory and cell indices fit the "
                         "target");
    add(keys::Barriers, "every thread of a block reaches each level barrier");
    add(keys::Progress, "no block waits for another block");
    if (p.skewed) {
      add(keys::Layers, "the slabs are whole layers of tiles");
      add(keys::Reach, "band kernel b + 1 over a slab runs after band kernel "
                       "b over every slab it reaches");
    }
  }
  if (graph) {
    add(keys::Edges, "the captured band has an edge for every order the "
                     "plan needs between its launches");
    add(keys::Capture, "every captured launch waits only for launches "
                       "captured before it, at most 64");
    add(keys::Backend, "the backend provides what the plan uses at run time");
  }
  if (sp) {
    add(tp ? keys::TemporalRecords : keys::Records,
        "every iteration of a band leaves its decision value in a record");
    add(keys::Reduction, "a record holds the value the source computes, by "
                         "the source's reduction");
    add(keys::Exit, "the host code finds the first iteration whose decision "
                    "stops the loop");
    add(keys::Commit, "only the values the source reads back reach the host "
                      "memory it reads");
    add(keys::Restore, "the checkpoint holds the band's entry version until "
                       "the decisions are read, and a replay reproduces the "
                       "source prefix");
    add(keys::Extra, "iterations past the exit touch only memory the source "
                     "touches");
    add(keys::Backend, "the backend provides what the plan uses at run time");
  }
}

//===----------------------------------------------------------------------===//
// The realization, simulated
//===----------------------------------------------------------------------===//

namespace {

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

Buf bufAt(int64_t i) { return i % 2 == 0 ? Buf::A : Buf::B; }

std::string ver(int64_t v) {
  if (v < 0)
    return "the initial contents of buffer 1";
  return "F^" + std::to_string(v);
}

using Found = SupplyCache::Failure;
/// Tracks the version in each buffer's written region and whose initial
/// contents fill the rest. Runs of over eight copies check copies 0 to 3 and
/// the last two, after unchecked copies n - 4 and n - 3 set the versions of
/// every buffer the run writes (copies i and i + 2 share buffers).
void simulate(const LoopInfo &L, const Realization &r,
              SmallVectorImpl<Found> &found) {
  const SourceModel &S = L.source;
  auto fail = [&](StringRef key, Verdict v, std::string witness,
                  std::optional<unsigned> use = std::nullopt) {
    for (const Found &f : found)
      if (f.key == key && f.use == use)
        return;
    found.push_back({key, use, v, std::move(witness)});
  };
  struct Store {
    int64_t content = 0;
    Buf initial = Buf::A;
    bool filled = true;
    /// (version, segment that wrote it), oldest first.
    SmallVector<std::pair<int64_t, std::string>, 8> history;
  };
  Store st[3];
  st[0] = {0, Buf::A, true, {{0, "the loop's start"}}};
  st[1] = {-1, Buf::B, true, {{-1, "the loop's start"}}};
  st[2] = {INT64_MIN, Buf::C, false, {}};
  auto at = [&](Buf b) -> Store & { return st[(unsigned)b]; };
  std::string T = "T = " + std::to_string(r.T) + ": ";
  auto wroteOver = [&](Buf b, int64_t v) -> std::string {
    const auto &h = at(b).history;
    for (size_t i = 0; i < h.size(); ++i)
      if (h[i].first == v)
        return ", " + ver(v) + " was there from " + h[i].second +
               (i + 1 < h.size() ? " until " + h[i + 1].second + " wrote " +
                                       ver(h[i + 1].first)
                                 : "");
    return "";
  };
  auto step = [&](const Segment &seg, bool check) {
    if (seg.kind == Segment::CopyBack) {
      for (const Need &n : seg.needs)
        if (at(n.buf).content != n.version)
          fail(keys::Restore, Verdict::LegalityFailure,
               T + seg.name + " needs " + ver(n.version) + " in " +
                   bufName(n.buf) + ", which holds " + ver(at(n.buf).content) +
                   wroteOver(n.buf, n.version));
      Store &to = at(seg.to);
      const Store &from = at(seg.from);
      to.content = from.content;
      to.initial = from.initial;
      to.filled = from.filled;
      to.history.push_back({from.content, seg.name});
      return;
    }
    if (check) {
      for (const Need &n : seg.needs) {
        const Store &s = at(n.buf);
        if (n.origin == Origin::Produce && s.content != n.version)
          fail(keys::Entry, Verdict::RequirementUnsupplied,
               T + seg.name + " (" + n.via + ") reads " + ver(n.version) +
                   " from " + bufName(n.buf) + ", which holds " +
                   ver(s.content) + wroteOver(n.buf, n.version) +
                   (seg.boundary.empty()
                        ? ""
                        : " (at the switch: " + seg.boundary + ")"),
               n.use);
        if (n.origin == Origin::Initial && s.initial != bufAt(n.version))
          fail(keys::Unwritten, Verdict::RequirementUnsupplied,
               T + seg.name + " (" + n.via +
                   ") reads the slots no iteration writes of " +
                   ver(n.version) + " from " + bufName(n.buf) +
                   ", which hold the initial contents of " +
                   bufName(s.initial) + "; the source reads them from " +
                   bufName(bufAt(n.version)),
               n.use);
      }
      if (seg.inPlace && !seg.writes.empty())
        fail(keys::BlockOutput, Verdict::LegalityFailure,
             T + seg.name + " stores its last level into " +
                 bufName(seg.writes.back().first) +
                 ", the buffer its blocks read level 1 from: a block may "
                 "overwrite cells of its tile that a neighbouring block still "
                 "reads as halo, and nothing orders the blocks of one launch");
    }
    int64_t before[3] = {st[0].content, st[1].content, st[2].content};
    for (auto [b, v] : seg.writes) {
      at(b).content = v;
      at(b).history.push_back({v, seg.name});
    }
    if (!check)
      return;
    for (const Need &n : seg.needs) {
      if (n.origin != Origin::Checkpoint || at(n.buf).content == n.version)
        continue;
      if (before[(unsigned)n.buf] != n.version)
        fail(keys::Restore, Verdict::LegalityFailure,
             T + seg.name + " keeps " + bufName(n.buf) +
                 " as its checkpoint, which holds " +
                 ver(before[(unsigned)n.buf]) + ", not the band's entry " +
                 ver(n.version) +
                 "; an exit inside the band could not "
                 "restore it");
      else
        fail(keys::Restore, Verdict::LegalityFailure,
             T + seg.name + " overwrites its checkpoint " + ver(n.version) +
                 " in " + bufName(n.buf) + " with " + ver(at(n.buf).content) +
                 " before the band's decisions are "
                 "read; an exit inside the band could not restore it");
    }
  };
  // Half-open logical iteration spans committed by the segments.
  SmallVector<std::pair<int64_t, int64_t>, 16> spans;
  struct Delivered {
    int64_t rank, version;
    std::string after;
  };
  SmallVector<Delivered> delivered;
  for (const Segment &seg : r.segments) {
    int64_t n = std::max<int64_t>(1, seg.count);
    step(seg, true);
    auto copyAt = [&](int64_t i) { return copyOf(L, r, seg, i); };
    if (n <= 8) {
      for (int64_t i = 1; i < n; ++i)
        step(copyAt(i), true);
    } else {
      for (int64_t i = 1; i < 4; ++i)
        step(copyAt(i), true);
      for (int64_t i = n - 4; i < n - 2; ++i)
        step(copyAt(i), false);
      for (int64_t i = n - 2; i < n; ++i)
        step(copyAt(i), true);
    }
    if (seg.kind != Segment::CopyBack && !seg.discarded)
      spans.push_back(
          {seg.t0, n > 1 ? seg.t0 + n * seg.stride : seg.t1});
    for (const Publication &p : seg.publishes) {
      StringRef key = keys::Observe;
      std::string after = n > 1 ? copyAt(n - 1).name : seg.name;
      if (!p.emitted) {
        fail(key, Verdict::ConstructionUnsupported,
             T + ver(p.version) + " would be published after " + after +
                 ": " + p.why,
             p.use);
        continue;
      }
      if (at(p.buf).content != p.version) {
        std::string over = wroteOver(p.buf, p.version);
        if (!over.empty())
          fail(keys::Published, Verdict::LegalityFailure,
               T + "the host point after " + after + " reads " +
                   ver(p.version) + " from " + bufName(p.buf) +
                   ", which holds " + ver(at(p.buf).content) + over,
               p.use);
        else
          fail(key, Verdict::RequirementUnsupplied,
               T + "the host point after " + after + " reads " +
                   bufName(p.buf) + ", which holds " +
                   ver(at(p.buf).content) + ", not " + ver(p.version),
               p.use);
      }
      delivered.push_back({p.rank, p.version, after});
    }
  }
  // Check exact coverage at span boundaries, where coverage can change.
  {
    SmallVector<int64_t, 32> points = {0};
    for (auto [a, b] : spans)
      for (int64_t x : {a, b})
        if (x >= 0 && x < r.T)
          points.push_back(x);
    llvm::sort(points);
    for (int64_t x : points) {
      int64_t c = 0;
      for (auto [a, b] : spans)
        c += a <= x && x < b;
      if (c != 1 && x < r.T) {
        fail(keys::Iterations, Verdict::LegalityFailure,
             T + "logical iteration " + std::to_string(x) + " runs " +
                 std::to_string(c) + " times");
        break;
      }
    }
  }
  for (auto [i, u] : llvm::enumerate(S.uses)) {
    // checkScratch validates final bindings outside the state buffers.
    if (u.kind == UseKind::Bind && u.base)
      continue;
    if (u.kind == UseKind::Bind) {
      Buf b = bufAt(r.T + u.role);
      int64_t want = r.T - u.role;
      const Store &s = at(b);
      if (s.content != want || s.initial != b)
        fail(keys::Bind, Verdict::RequirementUnsupplied,
             T + "after the loop " + bufName(b) + " must hold " + ver(want) +
                 " (" +
                 (u.role ? "the other buffer" : "the buffer of version T") +
                 "), it holds " + ver(s.content) +
                 (s.initial != b
                      ? std::string(" over the initial contents of ") +
                            bufName(s.initial)
                      : std::string()),
             (unsigned)i);
      continue;
    }
    if (u.kind != UseKind::Observe)
      continue;
    int64_t period = std::max<int64_t>(1, S.events[u.event].period);
    StringRef key = keys::Observe;
    llvm::stable_sort(delivered, [](const Delivered &a, const Delivered &b) {
      return a.rank < b.rank;
    });
    SmallVector<int64_t> got;
    for (const Delivered &d : delivered)
      got.push_back(d.version);
    int64_t wanted = r.T / period;
    auto isWanted = [&](int64_t v) {
      return v >= period && v <= r.T && v % period == 0;
    };
    bool same = (int64_t)got.size() == wanted;
    for (size_t j = 0; same && j < got.size(); ++j)
      same = got[j] == (int64_t)(j + 1) * period;
    if (same)
      continue;
    for (int64_t v : got)
      if (!isWanted(v)) {
        fail(key, Verdict::LegalityFailure,
             T + "the host receives " + ver(v) +
                 ", which the source does not read back (it reads F^v for v "
                 "a multiple of " +
                 std::to_string(period) + ")",
             (unsigned)i);
        break;
      }
    // If the host misses a version, it misses one of the first got.size() + 1.
    for (int64_t j = 1; j <= std::min<int64_t>(wanted, got.size() + 1); ++j) {
      int64_t v = j * period;
      if (llvm::is_contained(got, v))
        continue;
      std::string inside;
      for (const Segment &seg : r.segments) {
        int64_t n = std::max<int64_t>(1, seg.count);
        int64_t end = n > 1 ? seg.t0 + n * seg.stride : seg.t1;
        if (seg.discarded || !(seg.t0 < v && v < end))
          continue;
        if (n == 1)
          inside = ": it lies inside " + seg.name +
                   ", where no host point can sit";
        else if ((v - seg.t0) % seg.stride)
          inside = ": it lies inside " +
                   copyOf(L, r, seg, (v - seg.t0) / seg.stride).name +
                   ", where no host point can sit";
      }
      fail(key, Verdict::RequirementUnsupplied,
           T + ver(v) + " never reaches the host" + inside, (unsigned)i);
      break;
    }
    for (size_t j = 0; j + 1 < got.size(); ++j)
      if (got[j] > got[j + 1]) {
        fail(key, Verdict::LegalityFailure,
             T + "the host receives " + ver(got[j]) + " before " +
                 ver(got[j + 1]) + "; the source reads them the other way",
             (unsigned)i);
        break;
      }
    for (size_t j = 0; j + 1 < got.size(); ++j)
      if (got[j] == got[j + 1]) {
        fail(key, Verdict::LegalityFailure,
             T + "the host receives " + ver(got[j]) + " twice", (unsigned)i);
        break;
      }
  }
}

/// A hash of what the realization of `plan` depends on, the SupplyCache key.
uint64_t realizationKey(const Plan &plan) {
  const StateChoices &s = plan.state;
  const LaunchPlan &p = plan.arrangement;
  const TemporalPlan *tp = plan.temporal();
  const SpeculationPlan *sp = plan.speculation();
  int64_t v[] = {(int)plan.sigma.iota,
                 p.skewed,
                 (int)p.protocol,
                 p.band,
                 p.slabRows > 0,
                 tp ? tp->k : 0,
                 sp ? sp->horizon : 0,
                 (bool)plan.readback,
                 s.hostEvery,
                 (int)s.publish,
                 s.publishDelay,
                 (int)s.unwritten,
                 s.outputToOther,
                 s.tailSteps,
                 s.evenBands,
                 s.cycle,
                 s.cycleBands,
                 s.checkpointRotation,
                 s.reversePublish,
                 s.firstAlone,
                 sp && ((p.skewed && p.protocol == Protocol::Graph) ||
                        sp->wholeGraph)
                     ? sp->captureAfter
                     : -1,
                 sp && p.skewed && sp->plainOverSlabs};
  uint64_t key = 0x9e3779b97f4a7c15ull;
  for (int64_t x : v) {
    key ^= (uint64_t)x * 0xff51afd7ed558ccdull;
    key = ((key << 27) | (key >> 37)) * 0xc4ceb9fe1a85ec53ull;
  }
  key ^= key >> 33;
  key *= 0xff51afd7ed558ccdull;
  key ^= key >> 33;
  return key;
}

SmallVector<std::pair<StringRef, std::optional<unsigned>>, 16>
simulatedKeys(const LoopInfo &L, const Plan &plan) {
  SmallVector<std::pair<StringRef, std::optional<unsigned>>, 16> k;
  for (StringRef key : {keys::Iterations, keys::Entry, keys::Unwritten,
                        keys::Published, keys::BlockOutput})
    k.push_back({key, std::nullopt});
  for (auto [i, u] : llvm::enumerate(L.source.uses)) {
    if (u.kind == UseKind::Observe)
      k.push_back({keys::Observe, (unsigned)i});
    if (u.kind == UseKind::Bind && !u.base)
      k.push_back({keys::Bind, (unsigned)i});
  }
  if (plan.speculation())
    k.push_back({keys::Restore, std::nullopt});
  return k;
}

/// Returns false, with a failure, when checkCounts gives no counts.
bool checkRealization(const LoopInfo &L, const Plan &plan,
                      SmallVectorImpl<Found> &found) {
  const LaunchPlan &p = plan.arrangement;
  const SpeculationPlan *sp = plan.speculation();
  int64_t needed = 0;
  std::optional<SmallVector<int64_t, 0>> counts =
      checkCounts(L, plan, &needed);
  if (!counts) {
    found.push_back(
        {keys::Template, std::nullopt, Verdict::ConstructionUnsupported,
         needed < 0 ? std::string("the iteration counts a check of the plan "
                                  "needs are past int64")
                    : "a check of the plan needs " + std::to_string(needed) +
                          " iteration counts, more than " +
                          std::to_string(maxCheckCounts)});
    return false;
  }

  // A speculative graph and its fallback have the same version model.
  SmallVector<Plan, 2> paths = {plan};
  if (!sp && p.skewed && p.protocol == Protocol::Graph) {
    Plan plain = plan;
    plain.arrangement.protocol = Protocol::Stream;
    paths.push_back(plain);
  }
  for (const Plan &path : paths)
    for (bool exits :
         sp ? SmallVector<bool, 2>{false, true} : SmallVector<bool, 2>{false})
      for (int64_t T : *counts)
        simulate(L, realize(L, path, T, exits), found);
  return true;
}

//===----------------------------------------------------------------------===//
// Structural validators
//===----------------------------------------------------------------------===//

using ForwardedUses = SmallVector<std::pair<unsigned, SmallVector<int64_t>>>;
ForwardedUses forwardedUses(const LoopInfo &L) {
  ForwardedUses out;
  const Kernel &k = L.kernels[0];
  for (auto [i, u] : llvm::enumerate(L.source.uses))
    if (u.kind == UseKind::Compute && u.producer && !u.dependence)
      out.push_back({(unsigned)i, cellOffset(k, u.offset.offset)});
  return out;
}

void checkHalo(const ForwardedUses &uses, const TemporalPlan &tp,
               CheckResult &r) {
  bool ok = true;
  for (const auto &[i, off] : uses) {
    for (int64_t j = 2; j <= tp.k && ok; ++j)
      for (unsigned d = 0; d < off.size() && d < tp.halo[j].size(); ++d) {
        int64_t need = tp.halo[j][d] + std::abs(off[d]);
        if (need <= tp.halo[j - 1][d])
          continue;
        failObligation(r, keys::Halo, Verdict::LegalityFailure, "checkHalo",
                       "level " + Twine(j) + " reads the producer of use u" +
                           Twine(i) + " at cell offset " + Twine(off[d]) +
                           " in dimension " + Twine(d) +
                           ", so it needs level " + Twine(j - 1) + " up to " +
                           Twine(need) +
                           " cells past the tile, which "
                           "computes only " +
                           Twine(tp.halo[j - 1][d]),
                       (unsigned)i);
        ok = false;
        break;
      }
  }
  if (ok)
    dischargeObligation(
        r, keys::Halo, "checkHalo",
        {"halo[j - 1] - halo[j] covers every producer offset in cells "
         "(readSources)"});
}

void checkBoxes(const LoopInfo &L, const ForwardedUses &uses,
                const TemporalPlan &tp, CheckResult &r) {
  for (const auto &[i, off] : uses) {
    const Use &u = L.source.uses[i];
    unsigned w = L.source.producers[*u.producer].access;
    if (w >= tp.readLo.size() || !tp.feeds[w]) {
      failObligation(r, keys::Box, Verdict::LegalityFailure, "checkBoxes",
                     "write " + Twine(w) + " feeds use u" + Twine(i) +
                         " but keeps no shared copy",
                     (unsigned)i);
      return;
    }
    for (unsigned d = 0; d < off.size(); ++d)
      if (off[d] < tp.readLo[w][d] || off[d] > tp.readHi[w][d]) {
        failObligation(r, keys::Box, Verdict::LegalityFailure, "checkBoxes",
                       "use u" + Twine(i) + " reads at cell offset " +
                           Twine(off[d]) + " in dimension " + Twine(d) +
                           ", outside the shared box of write " + Twine(w),
                       (unsigned)i);
        return;
      }
  }
  dischargeObligation(r, keys::Box, "checkBoxes",
                      {"the shared box of each write spans its read offsets "
                       "(TemporalPlan::readLo, readHi)"});
}

/// A captured band orders launches by its edges only.
void checkEdges(const LoopInfo &L, const Plan &plan, CheckResult &r) {
  const LaunchPlan &p = plan.arrangement;
  auto has = [&](unsigned j, int64_t dq, int64_t sigma) {
    return j < p.edges.size() &&
           llvm::is_contained(p.edges[j], std::make_pair(dq, sigma));
  };
  if (const TemporalPlan *tp = plan.temporal()) {
    (void)tp;
    if (p.slabRows <= 0)
      return;
    int64_t n = std::min((plan.layers.reachRows + p.slabRows - 1) / p.slabRows,
                         p.slabs - 1);
    for (int64_t sigma = -n; sigma <= n; ++sigma)
      if (!has(0, 1, sigma)) {
        failObligation(r, keys::Edges, Verdict::LegalityFailure, "checkEdges",
                       "band kernel b + 1 over slab s reads, and overwrites "
                       "what was read, over slab s " +
                           Twine(sigma < 0 ? "- " : "+ ") +
                           Twine(std::abs(sigma)) +
                           " of band kernel b, but the captured band has no "
                           "edge (1, " +
                           Twine(sigma) + ")");
        return;
      }
    dischargeObligation(r, keys::Edges, "checkEdges",
                        {"the reach of a band kernel in slabs (TileLayers)"});
    return;
  }
  std::optional<LoopInfo> view;
  const LoopInfo *A = &L;
  if (plan.speculation()) {
    view = slabView(L);
    A = &*view;
  }
  static const char *kinds[] = {"flow", "anti", "output"};
  static const char *risk[] = {
      "the read could run before the write it needs",
      "the write could overwrite a value the read still needs",
      "the later write could be overwritten by the earlier one"};
  for (const Dependence &d : A->deps) {
    int64_t dq = phaseDistance(*A, d);
    auto [lo, hi] = slabOffsets(d, p.slabRows);
    lo = std::max(lo, -(p.slabs - 1));
    hi = std::min(hi, p.slabs - 1);
    for (int64_t sigma = lo; sigma <= hi; ++sigma)
      if (!has(d.consumerKernel, dq, sigma)) {
        std::string slab = sigma == 0
                               ? "s"
                               : (Twine("s ") + (sigma > 0 ? "+ " : "- ") +
                                  Twine(std::abs(sigma)))
                                     .str();
        failObligation(
            r, keys::Edges, Verdict::LegalityFailure, "checkEdges",
            Twine("the ") + kinds[d.kind] + " dependence kernel " +
                Twine(d.producerKernel) + " -> kernel " +
                Twine(d.consumerKernel) + " at distance " + Twine(d.distance) +
                " orders the launch " + Twine(dq) +
                " phase steps back on slab " + slab +
                " before the one on slab s, but the captured band has no "
                "edge (" +
                Twine(dq) + ", " + Twine(sigma) + "); " + risk[d.kind]);
        return;
      }
  }
  dischargeObligation(r, keys::Edges, "checkEdges",
                      {"the recovered dependences with their outer offsets "
                       "(dependences)"});
}

/// The Bind uses of written bases outside the state. A replay rewrites the
/// fixed bytes discarded iterations wrote.
void checkScratch(const LoopInfo &L, const Plan &plan, CheckResult &r) {
  const SpeculationPlan *sp = plan.speculation();
  bool copies = sp && plan.arrangement.skewed;
  StringRef fixed =
      sp ? "every iteration writes the same bytes (fixedWrites)" : "";
  for (auto [i, u] : llvm::enumerate(L.source.uses)) {
    if (u.kind != UseKind::Bind || !u.base)
      continue;
    // checkTemporalPlan rejects temporal kernels with non-state writes.
    if (plan.temporal())
      continue;
    unsigned b = *u.base;
    // In-place decision records replace the readback base.
    bool inRecords =
        sp && plan.state.recordsInPlace && L.readback && b == L.readbackBase;
    if (!inRecords && (!copies || !llvm::is_contained(L.privateBases, b))) {
      dischargeObligation(r, keys::Bind,
                          "template: the launches write the base itself",
                          {fixed}, {}, (unsigned)i);
      continue;
    }
    auto [lo, hi] = L.byteRange[b];
    std::string range =
        "[" + std::to_string(lo) + ", " + std::to_string(hi) + ")";
    if (b == L.readbackBase) {
      if (lo == 0 && hi - lo == L.readbackBytes)
        dischargeObligation(r, keys::Bind,
                            "template: the last record goes back over the "
                            "base, which holds just the value read back",
                            {}, {}, (unsigned)i);
      else
        failObligation(r, keys::Bind, Verdict::LegalityFailure, "checkScratch",
                       "base " + Twine(b) + " is read back from bytes [0, " +
                           Twine(L.readbackBytes) + ") but the loop uses " +
                           range + ", and only the record goes back",
                       (unsigned)i);
      continue;
    }
    if (plan.state.fillCopies && L.writesFixed && L.replayable) {
      dischargeObligation(
          r, keys::Bind,
          "template: emitSpeculation fills every copy from the base before "
          "the first band and puts the copy of a band's last iteration back",
          {"every iteration writes the same bytes (fixedWrites)",
           "an iteration rewrites everything it reads outside the buffer of "
           "version t (replayability)"},
          {}, (unsigned)i);
      continue;
    }
    failObligation(
        r, keys::Bind, Verdict::LegalityFailure, "checkScratch",
        "base " + Twine(b) + ": after a band the copy of its last iteration " +
            "goes back over bytes " + range + " of the base, but " +
            (plan.state.fillCopies
                 ? "the bytes an iteration writes may differ between "
                   "iterations"
                 : "the copies start unfilled") +
            "; the source leaves the bytes no iteration writes as they were "
            "at the loop's entry",
        (unsigned)i);
  }
}

} // namespace

void mlir::enzyme::loopseam::checkSupplies(const LoopInfo &L, const Target &t,
                                           const Plan &plan, CheckResult &r,
                                           SupplyCache *cache) {
  const TemporalPlan *tp = plan.temporal();
  const LaunchPlan &p = plan.arrangement;
  const SpeculationPlan *sp = plan.speculation();

  SupplyCache::Outcome computed;
  const SupplyCache::Outcome *outcome = &computed;
  uint64_t key = realizationKey(plan);
  if (cache) {
    auto it = cache->outcomes.find(key);
    if (it == cache->outcomes.end()) {
      computed.simulated = checkRealization(L, plan, computed.failures);
      it = cache->outcomes.insert({key, computed}).first;
    }
    outcome = &it->second;
  } else {
    computed.simulated = checkRealization(L, plan, computed.failures);
  }
  for (const Found &f : outcome->failures)
    failObligation(r, f.key, f.verdict, "simulation", f.witness, f.use);
  static const StringRef simulated =
      "the realization simulated on the iteration counts that stand for "
      "every T (checkCounts: the run's start, its ends, and blocks of each "
      "long period)";
  if (outcome->simulated)
    for (auto [k, use] : simulatedKeys(L, plan))
      dischargeObligation(r, k, "simulation", {simulated}, {}, use);

  if (tp && !L.kernels.empty() && tp->halo.size() == (size_t)tp->k + 1) {
    ForwardedUses computed;
    const ForwardedUses *uses = &computed;
    if (cache) {
      if (!cache->forwarded)
        cache->forwarded = forwardedUses(L);
      uses = &*cache->forwarded;
    } else {
      computed = forwardedUses(L);
    }
    checkHalo(*uses, *tp, r);
    checkBoxes(L, *uses, *tp, r);
  }
  if (p.skewed && p.protocol == Protocol::Graph)
    checkEdges(L, plan, r);
  checkScratch(L, plan, r);

  auto byTemplate = [&](StringRef k, StringRef how) {
    dischargeObligation(r, k, how);
  };
  if (!tp) {
    byTemplate(
        keys::SourceBody,
        "template: cloneLaunch clones the kernel unchanged; a slab bounds the "
        "outer loop and shifts its induction variable by the slab's "
        "first row");
    byTemplate(
        keys::SourceOrder,
        "template: emitArrangement launches in source order on the default "
        "stream");
  } else {
    byTemplate(
        keys::Tiles,
        "template: emitTemporalKernel has one block per tile; the last level "
        "stores only cells of the block's own tile in its plane");
    byTemplate(
        keys::SharedLevels,
        "template: levels are separated by block barriers, and a band of more "
        "than two levels keeps two shared copies per write");
    byTemplate(
        keys::Barriers,
        "template: every thread of a block runs each level's loop and reaches "
        "its barrier; the barrier is outside conditions on data");
    byTemplate(
        keys::Progress,
        "template: plain launches and captured edges only; no block waits for "
        "another one");
  }
  byTemplate(
      keys::Results,
      "template: exitResults computes the results with the host code of the "
      "last iteration and the rotating pointers of bufAt");
  byTemplate(
      keys::Errors,
      "template: exitResults replaces the error checks by one query after the "
      "launches");
  byTemplate(
      keys::Output,
      "template: the source loop runs again without its launches after the "
      "rewrite");
  if (sp && sp->wholeGraph) {
    byTemplate(keys::Edges,
               "template: the band's launches are captured in source order "
               "on one stream, so each waits for the one before it");
    byTemplate(keys::Capture,
               "template: each captured launch waits only for the launch "
               "captured before it");
  }
  if (sp) {
    byTemplate(
        keys::Reduction,
        "template: a record is a copy of the value the source reads back; "
        "nothing regroups its reduction");
    byTemplate(
        keys::Exit,
        "template: the loop's host code runs over the recorded values in "
        "source order and the first dropped flag ends the bands");
  }
  if (L.disjointProven)
    dischargeObligation(r, keys::Alias, "byteRanges",
                        {"bases proven disjoint (byteRanges)"});
  else
    dischargeObligation(r, keys::Alias, "run-time guard", {},
                        {"byte ranges of the bases checked at run time"});
  dischargeObligation(r, keys::Count, "run-time guard", {},
                      {"the trip count is at least 1 and the iteration "
                       "counts are representable (countValid)"});
  if (sp)
    dischargeObligation(r, keys::Backend, "run-time guard", {},
                        {"device memory for the records and the checkpoint "
                         "taken before the guard"});
  if (((p.skewed && p.protocol == Protocol::Graph) || (sp && sp->wholeGraph)) &&
      t.graphs)
    dischargeObligation(r, keys::Backend, "run-time guard", {},
                        {"a refused stream, capture or replay falls back to "
                         "plain launches"});

  if (r.firstFailure())
    return;
  for (Obligation &o : r.obligations)
    if (o.status == Obligation::Open) {
      o.status = Obligation::Failed;
      o.verdict = Verdict::ConstructionUnsupported;
      o.by.assign({"no validator"});
      o.witness = "no validator discharges it for " + plan.describe();
    }
}

//===----------------------------------------------------------------------===//
// Near misses and words
//===----------------------------------------------------------------------===//

bool mlir::enzyme::loopseam::applyNearMiss(const LoopInfo &L, Plan &plan,
                                           StringRef name) {
  StateChoices &s = plan.state;
  TemporalPlan *tp = std::get_if<TemporalPlan>(&plan.node);
  LaunchPlan &p = plan.arrangement;
  if (name == "in-place-output" && tp)
    return s.outputToOther = false, true;
  if (name == "unwritten-from-input" && tp)
    return s.unwritten = StateChoices::Unwritten::BandInput, true;
  if (name == "publish-version-buffer" && tp && plan.readback)
    return s.publish = StateChoices::Publish::VersionBuffer, true;
  // A delay does not move a cycle's publications, so this needs s.cycle == 0.
  if (name == "late-publish" && tp && plan.readback && s.cycle == 0)
    return s.publishDelay = 2, true;
  if (name == "no-tail" && tp)
    return s.tailSteps = 0, true;
  if (name == "odd-band-count" && tp)
    return s.evenBands = false, true;
  // No even-band adjustment, so the count can be odd for even k.
  if (name == "cycle-odd-bands" && tp && plan.readback && tp->k >= 2 &&
      plan.readback->period % tp->k) {
    s.cycle = plan.readback->period;
    s.cycleBands = s.cycle / tp->k;
    return true;
  }
  if (name == "halo-short" && tp && tp->k >= 2 && tp->halo.size() > 1 &&
      !tp->halo[1].empty() && tp->halo[1][0] > 0) {
    tp->halo[1][0] -= 1;
    return true;
  }
  if (name == "host-every-plus-one" && !tp && s.hostEvery > 0)
    return s.hostEvery += 1, true;
  if (name == "reverse-publish" && plan.readback)
    return s.reversePublish = true, true;
  if (name == "checkpoint-two-buffers" && plan.speculation())
    return s.checkpointRotation = false, true;
  if (name == "first-band-ahead" && plan.speculation() && s.firstAlone)
    return s.firstAlone = false, true;
  if (name == "unfilled-copies" && plan.speculation() && p.skewed &&
      llvm::any_of(L.privateBases,
                   [&](unsigned b) { return b != L.readbackBase; }))
    return s.fillCopies = false, true;
  if (name == "drop-edge" && p.skewed && p.protocol == Protocol::Graph &&
      !p.edges.empty()) {
    auto &edges = p.edges[0];
    auto worst = edges.end();
    for (auto it = edges.begin(); it != edges.end(); ++it)
      if (it->first >= 1 && (worst == edges.end() ||
                             std::abs(it->second) > std::abs(worst->second)))
        worst = it;
    if (worst == edges.end())
      return false;
    edges.erase(worst);
    return true;
  }
  (void)L;
  return false;
}

StringRef mlir::enzyme::loopseam::verdictName(Verdict v) {
  switch (v) {
  case Verdict::RequirementUnsupplied:
    return "requirement unsupplied";
  case Verdict::ConstructionUnsupported:
    return "construction unsupported";
  case Verdict::LegalityFailure:
    return "legality failure";
  case Verdict::ResourceInfeasible:
    return "resource infeasible";
  }
  return "";
}

std::string mlir::enzyme::loopseam::describeObligation(const LoopInfo &L,
                                                       const Obligation &o) {
  std::string s;
  llvm::raw_string_ostream os(s);
  os << o.name() << " ";
  switch (o.status) {
  case Obligation::Open:
    os << "open";
    break;
  case Obligation::Discharged:
    os << "discharged by ";
    llvm::interleave(o.by, os, ", ");
    break;
  case Obligation::Failed:
    os << verdictName(o.verdict) << " (";
    llvm::interleave(o.by, os, ", ");
    os << ")";
    break;
  }
  os << ": " << o.what;
  if (o.use && *o.use < L.source.uses.size())
    os << " [" << describeUse(L, *o.use) << "]";
  if (!o.facts.empty()) {
    os << " [facts: ";
    llvm::interleave(o.facts, os, "; ");
    os << "]";
  }
  if (!o.guards.empty()) {
    os << " [guards: ";
    llvm::interleave(o.guards, os, "; ");
    os << "]";
  }
  if (o.status == Obligation::Failed)
    os << ": " << o.witness;
  return s;
}
