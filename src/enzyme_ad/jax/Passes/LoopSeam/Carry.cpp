//===- Carry.cpp - The source model of a recovered loop -------------------===//
//===----------------------------------------------------------------------===//
//
// Builds and prints the source model of a supported loop from the facts
// LoopSeamAnalysis.cpp recovers. The state is carry 0, and each base outside
// the state that the loop writes is a carry with one Bind use.
//
//===----------------------------------------------------------------------===//

#include "src/enzyme_ad/jax/Passes/LoopSeam/LoopSeam.h"

#include "mlir/IR/Operation.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir;
using namespace mlir::enzyme;
using namespace mlir::enzyme::loopseam;

std::optional<unsigned> SourceModel::firstUse(UseKind kind) const {
  for (auto [i, u] : llvm::enumerate(uses))
    if (u.kind == kind)
      return i;
  return std::nullopt;
}

static DenseMap<Operation *, unsigned> programOrder(Operation *loop) {
  DenseMap<Operation *, unsigned> order;
  unsigned n = 0;
  for (Region &r : loop->getRegions())
    r.walk<WalkOrder::PreOrder>([&](Operation *op) { order[op] = n++; });
  return order;
}

void mlir::enzyme::loopseam::buildSourceModel(LoopInfo &L) {
  SourceModel &S = L.source;
  S = SourceModel();
  if (!L.supported() || !L.hasState)
    return;
  Carry state;
  state.array = "the state (buffers 0 and 1)";

  DenseMap<std::pair<unsigned, unsigned>, unsigned> producerOf;
  for (auto [j, k] : llvm::enumerate(L.kernels))
    for (auto [a, acc] : llvm::enumerate(k.accesses))
      if (acc.write && L.roles[acc.base] == BaseRole::State) {
        producerOf[{(unsigned)j, (unsigned)a}] = S.producers.size();
        state.producers.push_back(S.producers.size());
        Producer p;
        p.kind = Producer::Write;
        p.kernel = j;
        p.access = a;
        S.producers.push_back(p);
      }
  for (unsigned b : {0u, 1u}) {
    state.producers.push_back(S.producers.size());
    Producer p;
    p.kind = Producer::Initial;
    p.buffer = b;
    S.producers.push_back(p);
  }

  DenseMap<Operation *, unsigned> order = programOrder(L.loop);
  SmallVector<HostEvent, 4> events;
  auto event = [&](HostEvent::Kind kind, Operation *op, int64_t period,
                   int64_t phase, bool conditional = false) {
    HostEvent e;
    e.kind = kind;
    e.op = op;
    e.period = period;
    e.phase = phase;
    e.conditional = conditional;
    e.order = order.lookup(op);
    events.push_back(e);
  };
  if (L.carry.readback)
    event(HostEvent::Readback, L.carry.readback->op, L.carry.readback->period,
          L.carry.readback->period - 1);
  if (L.guarded && L.readback)
    event(HostEvent::Decision, L.readback, 1, 0);
  for (auto [i, o] : llvm::enumerate(L.hostOutputs)) {
    LoopInfo::OutputWhen when;
    if (i < L.hostOutputWhen.size())
      when = L.hostOutputWhen[i];
    event(HostEvent::Output, o, when.period, when.phase, when.conditional);
  }
  for (Operation *q : L.errorQueries)
    event(HostEvent::ErrorQuery, q, 1, 0);
  llvm::stable_sort(events, [](const HostEvent &a, const HostEvent &b) {
    return a.order < b.order;
  });
  {
    HostEvent after;
    after.kind = HostEvent::AfterLoop;
    after.op = L.loop;
    after.period = 0;
    after.order = order.size();
    events.push_back(after);
  }
  S.events = std::move(events);
  auto eventOf = [&](HostEvent::Kind kind) -> unsigned {
    for (auto [i, e] : llvm::enumerate(S.events))
      if (e.kind == kind)
        return i;
    return 0;
  };

  auto addUse = [&](Use u) {
    u.carry = 0;
    unsigned id = S.uses.size();
    state.uses.push_back(id);
    if (u.kind != UseKind::Compute) {
      u.operand = S.events[u.event].operands.size();
      S.events[u.event].operands.push_back(id);
    }
    S.uses.push_back(u);
  };

  if (L.kernels.size() == 1) {
    for (const ReadSource &s : L.carry.reads) {
      Use u;
      u.kind = UseKind::Compute;
      u.access = s.access;
      // A read of the other buffer sees the version one iteration older.
      u.delta = L.kernels[0].accesses[s.access].parity ? -1 : 0;
      if (s.write) {
        u.producer = producerOf.lookup({0u, *s.write});
        u.offset = s.offset;
        u.edge = llvm::any_of(s.offset.offset, [](int64_t o) { return o; });
      } else if (!s.ambiguous) {
        u.unwritten = true;
      }
      u.ambiguous = s.ambiguous;
      addUse(u);
    }
  } else {
    for (auto [i, d] : llvm::enumerate(L.deps)) {
      if (d.kind != Dependence::Flow || !llvm::any_of(d.bases, [&](unsigned b) {
            return L.roles[b] == BaseRole::State;
          }))
        continue;
      // With fixed writes, the producer rewrites the same bytes earlier in
      // this iteration, and the consumer reads that write.
      if (d.distance == 2 && d.producerKernel < d.consumerKernel &&
          L.writesFixed)
        continue;
      Use u;
      u.kind = UseKind::Compute;
      u.kernel = d.consumerKernel;
      u.dependence = i;
      u.delta = 1 - (int64_t)d.distance;
      addUse(u);
    }
  }

  if (L.carry.readback) {
    Use u;
    u.kind = UseKind::Observe;
    u.delta = 1;
    u.event = eventOf(HostEvent::Readback);
    u.bytes = L.carry.readback->bytes;
    addUse(u);
  }
  if (L.guarded && L.readback) {
    Use u;
    u.kind = UseKind::Control;
    u.delta = 1;
    u.event = eventOf(HostEvent::Decision);
    u.bytes = L.readbackBytes;
    addUse(u);
  }
  for (unsigned role : {0u, 1u}) {
    Use u;
    u.kind = UseKind::Bind;
    u.delta = role ? -1 : 0;
    u.role = role;
    u.event = S.events.size() - 1;
    addUse(u);
  }
  S.carries.push_back(std::move(state));

  bool scratch = false;
  for (unsigned b = 0; b < L.bases.size(); ++b) {
    if (L.roles[b] != BaseRole::Other)
      continue;
    Carry c;
    c.array = "base " + std::to_string(b) + ", outside the state";
    for (auto [j, k] : llvm::enumerate(L.kernels))
      for (auto [a, acc] : llvm::enumerate(k.accesses))
        if (acc.write && acc.base == b) {
          c.producers.push_back(S.producers.size());
          Producer p;
          p.kind = Producer::Write;
          p.kernel = j;
          p.access = a;
          S.producers.push_back(p);
        }
    Use u;
    u.kind = UseKind::Bind;
    u.carry = S.carries.size();
    u.base = b;
    u.event = S.events.size() - 1;
    u.operand = S.events[u.event].operands.size();
    S.events[u.event].operands.push_back(S.uses.size());
    c.uses.push_back(S.uses.size());
    S.uses.push_back(u);
    S.carries.push_back(std::move(c));
    scratch = true;
  }

  if (L.kernels.size() == 1) {
    unsigned forwarded = 0, unwritten = 0, ambiguous = 0;
    for (const ReadSource &s : L.carry.reads)
      (s.ambiguous ? ambiguous : s.write ? forwarded : unwritten) += 1;
    S.facts.push_back(std::to_string(forwarded) +
                      " state reads from a write "
                      "one iteration back, " +
                      std::to_string(unwritten) +
                      " of slots no iteration writes, " +
                      std::to_string(ambiguous) +
                      " not forwardable (access relations, readSources)");
  }
  S.facts.push_back(std::to_string(L.deps.size()) +
                    " dependences between kernel instances up to two "
                    "iterations apart (access relations, dependences)");
  if (L.writesInjective)
    S.facts.push_back("state writes injective and unconditional (injectivity)");
  if (L.writesFixed)
    S.facts.push_back("every iteration writes the same bytes (fixedWrites)");
  if (L.replayable)
    S.facts.push_back("an iteration rewrites everything it reads outside the "
                      "buffer of version t (replayability)");
  if (L.guarded && L.extraIterationsSafe)
    S.facts.push_back("an iteration past the exit touches only memory the "
                      "source touches, once the source has run an iteration "
                      "of each parity (extraIterations)");
  if (L.guarded && L.extraFirstSafe)
    S.facts.push_back("the first band touches only memory iteration 0 "
                      "touches, on each physical base (extraIterations)");
  if (L.guarded && L.readbackPrivate)
    S.facts.push_back("the decision is read back into a private stack slot "
                      "(recoverGuarded)");
  if (L.carry.readback)
    S.facts.push_back("the read back copies a prefix of the updated state "
                      "every " +
                      std::to_string(L.carry.readback->period) +
                      " iterations (recoverCarryReadback)");
  if (!L.errorQueries.empty())
    S.facts.push_back("after a failed launch the body only reports and exits "
                      "(errorPathOf)");
  S.facts.push_back(L.disjointProven
                        ? "bases proven disjoint (byteRanges)"
                        : "byte ranges of the bases checked at run time "
                          "(byteRanges)");
  S.stated.push_back("both state buffers are read after the loop");
  if (scratch)
    S.stated.push_back(
        "the bases outside the state the loop writes are read after the loop");
}

//===----------------------------------------------------------------------===//
// Source model diagnostics
//===----------------------------------------------------------------------===//

static std::string version(int64_t delta, StringRef t = "t") {
  std::string s = ("F^" + t).str();
  if (delta > 0)
    return "F^(" + t.str() + " + " + std::to_string(delta) + ")";
  if (delta < 0)
    return "F^(" + t.str() + " - " + std::to_string(-delta) + ")";
  return s;
}

std::string mlir::enzyme::loopseam::describeProducer(const LoopInfo &L,
                                                     unsigned id) {
  const Producer &p = L.source.producers[id];
  std::string s = "p" + std::to_string(id) + " ";
  if (p.kind == Producer::Initial)
    return s + "initial contents of state buffer " + std::to_string(p.buffer);
  s += "write " + std::to_string(p.access) + " of kernel " +
       std::to_string(p.kernel);
  unsigned base = L.kernels[p.kernel].accesses[p.access].base;
  if (L.roles[base] != BaseRole::State)
    return s + " to base " + std::to_string(base);
  return s + ", F^(t + 1)";
}

std::string mlir::enzyme::loopseam::describeEvent(const LoopInfo &L,
                                                  unsigned id) {
  const HostEvent &e = L.source.events[id];
  std::string s = "e" + std::to_string(id) + " ";
  std::string when;
  if (e.conditional)
    when = "after the iterations where its condition on host values holds";
  else if (e.period == 1)
    when = "after every iteration";
  else if (e.phase == e.period - 1)
    when = "after iteration t when (t + 1) % " + std::to_string(e.period) +
           " == 0";
  else
    when = "after iteration t when t % " + std::to_string(e.period) +
           " == " + std::to_string(e.phase);
  switch (e.kind) {
  case HostEvent::Readback:
    s += "host read back of the state, " + when;
    break;
  case HostEvent::Decision:
    s += "decision to go on, " + when;
    break;
  case HostEvent::Output:
    s += "host output on host values, " + when + " (run again after the loop)";
    break;
  case HostEvent::ErrorQuery:
    s += "error query, " + when + " (deferred to one query after the loop)";
    break;
  case HostEvent::AfterLoop:
    s += "after the loop: the loop's results and both state buffers";
    if (llvm::any_of(e.operands,
                     [&](unsigned u) { return L.source.uses[u].base; }))
      s += ", and the bases outside the state the loop writes";
    break;
  }
  if (!e.operands.empty()) {
    s += ", reads";
    for (unsigned u : e.operands)
      s += " u" + std::to_string(u);
  }
  return s;
}

std::string mlir::enzyme::loopseam::describeUse(const LoopInfo &L,
                                                unsigned id) {
  const SourceModel &S = L.source;
  const Use &u = S.uses[id];
  std::string s = "u" + std::to_string(id) + " ";
  switch (u.kind) {
  case UseKind::Compute: {
    s += "compute: ";
    if (u.dependence) {
      const Dependence &d = L.deps[*u.dependence];
      return s + "kernel " + std::to_string(d.consumerKernel) +
             " reads what kernel " + std::to_string(d.producerKernel) +
             " wrote " + std::to_string(d.distance) + " iteration(s) back, " +
             version(u.delta);
    }
    s += "read " + std::to_string(u.access) + " of kernel " +
         std::to_string(u.kernel);
    if (u.ambiguous)
      return s + " sees several writes or one two iterations back";
    if (u.unwritten)
      return s +
             " reads slots no iteration writes, the initial contents of "
             "the buffer of " +
             version(u.delta);
    s += " <- p" + std::to_string(*u.producer) + " at offset [";
    llvm::raw_string_ostream os(s);
    llvm::interleaveComma(u.offset.offset, os);
    os << "], " << version(u.delta);
    if (u.edge)
      os << "; at the domain's edge the initial contents of its buffer";
    return s;
  }
  case UseKind::Control:
    return s + "control: the decision after iteration t reads " +
           std::to_string(u.bytes) + " bytes of base " +
           std::to_string(L.readbackBase) + " computed from " + version(1) +
           " (e" + std::to_string(u.event) + ")";
  case UseKind::Observe:
    return s + "observe: F^v for v = p, 2p, ... (p = " +
           std::to_string(S.events[u.event].period) + "), first " +
           std::to_string(u.bytes) + " bytes (e" + std::to_string(u.event) +
           ")";
  case UseKind::Bind:
    if (u.base)
      return s + "bind: after the loop base " + std::to_string(*u.base) +
             " holds the last value the loop writes to each byte, and its "
             "entry contents in the bytes no iteration writes (e" +
             std::to_string(u.event) + ", operand " +
             std::to_string(u.operand) + ")";
    return s + "bind: after the loop " +
           (u.role ? std::string("the other buffer holds F^(T - 1)")
                   : std::string("the buffer of version T holds F^T")) +
           " (e" + std::to_string(u.event) + ", operand " +
           std::to_string(u.operand) + ")";
  }
  return s;
}

void mlir::enzyme::loopseam::printSourceModel(const LoopInfo &L,
                                              raw_ostream &os) {
  const SourceModel &S = L.source;
  if (S.carries.empty()) {
    os << "  source model: none\n";
    return;
  }
  os << "  source model: " << S.producers.size() << " producers, "
     << S.uses.size() << " uses, " << S.events.size() << " host events\n";
  for (unsigned i = 0; i < S.producers.size(); ++i)
    os << "    producer " << describeProducer(L, i) << "\n";
  for (unsigned i = 0; i < S.events.size(); ++i)
    os << "    event " << describeEvent(L, i) << "\n";
  for (auto [c, carry] : llvm::enumerate(S.carries)) {
    os << "    carry c" << c << " " << carry.array << ": producers";
    for (unsigned p : carry.producers)
      os << " p" << p;
    os << ", uses";
    for (unsigned u : carry.uses)
      os << " u" << u;
    os << "\n";
    for (unsigned u : carry.uses)
      os << "      use " << describeUse(L, u) << "\n";
  }
  for (const std::string &f : S.facts)
    os << "    fact: " << f << "\n";
  for (const std::string &f : S.stated)
    os << "    stated, not checked: " << f << "\n";
}
