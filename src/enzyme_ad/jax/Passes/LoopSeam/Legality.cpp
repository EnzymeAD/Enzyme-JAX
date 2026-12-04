//===- Legality.cpp - LoopSeam legality checks ----------------------------===//
//===----------------------------------------------------------------------===//
//
// Checks a plan's node, arrangement and control, and the joins of two of
// them. checkSupplies in Obligations.cpp checks the rest.
//
//===----------------------------------------------------------------------===//

#include "src/enzyme_ad/jax/Passes/LoopSeam/LoopSeam.h"

#include "llvm/ADT/StringMap.h"

using namespace mlir;
using namespace mlir::enzyme;
using namespace mlir::enzyme::loopseam;

namespace {

/// The obligation key and verdict of a failure.
struct Tag {
  StringRef key;
  Verdict verdict;
};
using Bad = function_ref<void(Tag, const Twine &)>;

const char *kindName(Dependence::Kind kind) {
  switch (kind) {
  case Dependence::Flow:
    return "flow";
  case Dependence::Anti:
    return "anti";
  case Dependence::Output:
    return "output";
  }
  return "";
}

/// Some kernel writes the state buffer that holds version t (parity 0).
bool writesCurrentBuffer(const LoopInfo &L) {
  for (const Kernel &k : L.kernels)
    for (const Access &a : k.accesses)
      if (a.write && L.roles[a.base] == BaseRole::State && a.parity == 0)
        return true;
  return false;
}

/// Diagnostic labels for the units counted by LaunchPlan::band.
struct PhaseStep {
  const char *one, *many;
  /// Appended to the even-band diagnostic, or empty.
  const char *whyEven;
};
const PhaseStep sourceStep = {"logical iteration", "logical iterations", ""};
const PhaseStep bandKernelStep = {
    "band kernel", "band kernels",
    ", each of which moves the state to the other buffer"};

//===----------------------------------------------------------------------===//
// The arrangement
//===----------------------------------------------------------------------===//

/// `reach` is the node's join A check of the skewed order.
void checkSkewedBands(const Target &t, const LaunchPlan &p,
                      const PhaseStep &step, function_ref<void()> reach,
                      Bad bad) {
  if (p.slabs < 2)
    bad({keys::Slabs, Verdict::ConstructionUnsupported},
        "one slab leaves nothing to reorder");
  reach();
  if (p.band < 1)
    bad({keys::Template, Verdict::ConstructionUnsupported},
        "the band must hold at least one " + Twine(step.one));
  if (p.protocol == Protocol::Graph) {
    if (!t.graphs)
      bad({keys::Backend, Verdict::ResourceInfeasible},
          "the backend cannot capture graphs");
    // One graph serves every full band only if each starts on the same buffer.
    if (p.band % 2)
      bad({keys::Entry, Verdict::RequirementUnsupplied},
          "a graph band must hold an even number of " + Twine(step.many) +
              step.whyEven);
    // At W = 1 the capacity edge (q + 1, s - 1) -> (q, s) stays in wave
    // q + s, where capture visits phase q before q + 1.
    if (p.backpressure == 1)
      bad({keys::Capture, Verdict::ConstructionUnsupported},
          "backpressure 1 would make a launch wait for one captured after "
          "it");
    for (const auto &edges : p.edges)
      if (edges.size() > 64)
        bad({keys::Capture, Verdict::ResourceInfeasible},
            "a captured launch would wait for more than 64 others");
  } else if (p.backpressure) {
    bad({keys::Template, Verdict::ConstructionUnsupported},
        "capacity edges need the graph protocol");
  }
}

//===----------------------------------------------------------------------===//
// The node
//===----------------------------------------------------------------------===//

void checkTemporalPlan(const LoopInfo &L, const Target &t,
                       const TemporalPlan &p, Bad bad) {
  if (L.kernels.size() != 1) {
    bad({keys::TemporalBody, Verdict::ConstructionUnsupported},
        "R forwards values within one kernel per logical iteration; "
        "multistage updates are not built");
    return;
  }
  const Kernel &k = L.kernels[0];
  // Forwarding remaps memory accesses only.
  auto launch = k.launch;
  WalkResult pointerUse = launch->walk([&](Operation *op) {
    if (isa<enzymexla::Pointer2MemrefOp>(op))
      return WalkResult::advance();
    for (Value v : op->getOperands())
      if (v == L.stateValue[0] || v == L.stateValue[1])
        return WalkResult::interrupt();
    return WalkResult::advance();
  });
  if (pointerUse.wasInterrupted())
    bad({keys::TemporalBody, Verdict::ConstructionUnsupported},
        "R needs state pointers to be used only for memory views");
  // Views are made again for each access.
  WalkResult viewUse = launch->walk([&](enzymexla::Pointer2MemrefOp view) {
    for (OpOperand &use : view->getUses()) {
      Operation *user = use.getOwner();
      if (auto ld = dyn_cast<affine::AffineLoadOp>(user))
        if (ld.getMemRef() == view.getResult())
          continue;
      if (auto st = dyn_cast<affine::AffineStoreOp>(user))
        if (st.getMemRef() == view.getResult() &&
            st.getValueToStore() != view.getResult())
          continue;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (viewUse.wasInterrupted())
    bad({keys::TemporalBody, Verdict::ConstructionUnsupported},
        "R needs memory views to be used only by loads and stores");
  if (!k.pointwise)
    bad({keys::TemporalBody, Verdict::LegalityFailure},
        "R recomputes kernel instances, which needs a pointwise kernel body "
        "(this one has " +
            k.notPointwise + ")");
  if (!L.writesInjective)
    bad({keys::Forward, Verdict::LegalityFailure},
        "R needs unconditional, injective state writes");
  // The template forwards parity-1 stores, keeps the unwritten slots of both
  // buffers, and publishes a band's last level opposite its entry version.
  if (writesCurrentBuffer(L))
    bad({keys::BlockOutput, Verdict::ConstructionUnsupported},
        "R needs every state write to go to the buffer the iteration does "
        "not read its version from");
  for (const Access &a : k.accesses) {
    if (!a.linear)
      bad({keys::TemporalBody, Verdict::ConstructionUnsupported},
          "R needs linear accesses");
    if (a.write && L.roles[a.base] != BaseRole::State)
      bad({keys::Effects, Verdict::ConstructionUnsupported},
          "R cannot keep a write to a buffer outside the state");
  }
  for (const ReadSource &s : L.carry.reads)
    if (s.ambiguous)
      bad({keys::Forward, Verdict::LegalityFailure},
          "a state read cannot be forwarded from one write one iteration "
          "back");
  if (p.k < 2)
    bad({keys::Template, Verdict::ConstructionUnsupported}, "R needs k >= 2");
  SmallVector<int64_t> cells = cellExtents(k);
  if (p.tile.size() != cells.size()) {
    bad({keys::Template, Verdict::ConstructionUnsupported},
        "the tile needs " + Twine(cells.size()) + " dimensions");
    return;
  }
  for (int64_t v : p.tile)
    if (v < 1)
      bad({keys::Template, Verdict::ConstructionUnsupported},
          "tile sizes must be positive");
  if (p.threads < 1 || p.threads > t.maxThreads)
    bad({keys::Resources, Verdict::ResourceInfeasible},
        "threads per block must be in [1, " + Twine(t.maxThreads) + "]");
  if (p.sharedBytes > t.maxSharedBytes)
    bad({keys::Resources, Verdict::ResourceInfeasible},
        "the tile keeps " + Twine(p.sharedBytes) +
            " bytes of intermediate state per block, more than " +
            Twine(t.maxSharedBytes));
  int64_t flat = 1;
  for (int64_t e : cells)
    flat *= e + 2 * p.k;
  if (flat >= (int64_t(1) << 30))
    bad({keys::Resources, Verdict::ResourceInfeasible},
        "the domain is too large for 32-bit cell arithmetic");
}

//===----------------------------------------------------------------------===//
// Join A: the node and the arrangement
//===----------------------------------------------------------------------===//

/// The source kernels over slabs (G, L2), of which the last may be shorter. A
/// slab launch runs the source body on source coordinates, so only the order
/// needs a check. Returns whether skewed bands are left to check.
bool checkSourceSlabs(const LoopInfo &L, const LaunchPlan &p, Bad bad) {
  if (p.slabRows <= 0) {
    if (p.skewed)
      bad({keys::Slabs, Verdict::ConstructionUnsupported}, "L2 needs slabs");
    return false;
  }
  int64_t rows = L.kernels[0].extents[0];
  for (const Kernel &k : L.kernels)
    if (k.extents[0] != rows)
      bad({keys::Slabs, Verdict::ConstructionUnsupported},
          "the kernels do not share their outer dimension");
  if (p.slabRows > rows)
    bad({keys::Template, Verdict::ConstructionUnsupported},
        "slabs of " + Twine(p.slabRows) + " rows are larger than the " +
            Twine(rows) + " rows");
  return p.skewed;
}

/// In skewed bands, wave = slab + phase step and phase steps run in order
/// within a wave, so a producer runs first when its slab is at most the phase
/// distance ahead of the consumer's.
void checkSourceReach(const LoopInfo &L, const LaunchPlan &p, Bad bad) {
  for (const Dependence &d : L.deps) {
    int64_t dq = phaseDistance(L, d);
    int64_t hi = slabOffsets(d, p.slabRows).second;
    if (hi > dq)
      bad({keys::Reach, Verdict::LegalityFailure},
          "a " + Twine(kindName(d.kind)) + " dependence reaches " + Twine(hi) +
              " slabs ahead, more than its distance " + Twine(dq) +
              " in the skewed order");
  }
}

/// A temporal kernel in skewed bands (RL2). A band kernel is an R_k band over
/// some tiles, which the node's checks cover. Returns whether skewed bands
/// are left to check.
bool checkTileLayers(const LoopInfo &L, const LaunchPlan &r,
                     const TileLayers &p, Bad bad) {
  if (!r.skewed || L.kernels.size() != 1 || p.layerRows <= 0)
    return false;
  if (r.slabRows <= 0) {
    bad({keys::Layers, Verdict::ConstructionUnsupported}, "RL2 needs slabs");
    return false;
  }
  if (p.layersPerSlab <= 0) {
    bad({keys::Layers, Verdict::ConstructionUnsupported},
        "slabs of " + Twine(r.slabRows) +
            " rows are not whole layers of tiles (" + Twine(p.layerRows) +
            " rows each)");
    return false;
  }
  return true;
}

/// Band kernel b + 1 over slab s runs after band kernel b over slabs up to
/// s + 1, which must hold its producers and the readers of what it overwrites.
void checkTileLayerReach(const LaunchPlan &r, const TileLayers &p, Bad bad) {
  if (p.reachRows > r.slabRows)
    bad({keys::Reach, Verdict::LegalityFailure},
        "slabs of " + Twine(r.slabRows) + " rows are thinner than the " +
            Twine(p.reachRows) +
            " rows a band kernel reaches: it would depend on slabs beyond its "
            "neighbours");
}

//===----------------------------------------------------------------------===//
// The control
//===----------------------------------------------------------------------===//

/// A speculative band restores its entry version from the checkpoint, which
/// removes discarded even versions, and replays through the first exit,
/// which must overwrite discarded odd versions and writes to other bases.
void checkSpeculationPlan(const LoopInfo &L, const Target &t,
                          const SpeculationPlan &p, Bad bad) {
  if (!L.guarded || !L.readback) {
    bad({keys::Control, Verdict::ConstructionUnsupported},
        "speculation applies to loops that end on a decision read back "
        "every iteration");
    return;
  }
  if (!L.replayable)
    bad({keys::Restore, Verdict::LegalityFailure},
        "an iteration reads a value, outside the checkpointed buffer, that "
        "it did not write itself, so a replay could not reproduce it");
  if (!L.writesFixed)
    bad({keys::Restore, Verdict::LegalityFailure},
        "an iteration may write bytes chosen by data; a replay would not "
        "overwrite what an extra iteration wrote there");
  if (writesCurrentBuffer(L))
    bad({keys::Restore, Verdict::LegalityFailure},
        "an iteration writes the buffer holding its version; an extra "
        "iteration would write the buffer the checkpoint does not restore "
        "at bytes the replay does not write again");
  if (!L.extraIterationsSafe)
    bad({keys::Extra, Verdict::LegalityFailure},
        "an access runs only under a condition on data, at bytes no "
        "unconditional access touches; an extra iteration could make it "
        "where the source never does");
  if (!L.readbackPrivate)
    bad({keys::Commit, Verdict::LegalityFailure},
        "the value is read back into memory other than a private stack "
        "slot; a kernel could read it there, and the bands defer its writes");
  if (!t.deviceMemory)
    bad({keys::Backend, Verdict::ResourceInfeasible},
        "the backend cannot allocate device memory for the checkpoint and "
        "the records");
  if (p.horizon < 2)
    bad({keys::Template, Verdict::ConstructionUnsupported},
        "a speculative band needs at least two iterations");
  else if (p.horizon % 2)
    bad({keys::Restore, Verdict::ConstructionUnsupported},
        "the horizon is odd; the checkpoint is kept by rotation, which "
        "needs every band to start from the buffer of even versions");
  if (p.checkpointBytes <= 0)
    bad({keys::Restore, Verdict::ConstructionUnsupported},
        "the checkpointed buffer has no bounded byte range");
  if (p.wholeGraph && !t.graphs)
    bad({keys::Backend, Verdict::ResourceInfeasible},
        "the backend cannot capture the bands into a graph");
}

/// Returns whether the checks after it apply.
bool checkControl(const LoopInfo &L, const Target &t, const Plan &plan,
                  Bad bad) {
  if (const SpeculationPlan *sp = plan.speculation()) {
    checkSpeculationPlan(L, t, *sp, bad);
    if (!L.extraFirstSafe && !plan.state.firstAlone)
      bad({keys::Extra, Verdict::LegalityFailure},
          "the first band runs past iteration 0 before its decision is "
          "read, and touches memory the source does not touch when it stops "
          "after iteration 0");
    return true;
  }
  if (L.guarded) {
    bad({keys::Control, Verdict::LegalityFailure},
        "the loop ends on a decision read back every iteration; only "
        "speculative bands may run ahead of it");
    return false;
  }
  return true;
}

//===----------------------------------------------------------------------===//
// Joins B and C: the control with the arrangement and with the node
//===----------------------------------------------------------------------===//

/// Join B. In skewed bands each iteration's copy of the decision base
/// (LoopInfo::privateBases) is its record.
void checkSpeculativeBands(const LoopInfo &L, const Plan &plan, Bad bad) {
  const SpeculationPlan *sp = plan.speculation();
  if (!sp)
    return;
  const TemporalPlan *tp = plan.temporal();
  const LaunchPlan &p = plan.arrangement;
  int64_t iters = (tp ? tp->k : 1) * (p.skewed ? p.band : 1);
  if (iters > 0 && sp->horizon % iters)
    bad({keys::Records, Verdict::ConstructionUnsupported},
        "a speculative band of " + Twine(sp->horizon) +
            " logical iterations does not hold whole bands of " + Twine(iters));
  if (!p.skewed) {
    if (L.readback && plan.state.recordsInPlace) {
      auto [lo, hi] = L.byteRange[L.readbackBase];
      if (lo != 0 || hi - lo != L.readbackBytes)
        bad({keys::Records, Verdict::LegalityFailure},
            "the base the decision is read back from holds more than the "
            "value read back, so the kernels cannot write it into a record");
    }
    if (sp->wholeGraph && !plan.state.recordsInPlace)
      bad({keys::Records, Verdict::ConstructionUnsupported},
          "a band captured into a graph holds launches only, so its "
          "iterations must write their decisions into their records, and "
          "the base the decision is read back from holds more than the "
          "value read back");
    return;
  }
  if (!L.sinksWhyNot.empty())
    bad({keys::Records, Verdict::ConstructionUnsupported},
        "the kernels the slabs cannot lay out cannot run after them: " +
            Twine(L.sinksWhyNot));
  if (p.protocol == Protocol::Graph && sp->horizon != p.band)
    bad({keys::Records, Verdict::ConstructionUnsupported},
        "a speculative band replays one captured band, so its horizon must "
        "equal the band");
  if (L.readback) {
    auto [lo, hi] = L.byteRange[L.readbackBase];
    if (lo != 0 || hi - lo != L.readbackBytes)
      bad({keys::Records, Verdict::LegalityFailure},
          "the base the decision is read back from holds more than the "
          "value read back, so its copy per iteration is not its record");
  }
}

/// Join C. Temporal kernels would need a decision record per level from the
/// core cells, and whole-domain reductions outside the launch, in source order
/// if order matters. Nothing checks this, so keys::TemporalRecords stays open.
void checkDecisions(const Plan &plan, Bad bad) {
  if (!plan.speculation() || !plan.temporal())
    return;
}

/// The host readback needs a publication point after every period. simulate
/// checks the publications themselves.
void bindCarryReadback(const LoopInfo &L, const Plan &plan, Bad bad) {
  if (!L.carry.readback)
    return;
  const CarryReadback &readback = *L.carry.readback;
  std::string use =
      ("host readback of F^t every " + Twine(readback.period) + " iterations")
          .str();
  if (plan.speculation()) {
    bad({keys::Observe, Verdict::ConstructionUnsupported},
        Twine(use) + " requires a validated version; speculative bands do "
                     "not publish it");
    return;
  }
  if (plan.arrangement.protocol == Protocol::Graph) {
    bad({keys::Observe, Verdict::ConstructionUnsupported},
        Twine(use) + " needs a publication boundary; captured bands cannot "
                     "expose it");
    return;
  }
  if (const TemporalPlan *temporal = plan.temporal()) {
    if (plan.arrangement.skewed) {
      bad({keys::Observe, Verdict::ConstructionUnsupported},
          Twine(use) + " needs a publication boundary; skewed temporal "
                       "bands cannot expose it");
      return;
    }
    if (temporal->k < 2 ||
        (readback.period % temporal->k != 0 && plan.state.cycle == 0)) {
      bad({keys::Observe, Verdict::RequirementUnsupplied},
          Twine(use) + " cannot be supplied by temporal bands of " +
              Twine(temporal->k) + " iterations");
      return;
    }
  }
}

} // namespace

void mlir::enzyme::loopseam::checkPlan(const LoopInfo &L, const Target &t,
                                       Plan &plan, SupplyCache *cache,
                                       bool evidence) {
  // Reuse the check result's storage across candidates.
  plan.check.clear();
  plan.checkedKey = 0;
  if (plan.original)
    return;
  CheckResult &r = plan.check;
  StringRef by;
  auto bad = [&](Tag tag, const Twine &why) {
    plan.violations.push_back(why.str());
    failObligation(r, tag.key, tag.verdict, by, why);
  };
  if (!L.supported()) {
    by = "recovery";
    bad({keys::Template, Verdict::ConstructionUnsupported},
        "the source loop is not in the supported fragment");
    return;
  }
  r.evidence = evidence;
  obligationsFor(L, plan, r);
  const SourceModel &S = L.source;
  auto passed = [&](ArrayRef<StringRef> names, ArrayRef<StringRef> facts = {}) {
    for (StringRef name : names)
      dischargeObligation(r, name, by, facts);
  };
  // The facts point into the source model, which outlives the plans.
  SmallVector<StringRef, 8> allFacts(S.facts.begin(), S.facts.end());
  StringRef reads = S.facts.empty() ? StringRef() : StringRef(S.facts.front());
  StringRef dependences = L.kernels.size() == 1 && S.facts.size() > 1
                              ? StringRef(S.facts[1])
                              : reads;

  by = plan.speculation() ? "checkSpeculationPlan" : "checkControl";
  bool go = checkControl(L, t, plan, bad);
  if (plan.speculation())
    passed({keys::Control, keys::Restore, keys::Extra, keys::Commit,
            keys::Backend, keys::Template},
           allFacts);
  else
    passed({keys::Control});
  if (!go)
    return;
  by = "bindCarryReadback";
  bindCarryReadback(L, plan, bad);
  by = "checkSpeculativeBands";
  checkSpeculativeBands(L, plan, bad);
  if (plan.speculation())
    passed({keys::Records});
  by = "checkDecisions";
  checkDecisions(plan, bad);
  const LaunchPlan &p = plan.arrangement;
  if (const TemporalPlan *tp = plan.temporal()) {
    by = "checkTemporalPlan";
    checkTemporalPlan(L, t, *tp, bad);
    passed({keys::TemporalBody, keys::Forward, keys::BlockOutput, keys::Effects,
            keys::Resources, keys::Template},
           {reads});
    by = "checkTileLayers";
    if (checkTileLayers(L, p, plan.layers, bad)) {
      passed({keys::Layers});
      by = "checkSkewedBands";
      checkSkewedBands(
          t, p, bandKernelStep,
          [&] {
            StringRef outer = by;
            by = "checkTileLayerReach";
            checkTileLayerReach(p, plan.layers, bad);
            passed({keys::Reach},
                   {"the rows a band kernel reaches: its halo and one "
                    "producer offset (TileLayers)"});
            by = outer;
          },
          bad);
      passed({keys::Slabs, keys::Capture, keys::Backend, keys::Template});
    } else if (!p.skewed) {
      passed({keys::Layers});
    }
  } else {
    std::optional<LoopInfo> view;
    const LoopInfo *A = &L;
    if (plan.speculation() && p.skewed) {
      view = slabView(L);
      A = &*view;
    }
    by = "checkSourceSlabs";
    bool skewed = checkSourceSlabs(*A, p, bad);
    passed({keys::Slabs, keys::Template});
    if (skewed) {
      by = "checkSkewedBands";
      checkSkewedBands(
          t, p, sourceStep,
          [&] {
            StringRef outer = by;
            by = "checkSourceReach";
            checkSourceReach(*A, p, bad);
            passed({keys::Reach}, {dependences});
            by = outer;
          },
          bad);
      passed({keys::Capture, keys::Backend, keys::Template});
    }
  }
  // Append to `violations` only what checkSupplies adds.
  llvm::StringMap<size_t> before;
  for (const Obligation &o : r.obligations)
    if (o.status == Obligation::Failed)
      before[o.name()] = o.also.size();
  checkSupplies(L, t, plan, r, cache);
  for (const Obligation &o : r.obligations) {
    if (o.status != Obligation::Failed)
      continue;
    auto it = before.find(o.name());
    if (it == before.end())
      plan.violations.push_back(
          (verdictName(o.verdict) + ": " + o.name() + ": " + o.witness).str());
    for (size_t i = it == before.end() ? 0 : it->second; i < o.also.size(); ++i)
      plan.violations.push_back(o.also[i]);
  }
  // The emitter uses this key to verify the plan before rewriting the IR.
  if (plan.legal())
    plan.checkedKey = planKey(plan);
}
