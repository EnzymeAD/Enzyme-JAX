#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

#include <cmath>
#include <set>

#include "src/enzyme_ad/jax/Dialect/Distributed/CostCache.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Chains.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Explore.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Legality.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Lookup.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Proposals.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/MeshCostMetadata.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/UnitPlan.h"
#include "src/enzyme_ad/jax/Passes/Distributed/TermPricer.h"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_PRINTEXPLOREPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

constexpr StringLiteral kAssignmentAttrName = "distributed.term_assignment";

void printNumber(raw_ostream &os, double value) {
  if (std::isinf(value))
    os << "inf";
  else
    os << llvm::format("%g", value);
}

// The slots of a layout, one per mesh digit, as `none` or the slot's index.
void printSlotLayout(raw_ostream &os, const SlotLayout &layout) {
  os << "[";
  llvm::interleave(
      layout, os,
      [&](std::optional<unsigned> slot) {
        if (slot)
          os << *slot;
        else
          os << "none";
      },
      " ");
  os << "]";
}

void printMember(raw_ostream &os, const std::optional<SubDigit> &member) {
  if (member)
    member->print(os);
  else
    os << "none";
}

struct PrintExplorePass : public impl::PrintExplorePassBase<PrintExplorePass> {
  using PrintExplorePassBase::PrintExplorePassBase;

  void runOnOperation() override {
    maskProposal = lookupMaskProposal(maskProposalName);
    if (!maskProposal) {
      InFlightDiagnostic error =
          getOperation()->emitError("unknown mask proposal '");
      error << maskProposalName << "'; expected one of";
      for (StringRef name : maskProposalNames())
        error << " " << name;
      return signalPassFailure();
    }
    placement = lookupPlacementPolicy(placementName);
    if (!placement) {
      InFlightDiagnostic error =
          getOperation()->emitError("unknown placement policy '");
      error << placementName << "'; expected one of";
      for (StringRef name : placementPolicyNames())
        error << " " << name;
      return signalPassFailure();
    }
    if (exploreApplications == 0 || exploreLayouts == 0) {
      getOperation()->emitError(
          "explore-applications and explore-layouts must be at least 1");
      return signalPassFailure();
    }
    // Payload bytes times the batch must fit in 64 bits for any tile of up to
    // a gigabyte.
    constexpr int64_t kMaxBatch = int64_t{1} << 32;
    if (batch < 1 || batch > kMaxBatch) {
      getOperation()->emitError("batch must be between 1 and 2^32");
      return signalPassFailure();
    }
    if (frontierSize == 0) {
      getOperation()->emitError("frontier-size must be at least 1");
      return signalPassFailure();
    }
    if (!(linkPrice >= 0)) {
      getOperation()->emitError("link-price must not be negative");
      return signalPassFailure();
    }
    // The op to describe and its assignment: a derivation unit's body op at
    // its kernel's contract, or an op carrying the assignment itself.
    // A unit's kernel reading, which its key's opinion is read from; none for
    // an op carrying its assignment itself.
    struct Subject {
      Operation *op;
      TermAssignment assignment;
      std::optional<KernelReading> reading;
    };
    std::vector<Subject> subjects;
    bool ok = true;
    getOperation()->walk([&](Operation *op) {
      if (auto kernel = dyn_cast<DistributedKernelOp>(op)) {
        if (!kernel->hasAttr(kDerivationUnitAttrName))
          return;
        FailureOr<KernelReading> reading = meshFromKernel(kernel);
        Operation *body = &kernel.getBody().front().front();
        FailureOr<TermAssignment> contract =
            succeeded(reading) ? assignmentFromIR(body, *reading)
                               : FailureOr<TermAssignment>(failure());
        if (failed(contract)) {
          ok = false;
          return;
        }
        subjects.push_back({body, std::move(*contract), std::move(*reading)});
        return;
      }
      auto attribute =
          dyn_cast_or_null<DictionaryAttr>(op->getAttr(kAssignmentAttrName));
      if (!attribute)
        return;
      FailureOr<TermAssignment> assignment = parseTermAssignment(op, attribute);
      if (failed(assignment)) {
        ok = false;
        return;
      }
      subjects.push_back({op, std::move(*assignment), std::nullopt});
    });
    for (Subject &subject : subjects)
      ok &=
          succeeded(printKey(subject.op, refineToPrimeMesh(subject.assignment),
                             subject.reading ? &*subject.reading : nullptr));
    if (!ok)
      signalPassFailure();
  }

  const MaskProposal *maskProposal = nullptr;
  const PlacementPolicy *placement = nullptr;
  std::shared_ptr<TermPricer> termPricer;

  LogicalResult printKey(Operation *op, const TermAssignment &contract,
                         const KernelReading *reading) {
    FailureOr<TypedDescription> described = describe(op);
    if (failed(described))
      return failure();
    DerivationCache::Access derivation =
        getDerivationCache(&getContext()).use();
    std::optional<UnitQuery> query;
    if (unitQueryRequested) {
      KeyId unitKey = internKey(derivation, op, described->description).id;
      if (!isGrammarKind(derivation, unitKey))
        return op->emitError("unit-query needs an op of a grammar kind");
      FailureOr<UnitQuery> asked = unitQuery(derivation, op, contract, reading);
      if (failed(asked))
        return failure();
      query = std::move(*asked);
    }
    auto [key, axisMap] = derivation.expander.intern(*described);
    Opinion opinion =
        opinionOfUnit(op, reading, described->description, axisMap,
                      derivation.expander.key(key).getRoles().getAxisExtents());
    FailureOr<ChildExploreKey> read = exploreKeyOfContract(
        op, described->description, key, axisMap, contract, opinion);
    if (failed(read))
      return failure();
    const ExploreKey &explore = read->key;
    FailureOr<bool> admitted =
        getLegality(&getContext())
            .admits(derivation, key, explore.in, explore.out, op->getLoc());
    if (failed(admitted))
      return failure();
    SmallVector<MeshBinding> bindings =
        samples(explore, getPhysicalAxes(getAssignmentMesh(op, contract)));

    std::string text;
    llvm::raw_string_ostream os(text);
    os << "explore key of ";
    derivation.expander.key(key).print(os);
    if (explore.numMeshDigits() != 0)
      os << "\n";
    explore.print(os);
    if (showOpinion) {
      os << "\n";
      printOpinion(os, explore.opinion);
    }
    if (showChains)
      printChains(os, derivation.expander, key, explore.opinion,
                  showConstraints);
    os << "\nlegality: " << (*admitted ? "admitted" : "not admitted");
    os << "\nsamples " << bindings.size();
    for (auto [index, binding] : llvm::enumerate(bindings)) {
      os << "\n  sample " << index << ": axes [";
      llvm::interleave(
          binding, os, [&](size_t axis) { os << axis; }, " ");
      os << "]";
    }
    bool proposing = proposals && *admitted && hasBreaks(derivation, key);
    bool exploring = (frontier || checkU || unitQueryRequested) && *admitted &&
                     isGrammarKind(derivation, key);
    if (!proposing && !exploring) {
      op->emitRemark() << text;
      return success();
    }
    PhysicalMeshOp mesh = getAssignmentMesh(op, contract);
    MeshCostParams params = meshCostParamsFromPhysicalMesh(mesh);
    SmallVector<PhysicalCommAxisType> axes = getPhysicalAxes(mesh);
    CollectiveMemo memo(getCostCache(&getContext()),
                        mesh.getDeviceTarget().str());
    SurrogateTarget collectives{memo, params, axes};
    // Exploring prices kernels with the term pricer, so the proposals of the
    // same run use the term pricer's all-local prices too.
    Pricer pricer = elementPricer();
    if (exploring) {
      if (!termPricer) {
        FailureOr<CostSetup> setup = resolveCostSetup(getOperation());
        if (failed(setup))
          return failure();
        termPricer = std::make_shared<TermPricer>(*setup);
      }
      pricer = termPricer->allLocalPricer();
    }
    if (proposing && failed(printProposals(op, os, derivation, explore,
                                           collectives, pricer)))
      return failure();
    if (exploring && failed(printFrontier(os, derivation, explore, query, op,
                                          mesh, collectives, pricer)))
      return failure();
    op->emitRemark() << text;
    return success();
  }

  static bool isGrammarKind(DerivationCache::Access &derivation, KeyId key) {
    StringAttr kind = derivation.expander.key(key).getKind();
    return getGrammarRegistry(kind.getContext()).lookup(kind.getValue());
  }

  LogicalResult printFrontier(raw_ostream &os,
                              DerivationCache::Access &derivation,
                              const ExploreKey &explore,
                              const std::optional<UnitQuery> &query,
                              Operation *op, PhysicalMeshOp mesh,
                              const SurrogateTarget &collectives,
                              const Pricer &pricer) {
    BottomUpExpander &expander = derivation.expander;
    std::optional<MeshBinding> named;
    if (!bindingAxes.empty()) {
      named = parseBinding(op, explore, collectives);
      if (!named)
        return failure();
    }
    ExploreTarget target{
        collectives, FlatSymbolRefAttr::get(mesh.getSymNameAttr()),
        [&](DerivationCache::Access &access, KeyId key,
            const TermAssignment &assignment, Location loc) {
          return termPricer->price(access, key, assignment, loc);
        },
        pricer};
    ExploreOptions options = defaultExploreOptions();
    options.proposals = proposalOptions();
    options.frontierSize = frontierSize;
    ExploreCache cache(std::move(target), std::move(options));
    FailureOr<const ExploreFrontier *> explored =
        cache.explore(derivation, explore, op->getLoc());
    if (failed(explored))
      return failure();
    if (checkU) {
      FailureOr<size_t> checked = cache.checkU(op->getLoc(), batch);
      if (failed(checked))
        return failure();
      os << "\ncheck-u: " << (*checked != 0 ? "checked" : "nothing to check");
    }
    if (query) {
      FailureOr<Lookup> found = lookup(cache, derivation, *query, op->getLoc());
      if (failed(found))
        return failure();
      os << "\nunit query";
      os << "\n  mesh digit map [";
      llvm::interleave(
          query->meshDigitOf, os, [&](size_t digit) { os << digit; }, " ");
      os << "]\n  binding [";
      llvm::interleave(
          query->binding, os, [&](size_t axis) { os << axis; }, " ");
      os << "]\n  volume batch " << query->volume.batch;
      os << "\n  lookup: plan " << found->entry << " price ";
      printNumber(os, found->price);
    }
    if (!frontier)
      return success();

    SmallVector<MeshBinding> bindings = samples(explore, collectives.axes);
    SmallVector<Volume> classes =
        volumeClasses(collectives, tileBytesOf(expander, explore));
    auto printVolume = [&](const Volume &volume) {
      os << "batch " << volume.batch;
    };
    os << "\nfrontier " << (*explored)->size();
    for (auto [index, entry] : llvm::enumerate(**explored)) {
      const FramePlan &plan = entry.plan;
      os << "\n  plan " << index << ": ";
      printStep(os, expander, plan.step);
      for (const BreakPair &pair : plan.breaks) {
        os << "\n    relayout " << pair.relayout << " in ";
        printSlotLayout(os, pair.in);
        os << " out ";
        printSlotLayout(os, pair.out);
      }
      for (const ChildPlan &child : plan.children) {
        os << "\n    child " << child.occurrence << " "
           << expander.key(child.key.key).getKind().getValue() << " plan "
           << child.index << " batch " << child.batch;
      }
      os << "\n    summary: kernels ";
      printNumber(os, entry.summary.kernels);
      os << " collectives " << entry.summary.collectives.size();
      for (const SummaryCollective &collective : entry.summary.collectives) {
        os << "\n      collective: mesh digits [";
        llvm::interleave(
            collective.meshDigits, os, [&](size_t digit) { os << digit; }, " ");
        os << "] payload " << collective.payloadBytes << " bytes batch "
           << collective.batch;
      }
      // The first volume class is the key's own tile, which `U per sample`
      // reports; the others follow.
      os << "\n    U per sample:";
      for (const MeshBinding &binding : bindings) {
        os << " ";
        printNumber(os, priceSummary(entry.summary, collectives, binding,
                                     classes.front()));
      }
      if (named) {
        os << "\n    U at binding [";
        llvm::interleave(
            *named, os, [&](size_t axis) { os << axis; }, " ");
        os << "]: ";
        printNumber(os, priceSummary(entry.summary, collectives, *named));
        if (batch > 1) {
          os << "\n    U of binding [";
          llvm::interleave(
              *named, os, [&](size_t axis) { os << axis; }, " ");
          os << "] at batch " << batch << ": ";
          printNumber(os, priceSummary(entry.summary, collectives, *named,
                                       Volume{batch}));
        }
      }
      SmallVector<Volume> others(llvm::drop_begin(classes));
      if (batch > 1)
        others.push_back(Volume{batch});
      for (const Volume &volume : others) {
        os << "\n    U at ";
        printVolume(volume);
        os << ":";
        for (const MeshBinding &binding : bindings) {
          os << " ";
          printNumber(
              os, priceSummary(entry.summary, collectives, binding, volume));
        }
      }
      os << "\n    score: ";
      printNumber(os, entry.score);
    }
    return success();
  }

  // The named binding as a binding of `explore`'s mesh digits, or nullopt
  // after an error on `op`.
  std::optional<MeshBinding> parseBinding(Operation *op,
                                          const ExploreKey &explore,
                                          const SurrogateTarget &collectives) {
    if (bindingAxes.size() != explore.numMeshDigits()) {
      op->emitError() << "binding names " << bindingAxes.size()
                      << " mesh digits but the key has "
                      << explore.numMeshDigits();
      return std::nullopt;
    }
    MeshBinding binding;
    std::vector<uint64_t> remaining(collectives.axes.size());
    for (auto [axis, type] : llvm::enumerate(collectives.axes))
      remaining[axis] = type.getExtent();
    for (auto [digit, axis] : llvm::enumerate(bindingAxes)) {
      if (axis < 0 || static_cast<size_t>(axis) >= remaining.size()) {
        op->emitError() << "binding names physical axis " << axis
                        << " but the mesh has " << remaining.size();
        return std::nullopt;
      }
      uint64_t extent = explore.meshExtents[digit];
      if (remaining[axis] % extent != 0) {
        op->emitError() << "binding puts mesh digit " << digit
                        << " on physical axis " << axis
                        << ", which has no room left for its extent " << extent;
        return std::nullopt;
      }
      remaining[axis] /= extent;
      binding.push_back(axis);
    }
    return binding;
  }

  ProposalOptions proposalOptions() const {
    ProposalOptions options;
    options.applications = exploreApplications;
    options.layouts = exploreLayouts;
    options.linkPrice = linkPrice;
    options.frontierPolicy = lookupFrontierPolicy("soft-cover");
    options.masks = maskProposal;
    options.placement = placement;
    options.unitBatch = batch;
    return options;
  }

  // Whether `key` has a rule step: a key that is only a base case has no
  // application to propose breaks for.
  static bool hasBreaks(DerivationCache::Access &derivation, KeyId key) {
    return !ruleStepIndexesOf(derivation.expander, key).empty();
  }

  // Fails, with an error at `op`, when `pricer` could not price a key the
  // proposals needed: they would be built from zero prices.
  LogicalResult printProposals(Operation *op, raw_ostream &os,
                               DerivationCache::Access &derivation,
                               const ExploreKey &explore,
                               const SurrogateTarget &collectives,
                               const Pricer &pricer) {
    BottomUpExpander &expander = derivation.expander;
    Proposals proposals = proposeBreaks(derivation, &getContext(), explore,
                                        proposalOptions(), pricer, collectives);
    if (pricer.failed())
      return op->emitError() << "proposals need a price that can't be taken: "
                             << *pricer.failure;

    os << "\nvolumes";
    for (const Volume &volume : proposals.volumes) {
      os << "\n  ";
      os << "batch " << volume.batch;
    }
    if (batch > 1)
      os << "\n  batch " << batch << " (unit)";
    os << "\napplications";
    for (auto [index, expanded] : llvm::enumerate(proposals.applications)) {
      os << "\n  " << (index < exploreApplications ? "expand " : "skip ");
      printStep(os, expander, expanded.first);
    }
    auto printCandidate = [&](const Candidate &candidate) {
      printStep(os, expander, candidate.step);
      os << " relayout " << candidate.breakPair.relayout << " in ";
      printSlotLayout(os, candidate.breakPair.in);
      os << " out ";
      printSlotLayout(os, candidate.breakPair.out);
      os << " excess " << candidate.excess;
    };
    // The slots of each application that has a candidate, printed once per
    // application.
    std::set<unsigned> printed;
    for (const Candidate &candidate : proposals.pool) {
      if (!printed.insert(candidate.step.index).second)
        continue;
      os << "\nslots of ";
      printStep(os, expander, candidate.step);
      for (auto [index, slot] :
           llvm::enumerate(proposals.slots.at(candidate.step.index).slots)) {
        os << "\n  slot " << index << ": in ";
        printMember(os, slot.input);
        os << " out ";
        printMember(os, slot.output);
        os << " class " << slot.classIndex;
      }
    }
    os << "\npool " << proposals.pool.size();
    for (const Candidate &candidate : proposals.pool) {
      os << "\n  ";
      printCandidate(candidate);
    }
    if (!proposals.minimumExcess) {
      os << "\nno candidate";
      return success();
    }
    os << "\nsurvivors " << proposals.survivors.size() << " at excess "
       << *proposals.minimumExcess;
    for (const Proposals::Scored &scored : proposals.survivors) {
      os << "\n  ";
      printCandidate(scored.candidate);
      os << " surrogate ";
      printNumber(os, scored.surrogate);
      for (auto [volume, ratio] :
           llvm::zip_equal(proposals.volumes, scored.volumeRatios)) {
        os << "\n    ratio at batch " << volume.batch << ": ";
        printNumber(os, ratio);
      }
      if (scored.unitRatio) {
        os << "\n    ratio at unit batch " << batch << ": ";
        printNumber(os, *scored.unitRatio);
      }
    }
    os << "\nchosen " << proposals.chosen.size();
    for (const Proposals::Scored &scored : proposals.chosen) {
      os << "\n  ";
      printCandidate(scored.candidate);
    }
    return success();
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
