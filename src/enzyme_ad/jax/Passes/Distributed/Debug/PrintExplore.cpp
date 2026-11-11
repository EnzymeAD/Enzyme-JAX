#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

#include <cmath>
#include <set>

#include "src/enzyme_ad/jax/Dialect/Distributed/CostCache.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Legality.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Proposals.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/MeshCostMetadata.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/UnitPlan.h"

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
    // The op to describe and its assignment: a derivation unit's body op at
    // its kernel's contract, or an op carrying the assignment itself.
    std::vector<std::pair<Operation *, TermAssignment>> subjects;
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
        subjects.emplace_back(body, std::move(*contract));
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
      subjects.emplace_back(op, std::move(*assignment));
    });
    for (auto &[op, assignment] : subjects)
      ok &= succeeded(printKey(op, refineToPrimeMesh(assignment)));
    if (!ok)
      signalPassFailure();
  }

  const MaskProposal *maskProposal = nullptr;
  const PlacementPolicy *placement = nullptr;

  LogicalResult printKey(Operation *op, const TermAssignment &contract) {
    FailureOr<TypedDescription> described = describe(op);
    if (failed(described))
      return failure();
    DerivationCache::Access derivation =
        getDerivationCache(&getContext()).use();
    auto [key, axisMap] = derivation.expander.intern(*described);
    FailureOr<ExploreKey> explore = exploreKeyOfContract(
        op, described->description, key, axisMap, contract);
    if (failed(explore))
      return failure();
    FailureOr<bool> admitted =
        getLegality(&getContext())
            .admits(derivation, key, explore->in, explore->out, op->getLoc());
    if (failed(admitted))
      return failure();
    SmallVector<MeshBinding> bindings =
        samples(*explore, getPhysicalAxes(getAssignmentMesh(op, contract)));

    std::string text;
    llvm::raw_string_ostream os(text);
    os << "explore key of ";
    derivation.expander.key(key).print(os);
    if (explore->numMeshDigits() != 0)
      os << "\n";
    explore->print(os);
    os << "\nlegality: " << (*admitted ? "admitted" : "not admitted");
    os << "\nsamples " << bindings.size();
    for (auto [index, binding] : llvm::enumerate(bindings)) {
      os << "\n  sample " << index << ": axes [";
      llvm::interleave(
          binding, os, [&](size_t axis) { os << axis; }, " ");
      os << "]";
    }
    if (!proposals || !*admitted || !hasBreaks(derivation, key)) {
      op->emitRemark() << text;
      return success();
    }
    PhysicalMeshOp mesh = getAssignmentMesh(op, contract);
    MeshCostParams params = meshCostParamsFromPhysicalMesh(mesh);
    SmallVector<PhysicalCommAxisType> axes = getPhysicalAxes(mesh);
    CollectiveMemo memo(getCostCache(&getContext()),
                        mesh.getDeviceTarget().str());
    printProposals(os, derivation, *explore, params, axes, memo);
    op->emitRemark() << text;
    return success();
  }

  // Whether `key` has a rule step: a key that is only a base case has no
  // application to propose breaks for.
  static bool hasBreaks(DerivationCache::Access &derivation, KeyId key) {
    return !ruleStepIndexesOf(derivation.expander, key).empty();
  }

  void printProposals(raw_ostream &os, DerivationCache::Access &derivation,
                      const ExploreKey &explore, const MeshCostParams &params,
                      ArrayRef<PhysicalCommAxisType> axes,
                      CollectiveMemo &memo) {
    BottomUpExpander &expander = derivation.expander;
    const FrontierPolicy *frontierPolicy =
        lookupFrontierPolicy("pointwise-min");
    ProposalOptions options;
    options.applications = exploreApplications;
    options.layouts = exploreLayouts;
    options.movePrice = movePrice;
    options.frontierPolicy = frontierPolicy;
    options.masks = maskProposal;
    options.placement = placement;
    Pricer pricer = countPricer(expander);
    Proposals proposals =
        proposeBreaks(derivation, &getContext(), explore, options, pricer,
                      SurrogateTarget{memo, params, axes});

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
      return;
    }
    os << "\nsurvivors " << proposals.survivors.size() << " at excess "
       << *proposals.minimumExcess;
    for (const Proposals::Scored &scored : proposals.survivors) {
      os << "\n  ";
      printCandidate(scored.candidate);
      os << " surrogate ";
      printNumber(os, scored.surrogate);
    }
    os << "\nchosen " << proposals.chosen.size();
    for (const Proposals::Scored &scored : proposals.chosen) {
      os << "\n  ";
      printCandidate(scored.candidate);
    }
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
