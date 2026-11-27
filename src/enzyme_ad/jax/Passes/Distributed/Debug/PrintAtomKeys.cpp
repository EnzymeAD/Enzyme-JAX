// Groups the test harness's terms by their canonical atom keys
// (AtomKeys.h), so a lit can show which assignments a key merges and which
// it keeps apart.

#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationCache.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Structure.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/MeshCostMetadata.h"
#include "src/enzyme_ad/jax/Passes/Distributed/AtomKeys.h"
#include "src/enzyme_ad/jax/Passes/Distributed/AtomLedger.h"
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"

#include <map>

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_PRINTATOMKEYSPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

constexpr StringLiteral kAssignmentAttrName = "distributed.term_assignment";

// Whether `assignment` gives each of `term`'s tensors the term's rank and
// dimension sizes, which the key functions take for granted. Emits an error
// on the term otherwise.
LogicalResult verifyAssignmentShape(GrammarTermOp term,
                                    const TermAssignment &assignment) {
  if (assignment.inputs.size() != term.getInputs().size() ||
      assignment.outputs.size() != term.getOutputs().size())
    return term.emitError()
           << "the assignment has " << assignment.inputs.size()
           << " inputs and " << assignment.outputs.size()
           << " outputs, but the term has " << term.getInputs().size()
           << " and " << term.getOutputs().size();
  OperatorAxesAttr roles = term.getRoles();
  for (bool isOutput : {false, true}) {
    ArrayRef<TensorAssignment> tensors =
        isOutput ? assignment.outputs : assignment.inputs;
    for (auto [position, tensor] : llvm::enumerate(tensors)) {
      std::string name = getTensorPositionName(isOutput, position);
      int64_t rank = roles.getMappings(isOutput)[position].getRank();
      if (static_cast<int64_t>(tensor.dims.size()) != rank)
        return term.emitError()
               << name << " of the assignment has " << tensor.dims.size()
               << " dimensions, but the term's has " << rank;
      for (auto [dimension, digits] : llvm::enumerate(tensor.dims))
        if (getDimensionSize(digits) !=
            roles.getDimExtent(isOutput, position, dimension))
          return term.emitError()
                 << name << " of the assignment has size "
                 << getDimensionSize(digits) << " in dimension " << dimension
                 << ", but the term's has "
                 << roles.getDimExtent(isOutput, position, dimension);
    }
  }
  return success();
}

// A harness term keyed: its key and, for a non-relayout term, its kind and
// interned propagation key, which pricing it needs.
struct KeyedTerm {
  lns::AtomKey key;
  const GrammarKindEntry *entry = nullptr;
  KeyId id = 0;
};

// `term`'s key at `assignment`: a relayout's from its input to its output,
// any other term's from its own roles (termDigitRolesOf).
FailureOr<KeyedTerm> keyOf(GrammarTermOp term, const TermAssignment &assignment,
                           const lns::AtomKeyOptions &options) {
  MLIRContext *context = term.getContext();
  PhysicalMeshOp mesh = getAssignmentMesh(term, assignment);
  lns::LinkClasses linkClasses =
      lns::linkClassesOf(meshCostParamsFromPhysicalMesh(mesh), assignment.mesh);
  if (term.getKind() == kRelayoutKind) {
    if (assignment.inputs.front().dims != assignment.outputs.front().dims)
      return term.emitError() << "a relayout is keyed only between tensors "
                                 "factored alike, but its input and output "
                                 "dims differ";
    return KeyedTerm{lns::relayoutAtomKey(
        assignment.inputs.front(), assignment.outputs.front(), assignment.mesh,
        getElementTypes(term).first.front(), linkClasses, options)};
  }

  const GrammarKindEntry *entry =
      getGrammarRegistry(context).lookup(term.getKind());
  if (!entry)
    return term.emitError()
           << "the kind " << term.getKind() << " is not registered";
  FailureOr<KeyId> id = [&] {
    DerivationCache::Access derivation = getDerivationCache(context).use();
    return derivation.expander.intern(term);
  }();
  if (failed(id))
    return failure();
  lns::TermDigitRoles digitRoles =
      lns::termDigitRolesOf(*entry, term, assignment);
  return KeyedTerm{
      lns::termAtomKey(*id, digitRoles, assignment, linkClasses, options),
      entry, *id};
}

struct PrintAtomKeysPass
    : public impl::PrintAtomKeysPassBase<PrintAtomKeysPass> {
  using PrintAtomKeysPassBase::PrintAtomKeysPassBase;

  void runOnOperation() override {
    if (failed(run()))
      signalPassFailure();
  }

  LogicalResult run() {
    ModuleOp module = getOperation();
    lns::AtomKeyOptions options;
    if (reductions == "off") {
      options.batchLabels = options.sameAxis = options.linkClass =
          options.payloadParameter = lns::KeyReduction::Off;
    } else if (reductions != "on") {
      return module.emitError() << "reductions must be `on` or `off`, found `"
                                << reductions << "`";
    }
    if (check && reductions == "off")
      return module.emitError() << "check needs reductions=on";
    if (check)
      options.batchLabels = options.sameAxis = options.linkClass =
          options.payloadParameter = lns::KeyReduction::Check;

    // Under `check`, every term is priced through one ledger on the module's
    // cost setup (resolveCostSetup, which needs the module's one
    // PhysicalMesh), so each hit is compared with its positional price.
    std::optional<KernelCostQuery> query;
    std::optional<lns::AtomLedger> ledger;
    if (check) {
      FailureOr<CostSetup> setup = resolveCostSetup(module);
      if (failed(setup))
        return failure();
      query.emplace(*setup);
      ledger.emplace(*query, options);
    }

    SmallVector<GrammarTermOp> terms;
    module.walk([&](GrammarTermOp term) {
      if (term->hasAttr(kAssignmentAttrName))
        terms.push_back(term);
    });
    std::map<lns::AtomKey, size_t> groups;
    SmallVector<size_t> groupSizes;
    SmallVector<bool> groupIsRelayout;
    std::map<std::vector<int64_t>, size_t> forms;
    for (GrammarTermOp term : terms) {
      auto attribute =
          dyn_cast<DictionaryAttr>(term->getAttr(kAssignmentAttrName));
      if (!attribute)
        return term.emitError()
               << kAssignmentAttrName << " must be a dictionary";
      FailureOr<TermAssignment> assignment =
          parseTermAssignment(term, attribute);
      if (failed(assignment) ||
          failed(verifyAssignmentShape(term, *assignment)))
        return failure();
      FailureOr<KeyedTerm> keyed = keyOf(term, *assignment, options);
      if (failed(keyed))
        return failure();
      auto [found, inserted] = groups.try_emplace(keyed->key, groups.size());
      if (inserted) {
        groupSizes.push_back(0);
        groupIsRelayout.push_back(term.getKind() == kRelayoutKind);
      }
      size_t group = found->second;
      ++groupSizes[group];
      InFlightDiagnostic remark = term.emitRemark()
                                  << "atom key: group " << group;
      if (term.getKind() == kRelayoutKind)
        remark << " form "
               << forms.try_emplace(keyed->key.form, forms.size()).first->second
               << " payload " << keyed->key.size;
      remark.report();
      if (ledger && failed(price(*ledger, term, *assignment, *keyed)))
        return failure();
    }
    if (!ledger)
      return success();
    // Every merged assignment was checked against its positional price, and
    // a difference stopped the pass above, so a group of several priced as
    // one. Where the ledger keys terms positionally (termKeysApply), a term
    // group's assignments were each priced apart and nothing was compared.
    bool termsMerged = ledger->termKeysCanonical();
    if (!termsMerged)
      module.emitRemark() << "atom ledger: term keys positional, the mesh "
                             "doesn't number its devices densely";
    for (auto [group, size] : llvm::enumerate(groupSizes))
      if (size > 1)
        module.emitRemark()
            << "atom key: group " << group << ": " << size << " assignments, "
            << (termsMerged || groupIsRelayout[group] ? "one price"
                                                      : "priced apart");
    const lns::AtomLedger::Stats &stats = ledger->stats;
    module.emitRemark() << "atom ledger: term misses " << stats.termMisses
                        << " relayout form misses " << stats.relayoutFormMisses
                        << " relayout size misses " << stats.relayoutSizeMisses
                        << " hits " << stats.hits << " checks " << stats.checks;
    return success();
  }

  // Prices `term` through `ledger`; a check difference is an error on it.
  LogicalResult price(lns::AtomLedger &ledger, GrammarTermOp term,
                      const TermAssignment &assignment,
                      const KeyedTerm &keyed) {
    FailureOr<double> priced =
        term.getKind() == kRelayoutKind
            ? ledger.priceRelayout(assignment.inputs.front(),
                                   assignment.outputs.front(), assignment.mesh,
                                   getElementTypes(term).first.front(), term)
            : ledger.priceTerm(*keyed.entry, term, term, keyed.id, assignment);
    if (succeeded(priced))
      return success();
    // A check difference means a canonical key merged atoms that price
    // differently: a key bug, or a cost model breaking the keys' assumptions
    // (AtomKeys.h). No valid input reaches it while the keys hold, so it has
    // no diagnostic test.
    if (const std::optional<std::string> &failure = ledger.checkFailure())
      return term.emitError() << *failure;
    return failure();
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
