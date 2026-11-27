// Groups the test harness's terms by their canonical atom keys
// (AtomKeys.h), so a lit can show which assignments a key merges and which
// it keeps apart.

#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationCache.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Structure.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/MeshCostMetadata.h"
#include "src/enzyme_ad/jax/Passes/Distributed/AtomKeys.h"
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

// `term`'s key at `assignment`: a relayout's from its input to its output,
// any other term's from its own roles.
FailureOr<lns::AtomKey> keyOf(GrammarTermOp term,
                              const TermAssignment &assignment,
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
    return lns::relayoutAtomKey(
        assignment.inputs.front(), assignment.outputs.front(), assignment.mesh,
        getElementTypes(term).first.front(), linkClasses, options);
  }

  const GrammarKindEntry *entry =
      getGrammarRegistry(context).lookup(term.getKind());
  if (!entry)
    return term.emitError()
           << "the kind " << term.getKind() << " is not registered";
  FailureOr<KeyId> key = [&] {
    DerivationCache::Access derivation = getDerivationCache(context).use();
    return derivation.expander.intern(term);
  }();
  if (failed(key))
    return failure();
  OperatorAxesAttr roles = term.getRoles();
  DictionaryAttr params = term.getParamsAttr();
  SmallVector<int64_t> batchAxes;
  if (entry->peelBatch)
    batchAxes = entry->peelBatch(roles, params).batchAxes;
  lns::TermDigitRoles digitRoles = lns::termDigitRoles(
      roles, shardingTypesOf(*entry, roles, params), batchAxes, assignment);
  return lns::termAtomKey(*key, digitRoles, assignment, linkClasses, options);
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

    SmallVector<GrammarTermOp> terms;
    module.walk([&](GrammarTermOp term) {
      if (term->hasAttr(kAssignmentAttrName))
        terms.push_back(term);
    });
    std::map<lns::AtomKey, size_t> groups;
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
      FailureOr<lns::AtomKey> key = keyOf(term, *assignment, options);
      if (failed(key))
        return failure();
      size_t group = groups.try_emplace(*key, groups.size()).first->second;
      InFlightDiagnostic remark = term.emitRemark()
                                  << "atom key: group " << group;
      if (term.getKind() == kRelayoutKind)
        remark << " form "
               << forms.try_emplace(key->form, forms.size()).first->second
               << " payload " << key->size;
    }
    return success();
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
