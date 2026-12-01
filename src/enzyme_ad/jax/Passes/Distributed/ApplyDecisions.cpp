#include "src/enzyme_ad/jax/Passes/Distributed/ApplyDecisions.h"

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "mlir/Pass/PassManager.h"
#include "llvm/ADT/MapVector.h"

namespace mlir::enzyme::distributed {
using namespace mlir::enzyme::axis;

namespace {

/**
 * Applies a list of decisions by rewriting the axes they decide.
 *
 * The decisions reference axis Values from the module the search actually
 * ran over. This pass can either apply them to that same module directly
 * (`createInPlace`, `originalToCloned == nullptr`, decided axis Values are
 * used as-is) or replay them onto a clone of it (`create`, used for the
 * disposable clones made by `cloneAndApplyDecisions`), in which case
 * an IR mapper is required to go from the original to the clone's axes. We
 * also expect each logical axis to currently not be factored: any factors
 * should have the whole extent of the axis. This pass effectively replaces
 * any products of the axis factors with ones using the decisions.
 *
 * TODO: this replacement logic belongs in `Dialect/Axis/Utilities.h` with a
 * general signature. Users of an axis that are not products are unhandled.
 */
class ApplyPartialDecisions
    : public PassWrapper<ApplyPartialDecisions, OperationPass<ModuleOp>> {
private:
  AxisDecisions decisions;
  // Owns the detached ops the decided factors live on.
  std::shared_ptr<const void> keepAlive;
  IRMapping *originalToCloned;
  // Records, for in-place application only, splices of detached
  // search-created ops (see resolve() below) keyed by their original Value,
  // so a second decision referencing the same op reuses the splice instead
  // of duplicating it. Serves the same role originalToCloned serves for the
  // disposable-clone case.
  IRMapping inPlaceSplices;
  // In place only: the chunk run items to write, and the most chunks any
  // may take.
  std::vector<ChunkWrite> chunks;
  unsigned maxChunks;

  ApplyPartialDecisions(AxisDecisions decisions,
                        std::shared_ptr<const void> keepAlive,
                        IRMapping *originalToCloned,
                        std::vector<ChunkWrite> chunks = {},
                        unsigned maxChunks = 0)
      : decisions(std::move(decisions)), keepAlive(std::move(keepAlive)),
        originalToCloned(originalToCloned), chunks(std::move(chunks)),
        maxChunks(maxChunks) {}

  // Writes `chunks` on their ops, a unit's items gathered into one array.
  // Written before the factors change, which leaves the ops in place.
  void writeChunks() {
    MLIRContext *context = &getContext();
    llvm::MapVector<Operation *, SmallVector<std::pair<int64_t, ChunkItem>>>
        unitItems;
    for (const ChunkWrite &write : chunks) {
      assert(write.item.count() <= maxChunks &&
             "no item is chunked more than max-chunks times");
      if (write.term) {
        unitItems[write.target].push_back({*write.term, write.item});
        continue;
      }
      assert(!write.target->hasAttr(kChunkAttrName) &&
             "an op is an item of one run");
      write.target->setAttr(kChunkAttrName,
                            buildChunkAttribute(context, write.item));
    }
    for (auto &[unit, items] : unitItems)
      unit->setAttr(kChunkAttrName, buildUnitChunkAttribute(context, items));
  }

  // Resolves a Value from the module the decisions were made against to its
  // counterpart in the module this pass is actually rewriting.
  //
  // Most decided Values (logical mesh axes, physical mesh factors) are
  // already real ops belonging to that source module. Applying in place,
  // those resolve to themselves; replaying onto a disposable clone, they
  // resolve through the IR mapper (populated by the clone that created the
  // whole module).
  //
  // A factor's provenance axis (getFactorProvenanceAxis) can instead be a
  // detached, search-created op with no counterpart in either target, such as
  // the device-local axis of a factor LeafFactors::deviceLocalFactor makes,
  // which only the search's LeafFactors keeps alive. It is cloned into the
  // target module the first time it is needed. The clone recurses over the op's
  // operands, although a provenance op is always a single hop: every
  // AxisFactorOp's axis operand resolves directly to its root axis (see the
  // TemporaryOpGuard comment in Dialect/Axis/Utilities.h).
  Value resolve(Value original, OpBuilder &builder) {
    Operation *defOp = original.getDefiningOp();
    if (!defOp || defOp->getBlock())
      return originalToCloned ? originalToCloned->lookupOrNull(original)
                              : original;

    IRMapping &spliceMap =
        originalToCloned ? *originalToCloned : inPlaceSplices;
    if (Value mapped = spliceMap.lookupOrNull(original))
      return mapped;

    for (Value operand : defOp->getOperands())
      resolve(operand, builder);

    builder.clone(*defOp, spliceMap);
    return spliceMap.lookup(original);
  }

public:
  // ApplyPartialDecisions is a hand-rolled PassWrapper (not generated via
  // GEN_PASS_DEF) defined in an anonymous namespace, so it needs an explicit
  // TypeID: PassWrapper's implicit fallback (TypeID::get<PassT>()) refuses
  // anonymous-namespace types when it can detect them, which some LLVM
  // builds only actually check under assertions/debug configurations.
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ApplyPartialDecisions)

  static std::unique_ptr<ApplyPartialDecisions>
  create(AxisDecisions decisions, std::shared_ptr<const void> keepAlive,
         IRMapping &originalToCloned) {
    return std::unique_ptr<ApplyPartialDecisions>(new ApplyPartialDecisions(
        std::move(decisions), std::move(keepAlive), &originalToCloned));
  }

  static std::unique_ptr<ApplyPartialDecisions>
  createInPlace(AxisDecisions decisions, std::shared_ptr<const void> keepAlive,
                std::vector<ChunkWrite> chunks, unsigned maxChunks) {
    return std::unique_ptr<ApplyPartialDecisions>(
        new ApplyPartialDecisions(std::move(decisions), std::move(keepAlive),
                                  nullptr, std::move(chunks), maxChunks));
  }

  void runOnOperation() override {
    ModuleOp targetModule = getOperation();
    writeChunks();
    OpBuilder builder(&getContext());
    builder.setInsertionPointToStart(targetModule.getBody());

    for (auto &[origAxis, origFactors] : decisions) {
      if (origFactors.empty()) {
        // Nothing decided for this axis yet; leave its pristine
        // representation untouched.
        continue;
      }

      Value targetAxisVal = resolve(origAxis, builder);
      if (!targetAxisVal) {
        origAxis.getDefiningOp()->emitError(
            "logical axis has no counterpart in the target module");
        return signalPassFailure();
      }
      auto targetAxis = cast<TypedValue<AxisTypeInterface>>(targetAxisVal);

      // Discover what to replace *before* building any new axis.factor
      // referencing targetAxis. Otherwise a newly-built factor (e.g. the
      // residual below) would itself show up as a use of targetAxis and be
      // mistaken for part of its current state.
      auto oldFactorOps = findAxisFactors(targetAxis);
      if (failed(oldFactorOps))
        return signalPassFailure();
      llvm::SmallVector<TypedValue<AxisFactorType>> oldFactors;
      for (AxisFactorOp oldFactorOp : *oldFactorOps)
        oldFactors.push_back(castTypedValue<AxisFactorType>(
            oldFactorOp.getResult(), "AxisFactorType"));

      llvm::SmallVector<TypedValue<AxisFactorType>> targetFactors;
      int64_t decidedExtent = 1;
      for (TypedValue<AxisFactorType> origFactor : origFactors) {
        auto origProvenance = getFactorProvenanceAxis(origFactor);
        if (failed(origProvenance)) {
          origFactor.getDefiningOp()->emitError(
              "failed to resolve provenance axis for a decided factor");
          return signalPassFailure();
        }
        Value targetProvenance = resolve(*origProvenance, builder);
        if (!targetProvenance) {
          origFactor.getDefiningOp()->emitError(
              "decided factor's provenance axis has no counterpart in the "
              "target module");
          return signalPassFailure();
        }
        int64_t extent = getFactorExtent(origFactor);
        decidedExtent *= extent;
        auto targetFactor =
            builder.create<AxisFactorOp>(origFactor.getLoc(), targetProvenance,
                                         extent, getFactorStride(origFactor));
        targetFactors.push_back(castTypedValue<AxisFactorType>(
            targetFactor.getResult(), "AxisFactorType"));
      }

      int64_t remainder = getAxisExtent(targetAxis) / decidedExtent;
      if (remainder > 1) {
        auto residualFactor = builder.create<AxisFactorOp>(
            targetAxisVal.getLoc(), targetAxisVal, remainder, 1);
        targetFactors.push_back(castTypedValue<AxisFactorType>(
            residualFactor.getResult(), "AxisFactorType"));
      }

      if (failed(replaceAxisFactors(oldFactors, targetFactors, builder)))
        return signalPassFailure();
    }
  }
};

} // namespace

std::unique_ptr<Pass>
createApplyDecisionsPass(AxisDecisions decisions,
                         std::shared_ptr<const void> keepAlive,
                         IRMapping &originalToCloned) {
  return ApplyPartialDecisions::create(std::move(decisions),
                                       std::move(keepAlive), originalToCloned);
}

std::unique_ptr<Pass> createApplyDecisionsInPlacePass(
    AxisDecisions decisions, std::shared_ptr<const void> keepAlive,
    std::vector<ChunkWrite> chunks, unsigned maxChunks) {
  return ApplyPartialDecisions::createInPlace(
      std::move(decisions), std::move(keepAlive), std::move(chunks), maxChunks);
}

OwningOpRef<ModuleOp>
cloneAndApplyDecisions(ModuleOp originalModule, const AxisDecisions &decisions,
                       std::shared_ptr<const void> keepAlive,
                       bool disableVerifier, const UnitLoweringOptions &units,
                       bool &pipelineOk, bool lowerCollectives) {
  IRMapping mapper;
  OwningOpRef<ModuleOp> clonedModule(
      cast<ModuleOp>(originalModule->clone(mapper)));

  PassManager pm(originalModule.getContext(), ModuleOp::getOperationName());
  pm.enableVerifier(!disableVerifier);
  pm.addPass(createApplyDecisionsPass(decisions, std::move(keepAlive), mapper));
  if (lowerCollectives)
    buildDistributedSearchLoweringPipeline(pm, "", units);
  else
    buildDistributedSearchPipelineBeforeCollectiveLowering(pm, "", units);
  pipelineOk = succeeded(pm.run(*clonedModule));
  return clonedModule;
}

OwningOpRef<ModuleOp>
cloneAndBindDecisions(ModuleOp originalModule, const AxisDecisions &decisions,
                      std::shared_ptr<const void> keepAlive,
                      bool disableVerifier, const UnitLoweringOptions &units,
                      bool manifestUnits) {
  IRMapping mapper;
  OwningOpRef<ModuleOp> clonedModule(
      cast<ModuleOp>(originalModule->clone(mapper)));
  PassManager pm(originalModule.getContext(), ModuleOp::getOperationName());
  pm.enableVerifier(!disableVerifier);
  pm.addPass(createApplyDecisionsPass(decisions, std::move(keepAlive), mapper));
  if (manifestUnits)
    addManifestUnitsPass(pm, units);
  if (failed(pm.run(*clonedModule)))
    return nullptr;
  return clonedModule;
}

} // namespace mlir::enzyme::distributed
