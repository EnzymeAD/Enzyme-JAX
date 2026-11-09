#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/raw_ostream.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/CollectiveAtoms.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_ATOMIZECOLLECTIVESPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

// Prints one atom as `<space><axis>.<atom>` (e.g. `mesh0.1`, `in2.0`): a
// handle for a lit test (or a future NormalizedCollective builder) to key
// off of that only depends on the resolution's own structure, never on an
// SSA value name.
void printAtomLabel(llvm::raw_ostream &os, const AtomLabel &label) {
  switch (label.space) {
  case AtomSpace::Mesh:
    os << "mesh";
    break;
  case AtomSpace::InTile:
    os << "in";
    break;
  case AtomSpace::OutTile:
    os << "out";
    break;
  case AtomSpace::Replicate:
    os << "replicate";
    break;
  case AtomSpace::MidTile:
    os << "mid";
    break;
  }
  os << label.axis << "." << label.atom;
}

void printAtomLabels(llvm::raw_ostream &os, ArrayRef<AtomLabel> labels) {
  llvm::interleaveComma(
      labels, os, [&](const AtomLabel &label) { printAtomLabel(os, label); });
}

// Renders a resolved collective as one line per mesh axis and per tile
// dimension (its atoms' extents, major-first) followed by one line per
// reduction group and per mapping pair (the atoms it covers, as `pair k: lhs
// -> rhs`). This is deliberately the same information a NormalizedCollective
// builder (a later pass) will need to rebuild the atomic form, so pinning
// this text in a lit test doubles as a check on the resolution itself, not
// just on this pass's own formatting.
std::string describeResolution(ArrayRef<PhysicalCommAxisType> meshAxisTypes,
                               ArrayRef<int64_t> inputTile,
                               ArrayRef<int64_t> outputTile,
                               const CollectiveResolution &resolution) {
  std::string message;
  llvm::raw_string_ostream os(message);
  const CollectiveAtoms &atoms = resolution.atoms;

  auto printAxisAtoms = [&](StringRef prefix, AtomSpace space, size_t axis) {
    os << prefix << axis << ": ";
    llvm::interleaveComma(
        atoms.labelsOfAxis({space, axis}), os,
        [&](const AtomLabel &label) { os << atoms.extentOf(label); });
    os << "\n";
  };
  for (size_t a = 0; a < meshAxisTypes.size(); ++a)
    printAxisAtoms("mesh", AtomSpace::Mesh, a);
  for (size_t d = 0; d < inputTile.size(); ++d)
    printAxisAtoms("in", AtomSpace::InTile, d);
  for (size_t d = 0; d < outputTile.size(); ++d)
    printAxisAtoms("out", AtomSpace::OutTile, d);

  for (auto [i, group] : llvm::enumerate(resolution.reductionGroups)) {
    os << "reduction" << i << ": ";
    printAtomLabels(os, atoms.labelsOf(group));
    os << "\n";
  }
  for (auto [i, pair] : llvm::enumerate(resolution.pairs)) {
    os << "pair" << i << ": ";
    printAtomLabels(os, atoms.labelsOf(pair.first));
    os << " -> ";
    printAtomLabels(os, atoms.labelsOf(pair.second));
    os << "\n";
  }
  return message;
}

// An atom, made comparable across two independently-computed resolutions.
// Mesh/tile atoms compare by (space, axis, atom index): meaningful identity,
// since a mesh axis's index comes from the module's fixed physical mesh and
// a tile axis's from the tensor's own rank, independent of which pair or
// group happens to reference it. A replicate atom has no such identity --
// resolveCollectiveAtoms hands out a fresh one-off axis id per FACTOR
// occurrence (not per underlying ReplicationAxis value), so splitting one
// coarser pair into several atomic ones inherently reallocates those ids;
// only its extent is meaningful to compare.
struct ComparableAtom {
  AtomSpace space;
  size_t axis;
  size_t atom;
  uint64_t extent;

  bool operator==(const ComparableAtom &other) const {
    if (space != other.space)
      return false;
    if (space == AtomSpace::Replicate)
      return extent == other.extent;
    return axis == other.axis && atom == other.atom;
  }
};

ComparableAtom comparableAtom(const CollectiveResolution &resolution,
                              const AtomLabel &label) {
  return {label.space, label.axis, label.atom,
          resolution.atoms.extentOf(label)};
}

// Whether `before` and `after` cover the same atoms and relate them the same
// way, ignoring how atoms are bucketed into mapping-pair and reduction-group
// operands. Atomizing only changes that bucketing: a mapping pair spanning
// several pieces becomes one pair per piece. It never changes which atoms exist
// or which piece relates which atoms.
//
// This is the rewrite's self-check. It is stricter than comparing extents
// alone, but looser than textual equality of describeResolution's pair and
// group lines, since the rewrite moves those line boundaries.
bool haveEquivalentAtomStructure(ArrayRef<PhysicalCommAxisType> meshAxisTypes,
                                 ArrayRef<int64_t> inputTile,
                                 ArrayRef<int64_t> outputTile,
                                 const CollectiveResolution &before,
                                 const CollectiveResolution &after) {
  auto axisExtents = [](const CollectiveResolution &r, AtomSpace space,
                        size_t axis) {
    SmallVector<uint64_t> extents;
    for (AtomLabel label : r.atoms.labelsOfAxis({space, axis}))
      extents.push_back(r.atoms.extentOf(label));
    return extents;
  };
  for (size_t a = 0; a < meshAxisTypes.size(); ++a)
    if (axisExtents(before, AtomSpace::Mesh, a) !=
        axisExtents(after, AtomSpace::Mesh, a))
      return false;
  for (size_t d = 0; d < inputTile.size(); ++d)
    if (axisExtents(before, AtomSpace::InTile, d) !=
        axisExtents(after, AtomSpace::InTile, d))
      return false;
  for (size_t d = 0; d < outputTile.size(); ++d)
    if (axisExtents(before, AtomSpace::OutTile, d) !=
        axisExtents(after, AtomSpace::OutTile, d))
      return false;

  // Flattened across every group/pair, dropping which original operand each
  // atom came from, which is the bucketing the rewrite may change.
  auto flattenedReductionAtoms = [](const CollectiveResolution &r) {
    SmallVector<ComparableAtom> atoms;
    for (const ResolvedGroup &group : r.reductionGroups)
      for (const AtomLabel &label : r.atoms.labelsOf(group))
        atoms.push_back(comparableAtom(r, label));
    return atoms;
  };
  if (flattenedReductionAtoms(before) != flattenedReductionAtoms(after))
    return false;

  // One entry per piece: its lhs atoms against its rhs atoms.
  using ComparablePiece =
      std::pair<SmallVector<ComparableAtom>, SmallVector<ComparableAtom>>;
  auto flattenedPieces = [](const CollectiveResolution &r) {
    SmallVector<ComparablePiece> pieces;
    for (const PairPieces &pairPieces : r.pairPieces)
      for (const AtomPiece &piece : pairPieces) {
        ComparablePiece &comparable = pieces.emplace_back();
        for (const AtomLabel &label : piece.lhs)
          comparable.first.push_back(comparableAtom(r, label));
        for (const AtomLabel &label : piece.rhs)
          comparable.second.push_back(comparableAtom(r, label));
      }
    return pieces;
  };
  return flattenedPieces(before) == flattenedPieces(after);
}

// Rewrites `collective`'s own input_mesh/output_mesh/reduction_groups/
// mapping operands into atomic form: one factor per atom, with every mesh
// atom appearing once on each mesh operand and every mapping pair being one
// piece (one factor to one factor when aligned). This re-expresses the
// collective's existing index-space coverage on a finer, common basis; it never
// changes what the collective computes, only how finely its own operands cut
// the axes they already cut. `resolution` must be `collective`'s own
// resolution, from a call already made by the caller (resolveCollectiveAtoms is
// not cheap enough to justify calling it twice for the same collective).
//
// Every fresh factor/product/map is built independently at each use site,
// even where two sites end up describing the same atom (e.g. input_mesh and
// output_mesh cover the same physical atoms once
// distributed-make-replications-explicit has run): a later cse handles that
// deduplication, and this rewrite never mutates or reuses an existing
// axis-algebra value, since `mapping` (and, in principle, a mesh operand)
// may be shared with another collective that must keep seeing its own
// original operands unchanged.
void atomizeCollective(DistributedCollectiveOp collective,
                       const CollectiveResolution &resolution,
                       ArrayRef<PhysicalCommAxisType> meshAxisTypes) {
  OpBuilder builder(collective);
  AtomicOperands operands = buildAtomicOperands(resolution, meshAxisTypes,
                                                builder, collective.getLoc());
  collective.getInputMeshMutable().assign(operands.inputMesh);
  collective.getOutputMeshMutable().assign(operands.outputMesh);
  collective.getReductionGroupsMutable().assign(operands.reductionGroups);
  collective.getMappingMutable().assign(operands.mapping);
}

struct AtomizeCollectivesPass
    : public impl::AtomizeCollectivesPassBase<AtomizeCollectivesPass> {
  using AtomizeCollectivesPassBase::AtomizeCollectivesPassBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();

    FailureOr<PhysicalMeshOp> physicalMesh = findUniquePhysicalMesh(module);
    if (failed(physicalMesh)) {
      // findUniquePhysicalMesh already emitted a diagnostic.
      signalPassFailure();
      return;
    }
    SmallVector<PhysicalCommAxisType> meshAxisTypes;
    for (Attribute axisAttr : physicalMesh->getAxesAttr())
      meshAxisTypes.push_back(
          cast<PhysicalCommAxisType>(cast<TypeAttr>(axisAttr).getValue()));

    module.walk([&](DistributedCollectiveOp collective) {
      // A DistributedCollective's async handle always has exactly one
      // DistributedAwait consumer (see createCollectiveAndAwait); that
      // Await's result is the output tile shape (no mesh prefix, same as
      // input_object), and is the dialect-idiomatic way to reach it rather
      // than re-deriving it from output_type.
      assert(llvm::hasSingleElement(collective->getUsers()) &&
             "a DistributedCollective's async handle must have exactly one "
             "DistributedAwait consumer (see createCollectiveAndAwait)");
      auto await = cast<DistributedAwait>(*collective->getUsers().begin());

      auto inputTile =
          cast<RankedTensorType>(collective.getInputObject().getType())
              .getShape();
      auto outputTile =
          cast<RankedTensorType>(await.getValue().getType()).getShape();

      CollectiveResolutionError error;
      FailureOr<CollectiveResolution> resolution = resolveCollectiveAtoms(
          collective, meshAxisTypes, inputTile, outputTile, error);
      if (failed(resolution)) {
        if (error.kind != CollectiveResolutionError::Kind::NoCommonAtoms) {
          // Structural errors (a factor group not built from axis.product, a
          // factor with no provenance axis, or a physical axis outside the
          // module's mesh) are exactly what the op verifier and this pass's
          // precondition rule out for IR that reaches this pass. The pass runs
          // after distributed-make-replications-explicit, against the same
          // single physical mesh.
          llvm::report_fatal_error(
              llvm::Twine("distributed-atomize-collectives: "
                          "resolveCollectiveAtoms hit a structural error on "
                          "verifier-legal IR: ") +
              llvm::join(error.reasons, "; "));
        }
        // Cuts on an axis that do not nest: a legitimate infeasible sharding
        // candidate, not a bug (see this pass's own description in
        // Passes.td).
        collective->emitRemark()
            << "atomize-collectives: could not split into common atoms ("
            << error.reasons.front() << ")";
        return;
      }

      atomizeCollective(collective, *resolution, meshAxisTypes);

      // Re-resolve the rewritten collective instead of reusing `resolution`.
      // The remark below describes the rewritten collective, so resolving it
      // for real makes printing the remark a self-check on the rewrite.
      // input_object/output_type are untouched by the rewrite, so
      // inputTile/outputTile remain valid.
      CollectiveResolutionError postError;
      FailureOr<CollectiveResolution> postResolution = resolveCollectiveAtoms(
          collective, meshAxisTypes, inputTile, outputTile, postError);
      assert(succeeded(postResolution) &&
             "atomize-collectives: a just-atomized collective must still "
             "resolve to common atoms");
      assert(haveEquivalentAtomStructure(meshAxisTypes, inputTile, outputTile,
                                         *resolution, *postResolution) &&
             "atomize-collectives: rewriting to atomic form changed the "
             "collective's own atoms or how they relate to each other");
      assert(isCollectiveAtomic(*postResolution) &&
             "atomize-collectives: rewriting to atomic form did not actually "
             "produce an atomic collective");
      collective->emitRemark() << describeResolution(
          meshAxisTypes, inputTile, outputTile, *postResolution);
    });

    markAllAnalysesPreserved();
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
