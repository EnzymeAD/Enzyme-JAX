#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_LEAF_PARTS_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_LEAF_PARTS_H

#include "src/enzyme_ad/jax/Dialect/Distributed/CollectiveCost.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/NormalizedCollective.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/JSON.h"

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

// The pieces a candidate is priced from, computed from a completed search leaf
// without binding the leaf's decisions into IR or running the lowering passes:
// each kernel's price at its slot assignment, and each edge collective's
// layouts and normal form.

namespace mlir::enzyme::distributed {

// The factors the search decided for each logical axis, major-first. Every
// logical axis a slot of the program uses must have its full extent covered
// (a completed leaf does), by physical factors of the module's
// GetPhysicalMeshAxes and by device-local factors.
using LeafBindings =
    llvm::DenseMap<Value, SmallVector<TypedValue<axis::AxisFactorType>>>;

// The resolver of the slots of the unbound program under `bindings`: a slot's
// logical factor reads as the factors decided for its axis, and every other
// factor as readFactor does. It gives what readSlotFactors gives on the module
// with the decisions applied, so the readers of OpAssignments.h run on the
// unbound program unchanged. `bindings` must outlive the resolver.
std::function<FailureOr<SlotFactors>(Value)>
leafResolver(const LeafBindings &bindings);

// What is fixed across the leaves of one search: the program's kernels and edge
// collectives, how many times each runs, and the mesh and cost setup.
struct PreparedProgram {
  struct Kernel {
    DistributedKernelOp op;
    int64_t multiplicity;
    // KernelFingerprint::of the op, passed to every price of it.
    KernelFingerprint fingerprint;
  };
  struct Edge {
    DistributedCollectiveOp op;
    int64_t multiplicity;
  };

  CostSetup setup;
  MeshCostParams meshParams;
  // In program order. Ops no call path from main reaches are left out.
  SmallVector<Kernel> kernels;
  SmallVector<Edge> edges;

  // Emits an error and fails when there is no unique mesh, no backend for its
  // device_target, no function @main, or a call cycle ("call cycle through
  // <function>").
  // `module` must outlive the result.
  //
  // A kernel or edge runs once per path of calls from main to its function (a
  // callee is entered once per call site), and once if it sits in main or
  // outside any function.
  static FailureOr<PreparedProgram> build(ModuleOp module);
};

// One kernel at a leaf.
struct KernelPart {
  DistributedKernelOp kernel;
  int64_t multiplicity = 1;
  // The factors of each of the kernel's slots, and the assignment of its
  // operands and results they give.
  SmallVector<SlotFactors> slots;
  TermAssignment assignment;
  // The part of the slots the kernel's lowering depends on (canonicalSlots).
  std::string canonicalSlots;
  // Empty until priced.
  KernelCost cost;
  // The per-device bytes of the kernel's operands and results: their local
  // types under `assignment`, with the element types of its body's arguments
  // and yielded values, as partsToJson reads them. Set when the kernel is
  // priced with a latency, so that events built from a cached part don't
  // recompute it; none when a local type isn't static.
  std::optional<double> touchedBytes;
};

// One edge collective at a leaf that is not an identity: its layouts differ, or
// it reduces over a mesh digit.
struct CollectivePart {
  DistributedCollectiveOp collective;
  int64_t multiplicity = 1;
  CollectiveLayouts layouts;
  NormalizedCollective normalized;
  // The sum of the plan's step durations in nanoseconds, or why the collective
  // can't be planned.
  std::optional<int64_t> cost;
  // The plan's steps in chain order (CostCache::CollectiveEntry::steps); null
  // when the collective can't be planned.
  std::shared_ptr<const std::vector<PrimitiveStep>> steps;
  std::string unplannable;
  // Whether the price came from a cache: the CostCache, or the plan search's
  // part cache.
  bool cached = false;
};

struct LeafParts {
  std::vector<KernelPart> kernels;
  std::vector<CollectivePart> collectives;
  // Indices into PreparedProgram::edges of the edges that move nothing: they
  // lower to their input, so they have no part.
  SmallVector<size_t> identityEdges;
  // Indices into PreparedProgram::edges of the edges that
  // distributed-manifest-units built from units' plans
  // (kDerivationTermAttrName).
  SmallVector<size_t> manifestedEdges;
};

// A leaf's parts read in place: per kernel and per edge of the
// PreparedProgram they were read from, in its order, a pointer to the part and
// whether it was a hit in the plan search's part cache. A view either borrows
// parts stored elsewhere (a part cache's entries, or a LeafParts), which must
// outlive it, or owns them.
//
// Pricing and event readers read views, so that a cached read copies no part.
// Readers that keep or write whole parts (the candidate log, check-parts, the
// answer's parts) take materialize()'s copy.
class LeafPartsView {
public:
  struct Kernel {
    const KernelPart *part = nullptr;
    // Whether the part came from a part cache, and so its price did.
    bool hit = false;
  };
  struct Edge {
    // Null for an identity edge, which has no part.
    const CollectivePart *part = nullptr;
    bool hit = false;
  };

  // A view of parts stored elsewhere, which must outlive it. `kernels` and
  // `edges` are per PreparedProgram kernel and edge.
  LeafPartsView(std::vector<Kernel> kernels, std::vector<Edge> edges,
                ArrayRef<size_t> manifestedEdges);
  // A view of `parts`, as leafParts orders them, which must outlive it; no
  // part is a hit. Implicit, as ArrayRef's conversion from a vector is.
  LeafPartsView(const LeafParts &parts);
  // A temporary LeafParts would be destroyed while the view points into it.
  LeafPartsView(LeafParts &&) = delete;
  LeafPartsView(const LeafParts &&) = delete;
  // A view that owns `parts`, as leafParts orders them.
  static LeafPartsView owning(LeafParts parts);

  ArrayRef<Kernel> kernels() const { return kernelParts; }
  ArrayRef<Edge> edges() const { return edgeParts; }
  // Indices into PreparedProgram::edges, as LeafParts::manifestedEdges.
  ArrayRef<size_t> manifestedEdges() const { return manifested; }

  // The parts copied into a LeafParts, with each hit's `cached` flag set,
  // since its price came from a cache.
  LeafParts materialize() const;

private:
  std::vector<Kernel> kernelParts;
  std::vector<Edge> edgeParts;
  ArrayRef<size_t> manifested;
  // The parts an owning view points into. Held on the heap, so that moving
  // the view keeps its pointers valid.
  std::unique_ptr<const LeafParts> owned;
};

// Reads `kernel`'s slots through `resolve`, and prices it through `query`
// unless that is null, with `fingerprint` if given (KernelCostQuery::price).
// `programMesh` is as for meshFromKernel: a PreparedProgram's setup.mesh.
FailureOr<KernelPart>
readKernelPart(DistributedKernelOp kernel, int64_t multiplicity,
               SlotResolver resolve, PhysicalMeshOp programMesh,
               KernelCostQuery *query = nullptr,
               const KernelFingerprint *fingerprint = nullptr);

// The part of `program.edges[index]` at the leaf `resolve` reads, or nullopt
// when the edge is an identity, as leafParts reads it. Fails, with errors
// emitted, when its layouts can't be read or it can't be normalized.
FailureOr<std::optional<CollectivePart>>
readEdgePart(const PreparedProgram &program, size_t index,
             SlotResolver resolve);

// The unit and term a manifested kernel or edge stands for, or nullopt for a
// part of the program itself. An edge's tag is on its Await.
std::optional<std::pair<int64_t, int64_t>> getManifestedTerm(Operation *op);

// The parts of the program at the leaf `resolve` reads. Kernels are priced
// through `query`, collectives through plan() memoized in the CostCache. A
// kernel that can't be lowered, a collective that can't be planned and a
// reduction the per-device lowering can't carry are recorded in their parts,
// not failures. Fails, with errors emitted, only when a slot or an edge's
// layouts can't be read.
FailureOr<LeafParts> leafParts(const PreparedProgram &program,
                               KernelCostQuery &query, SlotResolver resolve);

// The mesh cost parameters as text, at full precision, for keying what they
// determine.
std::string meshParamsKey(const MeshCostParams &params);

// The cost of `normalized` on a mesh with `params`, memoized in the CostCache
// under the normal form and the parameters, which determine the plan.
// `cached` says whether the memo already held it.
CostCache::CollectiveEntry
priceNormalized(const NormalizedCollective &normalized,
                const MeshCostParams &params, MLIRContext *context,
                bool &cached);

// What a leaf costs: the sums of multiplicity times price over its kernels and
// over its collectives, in nanoseconds. Kernels are priced in doubles and
// collectives in whole nanoseconds, as their prices are produced.
struct LeafCost {
  double kernels = 0;
  double collectives = 0;
  // Empty when every part has a price. Otherwise it describes the first part
  // that has none (a rejected kernel or an unplannable collective) and the
  // sums above are not a cost.
  std::string unpriceable;

  double total() const { return kernels + collectives; }
};

LeafCost sumLeafCost(const LeafPartsView &parts);

// What differs between the parts of the same program read two ways (the leaf's
// resolver against the factors in IR the decisions were applied to), one
// description per difference, empty when they agree.
//
// The bound program has its derivation units manifested: each unit of the leaf
// is compared term by term with the kernels and edges its plan became
// (describeUnitMismatch; a sparse unit's relayouts only by whether they have
// an edge and by its cost), and the other parts one to one.
SmallVector<std::string> describePartsMismatch(const LeafParts &leaf,
                                               const LeafParts &bound);
// Two reads of one kernel; when both are unit parts, also their plans (a guide
// plan and its frontier member) and their terms' kinds, latencies and step
// atoms' axes.
SmallVector<std::string> describeKernelMismatch(const KernelPart &leaf,
                                                const KernelPart &bound);
SmallVector<std::string>
describeCollectiveMismatch(const CollectivePart &leaf,
                           const CollectivePart &bound);

// The parts as the JSON of a candidate's parts.json.
llvm::json::Value partsToJson(const LeafParts &parts);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_LEAF_PARTS_H
