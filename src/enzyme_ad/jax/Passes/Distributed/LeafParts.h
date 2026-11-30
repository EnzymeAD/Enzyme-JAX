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

// What a kernel's price and events read at a leaf: everything of its part but
// the slots it was read at. The plan search caches cores, and readers that
// price or build events read only these fields.
struct KernelCore {
  DistributedKernelOp kernel;
  int64_t multiplicity = 1;
  // The part of the slots the kernel's lowering depends on (canonicalSlots).
  std::string canonicalSlots;
  // Empty until priced.
  KernelCost cost;
  // The per-device bytes of the kernel's operands and results: their local
  // types under the part's assignment, with the element types of its body's
  // arguments and yielded values, as partsToJson reads them. Set when the
  // kernel is priced with a latency, so that events built from a cached core
  // don't recompute it; none when a local type isn't static.
  std::optional<double> touchedBytes;
};

// One kernel at a leaf.
struct KernelPart : KernelCore {
  // The factors of each of the kernel's slots, and the assignment of its
  // operands and results they give.
  SmallVector<SlotFactors> slots;
  TermAssignment assignment;
};

// What an edge collective's price and events read at a leaf: everything of
// its part but its layouts.
struct EdgeCore {
  DistributedCollectiveOp collective;
  int64_t multiplicity = 1;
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

// One edge collective at a leaf that is not an identity: its layouts differ, or
// it reduces over a mesh digit.
struct CollectivePart : EdgeCore {
  CollectiveLayouts layouts;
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

// Per PreparedProgram edge, its part in `parts`, or null for an identity
// edge.
std::vector<const CollectivePart *> collectivesByEdge(const LeafParts &parts);

// A leaf's cores read in place: per kernel and per edge of the PreparedProgram
// they were read from, in its order, a pointer to the core and whether it was
// a hit in the plan search's part cache. A view either borrows cores stored
// elsewhere (a part cache's entries, or a LeafParts' parts), which must
// outlive it, or owns them.
//
// Pricing and event readers read views, so that a cached read copies nothing.
// Readers that keep or write whole parts (the candidate log, check-parts,
// memory-check, the answer's parts) read them through PartCache::detail.
class LeafPartsView {
public:
  struct Kernel {
    const KernelCore *core = nullptr;
    // Whether the core came from a part cache, and so its price did.
    bool hit = false;
  };
  struct Edge {
    // Null for an identity edge, which has no collective.
    const EdgeCore *core = nullptr;
    bool hit = false;
  };

  // A view of cores stored elsewhere, which must outlive it. `kernels` and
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

  ArrayRef<Kernel> kernels() const { return kernelCores; }
  ArrayRef<Edge> edges() const { return edgeCores; }
  // Indices into PreparedProgram::edges, as LeafParts::manifestedEdges.
  ArrayRef<size_t> manifestedEdges() const { return manifested; }

private:
  std::vector<Kernel> kernelCores;
  std::vector<Edge> edgeCores;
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
// Two reads of one kernel; when both are unit parts, also their plans and
// their terms' kinds, latencies and step atoms' axes.
SmallVector<std::string> describeKernelMismatch(const KernelPart &leaf,
                                                const KernelPart &bound);
SmallVector<std::string>
describeCollectiveMismatch(const CollectivePart &leaf,
                           const CollectivePart &bound);
// A collective's steps as text: per step its kind, its atoms as (physical
// axis, stride, extent), payloads, latency, per-axis volume and demand and
// transfer time. An atom's index in its normal form is left out, since it
// only names the atom. "none" for null steps.
std::string describeSteps(const std::vector<PrimitiveStep> *steps);

// Differences between two reads of one core: the fields its price and events
// read, and for a kernel also its touched bytes.
SmallVector<std::string> describeKernelCoreMismatch(const KernelCore &leaf,
                                                    const KernelCore &bound);
SmallVector<std::string> describeEdgeCoreMismatch(const EdgeCore &leaf,
                                                  const EdgeCore &bound);

// The parts as the JSON of a candidate's parts.json.
llvm::json::Value partsToJson(const LeafParts &parts);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_LEAF_PARTS_H
