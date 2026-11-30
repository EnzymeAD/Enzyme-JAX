#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSPARTCACHE_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSPARTCACHE_H

#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsEvents.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsPlan.h"

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

// The plan search's cache of each operator's parts.
//
// A kernel's or edge's part at a leaf is a function of the factors decided for
// the logical axes it reads (its key axes), and leafBindingsOf writes an axis's
// factors from the mesh digits bound to it alone. So a part is stored under
// the op and the bound mesh digits of its key axes, its placement, which is
// computed from the plan and binding without reading IR. A plan that moves one
// group re-reads only the ops whose key axes the group holds.
namespace mlir::enzyme::distributed::lns {

// The key axes of a PreparedProgram's kernels and edges: per op, the union of
// stepAxes over its steps (a kernel's slots; an edge's input, output and
// reduced axes). They cover every logical axis the op's part reads:
// leafResolver reads only slots; collectiveLayouts reads an edge's producer
// and consumer bindings, assumed to use only its input and output meshes'
// logical axes, and its reduction groups, which are all
// getCarriedReductionBody reads. PartCache checks this on every miss in on and
// positional mode in builds with assertions.
struct OpAxes {
  // Per PreparedProgram kernel and edge, sorted DigitProgram axis indices.
  std::vector<llvm::SmallVector<unsigned>> kernels;
  std::vector<llvm::SmallVector<unsigned>> edges;
  // Per PreparedProgram kernel and edge, its ProgramOrder steps, rising: one
  // per occurrence, so a callee called twice has two.
  std::vector<llvm::SmallVector<unsigned>> kernelSteps;
  std::vector<llvm::SmallVector<unsigned>> edgeSteps;

  // The kernels and edges reading one axis, indices rising.
  struct Touching {
    llvm::ArrayRef<unsigned> kernels;
    llvm::ArrayRef<unsigned> edges;
  };
  Touching touching(unsigned axis) const;

  // `order` and `program` are built from the module `prepared` was.
  static OpAxes build(const PreparedProgram &prepared,
                      const ProgramOrder &order, const DigitProgram &program);

private:
  // Per DigitProgram axis.
  std::vector<llvm::SmallVector<unsigned>> kernelsTouching;
  std::vector<llvm::SmallVector<unsigned>> edgesTouching;
};

// Per DigitProgram axis, the mesh digits bound to it, rising.
using Placement = llvm::SmallVector<llvm::SmallVector<unsigned>>;

// The placement of the legal `plan` under `binding`, which gives each group a
// distinct mesh digit of its prime.
Placement placementOf(const DigitProgram &program, const Plan &plan,
                      llvm::ArrayRef<unsigned> binding);

// The placement of `keyAxes` flattened: per axis, its mesh digit count, then
// its mesh digits. Two placements give equal keys exactly when they bind the
// same mesh digits to each of `keyAxes`, which is what an op's part reads.
using PlacementKey = std::vector<unsigned>;
PlacementKey placementKey(llvm::ArrayRef<unsigned> keyAxes,
                          const Placement &placement);

// The `part-cache` option of distributed-search-strategies.
enum class PartCacheMode {
  // Cores are cached under the keys of what their prices read.
  On,
  // Cores are cached by placement.
  Positional,
  // Every read is leafParts.
  Off,
  // As On, and every hit is also read fresh and compared; a difference fails
  // the search.
  Check,
};

// "on", "positional", "off" or "check"; nullopt for any other text.
std::optional<PartCacheMode> parsePartCacheMode(llvm::StringRef text);

// Each op's core per placement of its key axes, priced through one
// KernelCostQuery, for the life of one search. Nothing an entry depends on
// changes within a search (the module, the prepared program, the query and the
// factors bound plans are written with), so entries are never invalidated or
// evicted.
//
// A miss reads the op as leafParts would, through a view of the leaf's
// bindings. In on and positional mode, in builds with assertions, the view
// holds only the op's key axes, so leafResolver's assertion fires on an axis
// the key omits.
// A read that fails is not stored.
//
// Two caches of one program at different link parameters can share the work
// of a miss that the links don't change (shareLinkFreeParts). A miss whose
// entry the partner holds at the same key reuses it:
// - an edge takes the partner's layouts and normal form, which read no link
//   parameters, and only prices the form at this cache's parameters; an
//   identity, or a reduction the per-device lowering can't carry, is copied;
// - a kernel is copied, price included, when its lowering reads no link
//   parameters. A unit's price includes its relayouts' collectives, and a
//   communicating term kernel's its term's collectives and communication ops
//   (KernelCost::pieces), so these are always read here, as is a rejected
//   term kernel, whose collective may be unplannable at the partner's links
//   alone.
// In check mode every reused entry is also read fresh and compared, as a hit
// is.
class PartCache {
public:
  // The arguments must outlive the cache.
  PartCache(const PreparedProgram &prepared, KernelCostQuery &query,
            const DigitProgram &program, const OpAxes &axes,
            PartCacheMode mode);

  // Has each of this cache and `other` reuse the other's link-free entries
  // on a miss. `other` must be built from the same program, axes and mode,
  // differing at most in the prepared program's mesh parameters and its
  // query's, and must outlive this cache.
  void shareLinkFreeParts(PartCache &other);
  // The same, one way only: this cache reuses `other`'s link-free entries,
  // and `other` keeps the partner it had. A cache has at most one partner.
  void reuseLinkFreePartsOf(PartCache &other);

  // The cores of `plan` at `binding`, whose factors `view` holds
  // (leafBindingsView of leafBindingsOf). Each core equals the core of
  // leafParts' read of the same leaf, order included. Fails where leafParts
  // does, with errors emitted. In check mode it also fails when a hit differs
  // from a fresh read, emitting nothing; checkFailure() then says how, naming
  // the plan and binding.
  //
  // In on, positional and check mode the view points into the cache's
  // entries, which live as long as the cache; in off mode it owns its cores.
  // Either way a caller may hold one binding's view while it reads others.
  FailureOr<LeafPartsView> read(const Plan &plan,
                                llvm::ArrayRef<unsigned> binding,
                                const LeafBindings &view);

  // A getter of the leaf's bindings, called only when a lookup reads the op:
  // in off mode, on a miss the partner can't answer, and for check mode's
  // fresh read. So a caller can build the view only when some op it looks up
  // needs it.
  using ViewGetter = function_ref<const LeafBindings &()>;

  // One op's core at `placement`, for per-op readers; `view` gives the
  // bindings read() takes. Failures are read()'s. The result lives as long as
  // the cache, or, in off mode, until the next read of the same op. A hit's
  // cached flag is its first read's.
  FailureOr<const KernelCore *> kernel(size_t index, const Placement &placement,
                                       ViewGetter view);
  // None for an identity edge.
  FailureOr<const std::optional<EdgeCore> *>
  edge(size_t index, const Placement &placement, ViewGetter view);

  // The full parts of `plan` at `binding`, for the readers that keep or write
  // them; `cores` is read()'s view at the same binding and `view` its
  // bindings. Each part's core fields are its core's in `cores`, with the
  // `cached` flag set where the core was a hit, so the parts are what
  // leafParts reads with the part cache's prices. Slots, assignments, layouts
  // and normal forms are read fresh and kept under the placement of the op's
  // key axes. Fails, emitting nothing, when a fresh read disagrees with its
  // core (checkFailure() says how); a read that fails here has failed in
  // read() already.
  FailureOr<LeafParts> detail(const Plan &plan,
                              llvm::ArrayRef<unsigned> binding,
                              const LeafBindings &view,
                              const LeafPartsView &cores);

  // Operator lookups answered from the cache, and those that missed it (read
  // fresh, or reused from the partner); both 0 in off mode.
  uint64_t getHits() const { return hits; }
  uint64_t getMisses() const { return misses; }
  // Ops detail() read fresh, which a later detail() at the same placement
  // reuses.
  uint64_t getDetailReads() const { return detailReads; }
  // Why the last failed read failed, when a check-mode hit differed from its
  // fresh read; such a failure is a fault of the cache, not of the plan.
  const std::optional<std::string> &checkFailure() const {
    return lastCheckFailure;
  }

private:
  // placementKey of an op's key axes.
  using Key = PlacementKey;

  template <typename Part> struct Lookup {
    const Part *part;
    bool hit;
  };

  // `reuse` gives the partner's entry at a key, adapted to this cache, or
  // nullopt where there is none to reuse.
  template <typename Part, typename ReadPart, typename Reuse,
            typename DescribeMismatch>
  FailureOr<Lookup<Part>> lookup(std::map<Key, Part> &entries, Part &scratch,
                                 llvm::ArrayRef<unsigned> keyAxes,
                                 const Placement &placement, ViewGetter view,
                                 Operation *op, ReadPart readPart, Reuse reuse,
                                 DescribeMismatch describeMismatch);

  FailureOr<Lookup<KernelCore>>
  lookupKernel(size_t index, const Placement &placement, ViewGetter view);
  FailureOr<Lookup<std::optional<EdgeCore>>>
  lookupEdge(size_t index, const Placement &placement, ViewGetter view);

  // `plan` and `binding` appended to the last check failure, if any.
  void nameLeafInCheckFailure(const Plan &plan,
                              llvm::ArrayRef<unsigned> binding);

  const PreparedProgram &prepared;
  KernelCostQuery &query;
  const DigitProgram &program;
  const OpAxes &axes;
  PartCacheMode mode;
  // The cache whose link-free entries this one reuses, if any.
  PartCache *partner = nullptr;
  // Indices of the edges distributed-manifest-units built, fixed by the IR.
  llvm::SmallVector<size_t> manifestedEdges;
  // Per PreparedProgram kernel and edge. A std::map, so stored cores never
  // move.
  std::vector<std::map<Key, KernelCore>> kernelEntries;
  std::vector<std::map<Key, std::optional<EdgeCore>>> edgeEntries;
  // Per op, its last off-mode read.
  std::vector<KernelCore> kernelScratch;
  std::vector<std::optional<EdgeCore>> edgeScratch;
  // detail()'s level: per PreparedProgram kernel and edge, its part read
  // fresh, under the placement of its key axes. A kernel's stored part has no
  // price; detail() takes the price from the core.
  std::vector<std::map<PlacementKey, KernelPart>> kernelDetails;
  std::vector<std::map<PlacementKey, std::optional<CollectivePart>>>
      edgeDetails;
  uint64_t hits = 0;
  uint64_t misses = 0;
  uint64_t detailReads = 0;
  std::optional<std::string> lastCheckFailure;
};

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSPARTCACHE_H
