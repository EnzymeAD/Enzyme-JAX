#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_KERNEL_COST_QUERY_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_KERNEL_COST_QUERY_H

#include "mlir/IR/Diagnostics.h"
#include "mlir/Pass/PassManager.h"
#include "stablehlo/dialect/StablehloOps.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/CollectiveCost.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/CostBackend.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/CostCache.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/NormalizedCollective.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ShardyKernelLowering.h"

#include <memory>
#include <optional>
#include <string>

namespace mlir::enzyme::distributed {

class UnitExplorer;
struct DerivationUnit;
class TermPricer;
struct TermPieces;
struct MaterializedPlan;
namespace lns {
class MaskFrontiers;
class SparseArchive;
} // namespace lns

// The mesh a module's kernels are costed on, and the backend and target that
// cost them.
struct CostSetup {
  PhysicalMeshOp mesh;
  CostBackend *backend;
  CostTarget target;
};

// The setup of the unique physical mesh in `module`. Emits an error and fails
// when there is no unique mesh or no backend is registered for its
// device_target, which is user input.
FailureOr<CostSetup> resolveCostSetup(ModuleOp module);

// Canonicalization and CSE of a kernel's standalone module, so kernels that
// differ only in incidental ways (dead ops, duplicate subexpressions, op order
// canonicalization fixes) share a cache entry. Region simplification stays off,
// as in the lowering pipeline, so @kernel's block arguments, and with them its
// signature, are kept.
class KernelModuleSimplifier {
public:
  explicit KernelModuleSimplifier(MLIRContext *context);
  LogicalResult operator()(ModuleOp kernelModule);

private:
  PassManager passManager;
};

// `kernelModule` printed without locations.
std::string printWithoutLocations(ModuleOp kernelModule);

// A clone of a kernel lowered alone in a scratch module, as the cost path
// lowers it (KernelCostQuery): its body is the per-device program, it has no
// partitioning left, and it takes the partition id as its last argument when
// the body reads it.
struct ScratchKernel {
  OwningOpRef<ModuleOp> module;
  DistributedKernelOp kernel;
};

// Lowers a clone of `kernel` alone on `mesh` (the setup's mesh, or a chunk mesh
// on which `reading` holds the chunk digit) over slots rebuilt from
// `reading`'s factors: refineKernel, lowerKernelPerDevice and
// hoistPartitionId on the clone, with the body's sharding attributes and
// rules dropped as the lowering pipeline drops them. `options` are the
// Shardy lowering's. Fails with the lowering's errors emitted.
FailureOr<ScratchKernel>
lowerKernelOnScratch(PhysicalMeshOp mesh, DistributedKernelOp kernel,
                     const KernelReading &reading,
                     const ShardyKernelLoweringOptions &options = {});

// Writes `kernelModule`, the simplified module built from `op` (a kernel, or
// the operator a derivation unit's term is lowered for), as a new file
// `<stem>-<unique>.mlir` under `directory`, which is created if needed.
LogicalResult dumpKernelModule(Operation *op, ModuleOp kernelModule,
                               StringRef directory, StringRef stem = "kernel");

// The key of the text level of the CostCache: a digest of the backend, the
// target and the simplified kernel module, which together determine the
// backend's output. `simplifiedKernelModule` must be verified, as
// KernelModuleSimplifier leaves it: the key is printed without re-verifying.
std::string kernelTextKey(const CostBackend &backend, const CostTarget &target,
                          ModuleOp simplifiedKernelModule);

// Has `backend` annotate the simplified `kernelModule` in place and records the
// result in the text level of `cache` under `textKey`. Fails with the
// backend's diagnostic.
FailureOr<CostCache::AnnotatedKernel> annotateAndCache(CostCache &cache,
                                                       llvm::StringRef textKey,
                                                       CostBackend &backend,
                                                       const CostTarget &target,
                                                       ModuleOp kernelModule);

// Collects the errors emitted while it is alive, with their locations and
// notes (but not the dump of the op an error is on), so a failure can be cached
// or reported at the place that asked. Other diagnostics pass through.
class ErrorCollector {
public:
  // `fallback` is what str() says when a failure emitted no error.
  ErrorCollector(MLIRContext *context, std::string fallback)
      : fallback(std::move(fallback)),
        handler(context, [this](Diagnostic &diagnostic) {
          if (diagnostic.getSeverity() != DiagnosticSeverity::Error)
            return failure();
          llvm::raw_string_ostream os(messages);
          if (!messages.empty())
            os << "; ";
          os << diagnostic.getLocation() << ": " << diagnostic.str();
          for (Diagnostic &note : diagnostic.getNotes()) {
            // The op dump MLIR attaches to a diagnostic is the size of the
            // module around it.
            if (llvm::StringRef(note.str())
                    .starts_with("see current operation"))
              continue;
            os << " (note " << note.getLocation() << ": " << note.str() << ")";
          }
          return success();
        }) {}

  // The errors joined, or the fallback when none was emitted.
  std::string str() const { return messages.empty() ? fallback : messages; }

private:
  std::string fallback;
  std::string messages;
  ScopedDiagnosticHandler handler;
};

// What KernelCostQuery::price returns.
struct KernelCost {
  // The sum of distributed.latency over the kernel's lowered ops, in
  // nanoseconds. Empty when the kernel was rejected.
  std::optional<double> latency;
  // Why the kernel can't be priced; set exactly when `latency` is empty.
  std::string rejection;
  // Whether the price came from a cache: the structural level of the
  // CostCache (the unit level, for a derivation unit), or the plan search's
  // part cache.
  bool cached = false;
  // For a derivation unit, its plan and price as cached.
  std::optional<CostCache::UnitEntry> unit;
  // For a term kernel whose term communicates, its pieces as the per-device
  // lowering emits them (priceTermKernel): the glue kernel before the term,
  // the term's cut, then the glue kernel after it. Their reads name the
  // kernel's operands as TermInput, and the term's pieces read a folded glue
  // chain where the lowering does. Only the rollout reads them, as it reads a
  // unit's communicating term; `latency` stays their serial sum. Null for any
  // other kernel. Shared, so that copying a part doesn't copy it.
  std::shared_ptr<const CostCache::UnitEntry::Cut> pieces;
};

// Where a derivation unit's plan, and so its price, comes from.
enum class UnitPlans {
  // The fixed plan (choosePlan): the unit's first string that dominates its
  // contract, its terms priced one by one.
  Fixed,
  // The cheapest plan of the unit's explore key at the contract's binding
  // (lookup). distributed-manifest-units cannot lower such a plan.
  Explored,
  // The unit's mask priced from its guide (GuideUnitOptions): from its mask
  // frontier, or by a path solve. distributed-manifest-units lowers the
  // solve's plan.
  Guide,
  // The unit's mask priced by the sparse deriver over segment plans
  // (SparseUnitOptions, SparseDerivation.h): from a search's archive, or as a
  // first answer of a deriver of its own.
  Sparse,
};

// `unit-plans` option values: "fixed", "explored", "guide" and "sparse".
// Returns nullopt for any other text.
std::optional<UnitPlans> parseUnitPlans(llvm::StringRef text);

// How a path solve's DP visits the previous layouts of a change
// (lns::solvePath). Every mode gives the same plan and cost while
// minimumMovePrice is a floor under every change that moves data, which
// assertion builds check on each priced change. A change that can't be priced
// fails a solve only where that solve visits it.
enum class PathPrune {
  // Skips the previous layouts that minimumMovePrice shows can't win.
  On,
  // Prices every previous layout whose consumed price alone could win.
  Off,
  // Both at every relaid state, failing at the unit where their cost or
  // previous layout differ.
  Check,
};

// `prune` and `path-prune` option values: "on", "off" and "check". Returns
// nullopt for any other text.
std::optional<PathPrune> parsePathPrune(llvm::StringRef text);

// How a path solve's pricing keys the relayouts it prices (lns::PathPricing).
// Every mode gives the same prices and steps while a relayout's price doesn't
// depend on which positions its mask digits hold, or on which digits of an
// axis hold them (see ChangePattern).
enum class RelayoutKey {
  // By the relayout's ChangePattern: one form and one price per pattern.
  On,
  // By both full tensors: one form and one price per pair of tensors.
  Off,
  // On, and also by its full key for every relayout whose tensors differ
  // from those its pattern's form was built from, once per pattern, full key
  // and setting, failing at the unit where the two forms' prices differ,
  // their steps differ though the two relayouts differ only in positions, or
  // only one of them moves nothing.
  Check,
};

// `relayout-key` and `path-relayout-key` option values: "on", "off" and
// "check". Returns nullopt for any other text.
std::optional<RelayoutKey> parseRelayoutKey(llvm::StringRef text);

// How a TermPricer finds a term's price when its own assignment hasn't been
// priced (TermPricer::price). Every mode gives the same prices as long as a
// term's price depends only on its local tile and the link classes its
// communicating digits use (lns::termAtomKey).
enum class TermKey {
  // From the term priced first under its canonical key (lns::termAtomKey):
  // one lowering per canonical key.
  On,
  // By lowering the term at its own assignment: one lowering per assignment.
  Off,
  // On, and also priced at its own assignment wherever the canonical key
  // supplied the price, failing at the asking term where the two prices
  // disagree (lns::pricesAgree) or only one is a rejection.
  Check,
};

// `term-key` and `path-term-key` option values: "on", "off" and "check".
// Returns nullopt for any other text.
std::optional<TermKey> parseTermKey(llvm::StringRef text);

// Where a path solve's tables and an alphabet ranking's FlatPlanPricer take
// run prices from. Every mode gives the same prices while a run's price
// doesn't depend on the contract's ends (see lns::RunColumns).
enum class TableReuse {
  // From the setup's RunColumns, shared by every unit of a run key.
  On,
  // Priced for each table and each pricer afresh.
  Off,
  // On, and also afresh, failing at the unit where a table's alphabet, slice
  // sources or any run price, or a ranked run's price, differ, or where a run
  // lays out its terms otherwise.
  Check,
};

// `tables` and `path-tables` option values: "on", "off" and "check". Returns
// nullopt for any other text.
std::optional<TableReuse> parseTableReuse(llvm::StringRef text);

// How UnitPlans::Guide prices a unit. The defaults are untuned.
struct GuideUnitOptions {
  // The byte budget is the unit's unreplicated tile times 2^budgetDoublings
  // (tileBudget), a stand-in for a device's capacity, floored at the
  // contract's ends and widened while no plan fits (guideBudget,
  // widenUntilPlanned). Within -62 to 62.
  int budgetDoublings = 1;
  // Solve mode's effort (GuideStore::price): 1, or 2 to widen level 1's
  // solve.
  unsigned level = 1;
  // Set: frontier mode, each unit priced from its mask's frontier at the
  // query's links (MaskFrontiers::price), never solved there. Must outlive
  // the query. Null: solve mode, each unit priced by its guide store's path
  // solve at the query's links, cached in the unit level of the CostCache.
  lns::MaskFrontiers *frontiers = nullptr;
  // Solve mode's path solves (lns::StoreOptions::prune).
  PathPrune prune = PathPrune::On;
  // Solve mode's relayout pricing (lns::StoreOptions::relayoutKey).
  RelayoutKey relayoutKey = RelayoutKey::On;
  // Solve mode's run prices (lns::StoreOptions::tables).
  TableReuse tables = TableReuse::On;
  // Solve mode's term prices (lns::StoreOptions::termKey).
  TermKey termKey = TermKey::On;
};

// Why `options` are out of range for an option the user gave
// (unit-budget-doublings, finish-level), or none when they are in range.
std::optional<std::string>
guideUnitOptionsError(const GuideUnitOptions &options);

// How UnitPlans::Sparse prices a unit. The default is untuned.
struct SparseUnitOptions {
  // The byte budget, as GuideUnitOptions::budgetDoublings: the unit's tile
  // (lns::tileBudget) times 2^budgetDoublings, widened while no plan fits.
  // Within -62 to 62.
  int budgetDoublings = 1;
  // - Set: search mode, each unit's answer read from the search's archive at
  //   its links (set through KernelCostQuery::setSparseArchive, since the
  //   archive's deriver prices through the query). The archive must outlive
  //   the query's last price. The unit level of the cache is bypassed, since
  //   an answer depends on what the deriver's ledger met before, so it is not
  //   a function of the unit cache key.
  // - Null: solve mode, each unit read from the unit level of the cache. On
  //   a miss the unit's first answer, from a deriver built for it alone, is
  //   cached there; it is a function of the unit cache key. A plan search
  //   earlier in the same context replaces the entry under each of its
  //   answers' keys with the search's plan (keepSparseAnswer), which is not
  //   a function of the key.
  lns::SparseArchive *archive = nullptr;
};

// Why `options` are out of range for unit-budget-doublings, or none when they
// are in range.
std::optional<std::string>
sparseUnitOptionsError(const SparseUnitOptions &options);

// A kernel's canonical slots: for each slot in order, its factors of extent
// above 1, as
// - `d<id>:<extent>` for each mesh digit a physical factor covers, where the
//   ids number the digits by first appearance across the slots, so which
//   physical axis holds a digit doesn't matter, only which factors share one;
// - `L<extent>` for a device-local factor.
// Replication factors take no digit and are dropped. For example the slots
// `[s(axis 1, 2)], [L2], [s(axis 0, 2)]` and `[s(axis 0, 2)], [L2],
// [s(axis 1, 2)]` both print as `[d0:2][L2][d1:2]`.
std::string canonicalSlots(const KernelReading &reading);

// Everything that determines a kernel's lowering besides its slots: its
// standalone body module, shardings and types, hashed. Fails with an error on
// the kernel when its body module can't be built.
FailureOr<std::string> kernelFingerprint(DistributedKernelOp kernel);

// kernelFingerprint's result for one kernel, or why it can't be built. It is
// a function of the op alone, so callers pricing a kernel often build it once.
struct KernelFingerprint {
  // kernelFingerprint's digest; empty when it failed.
  std::optional<std::string> digest;
  // The errors building it raised, set when `digest` is empty: the kernel's
  // rejection.
  std::string error;

  static KernelFingerprint of(DistributedKernelOp kernel);
};

// The SHA-256 of `text`, in hex: how the cache levels' keys are digested.
std::string sha256Hex(llvm::StringRef text);

// The key of the derivation unit `unit` in the unit level of the CostCache,
// at `contract` (assignmentFromIR of its body op), on the mesh, backend and
// target of `setup` with `meshParams`, for plans from `unitPlans`; under
// UnitPlans::Guide also by `guide`'s level and budget doublings, and under
// UnitPlans::Sparse by `sparse`'s budget doublings, which determine a
// solve-mode plan. A null `fingerprint` (the unit's kernelFingerprint digest)
// is built here; fails with an error on the unit when it can't be.
FailureOr<std::string>
unitCacheKey(DistributedKernelOp unit, const TermAssignment &contract,
             const CostSetup &setup, const MeshCostParams &meshParams,
             UnitPlans unitPlans, const GuideUnitOptions &guide = {},
             const SparseUnitOptions &sparse = {},
             const std::string *fingerprint = nullptr);

// The part of a cache key that tells meshes of the same shape apart by device
// numbering: the id strides of `setup`'s physical axes.
std::string meshStridesKey(const CostSetup &setup);

// The latency of the relayout whose normal form is `form` (relayoutForm) on a
// mesh with `params`, through priceNormalized. A non-null `steps` receives the
// collective's plan steps. Fails with an error at `op` when the collective
// can't be planned.
FailureOr<double>
priceForm(const NormalizedCollective &form, const MeshCostParams &params,
          Operation *op,
          std::shared_ptr<const std::vector<PrimitiveStep>> *steps = nullptr);

// A floor under priceForm's price, at `params`, of any relayout that moves
// data: every step that moves data pays one launch (CollectiveCost.cpp). The
// path solver's DP skips previous layouts by it (PathPrune::On), so a price
// model that charges a data-moving collective less must lower it here.
double minimumMovePrice(const MeshCostParams &params);

// `latency`, a kernel's backend latency, less `fused`, the latency of the
// fused transposes it holds (getFusedTransposes), each priced as a kernel of
// its own. Asserts the difference isn't negative, which a backend charging a
// kernel less than the transposes it holds cost alone would break.
double withoutFusedTransposes(double latency, double fused);

// Prices a kernel's lowered single-device program through the shared
// CostCache, without lowering the module the kernel sits in.
//
// A kernel's per-device program is a function of its text and the factors of
// its slots, so the structural level keys on those: a digest of the kernel's
// body, shardings and types, canonicalSlots, and the backend and target. A hit
// gives the text key of the lowered, simplified kernel module, which the text
// level of the cache maps to the backend's output. On a miss the kernel is
// lowered in a scratch module and annotated, as the search's final lowering
// would lower it:
// - the scratch module holds a clone of the mesh and a function whose
//   arguments have the kernel operands' per-device types, returning the
//   kernel's results; the kernel is cloned into it over slots rebuilt from the
//   reading's factors;
// - refineKernel, lowerKernelPerDevice and hoistPartitionId run on the clone,
//   then its body module is simplified and annotated.
// A kernel that can't be lowered is cached as rejected, with the diagnostics
// the lowering emitted.
//
// Not thread-safe: the query installs a context-wide diagnostic handler and
// shares one simplifier PassManager, which is fine while the search is
// single-threaded. Only the CostCache maps are safe to use concurrently.
//
// A kernel marked as a derivation unit is priced from its plan instead
// (priceUnit):
// - Fixed: its fixed plan;
// - Explored: the cheapest explored plan at the unit's binding;
// - Guide, solve mode: its guide store's solve at the query's links;
// - Guide, frontier mode: its mask frontier's price at the query's links;
// - Sparse, solve mode: the plan a search in the same context kept under its
//   key (keepSparseAnswer), else its first answer from a deriver of its own;
// - Sparse, search mode: its answer from the search's archive.
// All but frontier and search mode go through the unit level of the cache.
//
// Needs the func, axis, distributed, stablehlo and Shardy dialects loaded.
class KernelCostQuery {
public:
  // A non-empty `dumpKernelModulesTo` has each kernel lowered on a cache miss
  // written there (dumpKernelModule). `checkUnitPrices` has each explored
  // unit's price, each guide unit's in solve mode and each sparse unit's,
  // checked against its plan priced part by part, which fails the unit's
  // pricing on a difference. Collectives are priced at the mesh's own cost
  // parameters (meshCostParamsFromPhysicalMesh). `guide` is read under
  // UnitPlans::Guide, `sparse` under UnitPlans::Sparse.
  explicit KernelCostQuery(CostSetup setup,
                           llvm::StringRef dumpKernelModulesTo = "",
                           UnitPlans unitPlans = UnitPlans::Fixed,
                           bool checkUnitPrices = false,
                           GuideUnitOptions guide = {},
                           SparseUnitOptions sparse = {});
  // As above, with collectives priced at `meshParams` instead, which has one
  // entry per physical axis of the setup's mesh. Fixed unit cache keys carry
  // the parameters, so units priced at different ones never share an entry;
  // guide units are priced from their frontiers at them, sparse units by a
  // deriver at them. Explored plans aren't offered: exploring a unit prices it
  // at the mesh's own parameters whatever the query's, so its entry would be
  // keyed by parameters it wasn't priced at.
  KernelCostQuery(CostSetup setup, MeshCostParams meshParams,
                  llvm::StringRef dumpKernelModulesTo = "",
                  UnitPlans unitPlans = UnitPlans::Fixed,
                  GuideUnitOptions guide = {}, SparseUnitOptions sparse = {});

  const CostSetup &getSetup() const { return setup; }
  UnitPlans getUnitPlans() const { return unitPlans; }

  // Whether priceRelayout verifies the scratch IR it builds each collective
  // in (collectiveFromLayouts), in builds with assertions; on by default.
  bool getScratchVerification() const { return verifyScratch; }
  void setScratchVerification(bool verify) { verifyScratch = verify; }

  // What solve mode has done: units priced by a solve rather than from the
  // unit level of the cache, and the budget doublings those solves took.
  struct GuideSolveStats {
    size_t solves = 0;
    size_t widenings = 0;
  };
  const GuideSolveStats &getGuideSolveStats() const { return guideSolveStats; }
  // What the sparse deriver has done for this query: units it answered (in
  // search mode, every read, so a unit read again, as a part-cache=check
  // re-read does, counts again; in solve mode, every unit cache miss), the
  // budget doublings their answers took, again at each answer, and the CPU
  // seconds those answers and their terms took.
  struct SparseStats {
    size_t answers = 0;
    size_t widenings = 0;
    double seconds = 0;
  };
  const SparseStats &getSparseStats() const { return sparseStats; }
  // How many fused transposes (getFusedTransposes) this query has taken off
  // the terms and term kernels it lowered and priced. A price read from a
  // cache adds nothing.
  size_t getFusedTransposeCount() const { return fusedTransposeCount; }
  // Puts the query in search mode under UnitPlans::Sparse: each unit is
  // answered from `archive`, whose deriver must price through this query, so
  // that the archive's answers are at its links. Set before the first price;
  // the archive must outlive the query's last price.
  void setSparseArchive(lns::SparseArchive &archive);
  // In search mode under UnitPlans::Sparse: keeps `entry`, this query's price
  // of the unit `kernel` whose slots `reading` gives, in the unit level of the
  // cost cache under the key solve mode reads it at. A solve-mode query later
  // in the same context (distributed-manifest-units) then reads the plan the
  // search priced instead of deriving a first answer of its own. Any entry
  // already held under that key (an earlier solve's first answer or an
  // earlier search's answer) is replaced.
  void keepSparseAnswer(DistributedKernelOp kernel,
                        const KernelReading &reading,
                        const CostCache::UnitEntry &entry);
  // The first failure, if any, of the check of a guide unit solved in solve
  // mode or of a sparse unit (`checkUnitPrices`). Such a failure is a fault of
  // the pricing itself rather than of the unit.
  const std::optional<std::string> &checkFailure() const {
    return firstCheckFailure;
  }

  // The cost of `kernel`, whose slots `reading` gives (meshFromKernel). A
  // null `fingerprint` is built here, on every call. A term kernel whose term
  // communicates is priced through its term's cut instead, and a local one
  // leaves out its term's fused transposes (priceTermKernel).
  //
  // A non-null `loweringMesh` prices one chunk of the kernel (ChunkAxis.h): it
  // is the chunk mesh (withChunkAxis) the kernel is lowered on in place of the
  // setup's, on which `reading` holds the chunk digit (readingOnChunkAxis).
  // The kernel must be independent along that digit (kernelChunkRejection):
  // nothing here checks it, and builds without assertions would price a
  // collective over the chunk axis as if it didn't communicate.
  // - The structural key names digits by first appearance and ignores which
  //   axis holds them, so a chunk shares its entry with the kernel holding
  //   that digit on a real axis.
  // - The collectives of a communicating term kernel are priced without their
  //   chunk-axis atoms, at the chunk's payload on the real mesh.
  // - A derivation unit is never priced on a chunk mesh: its terms are
  //   chunked one by one.
  KernelCost price(DistributedKernelOp kernel, const KernelReading &reading,
                   const KernelFingerprint *fingerprint = nullptr,
                   PhysicalMeshOp loweringMesh = {});

  // The latency of the base case of `entry` lowered on `op` at `assignment`.
  // A local lowering is priced as one kernel module. A lowering that
  // communicates is cut at its collectives: each collective is priced through
  // its normal form, and each run of local ops between them as a kernel module
  // of its own. A non-null `parts` receives the parts read off the lowering,
  // and a non-null `kernelTextKeys` the text key (kernelTextKey) of each
  // kernel module priced, in order. A non-empty `dumpKernelModulesTo` writes
  // each simplified module as `<dumpStem>-<unique>.mlir`. A non-null
  // `recordedCut` receives the record of the cut: each piece's reads, text key
  // or normal form, price, and a run's bytes or a collective's steps, then the
  // term's outputs. Fails with errors emitted.
  //
  // A non-null `loweringMesh` lowers one chunk of the term: it is the chunk
  // mesh (withChunkAxis) the term is lowered on in place of the setup's, on
  // which `assignment` holds the chunk digit (chunkTermAssignment), and the
  // term's collectives are priced without their chunk-axis atoms. Parts are
  // not read off a chunk's lowering, so `parts` must then be null.
  FailureOr<double> lowerTerm(
      const GrammarKindEntry &entry, Operation *op,
      const TermAssignment &assignment, llvm::StringRef dumpStem,
      SmallVector<Part, 4> *parts = nullptr,
      SmallVectorImpl<std::string> *kernelTextKeys = nullptr,
      std::shared_ptr<const CostCache::UnitEntry::Cut> *recordedCut = nullptr,
      PhysicalMeshOp loweringMesh = {});

  // The record lowerTerm gives of the cut of the base case of `entry` on `op`
  // at `assignment`, without dumping its kernel modules. Fails with errors
  // emitted.
  FailureOr<std::shared_ptr<const CostCache::UnitEntry::Cut>>
  termCut(const GrammarKindEntry &entry, Operation *op,
          const TermAssignment &assignment);

  // The latency of a term of the non-relayout kind `entry` on `op` at
  // `assignment`, through its lowering (lowerTerm). A non-null `parts`
  // receives the kind's parts (partsOf): its hand-written ones, or those of
  // the same lowering, and a non-null `kernelTextKeys` the text keys of the
  // kernel modules lowerTerm prices. Fails with errors emitted.
  FailureOr<double>
  priceKindTerm(const GrammarKindEntry &entry, Operation *op,
                const TermAssignment &assignment, llvm::StringRef dumpStem,
                SmallVector<Part, 4> *parts = nullptr,
                SmallVectorImpl<std::string> *kernelTextKeys = nullptr);

  // The prices of `materialized`'s terms, the plan of the unit whose body op is
  // `op`, in IR order: a relayout through priceRelayout with its steps, any
  // other term through lowerTerm with its pieces, a lowered module dumped as
  // `unit-<unitKey prefix>-term<i>`. Fails with errors emitted.
  FailureOr<std::vector<CostCache::UnitEntry::Term>>
  priceTerms(Operation *op, const MaterializedPlan &materialized,
             llvm::StringRef unitKey);

  // The latency of relaying a tensor of `elementType` out from `from` to `to`
  // on `termMesh`: the collective between the two layouts
  // (collectiveFromLayouts), priced by priceNormalized; 0 when nothing moves.
  // A non-null `steps` receives the collective's plan steps, left null when
  // nothing moves. Fails with errors emitted at `op` when the collective can't
  // be built or planned.
  FailureOr<double> priceRelayout(
      const TensorAssignment &from, const TensorAssignment &to,
      const TermMesh &termMesh, Type elementType, Operation *op,
      std::shared_ptr<const std::vector<PrimitiveStep>> *steps = nullptr);

  // The normal form of the collective relaying `from` to `to`, the one
  // priceRelayout prices, built in scratch IR under the query's scratch
  // verification; none when nothing moves. It reads no link parameters, so
  // one form serves every link setting. Fails, with errors at `op`, when it
  // can't be built.
  FailureOr<std::optional<NormalizedCollective>>
  relayoutForm(const TensorAssignment &from, const TensorAssignment &to,
               const TermMesh &termMesh, Type elementType, Operation *op);

  const MeshCostParams &getMeshParams() const { return meshParams; }

  // The text key (kernelTextKey) of the module `price` annotates for the
  // ordinary kernel `kernel` at `reading`, lowered on `loweringMesh` (the
  // setup's mesh when null), annotated through the text level. Fails with
  // errors emitted.
  FailureOr<std::string> kernelModuleKey(DistributedKernelOp kernel,
                                         const KernelReading &reading,
                                         PhysicalMeshOp loweringMesh = {});

private:
  // The backend's latency of `simplifiedKernelModule`, through the text level
  // of the CostCache: annotated on a miss. A non-null `textKeys` receives the
  // module's text key.
  FailureOr<double>
  annotatedLatency(ModuleOp simplifiedKernelModule,
                   SmallVectorImpl<std::string> *textKeys = nullptr);

  // The backend's latency of `transpose` as a kernel of its own, through the
  // text level of the CostCache: what a fused transpose takes off its run's
  // price (priceCut).
  FailureOr<double> transposeLatency(stablehlo::TransposeOp transpose);

  // Lowers `kernel` at `reading` in a scratch module holding a clone of
  // `mesh` and annotates it through the text level, returning the text key of
  // its simplified module. Fails with errors emitted when the kernel can't be
  // lowered or annotated.
  // A non-null `inspect` is called on the simplified module before it is
  // annotated.
  FailureOr<std::string> lower(DistributedKernelOp kernel,
                               const KernelReading &reading,
                               PhysicalMeshOp mesh,
                               function_ref<void(ModuleOp)> inspect = nullptr);

  // lowerTerm's price of `cut`, the cut of the term `op` lowered on `mesh`,
  // with its `kernelTextKeys` and `recordedCut`. An empty `dumpStem` dumps no
  // kernel module. Each communication op is priced from its summary
  // (priceCommunication). On a chunk mesh each collective is priced without
  // its chunk-axis atoms (withoutChunkAxis).
  FailureOr<double>
  priceCut(TermPieces &cut, Operation *op, PhysicalMeshOp mesh,
           llvm::StringRef dumpStem,
           SmallVectorImpl<std::string> *kernelTextKeys,
           std::shared_ptr<const CostCache::UnitEntry::Cut> *recordedCut);

  // The cost of `kernel` at `reading`, lowered on `mesh`, when it is a term
  // kernel whose term communicates; none for any other kernel, which `lower`
  // lowers. The per-device lowering cuts such a kernel into several kernels
  // and collectives, which one kernel module can't hold, so the term is
  // priced as a unit's kind term is (lowerTerm). Glue that folds into the
  // term's runs is free, as there; glue that doesn't is a kernel of its own
  // in the lowering, priced as one (buildUnfoldedTermGlue). The price is the
  // term's (priceCut), then each glue kernel's in emission order, and the
  // cost records the same addends as its pieces (KernelCost::pieces). The cost
  // is not cached at the structural level, whose entries name one kernel
  // module.
  //
  // A local term kernel is one kernel module, which `lower` prices with its
  // glue op by op; `fusedTransposes` then receives its term's fused
  // transposes (getFusedTransposes), which its price leaves out
  // (heldFusedLatency), so the term costs what a unit's term at the same
  // assignment does. `fusedSource` keeps the module they are in alive.
  std::optional<KernelCost>
  priceTermKernel(DistributedKernelOp kernel, const KernelReading &reading,
                  PhysicalMeshOp mesh,
                  SmallVectorImpl<stablehlo::TransposeOp> &fusedTransposes,
                  OwningOpRef<ModuleOp> &fusedSource);

  // The backend's latency of the transposes among `fused` that the
  // simplified `kernelModule` still holds, each matched to one transpose of
  // its @kernel with the same operand type and permutation. Glue lowered
  // with a term can compose its transposes with the term's or cancel them,
  // and a transpose the module no longer holds takes nothing off its price.
  FailureOr<double> heldFusedLatency(ModuleOp kernelModule,
                                     ArrayRef<stablehlo::TransposeOp> fused);

  // The backend's latency of the fused transposes (getFusedTransposes) of
  // `cut`'s run `piece`, whose module the simplifier has simplified.
  FailureOr<double> fusedLatency(const TermPieces &cut, unsigned piece);

  // The cost of the derivation unit `kernel`: its plan at the contract its
  // body op reads at `reading` (choosePlan), each term priced like a kernel,
  // summed. Under UnitPlans::Explored, exploreUnit prices the unit instead;
  // under UnitPlans::Guide, solveGuideUnit does in solve mode, and guideUnit
  // in frontier mode, which bypasses the unit level of the cache; under
  // UnitPlans::Sparse, sparseUnit does, in search mode bypassing the unit
  // level too.
  //
  // A term of a kind with a lowering, such as a dft or twiddle, is lowered
  // alone through its kind's base case in a scratch kernel module that the
  // backend annotates; a kind without one, such as a sort, is priced from its
  // parts; a relayout is the collective between its two layouts. A unit with no
  // plan, or a term that can't be lowered or planned, is cached as rejected
  // with the errors raised (UnitCost.cpp).
  KernelCost priceUnit(DistributedKernelOp kernel, const KernelReading &reading,
                       const KernelFingerprint *fingerprint);
  // The unit whose body op is `op` priced by explore: its key at `contract`
  // looked up (unitQuery, lookup), with the key's opinion read from `reading`,
  // the unit kernel's slots. Fails with errors emitted when the lookup does, so
  // the unit is cached as rejected and a repeat reports the same error without
  // exploring again.
  FailureOr<CostCache::UnitEntry> exploreUnit(Operation *op,
                                              const TermAssignment &contract,
                                              const KernelReading &reading);
  // The debug check of an explored unit's price (`checkUnitPrices`): the
  // query's digit map against the contract, and the price against the chosen
  // plan priced part by part at the unit's binding. Emits errors on failure.
  LogicalResult checkExploredUnit(Operation *op, const TermAssignment &contract,
                                  const KernelReading &reading,
                                  const CostCache::UnitEntry &entry);
  // The unit whose body op is `op` priced from its guide at `contract`: its
  // flat-plan view (getFlatPlanUnit) priced by the frontiers at the query's
  // links, with the frontier's terms.
  // - Budget: its tileBudget, floored at the bytes of its contract's ends,
  //   since a unit may always hold what it is handed. With no capacity model,
  //   the budget steers quality and never makes a plan infeasible.
  // - Widening: a frontier with no member at that budget is asked again at
  //   doubled budgets (MaskFrontiers::priceWidened).
  // - Refusal: only with negative budget doublings, a budget below the unit's
  //   tile, which no layout fits; the entry is rejected and refused.
  // Fails, with errors emitted, when the unit has no flat-plan view (an odd
  // prime), a frontier can't be built or checked, or widening finds nothing.
  // The query must have frontiers.
  FailureOr<CostCache::UnitEntry> guideUnit(Operation *op,
                                            const TermAssignment &contract);
  // The unit whose body op is `op` priced in solve mode at `contract`: its
  // guide store's price (GuideStore::price) at the query's links at `level`,
  // within the budget guideUnit uses, widened alike, with its terms from the
  // plan's summary (planSummary, summaryTerms). Fails, with errors emitted, as
  // guideUnit does, or when the store's build or solve does.
  FailureOr<CostCache::UnitEntry>
  solveGuideUnit(Operation *op, const TermAssignment &contract);
  // The debug check of a guide unit priced in solve mode (`checkUnitPrices`):
  // its plan materialized and priced term by term (priceFlatPlan) at the
  // query's links agrees with its price. Emits an error on failure.
  LogicalResult checkSolvedGuideUnit(Operation *op,
                                     const TermAssignment &contract,
                                     const CostCache::UnitEntry &entry);
  // The unit `unit`, whose body op is `op`, priced by the sparse deriver:
  // `archive`'s answer for it, or in solve mode (null `archive`) the first
  // answer of a deriver and archive built for it alone.
  // - Budget: its lns::tileBudget at the budget doublings, which is floored
  //   at the largest boundary tensor's tile at the contract.
  // - Widening: while no plan fits, the byte budget doubles, up to its
  //   largest value, where finding none is a fault.
  // - Refusal: with negative budget doublings, as guideUnit's.
  // The entry's terms are the answer's plan priced again with its relayouts'
  // steps. Fails, with errors emitted, when the deriver fails, no plan fits
  // even the largest budget, or the terms' price disagrees with the archived
  // one; the last is also noted as a pricing fault of the setup.
  FailureOr<CostCache::UnitEntry> sparseUnit(Operation *op,
                                             const DerivationUnit &unit,
                                             lns::SparseArchive *archive);
  // sparseUnit, whose every failure is a fault of the pricing rather than a
  // property of the unit: the unit has a derivation unit, so a case the
  // deriver doesn't implement fails loudly too. A failure its source didn't
  // note as a pricing fault of the setup is noted here, with `errors`' text,
  // so that no caller caches it as a rejection.
  FailureOr<CostCache::UnitEntry>
  sparseUnitOrFault(Operation *op, const DerivationUnit &unit,
                    lns::SparseArchive *archive, const ErrorCollector &errors);
  // sparseUnitOrFault in solve mode for the unit whose body op `op` reads
  // `contract`. Fails, with errors emitted, also when it has no derivation
  // unit, which is a property of the unit and no fault.
  FailureOr<CostCache::UnitEntry>
  solveSparseUnit(Operation *op, const TermAssignment &contract,
                  const ErrorCollector &errors);
  // The debug check of a sparse unit (`checkUnitPrices`): its plan text priced
  // afresh, on a skeleton, ledger and pricer of its own, agrees with its price.
  // Emits an error on failure.
  LogicalResult checkSparseUnit(Operation *op, const TermAssignment &contract,
                                const CostCache::UnitEntry &entry);
  // The setup's TermPricer, which keeps the pricing faults of every query
  // on the setup; fetched on first use.
  TermPricer &getFaultSource();
  // Whether the query's unit plans, UnitPlans::Guide or Sparse, price with
  // the checks that find pricing faults.
  bool pricingChecked() const;
  // How many pricing faults the setup has met (TermPricer::pricingFaults)
  // when pricingChecked(); 0 otherwise.
  size_t pricingFaultCount();
  // The plan of the unit whose body op is `op` (choosePlan) and the prices of
  // its terms (priceTerms). Fails with errors emitted.
  // `unitKey` names the unit in dumped term modules.
  FailureOr<CostCache::UnitEntry> planUnit(Operation *op,
                                           const TermAssignment &contract,
                                           llvm::StringRef unitKey);

  CostSetup setup;
  MeshCostParams meshParams;
  std::string dumpKernelModulesTo;
  UnitPlans unitPlans;
  bool checkUnitPrices;
  GuideUnitOptions guide;
  SparseUnitOptions sparse;
  bool verifyScratch = true;
  KernelModuleSimplifier simplifier;
  // Built on the first explored unit.
  UnitExplorer *explorer = nullptr;
  GuideSolveStats guideSolveStats;
  SparseStats sparseStats;
  size_t fusedTransposeCount = 0;
  // transposeLatency's prices, by operand type and permutation.
  DenseMap<std::pair<Type, Attribute>, double> transposeLatencies;
  std::optional<std::string> firstCheckFailure;
  // getFaultSource's TermPricer.
  std::shared_ptr<TermPricer> faultSource;
};

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_KERNEL_COST_QUERY_H
