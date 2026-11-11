#include "src/enzyme_ad/jax/Passes/Distributed/BeamSearchDriver.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LogicalAxisOverlap.h"
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ReplayTree.h"
#include "src/enzyme_ad/jax/Passes/Distributed/SearchStrategyRunners.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ShardyLogicalAxisAnalysis.h"

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/CollectiveDecomposer.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/ComputeCost.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/CostBackend.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/MeshCostMetadata.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"

#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/DebugStringHelper.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/Path.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>

namespace mlir::enzyme::distributed {
using namespace mlir::enzyme::axis;

#define GEN_PASS_DEF_DISTRIBUTEDSEARCHSTRATEGIESPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

/**
 * Plan for this pass:
 * To discover efficient distribution plans, search over mappings from logical
 * axes to either physical device axes, temporal pipelines (TODO), or
 * within-device axes (i.e. serialization, though we don't care if the device
 * chooses to internally parallelize.) The search strategy is selectable (MCTS
 * by default; beam, random and two-stage surrogate otherwise), over a shared
 * decision tree:
 *  - Ahead of search, freeze an order of axes to decide. This deduplicates
 *    search effort, since different decision orders lead to the same result.
 *    This should attempt to place "expensive" / impactful axes earlier in the
 *    order heuristically.
 *  - For an axis being decided, make decisions for subfactors at a time rather
 *    than the whole axis at once, allowing hybrid strategies. Exception:
 *    serialization decisions should take the entire remaining axis at once.
 *  - Decide factors from outermost / least contiguous to innermost. This means
 *    that we serialize local chunks of tensors. (Not a hard invariant: reshapes
 *    can introduce strides)
 *  - TODO: figure out how we can avoid invoking the device cost model for
 *    identical / unchanged kernels. Should only need to recalculate kernels
 *    and collectives affected by the latest decision.
 *  - To avoid needing to mantain multiple modules (including IR mapping
 *    bookeeping) we maintain a single module and replay decisions onto it.
 *    during each lowering pass.
 */
namespace {

/**
 * Organization and lifetime model:
 *
 * This pass searches over many possible ways to bind logical mesh axes to
 * physical/device-local execution resources. During that search we manipulate
 * temporary MLIR metadata ops, such as axis factors and device-local axes, so
 * that we can reuse the existing axis dialect utilities for factor arithmetic.
 * These temporary ops are not part of the input module.
 *
 * Search state is split into two pieces:
 *  - The replay tree stores committed distribution decisions. A decision says
 *    which factor values have been bound to one logical axis. If a decision
 *    creates temporary MLIR metadata, the replay-tree delta for that decision
 *    must keep the temporary ops alive.
 *  - A candidate search node stores the available physical space for the axis
 *    currently being explored. This is candidate-local working state, not a
 *    decision that should be replayed. Available-space factors do not introduce
 *    extra axis declarations, so retaining the factor op itself is enough for
 *    their lifetime.
 *
 * For ordinary search logic, prefer non-owning typed SSA values such as
 * TypedValue<AxisFactorType>. SharedOpRef is only an ownership handle for
 * detached temporary ops that must outlive the helper that created them.
 * Detached ops are built with an OpBuilder that has no insertion point, so MLIR
 * will not own them through a parent block. Be careful about making multiple
 * copies of the owner handle: cloning a SharedOpRef is fine, but spinning up a
 * new one creates two independent owners that will result in double deletion /
 * read-after-free.
 */

template <typename OpTy>
using SharedOpRef = std::shared_ptr<mlir::OwningOpRef<OpTy>>;

// Converts a typed value to a SharedOpRef by extracting its defining op
template <typename ValT, typename OpT>
inline SharedOpRef<OpT> sharedOpRefFromValue(ValT value) {
  if (auto defOp = value.template getDefiningOp<OpT>()) {
    auto owningRef = mlir::OwningOpRef<OpT>(defOp);
    return std::make_shared<decltype(owningRef)>(std::move(owningRef));
  }
  return nullptr;
}

// Converts a SharedOpRef to its typed result value
template <typename ValT, typename OpT>
inline ValT sharedOpRefToValue(const SharedOpRef<OpT> &opRef,
                               unsigned resultIndex) {
  assert(opRef && *opRef && "Invalid shared op reference");
  Value result = (*opRef)->getResult(resultIndex);
  return cast<ValT>(result);
}

// Converts a SharedOpRef to its typed result value for ops with a single unique
// result (e.g., AxisFactorOp which has a typed no-argument getResult())
template <typename ValT, typename OpT>
inline ValT sharedOpRefToUniqueValue(const SharedOpRef<OpT> &opRef) {
  assert(opRef && *opRef && "Invalid shared op reference");
  Value result = (*opRef)->getResult();
  return cast<ValT>(result);
}

// Lifts unique ownership for transformed space values that came from owned
// inputs. Pass-through values reuse their existing ownership; new values get
// fresh ownership. This prevents duplicate ownership of the same underlying op.
template <typename ValT, typename OpT>
std::vector<SharedOpRef<OpT>>
liftUniqueOwnership(llvm::ArrayRef<ValT> transformedSpace,
                    llvm::ArrayRef<SharedOpRef<OpT>> ownedInputs) {
  // Build a map from input values to their owning refs
  llvm::DenseMap<Value, SharedOpRef<OpT>> inputValueToRef;
  for (const auto &opRef : ownedInputs) {
    if (opRef) {
      Value val = sharedOpRefToUniqueValue<ValT, OpT>(opRef);
      inputValueToRef[val] = opRef;
    }
  }

  std::vector<SharedOpRef<OpT>> result;
  for (ValT resultValue : transformedSpace) {
    auto it = inputValueToRef.find(resultValue);
    if (it != inputValueToRef.end()) {
      // This value came from an input - reuse its ownership
      result.push_back(it->second);
    } else {
      // This is a new/transformed value - create fresh ownership
      auto opRef = sharedOpRefFromValue<ValT, OpT>(cast<ValT>(resultValue));
      if (opRef) {
        result.push_back(opRef);
      }
    }
  }
  return result;
}

// Collects all logical axes with users in the given module.
static std::vector<TypedValue<LogicalMeshAxisType>>
findAllLogicalAxes(ModuleOp moduleOp) {
  std::vector<TypedValue<LogicalMeshAxisType>> logicalAxes;
  moduleOp.walk([&](LogicalMeshAxesOp axesOp) {
    // Check dead axes have been cleaned up so we don't have to search over them
    Value axis = axesOp.getAxis();
    bool hasUsers = !axis.use_empty();
#ifndef NDEBUG
    static bool remarked = false;
    if (!remarked && !hasUsers) {
      axesOp.emitWarning("Skipping dead logical axis: will unnecessarily "
                         "increase search space. Skipping future remarks.");
      remarked = true;
    }
#endif
    if (hasUsers)
      logicalAxes.push_back(cast<TypedValue<LogicalMeshAxisType>>(axis));
  });
  return logicalAxes;
}

// The pipeline's CSE deletes an unused module-level GetPhysicalMeshAxes, so
// the search builds one from the module's PhysicalMesh when none is left.
static FailureOr<llvm::SmallVector<SharedOpRef<AxisFactorOp>>>
findAllPhysicalAxes(ModuleOp moduleOp, mlir::OpBuilder &builder, Location loc) {
  llvm::SmallVector<SharedOpRef<AxisFactorOp>> physicalFactors;
  GetPhysicalMeshAxesOp getAxesOp = nullptr;
  int count = 0;
  moduleOp.walk([&](GetPhysicalMeshAxesOp op) {
    getAxesOp = op;
    count++;
  });
  assert(count <= 1 && "Expected at most one GetPhysicalMeshAxesOp");
  if (!getAxesOp) {
    FailureOr<PhysicalMeshOp> physicalMesh = findUniquePhysicalMesh(moduleOp);
    if (failed(physicalMesh)) {
      return failure();
    }
    OpBuilder moduleBuilder = OpBuilder::atBlockBegin(moduleOp.getBody());
    getAxesOp = buildGetPhysicalMeshAxes(moduleBuilder, physicalMesh->getLoc(),
                                         *physicalMesh);
  }

  auto factorValues = viewAxesAsFactors(getAxesOp.getAxes(), builder, loc);
  for (TypedValue<AxisFactorType> axisValue : factorValues) {
    auto opRef = sharedOpRefFromValue<TypedValue<AxisFactorType>, AxisFactorOp>(
        axisValue);
    if (opRef) {
      physicalFactors.push_back(opRef);
    }
  }
  return physicalFactors;
}

using LogicalAxisOrder = std::vector<TypedValue<LogicalMeshAxisType>>;

struct AxisMappingReplayState {
  llvm::DenseMap<TypedValue<LogicalMeshAxisType>,
                 std::vector<TypedValue<AxisFactorType>>>
      axisMapping;
  // Store ownership of temporary IR items (axes) supporting the state
  std::vector<SharedOpRef<Operation *>> supportingIR;
  // Retains ownership of each decided factor's underlying (possibly
  // detached) op. axisMapping only stores the non-owning Value, so without
  // this the op -- built via a detached builder during search -- would be
  // destroyed as soon as the caller's own SharedOpRef goes out of scope,
  // leaving a dangling Value for anything that reads the decision back later
  // (e.g. ApplyPartialDecisions).
  std::vector<SharedOpRef<AxisFactorOp>> ownedFactors;

  void apply(const AxisMappingReplayState &other) {
    for (auto &entry : other.axisMapping) {
      auto &vec = axisMapping[entry.first];
      vec.insert(vec.end(), entry.second.begin(), entry.second.end());
    }
    supportingIR.insert(supportingIR.end(), other.supportingIR.begin(),
                        other.supportingIR.end());
    ownedFactors.insert(ownedFactors.end(), other.ownedFactors.begin(),
                        other.ownedFactors.end());
  }
};

class AxisMappingReplayTree
    : public mlir::enzyme::distributed::ReplayTree<AxisMappingReplayTree,
                                                   AxisMappingReplayState> {
public:
  using mlir::enzyme::distributed::ReplayTree<
      AxisMappingReplayTree, AxisMappingReplayState>::ReplayTree;

  // Returns what, if any, factors are currently bound to
  // the given logical axis in the current replay tree.
  llvm::SmallVector<TypedValue<AxisFactorType>>
  getBindings(TypedValue<LogicalMeshAxisType> axis) {
    struct LookupOperator {
      ReplayQueryShortCircuit
      operator()(const AxisMappingReplayState &state,
                 TypedValue<LogicalMeshAxisType> axis,
                 llvm::SmallVector<TypedValue<AxisFactorType>> &result) {
        auto it = state.axisMapping.find(axis);
        if (it != state.axisMapping.end()) {
          result.insert(result.end(), it->second.rbegin(), it->second.rend());
        }
        return mlir::enzyme::distributed::Continue;
      }
    };
    LookupOperator lookup;
    llvm::SmallVector<TypedValue<AxisFactorType>> result;
    queryReplayReverse(lookup, axis, result);
    std::reverse(result.begin(), result.end());
    return result;
  }

  llvm::SmallVector<TypedValue<AxisFactorType>>
  getBindings(llvm::ArrayRef<TypedValue<LogicalMeshAxisType>> axes) {
    llvm::SmallVector<TypedValue<AxisFactorType>> result;
    for (auto axis : axes) {
      auto bindings = getBindings(axis);
      result.insert(result.end(), bindings.begin(), bindings.end());
    }
    return result;
  }
};

// The single chunk a decision takes from a free physical factor of extent
// `factorExtent` for an axis with `extent` left. The chunk must divide both,
// so it is built from the prime multiset of gcd(extent, factorExtent):
// start at the smallest prime (always taken, even above `maxDecisionExtent`,
// since a large prime is indivisible), then keep multiplying in the next prime
// while the product stays <= `maxDecisionExtent`. Returns 1 when the two
// share no divisor. Deterministic, so the search does not branch on chunk
// size. E.g. with max 8: 8 -> 8, 16 -> 8, 12 -> 4, 9 -> 3, 11 -> 11, 30 -> 6.
static int64_t nextChunkSize(int64_t extent, int64_t factorExtent,
                             int64_t maxDecisionExtent) {
  int64_t g = std::gcd(extent, factorExtent);
  int64_t chunk = 1;
  for (int64_t p = 2; g > 1;) {
    if (g % p != 0) {
      ++p;
      continue;
    }
    if (chunk != 1 && chunk * p > maxDecisionExtent)
      break;
    chunk *= p;
    g /= p;
  }
  return chunk;
}

// A chunk peeled off a physical factor: `takenFactor` is bound to the axis
// being decided, `residualFactor` covers what's left of the physical factor
// and goes back into the available space.
struct ChunkDecision {
  SharedOpRef<AxisFactorOp> takenFactor;
  SharedOpRef<AxisFactorOp> residualFactor;
};

// Peels a chunk of extent `chunk` off of `physicalFactor`, which must have an
// extent divisible by `chunk`. The chunk takes the high-stride digits and the
// residual (extent / chunk) keeps the low ones.
static ChunkDecision peelChunk(SharedOpRef<AxisFactorOp> physicalFactor,
                               int64_t chunk, OpBuilder &builder) {
  int64_t factorExtent = getFactorExtent(physicalFactor->get());
  assert(factorExtent % chunk == 0 && "chunk must divide the factor's extent");
  int64_t residualExtent = factorExtent / chunk;
  auto takenFactor =
      sharedOpRefFromValue<TypedValue<AxisFactorType>, AxisFactorOp>(
          createSubfactor(physicalFactor->get(), chunk, residualExtent, builder,
                          physicalFactor->get().getLoc()));
  auto residualFactor =
      sharedOpRefFromValue<TypedValue<AxisFactorType>, AxisFactorOp>(
          createSubfactor(physicalFactor->get(), residualExtent, 1, builder,
                          physicalFactor->get().getLoc()));
  return ChunkDecision{takenFactor, residualFactor};
}

// A device-local factor of `extent`, with an owning ref to the axis op it
// views. The factor is only valid while that ref is alive.
struct DeviceLocalFactor {
  SharedOpRef<AxisFactorOp> factor;
  SharedOpRef<Operation *> axis;
};

static DeviceLocalFactor makeDeviceLocalFactor(OpBuilder &builder, Location loc,
                                               int64_t extent) {
  DeviceLocalAxisOp localizationAxis =
      builder.create<DeviceLocalAxisOp>(loc, extent);
  auto factor = viewAxisAsFactor(localizationAxis, builder, loc);
  return {
      sharedOpRefFromValue<TypedValue<AxisFactorType>, AxisFactorOp>(factor),
      std::make_shared<OwningOpRef<Operation *>>(localizationAxis)};
}

// Position-aware chunk decisions (`positions=all`) let a chunk of a symbol's
// digits sit at any position within the symbol, not only extending the held
// run from the top.
//
// A symbol's extent is a product of prime digits, major first. A chunk holds a
// contiguous run of those digits; its position is the product of the digits
// above the run (`aboveExtent`), so a chunk at the top has aboveExtent 1.
// Digits no chunk holds are device-local, so a symbol's factor list reads
// major-first as local, chunk, local, chunk, ... Only a symbol of prime-power
// extent p^n has freely placeable digits; any other symbol is decided as under
// `positions=top`.
struct PlacedChunk {
  SharedOpRef<AxisFactorOp> factor;
  int64_t aboveExtent;
  int64_t extent;
};

// What a search node needs from the search to advance through a symbol's
// factors and to close a symbol.
struct SymbolContext {
  LogicalAxisOverlap &overlap;
  llvm::ArrayRef<SharedOpRef<AxisFactorOp>> totalMeshSpace;
  OpBuilder &builder;
  Location loc;
  int64_t maxDecisionExtent;
};

// The chunk the factor at the node's cursor would take and the positions that
// can hold it, most major first.
struct ChunkOptions {
  int64_t chunk;
  llvm::SmallVector<int64_t> positions;
};

// Returns {p, n} when `extent` is p^n with n >= 1.
static std::optional<std::pair<int64_t, int>> asPrimePower(int64_t extent) {
  if (extent < 2)
    return std::nullopt;
  int64_t prime = 2;
  while (extent % prime != 0)
    ++prime;
  int digits = 0;
  for (; extent % prime == 0; extent /= prime)
    ++digits;
  if (extent != 1)
    return std::nullopt;
  return std::make_pair(prime, digits);
}

// The number of digits of base `prime` in `power`, a power of `prime`.
static int digitCount(int64_t power, int64_t prime) {
  int digits = 0;
  for (; power > 1; power /= prime)
    ++digits;
  return digits;
}

class StrategySearchNode : public BeamSearchNodeBase {

  std::shared_ptr<const LogicalAxisOrder> axes;
  std::size_t axisIndex;
  std::shared_ptr<AxisMappingReplayTree> decisions;
  int64_t extentRemaining;

  // Factors of the physical mesh available for this axis
  std::vector<SharedOpRef<AxisFactorOp>> availableSpace;

  // Position-aware decisions only (`positions=all`): the symbol's whole
  // extent, the chunks placed so far, and the index in `availableSpace` of the
  // factor deciding next. The chunks join the replay tree when the symbol
  // closes, in position order.
  int64_t symbolExtent = 1;
  std::vector<PlacedChunk> placed;
  std::size_t factorCursor = 0;

  // Identity of this node in the search tree, so a later reader can
  // reconstruct the tree purely from these ids: `uid` names this node,
  // `parentUid` names the node it branched from (absent for the root).
  // Mirrors AxisSymbol's atomic-counter pattern (IncrementalAxisConstraints.h).
  uint64_t uid;
  std::optional<uint64_t> parentUid;
  inline static std::atomic<uint64_t> nextUid{1};

  StrategySearchNode() = delete; // disable default constructor

  // Picks between makeChild()'s real search-tree branch (fresh uid, this
  // node recorded as parent) and clone()'s identity-preserving working copy
  // (uid/parentUid copied verbatim, nothing newly minted).
  enum class IdentityMode { Branch, Preserve };

  StrategySearchNode(const StrategySearchNode &other,
                     std::shared_ptr<AxisMappingReplayTree> childDecisions,
                     IdentityMode mode)
      : axes(other.axes), axisIndex(other.axisIndex), decisions(childDecisions),
        extentRemaining(other.extentRemaining),
        availableSpace(other.availableSpace), symbolExtent(other.symbolExtent),
        placed(other.placed), factorCursor(other.factorCursor),
        uid(mode == IdentityMode::Branch
                ? nextUid.fetch_add(1, std::memory_order_relaxed)
                : other.uid),
        parentUid(mode == IdentityMode::Branch
                      ? std::optional<uint64_t>(other.uid)
                      : other.parentUid) {}

public:
  StrategySearchNode(std::shared_ptr<const LogicalAxisOrder> axes,
                     std::shared_ptr<AxisMappingReplayTree> decisions)
      : axes(axes), axisIndex(-1 /* incremented to 0 upon setupNextAxis */),
        decisions(decisions), availableSpace(), extentRemaining(-1),
        uid(nextUid.fetch_add(1, std::memory_order_relaxed)) {}

  TypedValue<LogicalMeshAxisType> currentAxis() const {
    assert(!finalized());
    return (*axes)[axisIndex];
  }
  bool finalized() const override { return axisIndex >= axes->size(); }
  // How many axes this node has advanced past -- equals axes->size() once
  // finalized(). Search-progress reporting's notion of "depth".
  std::size_t getAxisIndex() const { return axisIndex; }
  std::size_t getTotalAxisCount() const { return axes->size(); }
  int64_t getExtentRemaining() const { return extentRemaining; }
  const auto &getAvailableSpace() const { return availableSpace; }
  uint64_t getUid() const override { return uid; }
  std::optional<uint64_t> getParentUid() const { return parentUid; }

  // getAxes(): every logical axis in this node's fixed decision order.
  // getAxisBindings(axis): the physical factor(s) this node's decisions bind
  // that axis to (see AxisMappingReplayTree::getBindings), used for
  // axis_bindings logging. Empty if this node has not yet made a decision
  // for the axis.
  llvm::ArrayRef<TypedValue<LogicalMeshAxisType>> getAxes() const {
    return *axes;
  }
  llvm::SmallVector<TypedValue<AxisFactorType>>
  getAxisBindings(TypedValue<LogicalMeshAxisType> axis) const {
    return decisions->getBindings(axis);
  }

  // Branches the search tree: used by StrategyExplorer to turn one node into
  // several real candidates. The child gets a fresh uid with this node as
  // its parent.
  std::shared_ptr<StrategySearchNode> makeChild() const {
    auto childDecisions = AxisMappingReplayTree::makeChild(decisions);
    return std::shared_ptr<StrategySearchNode>(
        new StrategySearchNode(*this, childDecisions, IdentityMode::Branch));
  }

  // Forks a working copy that keeps this node's uid/parentUid. For a caller
  // that needs a derived node only to mutate and discard (e.g. heuristic
  // completion ahead of scoring), so it does not count as a new branch in the
  // search tree.
  std::shared_ptr<StrategySearchNode> clone() const {
    auto childDecisions = AxisMappingReplayTree::makeChild(decisions);
    return std::shared_ptr<StrategySearchNode>(
        new StrategySearchNode(*this, childDecisions, IdentityMode::Preserve));
  }

  void setupNextAxis(LogicalAxisOverlap &overlap,
                     llvm::ArrayRef<SharedOpRef<AxisFactorOp>> totalMeshSpace,
                     OpBuilder &builder) {

    axisIndex++;
    if (finalized()) {
      return;
    }
    availableSpace = std::vector<SharedOpRef<AxisFactorOp>>(
        totalMeshSpace.begin(), totalMeshSpace.end());

    auto axis = currentAxis();
    extentRemaining = getAxisExtent(axis);
    symbolExtent = extentRemaining;
    placed.clear();
    factorCursor = 0;

    // Look up what decisions have already been made for any overlapping axes,
    // then remove those from availableSpace.
    auto overlappingAxes = overlap.getOverlaps(axis);
    if (!overlappingAxes) {
      return;
    }
    auto overlappingBinds = decisions->getBindings(*overlappingAxes);

    // Extract result values from the factor ops to use with existing utilities
    // The SharedOpRef ensures the ops survive this scope, so we can safely
    // use non-owning references to their result values
    llvm::SmallVector<TypedValue<AxisFactorType>> availableSpaceValues;
    for (const auto &factorOpRef : availableSpace) {
      availableSpaceValues.push_back(
          sharedOpRefToUniqueValue<TypedValue<AxisFactorType>, AxisFactorOp>(
              factorOpRef));
    }

    // Use axis dialect utilities to get the space subtraction
    auto remainingSpace =
        subtractSpace(availableSpaceValues, overlappingBinds, builder);
    assert(succeeded(remainingSpace) && "Failed to subtract space");

    // Lift unique ownership: pass-through values reuse their original refs,
    // while new/transformed values get fresh ownership
    availableSpace =
        liftUniqueOwnership<TypedValue<AxisFactorType>, AxisFactorOp>(
            *remainingSpace, availableSpace);
  }

  // Moves to next axis if this one is complete
  void
  considerNextAxis(LogicalAxisOverlap &overlap,
                   llvm::ArrayRef<SharedOpRef<AxisFactorOp>> totalMeshSpace,
                   OpBuilder &builder) {
    if (extentRemaining == 1) {
      setupNextAxis(overlap, totalMeshSpace, builder);
    }
  }

  // Whether the symbol's digits can be placed freely: its extent is a prime
  // power. Any other symbol is decided as under `positions=top`.
  bool placesFreely() const {
    return symbolExtent == 1 || asPrimePower(symbolExtent).has_value();
  }

  // The physical factor deciding next (position-aware decisions).
  SharedOpRef<AxisFactorOp> currentPhysicalFactor() const {
    return availableSpace[factorCursor];
  }

  // The chunk the current factor would place and where it could go, or
  // nullopt when it can place none (it shares no divisor with what remains, or
  // no free run of digits is long enough). Requires a freely placeable symbol.
  std::optional<ChunkOptions>
  currentChunkOptions(int64_t maxDecisionExtent) const {
    if (factorCursor >= availableSpace.size())
      return std::nullopt;
    int64_t chunk = nextChunkSize(
        extentRemaining, getFactorExtent(availableSpace[factorCursor]->get()),
        maxDecisionExtent);
    if (chunk == 1)
      return std::nullopt;
    ChunkOptions options{chunk, {}};
    auto [prime, digits] = *asPrimePower(symbolExtent);
    uint64_t held = 0;
    for (const PlacedChunk &chunkPlaced : placed) {
      int first = digitCount(chunkPlaced.aboveExtent, prime);
      int count = digitCount(chunkPlaced.extent, prime);
      held |= ((uint64_t(1) << count) - 1) << first;
    }
    int chunkDigits = digitCount(chunk, prime);
    uint64_t run = (uint64_t(1) << chunkDigits) - 1;
    int64_t above = 1;
    for (int first = 0; first + chunkDigits <= digits; ++first, above *= prime)
      if (!(held & (run << first)))
        options.positions.push_back(above);
    if (options.positions.empty())
      return std::nullopt;
    return options;
  }

  // Places the current factor's next chunk at `aboveExtent`. The factor's
  // residual takes its slot and decides next.
  void placeChunk(const ChunkDecision &decision, int64_t aboveExtent) {
    int64_t chunk = getFactorExtent(decision.takenFactor->get());
    assert(extentRemaining % chunk == 0 && "chunk exceeds the free digits");
    placed.push_back({decision.takenFactor, aboveExtent, chunk});
    extentRemaining /= chunk;
    availableSpace[factorCursor] = decision.residualFactor;
  }

  // Leaves the current factor unused for this symbol.
  void skipFactor() { ++factorCursor; }

  // Each free physical factor of the symbol is visited once, in the canonical
  // order of the available space, and decides between placing its next chunk at
  // some position and being skipped. When a factor places a chunk, its residual
  // takes the factor's slot and decides next. This gives every set of placed
  // chunks exactly one path.
  //
  // Moves forward until a factor has a decision to make, closing symbols that
  // have none left. Leaves the node finalized, at a factor with options, or at
  // a symbol that is not freely placeable (see `placesFreely`).
  void settle(const SymbolContext &context) {
    while (!finalized() && placesFreely()) {
      if (extentRemaining == 1 || factorCursor >= availableSpace.size()) {
        closeSymbol(context);
        setupNextAxis(context.overlap, context.totalMeshSpace, context.builder);
      } else if (!currentChunkOptions(context.maxDecisionExtent)) {
        skipFactor();
      } else {
        return;
      }
    }
  }

  // Writes the symbol's factor list, major first: the placed chunks in
  // position order, with device-local factors for the digits between them and
  // below the last.
  void closeSymbol(const SymbolContext &context) {
    llvm::stable_sort(placed, [](const PlacedChunk &a, const PlacedChunk &b) {
      return a.aboveExtent < b.aboveExtent;
    });
    auto &delta = decisions->getDelta();
    auto &bound = delta.axisMapping[currentAxis()];
    auto bind = [&](SharedOpRef<AxisFactorOp> factor) {
      bound.push_back(
          sharedOpRefToUniqueValue<TypedValue<AxisFactorType>, AxisFactorOp>(
              factor));
      delta.ownedFactors.push_back(factor);
    };
    auto bindLocal = [&](int64_t extent) {
      if (extent == 1)
        return;
      DeviceLocalFactor local =
          makeDeviceLocalFactor(context.builder, context.loc, extent);
      bind(local.factor);
      delta.supportingIR.push_back(local.axis);
    };
    int64_t covered = 1;
    for (const PlacedChunk &chunk : placed) {
      assert(chunk.aboveExtent % covered == 0 && "placed chunks overlap");
      bindLocal(chunk.aboveExtent / covered);
      bind(chunk.factor);
      covered = chunk.aboveExtent * chunk.extent;
    }
    bindLocal(symbolExtent / covered);
  }

  void addFactor(SharedOpRef<AxisFactorOp> factor) {
    TypedValue<AxisFactorType> factorValue =
        sharedOpRefToUniqueValue<TypedValue<AxisFactorType>, AxisFactorOp>(
            factor);
    int64_t factorExtent = getFactorExtent(factorValue);
    assert(factorExtent > 1 && "Expect search to make progress");
    assert(extentRemaining >= factorExtent &&
           "Factor exceeds remaining extent");

    // add factor to the taken list for working axis
    decisions->getDelta().axisMapping[currentAxis()].push_back(factorValue);
    // Retain ownership alongside the non-owning Value recorded above.
    decisions->getDelta().ownedFactors.push_back(factor);
    extentRemaining /= factorExtent;
  }

  void addSupportingIR(SharedOpRef<Operation *> op) {
    decisions->getDelta().supportingIR.push_back(op);
  }

  // We expect exact quality between the axis factor op
  // being removed and one in the current space. Does not
  // do space subtraction from partial overlaps.
  void removeAvailableSpace(SharedOpRef<AxisFactorOp> factor) {
    auto it = std::find(availableSpace.begin(), availableSpace.end(), factor);
    if (it != availableSpace.end()) {
      availableSpace.erase(it);
    } else {
      llvm::errs()
          << "Attempted to remove a factor that was not in available space\n";
      assert(false &&
             "Attempted to remove a factor that was not in available space");
    }
  }

  void addAvailableSpace(SharedOpRef<AxisFactorOp> factor) {
    availableSpace.push_back(factor);
  }

  // Returns, for every axis touched so far (everything before axisIndex, plus
  // axisIndex itself if not finalized), the factors committed to it. The
  // in-progress axis (axisIndex, if not finalized) may come back with an
  // empty factor list if it was just advanced to via setupNextAxis and no
  // addFactor call has happened yet.
  llvm::SmallVector<std::pair<TypedValue<LogicalMeshAxisType>,
                              llvm::SmallVector<TypedValue<AxisFactorType>>>>
  getPartialDecisions() const {
    std::size_t count = finalized() ? axes->size() : axisIndex + 1;
    llvm::SmallVector<std::pair<TypedValue<LogicalMeshAxisType>,
                                llvm::SmallVector<TypedValue<AxisFactorType>>>>
        result;
    for (std::size_t i = 0; i < count; ++i) {
      TypedValue<LogicalMeshAxisType> axis = (*axes)[i];
      result.emplace_back(axis, decisions->getBindings(axis));
    }
    return result;
  }
};

/**
 * Sub-pass for the evaluation pipeline. Applies the decisions
 * from a provided search node by rewriting the axis.
 *
 * The decisions reference axis Values from the module the search actually
 * ran over. This pass can either apply them to that same module directly
 * (`createInPlace`, `originalToCloned == nullptr`, decided axis Values are
 * used as-is) or replay them onto a clone of it (`create`, used for the
 * disposable scoring/dump clones in `cloneAndApplyDecisions`), in which case
 * an IR mapper is required to go from the original to the clone's axes. We
 * also expect each logical axis to currently not be factored: any factors
 * should have the whole extent of the axis. This pass effectively replaces
 * any products of the axis factors with ones using the decisions from the
 * search node.
 *
 * (Note: we will want this replacement logic elsewhere too, so ideally we
 * implement it as a rewrite in `dialect/axis/Utilities.h` with a general
 * signature)
 *
 * (Note: we should check for users that aren't products, and may have
 * to redesign if we find any that aren't products.)
 */
class ApplyPartialDecisions
    : public PassWrapper<ApplyPartialDecisions, OperationPass<ModuleOp>> {
private:
  std::shared_ptr<StrategySearchNode> node;
  IRMapping *originalToCloned;
  // Records, for in-place application only, splices of detached
  // search-created ops (see resolve() below) keyed by their original Value,
  // so a second decision referencing the same op reuses the splice instead
  // of duplicating it. Serves the same role originalToCloned serves for the
  // disposable-clone case.
  IRMapping inPlaceSplices;

  ApplyPartialDecisions(std::shared_ptr<StrategySearchNode> node,
                        IRMapping *originalToCloned)
      : node(node), originalToCloned(originalToCloned) {}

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
  // a device-local serialization axis from applySerializeRemaining that only
  // the search tree's shared_ptrs keep alive. It is cloned into the target
  // module the first time it is needed. The clone recurses over the op's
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
  create(std::shared_ptr<StrategySearchNode> node,
         IRMapping &originalToCloned) {
    return std::unique_ptr<ApplyPartialDecisions>(
        new ApplyPartialDecisions(node, &originalToCloned));
  }

  static std::unique_ptr<ApplyPartialDecisions>
  createInPlace(std::shared_ptr<StrategySearchNode> node) {
    return std::unique_ptr<ApplyPartialDecisions>(
        new ApplyPartialDecisions(node, nullptr));
  }

  void runOnOperation() override {
    ModuleOp targetModule = getOperation();
    OpBuilder builder(&getContext());
    builder.setInsertionPointToStart(targetModule.getBody());

    for (auto &[origAxis, origFactors] : node->getPartialDecisions()) {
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
      // referencing targetAxis -- otherwise a newly-built factor (e.g. the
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

// Commits a chunk decision (see peelChunk) to `node`: binds the taken
// chunk to the axis currently being decided, and swaps the physical factor
// it came from for its residual in the available space.
static void applyChunkDecision(StrategySearchNode &node,
                               SharedOpRef<AxisFactorOp> physicalFactor,
                               const ChunkDecision &decision) {
  node.addFactor(decision.takenFactor);
  node.removeAvailableSpace(physicalFactor);
  node.addAvailableSpace(decision.residualFactor);
}

// Consumes the entirety of `node`'s current axis's remaining extent by
// serializing it within the device (i.e. no further physical space needed).
static void applySerializeRemaining(StrategySearchNode &node,
                                    OpBuilder &builder, Location loc) {
  DeviceLocalFactor local =
      makeDeviceLocalFactor(builder, loc, node.getExtentRemaining());
  node.addFactor(local.factor);
  node.addSupportingIR(local.axis);
}

// Which digit positions a chunk decision may take within its symbol.
//  - top: the chunk extends the held run from the top of the symbol, in any
//    order of free physical factors.
//  - all: any free run of digits, with the canonical factor order described at
//    StrategySearchNode::settle. Symbols whose extent is not a prime power are
//    decided as under top.
enum class PositionMode { Top, All };

// One child of a position-aware decision: placing the current factor's chunk
// at a position, or skipping the factor.
struct PositionCandidate {
  int64_t chunk;
  int64_t aboveExtent;
  bool skip;
};

// Weights the children of a position-aware decision so the search opens the
// more promising ones first. A higher weight ranks earlier; equal weights keep
// the order candidates are listed in (top position first, skip last).
class PositionPrior {
public:
  virtual ~PositionPrior() = default;
  // `node` is at the decision: it names the symbol (`currentAxis`) and the
  // physical factor (`currentPhysicalFactor`) the candidates are for.
  virtual std::vector<double>
  weights(const StrategySearchNode &node,
          llvm::ArrayRef<PositionCandidate> candidates) const = 0;
};

class UniformPositionPrior : public PositionPrior {
public:
  std::vector<double>
  weights(const StrategySearchNode &,
          llvm::ArrayRef<PositionCandidate> candidates) const override {
    return std::vector<double>(candidates.size(), 1.0);
  }
};

static std::unique_ptr<PositionPrior> makePositionPrior(llvm::StringRef name) {
  if (name == "uniform")
    return std::make_unique<UniformPositionPrior>();
  return nullptr;
}

class StrategyExplorer : public BeamSearchExplorerBase<StrategySearchNode> {
public:
  LogicalAxisOverlap &overlap;
  OpBuilder &builder;
  ArrayRef<SharedOpRef<AxisFactorOp>> totalMeshSpace;
  Location defaultLoc;
  int64_t maxDecisionExtent;
  PositionMode positions;
  const PositionPrior &prior;
  bool logProgress;

  StrategyExplorer(LogicalAxisOverlap &overlap, OpBuilder &builder,
                   ArrayRef<SharedOpRef<AxisFactorOp>> totalMeshSpace,
                   Location defaultLoc, int64_t maxDecisionExtent,
                   PositionMode positions, const PositionPrior &prior,
                   bool logProgress = false)
      : BeamSearchExplorerBase<StrategySearchNode>(), overlap(overlap),
        builder(builder), totalMeshSpace(totalMeshSpace),
        defaultLoc(defaultLoc), maxDecisionExtent(maxDecisionExtent),
        positions(positions), prior(prior), logProgress(logProgress) {}

  // The children of a position-aware decision for the node's current factor:
  // one per position that can hold its next chunk, then skipping the factor,
  // ordered by the prior.
  std::vector<std::shared_ptr<StrategySearchNode>>
  generatePositionCandidates(std::shared_ptr<StrategySearchNode> node) {
    SymbolContext context{overlap, totalMeshSpace, builder, defaultLoc,
                          maxDecisionExtent};
    std::optional<ChunkOptions> options =
        node->currentChunkOptions(maxDecisionExtent);
    assert(options && "a settled node is at a factor with options");
    ChunkDecision decision =
        peelChunk(node->currentPhysicalFactor(), options->chunk, builder);

    std::vector<std::shared_ptr<StrategySearchNode>> children;
    std::vector<PositionCandidate> described;
    for (int64_t aboveExtent : options->positions) {
      auto child = node->makeChild();
      child->placeChunk(decision, aboveExtent);
      child->settle(context);
      children.push_back(child);
      described.push_back({options->chunk, aboveExtent, false});
    }
    auto skipChild = node->makeChild();
    skipChild->skipFactor();
    skipChild->settle(context);
    children.push_back(skipChild);
    described.push_back({options->chunk, 0, true});

    std::vector<double> weights = prior.weights(*node, described);
    assert(weights.size() == described.size() &&
           "a prior weights every candidate");
    if (logProgress) {
      llvm::errs() << "distributed-search-strategies: parent at axis depth "
                   << node->getAxisIndex() << " of "
                   << node->getTotalAxisCount() << ", extent remaining "
                   << node->getExtentRemaining()
                   << ", deciding a chunk of extent " << options->chunk
                   << " from a physical factor of extent "
                   << getFactorExtent(node->currentPhysicalFactor()->get())
                   << "\n";
      for (size_t index = 0; index < children.size(); ++index) {
        llvm::errs() << "distributed-search-strategies:   child " << index
                     << ": ";
        if (described[index].skip)
          llvm::errs() << "skipped the factor";
        else
          llvm::errs() << "placed the chunk above extent "
                       << described[index].aboveExtent;
        llvm::errs() << ", now at axis depth "
                     << children[index]->getAxisIndex() << ", weight "
                     << weights[index] << "\n";
      }
    }
    std::vector<size_t> order(children.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      return weights[a] > weights[b];
    });
    std::vector<std::shared_ptr<StrategySearchNode>> ranked;
    for (size_t index : order)
      ranked.push_back(children[index]);
    return ranked;
  }

  virtual std::vector<std::shared_ptr<StrategySearchNode>>
  generateCandidatesFromNode(
      std::shared_ptr<StrategySearchNode> node) override {
    // For the axis being worked on, decide if we want to
    // apply a sharding axis, pipeline (TODO), or place within
    // a device.
    if (positions == PositionMode::All && node->placesFreely())
      return generatePositionCandidates(node);

    // Under positions=all, a child that closes this symbol is moved on to the
    // next freely placeable decision.
    SymbolContext context{overlap, totalMeshSpace, builder, defaultLoc,
                          maxDecisionExtent};
    auto advance = [&](StrategySearchNode &child) {
      child.considerNextAxis(overlap, totalMeshSpace, builder);
      if (positions == PositionMode::All)
        child.settle(context);
    };

    const int64_t extentRemaining = node->getExtentRemaining();

    if (logProgress) {
      llvm::errs() << "distributed-search-strategies: parent at axis depth "
                   << node->getAxisIndex() << " of "
                   << node->getTotalAxisCount() << ", extent remaining "
                   << extentRemaining << ", "
                   << node->getAvailableSpace().size()
                   << " available physical factor(s)\n";
    }

    std::vector<std::shared_ptr<StrategySearchNode>> candidates;

    // Decision type 1: from each free physical factor, take its
    // nextChunkSize.
    {
      auto availableFactors = node->getAvailableSpace();
      for (auto physicalFactor : availableFactors) {
        int64_t factorExtent = getFactorExtent(physicalFactor->get());
        int64_t chunk =
            nextChunkSize(extentRemaining, factorExtent, maxDecisionExtent);
        if (chunk == 1)
          continue;
        ChunkDecision decision = peelChunk(physicalFactor, chunk, builder);
        auto child = node->makeChild();
        applyChunkDecision(*child, physicalFactor, decision);
        advance(*child);
        if (logProgress) {
          llvm::errs() << "distributed-search-strategies:   child "
                       << candidates.size() << ": took chunk (extent " << chunk
                       << ") from a physical factor of extent " << factorExtent
                       << ", now at axis depth " << child->getAxisIndex()
                       << "\n";
        }
        candidates.push_back(child);
      }
    }

    // Decision type 2: serialize remaining
    {
      auto child = node->makeChild();
      applySerializeRemaining(*child, builder, defaultLoc);
      advance(*child);
      if (logProgress) {
        llvm::errs() << "distributed-search-strategies:   child "
                     << candidates.size() << ": serialized remaining extent "
                     << extentRemaining << ", now at axis depth "
                     << child->getAxisIndex() << "\n";
      }
      candidates.push_back(child);
    }
    return candidates;
  }
};

// Heuristically completes every remaining decision on a node so it can be
// lowered/scored as a full candidate. Implementations mutate `node` in
// place; callers are expected to pass an already-detached scratch clone
// (StrategySearchNode::makeChild()), never the live search node, since
// completion is meant to inform scoring without narrowing what the real
// search explores.
class StrategyCompleterBase {
public:
  virtual void complete(StrategySearchNode &node) = 0;
  virtual ~StrategyCompleterBase() = default;
};

// Completes axes in the same frozen order the search itself uses. For each
// axis, greedily takes the largest available chunk of free physical mesh
// space that still divides the remaining extent, repeating until the axis
// is fully divided; once no available factor can supply any usable chunk
// (out of free space, or no factor shares a divisor with what's left),
// serializes whatever extent remains within the device.
//
// With `PositionMode::All`, a freely placeable symbol instead gets each chunk
// at its most major position.
class StrategyInOrderCompleter : public StrategyCompleterBase {
  LogicalAxisOverlap &overlap;
  OpBuilder &builder;
  llvm::ArrayRef<SharedOpRef<AxisFactorOp>> totalMeshSpace;
  Location defaultLoc;
  int64_t maxDecisionExtent;
  PositionMode positions;

public:
  StrategyInOrderCompleter(
      LogicalAxisOverlap &overlap, OpBuilder &builder,
      llvm::ArrayRef<SharedOpRef<AxisFactorOp>> totalMeshSpace,
      Location defaultLoc, int64_t maxDecisionExtent, PositionMode positions)
      : overlap(overlap), builder(builder), totalMeshSpace(totalMeshSpace),
        defaultLoc(defaultLoc), maxDecisionExtent(maxDecisionExtent),
        positions(positions) {}

  void complete(StrategySearchNode &node) override {
    SymbolContext context{overlap, totalMeshSpace, builder, defaultLoc,
                          maxDecisionExtent};
    while (!node.finalized()) {
      if (positions == PositionMode::All && node.placesFreely()) {
        // Places each chunk at its most major position, without consulting
        // the prior.
        std::optional<ChunkOptions> options =
            node.currentChunkOptions(maxDecisionExtent);
        assert(options && "a settled node is at a factor with options");
        node.placeChunk(
            peelChunk(node.currentPhysicalFactor(), options->chunk, builder),
            options->positions.front());
        node.settle(context);
        continue;
      }
      int64_t extentRemaining = node.getExtentRemaining();
      assert(extentRemaining > 1 &&
             "considerNextAxis should have advanced past a done axis");

      // Same chunk rule as the explorer, from the first factor that can
      // supply one.
      auto availableSnapshot = node.getAvailableSpace(); // stable copy
      bool took = false;
      for (auto physicalFactor : availableSnapshot) {
        int64_t chunk = nextChunkSize(extentRemaining,
                                      getFactorExtent(physicalFactor->get()),
                                      maxDecisionExtent);
        if (chunk == 1)
          continue;
        applyChunkDecision(node, physicalFactor,
                           peelChunk(physicalFactor, chunk, builder));
        took = true;
        break;
      }
      if (!took) {
        applySerializeRemaining(node, builder, defaultLoc);
      }
      node.considerNextAxis(overlap, totalMeshSpace, builder);
      if (positions == PositionMode::All)
        node.settle(context);
    }
  }
};

// Clones `originalModule`, applies `node`'s decisions to that clone, and
// runs the search's lowering pipeline on the result, via a standalone
// PassManager (not Pass::runPipeline, which requires its target to be
// nested under the operation the calling pass is currently processing, and
// our clone is a disconnected top-level module). Reports pipeline success
// through `pipelineOk`.
//
// The candidates' scores don't come from this lowering (they are read off the
// search leaf, see StrategyScorer::score); it serves the debug dumps and the
// check-parts comparison with the lowered program, so it lowers as the winner's
// final pipeline does (per device). With `lowerCollectives` false the pipeline
// stops before collective lowering, leaving the collectives abstract for
// check-parts to price.
//
// `unitPlans` is the unit-plans option of the pipeline's manifest pass.
//
// `node` must be non-null.
static OwningOpRef<ModuleOp>
cloneAndApplyDecisions(ModuleOp originalModule,
                       const std::shared_ptr<StrategySearchNode> &node,
                       bool disableVerifier, llvm::StringRef unitPlans,
                       bool &pipelineOk, bool lowerCollectives = true) {
  assert(node && "a clone is made for a search node");
  IRMapping mapper;
  OwningOpRef<ModuleOp> clonedModule(
      cast<ModuleOp>(originalModule->clone(mapper)));

  PassManager pm(originalModule.getContext(), ModuleOp::getOperationName());
  pm.enableVerifier(!disableVerifier);
  pm.addPass(ApplyPartialDecisions::create(node, mapper));
  if (lowerCollectives)
    buildDistributedSearchLoweringPipeline(pm, "", unitPlans);
  else
    buildDistributedSearchPipelineBeforeCollectiveLowering(pm, "", unitPlans);
  pipelineOk = succeeded(pm.run(*clonedModule));
  return clonedModule;
}

// Clones `originalModule` and applies `node`'s decisions to the clone, without
// lowering it: the IR the leaf's parts are checked against. With
// `manifestUnits` its derivation units are then replaced by their plans of the
// `unitPlans` source, as the winner's lowering replaces them. Null when either
// fails.
static OwningOpRef<ModuleOp>
cloneAndBindDecisions(ModuleOp originalModule,
                      const std::shared_ptr<StrategySearchNode> &node,
                      bool disableVerifier, llvm::StringRef unitPlans,
                      bool manifestUnits = false) {
  IRMapping mapper;
  OwningOpRef<ModuleOp> clonedModule(
      cast<ModuleOp>(originalModule->clone(mapper)));
  PassManager pm(originalModule.getContext(), ModuleOp::getOperationName());
  pm.enableVerifier(!disableVerifier);
  pm.addPass(ApplyPartialDecisions::create(node, mapper));
  if (manifestUnits) {
    ManifestUnitsPassOptions manifestOptions;
    manifestOptions.unitPlans = unitPlans.str();
    pm.addPass(createManifestUnitsPass(manifestOptions));
  }
  if (failed(pm.run(*clonedModule)))
    return nullptr;
  return clonedModule;
}

// Prints a debug dump of `module`, the cloned/partially-rewritten IR for one
// search candidate, distinguishing what kind of dump this is (`header`) and,
// when available, its search score and a one-line `note` on how the score
// was computed. `uid`/`parentUid` identify the StrategySearchNode this
// candidate came from, so a chain of dumps can be reassembled into the
// search tree that produced them.
static void dumpSearchModule(llvm::StringRef header, ModuleOp module,
                             bool pipelineOk, uint64_t uid,
                             std::optional<uint64_t> parentUid,
                             std::optional<double> score = std::nullopt,
                             llvm::StringRef note = "") {
  llvm::errs() << "// " << header << " (" << (pipelineOk ? "ok" : "FAILED");
  if (score)
    llvm::errs() << ", score=" << *score;
  llvm::errs() << "):\n";
  llvm::errs() << "// uid=" << uid;
  if (parentUid)
    llvm::errs() << " parent_uid=" << *parentUid;
  llvm::errs() << "\n";
  if (!note.empty()) {
    std::string commented = note.str();
    for (size_t at = commented.find('\n'); at != std::string::npos;
         at = commented.find('\n', at + 4))
      commented.replace(at, 1, "\n// ");
    llvm::errs() << "// " << commented << "\n";
  }
  module.print(llvm::errs());
  llvm::errs() << "\n";
}

// Serializes `value` to `path` so a concurrent reader never observes a
// partially-written file. Errors are reported on `diagnosticModule`.
static LogicalResult writeJsonAtomically(ModuleOp diagnosticModule,
                                         llvm::StringRef path,
                                         const llvm::json::Value &value) {
  std::string text;
  llvm::raw_string_ostream(text) << value;

  // Write to a sibling .tmp file, then rename over `path`.
  llvm::SmallString<128> tmpPath(path);
  tmpPath += ".tmp";
  std::error_code ec;
  {
    llvm::raw_fd_ostream os(tmpPath, ec, llvm::sys::fs::OF_None);
    if (ec)
      return diagnosticModule.emitError()
             << "distributed-search-strategies: failed to open '" << tmpPath
             << "' for writing: " << ec.message();
    os << text;
  }
  if (auto renameEc = llvm::sys::fs::rename(tmpPath, path))
    return diagnosticModule.emitError()
           << "distributed-search-strategies: failed to publish '" << path
           << "': " << renameEc.message();
  return success();
}

// JSON `null` for a non-finite double (this model only ever produces
// -infinity, for an unscored/infeasible candidate's heuristic_score): JSON
// has no infinity literal, and llvm::json's own serializer (OStream::value)
// prints a non-finite double via a plain "%g", yielding literal "-inf" text
// that is not valid JSON.
static llvm::json::Value jsonDoubleOrNull(double value) {
  return std::isfinite(value) ? llvm::json::Value(value)
                              : llvm::json::Value(nullptr);
}

// This candidate's own logical-axis-to-physical-factor decisions: for every
// logical axis in `node`'s fixed decision order (identified by the
// distributed.logging_id that writeLogicalAxesJson stamps on its
// LogicalMeshAxesOp), the physical factor(s) `node`'s decisions bind it to.
//
// Lets a reader join this against op_axis_tags.json, which tags an op with
// logical-axis logging ids but not physical factors, to answer "what
// physical factor did this op's axis end up on, for this candidate": no
// single existing log file records that, since op_axis_tags.json is written
// once for the whole search and is shared by every candidate.
//
// A physical factor is reported as its axis_factor type's printed form
// (e.g. "!axis.axis_factor<!distributed.physical_comm_axis<4, 2>, 2, 2>"),
// the same mlir::debugString convention op_axis_tags.json uses for a
// location: the type already names which physical axis the factor lives on
// and its extent/stride within it.
static llvm::json::Array axisBindingsToJson(const StrategySearchNode &node) {
  llvm::json::Array result;
  for (TypedValue<LogicalMeshAxisType> axis : node.getAxes()) {
    auto loggingId = axis.getDefiningOp()->getAttrOfType<IntegerAttr>(
        "distributed.logging_id");
    assert(loggingId && "writeLogicalAxesJson stamps every LogicalMeshAxesOp "
                        "in the module before the search that builds `axes` "
                        "runs");
    llvm::json::Array factorsJson;
    for (TypedValue<AxisFactorType> factor : node.getAxisBindings(axis))
      factorsJson.push_back(mlir::debugString(factor.getType()));
    llvm::json::Object entry;
    entry["logging_id"] = loggingId.getInt();
    entry["physical_factors"] = std::move(factorsJson);
    result.push_back(std::move(entry));
  }
  return result;
}

// What pricing a completed leaf gives.
struct LeafPricing {
  // Empty when the parts could not be read, which `readError` then explains.
  std::optional<LeafParts> parts;
  std::string readError;
  // Meaningful only when the parts were read.
  LeafCost cost;

  // The candidate is priced: its parts were read and every part has a price.
  bool ok() const { return parts && cost.unpriceable.empty(); }
  // Why the candidate isn't priced, when it isn't.
  std::string failure() const {
    return parts ? cost.unpriceable
                 : "the leaf's parts can't be read: " + readError;
  }
};

// Writes info.json and parts.json into Candidates/<uid>/ for one scored search
// candidate.
//
// Called for every scored candidate, failed ones included. A candidate that
// isn't priced has no `summary` block, and its parts.json shows the parts that
// failed (or the error that stopped them being read).
//
// `scoredSequence`/`scoredAtMs`/`runningBestScore` record this candidate's
// position in the order every search strategy actually scored candidates in,
// distinct from the candidate's uid/parent_uid (search-tree shape).
static LogicalResult
writeCandidateLog(ModuleOp originalModule, llvm::StringRef loggingRoot,
                  const StrategySearchNode &node, const LeafPricing &pricing,
                  size_t numEdges, double heuristicScore,
                  int64_t scoredSequence, int64_t scoredAtMs,
                  double runningBestScore) {
  llvm::SmallString<128> candidateDir(loggingRoot);
  llvm::sys::path::append(candidateDir, "Candidates",
                          llvm::Twine(node.getUid()));
  if (auto ec = llvm::sys::fs::create_directories(candidateDir))
    return originalModule.emitError()
           << "distributed-search-strategies: failed to create '"
           << candidateDir << "': " << ec.message();

  llvm::json::Object info;
  info["uid"] = static_cast<int64_t>(node.getUid());
  info["parent_uid"] =
      node.getParentUid()
          ? llvm::json::Value(static_cast<int64_t>(*node.getParentUid()))
          : llvm::json::Value(nullptr);
  info["priced_ok"] = pricing.ok();
  info["heuristic_score"] = jsonDoubleOrNull(heuristicScore);
  // num_edges counts every edge collective of the program; num_collectives
  // only those that move something (the rest lower to their input).
  info["num_edges"] = static_cast<int64_t>(numEdges);
  info["num_collectives"] = pricing.parts
                                ? llvm::json::Value(static_cast<int64_t>(
                                      pricing.parts->collectives.size()))
                                : llvm::json::Value(nullptr);
  info["scored_sequence"] = scoredSequence;
  info["scored_at_ms"] = scoredAtMs;
  info["running_best_score"] = jsonDoubleOrNull(runningBestScore);
  info["axis_bindings"] = axisBindingsToJson(node);

  if (pricing.ok()) {
    llvm::json::Object summary;
    summary["compute_time"] = pricing.cost.kernels;
    summary["communication_time"] = pricing.cost.collectives;
    summary["total_time"] = pricing.cost.total();
    info["summary"] = std::move(summary);
  }

  llvm::SmallString<128> infoPath(candidateDir);
  llvm::sys::path::append(infoPath, "info.json");
  if (failed(writeJsonAtomically(originalModule, infoPath,
                                 llvm::json::Value(std::move(info)))))
    return failure();

  llvm::SmallString<128> partsPath(candidateDir);
  llvm::sys::path::append(partsPath, "parts.json");
  return writeJsonAtomically(originalModule, partsPath,
                             pricing.parts
                                 ? partsToJson(*pricing.parts)
                                 : llvm::json::Value(llvm::json::Object{
                                       {"error", pricing.readError}}));
}

// The prices of a lowered candidate's parts: kernels from the
// distributed.latency each op carries, collectives from planCollective.
struct LoweredSums {
  double kernels = 0;
  int64_t collectives = 0;
};

// The mesh a lowered candidate's collectives are planned on.
struct LoweredMesh {
  SmallVector<PhysicalCommAxisType> axisTypes;
  MeshCostParams params;
};

// Adds the prices of the ops in `block` to `sums`, entering each call's callee
// once per call, as a call path runs it. An op carrying distributed.latency is
// one priced unit (an annotated call is not entered); an abstract collective
// is planned and its steps' isolated durations summed. Returns why the block
// can't be priced, empty on success.
static std::string sumLoweredBlock(Block &block, const LoweredMesh &mesh,
                                   LoweredSums &sums) {
  for (Operation &op : block) {
    if (auto collective = dyn_cast<DistributedCollectiveOp>(op)) {
      std::string failureReason;
      std::optional<CollectivePlan> plan = planCollective(
          collective, mesh.axisTypes, mesh.params, failureReason);
      if (!plan)
        return "a collective of the lowered candidate can't be planned (" +
               failureReason + ")";
      sums.collectives += plan->totalDuration();
    } else if (std::optional<double> latency = getLatency(&op)) {
      sums.kernels += *latency;
    } else if (auto call = dyn_cast<CallOpInterface>(op)) {
      auto callee =
          dyn_cast_or_null<FunctionOpInterface>(call.resolveCallable());
      if (!callee || !callee.getCallableRegion() ||
          !callee.getCallableRegion()->hasOneBlock())
        return "a call of the lowered candidate has no single-block callee";
      std::string failure =
          sumLoweredBlock(callee.getCallableRegion()->front(), mesh, sums);
      if (!failure.empty())
        return failure;
    }
  }
  return "";
}

// Adds the prices of the parts of `lowered`, reached from its main function,
// to `sums`. Returns why they can't be priced, empty on success. `lowered` is
// a candidate lowered up to but not through collective lowering
// (cloneAndApplyDecisions).
//
// The walk covers the top-level ops of main and of the functions it calls.
// The leaf's PreparedProgram::build also counts module-scope and nested ops,
// which show as a spurious delta in the check-parts remark.
static std::string sumLoweredModule(ModuleOp lowered, LoweredSums &sums) {
  FailureOr<PhysicalMeshOp> physicalMesh = findUniquePhysicalMesh(lowered);
  assert(succeeded(physicalMesh) && "the search pipeline keeps the mesh");
  LoweredMesh mesh{getPhysicalAxes(*physicalMesh),
                   meshCostParamsFromPhysicalMesh(*physicalMesh)};
  auto main = lowered.lookupSymbol<FunctionOpInterface>(kEntryFunctionName);
  assert(main && "the search pipeline keeps the entry function");
  return sumLoweredBlock(main.getFunctionBody().front(), mesh, sums);
}

// The text a dump prints beside a candidate: its kernels' and collectives'
// sums, whose total is the candidate's score negated, and the parts they come
// from, or why the candidate isn't priced.
static std::string describePricing(const LeafPricing &pricing) {
  std::string note;
  llvm::raw_string_ostream os(note);
  if (pricing.parts)
    os << "kernels: " << pricing.cost.kernels
       << ", collectives: " << pricing.cost.collectives << "\n"
       << llvm::formatv("{0:2}", partsToJson(*pricing.parts));
  else
    os << pricing.failure();
  return note;
}

// What pricing a leaf needs, built once per search.
struct LeafPartsContext {
  LeafPartsContext(PreparedProgram preparedProgram, size_t checks,
                   llvm::StringRef dumpKernelModulesTo, UnitPlans unitPlans,
                   bool checkUnitPrices)
      : program(std::move(preparedProgram)),
        query(program.setup, dumpKernelModulesTo, unitPlans, checkUnitPrices),
        checksRemaining(checks) {}

  PreparedProgram program;
  KernelCostQuery query;
  // How many more candidates check-parts compares.
  size_t checksRemaining;
};

class StrategyScorer : public BeamSearchScorerBase<StrategySearchNode> {
  ModuleOp originalModule;
  bool dumpCandidates;
  bool disableVerifier;
  // The unit-plans option, for the clones the dumps and check-parts lower.
  std::string unitPlans;
  bool failOnBadCandidate;
  bool &sawBadCandidate;
  BeamSearchQueueBase<StrategySearchNode> &queue;
  StrategyCompleterBase &completer;
  LeafPartsContext &partsContext;
  size_t numScored = 0;
  // Candidates that weren't priced: a part could not be read, lowered or
  // planned.
  size_t numFailed = 0;
  // Start time for scored_at_ms: candidates log elapsed time since this
  // search run started (steady_clock, immune to wall-clock adjustments)
  // rather than epoch time, so a convergence-vs-time plot doesn't need to
  // reconcile clocks across machines.
  std::chrono::steady_clock::time_point startTime =
      std::chrono::steady_clock::now();
  // Best heuristic_score seen among every candidate scored so far (including
  // -infinity ones, which never move it), recorded on each candidate's log
  // entry so a convergence curve can be built from any single candidate's
  // info.json without first scanning and sorting the whole Candidates/ tree.
  double bestScoreSoFar = -std::numeric_limits<double>::infinity();

public:
  StrategyScorer(ModuleOp originalModule, bool dumpCandidates,
                 bool disableVerifier, llvm::StringRef unitPlans,
                 bool failOnBadCandidate, bool &sawBadCandidate,
                 BeamSearchQueueBase<StrategySearchNode> &queue,
                 StrategyCompleterBase &completer,
                 LeafPartsContext &partsContext)
      : originalModule(originalModule), dumpCandidates(dumpCandidates),
        disableVerifier(disableVerifier), unitPlans(unitPlans.str()),
        failOnBadCandidate(failOnBadCandidate),
        sawBadCandidate(sawBadCandidate), queue(queue), completer(completer),
        partsContext(partsContext) {}

  // Search statistics: candidates scored, and how many failed.
  size_t getNumScored() const { return numScored; }
  size_t getNumFailed() const { return numFailed; }

  // Completes a copy of `node`'s decisions and prices it, for the dumps of a
  // finished search.
  LeafPricing priceNode(const std::shared_ptr<StrategySearchNode> &node) {
    std::shared_ptr<StrategySearchNode> completedNode = node->clone();
    completer.complete(*completedNode);
    return priceLeaf(*completedNode);
  }

  // Reads the parts of the completed candidate from the search leaf and sums
  // their prices.
  LeafPricing priceLeaf(const StrategySearchNode &completedNode) {
    LeafBindings bindings;
    for (auto &[axis, factors] : completedNode.getPartialDecisions())
      bindings[axis] = factors;
    ErrorCollector errors(originalModule.getContext(),
                          "the leaf's parts can't be read");
    FailureOr<LeafParts> parts = leafParts(
        partsContext.program, partsContext.query, leafResolver(bindings));
    LeafPricing pricing;
    if (failed(parts)) {
      pricing.readError = errors.str();
      return pricing;
    }
    pricing.cost = sumLeafCost(*parts);
    pricing.parts = std::move(*parts);
    return pricing;
  }

  // What differs between `leaf` and the parts read from the candidate's IR with
  // its decisions applied, empty if nothing. Both readings price through the
  // same cache, so this compares what was read, not the prices.
  std::string compareWithBoundParts(
      const std::shared_ptr<StrategySearchNode> &completedNode,
      const LeafParts &leaf) {
    OwningOpRef<ModuleOp> bound =
        cloneAndBindDecisions(originalModule, completedNode, disableVerifier,
                              unitPlans, /*manifestUnits=*/true);
    if (!bound)
      return "applying the decisions to a clone or manifesting its units "
             "failed";
    ErrorCollector errors(originalModule.getContext(),
                          "the bound program's parts can't be read");
    FailureOr<PreparedProgram> boundProgram = PreparedProgram::build(*bound);
    if (failed(boundProgram))
      return errors.str();
    FailureOr<LeafParts> boundParts =
        leafParts(*boundProgram, partsContext.query, readSlotFactors);
    if (failed(boundParts))
      return errors.str();
    return llvm::join(describePartsMismatch(leaf, *boundParts), "; ");
  }

  // Lowers the candidate by the winner's pipeline, up to collective lowering,
  // and sums the prices of its kernels and collectives into `sums`. Returns why
  // it can't, empty on success.
  std::string
  sumLoweredParts(const std::shared_ptr<StrategySearchNode> &completedNode,
                  LoweredSums &sums) {
    bool pipelineOk;
    OwningOpRef<ModuleOp> lowered = cloneAndApplyDecisions(
        originalModule, completedNode, disableVerifier, unitPlans, pipelineOk,
        /*lowerCollectives=*/false);
    if (!pipelineOk)
      return "the winner's lowering of the candidate failed";
    return sumLoweredModule(*lowered, sums);
  }

  // Reports how the leaf's cost differs from the sums of the candidate lowered
  // by the winner's pipeline. It is not a check: FuseCollectives and
  // MergeAdjacentTrivialKernels, which the leaf's cost doesn't model, and
  // sinking a kernel's boundary chain into its consumer legitimately change the
  // sums.
  void remarkLoweredSums(const StrategySearchNode &completedNode,
                         const LeafCost &leaf, const LoweredSums &sums) {
    auto scientific = [](double value) {
      std::string text;
      llvm::raw_string_ostream(text) << llvm::format("%.6e", value);
      return text;
    };
    mlir::emitRemark(originalModule.getLoc())
        << "distributed-search-strategies: check-parts lowered sums for "
           "search candidate uid="
        << completedNode.getUid() << ": kernels: leaf "
        << scientific(leaf.kernels) << ", lowered " << scientific(sums.kernels)
        << ", delta " << scientific(sums.kernels - leaf.kernels)
        << "; collectives: leaf " << scientific(leaf.collectives)
        << ", lowered " << sums.collectives << ", delta "
        << sums.collectives - leaf.collectives;
  }

  // Compares the priced leaf with the candidate's IR read two ways, and
  // reports a difference like a bad candidate. Returns whether they agree. The
  // sums of the lowered candidate are only remarked on (remarkLoweredSums).
  bool checkParts(const std::shared_ptr<StrategySearchNode> &completedNode,
                  const LeafPricing &pricing) {
    std::string difference =
        compareWithBoundParts(completedNode, *pricing.parts);
    LoweredSums sums;
    if (difference.empty())
      difference = sumLoweredParts(completedNode, sums);
    if (difference.empty()) {
      remarkLoweredSums(*completedNode, pricing.cost, sums);
      return true;
    }
    std::string message = "check-parts mismatch for search candidate uid=" +
                          std::to_string(completedNode->getUid()) + ": " +
                          difference;
    ++numFailed;
    if (!reportBadCandidate(message) && !sawBadCandidate)
      mlir::emitWarning(originalModule.getLoc())
          << "distributed-search-strategies: " << message;
    return false;
  }

  // Reports a candidate that can't be scored. Under fail-on-bad-candidate it
  // ends the search (the first report is the only one) and returns true;
  // without it the candidate scores -infinity and the caller counts it.
  bool reportBadCandidate(const std::string &message) {
    if (sawBadCandidate || !failOnBadCandidate)
      return false;
    sawBadCandidate = true;
    // The errors are emitted on a bare location, since an op-based emitError
    // would attach the whole module as a note.
    mlir::emitError(originalModule.getLoc())
        << "distributed-search-strategies: " << message;
    // Discard the rest of the beam so the search stops now rather than
    // exploring and scoring every remaining candidate first.
    queue.abort();
    return true;
  }

  // The score is the negated sum of the candidate's part prices, in
  // nanoseconds, each multiplied by how many times its call paths run it
  // (higher is better, as the beam maximizes). The candidate's decisions are
  // completed on a copy of the node, its kernels and edge collectives are read
  // at the completed slot assignment (leafParts) and priced through the shared
  // cost cache; nothing is lowered. The sum doesn't credit independent work
  // for overlapping.
  //
  // A candidate fails if a kernel can't be lowered for pricing, a collective
  // can't be planned or its parts can't be read. A failure ends the search
  // with a pass failure under fail-on-bad-candidate, the default. With it off,
  // the candidate scores -infinity.
  double score(const std::shared_ptr<StrategySearchNode> &node) override {
    // After an abort nothing uses a score (the queue ignores pushes and the
    // runners stop), so skip the pricing a sibling in the same batch would
    // cost. Skipped candidates are neither counted nor logged.
    if (sawBadCandidate)
      return -std::numeric_limits<double>::infinity();

    // Complete decisions on a throwaway clone so scoring can see a fully
    // decided candidate without narrowing what the real search explores.
    // clone() keeps `node`'s uid: the copy is discarded after scoring and is
    // never itself a node in the search tree.
    std::shared_ptr<StrategySearchNode> completedNode = node->clone();
    completer.complete(*completedNode);

    ++numScored;
    LeafPricing pricing = priceLeaf(*completedNode);
    double result = pricing.ok() ? 0.0 - pricing.cost.total()
                                 : -std::numeric_limits<double>::infinity();
    if (!pricing.ok())
      ++numFailed;
    else if (partsContext.checksRemaining > 0) {
      --partsContext.checksRemaining;
      if (!checkParts(completedNode, pricing))
        result = -std::numeric_limits<double>::infinity();
    }
    bestScoreSoFar = std::max(bestScoreSoFar, result);

    // Every scored candidate is logged, not only finalized ones, so the search
    // tree can be reconstructed afterward (see writeCandidateLog). numScored
    // is this candidate's 1-indexed scoredSequence. completedNode combines
    // node's decisions with the completer's, so it reflects the physical
    // factors this candidate used; clone() preserves node's uid/parentUid, so
    // identity logging is unaffected by using completedNode here.
    if (auto loggingRoot = originalModule->getAttrOfType<StringAttr>(
            "distributed.logging_root")) {
      int64_t elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - startTime)
                              .count();
      if (failed(writeCandidateLog(
              originalModule, loggingRoot.getValue(), *completedNode, pricing,
              partsContext.program.edges.size(), result,
              static_cast<int64_t>(numScored), elapsedMs, bestScoreSoFar))) {
        // A write failure (already reported by writeCandidateLog) indicates a
        // broken logging destination, e.g. a full or unwritable disk. Abort
        // the whole search, as fail-on-bad-candidate does for a failed
        // candidate, since continuing would silently drop logged data.
        sawBadCandidate = true;
        queue.abort();
      }
    }

    if (dumpCandidates)
      dumpPricedCandidate(completedNode, pricing, result);

    if (!pricing.ok()) {
      std::string uid = std::to_string(node->getUid());
      // The candidate's IR can be many MB, so it is printed only on request.
      if (reportBadCandidate("search candidate uid=" + uid + ": " +
                             pricing.failure()))
        mlir::emitError(originalModule.getLoc())
            << "distributed-search-strategies: failing outright because "
               "fail-on-bad-candidate is set and search candidate uid="
            << uid
            << " failed; rerun with dump-candidates or "
               "--set-distributed-logging=root=<dir> to get its parts";
    }

    return result;
  }

private:
  // Prints the candidate's IR with its decisions applied and the parts it was
  // priced from.
  void
  dumpPricedCandidate(const std::shared_ptr<StrategySearchNode> &completedNode,
                      const LeafPricing &pricing, double result) {
    OwningOpRef<ModuleOp> bound = cloneAndBindDecisions(
        originalModule, completedNode, disableVerifier, unitPlans);
    assert(bound && "a completed leaf's decisions can be applied");
    dumpSearchModule("Search candidate", *bound, std::isfinite(result),
                     completedNode->getUid(), completedNode->getParentUid(),
                     result, describePricing(pricing));
  }
};

// Writes <loggingRoot>/Main/info.json once the search has finished:
// per-compilation counts, and which candidate (if any) won.
static LogicalResult writeMainInfoJson(
    ModuleOp moduleOp, llvm::StringRef loggingRoot, size_t numLogicalAxes,
    const StrategyScorer &scorer,
    const std::shared_ptr<StrategySearchNode> &best,
    llvm::ArrayRef<std::shared_ptr<StrategySearchNode>> finalized) {
  llvm::json::Object info;
  info["num_logical_axes"] = static_cast<int64_t>(numLogicalAxes);
  if (auto moduleName = moduleOp->getAttrOfType<StringAttr>(
          "distributed.logging_module_name"))
    info["input_module_name"] = moduleName.getValue();
  else
    info["input_module_name"] = nullptr;
  if (auto commit =
          moduleOp->getAttrOfType<StringAttr>("distributed.logging_commit"))
    info["commit_or_version"] = commit.getValue();
  else
    info["commit_or_version"] = nullptr;
  info["best_candidate_uid"] =
      best ? llvm::json::Value(static_cast<int64_t>(best->getUid()))
           : llvm::json::Value(nullptr);
  // The candidates the search finished with (every axis decided and kept in
  // the final beam), in the driver's order.
  llvm::json::Array finalizedUids;
  for (const auto &node : finalized)
    finalizedUids.push_back(static_cast<int64_t>(node->getUid()));
  info["finalized_candidate_uids"] = std::move(finalizedUids);
  info["num_candidates_scored"] = static_cast<int64_t>(scorer.getNumScored());
  info["num_candidates_failed"] = static_cast<int64_t>(scorer.getNumFailed());

  llvm::SmallString<128> finalPath(loggingRoot);
  llvm::sys::path::append(finalPath, "Main", "info.json");
  return writeJsonAtomically(moduleOp, finalPath,
                             llvm::json::Value(std::move(info)));
}

// Writes <loggingRoot>/Main/logical_axes.json: every logical/device-local
// axis in the module, keyed by a distributed.logging_id that this walk mints
// and stamps on each axis op.
//
// Axis ops are created by several passes that do not know whether logging is
// active, so ids are minted here, gated like every other logging output.
// logging_id therefore exists on a module only when logging is on.
// resolvePartitioningAxesToLoggingIds relies on this having already stamped
// every axis op.
//
// Broader than findAllLogicalAxes, which collects only LogicalMeshAxesOps with
// live users (the axes the search decides over). A DeviceLocalAxisOp is never
// searched over but still occupies a slot in a tensor's sharding index space,
// so it is listed here too.
static LogicalResult writeLogicalAxesJson(ModuleOp moduleOp,
                                          llvm::StringRef loggingRoot) {
  llvm::json::Array axesJson;
  int64_t nextLoggingId = 1;
  Builder builder(moduleOp.getContext());
  moduleOp.walk([&](Operation *op) {
    llvm::StringRef kind;
    uint64_t extent;
    if (auto axesOp = dyn_cast<LogicalMeshAxesOp>(op)) {
      kind = "logical_mesh";
      extent = axesOp.getExtent();
    } else if (auto localOp = dyn_cast<DeviceLocalAxisOp>(op)) {
      kind = "device_local";
      extent = localOp.getExtent();
    } else {
      return;
    }
    int64_t loggingId = nextLoggingId++;
    op->setAttr("distributed.logging_id", builder.getI64IntegerAttr(loggingId));
    llvm::json::Object entry;
    entry["logging_id"] = loggingId;
    entry["extent"] = static_cast<int64_t>(extent);
    entry["kind"] = kind;
    axesJson.push_back(std::move(entry));
  });

  llvm::json::Object root;
  root["axes"] = std::move(axesJson);
  llvm::SmallString<128> path(loggingRoot);
  llvm::sys::path::append(path, "Main", "logical_axes.json");
  return writeJsonAtomically(moduleOp, path,
                             llvm::json::Value(std::move(root)));
}

// Logging id of a partitioning axis that has no logical axis behind it.
static constexpr int64_t kNoLoggingId = -1;

// Resolves each of `kernelOp`'s partitioning_axes operands (its ordered
// logical-axis index space, see DistributedKernelOp's description) to the SSA
// value of the LogicalMeshAxesOp/DeviceLocalAxisOp behind it, or a null Value
// when the operand has no logical axis (an empty product: an extent-1 axis).
//
// Otherwise assumes the def-chain ClusterDistributedKernels.cpp builds for
// every operand (kernelPartitioningAxes there): an axis.product
// wrapping exactly one axis.factor whose axis operand is the axis op itself.
// That is the only site that builds partitioning_axes at the point this pass
// walks the module (MergeAdjacentTrivialKernels, the other creator of
// DistributedKernelOp, runs later in the per-candidate lowering pipeline), so
// a product that is neither empty nor exactly one logical
// factor is a genuine invariant violation, not a case to log around.
static llvm::SmallVector<Value>
resolvePartitioningAxesToAxisValues(DistributedKernelOp kernelOp) {
  llvm::SmallVector<Value> axisValues;
  axisValues.reserve(kernelOp.getPartitioningAxes().size());
  for (Value axisOperand : kernelOp.getPartitioningAxes()) {
    auto factorGroup = cast<TypedValue<FactorGroupType>>(axisOperand);
    auto factors = getProductProvenanceFactors(factorGroup);
    assert(succeeded(factors) &&
           "a DistributedKernelOp's partitioning_axes operand is always "
           "built via axis.product (viewFactorsAsProduct)");
    if (factors->empty()) {
      axisValues.push_back(nullptr);
      continue;
    }
    assert(factors->size() == 1 &&
           "a kernel's partitioning_axes group wraps at most one logical "
           "factor (ClusterDistributedKernels.cpp's kernelPartitioningAxes)");
    auto axisValue = getFactorProvenanceAxis((*factors)[0]);
    assert(succeeded(axisValue) &&
           "a partitioning-axis factor is always built via axis.factor "
           "(viewAxisAsFactor)");
    axisValues.push_back(*axisValue);
  }
  return axisValues;
}

// Resolves each of `kernelOp`'s partitioning_axes operands to the
// distributed.logging_id of the axis resolvePartitioningAxesToAxisValues
// finds behind it (kNoLoggingId when there is none). Requires
// writeLogicalAxesJson to have already stamped logging_id on every
// LogicalMeshAxesOp/DeviceLocalAxisOp in the module.
static llvm::SmallVector<int64_t>
resolvePartitioningAxesToLoggingIds(DistributedKernelOp kernelOp) {
  llvm::SmallVector<int64_t> loggingIds;
  for (Value axisValue : resolvePartitioningAxesToAxisValues(kernelOp)) {
    if (!axisValue) {
      loggingIds.push_back(kNoLoggingId);
      continue;
    }
    auto loggingId = axisValue.getDefiningOp()->getAttrOfType<IntegerAttr>(
        "distributed.logging_id");
    assert(loggingId && "writeLogicalAxesJson stamps every LogicalMeshAxesOp/"
                        "DeviceLocalAxisOp in the module before this walk "
                        "runs, and the two are only ever called together, "
                        "in that order, from runOnOperation");
    loggingIds.push_back(loggingId.getInt());
  }
  return loggingIds;
}

// Resolves one IndexedTensorShardingAttr's index-space fields
// (dim_partitioning_axes and unreduced_axes, both indices into the owning
// DistributedKernelOp's partitioning_axes list) to logging ids.
static llvm::json::Object
shardingToJson(IndexedTensorShardingAttr sharding,
               llvm::ArrayRef<int64_t> axisIndexToLoggingId) {
  llvm::json::Array dims;
  for (DenseI64ArrayAttr dimAxes : sharding.getDimPartitioningAxes()) {
    llvm::json::Array dimIds;
    for (int64_t idx : dimAxes.asArrayRef())
      if (axisIndexToLoggingId[idx] != kNoLoggingId)
        dimIds.push_back(axisIndexToLoggingId[idx]);
    dims.push_back(std::move(dimIds));
  }
  llvm::json::Array unreducedIds;
  for (int64_t idx : sharding.getUnreducedAxes().asArrayRef())
    if (axisIndexToLoggingId[idx] != kNoLoggingId)
      unreducedIds.push_back(axisIndexToLoggingId[idx]);
  llvm::json::Object obj;
  obj["dims"] = std::move(dims);
  obj["unreduced_axes"] = std::move(unreducedIds);
  return obj;
}

static llvm::json::Array
shardingsToJson(IndexedTensorShardingPerValueAttr perValue,
                llvm::ArrayRef<int64_t> axisIndexToLoggingId) {
  llvm::json::Array result;
  for (IndexedTensorShardingAttr sharding : perValue.getShardings())
    result.push_back(shardingToJson(sharding, axisIndexToLoggingId));
  return result;
}

// Writes <loggingRoot>/Main/op_axis_tags.json: the op-to-logical-axis
// correspondence that ClusterDistributedKernels fixes before search starts. A
// candidate only decides which physical factor binds to a logical axis, so one
// walk over the original module covers every candidate.
static LogicalResult writeOpAxisTagsJson(ModuleOp moduleOp,
                                         llvm::StringRef loggingRoot) {
  llvm::json::Array opsJson;
  llvm::DenseMap<Operation *, llvm::SmallVector<int64_t>> kernelAxisCache;
  moduleOp.walk([&](Operation *op) {
    auto argShardings = op->getAttrOfType<IndexedTensorShardingPerValueAttr>(
        "distributed.argument_shardings");
    auto outShardings = op->getAttrOfType<IndexedTensorShardingPerValueAttr>(
        "distributed.output_shardings");
    if (!argShardings && !outShardings)
      return;

    // ClusterDistributedKernels.cpp is the only site that sets these
    // attributes, and only on ops inside a DistributedKernelOp body.
    auto kernelOp = op->getParentOfType<DistributedKernelOp>();
    assert(kernelOp && "distributed.argument_shardings/output_shardings only "
                       "ever appears on a DistributedKernelOp body member");
    Operation *kernelOpPtr = kernelOp.getOperation();

    auto cacheIt = kernelAxisCache.find(kernelOpPtr);
    if (cacheIt == kernelAxisCache.end())
      cacheIt = kernelAxisCache
                    .try_emplace(kernelOpPtr,
                                 resolvePartitioningAxesToLoggingIds(kernelOp))
                    .first;
    llvm::ArrayRef<int64_t> axisIndexToLoggingId = cacheIt->second;

    llvm::json::Object entry;
    entry["location"] = mlir::debugString(op->getLoc());
    if (argShardings)
      entry["argument_shardings"] =
          shardingsToJson(argShardings, axisIndexToLoggingId);
    if (outShardings)
      entry["output_shardings"] =
          shardingsToJson(outShardings, axisIndexToLoggingId);
    opsJson.push_back(std::move(entry));
  });

  llvm::json::Object root;
  root["ops"] = std::move(opsJson);
  llvm::SmallString<128> path(loggingRoot);
  llvm::sys::path::append(path, "Main", "op_axis_tags.json");
  return writeJsonAtomically(moduleOp, path,
                             llvm::json::Value(std::move(root)));
}

// Coarse, per-axis proxy for how much a logical axis's binding decision
// matters, used only to order `LogicalAxisOrder` (the fixed sequence beam
// search decides axes in) so that beam search's aggressive per-generation
// pruning is spent on the axes most worth deciding well first.
//
// Simplifications, since this is a relative ordering signal rather than a
// real cost model:
//  - An op's whole roofline compute time is charged to every axis it is
//    tagged with, with no attempt to divide it across several axes.
//  - A sharded tensor's whole global byte size is charged, as a
//    communication-time estimate, to every axis it touches.
//  - Both terms use the integer-nanosecond convention MeshCostMetadata.h
//    documents, so they are directly comparable and summable.
//  - This runs before any axis is bound to a physical factor, so kernel-body
//    ops are still at their original (global, unsharded) tensor shapes:
//    costOp's flops/bytes are an upper-bound, mesh-wide estimate rather than
//    the true per-device cost the same helper computes post-lowering.
//
// Walks the same distributed.argument_shardings/output_shardings metadata
// writeOpAxisTagsJson does (ClusterDistributedKernels stamps these before
// search starts, so one walk over the un-lowered module covers every
// candidate), but resolves indices to the logical axis's own SSA value
// instead of a logging id.
static llvm::DenseMap<Value, double>
estimateAxisImportance(ModuleOp moduleOp, const DeviceCostParams &device,
                       double avgBandwidth) {
  llvm::DenseMap<Value, double> importance;
  llvm::DenseMap<Operation *, llvm::SmallVector<Value>> kernelAxisCache;

  moduleOp.walk([&](Operation *op) {
    auto argShardings = op->getAttrOfType<IndexedTensorShardingPerValueAttr>(
        "distributed.argument_shardings");
    auto outShardings = op->getAttrOfType<IndexedTensorShardingPerValueAttr>(
        "distributed.output_shardings");
    if (!argShardings && !outShardings)
      return;

    auto kernelOp = op->getParentOfType<DistributedKernelOp>();
    assert(kernelOp && "distributed.argument_shardings/output_shardings only "
                       "ever appears on a DistributedKernelOp body member");
    Operation *kernelOpPtr = kernelOp.getOperation();
    auto cacheIt = kernelAxisCache.find(kernelOpPtr);
    if (cacheIt == kernelAxisCache.end())
      cacheIt = kernelAxisCache
                    .try_emplace(kernelOpPtr,
                                 resolvePartitioningAxesToAxisValues(kernelOp))
                    .first;
    llvm::ArrayRef<Value> axisIndexToValue = cacheIt->second;

    // Adds each axis a value's sharding touches (its dim or unreduced
    // indices) to `touchedByOp`, and separately charges that value's whole
    // global byte size, converted to a communication-time estimate, to each
    // such axis.
    llvm::SmallPtrSet<Value, 4> touchedByOp;
    auto chargeValue = [&](IndexedTensorShardingAttr sharding, Value value) {
      llvm::SmallPtrSet<Value, 4> touchedByValue;
      auto noteAxis = [&](int64_t idx) {
        Value axis = axisIndexToValue[idx];
        if (axis) {
          touchedByOp.insert(axis);
          touchedByValue.insert(axis);
        }
      };
      for (DenseI64ArrayAttr dimAxes : sharding.getDimPartitioningAxes())
        for (int64_t idx : dimAxes.asArrayRef())
          noteAxis(idx);
      for (int64_t idx : sharding.getUnreducedAxes().asArrayRef())
        noteAxis(idx);
      if (touchedByValue.empty())
        return;
      std::optional<double> bytes = staticTensorBytes(value.getType());
      if (!bytes)
        return;
      double commTime = *bytes / avgBandwidth;
      for (Value axis : touchedByValue)
        importance[axis] += commTime;
    };
    if (argShardings)
      for (auto [i, sharding] : llvm::enumerate(argShardings.getShardings()))
        chargeValue(sharding, op->getOperand(i));
    if (outShardings)
      for (auto [i, sharding] : llvm::enumerate(outShardings.getShardings()))
        chargeValue(sharding, op->getResult(i));

    if (std::optional<OpCost> cost = costOp(op)) {
      double computeTime = cost->time(device);
      for (Value axis : touchedByOp)
        importance[axis] += computeTime;
    }
  });
  return importance;
}

struct DistributedSearchStrategiesPass
    : public impl::DistributedSearchStrategiesPassBase<
          DistributedSearchStrategiesPass> {
  using DistributedSearchStrategiesPassBase::
      DistributedSearchStrategiesPassBase;

  void runOnOperation() override {
    ModuleOp moduleOp = getOperation();
    mlir::OpBuilder builder(moduleOp.getContext());
    builder.clearInsertionPoint();

    // Walks the original module before any candidate is cloned from it. The
    // op-to-logical-axis correspondence these files record is the same for
    // every candidate, so it is written once here.
    //
    // Assumes kernel-body ops still carry the distributed.argument_shardings/
    // output_shardings that the shardy-to-distributed pipeline stamped; those
    // are stripped only per candidate, inside the lowering pipeline.
    // writeOpAxisTagsJson reads the logging_id that writeLogicalAxesJson
    // stamps, so the two must run in this order.
    if (auto loggingRoot =
            moduleOp->getAttrOfType<StringAttr>("distributed.logging_root")) {
      if (failed(writeLogicalAxesJson(moduleOp, loggingRoot.getValue())))
        return signalPassFailure();
      if (failed(writeOpAxisTagsJson(moduleOp, loggingRoot.getValue())))
        return signalPassFailure();
    }

    auto overlap = LogicalAxisOverlap(moduleOp);

    auto logicalAxes = findAllLogicalAxes(moduleOp);
    FailureOr<llvm::SmallVector<SharedOpRef<AxisFactorOp>>> foundPhysicalAxes =
        findAllPhysicalAxes(moduleOp, builder, moduleOp.getLoc());
    if (failed(foundPhysicalAxes))
      return signalPassFailure();
    llvm::SmallVector<SharedOpRef<AxisFactorOp>> physicalAxes =
        std::move(*foundPhysicalAxes);

    // Orders axes by estimateAxisImportance so the fixed per-generation
    // decision sequence spends beam search's pruning budget on the axes most
    // worth deciding well first.
    PhysicalMeshOp physicalMesh = *findUniquePhysicalMesh(moduleOp);
    DeviceCostParams device = deviceCostParamsFromPhysicalMesh(physicalMesh);
    MeshCostParams mesh = meshCostParamsFromPhysicalMesh(physicalMesh);
    assert(!mesh.bandwidth.empty() &&
           "a physical mesh always declares at least one axis");
    double avgBandwidth =
        std::accumulate(mesh.bandwidth.begin(), mesh.bandwidth.end(), 0.0) /
        mesh.bandwidth.size();
    llvm::DenseMap<Value, double> axisImportance =
        estimateAxisImportance(moduleOp, device, avgBandwidth);
    llvm::stable_sort(logicalAxes, [&](Value a, Value b) {
      return axisImportance.lookup(a) > axisImportance.lookup(b);
    });
    auto axes =
        std::make_shared<const LogicalAxisOrder>(std::move(logicalAxes));
    auto decisions = AxisMappingReplayTree::makeRoot();

    auto initialNode = std::make_shared<StrategySearchNode>(axes, decisions);
    initialNode->setupNextAxis(overlap, physicalAxes, builder);

    // A beam-specific stderr debug aid: it describes progress in terms of
    // synchronized generations, which only beam search has. For a durable,
    // cross-strategy progress signal (also covering random/mcts/twostage),
    // see each candidate's scored_sequence/scored_at_ms in its info.json
    // (see StrategyScorer::score / writeCandidateLog).
    std::function<void(llvm::ArrayRef<std::shared_ptr<StrategySearchNode>>)>
        progressLogger;
    if (logProgress) {
      std::size_t totalAxes = axes->size();
      progressLogger =
          [totalAxes](
              llvm::ArrayRef<std::shared_ptr<StrategySearchNode>> generation) {
            std::size_t shallowest = generation.front()->getAxisIndex();
            std::size_t deepest = shallowest;
            for (const auto &node : generation) {
              shallowest = std::min(shallowest, node->getAxisIndex());
              deepest = std::max(deepest, node->getAxisIndex());
            }
            llvm::errs() << "distributed-search-strategies: beam turnover ("
                         << generation.size() << " candidate(s)), axis depth "
                         << shallowest << "-" << deepest << " of " << totalAxes
                         << "\n";
          };
    }
    BeamSearchBreadthFirstQueue<StrategySearchNode> queue(beamSize,
                                                          progressLogger);
    queue.push(initialNode);
    if (maxDecisionExtent < 2) {
      moduleOp.emitError() << "distributed-search-strategies: "
                              "max-decision-extent must be >= 2, got "
                           << static_cast<int>(maxDecisionExtent);
      return signalPassFailure();
    }
    if (positions != "top" && positions != "all") {
      moduleOp.emitError() << "distributed-search-strategies: unknown "
                              "positions '"
                           << positions << "' (known: top, all)";
      return signalPassFailure();
    }
    PositionMode positionMode =
        positions == "all" ? PositionMode::All : PositionMode::Top;
    std::unique_ptr<PositionPrior> prior = makePositionPrior(positionPrior);
    if (!prior) {
      moduleOp.emitError() << "distributed-search-strategies: unknown "
                              "position-prior '"
                           << positionPrior << "' (known: uniform)";
      return signalPassFailure();
    }
    if (positionMode == PositionMode::All) {
      SymbolContext context{overlap, physicalAxes, builder, moduleOp.getLoc(),
                            maxDecisionExtent};
      initialNode->settle(context);
    }
    StrategyExplorer explorer(overlap, builder, physicalAxes, moduleOp.getLoc(),
                              maxDecisionExtent, positionMode, *prior,
                              logProgress);
    StrategyInOrderCompleter completer(overlap, builder, physicalAxes,
                                       moduleOp.getLoc(), maxDecisionExtent,
                                       positionMode);
    bool sawBadCandidate = false;

    size_t partsToCheck = 0;
    if (checkParts == "all") {
      partsToCheck = std::numeric_limits<size_t>::max();
    } else if (!checkParts.empty() &&
               llvm::StringRef(checkParts).getAsInteger(10, partsToCheck)) {
      moduleOp.emitError() << "distributed-search-strategies: check-parts "
                              "must be empty, 'all' or a count, got '"
                           << checkParts << "'";
      return signalPassFailure();
    }
    std::optional<UnitPlans> unitPlansSource = parseUnitPlans(unitPlans);
    if (!unitPlansSource) {
      moduleOp.emitError() << "distributed-search-strategies: unknown "
                              "unit-plans '"
                           << unitPlans << "' (known: fixed, explored)";
      return signalPassFailure();
    }
    // Fails once, before any candidate is priced, on an unknown device target
    // or a call cycle.
    FailureOr<PreparedProgram> program = PreparedProgram::build(moduleOp);
    if (failed(program))
      return signalPassFailure();
    LeafPartsContext partsContext(std::move(*program), partsToCheck,
                                  dumpKernelModulesTo, *unitPlansSource,
                                  checkUnitPrices);

    StrategyScorer scorer(moduleOp, dumpCandidates, disableVerifier, unitPlans,
                          failOnBadCandidate, sawBadCandidate, queue, completer,
                          partsContext);

    if (uctBackup != "mean" && uctBackup != "max") {
      moduleOp.emitError() << "distributed-search-strategies: unknown "
                              "uct-backup '"
                           << uctBackup << "' (known: mean, max)";
      return signalPassFailure();
    }
    if (mctsGreedyCompleteAfter < kGreedyCompleteAfterDisabled) {
      moduleOp.emitError()
          << "distributed-search-strategies: mcts-greedy-complete-after must "
             "be -1 (fully random rollouts) or >= 0 (random steps before "
             "greedy completion), got "
          << static_cast<int>(mctsGreedyCompleteAfter);
      return signalPassFailure();
    }
    if (mctsGreedyCompleteAfter != kGreedyCompleteAfterDisabled &&
        searchStrategy != "mcts") {
      moduleOp.emitWarning()
          << "distributed-search-strategies: mcts-greedy-complete-after only "
             "applies to search-strategy=mcts and is ignored for '"
          << searchStrategy << "'";
    }
    if (beamSize.hasValue() && searchStrategy != "beam") {
      moduleOp.emitWarning()
          << "distributed-search-strategies: beam-size only applies to "
             "search-strategy=beam and is ignored for '"
          << searchStrategy << "'";
    }
    if (positionPrior.hasValue() && positionMode == PositionMode::Top) {
      moduleOp.emitWarning()
          << "distributed-search-strategies: position-prior only applies to "
             "positions=all and is ignored for 'top'";
    }
    if (positionMode == PositionMode::All &&
        (searchStrategy == "twostage" || surrogatePrior > 0)) {
      moduleOp.emitWarning()
          << "distributed-search-strategies: the surrogate keys decisions by "
             "axis and option index, which positions=all does not keep "
             "stable, so its fit is unreliable";
    }
    if (surrogateTarget != "log" && surrogateTarget != "linear") {
      moduleOp.emitError() << "distributed-search-strategies: unknown "
                              "surrogate-target '"
                           << surrogateTarget << "' (known: log, linear)";
      return signalPassFailure();
    }

    // `queue` is built here regardless of which strategy runs:
    //  - StrategyScorer::score() sets `sawBadCandidate` and calls
    //    queue.abort() together on a failed candidate under
    //    fail-on-bad-candidate (see StrategyScorer::score).
    //  - Only the beam strategy actually pushes/pops `queue`, but every
    //    strategy still needs a queue to construct the shared `scorer` below,
    //    and passing it through unused keeps StrategyScorer's abort handling
    //    one code path instead of one per strategy.
    BeamSearchDriver<StrategySearchNode> driver(queue, scorer, explorer);

    // A real search-tree branch (makeChild) rather than scoring's discarded
    // clone(): the completed plan is itself scored and logged, with the node
    // where completion began as its parent. Scoring's own completion of the
    // finalized result is then a no-op.
    std::function<std::shared_ptr<StrategySearchNode>(
        const std::shared_ptr<StrategySearchNode> &)>
        greedyCompleter = [&](const std::shared_ptr<StrategySearchNode> &n) {
          auto completed = n->makeChild();
          completer.complete(*completed);
          return completed;
        };
    // One row per strategy. A new strategy is a runner and a row here.
    using Runner = std::function<std::shared_ptr<StrategySearchNode>()>;
    const bool &stop = sawBadCandidate;
    const std::pair<llvm::StringRef, Runner> strategies[] = {
        {"beam",
         [&] {
           // A root that is already finalized is never expanded, so it is
           // scored here.
           if (initialNode->finalized())
             initialNode->score = scorer.score(initialNode);
           driver.run();
           return driver.getBest();
         }},
        {"random",
         [&] {
           return runRandom(initialNode, explorer, scorer, searchSamples,
                            searchSeed, stop);
         }},
        {"mcts",
         [&] {
           return runMcts(initialNode, explorer, scorer, searchSamples,
                          searchSeed, uctC, uctBackup == "max", surrogatePrior,
                          surrogateTrain, surrogateTarget != "linear",
                          mctsGreedyCompleteAfter, greedyCompleter, stop);
         }},
        {"twostage",
         [&] {
           unsigned train = std::min<unsigned>(surrogateTrain, searchSamples);
           unsigned k = searchSamples - train;
           unsigned pool = surrogatePool ? surrogatePool : k * 10;
           // Ranking fewer candidates than are evaluated would leave part of
           // the budget unspent, which makes a matched-budget comparison a
           // lie.
           if (pool < k) {
             moduleOp.emitWarning()
                 << "distributed-search-strategies: surrogate-pool " << pool
                 << " is below the " << k
                 << " candidates to evaluate; raising it to " << k;
             pool = k;
           }
           return runTwoStage(initialNode, explorer, scorer, searchSamples,
                              searchSeed, train, pool,
                              surrogateTarget != "linear", surrogateDump, stop);
         }},
    };
    const auto *strategy = llvm::find_if(
        strategies, [&](const auto &s) { return s.first == searchStrategy; });
    if (strategy == std::end(strategies)) {
      moduleOp.emitError() << "distributed-search-strategies: unknown "
                              "search-strategy '"
                           << searchStrategy
                           << "' (known: beam, random, mcts, twostage)";
      return signalPassFailure();
    }
    std::shared_ptr<StrategySearchNode> best = strategy->second();

    if (sawBadCandidate) {
      signalPassFailure();
      return;
    }

    if (*unitPlansSource == UnitPlans::Explored) {
      UnitExploreStats stats = partsContext.query.getUnitExploreStats();
      mlir::emitRemark(moduleOp.getLoc())
          << "distributed-search-strategies: explored units: "
          << stats.keysExplored << " explore keys created, " << stats.lookups
          << " lookups served, " << stats.answeredFromUnitCache
          << " answered from the unit cache";
    }

    if (logProgress)
      llvm::errs() << "distributed-search-strategies: scored "
                   << scorer.getNumScored() << " candidates\n";

    // Reached with failures only when fail-on-bad-candidate is off, where a
    // failing candidate scores -infinity; report the count once so a search
    // that hits failures everywhere does not silently degrade.
    if (scorer.getNumFailed() > 0)
      moduleOp.emitRemark()
          << "distributed-search-strategies: " << scorer.getNumFailed()
          << " of " << scorer.getNumScored()
          << " scored candidates failed (a part that can't be priced)";

    // `driver.getFinalized()` is populated only by the beam strategy, via
    // BeamSearchDriver::run(); other strategies leave it empty and track
    // their winner through `best` instead. The finalized-candidate reporting
    // below (Main/info.json, dump-finalized) is therefore beam-specific.
    if (auto loggingRoot =
            moduleOp->getAttrOfType<StringAttr>("distributed.logging_root"))
      if (failed(writeMainInfoJson(moduleOp, loggingRoot.getValue(),
                                   axes->size(), scorer, best,
                                   driver.getFinalized())))
        return signalPassFailure();

    // Only dumped once the search is complete, so finalized candidates aren't
    // interleaved with the in-progress ones dumpCandidates prints during the
    // search itself. They are lowered here, as the scorer doesn't lower them.
    if (dumpFinalized) {
      for (const auto &node : driver.getFinalized()) {
        bool pipelineOk;
        OwningOpRef<ModuleOp> clonedModule = cloneAndApplyDecisions(
            moduleOp, node, disableVerifier, unitPlans, pipelineOk);
        LeafPricing pricing = scorer.priceNode(node);
        dumpSearchModule("Finalized search candidate", *clonedModule,
                         pipelineOk && std::isfinite(node->score),
                         node->getUid(), node->getParentUid(), node->score,
                         describePricing(pricing));
      }
    }

    // As with dumpFinalized above, `best` is lowered here for the dump.
    if (dumpBest) {
      if (best) {
        bool pipelineOk;
        OwningOpRef<ModuleOp> clonedModule = cloneAndApplyDecisions(
            moduleOp, best, disableVerifier, unitPlans, pipelineOk);
        LeafPricing pricing = scorer.priceNode(best);
        dumpSearchModule("Best search candidate", *clonedModule,
                         pipelineOk && std::isfinite(best->score),
                         best->getUid(), best->getParentUid(), best->score,
                         describePricing(pricing));
      } else {
        llvm::errs() << "// Best search candidate: none found (no finalized "
                        "candidates)\n";
      }
    }

    // With fail-on-bad-candidate off, a failed finalized candidate still
    // scores -infinity (see StrategyScorer::score) rather than being dropped,
    // so it can still win when nothing else finalizes; treat that the same as
    // no candidate at all rather than committing known-bad decisions.
    if (!best || best->score == -std::numeric_limits<double>::infinity()) {
      mlir::emitError(moduleOp.getLoc())
          << "distributed-search-strategies: no viable candidate found "
             "(every explored candidate failed)";
      return signalPassFailure();
    }

    // Everything above only explored decisions against disposable clones;
    // bind the winning decisions onto the real module now, in place, so no
    // LogicalMeshAxisType this pass owns survives into later pipeline stages.
    OpPassManager applyPm(ModuleOp::getOperationName());
    applyPm.addPass(ApplyPartialDecisions::createInPlace(best));
    if (failed(runPipeline(applyPm, moduleOp)))
      return signalPassFailure();
    // The winner's own lowering writes its IR checkpoints under its uid; the
    // other candidates were never lowered.
    if (moduleOp->hasAttr("distributed.logging_root"))
      moduleOp->setAttr("distributed.logging_candidate_uid",
                        builder.getI64IntegerAttr(best->getUid()));
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
