#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "mlir/Analysis/TopologicalSortUtils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/Transforms/RegionUtils.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/raw_ostream.h"

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/MainFunctionAnalysis.h"
#include "src/enzyme_ad/jax/Passes/Distributed/PartialOrder.h"
#include "src/enzyme_ad/jax/Passes/Distributed/SectionSchedule.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ShardyLogicalAxisAnalysis.h"

#include <algorithm>
#include <cctype>
#include <optional>
#include <string>
#include <utility>

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_CLUSTERDISTRIBUTEDKERNELSPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

// Where the kernels end up once formed (the kernel-order option).
enum class KernelOrder {
  // MLIR's topological sort of each call segment (see
  // clusterOpsIntoKernels), with each kernel appended at the end of its
  // segment. Its repeated sweeps tend to group the kernels by communication
  // depth.
  Waves,
  // Each kernel created at its first member's position, then the block
  // reordered by the section list schedule, which keeps that order wherever
  // dependencies allow.
  Source,
};

// Whether `op` is a term whose base case communicates, i.e. has a
// CustomTerminal axis, or a program op whose base case communicates over its
// terminal factors (hasTerminalFactors). The base case emits the collectives
// itself, which the per-device lowering only does for a term kernel
// (isTermKernel), so the op must be clustered without neighbours.
static bool isCommunicatingTerm(Operation *op) {
  if (!isa<TermOp>(op))
    return hasTerminalFactors(op);
  std::optional<GrammarDescription> description = recognizeRegistered(op);
  assert(description && "a term's verifier checks that its kind is registered");
  return llvm::any_of(
      description->signature.axes, [](const AxisSignature &signature) {
        return signature.getKind() == AxisSignature::Kind::CustomTerminal;
      });
}

// Whether `op` may leave partial results: its lowering-only entry builds
// partials (createsPartials) and its sharding rule has a reduction factor.
//
// Such an op often reads a whole tensor (for example a stack of weights) on the
// same logical axes as unrelated ops reading it too. Clustered into one kernel
// with it, those ops would run where it runs, and their results would stay held
// there until their own readers.
static bool createsPartialResults(Operation *op) {
  const GrammarKindEntry *entry =
      getGrammarRegistry(op->getContext()).lookupLoweringOnlyEntry(op);
  if (!entry || !entry->createsPartials)
    return false;
  sdy::OpShardingRuleAttr rule = getOrSynthesizeOpShardingRule(op).rule;
  assert(rule && "an op with a lowering-only entry has a sharding rule");
  return !rule.getReductionFactors().empty();
}

static void
dumpLogicalAxesForMainBlock(Block *mainBlock,
                            ShardyLogicalAxisAnalysis &axisAnalysis) {
  llvm::errs() << "[ClusterDistributedKernels] logical axes for main block\n";
  for (BlockArgument arg : mainBlock->getArguments()) {
    auto partitioningAxes = axisAnalysis.getTensorPartitionDims(arg);
    llvm::errs() << "  arg: " << arg << "\n";
    llvm::errs() << "    partitioning axes: ";
    for (const auto &axis : *partitioningAxes) {
      llvm::errs() << "[";
      for (const auto &symbol : axis) {
        llvm::errs() << "a" << symbol.getId() << ":" << symbol.getExtent()
                     << " ";
      }
      llvm::errs() << "] ";
    }
    llvm::errs() << "\n";
  }
  for (Operation &op : mainBlock->getOperations()) {
    auto partitioningAxes = axisAnalysis.getPartitioningAxes(&op);

    llvm::errs() << "  op: " << op << "\n";
    llvm::errs() << "    partitioning axes: ";
    for (const auto &axis : partitioningAxes) {
      llvm::errs() << "[";
      for (const auto &symbol : axis) {
        llvm::errs() << "a" << symbol.getId() << ":" << symbol.getExtent()
                     << " ";
      }
      llvm::errs() << "] ";
    }
    llvm::errs() << "\n";
  }
}

using TensorPartitioningAxes =
    ShardyLogicalAxisAnalysis::SymbolsPerPartitioningAxis;

static Type getLocalTypeForValue(
    Value value,
    llvm::ArrayRef<llvm::SmallVector<axis::AxisSymbol>> partitioningAxes) {
  auto rankedType = dyn_cast<RankedTensorType>(value.getType());
  if (!rankedType) {
    return value.getType();
  }
  return getLocalTensorType(rankedType, partitioningAxes);
}

// Determines whether `value` is already at the distributed dialect's LOCAL
// (per-device shard) scope as opposed to GLOBAL (full-tensor) scope, by
// walking back through scope-preserving ops. A value's own tensor shape
// doesn't say: AnchorPartitioningOp is scope-agnostic (its AllTypesMatch
// input and output have one type, whichever scope that is), so the scope is
// established by the nearest real boundary upstream: a Cast op, a
// collective's Await (always local, see this file's
// DistributedCollectiveOp/DistributedAwait usage), or a DistributedKernelOp's
// or DistributedCallOp's own operand or result (always local). Anything else
// (a plain compute op's result, a function block argument) is GLOBAL by
// default, matching this dialect's baseline assumption that ordinary tensor
// values are full-tensor until something explicitly shards them.
static bool isLocallyScopedValue(Value value) {
  for (int step = 0; step < 8; ++step) {
    Operation *producer = value.getDefiningOp();
    if (!producer) {
      return false;
    }
    if (isa<DistributedCastGlobalToLocalOp>(producer)) {
      return true;
    }
    if (isa<DistributedCastLocalToGlobalOp>(producer)) {
      return false;
    }
    if (isa<DistributedAwait, DistributedKernelOp, DistributedCallOp>(
            producer)) {
      return true;
    }
    if (auto anchor = dyn_cast<AnchorPartitioningOp>(producer)) {
      value = anchor.getInput();
      continue;
    }
    return false;
  }
  return false;
}

static IndexedTensorShardingAttr buildDefaultShardingForType(MLIRContext *ctx,
                                                             Type type) {
  auto emptyAxes = DenseI64ArrayAttr::get(ctx, llvm::ArrayRef<int64_t>{});
  SmallVector<DenseI64ArrayAttr> dimPartitioningAxes;
  if (auto rankedType = dyn_cast<RankedTensorType>(type)) {
    dimPartitioningAxes.reserve(rankedType.getRank());
    for (int64_t i = 0; i < rankedType.getRank(); ++i) {
      dimPartitioningAxes.push_back(emptyAxes);
    }
  }
  return IndexedTensorShardingAttr::get(ctx, dimPartitioningAxes, emptyAxes);
}

// A group of ops that will run as one kernel, tracked while clustering.
struct ColorState {
  int64_t id;
  llvm::SmallVector<Operation *> members;
  llvm::DenseSet<Operation *> externalProducers;
  llvm::DenseSet<Operation *> externalConsumers;
};

// Decides whether adding a candidate to the color being formed would make two
// kernels depend on each other, counting every color finished so far as a
// single node.
//
// The op-level partial order alone cannot rule this out. Two ops with no
// dependence between them can each be linked to a third color: A -> X in one
// kernel and Y -> B in another are both fine op by op, but if A and B share a
// kernel, and X and Y share another, the kernels feed each other. So a
// candidate is rejected when one of its producers outside the color already
// depends on a member, or one of its consumers outside the color feeds one.
//
// A check walks the block's dataflow graph upstream from the candidate's
// producers and downstream from its readers. The walks of one direction share
// their visited ops, so a check is O(N + E) in the block's ops and use edges,
// and one check runs per candidate that passes the cheaper boundary test.
//
// Assumes the block's ops and their use edges do not change while the check is
// in use.
class KernelCycleCheck {
public:
  explicit KernelCycleCheck(Block *block) {
    // Index the ops by block position and record each op's distinct producers
    // and readers once, counting reads from nested ops as blockValuesReadBy
    // and blockReadersOf do.
    for (Operation &op : block->getOperations()) {
      positionOf[&op] = opAt.size();
      opAt.push_back(&op);
    }
    producers.resize(opAt.size());
    readers.resize(opAt.size());
    for (auto [position, op] : llvm::enumerate(opAt)) {
      for (Value value : blockValuesReadBy(op, *block)) {
        if (Operation *producer = value.getDefiningOp()) {
          producers[position].push_back(positionOf.at(producer));
        }
      }
      for (Operation *reader : blockReadersOf(op, *block)) {
        readers[position].push_back(positionOf.at(reader));
      }
      sortAndDeduplicate(producers[position]);
      sortAndDeduplicate(readers[position]);
    }
    visitedEpoch.assign(opAt.size(), 0);
  }

  bool
  wouldCloseKernelCycle(Operation *candidate, const ColorState &color,
                        const llvm::DenseMap<Operation *, int64_t> &opToColor,
                        llvm::ArrayRef<ColorState> colors) {
    unsigned candidatePosition = positionOf.at(candidate);
    return anyReachesColor(producers[candidatePosition], color.id,
                           /*upstream=*/true, opToColor, colors) ||
           anyReachesColor(readers[candidatePosition], color.id,
                           /*upstream=*/false, opToColor, colors);
  }

private:
  static void sortAndDeduplicate(llvm::SmallVectorImpl<unsigned> &positions) {
    llvm::sort(positions);
    positions.erase(llvm::unique(positions), positions.end());
  }

  // Whether walking from any op of `starts` outside color `colorId`, along
  // producers (`upstream`) or along readers, reaches an op of that color.
  // Every finished color in `colors` is walked as one node, since its members
  // run in one kernel: reaching any member reaches all of them.
  //
  // The walks from all of `starts` share one epoch: an op an earlier walk
  // visited without reaching the color cannot reach it from a later start
  // either, since neither the graph nor the colors change in between.
  bool anyReachesColor(llvm::ArrayRef<unsigned> starts, int64_t colorId,
                       bool upstream,
                       const llvm::DenseMap<Operation *, int64_t> &opToColor,
                       llvm::ArrayRef<ColorState> colors) {
    ++epoch;
    expandedEpoch.resize(colors.size(), 0);
    for (unsigned start : starts) {
      auto startColor = opToColor.find(opAt[start]);
      if (startColor != opToColor.end() && startColor->second == colorId) {
        continue;
      }
      worklist.assign({start});
      while (!worklist.empty()) {
        unsigned position = worklist.pop_back_val();
        if (visitedEpoch[position] == epoch) {
          continue;
        }
        visitedEpoch[position] = epoch;
        if (auto it = opToColor.find(opAt[position]); it != opToColor.end()) {
          if (it->second == colorId) {
            return true;
          }
          if (it->second < static_cast<int64_t>(colors.size()) &&
              expandedEpoch[it->second] != epoch) {
            expandedEpoch[it->second] = epoch;
            for (Operation *member : colors[it->second].members) {
              worklist.push_back(positionOf.at(member));
            }
          }
        }
        llvm::append_range(worklist,
                           upstream ? producers[position] : readers[position]);
      }
    }
    return false;
  }

  llvm::DenseMap<Operation *, unsigned> positionOf;
  llvm::SmallVector<Operation *> opAt;
  llvm::SmallVector<llvm::SmallVector<unsigned, 2>> producers;
  llvm::SmallVector<llvm::SmallVector<unsigned, 2>> readers;
  // Per-walk stamps: the epoch of the last walk that visited each op or
  // expanded each color. Comparing against the current epoch avoids
  // allocating or clearing a visited set per walk.
  llvm::SmallVector<uint64_t> visitedEpoch;
  llvm::SmallVector<uint64_t> expandedEpoch;
  uint64_t epoch = 0;
  // Scratch worklist, reused across walks.
  llvm::SmallVector<unsigned> worklist;
};

struct ClusterDistributedKernelsPass
    : public impl::ClusterDistributedKernelsPassBase<
          ClusterDistributedKernelsPass> {
  using ClusterDistributedKernelsPassBase::ClusterDistributedKernelsPassBase;
  using TV_AxisFactor = mlir::TypedValue<mlir::enzyme::axis::AxisFactorType>;
  using TV_FactorGroup = mlir::TypedValue<mlir::enzyme::axis::FactorGroupType>;

  llvm::DenseMap<axis::AxisSymbol, TV_AxisFactor> symbolToLogicalAxis;
  ShardyLogicalAxisAnalysis axisAnalysis;

  // optional just so we can have a default constructor. We will set this in
  // runOnOperation.
  std::optional<OpBuilder> axis_builder;
  std::optional<mlir::Location> axis_loc;

  ClusterDistributedKernelsPass() = default;

  TV_AxisFactor getOrCreateLogicalAxisForSymbol(axis::AxisSymbol symbol) {
    return getOrCreateLogicalAxisFactor(symbol, axisAnalysis, *axis_builder,
                                        *axis_loc, symbolToLogicalAxis);
  }

  llvm::SmallVector<TV_AxisFactor>
  getLogicalAxesForSymbols(llvm::ArrayRef<axis::AxisSymbol> symbols) {
    llvm::SmallVector<TV_AxisFactor> logical_axes;
    logical_axes.reserve(symbols.size());
    for (const auto &symbol : symbols) {
      logical_axes.push_back(getOrCreateLogicalAxisForSymbol(symbol));
    }
    return logical_axes;
  }

  // Builds one positional factor group per tensor dimension for a real
  // global/local Cast op. Each group preserves the logical-axis provenance
  // of that dimension (mirrors MaterializeDistributedCollectives.cpp's
  // helper of the same name).
  SmallVector<Value> getTensorPartitioningAxisGroups(
      llvm::ArrayRef<llvm::SmallVector<axis::AxisSymbol>> partitioningAxes) {
    SmallVector<Value> partitioningAxisGroups;
    partitioningAxisGroups.reserve(partitioningAxes.size());
    for (const auto &dimensionAxes : partitioningAxes) {
      auto factors = getLogicalAxesForSymbols(dimensionAxes);
      partitioningAxisGroups.push_back(
          axis::viewFactorsAsProduct(factors, *axis_builder, *axis_loc));
    }
    return partitioningAxisGroups;
  }

  IndexedTensorShardingAttr buildIndexedShardingAttr(
      RankedTensorType tensorType,
      const ShardyLogicalAxisAnalysis::TensorAxesToPartitionAxes
          &partitioningDims,
      llvm::DenseMap<Value, int64_t> &factorToPartitioningAxisIdx) {
    auto *ctx = &getContext();
    SmallVector<DenseI64ArrayAttr> dimPartitioningAxes;
    dimPartitioningAxes.reserve(tensorType.getRank());

    for (int64_t dimIdx = 0; dimIdx < tensorType.getRank(); ++dimIdx) {
      SmallVector<int64_t> partitioningAxisIndices;
      if (dimIdx < static_cast<int64_t>(partitioningDims.size())) {
        for (axis::AxisSymbol symbol : partitioningDims[dimIdx]) {
          // Slots are keyed by the logical axis factor, not the symbol: two
          // symbols can resolve to one factor, and a factor must be
          // reachable from a single slot.
          auto [it, inserted] = factorToPartitioningAxisIdx.try_emplace(
              getOrCreateLogicalAxisForSymbol(symbol),
              factorToPartitioningAxisIdx.size());
          (void)inserted;
          partitioningAxisIndices.push_back(it->second);
        }
      }
      dimPartitioningAxes.push_back(
          DenseI64ArrayAttr::get(ctx, partitioningAxisIndices));
    }

    return IndexedTensorShardingAttr::get(
        ctx, dimPartitioningAxes,
        DenseI64ArrayAttr::get(ctx, llvm::ArrayRef<int64_t>{}));
  }

  // The pairs of a kernel's slots that may not share a physical mesh factor,
  // as the distributed.slot_conflicts attribute, for the kernel of a
  // derivation unit's operator, an optimization barrier, or a program op whose
  // base case communicates over its terminal factors together with its glue.
  // A slot is an entry of the kernel's partitioning axes, indexed by
  // `slotOfFactor`. Two slots conflict when
  // - they are on one tensor of `tensorShardings` (the kernel's boundary and
  //   its members' operands and results, device-local slots included), since
  //   a tensor's axes sit on distinct mesh factors; or
  // - `unit` is a derivation unit's operator and its chosen string overlaps
  //   their classes. Only the string says which classes of different tensors
  //   conflict, so no all-pairs default applies to a unit.
  // Only the tensor rule relates the slots of the other two:
  // - a barrier passes each operand to its result unchanged;
  // - the base case of a communicating program op (a gather's or scatter's)
  //   lowers any assignment whose tensors hold distinct mesh digits, emitting
  //   whatever collectives it needs, so two axes that no tensor carries
  //   together, such as a gather's table rows and its edges, may share a
  //   digit.
  // A unit's peeled axis has no class, so it conflicts only through the tensor
  // rule too.
  ArrayAttr
  buildSlotConflicts(Operation *unit,
                     llvm::ArrayRef<IndexedTensorShardingAttr> tensorShardings,
                     const llvm::DenseMap<Value, int64_t> &slotOfFactor) {
    SmallVector<std::pair<int64_t, int64_t>> conflicts;
    auto addConflict = [&](int64_t first, int64_t second) {
      if (first != second)
        conflicts.push_back({std::min(first, second), std::max(first, second)});
    };

    for (IndexedTensorShardingAttr sharding : tensorShardings) {
      SmallVector<int64_t> tensorSlots;
      for (DenseI64ArrayAttr dimension : sharding.getDimPartitioningAxes())
        llvm::append_range(tensorSlots, dimension.asArrayRef());
      for (int64_t first : tensorSlots)
        for (int64_t second : tensorSlots)
          addConflict(first, second);
    }

    if (unit) {
      std::optional<ShardyLogicalAxisAnalysis::ChosenStringClasses> classes =
          axisAnalysis.getChosenStringClasses(unit);
      assert(classes && "a derivation unit's member has a chosen string");
      auto slotsOfClass = [&](unsigned stringClass) {
        SmallVector<int64_t> slots;
        for (axis::AxisSymbol root : classes->classSymbols[stringClass]) {
          auto it = slotOfFactor.find(getOrCreateLogicalAxisForSymbol(root));
          assert(it != slotOfFactor.end() &&
                 "every symbol of a class is on one of the unit's tensors");
          slots.push_back(it->second);
        }
        return slots;
      };
      for (auto [firstClass, secondClass] : classes->overlaps)
        for (int64_t first : slotsOfClass(firstClass))
          for (int64_t second : slotsOfClass(secondClass))
            addConflict(first, second);
    }

    llvm::sort(conflicts);
    conflicts.erase(llvm::unique(conflicts), conflicts.end());
    SmallVector<Attribute> pairs;
    for (auto [first, second] : conflicts)
      pairs.push_back(DenseI64ArrayAttr::get(&getContext(),
                                             ArrayRef<int64_t>{first, second}));
    return ArrayAttr::get(&getContext(), pairs);
  }

  LogicalResult clusterOpsIntoKernels(Block *mainBlock,
                                      PartialOrder<Operation *> &order,
                                      ShardyLogicalAxisAnalysis &axisAnalysis,
                                      KernelOrder kernelOrderKind) {
    // Partition compute operations into groups that can be outlined into
    // distributed.kernel regions without changing dataflow ordering.
    //
    // Preconditions:
    // - Layout/reduction collectives have already been materialized.
    // - IR may still contain unrealized conversion casts between global and
    //   local tensor views.
    //
    // Clustering model:
    // - Only clusterable compute ops participate. Communication/control/meta
    //   ops stay outside kernels and act as boundaries.
    // - The calls split the block into call segments, numbered by the calls
    //   before them. Ops of different segments never share a kernel, even
    //   with no dataflow between them.
    // - Candidate ops are first bucketed by call segment and
    //   partitioning-axis basis (flattened, sorted unique AxisSymbol set).
    // - Three kinds of op get a bucket of their own:
    //   - an operator derived under derive-operators (its chosen string is
    //     not its base string), which becomes a singleton kernel marked with
    //     kDerivationUnitAttrName;
    //   - a stablehlo.optimization_barrier, which becomes a singleton kernel
    //     whose slots conflict only per tensor (see buildSlotConflicts);
    //   - otherwise, a term or program op whose base case communicates
    //     (isCommunicatingTerm), which shares its bucket only with its
    //     adjacent glue (claimTermGlue) and is left unmarked so that it is
    //     lowered as a term kernel. A program op's kernel lists slot
    //     conflicts per tensor only (see buildSlotConflicts).
    // - An op that may leave partial results (createsPartialResults) is
    //   bucketed apart from other ops with the same basis.
    // - Each bucket is processed in block order. A color starts from the first
    //   uncolored op, then repeatedly sweeps remaining bucket members.
    // - A candidate is accepted if it does not violate topology boundaries of
    //   the color: it must not be before any external producer boundary and
    //   must not be after any external consumer boundary. It must also not
    //   make two kernels depend on each other (see KernelCycleCheck).
    // - After each accepted op, producer/consumer boundaries are recomputed
    //   from SSA use/def edges, counting those of nested ops. Sweeps continue
    //   until a fixed point is reached.
    //
    // After colors are finalized, one distributed.kernel is materialized per
    // color and the block is reordered as kernelOrderKind says.
    using PartitioningAxes =
        ShardyLogicalAxisAnalysis::SymbolsPerPartitioningAxis;

    // The call segment of each op. A program that calls one function per
    // layer slices each layer's weights from a stack just before its call.
    // The slices of one stack read one operand on the same axes, so without
    // the segment they would share a bucket, and with no dataflow between
    // them nothing would stop them from forming one kernel. That kernel would
    // have to run before the first call, holding every layer's slices (and
    // the collectives resharding them) through the whole program. Keeping
    // kernels within a segment keeps each layer's work next to its call.
    llvm::SmallVector<Operation *> calls;
    llvm::DenseMap<Operation *, unsigned> callSegmentOf;
    for (Operation &op : *mainBlock) {
      callSegmentOf[&op] = calls.size();
      if (isa<DistributedCallOp>(op))
        calls.push_back(&op);
    }

    // The derived operators, each of which becomes a unit kernel.
    llvm::SmallPtrSet<Operation *, 4> derivedUnits;
    // The optimization barriers. A barrier's operands are independent values
    // that the program only groups, such as a rematerialized layer's weights
    // and saved activations, and the axis analysis gives each result its
    // operand's axes. In a kernel without slot conflicts every pair of its
    // slots would conflict, so the axes of unrelated operands could never
    // share a mesh factor anywhere in the program. Each barrier is therefore
    // clustered alone and its kernel lists the pairs on one tensor only.
    llvm::SmallPtrSet<Operation *, 4> barriers;
    // The number of ops given a bucket of their own so far, which numbers
    // those buckets' keys.
    int64_t aloneBuckets = 0;
    // The bucket key of each communicating term and of the glue that joins it.
    llvm::DenseMap<Operation *, std::string> termBucketKeys;

    struct BucketState {
      llvm::SmallVector<Operation *> pending;
    };

    auto isClusterableOp = [](Operation *op) {
      // Keep communication and control/meta ops outside kernels.
      if (isa<DistributedCollectiveOp, DistributedAwait, DistributedYieldOp,
              DistributedCallOp, DistributedKernelOp,
              UnrealizedConversionCastOp, DistributedCastGlobalToLocalOp,
              DistributedCastLocalToGlobalOp, AnchorPartitioningOp>(op)) {
        return false;
      }

      // Axis dialect ops are sharding metadata plumbing, not computation.
      if (op->getName().getDialectNamespace() == "axis") {
        return false;
      }

      return true;
    };

    // build the string key for the map
    auto canonicalBasisKey = [&](const PartitioningAxes &axes) {
      llvm::SmallVector<std::pair<uint64_t, uint64_t>> symbols;
      for (const auto &axis : axes) {
        for (const axis::AxisSymbol &symbol : axis) {
          // Unshardable axes are device-local, so never need communication:
          // ops can share a kernel whatever their unshardable axes are.
          if (!axisAnalysis.isUnshardable(symbol)) {
            symbols.emplace_back(symbol.getId(), symbol.getExtent());
          }
        }
      }
      std::sort(symbols.begin(), symbols.end());
      symbols.erase(std::unique(symbols.begin(), symbols.end()), symbols.end());

      std::string key;
      llvm::raw_string_ostream os(key);
      for (auto [id, extent] : symbols) {
        os << id << ":" << extent << "|";
      }
      os.flush();
      return key;
    };

    // Gives the reshapes and transposes next to the communicating `term` its
    // bucket `key`, so that they share its kernel, which then still is a term
    // kernel (isTermKernel): it lowers as one unit, with the glue that can
    // fold into the term's runs emitted inside them. Glue joins when it has
    // the term's basis and call segment and lies on a chain that only the
    // term's kernel reads:
    // - on the producer side, glue whose one use is the term or joined glue;
    // - on the consumer side, glue whose operand is the term's or joined
    //   glue's result.
    // Producer glue with another user stays out, since its value would be
    // needed by two kernels. Consumer glue reads nothing else, so it adds no
    // producer to the kernel; the cycle check still rejects any that would
    // close a cycle through another kernel, leaving it a kernel of its own.
    auto claimTermGlue = [&](Operation *term, const std::string &key) {
      std::string basis =
          canonicalBasisKey(axisAnalysis.getPartitioningAxes(term));
      auto joins = [&](Operation *glue) {
        return glue && glue->getBlock() == mainBlock &&
               callSegmentOf.at(glue) == callSegmentOf.at(term) &&
               isa<stablehlo::ReshapeOp, stablehlo::TransposeOp>(glue) &&
               !termBucketKeys.contains(glue) &&
               !axisAnalysis.choosesDerivedString(glue) &&
               canonicalBasisKey(axisAnalysis.getPartitioningAxes(glue)) ==
                   basis;
      };
      SmallVector<Operation *> worklist = {term};
      while (!worklist.empty()) {
        Operation *member = worklist.pop_back_val();
        for (Value operand : member->getOperands()) {
          Operation *glue = operand.getDefiningOp();
          if (!joins(glue) || !glue->hasOneUse())
            continue;
          termBucketKeys[glue] = key;
          worklist.push_back(glue);
        }
      }
      worklist = {term};
      while (!worklist.empty()) {
        Operation *member = worklist.pop_back_val();
        for (Operation *glue : member->getUsers()) {
          if (!joins(glue))
            continue;
          termBucketKeys[glue] = key;
          worklist.push_back(glue);
        }
      }
    };

    KernelCycleCheck cycleCheck(mainBlock);
    auto tryAcceptCandidate =
        [&](Operation *candidate, ColorState &color,
            llvm::DenseMap<Operation *, int64_t> &opToColor,
            llvm::ArrayRef<ColorState> colors) {
          if (!candidate || !isClusterableOp(candidate) ||
              opToColor.contains(candidate)) {
            return false;
          }

          // Cheap rejection: a candidate ordered before an external
          // producer, or after an external consumer, would close a cycle
          // through it. This rejects a subset of what the cycle check below
          // rejects, using bit tests instead of a walk.
          for (Operation *externalProducer : color.externalProducers) {
            if (order.compare(candidate, externalProducer) == Order::LessThan) {
              return false;
            }
          }
          for (Operation *externalConsumer : color.externalConsumers) {
            if (order.compare(candidate, externalConsumer) ==
                Order::GreaterThan) {
              return false;
            }
          }

          // Also catches cycles through other kernels, which the boundary
          // checks above cannot see.
          if (cycleCheck.wouldCloseKernelCycle(candidate, color, opToColor,
                                               colors)) {
            return false;
          }

          opToColor[candidate] = color.id;
          color.members.push_back(candidate);
          color.externalProducers.erase(candidate);
          color.externalConsumers.erase(candidate);
          return true;
        };

    auto updateBoundary = [&](Operation *accepted, ColorState &color,
                              llvm::DenseMap<Operation *, int64_t> &opToColor) {
      for (Value value : blockValuesReadBy(accepted, *mainBlock)) {
        Operation *producer = value.getDefiningOp();
        if (!producer) {
          continue;
        }
        auto producerColor = opToColor.find(producer);
        if (producerColor == opToColor.end() ||
            producerColor->second != color.id) {
          color.externalProducers.insert(producer);
        }
      }

      for (Operation *consumer : blockReadersOf(accepted, *mainBlock)) {
        auto consumerColor = opToColor.find(consumer);
        if (consumerColor == opToColor.end() ||
            consumerColor->second != color.id) {
          color.externalConsumers.insert(consumer);
        }
      }
    };

    llvm::DenseMap<Operation *, int64_t> opToColor;
    llvm::SmallVector<ColorState> colors;
    // Use a canonical string key to keep bucket lookup simple with
    // llvm::StringMap and avoid custom DenseMap hashing for vector keys.
    llvm::StringMap<int64_t> keyToBucket;
    llvm::SmallVector<BucketState> buckets;
    int64_t nextColorId = 0;

    // Each communicating term gets a bucket of its own, which its glue joins.
    // The keys are fixed before phase 1, which meets producer glue before its
    // term.
    for (Operation &op : mainBlock->getOperations()) {
      if (!isClusterableOp(&op) || axisAnalysis.choosesDerivedString(&op) ||
          !isCommunicatingTerm(&op))
        continue;
      std::string key = "alone:" + std::to_string(++aloneBuckets);
      termBucketKeys[&op] = key;
      claimTermGlue(&op, key);
    }

    // Phase 1: collect clusterable ops into basis buckets in block order.
    // Only valid, clusterable ops are inserted, so sweep logic can operate
    // directly on the remaining bucket list without extra candidate cleanup.
    for (Operation &opRef : mainBlock->getOperations()) {
      Operation *op = &opRef;
      if (!isClusterableOp(op)) {
        continue;
      }
      PartitioningAxes axes = axisAnalysis.getPartitioningAxes(op);
      // A derived operator gets a bucket of its own, so it is clustered alone.
      std::string key;
      if (axisAnalysis.choosesDerivedString(op)) {
        derivedUnits.insert(op);
        key = "alone:" + std::to_string(++aloneBuckets);
      } else if (isa<stablehlo::OptimizationBarrierOp>(op)) {
        barriers.insert(op);
        key = "alone:" + std::to_string(++aloneBuckets);
      } else if (auto termKey = termBucketKeys.find(op);
                 termKey != termBucketKeys.end()) {
        key = termKey->second;
      } else {
        // Ops share a bucket only within one call segment, so the segment
        // is part of the key.
        key = "segment" + std::to_string(callSegmentOf.at(op)) + ":";
        if (createsPartialResults(op))
          key += "partial:";
        key += canonicalBasisKey(axes);
      }

      auto it = keyToBucket.find(key);
      if (it == keyToBucket.end()) {
        int64_t bucketIdx = static_cast<int64_t>(buckets.size());
        keyToBucket[key] = bucketIdx;
        buckets.push_back(BucketState{{}});
        it = keyToBucket.find(key);
      }
      buckets[it->second].pending.push_back(op);
    }

    // Phase 2: form colors with fixed-point sweeps inside each bucket.
    for (BucketState &bucket : buckets) {

      while (!bucket.pending.empty()) {
        ColorState color{nextColorId++, {}, {}, {}};
        size_t pendingSizeBeforeColor = bucket.pending.size();

        // Repeatedly sweep remaining bucket members until no further
        // candidates can be accepted into this color.
        bool changed = true;
        while (changed) {
          changed = false;

          for (size_t i = 0; i < bucket.pending.size();) {
            Operation *candidate = bucket.pending[i];
            if (!tryAcceptCandidate(candidate, color, opToColor, colors)) {
              ++i;
              continue;
            }

            updateBoundary(candidate, color, opToColor);
            bucket.pending.erase(bucket.pending.begin() + i);
            changed = true;
          }
        }

        if (bucket.pending.size() >= pendingSizeBeforeColor) {
          mainBlock->getParentOp()->emitError()
              << "bucket sweep made no progress while pending ops remain";
          return failure();
        }
        assert(!color.members.empty() &&
               "color formation must accept at least one pending op");
        assert(bucket.pending.size() < pendingSizeBeforeColor &&
               "bucket pending list must shrink after each color");

        colors.push_back(std::move(color));
      }
    }

    // Phase 3: assert every clusterable op was assigned to some color.
    for (Operation &opRef : mainBlock->getOperations()) {
      Operation *op = &opRef;
      if (!isClusterableOp(op)) {
        continue;
      }
      if (!opToColor.contains(op)) {
        op->emitError() << "clusterable op was not assigned a kernel color";
        return failure();
      }
    }

    auto *ctx = &getContext();

    // NOTE: Kernel boundary values that are ranked tensors are expected to
    // carry sharding information. We recover this from direct analysis,
    // representative use-sites, and nearby unrealized casts; if still
    // missing, treat it as an invariant violation for compute values. We only
    // allow default-empty sharding for non-ranked values.
    // Phase 4: materialize one distributed.kernel for each color.
    OpBuilder builder(ctx);
    for (size_t colorIdx = 0; colorIdx < colors.size(); ++colorIdx) {
      const ColorState &color = colors[colorIdx];
      if (color.members.empty()) {
        continue;
      }

      bool isUnit = derivedUnits.contains(color.members.front());
      bool isBarrier = barriers.contains(color.members.front());
      assert((!(isUnit || isBarrier) || color.members.size() == 1) &&
             "a derived operator or a barrier is clustered alone");
      llvm::DenseSet<Operation *> memberSet(color.members.begin(),
                                            color.members.end());

      llvm::SmallVector<Operation *> orderedMembers;
      orderedMembers.reserve(color.members.size());
      for (Operation &op : mainBlock->getOperations()) {
        if (memberSet.contains(&op)) {
          orderedMembers.push_back(&op);
        }
      }
      if (orderedMembers.empty()) {
        continue;
      }

      llvm::DenseMap<Value, int64_t> inputIndices;
      llvm::SmallVector<Value> kernelInputs;
      // with casts and collectives inserted the producer may not be known to
      // the logical axis analysis for a value, but the use should be,
      // allowing us to look up partitioning axes.
      llvm::DenseMap<Value, OpOperand *> representativeInputUse;
      llvm::DenseMap<Value, int64_t> outputIndices;
      llvm::SmallVector<Value> kernelOutputs;

      auto addKernelInput = [&](Value input, OpOperand *use) {
        Operation *producer = input.getDefiningOp();
        bool producedInsideColor = producer &&
                                   producer->getBlock() == mainBlock &&
                                   memberSet.contains(producer);
        if (producedInsideColor) {
          return;
        }
        if (!inputIndices.contains(input)) {
          inputIndices[input] = static_cast<int64_t>(kernelInputs.size());
          kernelInputs.push_back(input);
        }
        if (use) {
          representativeInputUse.try_emplace(input, use);
        }
      };
      // A value of the block that a member's nested op captures is an input
      // too, so the clone reads it through the kernel's block argument. Such a
      // read has no sharding rule of its own. Materialization gives every
      // nested read the whole value, so a captured input is replicated, also
      // when a member reads it directly (see the input sharding lookup below).
#ifndef NDEBUG
      llvm::DenseSet<Value> capturedInputs;
#endif
      for (Operation *member : orderedMembers) {
        for (OpOperand &operand : member->getOpOperands()) {
          addKernelInput(operand.get(), &operand);
        }
        for (Value captured : blockValuesReadBy(member, *mainBlock)) {
          addKernelInput(captured, /*use=*/nullptr);
        }
#ifndef NDEBUG
        visitUsedValuesDefinedAbove(
            member->getRegions(),
            [&](OpOperand *capture) { capturedInputs.insert(capture->get()); });
#endif
      }

      // A use is attributed to the op of the block that holds it, so a read
      // from a member's nested op stays inside the kernel.
      auto readerInBlock = [&](OpOperand &use) {
        Operation *reader = mainBlock->findAncestorOpInBlock(*use.getOwner());
        assert(reader && "a value of the block is used only within it");
        return reader;
      };
      for (Operation *member : orderedMembers) {
        for (Value result : member->getResults()) {
          bool escapesColor =
              llvm::any_of(result.getUses(), [&](OpOperand &use) {
                return !memberSet.contains(readerInBlock(use));
              });
          if (!escapesColor) {
            continue;
          }
          if (!outputIndices.contains(result)) {
            outputIndices[result] = static_cast<int64_t>(kernelOutputs.size());
            kernelOutputs.push_back(result);
          }
        }
      }

      SmallVector<Value> kernelInputOperands;
      kernelInputOperands.reserve(kernelInputs.size());
      SmallVector<Type> kernelBlockArgTypes;
      kernelBlockArgTypes.reserve(kernelInputs.size());

      llvm::DenseMap<Value, int64_t> factorToPartitioningAxisIdx;
      SmallVector<IndexedTensorShardingAttr> inputShardings;
      inputShardings.reserve(kernelInputs.size());

      // The terminator anchors locations and diagnostics under either order;
      // only the insertion point depends on kernelOrderKind. Under Waves the
      // kernel goes at the end of its call segment, before the call that
      // ends it.
      Operation *insertBefore = mainBlock->getTerminator();
      if (kernelOrderKind == KernelOrder::Source) {
        builder.setInsertionPoint(orderedMembers.front());
      } else {
        unsigned segment = callSegmentOf.at(orderedMembers.front());
        builder.setInsertionPoint(segment < calls.size() ? calls[segment]
                                                         : insertBefore);
      }

      for (Value input : kernelInputs) {
        kernelBlockArgTypes.push_back(input.getType());

        // Prefer `input`'s own producer-tracked identity over the consuming
        // op's synthesized per-factor symbol: the latter always resolves
        // structurally for any op with a sharding rule, even when nothing
        // ever unioned it back to the value's true identity, which would
        // silently materialize a phantom partitioning axis if tried first.
        //
        // An input only nested ops read takes the replicated view without a
        // lookup: the earlier rewiring of another kernel's outputs may have
        // replaced it with a value the analysis doesn't know.
        std::optional<ShardyLogicalAxisAnalysis::TensorAxesToPartitionAxes>
            maybePartitioning;
        OpOperand *use = representativeInputUse.lookup(input);
        auto rankedInputType = dyn_cast<RankedTensorType>(input.getType());
        if (!use && rankedInputType) {
          maybePartitioning =
              ShardyLogicalAxisAnalysis::TensorAxesToPartitionAxes(
                  rankedInputType.getRank());
        } else {
          maybePartitioning =
              axisAnalysis.getProducerTensorPartitionDims(input);
          if (!maybePartitioning && use) {
            maybePartitioning = axisAnalysis.getTensorPartitionDims(*use);
          }
        }
#ifndef NDEBUG
        auto isReplicated = [](const auto &partitioning) {
          return !partitioning ||
                 llvm::all_of(*partitioning,
                              [](const auto &axes) { return axes.empty(); });
        };
        assert((!capturedInputs.contains(input) ||
                (isReplicated(maybePartitioning) &&
                 isReplicated(
                     axisAnalysis.getProducerTensorPartitionDims(input)))) &&
               "materialization replicates a value read by a nested op");
#endif

        if (!maybePartitioning && isa<RankedTensorType>(input.getType())) {
          insertBefore->emitError()
              << "missing sharding for ranked kernel input value " << input;
          return failure();
        }

        // `input` itself may already be local-scoped (e.g. it flows straight
        // from a collective's Await, possibly through a scope-agnostic
        // AnchorPartitioning) -- see isLocallyScopedValue's comment. In that
        // case its own type already IS the local type; dividing it by the
        // partitioning extent again would be wrong (and, since a fully-local
        // value's size is already <= the divided target, silently produces
        // degenerate near-zero dimensions). Only genuinely global values get
        // divided down.
        Type localInputType = input.getType();
        if (maybePartitioning && !isLocallyScopedValue(input)) {
          localInputType = getLocalTypeForValue(input, *maybePartitioning);
        }

        Value localInputValue = input;
        if (localInputValue.getType() != localInputType) {
          SmallVector<Value> axesOperands =
              getTensorPartitioningAxisGroups(*maybePartitioning);
          localInputValue = builder
                                .create<DistributedCastGlobalToLocalOp>(
                                    insertBefore->getLoc(), localInputType,
                                    localInputValue, axesOperands)
                                .getOutput();
        }
        kernelInputOperands.push_back(localInputValue);

        if (auto rankedType = dyn_cast<RankedTensorType>(localInputType);
            rankedType && maybePartitioning) {
          inputShardings.push_back(buildIndexedShardingAttr(
              rankedType, *maybePartitioning, factorToPartitioningAxisIdx));
        } else {
          inputShardings.push_back(
              buildDefaultShardingForType(ctx, localInputType));
        }
      }

      SmallVector<IndexedTensorShardingAttr> outputShardings;
      outputShardings.reserve(kernelOutputs.size());
      SmallVector<Type> kernelResultTypes;
      kernelResultTypes.reserve(kernelOutputs.size());
      for (Value output : kernelOutputs) {
        auto maybePartitioning =
            axisAnalysis.getProducerTensorPartitionDims(output);
        if (!maybePartitioning && isa<RankedTensorType>(output.getType())) {
          insertBefore->emitError()
              << "missing sharding for ranked kernel output value " << output;
          return failure();
        }
        // Kernel returns are in local type, global type recoverable
        // from yield or from multiplying the local type by the sharding.
        Type globalOutputType = output.getType();
        Type localOutputType = getLocalTypeForValue(output, *maybePartitioning);
        kernelResultTypes.push_back(localOutputType);

        if (auto rankedType = dyn_cast<RankedTensorType>(globalOutputType);
            rankedType && maybePartitioning) {
          outputShardings.push_back(buildIndexedShardingAttr(
              rankedType, *maybePartitioning, factorToPartitioningAxisIdx));
        } else {
          outputShardings.push_back(
              buildDefaultShardingForType(ctx, globalOutputType));
        }
      }

      // Every AxisSymbol referenced anywhere in this kernel -- by its own
      // boundary values above or by any member's operand/result below --
      // must be registered in factorToPartitioningAxisIdx before
      // kernelPartitioningAxes is sized from that map. buildIndexedShardingAttr
      // assigns a symbol its index the first time it's seen, so a symbol that
      // only appears inside the body (e.g. an extent-1 factor a broadcast's
      // operand carries but the kernel's boundary values don't) needs to be
      // registered here; otherwise its dim_partitioning_axes index would point
      // past the kernel's own `axes` operand list, with nothing downstream
      // able to resolve it. The attrs computed here are cached and reused
      // verbatim once members are cloned below, so this pass isn't redundant
      // work.
      llvm::DenseMap<Operation *,
                     std::pair<SmallVector<IndexedTensorShardingAttr>,
                               SmallVector<IndexedTensorShardingAttr>>>
          memberShardings;
      for (Operation *member : orderedMembers) {
        SmallVector<IndexedTensorShardingAttr> argumentShardings;
        argumentShardings.reserve(member->getNumOperands());
        for (OpOperand &operand : member->getOpOperands()) {
          auto maybePartitioning = axisAnalysis.getTensorPartitionDims(operand);
          Type operandType = operand.get().getType();
          if (!maybePartitioning && isa<RankedTensorType>(operandType)) {
            member->emitError()
                << "missing sharding for ranked kernel operation operand "
                << operand.getOperandNumber();
            return failure();
          }

          if (auto rankedType = dyn_cast<RankedTensorType>(operandType);
              rankedType && maybePartitioning) {
            argumentShardings.push_back(buildIndexedShardingAttr(
                rankedType, *maybePartitioning, factorToPartitioningAxisIdx));
          } else {
            argumentShardings.push_back(
                buildDefaultShardingForType(ctx, operandType));
          }
        }

        SmallVector<IndexedTensorShardingAttr> outputShardings;
        outputShardings.reserve(member->getNumResults());
        for (OpResult result : member->getResults()) {
          auto maybePartitioning = axisAnalysis.getTensorPartitionDims(result);
          Type resultType = result.getType();
          if (!maybePartitioning && isa<RankedTensorType>(resultType)) {
            member->emitError()
                << "missing sharding for ranked kernel operation result "
                << result.getResultNumber();
            return failure();
          }

          if (auto rankedType = dyn_cast<RankedTensorType>(resultType);
              rankedType && maybePartitioning) {
            outputShardings.push_back(buildIndexedShardingAttr(
                rankedType, *maybePartitioning, factorToPartitioningAxisIdx));
          } else {
            outputShardings.push_back(
                buildDefaultShardingForType(ctx, resultType));
          }
        }

        memberShardings[member] = {std::move(argumentShardings),
                                   std::move(outputShardings)};
      }

      // The map iterates in pointer-hash order, so the products are emitted
      // from its inverse, in index order, to keep the output deterministic.
      SmallVector<Value> factorsByIdx(factorToPartitioningAxisIdx.size());
      for (const auto &[factor, idx] : factorToPartitioningAxisIdx)
        factorsByIdx[idx] = factor;
      SmallVector<Value> kernelPartitioningAxes;
      for (Value factor : factorsByIdx)
        kernelPartitioningAxes.push_back(axis::viewFactorsAsProduct(
            cast<TV_AxisFactor>(factor), *axis_builder, *axis_loc));

      auto inputShardingsAttr =
          IndexedTensorShardingPerValueAttr::get(ctx, inputShardings);
      auto outputShardingsAttr =
          IndexedTensorShardingPerValueAttr::get(ctx, outputShardings);

      auto kernel = builder.create<DistributedKernelOp>(
          insertBefore->getLoc(), TypeRange(kernelResultTypes),
          ValueRange(kernelInputOperands), ValueRange(kernelPartitioningAxes),
          inputShardingsAttr, outputShardingsAttr);

      if (isUnit)
        kernel->setAttr(kDerivationUnitAttrName, UnitAttr::get(ctx));
      bool isCommunicatingProgramOp =
          llvm::any_of(orderedMembers, [](Operation *member) {
            return !isa<TermOp>(member) && isCommunicatingTerm(member);
          });
      if (isUnit || isBarrier || isCommunicatingProgramOp) {
        SmallVector<IndexedTensorShardingAttr> tensorShardings;
        llvm::append_range(tensorShardings, inputShardings);
        llvm::append_range(tensorShardings, outputShardings);
        for (Operation *member : orderedMembers) {
          llvm::append_range(tensorShardings, memberShardings.at(member).first);
          llvm::append_range(tensorShardings,
                             memberShardings.at(member).second);
        }
        kernel->setAttr(
            kSlotConflictsAttrName,
            buildSlotConflicts(isUnit ? orderedMembers.front() : nullptr,
                               tensorShardings, factorToPartitioningAxisIdx));
      }

      Region &kernelBody = kernel->getRegion(0);
      if (kernelBody.empty()) {
        kernelBody.push_back(new Block());
      }
      Block &kernelBlock = kernelBody.front();
      for (Type argType : kernelBlockArgTypes) {
        kernelBlock.addArgument(argType, insertBefore->getLoc());
      }

      IRMapping mapping;
      for (auto [idx, input] : llvm::enumerate(kernelInputs)) {
        mapping.map(input, kernelBlock.getArgument(idx));
      }

      OpBuilder bodyBuilder = OpBuilder::atBlockBegin(&kernelBlock);
      for (Operation *member : orderedMembers) {
        Operation *cloned = bodyBuilder.clone(*member, mapping);

        // Shardings were already computed (and factorToPartitioningAxisIdx
        // already fully populated) by the pre-scan above; annotate the
        // clone with them using the kernel-wide partitioning-axis index
        // space, for looking up the partitioning of internal values in the
        // kernel body later (i.e. for doing the actual sharding rewrite).
        const auto &[argumentShardings, outputShardings] =
            memberShardings.at(member);
        cloned->setAttr(
            "distributed.argument_shardings",
            IndexedTensorShardingPerValueAttr::get(ctx, argumentShardings));
        cloned->setAttr(
            "distributed.output_shardings",
            IndexedTensorShardingPerValueAttr::get(ctx, outputShardings));
      }

      SmallVector<Value> yieldedValues;
      yieldedValues.reserve(kernelOutputs.size());
      for (Value output : kernelOutputs) {
        yieldedValues.push_back(mapping.lookup(output));
      }
      bodyBuilder.setInsertionPointToEnd(&kernelBlock);
      bodyBuilder.create<DistributedYieldOp>(insertBefore->getLoc(),
                                             yieldedValues);

      for (auto [resultIdx, oldValue] : llvm::enumerate(kernelOutputs)) {
        Value newValue = kernel.getResult(resultIdx);
        for (OpOperand &use : llvm::make_early_inc_range(oldValue.getUses())) {
          Operation *consumer = readerInBlock(use);
          if (!memberSet.contains(consumer)) {
            Type expectedUseType = use.get().getType();
            Value valueForUse = newValue;
            if (valueForUse.getType() != expectedUseType) {
              builder.setInsertionPoint(consumer);
              // The kernel's own result is local; the outside use still
              // expects the pre-clustering global type. oldValue's defining
              // op hasn't been erased yet (that happens below), so its
              // partitioning is still resolvable here.
              auto maybePartitioning =
                  axisAnalysis.getProducerTensorPartitionDims(oldValue);
              if (!maybePartitioning) {
                insertBefore->emitError()
                    << "missing sharding to cast kernel result back to its "
                       "pre-clustering type "
                    << oldValue;
                return failure();
              }
              SmallVector<Value> axesOperands =
                  getTensorPartitioningAxisGroups(*maybePartitioning);
              valueForUse = builder
                                .create<DistributedCastLocalToGlobalOp>(
                                    insertBefore->getLoc(), expectedUseType,
                                    valueForUse, axesOperands)
                                .getOutput();
            }
            use.set(valueForUse);
          }
        }
      }

      for (auto it = orderedMembers.rbegin(); it != orderedMembers.rend();
           ++it) {
        (*it)->erase();
      }
    }

    // Phase 5: normalize final block order after outlining. Under Source a
    // kernel created at its first member's position may precede the producer
    // of a later member's operand; the list schedule places it after.
    if (kernelOrderKind == KernelOrder::Source) {
      FailureOr<SectionGraph> graph = SectionGraph::build(*mainBlock);
      assert(succeeded(graph) && "after clustering every top-level op with a "
                                 "region is a kernel, a call or a collective");
      apply(*mainBlock, *graph,
            listSchedule(*graph, SectionPriority::Position));
      return success();
    }
    // Under Waves each call segment is sorted on its own, with the calls
    // fixed in place: sorting the whole block would place every kernel that
    // is ready in its first sweep, such as each layer's weight slices, before
    // the first call. A kernel and its input casts sit in its members'
    // segment and a cast of its result sits before the result's reader, so
    // every op still reads only values of its own segment or earlier ones.
    auto sortSegment = [&](Block::iterator begin,
                           Block::iterator end) -> LogicalResult {
      if (mlir::sortTopologically(mainBlock, llvm::make_range(begin, end)))
        return success();
      return mainBlock->getParentOp()->emitError()
             << "failed to reorder block operations topologically";
    };
    Block::iterator segmentBegin = mainBlock->begin();
    for (Operation *call : calls) {
      if (failed(sortSegment(segmentBegin, call->getIterator())))
        return failure();
      segmentBegin = std::next(call->getIterator());
    }
    return sortSegment(segmentBegin, mainBlock->getTerminator()->getIterator());
  }

  void runOnOperation() override {
    ModuleOp module_op = getOperation();
    std::optional<KernelOrder> parsedKernelOrder =
        llvm::StringSwitch<std::optional<KernelOrder>>(kernelOrder)
            .Case("waves", KernelOrder::Waves)
            .Case("source", KernelOrder::Source)
            .Default(std::nullopt);
    if (!parsedKernelOrder) {
      emitError(module_op.getLoc()) << "unknown kernel-order '" << kernelOrder
                                    << "' (known: waves, source)";
      signalPassFailure();
      return;
    }

    const auto &mainFunctionAnalysis = getAnalysis<FindMainFunctionAnalysis>();
    if (!mainFunctionAnalysis.isValid()) {
      if (!mainFunctionAnalysis.hasMainFunction()) {
        emitWarning(module_op.getLoc())
            << "no main function found; skipping pass";
        return;
      }
      emitError(module_op.getLoc())
          << "multiple symbols named 'main' found across func.func and "
             "distributed.DistributedFunction";
      signalPassFailure();
      return;
    }

    Operation *mainScopeOp = mainFunctionAnalysis.getMainFunctionOp();
    if (!mainScopeOp) {
      emitWarning(module_op.getLoc())
          << "main is not a function-like op; skipping pass";
      return;
    }

    Block *mainBlock = mainFunctionAnalysis.getMainBlock();
    if (!mainBlock) {
      mainScopeOp->emitRemark()
          << "main is not a func.func with a single-block body; skipping pass";
      signalPassFailure();
      return;
    }

    // prep for building axes
    axis_builder = OpBuilder(module_op.getContext());
    axis_builder->setInsertionPointToStart(&module_op.getBodyRegion().front());
    axis_loc = mainScopeOp->getLoc();

    const auto &mainAxisAnalysis = withRecordedChoices(
        getAnalysis<MainFunctionShardyLogicalAxisAnalysis>());
    if (!mainAxisAnalysis.isValid()) {
      mainScopeOp->emitRemark()
          << "failed to build module-scoped main logical axis analysis";
      signalPassFailure();
      return;
    }
    axisAnalysis = mainAxisAnalysis.getAnalysis();

    // Each function body is clustered independently against the one shared
    // analysis. A call stays outside every kernel, so a callee's kernels are
    // formed once however many call sites reach it.
    for (Operation *function : axisAnalysis.getAnalyzedFunctions()) {
      Block *block = &function->getRegion(0).front();
      if (dumpLogicalAxes) {
        dumpLogicalAxesForMainBlock(block, axisAnalysis);
      }

      // need partial order to help clustering: need to ensure that nothing
      // outside a kernel sits topologically between any part of a kernel.
      SSABlockPartialOrderAnalysis orderAnalysis(function);
      if (!orderAnalysis.isValid()) {
        function->emitError() << "failed to build SSA partial order analysis";
        signalPassFailure();
        return;
      }
      if (failed(clusterOpsIntoKernels(block, orderAnalysis.getPartialOrder(),
                                       axisAnalysis, *parsedKernelOrder))) {
        signalPassFailure();
        return;
      }
    }
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
