#include "src/enzyme_ad/jax/Passes/Distributed/LnsPartCache.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"
#include "src/enzyme_ad/jax/Passes/Distributed/PerDeviceLowering.h"

#include "mlir/Support/DebugStringHelper.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/StringExtras.h"

#include <cassert>
#include <functional>

namespace mlir::enzyme::distributed::lns {

//===----------------------------------------------------------------------===//
// OpAxes
//===----------------------------------------------------------------------===//

OpAxes::Touching OpAxes::touching(unsigned axis) const {
  return {kernelsTouching[axis], edgesTouching[axis]};
}

OpAxes OpAxes::build(const PreparedProgram &prepared, const ProgramOrder &order,
                     const DigitProgram &program) {
  llvm::DenseMap<Operation *, unsigned> kernelIndex, edgeIndex;
  for (auto [index, kernel] : llvm::enumerate(prepared.kernels))
    kernelIndex[kernel.op] = index;
  for (auto [index, edge] : llvm::enumerate(prepared.edges))
    edgeIndex[edge.op] = index;

  OpAxes result;
  result.kernels.resize(prepared.kernels.size());
  result.edges.resize(prepared.edges.size());
  result.kernelSteps.resize(prepared.kernels.size());
  result.edgeSteps.resize(prepared.edges.size());
  // An op called from several sites has one step per site, each with the
  // op's axes.
  auto addTo = [](llvm::SmallVector<unsigned> &into,
                  llvm::ArrayRef<unsigned> axes) {
    llvm::append_range(into, axes);
    llvm::sort(into);
    into.erase(llvm::unique(into), into.end());
  };
  for (auto [index, step, axes] :
       llvm::enumerate(order.steps, stepAxes(order, program))) {
    switch (step.kind) {
    case ProgramOrder::Step::Kind::Kernel: {
      unsigned kernel = kernelIndex.at(step.op);
      addTo(result.kernels[kernel], axes.slots);
      result.kernelSteps[kernel].push_back(index);
      break;
    }
    case ProgramOrder::Step::Kind::Edge: {
      unsigned edge = edgeIndex.at(step.op);
      result.edgeSteps[edge].push_back(index);
      llvm::SmallVector<unsigned> &into = result.edges[edge];
      addTo(into, axes.input);
      addTo(into, axes.output);
      addTo(into, axes.reduced);
      break;
    }
    case ProgramOrder::Step::Kind::End:
      break;
    }
  }

  result.kernelKeys.reserve(prepared.kernels.size());
  for (const PreparedProgram::Kernel &kernel : prepared.kernels)
    result.kernelKeys.push_back(kernel.op->hasAttr(kDerivationUnitAttrName) ||
                                        isTermKernel(kernel.op)
                                    ? KeyKind::Positional
                                    : KeyKind::Ordinary);

  result.kernelsTouching.resize(program.axes.size());
  result.edgesTouching.resize(program.axes.size());
  for (auto [index, axes] : llvm::enumerate(result.kernels))
    for (unsigned axis : axes)
      result.kernelsTouching[axis].push_back(index);
  for (auto [index, axes] : llvm::enumerate(result.edges))
    for (unsigned axis : axes)
      result.edgesTouching[axis].push_back(index);
  return result;
}

//===----------------------------------------------------------------------===//
// Placement and mode
//===----------------------------------------------------------------------===//

Placement placementOf(const DigitProgram &program, const Plan &plan,
                      llvm::ArrayRef<unsigned> binding) {
  Placement placement(program.axes.size());
  for (auto [group, meshDigit] : llvm::zip_equal(plan.groups, binding))
    for (unsigned axis : group.axes)
      placement[axis].push_back(meshDigit);
  for (llvm::SmallVector<unsigned> &digits : placement)
    llvm::sort(digits);
  return placement;
}

PlacementKey placementKey(llvm::ArrayRef<unsigned> keyAxes,
                          const Placement &placement) {
  PlacementKey key;
  for (unsigned axis : keyAxes) {
    key.push_back(placement[axis].size());
    llvm::append_range(key, placement[axis]);
  }
  return key;
}

PartKey kernelKey(const DigitProgram &program, llvm::ArrayRef<unsigned> keyAxes,
                  const Placement &placement) {
  PartKey key;
  llvm::SmallDenseMap<unsigned, unsigned> ids;
  for (unsigned axis : keyAxes) {
    key.push_back(placement[axis].size());
    for (unsigned meshDigit : placement[axis]) {
      key.push_back(ids.try_emplace(meshDigit, ids.size()).first->second);
      key.push_back(program.meshDigits[meshDigit].prime);
    }
  }
  return key;
}

std::optional<PartKeyFault> parsePartKeyFault(llvm::StringRef text) {
  if (text.empty())
    return PartKeyFault::None;
  if (text == "kernel")
    return PartKeyFault::Kernel;
  if (text == "edge")
    return PartKeyFault::Edge;
  if (text == "carries")
    return PartKeyFault::Carries;
  return std::nullopt;
}

std::optional<PartCacheMode> parsePartCacheMode(llvm::StringRef text) {
  if (text == "on")
    return PartCacheMode::On;
  if (text == "positional")
    return PartCacheMode::Positional;
  if (text == "off")
    return PartCacheMode::Off;
  if (text == "check")
    return PartCacheMode::Check;
  return std::nullopt;
}

//===----------------------------------------------------------------------===//
// PartCache
//===----------------------------------------------------------------------===//

namespace {

SmallVector<std::string>
describeEdgeMismatch(const std::optional<EdgeCore> &cached,
                     const std::optional<EdgeCore> &fresh) {
  if (cached.has_value() != fresh.has_value())
    return {cached ? "cached as a collective, read fresh as an identity"
                   : "cached as an identity, read fresh as a collective"};
  if (!cached)
    return {};
  return describeEdgeCoreMismatch(*cached, *fresh);
}

// What detail() checks of a fresh edge read against its core: whether it is
// an identity, and its price and steps.
SmallVector<std::string>
describeEdgeDetailMismatch(const EdgeCore *core,
                           const std::optional<CollectivePart> &fresh) {
  if (bool(core) != fresh.has_value())
    return {core ? "a collective in its core, read fresh as an identity"
                 : "an identity in its core, read fresh as a collective"};
  if (!core)
    return {};
  SmallVector<std::string> mismatches;
  if (core->cost != fresh->cost)
    mismatches.push_back("cost: core " +
                         std::to_string(core->cost.value_or(-1)) + ", fresh " +
                         std::to_string(fresh->cost.value_or(-1)));
  if (core->unplannable != fresh->unplannable)
    mismatches.push_back("unplannable: core '" + core->unplannable +
                         "', fresh '" + fresh->unplannable + "'");
  if (describeSteps(core->steps.get()) != describeSteps(fresh->steps.get()))
    mismatches.push_back("steps: core [" + describeSteps(core->steps.get()) +
                         "], fresh [" + describeSteps(fresh->steps.get()) +
                         "]");
  return mismatches;
}

// Why a detail read of `op` failed: it disagrees with the op's core.
std::string describeDetailFailure(Operation *op,
                                  llvm::ArrayRef<std::string> mismatches) {
  return "part-cache: the core of the op at " +
         mlir::debugString(op->getLoc()) +
         " differs from its detail read: " + llvm::join(mismatches, "; ");
}

// Whether readEdgePart normalized `part`: it leaves the normal form empty only
// for a reduction the per-device lowering can't carry, which is unplannable at
// every link setting.
bool hasNormalForm(const EdgeCore &part) {
  const NormalizedCollective &form = part.normalized;
  return !form.meshAtoms.empty() || !form.tileAtoms.empty() ||
         !form.pieces.empty();
}

} // namespace

PartCache::PartCache(const PreparedProgram &prepared, KernelCostQuery &query,
                     const DigitProgram &program, const OpAxes &axes,
                     PartCacheMode mode, PartKeyFault fault)
    : prepared(prepared), query(query), program(program), axes(axes),
      mode(mode), fault(fault), kernelEntries(prepared.kernels.size()),
      edgeEntries(prepared.edges.size()),
      kernelScratch(prepared.kernels.size()),
      edgeScratch(prepared.edges.size()),
      kernelDetails(prepared.kernels.size()),
      edgeDetails(prepared.edges.size()) {
  for (auto [index, edge] : llvm::enumerate(prepared.edges))
    if (getManifestedTerm(edge.op))
      manifestedEdges.push_back(index);
}

void PartCache::shareLinkFreeParts(PartCache &other) {
  reuseLinkFreePartsOf(other);
  other.reuseLinkFreePartsOf(*this);
}

void PartCache::reuseLinkFreePartsOf(PartCache &other) {
  assert(&other.program == &program && &other.axes == &axes &&
         other.mode == mode && "partners share a program, axes and mode");
  assert(!partner && "a cache has at most one partner");
  partner = &other;
}

template <typename Part, typename ReadPart, typename Reuse,
          typename DescribeMismatch>
FailureOr<PartCache::Lookup<Part>>
PartCache::lookup(std::map<Key, Part> &entries, Part &scratch, Lookups &lookups,
                  Key key, llvm::ArrayRef<unsigned> keyAxes, ViewGetter view,
                  Operation *op, ReadPart readPart, Reuse reuse,
                  DescribeMismatch describeMismatch) {
  if (mode == PartCacheMode::Off) {
    FailureOr<Part> part = readPart(leafResolver(view()));
    if (failed(part))
      return failure();
    scratch = std::move(*part);
    return Lookup<Part>{&scratch, false};
  }

  // Check mode's comparison of a part not read here, `source` naming where
  // it came from.
  auto agreesWithFresh = [&](const Part &stored, llvm::StringRef source) {
    FailureOr<Part> fresh = readPart(leafResolver(view()));
    SmallVector<std::string> mismatches =
        failed(fresh) ? SmallVector<std::string>{"the fresh read failed"}
                      : describeMismatch(stored, *fresh);
    if (mismatches.empty())
      return true;
    lastCheckFailure =
        (llvm::Twine("part-cache=check: the ") + source +
         " part of the op at " + mlir::debugString(op->getLoc()) +
         " differs from a fresh read (leaf: " + source +
         ", bound: fresh): " + llvm::join(mismatches, "; "))
            .str();
    return false;
  };

  if (auto found = entries.find(key); found != entries.end()) {
    ++lookups.hits;
    if (mode == PartCacheMode::Check &&
        !agreesWithFresh(found->second, "cached"))
      return failure();
    return Lookup<Part>{&found->second, true};
  }

  ++lookups.misses;
  if (std::optional<Part> reused = reuse(key)) {
    if (mode == PartCacheMode::Check && !agreesWithFresh(*reused, "reused"))
      return failure();
    return Lookup<Part>{
        &entries.emplace(std::move(key), std::move(*reused)).first->second,
        false};
  }

  const LeafBindings *readView = &view();
#ifndef NDEBUG
  // In on and positional mode, only the key axes, so that a read of any
  // other axis trips leafResolver's assertion. Check mode reads the full view,
  // so that a key missing an axis shows as a stale hit its fresh read
  // catches.
  LeafBindings restricted;
  if (mode == PartCacheMode::On || mode == PartCacheMode::Positional) {
    for (unsigned axis : keyAxes) {
      Value value = program.axes[axis].value;
      restricted[value] = readView->at(value);
    }
    readView = &restricted;
  }
#endif
  FailureOr<Part> part = readPart(leafResolver(*readView));
  if (failed(part))
    return failure();
  return Lookup<Part>{
      &entries.emplace(std::move(key), std::move(*part)).first->second, false};
}

PartKey PartCache::kernelCoreKey(size_t index,
                                 const Placement &placement) const {
  llvm::ArrayRef<unsigned> keyAxes = axes.kernels[index];
  if (fault == PartKeyFault::Kernel && !keyAxes.empty())
    keyAxes = keyAxes.drop_back();
  if (mode == PartCacheMode::Positional ||
      axes.kernelKeys[index] == OpAxes::KeyKind::Positional)
    return placementKey(keyAxes, placement);
  return kernelKey(program, keyAxes, placement);
}

PartKey PartCache::edgeCoreKey(size_t index, const Placement &placement) const {
  llvm::ArrayRef<unsigned> keyAxes = axes.edges[index];
  if (fault == PartKeyFault::Edge && !keyAxes.empty())
    keyAxes = keyAxes.drop_back();
  return placementKey(keyAxes, placement);
}

FailureOr<PartCache::Lookup<KernelCore>>
PartCache::lookupKernel(size_t index, const Placement &placement,
                        ViewGetter view) {
  const PreparedProgram::Kernel &kernel = prepared.kernels[index];
  auto reuse = [&](const Key &key) -> std::optional<KernelCore> {
    if (!partner || kernel.op->hasAttr(kDerivationUnitAttrName))
      return std::nullopt;
    const std::map<Key, KernelCore> &entries = partner->kernelEntries[index];
    auto found = entries.find(key);
    if (found == entries.end())
      return std::nullopt;
    // A communicating term kernel's price reads link parameters, as a unit's
    // does, and so may its rejection, when a collective can't be planned at
    // the partner's links. A local term kernel's rejection reads none, but
    // telling the two apart would take its lowering, so every rejected term
    // kernel is read fresh.
    const KernelCost &cost = found->second.cost;
    if (cost.pieces || (!cost.latency && isTermKernel(kernel.op)))
      return std::nullopt;
    KernelCore part = found->second;
    // A fresh read here would hit the structural level the partner filled,
    // which a kernel without a fingerprint never reaches.
    if (kernel.fingerprint.digest)
      part.cost.cached = true;
    return part;
  };
  return lookup(
      kernelEntries[index], kernelScratch[index], kernelLookups,
      kernelCoreKey(index, placement), axes.kernels[index], view, kernel.op,
      [&](SlotResolver resolve) -> FailureOr<KernelCore> {
        FailureOr<KernelPart> part =
            readKernelPart(kernel.op, kernel.multiplicity, resolve,
                           prepared.setup.mesh, &query, &kernel.fingerprint);
        if (failed(part))
          return failure();
        return KernelCore(std::move(*part));
      },
      reuse, describeKernelCoreMismatch);
}

FailureOr<PartCache::Lookup<std::optional<EdgeCore>>>
PartCache::lookupEdge(size_t index, const Placement &placement,
                      ViewGetter view) {
  Operation *op = prepared.edges[index].op;
  auto reuse = [&](const Key &key) -> std::optional<std::optional<EdgeCore>> {
    if (!partner)
      return std::nullopt;
    const std::map<Key, std::optional<EdgeCore>> &entries =
        partner->edgeEntries[index];
    auto found = entries.find(key);
    if (found == entries.end())
      return std::nullopt;
    std::optional<EdgeCore> part = found->second;
    if (part && hasNormalForm(*part)) {
      CostCache::CollectiveEntry priced =
          priceNormalized(part->normalized, prepared.meshParams,
                          op->getContext(), part->cached);
      part->cost = priced.cost;
      part->steps = std::move(priced.steps);
      part->unplannable = std::move(priced.unplannable);
    }
    return part;
  };
  return lookup(
      edgeEntries[index], edgeScratch[index], edgeLookups,
      edgeCoreKey(index, placement), axes.edges[index], view, op,
      [&](SlotResolver resolve) -> FailureOr<std::optional<EdgeCore>> {
        FailureOr<std::optional<CollectivePart>> part =
            readEdgePart(prepared, index, resolve);
        if (failed(part))
          return failure();
        if (!*part)
          return std::optional<EdgeCore>();
        if (!keepsEdgeParts)
          return std::optional<EdgeCore>(EdgeCore(std::move(**part)));
        // An edge's core key is the placement key edgeDetail stores its part
        // under, so this read is the one edgeDetail would make here.
        EdgeCore core = static_cast<const EdgeCore &>(**part);
        edgeDetails[index].try_emplace(
            placementKey(axes.edges[index], placement), std::move(*part));
        return std::optional<EdgeCore>(std::move(core));
      },
      reuse, describeEdgeMismatch);
}

FailureOr<const KernelCore *>
PartCache::kernel(size_t index, const Placement &placement, ViewGetter view) {
  lastCheckFailure.reset();
  FailureOr<Lookup<KernelCore>> found = lookupKernel(index, placement, view);
  if (failed(found))
    return failure();
  return found->part;
}

FailureOr<const std::optional<EdgeCore> *>
PartCache::edge(size_t index, const Placement &placement, ViewGetter view) {
  lastCheckFailure.reset();
  FailureOr<Lookup<std::optional<EdgeCore>>> found =
      lookupEdge(index, placement, view);
  if (failed(found))
    return failure();
  return found->part;
}

FailureOr<LeafPartsView> PartCache::read(const Plan &plan,
                                         llvm::ArrayRef<unsigned> binding,
                                         const LeafBindings &view) {
  lastCheckFailure.reset();
  if (mode == PartCacheMode::Off) {
    // Off mode keeps no entries to borrow: kernel() and edge() hand out per-op
    // scratch that the next read of the op overwrites.
    FailureOr<LeafParts> parts = leafParts(prepared, query, leafResolver(view));
    if (failed(parts))
      return failure();
    return LeafPartsView::owning(std::move(*parts));
  }

  auto failRead = [&]() -> FailureOr<LeafPartsView> {
    nameLeafInCheckFailure(plan, binding);
    return failure();
  };

  Placement placement = placementOf(program, plan, binding);
  auto getView = [&]() -> const LeafBindings & { return view; };
  std::vector<LeafPartsView::Kernel> kernels;
  std::vector<LeafPartsView::Edge> edges;
  kernels.reserve(prepared.kernels.size());
  edges.reserve(prepared.edges.size());
  for (size_t index : llvm::seq(prepared.kernels.size())) {
    FailureOr<Lookup<KernelCore>> found =
        lookupKernel(index, placement, getView);
    if (failed(found))
      return failRead();
    kernels.push_back({found->part, found->hit});
  }
  for (size_t index : llvm::seq(prepared.edges.size())) {
    FailureOr<Lookup<std::optional<EdgeCore>>> found =
        lookupEdge(index, placement, getView);
    if (failed(found))
      return failRead();
    const std::optional<EdgeCore> &part = *found->part;
    edges.push_back({part ? &*part : nullptr, found->hit});
  }
  return LeafPartsView(std::move(kernels), std::move(edges), manifestedEdges);
}

void PartCache::nameLeafInCheckFailure(const Plan &plan,
                                       llvm::ArrayRef<unsigned> binding) {
  if (!lastCheckFailure)
    return;
  llvm::raw_string_ostream os(*lastCheckFailure);
  os << " (plan " << formatGroups(plan.groups) << ", binding [";
  llvm::interleaveComma(binding, os);
  os << "])";
}

FailureOr<const KernelPart *>
PartCache::kernelDetail(size_t index, const Placement &placement,
                        ViewGetter view, const KernelCore &core) {
  lastCheckFailure.reset();
  const PreparedProgram::Kernel &kernel = prepared.kernels[index];
  std::map<PlacementKey, KernelPart> &details = kernelDetails[index];
  PlacementKey key = placementKey(axes.kernels[index], placement);
  auto found = details.find(key);
  if (found != details.end())
    return &found->second;
  FailureOr<KernelPart> part =
      readKernelPart(kernel.op, kernel.multiplicity, leafResolver(view()),
                     prepared.setup.mesh);
  // meshFromKernel's and assignmentFromIR's failures don't depend on the
  // placement, since every placement binds whole mesh digits of the one
  // program mesh, and the kernel's core has been read.
  assert(succeeded(part) && "a kernel's read fails at every placement or none");
  ++detailReads;
  // A kernel's price is a function of its canonical slots.
  if (part->canonicalSlots != core.canonicalSlots) {
    lastCheckFailure = describeDetailFailure(
        kernel.op, {"canonical slots: core " + core.canonicalSlots +
                    ", fresh " + part->canonicalSlots});
    return failure();
  }
  return &details.emplace(std::move(key), std::move(*part)).first->second;
}

FailureOr<const std::optional<CollectivePart> *>
PartCache::edgeDetail(size_t index, const Placement &placement, ViewGetter view,
                      const EdgeCore *core) {
  lastCheckFailure.reset();
  std::map<PlacementKey, std::optional<CollectivePart>> &details =
      edgeDetails[index];
  PlacementKey key = placementKey(axes.edges[index], placement);
  auto found = details.find(key);
  if (found != details.end())
    return &found->second;
  FailureOr<std::optional<CollectivePart>> part =
      readEdgePart(prepared, index, leafResolver(view()));
  assert(succeeded(part) && "the edge's core has read the same layouts");
  ++detailReads;
  SmallVector<std::string> mismatches = describeEdgeDetailMismatch(core, *part);
  if (!mismatches.empty()) {
    lastCheckFailure =
        describeDetailFailure(prepared.edges[index].op, mismatches);
    return failure();
  }
  return &details.emplace(std::move(key), std::move(*part)).first->second;
}

FailureOr<LeafParts> PartCache::detail(const Plan &plan,
                                       llvm::ArrayRef<unsigned> binding,
                                       const LeafBindings &view,
                                       const LeafPartsView &cores) {
  lastCheckFailure.reset();
  Placement placement = placementOf(program, plan, binding);
  auto getView = [&]() -> const LeafBindings & { return view; };
  auto failRead = [&]() -> FailureOr<LeafParts> {
    nameLeafInCheckFailure(plan, binding);
    return failure();
  };

  LeafParts parts;
  parts.kernels.reserve(prepared.kernels.size());
  for (size_t index : llvm::seq(prepared.kernels.size())) {
    const LeafPartsView::Kernel &read = cores.kernels()[index];
    FailureOr<const KernelPart *> stored =
        kernelDetail(index, placement, getView, *read.core);
    if (failed(stored))
      return failRead();
    KernelPart &part = parts.kernels.emplace_back(**stored);
    static_cast<KernelCore &>(part) = *read.core;
    if (read.hit)
      part.cost.cached = true;
  }

  for (size_t index : llvm::seq(prepared.edges.size())) {
    const LeafPartsView::Edge &read = cores.edges()[index];
    FailureOr<const std::optional<CollectivePart> *> stored =
        edgeDetail(index, placement, getView, read.core);
    if (failed(stored))
      return failRead();
    if (!**stored) {
      parts.identityEdges.push_back(index);
      continue;
    }
    // The layouts and normal form are this placement's; the price is the
    // core's, which edgeDetail has shown equal to this read's.
    CollectivePart &part = parts.collectives.emplace_back(***stored);
    part.cost = read.core->cost;
    part.steps = read.core->steps;
    part.unplannable = read.core->unplannable;
    part.cached = read.hit || read.core->cached;
  }
  llvm::append_range(parts.manifestedEdges, manifestedEdges);
  return parts;
}

} // namespace mlir::enzyme::distributed::lns
