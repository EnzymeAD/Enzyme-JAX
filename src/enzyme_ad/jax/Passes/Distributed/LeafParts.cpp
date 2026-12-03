#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"

#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Support/DebugStringHelper.h"

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/CollectiveDecomposer.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/ComputeCost.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/MeshCostMetadata.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/PerDeviceLowering.h"

#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/StringExtras.h"

#include <map>

namespace mlir::enzyme::distributed {

using Kind = SlotFactor::Kind;

//===----------------------------------------------------------------------===//
// The resolver
//===----------------------------------------------------------------------===//

std::function<FailureOr<SlotFactors>(Value)>
leafResolver(const LeafBindings &bindings) {
  return [&bindings](Value slot) -> FailureOr<SlotFactors> {
    auto factors = axis::getProductProvenanceFactors(
        cast<TypedValue<axis::FactorGroupType>>(slot));
    assert(succeeded(factors) && "slot is not an axis.product");
    SlotFactors result;
    for (TypedValue<axis::AxisFactorType> factor : *factors) {
      FailureOr<TypedValue<axis::AxisTypeInterface>> provenance =
          axis::getFactorProvenanceAxis(factor);
      if (succeeded(provenance) &&
          isa<LogicalMeshAxisType>(provenance->getType())) {
        auto decided = bindings.find(*provenance);
        assert(decided != bindings.end() &&
               "every logical axis a slot uses has been decided");
        assert(axis::getFactorExtent(factor) ==
                   axis::getAxisExtent(*provenance) &&
               "a logical factor covers its whole axis before binding");
        [[maybe_unused]] int64_t decidedExtent = 1;
        for (TypedValue<axis::AxisFactorType> decidedFactor : decided->second)
          decidedExtent *= axis::getFactorExtent(decidedFactor);
        assert(decidedExtent == axis::getAxisExtent(*provenance) &&
               "the decided factors of a logical axis cover its extent");
        for (TypedValue<axis::AxisFactorType> decidedFactor : decided->second) {
          FailureOr<SlotFactor> read = readFactor(decidedFactor);
          if (failed(read))
            return failure();
          result.push_back(*read);
        }
        continue;
      }
      FailureOr<SlotFactor> read = readFactor(factor);
      if (failed(read))
        return failure();
      result.push_back(*read);
    }
    return result;
  };
}

//===----------------------------------------------------------------------===//
// The prepared program
//===----------------------------------------------------------------------===//

namespace {

// How many paths of calls from the program's entry points reach each function.
class CallPathCounter {
public:
  // Fails, with an error, on a module without a main function, or at the
  // call that closes a call cycle.
  static FailureOr<DenseMap<Operation *, int64_t>> count(ModuleOp module) {
    CallPathCounter counter;
    DenseMap<Operation *, int64_t> paths;
    // The entry point is main, run once.
    Operation *main = SymbolTable::lookupSymbolIn(module, kEntryFunctionName);
    if (!main)
      return module.emitError()
             << "the prepared program needs a function @" << kEntryFunctionName;
    if (failed(counter.visit(main)))
      return failure();
    paths[main] += 1;
    // Callers finish after their callees, so the reverse of the finishing order
    // has every caller before its callees.
    for (Operation *function : llvm::reverse(counter.finished))
      for (Operation *callee : counter.callees[function]) {
        int64_t callerPaths = paths.lookup(function);
        paths[callee] += callerPaths;
      }
    return paths;
  }

private:
  enum class State { InProgress, Done };

  FailureOr<Operation *> visitCallee(DistributedCallOp call) {
    Operation *callee = call.resolveCallable();
    assert(isa_and_nonnull<FunctionOpInterface>(callee) &&
           "the verifier resolves every call to a function");
    auto state = states.find(callee);
    if (state != states.end() && state->second == State::InProgress)
      return call->emitError() << "call cycle through "
                               << SymbolTable::getSymbolName(callee).getValue();
    if (state == states.end() && failed(visit(callee)))
      return failure();
    return callee;
  }

  LogicalResult visit(Operation *function) {
    states[function] = State::InProgress;
    WalkResult walked = function->walk([&](DistributedCallOp call) {
      FailureOr<Operation *> callee = visitCallee(call);
      if (failed(callee))
        return WalkResult::interrupt();
      callees[function].push_back(*callee);
      return WalkResult::advance();
    });
    if (walked.wasInterrupted())
      return failure();
    states[function] = State::Done;
    finished.push_back(function);
    return success();
  }

  DenseMap<Operation *, State> states;
  DenseMap<Operation *, SmallVector<Operation *>> callees;
  SmallVector<Operation *> finished;
};

} // namespace

FailureOr<PreparedProgram> PreparedProgram::build(ModuleOp module) {
  FailureOr<CostSetup> setup = resolveCostSetup(module);
  if (failed(setup))
    return failure();
  FailureOr<DenseMap<Operation *, int64_t>> paths =
      CallPathCounter::count(module);
  if (failed(paths))
    return failure();

  PreparedProgram program{
      *setup, meshCostParamsFromPhysicalMesh(setup->mesh), {}, {}};
  auto multiplicityOf = [&](Operation *op) -> int64_t {
    auto function = op->getParentOfType<FunctionOpInterface>();
    return function ? paths->lookup(function) : 1;
  };
  module.walk([&](Operation *op) {
    int64_t multiplicity = multiplicityOf(op);
    if (multiplicity == 0)
      return;
    if (auto kernel = dyn_cast<DistributedKernelOp>(op))
      program.kernels.push_back(
          {kernel, multiplicity, KernelFingerprint::of(kernel)});
    else if (auto collective = dyn_cast<DistributedCollectiveOp>(op))
      program.edges.push_back({collective, multiplicity});
  });
  return program;
}

//===----------------------------------------------------------------------===//
// Reading and pricing parts
//===----------------------------------------------------------------------===//

namespace {

FailureOr<KernelPart> partOfReading(const KernelReading &reading,
                                    int64_t multiplicity) {
  FailureOr<TermAssignment> assignment =
      assignmentFromIR(reading.kernel, reading);
  if (failed(assignment))
    return failure();
  KernelPart part;
  part.kernel = reading.kernel;
  part.multiplicity = multiplicity;
  part.slots = reading.slots;
  part.assignment = std::move(*assignment);
  part.canonicalSlots = canonicalSlots(reading);
  return part;
}

// KernelPart::touchedBytes of `part`.
std::optional<double> touchedBytesOf(const KernelPart &part) {
  DistributedKernelOp kernel = part.kernel;
  Block &body = kernel.getBody().front();
  double bytes = 0;
  auto add = [&](ArrayRef<TensorAssignment> assignments, ValueRange values) {
    for (auto [assignment, value] : llvm::zip_equal(assignments, values)) {
      std::optional<double> tensorBytes = staticTensorBytes(getLocalType(
          assignment,
          cast<RankedTensorType>(value.getType()).getElementType()));
      if (!tensorBytes)
        return false;
      bytes += *tensorBytes;
    }
    return true;
  };
  if (!add(part.assignment.inputs, body.getArguments()) ||
      !add(part.assignment.outputs, body.getTerminator()->getOperands()))
    return std::nullopt;
  return bytes;
}

} // namespace

FailureOr<KernelPart> readKernelPart(DistributedKernelOp kernel,
                                     int64_t multiplicity, SlotResolver resolve,
                                     PhysicalMeshOp programMesh,
                                     KernelCostQuery *query,
                                     const KernelFingerprint *fingerprint) {
  FailureOr<KernelReading> reading =
      meshFromKernel(kernel, resolve, programMesh);
  if (failed(reading))
    return failure();
  FailureOr<KernelPart> part = partOfReading(*reading, multiplicity);
  if (failed(part) || !query)
    return part;
  part->cost = query->price(kernel, *reading, fingerprint);
  if (part->cost.latency)
    part->touchedBytes = touchedBytesOf(*part);
  return part;
}

std::string meshParamsKey(const MeshCostParams &params) {
  std::string text;
  llvm::raw_string_ostream os(text);
  os << "extents ";
  llvm::interleaveComma(params.axisExtents, os);
  os << " bandwidth ";
  // Full precision, so parameters that differ in a late digit don't share a
  // key.
  llvm::interleaveComma(params.bandwidth, os, [&](double bandwidth) {
    os << llvm::format("%.17g", bandwidth);
  });
  os << " round latency ";
  llvm::interleaveComma(params.roundLatency, os);
  os << " launch " << params.launchLatency;
  // Topologies are named only when some axis is not a switch, so a mesh that
  // declares every axis a switch shares the key of one that declares none.
  if (llvm::any_of(params.topology, [](AxisTopology topology) {
        return topology != AxisTopology::Switch;
      })) {
    os << " topology ";
    llvm::interleaveComma(params.topology, os, [&](AxisTopology topology) {
      os << toString(topology);
    });
  }
  return text;
}

CostCache::CollectiveEntry
priceNormalized(const NormalizedCollective &normalized,
                const MeshCostParams &params, MLIRContext *context,
                bool &cached) {
  CostCache &cache = getCostCache(context);
  // The description has the payload in bytes; the plan also depends on the
  // element width, which decides how an atom may split the payload.
  std::string key = describeNormalizedCollective(normalized) +
                    "element bytes " + std::to_string(normalized.elementBytes) +
                    meshParamsKey(params);
  if (std::optional<CostCache::CollectiveEntry> entry =
          cache.lookupCollective(key)) {
    cached = true;
    return *entry;
  }
  cached = false;
  CostCache::CollectiveEntry entry;
  std::string reason;
  std::optional<std::vector<PrimitiveStep>> chain =
      plan(normalized, params, reason);
  if (chain) {
    entry.cost = 0;
    for (const PrimitiveStep &step : *chain)
      *entry.cost += step.isolatedDuration();
    entry.steps =
        std::make_shared<const std::vector<PrimitiveStep>>(std::move(*chain));
  } else {
    entry.unplannable = reason;
  }
  cache.insertCollective(key, entry);
  return entry;
}

namespace {

// The part of `edge`, on the program's only PhysicalMesh `programMesh`, or
// nullopt when it is an identity. A part whose reduction the per-device
// lowering can't carry has no normal form and says why in `unplannable`. Fails,
// with an error, when its layouts can't be read or the collective can't be
// normalized.
FailureOr<std::optional<CollectivePart>>
readCollectivePart(const PreparedProgram::Edge &edge, SlotResolver resolve,
                   PhysicalMeshOp programMesh,
                   const MeshCostParams &meshParams) {
  DistributedCollectiveOp collective = edge.op;
  FailureOr<CollectiveLayouts> layouts =
      collectiveLayouts(collective, resolve, programMesh);
  if (failed(layouts))
    return failure();
  if (sameTensorAssignment(layouts->input, layouts->output) &&
      layouts->reducedDigits.empty())
    return std::optional<CollectivePart>();

  std::optional<RelayoutReduction> reduction;
  if (!layouts->reducedDigits.empty()) {
    // A reduction the per-device lowering can't carry is a property of this
    // leaf's part, recorded like an unplannable collective.
    Region *body = nullptr;
    {
      ErrorCollector errors(collective.getContext(),
                            "the reduction can't be carried");
      body = getCarriedReductionBody(collective, resolve);
      if (!body) {
        CollectivePart part;
        part.collective = collective;
        part.multiplicity = edge.multiplicity;
        part.layouts = std::move(*layouts);
        part.unplannable = errors.str();
        return std::optional<CollectivePart>(std::move(part));
      }
    }
    reduction.emplace(layouts->reducedDigits, *body);
  }
  Type elementType =
      cast<RankedTensorType>(collective.getInputObject().getType())
          .getElementType();
  FailureOr<std::optional<NormalizedCollective>> normalized =
      collectiveFromLayouts(programMesh, layouts->mesh, layouts->input,
                            layouts->output, elementType, collective.getLoc(),
                            reduction);
  if (failed(normalized))
    return failure();
  assert(*normalized && "a collective that isn't an identity moves something");

  CollectivePart part;
  part.collective = collective;
  part.multiplicity = edge.multiplicity;
  part.layouts = std::move(*layouts);
  part.normalized = std::move(**normalized);
  CostCache::CollectiveEntry priced = priceNormalized(
      part.normalized, meshParams, collective.getContext(), part.cached);
  part.cost = priced.cost;
  part.steps = std::move(priced.steps);
  part.unplannable = std::move(priced.unplannable);
  return std::optional<CollectivePart>(std::move(part));
}

} // namespace

FailureOr<std::optional<CollectivePart>>
readEdgePart(const PreparedProgram &program, size_t index,
             SlotResolver resolve) {
  return readCollectivePart(program.edges[index], resolve, program.setup.mesh,
                            program.meshParams);
}

std::optional<std::pair<int64_t, int64_t>> getManifestedTerm(Operation *op) {
  if (auto collective = dyn_cast<DistributedCollectiveOp>(op))
    op = *collective.getAsyncHandle().user_begin();
  auto tag = op->getAttrOfType<DenseI64ArrayAttr>(kDerivationTermAttrName);
  if (!tag)
    return std::nullopt;
  assert(tag.size() == 2 && "a manifested part names its unit and term");
  return std::make_pair(tag[0], tag[1]);
}

FailureOr<LeafParts> leafParts(const PreparedProgram &program,
                               KernelCostQuery &query, SlotResolver resolve) {
  LeafParts parts;
  for (const PreparedProgram::Kernel &prepared : program.kernels) {
    FailureOr<KernelPart> part =
        readKernelPart(prepared.op, prepared.multiplicity, resolve,
                       program.setup.mesh, &query, &prepared.fingerprint);
    if (failed(part))
      return failure();
    parts.kernels.push_back(std::move(*part));
  }
  for (auto [index, edge] : llvm::enumerate(program.edges)) {
    FailureOr<std::optional<CollectivePart>> part =
        readEdgePart(program, index, resolve);
    if (failed(part))
      return failure();
    if (getManifestedTerm(edge.op))
      parts.manifestedEdges.push_back(index);
    if (*part)
      parts.collectives.push_back(std::move(**part));
    else
      parts.identityEdges.push_back(index);
  }
  return parts;
}

std::vector<const CollectivePart *> collectivesByEdge(const LeafParts &parts) {
  assert(llvm::is_sorted(parts.identityEdges) &&
         "leafParts lists identity edges in edge order");
  size_t numEdges = parts.collectives.size() + parts.identityEdges.size();
  std::vector<const CollectivePart *> byEdge;
  byEdge.reserve(numEdges);
  const CollectivePart *nextCollective = parts.collectives.data();
  const size_t *nextIdentity = parts.identityEdges.begin();
  for (size_t index : llvm::seq(numEdges)) {
    if (nextIdentity != parts.identityEdges.end() && *nextIdentity == index) {
      byEdge.push_back(nullptr);
      ++nextIdentity;
    } else {
      byEdge.push_back(nextCollective++);
    }
  }
  return byEdge;
}

LeafPartsView::LeafPartsView(std::vector<Kernel> kernels,
                             std::vector<Edge> edges,
                             ArrayRef<size_t> manifestedEdges)
    : kernelCores(std::move(kernels)), edgeCores(std::move(edges)),
      manifested(manifestedEdges) {}

LeafPartsView::LeafPartsView(const LeafParts &parts)
    : manifested(parts.manifestedEdges) {
  kernelCores.reserve(parts.kernels.size());
  for (const KernelPart &part : parts.kernels)
    kernelCores.push_back({&part});
  for (const CollectivePart *part : collectivesByEdge(parts))
    edgeCores.push_back({part});
}

LeafPartsView LeafPartsView::owning(LeafParts parts) {
  auto owned = std::make_unique<const LeafParts>(std::move(parts));
  LeafPartsView view(*owned);
  view.owned = std::move(owned);
  return view;
}

// A derivation unit's price is a kernel latency that includes its relayout
// terms' collective costs, so those land in `kernels` here, not in
// `collectives`; the lowered program has them as edge collectives, so the
// breakdown of check-parts' lowered sums differs.
LeafCost sumLeafCost(const LeafPartsView &parts) {
  LeafCost cost;
  for (const LeafPartsView::Kernel &kernel : parts.kernels()) {
    const KernelCore &part = *kernel.core;
    if (!part.cost.latency) {
      if (cost.unpriceable.empty())
        cost.unpriceable = "kernel at " +
                           mlir::debugString(part.kernel->getLoc()) +
                           " can't be priced: " + part.cost.rejection;
      continue;
    }
    cost.kernels += part.multiplicity * *part.cost.latency;
  }
  for (const LeafPartsView::Edge &edge : parts.edges()) {
    if (!edge.core)
      continue;
    const EdgeCore &part = *edge.core;
    if (!part.cost) {
      if (cost.unpriceable.empty())
        cost.unpriceable = "collective at " +
                           mlir::debugString(part.collective->getLoc()) +
                           " can't be planned: " + part.unplannable;
      continue;
    }
    cost.collectives += part.multiplicity * *part.cost;
  }
  return cost;
}

//===----------------------------------------------------------------------===//
// Comparison
//===----------------------------------------------------------------------===//

namespace {

std::string describeSlots(ArrayRef<SlotFactors> slots) {
  std::string text;
  llvm::raw_string_ostream os(text);
  for (const SlotFactors &slot : slots) {
    os << "[";
    llvm::interleave(
        slot, os,
        [&](const SlotFactor &factor) {
          switch (factor.kind) {
          case Kind::Physical:
            os << "axis" << factor.axis << " stride " << factor.stride << " x"
               << factor.extent;
            break;
          case Kind::DeviceLocal:
            os << "local x" << factor.extent;
            break;
          case Kind::Replication:
            os << "replicated x" << factor.extent;
            break;
          }
        },
        ", ");
    os << "]";
  }
  return text;
}

template <typename T>
void expectEqual(SmallVectorImpl<std::string> &mismatches, StringRef what,
                 const T &leaf, const T &bound) {
  if (leaf != bound) {
    std::string text;
    llvm::raw_string_ostream os(text);
    os << what << ": leaf " << leaf << ", bound " << bound;
    mismatches.push_back(std::move(text));
  }
}

// The physical axes of `steps`' atoms, each followed by a space.
std::string describeStepAxes(const std::vector<PrimitiveStep> *steps) {
  std::string text;
  llvm::raw_string_ostream os(text);
  if (steps)
    for (const PrimitiveStep &step : *steps)
      for (const StepAtom &atom : step.atoms)
        os << atom.axis << " ";
  return text;
}

// A recorded cut (a unit term's, or a term kernel's pieces) as text: per
// piece its kind, latency, form, its steps' atom axes and what it reads, then
// the outputs' sources.
std::string describeCut(const CostCache::UnitEntry::Cut &cut) {
  using Piece = CostCache::UnitEntry::Piece;
  std::string text;
  llvm::raw_string_ostream os(text);
  auto printRead = [&](const Piece::Read &read) {
    switch (read.kind) {
    case Piece::Read::Kind::TermInput:
      os << " input " << read.index;
      return;
    case Piece::Read::Kind::PartitionId:
      os << " partition-id";
      return;
    case Piece::Read::Kind::PieceOutput:
      os << " piece " << read.index << "#" << read.result;
      return;
    case Piece::Read::Kind::CopiedOp:
      os << " copied " << read.copiedOp;
      return;
    }
  };
  for (const Piece &piece : cut.pieces) {
    os << (piece.kind == Piece::Kind::Run          ? "run"
           : piece.kind == Piece::Kind::Collective ? "collective"
                                                   : "communication")
       << " " << piece.latency << " " << piece.form << " ["
       << describeStepAxes(piece.steps.get()) << "] reads";
    llvm::for_each(piece.reads, printRead);
    os << "; ";
  }
  os << "outputs";
  llvm::for_each(cut.outputs, printRead);
  return text;
}

} // namespace

std::string describeSteps(const std::vector<PrimitiveStep> *steps) {
  if (!steps)
    return "none";
  std::string text;
  llvm::raw_string_ostream os(text);
  auto printNumbers = [&](ArrayRef<double> numbers) {
    os << "[";
    llvm::interleaveComma(numbers, os, [&](double number) {
      os << llvm::format("%.17g", number);
    });
    os << "]";
  };
  for (const PrimitiveStep &step : *steps) {
    os << toString(step.kind) << " atoms";
    for (const StepAtom &atom : step.atoms)
      os << " (" << atom.axis << ", " << atom.stride << ", " << atom.extent
         << ")";
    os << " payload " << step.payloadIn << " -> " << step.payloadOut
       << " latency " << step.latency << " volume ";
    printNumbers(step.volume);
    os << " rho ";
    printNumbers(step.rho);
    os << " transfer " << llvm::format("%.17g", step.transferTime) << "; ";
  }
  return text;
}

namespace {

// Appends the differences between two kernel cores: everything a core holds
// except the touched bytes, which describeKernelCoreMismatch adds.
void describeKernelPriceMismatch(SmallVectorImpl<std::string> &mismatches,
                                 const KernelCore &leaf,
                                 const KernelCore &bound) {
  expectEqual(mismatches, "canonical slots", leaf.canonicalSlots,
              bound.canonicalSlots);
  expectEqual(mismatches, "multiplicity", leaf.multiplicity,
              bound.multiplicity);
  expectEqual(mismatches, "latency", leaf.cost.latency.value_or(-1),
              bound.cost.latency.value_or(-1));
  expectEqual(mismatches, "rejection", leaf.cost.rejection,
              bound.cost.rejection);
  expectEqual(mismatches, "refused", leaf.cost.refused, bound.cost.refused);
  if (leaf.cost.pieces || bound.cost.pieces)
    expectEqual(mismatches, "pieces",
                leaf.cost.pieces ? describeCut(*leaf.cost.pieces) : "none",
                bound.cost.pieces ? describeCut(*bound.cost.pieces) : "none");
  if (leaf.cost.unit && bound.cost.unit) {
    const CostCache::UnitEntry &leafUnit = *leaf.cost.unit;
    const CostCache::UnitEntry &boundUnit = *bound.cost.unit;
    auto planText = [](const CostCache::UnitEntry &unit) -> std::string {
      return unit.segmentPlan ? *unit.segmentPlan : "none";
    };
    expectEqual(mismatches, "unit plan", planText(leafUnit),
                planText(boundUnit));
    // Per term, its kind, latency, the physical axes of its steps' atoms,
    // its pieces, its cut and what it reads.
    auto termsText = [](const CostCache::UnitEntry &unit) {
      std::string text;
      llvm::raw_string_ostream os(text);
      for (const CostCache::UnitEntry::Term &term : unit.terms) {
        os << term.kind << " " << term.latency << " ["
           << describeStepAxes(term.steps.get()) << "]";
        if (term.pieces)
          os << " pieces {" << describeCut(*term.pieces) << "}";
        if (term.cut)
          os << " cut {" << describeCut(*term.cut) << "}";
        if (term.reads)
          for (const CostCache::UnitEntry::Read &read : *term.reads)
            os << (read.kind == CostCache::UnitEntry::Read::Kind::Operand
                       ? " operand "
                       : " term ")
               << read.index;
        os << "; ";
      }
      return text;
    };
    expectEqual(mismatches, "unit terms", termsText(leafUnit),
                termsText(boundUnit));
  }
}

void describeEdgePriceMismatch(SmallVectorImpl<std::string> &mismatches,
                               const EdgeCore &leaf, const EdgeCore &bound) {
  expectEqual(mismatches, "normal form",
              describeNormalizedCollective(leaf.normalized),
              describeNormalizedCollective(bound.normalized));
  expectEqual(mismatches, "multiplicity", leaf.multiplicity,
              bound.multiplicity);
  expectEqual(mismatches, "cost", leaf.cost.value_or(-1),
              bound.cost.value_or(-1));
  expectEqual(mismatches, "unplannable", leaf.unplannable, bound.unplannable);
}

} // namespace

SmallVector<std::string> describeKernelMismatch(const KernelPart &leaf,
                                                const KernelPart &bound) {
  SmallVector<std::string> mismatches;
  if (leaf.slots != bound.slots)
    mismatches.push_back("slot factors: leaf " + describeSlots(leaf.slots) +
                         ", bound " + describeSlots(bound.slots));
  if (!sameTermAssignment(leaf.assignment, bound.assignment))
    mismatches.push_back("kernel assignment differs");
  describeKernelPriceMismatch(mismatches, leaf, bound);
  return mismatches;
}

SmallVector<std::string> describeKernelCoreMismatch(const KernelCore &leaf,
                                                    const KernelCore &bound) {
  SmallVector<std::string> mismatches;
  describeKernelPriceMismatch(mismatches, leaf, bound);
  if (leaf.touchedBytes != bound.touchedBytes)
    mismatches.push_back(
        "touched bytes: " +
        (leaf.touchedBytes ? std::to_string(*leaf.touchedBytes) : "none") +
        " against " +
        (bound.touchedBytes ? std::to_string(*bound.touchedBytes) : "none"));
  return mismatches;
}

SmallVector<std::string>
describeCollectiveMismatch(const CollectivePart &leaf,
                           const CollectivePart &bound) {
  SmallVector<std::string> mismatches;
  auto asTerm = [](const CollectivePart &part) {
    return TermAssignment{
        part.layouts.mesh, {part.layouts.input}, {part.layouts.output}};
  };
  if (!sameTermAssignment(asTerm(leaf), asTerm(bound)))
    mismatches.push_back("layouts differ");
  if (leaf.layouts.reducedDigits != bound.layouts.reducedDigits)
    mismatches.push_back("reduced digits differ");
  describeEdgePriceMismatch(mismatches, leaf, bound);
  return mismatches;
}

SmallVector<std::string> describeEdgeCoreMismatch(const EdgeCore &leaf,
                                                  const EdgeCore &bound) {
  SmallVector<std::string> mismatches;
  describeEdgePriceMismatch(mismatches, leaf, bound);
  return mismatches;
}

namespace {

// The kernels and edges one unit's plan became, by the index of the term
// each stands for (an edge's first relayout).
struct ManifestedUnit {
  std::map<int64_t, const KernelPart *> kernels;
  std::map<int64_t, const CollectivePart *> edges;
};

// The printed assignment of the distributed.Term in the body of `kernel`, a
// manifested term kernel, read from its slots.
FailureOr<std::string> readTermAssignment(DistributedKernelOp kernel) {
  FailureOr<KernelReading> reading = meshFromKernel(kernel);
  if (failed(reading))
    return failure();
  auto terms = kernel.getBody().front().getOps<TermOp>();
  assert(llvm::hasSingleElement(terms) && "a term kernel holds one term");
  FailureOr<TermAssignment> assignment =
      assignmentFromIR(*terms.begin(), *reading);
  if (failed(assignment))
    return failure();
  return mlir::debugString(
      printTermAssignment(kernel.getContext(), *assignment));
}

// `assignment` without the mesh digits that no tensor holds. A collective's
// layouts list only the digits its neighbours' factors cut, while a plan's
// list every prime digit of the mesh, so the two agree on the held digits only.
TermAssignment withoutUnheldDigits(const TermAssignment &assignment) {
  size_t numDigits = assignment.mesh.digits.size();
  SmallVector<bool> isHeld(numDigits, false);
  for (const TensorAssignment &tensor : llvm::concat<const TensorAssignment>(
           assignment.inputs, assignment.outputs))
    for (size_t digit = 0; digit < numDigits; ++digit)
      isHeld[digit] |= tensor.layout[digit].has_value();
  TermAssignment result;
  result.mesh.symbol = assignment.mesh.symbol;
  for (size_t digit = 0; digit < numDigits; ++digit)
    if (isHeld[digit])
      result.mesh.digits.push_back(assignment.mesh.digits[digit]);
  auto keepHeld = [&](const TensorAssignment &tensor) {
    TensorAssignment kept = tensor;
    kept.layout.clear();
    for (size_t digit = 0; digit < numDigits; ++digit)
      if (isHeld[digit])
        kept.layout.push_back(tensor.layout[digit]);
    return kept;
  };
  for (const TensorAssignment &tensor : assignment.inputs)
    result.inputs.push_back(keepHeld(tensor));
  for (const TensorAssignment &tensor : assignment.outputs)
    result.outputs.push_back(keepHeld(tensor));
  return result;
}

// What differs between `term`, a priced term other than a relayout, and
// `kernel`, the term kernel its plan became: the kernel must lower, cost what
// the term was priced at, and its term read the priced assignment exactly.
// Appends to `mismatches`, naming the term `name`.
//
// A unit's term is priced as its kernel, glue included
// (KernelCostQuery::priceUnitTerm), so the two costs are the same pricing of
// the same kernel. They are compared up to pricesAgree's tolerance: under
// atom keys the term's price may come from another placement's kernel, equal
// to this one's only by the assumption stated in AtomKeys.h.
void describeTermKernelMismatch(const std::string &name,
                                const CostCache::UnitEntry::Term &term,
                                const KernelPart &kernel,
                                SmallVector<std::string> &mismatches) {
  if (!kernel.cost.latency)
    mismatches.push_back(
        name + "'s kernel can't be lowered: " + kernel.cost.rejection);
  else if (!lns::pricesAgree(*kernel.cost.latency, term.latency))
    mismatches.push_back(name + "'s kernel costs " +
                         std::to_string(*kernel.cost.latency) + ", priced " +
                         std::to_string(term.latency));
  FailureOr<std::string> assignment = readTermAssignment(kernel.kernel);
  if (failed(assignment))
    mismatches.push_back(name + "'s assignment can't be read");
  else if (*assignment != term.assignment)
    mismatches.push_back(name + "'s kernel holds assignment " + *assignment +
                         ", priced " + term.assignment);
}

// What differs between the sparse unit `leaf` priced and the kernels and edges
// its segment plan became in the bound program.
//
// How entry and manifest line up:
// - the entry lists the plan's input-end relayouts, one per operand, its
//   terms in plan order (handoff relayouts among them) and its output-end
//   relayouts, one per result (lns::PricedPlan);
// - the manifest tags each term kernel and handoff edge with the term's plan
//   index, input end `k`'s edge with the plan's term count plus `k`, and
//   output end `r`'s with the term count plus the operand count plus `r`.
//
// What is checked:
// - a sparse relayout carries no assignment, so its layouts aren't compared.
//   Its edge must be there exactly when the relayout moves something (has
//   steps), run as often as the unit and cost what it was priced at;
// - every other term is checked as a fixed plan's, by
//   describeTermKernelMismatch.
SmallVector<std::string>
describeSparseUnitMismatch(const KernelPart &leaf,
                           const ManifestedUnit &bound) {
  SmallVector<std::string> mismatches;
  ArrayRef<CostCache::UnitEntry::Term> terms = leaf.cost.unit->terms;
  auto isRelayoutTerm = [](const CostCache::UnitEntry::Term &term) {
    return isRelayout(term.kind);
  };
  // A sparse entry lists an end relayout per operand, its plan's terms, then
  // an end relayout per result.
  DistributedKernelOp unit = leaf.kernel;
  int64_t numInputEnds = unit.getArguments().size();
  int64_t numOutputEnds = unit.getNumResults();
  int64_t numPlanTerms = terms.size() - numInputEnds - numOutputEnds;
  assert(numPlanTerms > 0 &&
         llvm::all_of(terms.take_front(numInputEnds), isRelayoutTerm) &&
         llvm::all_of(terms.take_back(numOutputEnds), isRelayoutTerm) &&
         "a sparse entry lists an end relayout per operand and per result");

  size_t numKernels = 0, numEdges = 0;
  auto multiplicityOf = [&](auto *part, const std::string &name) {
    if (part->multiplicity != leaf.multiplicity)
      mismatches.push_back(name + " runs a different number of times");
  };
  auto checkEdge = [&](const std::string &name,
                       const CostCache::UnitEntry::Term &term, int64_t tag) {
    auto found = bound.edges.find(tag);
    if (!term.steps) {
      if (found != bound.edges.end())
        mismatches.push_back(name + " moves nothing but has an edge");
      return;
    }
    if (found == bound.edges.end()) {
      mismatches.push_back(name + " has no edge");
      return;
    }
    ++numEdges;
    const CollectivePart &edge = *found->second;
    multiplicityOf(&edge, name);
    if (!edge.layouts.reducedDigits.empty())
      mismatches.push_back(name + "'s edge reduces");
    // Under atom keys a relayout's price may come from another placement's
    // collective (relayoutAtomKey), so the costs agree up to pricesAgree.
    if (!edge.cost || !lns::pricesAgree(*edge.cost, term.latency))
      mismatches.push_back(
          name + "'s edge costs " +
          (edge.cost ? std::to_string(*edge.cost) : edge.unplannable) +
          ", priced " + std::to_string(term.latency));
  };

  // An end's edge is tagged after the plan's terms, inputs first.
  for (int64_t end = 0; end < numInputEnds; ++end)
    checkEdge("input end " + std::to_string(end), terms[end],
              numPlanTerms + end);
  for (int64_t index = 0; index < numPlanTerms; ++index) {
    const CostCache::UnitEntry::Term &term = terms[numInputEnds + index];
    std::string name = "term " + std::to_string(index) + " (" + term.kind + ")";
    if (isRelayoutTerm(term)) {
      // The edge stands for this relayout alone: a segment plan puts no
      // relayout next to another edge (getRelayoutRejection).
      checkEdge(name, term, index);
      continue;
    }
    auto found = bound.kernels.find(index);
    if (found == bound.kernels.end()) {
      mismatches.push_back(name + " has no kernel");
      continue;
    }
    ++numKernels;
    multiplicityOf(found->second, name);
    describeTermKernelMismatch(name, term, *found->second, mismatches);
  }
  for (int64_t end = 0; end < numOutputEnds; ++end)
    checkEdge("output end " + std::to_string(end),
              terms[numInputEnds + numPlanTerms + end],
              numPlanTerms + numInputEnds + end);
  if (numKernels != bound.kernels.size() || numEdges != bound.edges.size())
    mismatches.push_back("the unit's plan became parts that no term stands "
                         "for");
  return mismatches;
}

// What differs between the unit `leaf` priced and the kernels and edges its
// plan became in the bound program.
// - Each term other than a relayout must be one kernel whose term reads the
//   priced assignment exactly, lowers, and costs the term's price
//   (describeTermKernelMismatch).
// - Each run of relayouts must be one edge moving the run's first input layout
//   to its last output layout, or none when the two agree; a run of one
//   relayout must cost what it was priced at.
// A sparse unit is compared by describeSparseUnitMismatch.
SmallVector<std::string> describeUnitMismatch(const KernelPart &leaf,
                                              const ManifestedUnit &bound) {
  const CostCache::UnitEntry &entry = *leaf.cost.unit;
  if (entry.source == CostCache::UnitEntry::Source::Sparse)
    return describeSparseUnitMismatch(leaf, bound);
  SmallVector<std::string> mismatches;
  MLIRContext *context = leaf.kernel->getContext();
  auto parse = [&](const std::string &text) {
    return cast<DictionaryAttr>(parseAttribute(text, context));
  };
  auto multiplicityOf = [&](auto *part, size_t term) {
    if (part->multiplicity != leaf.multiplicity)
      mismatches.push_back("term " + std::to_string(term) +
                           " runs a different number of times");
  };

  size_t numKernels = 0, numEdges = 0;
  for (size_t index = 0; index < entry.terms.size();) {
    const CostCache::UnitEntry::Term &term = entry.terms[index];
    std::string name = "term " + std::to_string(index) + " (" + term.kind + ")";
    if (!isRelayout(term.kind)) {
      auto found = bound.kernels.find(index);
      ++index;
      if (found == bound.kernels.end()) {
        mismatches.push_back(name + " has no kernel");
        continue;
      }
      ++numKernels;
      const KernelPart &kernel = *found->second;
      multiplicityOf(&kernel, index - 1);
      describeTermKernelMismatch(name, term, kernel, mismatches);
      continue;
    }

    size_t first = index;
    while (index < entry.terms.size() && isRelayout(entry.terms[index].kind))
      ++index;
    NamedAttrList merged(parse(entry.terms[first].assignment));
    merged.set("outputs",
               parse(entry.terms[index - 1].assignment).get("outputs"));
    DictionaryAttr expected = merged.getDictionary(context);
    auto found = bound.edges.find(first);
    if (expected.get("inputs") == expected.get("outputs")) {
      if (found != bound.edges.end())
        mismatches.push_back(name + " moves nothing but has an edge");
      continue;
    }
    if (found == bound.edges.end()) {
      mismatches.push_back(name + " has no edge");
      continue;
    }
    ++numEdges;
    const CollectivePart &edge = *found->second;
    multiplicityOf(&edge, first);
    FailureOr<TermAssignment> priced =
        parseTermAssignment(leaf.kernel, expected);
    assert(succeeded(priced) && "the cache records parseable assignments");
    DictionaryAttr layouts = printTermAssignment(
        context,
        withoutUnheldDigits(TermAssignment{
            edge.layouts.mesh, {edge.layouts.input}, {edge.layouts.output}}));
    DictionaryAttr pricedLayouts =
        printTermAssignment(context, withoutUnheldDigits(*priced));
    if (layouts != pricedLayouts)
      mismatches.push_back(name + "'s edge moves " +
                           mlir::debugString(layouts) + ", priced " +
                           mlir::debugString(pricedLayouts));
    if (!edge.layouts.reducedDigits.empty())
      mismatches.push_back(name + "'s edge reduces");
    if (index - first == 1 &&
        (!edge.cost || !lns::pricesAgree(*edge.cost, term.latency)))
      mismatches.push_back(
          name + "'s edge costs " +
          (edge.cost ? std::to_string(*edge.cost) : edge.unplannable) +
          ", priced " + std::to_string(term.latency));
  }
  if (numKernels != bound.kernels.size() || numEdges != bound.edges.size())
    mismatches.push_back("the unit's plan became parts that no term stands "
                         "for");
  return mismatches;
}

} // namespace

SmallVector<std::string> describePartsMismatch(const LeafParts &leaf,
                                               const LeafParts &bound) {
  SmallVector<std::string> mismatches;
  // The bound program's own parts, and its units' manifested ones.
  std::map<int64_t, ManifestedUnit> units;
  SmallVector<const KernelPart *> kernels;
  SmallVector<const CollectivePart *> collectives;
  // The bound program is the manifest's alone, which tags one kernel or edge
  // per term; only the per-device lowering, which it hasn't run, tags several.
  for (const KernelPart &part : bound.kernels) {
    if (auto term = getManifestedTerm(part.kernel)) {
      [[maybe_unused]] bool inserted =
          units[term->first].kernels.try_emplace(term->second, &part).second;
      assert(inserted && "the manifest tags one kernel per term");
    } else {
      kernels.push_back(&part);
    }
  }
  for (const CollectivePart &part : bound.collectives) {
    if (auto term = getManifestedTerm(part.collective)) {
      [[maybe_unused]] bool inserted =
          units[term->first].edges.try_emplace(term->second, &part).second;
      assert(inserted && "the manifest tags one edge per term");
    } else {
      collectives.push_back(&part);
    }
  }
  // Numbered as if the manifested edges weren't there.
  SmallVector<size_t> identityEdges;
  for (size_t index : bound.identityEdges)
    identityEdges.push_back(
        index - llvm::count_if(bound.manifestedEdges, [&](size_t manifested) {
          return manifested < index;
        }));
  size_t numUnits = llvm::count_if(leaf.kernels, [](const KernelPart &part) {
    return part.cost.unit.has_value();
  });
  if (leaf.kernels.size() - numUnits != kernels.size() ||
      numUnits != units.size() ||
      leaf.collectives.size() != collectives.size() ||
      leaf.identityEdges != identityEdges) {
    mismatches.push_back("the leaf and the bound program have different "
                         "kernels, units, collectives or identity edges");
    return mismatches;
  }
  const KernelPart *const *nextKernel = kernels.begin();
  auto nextUnit = units.begin();
  for (auto [index, part] : llvm::enumerate(leaf.kernels)) {
    std::string name = "kernel " + std::to_string(index) + " ";
    SmallVector<std::string> found =
        part.cost.unit ? describeUnitMismatch(part, (nextUnit++)->second)
                       : describeKernelMismatch(part, **nextKernel++);
    for (std::string &mismatch : found)
      mismatches.push_back(name + mismatch);
  }
  for (auto [index, collectives] :
       llvm::enumerate(llvm::zip_equal(leaf.collectives, collectives)))
    for (std::string &mismatch : describeCollectiveMismatch(
             std::get<0>(collectives), *std::get<1>(collectives)))
      mismatches.push_back("collective " + std::to_string(index) + " " +
                           mismatch);
  return mismatches;
}

//===----------------------------------------------------------------------===//
// JSON
//===----------------------------------------------------------------------===//

llvm::json::Value partsToJson(const LeafParts &parts) {
  auto typesToJson = [](ArrayRef<TensorAssignment> assignments,
                        ValueRange values) {
    llvm::json::Array types;
    for (auto [assignment, value] : llvm::zip_equal(assignments, values))
      types.push_back(mlir::debugString(getLocalType(
          assignment,
          cast<RankedTensorType>(value.getType()).getElementType())));
    return types;
  };

  llvm::json::Array kernels;
  for (const KernelPart &part : parts.kernels) {
    llvm::json::Object entry;
    entry["kind"] = part.cost.unit ? "unit" : "kernel";
    entry["location"] = mlir::debugString(part.kernel->getLoc());
    entry["multiplicity"] = part.multiplicity;
    entry["slots"] = part.canonicalSlots;
    DistributedKernelOp kernel = part.kernel;
    // The assignment is at the global shape of the body's arguments and
    // yielded values.
    Block &body = kernel.getBody().front();
    entry["local_inputs"] =
        typesToJson(part.assignment.inputs, body.getArguments());
    entry["local_outputs"] = typesToJson(part.assignment.outputs,
                                         body.getTerminator()->getOperands());
    llvm::json::Array bodyOps;
    for (Operation &op : body.without_terminator())
      bodyOps.push_back(op.getName().getStringRef().str());
    entry["body_ops"] = std::move(bodyOps);
    if (part.cost.latency) {
      entry["latency"] = *part.cost.latency;
      entry["cache"] = part.cost.cached ? "hit" : "miss";
    } else {
      entry["rejected"] = part.cost.rejection;
      entry["cache"] = "rejected";
    }
    // A unit's `latency` above is its total, relayout terms included; they are
    // reported here, not under `collectives`.
    if (part.cost.unit) {
      const CostCache::UnitEntry &unit = *part.cost.unit;
      llvm::json::Array terms;
      for (const CostCache::UnitEntry::Term &term : unit.terms)
        terms.push_back(llvm::json::Object{{"kind", term.kind},
                                           {"assignment", term.assignment},
                                           {"latency", term.latency}});
      entry["terms"] = std::move(terms);
      using Source = CostCache::UnitEntry::Source;
      entry["source"] = unit.source == Source::Fixed ? "fixed" : "sparse";
      if (unit.segmentPlan) {
        entry["plan"] = *unit.segmentPlan;
        entry["peak_replication"] = static_cast<int64_t>(unit.peakReplication);
        entry["peak_bytes"] = unit.peakBytes;
      }
    }
    kernels.push_back(std::move(entry));
  }

  llvm::json::Array collectives;
  for (const CollectivePart &part : parts.collectives) {
    llvm::json::Object entry;
    entry["kind"] = "collective";
    entry["location"] = mlir::debugString(part.collective->getLoc());
    entry["multiplicity"] = part.multiplicity;
    llvm::json::Array normalForm;
    SmallVector<StringRef> lines;
    std::string description = describeNormalizedCollective(part.normalized);
    StringRef(description).split(lines, '\n', -1, /*KeepEmpty=*/false);
    for (StringRef line : lines)
      normalForm.push_back(line.str());
    entry["normal_form"] = std::move(normalForm);
    if (part.cost) {
      entry["cost"] = *part.cost;
      entry["cache"] = part.cached ? "hit" : "miss";
    } else {
      entry["unplannable"] = part.unplannable;
      entry["cache"] = "rejected";
    }
    collectives.push_back(std::move(entry));
  }

  llvm::json::Array identityEdges;
  for (size_t index : parts.identityEdges)
    identityEdges.push_back(static_cast<int64_t>(index));
  llvm::json::Object result;
  result["kernels"] = std::move(kernels);
  result["collectives"] = std::move(collectives);
  result["identity_edges"] = std::move(identityEdges);
  return result;
}

} // namespace mlir::enzyme::distributed
