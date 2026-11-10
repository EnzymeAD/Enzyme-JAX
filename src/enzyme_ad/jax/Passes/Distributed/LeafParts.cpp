#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"

#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Support/DebugStringHelper.h"

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/CollectiveDecomposer.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/MeshCostMetadata.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/PerDeviceLowering.h"

#include "llvm/ADT/StringExtras.h"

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
        int64_t decidedExtent = 1;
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
  // Fails, with an error at the call that closes it, on a call cycle.
  static FailureOr<DenseMap<Operation *, int64_t>> count(ModuleOp module) {
    CallPathCounter counter;
    DenseMap<Operation *, int64_t> paths;
    // The entry point is main, run once.
    Operation *main = SymbolTable::lookupSymbolIn(module, kEntryFunctionName);
    assert(main && "a distributed program has a main function");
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
      program.kernels.push_back({kernel, multiplicity});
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

} // namespace

FailureOr<KernelPart> readKernelPart(DistributedKernelOp kernel,
                                     int64_t multiplicity, SlotResolver resolve,
                                     KernelCostQuery *query) {
  FailureOr<KernelReading> reading = meshFromKernel(kernel, resolve);
  if (failed(reading))
    return failure();
  FailureOr<KernelPart> part = partOfReading(*reading, multiplicity);
  if (succeeded(part) && query)
    part->cost = query->price(kernel, *reading);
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
  } else {
    entry.unplannable = reason;
  }
  cache.insertCollective(key, entry);
  return entry;
}

namespace {

// The part of `edge`, or nullopt when it is an identity. A part whose reduction
// the per-device lowering can't carry has no normal form and says why in
// `unplannable`. Fails, with an error, when its layouts can't be read or the
// collective can't be normalized.
FailureOr<std::optional<CollectivePart>>
readCollectivePart(const PreparedProgram::Edge &edge, SlotResolver resolve,
                   const MeshCostParams &meshParams) {
  DistributedCollectiveOp collective = edge.op;
  FailureOr<CollectiveLayouts> layouts = collectiveLayouts(collective, resolve);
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
  FailureOr<PhysicalMeshOp> mesh =
      resolveSymbolOpFromAttr<PhysicalMeshOp>(collective, layouts->mesh.symbol);
  assert(succeeded(mesh) && "the layouts' mesh symbol names a PhysicalMesh");
  Type elementType =
      cast<RankedTensorType>(collective.getInputObject().getType())
          .getElementType();
  FailureOr<std::optional<NormalizedCollective>> normalized =
      collectiveFromLayouts(*mesh, layouts->mesh, layouts->input,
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
  part.unplannable = std::move(priced.unplannable);
  return std::optional<CollectivePart>(std::move(part));
}

} // namespace

FailureOr<LeafParts> leafParts(const PreparedProgram &program,
                               KernelCostQuery &query, SlotResolver resolve) {
  LeafParts parts;
  for (const PreparedProgram::Kernel &prepared : program.kernels) {
    FailureOr<KernelPart> part =
        readKernelPart(prepared.op, prepared.multiplicity, resolve, &query);
    if (failed(part))
      return failure();
    parts.kernels.push_back(std::move(*part));
  }
  for (auto [index, edge] : llvm::enumerate(program.edges)) {
    FailureOr<std::optional<CollectivePart>> part =
        readCollectivePart(edge, resolve, program.meshParams);
    if (failed(part))
      return failure();
    if (*part)
      parts.collectives.push_back(std::move(**part));
    else
      parts.identityEdges.push_back(index);
  }
  return parts;
}

// A derivation unit's price is a kernel latency that includes its relayout
// terms' collective costs, so those land in `kernels` here, not in
// `collectives`. Once units are manifested into kernels and collectives the
// breakdown will disagree with the lowered sums, which is why check-parts
// skips unit candidates.
LeafCost sumLeafCost(const LeafParts &parts) {
  LeafCost cost;
  for (const KernelPart &part : parts.kernels) {
    if (!part.cost.latency) {
      if (cost.unpriceable.empty())
        cost.unpriceable = "kernel at " +
                           mlir::debugString(part.kernel->getLoc()) +
                           " can't be priced: " + part.cost.rejection;
      continue;
    }
    cost.kernels += part.multiplicity * *part.cost.latency;
  }
  for (const CollectivePart &part : parts.collectives) {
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

} // namespace

// A derivation unit is compared like any kernel, on its slots and its price.
// Its plan's terms aren't compared: until units are manifested, the bound
// program holds the same unit kernel, which prices through the same cache
// entry, so comparing its terms would compare the entry with itself.
SmallVector<std::string> describeKernelMismatch(const KernelPart &leaf,
                                                const KernelPart &bound) {
  SmallVector<std::string> mismatches;
  if (leaf.slots != bound.slots)
    mismatches.push_back("slot factors: leaf " + describeSlots(leaf.slots) +
                         ", bound " + describeSlots(bound.slots));
  if (!sameTermAssignment(leaf.assignment, bound.assignment))
    mismatches.push_back("kernel assignment differs");
  expectEqual(mismatches, "canonical slots", leaf.canonicalSlots,
              bound.canonicalSlots);
  expectEqual(mismatches, "multiplicity", leaf.multiplicity,
              bound.multiplicity);
  expectEqual(mismatches, "latency", leaf.cost.latency.value_or(-1),
              bound.cost.latency.value_or(-1));
  expectEqual(mismatches, "rejection", leaf.cost.rejection,
              bound.cost.rejection);
  return mismatches;
}

namespace {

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
  expectEqual(mismatches, "normal form",
              describeNormalizedCollective(leaf.normalized),
              describeNormalizedCollective(bound.normalized));
  expectEqual(mismatches, "multiplicity", leaf.multiplicity,
              bound.multiplicity);
  expectEqual(mismatches, "cost", leaf.cost.value_or(-1),
              bound.cost.value_or(-1));
  expectEqual(mismatches, "unplannable", leaf.unplannable, bound.unplannable);
  return mismatches;
}

} // namespace

SmallVector<std::string> describePartsMismatch(const LeafParts &leaf,
                                               const LeafParts &bound) {
  SmallVector<std::string> mismatches;
  if (leaf.kernels.size() != bound.kernels.size() ||
      leaf.collectives.size() != bound.collectives.size() ||
      leaf.identityEdges != bound.identityEdges) {
    mismatches.push_back("the leaf and the bound program have different "
                         "kernels, collectives or identity edges");
    return mismatches;
  }
  for (auto [index, kernels] :
       llvm::enumerate(llvm::zip_equal(leaf.kernels, bound.kernels)))
    for (std::string &mismatch :
         describeKernelMismatch(std::get<0>(kernels), std::get<1>(kernels)))
      mismatches.push_back("kernel " + std::to_string(index) + " " + mismatch);
  for (auto [index, collectives] :
       llvm::enumerate(llvm::zip_equal(leaf.collectives, bound.collectives)))
    for (std::string &mismatch : describeCollectiveMismatch(
             std::get<0>(collectives), std::get<1>(collectives)))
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
      llvm::json::Array terms;
      for (const CostCache::UnitEntry::Term &term : part.cost.unit->terms)
        terms.push_back(llvm::json::Object{{"kind", term.kind},
                                           {"assignment", term.assignment},
                                           {"latency", term.latency}});
      entry["terms"] = std::move(terms);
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
