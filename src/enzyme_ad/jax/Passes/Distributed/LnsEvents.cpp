#include "src/enzyme_ad/jax/Passes/Distributed/LnsEvents.h"

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/CollectiveIdentity.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LogicalAxisOverlap.h"

#include "mlir/Support/DebugStringHelper.h"

#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <memory>
#include <utility>

namespace mlir::enzyme::distributed::lns {

namespace {

using Step = ProgramOrder::Step;

// Walks main with each call's callee in place, numbering call instances in
// visiting order, and finds each step's producers as it goes. A value is looked
// up only after its producer was visited: IR order is a topological order
// within a block, and a callee's results are read only after its call was
// walked.
class OrderBuilder {
public:
  explicit OrderBuilder(DistributedFunctionOp main) {
    instances.push_back({nullptr, 0});
    walkBody(main, /*instance=*/0);
    Operation *terminator = main.getBody().front().getTerminator();
    addStep(Step::Kind::End, terminator, /*instance=*/0,
            terminator->getOperands());
  }

  ProgramOrder order;

private:
  struct Instance {
    // The call that opened the instance; null for main.
    DistributedCallOp call;
    // The instance the call runs in.
    unsigned caller;
  };

  // Kernels, collectives and calls sit directly in a function's body once
  // ClusterDistributedKernels ran, so nested regions are not walked; the
  // multiplicity check in build() catches one that isn't.
  void walkBody(DistributedFunctionOp function, unsigned instance) {
    // The instance's edge steps so far whose collective no earlier one
    // matches, by CollectiveIdentity's hash.
    llvm::DenseMap<llvm::hash_code, SmallVector<unsigned>> distinctEdges;
    for (Operation &op : function.getBody().front().without_terminator()) {
      if (auto kernel = dyn_cast<DistributedKernelOp>(op)) {
        addStep(Step::Kind::Kernel, kernel, instance, kernel.getArguments());
      } else if (auto collective = dyn_cast<DistributedCollectiveOp>(op)) {
        addStep(Step::Kind::Edge, collective, instance,
                collective.getInputObject());
        if (!isa<TensorType>(collective.getInputObject().getType()))
          continue;
        SmallVector<unsigned> &candidates =
            distinctEdges[identity.hash(collective)];
        const unsigned *found = llvm::find_if(candidates, [&](unsigned step) {
          return identity.equal(
              cast<DistributedCollectiveOp>(order.steps[step].op), collective);
        });
        if (found == candidates.end()) {
          candidates.push_back(order.steps.size() - 1);
          continue;
        }
        order.steps.back().sameEdge = *found;
        // An edge reading the merged edge's await then matches one reading
        // the kept edge's, as the lowering merges such chains whole.
        if (collective->hasOneUse() && order.steps[*found].op->hasOneUse())
          identity.alias(collective->user_begin()->getResult(0),
                         order.steps[*found].op->user_begin()->getResult(0));
      } else if (auto call = dyn_cast<DistributedCallOp>(op)) {
        unsigned callee = instances.size();
        instances.push_back({call, instance});
        calls[{instance, call}] = callee;
        ++callBorders;
        walkBody(cast<DistributedFunctionOp>(call.resolveCallable()), callee);
        ++callBorders;
      }
    }
  }

  void addStep(Step::Kind kind, Operation *op, unsigned instance,
               ValueRange operands) {
    Step step{kind, op, instance, {}, {}};
    step.callBorders = callBorders;
    for (Value operand : operands) {
      Producer producer = producerOf(operand, instance);
      auto found = llvm::find(step.inputs, producer);
      step.operandInputs.push_back(found - step.inputs.begin());
      if (found == step.inputs.end())
        step.inputs.push_back(producer);
    }
    steps[{instance, op}] = order.steps.size();
    order.steps.push_back(std::move(step));
  }

  // The step that produces `value` as call instance `instance` sees it.
  Producer producerOf(Value value, unsigned instance) {
    if (auto argument = dyn_cast<BlockArgument>(value)) {
      assert(isa<DistributedFunctionOp>(argument.getOwner()->getParentOp()) &&
             "steps read values of function bodies");
      Instance opened = instances[instance];
      if (!opened.call)
        return Producer{};
      return producerOf(opened.call.getArgOperands()[argument.getArgNumber()],
                        opened.caller);
    }

    Operation *op = value.getDefiningOp();
    if (isa<DistributedKernelOp, DistributedCollectiveOp>(op))
      return Producer{steps.at({instance, op}),
                      cast<OpResult>(value).getResultNumber()};
    if (auto toLocal = dyn_cast<DistributedCastGlobalToLocalOp>(op))
      return producerOf(toLocal.getInput(), instance);
    if (auto toGlobal = dyn_cast<DistributedCastLocalToGlobalOp>(op))
      return producerOf(toGlobal.getInput(), instance);
    if (auto anchor = dyn_cast<AnchorPartitioningOp>(op))
      return producerOf(anchor.getInput(), instance);
    if (auto await = dyn_cast<DistributedAwait>(op))
      return producerOf(await.getAsyncHandle(), instance);
    if (auto call = dyn_cast<DistributedCallOp>(op)) {
      auto callee = cast<DistributedFunctionOp>(call.resolveCallable());
      Operation *yield = callee.getBody().front().getTerminator();
      return producerOf(
          yield->getOperand(cast<OpResult>(value).getResultNumber()),
          calls.at({instance, call}));
    }
    // A constant or other value made outside the steps. An op with operands
    // here could carry a tensor from one step to another, and reading it as a
    // program input would hide that dependency.
    assert(op->getNumOperands() == 0 &&
           "a step reads a value computed outside the steps");
    return Producer{};
  }

  SmallVector<Instance> instances;
  CollectiveIdentity identity;
  // The call borders passed so far (Step::callBorders).
  unsigned callBorders = 0;
  // (call instance, kernel or collective) to its step index.
  llvm::DenseMap<std::pair<unsigned, Operation *>, unsigned> steps;
  // (caller instance, call) to the instance it opened.
  llvm::DenseMap<std::pair<unsigned, Operation *>, unsigned> calls;
};

#ifndef NDEBUG
// Whether each kernel and edge occurs in `order` exactly its multiplicity
// times, so that the rollout counts the work sumLeafCost counts.
bool countsMatch(const ProgramOrder &order, const PreparedProgram &prepared) {
  llvm::DenseMap<Operation *, int64_t> occurrences;
  for (const Step &step : order.steps)
    if (step.kind != Step::Kind::End)
      ++occurrences[step.op];
  size_t expected = prepared.kernels.size() + prepared.edges.size();
  if (occurrences.size() != expected)
    return false;
  return llvm::all_of(prepared.kernels,
                      [&](const PreparedProgram::Kernel &kernel) {
                        return occurrences.lookup(kernel.op) ==
                               kernel.multiplicity;
                      }) &&
         llvm::all_of(prepared.edges, [&](const PreparedProgram::Edge &edge) {
           return occurrences.lookup(edge.op) == edge.multiplicity;
         });
}
#endif

} // namespace

FailureOr<ProgramOrder> ProgramOrder::build(ModuleOp module) {
  auto main = module.lookupSymbol<DistributedFunctionOp>(kEntryFunctionName);
  if (!main)
    return module.emitError() << "program order needs a distributed function @"
                              << kEntryFunctionName;
  // Rejects call cycles before the walk, which would not end on one.
  FailureOr<PreparedProgram> prepared = PreparedProgram::build(module);
  if (failed(prepared))
    return failure();
  OrderBuilder builder(main);
  assert(countsMatch(builder.order, *prepared) &&
         "each kernel and edge occurs its multiplicity times");
  llvm::DenseMap<Operation *, unsigned> partIndex;
  for (auto [index, kernel] : llvm::enumerate(prepared->kernels))
    partIndex[kernel.op] = index;
  for (auto [index, edge] : llvm::enumerate(prepared->edges))
    partIndex[edge.op] = index;
  for (Step &step : builder.order.steps)
    if (step.kind != Step::Kind::End)
      step.part = partIndex.at(step.op);
  return std::move(builder.order);
}

std::vector<StepAxes> stepAxes(const ProgramOrder &order,
                               const DigitProgram &program) {
  llvm::DenseMap<Value, unsigned> indexOf;
  for (auto [index, axis] : llvm::enumerate(program.axes))
    indexOf[axis.value] = index;
  auto indicesOf = [&](ValueRange factorGroups) {
    SmallVector<unsigned> indices;
    for (TypedValue<LogicalMeshAxisType> axis :
         resolveLogicalAxes(factorGroups)) {
      auto found = indexOf.find(axis);
      assert(found != indexOf.end() &&
             "the digit program holds every logical axis a step reads");
      indices.push_back(found->second);
    }
    llvm::sort(indices);
    return indices;
  };

  std::vector<StepAxes> result;
  result.reserve(order.steps.size());
  for (const Step &step : order.steps) {
    StepAxes axes;
    switch (step.kind) {
    case Step::Kind::Kernel:
      axes.slots =
          indicesOf(cast<DistributedKernelOp>(step.op).getPartitioningAxes());
      break;
    case Step::Kind::Edge: {
      auto collective = cast<DistributedCollectiveOp>(step.op);
      axes.input = indicesOf(collective.getInputMesh());
      axes.output = indicesOf(collective.getOutputMesh());
      axes.reduced = indicesOf(collective.getReductionGroups());
      break;
    }
    case Step::Kind::End:
      break;
    }
    result.push_back(std::move(axes));
  }
  return result;
}

SmallVector<unsigned> meshDigitsOf(const Machine &machine,
                                   const PrimitiveStep &primitive,
                                   bool irregularStandIn) {
  SmallVector<unsigned> meshDigits;
  for (const StepAtom &atom : primitive.atoms) {
    axis::FactorCuts cuts = axis::getFactorCuts(atom.extent, atom.stride);
    [[maybe_unused]] uint64_t covered = 1, axisExtent = 1;
    for (unsigned meshDigit : llvm::seq<unsigned>(machine.digitLevel.size())) {
      if (machine.digitLevel[meshDigit] != atom.axis)
        continue;
      axisExtent *= machine.digitPrime[meshDigit];
      if (machine.digitStride[meshDigit] >= cuts.low &&
          machine.digitStride[meshDigit] < cuts.high) {
        covered *= machine.digitPrime[meshDigit];
        meshDigits.push_back(meshDigit);
      }
    }
    assert((irregularStandIn ? atom.stride == 1 && (covered >= atom.extent ||
                                                    covered == axisExtent)
                             : covered == atom.extent) &&
           "a step's atoms align with mesh digits, and an irregular group's "
           "stand-in reaches its extent or its whole axis");
  }
  llvm::sort(meshDigits);
  meshDigits.erase(std::unique(meshDigits.begin(), meshDigits.end()),
                   meshDigits.end());
  return meshDigits;
}

CommEvent commEventOf(const Machine &machine, const PrimitiveStep &primitive,
                      unsigned chainIndex, bool irregularStandIn) {
  return CommEvent{chainIndex,
                   primitive.kind,
                   primitive.latency,
                   primitive.volume,
                   meshDigitsOf(machine, primitive, irregularStandIn),
                   std::nullopt};
}

namespace {

// Builds the events step by step, keeping each step's output events per
// result: the events a reader of that result waits on. Every result of a
// kernel is read after its last event, of a term kernel with pieces after its
// own output's events (addTermPieces), and of a unit after its last term's
// output events in a chain-shaped plan; each result of a unit whose terms name
// their reads is read after its own output end (addUnitTerms). An edge's result
// is read after its last step, and an identity edge's after what it reads.
class EventBuilder {
public:
  EventBuilder(const ProgramOrder &order, const LeafPartsView &parts,
               const Machine &machine)
      : order(order), machine(machine), parts(parts) {
#ifndef NDEBUG
    for (const ProgramOrder::Step &step : order.steps) {
      Operation *partOp = nullptr;
      if (step.kind == ProgramOrder::Step::Kind::Kernel)
        partOp = parts.kernels()[step.part].core->kernel;
      else if (step.kind == ProgramOrder::Step::Kind::Edge)
        if (const EdgeCore *part = parts.edges()[step.part].core)
          partOp = part->collective;
      assert((!partOp || partOp == step.op) &&
             "the parts are of the order's program, in PreparedProgram order");
    }
#endif
  }

  EventList build() {
    for (auto [index, step] : llvm::enumerate(order.steps)) {
      SmallVector<unsigned> inputs = inputEvents(step);
      std::optional<std::string> infeasible;
      switch (step.kind) {
      case ProgramOrder::Step::Kind::Kernel:
        infeasible = addKernel(index, step, std::move(inputs));
        break;
      case ProgramOrder::Step::Kind::Edge:
        infeasible = addEdge(index, step, std::move(inputs));
        break;
      case ProgramOrder::Step::Kind::End:
        addOutputs(step, {addEvent(index, std::nullopt,
                                   KernelEvent{0, 0, std::move(inputs)})});
        break;
      }
      if (infeasible) {
        list.events.clear();
        list.sharedEvents = 0;
        list.sharedSeconds = 0;
        list.infeasible = std::move(infeasible);
        return std::move(list);
      }
    }
    return std::move(list);
  }

private:
  // The output events of the step's producers, in input order without
  // repeats; none for a program input.
  SmallVector<unsigned> inputEvents(const ProgramOrder::Step &step) const {
    SmallVector<unsigned> inputs;
    for (const Producer &producer : step.inputs) {
      if (producer.isProgramInput())
        continue;
      for (unsigned event : outputs[*producer.step][producer.result])
        if (!llvm::is_contained(inputs, event))
          inputs.push_back(event);
    }
    return inputs;
  }

  // Records every result of `step` as read through `events`: a step whose
  // results all come from the same events (a kernel priced whole or as a
  // chain, an edge, the end).
  void addOutputs(const ProgramOrder::Step &step,
                  SmallVector<unsigned> events) {
    outputs.emplace_back(step.op->getNumResults(), std::move(events));
  }

  unsigned addEvent(unsigned step, std::optional<unsigned> term,
                    std::variant<KernelEvent, CommEvent> body,
                    std::optional<unsigned> piece = std::nullopt) {
    list.events.push_back({step, term, std::move(body), piece});
    return list.events.size() - 1;
  }

  // The communication events of `chain` after `inputs`. Returns the events a
  // reader of the chain's result waits on, `inputs` for a null or empty chain.
  //
  // The chain moves one tensor, so it has at most one input event. An edge
  // reads one producer. A unit's relayout reads what its term reads: the
  // event before it in a chain-shaped plan (the kernel's inputs for the
  // first term, which holds for a unit with one operand), or the one tensor
  // its reads name (addUnitTerms). A term's collective piece reads one event,
  // a join when it reads several (addTermPieces).
  SmallVector<unsigned>
  addChain(unsigned step, std::optional<unsigned> term,
           const std::shared_ptr<const std::vector<PrimitiveStep>> &chain,
           SmallVector<unsigned> inputs,
           std::optional<unsigned> piece = std::nullopt) {
    if (!chain)
      return inputs;
    assert(inputs.size() <= 1 && "a collective reads one tensor");
    for (auto [chainIndex, primitive] : llvm::enumerate(*chain)) {
      std::optional<unsigned> supplier;
      if (!inputs.empty())
        supplier = inputs.front();
      CommEvent comm = commEventOf(machine, primitive, chainIndex);
      comm.supplier = supplier;
      inputs = {addEvent(step, term, std::move(comm), piece)};
    }
    return inputs;
  }

  // Whether `cut`, a kind term's pieces (CostCache::UnitEntry::Term::pieces)
  // or a term kernel's (KernelCost::pieces), holds a collective or a
  // communication op, so that its events are its pieces (addTermPieces). A
  // kind term or a kernel without such pieces is one kernel event at its
  // price.
  static bool
  hasPieceEvents(const std::shared_ptr<const CostCache::UnitEntry::Cut> &cut) {
    return cut && llvm::any_of(cut->pieces,
                               [](const CostCache::UnitEntry::Piece &piece) {
                                 return piece.kind !=
                                        CostCache::UnitEntry::Piece::Kind::Run;
                               });
  }

  // The events in `outputs` in order, without repeats.
  static SmallVector<unsigned>
  joinEvents(ArrayRef<SmallVector<unsigned>> outputs) {
    SmallVector<unsigned> events;
    for (ArrayRef<unsigned> output : outputs)
      for (unsigned event : output)
        if (!llvm::is_contained(events, event))
          events.push_back(event);
    return events;
  }

  // The events of `cut`, whose events are its pieces (hasPieceEvents): term
  // `term` of the unit at `step`, or with no term the term kernel at `step`.
  // Its input `i` is read after `inputEvents(i)`: a term's input, or a term
  // kernel's operand. Returns, per output of the cut, the events a reader of
  // it waits on.
  //
  // - Reads. Each piece waits on what it reads: its input's events for an
  //   input, an earlier piece's events for its result, nothing for the
  //   partition id or a copied op, which the piece computes itself.
  // - Events. A run is a kernel event of its own latency and bytes. A
  //   collective is its plan's steps, and a communication op its one step,
  //   after a kernel event of no time joining what it reads when that is
  //   several events, since a communication event has one supplier.
  // - Price. Alone the events take the term's price, the sum of its pieces',
  //   up to each step's rounding of its transfer time. Only the rollout sees
  //   the pieces: the search's estimates and charges see one term at that
  //   sum.
  //
  // A unit term's pieces name its kernel's operands as their term inputs. A
  // sparse plan's term records one read per input, and a term kernel's
  // operands each have their own producer, so either way a piece waits only
  // on the inputs it reads; a fixed plan's term has one input.
  //
  // - Sharing. For a term kernel, `kernelStep`, a collective piece that reads
  //   only an operand of the kernel shares the events of the first collective
  //   piece of the same normal form that read the same value (sharedKeyOf),
  //   and adds none: the lowering merges the two collectives into one
  //   (distributed-merge-identical-collectives), as two gathers of one table
  //   all-gather it once. Its events' alone time is counted in
  //   EventList::sharedSeconds instead.
  SmallVector<SmallVector<unsigned>>
  addTermPieces(unsigned step, std::optional<unsigned> term,
                const CostCache::UnitEntry::Cut &cut,
                function_ref<ArrayRef<unsigned>(unsigned)> inputEvents,
                const ProgramOrder::Step *kernelStep = nullptr) {
    using Read = CostCache::UnitEntry::Piece::Read;
    // Per piece so far, the events a reader of its results waits on.
    SmallVector<SmallVector<unsigned>> pieceOutputs;
    auto eventsOf = [&](const Read &read) -> SmallVector<unsigned> {
      switch (read.kind) {
      case Read::Kind::TermInput:
        return SmallVector<unsigned>(inputEvents(read.index));
      case Read::Kind::PieceOutput:
        assert(read.index < pieceOutputs.size() &&
               "a piece reads earlier pieces");
        return pieceOutputs[read.index];
      case Read::Kind::PartitionId:
      case Read::Kind::CopiedOp:
        return {};
      }
      llvm_unreachable("unknown read kind");
    };
    auto eventsOfAll = [&](ArrayRef<Read> reads) {
      SmallVector<unsigned> events;
      for (const Read &read : reads)
        for (unsigned event : eventsOf(read))
          if (!llvm::is_contained(events, event))
            events.push_back(event);
      return events;
    };

    for (auto [index, piece] : llvm::enumerate(cut.pieces)) {
      SmallVector<unsigned> waits = eventsOfAll(piece.reads);
      if (piece.kind == CostCache::UnitEntry::Piece::Kind::Run) {
        pieceOutputs.push_back({addEvent(
            step, term,
            KernelEvent{piece.latency, piece.touchedBytes, std::move(waits)},
            index)});
        continue;
      }
      std::optional<SharedKey> sharedKey;
      if (kernelStep &&
          piece.kind == CostCache::UnitEntry::Piece::Kind::Collective &&
          piece.reads.size() == 1 &&
          piece.reads.front().kind == Read::Kind::TermInput) {
        sharedKey =
            sharedKeyOf(*kernelStep, piece.reads.front().index, piece.form);
        auto found = sharedCollectives.find(*sharedKey);
        if (found != sharedCollectives.end()) {
          if (piece.steps)
            addShared(step, term, *piece.steps);
          pieceOutputs.push_back(found->second);
          continue;
        }
      }
      // A communication event has one supplier, so several reads are joined
      // by a kernel event of no time. The join is an operator, and operators
      // run one at a time in timeline order, so it also holds the
      // communication behind every earlier kernel in device order: no worse
      // than the term as one event.
      if (waits.size() > 1)
        waits = {
            addEvent(step, term, KernelEvent{0, 0, std::move(waits)}, index)};
      pieceOutputs.push_back(
          addChain(step, term, piece.steps, std::move(waits), index));
      if (sharedKey)
        sharedCollectives[*sharedKey] = pieceOutputs.back();
    }
    // A later relayout term, or an edge reading a term kernel's result, reads
    // each output through addChain, which takes one supplier, so each output
    // is made by at most one event. An output made by none passes through a
    // program input, as a term kernel that yields its own argument does, or
    // comes from a collective with an empty plan that reads only program
    // inputs.
    SmallVector<SmallVector<unsigned>> outputEvents =
        llvm::map_to_vector(cut.outputs, eventsOf);
    assert(llvm::all_of(
               outputEvents,
               [](ArrayRef<unsigned> events) { return events.size() <= 1; }) &&
           "each output is at most one event");
    return outputEvents;
  }

  // Counts `chain`, a collective the lowering merges into an identical
  // earlier one, as shared: its events' alone time goes to
  // EventList::sharedSeconds rather than into events.
  void addShared(unsigned step, std::optional<unsigned> term,
                 ArrayRef<PrimitiveStep> chain) {
    for (auto [chainIndex, primitive] : llvm::enumerate(chain)) {
      ++list.sharedEvents;
      list.sharedSeconds += aloneSeconds(
          machine,
          Event{step, term, commEventOf(machine, primitive, chainIndex)});
    }
  }

  // A term kernel's collective piece that reads one operand (sharedKeyOf):
  // the call instance, then the operand as an edge step or as a value, then
  // the collective's normal form.
  using SharedKey =
      std::tuple<unsigned, std::optional<unsigned>, Value, llvm::StringRef>;

  // The key of a collective of normal form `form` that the kernel at `step`
  // runs on its operand `operand`. Two such collectives merge only within one
  // block, so the key holds the call instance, and the operand as the kernel
  // reads it in its body: its value, or for an edge of the same instance the
  // first edge identical to it (Step::sameEdge), since the lowering's readers
  // of the two edges read the kept one.
  SharedKey sharedKeyOf(const ProgramOrder::Step &step, unsigned operand,
                        llvm::StringRef form) const {
    const Producer &producer = step.inputs[step.operandInputs[operand]];
    if (producer.step) {
      unsigned source = *producer.step;
      const ProgramOrder::Step &sourceStep = order.steps[source];
      if (sourceStep.kind == ProgramOrder::Step::Kind::Edge &&
          sourceStep.call == step.call)
        return {step.call, sourceStep.sameEdge.value_or(source), Value(), form};
    }
    return {step.call, std::nullopt,
            cast<DistributedKernelOp>(step.op).getArguments()[operand], form};
  }

  // The kernel operands' events of the kernel at `step`: per operand, its
  // producer result's output events; none for a program input.
  SmallVector<SmallVector<unsigned>>
  operandEvents(const ProgramOrder::Step &step) const {
    return llvm::map_to_vector(step.operandInputs, [&](unsigned input) {
      const Producer &producer = step.inputs[input];
      if (producer.isProgramInput())
        return SmallVector<unsigned>();
      return outputs[*producer.step][producer.result];
    });
  }

  std::optional<std::string> addKernel(unsigned index,
                                       const ProgramOrder::Step &step,
                                       SmallVector<unsigned> inputs) {
    const KernelCore &part = *parts.kernels()[step.part].core;
    if (!part.cost.latency)
      return "kernel at " + mlir::debugString(part.kernel->getLoc()) +
             " can't be priced: " + part.cost.rejection;
    assert(part.touchedBytes && "a kernel's local types are static and sized");
    double bytes = *part.touchedBytes;
    if (hasPieceEvents(part.cost.pieces)) {
      SmallVector<SmallVector<unsigned>> operands = operandEvents(step);
      outputs.push_back(addTermPieces(
          index, std::nullopt, *part.cost.pieces,
          [&](unsigned operand) -> ArrayRef<unsigned> {
            return operands[operand];
          },
          &step));
      return std::nullopt;
    }
    if (!part.cost.unit) {
      addOutputs(step, {addEvent(index, std::nullopt,
                                 KernelEvent{*part.cost.latency, bytes,
                                             std::move(inputs)})});
      return std::nullopt;
    }

    const CostCache::UnitEntry &unit = *part.cost.unit;
    assert(!unit.terms.empty() &&
           "events read a unit's terms, which fixed and sparse plans have");
    if (unit.terms.front().reads) {
      outputs.push_back(addUnitTerms(index, step, unit, bytes));
      return std::nullopt;
    }
    for (auto [term, entry] : llvm::enumerate(unit.terms)) {
      if (isRelayout(entry.kind)) {
        inputs = addChain(index, term, entry.steps, std::move(inputs));
        continue;
      }
      if (hasPieceEvents(entry.pieces)) {
        inputs = joinEvents(addTermPieces(
            index, term, *entry.pieces,
            [&](unsigned) -> ArrayRef<unsigned> { return inputs; }));
        continue;
      }
      inputs = {addEvent(index, term,
                         KernelEvent{entry.latency, bytes, std::move(inputs)})};
    }
    addOutputs(step, std::move(inputs));
    return std::nullopt;
  }

  // The events of `unit`'s terms, each input of a term waiting on what its
  // read names: the output events of an operand's producer result or of an
  // earlier term. A term's pieces wait per input (addTermPieces); a term of
  // one event waits on all its inputs.
  // Returns, per result of the kernel, the events of the output end of the
  // op result it yields: a sparse plan's last terms are its output ends, one
  // per op result in result order (lns::PricedPlan), which no term reads. So
  // a reader waits only on the result it reads.
  SmallVector<SmallVector<unsigned>>
  addUnitTerms(unsigned index, const ProgramOrder::Step &step,
               const CostCache::UnitEntry &unit, double bytes) {
    // A unit is a singleton kernel, so its op reads the body's arguments,
    // which are the kernel's operands.
    Operation *op =
        &cast<DistributedKernelOp>(step.op).getBody().front().front();
    SmallVector<SmallVector<unsigned>> termOutputs;
    llvm::BitVector isRead(unit.terms.size());
    for (auto [term, entry] : llvm::enumerate(unit.terms)) {
      assert(entry.reads && "a plan's terms all name their reads, or none");
      // Per input, the events it waits on.
      SmallVector<SmallVector<unsigned>> inputWaits;
      for (const CostCache::UnitEntry::Read &read : *entry.reads) {
        if (read.kind == CostCache::UnitEntry::Read::Kind::Term) {
          assert(read.index < term && "a term reads earlier terms");
          inputWaits.push_back(termOutputs[read.index]);
          isRead.set(read.index);
          continue;
        }
        unsigned operand =
            cast<BlockArgument>(op->getOperand(read.index)).getArgNumber();
        const Producer &producer = step.inputs[step.operandInputs[operand]];
        inputWaits.push_back(producer.isProgramInput()
                                 ? SmallVector<unsigned>()
                                 : outputs[*producer.step][producer.result]);
      }
      if (isRelayout(entry.kind)) {
        assert(inputWaits.size() == 1 && "a relayout reads one tensor");
        termOutputs.push_back(
            addChain(index, term, entry.steps, inputWaits.front()));
        continue;
      }
      if (hasPieceEvents(entry.pieces)) {
        termOutputs.push_back(
            joinEvents(addTermPieces(index, term, *entry.pieces,
                                     [&](unsigned input) -> ArrayRef<unsigned> {
                                       return inputWaits[input];
                                     })));
        continue;
      }
      termOutputs.push_back({addEvent(
          index, term,
          KernelEvent{entry.latency, bytes, joinEvents(inputWaits)})});
    }
    unsigned numResults = op->getNumResults();
    assert(numResults <= termOutputs.size() &&
           "a unit's plan ends in one output end per result");
    unsigned firstEnd = termOutputs.size() - numResults;
    // The kernel yields only the op results used outside it, so its result
    // numbers can differ from the op's.
    SmallVector<SmallVector<unsigned>> resultOutputs;
    for (Value yielded :
         step.op->getRegion(0).front().getTerminator()->getOperands()) {
      unsigned term = firstEnd + cast<OpResult>(yielded).getResultNumber();
      assert(!isRead.test(term) && "no term reads an output end");
      resultOutputs.push_back(termOutputs[term]);
    }
    return resultOutputs;
  }

  std::optional<std::string> addEdge(unsigned index,
                                     const ProgramOrder::Step &step,
                                     SmallVector<unsigned> inputs) {
    // leafParts gives every edge that is not an identity a part, an
    // unplannable one included, so an edge without one moves nothing.
    const EdgeCore *found = parts.edges()[step.part].core;
    // An edge the lowering merges into an earlier one reads its events.
    if (step.sameEdge) {
      if (found && found->steps)
        addShared(index, std::nullopt, *found->steps);
      outputs.push_back(outputs[*step.sameEdge]);
      return std::nullopt;
    }
    if (!found) {
      addOutputs(step, std::move(inputs));
      return std::nullopt;
    }
    const EdgeCore &part = *found;
    if (!part.cost)
      return "collective at " + mlir::debugString(part.collective->getLoc()) +
             " can't be planned: " + part.unplannable;
    addOutputs(step,
               addChain(index, std::nullopt, part.steps, std::move(inputs)));
    return std::nullopt;
  }

  const ProgramOrder &order;
  const Machine &machine;
  const LeafPartsView &parts;
  // Per step built so far, per result, the events a reader of that result
  // waits on.
  SmallVector<SmallVector<SmallVector<unsigned>>> outputs;
  // Per SharedKey, the events a reader of the first matching collective piece's
  // result waits on (addTermPieces).
  llvm::DenseMap<SharedKey, SmallVector<unsigned>> sharedCollectives;
  EventList list;
};

} // namespace

SmallVector<unsigned> chunkDigits(uint64_t extent, unsigned maxChunks) {
  SmallVector<unsigned> digits;
  uint64_t count = 1;
  for (uint64_t prime : getPrimeFactors(extent)) {
    count *= prime;
    if (count > maxChunks)
      break;
    digits.push_back(prime);
  }
  return digits;
}

SmallVector<unsigned> chunkCounts(uint64_t extent, unsigned maxChunks) {
  SmallVector<unsigned> counts;
  unsigned count = 1;
  for (unsigned digit : chunkDigits(extent, maxChunks))
    counts.push_back(count *= digit);
  return counts;
}

double aloneSeconds(const Machine &machine, const Event &event) {
  if (const auto *kernel = std::get_if<KernelEvent>(&event.body))
    return kernel->seconds;
  const CommEvent &comm = std::get<CommEvent>(event.body);
  double transfer = 0;
  double largestVolume = 0;
  for (auto [axis, volume] : llvm::enumerate(comm.volume)) {
    transfer = std::max(
        transfer, volume / machine.channels[machine.axisLink[axis]].capacity);
    largestVolume = std::max(largestVolume, volume);
  }
  double memory = machine.eventMemoryFactor * largestVolume /
                  machine.channels[machine.memory].capacity;
  return comm.latency + std::max(transfer, memory);
}

// Whether `comm` moves data on more than one physical axis.
static bool movesOnSeveralAxes(const CommEvent &comm) {
  return llvm::count_if(comm.volume,
                        [](double volume) { return volume != 0; }) > 1;
}

double roundsOnAxis(const Machine &machine, const CommEvent &comm,
                    unsigned axis, double roundLatency) {
  if (comm.volume[axis] == 0)
    return 0;
  if (movesOnSeveralAxes(comm))
    return 1;
  if (roundLatency == 0)
    return 0;
  return double(comm.latency - machine.launchLatency) / roundLatency;
}

EventList boundEvents(const ProgramOrder &order, const LeafPartsView &parts,
                      const Machine &machine) {
  return EventBuilder(order, parts, machine).build();
}

PreparedProgram preparedAtMedianLink(PreparedProgram prepared) {
  prepared.meshParams = atMedianLink(prepared.meshParams);
  return prepared;
}

double medianRoundLatency(const Machine &machine) {
  return static_cast<double>(std::llround(machine.medianLink().roundLatency));
}

UnboundEvents unboundEvents(const ProgramOrder &order,
                            const LeafPartsView &partsAtMedian,
                            const Machine &machine, const Plan &plan,
                            const Binding &firstFit) {
  assert(firstFit.size() == plan.groups.size() &&
         "the binding has a mesh digit per group");
  UnboundEvents unbound;
  unbound.binding = firstFit;
  unbound.events = boundEvents(order, partsAtMedian, machine);
  if (unbound.events.infeasible)
    return unbound;

  double roundLatency = medianRoundLatency(machine);
  unbound.shares.resize(unbound.events.events.size());
  for (auto [event, shares] :
       llvm::zip_equal(unbound.events.events, unbound.shares))
    if (const auto *comm = std::get_if<CommEvent>(&event.body))
      shares = groupShares(machine, *comm, firstFit,
                           [&](unsigned) { return roundLatency; });
  return unbound;
}

SmallVector<GroupShare>
groupShares(const Machine &machine, const CommEvent &comm,
            ArrayRef<unsigned> binding,
            function_ref<double(unsigned axis)> roundLatency) {
  SmallVector<unsigned> groups;
  SmallVector<unsigned> groupsOnAxis(comm.volume.size(), 0);
  for (auto [group, meshDigit] : llvm::enumerate(binding)) {
    if (!llvm::is_contained(comm.meshDigits, meshDigit))
      continue;
    groups.push_back(group);
    ++groupsOnAxis[machine.digitLevel[meshDigit]];
  }
  SmallVector<GroupShare> shares;
  if (groups.empty())
    return shares;

  if (movesOnSeveralAxes(comm)) {
    for (unsigned group : groups) {
      unsigned axis = machine.digitLevel[binding[group]];
      double count = groupsOnAxis[axis];
      shares.push_back(
          {group, roundsOnAxis(machine, comm, axis, roundLatency(axis)) / count,
           comm.volume[axis] / count});
    }
    return shares;
  }
  unsigned movedAxis = llvm::max_element(comm.volume) - comm.volume.begin();
  double rounds =
      roundsOnAxis(machine, comm, movedAxis, roundLatency(movedAxis));
  double bytes = comm.volume[movedAxis];
  double count = groups.size();
  for (unsigned group : groups)
    shares.push_back({group, rounds / count, bytes / count});
  return shares;
}

double shareSeconds(const Machine &machine, const Link &link,
                    const GroupShare &share) {
  double memory = machine.eventMemoryFactor * share.bytes /
                  machine.channels[machine.memory].capacity;
  return share.rounds * link.roundLatency +
         std::max(share.bytes / link.bandwidth, memory);
}

} // namespace mlir::enzyme::distributed::lns
