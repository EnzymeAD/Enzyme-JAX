#include "src/enzyme_ad/jax/Passes/Distributed/LnsEvents.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"

#include <cassert>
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
    for (Operation &op : function.getBody().front().without_terminator()) {
      if (auto kernel = dyn_cast<DistributedKernelOp>(op)) {
        addStep(Step::Kind::Kernel, kernel, instance, kernel.getArguments());
      } else if (auto collective = dyn_cast<DistributedCollectiveOp>(op)) {
        addStep(Step::Kind::Edge, collective, instance,
                collective.getInputObject());
      } else if (auto call = dyn_cast<DistributedCallOp>(op)) {
        unsigned callee = instances.size();
        instances.push_back({call, instance});
        calls[{instance, call}] = callee;
        walkBody(cast<DistributedFunctionOp>(call.resolveCallable()), callee);
      }
    }
  }

  void addStep(Step::Kind kind, Operation *op, unsigned instance,
               ValueRange operands) {
    Step step{kind, op, instance, {}};
    for (Value operand : operands) {
      Producer producer = producerOf(operand, instance);
      if (!llvm::is_contained(step.inputs, producer))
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
      return Producer{steps.at({instance, op})};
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
  return std::move(builder.order);
}

} // namespace mlir::enzyme::distributed::lns
