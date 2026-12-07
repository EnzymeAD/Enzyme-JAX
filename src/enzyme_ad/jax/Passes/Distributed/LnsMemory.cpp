#include "src/enzyme_ad/jax/Passes/Distributed/LnsMemory.h"

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/ComputeCost.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/FusionViews.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LogicalAxisOverlap.h"
#include "src/enzyme_ad/jax/Passes/Distributed/RegionBuffers.h"

#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <map>
#include <memory>
#include <set>
#include <tuple>
#include <utility>

namespace mlir::enzyme::distributed::lns {

namespace {

using Step = ProgramOrder::Step;

// What a plan shards of each logical axis: the product of the primes of the
// groups holding a digit of it, and those groups' indices, rising.
struct AxisShards {
  llvm::SmallVector<uint64_t> divisor;
  llvm::SmallVector<llvm::SmallVector<unsigned>> groups;
};

AxisShards shardsOf(const Plan &plan, size_t axes) {
  AxisShards shards;
  shards.divisor.assign(axes, 1);
  shards.groups.resize(axes);
  for (auto [index, group] : llvm::enumerate(plan.groups))
    for (unsigned axis : group.axes) {
      shards.divisor[axis] *= group.prime;
      shards.groups[axis].push_back(index);
    }
  return shards;
}

double tileOf(double bytes, llvm::ArrayRef<unsigned> axes,
              const AxisShards &shards) {
  double divisor = 1;
  for (unsigned axis : axes)
    divisor *= shards.divisor[axis];
  return bytes / divisor;
}

// Reads the IR the account is built from.
class AccountBuilder {
public:
  AccountBuilder(const ProgramOrder &order, const DigitProgram &program)
      : order(order) {
    for (auto [index, axis] : llvm::enumerate(program.axes))
      indexOf[axis.value] = index;
  }

  // A tensor's factors as the IR declares them: per dimension, the factors of
  // its factor groups major-first; the logical axes among them, sorted; and
  // the extents of the physical factors it already fixes (a frozen boundary's
  // layout), which divide its tile under every plan.
  struct Layout {
    llvm::SmallVector<llvm::SmallVector<MemoryAccount::Factor>> dimensions;
    llvm::SmallVector<unsigned> axes;
    double physicalExtent = 1;
    // Every factor's extent: a local tensor's elements times this are its
    // global elements.
    double factorExtent = 1;
  };
  FailureOr<Layout> layoutOf(const distributed::Binding &binding) {
    Layout layout;
    for (const llvm::SmallVector<Value> &groups : binding) {
      llvm::SmallVector<MemoryAccount::Factor> &dimension =
          layout.dimensions.emplace_back();
      for (Value group : groups) {
        // stepAxes and the earlier passes read every factor group's factors
        // this way.
        FailureOr<llvm::SmallVector<TypedValue<axis::AxisFactorType>>> factors =
            axis::getProductProvenanceFactors(
                cast<TypedValue<axis::FactorGroupType>>(group));
        assert(succeeded(factors) && "a factor group lists its factors");
        for (TypedValue<axis::AxisFactorType> factor : *factors) {
          int64_t extent = axis::getFactorExtent(factor);
          layout.factorExtent *= extent;
          auto provenance = axis::getFactorProvenanceAxis(factor);
          if (succeeded(provenance))
            if (auto logical = dyn_cast<TypedValue<LogicalMeshAxisType>>(
                    Value(*provenance))) {
              unsigned index = indexOf.at(logical);
              dimension.push_back(
                  {MemoryAccount::Factor::Kind::Logical, index});
              layout.axes.push_back(index);
              continue;
            }
          if (extent == 1)
            continue;
          FailureOr<SlotFactor> read = readFactor(factor);
          if (failed(read))
            return failure();
          if (read->kind == SlotFactor::Kind::Physical) {
            layout.physicalExtent *= extent;
            dimension.push_back({MemoryAccount::Factor::Kind::Physical,
                                 static_cast<unsigned>(read->axis),
                                 read->stride, extent});
          } else if (read->kind == SlotFactor::Kind::DeviceLocal) {
            dimension.push_back(
                {MemoryAccount::Factor::Kind::DeviceLocal, 0, 1, extent});
          }
        }
      }
    }
    llvm::sort(layout.axes);
    assert(std::adjacent_find(layout.axes.begin(), layout.axes.end()) ==
               layout.axes.end() &&
           "a tensor reads each logical axis once");
    return layout;
  }

  // The layout of a tensor `sharding` partitions over `slots`.
  FailureOr<Layout> layoutOf(IndexedTensorShardingAttr sharding,
                             ValueRange slots) {
    distributed::Binding binding;
    for (DenseI64ArrayAttr dimension : sharding.getDimPartitioningAxes()) {
      llvm::SmallVector<Value> &groups = binding.emplace_back();
      for (int64_t slot : dimension.asArrayRef())
        groups.push_back(slots[slot]);
    }
    return layoutOf(binding);
  }

  // The value whose buffer kernel step `step`'s body value `value` is, when
  // `value` passes one on: an optimization barrier's result, or the result of
  // an update writing in place, within the body (updatesInPlace) or over the
  // kernel's operand (inPlaceUpdates). Null otherwise.
  Value passedOn(unsigned step, Value value) const {
    Operation *op = value.getDefiningOp();
    if (isa_and_present<stablehlo::OptimizationBarrierOp>(op))
      return op->getOperand(cast<OpResult>(value).getResultNumber());
    if (auto update = dyn_cast_or_null<stablehlo::DynamicUpdateSliceOp>(op);
        update && (updatesInPlace(update) ||
                   inPlaceUpdates.contains({step, update.getOperation()})))
      return updatedBuffer(update);
    return {};
  }

  // Per result of kernel step `step`, the operand whose buffer it is, passed
  // on by one or more barriers or in-place updates; none for a result with a
  // buffer of its own. The view lasts until passedOperands is next called.
  llvm::ArrayRef<std::optional<unsigned>> passedOperands(unsigned step) {
    auto [found, inserted] = passedOperandsOf.try_emplace(step);
    if (!inserted)
      return found->second;
    Operation *yield = cast<DistributedKernelOp>(order.steps[step].op)
                           .getBody()
                           .front()
                           .getTerminator();
    for (Value value : yield->getOperands()) {
      std::optional<unsigned> &operand = found->second.emplace_back();
      Value passed = passedOn(step, value);
      if (!passed)
        continue;
      while (Value next = passedOn(step, passed))
        passed = next;
      if (auto argument = dyn_cast<BlockArgument>(passed))
        operand = argument.getArgNumber();
    }
    return found->second;
  }

  // Kernel step `step`'s fused views (FusionViews.h). Its terminator's read
  // materializes the view it reads where the result it yields is read where
  // it can't be fused (materializedDownstream), or where the view reads
  // several inputs, since a kernel's result passes at most one buffer on.
  FusedViews &viewsOf(unsigned step) {
    std::unique_ptr<FusedViews> &views = viewsOfStep[step];
    if (!views)
      views = std::make_unique<FusedViews>([this, step](OpOperand &read) {
        return isa<DistributedYieldOp>(read.getOwner()) &&
               (readsSeveralInputs(read.get()) ||
                materializedDownstream(step, read.getOperandNumber()));
      });
    return *views;
  }

  // Whether `value` is an elementwise op of several inputs, or a chain of
  // one-input fused views of one.
  static bool readsSeveralInputs(Value value) {
    while (Operation *op = value.getDefiningOp()) {
      if (!isFusedView(op))
        return false;
      if (op->getNumOperands() > 1)
        return true;
      value = op->getOperand(0);
    }
    return false;
  }

  // Whether some reader of result `result` of step `step` can't fuse it:
  // `end`, or a kernel whose body materializes its operand
  // (FusionViews.h::isMaterialized), read directly or through edges, which
  // are taken to alias it.
  bool materializedDownstream(unsigned step, unsigned result) {
    auto [found, inserted] =
        materializedDownstreamOf.try_emplace({step, result}, false);
    if (!inserted)
      return found->second;
    bool materialized = false;
    for (unsigned reader : readers.lookup({step, result})) {
      const Step &readerStep = order.steps[reader];
      if (readerStep.kind == Step::Kind::Edge)
        materialized = materializedDownstream(reader, 0);
      else if (readerStep.kind == Step::Kind::End)
        materialized = true;
      else if (readerStep.kind == Step::Kind::Kernel) {
        Block &body =
            cast<DistributedKernelOp>(readerStep.op).getBody().front();
        for (auto [operand, input] : llvm::enumerate(readerStep.operandInputs))
          if (readerStep.inputs[input] == Producer{step, result} &&
              viewsOf(reader).isMaterialized(body.getArgument(operand)))
            materialized = true;
      }
      if (materialized)
        break;
    }
    return materializedDownstreamOf[{step, result}] = materialized;
  }

  // What kernel step `step`'s body value `value` is a buffer of: the body
  // value it is walked back to through the fused views of it that are not
  // materialized (FusionViews.h) and the results passing a buffer on
  // (passedOn). Whether a view was among them.
  std::pair<Value, bool> bufferRoot(unsigned step, Value value) {
    bool viewed = false;
    while (true) {
      Operation *op = value.getDefiningOp();
      if (op && op->getNumOperands() == 1 &&
          viewsOf(step).isUnmaterializedView(op)) {
        value = op->getOperand(0);
        viewed = true;
      } else if (Value passed = passedOn(step, value)) {
        value = passed;
      } else {
        return {value, viewed};
      }
    }
  }

  // Per result of kernel step `step`, the operand a fused view of which it
  // is (bufferRoot); none for a result that is no view of an operand. The view
  // lasts until viewedOperands is next called.
  llvm::ArrayRef<std::optional<unsigned>> viewedOperands(unsigned step) {
    auto [found, inserted] = viewedOperandsOf.try_emplace(step);
    if (!inserted)
      return found->second;
    Operation *yield = cast<DistributedKernelOp>(order.steps[step].op)
                           .getBody()
                           .front()
                           .getTerminator();
    for (Value value : yield->getOperands()) {
      std::optional<unsigned> &operand = found->second.emplace_back();
      auto [root, viewed] = bufferRoot(step, value);
      if (auto argument = dyn_cast<BlockArgument>(root); argument && viewed)
        operand = argument.getArgNumber();
    }
    return found->second;
  }

  // Appends the steps other than `skip` reading result `result` of step
  // `step`, directly or through edges, once per read. A reader edge counts as
  // reading wherever its own output is read, since it may alias the result. So
  // does a reader kernel's result passing the result's buffer on, since it is
  // the same buffer, or being a fused view of it, since its readers read it.
  // With `edges`, a reader edge is appended there instead and not followed.
  void appendReadingSteps(unsigned step, unsigned result,
                          std::optional<unsigned> skip,
                          llvm::SmallVector<unsigned> &steps,
                          llvm::SmallVector<unsigned> *edges = nullptr) {
    for (unsigned reader : readers.lookup({step, result})) {
      if (reader == skip)
        continue;
      const Step &readerStep = order.steps[reader];
      if (readerStep.kind == Step::Kind::Edge && edges) {
        edges->push_back(reader);
        continue;
      }
      steps.push_back(reader);
      if (readerStep.kind == Step::Kind::Edge) {
        appendReadingSteps(reader, 0, skip, steps);
        continue;
      }
      if (readerStep.kind != Step::Kind::Kernel)
        continue;
      // A copy: the recursion may grow passedOperandsOf and move its values.
      llvm::SmallVector<std::optional<unsigned>> passedOperandsOfReader(
          passedOperands(reader));
      llvm::SmallVector<std::optional<unsigned>> viewedOperandsOfReader(
          viewedOperands(reader));
      for (auto [passed, operands] : llvm::enumerate(
               llvm::zip_equal(passedOperandsOfReader, viewedOperandsOfReader)))
        for (std::optional<unsigned> operand :
             {std::get<0>(operands), std::get<1>(operands)})
          if (operand &&
              readerStep.inputs[readerStep.operandInputs[*operand]] ==
                  Producer{step, result}) {
            appendReadingSteps(reader, passed, skip, steps, edges);
            break;
          }
    }
  }

  // The uses of result `result` of step `step` short of edges: the last
  // point of a kernel or `end` reading it, directly or through kernel results
  // passing it on (none when none does), and the edges reading it so.
  std::pair<std::optional<unsigned>, llvm::SmallVector<unsigned>>
  usesBeforeEdges(unsigned step, unsigned result) {
    llvm::SmallVector<unsigned> steps, edges;
    appendReadingSteps(step, result, std::nullopt, steps, &edges);
    std::optional<unsigned> last;
    for (unsigned reader : steps)
      last = std::max(last.value_or(0), pointOf.at(reader));
    return {last, edges};
  }

  // The producer whose buffer `input` is: walked back through edges, which may
  // alias their input, and through kernel results passing an operand's buffer
  // on or being a fused view of it. None for a program input. The edges
  // walked through are appended to `edges` when given.
  std::optional<Producer>
  bufferProducer(Producer input,
                 llvm::SmallVectorImpl<unsigned> *edges = nullptr) {
    while (input.step) {
      const Step &step = order.steps[*input.step];
      if (step.kind == Step::Kind::Edge) {
        assert(step.inputs.size() == 1 && "an edge reads one object");
        if (edges)
          edges->push_back(*input.step);
        input = step.inputs.front();
        continue;
      }
      std::optional<unsigned> operand =
          passedOperands(*input.step)[input.result];
      if (!operand)
        operand = viewedOperands(*input.step)[input.result];
      if (!operand)
        return input;
      input = step.inputs[step.operandInputs[*operand]];
    }
    return std::nullopt;
  }

  // Whether every step in `others` can run before kernel step `kernel`, as
  // readersCanRunBefore (ComputeCost.h) judges the ops of one block, here on
  // the steps' producers: none is `end`, and none depends on `kernel`.
  bool canRunBefore(llvm::ArrayRef<unsigned> others, unsigned kernel) const {
    unsigned last = kernel;
    for (unsigned other : others) {
      if (order.steps[other].kind == Step::Kind::End)
        return false;
      last = std::max(last, other);
    }
    llvm::DenseSet<unsigned> dependents = {kernel};
    for (unsigned step = kernel + 1; step <= last; ++step)
      if (llvm::any_of(order.steps[step].inputs, [&](const Producer &input) {
            return input.step && dependents.contains(*input.step);
          }))
        dependents.insert(step);
    return llvm::none_of(
        others, [&](unsigned other) { return dependents.contains(other); });
  }

  // Finds the kernel results that a dynamic_update_slice writes over one of
  // the kernel's operands in place (inPlaceUpdates): the condition of
  // updatesInPlace (ComputeCost.h), carried from the body to the steps.
  // - In the body, otherReadersRunFirst holds for the operand.
  // - The operand's buffer is a kernel's: a main argument's first update
  //   copies it, donated or not (MemoryAccount's Model).
  // - The kernel reads that buffer through this operand alone, and every other
  //   step reading it (appendReadingSteps) can run first (canRunBefore).
  // - Of two such updates of one buffer, the later one takes it, so the steps,
  //   and the updates within a body, are walked in reverse.
  // Only updates whose result the kernel returns are found; one the body
  // alone reads stays a buffer of the body (RegionBuffers.h).
  // An edge is taken to alias its input, as appendReadingSteps does, so an
  // update of an edge's output needs its input's readers to run first.
  void findInPlaceUpdates() {
    llvm::DenseSet<std::pair<unsigned, unsigned>> taken;
    for (unsigned step : llvm::reverse(llvm::seq(order.steps.size()))) {
      const Step &kernel = order.steps[step];
      if (kernel.kind != Step::Kind::Kernel)
        continue;
      Operation *yield = cast<DistributedKernelOp>(kernel.op)
                             .getBody()
                             .front()
                             .getTerminator();
      llvm::SmallVector<stablehlo::DynamicUpdateSliceOp> updates;
      for (Value value : yield->getOperands()) {
        while (Value next = passedOn(step, value))
          value = next;
        auto update = value.getDefiningOp<stablehlo::DynamicUpdateSliceOp>();
        if (update && !llvm::is_contained(updates, update))
          updates.push_back(update);
      }
      llvm::sort(updates, [](stablehlo::DynamicUpdateSliceOp a,
                             stablehlo::DynamicUpdateSliceOp b) {
        return b->isBeforeInBlock(a);
      });
      for (stablehlo::DynamicUpdateSliceOp update : updates) {
        auto argument = dyn_cast_or_null<BlockArgument>(updatedBuffer(update));
        if (!argument || !otherReadersRunFirst(argument, update))
          continue;
        auto producerOf = [&](unsigned operand) {
          return bufferProducer(kernel.inputs[kernel.operandInputs[operand]]);
        };
        std::optional<Producer> buffer = producerOf(argument.getArgNumber());
        if (!buffer || taken.contains({*buffer->step, buffer->result}))
          continue;
        if (llvm::count_if(llvm::seq(kernel.operandInputs.size()),
                           [&](size_t operand) {
                             return producerOf(operand) == buffer;
                           }) != 1)
          continue;
        llvm::SmallVector<unsigned> others;
        appendReadingSteps(*buffer->step, buffer->result, step, others);
        if (!canRunBefore(others, step))
          continue;
        inPlaceUpdates.insert({step, update.getOperation()});
        taken.insert({*buffer->step, buffer->result});
        passedOperandsOf.erase(step);
        viewedOperandsOf.erase(step);
      }
    }
  }

  // Records, per value main returns into a donated argument's buffer, the
  // producer whose buffer it is (bufferProducer), or the output of the last
  // edge on its way to `end` when it passes one: the candidates
  // donatedArgumentOf judges once their layouts are read. Also records the
  // argument's layout and the steps of main reading it.
  LogicalResult findDonationCandidates(DistributedFunctionOp main);

  // The donated argument whose buffer result `result` of step `step`, laid out
  // as `layout`, is written into, if any (MemoryAccount's Model: Returned
  // values). A candidate qualifies when:
  // - its layout is the argument's, so the two tile alike under every plan.
  //   Otherwise XLA drops the alias where their tiles differ, and the result
  //   is recorded in unaliasedResults, held as one without donation;
  // - every other step reading the argument can run before `step`, as XLA
  //   otherwise copies the result into the argument's buffer at the end;
  // - `step` is a kernel or an edge not itself reading the argument. A kernel
  //   reading it may write over it, as XLA's elementwise fusions do (an
  //   under-count for one that can't, such as a transpose); a collective
  //   can't.
  std::optional<unsigned> donatedArgumentOf(unsigned step, unsigned result,
                                            const Layout &layout);

  // The buffers of `kernel`'s body (MemoryAccount::KernelBuffers); none when
  // its body holds none.
  FailureOr<std::optional<MemoryAccount::KernelBuffers>>
  kernelBuffersOf(unsigned step, unsigned point);

  // The first point after step `step`; the `end` step comes after every edge.
  unsigned pointAfter(unsigned step) const {
    while (order.steps[step].kind == Step::Kind::Edge)
      ++step;
    return pointOf.at(step);
  }

  const ProgramOrder &order;
  llvm::DenseMap<Value, unsigned> indexOf;
  // Kernel and `end` steps to their points.
  llvm::DenseMap<unsigned, unsigned> pointOf;
  // (step, result) to the steps reading it, each once.
  llvm::DenseMap<std::pair<unsigned, unsigned>, llvm::SmallVector<unsigned>>
      readers;
  // (kernel step, update) for each update findInPlaceUpdates finds.
  llvm::DenseSet<std::pair<unsigned, Operation *>> inPlaceUpdates;
  // passedOperands' and viewedOperands' answers, per kernel step.
  llvm::DenseMap<unsigned, llvm::SmallVector<std::optional<unsigned>>>
      passedOperandsOf;
  llvm::DenseMap<unsigned, llvm::SmallVector<std::optional<unsigned>>>
      viewedOperandsOf;
  // viewsOf's views, per kernel step.
  llvm::DenseMap<unsigned, std::unique_ptr<FusedViews>> viewsOfStep;
  // materializedDownstream's answers, per (step, result).
  llvm::DenseMap<std::pair<unsigned, unsigned>, bool> materializedDownstreamOf;
  // findDonationCandidates' answers: per result of main, the argument donated
  // to it, of the result's type; per candidate (step, result), the argument;
  // per donated argument, its layout and the steps reading it.
  llvm::SmallVector<std::optional<unsigned>> donatedTo;
  llvm::DenseMap<std::pair<unsigned, unsigned>, std::pair<unsigned, unsigned>>
      donationCandidates;
  // The results of main whose donated argument's layout differs from theirs.
  llvm::DenseSet<unsigned> unaliasedResults;
  llvm::DenseMap<unsigned, Layout> donatedLayouts;
  llvm::DenseMap<unsigned, llvm::SmallVector<unsigned>> donatedReaders;
};

// The bytes of a value of `type`, 0 for a value that is not a tensor (a
// token), as SectionSchedule counts it. Main's logical axis analysis refuses
// dynamic shapes, so every tensor here is static.
double bytesOf(Type type) {
  assert((!isa<TensorType>(type) || cast<TensorType>(type).hasStaticShape()) &&
         "the program's tensors have static shapes");
  return staticTensorBytes(type).value_or(0);
}

// The argument of `main` that `value`, an operand in main's body, reads past
// casts and anchors; none for a value no argument holds, such as a constant.
std::optional<unsigned> mainArgumentOf(Value value, Block &mainBody) {
  while (Operation *definition = value.getDefiningOp()) {
    if (auto toLocal = dyn_cast<DistributedCastGlobalToLocalOp>(definition))
      value = toLocal.getInput();
    else if (auto anchor = dyn_cast<AnchorPartitioningOp>(definition))
      value = anchor.getInput();
    else
      return std::nullopt;
  }
  auto argument = cast<BlockArgument>(value);
  assert(argument.getOwner() == &mainBody &&
         "a kernel of main reads main's arguments");
  return argument.getArgNumber();
}

// Whether two layouts place the same factors in every dimension, so they tile
// alike under every plan.
bool sameDimensions(
    llvm::ArrayRef<llvm::SmallVector<MemoryAccount::Factor>> lhs,
    llvm::ArrayRef<llvm::SmallVector<MemoryAccount::Factor>> rhs) {
  auto sameFactor = [](const MemoryAccount::Factor &a,
                       const MemoryAccount::Factor &b) {
    return a.kind == b.kind && a.index == b.index && a.stride == b.stride &&
           a.extent == b.extent;
  };
  return llvm::equal(lhs, rhs, [&](const auto &a, const auto &b) {
    return llvm::equal(a, b, sameFactor);
  });
}

LogicalResult
AccountBuilder::findDonationCandidates(DistributedFunctionOp main) {
  FailureOr<llvm::SmallVector<std::optional<unsigned>>> donated =
      getDonatedArguments(main);
  if (failed(donated))
    return failure();
  // XLA aliases only an argument and result of one type.
  donatedTo = std::move(*donated);
  for (auto [result, argument] : llvm::enumerate(donatedTo))
    if (argument &&
        main.getArgumentTypes()[*argument] != main.getResultTypes()[result])
      argument.reset();
  const Step &end = order.steps.back();
  assert(end.kind == Step::Kind::End && "the order ends with `end`");
  Block &mainBody = main.getBody().front();

  // Per returned value, the output of the last edge on its way to `end`, else
  // the producer whose buffer it is. A buffer main returns twice needs a
  // second one for the other result, so it takes no argument's buffer.
  auto candidateOf = [&](unsigned result) -> std::optional<Producer> {
    llvm::SmallVector<unsigned> edges;
    std::optional<Producer> buffer =
        bufferProducer(end.inputs[end.operandInputs[result]], &edges);
    if (!edges.empty())
      return Producer{edges.front(), 0};
    return buffer;
  };
  llvm::DenseMap<std::pair<unsigned, unsigned>, unsigned> returnedCount;
  for (unsigned result : llvm::seq(donatedTo.size()))
    if (std::optional<Producer> candidate = candidateOf(result))
      ++returnedCount[{*candidate->step, candidate->result}];
  for (auto [result, argument] : llvm::enumerate(donatedTo)) {
    if (!argument)
      continue;
    std::optional<Producer> candidate = candidateOf(result);
    if (!candidate ||
        returnedCount.at({*candidate->step, candidate->result}) != 1)
      continue;
    donationCandidates[{*candidate->step, candidate->result}] = {
        static_cast<unsigned>(result), *argument};
    FailureOr<Layout> layout =
        layoutOf(main.getArgumentShardings().getShardings()[*argument],
                 main.getPartitioningAxes());
    if (failed(layout))
      return failure();
    donatedLayouts[*argument] = std::move(*layout);
    donatedReaders[*argument];
  }

  // The steps of main reading each donated argument: directly, and through
  // the edges and kernel results passing its buffer on, as appendReadingSteps
  // follows them. `end` returning the argument itself reads it too. A
  // callee's steps read main's arguments as the callee's own parameters,
  // which the order doesn't trace back, so they are not seen.
  for (auto [index, step] : llvm::enumerate(order.steps)) {
    if (step.call != 0)
      continue;
    llvm::SmallVector<Value> operands;
    if (step.kind == Step::Kind::Kernel)
      llvm::append_range(operands,
                         cast<DistributedKernelOp>(step.op).getArguments());
    else if (step.kind == Step::Kind::Edge)
      operands.push_back(
          cast<DistributedCollectiveOp>(step.op).getInputObject());
    else
      llvm::append_range(operands, step.op->getOperands());
    for (auto [operand, value] : llvm::enumerate(operands)) {
      std::optional<unsigned> argument = mainArgumentOf(value, mainBody);
      if (!argument)
        continue;
      auto readers = donatedReaders.find(*argument);
      if (readers == donatedReaders.end())
        continue;
      readers->second.push_back(index);
      if (step.kind == Step::Kind::Edge) {
        appendReadingSteps(index, 0, std::nullopt, readers->second);
      } else if (step.kind == Step::Kind::Kernel) {
        // A copy: appendReadingSteps may grow passedOperandsOf.
        llvm::SmallVector<std::optional<unsigned>> passed(
            passedOperands(index));
        llvm::SmallVector<std::optional<unsigned>> viewed(
            viewedOperands(index));
        for (auto [result, passedOperand, viewedOperand] :
             llvm::enumerate(passed, viewed))
          if (passedOperand == operand || viewedOperand == operand)
            appendReadingSteps(index, result, std::nullopt, readers->second);
      }
    }
  }
  return success();
}

std::optional<unsigned>
AccountBuilder::donatedArgumentOf(unsigned step, unsigned result,
                                  const Layout &layout) {
  auto candidate = donationCandidates.find({step, result});
  if (candidate == donationCandidates.end())
    return std::nullopt;
  auto [returned, argument] = candidate->second;
  if (!sameDimensions(donatedLayouts.at(argument).dimensions,
                      layout.dimensions)) {
    unaliasedResults.insert(returned);
    return std::nullopt;
  }
  llvm::SmallVector<unsigned> others;
  for (unsigned reader : donatedReaders.at(argument)) {
    if (reader != step)
      others.push_back(reader);
    else if (order.steps[step].kind == Step::Kind::Edge)
      return std::nullopt;
  }
  if (!canRunBefore(others, step))
    return std::nullopt;
  return argument;
}

// The rows of `rows` that no other row matches or exceeds in every column,
// first by total, falling.
llvm::SmallVector<llvm::SmallVector<double>>
undominatedRows(llvm::SmallVector<llvm::SmallVector<double>> rows) {
  auto total = [](llvm::ArrayRef<double> row) {
    double sum = 0;
    for (double bytes : row)
      sum += bytes;
    return sum;
  };
  llvm::stable_sort(
      rows, [&](const auto &a, const auto &b) { return total(a) > total(b); });
  llvm::SmallVector<llvm::SmallVector<double>> kept;
  for (llvm::SmallVector<double> &row : rows) {
    // Rows after every buffer's last reader hold rounding error, not bytes.
    if (total(row) < 0.5)
      break;
    bool dominated = llvm::any_of(kept, [&](llvm::ArrayRef<double> other) {
      return llvm::all_of(llvm::zip_equal(other, row), [](auto pair) {
        return std::get<0>(pair) >= std::get<1>(pair);
      });
    });
    if (!dominated)
      kept.push_back(std::move(row));
  }
  return kept;
}

FailureOr<std::optional<MemoryAccount::KernelBuffers>>
AccountBuilder::kernelBuffersOf(unsigned step, unsigned point) {
  auto kernel = cast<DistributedKernelOp>(order.steps[step].op);
  Block &body = kernel.getBody().front();
  llvm::SmallVector<Operation *> ops;
  for (Operation &op : body.without_terminator())
    ops.push_back(&op);
  llvm::SmallVector<RegionBuffer> buffers =
      regionBuffers(ops, viewsOf(step)).buffers;
  if (buffers.empty())
    return std::optional<MemoryAccount::KernelBuffers>();

  // Each buffer's class, by the axes sharding it, and its bytes before the
  // plan shards it.
  MemoryAccount::KernelBuffers result{point, {}, {}};
  std::map<llvm::SmallVector<unsigned>, unsigned> classOf;
  llvm::SmallVector<std::pair<unsigned, double>> classBytes;
  for (const RegionBuffer &buffer : buffers) {
    Operation *maker = buffer.value.getOwner();
    Layout layout;
    if (auto shardings =
            maker->getAttrOfType<IndexedTensorShardingPerValueAttr>(
                "distributed.output_shardings")) {
      FailureOr<Layout> read =
          layoutOf(shardings.getShardings()[buffer.value.getResultNumber()],
                   kernel.getPartitioningAxes());
      if (failed(read))
        return failure();
      layout = std::move(*read);
    }
    auto [found, inserted] =
        classOf.try_emplace(layout.axes, result.classes.size());
    if (inserted)
      result.classes.push_back(layout.axes);
    classBytes.push_back({found->second, bytesOf(buffer.value.getType()) /
                                             layout.physicalExtent});
  }

  // Per op, the bytes per class live there, by difference arrays.
  llvm::SmallVector<llvm::SmallVector<double>> live(
      ops.size() + 1, llvm::SmallVector<double>(result.classes.size(), 0));
  for (auto [buffer, held] : llvm::zip_equal(buffers, classBytes)) {
    live[buffer.first][held.first] += held.second;
    live[buffer.last + 1][held.first] -= held.second;
  }
  live.pop_back();
  for (size_t op = 1; op < live.size(); ++op)
    for (size_t index = 0; index < result.classes.size(); ++index)
      live[op][index] += live[op - 1][index];
  result.fullest = undominatedRows(std::move(live));
  if (result.fullest.empty())
    return std::optional<MemoryAccount::KernelBuffers>();
  return std::optional<MemoryAccount::KernelBuffers>(std::move(result));
}

// The buffers holding a value main returns with no donated argument, or with
// one laid out differently (AccountBuilder::unaliasedResults), each tensor or
// copy on its way to `end`, by index into the account's tensors and copies.
// XLA gives such a result a buffer of its own for the whole program, so they
// are held from the first point (MemoryAccount's Model: Returned values). A
// value returned into a donated argument's buffer is not one of them: it took
// the argument's buffer, or is copied into it at the end.
std::pair<llvm::SmallVector<unsigned>, llvm::SmallVector<unsigned>>
reservedBuffers(AccountBuilder &builder,
                const llvm::DenseMap<std::pair<unsigned, unsigned>,
                                     MemoryAccount::Source> &resultSource,
                const llvm::DenseMap<unsigned, unsigned> &edgeCopy) {
  const Step &end = builder.order.steps.back();
  llvm::SmallVector<unsigned> tensors, copies;
  for (auto [result, argument] : llvm::enumerate(builder.donatedTo)) {
    Producer input = end.inputs[end.operandInputs[result]];
    if (argument && !builder.unaliasedResults.contains(result))
      continue;
    llvm::SmallVector<unsigned> edges;
    std::optional<Producer> buffer = builder.bufferProducer(input, &edges);
    for (unsigned edge : edges)
      copies.push_back(edgeCopy.at(edge));
    if (!buffer)
      continue;
    MemoryAccount::Source source =
        resultSource.at({*buffer->step, buffer->result});
    if (source.kind == MemoryAccount::Source::Kind::Tensor)
      tensors.push_back(source.index);
  }
  return {tensors, copies};
}

} // namespace

FailureOr<MemoryAccount> MemoryAccount::build(ModuleOp module,
                                              const ProgramOrder &order,
                                              const DigitProgram &program,
                                              llvm::ArrayRef<StepAxes> axes) {
  MemoryAccount account;
  for (const LogicalAxis &axis : program.axes)
    account.axisPrimes.push_back(axis.primes);

  AccountBuilder builder(order, program);
  for (auto [index, step] : llvm::enumerate(order.steps)) {
    if (step.kind != Step::Kind::Edge) {
      builder.pointOf[index] = account.pointSteps.size();
      account.pointSteps.push_back(index);
    }
    for (const Producer &input : step.inputs)
      if (input.step)
        builder.readers[{*input.step, input.result}].push_back(index);
  }
  unsigned end = account.pointSteps.size() - 1;
  builder.findInPlaceUpdates();
  auto main = module.lookupSymbol<DistributedFunctionOp>(kEntryFunctionName);
  if (failed(builder.findDonationCandidates(main)))
    return failure();

  // Main's arguments, held throughout.
  Block &mainBody = main.getBody().front();
  for (BlockArgument argument : mainBody.getArguments()) {
    FailureOr<AccountBuilder::Layout> layout = builder.layoutOf(
        main.getArgumentShardings().getShardings()[argument.getArgNumber()],
        main.getPartitioningAxes());
    if (failed(layout))
      return failure();
    account.tensors.push_back(
        {bytesOf(argument.getType()) / layout->physicalExtent,
         std::move(layout->axes), 0, end});
  }

  // Each kernel's results, then the reads of its operands, in order: a
  // kernel reads only earlier steps.
  llvm::DenseMap<std::pair<unsigned, unsigned>, Source> resultSource;
  llvm::DenseMap<unsigned, unsigned> edgeCopy;
  // The edge steps reading each kernel tensor and copy through kernel results
  // passing it on; their copies follow once every edge has one.
  llvm::DenseMap<unsigned, llvm::SmallVector<unsigned>> tensorEdgeSteps,
      copyEdgeSteps;
  for (auto [index, step] : llvm::enumerate(order.steps)) {
    if (step.kind == Step::Kind::Edge) {
      auto collective = cast<DistributedCollectiveOp>(step.op);
      FailureOr<std::pair<distributed::Binding, distributed::Binding>>
          bindings = getCollectiveBindings(collective);
      if (failed(bindings))
        return failure();
      FailureOr<AccountBuilder::Layout> input =
          builder.layoutOf(bindings->first);
      FailureOr<AccountBuilder::Layout> output =
          builder.layoutOf(bindings->second);
      if (failed(input) || failed(output))
        return failure();
      std::optional<unsigned> donatedTo =
          builder.donatedArgumentOf(index, 0, *output);
      // An edge the lowering merges into an identical earlier one
      // (Step::sameEdge) keeps its own copy here, though the lowered program
      // holds one buffer: the account errs high and may report an overflow
      // near capacity that the lowered program would not have.
      edgeCopy[index] = account.copies.size();
      account.copies.push_back(
          {static_cast<unsigned>(index),
           step.part,
           bytesOf(collective.getOutputType()) * output->factorExtent /
               output->physicalExtent,
           std::move(output->axes),
           std::move(input->dimensions),
           std::move(output->dimensions),
           axes[index].reduced,
           builder.pointAfter(index),
           -1,
           {},
           donatedTo ? Copy::Returned::Donated : Copy::Returned::No});
      continue;
    }
    if (step.kind != Step::Kind::Kernel)
      continue;
    auto kernel = cast<DistributedKernelOp>(step.op);
    unsigned point = builder.pointOf.at(index);
    KernelReads reads{static_cast<unsigned>(index), {}, {}};
    for (auto [operand, producer] : llvm::enumerate(step.operandInputs)) {
      const Producer &input = step.inputs[producer];
      std::optional<Source> source;
      if (input.step && order.steps[*input.step].kind == Step::Kind::Edge) {
        source = Source{Source::Kind::Copy, edgeCopy.at(*input.step)};
      } else if (input.step) {
        source = resultSource.at({*input.step, input.result});
      } else if (step.call == 0) {
        if (std::optional<unsigned> argument =
                mainArgumentOf(kernel.getArguments()[operand], mainBody))
          source = Source{Source::Kind::Tensor, *argument};
      }
      reads.operands.push_back(source);
    }
    Block &body = kernel.getBody().front();
    Operation *yield = body.getTerminator();
    // The results taking a donated argument's buffer, whose sources are set
    // before the results passing a buffer on read them.
    llvm::SmallDenseSet<unsigned> donatedResults;
    // Where the buffer a result passes on or is a fused view of
    // (AccountBuilder::bufferRoot) is held: an operand's source, a result this
    // kernel holds itself, or a body value an earlier result holds. Empty
    // when it is none of these, or the operand has no source.
    llvm::DenseMap<Value, Source> rootSource;
    FusedViews &views = builder.viewsOf(index);
    auto passedSource = [&](auto &self, Value value) -> std::optional<Source> {
      if (auto argument = dyn_cast<BlockArgument>(value))
        return reads.operands[argument.getArgNumber()];
      if (Value passed = builder.passedOn(reads.step, value))
        return self(self, passed);
      if (Operation *op = value.getDefiningOp();
          op && op->getNumOperands() == 1 && views.isUnmaterializedView(op))
        return self(self, op->getOperand(0));
      for (OpOperand &yielded : yield->getOpOperands())
        if (yielded.get() == value &&
            (!reads.passedThrough[yielded.getOperandNumber()] ||
             donatedResults.contains(yielded.getOperandNumber())))
          return reads.results[yielded.getOperandNumber()];
      if (auto found = rootSource.find(value); found != rootSource.end())
        return found->second;
      return std::nullopt;
    };
    // Every result passing a buffer on aliases that buffer, so the kernel's
    // own tensors come first.
    unsigned resultCount = yield->getNumOperands();
    reads.results.assign(resultCount, Source{Source::Kind::Tensor, 0});
    reads.passedThrough.assign(resultCount, false);
    llvm::SmallVector<unsigned> lastPoints;
    llvm::SmallVector<llvm::SmallVector<unsigned>> edgesReading;
    for (unsigned result : llvm::seq(resultCount)) {
      auto [last, edges] = builder.usesBeforeEdges(index, result);
      lastPoints.push_back(std::max(point, last.value_or(point)));
      edgesReading.push_back(std::move(edges));
    }
    auto resultLayout = [&](unsigned result) {
      return builder.layoutOf(
          kernel.getOutputShardings().getShardings()[result],
          kernel.getPartitioningAxes());
    };
    for (bool passingResults : {false, true}) {
      for (auto [result, value] : llvm::enumerate(yield->getOperands())) {
        auto [root, viewed] = builder.bufferRoot(index, value);
        bool passesOn = root != value;
        if (passesOn != passingResults)
          continue;
        unsigned last = lastPoints[result];
        std::pair<unsigned, unsigned> key = {static_cast<unsigned>(index),
                                             static_cast<unsigned>(result)};
        if (passesOn) {
          if (std::optional<Source> source =
                  passedSource(passedSource, value)) {
            // The result is the buffer it passes on: that tensor or copy is
            // held as long as either is read.
            if (source->kind == Source::Kind::Tensor) {
              Tensor &tensor = account.tensors[source->index];
              tensor.last = std::max(tensor.last, last);
              tensorEdgeSteps[source->index].append(edgesReading[result]);
            } else {
              Copy &copy = account.copies[source->index];
              copy.lastReader = std::max(copy.lastReader, int(last));
              copyEdgeSteps[source->index].append(edgesReading[result]);
            }
            source->viewed |= viewed;
            reads.results[result] = *source;
            reads.passedThrough[result] = true;
            resultSource[key] = *source;
            continue;
          }
        }
        FailureOr<AccountBuilder::Layout> layout = resultLayout(result);
        if (failed(layout))
          return failure();
        // A result main returns into a donated argument's buffer is that
        // argument's tensor, as a result passing a buffer on is.
        if (std::optional<unsigned> argument =
                builder.donatedArgumentOf(index, result, *layout)) {
          Source source{Source::Kind::Tensor, *argument};
          reads.results[result] = source;
          reads.passedThrough[result] = true;
          donatedResults.insert(result);
          resultSource[key] = source;
          continue;
        }
        // A fused view of a value the body makes holds that value, by its
        // body op's sharding.
        Value held = value;
        Operation *maker = root.getDefiningOp();
        auto shardings =
            viewed && maker
                ? maker->getAttrOfType<IndexedTensorShardingPerValueAttr>(
                      "distributed.output_shardings")
                : IndexedTensorShardingPerValueAttr();
        if (shardings) {
          held = root;
          layout = builder.layoutOf(
              shardings.getShardings()[cast<OpResult>(root).getResultNumber()],
              kernel.getPartitioningAxes());
          if (failed(layout))
            return failure();
        }
        Source source{Source::Kind::Tensor,
                      static_cast<unsigned>(account.tensors.size()),
                      held != value};
        reads.results[result] = source;
        resultSource[key] = source;
        // A tensor holding the body value a result passes on or views is
        // that value's for the kernel's other results too.
        if (held != value || (passesOn && !viewed))
          rootSource[root] = Source{source.kind, source.index};
        tensorEdgeSteps[account.tensors.size()] = edgesReading[result];
        account.tensors.push_back(
            {bytesOf(held.getType()) / layout->physicalExtent,
             std::move(layout->axes),
             point,
             last,
             {}});
      }
    }
    account.kernelReads.push_back(std::move(reads));
    FailureOr<std::optional<KernelBuffers>> buffers =
        builder.kernelBuffersOf(index, point);
    if (failed(buffers))
      return failure();
    if (*buffers)
      account.kernelBuffers.push_back(std::move(**buffers));
  }
  auto [reservedTensors, reservedCopies] =
      reservedBuffers(builder, resultSource, edgeCopy);
  for (unsigned tensor : reservedTensors)
    account.tensors[tensor].first = 0;
  for (unsigned copy : reservedCopies)
    account.copies[copy].returned = Copy::Returned::Reserved;

  // The pairs of axes an edge relates within a dimension.
  std::set<std::pair<unsigned, unsigned>> pairs;
  for (const Copy &copy : account.copies)
    for (auto [input, output] : llvm::zip_equal(copy.input, copy.output))
      for (const Factor &in : input)
        for (const Factor &out : output)
          if (in.kind == Factor::Kind::Logical &&
              out.kind == Factor::Kind::Logical && in.index != out.index)
            pairs.insert(std::minmax(in.index, out.index));
  account.relatedPairs.assign(pairs.begin(), pairs.end());
  // Each copy's readers, which all come after its edge.
  for (auto [index, copy] : llvm::enumerate(account.copies))
    for (unsigned reader : builder.readers.lookup({copy.step, 0})) {
      if (order.steps[reader].kind == Step::Kind::Edge) {
        // copyUsesUnder walks the copies in reverse, relying on this order.
        assert(edgeCopy.at(reader) > index &&
               "a reading edge's copy follows the copy it reads");
        copy.edgeReaders.push_back(edgeCopy.at(reader));
      } else
        copy.lastReader =
            std::max(copy.lastReader, int(builder.pointOf.at(reader)));
    }
  auto addEdgeReaders = [&](llvm::ArrayRef<unsigned> steps,
                            llvm::SmallVector<unsigned> &readers) {
    for (unsigned step : steps)
      readers.push_back(edgeCopy.at(step));
    llvm::sort(readers);
    readers.erase(std::unique(readers.begin(), readers.end()), readers.end());
  };
  for (auto &[tensor, steps] : tensorEdgeSteps)
    addEdgeReaders(steps, account.tensors[tensor].edgeReaders);
  for (auto &[copy, steps] : copyEdgeSteps) {
    addEdgeReaders(steps, account.copies[copy].edgeReaders);
    assert((account.copies[copy].edgeReaders.empty() ||
            account.copies[copy].edgeReaders.front() > copy) &&
           "a reading edge's copy follows the copy it reads");
  }
  return account;
}

double MemoryAccount::tile(const Plan &plan, double bytes,
                           llvm::ArrayRef<unsigned> axes) const {
  return tileOf(bytes, axes, shardsOf(plan, axisPrimes.size()));
}

namespace {

// A mesh digit run a dimension reads under a plan: the groups of a sharded
// logical axis, or a physical factor the IR fixes, with the product of the
// extents of the dimension's factors major to and including it. The dimension's
// size is the same on both sides of an edge, so equal products place the run's
// digits at equal strides.
struct HeldRun {
  const llvm::SmallVector<unsigned> *groups = nullptr;
  const MemoryAccount::Factor *physical = nullptr;
  uint64_t major = 1;

  bool operator==(const HeldRun &other) const {
    if (major != other.major || bool(groups) != bool(other.groups))
      return false;
    if (groups)
      return *groups == *other.groups;
    return physical->physicalAxis() == other.physical->physicalAxis() &&
           physical->stride == other.physical->stride &&
           physical->extent == other.physical->extent;
  }
};

llvm::SmallVector<HeldRun>
readDimension(llvm::ArrayRef<MemoryAccount::Factor> factors,
              const AxisShards &shards,
              llvm::ArrayRef<llvm::SmallVector<uint64_t>> axisPrimes) {
  llvm::SmallVector<HeldRun> read;
  uint64_t major = 1;
  for (const MemoryAccount::Factor &factor : factors) {
    switch (factor.kind) {
    case MemoryAccount::Factor::Kind::DeviceLocal:
      major *= factor.extent;
      break;
    case MemoryAccount::Factor::Kind::Physical:
      major *= factor.extent;
      read.push_back({nullptr, &factor, major});
      break;
    case MemoryAccount::Factor::Kind::Logical: {
      if (!shards.groups[factor.index].empty())
        read.push_back({&shards.groups[factor.index], nullptr,
                        major * shards.divisor[factor.index]});
      for (uint64_t prime : axisPrimes[factor.index])
        major *= prime;
      break;
    }
    }
  }
  return read;
}

bool copyHeldUnder(const MemoryAccount::Copy &copy, const AxisShards &shards,
                   llvm::ArrayRef<llvm::SmallVector<uint64_t>> axisPrimes) {
  if (llvm::any_of(copy.reduced,
                   [&](unsigned axis) { return shards.divisor[axis] > 1; }))
    return true;
  assert(copy.input.size() == copy.output.size() &&
         "an edge keeps its tensor's rank");
  for (auto [input, output] : llvm::zip_equal(copy.input, copy.output)) {
    if (readDimension(input, shards, axisPrimes) !=
        readDimension(output, shards, axisPrimes))
      return true;
  }
  return false;
}

// Per copy under `shards`, whether its edge moves data, and its last use; -1
// for none.
struct CopyUses {
  llvm::SmallVector<bool> moves;
  llvm::SmallVector<int> lastUse;

  // The last use, at least `last`, of a buffer the edges of the copies
  // `edgeReaders` read: a reading edge that moves data ends the use at the
  // first point after it (the transfer may still be in flight); one that moves
  // none aliases the buffer, so the use lasts to its own last use.
  int lastUseThrough(llvm::ArrayRef<MemoryAccount::Copy> copies,
                     llvm::ArrayRef<unsigned> edgeReaders, int last) const {
    for (unsigned reader : edgeReaders)
      last = std::max(last, moves[reader] ? int(copies[reader].first)
                                          : lastUse[reader]);
    return last;
  }
};

CopyUses copyUsesUnder(llvm::ArrayRef<MemoryAccount::Copy> copies,
                       const AxisShards &shards,
                       llvm::ArrayRef<llvm::SmallVector<uint64_t>> axisPrimes) {
  // Readers come after the edges they read, so a reverse walk knows each
  // reading edge's last use first.
  CopyUses uses;
  uses.moves.resize(copies.size());
  uses.lastUse.resize(copies.size());
  for (size_t index = copies.size(); index-- > 0;) {
    const MemoryAccount::Copy &copy = copies[index];
    uses.moves[index] = copyHeldUnder(copy, shards, axisPrimes);
    uses.lastUse[index] =
        uses.lastUseThrough(copies, copy.edgeReaders, copy.lastReader);
  }
  return uses;
}

llvm::SmallVector<std::optional<std::pair<unsigned, unsigned>>>
heldCopiesUnder(llvm::ArrayRef<MemoryAccount::Copy> copies,
                const CopyUses &uses) {
  llvm::SmallVector<std::optional<std::pair<unsigned, unsigned>>> ranges;
  for (auto [index, copy] : llvm::enumerate(copies)) {
    if (uses.moves[index] &&
        copy.returned != MemoryAccount::Copy::Returned::Donated &&
        uses.lastUse[index] >= int(copy.first))
      ranges.push_back(std::make_pair(
          copy.returned == MemoryAccount::Copy::Returned::Reserved ? 0u
                                                                   : copy.first,
          unsigned(uses.lastUse[index])));
    else
      ranges.push_back(std::nullopt);
  }
  return ranges;
}

llvm::SmallVector<unsigned>
heldTensorLastsUnder(llvm::ArrayRef<MemoryAccount::Tensor> tensors,
                     llvm::ArrayRef<MemoryAccount::Copy> copies,
                     const CopyUses &uses) {
  llvm::SmallVector<unsigned> lasts;
  for (const MemoryAccount::Tensor &tensor : tensors)
    lasts.push_back(
        uses.lastUseThrough(copies, tensor.edgeReaders, int(tensor.last)));
  return lasts;
}

} // namespace

bool MemoryAccount::copyHeld(const Plan &plan, const Copy &copy) const {
  return copyHeldUnder(copy, shardsOf(plan, axisPrimes.size()), axisPrimes);
}

llvm::SmallVector<std::optional<std::pair<unsigned, unsigned>>>
MemoryAccount::heldCopies(const Plan &plan) const {
  return heldCopiesUnder(
      copies,
      copyUsesUnder(copies, shardsOf(plan, axisPrimes.size()), axisPrimes));
}

llvm::SmallVector<unsigned>
MemoryAccount::heldTensorLasts(const Plan &plan) const {
  return heldTensorLastsUnder(
      tensors, copies,
      copyUsesUnder(copies, shardsOf(plan, axisPrimes.size()), axisPrimes));
}

namespace {

// The most bytes `kernel`'s buffers hold at one of its kept ops under
// `shards`.
double buffersHeldUnder(const MemoryAccount::KernelBuffers &kernel,
                        const AxisShards &shards) {
  llvm::SmallVector<double> divisors;
  for (llvm::ArrayRef<unsigned> axes : kernel.classes)
    divisors.push_back(tileOf(1, axes, shards));
  double most = 0;
  for (llvm::ArrayRef<double> op : kernel.fullest) {
    double held = 0;
    for (auto [bytes, scale] : llvm::zip_equal(op, divisors))
      held += bytes * scale;
    most = std::max(most, held);
  }
  return most;
}

} // namespace

double MemoryAccount::buffersHeld(const Plan &plan,
                                  const KernelBuffers &kernel) const {
  return buffersHeldUnder(kernel, shardsOf(plan, axisPrimes.size()));
}

llvm::SmallVector<double> MemoryAccount::held(const Plan &plan,
                                              bool withBuffers) const {
  AxisShards shards = shardsOf(plan, axisPrimes.size());
  // Interval adds as a difference array, then a prefix sum.
  llvm::SmallVector<double> held(pointSteps.size() + 1, 0);
  CopyUses uses = copyUsesUnder(copies, shards, axisPrimes);
  for (auto [tensor, last] :
       llvm::zip_equal(tensors, heldTensorLastsUnder(tensors, copies, uses))) {
    double tile = tileOf(tensor.bytes, tensor.axes, shards);
    held[tensor.first] += tile;
    held[last + 1] -= tile;
  }
  for (auto [copy, range] :
       llvm::zip_equal(copies, heldCopiesUnder(copies, uses))) {
    if (!range)
      continue;
    double tile = tileOf(copy.bytes, copy.axes, shards);
    held[range->first] += tile;
    held[range->second + 1] -= tile;
  }
  if (withBuffers)
    for (const KernelBuffers &kernel : kernelBuffers) {
      double tile = buffersHeldUnder(kernel, shards);
      held[kernel.point] += tile;
      held[kernel.point + 1] -= tile;
    }
  for (size_t point = 1; point < held.size(); ++point)
    held[point] += held[point - 1];
  held.pop_back();
  return held;
}

uint64_t memoryOverflow(llvm::ArrayRef<double> held, uint64_t capacity) {
  double most = held.empty() ? 0 : *llvm::max_element(held);
  return most > capacity ? std::ceil(most - capacity) : 0;
}

uint64_t memoryViolation(llvm::ArrayRef<double> held, uint64_t capacity) {
  double excess = 0;
  for (double bytes : held)
    if (bytes > capacity)
      excess += bytes - capacity;
  return std::ceil(excess);
}

uint64_t reliefTarget(uint64_t capacity, double margin) {
  assert(margin >= 0 && margin < 1 && "the option checks refuse other margins");
  if (margin == 0)
    return capacity;
  return uint64_t(std::floor((1 - margin) * double(capacity)));
}

namespace {

// Relief's candidate: a placement, the draft it gives and its violation.
struct Candidate {
  MemoryPlacement placement;
  Plan plan;
  uint64_t violation;
};

// The axes that can change what a point over `target` holds under `plan`
// (relieve's hot axes).
llvm::SmallVector<bool> hotAxes(const MemoryAccount &account,
                                llvm::ArrayRef<double> held, const Plan &plan,
                                uint64_t target, size_t axisCount) {
  // hotBefore[i]: how many of the points before i are hot.
  llvm::SmallVector<unsigned> hotBefore(held.size() + 1, 0);
  for (auto [point, bytes] : llvm::enumerate(held))
    hotBefore[point + 1] = hotBefore[point] + (bytes > target);
  auto anyHot = [&](unsigned first, unsigned last) {
    return hotBefore[last + 1] > hotBefore[first];
  };
  llvm::SmallVector<bool> hot(axisCount, false);
  // The axes deciding whether `copy`'s edge moves data.
  auto markEdgeAxes = [&](const MemoryAccount::Copy &copy) {
    for (unsigned axis : llvm::concat<const unsigned>(copy.axes, copy.reduced))
      hot[axis] = true;
    for (const auto &dimension :
         llvm::concat<const llvm::SmallVector<MemoryAccount::Factor>>(
             copy.input, copy.output))
      for (const MemoryAccount::Factor &factor : dimension)
        if (factor.kind == MemoryAccount::Factor::Kind::Logical)
          hot[factor.index] = true;
  };
  for (auto [tensor, last] :
       llvm::zip_equal(account.getTensors(), account.heldTensorLasts(plan))) {
    if (!anyHot(tensor.first, last))
      continue;
    for (unsigned axis : tensor.axes)
      hot[axis] = true;
    // An edge that moves no data and keeps the tensor alive into a hot point
    // would end it there if it moved data.
    if (last > tensor.last && anyHot(tensor.last + 1, last))
      for (unsigned reader : tensor.edgeReaders)
        if (!account.copyHeld(plan, account.getCopies()[reader]))
          markEdgeAxes(account.getCopies()[reader]);
  }
  for (const MemoryAccount::KernelBuffers &kernel : account.getKernelBuffers())
    if (anyHot(kernel.point, kernel.point))
      for (auto [index, axes] : llvm::enumerate(kernel.classes))
        if (llvm::any_of(kernel.fullest, [&](llvm::ArrayRef<double> op) {
              return op[index] > 0;
            }))
          for (unsigned axis : axes)
            hot[axis] = true;
  for (auto [copy, range] :
       llvm::zip_equal(account.getCopies(), account.heldCopies(plan))) {
    if (range && anyHot(range->first, range->second))
      markEdgeAxes(copy);
  }
  return hot;
}

// `plan` with `placement` made: its axes join its group, or a new group, and
// the evicted axes leave it.
Plan place(const Plan &plan, const MemoryPlacement &placement) {
  Plan placed = plan;
  if (placement.group == placed.groups.size())
    placed.groups.push_back(Group(placement.prime, {}));
  llvm::SmallVector<unsigned> &members = placed.groups[placement.group].axes;
  for (unsigned axis : placement.evicted)
    llvm::erase(members, axis);
  llvm::append_range(members, placement.axes);
  llvm::sort(members);
  return placed;
}

// The placements of `axes` (one axis, or a pair) in the legal `plan` (see
// relieve), with the members each evicts.
void placementsOf(
    const DigitProgram &program, const Plan &plan,
    const std::map<std::pair<unsigned, uint64_t>, unsigned> &sharded,
    llvm::ArrayRef<unsigned> axes,
    llvm::SmallVectorImpl<MemoryPlacement> &out) {
  llvm::SmallVector<uint64_t> primes(program.axes[axes.front()].primes);
  llvm::sort(primes);
  primes.erase(std::unique(primes.begin(), primes.end()), primes.end());
  for (uint64_t prime : primes) {
    bool free = llvm::all_of(axes, [&](unsigned axis) {
      auto found = sharded.find({axis, prime});
      return (found == sharded.end() ? 0 : found->second) <
             program.digitCount(axis, prime);
    });
    if (!free)
      continue;
    unsigned groupsOfPrime = 0;
    for (auto [index, group] : llvm::enumerate(plan.groups)) {
      if (group.prime != prime)
        continue;
      ++groupsOfPrime;
      if (llvm::any_of(axes, [&](unsigned axis) {
            return llvm::is_contained(group.axes, axis);
          }))
        continue;
      MemoryPlacement placement{
          llvm::SmallVector<unsigned, 2>(axes), prime, unsigned(index), {}};
      for (unsigned member : group.axes)
        if (llvm::any_of(axes, [&](unsigned axis) {
              return program.conflict(axis, member);
            }))
          placement.evicted.push_back(member);
      out.push_back(std::move(placement));
    }
    if (groupsOfPrime < program.meshDigitCount(prime))
      out.push_back({llvm::SmallVector<unsigned, 2>(axes),
                     prime,
                     unsigned(plan.groups.size()),
                     {}});
  }
}

// The order relief's ties fall back to: (axes, prime, group), rising.
bool placementBefore(const MemoryPlacement &a, const MemoryPlacement &b) {
  return std::tie(a.axes, a.prime, a.group) <
         std::tie(b.axes, b.prime, b.group);
}

} // namespace

FailureOr<Relief> relieve(const MemoryAccount &account,
                          const DigitProgram &program, Draft draft,
                          uint64_t target, TiedGains gains,
                          llvm::ArrayRef<unsigned> barred) {
  assert(llvm::is_sorted(barred) && "the bar is sorted");
  auto isBarred = [&](unsigned axis) {
    return std::binary_search(barred.begin(), barred.end(), axis);
  };
  Relief relief{std::move(draft), {}, false};
  Plan &plan = relief.draft.plan;
  while (true) {
    llvm::SmallVector<double> held = account.held(plan);
    uint64_t now = memoryViolation(held, target);
    if (now == 0) {
      relief.fits = true;
      return relief;
    }
    llvm::SmallVector<bool> hot =
        hotAxes(account, held, plan, target, program.axes.size());
    std::map<std::pair<unsigned, uint64_t>, unsigned> sharded = counts(plan);
    llvm::SmallVector<MemoryPlacement> placements;
    for (auto [axis, isHot] : llvm::enumerate(hot))
      if (isHot && !isBarred(axis))
        placementsOf(program, plan, sharded, {unsigned(axis)}, placements);
    for (auto [first, second] : account.getRelatedPairs())
      if ((hot[first] || hot[second]) && !program.conflict(first, second) &&
          !isBarred(first) && !isBarred(second))
        placementsOf(program, plan, sharded, {first, second}, placements);

    std::vector<Candidate> relieving;
    for (MemoryPlacement &placement : placements) {
      Plan placed = place(plan, placement);
      assert(!legality(program, placed) && "a placement keeps the plan legal");
      uint64_t after = memoryViolation(account.held(placed), target);
      if (after < now)
        relieving.push_back({std::move(placement), std::move(placed), after});
    }
    if (relieving.empty())
      return relief;

    // The largest relief, and the candidates tied with it on relief and then
    // on evictions.
    uint64_t least = now;
    for (const Candidate &candidate : relieving)
      least = std::min(least, candidate.violation);
    double tolerance = double(now - least) * 1e-6;
    std::vector<Candidate> tied;
    for (Candidate &candidate : relieving)
      if (double(candidate.violation - least) <= tolerance)
        tied.push_back(std::move(candidate));
    size_t fewest = tied.front().placement.evicted.size();
    for (const Candidate &candidate : tied)
      fewest = std::min(fewest, candidate.placement.evicted.size());
    llvm::erase_if(tied, [&](const Candidate &candidate) {
      return candidate.placement.evicted.size() != fewest;
    });
    llvm::sort(tied, [](const Candidate &a, const Candidate &b) {
      return placementBefore(a.placement, b.placement);
    });
    size_t chosen = 0;
    if (tied.size() > 1) {
      llvm::SmallVector<MemoryPlacement> tiedPlacements;
      for (const Candidate &candidate : tied)
        tiedPlacements.push_back(candidate.placement);
      FailureOr<llvm::SmallVector<double>> tiedGains =
          gains(relief.draft, tiedPlacements);
      if (failed(tiedGains))
        return failure();
      // The first of the highest gain, in the fallback order.
      for (size_t index = 1; index < tied.size(); ++index)
        if ((*tiedGains)[index] > (*tiedGains)[chosen])
          chosen = index;
    }
    Candidate &step = tied[chosen];
    relief.steps.push_back({step.placement, now - step.violation});
    plan = std::move(step.plan);
  }
}

FailureOr<PressureRepair> pressureRepair(const MemoryAccount &account,
                                         const DigitProgram &program,
                                         Draft placed, uint64_t aim,
                                         TiedGains gains, FillRepair fill) {
  llvm::SmallVector<unsigned> barred = placed.takenAxes;
  FailureOr<Relief> relieved =
      relieve(account, program, std::move(placed), aim, gains, barred);
  if (failed(relieved))
    return failure();
  FailureOr<Plan> filled = fill(relieved->draft);
  if (failed(filled))
    return failure();
  PressureRepair repair{std::move(*relieved), std::move(*filled), {}};
  if (memoryViolation(account.held(repair.filled), aim) == 0)
    return repair;
  // The relieved draft's hints still index the filled plan: the fill only adds
  // groups after its own.
  const Draft &relievedDraft = repair.barred.draft;
  Draft refilled{repair.filled,
                 relievedDraft.removed,
                 {},
                 relievedDraft.hints,
                 relievedDraft.takenAxes};
  FailureOr<Relief> again =
      relieve(account, program, std::move(refilled), aim, gains, /*barred=*/{});
  if (failed(again))
    return failure();
  repair.again = std::move(*again);
  return repair;
}

namespace {

// Whether the edge `part` moves data between devices: it reduces over a mesh
// digit, or some mesh digit is held on one side only, in another dimension or
// at another stride. Otherwise it only regroups device-local digits.
bool movesData(const CollectivePart &part) {
  const CollectiveLayouts &layouts = part.layouts;
  if (!layouts.reducedDigits.empty())
    return true;
  for (auto [input, output] :
       llvm::zip_equal(layouts.input.layout, layouts.output.layout)) {
    if (bool(input) != bool(output))
      return true;
    if (input && (input->dimension != output->dimension ||
                  getDigitWeight(layouts.input, *input) !=
                      getDigitWeight(layouts.output, *output)))
      return true;
  }
  return false;
}

// Whether some binding may make `copy`'s edge move nothing although the
// account holds its copy under `shards`: it reduces over no sharded axis, and
// each dimension holds a fixed physical factor on some side, which a group may
// be bound onto, or holds the same groups on both sides, whose order and
// strides may then depend on the binding. A dimension holding `A{g0,g1}`
// against `[B{g0}, C{g1}]`, B fully sharded, is an identity only when g0's mesh
// digit is below g1's. There the account over-counts, which memory-check
// accepts.
bool copyMayVanish(const MemoryAccount::Copy &copy, const AxisShards &shards) {
  if (llvm::any_of(copy.reduced,
                   [&](unsigned axis) { return shards.divisor[axis] > 1; }))
    return false;
  auto heldGroups = [&](llvm::ArrayRef<MemoryAccount::Factor> factors,
                        bool &physical) {
    llvm::SmallVector<unsigned> groups;
    for (const MemoryAccount::Factor &factor : factors) {
      if (factor.kind == MemoryAccount::Factor::Kind::Physical)
        physical = true;
      else if (factor.kind == MemoryAccount::Factor::Kind::Logical)
        llvm::append_range(groups, shards.groups[factor.index]);
    }
    llvm::sort(groups);
    return groups;
  };
  for (auto [input, output] : llvm::zip_equal(copy.input, copy.output)) {
    bool physical = false;
    llvm::SmallVector<unsigned> in = heldGroups(input, physical);
    llvm::SmallVector<unsigned> out = heldGroups(output, physical);
    if (!physical && in != out)
      return false;
  }
  return true;
}

} // namespace

llvm::SmallVector<std::string>
describeMemoryMismatch(const MemoryAccount &account, const ProgramOrder &order,
                       const Plan &plan, const LeafParts &parts) {
  llvm::SmallVector<std::string> mismatches;
  auto tileOfSource = [&](const MemoryAccount::Source &source) {
    if (source.kind == MemoryAccount::Source::Kind::Copy) {
      const MemoryAccount::Copy &copy = account.getCopies()[source.index];
      return account.tile(plan, copy.bytes, copy.axes);
    }
    const MemoryAccount::Tensor &tensor = account.getTensors()[source.index];
    return account.tile(plan, tensor.bytes, tensor.axes);
  };
  auto compare = [&](unsigned step, llvm::StringRef what, size_t index,
                     double accountTile, const TensorAssignment &assignment,
                     Value value) {
    std::optional<double> bound = staticTensorBytes(getLocalType(
        assignment, cast<RankedTensorType>(value.getType()).getElementType()));
    assert(bound && "the account was built from static tensor types");
    if (std::abs(*bound - accountTile) <= 0.5)
      return;
    std::string text =
        "kernel step " + std::to_string(step) + " " + what.str() + " " +
        std::to_string(index) + ": the account holds " +
        std::to_string(std::llround(accountTile)) + " bytes, its part " +
        std::to_string(std::llround(*bound));
    mismatches.push_back(std::move(text));
  };
  for (const MemoryAccount::KernelReads &reads : account.getKernelReads()) {
    const KernelPart &part = parts.kernels[order.steps[reads.step].part];
    DistributedKernelOp kernel = part.kernel;
    Block &body = kernel.getBody().front();
    for (auto [index, source] : llvm::enumerate(reads.operands))
      if (source && !source->viewed)
        compare(reads.step, "operand", index, tileOfSource(*source),
                part.assignment.inputs[index], body.getArgument(index));
    for (auto [index, source] : llvm::enumerate(reads.results))
      if (!source.viewed)
        compare(reads.step, "result", index, tileOfSource(source),
                part.assignment.outputs[index],
                body.getTerminator()->getOperand(index));
  }
  AxisShards shards = shardsOf(plan, account.getAxisCount());
  std::vector<const CollectivePart *> collectives = collectivesByEdge(parts);
  for (const MemoryAccount::Copy &copy : account.getCopies()) {
    bool held = account.copyHeld(plan, copy);
    const CollectivePart *part = collectives[copy.edge];
    bool moves = part && movesData(*part);
    // An over-count that depends on the binding is the account's upper bound,
    // so it is not reported.
    if (held && !moves && copyMayVanish(copy, shards))
      continue;
    if (held != moves)
      mismatches.push_back(
          "edge step " + std::to_string(copy.step) + ": the account " +
          (held ? "holds" : "holds no") + " copy, its part " +
          (moves ? "moves data between devices" : "moves none"));
  }
  return mismatches;
}

} // namespace mlir::enzyme::distributed::lns
