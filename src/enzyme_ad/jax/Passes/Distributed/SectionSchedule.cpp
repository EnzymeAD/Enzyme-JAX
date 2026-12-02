#include "src/enzyme_ad/jax/Passes/Distributed/SectionSchedule.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/ComputeCost.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"

#include "mlir/IR/Builders.h"
#include "mlir/Interfaces/FunctionInterfaces.h"

#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"

#include <algorithm>
#include <cassert>
#include <functional>
#include <queue>
#include <utility>
#include <vector>

namespace mlir::enzyme::distributed {

namespace {

bool isSection(Operation *op) {
  return isa<DistributedKernelOp, DistributedCallOp>(op);
}

// The static bytes of `value` at its global type. A kernel's or a call's
// results are local, so their global types are the kernel's yielded values'
// and the callee's results'. A value without static bytes (not a static,
// sized tensor) holds none.
double globalBytes(Value value) {
  Type type = value.getType();
  if (auto result = dyn_cast<OpResult>(value)) {
    unsigned number = result.getResultNumber();
    if (auto kernel = dyn_cast<DistributedKernelOp>(result.getOwner()))
      type = kernel.getBody()
                 .front()
                 .getTerminator()
                 ->getOperand(number)
                 .getType();
    else if (auto call = dyn_cast<DistributedCallOp>(result.getOwner()))
      type = cast<FunctionOpInterface>(call.resolveCallable())
                 .getResultTypes()[number];
  }
  return staticTensorBytes(type).value_or(0);
}

// The reads of `reader` in `block`, followed back through glue to a section
// or a block argument. Values defined outside the block (module-level axis
// metadata) are not dependencies of the body.
SmallVector<SectionRead>
readsOf(Block &block, Operation *reader,
        const llvm::DenseMap<Operation *, unsigned> &sectionIndex) {
  SmallVector<SectionRead> reads;
  // The values visited, one set per viaCollective.
  llvm::DenseSet<Value> visited[2];
  SmallVector<std::pair<Value, bool>> worklist;
  SmallVector<Value> readerValues = blockValuesReadBy(reader, block);
  for (Value operand : llvm::reverse(readerValues))
    worklist.push_back({operand, false});
  while (!worklist.empty()) {
    auto [value, viaCollective] = worklist.pop_back_val();
    if (!visited[viaCollective].insert(value).second)
      continue;
    if (isa<BlockArgument>(value)) {
      reads.push_back({std::nullopt, value, globalBytes(value), viaCollective});
      continue;
    }
    Operation *definition = value.getDefiningOp();
    if (auto found = sectionIndex.find(definition);
        found != sectionIndex.end()) {
      reads.push_back(
          {found->second, value, globalBytes(value), viaCollective});
      continue;
    }
    bool throughCollective =
        viaCollective || isa<DistributedCollectiveOp>(definition);
    SmallVector<Value> definitionValues = blockValuesReadBy(definition, block);
    for (Value operand : llvm::reverse(definitionValues))
      worklist.push_back({operand, throughCollective});
  }
  return reads;
}

// Per section, its distinct producer sections and its distinct consumers.
struct SectionLinks {
  SmallVector<SmallVector<unsigned>> producers;
  SmallVector<SmallVector<unsigned>> consumers;
};

SectionLinks linksOf(const SectionGraph &graph) {
  size_t count = graph.sections.size();
  SectionLinks links;
  links.producers.resize(count);
  links.consumers.resize(count);
  for (unsigned reader : llvm::seq<unsigned>(count)) {
    for (const SectionRead &read : graph.reads[reader])
      if (read.producer)
        links.producers[reader].push_back(*read.producer);
    llvm::sort(links.producers[reader]);
    links.producers[reader].erase(llvm::unique(links.producers[reader]),
                                  links.producers[reader].end());
    for (unsigned producer : links.producers[reader])
      links.consumers[producer].push_back(reader);
  }
  return links;
}

// The sections reachable from `start` along `next`, `start` included.
llvm::BitVector reachable(unsigned start,
                          ArrayRef<SmallVector<unsigned>> next) {
  llvm::BitVector seen(next.size());
  SmallVector<unsigned> worklist{start};
  seen.set(start);
  while (!worklist.empty())
    for (unsigned neighbour : next[worklist.pop_back_val()])
      if (!seen.test(neighbour)) {
        seen.set(neighbour);
        worklist.push_back(neighbour);
      }
  return seen;
}

#ifndef NDEBUG
// Every value of `block` an op reads, directly or in a nested op, is defined
// by an op that precedes it.
void assertBlockOrderValid(Block &block) {
  llvm::DenseMap<Operation *, size_t> position;
  for (auto [index, op] : llvm::enumerate(block))
    position[&op] = index;
  for (Operation &op : block)
    for (Value value : blockValuesReadBy(&op, block))
      if (Operation *definition = value.getDefiningOp())
        assert(position.at(definition) < position.at(&op) &&
               "the section schedule moved a use before its definition");
}
#endif

} // namespace

FailureOr<SectionGraph> SectionGraph::build(Block &block) {
  SectionGraph graph;
  llvm::DenseMap<Operation *, unsigned> sectionIndex;
  for (Operation &op : block.without_terminator()) {
    if (isSection(&op)) {
      sectionIndex[&op] = graph.sections.size();
      graph.sections.push_back(&op);
    } else if (op.getNumRegions() != 0 && !isa<DistributedCollectiveOp>(op)) {
      return op.emitError() << "the section schedule has no section kind for "
                               "a top-level op with a region";
    }
  }
  for (Operation *section : graph.sections)
    graph.reads.push_back(readsOf(block, section, sectionIndex));
  graph.results = readsOf(block, block.getTerminator(), sectionIndex);
  for (BlockArgument argument : block.getArguments())
    graph.argumentBytes += globalBytes(argument);
  return graph;
}

SmallVector<unsigned> listSchedule(const SectionGraph &graph,
                                   SectionPriority priority) {
  assert(priority == SectionPriority::Position && "only Position exists");
  SectionLinks links = linksOf(graph);
  size_t count = graph.sections.size();
  SmallVector<unsigned> unplacedProducers;
  for (unsigned section : llvm::seq<unsigned>(count))
    unplacedProducers.push_back(links.producers[section].size());

  std::priority_queue<unsigned, std::vector<unsigned>, std::greater<unsigned>>
      ready;
  for (unsigned section : llvm::seq<unsigned>(count))
    if (unplacedProducers[section] == 0)
      ready.push(section);
  SmallVector<unsigned> order;
  while (!ready.empty()) {
    unsigned chosen = ready.top();
    ready.pop();
    order.push_back(chosen);
    for (unsigned consumer : links.consumers[chosen])
      if (--unplacedProducers[consumer] == 0)
        ready.push(consumer);
  }
  assert(order.size() == count && "the section graph is acyclic");
  return order;
}

ScheduleMeasure measure(const SectionGraph &graph, ArrayRef<unsigned> order) {
  size_t count = graph.sections.size();
  assert(order.size() == count && "an order places every section");
  SmallVector<unsigned> position(count);
  for (auto [index, section] : llvm::enumerate(order))
    position[section] = index;

  // Each result is held from its section to its last reader; the terminator
  // reads at the last position.
  llvm::DenseMap<Value, unsigned> lastRead;
  auto noteRead = [&](const SectionRead &read, unsigned at) {
    if (!read.producer)
      return;
    unsigned &last = lastRead.try_emplace(read.value, at).first->second;
    last = std::max(last, at);
  };
  for (unsigned reader : llvm::seq<unsigned>(count))
    for (const SectionRead &read : graph.reads[reader])
      noteRead(read, position[reader]);
  for (const SectionRead &read : graph.results)
    noteRead(read, count == 0 ? 0 : count - 1);

  // Per position, the change in held bytes: a result's bytes are added at its
  // section and removed just after its last read.
  SmallVector<double> change(count + 1, 0);
  for (unsigned section : llvm::seq<unsigned>(count)) {
    for (Value result : graph.sections[section]->getResults()) {
      unsigned first = position[section];
      unsigned last = std::max(first, lastRead.lookup(result));
      double bytes = globalBytes(result);
      change[first] += bytes;
      change[last + 1] -= bytes;
    }
  }
  ScheduleMeasure result;
  result.peakBytes = graph.argumentBytes;
  double held = graph.argumentBytes;
  for (unsigned at : llvm::seq<unsigned>(count)) {
    held += change[at];
    result.peakBytes = std::max(result.peakBytes, held);
  }

  SectionLinks links = linksOf(graph);
  for (unsigned reader : llvm::seq<unsigned>(count)) {
    SmallVector<std::optional<unsigned>> producers;
    for (const SectionRead &read : graph.reads[reader])
      if (read.viaCollective)
        producers.push_back(read.producer);
    llvm::sort(producers);
    producers.erase(llvm::unique(producers), producers.end());
    if (producers.empty())
      continue;
    llvm::BitVector descendants = reachable(reader, links.consumers);
    for (std::optional<unsigned> producer : producers) {
      llvm::BitVector fixed = descendants;
      unsigned headStart = position[reader];
      if (producer) {
        fixed |= reachable(*producer, links.producers);
        headStart -= position[*producer] + 1;
      }
      result.candidateEdges.push_back(
          {producer, reader, headStart, fixed.all()});
    }
  }
  return result;
}

void apply(Block &block, const SectionGraph &graph, ArrayRef<unsigned> order,
           ArrayRef<std::pair<Operation *, Operation *>> heldAfter) {
  assert(order.size() == graph.sections.size() &&
         "an order places every section");
  // The glue ops in block order, and per glue op how many distinct defining
  // ops in the block it still waits on.
  SmallVector<Operation *> glue;
  for (Operation &op : block.without_terminator())
    if (!isSection(&op))
      glue.push_back(&op);
  auto definitionsIn = [&](Operation *op) {
    llvm::SmallSetVector<Operation *, 4> definitions;
    for (Value value : blockValuesReadBy(op, block))
      if (Operation *definition = value.getDefiningOp())
        definitions.insert(definition);
    return definitions;
  };
  SmallVector<unsigned> unplacedDefinitions(glue.size());
  llvm::DenseMap<Operation *, SmallVector<unsigned>> glueUsers;
  llvm::DenseMap<Operation *, unsigned> glueIndex;
  for (auto [index, op] : llvm::enumerate(glue)) {
    glueIndex[op] = index;
    for (Operation *definition : definitionsIn(op)) {
      ++unplacedDefinitions[index];
      glueUsers[definition].push_back(index);
    }
  }
  SmallVector<bool> held(glue.size(), false);
  for (auto [op, section] : heldAfter) {
    assert(isSection(section) && "a held collective follows a section");
    unsigned index = glueIndex.at(op);
    held[index] = true;
    ++unplacedDefinitions[index];
    glueUsers[section].push_back(index);
  }

  // After each placement, the glue it makes ready goes right after it, along
  // with any glue that placing that glue makes ready: glue not held first,
  // then lowest block index first.
  SmallVector<Operation *> sequence;
  using Ready = std::pair<bool, unsigned>;
  std::priority_queue<Ready, std::vector<Ready>, std::greater<Ready>> readyGlue;
  auto release = [&](Operation *placed) {
    for (unsigned user : glueUsers.lookup(placed))
      if (--unplacedDefinitions[user] == 0)
        readyGlue.push({held[user], user});
  };
  auto placeReadyGlue = [&] {
    while (!readyGlue.empty()) {
      Operation *op = glue[readyGlue.top().second];
      readyGlue.pop();
      sequence.push_back(op);
      release(op);
    }
  };
  for (unsigned index : llvm::seq<unsigned>(glue.size()))
    if (unplacedDefinitions[index] == 0)
      readyGlue.push({held[index], index});
  placeReadyGlue();
  for (unsigned section : order) {
    sequence.push_back(graph.sections[section]);
    release(graph.sections[section]);
    placeReadyGlue();
  }
  assert(sequence.size() == graph.sections.size() + glue.size() &&
         "every glue op's definitions are placed");

  Operation *terminator = block.getTerminator();
  for (Operation *op : sequence)
    op->moveBefore(terminator);
#ifndef NDEBUG
  assertBlockOrderValid(block);
#endif
}

LogicalResult applyBodyOrder(const BodyOrder &order, bool tag) {
  FailureOr<SectionGraph> graph = SectionGraph::build(*order.block);
  if (failed(graph))
    return failure();
  llvm::DenseMap<Operation *, unsigned> sectionIndex;
  for (auto [index, section] : llvm::enumerate(graph->sections))
    sectionIndex[section] = index;
  llvm::SmallPtrSet<Operation *, 16> listed(order.kernels.begin(),
                                            order.kernels.end());
  SmallVector<unsigned> sections;
  auto next = order.kernels.begin();
  for (auto [index, section] : llvm::enumerate(graph->sections)) {
    if (!listed.contains(section)) {
      sections.push_back(index);
      continue;
    }
    sections.push_back(sectionIndex.at(*next));
    ++next;
  }
  assert(next == order.kernels.end() && "the order lists the body's kernels");
  apply(*order.block, *graph, sections, order.held);
  if (!tag)
    return success();
  Builder builder(order.block->getParentOp()->getContext());
  int64_t position = 0;
  for (Operation &op : order.block->without_terminator())
    if (isa<DistributedKernelOp, DistributedAwait>(op))
      op.setAttr(kOrderAttrName, builder.getI64IntegerAttr(position++));
  return success();
}

} // namespace mlir::enzyme::distributed
