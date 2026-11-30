#include "src/enzyme_ad/jax/Passes/Distributed/HloScheduling/HloRoundTrip.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/ErrorHandling.h"

#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/hlo/transforms/collectives/async_collective_creator.h"
#include "xla/hlo/translate/mhlo_to_hlo/mlir_hlo_to_hlo.h"
#include "xla/service/hlo.pb.h"
#include "xla/xla.pb.h"

#include <limits>
#include <queue>
#include <string>

namespace mlir::enzyme::distributed {

namespace {

constexpr llvm::StringLiteral kTagPrefix = "enzymexla.sched.";

bool isAsyncDone(const xla::HloInstruction *instruction) {
  return instruction->opcode() == xla::HloOpcode::kAsyncDone;
}

// Stops on a failed XLA call whose input this library built itself, so a
// failure is a bug here rather than in the program.
void checkInternal(const absl::Status &status, const Twine &step) {
  if (!status.ok())
    llvm::report_fatal_error("can't " + step + ": " +
                             std::string(status.message()));
}

} // namespace

SmallVector<Operation *> taggedOps(func::FuncOp entry) {
  SmallVector<Operation *> ops;
  for (Operation &op : entry.getBody().front().without_terminator())
    ops.push_back(&op);
  return ops;
}

bool isProgramLeaf(Operation *op) {
  return op->hasTrait<OpTrait::ConstantLike>() ||
         isa<stablehlo::PartitionIdOp>(op);
}

std::optional<unsigned> tagOf(const xla::HloInstruction *instruction) {
  llvm::StringRef name = instruction->metadata().op_name();
  unsigned tag;
  if (!name.consume_front(kTagPrefix) || name.getAsInteger(10, tag))
    return std::nullopt;
  return tag;
}

bool isPlumbing(const xla::HloInstruction *instruction) {
  return instruction->opcode() == xla::HloOpcode::kTuple ||
         instruction->opcode() == xla::HloOpcode::kGetTupleElement;
}

std::vector<std::optional<size_t>>
representativeInstructions(size_t tagCount,
                           ArrayRef<xla::HloInstruction *> sequence) {
  std::vector<std::optional<size_t>> start(tagCount), result(tagCount),
      last(tagCount);
  for (auto [index, instruction] : llvm::enumerate(sequence)) {
    std::optional<unsigned> tag = tagOf(instruction);
    if (!tag || isAsyncDone(instruction))
      continue;
    assert(*tag < tagCount && "tags index the entry's ops");
    if (instruction->opcode() == xla::HloOpcode::kAsyncStart)
      start[*tag] = index;
    if (!isPlumbing(instruction))
      result[*tag] = index;
    last[*tag] = index;
  }
  for (size_t tag = 0; tag < tagCount; ++tag)
    if (!start[tag])
      start[tag] = result[tag] ? result[tag] : last[tag];
  return start;
}

FailureOr<std::unique_ptr<xla::HloModule>> convertToAsyncHlo(func::FuncOp entry,
                                                             unsigned devices) {
  MLIRContext *context = entry.getContext();

  // A module of the entry alone, named main (the exporter's entry name), with
  // the source module's mhlo attributes and the symbols the entry names other
  // than functions, such as the sdy.mesh a collective's replica groups name.
  ModuleOp source = entry->getParentOfType<ModuleOp>();
  OwningOpRef<ModuleOp> copy = ModuleOp::create(entry.getLoc());
  for (NamedAttribute attribute : source->getAttrs())
    if (attribute.getName().strref().starts_with("mhlo."))
      (*copy)->setAttr(attribute.getName(), attribute.getValue());
  SymbolTable sourceSymbols(source);
  llvm::SmallPtrSet<Operation *, 4> copied;
  if (std::optional<SymbolTable::UseRange> uses =
          SymbolTable::getSymbolUses(entry.getOperation()))
    for (const SymbolTable::SymbolUse &use : *uses) {
      Operation *symbol =
          sourceSymbols.lookup(use.getSymbolRef().getRootReference());
      if (symbol && !isa<func::FuncOp>(symbol) && copied.insert(symbol).second)
        copy->push_back(symbol->clone());
    }
  func::FuncOp main = entry.clone();
  main.setSymName("main");
  main.setPublic();
  copy->push_back(main);
  for (auto [tag, op] : llvm::enumerate(taggedOps(main)))
    op->setLoc(
        NameLoc::get(StringAttr::get(context, Twine(kTagPrefix) + Twine(tag))));

  // The direct exporter, without the StableHLO optimizations
  // xla::ConvertStablehloToHlo runs first: they would fold and merge ops, so
  // instructions would no longer match the entry's ops.
  xla::HloProto proto;
  mlir::MlirToHloConversionOptions options;
  options.direct_stablehlo_to_hlo = true;
  options.return_tuple = false;
  if (absl::Status status = mlir::ConvertMlirHloToHlo(*copy, &proto, options);
      !status.ok())
    return entry.emitError() << "can't convert the program to HLO: "
                             << std::string(status.message());
  absl::StatusOr<xla::HloModuleConfig> config =
      xla::HloModule::CreateModuleConfigFromProto(proto.hlo_module(),
                                                  xla::DebugOptions());
  checkInternal(config.status(), "configure the HLO module");
  config->set_replica_count(1);
  config->set_num_partitions(devices);
  absl::StatusOr<std::unique_ptr<xla::HloModule>> module =
      xla::HloModule::CreateFromProto(proto.hlo_module(), *config);
  checkInternal(module.status(), "build the HLO module");

  // Makes every kind of collective an async-start/async-done pair, as XLA:GPU
  // does.
  xla::AsyncCollectiveCreator::CollectiveCreatorConfig async;
  async.convert_all_reduce = xla::HloPredicateTrue;
  async.convert_all_gather = xla::HloPredicateTrue;
  async.convert_collective_broadcast = xla::HloPredicateTrue;
  async.convert_collective_permute = xla::HloPredicateTrue;
  async.convert_all_to_all = xla::HloPredicateTrue;
  async.convert_reduce_scatter = xla::HloPredicateTrue;
  async.convert_ragged_all_to_all = xla::HloPredicateTrue;
  async.use_generic_async_start_done = true;
  checkInternal(
      xla::AsyncCollectiveCreator(std::move(async)).Run(module->get()).status(),
      "make the collectives asynchronous");
  return std::move(*module);
}

std::vector<xla::HloInstruction *> baseSequence(const xla::HloModule &module,
                                                DonePlacement dones) {
  const xla::HloComputation *computation = module.entry_computation();
  std::vector<xla::HloInstruction *> postOrder =
      computation->MakeInstructionPostOrder();
  constexpr double kEnd = std::numeric_limits<double>::infinity();

  // Each instruction's key, the position in program order where it belongs:
  //  - a tagged instruction: its op's index;
  //  - a done: half a step before its collective's first reader (or the end),
  //    or half a step after its start;
  //  - a parameter: before everything;
  //  - other untagged instructions (constants, plumbing): with the latest of
  //    their operands, so a constant comes before everything.
  DenseMap<const xla::HloInstruction *, double> key;
  for (const xla::HloInstruction *instruction : postOrder)
    if (std::optional<unsigned> tag = tagOf(instruction);
        tag && !isAsyncDone(instruction))
      key[instruction] = *tag;

  // The first program position that reads `instruction`, the result of the
  // collective of tag `collective`: instructions of the collective itself
  // (its tuple's elements) and untagged plumbing pass the result on.
  std::function<double(const xla::HloInstruction *, unsigned)> firstReader =
      [&](const xla::HloInstruction *instruction, unsigned collective) {
        double first = kEnd;
        for (const xla::HloInstruction *user : instruction->users()) {
          std::optional<unsigned> tag = tagOf(user);
          first = std::min(first, tag && *tag != collective
                                      ? double(*tag)
                                      : firstReader(user, collective));
        }
        return first;
      };
  for (const xla::HloInstruction *instruction : postOrder) {
    if (!isAsyncDone(instruction))
      continue;
    std::optional<unsigned> tag = tagOf(instruction);
    assert(tag && "AsyncCollectiveCreator copies a collective's metadata to "
                  "its done");
    unsigned collective = *tag;
    key[instruction] = dones == DonePlacement::AfterStart
                           ? collective + 0.5
                           : firstReader(instruction, collective) - 0.5;
  }
  for (const xla::HloInstruction *instruction : postOrder) {
    if (key.count(instruction))
      continue;
    double latest = -1;
    for (const xla::HloInstruction *operand : instruction->operands())
      latest = std::max(latest, key.lookup(operand));
    key[instruction] = latest;
  }

  // Takes the ready instruction of least key, ties in post order. Every
  // instruction is taken as soon as its operands allow, so exactly the
  // program's order comes out.
  DenseMap<const xla::HloInstruction *, unsigned> postIndex, waiting;
  for (auto [index, instruction] : llvm::enumerate(postOrder)) {
    postIndex[instruction] = index;
    waiting[instruction] = instruction->unique_operands().size() +
                           instruction->control_predecessors().size();
  }
  auto later = [&](xla::HloInstruction *a, xla::HloInstruction *b) {
    return std::make_pair(key[a], postIndex[a]) >
           std::make_pair(key[b], postIndex[b]);
  };
  std::priority_queue<xla::HloInstruction *, std::vector<xla::HloInstruction *>,
                      decltype(later)>
      ready(later);
  for (xla::HloInstruction *instruction : postOrder)
    if (waiting[instruction] == 0)
      ready.push(instruction);
  std::vector<xla::HloInstruction *> sequence;
  sequence.reserve(postOrder.size());
  while (!ready.empty()) {
    xla::HloInstruction *next = ready.top();
    ready.pop();
    sequence.push_back(next);
    auto release = [&](xla::HloInstruction *successor) {
      if (--waiting[successor] == 0)
        ready.push(successor);
    };
    for (xla::HloInstruction *user : next->users())
      release(user);
    for (xla::HloInstruction *successor : next->control_successors())
      release(successor);
  }
  assert(sequence.size() == postOrder.size() && "the computation is a DAG");
  return sequence;
}

void setSchedule(xla::HloModule &module,
                 ArrayRef<xla::HloInstruction *> entrySequence) {
  xla::HloSchedule schedule(&module);
  for (xla::HloComputation *computation : module.MakeNonfusionComputations())
    schedule.set_sequence(computation,
                          computation == module.entry_computation()
                              ? std::vector<xla::HloInstruction *>(
                                    entrySequence.begin(), entrySequence.end())
                              : computation->MakeInstructionPostOrder());
  checkInternal(module.set_schedule(std::move(schedule)),
                "schedule the HLO module");
}

unsigned writeBackOrder(ArrayRef<Operation *> ops,
                        ArrayRef<xla::HloInstruction *> sequence) {
  assert(!ops.empty() && "an entry with no ops has nothing to order");
  Block &body = *ops.front()->getBlock();

  // Each op's position: its representative instruction's, constants before
  // all. The exporter doesn't tag constants, so they are placed without one.
  constexpr long kFirst = -1;
  std::vector<std::optional<size_t>> representative =
      representativeInstructions(ops.size(), sequence);
  DenseMap<Operation *, unsigned> tagOfOp;
  for (auto [tag, op] : llvm::enumerate(ops))
    tagOfOp[op] = tag;
  SmallVector<long> position(ops.size());
  for (auto [tag, op] : llvm::enumerate(ops)) {
    bool constant = op->hasTrait<OpTrait::ConstantLike>();
    if (!constant && !representative[tag])
      llvm::report_fatal_error("the exporter emitted no instruction for " +
                               op->getName().getStringRef());
    position[tag] = constant ? kFirst : long(*representative[tag]);
    // An op that exports as instructions independent of each other may stand
    // before what its in-block operands' ops stand at; it then takes their
    // position, and the stable sort below keeps it after them.
    for (Value operand : op->getOperands())
      if (Operation *producer = operand.getDefiningOp();
          producer && producer->getBlock() == &body)
        position[tag] = std::max(position[tag], position[tagOfOp[producer]]);
  }
  DenseMap<unsigned, long> doneAt;
  for (auto [index, instruction] : llvm::enumerate(sequence))
    if (isAsyncDone(instruction))
      doneAt[*tagOf(instruction)] = index;

  // The collectives whose done the next op doesn't read, by done position.
  // The next op skips dones, constants, partition_id, other instructions of
  // the collective itself and instructions that don't stand for their op.
  SmallVector<std::pair<long, unsigned>> barriers;
  for (auto [collective, done] : doneAt) {
    Operation *issued = ops[collective];
    for (size_t index = done + 1; index < sequence.size(); ++index) {
      std::optional<unsigned> tag = tagOf(sequence[index]);
      if (!tag || *tag == unsigned(collective) ||
          position[*tag] != long(index) || isProgramLeaf(ops[*tag]))
        continue;
      bool reads = llvm::any_of(issued->getUsers(), [&](Operation *user) {
        return body.findAncestorOpInBlock(*user) == ops[*tag];
      });
      if (!reads)
        barriers.push_back({done, collective});
      break;
    }
  }

  // Ops and barriers in position order; a done's position is never an op's.
  struct Slot {
    long position;
    Operation *op;
    std::optional<unsigned> barrierFor;
  };
  SmallVector<Slot> slots;
  for (auto [tag, op] : llvm::enumerate(ops))
    slots.push_back({position[tag], op, std::nullopt});
  for (auto [done, collective] : barriers)
    slots.push_back({done, nullptr, collective});
  llvm::stable_sort(slots, [](const Slot &a, const Slot &b) {
    return a.position < b.position;
  });
  Operation *terminator = body.getTerminator();
  OpBuilder builder(terminator);
  for (const Slot &slot : slots) {
    if (slot.op) {
      slot.op->moveBefore(terminator);
      continue;
    }
    Operation *collective = ops[*slot.barrierFor];
    auto barrier = stablehlo::OptimizationBarrierOp::create(
        builder, collective->getLoc(), collective->getResultTypes(),
        collective->getResults());
    for (auto [result, waited] :
         llvm::zip_equal(collective->getResults(), barrier.getResults()))
      result.replaceAllUsesExcept(waited, barrier);
  }

  // The sequence is a schedule of the program's dataflow, so every op follows
  // its operands.
  assert(llvm::all_of(ops, [&](Operation *op) {
    return llvm::all_of(op->getOperands(), [&](Value operand) {
      Operation *producer = operand.getDefiningOp();
      return !producer || producer->getBlock() != &body ||
             producer->isBeforeInBlock(op);
    });
  }));
  return barriers.size();
}

} // namespace mlir::enzyme::distributed
