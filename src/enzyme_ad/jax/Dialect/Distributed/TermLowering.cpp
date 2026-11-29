#include "TermLowering.h"

#include "ChunkAxis.h"
#include "LoweredCommunication.h"
#include "Utilities.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/RegionUtils.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/SetVector.h"

namespace mlir::enzyme::distributed {

namespace {

bool isStablehlo(Operation &op) {
  return isa_and_nonnull<stablehlo::StablehloDialect>(op.getDialect());
}

// Whether `op` is copied into each run that reads it rather than placed in
// one: a StableHLO op without operands (a constant, an iota).
bool isCopied(Operation &op) {
  return isStablehlo(op) && op.getNumOperands() == 0;
}

// Whether `op` is a piece of its own in a cut (cutAtCollectives): a collective
// or a communication op.
bool isCutPoint(Operation &op) {
  return isa<DistributedCollectiveOp>(op) || op.hasAttr(kCommunicationAttrName);
}

// Whether `op`, a StableHLO communication op, is declared as the emission
// rules ask: it carries a summary naming only digits among `digits`, none on
// `mesh`'s chunk axis.
bool isDeclaredCommunication(Operation &op, ArrayRef<MeshDigit> digits,
                             PhysicalMeshOp mesh) {
  std::optional<CommunicationSummary> summary = readCommunicationSummary(&op);
  std::optional<size_t> chunkAxis = getChunkAxis(mesh);
  return summary &&
         llvm::all_of(summary->digits, [&](const CrossedDigit &crossed) {
           return llvm::is_contained(digits, crossed.digit) &&
                  crossed.digit.axis != chunkAxis;
         });
}

// Whether the emission in `term` keeps the rules written on
// GrammarKindEntry::lower that the emission alone decides:
// - it built only in the function's body, after the coordinate decoding that
//   starts with `partitionId`, and left the inputs' types alone;
// - it emitted only StableHLO, atomic collectives each with its one await,
//   and axis ops, with only StableHLO in their regions and collectives'
//   regions reading nothing from above;
// - each StableHLO communication op sits at the top level and is declared
//   (isDeclaredCommunication) on the mesh digits `digits` of `mesh`, and only
//   such ops carry a summary;
// - it read the device position only through the decoded coordinates.
[[maybe_unused]] bool followsEmissionRules(LoweredTerm &term,
                                           Operation *partitionId,
                                           TypeRange localInputTypes,
                                           ArrayRef<MeshDigit> digits,
                                           PhysicalMeshOp mesh) {
  Block &body = term.function.getBody().front();
  if (!llvm::hasNItems(term.module->getBody()->getOperations(), 2) ||
      &body.front() != partitionId ||
      !llvm::equal(body.getArgumentTypes(), localInputTypes))
    return false;
  for (Operation &op : term.getEmittedOps()) {
    if (auto collective = dyn_cast<DistributedCollectiveOp>(op)) {
      llvm::SetVector<Value> above;
      getUsedValuesDefinedAbove(collective->getRegions(), above);
      if (!collective->hasOneUse() ||
          !isa<DistributedAwait>(*collective->getUsers().begin()) ||
          !above.empty())
        return false;
    } else if (!isStablehlo(op) && !isa<DistributedAwait>(op) &&
               !isAxisAlgebraOp(&op)) {
      return false;
    }
    if (isa<stablehlo::PartitionIdOp>(op))
      return false;
    if (isHloCommunication(&op) ? !isDeclaredCommunication(op, digits, mesh)
                                : op.hasAttr(kCommunicationAttrName))
      return false;
    for (Region &region : op.getRegions())
      if (region
              .walk([](Operation *nested) {
                return isStablehlo(*nested) &&
                               !isa<stablehlo::PartitionIdOp>(nested) &&
                               !isHloCommunication(nested) &&
                               !nested->hasAttr(kCommunicationAttrName)
                           ? WalkResult::advance()
                           : WalkResult::interrupt();
              })
              .wasInterrupted())
        return false;
  }
  return true;
}

// Whether `term`'s outputs have `assignment`'s local types.
[[maybe_unused]] bool hasLocalOutputTypes(LoweredTerm &term,
                                          const TermAssignment &assignment,
                                          ArrayRef<Type> outputElementTypes) {
  ArrayRef<Type> types = term.function.getResultTypes();
  if (types.size() != assignment.outputs.size())
    return false;
  for (auto [type, tensor, elementType] :
       llvm::zip_equal(types, assignment.outputs, outputElementTypes))
    if (type != getLocalType(tensor, elementType))
      return false;
  return true;
}

// Replaces every partition id in the function, nested ones too, with one new
// last argument, as hoistPartitionId does to a kernel. The emission rules
// leave the decoding's the only one; hoisting all keeps a stray one out of the
// priced kernels in builds without assertions.
void hoistPartitionIds(LoweredTerm &term) {
  Block &body = term.function.getBody().front();
  SmallVector<stablehlo::PartitionIdOp> partitionIds;
  term.function.walk([&](stablehlo::PartitionIdOp partitionId) {
    partitionIds.push_back(partitionId);
  });
  assert(!partitionIds.empty() &&
         "decodeDeviceCoordinates always reads the partition id");
  BlockArgument hoisted =
      body.addArgument(partitionIds.front().getType(), term.function.getLoc());
  for (stablehlo::PartitionIdOp partitionId : partitionIds) {
    if (partitionId == term.firstEmitted)
      term.firstEmitted = partitionId->getNextNode();
    partitionId.getResult().replaceAllUsesWith(hoisted);
    partitionId.erase();
  }
  term.function.setType(FunctionType::get(term.function.getContext(),
                                          body.getArgumentTypes(),
                                          term.function.getResultTypes()));
}

// A lowered body cut at its cut points (isCutPoint) into local runs. Run k
// holds the StableHLO ops that run between cut points k - 1 and k, the last
// run those after the last cut point. Ops without operands (constants, iotas)
// are not placed: each run that reads one gets its own copy.
//
// Each op is placed in the latest run its users allow, so that work which
// needn't precede a cut point (decoding the device coordinates, say) runs
// after it. A middle run that reads nothing of the cut point before it then
// joins the run before, saving its launch: the two cut points follow each
// other, as two halo shifts reading slabs of one block do. An op ends up
// before the last cut point only because it feeds a cut point, so the ops
// that read no cut point's result, directly or through other ops, are all in
// the last run. They form its independent part, emitted before the rest of
// the run, which may read it.
//
// The independent part doesn't wait on the last cut point, so the rollout can
// overlap the two. In exchange:
// - it costs a launch of its own, which pricing doesn't charge, since it
//   doesn't model launch cost;
// - the values it passes to the rest are kernel results, so a transpose next
//   to the split may be priced rather than fused into its neighbour.
class LocalRuns {
public:
  // A run built as a module of its own, from the values it reads to the values
  // others read.
  struct Built {
    // Null when the run has no op.
    OwningOpRef<ModuleOp> kernel;
    SmallVector<Value> inputs, outputs;
  };

  LocalRuns(Block &body, ArrayRef<Operation *> cutPoints, Value partitionId)
      : body(body), numRuns(cutPoints.size() + 1), partitionId(partitionId) {
    for (auto [index, cutPoint] : llvm::enumerate(cutPoints))
      cutPointIndex[cutPoint] = index;
    for (Operation &op : llvm::reverse(body.without_terminator()))
      if (isPlaced(op))
        runOf[&op] = latestRun(op);
    joinRunsBefore();
    findIndependentOps();
  }

  // Builds one part of run `run` as a @kernel function in a module of its own:
  // its independent part if `independentPart`, else the rest (see the class
  // comment). Only the last run has an independent part.
  Built build(size_t run, bool independentPart, Location loc) {
    Built built;
    SmallVector<Operation *> ops;
    for (Operation &op : body.without_terminator())
      if (isPlaced(op) && runOf.lookup(&op) == run &&
          independent.contains(&op) == independentPart)
        ops.push_back(&op);
    if (ops.empty())
      return built;
    llvm::SmallPtrSet<Operation *, 16> inRun(ops.begin(), ops.end());

    SmallVector<Value> &inputs = built.inputs, &outputs = built.outputs;
    for (Operation *op : ops)
      for (Value operand : getReadValues(op)) {
        Operation *producer = operand.getDefiningOp();
        if ((producer && (inRun.contains(producer) || isCopied(*producer))) ||
            llvm::is_contained(inputs, operand))
          continue;
        inputs.push_back(operand);
      }
    // The partition id goes last, where hoistPartitionId puts it when the run
    // is lowered as a kernel, so the priced run and the lowered kernel have
    // the same text.
    std::stable_partition(inputs.begin(), inputs.end(),
                          [&](Value input) { return input != partitionId; });
    for (Operation *op : ops)
      for (Value result : op->getResults())
        if (llvm::any_of(result.getUsers(), [&](Operation *user) {
              return !inRun.contains(body.findAncestorOpInBlock(*user));
            }))
          outputs.push_back(result);

    OpBuilder builder(loc.getContext());
    built.kernel = ModuleOp::create(loc);
    builder.setInsertionPointToStart(built.kernel->getBody());
    auto function = builder.create<func::FuncOp>(
        loc, "kernel",
        builder.getFunctionType(ValueRange(inputs).getTypes(),
                                ValueRange(outputs).getTypes()));
    Block *entry = function.addEntryBlock();
    builder.setInsertionPointToStart(entry);
    IRMapping mapping;
    mapping.map(inputs, entry->getArguments());
    for (Operation *op : ops) {
      for (Value operand : getReadValues(op))
        if (Operation *producer = operand.getDefiningOp();
            producer && isCopied(*producer) && !mapping.contains(operand))
          builder.clone(*producer, mapping);
      builder.clone(*op, mapping);
    }
    builder.create<func::ReturnOp>(
        loc, llvm::map_to_vector(outputs, [&](Value output) {
          return mapping.lookup(output);
        }));
    return built;
  }

  size_t getNumRuns() const { return numRuns; }

private:
  static bool isPlaced(Operation &op) {
    return isStablehlo(op) && !isCopied(op) && !isCutPoint(op);
  }

  // The values `op` reads from outside itself: its operands, and those its
  // regions read from above.
  static SmallVector<Value> getReadValues(Operation *op) {
    SmallVector<Value> values(op->getOperands());
    llvm::SetVector<Value> above;
    getUsedValuesDefinedAbove(op->getRegions(), above);
    values.append(above.begin(), above.end());
    return values;
  }

  // The latest run `op` may join: no later than any run that reads it, nor
  // than the run just before any cut point it feeds. Relies on `op`'s users
  // being placed already, which the constructor's reverse walk ensures.
  size_t latestRun(Operation &op) {
    size_t run = numRuns - 1;
    for (Operation *nestedUser : op.getUsers()) {
      Operation *user = body.findAncestorOpInBlock(*nestedUser);
      if (auto cutPoint = cutPointIndex.find(user);
          cutPoint != cutPointIndex.end())
        run = std::min(run, cutPoint->second);
      else if (isPlaced(*user))
        run = std::min(run, runOf.lookup(user));
      else
        assert(isa<func::ReturnOp>(user) &&
               "a lowering's StableHLO values feed StableHLO ops, "
               "cut points and its outputs");
    }
    return run;
  }

  // Moves each run before the last whose ops all read nothing of the cut point
  // before it into the run before (see the class comment). Runs are visited
  // in order; a run that moves leaves its slot empty, and the next run may
  // move into that slot.
  void joinRunsBefore() {
    for (size_t run = 1; run + 1 < numRuns; ++run) {
      SmallVector<Operation *> ops;
      for (Operation &op : body.without_terminator())
        if (isPlaced(op) && runOf.lookup(&op) == run)
          ops.push_back(&op);
      if (!ops.empty() && llvm::all_of(ops, [&](Operation *op) {
            return readsOnlyBefore(op, run);
          }))
        for (Operation *op : ops)
          runOf[op] = run - 1;
    }
  }

  // Whether `op` reads no cut point at or after the one ending run
  // `run - 1`, so that it can join that run. Every other value it reads comes
  // from an earlier run or from `run` itself, which moves with it.
  bool readsOnlyBefore(Operation *op, size_t run) {
    return llvm::none_of(getReadValues(op), [&](Value value) {
      Operation *producer = value.getDefiningOp();
      if (!producer)
        return false;
      if (auto await = dyn_cast<DistributedAwait>(producer))
        producer = await.getAsyncHandle().getDefiningOp();
      auto cutPoint = cutPointIndex.find(producer);
      return cutPoint != cutPointIndex.end() && cutPoint->second + 1 >= run;
    });
  }

  // Fills `independent` (see the class comment). Block order is a topological
  // order, so a forward walk sees an op's producers first.
  void findIndependentOps() {
    llvm::SmallPtrSet<Operation *, 16> readsCutPoint;
    for (Operation &op : body.without_terminator()) {
      if (!isPlaced(op))
        continue;
      if (llvm::any_of(getReadValues(&op), [&](Value value) {
            Operation *producer = value.getDefiningOp();
            return producer &&
                   (isa<DistributedAwait>(producer) || isCutPoint(*producer) ||
                    readsCutPoint.contains(producer));
          }))
        readsCutPoint.insert(&op);
      else if (runOf.lookup(&op) == numRuns - 1)
        independent.insert(&op);
    }
  }

  Block &body;
  size_t numRuns;
  Value partitionId;
  llvm::DenseMap<Operation *, size_t> cutPointIndex;
  llvm::DenseMap<Operation *, size_t> runOf;
  // The ops of the last run's independent part.
  llvm::SmallPtrSet<Operation *, 16> independent;
};

[[maybe_unused]] unsigned getNumResults(const TermPiece &piece) {
  if (auto *run = std::get_if<TermPiece::Run>(&piece.content))
    return run->kernel.get()
        .lookupSymbol<func::FuncOp>("kernel")
        .getNumResults();
  if (auto *communication =
          std::get_if<TermPiece::Communication>(&piece.content))
    return communication->op->getNumResults();
  return 1;
}

// Whether every piece, and every term output, reads only term inputs, the
// partition id, copied ops and existing results of earlier pieces.
[[maybe_unused]] bool isAcyclic(const TermPieces &cut) {
  auto isEarlier = [&](const Source &source, size_t piece) {
    auto *output = std::get_if<PieceOutputSource>(&source);
    return !output ||
           (output->piece < piece &&
            output->result < getNumResults(cut.pieces[output->piece]));
  };
  for (size_t index = 0; index < cut.pieces.size(); ++index)
    if (!llvm::all_of(cut.pieces[index].reads, [&](const Source &source) {
          return isEarlier(source, index);
        }))
      return false;
  return llvm::all_of(cut.outputs, [&](const Source &source) {
    return isEarlier(source, cut.pieces.size());
  });
}

} // namespace

iterator_range<Block::iterator> LoweredTerm::getEmittedOps() {
  return llvm::make_range(
      Block::iterator(firstEmitted),
      function.getBody().front().getTerminator()->getIterator());
}

FailureOr<LoweredTerm> emitOnScratch(
    PhysicalMeshOp mesh, ArrayRef<MeshDigit> digits, TypeRange localInputTypes,
    Location loc,
    function_ref<FailureOr<SmallVector<Value>>(LoweringContext &, ValueRange)>
        emit,
    bool emitDeviceIds) {
  MLIRContext *context = mesh.getContext();
  context->getOrLoadDialect<stablehlo::StablehloDialect>();
  context->getOrLoadDialect<func::FuncDialect>();

  LoweredTerm term;
  OpBuilder builder(context);
  term.module = ModuleOp::create(loc);
  builder.setInsertionPointToStart(term.module->getBody());
  term.meshCopy = cast<PhysicalMeshOp>(builder.clone(*mesh));
  term.function = builder.create<func::FuncOp>(
      loc, "kernel", builder.getFunctionType(localInputTypes, {}));
  term.numInputs = localInputTypes.size();
  Block *body = term.function.addEntryBlock();
  builder.setInsertionPointToStart(body);

  LoweringContext lowering{
      builder, loc,
      decodeDeviceCoordinates(builder, loc, digits, getPhysicalAxes(mesh)),
      mesh, emitDeviceIds};
  [[maybe_unused]] Operation *partitionId = &body->front();
  Operation *lastSetupOp = &body->back();
  FailureOr<SmallVector<Value>> outputs = emit(lowering, body->getArguments());
  if (failed(outputs))
    return failure();
  builder.create<func::ReturnOp>(loc, *outputs);
  term.firstEmitted = lastSetupOp->getNextNode();
  term.function.setType(builder.getFunctionType(
      localInputTypes, ValueRange(*outputs).getTypes()));
  assert(
      followsEmissionRules(term, partitionId, localInputTypes, digits, mesh) &&
      "an emission builds only StableHLO, atomic collectives and axis ops "
      "after the coordinate decoding, declares its StableHLO communication "
      "at the top level, and reads no partition id");
  return term;
}

FailureOr<LoweredTerm>
lowerTermPerDevice(const GrammarKindEntry &entry, Operation *op,
                   const TermAssignment &assignment, PhysicalMeshOp mesh,
                   const TermGlue *glue, bool emitDeviceIds) {
  auto [inputElementTypes, outputElementTypes] = getElementTypes(op);
  SmallVector<Type> inputTypes;
  for (auto [tensor, elementType] :
       llvm::zip_equal(assignment.inputs, inputElementTypes))
    inputTypes.push_back(getLocalType(tensor, elementType));
  [[maybe_unused]] SmallVector<Type> outputTypes;
  for (auto [tensor, elementType] :
       llvm::zip_equal(assignment.outputs, outputElementTypes))
    outputTypes.push_back(getLocalType(tensor, elementType));
  auto lowerTerm = [&](LoweringContext &lowering, ValueRange localInputs) {
    return entry.lower(lowering, op, assignment, localInputs);
  };
  auto lowerGlued =
      [&](LoweringContext &lowering,
          ValueRange localInputs) -> FailureOr<SmallVector<Value>> {
    FailureOr<SmallVector<Value>> termInputs =
        glue->before(lowering, localInputs);
    if (failed(termInputs))
      return failure();
    assert(llvm::equal(ValueRange(*termInputs).getTypes(), inputTypes) &&
           "the glue before a term returns its local inputs");
    FailureOr<SmallVector<Value>> termOutputs =
        lowerTerm(lowering, *termInputs);
    if (failed(termOutputs))
      return failure();
    assert(llvm::equal(ValueRange(*termOutputs).getTypes(), outputTypes) &&
           "lower returns one value per output, of the assignment's local "
           "type");
    return glue->after(lowering, *termOutputs);
  };
  FailureOr<LoweredTerm> term =
      glue ? emitOnScratch(mesh, assignment.mesh.digits, glue->inputTypes,
                           op->getLoc(), lowerGlued, emitDeviceIds)
           : emitOnScratch(mesh, assignment.mesh.digits, inputTypes,
                           op->getLoc(), lowerTerm, emitDeviceIds);
  if (failed(term))
    return failure();
  assert((glue || hasLocalOutputTypes(*term, assignment, outputElementTypes)) &&
         "lower returns one value per output, of the assignment's local type");
  hoistPartitionIds(*term);
  return term;
}

TermPieces cutAtCollectives(LoweredTerm term) {
  Block &body = term.function.getBody().front();
  Location loc = term.function.getLoc();
  TermPieces cut;
  auto getCutPoints = [&] {
    SmallVector<Operation *> cutPoints;
    for (Operation &op : body)
      if (isCutPoint(op))
        cutPoints.push_back(&op);
    return cutPoints;
  };

  if (getCutPoints().empty()) {
    term.meshCopy->erase();
    TermPiece run{TermPiece::Run{std::move(term.module)}, {}};
    for (unsigned input = 0; input < term.numInputs; ++input)
      run.reads.push_back(TermInputSource{input});
    run.reads.push_back(PartitionIdSource{});
    for (unsigned result = 0; result < term.function.getNumResults(); ++result)
      cut.outputs.push_back(PieceOutputSource{0, result});
    cut.pieces.push_back(std::move(run));
    return cut;
  }

  // Walks the whole block, terminator included (never trivially dead), so
  // that erasing the current op leaves the early-incremented iterator valid.
  for (Operation &dead : llvm::make_early_inc_range(llvm::reverse(body)))
    if (isOpTriviallyDead(&dead))
      dead.erase();
  cut.source = std::move(term.module);
  SmallVector<Operation *> cutPoints = getCutPoints();

  // Each value a piece may read, by where it comes from. Pieces are added in
  // emission order, so a piece finds only values of earlier pieces.
  llvm::DenseMap<Value, Source> sourceOf;
  for (BlockArgument argument : body.getArguments())
    sourceOf[argument] = argument.getArgNumber() < term.numInputs
                             ? Source(TermInputSource{argument.getArgNumber()})
                             : Source(PartitionIdSource{});
  for (Operation &op : body)
    if (isCopied(op))
      for (OpResult result : op.getResults())
        sourceOf[result] = CopiedOpSource{result};
  auto sourcesOf = [&](ValueRange values) {
    return llvm::map_to_vector(values, [&](Value value) {
      auto found = sourceOf.find(value);
      assert(found != sourceOf.end() &&
             "a piece reads term inputs, the partition id, earlier pieces and "
             "copied ops");
      return found->second;
    });
  };

  LocalRuns runs(body, cutPoints, body.getArgument(term.numInputs));
  for (size_t run = 0; run < runs.getNumRuns(); ++run) {
    for (bool independentPart : {true, false}) {
      LocalRuns::Built built = runs.build(run, independentPart, loc);
      if (!built.kernel)
        continue;
      unsigned piece = cut.pieces.size();
      for (auto [result, output] : llvm::enumerate(built.outputs))
        sourceOf[output] = PieceOutputSource{piece, (unsigned)result};
      cut.pieces.push_back(TermPiece{TermPiece::Run{std::move(built.kernel)},
                                     sourcesOf(built.inputs)});
    }
    if (run == cutPoints.size())
      break;
    Operation *cutPoint = cutPoints[run];
    unsigned piece = cut.pieces.size();
    auto collective = dyn_cast<DistributedCollectiveOp>(cutPoint);
    if (!collective) {
      cut.pieces.push_back(TermPiece{TermPiece::Communication{cutPoint},
                                     sourcesOf(cutPoint->getOperands())});
      for (OpResult result : cutPoint->getResults())
        sourceOf[result] = PieceOutputSource{piece, result.getResultNumber()};
      continue;
    }
    auto await = cast<DistributedAwait>(*collective->getUsers().begin());
    cut.pieces.push_back(
        TermPiece{TermPiece::Collective{collective, await},
                  sourcesOf(Value(collective.getInputObject()))});
    sourceOf[await.getValue()] = PieceOutputSource{piece, 0};
  }
  cut.outputs = sourcesOf(body.getTerminator()->getOperands());
  assert(isAcyclic(cut) && "pieces read only earlier pieces");
  return cut;
}

namespace {

// Whether every use of `value`, looking through reshapes, is an elementwise op
// or a result of the run for which `resultFuses` holds. A value nothing reads
// fuses into nothing.
bool feedsFusingUses(Value value, function_ref<bool(unsigned)> resultFuses) {
  if (value.use_empty())
    return false;
  return llvm::all_of(value.getUses(), [&](OpOperand &use) {
    Operation *user = use.getOwner();
    if (isa<stablehlo::ReshapeOp>(user))
      return feedsFusingUses(user->getResult(0), resultFuses);
    if (isa<func::ReturnOp>(user))
      return resultFuses(use.getOperandNumber());
    return stablehlo::hasTraitElementwise(user);
  });
}

// Whether `value`, looking through reshapes, is the result of an elementwise
// op that nothing else reads. A result that is read elsewhere is written in
// its own layout anyway, so the transpose is a copy of its own.
bool comesFromElementwise(Value value) {
  while (value.hasOneUse()) {
    Operation *producer = value.getDefiningOp();
    if (!producer)
      return false;
    if (!isa<stablehlo::ReshapeOp>(producer))
      return stablehlo::hasTraitElementwise(producer);
    value = producer->getOperand(0);
  }
  return false;
}

} // namespace

SmallVector<stablehlo::TransposeOp> getFusedTransposes(const TermPieces &cut,
                                                       unsigned piece) {
  // Whether only collectives and term outputs read the run's result `result`.
  // A communication op reads its operand as the run left it in memory, so a
  // transpose it reads is a copy of its own.
  auto resultFuses = [&](unsigned result) {
    PieceOutputSource source{piece, result};
    for (const TermPiece &reader : cut.pieces)
      if (!std::holds_alternative<TermPiece::Collective>(reader.content) &&
          llvm::is_contained(reader.reads, Source(source)))
        return false;
    return true;
  };
  ModuleOp module = *std::get<TermPiece::Run>(cut.pieces[piece].content).kernel;
  auto kernel = SymbolTable(module).lookup<func::FuncOp>("kernel");
  SmallVector<stablehlo::TransposeOp> fused;
  for (auto transpose : kernel.getOps<stablehlo::TransposeOp>())
    if (feedsFusingUses(transpose.getResult(), resultFuses) ||
        comesFromElementwise(transpose.getOperand()))
      fused.push_back(transpose);
  return fused;
}

std::string describeCopiedOp(Operation *op) {
  std::string text;
  llvm::raw_string_ostream os(text);
  op->print(os, OpPrintingFlags().enableDebugInfo(false));
  // The result names depend on the function the op sits in, which differs
  // between the priced term and its lowering.
  StringRef printed(text);
  if (printed.starts_with("%"))
    printed = printed.split(" = ").second;
  return printed.str();
}

RecordedRead recordSource(const Source &source) {
  using Kind = RecordedRead::Kind;
  if (auto *input = std::get_if<TermInputSource>(&source))
    return {Kind::TermInput, input->index, 0, ""};
  if (std::holds_alternative<PartitionIdSource>(source))
    return {Kind::PartitionId, 0, 0, ""};
  if (auto *output = std::get_if<PieceOutputSource>(&source))
    return {Kind::PieceOutput, output->piece, output->result, ""};
  OpResult copied = std::get<CopiedOpSource>(source).value;
  return {Kind::CopiedOp, 0, copied.getResultNumber(),
          describeCopiedOp(copied.getOwner())};
}

std::string describeRecordedReads(ArrayRef<RecordedRead> reads) {
  std::string text;
  llvm::raw_string_ostream os(text);
  llvm::interleaveComma(reads, os, [&](const RecordedRead &read) {
    switch (read.kind) {
    case RecordedRead::Kind::TermInput:
      os << "input " << read.index;
      break;
    case RecordedRead::Kind::PartitionId:
      os << "the partition id";
      break;
    case RecordedRead::Kind::PieceOutput:
      os << "piece " << read.index << " result " << read.result;
      break;
    case RecordedRead::Kind::CopiedOp:
      os << "result " << read.result << " of a copy of `" << read.copiedOp
         << "`";
      break;
    }
  });
  return text;
}

} // namespace mlir::enzyme::distributed
