#include "src/enzyme_ad/jax/Passes/Distributed/ChunkExpansion.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/PerDeviceLowering.h"

#include "stablehlo/dialect/StablehloOps.h"

#include "llvm/ADT/EquivalenceClasses.h"
#include "llvm/ADT/StringExtras.h"
#include <deque>

namespace mlir::enzyme::distributed {

ChunkGeometry getChunkGeometry(const TensorAssignment &tensor,
                               DigitPlace place) {
  for (auto [dimension, places] : llvm::enumerate(tensor.localOrder)) {
    int64_t outer = 1;
    for (DigitPlace local : places) {
      if (local == place)
        return ChunkGeometry{(int64_t)dimension, outer};
      outer *= getDigitExtent(tensor, local);
    }
  }
  llvm_unreachable("a chunk digit is an unheld digit of the tensor");
}

namespace {

// One of `count` chunks of a tile of shape `shape` cut at `geometry`.
// - `shape`: the chunk's shape. From the geometry's place on, read row-major,
//   each dimension gives all of what is left of it while that divides what
//   remains of the count, and then the major part of the next dimension for
//   the rest.
// - `last`: the last dimension the chunks cut.
// - `span`: the elements of dimensions `geometry.dimension` to `last` within
//   one of the `outer` blocks, which the chunks cut into `count` contiguous
//   parts.
struct ChunkCut {
  SmallVector<int64_t> shape;
  int64_t last;
  int64_t span;
};

ChunkCut cutChunk(ArrayRef<int64_t> shape, const ChunkGeometry &geometry,
                  int64_t count) {
  ChunkCut cut{SmallVector<int64_t>(shape), geometry.dimension, 1};
  int64_t remaining = count;
  for (int64_t dimension = geometry.dimension;; ++dimension) {
    assert(dimension < (int64_t)shape.size() &&
           "the chunks lie within the tile");
    int64_t outer = dimension == geometry.dimension ? geometry.outer : 1;
    assert(shape[dimension] % outer == 0 && "the blocks divide the dimension");
    int64_t size = shape[dimension] / outer;
    cut.span *= size;
    if (size % remaining == 0) {
      cut.shape[dimension] = outer * (size / remaining);
      cut.last = dimension;
      return cut;
    }
    assert(remaining % size == 0 &&
           "each dimension the chunks cross divides what remains of them");
    cut.shape[dimension] = outer;
    remaining /= size;
  }
}

// The shape a slice or a concatenate of chunks of `shape` (cut as `cut`, from
// `geometry`) works in: the cut dimensions merged into one of `span`
// elements, after a dimension of the `outer` blocks when there are several.
// Also returns the merged dimension's index.
std::pair<SmallVector<int64_t>, int64_t>
getChunkView(ArrayRef<int64_t> shape, const ChunkGeometry &geometry,
             const ChunkCut &cut, int64_t span) {
  SmallVector<int64_t> view(shape.take_front(geometry.dimension));
  if (geometry.outer > 1)
    view.push_back(geometry.outer);
  int64_t merged = view.size();
  view.push_back(span);
  llvm::append_range(view, shape.drop_front(cut.last + 1));
  return {view, merged};
}

} // namespace

RankedTensorType getChunkType(RankedTensorType tile,
                              const ChunkGeometry &geometry, int64_t count) {
  return RankedTensorType::get(cutChunk(tile.getShape(), geometry, count).shape,
                               tile.getElementType());
}

Value throughAnchors(Value value) {
  while (auto anchor = value.getDefiningOp<AnchorPartitioningOp>())
    value = anchor.getInput();
  return value;
}

namespace {

InFlightDiagnostic emitChunkError(const ChunkedItem &item) {
  return distributed::emitChunkError(item.anchor);
}

std::string printExtents(ArrayRef<int64_t> extents) {
  return "[" +
         llvm::join(llvm::map_range(
                        extents,
                        [](int64_t extent) { return std::to_string(extent); }),
                    ", ") +
         "]";
}

// The item of `items` that writes `value`, through the anchors that restate
// its layout, or null.
const ChunkedItem *
findProducer(const llvm::DenseMap<Value, const ChunkedItem *> &producers,
             Value value) {
  return producers.lookup(throughAnchors(value));
}

llvm::DenseMap<Value, const ChunkedItem *>
mapProducers(ArrayRef<ChunkedItem> items) {
  llvm::DenseMap<Value, const ChunkedItem *> producers;
  for (const ChunkedItem &item : items)
    for (Value result : item.results)
      producers[result] = &item;
  return producers;
}

// Whether chunks cut as `cut` from `geometry` are slices of the tile itself:
// one block, in one dimension. Otherwise one reshape around the slice or
// concatenate separates the blocks and merges the dimensions the chunks cross.
bool cutsInPlace(const ChunkGeometry &geometry, const ChunkCut &cut) {
  return geometry.outer == 1 && cut.last == geometry.dimension;
}

// Chunk `index` of `count` of `tile`: a static slice, through the chunk view
// (getChunkView) unless the chunks cut the tile in place.
Value sliceChunk(OpBuilder &builder, Location loc, Value tile,
                 const ChunkGeometry &geometry, int64_t count, int64_t index) {
  auto type = cast<RankedTensorType>(tile.getType());
  ChunkCut cut = cutChunk(type.getShape(), geometry, count);
  auto chunkType = RankedTensorType::get(cut.shape, type.getElementType());
  int64_t part = cut.span / count;
  Value source = tile;
  int64_t dimension = geometry.dimension;
  bool inPlace = cutsInPlace(geometry, cut);
  if (!inPlace) {
    auto [view, merged] =
        getChunkView(type.getShape(), geometry, cut, cut.span);
    source = builder.create<stablehlo::ReshapeOp>(
        loc, RankedTensorType::get(view, type.getElementType()), tile);
    dimension = merged;
  }
  auto sourceType = cast<RankedTensorType>(source.getType());
  SmallVector<int64_t> start(sourceType.getRank(), 0);
  SmallVector<int64_t> limit(sourceType.getShape());
  SmallVector<int64_t> strides(sourceType.getRank(), 1);
  start[dimension] = index * part;
  limit[dimension] = (index + 1) * part;
  Value slice =
      builder.create<stablehlo::SliceOp>(loc, source, start, limit, strides);
  if (!inPlace)
    slice = builder.create<stablehlo::ReshapeOp>(loc, chunkType, slice);
  return slice;
}

// `chunks`, in order, joined into one tile of type `wholeType`: a
// concatenate, through the chunk view (getChunkView) unless the chunks cut the
// tile in place. The whole type is given because a chunk's type doesn't fix
// it: a chunk of 1x1x2 is one of two of 1x2x2 or of 2x1x2.
Value joinChunks(OpBuilder &builder, Location loc, ValueRange chunks,
                 const ChunkGeometry &geometry, RankedTensorType wholeType) {
  int64_t count = chunks.size();
  ChunkCut cut = cutChunk(wholeType.getShape(), geometry, count);
  assert(cast<RankedTensorType>(chunks.front().getType()).getShape() ==
             ArrayRef<int64_t>(cut.shape) &&
         "the chunks are the whole tile's");
  if (cutsInPlace(geometry, cut))
    return builder.create<stablehlo::ConcatenateOp>(loc, chunks,
                                                    geometry.dimension);
  auto [view, merged] =
      getChunkView(wholeType.getShape(), geometry, cut, cut.span / count);
  auto viewType = RankedTensorType::get(view, wholeType.getElementType());
  SmallVector<Value> blocks;
  for (Value chunk : chunks)
    blocks.push_back(
        builder.create<stablehlo::ReshapeOp>(loc, viewType, chunk));
  Value joined = builder.create<stablehlo::ConcatenateOp>(loc, blocks, merged);
  return builder.create<stablehlo::ReshapeOp>(loc, wholeType, joined);
}

// A local kernel before `builder`'s insertion point reading `operands` and
// returning what `body` builds from its block arguments.
Value buildLocalGlue(OpBuilder &builder, Location loc, ValueRange operands,
                     Type resultType,
                     function_ref<Value(OpBuilder &, ValueRange)> body) {
  DistributedKernelOp kernel =
      buildLocalKernel(builder, loc, operands, resultType, /*tag=*/nullptr);
  OpBuilder bodyBuilder = OpBuilder::atBlockBegin(&kernel.getBody().front());
  Value result = body(bodyBuilder, kernel.getBody().front().getArguments());
  bodyBuilder.create<DistributedYieldOp>(loc, TypeRange{}, result);
  return kernel.getResult(0);
}

Value buildSplitKernel(OpBuilder &builder, Location loc, Value tile,
                       const ChunkGeometry &geometry, int64_t count,
                       int64_t index) {
  auto type = cast<RankedTensorType>(tile.getType());
  return buildLocalGlue(builder, loc, tile, getChunkType(type, geometry, count),
                        [&](OpBuilder &body, ValueRange arguments) {
                          return sliceChunk(body, loc, arguments.front(),
                                            geometry, count, index);
                        });
}

Value buildJoinKernel(OpBuilder &builder, Location loc, ValueRange chunks,
                      const ChunkGeometry &geometry,
                      RankedTensorType wholeType) {
  return buildLocalGlue(builder, loc, chunks, wholeType,
                        [&](OpBuilder &body, ValueRange arguments) {
                          return joinChunks(body, loc, arguments, geometry,
                                            wholeType);
                        });
}

} // namespace

LogicalResult checkChunkRuns(ArrayRef<ChunkedItem> items) {
  llvm::DenseMap<Value, const ChunkedItem *> producers = mapProducers(items);
  std::map<int64_t, SmallVector<const ChunkedItem *>> runs;
  for (const ChunkedItem &item : items)
    runs[item.item.run].push_back(&item);

  bool ok = true;
  for (auto &[run, members] : runs) {
    // One list of chunk digits, of which each item holds a prefix.
    const ChunkedItem *longest = *llvm::max_element(
        members, [](const ChunkedItem *one, const ChunkedItem *other) {
          return one->item.extents.size() < other->item.extents.size();
        });
    ArrayRef<int64_t> digits = longest->item.extents;
    for (const ChunkedItem *member : members) {
      ArrayRef<int64_t> held = member->item.extents;
      if (held != digits.take_front(held.size())) {
        emitChunkError(*member)
            << "this item of run " << run << " holds the chunk digits "
            << printExtents(held) << ", and another holds "
            << printExtents(digits) << ": they aren't prefixes of one list";
        ok = false;
      }
    }

    // The items connected by the tiles they read and write, and each such
    // tile chunked at one place.
    llvm::EquivalenceClasses<const ChunkedItem *> connected;
    for (const ChunkedItem *member : members)
      connected.insert(member);
    for (const ChunkedItem *member : members)
      for (auto [operand, chunk] :
           llvm::zip_equal(member->operands, member->operandChunks)) {
        const ChunkedItem *producer = findProducer(producers, operand->get());
        if (!producer || producer->item.run != run)
          continue;
        connected.unionSets(member, producer);
        size_t result =
            llvm::find(producer->results, throughAnchors(operand->get())) -
            producer->results.begin();
        std::optional<ChunkGeometry> written = producer->resultChunks[result];
        if (chunk && written && *chunk != *written) {
          emitChunkError(*member)
              << "this item reads operand " << operand->getOperandNumber()
              << " chunked at another place of its tile than the item of run "
              << run << " writing it";
          ok = false;
        }
      }
    for (const ChunkedItem *member : members)
      if (!connected.isEquivalent(member, members.front())) {
        emitChunkError(*member)
            << "this item of run " << run
            << " reads no tile of the run's other items, and they read none "
               "of its: a run's items are connected";
        ok = false;
        break;
      }
  }
  return success(ok);
}

ChunkExpander::ChunkExpander(ArrayRef<ChunkedItem> items) {
  llvm::DenseMap<Value, const ChunkedItem *> producers = mapProducers(items);
  for (const ChunkedItem &item : items)
    for (auto [operand, chunk] :
         llvm::zip_equal(item.operands, item.operandChunks)) {
      const ChunkedItem *producer = findProducer(producers, operand->get());
      if (chunk && producer && producer->item.run == item.item.run)
        chunkReads.insert(operand);
    }
  // An anchor between items that only items of the run read chunk by chunk
  // passes their chunks through.
  std::function<bool(Value)> onlyChunkReads = [&](Value value) {
    return llvm::all_of(value.getUses(), [&](OpOperand &use) {
      if (auto anchor = dyn_cast<AnchorPartitioningOp>(use.getOwner()))
        return onlyChunkReads(anchor.getOutput());
      return chunkReads.contains(&use);
    });
  };
  std::function<void(Value)> markAnchors = [&](Value value) {
    for (Operation *user : value.getUsers())
      if (auto anchor = dyn_cast<AnchorPartitioningOp>(user))
        if (onlyChunkReads(anchor.getOutput()) && transparent.insert(anchor))
          markAnchors(anchor.getOutput());
  };
  for (const ChunkedItem &item : items)
    for (Value result : item.results)
      markAnchors(result);
}

bool ChunkExpander::isTransparent(Operation *op) const {
  return transparent.contains(op);
}

bool ChunkExpander::readsWhole(OpOperand &use) const {
  return !chunkReads.contains(&use) && !transparent.contains(use.getOwner());
}

bool ChunkExpander::isOperandReady(const ChunkedItem &item, size_t index,
                                   int64_t copy) const {
  OpOperand *operand = item.operands[index];
  auto found = produced.find(throughAnchors(operand->get()));
  if (found == produced.end())
    return true;
  const Tiles &tiles = found->second;
  if (!chunkReads.contains(operand) || !tiles.geometry)
    return static_cast<bool>(tiles.whole);
  int64_t count = item.item.count();
  int64_t first = copy, last = copy;
  if (tiles.count > count) {
    int64_t ratio = tiles.count / count;
    first = copy * ratio;
    last = first + ratio - 1;
  } else if (tiles.count < count) {
    first = last = copy / (count / tiles.count);
  }
  for (int64_t chunk = first; chunk <= last; ++chunk)
    if (!tiles.chunks[chunk])
      return false;
  return true;
}

bool ChunkExpander::isReady(const ChunkedItem &item, int64_t copy) const {
  for (size_t index = 0; index < item.operands.size(); ++index)
    if (!isOperandReady(item, index, copy))
      return false;
  return true;
}

SmallVector<const ChunkedItem *>
ChunkExpander::lackingProducers(const ChunkedItem &item, int64_t copy) const {
  SmallVector<const ChunkedItem *> producers;
  for (size_t index = 0; index < item.operands.size(); ++index)
    if (!isOperandReady(item, index, copy))
      producers.push_back(
          produced.find(throughAnchors(item.operands[index]->get()))
              ->second.item);
  return producers;
}

Value ChunkExpander::readInput(OpBuilder &builder, const ChunkedItem &item,
                               size_t index, int64_t copy) {
  OpOperand *operand = item.operands[index];
  std::optional<ChunkGeometry> geometry = item.operandChunks[index];
  int64_t count = item.item.count();
  Location loc = item.anchor->getLoc();
  // Chunk `chunk` of `splitCount` of `tile`, sliced once for every reader.
  auto split = [&](Value tile, int64_t splitCount, int64_t chunk) {
    Value &slice = slices[{tile.getAsOpaquePointer(), geometry->dimension,
                           geometry->outer, splitCount, chunk}];
    if (!slice)
      slice =
          buildSplitKernel(builder, loc, tile, *geometry, splitCount, chunk);
    return slice;
  };

  Value source = throughAnchors(operand->get());
  auto found = produced.find(source);
  if (found == produced.end())
    return geometry ? split(operand->get(), count, copy) : operand->get();
  Tiles &tiles = found->second;
  if (!chunkReads.contains(operand) || !tiles.geometry) {
    assert(tiles.whole && "isReady waits for the whole tile");
    return geometry ? split(tiles.whole, count, copy) : tiles.whole;
  }
  if (tiles.count == count)
    return tiles.chunks[copy];
  if (tiles.count < count) {
    int64_t ratio = count / tiles.count;
    return split(tiles.chunks[copy / ratio], ratio, copy % ratio);
  }
  int64_t ratio = tiles.count / count;
  Value &joined = regrouped[{source.getAsOpaquePointer(), count, copy}];
  if (!joined)
    joined = buildJoinKernel(
        builder, loc, ArrayRef<Value>(tiles.chunks).slice(copy * ratio, ratio),
        *geometry, getChunkType(tiles.type, *geometry, count));
  return joined;
}

LogicalResult ChunkExpander::emitCopy(OpBuilder &builder,
                                      const ChunkedItem &item, int64_t copy) {
  SmallVector<Value> inputs;
  for (size_t index = 0; index < item.operands.size(); ++index)
    inputs.push_back(readInput(builder, item, index, copy));
  // A chain head's copy reads its chunks through a barrier with the chain's
  // last collectives in the copy before, so that a backend can't merge the
  // copies back into one collective.
  auto ends = chainEnds.find(&item);
  if (copy > 0 && ends != chainEnds.end()) {
    SmallVector<Value> operands;
    for (const ChunkedItem *end : ends->second)
      operands.push_back(collectiveCopy(*end, copy - 1));
    unsigned barriered = operands.size();
    llvm::append_range(operands, inputs);
    auto barrier = stablehlo::OptimizationBarrierOp::create(
        builder, item.anchor->getLoc(), operands);
    inputs.assign(barrier.getResults().begin() + barriered,
                  barrier.getResults().end());
  }
  FailureOr<SmallVector<Value>> outputs = item.emit(builder, copy, inputs);
  if (failed(outputs))
    return failure();
  for (auto [result, output, chunk] :
       llvm::zip_equal(item.results, *outputs, item.resultChunks)) {
    Tiles &tiles = produced.find(result)->second;
    if (!chunk) {
      if (copy == 0)
        tiles.whole = output;
      continue;
    }
    tiles.chunks[copy] = output;
    if (tiles.needsJoin && copy + 1 == tiles.count)
      pendingJoins.push_back(result);
  }
  return success();
}

Value ChunkExpander::collectiveCopy(const ChunkedItem &item,
                                    int64_t copy) const {
  const Tiles &tiles = produced.find(item.results.front())->second;
  assert(tiles.geometry && "a collective item's result is chunked");
  return tiles.chunks[copy];
}

bool ChunkExpander::isChainReady(const ChunkedItem &item, int64_t copy) const {
  auto ends = chainEnds.find(&item);
  return copy == 0 || ends == chainEnds.end() ||
         llvm::all_of(ends->second, [&](const ChunkedItem *end) {
           return static_cast<bool>(collectiveCopy(*end, copy - 1));
         });
}

void ChunkExpander::emitPendingJoins(OpBuilder &builder) {
  for (Value result : pendingJoins) {
    Tiles &tiles = produced.find(result)->second;
    tiles.whole = buildJoinKernel(builder, tiles.item->anchor->getLoc(),
                                  tiles.chunks, *tiles.geometry, tiles.type);
    joins.push_back(tiles.whole.getDefiningOp());
  }
  pendingJoins.clear();
}

LogicalResult ChunkExpander::expand(ArrayRef<const ChunkedItem *> group) {
  Operation *last = group.back()->ops.back();
  OpBuilder builder(last->getBlock(), std::next(Block::iterator(last)));
  llvm::SmallPtrSet<Operation *, 8> groupOps;
  for (const ChunkedItem *item : group)
    groupOps.insert(item->ops.begin(), item->ops.end());

  for (const ChunkedItem *item : group) {
    for (auto [result, type, chunk] : llvm::zip_equal(
             item->results, item->resultTypes, item->resultChunks)) {
      bool needsJoin = false;
      for (OpOperand &use : result.getUses()) {
        if (!readsWhole(use))
          continue;
        needsJoin = true;
        // A reader nested in a region counts where its ancestor in the
        // block sits.
        Operation *user =
            last->getBlock()->findAncestorOpInBlock(*use.getOwner());
        if (user && !groupOps.contains(user) && user->isBeforeInBlock(last)) {
          emitChunkError(*item)
              << "an op between this item and the last item of its run next "
                 "to it reads the item's tile whole";
          return failure();
        }
      }
      produced[result] =
          Tiles{item,
                type,
                chunk,
                chunk ? item->item.count() : 1,
                SmallVector<Value>(chunk ? item->item.count() : 1),
                Value(),
                needsJoin};
    }
  }

  // Chunks are cut from the per-device types of what the group reads: a
  // tile from outside it, rewritten before it, or one an item writes.
  for (const ChunkedItem *item : group)
    for (auto [operand, type] :
         llvm::zip_equal(item->operands, item->operandTypes)) {
      auto found = produced.find(throughAnchors(operand->get()));
      Type actual = found == produced.end() ? operand->get().getType()
                                            : Type(found->second.type);
      if (actual != type) {
        emitChunkError(*item)
            << "operand " << operand->getOperandNumber() << " has type "
            << actual << ", not the per-device type " << type
            << " the item reads it at";
        return failure();
      }
    }

  // The kernels' turns: stage by stage, chunk-major within a stage.
  SmallVector<const ChunkedItem *> kernels;
  SmallVector<const ChunkedItem *> collectives;
  for (const ChunkedItem *item : group)
    (item->isCollective ? collectives : kernels).push_back(item);
  auto byPlace = [](const ChunkedItem *one, const ChunkedItem *other) {
    return std::make_pair(one->item.stage, one->item.position) <
           std::make_pair(other->item.stage, other->item.position);
  };
  llvm::stable_sort(kernels, byPlace);
  llvm::stable_sort(collectives, byPlace);

  // The group's chains of collectives, each by its head, with the
  // collectives that end it. A collective continues a chain when it reads,
  // chunk by chunk, a collective of the group with as many chunks; any
  // other is a head. A chain cut by an op that parts its collectives into
  // two groups is chained in each part.
  llvm::DenseMap<const ChunkedItem *, SmallVector<const ChunkedItem *>>
      readersOf;
  llvm::SmallPtrSet<const ChunkedItem *, 4> fed;
  for (const ChunkedItem *collective : collectives)
    for (OpOperand *operand : collective->operands) {
      auto found = produced.find(throughAnchors(operand->get()));
      if (!chunkReads.contains(operand) || found == produced.end() ||
          !llvm::is_contained(collectives, found->second.item) ||
          found->second.item->item.count() != collective->item.count())
        continue;
      readersOf[found->second.item].push_back(collective);
      fed.insert(collective);
    }
  for (const ChunkedItem *head : collectives) {
    if (fed.contains(head))
      continue;
    SmallVector<const ChunkedItem *> &ends = chainEnds[head];
    SmallVector<const ChunkedItem *> pending{head};
    while (!pending.empty()) {
      const ChunkedItem *collective = pending.pop_back_val();
      auto readers = readersOf.find(collective);
      if (readers == readersOf.end())
        ends.push_back(collective);
      else
        llvm::append_range(pending, readers->second);
    }
  }
  SmallVector<std::pair<const ChunkedItem *, int64_t>> turns;
  for (auto stage = kernels.begin(); stage != kernels.end();) {
    auto end = std::find_if(stage, kernels.end(), [&](const ChunkedItem *item) {
      return item->item.stage != (*stage)->item.stage;
    });
    int64_t steps = 1;
    for (const ChunkedItem *item : llvm::make_range(stage, end))
      steps = std::max(steps, item->item.count());
    for (int64_t step = 0; step < steps; ++step)
      for (const ChunkedItem *item : llvm::make_range(stage, end)) {
        int64_t period = steps / item->item.count();
        if (step % period == 0)
          turns.push_back({item, step / period});
      }
    stage = end;
  }

  // Every collective's copies as soon as what they read is there.
  llvm::DenseMap<const ChunkedItem *, int64_t> nextCopy;
  auto emitReadyCollectives = [&]() -> LogicalResult {
    for (bool progress = true; progress;) {
      progress = false;
      for (const ChunkedItem *collective : collectives) {
        int64_t &copy = nextCopy[collective];
        if (copy == collective->item.count() || !isReady(*collective, copy) ||
            !isChainReady(*collective, copy))
          continue;
        if (failed(emitCopy(builder, *collective, copy++)))
          return failure();
        progress = true;
      }
    }
    return success();
  };

  // A kernel copy can take its turn before the chunks it reads exist when
  // they come from items placed before it in (stage, position) order: a
  // coarse item reading a finer one of its stage, whose last chunk comes
  // later, or an item reading such a waiting copy. It waits for them, and the
  // item's later copies wait behind it. A chunk it lacks from an item placed
  // after it is an order error.
  std::deque<std::pair<const ChunkedItem *, int64_t>> waiting;
  auto isWaiting = [&](const ChunkedItem *item) {
    return llvm::any_of(waiting,
                        [&](const auto &turn) { return turn.first == item; });
  };
  auto placeOf = [](const ChunkedItem *item) {
    return std::make_pair(item->item.stage, item->item.position);
  };
  // Whether `producer`'s lacking chunk comes from an item placed before
  // `item`, following a collective to the item it reads.
  std::function<bool(const ChunkedItem *, const ChunkedItem *, int64_t)>
      placedBefore = [&](const ChunkedItem *producer, const ChunkedItem *item,
                         int64_t copy) {
        if (producer->isCollective) {
          SmallVector<const ChunkedItem *> upstream =
              lackingProducers(*producer, nextCopy[producer]);
          return llvm::all_of(upstream, [&](const ChunkedItem *source) {
            return placedBefore(source, item, copy);
          });
        }
        return isWaiting(producer) || placeOf(producer) < placeOf(item);
      };
  auto mayWait = [&](const ChunkedItem *item, int64_t copy) {
    return llvm::all_of(lackingProducers(*item, copy),
                        [&](const ChunkedItem *producer) {
                          return placedBefore(producer, item, copy);
                        });
  };
  auto emitWaitingKernels = [&](bool &progress) -> LogicalResult {
    for (auto turn = waiting.begin(); turn != waiting.end();) {
      auto [item, copy] = *turn;
      bool earlier =
          llvm::any_of(llvm::make_range(waiting.begin(), turn),
                       [&](const auto &other) { return other.first == item; });
      if (earlier || !isReady(*item, copy)) {
        ++turn;
        continue;
      }
      if (failed(emitCopy(builder, *item, copy)))
        return failure();
      turn = waiting.erase(turn);
      progress = true;
    }
    return success();
  };

  // After each kernel copy, what it makes ready: the collectives (as early as
  // what they read allows, since placing a collective early costs the
  // schedule nothing and leaves a backend that runs ops in order the most
  // room), then the joins, which are glue placed as early as their chunks
  // allow but after the collectives those chunks release, then what reads a
  // join or waits for a finer item's chunks.
  auto settle = [&]() -> LogicalResult {
    for (bool progress = true; progress;) {
      progress = false;
      if (failed(emitReadyCollectives()))
        return failure();
      if (!pendingJoins.empty()) {
        emitPendingJoins(builder);
        progress = true;
      }
      if (failed(emitWaitingKernels(progress)))
        return failure();
    }
    return success();
  };
  if (failed(settle()))
    return failure();
  for (auto [item, copy] : turns) {
    bool ready = isReady(*item, copy);
    if ((!ready && mayWait(item, copy)) || (ready && isWaiting(item))) {
      waiting.push_back({item, copy});
      continue;
    }
    if (!isReady(*item, copy)) {
      emitChunkError(*item)
          << "this item's turn comes before the chunk it reads: the run's "
             "stages and positions order it before the item whose tile it "
             "reads";
      return failure();
    }
    if (failed(emitCopy(builder, *item, copy)) || failed(settle()))
      return failure();
  }
  // Every kernel's chunks exist here, so whatever reads them was emitted.
  assert(waiting.empty() &&
         llvm::all_of(collectives,
                      [&](const ChunkedItem *collective) {
                        return nextCopy[collective] == collective->item.count();
                      }) &&
         "every copy's chunks exist once every kernel turn is taken");

  // Readers outside the run read the joins.
  for (const ChunkedItem *item : group) {
    for (Value result : item->results) {
      const Tiles &tiles = produced.find(result)->second;
      if (tiles.needsJoin)
        result.replaceUsesWithIf(
            tiles.whole, [&](OpOperand &use) { return readsWhole(use); });
    }
    expanded.push_back(item);
  }
  return success();
}

void ChunkExpander::eraseExpanded() {
  // What remains reads only other ops erased here, so references are dropped
  // first and the ops then erased in any order.
  SmallVector<Operation *> erased(transparent.begin(), transparent.end());
  for (const ChunkedItem *item : expanded)
    erased.append(item->ops.begin(), item->ops.end());
  // The axis ops they read, collected while every op is alive.
  SmallVector<Operation *> axisOps;
  for (Operation *op : erased)
    for (Value operand : op->getOperands())
      if (Operation *definition = operand.getDefiningOp();
          definition && isAxisAlgebraOp(definition))
        axisOps.push_back(definition);
  for (Operation *op : erased)
    op->dropAllReferences();
  for (Operation *op : erased)
    op->erase();
  eraseUnusedAxisOps(axisOps);
}

} // namespace mlir::enzyme::distributed
