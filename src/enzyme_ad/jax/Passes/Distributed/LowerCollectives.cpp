#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/CollectiveCalls.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/CollectiveDecomposer.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/MeshCostMetadata.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/CollectivePrimitiveBuilders.h"
#include "src/enzyme_ad/jax/Passes/Distributed/HloCollectiveDecoding.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/STLExtras.h"

#include <map>
#include <numeric>
#include <set>

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_LOWERCOLLECTIVESPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

bool isSameAtom(const StepAtom &lhs, const StepAtom &rhs) {
  return lhs.axis == rhs.axis && lhs.atom == rhs.atom;
}

// How the open peels (D17) shard the local digits. A peel's reduce-scatter
// keeps on each device the piece of the tensor at the device's own coordinate
// of the atom, and its all-gather restores it. That shard may come from
// several digits, or from part of one, so a digit is split into pieces,
// major-first: its index is the row-major index over its pieces. Each piece is
// either in the chain's tensor or held by one open peel. Invariants:
//   - a digit's piece extents multiply to its extent;
//   - no two adjacent pieces are both in the tensor (they would be one piece);
//   - a digit without an entry is one piece, in the tensor.
// A digit's dimension in the tensor therefore holds its pieces that are in the
// tensor, in order. The model's digits themselves never change.
class PeelShards {
public:
  // One peel's reduce-scatter operand, or all-gather result, as dimensions.
  struct View {
    // Every local digit split into its pieces in the tensor plus the peel's.
    SmallVector<int64_t> pieceShape;
    // The transpose of pieceShape that makes the peel's pieces adjacent, at
    // the position of its last piece; the other pieces keep their order.
    SmallVector<int64_t> order;
    // pieceShape in `order`, with the peel's pieces and the piece after them
    // merged into one dimension, `dimension`, that the peel shards. Merging
    // the following piece means a shard taken from the major part of one
    // digit scatters that digit's own dimension.
    SmallVector<int64_t> mergedShape;
    int64_t dimension;
  };

  // `digit`'s extent in the chain tensor: its pieces no open peel holds.
  uint64_t tensorExtent(const ChainDigitModel &model, int digit) const {
    auto it = piecesOf.find(digit);
    if (it == piecesOf.end())
      return model.extent(digit);
    uint64_t extent = 1;
    for (const Piece &piece : it->second)
      if (piece.holder == kInTensor)
        extent *= piece.extent;
    return extent;
  }

  // Takes a shard of `extent` for peel `peel` from the tensor pieces of
  // `freeDigits` (in local order), from the donors chooseDonors picks. Each
  // tensor piece gives the largest factor that still divides what is left of
  // `extent`, as its major part. That is a choice of prime factors of the
  // digits' extents whose product is `extent`. Returns false, changing
  // nothing, when no such choice exists.
  bool take(const ChainDigitModel &model, ArrayRef<int> freeDigits,
            uint64_t extent, int peel) {
    assert(extent > 1 && "a peel's atom has extent above one");
    std::optional<SmallVector<int>> donors =
        chooseDonors(model, freeDigits, extent);
    if (!donors)
      return false;

    uint64_t remaining = extent;
    for (int digit : *donors) {
      SmallVector<Piece> &pieces = piecesFor(model, digit);
      SmallVector<Piece> split;
      for (const Piece &piece : pieces) {
        uint64_t shard =
            piece.holder == kInTensor ? std::gcd(remaining, piece.extent) : 1;
        if (shard == 1) {
          split.push_back(piece);
          continue;
        }
        remaining /= shard;
        split.push_back({shard, peel});
        if (piece.extent != shard)
          split.push_back({piece.extent / shard, kInTensor});
      }
      pieces = std::move(split);
    }
    return true;
  }

  // Returns peel `peel`'s pieces to the tensor.
  void release(int peel) {
    for (auto it = piecesOf.begin(); it != piecesOf.end();) {
      SmallVector<Piece> merged;
      for (Piece piece : it->second) {
        if (piece.holder == peel)
          piece.holder = kInTensor;
        if (!merged.empty() && merged.back().holder == kInTensor &&
            piece.holder == kInTensor)
          merged.back().extent *= piece.extent;
        else
          merged.push_back(piece);
      }
      if (merged.size() == 1 && merged.front().holder == kInTensor)
        it = piecesOf.erase(it);
      else
        (it++)->second = std::move(merged);
    }
  }

  View view(const ChainDigitModel &model, int peel) const {
    View view;
    SmallVector<bool> isShard;
    int64_t last = -1;
    auto addPiece = [&](uint64_t extent, bool shard) {
      if (shard)
        last = isShard.size();
      view.pieceShape.push_back(static_cast<int64_t>(extent));
      isShard.push_back(shard);
    };
    for (int digit : model.local()) {
      auto it = piecesOf.find(digit);
      if (it == piecesOf.end()) {
        addPiece(model.extent(digit), false);
        continue;
      }
      for (const Piece &piece : it->second)
        if (piece.holder == kInTensor || piece.holder == peel)
          addPiece(piece.extent, piece.holder == peel);
    }
    assert(last >= 0 && "an open peel holds a piece of a local digit");

    for (int64_t position = 0; position < last; ++position)
      if (!isShard[position])
        view.order.push_back(position);
    for (int64_t position = 0; position <= last; ++position)
      if (isShard[position])
        view.order.push_back(position);
    for (int64_t position = last + 1;
         position < static_cast<int64_t>(isShard.size()); ++position)
      view.order.push_back(position);

    // The peel's pieces and the one after them are adjacent in `order`.
    view.dimension = -1;
    for (int64_t position : view.order) {
      if (!isShard[position] && position != last + 1) {
        view.mergedShape.push_back(view.pieceShape[position]);
        continue;
      }
      if (view.dimension < 0) {
        view.dimension = view.mergedShape.size();
        view.mergedShape.push_back(1);
      }
      view.mergedShape[view.dimension] *= view.pieceShape[position];
    }
    return view;
  }

private:
  static constexpr int kInTensor = -1;
  struct Piece {
    uint64_t extent;
    // The open peel holding the piece, or kInTensor.
    int holder;
  };

  // The digits a shard of `extent` comes from, preferring choices that need
  // no transpose:
  //   1. the first free digit whose tensor extent `extent` divides;
  //   2. a run of free digits adjacent in local order, all but the last taken
  //      whole and the last giving its major part;
  //   3. every free digit, in local order.
  // nullopt when even all of them together are not divisible by `extent`.
  std::optional<SmallVector<int>> chooseDonors(const ChainDigitModel &model,
                                               ArrayRef<int> freeDigits,
                                               uint64_t extent) const {
    for (int digit : freeDigits)
      if (tensorExtent(model, digit) % extent == 0)
        return SmallVector<int>{digit};
    for (size_t start = 0; start < freeDigits.size(); ++start) {
      uint64_t remaining = extent;
      for (size_t index = start; index < freeDigits.size(); ++index) {
        int digit = freeDigits[index];
        if (index > start && model.dimensionOf(digit) !=
                                 model.dimensionOf(freeDigits[index - 1]) + 1)
          break;
        uint64_t digitExtent = tensorExtent(model, digit);
        if (digitExtent % remaining == 0)
          return SmallVector<int>(freeDigits.begin() + start,
                                  freeDigits.begin() + index + 1);
        if (remaining % digitExtent != 0)
          break;
        remaining /= digitExtent;
      }
    }
    uint64_t remaining = extent;
    for (int digit : freeDigits)
      remaining /= std::gcd(remaining, tensorExtent(model, digit));
    if (remaining != 1)
      return std::nullopt;
    return llvm::to_vector(freeDigits);
  }

  SmallVector<Piece> &piecesFor(const ChainDigitModel &model, int digit) {
    auto [it, inserted] = piecesOf.try_emplace(digit);
    if (inserted)
      it->second.push_back({model.extent(digit), kInTensor});
    return it->second;
  }

  std::map<int, SmallVector<Piece>> piecesOf;
};

// A peel whose reduce-scatter has run and whose all-gather on the same atom
// has not. `sharded` is false when it was lowered as an all-reduce, because
// its free digits could not supply the atom's extent.
struct OpenPeel {
  StepAtom atom;
  int id;
  bool sharded;
};

// The shape of a tensor with one dimension per digit of `digits`, each of the
// extent `extentOf` gives.
SmallVector<int64_t> shapeOf(ArrayRef<int> digits,
                             function_ref<uint64_t(int)> extentOf) {
  return llvm::map_to_vector(digits, [&](int digit) {
    return static_cast<int64_t>(extentOf(digit));
  });
}

// The chain tensor's shape between steps: one dimension per local digit, in
// the model's order, holding the digit's pieces no open peel holds.
SmallVector<int64_t> digitShape(const ChainDigitModel &model,
                                const PeelShards &shards) {
  return shapeOf(model.local(), [&](int digit) {
    return shards.tensorExtent(model, digit);
  });
}

SmallVector<int64_t> withUnitDimension(SmallVector<int64_t> shape,
                                       size_t position) {
  shape.insert(shape.begin() + position, 1);
  return shape;
}

// The local digits, in local order, that may donate to the peel opened by
// chain[scatterIndex]: those that stay local from its scatter until the
// all-gather on the same atom closes it, so the steps in between find every
// digit they act on whole. An input digit of a piece that has not been
// relabeled is left out: until the relabel, the digit is only part of its
// piece's index, so the peel cannot shard it.
SmallVector<int> peelFreeDigits(const ChainDigitModel &model,
                                ArrayRef<PrimitiveStep> chain,
                                size_t scatterIndex) {
  const StepAtom &atom = chain[scatterIndex].atoms.front();
  std::set<int> leaving;
  size_t close = scatterIndex + 1;
  for (; close < chain.size(); ++close) {
    const PrimitiveStep &step = chain[close];
    if (step.kind == PrimitiveKind::AllGather &&
        isSameAtom(step.atoms.front(), atom))
      break;
    for (int placed : model.digitsToPlace(step))
      leaving.insert(placed);
  }
  assert(close < chain.size() && "an all-gather on its atom closes a peel");
  SmallVector<int> free;
  for (int digit : model.local())
    if (!leaving.count(digit) && !model.isPendingPieceInput(digit))
      free.push_back(digit);
  return free;
}

Value transposeTo(OpBuilder &builder, Location loc, Value tensor,
                  ArrayRef<int64_t> permutation) {
  return builder.create<stablehlo::TransposeOp>(
      loc, tensor, builder.getDenseI64ArrayAttr(permutation));
}

// Device-local reshapes and transposes around a step over several atoms of
// one axis (D1, D8). The collective acts on one dimension per group, so the
// digits it places are merged into one dimension first and the digits it
// gathers are split out of one afterwards (a gather's are split inline in
// lowerGroupedGather). These extra views move no data between devices and are
// not priced, though a backend may copy.

// The placed digits merged into one dimension of a tensor.
// The permutation of a rank-`rank` tensor that moves the dimensions
// `positions`, in that order, to where the lowest of them was, and keeps the
// other dimensions in order.
SmallVector<int64_t> permutationGathering(size_t rank,
                                          ArrayRef<size_t> positions) {
  size_t first = *llvm::min_element(positions);
  SmallVector<int64_t> permutation;
  for (size_t dimension = 0; dimension < rank; ++dimension)
    if (!llvm::is_contained(positions, dimension))
      permutation.push_back(static_cast<int64_t>(dimension));
  permutation.insert(permutation.begin() + first, positions.begin(),
                     positions.end());
  return permutation;
}

struct MergedPlacement {
  // The elements in the merged layout, in any shape (a reshape to `shape`
  // finishes the merge, so a caller can fold in its own reshape).
  Value tensor;
  SmallVector<int64_t> shape;
  // The merged dimension of `shape`.
  int64_t dimension;
  // The digit of every other dimension of `shape`, in order.
  SmallVector<int> remaining;
};

// Merges the digits `placed` of `current`, whose elements are laid out as
// `digitShape`, one dimension per digit of `local`, into one dimension
// holding them in `placed` order (the order of the step's atoms, so a group
// member's index along it is its coordinate). The merged dimension sits where
// the first of the digits was, and the other dimensions keep their order. A
// single digit stays where it is, and nothing is emitted.
MergedPlacement mergePlacedDigits(OpBuilder &builder, Location loc,
                                  Value current, ArrayRef<int64_t> digitShape,
                                  ArrayRef<int> local, ArrayRef<int> placed) {
  SmallVector<size_t> placedPositions;
  for (int digit : placed)
    placedPositions.push_back(llvm::find(local, digit) - local.begin());

  MergedPlacement merged;
  for (size_t position = 0; position < local.size(); ++position) {
    if (llvm::is_contained(placedPositions, position))
      continue;
    merged.shape.push_back(digitShape[position]);
    merged.remaining.push_back(local[position]);
  }
  SmallVector<int64_t> permutation =
      permutationGathering(local.size(), placedPositions);
  // Every dimension before the first placed one is kept.
  merged.dimension = *llvm::min_element(placedPositions);
  int64_t placedExtent = 1;
  for (size_t position : placedPositions)
    placedExtent *= digitShape[position];
  merged.shape.insert(merged.shape.begin() + merged.dimension, placedExtent);
  merged.tensor = current;
  if (!isIdentityPermutation(permutation))
    merged.tensor = transposeTo(
        builder, loc, reshapeToDigits(builder, loc, current, digitShape),
        permutation);
  return merged;
}

// Splits the dimension `grown` of `current`, which an all-to-all over several
// atoms grew to the product of the extents of the digits `gathered` (in
// step-atom order, major-first), into one dimension per digit, and drops the
// extent-1 dimension `dropped` it shrank. `restDigits` names the digit of each
// other dimension, in order. The digits are then transposed into `finalOrder`,
// the model's local digits after the step.
Value splitGatheredDigits(OpBuilder &builder, Location loc, Value current,
                          const ChainDigitModel &model, size_t grown,
                          size_t dropped, ArrayRef<int> restDigits,
                          ArrayRef<int> gathered, ArrayRef<int> finalOrder) {
  ArrayRef<int64_t> shape =
      cast<RankedTensorType>(current.getType()).getShape();
  SmallVector<int64_t> splitShape;
  SmallVector<int> digits;
  size_t rest = 0;
  for (size_t dimension = 0; dimension < shape.size(); ++dimension) {
    if (dimension == dropped)
      continue;
    if (dimension != grown) {
      splitShape.push_back(shape[dimension]);
      digits.push_back(restDigits[rest++]);
      continue;
    }
    for (int digit : gathered) {
      splitShape.push_back(static_cast<int64_t>(model.extent(digit)));
      digits.push_back(digit);
    }
  }
  current = reshapeToDigits(builder, loc, current, splitShape);
  SmallVector<int64_t> permutation;
  for (int digit : finalOrder)
    permutation.push_back(llvm::find(digits, digit) - digits.begin());
  if (isIdentityPermutation(permutation))
    return current;
  return transposeTo(builder, loc, current, permutation);
}

// Relabels a piece in `current`, which has one dimension per local digit. The
// input digits at `lhsPositions` (in lhs order) become the output digits of
// extents `rhsExtents`, placed at the lowest of those positions. A transpose
// first moves the input digits together at that position, in lhs order, unless
// they already are, and the other dimensions keep their order.
Value buildPieceRelabel(OpBuilder &builder, Location loc, Value current,
                        ArrayRef<size_t> lhsPositions,
                        ArrayRef<int64_t> rhsExtents) {
  ArrayRef<int64_t> shape = cast<RankedTensorType>(current.getType()).getShape();
  size_t first = *llvm::min_element(lhsPositions);
  SmallVector<int64_t> permutation =
      permutationGathering(shape.size(), lhsPositions);
  SmallVector<int64_t> relabeled = applyPermutation(shape, permutation);
  if (!isIdentityPermutation(permutation))
    current = transposeTo(builder, loc, current, permutation);
  assert(llvm::product_of(ArrayRef<int64_t>(relabeled).slice(
             first, lhsPositions.size())) == llvm::product_of(rhsExtents) &&
         "a relabel keeps the piece's extent");
  relabeled.erase(relabeled.begin() + first,
                  relabeled.begin() + first + lhsPositions.size());
  relabeled.insert(relabeled.begin() + first, rhsExtents.begin(),
                   rhsExtents.end());
  return reshapeToDigits(builder, loc, current, relabeled);
}

// A peel's reduce-scatter on `current`, a tensor whose elements are in
// `view.pieceShape`'s row-major layout (any shape): the peel's pieces are moved
// together and merged into one dimension, which the scatter shards. The result
// has the pieces not held by the peel, in their order.
Value buildPeelScatter(OpBuilder &builder, Location loc, Value current,
                       const PrimitiveStep &step, const PeelShards::View &view,
                       ArrayRef<PhysicalCommAxisType> meshAxisTypes,
                       Region &reductionBody) {
  if (!isIdentityPermutation(view.order))
    current = transposeTo(
        builder, loc, reshapeToDigits(builder, loc, current, view.pieceShape),
        view.order);
  current = reshapeToDigits(builder, loc, current, view.mergedShape);
  return buildReduceScatterStep(builder, loc, current, step, view.dimension,
                                meshAxisTypes, reductionBody);
}

// The all-gather closing a peel, the inverse of buildPeelScatter: `current`
// lacks the peel's pieces (in any shape), and the result is in
// `view.pieceShape`'s layout.
Value buildPeelGather(OpBuilder &builder, Location loc, Value current,
                      const PrimitiveStep &step, const PeelShards::View &view,
                      ArrayRef<PhysicalCommAxisType> meshAxisTypes) {
  SmallVector<int64_t> operandShape = view.mergedShape;
  operandShape[view.dimension] /=
      static_cast<int64_t>(step.atoms.front().extent);
  current = buildAllGatherStep(
      builder, loc, reshapeToDigits(builder, loc, current, operandShape), step,
      view.dimension, meshAxisTypes);
  if (isIdentityPermutation(view.order))
    return current;
  return transposeTo(
      builder, loc,
      reshapeToDigits(
          builder, loc, current,
          applyPermutation(ArrayRef<int64_t>(view.pieceShape), view.order)),
      invertPermutationVector(view.order));
}

// Steps with each step's atoms read as the device digits they span, as the
// decoder reads a group (HloCollectiveDecoding.h): by axis, major first within
// an axis, and digits of one axis that touch read as one. Two steps over the
// same devices then describe alike.
std::vector<PrimitiveStep> asDeviceDigits(ArrayRef<PrimitiveStep> steps) {
  std::vector<PrimitiveStep> read(steps.begin(), steps.end());
  for (PrimitiveStep &step : read) {
    llvm::sort(step.atoms, [](const StepAtom &lhs, const StepAtom &rhs) {
      return lhs.axis != rhs.axis ? lhs.axis < rhs.axis
                                  : lhs.stride > rhs.stride;
    });
    std::vector<StepAtom> digits;
    for (const StepAtom &atom : step.atoms) {
      if (!digits.empty() && digits.back().axis == atom.axis &&
          atom.stride * atom.extent == digits.back().stride) {
        digits.back().extent *= atom.extent;
        digits.back().stride = atom.stride;
        continue;
      }
      digits.push_back(atom);
    }
    step.atoms = std::move(digits);
  }
  return read;
}

// The mesh and prices check-calls decodes a merged call's op on.
struct CallCheck {
  PhysicalMeshOp mesh;
  const MeshCostParams &params;
};

// Replaces `plan`'s distributed.Collective/Await pair with the real
// StableHLO op chain its decomposition calls for: one op per call of the chain
// (chainCalls, CollectiveCalls.h; CollectivePrimitiveBuilders.h), each call's
// result threaded into the next call's operand. A call is one step, or a run
// of consecutive local slices as one dynamic_slice, or with `oneCall` a reduce,
// gather or scatter window as one collective over the product group of its
// atoms.
//
// The chain runs in digit shape (see CollectivePrimitiveBuilders.h's file
// comment), following the plan's ChainDigitModel. A step that acts on a digit
// first reshapes its operand to one dimension per local digit (digitShape);
// a single-atom gather, or an all-to-all's concat half, also gets an extent-1
// dimension where the model inserts the gathered digit. So does a grouped
// gather whose digits land adjacent, in any order, and that completes no
// piece relabel; any other grouped gather gathers on a trailing extent-1
// dimension, splits it into one dimension per gathered digit and transposes
// each to its position. All-reduces and permutes take any shape. If the
// surviving digits are not in the output tile's order, one transpose fixes that
// before the final reshape to the result type. All of these reshapes only
// regroup row-major elements, so they move no data.
//
// A piece relabel (buildPieceRelabel) is emitted where the model reports it:
// before the first step when the piece's input digits start local, otherwise
// right after the gather that makes the last of them local. A grouped gather
// brings its digits in one at a time, so a relabel can fall partway through
// it. A piece always has a mesh digit on one side, so its chain is never
// empty.
//
// A step over several atoms of one axis (D1, D8) is one collective on one
// dimension: the digits it places are first merged into one dimension
// (mergePlacedDigits), and the digits it gathers are split out of one
// afterwards (lowerGroupedGather, splitGatheredDigits). A gather or scatter
// window is lowered the same way, its digits being one block in its atoms'
// order, so neither needs a transpose.
//
// An empty chain moves nothing between devices, but may still relabel the
// tile's digits: it lowers to the final transpose and reshape, or to the input
// itself when the layouts already agree.
//
// A peel's scatter shards prime factors of the digits that stay local until
// its gather (peelFreeDigits, PeelShards::take), merged into one dimension,
// and its gather restores them. When those digits cannot supply the atom's
// extent, as for a tile already sharded down to scalars, the peel is lowered
// as an all-reduce at the scatter and nothing at the gather. That moves more
// data than the plan's cost assumes, but is correct. A peel inside a reduce
// window is neither: the window's all-reduce sums over its atom.
//
// With `check`, each merged call's op is decoded as the exported-program
// scorer decodes it, and a remark lists the steps the search priced for the
// window beside the steps the decoder plans for the op. Fails only when an op
// does not decode, with the decoder's error.
LogicalResult lowerCollectivePlan(const CollectivePlan &plan,
                                  ArrayRef<PhysicalCommAxisType> meshAxisTypes,
                                  const MeshCostParams &params, bool oneCall,
                                  const CallCheck *check, OpBuilder &builder) {
  DistributedCollectiveOp collective = plan.collective;
  DistributedAwait await = plan.await;
  Location loc = collective.getLoc();
  builder.setInsertionPoint(collective);

  // Every AllReduce/ReduceScatter step in the chain shares one reduction
  // semantics (CollectiveDecomposer.cpp asserts every reduction_bodies
  // region classifies to the same ReductionKind), so the first reduction
  // body stands in for all of them.
  Region *reductionBody = collective.getReductionBodies().empty()
                              ? nullptr
                              : &collective.getReductionBodies()[0];

  std::string why;
  std::optional<ChainDigitModel> model =
      ChainDigitModel::create(plan.normalized, why);
  assert(model && "a planned collective has a digit model");
  PeelShards shards;
  SmallVector<OpenPeel> peels;
  int nextPeelId = 0;
  Value current = plan.inputPort;
  auto modelExtent = [&](int digit) { return model->extent(digit); };
  // Emits the relabels the model reported for its latest create() or apply().
  // `current` has one dimension per local digit as of just before them,
  // followed by `trailingDimensions` dimensions of digits not yet local.
  auto emitRelabels = [&](size_t trailingDimensions = 0) {
    for (const PieceRelabel &relabel : model->relabels()) {
      SmallVector<int64_t> rhsExtents = shapeOf(relabel.rhsDigits, modelExtent);
      current = buildPieceRelabel(builder, loc, current, relabel.lhsPositions,
                                  rhsExtents);
    }
    assert((model->relabels().empty() ||
            cast<RankedTensorType>(current.getType())
                    .getShape()
                    .drop_back(trailingDimensions) ==
                ArrayRef<int64_t>(digitShape(*model, shards))) &&
           "after its relabels the tensor has one dimension per local digit");
  };
  if (!model->relabels().empty())
    current = reshapeToDigits(builder, loc, current,
                              shapeOf(model->inputOrder(), modelExtent));
  emitRelabels();
  auto toDigitShape = [&](Value tensor) {
    return reshapeToDigits(builder, loc, tensor, digitShape(*model, shards));
  };
  auto toDigitShapeWithUnitDimension = [&](Value tensor, size_t position) {
    return reshapeToDigits(
        builder, loc, tensor,
        withUnitDimension(digitShape(*model, shards), position));
  };
  bool checkFailed = false;
  // The remark reads `priced [<steps>] decoded <kind> over <digits> [<steps>]`:
  // the decoded op's kind and its group's digits, as the decoder lists them
  // (by axis, major first within an axis), come before its steps.
  //
  // Both step lists are read as device digits, since the decoder reads two
  // touching digits of one axis as one. They are expected to agree, as both
  // come from plan() and a run of an optimal chain is optimal for its own
  // collective; an order tie or the planner's cap on grouped candidates can
  // still make them differ, which the remark shows. After a call fails to
  // decode, the plan's later calls are not checked, as they would repeat the
  // error.
  auto checkCall = [&](Value result, ArrayRef<PrimitiveStep> window) {
    if (!check || checkFailed || window.size() == 1)
      return;
    Operation *op = result.getDefiningOp();
    FailureOr<DecodedCommunication> decoded =
        decodeHloCommunication(op, check->mesh, check->params);
    if (failed(decoded)) {
      checkFailed = true;
      return;
    }
    std::vector<PrimitiveStep> priced = asDeviceDigits(window);
    std::vector<PrimitiveStep> replanned = asDeviceDigits(decoded->steps);
    // Emitting on the op itself would print it, which runs the verifier, so
    // the remark goes on its location.
    InFlightDiagnostic remark = emitRemark(op->getLoc());
    remark << "check-calls: priced [" << describeSteps(&priced) << "] decoded "
           << decoded->kind << " over";
    for (const MeshDigit &digit : decoded->digits)
      remark << " (" << digit.axis << ", " << digit.stride << ", "
             << digit.extent << ")";
    remark << " [" << describeSteps(&replanned) << "]";
  };
  auto applyToModel = [&](const PrimitiveStep &step) {
    std::string applyWhy;
    bool applied = model->apply(step, applyWhy);
    assert(applied && "a planned chain realizes its collective");
    (void)applied;
  };
  // Lowers an all-gather over several atoms as one collective: a gather
  // window's merged step, or one step over several atoms of an axis. When the
  // gathered digits land as one block (gatherDestination), the collective
  // grows that block's dimension in place, as a single-atom gather does; a
  // merged window always does, as chainCalls cuts it so. Otherwise the one
  // step gathers on a trailing dimension, split into one dimension per
  // gathered digit. On that path the model takes the atoms one at a time, and
  // each digit moves to the position the model gives it, followed by any piece
  // relabel it completes. Consecutive moves with no relabel between them
  // compose into one transpose. The window's steps are applied to the model
  // here, so the caller must not apply them again.
  auto lowerGroupedGather = [&](const PrimitiveStep &step,
                                ArrayRef<int> gathered,
                                ArrayRef<PrimitiveStep> window) {
    ChainDigitModel wholeStep = *model;
    for (const PrimitiveStep &windowStep : window) {
      std::string wholeStepWhy;
      bool wholeStepApplied = wholeStep.apply(windowStep, wholeStepWhy);
      assert(wholeStepApplied && "a planned chain realizes its collective");
      (void)wholeStepApplied;
    }
    std::optional<size_t> destination = gatherDestination(wholeStep, gathered);
    assert((destination || window.size() == 1) &&
           "a gather window lands as one block");
    if (destination) {
      // The gathered dimension holds the digits merged in the order of the
      // step's atoms, the first most significant (buildAllGatherStep), and
      // chainCalls lists the atoms in the order their digits take in the
      // block.
      assert(llvm::all_of(llvm::seq<size_t>(0, gathered.size()),
                          [&](size_t k) {
                            return wholeStep.dimensionOf(gathered[k]) ==
                                   *destination + k;
                          }) &&
             "a gather's atoms are in block order");
      current = toDigitShapeWithUnitDimension(current, *destination);
      current = buildAllGatherStep(builder, loc, current, step, *destination,
                                   meshAxisTypes);
      checkCall(current, window);
      *model = std::move(wholeStep);
      return;
    }

    size_t localCount = model->local().size();
    current = toDigitShapeWithUnitDimension(current, localCount);
    current = buildAllGatherStep(builder, loc, current, step, localCount,
                                 meshAxisTypes);
    SmallVector<int64_t> splitShape = digitShape(*model, shards);
    for (int digit : gathered)
      splitShape.push_back(static_cast<int64_t>(model->extent(digit)));
    current = reshapeToDigits(builder, loc, current, splitShape);

    // The logical layout is `current` transposed by `pending`. A relabel
    // changes the rank, so `pending` is reset to the identity of the new rank
    // after each flush and relabel.
    SmallVector<int64_t> pending;
    auto resetPending = [&]() {
      pending = llvm::to_vector(llvm::seq<int64_t>(
          0, cast<RankedTensorType>(current.getType()).getRank()));
    };
    resetPending();
    auto flushPending = [&]() {
      if (!isIdentityPermutation(pending))
        current = transposeTo(builder, loc, current, pending);
      resetPending();
    };
    int64_t payload = step.payloadIn;
    for (size_t k = 0; k < gathered.size(); ++k) {
      // The dimensions are the local digits, then the digits still to gather.
      SmallVector<int64_t> move = llvm::to_vector(
          llvm::seq<int64_t>(0, static_cast<int64_t>(pending.size())));
      move.erase(move.begin() + model->local().size());
      move.insert(move.begin() + model->insertPosition(gathered[k]),
                  static_cast<int64_t>(model->local().size()));
      pending = applyPermutation(ArrayRef<int64_t>(pending), move);

      PrimitiveStep atomStep = step;
      atomStep.atoms = {step.atoms[k]};
      atomStep.payloadIn = payload;
      payload *= static_cast<int64_t>(step.atoms[k].extent);
      atomStep.payloadOut = payload;
      applyToModel(atomStep);
      if (!model->relabels().empty()) {
        flushPending();
        emitRelabels(gathered.size() - k - 1);
        resetPending();
      }
    }
    flushPending();
    assert(model->local() == wholeStep.local() &&
           "a grouped gather's atom-by-atom replay matches the whole step");
  };
  for (const ChainCall &call :
       chainCalls(plan.normalized, plan.chain, oneCall, params)) {
    const PrimitiveStep &step = call.step;
    ArrayRef<PrimitiveStep> window =
        ArrayRef(plan.chain).slice(call.first, call.last + 1 - call.first);
    switch (step.kind) {
    case PrimitiveKind::AllReduce:
      // One all-reduce step, or a reduce window: its peels sum over their
      // atoms like its all-reduces, so they never reach PeelShards.
      assert(reductionBody && "an AllReduce step implies a reduction group");
      current = buildAllReduceStep(builder, loc, current, step, meshAxisTypes,
                                   *reductionBody);
      checkCall(current, window);
      break;
    case PrimitiveKind::ReduceScatter: {
      assert(reductionBody && "a ReduceScatter step implies a reduction group");
      if (std::vector<int> placed = model->digitsToPlace(step);
          !placed.empty()) {
        MergedPlacement merged =
            mergePlacedDigits(builder, loc, current, digitShape(*model, shards),
                              model->local(), placed);
        // chainCalls lists a scatter window's atoms in the order their digits
        // take in one block, so merging them moves no digit. A single scatter
        // may still need a transpose.
        assert((window.size() == 1 ||
                (merged.tensor == current &&
                 llvm::all_of(window,
                              [](const PrimitiveStep &windowStep) {
                                return windowStep.kind ==
                                       PrimitiveKind::ReduceScatter;
                              }))) &&
               "a scatter window is reduce-scatters of one block in order");
        current = buildReduceScatterStep(
            builder, loc,
            reshapeToDigits(builder, loc, merged.tensor, merged.shape), step,
            merged.dimension, meshAxisTypes, *reductionBody);
        checkCall(current, window);
        break;
      }
      const StepAtom &atom = step.atoms.front();
      int id = nextPeelId++;
      bool sharded =
          shards.take(*model, peelFreeDigits(*model, plan.chain, call.first),
                      atom.extent, id);
      peels.push_back({atom, id, sharded});
      if (!sharded) {
        current = buildAllReduceStep(builder, loc, current, step, meshAxisTypes,
                                     *reductionBody);
        break;
      }
      current = toDigitShape(buildPeelScatter(builder, loc, current, step,
                                              shards.view(*model, id),
                                              meshAxisTypes, *reductionBody));
      break;
    }
    case PrimitiveKind::AllGather: {
      std::vector<int> gathered = model->digitsToGather(step);
      if (gathered.empty()) {
        auto peel = llvm::find_if(peels, [&](const OpenPeel &open) {
          return isSameAtom(open.atom, step.atoms.front());
        });
        assert(peel != peels.end() &&
               "a gather of an empty atom closes a peel");
        if (peel->sharded) {
          current =
              buildPeelGather(builder, loc, current, step,
                              shards.view(*model, peel->id), meshAxisTypes);
          shards.release(peel->id);
          current = toDigitShape(current);
        }
        peels.erase(peel);
        break;
      }
      if (gathered.size() > 1) {
        lowerGroupedGather(step, gathered, window);
        continue;
      }
      size_t position = model->insertPosition(gathered.front());
      current = toDigitShapeWithUnitDimension(current, position);
      current = buildAllGatherStep(builder, loc, current, step, position,
                                   meshAxisTypes);
      break;
    }
    case PrimitiveKind::AllToAll: {
      std::vector<int> placed = model->digitsToPlace(step);
      std::vector<int> gathered = model->digitsToGather(step);
      size_t position = model->insertPosition(gathered.front());
      MergedPlacement merged =
          mergePlacedDigits(builder, loc, current, digitShape(*model, shards),
                            model->local(), placed);
      // The concat dimension joins where the model puts the first gathered
      // digit, which is before the merged dimension unless the placed digits
      // came first.
      size_t placedBefore = llvm::count_if(placed, [&](int digit) {
        return model->dimensionOf(digit) < position;
      });
      size_t concat = (position - placedBefore) + (placedBefore ? 1 : 0);
      size_t split = merged.dimension + (merged.dimension >= concat ? 1 : 0);
      current = reshapeToDigits(builder, loc, merged.tensor,
                                withUnitDimension(merged.shape, concat));
      current = buildAllToAllStep(builder, loc, current, step, split, concat,
                                  meshAxisTypes);
      applyToModel(step);
      assert(model->relabels().empty() &&
             "a piece's mesh atoms are only gathered, as the decomposition "
             "never fuses a piece component into an all-to-all");
      if (placed.size() > 1)
        current =
            splitGatheredDigits(builder, loc, current, *model, concat, split,
                                merged.remaining, gathered, model->local());
      continue;
    }
    case PrimitiveKind::Permute:
      current = buildPermuteStep(builder, loc, current, step, meshAxisTypes,
                                 plan.normalized);
      break;
    case PrimitiveKind::LocalSlice: {
      // The call's run of local slices is one dynamic_slice. Each step cuts
      // its digit's dimension of the run's operand: a slice brings in no
      // digit, so every digit the run places is local when it starts, and no
      // slice completes a piece relabel.
      SmallVector<int64_t> dimensions =
          llvm::map_to_vector(window, [&](const PrimitiveStep &slice) {
            return static_cast<int64_t>(
                model->dimensionOf(model->digitsToPlace(slice).front()));
          });
      current = buildLocalSliceSteps(builder, loc, toDigitShape(current),
                                     window, dimensions, meshAxisTypes);
      for (const PrimitiveStep &slice : window) {
        applyToModel(slice);
        assert(model->relabels().empty() &&
               "a local slice completes no piece relabel");
      }
      continue;
    }
    }
    // The model takes a merged call's steps one at a time, reaching the state
    // the unmerged lowering would.
    for (const PrimitiveStep &windowStep : window) {
      applyToModel(windowStep);
      emitRelabels();
    }
  }

  const std::vector<int> &outputOrder = model->outputOrder();
  if (model->local() != outputOrder) {
    SmallVector<int64_t> permutation;
    for (int digit : outputOrder)
      permutation.push_back(model->dimensionOf(digit));
    current = transposeTo(builder, loc, toDigitShape(current), permutation);
  }
  Value result = reshapeToDigits(
      builder, loc, current,
      cast<RankedTensorType>(await.getValue().getType()).getShape());
  await.getValue().replaceAllUsesWith(result);
  await.erase();
  collective.erase();
  return failure(checkFailed);
}

struct LowerCollectivesPass
    : public impl::LowerCollectivesPassBase<LowerCollectivesPass> {
  using LowerCollectivesPassBase::LowerCollectivesPassBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();

    FailureOr<PhysicalMeshOp> physicalMesh = findUniquePhysicalMesh(module);
    if (failed(physicalMesh)) {
      // findUniquePhysicalMesh already emitted a diagnostic.
      signalPassFailure();
      return;
    }
    SmallVector<PhysicalCommAxisType> meshAxisTypes;
    for (Attribute axisAttr : physicalMesh->getAxesAttr())
      meshAxisTypes.push_back(
          cast<PhysicalCommAxisType>(cast<TypeAttr>(axisAttr).getValue()));
    MeshCostParams params = meshCostParamsFromPhysicalMesh(*physicalMesh);
    CallCheck check{*physicalMesh, params};

    // Collect before mutating: lowering a plan erases its Collective/Await
    // pair, which would invalidate an in-flight walk.
    SmallVector<DistributedCollectiveOp> collectives;
    module.walk([&](DistributedCollectiveOp collective) {
      collectives.push_back(collective);
    });

    OpBuilder builder(&getContext());
    for (DistributedCollectiveOp collective : collectives) {
      std::string failureReason;
      std::optional<CollectivePlan> plan = planCollective(
          collective, meshAxisTypes, params, failureReason, PlanOptions{});
      if (!plan) {
        // Fails the pass rather than continuing. A search candidate with an
        // unplannable collective fails to lower, and a candidate that lowers
        // has every collective planned.
        collective.emitError()
            << "distributed-lower-collectives: could not plan collective ("
            << failureReason << ")";
        signalPassFailure();
        return;
      }
      if (failed(lowerCollectivePlan(*plan, meshAxisTypes, params, oneCall,
                                     checkCalls ? &check : nullptr, builder))) {
        // The decoder already emitted a diagnostic.
        signalPassFailure();
        return;
      }
    }
  }
};

} // namespace

} // namespace mlir::enzyme::distributed
