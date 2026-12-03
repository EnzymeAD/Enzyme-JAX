#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/BlockedTile.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OperatorImport.h"
#include "src/enzyme_ad/jax/Dialect/Ops.h"

#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::enzyme::distributed {

// The `rotate` kind: a cyclic left rotation by `amount` along dimension
// `dimension`, as enzymexla.rotate computes it:
//
//   %y = distributed.Term "rotate"(%x)
//          roles <([i, j, k])->([i, j, k]) {i=2, j=16, k=4}>
//          params {amount = 1, dimension = 1}
//
//   y[i, j, k] = x[i, (j + amount) mod N, k]
//
// - Dimension `dimension` is the rotated one, of extent N. Its axes are
//   custom-terminal: where a mesh digit holds it, the base case moves a strip
//   between neighbouring devices itself.
// - Every other dimension, before or after it, is batch, and parallel.
// - The output has the input's roles and element type, of any type, and the
//   params are `amount`, 1 <= amount < N, and `dimension`.
// The kind has no rules. distributed-import-operators takes enzymexla.rotate
// as it (matchRotate).
//
// Unlike the other kinds, a rotate keeps its own dimension where the data has
// it rather than first, so that importing one needs no transposes around it.
// Its peeled form (rotatePeelBatch) keeps the rotated dimension and the
// dimensions without axes, and renumbers the rotated dimension among them.

namespace {

constexpr llvm::StringLiteral kAmount = "amount";
constexpr llvm::StringLiteral kDimension = "dimension";

int64_t getAmount(DictionaryAttr params) {
  return params.getAs<IntegerAttr>(kAmount).getInt();
}

int64_t getDimension(DictionaryAttr params) {
  return params.getAs<IntegerAttr>(kDimension).getInt();
}

// The axes of the rotated dimension are custom-terminal, the rest parallel.
BaseSignature rotateSignature(OperatorAxesAttr roles, DictionaryAttr params) {
  BaseSignature signature{SmallVector<AxisSignature>(
      roles.getNumAxes(), AxisSignature::parallel())};
  int64_t dimension = getDimension(params);
  for (bool isOutput : {false, true})
    for (sdy::TensorMappingAttr mapping : roles.getMappings(isOutput))
      for (int64_t axis :
           mapping.getDimMappings()[dimension].getFactorIndices())
        signature.axes[axis] = AxisSignature::customTerminal();
  return signature;
}

// Every axis but the rotated dimension's is batch. The inner roles keep the
// rotated dimension, and any dimension without axes, and the inner params
// name its place there.
PeeledBatch rotatePeelBatch(OperatorAxesAttr roles, DictionaryAttr params) {
  int64_t dimension = getDimension(params);
  llvm::BitVector kept(roles.getNumAxes());
  for (bool isOutput : {false, true})
    for (sdy::TensorMappingAttr mapping : roles.getMappings(isOutput))
      for (int64_t axis :
           mapping.getDimMappings()[dimension].getFactorIndices())
        kept.set(axis);
  PeeledBatch peeled = peelAllBut(roles, params, kept);
  ArrayRef<sdy::DimMappingAttr> dims =
      roles.getMappings(false).front().getDimMappings();
  int64_t innerDimension =
      llvm::count_if(dims.take_front(dimension), [](sdy::DimMappingAttr dim) {
        return dim.getFactorIndices().empty();
      });
  peeled.innerParams =
      getRotateParams(roles.getContext(), getAmount(params), innerDimension);
  return peeled;
}

// Each dimension's digits stay in place, the rotated one's included, though
// its elements move along it.
SmallVector<std::pair<int64_t, int64_t>>
rotateAlignedDimensions(OperatorAxesAttr roles) {
  int64_t rank = roles.getMappings(false).front().getDimMappings().size();
  return llvm::map_to_vector(llvm::seq<int64_t>(0, rank), [](int64_t dim) {
    return std::pair<int64_t, int64_t>(dim, dim);
  });
}

LogicalResult rotateVerify(const GrammarVerifyInput &input) {
  OperatorAxesAttr roles = input.roles;
  if (roles.getMappings(false).size() != 1 ||
      roles.getMappings(true).size() != 1)
    return input.emitError() << "a rotate has one input and one output";
  if (input.inputElementTypes.front() != input.outputElementTypes.front())
    return input.emitError()
           << "a rotate's input and output have one element type";
  if (roles.getMappings(false).front() != roles.getMappings(true).front())
    return input.emitError() << "a rotate's output has its input's roles";
  auto amount =
      input.params ? input.params.getAs<IntegerAttr>(kAmount) : IntegerAttr();
  auto dimension = input.params ? input.params.getAs<IntegerAttr>(kDimension)
                                : IntegerAttr();
  if (!amount || !dimension || input.params.size() != 2)
    return input.emitError() << "a rotate's parameters are the integers "
                                "`amount` and `dimension`";
  int64_t rank = roles.getMappings(false).front().getDimMappings().size();
  if (dimension.getInt() < 0 || dimension.getInt() >= rank)
    return input.emitError()
           << "a rotate's `dimension` is a dimension of its rank " << rank
           << " tensor, found " << dimension.getInt();
  int64_t extent = roles.getDimExtent(false, 0, dimension.getInt());
  if (amount.getInt() < 1 || amount.getInt() >= extent)
    return input.emitError()
           << "a rotate's `amount` is from 1 to " << extent - 1
           << ", one less than dimension " << dimension.getInt()
           << "'s extent, found " << amount.getInt();
  return success();
}

// The width of the strip that crosses each block's edge: a rotation by more
// than half the extent is one the other way by the rest.
int64_t getStripWidth(int64_t amount, int64_t extent) {
  return std::min(amount, extent - amount);
}

// The output is laid out as the input. Where a mesh digit holds the rotated
// dimension, its held digits number consecutive blocks and the strip fits in
// a block's run, so that each block's strip comes from one neighbouring
// block.
bool rotateAdmits(Operation *op, const TermAssignment &assignment) {
  const TensorAssignment &tensor = assignment.inputs[0];
  if (!sameTensorAssignment(tensor, assignment.outputs[0]))
    return false;
  DictionaryAttr params = getRolesAndParams(op).params;
  int64_t rotated = getDimension(params);
  BlockedDimension dimension =
      getBlockedDimensions(tensor, /*ownRank=*/1, rotated).front();
  if (!dimension.held)
    return true;
  int64_t width =
      getStripWidth(getAmount(params), dimension.blocks * dimension.runLength);
  return holdsConsecutiveBlocks(tensor, rotated) &&
         width <= dimension.runLength;
}

// The base case on one device, on the blocked form [batch before, local
// blocks, run, batch after] (BlockedTile, with the batch in place). With
// w = min(amount, N - amount), each block is its run shifted by w, the w
// elements that leave at one end replaced by the neighbouring block's w at
// the other:
// - amount <= N / 2: block b is its run's [w, R) and then block b + 1's
//   first w;
// - otherwise: block b - 1's last w and then its run's [0, R - w).
// Blocks wrap around the dimension's ends. The neighbours' strips are one
// shift over the mesh digits holding the dimension (or the device's own
// blocks where none does), with a periodic boundary.
FailureOr<SmallVector<Value>> rotateLower(LoweringContext &context,
                                          Operation *op,
                                          const TermAssignment &assignment,
                                          ValueRange localInputs) {
  const TensorAssignment &tensor = assignment.inputs[0];
  DictionaryAttr params = getRolesAndParams(op).params;
  BlockedTile tile(context, assignment, tensor, /*ownRank=*/1,
                   BatchPlacement::InPlace, getDimension(params));
  const BlockedDimension &dimension = tile.getDimensions().front();
  int64_t extent = dimension.blocks * dimension.runLength;
  int64_t amount = getAmount(params);
  int64_t width = getStripWidth(amount, extent);
  Side side = amount == width ? Side::After : Side::Before;

  Value blocked = tile.toBlocked(localInputs[0]);
  Value strip =
      tile.neighbourStrip(blocked, 0, side, width, Boundary::Periodic);
  Value rotated = strip;
  int64_t kept = dimension.runLength - width;
  if (kept > 0) {
    Value run =
        tile.sliceRun(blocked, 0, side == Side::After ? width : 0, kept);
    SmallVector<Value> pieces = side == Side::After
                                    ? SmallVector<Value>{run, strip}
                                    : SmallVector<Value>{strip, run};
    rotated = context.builder.create<stablehlo::ConcatenateOp>(
        context.loc, pieces, tile.getRunAxis(0));
  }
  return SmallVector<Value>{tile.fromBlocked(rotated)};
}

// enzymexla.rotate of a statically shaped, nonempty tensor as a rotate along
// its `dimension`, imported in place. Its spelling as a slice pair and a
// concatenate is left to enzymexla's recognize_rotate pattern, run before the
// import. The op has no verifier, so its dimension and amount are checked
// here; an amount of 0 is no rotation and is left to the op's folder.
std::optional<Reading> matchRotate(Operation *op) {
  auto rotate = dyn_cast<enzymexla::RotateOp>(op);
  if (!rotate)
    return std::nullopt;
  if (std::optional<std::string> problem = checkTensors(op, 1))
    return decline(*problem);
  auto type = cast<RankedTensorType>(rotate.getOperand().getType());
  if (type.getNumElements() == 0)
    return decline("its operand has no elements");
  int64_t dimension = rotate.getDimensionAttr().getInt();
  if (dimension < 0 || dimension >= type.getRank())
    return decline(Twine("its dimension ") + Twine(dimension) +
                   " is not a dimension of its rank " + Twine(type.getRank()) +
                   " operand");
  int64_t amount = rotate.getAmountAttr().getInt();
  if (amount == 0)
    return std::nullopt;
  int64_t extent = type.getDimSize(dimension);
  if (amount < 0 || amount >= extent)
    return decline(Twine("its amount is ") + Twine(amount) +
                   ", expected from 1 to " + Twine(extent - 1) +
                   ", one less than its dimension's extent");
  TermRequest request{"rotate",
                      rotate.getOperand(),
                      Value(),
                      {dimension},
                      getRotateParams(op->getContext(), amount, dimension)};
  request.ownDimensionParam = kDimension;
  return take(std::move(request));
}

} // namespace

DictionaryAttr getRotateParams(MLIRContext *context, int64_t amount,
                               int64_t dimension) {
  Builder builder(context);
  return builder.getDictionaryAttr(
      {builder.getNamedAttr(kAmount, builder.getI64IntegerAttr(amount)),
       builder.getNamedAttr(kDimension, builder.getI64IntegerAttr(dimension))});
}

void registerRotateKind(GrammarRegistry &registry) {
  GrammarKindEntry entry{rotateSignature, rotatePeelBatch, rotateVerify};
  entry.alignedDimensions = rotateAlignedDimensions;
  entry.admits = rotateAdmits;
  entry.admitsRejection =
      "a rotate's base case moves one strip of min(amount, N - amount) "
      "elements between neighbouring blocks: its output is laid out as its "
      "input, and where a mesh digit holds the rotated dimension, no local "
      "digit sits between two held ones and the strip fits in a block's run";
  entry.lower = rotateLower;
  entry.matchOperation = matchRotate;
  registry.registerEntry("rotate", std::move(entry));
}

} // namespace mlir::enzyme::distributed
