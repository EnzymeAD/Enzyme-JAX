#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/LocalTile.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OperatorImport.h"
#include "src/enzyme_ad/jax/Dialect/Ops.h"

#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::enzyme::distributed {

// The `tridiagonal` kind: the solution x of A x = b for a tridiagonal matrix A
// given by its lower, main and upper diagonals, by elimination without
// pivoting.
//
//   %x = distributed.Term "tridiagonal"(%b, %dl, %d, %du)
//          roles <([i, j, l], [i, j], [i, j], [i, j])->([i, j, l])
//                 {i=8, j=16, l=3}>
//
// - Dimension 0 of all five tensors is the system dimension, one shared axis
//   list whose axes are `local`: a system is solved whole on one device.
// - Every further dimension is batch, and `parallel`. The diagonals share one
//   roles list, a subsequence of the right-hand side's dimensions, and the
//   output has the right-hand side's roles. A dimension only b and x carry
//   (l above) holds the right-hand-side columns, along which the diagonals
//   are broadcast.
// - Row r reads dl[r] x[r-1] + d[r] x[r] + du[r] x[r+1] = b[r]; dl[0] and
//   du[n-1] are ignored. No params; one float or complex float element type.
//
// The kind never pivots. A rewrite may eliminate in another order, and results
// then agree up to rounding wherever no elimination breaks down. For a column
// diagonally dominant or a symmetric positive definite A, partial pivoting
// would swap nothing, so a pivoting solver gives the same arithmetic; on other
// systems the elimination may fail where a pivoting solver succeeds. Solvers
// that pivot, such as LAPACK's gtsv, are not this kind.
//
// The base case is the Thomas sweep: a forward and a backward stablehlo.while
// of static trip count along the system's local dimension. Having the system
// dimension first is the layout it wants, since each iteration reads and
// writes one row, a contiguous block of every batch element. The kind has no
// rules, so the system dimension is never sharded; the search changes layout
// around the term instead.

namespace {

constexpr int64_t kNumInputs = 4;

ArrayRef<sdy::DimMappingAttr> getDims(OperatorAxesAttr roles, bool isOutput,
                                      int64_t position) {
  return roles.getMappings(isOutput)[position].getDimMappings();
}

// The axes of every tensor's dimension 0 are local, the rest parallel. Total
// on any roles.
BaseSignature tridiagonalSignature(OperatorAxesAttr roles, DictionaryAttr) {
  BaseSignature signature{SmallVector<AxisSignature>(
      roles.getNumAxes(), AxisSignature::parallel())};
  for (bool isOutput : {false, true})
    for (sdy::TensorMappingAttr mapping : roles.getMappings(isOutput))
      if (!mapping.getDimMappings().empty())
        for (int64_t axis : mapping.getDimMappings().front().getFactorIndices())
          signature.axes[axis] = AxisSignature::local();
  return signature;
}

PeeledBatch tridiagonalPeelBatch(OperatorAxesAttr roles,
                                 DictionaryAttr params) {
  return peelTrailingBatch(roles, params, {1, 1, 1, 1, 1});
}

// The right-hand side's dimension each of a diagonal's dimensions lies along,
// matching the diagonal's dimensions in order against the right-hand side's,
// or nullopt when they aren't a subsequence of them.
std::optional<SmallVector<int64_t>>
matchDiagonalDimensions(ArrayRef<sdy::DimMappingAttr> diagonal,
                        ArrayRef<sdy::DimMappingAttr> rhs) {
  SmallVector<int64_t> matched;
  int64_t next = 0;
  for (sdy::DimMappingAttr dim : diagonal) {
    while (next < static_cast<int64_t>(rhs.size()) && rhs[next] != dim)
      ++next;
    if (next == static_cast<int64_t>(rhs.size()))
      return std::nullopt;
    matched.push_back(next++);
  }
  return matched;
}

bool isFloatOrComplexFloat(Type type) {
  if (auto complex = dyn_cast<ComplexType>(type))
    return isa<FloatType>(complex.getElementType());
  return isa<FloatType>(type);
}

LogicalResult verifyTridiagonal(const GrammarVerifyInput &input) {
  OperatorAxesAttr roles = input.roles;
  if (static_cast<int64_t>(roles.getMappings(false).size()) != kNumInputs ||
      roles.getMappings(true).size() != 1)
    return input.emitError()
           << "a tridiagonal has four inputs, the right-hand side and the "
              "lower, main and upper diagonals, and one output";
  if (input.params && !input.params.empty())
    return input.emitError() << "a tridiagonal has no params";
  Type element = input.outputElementTypes.front();
  for (Type type : llvm::concat<const Type>(input.inputElementTypes,
                                            input.outputElementTypes))
    if (type != element)
      return input.emitError() << "a tridiagonal's tensors have one element "
                                  "type";
  if (!isFloatOrComplexFloat(element))
    return input.emitError() << "a tridiagonal's elements are floats or "
                                "complex floats, found "
                             << element;
  for (bool isOutput : {false, true})
    for (auto [position, mapping] :
         llvm::enumerate(roles.getMappings(isOutput)))
      if (mapping.getDimMappings().empty())
        return input.emitError()
               << "a tridiagonal's "
               << getTensorPositionName(isOutput, position)
               << " has no dimensions, though its first is the system "
                  "dimension";
  ArrayRef<sdy::DimMappingAttr> rhs = getDims(roles, false, 0);
  if (getDims(roles, true, 0) != rhs)
    return input.emitError() << "a tridiagonal's output has the right-hand "
                                "side's roles";
  ArrayRef<sdy::DimMappingAttr> diagonal = getDims(roles, false, 1);
  for (int64_t position = 2; position < kNumInputs; ++position)
    if (getDims(roles, false, position) != diagonal)
      return input.emitError() << "a tridiagonal's three diagonals have the "
                                  "same roles";
  if (diagonal.front() != rhs.front())
    return input.emitError() << "a tridiagonal's diagonals have the "
                                "right-hand side's system dimension";
  if (!matchDiagonalDimensions(diagonal, rhs))
    return input.emitError()
           << "a tridiagonal's diagonal dimensions are the right-hand side's "
              "dimensions, in order, without its column dimensions";
  return success();
}

// The right-hand side's dimension each dimension of the diagonals' tensors
// lies along, on `op`'s tensors as `assignment` gives them.
SmallVector<int64_t> getDiagonalDimensions(Operation *op,
                                           const TermAssignment &assignment) {
  OperatorAxesAttr roles = getRolesAndParams(op).roles;
  ArrayRef<sdy::DimMappingAttr> rhsRoles = getDims(roles, false, 0);
  ArrayRef<sdy::DimMappingAttr> diagonalRoles = getDims(roles, false, 1);
  // The kind has no rules, so no derivation peels its batch into dimensions
  // past the roles.
  assert(assignment.inputs[0].dims.size() == rhsRoles.size() &&
         assignment.inputs[1].dims.size() == diagonalRoles.size() &&
         "a tridiagonal's base case has no trailing batch dimensions");
  std::optional<SmallVector<int64_t>> dimensions =
      matchDiagonalDimensions(diagonalRoles, rhsRoles);
  assert(dimensions && "the kind's verifier matches the diagonals' roles");
  return std::move(*dimensions);
}

// Every tensor's tile is in natural order and holds no digit of the system
// dimension, so a device has whole systems with the system local dimension 0.
// The output is laid out as the right-hand side, and each diagonal gives
// every device the block of each of its dimensions that the right-hand side
// gives along the dimension it lies along, so that broadcasting it over the
// columns lines it up with the right-hand side's tile.
bool tridiagonalAdmits(Operation *op, const TermAssignment &assignment) {
  const TensorAssignment &rhs = assignment.inputs[0];
  if (!sameTensorAssignment(rhs, assignment.outputs[0]))
    return false;
  for (const TensorAssignment &tensor : assignment.inputs)
    if (!inNaturalOrder(tensor) || holdsDimension(tensor, 0))
      return false;
  SmallVector<int64_t> dimensions = getDiagonalDimensions(op, assignment);
  for (const TensorAssignment &diagonal :
       ArrayRef(assignment.inputs).drop_front())
    for (auto [dimension, rhsDimension] : llvm::enumerate(dimensions))
      if (getDimensionHolding(diagonal, dimension) !=
          getDimensionHolding(rhs, rhsDimension))
        return false;
  return true;
}

// The Thomas sweep on one device's tiles, with the same arithmetic as
// upstream's loop lowering of enzymexla.lapack.gtsv but different loop
// carries (see below). With the diagonals broadcast to the right-hand side's
// tile, and rows indexed along local dimension 0 of n (at least 2, since the
// system dimension is never split and every digit extent is at least 2):
//   forward, carrying (r, c[r-1], y[r-1], c, y) for r in [1, n):
//     c[0] = du[0] / d[0], y[0] = b[0] / d[0];
//     w = d[r] - dl[r] c[r-1];
//     c[r] = du[r] / w, y[r] = (b[r] - dl[r] y[r-1]) / w;
//   backward, carrying (r, x[k+1], x) for r in [1, n), with row k = n - 1 - r:
//     x[n-1] = y[n-1], x[k] = y[k] - c[k] x[k+1].
// Each loop carries the row it last wrote as a separate value, so that no
// body reads a tensor it also updates. Otherwise the carried tensor would
// have a second reader, and XLA (CPU at least) would copy the whole tile on
// every iteration instead of updating one row in place. Upstream's lowering
// slices the previous row out of its carried tensors; the difference is
// deliberate.
FailureOr<SmallVector<Value>> tridiagonalLower(LoweringContext &context,
                                               Operation *op,
                                               const TermAssignment &assignment,
                                               ValueRange localInputs) {
  OpBuilder &builder = context.builder;
  Location loc = context.loc;
  SmallVector<int64_t> dimensions = getDiagonalDimensions(op, assignment);
  Value rhs = localInputs[0];
  auto rhsType = cast<RankedTensorType>(rhs.getType());
  ArrayRef<int64_t> shape = rhsType.getShape();
  int64_t rank = rhsType.getRank();
  int64_t length = shape.front();

  auto broadcastDiagonal = [&](Value diagonal) -> Value {
    if (diagonal.getType() == rhsType)
      return diagonal;
    return builder.create<stablehlo::BroadcastInDimOp>(
        loc, rhsType, diagonal, builder.getDenseI64ArrayAttr(dimensions));
  };
  Value lower = broadcastDiagonal(localInputs[1]);
  Value main = broadcastDiagonal(localInputs[2]);
  Value upper = broadcastDiagonal(localInputs[3]);

  auto indexType = RankedTensorType::get({}, builder.getI64Type());
  auto index = [&](int64_t value) -> Value {
    return builder.create<stablehlo::ConstantOp>(
        loc, DenseIntElementsAttr::get(indexType, value));
  };
  Value zero = index(0);
  Value one = index(1);
  SmallVector<int64_t> rowShape(shape);
  rowShape.front() = 1;
  auto rowIndices = [&](Value row) {
    SmallVector<Value> indices(rank, zero);
    indices.front() = row;
    return indices;
  };
  auto getRow = [&](Value tile, Value row) -> Value {
    return builder.create<stablehlo::DynamicSliceOp>(
        loc, tile, rowIndices(row), builder.getDenseI64ArrayAttr(rowShape));
  };
  auto setRow = [&](Value tile, Value values, Value row) -> Value {
    return builder.create<stablehlo::DynamicUpdateSliceOp>(loc, tile, values,
                                                           rowIndices(row));
  };
  auto multiply = [&](Value left, Value right) -> Value {
    return builder.create<stablehlo::MulOp>(loc, left, right);
  };
  auto subtract = [&](Value left, Value right) -> Value {
    return builder.create<stablehlo::SubtractOp>(loc, left, right);
  };
  auto divide = [&](Value left, Value right) -> Value {
    return builder.create<stablehlo::DivOp>(loc, left, right);
  };

  // A while over r in [1, n) carrying `init` after r; `body` gives the next
  // values of `init` from r and their current values. Returns the loop's
  // final values of `init`.
  auto buildLoop =
      [&](ValueRange init,
          function_ref<SmallVector<Value>(Value row, ValueRange carried)> body)
      -> SmallVector<Value> {
    SmallVector<Value> initial{one};
    llvm::append_range(initial, init);
    SmallVector<Type> types(ValueRange(initial).getTypes());
    SmallVector<Location> locations(types.size(), loc);
    auto loop = builder.create<stablehlo::WhileOp>(loc, types, initial);
    OpBuilder::InsertionGuard guard(builder);

    Block *condition =
        builder.createBlock(&loop.getCond(), {}, types, locations);
    Value limit = index(length);
    Value inRange = builder.create<stablehlo::CompareOp>(
        loc, condition->getArgument(0), limit,
        stablehlo::ComparisonDirection::LT);
    builder.create<stablehlo::ReturnOp>(loc, inRange);

    Block *block = builder.createBlock(&loop.getBody(), {}, types, locations);
    Value row = block->getArgument(0);
    Value nextRow = builder.create<stablehlo::AddOp>(loc, row, one);
    SmallVector<Value> next{nextRow};
    llvm::append_range(next, body(row, block->getArguments().drop_front()));
    builder.create<stablehlo::ReturnOp>(loc, next);
    return SmallVector<Value>(loop.getResults().drop_front());
  };

  Value mainFirst = getRow(main, zero);
  Value upperFirst = getRow(upper, zero);
  Value rhsFirst = getRow(rhs, zero);
  Value cFirst = divide(upperFirst, mainFirst);
  Value yFirst = divide(rhsFirst, mainFirst);
  Value cInit = setRow(rhs, cFirst, zero);
  Value yInit = setRow(rhs, yFirst, zero);
  SmallVector<Value> forward = buildLoop(
      {cFirst, yFirst, cInit, yInit}, [&](Value row, ValueRange carried) {
        Value cPrevious = carried[0], yPrevious = carried[1];
        Value lowerRow = getRow(lower, row);
        Value mainRow = getRow(main, row);
        Value upperRow = getRow(upper, row);
        Value rhsRow = getRow(rhs, row);
        Value pivot = subtract(mainRow, multiply(lowerRow, cPrevious));
        Value c = divide(upperRow, pivot);
        Value y =
            divide(subtract(rhsRow, multiply(lowerRow, yPrevious)), pivot);
        Value cNext = setRow(carried[2], c, row);
        Value yNext = setRow(carried[3], y, row);
        return SmallVector<Value>{c, y, cNext, yNext};
      });
  Value yLast = forward[1], c = forward[2], y = forward[3];

  Value lastRow = index(length - 1);
  SmallVector<Value> backward =
      buildLoop({yLast, y}, [&](Value row, ValueRange carried) {
        Value k = subtract(lastRow, row);
        Value xAfter = carried[0];
        Value yRow = getRow(y, k);
        Value cRow = getRow(c, k);
        Value x = subtract(yRow, multiply(cRow, xAfter));
        return SmallVector<Value>{x, setRow(carried[1], x, k)};
      });
  return SmallVector<Value>{backward[1]};
}

// enzymexla.linalg.tridiagonal_solve as a tridiagonal: diagonals [..., m]
// and right-hand sides B [..., m, nrhs], the system along B's dimension
// rank - 2. Each diagonal's dimension i lies along B's dimension i, so the
// columns are the one dimension the diagonals lack. `info`, nonzero for the
// systems that could not be solved, is the solution's finiteness over the
// system and column dimensions, as upstream's loop lowering of the op computes
// it. The op's verifier relates the shapes; this checks what the kind needs
// beyond them.
std::optional<Reading> matchTridiagonalSolve(Operation *op) {
  auto solve = dyn_cast<enzymexla::TridiagonalSolveOp>(op);
  if (!solve)
    return std::nullopt;
  for (Type type :
       llvm::concat<const Type>(op->getOperandTypes(), op->getResultTypes()))
    if (!cast<RankedTensorType>(type).hasStaticShape())
      return decline("its operands and results are statically shaped "
                     "tensors");
  auto rhsType = cast<RankedTensorType>(solve.getB().getType());
  Type element = rhsType.getElementType();
  if (!isFloatOrComplexFloat(element))
    return decline(Twine("its elements are floats or complex floats, found ") +
                   printType(element));
  if (cast<RankedTensorType>(solve.getDl().getType()).getElementType() !=
      element)
    return decline("its diagonals' element type differs from the right-hand "
                   "side's");
  if (rhsType.getNumElements() == 0)
    return decline("it solves no system");
  int64_t rank = rhsType.getRank();
  TermRequest request{"tridiagonal",
                      solve.getB(),
                      Value(),
                      {rank - 2},
                      /*params=*/nullptr};
  SmallVector<int64_t> diagonalDimensions =
      llvm::to_vector(llvm::seq<int64_t>(0, rank - 1));
  for (Value diagonal : {solve.getDl(), solve.getD(), solve.getDu()})
    request.aligned.push_back({diagonal, diagonalDimensions});
  request.status = NonFiniteStatus{1, {rank - 2, rank - 1}};
  return take(std::move(request));
}

} // namespace

void registerTridiagonalKind(GrammarRegistry &registry) {
  GrammarKindEntry entry{tridiagonalSignature, tridiagonalPeelBatch,
                         verifyTridiagonal};
  entry.admits = tridiagonalAdmits;
  entry.admitsRejection =
      "a tridiagonal's base case solves whole systems from tiles in natural "
      "order: no mesh digit may hold the system dimension, the output is "
      "laid out as the right-hand side, and the diagonals as the "
      "right-hand side along the dimensions they share";
  entry.lower = tridiagonalLower;
  entry.matchOperation = matchTridiagonalSolve;
  registry.registerEntry("tridiagonal", std::move(entry));
}

} // namespace mlir::enzyme::distributed
