#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/GrammarKinds.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarKinds/LocalTile.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OperatorImport.h"
#include "src/enzyme_ad/jax/Dialect/Ops.h"

#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::enzyme::distributed {

// The `tridiagonal` kind: the solution x of A x = b for a tridiagonal matrix A
// given by its lower, main and upper diagonals.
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
//   (l above) holds the right-hand-side columns, which share the diagonals.
// - Row r reads dl[r] x[r-1] + d[r] x[r] + du[r] x[r+1] = b[r]; dl[0] and
//   du[n-1] are ignored. No params; one float or complex float element type.
//
// The base case is enzymexla.linalg.tridiagonal_solve on each device's tiles,
// so the final program solves each device's systems in whatever form
// lower-enzymexla-linalg and lower-enzymexla-lapack give the target backend,
// the same form a single-device program gets: cuSPARSE's gtsv2 on GPUs,
// LAPACK's gtsv on CPUs, and elimination without pivoting (Thomas loops) on
// TPUs. The library routines pivot. Results agree up to rounding wherever no
// elimination breaks down: for a column diagonally dominant or a symmetric
// positive definite A, partial pivoting swaps nothing; on other systems an
// elimination without pivoting may fail where a pivoting routine succeeds.
// The kind has no rules, so the system dimension is never sharded; the search
// changes layout around the term instead.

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
// gives along the dimension it lies along, so that a device's diagonals are
// those of the systems its right-hand-side tile holds.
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

// The solve on one device's tiles. The term keeps the system first, while
// the op wants each tensor as [batch..., system] and the right-hand side with
// one column dimension after the system, so the tiles are transposed into
// the op's order around it:
// - the right-hand side to (the diagonals' batch dimensions, the system, its
//   column dimensions), with the columns merged into one, of extent 1 when
//   there are none;
// - each diagonal to (its batch dimensions, the system).
// LocalTile merges these transposes with those of the glue around the term and
// emits nothing for an identity. Merging erases the glue's transpose, so an
// input that is several operands (a symmetric system's dl and du, say) is
// transposed once and the result shared; a right-hand side without columns
// has the diagonals' order, so it shares too. `info` is unused: the importer
// computes the term's status from the solution.
FailureOr<SmallVector<Value>> tridiagonalLower(LoweringContext &context,
                                               Operation *op,
                                               const TermAssignment &assignment,
                                               ValueRange localInputs) {
  SmallVector<int64_t> dimensions = getDiagonalDimensions(op, assignment);
  ArrayRef<int64_t> rhsShape =
      cast<RankedTensorType>(localInputs[0].getType()).getShape();
  int64_t rank = rhsShape.size();

  SmallVector<int64_t> solveOrder(llvm::drop_begin(dimensions));
  solveOrder.push_back(0);
  int64_t numColumns = 1;
  for (int64_t dimension = 1; dimension < rank; ++dimension)
    if (!llvm::is_contained(dimensions, dimension)) {
      solveOrder.push_back(dimension);
      numColumns *= rhsShape[dimension];
    }
  SmallVector<int64_t> batchShape;
  for (int64_t dimension : llvm::drop_begin(dimensions))
    batchShape.push_back(rhsShape[dimension]);
  SmallVector<int64_t> solveShape(batchShape);
  solveShape.append({rhsShape.front(), numColumns});

  SmallVector<int64_t> diagonalOrder =
      llvm::to_vector(llvm::seq<int64_t>(1, dimensions.size()));
  diagonalOrder.push_back(0);
  llvm::SmallDenseMap<Value, Value, 4> transposed;
  auto transposeOnce = [&](Value input, ArrayRef<int64_t> order) {
    auto [entry, inserted] = transposed.try_emplace(input);
    if (inserted) {
      LocalTile tile(context, input);
      tile.transpose(order);
      entry->second = tile.get();
    }
    return entry->second;
  };

  Value orderedRhs = transposeOnce(localInputs[0], solveOrder);
  SmallVector<Value> diagonals;
  for (Value diagonal : localInputs.drop_front())
    diagonals.push_back(transposeOnce(diagonal, diagonalOrder));
  auto orderedType = cast<RankedTensorType>(orderedRhs.getType());
  auto rhsType = orderedType.clone(solveShape);
  // Built directly rather than by LocalTile::reshape, which may erase a glue
  // reshape that a diagonal still reads.
  Value rhs = orderedType == rhsType
                  ? orderedRhs
                  : context.builder.create<stablehlo::ReshapeOp>(
                        context.loc, rhsType, orderedRhs);

  auto infoType =
      RankedTensorType::get(batchShape, context.builder.getI32Type());
  auto solve = context.builder.create<enzymexla::TridiagonalSolveOp>(
      context.loc, TypeRange{rhsType, infoType}, diagonals[0], diagonals[1],
      diagonals[2], rhs);

  LocalTile solution(context, solve.getX());
  solution.reshape(orderedType.getShape());
  SmallVector<int64_t> inverse(rank);
  for (auto [position, dimension] : llvm::enumerate(solveOrder))
    inverse[dimension] = position;
  solution.transpose(inverse);
  return SmallVector<Value>{solution.get()};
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
