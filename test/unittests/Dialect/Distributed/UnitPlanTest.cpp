// Unit tests for a derivation unit's plan:
// - the contract string: the contract a unit's bound slots give its fft, read
//   as a string on the key's axes once the description is refined to the
//   contract's digits. Expectations follow the rule by hand: one piece per key
//   axis, a class per holding mesh digit, local otherwise, and an overlap
//   between the classes of distinct mesh digits;
// - the plan's term assignments bound by SSA: assignmentToIR, read back with
//   assignmentFromIR, gives each term's assignment unchanged.

#include "src/enzyme_ad/jax/Dialect/Distributed/UnitPlan.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/DebugStringHelper.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "gtest/gtest.h"

namespace mlir::enzyme::distributed {
namespace {

using Pieces = SmallVector<SmallVector<StringPiece>>;

StringPiece held(uint64_t extent, unsigned stringClass) {
  return {extent, stringClass};
}
StringPiece local(uint64_t extent) { return {extent, std::nullopt}; }

// The contract of a 64-point fft on a mesh of two digits of 2: the input's and
// output's digits and, per mesh digit, the place holding it on each side.
TermAssignment
fftContract(SmallVector<int64_t> inputDigits,
            SmallVector<std::optional<DigitPlace>> inputLayout,
            SmallVector<int64_t> outputDigits,
            SmallVector<std::optional<DigitPlace>> outputLayout) {
  TermAssignment contract;
  contract.mesh.digits = {MeshDigit{0, 1, 2}, MeshDigit{1, 1, 2}};
  contract.inputs.push_back({{inputDigits}, inputLayout, {}});
  contract.outputs.push_back({{outputDigits}, outputLayout, {}});
  for (TensorAssignment &tensor :
       llvm::concat<TensorAssignment>(contract.inputs, contract.outputs))
    tensor.localOrder = getNaturalLocalOrder(tensor.dims, tensor.layout);
  return contract;
}

class UnitPlanTest : public ::testing::Test {
protected:
  UnitPlanTest() {
    context.loadDialect<DistributedDialect, axis::AxisDialect,
                        stablehlo::StablehloDialect, func::FuncDialect>();
    program = parseSourceString<ModuleOp>(
        R"mlir(
          func.func @f(%x: tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>> {
            %0 = stablehlo.fft %x, type = FFT, length = [64]
                : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
            return %0 : tensor<64xcomplex<f32>>
          })mlir",
        &context);
    fft = &(*program->getOps<func::FuncOp>().begin()).getBody().front().front();
  }

  // The contract string with the fft's description refined to the contract's
  // digits and each refined axis its own key axis, as a 1-D dft keys (nothing
  // is peeled and the axes are already in canonical order).
  FailureOr<CanonicalString> contractStringOf(const TermAssignment &contract) {
    FailureOr<TypedDescription> described = describe(fft);
    EXPECT_TRUE(succeeded(described));
    FailureOr<RefinedAxes> refined =
        refineAxes(described->description, {contract.inputs.front().dims},
                   {contract.outputs.front().dims});
    EXPECT_TRUE(succeeded(refined));
    int64_t numAxes = refined->description.axes.getNumAxes();
    SmallVector<KeyAxisRef> axisMap;
    SmallVector<uint64_t> keyExtents;
    for (int64_t axis = 0; axis < numAxes; ++axis) {
      axisMap.push_back(KeyAxisRef::keyAxis(axis));
      keyExtents.push_back(refined->description.axes.getAxisExtent(axis));
    }
    return contractString(fft, refined->description, axisMap, keyExtents,
                          contract);
  }

  static std::string expected(Pieces pieces,
                              ArrayRef<CanonicalString::Overlap> overlaps) {
    SmallVector<CanonicalString::Label> labels;
    for (size_t label = 0; label < pieces.size(); ++label)
      labels.push_back(label);
    return mlir::debugString(
        CanonicalString::get(std::move(labels), std::move(pieces), overlaps));
  }

  MLIRContext context;
  OwningOpRef<ModuleOp> program;
  Operation *fft;
};

// c0(16) bound as 2*2*4 with its two major digits held: the refined key has one
// axis per digit, the held ones are distinct overlapping classes and every
// other digit is local.
TEST_F(UnitPlanTest, FinerContractHoldsOneClassPerMeshDigit) {
  TermAssignment contract =
      fftContract({2, 2, 2, 4, 2}, {DigitPlace{0, 1}, DigitPlace{0, 2}},
                  {2, 32}, {std::nullopt, std::nullopt});
  FailureOr<CanonicalString> string = contractStringOf(contract);
  ASSERT_TRUE(succeeded(string));
  EXPECT_EQ(mlir::debugString(*string), expected({{local(2)},
                                                  {held(2, 0)},
                                                  {held(2, 1)},
                                                  {local(4)},
                                                  {local(2)},
                                                  {local(2)},
                                                  {local(32)}},
                                                 {{0, 1}}));
}

// One mesh digit holding a digit on each side is one class over both key axes,
// with nothing to overlap.
TEST_F(UnitPlanTest, OneMeshDigitOnBothSidesIsOneClass) {
  TermAssignment contract =
      fftContract({2, 16, 2}, {DigitPlace{0, 2}, std::nullopt}, {2, 32},
                  {DigitPlace{0, 0}, std::nullopt});
  FailureOr<CanonicalString> string = contractStringOf(contract);
  ASSERT_TRUE(succeeded(string));
  EXPECT_EQ(
      mlir::debugString(*string),
      expected(
          {{local(2)}, {local(16)}, {held(2, 0)}, {held(2, 0)}, {local(32)}},
          {}));
}

// A contract whose digits don't line up with the refined axes it is read
// against is rejected with an error rather than read wrongly.
TEST_F(UnitPlanTest, MisalignedContractFails) {
  TermAssignment refinedTo =
      fftContract({2, 16, 2}, {std::nullopt, std::nullopt}, {2, 32},
                  {std::nullopt, std::nullopt});
  FailureOr<TypedDescription> described = describe(fft);
  ASSERT_TRUE(succeeded(described));
  FailureOr<RefinedAxes> refined =
      refineAxes(described->description, {refinedTo.inputs.front().dims},
                 {refinedTo.outputs.front().dims});
  ASSERT_TRUE(succeeded(refined));
  int64_t numAxes = refined->description.axes.getNumAxes();
  SmallVector<KeyAxisRef> axisMap;
  SmallVector<uint64_t> keyExtents;
  for (int64_t axis = 0; axis < numAxes; ++axis) {
    axisMap.push_back(KeyAxisRef::keyAxis(axis));
    keyExtents.push_back(refined->description.axes.getAxisExtent(axis));
  }

  TermAssignment contract = fftContract({4, 8, 2}, {std::nullopt, std::nullopt},
                                        {2, 32}, {std::nullopt, std::nullopt});
  std::string errors;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic &diagnostic) {
    errors += diagnostic.str();
    return success();
  });
  EXPECT_TRUE(failed(contractString(fft, refined->description, axisMap,
                                    keyExtents, contract)));
  EXPECT_NE(errors.find("don't line up"), std::string::npos) << errors;
}

// Two spellings of one layout are the same, where adjacent device-local
// factors count as one local digit and a held digit may be cut at the borders
// of the other side's factors; a held digit in another place is still a
// different layout.
TEST_F(UnitPlanTest, HaveSameLayoutAcceptsSpellingsAndRejectsRealDifferences) {
  OwningOpRef<ModuleOp> meshProgram = parseSourceString<ModuleOp>(
      R"mlir(
        distributed.PhysicalMesh @mesh device_target "cpu"
            axes [!distributed.physical_comm_axis<4, 1>]
        func.func @f(%x: tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>> {
          %0 = stablehlo.fft %x, type = FFT, length = [64]
              : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
          return %0 : tensor<64xcomplex<f32>>
        })mlir",
      &context);
  Operation *op =
      &(*meshProgram->getOps<func::FuncOp>().begin()).getBody().front().front();
  FlatSymbolRefAttr mesh = FlatSymbolRefAttr::get(&context, "mesh");
  auto physical = [&](int64_t extent, int64_t stride) {
    return SlotFactor{SlotFactor::Kind::Physical, extent, mesh, 0, stride};
  };
  auto deviceLocal = [](int64_t extent) {
    return SlotFactor{SlotFactor::Kind::DeviceLocal, extent};
  };
  auto type = RankedTensorType::get({64}, Float32Type::get(&context));
  auto haveSame = [&](SlotFactors lhs, SlotFactors rhs) {
    FailureOr<bool> same = haveSameLayout(op, {lhs}, {rhs}, type);
    EXPECT_TRUE(succeeded(same));
    return succeeded(same) && *same;
  };

  EXPECT_TRUE(haveSame({deviceLocal(2), deviceLocal(2), physical(4, 1)},
                       {deviceLocal(4), physical(4, 1)}));
  EXPECT_TRUE(haveSame({deviceLocal(4), physical(4, 1)},
                       {deviceLocal(4), physical(2, 2), physical(2, 1)}));
  // The held digit sits at another place.
  EXPECT_FALSE(haveSame({deviceLocal(4), physical(4, 1)},
                        {physical(4, 1), deviceLocal(4)}));
  // The same place, held by another digit of the axis.
  EXPECT_FALSE(haveSame({deviceLocal(4), physical(2, 2), deviceLocal(2)},
                        {deviceLocal(4), physical(2, 1), deviceLocal(2)}));
}

// Each mesh digit is factored into its primes, nondecreasing major-first with
// strides continuing from the digit's own, and each tensor digit a mesh digit
// holds is split the same way. A digit of 6 gives 2 then 3, and the held
// digit's place and the local order follow.
TEST(PrimeMeshTest, FactorsMeshDigitsAndSplitsHeldTensorDigits) {
  TermAssignment contract;
  contract.mesh.digits = {MeshDigit{0, 4, 4}, MeshDigit{0, 1, 4},
                          MeshDigit{1, 1, 6}, MeshDigit{2, 1, 1}};
  // Dimension 0: local 2, held by digit 0 (4), local 3. Dimension 1: held by
  // digit 2 (6) and then local 2.
  TensorAssignment tensor;
  tensor.dims = {{2, 4, 3}, {6, 2}};
  tensor.layout = {DigitPlace{0, 1}, std::nullopt, DigitPlace{1, 0},
                   std::nullopt};
  tensor.localOrder = getNaturalLocalOrder(tensor.dims, tensor.layout);
  contract.inputs.push_back(tensor);

  TermAssignment refined = refineToPrimeMesh(contract);
  ASSERT_EQ(refined.mesh.digits.size(), 7u);
  auto digit = [&](size_t index) {
    const MeshDigit &meshDigit = refined.mesh.digits[index];
    return std::array<int64_t, 3>{(int64_t)meshDigit.axis, meshDigit.stride,
                                  meshDigit.extent};
  };
  using Digit = std::array<int64_t, 3>;
  EXPECT_EQ(digit(0), (Digit{0, 8, 2}));
  EXPECT_EQ(digit(1), (Digit{0, 4, 2}));
  EXPECT_EQ(digit(2), (Digit{0, 2, 2}));
  EXPECT_EQ(digit(3), (Digit{0, 1, 2}));
  EXPECT_EQ(digit(4), (Digit{1, 3, 2}));
  EXPECT_EQ(digit(5), (Digit{1, 1, 3}));
  EXPECT_EQ(digit(6), (Digit{2, 1, 1}));

  const TensorAssignment &result = refined.inputs.front();
  EXPECT_EQ(result.dims,
            (SmallVector<SmallVector<int64_t>>{{2, 2, 2, 3}, {2, 3, 2}}));
  ASSERT_EQ(result.layout.size(), 7u);
  EXPECT_EQ(result.layout[0], (DigitPlace{0, 1}));
  EXPECT_EQ(result.layout[1], (DigitPlace{0, 2}));
  EXPECT_FALSE(result.layout[2]);
  EXPECT_FALSE(result.layout[3]);
  EXPECT_EQ(result.layout[4], (DigitPlace{1, 0}));
  EXPECT_EQ(result.layout[5], (DigitPlace{1, 1}));
  EXPECT_FALSE(result.layout[6]);
  EXPECT_EQ(result.localOrder,
            getNaturalLocalOrder(result.dims, result.layout));
}

// The units of print_unit_plans.mlir, each a module holding one unit kernel.
constexpr const char *kPrintedUnits[] = {
    R"mlir(
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @fft64_finer_contract(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh4 : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!p0, 2, 1>)
  %f2 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!p1, 2, 1>)
  %l3 = distributed.DeviceLocalAxis 4 : <4>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<4><4, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l5 = distributed.DeviceLocalAxis 2 : <2>
  %f5 = axis.factor %l5 : !distributed.device_local_axis<2><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l6 = distributed.DeviceLocalAxis 32 : <32>
  %f6 = axis.factor %l6 : !distributed.device_local_axis<32><32, 1>
  %s6 = axis.product (%f6 : !axis.axis_factor<!distributed.device_local_axis<32>, 32, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3, 4]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[5, 6]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<4>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<32>) {
  ^bb0(%arg: tensor<64xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [64] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3, 4]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[5, 6]] : unreduced_axes = []>]>} : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<64xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
)mlir",
    R"mlir(
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @fft2d_held_batch_and_input(%x: tensor<1x1xcomplex<f32>>) -> tensor<1x1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh4 : !p0, !p1
  %f0 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!p1, 2, 1>, %f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f3 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s2 = axis.product (%f3 : !axis.axis_factor<!p0, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l5 = distributed.DeviceLocalAxis 2 : <2>
  %f5 = axis.factor %l5 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f5 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l6 = distributed.DeviceLocalAxis 4 : <4>
  %f6 = axis.factor %l6 : !distributed.device_local_axis<4><4, 1>
  %s5 = axis.product (%f6 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1x1xcomplex<f32>>
}
)mlir",
    R"mlir(
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @fft2d_held_output(%x: tensor<1x1xcomplex<f32>>) -> tensor<1x1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh4 : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 4 : <4>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<4><4, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l3 = distributed.DeviceLocalAxis 2 : <2>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f5 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %f6 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!p0, 2, 1>, %f6 : !axis.axis_factor<!p1, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1x1xcomplex<f32>>
}
)mlir",
    R"mlir(
!p0 = !distributed.physical_comm_axis<4, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0]
func.func @fft64_finer_contract(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh = distributed.GetPhysicalMeshAxes @mesh4 : !p0
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f1 = axis.factor %mesh : !distributed.physical_comm_axis<4, 1><2, 2>
  %s1 = axis.product (%f1 : !axis.axis_factor<!p0, 2, 2>)
  %f2 = axis.factor %mesh : !distributed.physical_comm_axis<4, 1><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!p0, 2, 1>)
  %l3 = distributed.DeviceLocalAxis 4 : <4>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<4><4, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l5 = distributed.DeviceLocalAxis 2 : <2>
  %f5 = axis.factor %l5 : !distributed.device_local_axis<2><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l6 = distributed.DeviceLocalAxis 32 : <32>
  %f6 = axis.factor %l6 : !distributed.device_local_axis<32><32, 1>
  %s6 = axis.product (%f6 : !axis.axis_factor<!distributed.device_local_axis<32>, 32, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3, 4]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[5, 6]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<4>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<32>) {
  ^bb0(%arg: tensor<64xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [64] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3, 4]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[5, 6]] : unreduced_axes = []>]>} : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<64xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
)mlir",
    R"mlir(
!p0 = !distributed.physical_comm_axis<4, 4>
!p1 = !distributed.physical_comm_axis<4, 1>
distributed.PhysicalMesh @mesh16 device_target "cpu" axes [!p0, !p1]
func.func @fft64_extent4_digits(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh16 : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 4 : <4>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<4><4, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<4, 4><4, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!p0, 4, 1>)
  %f2 = axis.factor %mesh#1 : !distributed.physical_comm_axis<4, 1><4, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!p1, 4, 1>)
  %l3 = distributed.DeviceLocalAxis 4 : <4>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<4><4, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %l4 = distributed.DeviceLocalAxis 4 : <4>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<4><4, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[3, 4, 2]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<4>, %s2 : !axis.factor_group<4>, %s3 : !axis.factor_group<4>, %s4 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<64xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [64] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[3, 4, 2]] : unreduced_axes = []>]>} : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<64xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
)mlir"};

// Every term of each unit's plan, bound by assignmentToIR in a new kernel and
// read back by assignmentFromIR, is the plan's assignment: each digit gets its
// own factor (adjacent local digits stay apart) and every mesh digit its slot
// (the reading's mesh keeps unheld digits).
TEST(UnitPlanRoundTripTest, PlanTermsReadBackFromTheirSlots) {
  MLIRContext context;
  context.loadDialect<DistributedDialect, axis::AxisDialect,
                      stablehlo::StablehloDialect, func::FuncDialect>();
  for (const char *source : kPrintedUnits) {
    OwningOpRef<ModuleOp> module =
        parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(module);
    DistributedKernelOp unit;
    module->walk([&](DistributedKernelOp kernel) { unit = kernel; });
    ASSERT_TRUE(unit);
    FailureOr<KernelReading> unitReading = meshFromKernel(unit);
    ASSERT_TRUE(succeeded(unitReading));
    Operation *fft = &unit.getBody().front().front();
    FailureOr<TermAssignment> contract = assignmentFromIR(fft, *unitReading);
    ASSERT_TRUE(succeeded(contract));
    FailureOr<MaterializedPlan> plan = choosePlan(fft, *contract);
    ASSERT_TRUE(succeeded(plan));

    PhysicalMeshOp mesh = getAssignmentMesh(fft, *contract);
    OpBuilder builder(unit);
    Location loc = unit.getLoc();
    GetPhysicalMeshAxesOp meshAxes =
        buildGetPhysicalMeshAxes(builder, loc, mesh);
    for (auto [index, assignment] : llvm::enumerate(plan->plan.assignments)) {
      AssignmentSlots bound =
          assignmentToIR(builder, loc, meshAxes->getResults(), assignment);
      // Global types from the digits; the kernel's operands and results
      // divide them by every factor, which leaves extent 1 everywhere.
      auto globalTypes = [&](ArrayRef<TensorAssignment> tensors) {
        return llvm::map_to_vector(tensors, [&](const TensorAssignment &t) {
          SmallVector<int64_t> shape;
          for (ArrayRef<int64_t> digits : t.dims)
            shape.push_back(getDimensionSize(digits));
          return (Type)RankedTensorType::get(shape, builder.getF32Type());
        });
      };
      auto unitTypes = [](ArrayRef<Type> types) {
        return llvm::map_to_vector(types, [](Type type) {
          auto ranked = cast<RankedTensorType>(type);
          return (Type)ranked.clone(SmallVector<int64_t>(ranked.getRank(), 1));
        });
      };
      SmallVector<Type> inputTypes = globalTypes(assignment.inputs);
      SmallVector<Type> outputTypes = globalTypes(assignment.outputs);
      SmallVector<Value> operands;
      for (Type type : unitTypes(inputTypes))
        operands.push_back(builder.create<stablehlo::ConstantOp>(
            loc,
            DenseElementsAttr::get(
                cast<ShapedType>(type),
                builder.getZeroAttr(cast<ShapedType>(type).getElementType()))));
      auto kernel = builder.create<DistributedKernelOp>(
          loc, TypeRange(unitTypes(outputTypes)), ValueRange(operands),
          ValueRange(bound.slots), bound.inputs, bound.outputs);
      Block *body =
          builder.createBlock(&kernel.getBody(), {}, inputTypes,
                              SmallVector<Location>(inputTypes.size(), loc));
      OpBuilder bodyBuilder = OpBuilder::atBlockBegin(body);
      auto bodyOp = bodyBuilder.create<UnrealizedConversionCastOp>(
          loc, TypeRange(outputTypes), body->getArguments());
      bodyOp->setAttr("distributed.argument_shardings", bound.inputs);
      bodyOp->setAttr("distributed.output_shardings", bound.outputs);
      bodyBuilder.create<DistributedYieldOp>(loc, TypeRange{},
                                             bodyOp.getResults());
      builder.setInsertionPointAfter(kernel);
      ASSERT_TRUE(succeeded(verify(kernel))) << "term " << index;

      FailureOr<KernelReading> reading = meshFromKernel(kernel);
      ASSERT_TRUE(succeeded(reading));
      FailureOr<TermAssignment> readBack = assignmentFromIR(bodyOp, *reading);
      ASSERT_TRUE(succeeded(readBack));
      EXPECT_EQ(readBack->mesh.symbol, assignment.mesh.symbol);
      EXPECT_EQ(mlir::debugString(printTermAssignment(&context, *readBack)),
                mlir::debugString(printTermAssignment(&context, assignment)))
          << "term " << index << " (" << plan->plan.kinds[index] << ")";
    }
  }
}

} // namespace
} // namespace mlir::enzyme::distributed
