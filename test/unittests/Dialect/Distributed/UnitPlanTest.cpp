// Unit tests for a derivation unit's contract string: the contract a unit's
// bound slots give its fft, read as a string on the key's axes once the
// description is refined to the contract's digits. Expectations follow the
// rule by hand: one piece per key axis, a class per holding mesh digit, local
// otherwise, and an overlap between the classes of distinct mesh digits.

#include "src/enzyme_ad/jax/Dialect/Distributed/UnitPlan.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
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

} // namespace
} // namespace mlir::enzyme::distributed
