// RUN: enzymexlamlir-opt %s --enzyme --canonicalize --remove-unnecessary-enzyme-ops --inline --canonicalize | FileCheck %s
// RUN: enzymexlamlir-opt %s --symbol-privatize="exclude=main" --symbol-dce --enzyme --canonicalize --remove-unnecessary-enzyme-ops --enzyme-hlo-generate-td="patterns=lower_updatewithoutcorners" --transform-interpreter --enzyme-hlo-remove-transform --inline --canonicalize --arith-raise | stablehlo-translate - --interpret

module {
  func.func private @update_without_corners(%operand: tensor<6x8xf32>, %update: tensor<6x8xf32>) -> tensor<6x8xf32> {
    %res = "enzymexla.update_without_corners"(%operand, %update) <{
      dimensionX = 0 : i64, x1 = 1 : i64, x2 = 5 : i64,
      dimensionY = 1 : i64, y1 = 2 : i64, y2 = 6 : i64
    }> : (tensor<6x8xf32>, tensor<6x8xf32>) -> tensor<6x8xf32>
    return %res : tensor<6x8xf32>
  }

  // CHECK-LABEL: func.func @rev_both(
  // CHECK-SAME: %[[OPERAND:.+]]: tensor<6x8xf32>, %[[UPDATE:.+]]: tensor<6x8xf32>, %[[DRET:.+]]: tensor<6x8xf32>) -> (tensor<6x8xf32>, tensor<6x8xf32>)
  // CHECK-NEXT: %[[ZERO:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<6x8xf32>
  // CHECK-NEXT: %[[GRAD_OPERAND:.+]] = "enzymexla.update_without_corners"(%[[DRET]], %[[ZERO]]) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 1 : i64, x2 = 5 : i64, y1 = 2 : i64, y2 = 6 : i64}> : (tensor<6x8xf32>, tensor<6x8xf32>) -> tensor<6x8xf32>
  // CHECK-NEXT: %[[GRAD_UPDATE:.+]] = "enzymexla.update_without_corners"(%[[ZERO]], %[[DRET]]) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 1 : i64, x2 = 5 : i64, y1 = 2 : i64, y2 = 6 : i64}> : (tensor<6x8xf32>, tensor<6x8xf32>) -> tensor<6x8xf32>
  // CHECK-NEXT: return %[[GRAD_OPERAND]], %[[GRAD_UPDATE]] : tensor<6x8xf32>, tensor<6x8xf32>
  func.func @rev_both(%operand: tensor<6x8xf32>, %update: tensor<6x8xf32>, %dret: tensor<6x8xf32>) -> (tensor<6x8xf32>, tensor<6x8xf32>) {
    %res:2 = enzyme.autodiff @update_without_corners(%operand, %update, %dret) <{
      activity = [#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_active>],
      ret_activity = [#enzyme.activity<enzyme_activenoneed>]
    }> : (tensor<6x8xf32>, tensor<6x8xf32>, tensor<6x8xf32>) -> (tensor<6x8xf32>, tensor<6x8xf32>)
    return %res#0, %res#1 : tensor<6x8xf32>, tensor<6x8xf32>
  }

  // Only the active update operand receives an adjoint op.
  // CHECK-LABEL: func.func @rev_const_operand(
  // CHECK-SAME: %[[OPERAND:.+]]: tensor<6x8xf32>, %[[UPDATE:.+]]: tensor<6x8xf32>, %[[DRET:.+]]: tensor<6x8xf32>) -> tensor<6x8xf32>
  // CHECK-NEXT: %[[ZERO:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<6x8xf32>
  // CHECK-NEXT: %[[GRAD_UPDATE:.+]] = "enzymexla.update_without_corners"(%[[ZERO]], %[[DRET]]) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 1 : i64, x2 = 5 : i64, y1 = 2 : i64, y2 = 6 : i64}> : (tensor<6x8xf32>, tensor<6x8xf32>) -> tensor<6x8xf32>
  // CHECK-NEXT: return %[[GRAD_UPDATE]] : tensor<6x8xf32>
  func.func @rev_const_operand(%operand: tensor<6x8xf32>, %update: tensor<6x8xf32>, %dret: tensor<6x8xf32>) -> tensor<6x8xf32> {
    %res = enzyme.autodiff @update_without_corners(%operand, %update, %dret) <{
      activity = [#enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_active>],
      ret_activity = [#enzyme.activity<enzyme_activenoneed>]
    }> : (tensor<6x8xf32>, tensor<6x8xf32>, tensor<6x8xf32>) -> tensor<6x8xf32>
    return %res : tensor<6x8xf32>
  }

  // Only the active operand receives an adjoint op.
  // CHECK-LABEL: func.func @rev_const_update(
  // CHECK-SAME: %[[OPERAND:.+]]: tensor<6x8xf32>, %[[UPDATE:.+]]: tensor<6x8xf32>, %[[DRET:.+]]: tensor<6x8xf32>) -> tensor<6x8xf32>
  // CHECK-NEXT: %[[ZERO:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<6x8xf32>
  // CHECK-NEXT: %[[GRAD_OPERAND:.+]] = "enzymexla.update_without_corners"(%[[DRET]], %[[ZERO]]) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 1 : i64, x2 = 5 : i64, y1 = 2 : i64, y2 = 6 : i64}> : (tensor<6x8xf32>, tensor<6x8xf32>) -> tensor<6x8xf32>
  // CHECK-NEXT: return %[[GRAD_OPERAND]] : tensor<6x8xf32>
  func.func @rev_const_update(%operand: tensor<6x8xf32>, %update: tensor<6x8xf32>, %dret: tensor<6x8xf32>) -> tensor<6x8xf32> {
    %res = enzyme.autodiff @update_without_corners(%operand, %update, %dret) <{
      activity = [#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_const>],
      ret_activity = [#enzyme.activity<enzyme_activenoneed>]
    }> : (tensor<6x8xf32>, tensor<6x8xf32>, tensor<6x8xf32>) -> tensor<6x8xf32>
    return %res : tensor<6x8xf32>
  }

  // No zero constant is materialized when both operands are active.
  // CHECK-LABEL: func.func @fwd_both(
  // CHECK-SAME: %[[OPERAND:.+]]: tensor<6x8xf32>, %[[DOPERAND:.+]]: tensor<6x8xf32>, %[[UPDATE:.+]]: tensor<6x8xf32>, %[[DUPDATE:.+]]: tensor<6x8xf32>) -> (tensor<6x8xf32>, tensor<6x8xf32>)
  // CHECK-NEXT: %[[TANGENT:.+]] = "enzymexla.update_without_corners"(%[[DOPERAND]], %[[DUPDATE]]) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 1 : i64, x2 = 5 : i64, y1 = 2 : i64, y2 = 6 : i64}> : (tensor<6x8xf32>, tensor<6x8xf32>) -> tensor<6x8xf32>
  // CHECK-NEXT: %[[PRIMAL:.+]] = "enzymexla.update_without_corners"(%[[OPERAND]], %[[UPDATE]]) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 1 : i64, x2 = 5 : i64, y1 = 2 : i64, y2 = 6 : i64}> : (tensor<6x8xf32>, tensor<6x8xf32>) -> tensor<6x8xf32>
  // CHECK-NEXT: return %[[PRIMAL]], %[[TANGENT]] : tensor<6x8xf32>, tensor<6x8xf32>
  func.func @fwd_both(%operand: tensor<6x8xf32>, %doperand: tensor<6x8xf32>, %update: tensor<6x8xf32>, %dupdate: tensor<6x8xf32>) -> (tensor<6x8xf32>, tensor<6x8xf32>) {
    %res:2 = enzyme.fwddiff @update_without_corners(%operand, %doperand, %update, %dupdate) <{
      activity = [#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_dup>],
      ret_activity = [#enzyme.activity<enzyme_dup>]
    }> : (tensor<6x8xf32>, tensor<6x8xf32>, tensor<6x8xf32>, tensor<6x8xf32>) -> (tensor<6x8xf32>, tensor<6x8xf32>)
    return %res#0, %res#1 : tensor<6x8xf32>, tensor<6x8xf32>
  }

  // CHECK-LABEL: func.func @fwd_const_operand(
  // CHECK-SAME: %[[OPERAND:.+]]: tensor<6x8xf32>, %[[UPDATE:.+]]: tensor<6x8xf32>, %[[DUPDATE:.+]]: tensor<6x8xf32>) -> (tensor<6x8xf32>, tensor<6x8xf32>)
  // CHECK-NEXT: %[[ZERO:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<6x8xf32>
  // CHECK-NEXT: %[[TANGENT:.+]] = "enzymexla.update_without_corners"(%[[ZERO]], %[[DUPDATE]]) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 1 : i64, x2 = 5 : i64, y1 = 2 : i64, y2 = 6 : i64}> : (tensor<6x8xf32>, tensor<6x8xf32>) -> tensor<6x8xf32>
  // CHECK-NEXT: %[[PRIMAL:.+]] = "enzymexla.update_without_corners"(%[[OPERAND]], %[[UPDATE]]) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 1 : i64, x2 = 5 : i64, y1 = 2 : i64, y2 = 6 : i64}> : (tensor<6x8xf32>, tensor<6x8xf32>) -> tensor<6x8xf32>
  // CHECK-NEXT: return %[[PRIMAL]], %[[TANGENT]] : tensor<6x8xf32>, tensor<6x8xf32>
  func.func @fwd_const_operand(%operand: tensor<6x8xf32>, %update: tensor<6x8xf32>, %dupdate: tensor<6x8xf32>) -> (tensor<6x8xf32>, tensor<6x8xf32>) {
    %res:2 = enzyme.fwddiff @update_without_corners(%operand, %update, %dupdate) <{
      activity = [#enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_dup>],
      ret_activity = [#enzyme.activity<enzyme_dup>]
    }> : (tensor<6x8xf32>, tensor<6x8xf32>, tensor<6x8xf32>) -> (tensor<6x8xf32>, tensor<6x8xf32>)
    return %res#0, %res#1 : tensor<6x8xf32>, tensor<6x8xf32>
  }

  // CHECK-LABEL: func.func @fwd_const_update(
  // CHECK-SAME: %[[OPERAND:.+]]: tensor<6x8xf32>, %[[DOPERAND:.+]]: tensor<6x8xf32>, %[[UPDATE:.+]]: tensor<6x8xf32>) -> (tensor<6x8xf32>, tensor<6x8xf32>)
  // CHECK-NEXT: %[[ZERO:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<6x8xf32>
  // CHECK-NEXT: %[[TANGENT:.+]] = "enzymexla.update_without_corners"(%[[DOPERAND]], %[[ZERO]]) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 1 : i64, x2 = 5 : i64, y1 = 2 : i64, y2 = 6 : i64}> : (tensor<6x8xf32>, tensor<6x8xf32>) -> tensor<6x8xf32>
  // CHECK-NEXT: %[[PRIMAL:.+]] = "enzymexla.update_without_corners"(%[[OPERAND]], %[[UPDATE]]) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 1 : i64, x2 = 5 : i64, y1 = 2 : i64, y2 = 6 : i64}> : (tensor<6x8xf32>, tensor<6x8xf32>) -> tensor<6x8xf32>
  // CHECK-NEXT: return %[[PRIMAL]], %[[TANGENT]] : tensor<6x8xf32>, tensor<6x8xf32>
  func.func @fwd_const_update(%operand: tensor<6x8xf32>, %doperand: tensor<6x8xf32>, %update: tensor<6x8xf32>) -> (tensor<6x8xf32>, tensor<6x8xf32>) {
    %res:2 = enzyme.fwddiff @update_without_corners(%operand, %doperand, %update) <{
      activity = [#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_const>],
      ret_activity = [#enzyme.activity<enzyme_dup>]
    }> : (tensor<6x8xf32>, tensor<6x8xf32>, tensor<6x8xf32>) -> (tensor<6x8xf32>, tensor<6x8xf32>)
    return %res#0, %res#1 : tensor<6x8xf32>, tensor<6x8xf32>
  }

  // Constant inputs emit no tangent op.
  // CHECK-LABEL: func.func @fwd_const_both(
  // CHECK-SAME: %[[OPERAND:.+]]: tensor<6x8xf32>, %[[UPDATE:.+]]: tensor<6x8xf32>) -> (tensor<6x8xf32>, tensor<6x8xf32>)
  // CHECK-NEXT: %[[ZERO:.+]] = arith.constant dense<0.000000e+00> : tensor<6x8xf32>
  // CHECK-NEXT: %[[PRIMAL:.+]] = "enzymexla.update_without_corners"(%[[OPERAND]], %[[UPDATE]]) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 1 : i64, x2 = 5 : i64, y1 = 2 : i64, y2 = 6 : i64}> : (tensor<6x8xf32>, tensor<6x8xf32>) -> tensor<6x8xf32>
  // CHECK-NEXT: return %[[PRIMAL]], %[[ZERO]] : tensor<6x8xf32>, tensor<6x8xf32>
  func.func @fwd_const_both(%operand: tensor<6x8xf32>, %update: tensor<6x8xf32>) -> (tensor<6x8xf32>, tensor<6x8xf32>) {
    %res:2 = enzyme.fwddiff @update_without_corners(%operand, %update) <{
      activity = [#enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_const>],
      ret_activity = [#enzyme.activity<enzyme_dup>]
    }> : (tensor<6x8xf32>, tensor<6x8xf32>) -> (tensor<6x8xf32>, tensor<6x8xf32>)
    return %res#0, %res#1 : tensor<6x8xf32>, tensor<6x8xf32>
  }

  // Numerical verification on an asymmetric 3x4 corner mask:
  // x in {0, 2}, y in {0, 2, 3} select from operand; all other cells select from update.
  func.func private @update_without_corners_f64(%operand: tensor<3x4xf64>, %update: tensor<3x4xf64>) -> tensor<3x4xf64> {
    %res = "enzymexla.update_without_corners"(%operand, %update) <{
      dimensionX = 0 : i64, x1 = 1 : i64, x2 = 2 : i64,
      dimensionY = 1 : i64, y1 = 1 : i64, y2 = 2 : i64
    }> : (tensor<3x4xf64>, tensor<3x4xf64>) -> tensor<3x4xf64>
    return %res : tensor<3x4xf64>
  }

  func.func @main() {
    %operand = stablehlo.constant dense<[
      [10.0, 20.0, 30.0, 40.0],
      [50.0, 60.0, 70.0, 80.0],
      [90.0, 100.0, 110.0, 120.0]
    ]> : tensor<3x4xf64>
    %update = stablehlo.constant dense<[
      [-1.0, -2.0, -3.0, -4.0],
      [-5.0, -6.0, -7.0, -8.0],
      [-9.0, -10.0, -11.0, -12.0]
    ]> : tensor<3x4xf64>
    %doperand = stablehlo.constant dense<[
      [1.0, 2.0, 3.0, 4.0],
      [5.0, 6.0, 7.0, 8.0],
      [9.0, 10.0, 11.0, 12.0]
    ]> : tensor<3x4xf64>
    %dupdate = stablehlo.constant dense<[
      [101.0, 102.0, 103.0, 104.0],
      [105.0, 106.0, 107.0, 108.0],
      [109.0, 110.0, 111.0, 112.0]
    ]> : tensor<3x4xf64>
    %dret = stablehlo.constant dense<[
      [1.0, 2.0, 3.0, 4.0],
      [5.0, 6.0, 7.0, 8.0],
      [9.0, 10.0, 11.0, 12.0]
    ]> : tensor<3x4xf64>

    // Forward mode: corners take doperand, non-corners take dupdate.
    %fwd = enzyme.fwddiff @update_without_corners_f64(%operand, %doperand, %update, %dupdate) <{
      activity = [#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_dup>],
      ret_activity = [#enzyme.activity<enzyme_dupnoneed>]
    }> : (tensor<3x4xf64>, tensor<3x4xf64>, tensor<3x4xf64>, tensor<3x4xf64>) -> tensor<3x4xf64>
    check.expect_eq_const %fwd, dense<[
      [1.0, 102.0, 3.0, 4.0],
      [105.0, 106.0, 107.0, 108.0],
      [9.0, 110.0, 11.0, 12.0]
    ]> : tensor<3x4xf64>

    // Partial-activity forward mode zeroes the inactive operand's region.
    %fwd_operand = enzyme.fwddiff @update_without_corners_f64(%operand, %doperand, %update) <{
      activity = [#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_const>],
      ret_activity = [#enzyme.activity<enzyme_dupnoneed>]
    }> : (tensor<3x4xf64>, tensor<3x4xf64>, tensor<3x4xf64>) -> tensor<3x4xf64>
    check.expect_eq_const %fwd_operand, dense<[
      [1.0, 0.0, 3.0, 4.0],
      [0.0, 0.0, 0.0, 0.0],
      [9.0, 0.0, 11.0, 12.0]
    ]> : tensor<3x4xf64>

    %fwd_update = enzyme.fwddiff @update_without_corners_f64(%operand, %update, %dupdate) <{
      activity = [#enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_dup>],
      ret_activity = [#enzyme.activity<enzyme_dupnoneed>]
    }> : (tensor<3x4xf64>, tensor<3x4xf64>, tensor<3x4xf64>) -> tensor<3x4xf64>
    check.expect_eq_const %fwd_update, dense<[
      [0.0, 102.0, 0.0, 0.0],
      [105.0, 106.0, 107.0, 108.0],
      [0.0, 110.0, 0.0, 0.0]
    ]> : tensor<3x4xf64>

    // Reverse mode routes corner adjoints to operand and non-corner adjoints to update.
    %rev:2 = enzyme.autodiff @update_without_corners_f64(%operand, %update, %dret) <{
      activity = [#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_active>],
      ret_activity = [#enzyme.activity<enzyme_activenoneed>]
    }> : (tensor<3x4xf64>, tensor<3x4xf64>, tensor<3x4xf64>) -> (tensor<3x4xf64>, tensor<3x4xf64>)
    check.expect_eq_const %rev#0, dense<[
      [1.0, 0.0, 3.0, 4.0],
      [0.0, 0.0, 0.0, 0.0],
      [9.0, 0.0, 11.0, 12.0]
    ]> : tensor<3x4xf64>
    check.expect_eq_const %rev#1, dense<[
      [0.0, 2.0, 0.0, 0.0],
      [5.0, 6.0, 7.0, 8.0],
      [0.0, 10.0, 0.0, 0.0]
    ]> : tensor<3x4xf64>

    %rev_operand = enzyme.autodiff @update_without_corners_f64(%operand, %update, %dret) <{
      activity = [#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_const>],
      ret_activity = [#enzyme.activity<enzyme_activenoneed>]
    }> : (tensor<3x4xf64>, tensor<3x4xf64>, tensor<3x4xf64>) -> tensor<3x4xf64>
    check.expect_eq_const %rev_operand, dense<[
      [1.0, 0.0, 3.0, 4.0],
      [0.0, 0.0, 0.0, 0.0],
      [9.0, 0.0, 11.0, 12.0]
    ]> : tensor<3x4xf64>

    %rev_update = enzyme.autodiff @update_without_corners_f64(%operand, %update, %dret) <{
      activity = [#enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_active>],
      ret_activity = [#enzyme.activity<enzyme_activenoneed>]
    }> : (tensor<3x4xf64>, tensor<3x4xf64>, tensor<3x4xf64>) -> tensor<3x4xf64>
    check.expect_eq_const %rev_update, dense<[
      [0.0, 2.0, 0.0, 0.0],
      [5.0, 6.0, 7.0, 8.0],
      [0.0, 10.0, 0.0, 0.0]
    ]> : tensor<3x4xf64>

    return
  }
}
