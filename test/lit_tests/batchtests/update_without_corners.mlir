// RUN: enzymexlamlir-opt %s --enzyme-batch --canonicalize | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-batch --symbol-dce --canonicalize --enzyme-hlo-generate-td="patterns=lower_updatewithoutcorners" --transform-interpreter --enzyme-hlo-remove-transform --inline --canonicalize --arith-raise | stablehlo-translate - --interpret

module {
  func.func private @update_without_corners(%operand: tensor<6x8xf32>, %update: tensor<6x8xf32>) -> tensor<6x8xf32> {
    %res = "enzymexla.update_without_corners"(%operand, %update) <{
      dimensionX = 0 : i64, x1 = 1 : i64, x2 = 5 : i64,
      dimensionY = 1 : i64, y1 = 2 : i64, y2 = 6 : i64
    }> : (tensor<6x8xf32>, tensor<6x8xf32>) -> tensor<6x8xf32>
    return %res : tensor<6x8xf32>
  }

  func.func private @update_without_corners_3d(%operand: tensor<5x6x8xf32>, %update: tensor<5x6x8xf32>) -> tensor<5x6x8xf32> {
    %res = "enzymexla.update_without_corners"(%operand, %update) <{
      dimensionX = 1 : i64, x1 = 1 : i64, x2 = 5 : i64,
      dimensionY = 2 : i64, y1 = 2 : i64, y2 = 6 : i64
    }> : (tensor<5x6x8xf32>, tensor<5x6x8xf32>) -> tensor<5x6x8xf32>
    return %res : tensor<5x6x8xf32>
  }

  func.func private @update_without_corners_dynamic(%operand: tensor<?x6x8xf32>, %update: tensor<?x6x8xf32>) -> tensor<?x6x8xf32> {
    %res = "enzymexla.update_without_corners"(%operand, %update) <{
      dimensionX = 1 : i64, x1 = 1 : i64, x2 = 5 : i64,
      dimensionY = 2 : i64, y1 = 2 : i64, y2 = 6 : i64
    }> : (tensor<?x6x8xf32>, tensor<?x6x8xf32>) -> tensor<?x6x8xf32>
    return %res : tensor<?x6x8xf32>
  }

  func.func private @batch_1d_caller(%operand: tensor<4x6x8xf32>, %update: tensor<4x6x8xf32>) -> tensor<4x6x8xf32> {
    %res = enzyme.batch @update_without_corners(%operand, %update) <{batch_shape = array<i64: 4>}> : (tensor<4x6x8xf32>, tensor<4x6x8xf32>) -> tensor<4x6x8xf32>
    return %res : tensor<4x6x8xf32>
  }

  func.func private @batch_2d_nonzero_dim_caller(%operand: tensor<2x3x5x6x8xf32>, %update: tensor<2x3x5x6x8xf32>) -> tensor<2x3x5x6x8xf32> {
    %res = enzyme.batch @update_without_corners_3d(%operand, %update) <{batch_shape = array<i64: 2, 3>}> : (tensor<2x3x5x6x8xf32>, tensor<2x3x5x6x8xf32>) -> tensor<2x3x5x6x8xf32>
    return %res : tensor<2x3x5x6x8xf32>
  }

  func.func private @batch_dynamic_caller(%operand: tensor<4x?x6x8xf32>, %update: tensor<4x?x6x8xf32>) -> tensor<4x?x6x8xf32> {
    %res = enzyme.batch @update_without_corners_dynamic(%operand, %update) <{batch_shape = array<i64: 4>}> : (tensor<4x?x6x8xf32>, tensor<4x?x6x8xf32>) -> tensor<4x?x6x8xf32>
    return %res : tensor<4x?x6x8xf32>
  }

  // Numerical verification helpers for stablehlo-translate --interpret.
  func.func private @update_without_corners_f64(%operand: tensor<4x4xf64>, %update: tensor<4x4xf64>) -> tensor<4x4xf64> {
    %res = "enzymexla.update_without_corners"(%operand, %update) <{
      dimensionX = 0 : i64, x1 = 1 : i64, x2 = 3 : i64,
      dimensionY = 1 : i64, y1 = 1 : i64, y2 = 3 : i64
    }> : (tensor<4x4xf64>, tensor<4x4xf64>) -> tensor<4x4xf64>
    return %res : tensor<4x4xf64>
  }

  func.func private @stack4x4(%first: tensor<4x4xf64>, %second: tensor<4x4xf64>) -> tensor<2x4x4xf64> {
    %first3d = stablehlo.reshape %first : (tensor<4x4xf64>) -> tensor<1x4x4xf64>
    %second3d = stablehlo.reshape %second : (tensor<4x4xf64>) -> tensor<1x4x4xf64>
    %stacked = stablehlo.concatenate %first3d, %second3d, dim = 0 : (tensor<1x4x4xf64>, tensor<1x4x4xf64>) -> tensor<2x4x4xf64>
    return %stacked : tensor<2x4x4xf64>
  }

  func.func @main() {
    %operand_a = stablehlo.constant dense<[
      [1.0, 2.0, 3.0, 4.0],
      [5.0, 6.0, 7.0, 8.0],
      [9.0, 10.0, 11.0, 12.0],
      [13.0, 14.0, 15.0, 16.0]
    ]> : tensor<4x4xf64>
    %update_a = stablehlo.constant dense<[
      [-1.5, -2.5, -3.5, -4.5],
      [-5.5, -6.5, -7.5, -8.5],
      [-9.5, -10.5, -11.5, -12.5],
      [-13.5, -14.5, -15.5, -16.5]
    ]> : tensor<4x4xf64>
    %operand_b = stablehlo.constant dense<[
      [0.3, -0.7, 1.1, -0.2],
      [0.5, 0.9, -0.4, 0.8],
      [-0.6, 0.2, 0.4, -0.9],
      [1.2, -0.3, 0.7, -0.5]
    ]> : tensor<4x4xf64>
    %update_b = stablehlo.constant dense<[
      [-0.4, 0.6, -0.8, 0.2],
      [0.9, -0.1, 0.3, -0.5],
      [0.7, -0.2, -0.6, 0.4],
      [-0.8, 0.5, -0.3, 1.1]
    ]> : tensor<4x4xf64>

    %batched_operand = func.call @stack4x4(%operand_a, %operand_b) : (tensor<4x4xf64>, tensor<4x4xf64>) -> tensor<2x4x4xf64>
    %batched_update = func.call @stack4x4(%update_a, %update_b) : (tensor<4x4xf64>, tensor<4x4xf64>) -> tensor<2x4x4xf64>
    %batched_res = enzyme.batch @update_without_corners_f64(%batched_operand, %batched_update) <{batch_shape = array<i64: 2>}> : (tensor<2x4x4xf64>, tensor<2x4x4xf64>) -> tensor<2x4x4xf64>
    %unbatched_a = func.call @update_without_corners_f64(%operand_a, %update_a) : (tensor<4x4xf64>, tensor<4x4xf64>) -> tensor<4x4xf64>
    %unbatched_b = func.call @update_without_corners_f64(%operand_b, %update_b) : (tensor<4x4xf64>, tensor<4x4xf64>) -> tensor<4x4xf64>
    %batched_ref = func.call @stack4x4(%unbatched_a, %unbatched_b) : (tensor<4x4xf64>, tensor<4x4xf64>) -> tensor<2x4x4xf64>
    check.expect_almost_eq %batched_res, %batched_ref : tensor<2x4x4xf64>

    return
  }
}

// CHECK-LABEL: func.func private @batched_update_without_corners(
// CHECK-SAME: %[[OPERAND:.+]]: tensor<4x6x8xf32>, %[[UPDATE:.+]]: tensor<4x6x8xf32>) -> tensor<4x6x8xf32>
// CHECK: %[[RES:.+]] = "enzymexla.update_without_corners"(%[[OPERAND]], %[[UPDATE]]) <{dimensionX = 1 : i64, dimensionY = 2 : i64, x1 = 1 : i64, x2 = 5 : i64, y1 = 2 : i64, y2 = 6 : i64}> : (tensor<4x6x8xf32>, tensor<4x6x8xf32>) -> tensor<4x6x8xf32>
// CHECK: return %[[RES]] : tensor<4x6x8xf32>

// CHECK-LABEL: func.func private @batched_update_without_corners_3d(
// CHECK-SAME: %[[OPERAND:.+]]: tensor<2x3x5x6x8xf32>, %[[UPDATE:.+]]: tensor<2x3x5x6x8xf32>) -> tensor<2x3x5x6x8xf32>
// CHECK: %[[RES:.+]] = "enzymexla.update_without_corners"(%[[OPERAND]], %[[UPDATE]]) <{dimensionX = 3 : i64, dimensionY = 4 : i64, x1 = 1 : i64, x2 = 5 : i64, y1 = 2 : i64, y2 = 6 : i64}> : (tensor<2x3x5x6x8xf32>, tensor<2x3x5x6x8xf32>) -> tensor<2x3x5x6x8xf32>
// CHECK: return %[[RES]] : tensor<2x3x5x6x8xf32>

// CHECK-LABEL: func.func private @batched_update_without_corners_dynamic(
// CHECK-SAME: %[[OPERAND:.+]]: tensor<4x?x6x8xf32>, %[[UPDATE:.+]]: tensor<4x?x6x8xf32>) -> tensor<4x?x6x8xf32>
// CHECK: %[[RES:.+]] = "enzymexla.update_without_corners"(%[[OPERAND]], %[[UPDATE]]) <{dimensionX = 2 : i64, dimensionY = 3 : i64, x1 = 1 : i64, x2 = 5 : i64, y1 = 2 : i64, y2 = 6 : i64}> : (tensor<4x?x6x8xf32>, tensor<4x?x6x8xf32>) -> tensor<4x?x6x8xf32>
// CHECK: return %[[RES]] : tensor<4x?x6x8xf32>
