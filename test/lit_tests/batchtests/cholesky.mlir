// RUN: enzymexlamlir-opt %s --enzyme-batch | FileCheck %s

// `stablehlo.cholesky` natively takes leading batch dimensions with no
// attribute changes, batched via `LeadingBatchOpInterface` (preserving
// inherent properties and discardable attributes; see #152).
module {
  func.func private @chol_lower(%A: tensor<2x2xf64>) -> tensor<2x2xf64> {
    %x = stablehlo.cholesky %A, lower = true : tensor<2x2xf64>
    return %x : tensor<2x2xf64>
  }

  func.func private @chol_upper_attr(%A: tensor<3x2x2xf32>) -> tensor<3x2x2xf32> {
    %x = stablehlo.cholesky %A {foo = "bar"} : tensor<3x2x2xf32>
    return %x : tensor<3x2x2xf32>
  }

  func.func @main(%a: tensor<4x2x2xf64>, %b: tensor<2x3x3x2x2xf32>) -> (tensor<4x2x2xf64>, tensor<2x3x3x2x2xf32>) {
    %0 = enzyme.batch @chol_lower(%a) <{batch_shape = array<i64: 4>}> : (tensor<4x2x2xf64>) -> tensor<4x2x2xf64>
    %1 = enzyme.batch @chol_upper_attr(%b) <{batch_shape = array<i64: 2, 3>}> : (tensor<2x3x3x2x2xf32>) -> tensor<2x3x3x2x2xf32>
    return %0, %1 : tensor<4x2x2xf64>, tensor<2x3x3x2x2xf32>
  }
}

// CHECK-LABEL: func.func private @batched_chol_lower(%arg0: tensor<4x2x2xf64>) -> tensor<4x2x2xf64> {
// CHECK-NEXT:    %[[R:.*]] = stablehlo.cholesky %arg0, lower = true : tensor<4x2x2xf64>
// CHECK-NEXT:    return %[[R]] : tensor<4x2x2xf64>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_chol_upper_attr(%arg0: tensor<2x3x3x2x2xf32>) -> tensor<2x3x3x2x2xf32> {
// CHECK-NEXT:    %[[R:.*]] = stablehlo.cholesky %arg0 {foo = "bar"} : tensor<2x3x3x2x2xf32>
// CHECK-NEXT:    return %[[R]] : tensor<2x3x3x2x2xf32>
// CHECK-NEXT:  }
