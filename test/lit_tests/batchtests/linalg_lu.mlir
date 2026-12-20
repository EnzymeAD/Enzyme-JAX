// RUN: enzymexlamlir-opt %s --enzyme-batch --arith-raise --canonicalize | FileCheck %s

module {
  func.func private @lu_only(%A: tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xi32>, tensor<2xi32>, tensor<i32>) {
    %out, %piv, %perm, %info = enzymexla.linalg.lu %A : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xi32>, tensor<2xi32>, tensor<i32>)
    return %out, %piv, %perm, %info : tensor<2x2xf64>, tensor<2xi32>, tensor<2xi32>, tensor<i32>
  }

  func.func @main() -> (tensor<2x2x2xf64>, tensor<2x2xi32>, tensor<2x2xi32>, tensor<2xi32>) {
    %A = stablehlo.constant dense<[[[2.0, 1.0], [4.0, 3.0]], [[1.0, 0.0], [0.0, 1.0]]]> : tensor<2x2x2xf64>
    %out, %piv, %perm, %info = enzyme.batch @lu_only(%A) <{batch_shape = array<i64: 2>}> : (tensor<2x2x2xf64>) -> (tensor<2x2x2xf64>, tensor<2x2xi32>, tensor<2x2xi32>, tensor<2xi32>)
    return %out, %piv, %perm, %info : tensor<2x2x2xf64>, tensor<2x2xi32>, tensor<2x2xi32>, tensor<2xi32>
  }
}

// CHECK-LABEL: func.func private @batched_lu_only(
// CHECK-NEXT:    %{{.*}}:4 = enzymexla.linalg.lu %arg0 : (tensor<2x2x2xf64>) -> (tensor<2x2x2xf64>, tensor<2x2xi32>, tensor<2x2xi32>, tensor<2xi32>)
// CHECK-NEXT:    return
// CHECK-NOT:     stablehlo.dynamic_slice
// CHECK-NOT:     stablehlo.dynamic_update_slice
