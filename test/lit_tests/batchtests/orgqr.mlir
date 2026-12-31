// RUN: enzymexlamlir-opt %s --enzyme-batch | FileCheck %s

module {
  func.func private @orgqr_square(%arg0: tensor<2x2xf64>, %arg1: tensor<2xf64>) -> tensor<2x2xf64> {
    %out = enzymexla.lapack.orgqr %arg0, %arg1 : (tensor<2x2xf64>, tensor<2xf64>) -> tensor<2x2xf64>
    return %out : tensor<2x2xf64>
  }

  func.func private @orgqr_tall(%arg0: tensor<6x4xf32>, %arg1: tensor<4xf32>) -> tensor<6x4xf32> {
    %out = enzymexla.lapack.orgqr %arg0, %arg1 : (tensor<6x4xf32>, tensor<4xf32>) -> tensor<6x4xf32>
    return %out : tensor<6x4xf32>
  }

  func.func private @orgqr_already_batched(%arg0: tensor<3x6x4xf64>, %arg1: tensor<3x4xf64>) -> tensor<3x6x4xf64> {
    %out = enzymexla.lapack.orgqr %arg0, %arg1 : (tensor<3x6x4xf64>, tensor<3x4xf64>) -> tensor<3x6x4xf64>
    return %out : tensor<3x6x4xf64>
  }

  func.func private @orgqr_complex(%arg0: tensor<2x2xcomplex<f64>>, %arg1: tensor<2xcomplex<f64>>) -> tensor<2x2xcomplex<f64>> {
    %out = enzymexla.lapack.orgqr %arg0, %arg1 : (tensor<2x2xcomplex<f64>>, tensor<2xcomplex<f64>>) -> tensor<2x2xcomplex<f64>>
    return %out : tensor<2x2xcomplex<f64>>
  }

  func.func private @orgqr_dynamic(%arg0: tensor<?x?xf64>, %arg1: tensor<?xf64>) -> tensor<?x?xf64> {
    %out = enzymexla.lapack.orgqr %arg0, %arg1 : (tensor<?x?xf64>, tensor<?xf64>) -> tensor<?x?xf64>
    return %out : tensor<?x?xf64>
  }

  func.func private @orgqr_attr(%arg0: tensor<2x2xf64>, %arg1: tensor<2xf64>) -> tensor<2x2xf64> {
    %out = enzymexla.lapack.orgqr %arg0, %arg1 {foo = "bar"} : (tensor<2x2xf64>, tensor<2xf64>) -> tensor<2x2xf64>
    return %out : tensor<2x2xf64>
  }

  func.func @main(
      %arg0: tensor<4x2x2xf64>,
      %arg1: tensor<4x2xf64>,
      %arg2: tensor<2x3x6x4xf32>,
      %arg3: tensor<2x3x4xf32>,
      %arg4: tensor<5x3x6x4xf64>,
      %arg5: tensor<5x3x4xf64>,
      %arg6: tensor<4x2x2xcomplex<f64>>,
      %arg7: tensor<4x2xcomplex<f64>>,
      %arg8: tensor<4x?x?xf64>,
      %arg9: tensor<4x?xf64>,
      %arg10: tensor<2x2xf64>,
      %arg11: tensor<2xf64>,
      %arg12: tensor<0x2x2xf64>,
      %arg13: tensor<0x2xf64>,
      %arg14: tensor<4x2x2xf64>,
      %arg15: tensor<4x2xf64>) -> (
      tensor<4x2x2xf64>,
      tensor<2x3x6x4xf32>,
      tensor<5x3x6x4xf64>,
      tensor<4x2x2xcomplex<f64>>,
      tensor<4x?x?xf64>,
      tensor<2x2xf64>,
      tensor<0x2x2xf64>,
      tensor<4x2x2xf64>) {
    %0 = enzyme.batch @orgqr_square(%arg0, %arg1) <{batch_shape = array<i64: 4>}> : (tensor<4x2x2xf64>, tensor<4x2xf64>) -> tensor<4x2x2xf64>
    %1 = enzyme.batch @orgqr_tall(%arg2, %arg3) <{batch_shape = array<i64: 2, 3>}> : (tensor<2x3x6x4xf32>, tensor<2x3x4xf32>) -> tensor<2x3x6x4xf32>
    %2 = enzyme.batch @orgqr_already_batched(%arg4, %arg5) <{batch_shape = array<i64: 5>}> : (tensor<5x3x6x4xf64>, tensor<5x3x4xf64>) -> tensor<5x3x6x4xf64>
    %3 = enzyme.batch @orgqr_complex(%arg6, %arg7) <{batch_shape = array<i64: 4>}> : (tensor<4x2x2xcomplex<f64>>, tensor<4x2xcomplex<f64>>) -> tensor<4x2x2xcomplex<f64>>
    %4 = enzyme.batch @orgqr_dynamic(%arg8, %arg9) <{batch_shape = array<i64: 4>}> : (tensor<4x?x?xf64>, tensor<4x?xf64>) -> tensor<4x?x?xf64>
    %5 = enzyme.batch @orgqr_square(%arg10, %arg11) <{batch_shape = array<i64>}> : (tensor<2x2xf64>, tensor<2xf64>) -> tensor<2x2xf64>
    %6 = enzyme.batch @orgqr_square(%arg12, %arg13) <{batch_shape = array<i64: 0>}> : (tensor<0x2x2xf64>, tensor<0x2xf64>) -> tensor<0x2x2xf64>
    %7 = enzyme.batch @orgqr_attr(%arg14, %arg15) <{batch_shape = array<i64: 4>}> : (tensor<4x2x2xf64>, tensor<4x2xf64>) -> tensor<4x2x2xf64>
    return %0, %1, %2, %3, %4, %5, %6, %7 : tensor<4x2x2xf64>, tensor<2x3x6x4xf32>, tensor<5x3x6x4xf64>, tensor<4x2x2xcomplex<f64>>, tensor<4x?x?xf64>, tensor<2x2xf64>, tensor<0x2x2xf64>, tensor<4x2x2xf64>
  }
}

// CHECK-LABEL: func.func @main(
// CHECK-NEXT:    %[[R0:.*]] = call @batched_orgqr_square(%arg0, %arg1) : (tensor<4x2x2xf64>, tensor<4x2xf64>) -> tensor<4x2x2xf64>
// CHECK-NEXT:    %[[R1:.*]] = call @batched_orgqr_tall(%arg2, %arg3) : (tensor<2x3x6x4xf32>, tensor<2x3x4xf32>) -> tensor<2x3x6x4xf32>
// CHECK-NEXT:    %[[R2:.*]] = call @batched_orgqr_already_batched(%arg4, %arg5) : (tensor<5x3x6x4xf64>, tensor<5x3x4xf64>) -> tensor<5x3x6x4xf64>
// CHECK-NEXT:    %[[R3:.*]] = call @batched_orgqr_complex(%arg6, %arg7) : (tensor<4x2x2xcomplex<f64>>, tensor<4x2xcomplex<f64>>) -> tensor<4x2x2xcomplex<f64>>
// CHECK-NEXT:    %[[R4:.*]] = call @batched_orgqr_dynamic(%arg8, %arg9) : (tensor<4x?x?xf64>, tensor<4x?xf64>) -> tensor<4x?x?xf64>
// CHECK-NEXT:    %[[R5:.*]] = call @batched_orgqr_square_0(%arg10, %arg11) : (tensor<2x2xf64>, tensor<2xf64>) -> tensor<2x2xf64>
// CHECK-NEXT:    %[[R6:.*]] = call @batched_orgqr_square_1(%arg12, %arg13) : (tensor<0x2x2xf64>, tensor<0x2xf64>) -> tensor<0x2x2xf64>
// CHECK-NEXT:    %[[R7:.*]] = call @batched_orgqr_attr(%arg14, %arg15) : (tensor<4x2x2xf64>, tensor<4x2xf64>) -> tensor<4x2x2xf64>
// CHECK-NEXT:    return %[[R0]], %[[R1]], %[[R2]], %[[R3]], %[[R4]], %[[R5]], %[[R6]], %[[R7]] :

// CHECK-LABEL: func.func private @batched_orgqr_square(%arg0: tensor<4x2x2xf64>, %arg1: tensor<4x2xf64>) -> tensor<4x2x2xf64> {
// CHECK-NEXT:    %[[OUT:.*]] = enzymexla.lapack.orgqr %arg0, %arg1 : (tensor<4x2x2xf64>, tensor<4x2xf64>) -> tensor<4x2x2xf64>
// CHECK-NEXT:    return %[[OUT]] : tensor<4x2x2xf64>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_orgqr_tall(%arg0: tensor<2x3x6x4xf32>, %arg1: tensor<2x3x4xf32>) -> tensor<2x3x6x4xf32> {
// CHECK-NEXT:    %[[OUT:.*]] = enzymexla.lapack.orgqr %arg0, %arg1 : (tensor<2x3x6x4xf32>, tensor<2x3x4xf32>) -> tensor<2x3x6x4xf32>
// CHECK-NEXT:    return %[[OUT]] : tensor<2x3x6x4xf32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_orgqr_already_batched(%arg0: tensor<5x3x6x4xf64>, %arg1: tensor<5x3x4xf64>) -> tensor<5x3x6x4xf64> {
// CHECK-NEXT:    %[[OUT:.*]] = enzymexla.lapack.orgqr %arg0, %arg1 : (tensor<5x3x6x4xf64>, tensor<5x3x4xf64>) -> tensor<5x3x6x4xf64>
// CHECK-NEXT:    return %[[OUT]] : tensor<5x3x6x4xf64>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_orgqr_complex(%arg0: tensor<4x2x2xcomplex<f64>>, %arg1: tensor<4x2xcomplex<f64>>) -> tensor<4x2x2xcomplex<f64>> {
// CHECK-NEXT:    %[[OUT:.*]] = enzymexla.lapack.orgqr %arg0, %arg1 : (tensor<4x2x2xcomplex<f64>>, tensor<4x2xcomplex<f64>>) -> tensor<4x2x2xcomplex<f64>>
// CHECK-NEXT:    return %[[OUT]] : tensor<4x2x2xcomplex<f64>>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_orgqr_dynamic(%arg0: tensor<4x?x?xf64>, %arg1: tensor<4x?xf64>) -> tensor<4x?x?xf64> {
// CHECK-NEXT:    %[[OUT:.*]] = enzymexla.lapack.orgqr %arg0, %arg1 : (tensor<4x?x?xf64>, tensor<4x?xf64>) -> tensor<4x?x?xf64>
// CHECK-NEXT:    return %[[OUT]] : tensor<4x?x?xf64>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_orgqr_square_0(%arg0: tensor<2x2xf64>, %arg1: tensor<2xf64>) -> tensor<2x2xf64> {
// CHECK-NEXT:    %[[OUT:.*]] = enzymexla.lapack.orgqr %arg0, %arg1 : (tensor<2x2xf64>, tensor<2xf64>) -> tensor<2x2xf64>
// CHECK-NEXT:    return %[[OUT]] : tensor<2x2xf64>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_orgqr_square_1(%arg0: tensor<0x2x2xf64>, %arg1: tensor<0x2xf64>) -> tensor<0x2x2xf64> {
// CHECK-NEXT:    %[[OUT:.*]] = enzymexla.lapack.orgqr %arg0, %arg1 : (tensor<0x2x2xf64>, tensor<0x2xf64>) -> tensor<0x2x2xf64>
// CHECK-NEXT:    return %[[OUT]] : tensor<0x2x2xf64>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_orgqr_attr(%arg0: tensor<4x2x2xf64>, %arg1: tensor<4x2xf64>) -> tensor<4x2x2xf64> {
// CHECK-NEXT:    %[[OUT:.*]] = enzymexla.lapack.orgqr %arg0, %arg1 {foo = "bar"} : (tensor<4x2x2xf64>, tensor<4x2xf64>) -> tensor<4x2x2xf64>
// CHECK-NEXT:    return %[[OUT]] : tensor<4x2x2xf64>
// CHECK-NEXT:  }
