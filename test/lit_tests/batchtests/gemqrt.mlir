// RUN: enzymexlamlir-opt %s --enzyme-batch | FileCheck %s

module {
  func.func private @gemqrt_square(%arg0: tensor<2x2xf64>, %arg1: tensor<2x2xf64>, %arg2: tensor<2x2xf64>) -> tensor<2x2xf64> {
    %out = enzymexla.lapack.gemqrt %arg0, %arg1, %arg2 <{side = #enzymexla.side<left>}> : (tensor<2x2xf64>, tensor<2x2xf64>, tensor<2x2xf64>) -> tensor<2x2xf64>
    return %out : tensor<2x2xf64>
  }

  func.func private @gemqrt_tall(%arg0: tensor<6x4xf32>, %arg1: tensor<4x4xf32>, %arg2: tensor<6x4xf32>) -> tensor<6x4xf32> {
    %out = enzymexla.lapack.gemqrt %arg0, %arg1, %arg2 <{side = #enzymexla.side<left>}> : (tensor<6x4xf32>, tensor<4x4xf32>, tensor<6x4xf32>) -> tensor<6x4xf32>
    return %out : tensor<6x4xf32>
  }

  func.func private @gemqrt_already_batched_wide(%arg0: tensor<3x4x4xf64>, %arg1: tensor<3x4x4xf64>, %arg2: tensor<3x4x6xf64>) -> tensor<3x4x6xf64> {
    %out = enzymexla.lapack.gemqrt %arg0, %arg1, %arg2 <{side = #enzymexla.side<left>}> : (tensor<3x4x4xf64>, tensor<3x4x4xf64>, tensor<3x4x6xf64>) -> tensor<3x4x6xf64>
    return %out : tensor<3x4x6xf64>
  }

  func.func private @gemqrt_complex(%arg0: tensor<2x2xcomplex<f64>>, %arg1: tensor<2x2xcomplex<f64>>, %arg2: tensor<2x2xcomplex<f64>>) -> tensor<2x2xcomplex<f64>> {
    %out = enzymexla.lapack.gemqrt %arg0, %arg1, %arg2 <{side = #enzymexla.side<left>}> : (tensor<2x2xcomplex<f64>>, tensor<2x2xcomplex<f64>>, tensor<2x2xcomplex<f64>>) -> tensor<2x2xcomplex<f64>>
    return %out : tensor<2x2xcomplex<f64>>
  }

  func.func private @gemqrt_dynamic(%arg0: tensor<?x?xf64>, %arg1: tensor<?x?xf64>, %arg2: tensor<?x?xf64>) -> tensor<?x?xf64> {
    %out = enzymexla.lapack.gemqrt %arg0, %arg1, %arg2 <{side = #enzymexla.side<left>}> : (tensor<?x?xf64>, tensor<?x?xf64>, tensor<?x?xf64>) -> tensor<?x?xf64>
    return %out : tensor<?x?xf64>
  }

  func.func private @gemqrt_right(%arg0: tensor<4x4xf64>, %arg1: tensor<4x4xf64>, %arg2: tensor<6x4xf64>) -> tensor<6x4xf64> {
    %out = enzymexla.lapack.gemqrt %arg0, %arg1, %arg2 <{side = #enzymexla.side<right>, transpose = #enzymexla.transpose<transpose>}> : (tensor<4x4xf64>, tensor<4x4xf64>, tensor<6x4xf64>) -> tensor<6x4xf64>
    return %out : tensor<6x4xf64>
  }

  func.func private @gemqrt_attr(%arg0: tensor<2x2xf64>, %arg1: tensor<2x2xf64>, %arg2: tensor<2x2xf64>) -> tensor<2x2xf64> {
    %out = enzymexla.lapack.gemqrt %arg0, %arg1, %arg2 <{side = #enzymexla.side<left>}> {foo = "bar"} : (tensor<2x2xf64>, tensor<2x2xf64>, tensor<2x2xf64>) -> tensor<2x2xf64>
    return %out : tensor<2x2xf64>
  }

  func.func @main(
      %arg0: tensor<4x2x2xf64>,
      %arg1: tensor<4x2x2xf64>,
      %arg2: tensor<4x2x2xf64>,
      %arg3: tensor<2x3x6x4xf32>,
      %arg4: tensor<2x3x4x4xf32>,
      %arg5: tensor<2x3x6x4xf32>,
      %arg6: tensor<5x3x4x4xf64>,
      %arg7: tensor<5x3x4x4xf64>,
      %arg8: tensor<5x3x4x6xf64>,
      %arg9: tensor<4x2x2xcomplex<f64>>,
      %arg10: tensor<4x2x2xcomplex<f64>>,
      %arg11: tensor<4x2x2xcomplex<f64>>,
      %arg12: tensor<4x?x?xf64>,
      %arg13: tensor<4x?x?xf64>,
      %arg14: tensor<4x?x?xf64>,
      %arg15: tensor<2x2xf64>,
      %arg16: tensor<2x2xf64>,
      %arg17: tensor<2x2xf64>,
      %arg18: tensor<0x2x2xf64>,
      %arg19: tensor<0x2x2xf64>,
      %arg20: tensor<0x2x2xf64>,
      %arg21: tensor<4x4x4xf64>,
      %arg22: tensor<4x4x4xf64>,
      %arg23: tensor<4x6x4xf64>,
      %arg24: tensor<4x2x2xf64>,
      %arg25: tensor<4x2x2xf64>,
      %arg26: tensor<4x2x2xf64>) -> (
      tensor<4x2x2xf64>,
      tensor<2x3x6x4xf32>,
      tensor<5x3x4x6xf64>,
      tensor<4x2x2xcomplex<f64>>,
      tensor<4x?x?xf64>,
      tensor<2x2xf64>,
      tensor<0x2x2xf64>,
      tensor<4x6x4xf64>,
      tensor<4x2x2xf64>) {
    %0 = enzyme.batch @gemqrt_square(%arg0, %arg1, %arg2) <{batch_shape = array<i64: 4>}> : (tensor<4x2x2xf64>, tensor<4x2x2xf64>, tensor<4x2x2xf64>) -> tensor<4x2x2xf64>
    %1 = enzyme.batch @gemqrt_tall(%arg3, %arg4, %arg5) <{batch_shape = array<i64: 2, 3>}> : (tensor<2x3x6x4xf32>, tensor<2x3x4x4xf32>, tensor<2x3x6x4xf32>) -> tensor<2x3x6x4xf32>
    %2 = enzyme.batch @gemqrt_already_batched_wide(%arg6, %arg7, %arg8) <{batch_shape = array<i64: 5>}> : (tensor<5x3x4x4xf64>, tensor<5x3x4x4xf64>, tensor<5x3x4x6xf64>) -> tensor<5x3x4x6xf64>
    %3 = enzyme.batch @gemqrt_complex(%arg9, %arg10, %arg11) <{batch_shape = array<i64: 4>}> : (tensor<4x2x2xcomplex<f64>>, tensor<4x2x2xcomplex<f64>>, tensor<4x2x2xcomplex<f64>>) -> tensor<4x2x2xcomplex<f64>>
    %4 = enzyme.batch @gemqrt_dynamic(%arg12, %arg13, %arg14) <{batch_shape = array<i64: 4>}> : (tensor<4x?x?xf64>, tensor<4x?x?xf64>, tensor<4x?x?xf64>) -> tensor<4x?x?xf64>
    %5 = enzyme.batch @gemqrt_square(%arg15, %arg16, %arg17) <{batch_shape = array<i64>}> : (tensor<2x2xf64>, tensor<2x2xf64>, tensor<2x2xf64>) -> tensor<2x2xf64>
    %6 = enzyme.batch @gemqrt_square(%arg18, %arg19, %arg20) <{batch_shape = array<i64: 0>}> : (tensor<0x2x2xf64>, tensor<0x2x2xf64>, tensor<0x2x2xf64>) -> tensor<0x2x2xf64>
    %7 = enzyme.batch @gemqrt_right(%arg21, %arg22, %arg23) <{batch_shape = array<i64: 4>}> : (tensor<4x4x4xf64>, tensor<4x4x4xf64>, tensor<4x6x4xf64>) -> tensor<4x6x4xf64>
    %8 = enzyme.batch @gemqrt_attr(%arg24, %arg25, %arg26) <{batch_shape = array<i64: 4>}> : (tensor<4x2x2xf64>, tensor<4x2x2xf64>, tensor<4x2x2xf64>) -> tensor<4x2x2xf64>
    return %0, %1, %2, %3, %4, %5, %6, %7, %8 : tensor<4x2x2xf64>, tensor<2x3x6x4xf32>, tensor<5x3x4x6xf64>, tensor<4x2x2xcomplex<f64>>, tensor<4x?x?xf64>, tensor<2x2xf64>, tensor<0x2x2xf64>, tensor<4x6x4xf64>, tensor<4x2x2xf64>
  }
}

// CHECK-LABEL: func.func @main(
// CHECK-NEXT:    %[[R0:.*]] = call @batched_gemqrt_square(%arg0, %arg1, %arg2) : (tensor<4x2x2xf64>, tensor<4x2x2xf64>, tensor<4x2x2xf64>) -> tensor<4x2x2xf64>
// CHECK-NEXT:    %[[R1:.*]] = call @batched_gemqrt_tall(%arg3, %arg4, %arg5) : (tensor<2x3x6x4xf32>, tensor<2x3x4x4xf32>, tensor<2x3x6x4xf32>) -> tensor<2x3x6x4xf32>
// CHECK-NEXT:    %[[R2:.*]] = call @batched_gemqrt_already_batched_wide(%arg6, %arg7, %arg8) : (tensor<5x3x4x4xf64>, tensor<5x3x4x4xf64>, tensor<5x3x4x6xf64>) -> tensor<5x3x4x6xf64>
// CHECK-NEXT:    %[[R3:.*]] = call @batched_gemqrt_complex(%arg9, %arg10, %arg11) : (tensor<4x2x2xcomplex<f64>>, tensor<4x2x2xcomplex<f64>>, tensor<4x2x2xcomplex<f64>>) -> tensor<4x2x2xcomplex<f64>>
// CHECK-NEXT:    %[[R4:.*]] = call @batched_gemqrt_dynamic(%arg12, %arg13, %arg14) : (tensor<4x?x?xf64>, tensor<4x?x?xf64>, tensor<4x?x?xf64>) -> tensor<4x?x?xf64>
// CHECK-NEXT:    %[[R5:.*]] = call @batched_gemqrt_square_0(%arg15, %arg16, %arg17) : (tensor<2x2xf64>, tensor<2x2xf64>, tensor<2x2xf64>) -> tensor<2x2xf64>
// CHECK-NEXT:    %[[R6:.*]] = call @batched_gemqrt_square_1(%arg18, %arg19, %arg20) : (tensor<0x2x2xf64>, tensor<0x2x2xf64>, tensor<0x2x2xf64>) -> tensor<0x2x2xf64>
// CHECK-NEXT:    %[[R7:.*]] = call @batched_gemqrt_right(%arg21, %arg22, %arg23) : (tensor<4x4x4xf64>, tensor<4x4x4xf64>, tensor<4x6x4xf64>) -> tensor<4x6x4xf64>
// CHECK-NEXT:    %[[R8:.*]] = call @batched_gemqrt_attr(%arg24, %arg25, %arg26) : (tensor<4x2x2xf64>, tensor<4x2x2xf64>, tensor<4x2x2xf64>) -> tensor<4x2x2xf64>
// CHECK-NEXT:    return %[[R0]], %[[R1]], %[[R2]], %[[R3]], %[[R4]], %[[R5]], %[[R6]], %[[R7]], %[[R8]] :

// CHECK-LABEL: func.func private @batched_gemqrt_square(%arg0: tensor<4x2x2xf64>, %arg1: tensor<4x2x2xf64>, %arg2: tensor<4x2x2xf64>) -> tensor<4x2x2xf64> {
// CHECK-NEXT:    %[[OUT:.*]] = enzymexla.lapack.gemqrt %arg0, %arg1, %arg2 <side = left> : (tensor<4x2x2xf64>, tensor<4x2x2xf64>, tensor<4x2x2xf64>) -> tensor<4x2x2xf64>
// CHECK-NEXT:    return %[[OUT]] : tensor<4x2x2xf64>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_gemqrt_tall(%arg0: tensor<2x3x6x4xf32>, %arg1: tensor<2x3x4x4xf32>, %arg2: tensor<2x3x6x4xf32>) -> tensor<2x3x6x4xf32> {
// CHECK-NEXT:    %[[OUT:.*]] = enzymexla.lapack.gemqrt %arg0, %arg1, %arg2 <side = left> : (tensor<2x3x6x4xf32>, tensor<2x3x4x4xf32>, tensor<2x3x6x4xf32>) -> tensor<2x3x6x4xf32>
// CHECK-NEXT:    return %[[OUT]] : tensor<2x3x6x4xf32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_gemqrt_already_batched_wide(%arg0: tensor<5x3x4x4xf64>, %arg1: tensor<5x3x4x4xf64>, %arg2: tensor<5x3x4x6xf64>) -> tensor<5x3x4x6xf64> {
// CHECK-NEXT:    %[[OUT:.*]] = enzymexla.lapack.gemqrt %arg0, %arg1, %arg2 <side = left> : (tensor<5x3x4x4xf64>, tensor<5x3x4x4xf64>, tensor<5x3x4x6xf64>) -> tensor<5x3x4x6xf64>
// CHECK-NEXT:    return %[[OUT]] : tensor<5x3x4x6xf64>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_gemqrt_complex(%arg0: tensor<4x2x2xcomplex<f64>>, %arg1: tensor<4x2x2xcomplex<f64>>, %arg2: tensor<4x2x2xcomplex<f64>>) -> tensor<4x2x2xcomplex<f64>> {
// CHECK-NEXT:    %[[OUT:.*]] = enzymexla.lapack.gemqrt %arg0, %arg1, %arg2 <side = left> : (tensor<4x2x2xcomplex<f64>>, tensor<4x2x2xcomplex<f64>>, tensor<4x2x2xcomplex<f64>>) -> tensor<4x2x2xcomplex<f64>>
// CHECK-NEXT:    return %[[OUT]] : tensor<4x2x2xcomplex<f64>>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_gemqrt_dynamic(%arg0: tensor<4x?x?xf64>, %arg1: tensor<4x?x?xf64>, %arg2: tensor<4x?x?xf64>) -> tensor<4x?x?xf64> {
// CHECK-NEXT:    %[[OUT:.*]] = enzymexla.lapack.gemqrt %arg0, %arg1, %arg2 <side = left> : (tensor<4x?x?xf64>, tensor<4x?x?xf64>, tensor<4x?x?xf64>) -> tensor<4x?x?xf64>
// CHECK-NEXT:    return %[[OUT]] : tensor<4x?x?xf64>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_gemqrt_square_0(%arg0: tensor<2x2xf64>, %arg1: tensor<2x2xf64>, %arg2: tensor<2x2xf64>) -> tensor<2x2xf64> {
// CHECK-NEXT:    %[[OUT:.*]] = enzymexla.lapack.gemqrt %arg0, %arg1, %arg2 <side = left> : (tensor<2x2xf64>, tensor<2x2xf64>, tensor<2x2xf64>) -> tensor<2x2xf64>
// CHECK-NEXT:    return %[[OUT]] : tensor<2x2xf64>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_gemqrt_square_1(%arg0: tensor<0x2x2xf64>, %arg1: tensor<0x2x2xf64>, %arg2: tensor<0x2x2xf64>) -> tensor<0x2x2xf64> {
// CHECK-NEXT:    %[[OUT:.*]] = enzymexla.lapack.gemqrt %arg0, %arg1, %arg2 <side = left> : (tensor<0x2x2xf64>, tensor<0x2x2xf64>, tensor<0x2x2xf64>) -> tensor<0x2x2xf64>
// CHECK-NEXT:    return %[[OUT]] : tensor<0x2x2xf64>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_gemqrt_right(%arg0: tensor<4x4x4xf64>, %arg1: tensor<4x4x4xf64>, %arg2: tensor<4x6x4xf64>) -> tensor<4x6x4xf64> {
// CHECK-NEXT:    %[[OUT:.*]] = enzymexla.lapack.gemqrt %arg0, %arg1, %arg2 <side = right, transpose = transpose> : (tensor<4x4x4xf64>, tensor<4x4x4xf64>, tensor<4x6x4xf64>) -> tensor<4x6x4xf64>
// CHECK-NEXT:    return %[[OUT]] : tensor<4x6x4xf64>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_gemqrt_attr(%arg0: tensor<4x2x2xf64>, %arg1: tensor<4x2x2xf64>, %arg2: tensor<4x2x2xf64>) -> tensor<4x2x2xf64> {
// CHECK-NEXT:    %[[OUT:.*]] = enzymexla.lapack.gemqrt %arg0, %arg1, %arg2 <side = left> {foo = "bar"} : (tensor<4x2x2xf64>, tensor<4x2x2xf64>, tensor<4x2x2xf64>) -> tensor<4x2x2xf64>
// CHECK-NEXT:    return %[[OUT]] : tensor<4x2x2xf64>
// CHECK-NEXT:  }
