// RUN: enzymexlamlir-opt %s --enzyme-batch | FileCheck %s

module {
  func.func private @gtsv_square(%arg0: tensor<2xf64>, %arg1: tensor<2xf64>, %arg2: tensor<2xf64>, %arg3: tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<i32>) {
    %x, %info = enzymexla.lapack.gtsv %arg0, %arg1, %arg2, %arg3 : (tensor<2xf64>, tensor<2xf64>, tensor<2xf64>, tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<i32>)
    return %x, %info : tensor<2x2xf64>, tensor<i32>
  }

  func.func private @gtsv_multiple_rhs(%arg0: tensor<8xf32>, %arg1: tensor<8xf32>, %arg2: tensor<8xf32>, %arg3: tensor<8x2xf32>) -> (tensor<8x2xf32>, tensor<i32>) {
    %x, %info = enzymexla.lapack.gtsv %arg0, %arg1, %arg2, %arg3 : (tensor<8xf32>, tensor<8xf32>, tensor<8xf32>, tensor<8x2xf32>) -> (tensor<8x2xf32>, tensor<i32>)
    return %x, %info : tensor<8x2xf32>, tensor<i32>
  }

  func.func private @gtsv_already_batched(%arg0: tensor<3x8xf64>, %arg1: tensor<3x8xf64>, %arg2: tensor<3x8xf64>, %arg3: tensor<3x8x2xf64>) -> (tensor<3x8x2xf64>, tensor<3xi64>) {
    %x, %info = enzymexla.lapack.gtsv %arg0, %arg1, %arg2, %arg3 : (tensor<3x8xf64>, tensor<3x8xf64>, tensor<3x8xf64>, tensor<3x8x2xf64>) -> (tensor<3x8x2xf64>, tensor<3xi64>)
    return %x, %info : tensor<3x8x2xf64>, tensor<3xi64>
  }

  func.func private @gtsv_complex(%arg0: tensor<2xcomplex<f64>>, %arg1: tensor<2xcomplex<f64>>, %arg2: tensor<2xcomplex<f64>>, %arg3: tensor<2x2xcomplex<f64>>) -> (tensor<2x2xcomplex<f64>>, tensor<i32>) {
    %x, %info = enzymexla.lapack.gtsv %arg0, %arg1, %arg2, %arg3 : (tensor<2xcomplex<f64>>, tensor<2xcomplex<f64>>, tensor<2xcomplex<f64>>, tensor<2x2xcomplex<f64>>) -> (tensor<2x2xcomplex<f64>>, tensor<i32>)
    return %x, %info : tensor<2x2xcomplex<f64>>, tensor<i32>
  }

  func.func private @gtsv_dynamic(%arg0: tensor<?xf64>, %arg1: tensor<?xf64>, %arg2: tensor<?xf64>, %arg3: tensor<?x?xf64>) -> (tensor<?x?xf64>, tensor<i32>) {
    %x, %info = enzymexla.lapack.gtsv %arg0, %arg1, %arg2, %arg3 : (tensor<?xf64>, tensor<?xf64>, tensor<?xf64>, tensor<?x?xf64>) -> (tensor<?x?xf64>, tensor<i32>)
    return %x, %info : tensor<?x?xf64>, tensor<i32>
  }

  func.func private @gtsv_attr(%arg0: tensor<2xf64>, %arg1: tensor<2xf64>, %arg2: tensor<2xf64>, %arg3: tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<i32>) {
    %x, %info = enzymexla.lapack.gtsv %arg0, %arg1, %arg2, %arg3 {foo = "bar"} : (tensor<2xf64>, tensor<2xf64>, tensor<2xf64>, tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<i32>)
    return %x, %info : tensor<2x2xf64>, tensor<i32>
  }

  func.func @main(
      %arg0: tensor<4x2xf64>,
      %arg1: tensor<4x2xf64>,
      %arg2: tensor<4x2xf64>,
      %arg3: tensor<4x2x2xf64>,
      %arg4: tensor<2x3x8xf32>,
      %arg5: tensor<2x3x8xf32>,
      %arg6: tensor<2x3x8xf32>,
      %arg7: tensor<2x3x8x2xf32>,
      %arg8: tensor<5x3x8xf64>,
      %arg9: tensor<5x3x8xf64>,
      %arg10: tensor<5x3x8xf64>,
      %arg11: tensor<5x3x8x2xf64>,
      %arg12: tensor<4x2xcomplex<f64>>,
      %arg13: tensor<4x2xcomplex<f64>>,
      %arg14: tensor<4x2xcomplex<f64>>,
      %arg15: tensor<4x2x2xcomplex<f64>>,
      %arg16: tensor<4x?xf64>,
      %arg17: tensor<4x?xf64>,
      %arg18: tensor<4x?xf64>,
      %arg19: tensor<4x?x?xf64>,
      %arg20: tensor<2xf64>,
      %arg21: tensor<2xf64>,
      %arg22: tensor<2xf64>,
      %arg23: tensor<2x2xf64>,
      %arg24: tensor<0x2xf64>,
      %arg25: tensor<0x2xf64>,
      %arg26: tensor<0x2xf64>,
      %arg27: tensor<0x2x2xf64>,
      %arg28: tensor<4x2xf64>,
      %arg29: tensor<4x2xf64>,
      %arg30: tensor<4x2xf64>,
      %arg31: tensor<4x2x2xf64>) -> (
      tensor<4x2x2xf64>,
      tensor<2x3xi32>,
      tensor<5x3x8x2xf64>,
      tensor<4xi32>,
      tensor<4x?x?xf64>,
      tensor<i32>,
      tensor<0x2x2xf64>,
      tensor<4xi32>) {
    %0:2 = enzyme.batch @gtsv_square(%arg0, %arg1, %arg2, %arg3) <{batch_shape = array<i64: 4>}> : (tensor<4x2xf64>, tensor<4x2xf64>, tensor<4x2xf64>, tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4xi32>)
    %1:2 = enzyme.batch @gtsv_multiple_rhs(%arg4, %arg5, %arg6, %arg7) <{batch_shape = array<i64: 2, 3>}> : (tensor<2x3x8xf32>, tensor<2x3x8xf32>, tensor<2x3x8xf32>, tensor<2x3x8x2xf32>) -> (tensor<2x3x8x2xf32>, tensor<2x3xi32>)
    %2:2 = enzyme.batch @gtsv_already_batched(%arg8, %arg9, %arg10, %arg11) <{batch_shape = array<i64: 5>}> : (tensor<5x3x8xf64>, tensor<5x3x8xf64>, tensor<5x3x8xf64>, tensor<5x3x8x2xf64>) -> (tensor<5x3x8x2xf64>, tensor<5x3xi64>)
    %3:2 = enzyme.batch @gtsv_complex(%arg12, %arg13, %arg14, %arg15) <{batch_shape = array<i64: 4>}> : (tensor<4x2xcomplex<f64>>, tensor<4x2xcomplex<f64>>, tensor<4x2xcomplex<f64>>, tensor<4x2x2xcomplex<f64>>) -> (tensor<4x2x2xcomplex<f64>>, tensor<4xi32>)
    %4:2 = enzyme.batch @gtsv_dynamic(%arg16, %arg17, %arg18, %arg19) <{batch_shape = array<i64: 4>}> : (tensor<4x?xf64>, tensor<4x?xf64>, tensor<4x?xf64>, tensor<4x?x?xf64>) -> (tensor<4x?x?xf64>, tensor<4xi32>)
    %5:2 = enzyme.batch @gtsv_square(%arg20, %arg21, %arg22, %arg23) <{batch_shape = array<i64>}> : (tensor<2xf64>, tensor<2xf64>, tensor<2xf64>, tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<i32>)
    %6:2 = enzyme.batch @gtsv_square(%arg24, %arg25, %arg26, %arg27) <{batch_shape = array<i64: 0>}> : (tensor<0x2xf64>, tensor<0x2xf64>, tensor<0x2xf64>, tensor<0x2x2xf64>) -> (tensor<0x2x2xf64>, tensor<0xi32>)
    %7:2 = enzyme.batch @gtsv_attr(%arg28, %arg29, %arg30, %arg31) <{batch_shape = array<i64: 4>}> : (tensor<4x2xf64>, tensor<4x2xf64>, tensor<4x2xf64>, tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4xi32>)
    return %0#0, %1#1, %2#0, %3#1, %4#0, %5#1, %6#0, %7#1 : tensor<4x2x2xf64>, tensor<2x3xi32>, tensor<5x3x8x2xf64>, tensor<4xi32>, tensor<4x?x?xf64>, tensor<i32>, tensor<0x2x2xf64>, tensor<4xi32>
  }
}

// CHECK-LABEL: func.func @main(
// CHECK-NEXT:    %[[R0:.*]]:2 = call @batched_gtsv_square(%arg0, %arg1, %arg2, %arg3) : (tensor<4x2xf64>, tensor<4x2xf64>, tensor<4x2xf64>, tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4xi32>)
// CHECK-NEXT:    %[[R1:.*]]:2 = call @batched_gtsv_multiple_rhs(%arg4, %arg5, %arg6, %arg7) : (tensor<2x3x8xf32>, tensor<2x3x8xf32>, tensor<2x3x8xf32>, tensor<2x3x8x2xf32>) -> (tensor<2x3x8x2xf32>, tensor<2x3xi32>)
// CHECK-NEXT:    %[[R2:.*]]:2 = call @batched_gtsv_already_batched(%arg8, %arg9, %arg10, %arg11) : (tensor<5x3x8xf64>, tensor<5x3x8xf64>, tensor<5x3x8xf64>, tensor<5x3x8x2xf64>) -> (tensor<5x3x8x2xf64>, tensor<5x3xi64>)
// CHECK-NEXT:    %[[R3:.*]]:2 = call @batched_gtsv_complex(%arg12, %arg13, %arg14, %arg15) : (tensor<4x2xcomplex<f64>>, tensor<4x2xcomplex<f64>>, tensor<4x2xcomplex<f64>>, tensor<4x2x2xcomplex<f64>>) -> (tensor<4x2x2xcomplex<f64>>, tensor<4xi32>)
// CHECK-NEXT:    %[[R4:.*]]:2 = call @batched_gtsv_dynamic(%arg16, %arg17, %arg18, %arg19) : (tensor<4x?xf64>, tensor<4x?xf64>, tensor<4x?xf64>, tensor<4x?x?xf64>) -> (tensor<4x?x?xf64>, tensor<4xi32>)
// CHECK-NEXT:    %[[R5:.*]]:2 = call @batched_gtsv_square_0(%arg20, %arg21, %arg22, %arg23) : (tensor<2xf64>, tensor<2xf64>, tensor<2xf64>, tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<i32>)
// CHECK-NEXT:    %[[R6:.*]]:2 = call @batched_gtsv_square_1(%arg24, %arg25, %arg26, %arg27) : (tensor<0x2xf64>, tensor<0x2xf64>, tensor<0x2xf64>, tensor<0x2x2xf64>) -> (tensor<0x2x2xf64>, tensor<0xi32>)
// CHECK-NEXT:    %[[R7:.*]]:2 = call @batched_gtsv_attr(%arg28, %arg29, %arg30, %arg31) : (tensor<4x2xf64>, tensor<4x2xf64>, tensor<4x2xf64>, tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4xi32>)
// CHECK-NEXT:    return %[[R0]]#0, %[[R1]]#1, %[[R2]]#0, %[[R3]]#1, %[[R4]]#0, %[[R5]]#1, %[[R6]]#0, %[[R7]]#1 :

// CHECK-LABEL: func.func private @batched_gtsv_square(%arg0: tensor<4x2xf64>, %arg1: tensor<4x2xf64>, %arg2: tensor<4x2xf64>, %arg3: tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4xi32>) {
// CHECK-NEXT:    %[[X:.*]], %[[INFO:.*]] = enzymexla.lapack.gtsv %arg0, %arg1, %arg2, %arg3 : (tensor<4x2xf64>, tensor<4x2xf64>, tensor<4x2xf64>, tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4xi32>)
// CHECK-NEXT:    return %[[X]], %[[INFO]] : tensor<4x2x2xf64>, tensor<4xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_gtsv_multiple_rhs(%arg0: tensor<2x3x8xf32>, %arg1: tensor<2x3x8xf32>, %arg2: tensor<2x3x8xf32>, %arg3: tensor<2x3x8x2xf32>) -> (tensor<2x3x8x2xf32>, tensor<2x3xi32>) {
// CHECK-NEXT:    %[[X:.*]], %[[INFO:.*]] = enzymexla.lapack.gtsv %arg0, %arg1, %arg2, %arg3 : (tensor<2x3x8xf32>, tensor<2x3x8xf32>, tensor<2x3x8xf32>, tensor<2x3x8x2xf32>) -> (tensor<2x3x8x2xf32>, tensor<2x3xi32>)
// CHECK-NEXT:    return %[[X]], %[[INFO]] : tensor<2x3x8x2xf32>, tensor<2x3xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_gtsv_already_batched(%arg0: tensor<5x3x8xf64>, %arg1: tensor<5x3x8xf64>, %arg2: tensor<5x3x8xf64>, %arg3: tensor<5x3x8x2xf64>) -> (tensor<5x3x8x2xf64>, tensor<5x3xi64>) {
// CHECK-NEXT:    %[[X:.*]], %[[INFO:.*]] = enzymexla.lapack.gtsv %arg0, %arg1, %arg2, %arg3 : (tensor<5x3x8xf64>, tensor<5x3x8xf64>, tensor<5x3x8xf64>, tensor<5x3x8x2xf64>) -> (tensor<5x3x8x2xf64>, tensor<5x3xi64>)
// CHECK-NEXT:    return %[[X]], %[[INFO]] : tensor<5x3x8x2xf64>, tensor<5x3xi64>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_gtsv_complex(%arg0: tensor<4x2xcomplex<f64>>, %arg1: tensor<4x2xcomplex<f64>>, %arg2: tensor<4x2xcomplex<f64>>, %arg3: tensor<4x2x2xcomplex<f64>>) -> (tensor<4x2x2xcomplex<f64>>, tensor<4xi32>) {
// CHECK-NEXT:    %[[X:.*]], %[[INFO:.*]] = enzymexla.lapack.gtsv %arg0, %arg1, %arg2, %arg3 : (tensor<4x2xcomplex<f64>>, tensor<4x2xcomplex<f64>>, tensor<4x2xcomplex<f64>>, tensor<4x2x2xcomplex<f64>>) -> (tensor<4x2x2xcomplex<f64>>, tensor<4xi32>)
// CHECK-NEXT:    return %[[X]], %[[INFO]] : tensor<4x2x2xcomplex<f64>>, tensor<4xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_gtsv_dynamic(%arg0: tensor<4x?xf64>, %arg1: tensor<4x?xf64>, %arg2: tensor<4x?xf64>, %arg3: tensor<4x?x?xf64>) -> (tensor<4x?x?xf64>, tensor<4xi32>) {
// CHECK-NEXT:    %[[X:.*]], %[[INFO:.*]] = enzymexla.lapack.gtsv %arg0, %arg1, %arg2, %arg3 : (tensor<4x?xf64>, tensor<4x?xf64>, tensor<4x?xf64>, tensor<4x?x?xf64>) -> (tensor<4x?x?xf64>, tensor<4xi32>)
// CHECK-NEXT:    return %[[X]], %[[INFO]] : tensor<4x?x?xf64>, tensor<4xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_gtsv_square_0(%arg0: tensor<2xf64>, %arg1: tensor<2xf64>, %arg2: tensor<2xf64>, %arg3: tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<i32>) {
// CHECK-NEXT:    %[[X:.*]], %[[INFO:.*]] = enzymexla.lapack.gtsv %arg0, %arg1, %arg2, %arg3 : (tensor<2xf64>, tensor<2xf64>, tensor<2xf64>, tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<i32>)
// CHECK-NEXT:    return %[[X]], %[[INFO]] : tensor<2x2xf64>, tensor<i32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_gtsv_square_1(%arg0: tensor<0x2xf64>, %arg1: tensor<0x2xf64>, %arg2: tensor<0x2xf64>, %arg3: tensor<0x2x2xf64>) -> (tensor<0x2x2xf64>, tensor<0xi32>) {
// CHECK-NEXT:    %[[X:.*]], %[[INFO:.*]] = enzymexla.lapack.gtsv %arg0, %arg1, %arg2, %arg3 : (tensor<0x2xf64>, tensor<0x2xf64>, tensor<0x2xf64>, tensor<0x2x2xf64>) -> (tensor<0x2x2xf64>, tensor<0xi32>)
// CHECK-NEXT:    return %[[X]], %[[INFO]] : tensor<0x2x2xf64>, tensor<0xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_gtsv_attr(%arg0: tensor<4x2xf64>, %arg1: tensor<4x2xf64>, %arg2: tensor<4x2xf64>, %arg3: tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4xi32>) {
// CHECK-NEXT:    %[[X:.*]], %[[INFO:.*]] = enzymexla.lapack.gtsv %arg0, %arg1, %arg2, %arg3 {foo = "bar"} : (tensor<4x2xf64>, tensor<4x2xf64>, tensor<4x2xf64>, tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4xi32>)
// CHECK-NEXT:    return %[[X]], %[[INFO]] : tensor<4x2x2xf64>, tensor<4xi32>
// CHECK-NEXT:  }
