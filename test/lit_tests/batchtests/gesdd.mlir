// RUN: enzymexlamlir-opt %s --enzyme-batch | FileCheck %s

module {
  func.func private @gesdd_square(%arg0: tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xf64>, tensor<2x2xf64>, tensor<i32>) {
    %u, %s, %vt, %info = enzymexla.lapack.gesdd %arg0 : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xf64>, tensor<2x2xf64>, tensor<i32>)
    return %u, %s, %vt, %info : tensor<2x2xf64>, tensor<2xf64>, tensor<2x2xf64>, tensor<i32>
  }

  func.func private @gesdd_tall(%arg0: tensor<6x4xf32>) -> (tensor<6x4xf32>, tensor<4xf32>, tensor<4x4xf32>, tensor<i32>) {
    %u, %s, %vt, %info = enzymexla.lapack.gesdd %arg0 : (tensor<6x4xf32>) -> (tensor<6x4xf32>, tensor<4xf32>, tensor<4x4xf32>, tensor<i32>)
    return %u, %s, %vt, %info : tensor<6x4xf32>, tensor<4xf32>, tensor<4x4xf32>, tensor<i32>
  }

  func.func private @gesdd_already_batched_wide(%arg0: tensor<3x4x6xf64>) -> (tensor<3x4x4xf64>, tensor<3x4xf64>, tensor<3x4x6xf64>, tensor<3xi64>) {
    %u, %s, %vt, %info = enzymexla.lapack.gesdd %arg0 : (tensor<3x4x6xf64>) -> (tensor<3x4x4xf64>, tensor<3x4xf64>, tensor<3x4x6xf64>, tensor<3xi64>)
    return %u, %s, %vt, %info : tensor<3x4x4xf64>, tensor<3x4xf64>, tensor<3x4x6xf64>, tensor<3xi64>
  }

  func.func private @gesdd_complex(%arg0: tensor<2x2xcomplex<f64>>) -> (tensor<2x2xcomplex<f64>>, tensor<2xf64>, tensor<2x2xcomplex<f64>>, tensor<i32>) {
    %u, %s, %vt, %info = enzymexla.lapack.gesdd %arg0 : (tensor<2x2xcomplex<f64>>) -> (tensor<2x2xcomplex<f64>>, tensor<2xf64>, tensor<2x2xcomplex<f64>>, tensor<i32>)
    return %u, %s, %vt, %info : tensor<2x2xcomplex<f64>>, tensor<2xf64>, tensor<2x2xcomplex<f64>>, tensor<i32>
  }

  func.func private @gesdd_dynamic(%arg0: tensor<?x?xf64>) -> (tensor<?x?xf64>, tensor<?xf64>, tensor<?x?xf64>, tensor<i32>) {
    %u, %s, %vt, %info = enzymexla.lapack.gesdd %arg0 : (tensor<?x?xf64>) -> (tensor<?x?xf64>, tensor<?xf64>, tensor<?x?xf64>, tensor<i32>)
    return %u, %s, %vt, %info : tensor<?x?xf64>, tensor<?xf64>, tensor<?x?xf64>, tensor<i32>
  }

  func.func private @gesdd_full(%arg0: tensor<6x4xf64>) -> (tensor<6x6xf64>, tensor<4xf64>, tensor<4x4xf64>, tensor<i32>) {
    %u, %s, %vt, %info = enzymexla.lapack.gesdd %arg0 <{full = true}> : (tensor<6x4xf64>) -> (tensor<6x6xf64>, tensor<4xf64>, tensor<4x4xf64>, tensor<i32>)
    return %u, %s, %vt, %info : tensor<6x6xf64>, tensor<4xf64>, tensor<4x4xf64>, tensor<i32>
  }

  func.func private @gesdd_novecs(%arg0: tensor<6x4xf64>) -> (tensor<6x4xf64>, tensor<4xf64>, tensor<4x4xf64>, tensor<i32>) {
    %u, %s, %vt, %info = enzymexla.lapack.gesdd %arg0 <{compute_uv = false}> : (tensor<6x4xf64>) -> (tensor<6x4xf64>, tensor<4xf64>, tensor<4x4xf64>, tensor<i32>)
    return %u, %s, %vt, %info : tensor<6x4xf64>, tensor<4xf64>, tensor<4x4xf64>, tensor<i32>
  }

  func.func private @gesdd_attr(%arg0: tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xf64>, tensor<2x2xf64>, tensor<i32>) {
    %u, %s, %vt, %info = enzymexla.lapack.gesdd %arg0 {foo = "bar"} : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xf64>, tensor<2x2xf64>, tensor<i32>)
    return %u, %s, %vt, %info : tensor<2x2xf64>, tensor<2xf64>, tensor<2x2xf64>, tensor<i32>
  }

  func.func @main(
      %arg0: tensor<4x2x2xf64>,
      %arg1: tensor<2x3x6x4xf32>,
      %arg2: tensor<5x3x4x6xf64>,
      %arg3: tensor<4x2x2xcomplex<f64>>,
      %arg4: tensor<4x?x?xf64>,
      %arg5: tensor<2x2xf64>,
      %arg6: tensor<0x2x2xf64>,
      %arg7: tensor<4x6x4xf64>,
      %arg8: tensor<4x6x4xf64>,
      %arg9: tensor<4x2x2xf64>) -> (
      tensor<4x2x2xf64>,
      tensor<2x3x4xf32>,
      tensor<5x3x4x6xf64>,
      tensor<4xi32>,
      tensor<4x?x?xf64>,
      tensor<2xf64>,
      tensor<0x2x2xf64>,
      tensor<4xi32>,
      tensor<4x6x4xf64>,
      tensor<4x2xf64>) {
    %0:4 = enzyme.batch @gesdd_square(%arg0) <{batch_shape = array<i64: 4>}> : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2xf64>, tensor<4x2x2xf64>, tensor<4xi32>)
    %1:4 = enzyme.batch @gesdd_tall(%arg1) <{batch_shape = array<i64: 2, 3>}> : (tensor<2x3x6x4xf32>) -> (tensor<2x3x6x4xf32>, tensor<2x3x4xf32>, tensor<2x3x4x4xf32>, tensor<2x3xi32>)
    %2:4 = enzyme.batch @gesdd_already_batched_wide(%arg2) <{batch_shape = array<i64: 5>}> : (tensor<5x3x4x6xf64>) -> (tensor<5x3x4x4xf64>, tensor<5x3x4xf64>, tensor<5x3x4x6xf64>, tensor<5x3xi64>)
    %3:4 = enzyme.batch @gesdd_complex(%arg3) <{batch_shape = array<i64: 4>}> : (tensor<4x2x2xcomplex<f64>>) -> (tensor<4x2x2xcomplex<f64>>, tensor<4x2xf64>, tensor<4x2x2xcomplex<f64>>, tensor<4xi32>)
    %4:4 = enzyme.batch @gesdd_dynamic(%arg4) <{batch_shape = array<i64: 4>}> : (tensor<4x?x?xf64>) -> (tensor<4x?x?xf64>, tensor<4x?xf64>, tensor<4x?x?xf64>, tensor<4xi32>)
    %5:4 = enzyme.batch @gesdd_square(%arg5) <{batch_shape = array<i64>}> : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xf64>, tensor<2x2xf64>, tensor<i32>)
    %6:4 = enzyme.batch @gesdd_square(%arg6) <{batch_shape = array<i64: 0>}> : (tensor<0x2x2xf64>) -> (tensor<0x2x2xf64>, tensor<0x2xf64>, tensor<0x2x2xf64>, tensor<0xi32>)
    %7:4 = enzyme.batch @gesdd_full(%arg7) <{batch_shape = array<i64: 4>}> : (tensor<4x6x4xf64>) -> (tensor<4x6x6xf64>, tensor<4x4xf64>, tensor<4x4x4xf64>, tensor<4xi32>)
    %8:4 = enzyme.batch @gesdd_novecs(%arg8) <{batch_shape = array<i64: 4>}> : (tensor<4x6x4xf64>) -> (tensor<4x6x4xf64>, tensor<4x4xf64>, tensor<4x4x4xf64>, tensor<4xi32>)
    %9:4 = enzyme.batch @gesdd_attr(%arg9) <{batch_shape = array<i64: 4>}> : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2xf64>, tensor<4x2x2xf64>, tensor<4xi32>)
    return %0#0, %1#1, %2#2, %3#3, %4#0, %5#1, %6#2, %7#3, %8#0, %9#1 : tensor<4x2x2xf64>, tensor<2x3x4xf32>, tensor<5x3x4x6xf64>, tensor<4xi32>, tensor<4x?x?xf64>, tensor<2xf64>, tensor<0x2x2xf64>, tensor<4xi32>, tensor<4x6x4xf64>, tensor<4x2xf64>
  }
}

// CHECK-LABEL: func.func @main(
// CHECK-NEXT:    %[[R0:.*]]:4 = call @batched_gesdd_square(%arg0) : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2xf64>, tensor<4x2x2xf64>, tensor<4xi32>)
// CHECK-NEXT:    %[[R1:.*]]:4 = call @batched_gesdd_tall(%arg1) : (tensor<2x3x6x4xf32>) -> (tensor<2x3x6x4xf32>, tensor<2x3x4xf32>, tensor<2x3x4x4xf32>, tensor<2x3xi32>)
// CHECK-NEXT:    %[[R2:.*]]:4 = call @batched_gesdd_already_batched_wide(%arg2) : (tensor<5x3x4x6xf64>) -> (tensor<5x3x4x4xf64>, tensor<5x3x4xf64>, tensor<5x3x4x6xf64>, tensor<5x3xi64>)
// CHECK-NEXT:    %[[R3:.*]]:4 = call @batched_gesdd_complex(%arg3) : (tensor<4x2x2xcomplex<f64>>) -> (tensor<4x2x2xcomplex<f64>>, tensor<4x2xf64>, tensor<4x2x2xcomplex<f64>>, tensor<4xi32>)
// CHECK-NEXT:    %[[R4:.*]]:4 = call @batched_gesdd_dynamic(%arg4) : (tensor<4x?x?xf64>) -> (tensor<4x?x?xf64>, tensor<4x?xf64>, tensor<4x?x?xf64>, tensor<4xi32>)
// CHECK-NEXT:    %[[R5:.*]]:4 = call @batched_gesdd_square_0(%arg5) : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xf64>, tensor<2x2xf64>, tensor<i32>)
// CHECK-NEXT:    %[[R6:.*]]:4 = call @batched_gesdd_square_1(%arg6) : (tensor<0x2x2xf64>) -> (tensor<0x2x2xf64>, tensor<0x2xf64>, tensor<0x2x2xf64>, tensor<0xi32>)
// CHECK-NEXT:    %[[R7:.*]]:4 = call @batched_gesdd_full(%arg7) : (tensor<4x6x4xf64>) -> (tensor<4x6x6xf64>, tensor<4x4xf64>, tensor<4x4x4xf64>, tensor<4xi32>)
// CHECK-NEXT:    %[[R8:.*]]:4 = call @batched_gesdd_novecs(%arg8) : (tensor<4x6x4xf64>) -> (tensor<4x6x4xf64>, tensor<4x4xf64>, tensor<4x4x4xf64>, tensor<4xi32>)
// CHECK-NEXT:    %[[R9:.*]]:4 = call @batched_gesdd_attr(%arg9) : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2xf64>, tensor<4x2x2xf64>, tensor<4xi32>)
// CHECK-NEXT:    return %[[R0]]#0, %[[R1]]#1, %[[R2]]#2, %[[R3]]#3, %[[R4]]#0, %[[R5]]#1, %[[R6]]#2, %[[R7]]#3, %[[R8]]#0, %[[R9]]#1 :

// CHECK-LABEL: func.func private @batched_gesdd_square(%arg0: tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2xf64>, tensor<4x2x2xf64>, tensor<4xi32>) {
// CHECK-NEXT:    %[[U:.*]], %[[S:.*]], %[[VT:.*]], %[[INFO:.*]] = enzymexla.lapack.gesdd %arg0 : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2xf64>, tensor<4x2x2xf64>, tensor<4xi32>)
// CHECK-NEXT:    return %[[U]], %[[S]], %[[VT]], %[[INFO]] : tensor<4x2x2xf64>, tensor<4x2xf64>, tensor<4x2x2xf64>, tensor<4xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_gesdd_tall(%arg0: tensor<2x3x6x4xf32>) -> (tensor<2x3x6x4xf32>, tensor<2x3x4xf32>, tensor<2x3x4x4xf32>, tensor<2x3xi32>) {
// CHECK-NEXT:    %[[U:.*]], %[[S:.*]], %[[VT:.*]], %[[INFO:.*]] = enzymexla.lapack.gesdd %arg0 : (tensor<2x3x6x4xf32>) -> (tensor<2x3x6x4xf32>, tensor<2x3x4xf32>, tensor<2x3x4x4xf32>, tensor<2x3xi32>)
// CHECK-NEXT:    return %[[U]], %[[S]], %[[VT]], %[[INFO]] : tensor<2x3x6x4xf32>, tensor<2x3x4xf32>, tensor<2x3x4x4xf32>, tensor<2x3xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_gesdd_already_batched_wide(%arg0: tensor<5x3x4x6xf64>) -> (tensor<5x3x4x4xf64>, tensor<5x3x4xf64>, tensor<5x3x4x6xf64>, tensor<5x3xi64>) {
// CHECK-NEXT:    %[[U:.*]], %[[S:.*]], %[[VT:.*]], %[[INFO:.*]] = enzymexla.lapack.gesdd %arg0 : (tensor<5x3x4x6xf64>) -> (tensor<5x3x4x4xf64>, tensor<5x3x4xf64>, tensor<5x3x4x6xf64>, tensor<5x3xi64>)
// CHECK-NEXT:    return %[[U]], %[[S]], %[[VT]], %[[INFO]] : tensor<5x3x4x4xf64>, tensor<5x3x4xf64>, tensor<5x3x4x6xf64>, tensor<5x3xi64>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_gesdd_complex(%arg0: tensor<4x2x2xcomplex<f64>>) -> (tensor<4x2x2xcomplex<f64>>, tensor<4x2xf64>, tensor<4x2x2xcomplex<f64>>, tensor<4xi32>) {
// CHECK-NEXT:    %[[U:.*]], %[[S:.*]], %[[VT:.*]], %[[INFO:.*]] = enzymexla.lapack.gesdd %arg0 : (tensor<4x2x2xcomplex<f64>>) -> (tensor<4x2x2xcomplex<f64>>, tensor<4x2xf64>, tensor<4x2x2xcomplex<f64>>, tensor<4xi32>)
// CHECK-NEXT:    return %[[U]], %[[S]], %[[VT]], %[[INFO]] : tensor<4x2x2xcomplex<f64>>, tensor<4x2xf64>, tensor<4x2x2xcomplex<f64>>, tensor<4xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_gesdd_dynamic(%arg0: tensor<4x?x?xf64>) -> (tensor<4x?x?xf64>, tensor<4x?xf64>, tensor<4x?x?xf64>, tensor<4xi32>) {
// CHECK-NEXT:    %[[U:.*]], %[[S:.*]], %[[VT:.*]], %[[INFO:.*]] = enzymexla.lapack.gesdd %arg0 : (tensor<4x?x?xf64>) -> (tensor<4x?x?xf64>, tensor<4x?xf64>, tensor<4x?x?xf64>, tensor<4xi32>)
// CHECK-NEXT:    return %[[U]], %[[S]], %[[VT]], %[[INFO]] : tensor<4x?x?xf64>, tensor<4x?xf64>, tensor<4x?x?xf64>, tensor<4xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_gesdd_square_0(%arg0: tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xf64>, tensor<2x2xf64>, tensor<i32>) {
// CHECK-NEXT:    %[[U:.*]], %[[S:.*]], %[[VT:.*]], %[[INFO:.*]] = enzymexla.lapack.gesdd %arg0 : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xf64>, tensor<2x2xf64>, tensor<i32>)
// CHECK-NEXT:    return %[[U]], %[[S]], %[[VT]], %[[INFO]] : tensor<2x2xf64>, tensor<2xf64>, tensor<2x2xf64>, tensor<i32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_gesdd_square_1(%arg0: tensor<0x2x2xf64>) -> (tensor<0x2x2xf64>, tensor<0x2xf64>, tensor<0x2x2xf64>, tensor<0xi32>) {
// CHECK-NEXT:    %[[U:.*]], %[[S:.*]], %[[VT:.*]], %[[INFO:.*]] = enzymexla.lapack.gesdd %arg0 : (tensor<0x2x2xf64>) -> (tensor<0x2x2xf64>, tensor<0x2xf64>, tensor<0x2x2xf64>, tensor<0xi32>)
// CHECK-NEXT:    return %[[U]], %[[S]], %[[VT]], %[[INFO]] : tensor<0x2x2xf64>, tensor<0x2xf64>, tensor<0x2x2xf64>, tensor<0xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_gesdd_full(%arg0: tensor<4x6x4xf64>) -> (tensor<4x6x6xf64>, tensor<4x4xf64>, tensor<4x4x4xf64>, tensor<4xi32>) {
// CHECK-NEXT:    %[[U:.*]], %[[S:.*]], %[[VT:.*]], %[[INFO:.*]] = enzymexla.lapack.gesdd %arg0 <full = true> : (tensor<4x6x4xf64>) -> (tensor<4x6x6xf64>, tensor<4x4xf64>, tensor<4x4x4xf64>, tensor<4xi32>)
// CHECK-NEXT:    return %[[U]], %[[S]], %[[VT]], %[[INFO]] : tensor<4x6x6xf64>, tensor<4x4xf64>, tensor<4x4x4xf64>, tensor<4xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_gesdd_novecs(%arg0: tensor<4x6x4xf64>) -> (tensor<4x6x4xf64>, tensor<4x4xf64>, tensor<4x4x4xf64>, tensor<4xi32>) {
// CHECK-NEXT:    %[[U:.*]], %[[S:.*]], %[[VT:.*]], %[[INFO:.*]] = enzymexla.lapack.gesdd %arg0 <compute_uv = false> : (tensor<4x6x4xf64>) -> (tensor<4x6x4xf64>, tensor<4x4xf64>, tensor<4x4x4xf64>, tensor<4xi32>)
// CHECK-NEXT:    return %[[U]], %[[S]], %[[VT]], %[[INFO]] : tensor<4x6x4xf64>, tensor<4x4xf64>, tensor<4x4x4xf64>, tensor<4xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_gesdd_attr(%arg0: tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2xf64>, tensor<4x2x2xf64>, tensor<4xi32>) {
// CHECK-NEXT:    %[[U:.*]], %[[S:.*]], %[[VT:.*]], %[[INFO:.*]] = enzymexla.lapack.gesdd %arg0 {foo = "bar"} : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2xf64>, tensor<4x2x2xf64>, tensor<4xi32>)
// CHECK-NEXT:    return %[[U]], %[[S]], %[[VT]], %[[INFO]] : tensor<4x2x2xf64>, tensor<4x2xf64>, tensor<4x2x2xf64>, tensor<4xi32>
// CHECK-NEXT:  }
