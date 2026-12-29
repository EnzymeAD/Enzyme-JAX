// RUN: enzymexlamlir-opt %s --enzyme-batch | FileCheck %s

module {
  func.func private @geqrf_square(%arg0: tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xf64>, tensor<i32>) {
    %out, %tau, %info = enzymexla.lapack.geqrf %arg0 : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xf64>, tensor<i32>)
    return %out, %tau, %info : tensor<2x2xf64>, tensor<2xf64>, tensor<i32>
  }

  func.func private @geqrf_tall(%arg0: tensor<6x4xf32>) -> (tensor<6x4xf32>, tensor<4xf32>, tensor<i32>) {
    %out, %tau, %info = enzymexla.lapack.geqrf %arg0 : (tensor<6x4xf32>) -> (tensor<6x4xf32>, tensor<4xf32>, tensor<i32>)
    return %out, %tau, %info : tensor<6x4xf32>, tensor<4xf32>, tensor<i32>
  }

  func.func private @geqrf_already_batched_wide(%arg0: tensor<3x4x6xf64>) -> (tensor<3x4x6xf64>, tensor<3x4xf64>, tensor<3xi64>) {
    %out, %tau, %info = enzymexla.lapack.geqrf %arg0 : (tensor<3x4x6xf64>) -> (tensor<3x4x6xf64>, tensor<3x4xf64>, tensor<3xi64>)
    return %out, %tau, %info : tensor<3x4x6xf64>, tensor<3x4xf64>, tensor<3xi64>
  }

  func.func private @geqrf_complex(%arg0: tensor<2x2xcomplex<f64>>) -> (tensor<2x2xcomplex<f64>>, tensor<2xcomplex<f64>>, tensor<i32>) {
    %out, %tau, %info = enzymexla.lapack.geqrf %arg0 : (tensor<2x2xcomplex<f64>>) -> (tensor<2x2xcomplex<f64>>, tensor<2xcomplex<f64>>, tensor<i32>)
    return %out, %tau, %info : tensor<2x2xcomplex<f64>>, tensor<2xcomplex<f64>>, tensor<i32>
  }

  func.func private @geqrf_dynamic(%arg0: tensor<?x?xf64>) -> (tensor<?x?xf64>, tensor<?xf64>, tensor<i32>) {
    %out, %tau, %info = enzymexla.lapack.geqrf %arg0 : (tensor<?x?xf64>) -> (tensor<?x?xf64>, tensor<?xf64>, tensor<i32>)
    return %out, %tau, %info : tensor<?x?xf64>, tensor<?xf64>, tensor<i32>
  }

  func.func private @geqrf_attr(%arg0: tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xf64>, tensor<i32>) {
    %out, %tau, %info = enzymexla.lapack.geqrf %arg0 {foo = "bar"} : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xf64>, tensor<i32>)
    return %out, %tau, %info : tensor<2x2xf64>, tensor<2xf64>, tensor<i32>
  }

  func.func @main(
      %arg0: tensor<4x2x2xf64>,
      %arg1: tensor<2x3x6x4xf32>,
      %arg2: tensor<5x3x4x6xf64>,
      %arg3: tensor<4x2x2xcomplex<f64>>,
      %arg4: tensor<4x?x?xf64>,
      %arg5: tensor<2x2xf64>,
      %arg6: tensor<0x2x2xf64>,
      %arg7: tensor<4x2x2xf64>) -> (
      tensor<4x2x2xf64>,
      tensor<2x3x4xf32>,
      tensor<5x3xi64>,
      tensor<4x2x2xcomplex<f64>>,
      tensor<4x?xf64>,
      tensor<i32>,
      tensor<0x2x2xf64>,
      tensor<4x2xf64>) {
    %0:3 = enzyme.batch @geqrf_square(%arg0) <{batch_shape = array<i64: 4>}> : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2xf64>, tensor<4xi32>)
    %1:3 = enzyme.batch @geqrf_tall(%arg1) <{batch_shape = array<i64: 2, 3>}> : (tensor<2x3x6x4xf32>) -> (tensor<2x3x6x4xf32>, tensor<2x3x4xf32>, tensor<2x3xi32>)
    %2:3 = enzyme.batch @geqrf_already_batched_wide(%arg2) <{batch_shape = array<i64: 5>}> : (tensor<5x3x4x6xf64>) -> (tensor<5x3x4x6xf64>, tensor<5x3x4xf64>, tensor<5x3xi64>)
    %3:3 = enzyme.batch @geqrf_complex(%arg3) <{batch_shape = array<i64: 4>}> : (tensor<4x2x2xcomplex<f64>>) -> (tensor<4x2x2xcomplex<f64>>, tensor<4x2xcomplex<f64>>, tensor<4xi32>)
    %4:3 = enzyme.batch @geqrf_dynamic(%arg4) <{batch_shape = array<i64: 4>}> : (tensor<4x?x?xf64>) -> (tensor<4x?x?xf64>, tensor<4x?xf64>, tensor<4xi32>)
    %5:3 = enzyme.batch @geqrf_square(%arg5) <{batch_shape = array<i64>}> : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xf64>, tensor<i32>)
    %6:3 = enzyme.batch @geqrf_square(%arg6) <{batch_shape = array<i64: 0>}> : (tensor<0x2x2xf64>) -> (tensor<0x2x2xf64>, tensor<0x2xf64>, tensor<0xi32>)
    %7:3 = enzyme.batch @geqrf_attr(%arg7) <{batch_shape = array<i64: 4>}> : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2xf64>, tensor<4xi32>)
    return %0#0, %1#1, %2#2, %3#0, %4#1, %5#2, %6#0, %7#1 : tensor<4x2x2xf64>, tensor<2x3x4xf32>, tensor<5x3xi64>, tensor<4x2x2xcomplex<f64>>, tensor<4x?xf64>, tensor<i32>, tensor<0x2x2xf64>, tensor<4x2xf64>
  }
}

// CHECK-LABEL: func.func @main(
// CHECK-NEXT:    %[[R0:.*]]:3 = call @batched_geqrf_square(%arg0) : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2xf64>, tensor<4xi32>)
// CHECK-NEXT:    %[[R1:.*]]:3 = call @batched_geqrf_tall(%arg1) : (tensor<2x3x6x4xf32>) -> (tensor<2x3x6x4xf32>, tensor<2x3x4xf32>, tensor<2x3xi32>)
// CHECK-NEXT:    %[[R2:.*]]:3 = call @batched_geqrf_already_batched_wide(%arg2) : (tensor<5x3x4x6xf64>) -> (tensor<5x3x4x6xf64>, tensor<5x3x4xf64>, tensor<5x3xi64>)
// CHECK-NEXT:    %[[R3:.*]]:3 = call @batched_geqrf_complex(%arg3) : (tensor<4x2x2xcomplex<f64>>) -> (tensor<4x2x2xcomplex<f64>>, tensor<4x2xcomplex<f64>>, tensor<4xi32>)
// CHECK-NEXT:    %[[R4:.*]]:3 = call @batched_geqrf_dynamic(%arg4) : (tensor<4x?x?xf64>) -> (tensor<4x?x?xf64>, tensor<4x?xf64>, tensor<4xi32>)
// CHECK-NEXT:    %[[R5:.*]]:3 = call @batched_geqrf_square_0(%arg5) : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xf64>, tensor<i32>)
// CHECK-NEXT:    %[[R6:.*]]:3 = call @batched_geqrf_square_1(%arg6) : (tensor<0x2x2xf64>) -> (tensor<0x2x2xf64>, tensor<0x2xf64>, tensor<0xi32>)
// CHECK-NEXT:    %[[R7:.*]]:3 = call @batched_geqrf_attr(%arg7) : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2xf64>, tensor<4xi32>)
// CHECK-NEXT:    return %[[R0]]#0, %[[R1]]#1, %[[R2]]#2, %[[R3]]#0, %[[R4]]#1, %[[R5]]#2, %[[R6]]#0, %[[R7]]#1 :

// CHECK-LABEL: func.func private @batched_geqrf_square(%arg0: tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2xf64>, tensor<4xi32>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[TAU:.*]], %[[INFO:.*]] = enzymexla.lapack.geqrf %arg0 : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2xf64>, tensor<4xi32>)
// CHECK-NEXT:    return %[[OUT]], %[[TAU]], %[[INFO]] : tensor<4x2x2xf64>, tensor<4x2xf64>, tensor<4xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_geqrf_tall(%arg0: tensor<2x3x6x4xf32>) -> (tensor<2x3x6x4xf32>, tensor<2x3x4xf32>, tensor<2x3xi32>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[TAU:.*]], %[[INFO:.*]] = enzymexla.lapack.geqrf %arg0 : (tensor<2x3x6x4xf32>) -> (tensor<2x3x6x4xf32>, tensor<2x3x4xf32>, tensor<2x3xi32>)
// CHECK-NEXT:    return %[[OUT]], %[[TAU]], %[[INFO]] : tensor<2x3x6x4xf32>, tensor<2x3x4xf32>, tensor<2x3xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_geqrf_already_batched_wide(%arg0: tensor<5x3x4x6xf64>) -> (tensor<5x3x4x6xf64>, tensor<5x3x4xf64>, tensor<5x3xi64>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[TAU:.*]], %[[INFO:.*]] = enzymexla.lapack.geqrf %arg0 : (tensor<5x3x4x6xf64>) -> (tensor<5x3x4x6xf64>, tensor<5x3x4xf64>, tensor<5x3xi64>)
// CHECK-NEXT:    return %[[OUT]], %[[TAU]], %[[INFO]] : tensor<5x3x4x6xf64>, tensor<5x3x4xf64>, tensor<5x3xi64>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_geqrf_complex(%arg0: tensor<4x2x2xcomplex<f64>>) -> (tensor<4x2x2xcomplex<f64>>, tensor<4x2xcomplex<f64>>, tensor<4xi32>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[TAU:.*]], %[[INFO:.*]] = enzymexla.lapack.geqrf %arg0 : (tensor<4x2x2xcomplex<f64>>) -> (tensor<4x2x2xcomplex<f64>>, tensor<4x2xcomplex<f64>>, tensor<4xi32>)
// CHECK-NEXT:    return %[[OUT]], %[[TAU]], %[[INFO]] : tensor<4x2x2xcomplex<f64>>, tensor<4x2xcomplex<f64>>, tensor<4xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_geqrf_dynamic(%arg0: tensor<4x?x?xf64>) -> (tensor<4x?x?xf64>, tensor<4x?xf64>, tensor<4xi32>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[TAU:.*]], %[[INFO:.*]] = enzymexla.lapack.geqrf %arg0 : (tensor<4x?x?xf64>) -> (tensor<4x?x?xf64>, tensor<4x?xf64>, tensor<4xi32>)
// CHECK-NEXT:    return %[[OUT]], %[[TAU]], %[[INFO]] : tensor<4x?x?xf64>, tensor<4x?xf64>, tensor<4xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_geqrf_square_0(%arg0: tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xf64>, tensor<i32>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[TAU:.*]], %[[INFO:.*]] = enzymexla.lapack.geqrf %arg0 : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xf64>, tensor<i32>)
// CHECK-NEXT:    return %[[OUT]], %[[TAU]], %[[INFO]] : tensor<2x2xf64>, tensor<2xf64>, tensor<i32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_geqrf_square_1(%arg0: tensor<0x2x2xf64>) -> (tensor<0x2x2xf64>, tensor<0x2xf64>, tensor<0xi32>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[TAU:.*]], %[[INFO:.*]] = enzymexla.lapack.geqrf %arg0 : (tensor<0x2x2xf64>) -> (tensor<0x2x2xf64>, tensor<0x2xf64>, tensor<0xi32>)
// CHECK-NEXT:    return %[[OUT]], %[[TAU]], %[[INFO]] : tensor<0x2x2xf64>, tensor<0x2xf64>, tensor<0xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_geqrf_attr(%arg0: tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2xf64>, tensor<4xi32>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[TAU:.*]], %[[INFO:.*]] = enzymexla.lapack.geqrf %arg0 {foo = "bar"} : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2xf64>, tensor<4xi32>)
// CHECK-NEXT:    return %[[OUT]], %[[TAU]], %[[INFO]] : tensor<4x2x2xf64>, tensor<4x2xf64>, tensor<4xi32>
// CHECK-NEXT:  }
