// RUN: enzymexlamlir-opt %s --enzyme-batch | FileCheck %s

module {
  func.func private @potrf_square(%arg0: tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<i32>) {
    %out, %info = enzymexla.lapack.potrf %arg0 <{uplo = #enzymexla.uplo<L>}> : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<i32>)
    return %out, %info : tensor<2x2xf64>, tensor<i32>
  }

  func.func private @potrf_two_batch_dims(%arg0: tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<i32>) {
    %out, %info = enzymexla.lapack.potrf %arg0 <{uplo = #enzymexla.uplo<L>}> : (tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<i32>)
    return %out, %info : tensor<4x4xf32>, tensor<i32>
  }

  func.func private @potrf_already_batched(%arg0: tensor<3x4x4xf64>) -> (tensor<3x4x4xf64>, tensor<3xi64>) {
    %out, %info = enzymexla.lapack.potrf %arg0 <{uplo = #enzymexla.uplo<L>}> : (tensor<3x4x4xf64>) -> (tensor<3x4x4xf64>, tensor<3xi64>)
    return %out, %info : tensor<3x4x4xf64>, tensor<3xi64>
  }

  func.func private @potrf_complex(%arg0: tensor<2x2xcomplex<f64>>) -> (tensor<2x2xcomplex<f64>>, tensor<i32>) {
    %out, %info = enzymexla.lapack.potrf %arg0 <{uplo = #enzymexla.uplo<L>}> : (tensor<2x2xcomplex<f64>>) -> (tensor<2x2xcomplex<f64>>, tensor<i32>)
    return %out, %info : tensor<2x2xcomplex<f64>>, tensor<i32>
  }

  func.func private @potrf_dynamic(%arg0: tensor<?x?xf64>) -> (tensor<?x?xf64>, tensor<i32>) {
    %out, %info = enzymexla.lapack.potrf %arg0 <{uplo = #enzymexla.uplo<L>}> : (tensor<?x?xf64>) -> (tensor<?x?xf64>, tensor<i32>)
    return %out, %info : tensor<?x?xf64>, tensor<i32>
  }

  func.func private @potrf_upper(%arg0: tensor<4x4xf64>) -> (tensor<4x4xf64>, tensor<i32>) {
    %out, %info = enzymexla.lapack.potrf %arg0 <{uplo = #enzymexla.uplo<U>}> : (tensor<4x4xf64>) -> (tensor<4x4xf64>, tensor<i32>)
    return %out, %info : tensor<4x4xf64>, tensor<i32>
  }

  func.func private @potrf_attr(%arg0: tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<i32>) {
    %out, %info = enzymexla.lapack.potrf %arg0 <{uplo = #enzymexla.uplo<L>}> {foo = "bar"} : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<i32>)
    return %out, %info : tensor<2x2xf64>, tensor<i32>
  }

  func.func @main(
      %arg0: tensor<4x2x2xf64>,
      %arg1: tensor<2x3x4x4xf32>,
      %arg2: tensor<5x3x4x4xf64>,
      %arg3: tensor<4x2x2xcomplex<f64>>,
      %arg4: tensor<4x?x?xf64>,
      %arg5: tensor<2x2xf64>,
      %arg6: tensor<0x2x2xf64>,
      %arg7: tensor<4x4x4xf64>,
      %arg8: tensor<4x2x2xf64>) -> (
      tensor<4x2x2xf64>,
      tensor<2x3xi32>,
      tensor<5x3x4x4xf64>,
      tensor<4xi32>,
      tensor<4x?x?xf64>,
      tensor<i32>,
      tensor<0x2x2xf64>,
      tensor<4xi32>,
      tensor<4x2x2xf64>) {
    %0:2 = enzyme.batch @potrf_square(%arg0) <{batch_shape = array<i64: 4>}> : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4xi32>)
    %1:2 = enzyme.batch @potrf_two_batch_dims(%arg1) <{batch_shape = array<i64: 2, 3>}> : (tensor<2x3x4x4xf32>) -> (tensor<2x3x4x4xf32>, tensor<2x3xi32>)
    %2:2 = enzyme.batch @potrf_already_batched(%arg2) <{batch_shape = array<i64: 5>}> : (tensor<5x3x4x4xf64>) -> (tensor<5x3x4x4xf64>, tensor<5x3xi64>)
    %3:2 = enzyme.batch @potrf_complex(%arg3) <{batch_shape = array<i64: 4>}> : (tensor<4x2x2xcomplex<f64>>) -> (tensor<4x2x2xcomplex<f64>>, tensor<4xi32>)
    %4:2 = enzyme.batch @potrf_dynamic(%arg4) <{batch_shape = array<i64: 4>}> : (tensor<4x?x?xf64>) -> (tensor<4x?x?xf64>, tensor<4xi32>)
    %5:2 = enzyme.batch @potrf_square(%arg5) <{batch_shape = array<i64>}> : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<i32>)
    %6:2 = enzyme.batch @potrf_square(%arg6) <{batch_shape = array<i64: 0>}> : (tensor<0x2x2xf64>) -> (tensor<0x2x2xf64>, tensor<0xi32>)
    %7:2 = enzyme.batch @potrf_upper(%arg7) <{batch_shape = array<i64: 4>}> : (tensor<4x4x4xf64>) -> (tensor<4x4x4xf64>, tensor<4xi32>)
    %8:2 = enzyme.batch @potrf_attr(%arg8) <{batch_shape = array<i64: 4>}> : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4xi32>)
    return %0#0, %1#1, %2#0, %3#1, %4#0, %5#1, %6#0, %7#1, %8#0 : tensor<4x2x2xf64>, tensor<2x3xi32>, tensor<5x3x4x4xf64>, tensor<4xi32>, tensor<4x?x?xf64>, tensor<i32>, tensor<0x2x2xf64>, tensor<4xi32>, tensor<4x2x2xf64>
  }
}

// CHECK-LABEL: func.func @main(
// CHECK-NEXT:    %[[R0:.*]]:2 = call @batched_potrf_square(%arg0) : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4xi32>)
// CHECK-NEXT:    %[[R1:.*]]:2 = call @batched_potrf_two_batch_dims(%arg1) : (tensor<2x3x4x4xf32>) -> (tensor<2x3x4x4xf32>, tensor<2x3xi32>)
// CHECK-NEXT:    %[[R2:.*]]:2 = call @batched_potrf_already_batched(%arg2) : (tensor<5x3x4x4xf64>) -> (tensor<5x3x4x4xf64>, tensor<5x3xi64>)
// CHECK-NEXT:    %[[R3:.*]]:2 = call @batched_potrf_complex(%arg3) : (tensor<4x2x2xcomplex<f64>>) -> (tensor<4x2x2xcomplex<f64>>, tensor<4xi32>)
// CHECK-NEXT:    %[[R4:.*]]:2 = call @batched_potrf_dynamic(%arg4) : (tensor<4x?x?xf64>) -> (tensor<4x?x?xf64>, tensor<4xi32>)
// CHECK-NEXT:    %[[R5:.*]]:2 = call @batched_potrf_square_0(%arg5) : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<i32>)
// CHECK-NEXT:    %[[R6:.*]]:2 = call @batched_potrf_square_1(%arg6) : (tensor<0x2x2xf64>) -> (tensor<0x2x2xf64>, tensor<0xi32>)
// CHECK-NEXT:    %[[R7:.*]]:2 = call @batched_potrf_upper(%arg7) : (tensor<4x4x4xf64>) -> (tensor<4x4x4xf64>, tensor<4xi32>)
// CHECK-NEXT:    %[[R8:.*]]:2 = call @batched_potrf_attr(%arg8) : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4xi32>)
// CHECK-NEXT:    return %[[R0]]#0, %[[R1]]#1, %[[R2]]#0, %[[R3]]#1, %[[R4]]#0, %[[R5]]#1, %[[R6]]#0, %[[R7]]#1, %[[R8]]#0 :

// CHECK-LABEL: func.func private @batched_potrf_square(%arg0: tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4xi32>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[INFO:.*]] = enzymexla.lapack.potrf %arg0 <uplo = L> : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4xi32>)
// CHECK-NEXT:    return %[[OUT]], %[[INFO]] : tensor<4x2x2xf64>, tensor<4xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_potrf_two_batch_dims(%arg0: tensor<2x3x4x4xf32>) -> (tensor<2x3x4x4xf32>, tensor<2x3xi32>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[INFO:.*]] = enzymexla.lapack.potrf %arg0 <uplo = L> : (tensor<2x3x4x4xf32>) -> (tensor<2x3x4x4xf32>, tensor<2x3xi32>)
// CHECK-NEXT:    return %[[OUT]], %[[INFO]] : tensor<2x3x4x4xf32>, tensor<2x3xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_potrf_already_batched(%arg0: tensor<5x3x4x4xf64>) -> (tensor<5x3x4x4xf64>, tensor<5x3xi64>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[INFO:.*]] = enzymexla.lapack.potrf %arg0 <uplo = L> : (tensor<5x3x4x4xf64>) -> (tensor<5x3x4x4xf64>, tensor<5x3xi64>)
// CHECK-NEXT:    return %[[OUT]], %[[INFO]] : tensor<5x3x4x4xf64>, tensor<5x3xi64>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_potrf_complex(%arg0: tensor<4x2x2xcomplex<f64>>) -> (tensor<4x2x2xcomplex<f64>>, tensor<4xi32>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[INFO:.*]] = enzymexla.lapack.potrf %arg0 <uplo = L> : (tensor<4x2x2xcomplex<f64>>) -> (tensor<4x2x2xcomplex<f64>>, tensor<4xi32>)
// CHECK-NEXT:    return %[[OUT]], %[[INFO]] : tensor<4x2x2xcomplex<f64>>, tensor<4xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_potrf_dynamic(%arg0: tensor<4x?x?xf64>) -> (tensor<4x?x?xf64>, tensor<4xi32>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[INFO:.*]] = enzymexla.lapack.potrf %arg0 <uplo = L> : (tensor<4x?x?xf64>) -> (tensor<4x?x?xf64>, tensor<4xi32>)
// CHECK-NEXT:    return %[[OUT]], %[[INFO]] : tensor<4x?x?xf64>, tensor<4xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_potrf_square_0(%arg0: tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<i32>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[INFO:.*]] = enzymexla.lapack.potrf %arg0 <uplo = L> : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<i32>)
// CHECK-NEXT:    return %[[OUT]], %[[INFO]] : tensor<2x2xf64>, tensor<i32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_potrf_square_1(%arg0: tensor<0x2x2xf64>) -> (tensor<0x2x2xf64>, tensor<0xi32>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[INFO:.*]] = enzymexla.lapack.potrf %arg0 <uplo = L> : (tensor<0x2x2xf64>) -> (tensor<0x2x2xf64>, tensor<0xi32>)
// CHECK-NEXT:    return %[[OUT]], %[[INFO]] : tensor<0x2x2xf64>, tensor<0xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_potrf_upper(%arg0: tensor<4x4x4xf64>) -> (tensor<4x4x4xf64>, tensor<4xi32>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[INFO:.*]] = enzymexla.lapack.potrf %arg0 <uplo = U> : (tensor<4x4x4xf64>) -> (tensor<4x4x4xf64>, tensor<4xi32>)
// CHECK-NEXT:    return %[[OUT]], %[[INFO]] : tensor<4x4x4xf64>, tensor<4xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_potrf_attr(%arg0: tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4xi32>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[INFO:.*]] = enzymexla.lapack.potrf %arg0 <uplo = L> {foo = "bar"} : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4xi32>)
// CHECK-NEXT:    return %[[OUT]], %[[INFO]] : tensor<4x2x2xf64>, tensor<4xi32>
// CHECK-NEXT:  }
