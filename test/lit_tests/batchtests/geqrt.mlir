// RUN: enzymexlamlir-opt %s --enzyme-batch | FileCheck %s

module {
  func.func private @geqrt_square(%arg0: tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2x2xf64>, tensor<i32>) {
    %out, %t, %info = enzymexla.lapack.geqrt %arg0 : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2x2xf64>, tensor<i32>)
    return %out, %t, %info : tensor<2x2xf64>, tensor<2x2xf64>, tensor<i32>
  }

  func.func private @geqrt_tall(%arg0: tensor<6x4xf32>) -> (tensor<6x4xf32>, tensor<4x4xf32>, tensor<i32>) {
    %out, %t, %info = enzymexla.lapack.geqrt %arg0 : (tensor<6x4xf32>) -> (tensor<6x4xf32>, tensor<4x4xf32>, tensor<i32>)
    return %out, %t, %info : tensor<6x4xf32>, tensor<4x4xf32>, tensor<i32>
  }

  func.func private @geqrt_already_batched_wide(%arg0: tensor<3x4x6xf64>) -> (tensor<3x4x6xf64>, tensor<3x4x4xf64>, tensor<3xi64>) {
    %out, %t, %info = enzymexla.lapack.geqrt %arg0 : (tensor<3x4x6xf64>) -> (tensor<3x4x6xf64>, tensor<3x4x4xf64>, tensor<3xi64>)
    return %out, %t, %info : tensor<3x4x6xf64>, tensor<3x4x4xf64>, tensor<3xi64>
  }

  func.func private @geqrt_complex(%arg0: tensor<2x2xcomplex<f64>>) -> (tensor<2x2xcomplex<f64>>, tensor<2x2xcomplex<f64>>, tensor<i32>) {
    %out, %t, %info = enzymexla.lapack.geqrt %arg0 : (tensor<2x2xcomplex<f64>>) -> (tensor<2x2xcomplex<f64>>, tensor<2x2xcomplex<f64>>, tensor<i32>)
    return %out, %t, %info : tensor<2x2xcomplex<f64>>, tensor<2x2xcomplex<f64>>, tensor<i32>
  }

  func.func private @geqrt_dynamic(%arg0: tensor<?x?xf64>) -> (tensor<?x?xf64>, tensor<?x?xf64>, tensor<i32>) {
    %out, %t, %info = enzymexla.lapack.geqrt %arg0 : (tensor<?x?xf64>) -> (tensor<?x?xf64>, tensor<?x?xf64>, tensor<i32>)
    return %out, %t, %info : tensor<?x?xf64>, tensor<?x?xf64>, tensor<i32>
  }

  func.func private @geqrt_blocksize(%arg0: tensor<6x4xf64>) -> (tensor<6x4xf64>, tensor<2x4xf64>, tensor<i32>) {
    %out, %t, %info = enzymexla.lapack.geqrt %arg0 <{blocksize = 2 : i64}> : (tensor<6x4xf64>) -> (tensor<6x4xf64>, tensor<2x4xf64>, tensor<i32>)
    return %out, %t, %info : tensor<6x4xf64>, tensor<2x4xf64>, tensor<i32>
  }

  func.func private @geqrt_attr(%arg0: tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2x2xf64>, tensor<i32>) {
    %out, %t, %info = enzymexla.lapack.geqrt %arg0 {foo = "bar"} : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2x2xf64>, tensor<i32>)
    return %out, %t, %info : tensor<2x2xf64>, tensor<2x2xf64>, tensor<i32>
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
      %arg8: tensor<4x2x2xf64>) -> (
      tensor<4x2x2xf64>,
      tensor<2x3x4x4xf32>,
      tensor<5x3xi64>,
      tensor<4x2x2xcomplex<f64>>,
      tensor<4x?x?xf64>,
      tensor<i32>,
      tensor<0x2x2xf64>,
      tensor<4x2x4xf64>,
      tensor<4xi32>) {
    %0:3 = enzyme.batch @geqrt_square(%arg0) <{batch_shape = array<i64: 4>}> : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2x2xf64>, tensor<4xi32>)
    %1:3 = enzyme.batch @geqrt_tall(%arg1) <{batch_shape = array<i64: 2, 3>}> : (tensor<2x3x6x4xf32>) -> (tensor<2x3x6x4xf32>, tensor<2x3x4x4xf32>, tensor<2x3xi32>)
    %2:3 = enzyme.batch @geqrt_already_batched_wide(%arg2) <{batch_shape = array<i64: 5>}> : (tensor<5x3x4x6xf64>) -> (tensor<5x3x4x6xf64>, tensor<5x3x4x4xf64>, tensor<5x3xi64>)
    %3:3 = enzyme.batch @geqrt_complex(%arg3) <{batch_shape = array<i64: 4>}> : (tensor<4x2x2xcomplex<f64>>) -> (tensor<4x2x2xcomplex<f64>>, tensor<4x2x2xcomplex<f64>>, tensor<4xi32>)
    %4:3 = enzyme.batch @geqrt_dynamic(%arg4) <{batch_shape = array<i64: 4>}> : (tensor<4x?x?xf64>) -> (tensor<4x?x?xf64>, tensor<4x?x?xf64>, tensor<4xi32>)
    %5:3 = enzyme.batch @geqrt_square(%arg5) <{batch_shape = array<i64>}> : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2x2xf64>, tensor<i32>)
    %6:3 = enzyme.batch @geqrt_square(%arg6) <{batch_shape = array<i64: 0>}> : (tensor<0x2x2xf64>) -> (tensor<0x2x2xf64>, tensor<0x2x2xf64>, tensor<0xi32>)
    %7:3 = enzyme.batch @geqrt_blocksize(%arg7) <{batch_shape = array<i64: 4>}> : (tensor<4x6x4xf64>) -> (tensor<4x6x4xf64>, tensor<4x2x4xf64>, tensor<4xi32>)
    %8:3 = enzyme.batch @geqrt_attr(%arg8) <{batch_shape = array<i64: 4>}> : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2x2xf64>, tensor<4xi32>)
    return %0#0, %1#1, %2#2, %3#0, %4#1, %5#2, %6#0, %7#1, %8#2 : tensor<4x2x2xf64>, tensor<2x3x4x4xf32>, tensor<5x3xi64>, tensor<4x2x2xcomplex<f64>>, tensor<4x?x?xf64>, tensor<i32>, tensor<0x2x2xf64>, tensor<4x2x4xf64>, tensor<4xi32>
  }
}

// CHECK-LABEL: func.func @main(
// CHECK-NEXT:    %[[R0:.*]]:3 = call @batched_geqrt_square(%arg0) : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2x2xf64>, tensor<4xi32>)
// CHECK-NEXT:    %[[R1:.*]]:3 = call @batched_geqrt_tall(%arg1) : (tensor<2x3x6x4xf32>) -> (tensor<2x3x6x4xf32>, tensor<2x3x4x4xf32>, tensor<2x3xi32>)
// CHECK-NEXT:    %[[R2:.*]]:3 = call @batched_geqrt_already_batched_wide(%arg2) : (tensor<5x3x4x6xf64>) -> (tensor<5x3x4x6xf64>, tensor<5x3x4x4xf64>, tensor<5x3xi64>)
// CHECK-NEXT:    %[[R3:.*]]:3 = call @batched_geqrt_complex(%arg3) : (tensor<4x2x2xcomplex<f64>>) -> (tensor<4x2x2xcomplex<f64>>, tensor<4x2x2xcomplex<f64>>, tensor<4xi32>)
// CHECK-NEXT:    %[[R4:.*]]:3 = call @batched_geqrt_dynamic(%arg4) : (tensor<4x?x?xf64>) -> (tensor<4x?x?xf64>, tensor<4x?x?xf64>, tensor<4xi32>)
// CHECK-NEXT:    %[[R5:.*]]:3 = call @batched_geqrt_square_0(%arg5) : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2x2xf64>, tensor<i32>)
// CHECK-NEXT:    %[[R6:.*]]:3 = call @batched_geqrt_square_1(%arg6) : (tensor<0x2x2xf64>) -> (tensor<0x2x2xf64>, tensor<0x2x2xf64>, tensor<0xi32>)
// CHECK-NEXT:    %[[R7:.*]]:3 = call @batched_geqrt_blocksize(%arg7) : (tensor<4x6x4xf64>) -> (tensor<4x6x4xf64>, tensor<4x2x4xf64>, tensor<4xi32>)
// CHECK-NEXT:    %[[R8:.*]]:3 = call @batched_geqrt_attr(%arg8) : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2x2xf64>, tensor<4xi32>)
// CHECK-NEXT:    return %[[R0]]#0, %[[R1]]#1, %[[R2]]#2, %[[R3]]#0, %[[R4]]#1, %[[R5]]#2, %[[R6]]#0, %[[R7]]#1, %[[R8]]#2 :

// CHECK-LABEL: func.func private @batched_geqrt_square(%arg0: tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2x2xf64>, tensor<4xi32>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[T:.*]], %[[INFO:.*]] = enzymexla.lapack.geqrt %arg0 : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2x2xf64>, tensor<4xi32>)
// CHECK-NEXT:    return %[[OUT]], %[[T]], %[[INFO]] : tensor<4x2x2xf64>, tensor<4x2x2xf64>, tensor<4xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_geqrt_tall(%arg0: tensor<2x3x6x4xf32>) -> (tensor<2x3x6x4xf32>, tensor<2x3x4x4xf32>, tensor<2x3xi32>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[T:.*]], %[[INFO:.*]] = enzymexla.lapack.geqrt %arg0 : (tensor<2x3x6x4xf32>) -> (tensor<2x3x6x4xf32>, tensor<2x3x4x4xf32>, tensor<2x3xi32>)
// CHECK-NEXT:    return %[[OUT]], %[[T]], %[[INFO]] : tensor<2x3x6x4xf32>, tensor<2x3x4x4xf32>, tensor<2x3xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_geqrt_already_batched_wide(%arg0: tensor<5x3x4x6xf64>) -> (tensor<5x3x4x6xf64>, tensor<5x3x4x4xf64>, tensor<5x3xi64>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[T:.*]], %[[INFO:.*]] = enzymexla.lapack.geqrt %arg0 : (tensor<5x3x4x6xf64>) -> (tensor<5x3x4x6xf64>, tensor<5x3x4x4xf64>, tensor<5x3xi64>)
// CHECK-NEXT:    return %[[OUT]], %[[T]], %[[INFO]] : tensor<5x3x4x6xf64>, tensor<5x3x4x4xf64>, tensor<5x3xi64>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_geqrt_complex(%arg0: tensor<4x2x2xcomplex<f64>>) -> (tensor<4x2x2xcomplex<f64>>, tensor<4x2x2xcomplex<f64>>, tensor<4xi32>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[T:.*]], %[[INFO:.*]] = enzymexla.lapack.geqrt %arg0 : (tensor<4x2x2xcomplex<f64>>) -> (tensor<4x2x2xcomplex<f64>>, tensor<4x2x2xcomplex<f64>>, tensor<4xi32>)
// CHECK-NEXT:    return %[[OUT]], %[[T]], %[[INFO]] : tensor<4x2x2xcomplex<f64>>, tensor<4x2x2xcomplex<f64>>, tensor<4xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_geqrt_dynamic(%arg0: tensor<4x?x?xf64>) -> (tensor<4x?x?xf64>, tensor<4x?x?xf64>, tensor<4xi32>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[T:.*]], %[[INFO:.*]] = enzymexla.lapack.geqrt %arg0 : (tensor<4x?x?xf64>) -> (tensor<4x?x?xf64>, tensor<4x?x?xf64>, tensor<4xi32>)
// CHECK-NEXT:    return %[[OUT]], %[[T]], %[[INFO]] : tensor<4x?x?xf64>, tensor<4x?x?xf64>, tensor<4xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_geqrt_square_0(%arg0: tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2x2xf64>, tensor<i32>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[T:.*]], %[[INFO:.*]] = enzymexla.lapack.geqrt %arg0 : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2x2xf64>, tensor<i32>)
// CHECK-NEXT:    return %[[OUT]], %[[T]], %[[INFO]] : tensor<2x2xf64>, tensor<2x2xf64>, tensor<i32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_geqrt_square_1(%arg0: tensor<0x2x2xf64>) -> (tensor<0x2x2xf64>, tensor<0x2x2xf64>, tensor<0xi32>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[T:.*]], %[[INFO:.*]] = enzymexla.lapack.geqrt %arg0 : (tensor<0x2x2xf64>) -> (tensor<0x2x2xf64>, tensor<0x2x2xf64>, tensor<0xi32>)
// CHECK-NEXT:    return %[[OUT]], %[[T]], %[[INFO]] : tensor<0x2x2xf64>, tensor<0x2x2xf64>, tensor<0xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_geqrt_blocksize(%arg0: tensor<4x6x4xf64>) -> (tensor<4x6x4xf64>, tensor<4x2x4xf64>, tensor<4xi32>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[T:.*]], %[[INFO:.*]] = enzymexla.lapack.geqrt %arg0 <blocksize = 2{{.*}}> : (tensor<4x6x4xf64>) -> (tensor<4x6x4xf64>, tensor<4x2x4xf64>, tensor<4xi32>)
// CHECK-NEXT:    return %[[OUT]], %[[T]], %[[INFO]] : tensor<4x6x4xf64>, tensor<4x2x4xf64>, tensor<4xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_geqrt_attr(%arg0: tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2x2xf64>, tensor<4xi32>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[T:.*]], %[[INFO:.*]] = enzymexla.lapack.geqrt %arg0 {foo = "bar"} : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2x2xf64>, tensor<4xi32>)
// CHECK-NEXT:    return %[[OUT]], %[[T]], %[[INFO]] : tensor<4x2x2xf64>, tensor<4x2x2xf64>, tensor<4xi32>
// CHECK-NEXT:  }
