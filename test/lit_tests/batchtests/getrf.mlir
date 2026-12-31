// RUN: enzymexlamlir-opt %s --enzyme-batch | FileCheck %s

module {
  func.func private @getrf_square(%arg0: tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xi32>, tensor<2xi32>, tensor<i32>) {
    %out, %piv, %perm, %info = enzymexla.lapack.getrf %arg0 : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xi32>, tensor<2xi32>, tensor<i32>)
    return %out, %piv, %perm, %info : tensor<2x2xf64>, tensor<2xi32>, tensor<2xi32>, tensor<i32>
  }

  func.func private @getrf_tall(%arg0: tensor<6x4xf32>) -> (tensor<6x4xf32>, tensor<4xi32>, tensor<6xi32>, tensor<i32>) {
    %out, %piv, %perm, %info = enzymexla.lapack.getrf %arg0 : (tensor<6x4xf32>) -> (tensor<6x4xf32>, tensor<4xi32>, tensor<6xi32>, tensor<i32>)
    return %out, %piv, %perm, %info : tensor<6x4xf32>, tensor<4xi32>, tensor<6xi32>, tensor<i32>
  }

  func.func private @getrf_already_batched_wide(%arg0: tensor<3x4x6xf64>) -> (tensor<3x4x6xf64>, tensor<3x4xi64>, tensor<3x4xi64>, tensor<3xi64>) {
    %out, %piv, %perm, %info = enzymexla.lapack.getrf %arg0 : (tensor<3x4x6xf64>) -> (tensor<3x4x6xf64>, tensor<3x4xi64>, tensor<3x4xi64>, tensor<3xi64>)
    return %out, %piv, %perm, %info : tensor<3x4x6xf64>, tensor<3x4xi64>, tensor<3x4xi64>, tensor<3xi64>
  }

  func.func private @getrf_complex(%arg0: tensor<2x2xcomplex<f64>>) -> (tensor<2x2xcomplex<f64>>, tensor<2xi32>, tensor<2xi32>, tensor<i32>) {
    %out, %piv, %perm, %info = enzymexla.lapack.getrf %arg0 : (tensor<2x2xcomplex<f64>>) -> (tensor<2x2xcomplex<f64>>, tensor<2xi32>, tensor<2xi32>, tensor<i32>)
    return %out, %piv, %perm, %info : tensor<2x2xcomplex<f64>>, tensor<2xi32>, tensor<2xi32>, tensor<i32>
  }

  func.func private @getrf_dynamic(%arg0: tensor<?x?xf64>) -> (tensor<?x?xf64>, tensor<?xi32>, tensor<?xi32>, tensor<i32>) {
    %out, %piv, %perm, %info = enzymexla.lapack.getrf %arg0 : (tensor<?x?xf64>) -> (tensor<?x?xf64>, tensor<?xi32>, tensor<?xi32>, tensor<i32>)
    return %out, %piv, %perm, %info : tensor<?x?xf64>, tensor<?xi32>, tensor<?xi32>, tensor<i32>
  }

  func.func private @getrf_attr(%arg0: tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xi32>, tensor<2xi32>, tensor<i32>) {
    %out, %piv, %perm, %info = enzymexla.lapack.getrf %arg0 {foo = "bar"} : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xi32>, tensor<2xi32>, tensor<i32>)
    return %out, %piv, %perm, %info : tensor<2x2xf64>, tensor<2xi32>, tensor<2xi32>, tensor<i32>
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
      tensor<2x3x4xi32>,
      tensor<5x3x4xi64>,
      tensor<4xi32>,
      tensor<4x?x?xf64>,
      tensor<2xi32>,
      tensor<0x2xi32>,
      tensor<4xi32>) {
    %0:4 = enzyme.batch @getrf_square(%arg0) <{batch_shape = array<i64: 4>}> : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2xi32>, tensor<4x2xi32>, tensor<4xi32>)
    %1:4 = enzyme.batch @getrf_tall(%arg1) <{batch_shape = array<i64: 2, 3>}> : (tensor<2x3x6x4xf32>) -> (tensor<2x3x6x4xf32>, tensor<2x3x4xi32>, tensor<2x3x6xi32>, tensor<2x3xi32>)
    %2:4 = enzyme.batch @getrf_already_batched_wide(%arg2) <{batch_shape = array<i64: 5>}> : (tensor<5x3x4x6xf64>) -> (tensor<5x3x4x6xf64>, tensor<5x3x4xi64>, tensor<5x3x4xi64>, tensor<5x3xi64>)
    %3:4 = enzyme.batch @getrf_complex(%arg3) <{batch_shape = array<i64: 4>}> : (tensor<4x2x2xcomplex<f64>>) -> (tensor<4x2x2xcomplex<f64>>, tensor<4x2xi32>, tensor<4x2xi32>, tensor<4xi32>)
    %4:4 = enzyme.batch @getrf_dynamic(%arg4) <{batch_shape = array<i64: 4>}> : (tensor<4x?x?xf64>) -> (tensor<4x?x?xf64>, tensor<4x?xi32>, tensor<4x?xi32>, tensor<4xi32>)
    %5:4 = enzyme.batch @getrf_square(%arg5) <{batch_shape = array<i64>}> : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xi32>, tensor<2xi32>, tensor<i32>)
    %6:4 = enzyme.batch @getrf_square(%arg6) <{batch_shape = array<i64: 0>}> : (tensor<0x2x2xf64>) -> (tensor<0x2x2xf64>, tensor<0x2xi32>, tensor<0x2xi32>, tensor<0xi32>)
    %7:4 = enzyme.batch @getrf_attr(%arg7) <{batch_shape = array<i64: 4>}> : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2xi32>, tensor<4x2xi32>, tensor<4xi32>)
    return %0#0, %1#1, %2#2, %3#3, %4#0, %5#1, %6#2, %7#3 : tensor<4x2x2xf64>, tensor<2x3x4xi32>, tensor<5x3x4xi64>, tensor<4xi32>, tensor<4x?x?xf64>, tensor<2xi32>, tensor<0x2xi32>, tensor<4xi32>
  }
}

// CHECK-LABEL: func.func @main(
// CHECK-NEXT:    %[[R0:.*]]:4 = call @batched_getrf_square(%arg0) : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2xi32>, tensor<4x2xi32>, tensor<4xi32>)
// CHECK-NEXT:    %[[R1:.*]]:4 = call @batched_getrf_tall(%arg1) : (tensor<2x3x6x4xf32>) -> (tensor<2x3x6x4xf32>, tensor<2x3x4xi32>, tensor<2x3x6xi32>, tensor<2x3xi32>)
// CHECK-NEXT:    %[[R2:.*]]:4 = call @batched_getrf_already_batched_wide(%arg2) : (tensor<5x3x4x6xf64>) -> (tensor<5x3x4x6xf64>, tensor<5x3x4xi64>, tensor<5x3x4xi64>, tensor<5x3xi64>)
// CHECK-NEXT:    %[[R3:.*]]:4 = call @batched_getrf_complex(%arg3) : (tensor<4x2x2xcomplex<f64>>) -> (tensor<4x2x2xcomplex<f64>>, tensor<4x2xi32>, tensor<4x2xi32>, tensor<4xi32>)
// CHECK-NEXT:    %[[R4:.*]]:4 = call @batched_getrf_dynamic(%arg4) : (tensor<4x?x?xf64>) -> (tensor<4x?x?xf64>, tensor<4x?xi32>, tensor<4x?xi32>, tensor<4xi32>)
// CHECK-NEXT:    %[[R5:.*]]:4 = call @batched_getrf_square_0(%arg5) : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xi32>, tensor<2xi32>, tensor<i32>)
// CHECK-NEXT:    %[[R6:.*]]:4 = call @batched_getrf_square_1(%arg6) : (tensor<0x2x2xf64>) -> (tensor<0x2x2xf64>, tensor<0x2xi32>, tensor<0x2xi32>, tensor<0xi32>)
// CHECK-NEXT:    %[[R7:.*]]:4 = call @batched_getrf_attr(%arg7) : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2xi32>, tensor<4x2xi32>, tensor<4xi32>)
// CHECK-NEXT:    return %[[R0]]#0, %[[R1]]#1, %[[R2]]#2, %[[R3]]#3, %[[R4]]#0, %[[R5]]#1, %[[R6]]#2, %[[R7]]#3 :

// CHECK-LABEL: func.func private @batched_getrf_square(%arg0: tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2xi32>, tensor<4x2xi32>, tensor<4xi32>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[PIV:.*]], %[[PERM:.*]], %[[INFO:.*]] = enzymexla.lapack.getrf %arg0 : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2xi32>, tensor<4x2xi32>, tensor<4xi32>)
// CHECK-NEXT:    return %[[OUT]], %[[PIV]], %[[PERM]], %[[INFO]] : tensor<4x2x2xf64>, tensor<4x2xi32>, tensor<4x2xi32>, tensor<4xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_getrf_tall(%arg0: tensor<2x3x6x4xf32>) -> (tensor<2x3x6x4xf32>, tensor<2x3x4xi32>, tensor<2x3x6xi32>, tensor<2x3xi32>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[PIV:.*]], %[[PERM:.*]], %[[INFO:.*]] = enzymexla.lapack.getrf %arg0 : (tensor<2x3x6x4xf32>) -> (tensor<2x3x6x4xf32>, tensor<2x3x4xi32>, tensor<2x3x6xi32>, tensor<2x3xi32>)
// CHECK-NEXT:    return %[[OUT]], %[[PIV]], %[[PERM]], %[[INFO]] : tensor<2x3x6x4xf32>, tensor<2x3x4xi32>, tensor<2x3x6xi32>, tensor<2x3xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_getrf_already_batched_wide(%arg0: tensor<5x3x4x6xf64>) -> (tensor<5x3x4x6xf64>, tensor<5x3x4xi64>, tensor<5x3x4xi64>, tensor<5x3xi64>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[PIV:.*]], %[[PERM:.*]], %[[INFO:.*]] = enzymexla.lapack.getrf %arg0 : (tensor<5x3x4x6xf64>) -> (tensor<5x3x4x6xf64>, tensor<5x3x4xi64>, tensor<5x3x4xi64>, tensor<5x3xi64>)
// CHECK-NEXT:    return %[[OUT]], %[[PIV]], %[[PERM]], %[[INFO]] : tensor<5x3x4x6xf64>, tensor<5x3x4xi64>, tensor<5x3x4xi64>, tensor<5x3xi64>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_getrf_complex(%arg0: tensor<4x2x2xcomplex<f64>>) -> (tensor<4x2x2xcomplex<f64>>, tensor<4x2xi32>, tensor<4x2xi32>, tensor<4xi32>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[PIV:.*]], %[[PERM:.*]], %[[INFO:.*]] = enzymexla.lapack.getrf %arg0 : (tensor<4x2x2xcomplex<f64>>) -> (tensor<4x2x2xcomplex<f64>>, tensor<4x2xi32>, tensor<4x2xi32>, tensor<4xi32>)
// CHECK-NEXT:    return %[[OUT]], %[[PIV]], %[[PERM]], %[[INFO]] : tensor<4x2x2xcomplex<f64>>, tensor<4x2xi32>, tensor<4x2xi32>, tensor<4xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_getrf_dynamic(%arg0: tensor<4x?x?xf64>) -> (tensor<4x?x?xf64>, tensor<4x?xi32>, tensor<4x?xi32>, tensor<4xi32>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[PIV:.*]], %[[PERM:.*]], %[[INFO:.*]] = enzymexla.lapack.getrf %arg0 : (tensor<4x?x?xf64>) -> (tensor<4x?x?xf64>, tensor<4x?xi32>, tensor<4x?xi32>, tensor<4xi32>)
// CHECK-NEXT:    return %[[OUT]], %[[PIV]], %[[PERM]], %[[INFO]] : tensor<4x?x?xf64>, tensor<4x?xi32>, tensor<4x?xi32>, tensor<4xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_getrf_square_0(%arg0: tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xi32>, tensor<2xi32>, tensor<i32>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[PIV:.*]], %[[PERM:.*]], %[[INFO:.*]] = enzymexla.lapack.getrf %arg0 : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xi32>, tensor<2xi32>, tensor<i32>)
// CHECK-NEXT:    return %[[OUT]], %[[PIV]], %[[PERM]], %[[INFO]] : tensor<2x2xf64>, tensor<2xi32>, tensor<2xi32>, tensor<i32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_getrf_square_1(%arg0: tensor<0x2x2xf64>) -> (tensor<0x2x2xf64>, tensor<0x2xi32>, tensor<0x2xi32>, tensor<0xi32>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[PIV:.*]], %[[PERM:.*]], %[[INFO:.*]] = enzymexla.lapack.getrf %arg0 : (tensor<0x2x2xf64>) -> (tensor<0x2x2xf64>, tensor<0x2xi32>, tensor<0x2xi32>, tensor<0xi32>)
// CHECK-NEXT:    return %[[OUT]], %[[PIV]], %[[PERM]], %[[INFO]] : tensor<0x2x2xf64>, tensor<0x2xi32>, tensor<0x2xi32>, tensor<0xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_getrf_attr(%arg0: tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2xi32>, tensor<4x2xi32>, tensor<4xi32>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[PIV:.*]], %[[PERM:.*]], %[[INFO:.*]] = enzymexla.lapack.getrf %arg0 {foo = "bar"} : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2xi32>, tensor<4x2xi32>, tensor<4xi32>)
// CHECK-NEXT:    return %[[OUT]], %[[PIV]], %[[PERM]], %[[INFO]] : tensor<4x2x2xf64>, tensor<4x2xi32>, tensor<4x2xi32>, tensor<4xi32>
// CHECK-NEXT:  }
