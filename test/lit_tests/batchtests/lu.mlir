// RUN: enzymexlamlir-opt %s --enzyme-batch | FileCheck %s
// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(enzyme-batch,lower-enzymexla-linalg{backend=cpu blas_int_width=64})" | FileCheck %s --check-prefix=LOWER

// `enzymexla.linalg.lu` has no attributes/properties and natively takes leading
// batch dimensions, batched via `LeadingBatchOpInterface` (preserving
// discardable attributes; see #152).
module {
  func.func private @lu_square(%A: tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xi32>, tensor<2xi32>, tensor<i32>) {
    %out, %piv, %perm, %info = enzymexla.linalg.lu %A : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xi32>, tensor<2xi32>, tensor<i32>)
    return %out, %piv, %perm, %info : tensor<2x2xf64>, tensor<2xi32>, tensor<2xi32>, tensor<i32>
  }

  func.func private @lu_tall(%A: tensor<6x4xf32>) -> (tensor<6x4xf32>, tensor<4xi32>, tensor<6xi32>, tensor<i32>) {
    %out, %piv, %perm, %info = enzymexla.linalg.lu %A : (tensor<6x4xf32>) -> (tensor<6x4xf32>, tensor<4xi32>, tensor<6xi32>, tensor<i32>)
    return %out, %piv, %perm, %info : tensor<6x4xf32>, tensor<4xi32>, tensor<6xi32>, tensor<i32>
  }

  func.func private @lu_already_batched_wide(%A: tensor<3x4x6xf64>) -> (tensor<3x4x6xf64>, tensor<3x4xi64>, tensor<3x4xi64>, tensor<3xi64>) {
    %out, %piv, %perm, %info = enzymexla.linalg.lu %A : (tensor<3x4x6xf64>) -> (tensor<3x4x6xf64>, tensor<3x4xi64>, tensor<3x4xi64>, tensor<3xi64>)
    return %out, %piv, %perm, %info : tensor<3x4x6xf64>, tensor<3x4xi64>, tensor<3x4xi64>, tensor<3xi64>
  }

  func.func private @lu_complex(%A: tensor<2x2xcomplex<f64>>) -> (tensor<2x2xcomplex<f64>>, tensor<2xi32>, tensor<2xi32>, tensor<i32>) {
    %out, %piv, %perm, %info = enzymexla.linalg.lu %A : (tensor<2x2xcomplex<f64>>) -> (tensor<2x2xcomplex<f64>>, tensor<2xi32>, tensor<2xi32>, tensor<i32>)
    return %out, %piv, %perm, %info : tensor<2x2xcomplex<f64>>, tensor<2xi32>, tensor<2xi32>, tensor<i32>
  }

  func.func private @lu_dynamic(%A: tensor<?x?xf64>) -> (tensor<?x?xf64>, tensor<?xi32>, tensor<?xi32>, tensor<i32>) {
    %out, %piv, %perm, %info = enzymexla.linalg.lu %A : (tensor<?x?xf64>) -> (tensor<?x?xf64>, tensor<?xi32>, tensor<?xi32>, tensor<i32>)
    return %out, %piv, %perm, %info : tensor<?x?xf64>, tensor<?xi32>, tensor<?xi32>, tensor<i32>
  }

  func.func private @lu_attr(%A: tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xi32>, tensor<2xi32>, tensor<i32>) {
    %out, %piv, %perm, %info = enzymexla.linalg.lu %A {foo = "bar"} : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xi32>, tensor<2xi32>, tensor<i32>)
    return %out, %piv, %perm, %info : tensor<2x2xf64>, tensor<2xi32>, tensor<2xi32>, tensor<i32>
  }

  func.func @main(
      %a: tensor<4x2x2xf64>,
      %b: tensor<2x3x6x4xf32>,
      %c: tensor<5x3x4x6xf64>,
      %d: tensor<4x2x2xcomplex<f64>>,
      %e: tensor<4x?x?xf64>,
      %f: tensor<2x2xf64>,
      %g: tensor<0x2x2xf64>) -> (
      tensor<4x2x2xf64>,
      tensor<2x3x4xi32>,
      tensor<5x3xi64>,
      tensor<4x2x2xcomplex<f64>>,
      tensor<4x?x?xf64>,
      tensor<2x2xf64>,
      tensor<0xi32>,
      tensor<4x2x2xf64>) {
    %0:4 = enzyme.batch @lu_square(%a) <{batch_shape = array<i64: 4>}> : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2xi32>, tensor<4x2xi32>, tensor<4xi32>)
    %1:4 = enzyme.batch @lu_tall(%b) <{batch_shape = array<i64: 2, 3>}> : (tensor<2x3x6x4xf32>) -> (tensor<2x3x6x4xf32>, tensor<2x3x4xi32>, tensor<2x3x6xi32>, tensor<2x3xi32>)
    %2:4 = enzyme.batch @lu_already_batched_wide(%c) <{batch_shape = array<i64: 5>}> : (tensor<5x3x4x6xf64>) -> (tensor<5x3x4x6xf64>, tensor<5x3x4xi64>, tensor<5x3x4xi64>, tensor<5x3xi64>)
    %3:4 = enzyme.batch @lu_complex(%d) <{batch_shape = array<i64: 4>}> : (tensor<4x2x2xcomplex<f64>>) -> (tensor<4x2x2xcomplex<f64>>, tensor<4x2xi32>, tensor<4x2xi32>, tensor<4xi32>)
    %4:4 = enzyme.batch @lu_dynamic(%e) <{batch_shape = array<i64: 4>}> : (tensor<4x?x?xf64>) -> (tensor<4x?x?xf64>, tensor<4x?xi32>, tensor<4x?xi32>, tensor<4xi32>)
    %5:4 = enzyme.batch @lu_square(%f) <{batch_shape = array<i64>}> : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xi32>, tensor<2xi32>, tensor<i32>)
    %6:4 = enzyme.batch @lu_square(%g) <{batch_shape = array<i64: 0>}> : (tensor<0x2x2xf64>) -> (tensor<0x2x2xf64>, tensor<0x2xi32>, tensor<0x2xi32>, tensor<0xi32>)
    %7:4 = enzyme.batch @lu_attr(%a) <{batch_shape = array<i64: 4>}> : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2xi32>, tensor<4x2xi32>, tensor<4xi32>)
    return %0#0, %1#1, %2#3, %3#0, %4#0, %5#0, %6#3, %7#0 : tensor<4x2x2xf64>, tensor<2x3x4xi32>, tensor<5x3xi64>, tensor<4x2x2xcomplex<f64>>, tensor<4x?x?xf64>, tensor<2x2xf64>, tensor<0xi32>, tensor<4x2x2xf64>
  }
}

// CHECK-LABEL: func.func @main(
// CHECK-NEXT:    %[[R0:.*]]:4 = call @batched_lu_square(%arg0) : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2xi32>, tensor<4x2xi32>, tensor<4xi32>)
// CHECK-NEXT:    %[[R1:.*]]:4 = call @batched_lu_tall(%arg1) : (tensor<2x3x6x4xf32>) -> (tensor<2x3x6x4xf32>, tensor<2x3x4xi32>, tensor<2x3x6xi32>, tensor<2x3xi32>)
// CHECK-NEXT:    %[[R2:.*]]:4 = call @batched_lu_already_batched_wide(%arg2) : (tensor<5x3x4x6xf64>) -> (tensor<5x3x4x6xf64>, tensor<5x3x4xi64>, tensor<5x3x4xi64>, tensor<5x3xi64>)
// CHECK-NEXT:    %[[R3:.*]]:4 = call @batched_lu_complex(%arg3) : (tensor<4x2x2xcomplex<f64>>) -> (tensor<4x2x2xcomplex<f64>>, tensor<4x2xi32>, tensor<4x2xi32>, tensor<4xi32>)
// CHECK-NEXT:    %[[R4:.*]]:4 = call @batched_lu_dynamic(%arg4) : (tensor<4x?x?xf64>) -> (tensor<4x?x?xf64>, tensor<4x?xi32>, tensor<4x?xi32>, tensor<4xi32>)
// CHECK-NEXT:    %[[R5:.*]]:4 = call @batched_lu_square_0(%arg5) : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xi32>, tensor<2xi32>, tensor<i32>)
// CHECK-NEXT:    %[[R6:.*]]:4 = call @batched_lu_square_1(%arg6) : (tensor<0x2x2xf64>) -> (tensor<0x2x2xf64>, tensor<0x2xi32>, tensor<0x2xi32>, tensor<0xi32>)
// CHECK-NEXT:    %[[R7:.*]]:4 = call @batched_lu_attr(%arg0) : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2xi32>, tensor<4x2xi32>, tensor<4xi32>)
// CHECK-NEXT:    return %[[R0]]#0, %[[R1]]#1, %[[R2]]#3, %[[R3]]#0, %[[R4]]#0, %[[R5]]#0, %[[R6]]#3, %[[R7]]#0 :

// CHECK-LABEL: func.func private @batched_lu_square(%arg0: tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2xi32>, tensor<4x2xi32>, tensor<4xi32>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[PIV:.*]], %[[PERM:.*]], %[[INFO:.*]] = enzymexla.linalg.lu %arg0 : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2xi32>, tensor<4x2xi32>, tensor<4xi32>)
// CHECK-NEXT:    return %[[OUT]], %[[PIV]], %[[PERM]], %[[INFO]] : tensor<4x2x2xf64>, tensor<4x2xi32>, tensor<4x2xi32>, tensor<4xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_lu_tall(%arg0: tensor<2x3x6x4xf32>) -> (tensor<2x3x6x4xf32>, tensor<2x3x4xi32>, tensor<2x3x6xi32>, tensor<2x3xi32>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[PIV:.*]], %[[PERM:.*]], %[[INFO:.*]] = enzymexla.linalg.lu %arg0 : (tensor<2x3x6x4xf32>) -> (tensor<2x3x6x4xf32>, tensor<2x3x4xi32>, tensor<2x3x6xi32>, tensor<2x3xi32>)
// CHECK-NEXT:    return %[[OUT]], %[[PIV]], %[[PERM]], %[[INFO]] : tensor<2x3x6x4xf32>, tensor<2x3x4xi32>, tensor<2x3x6xi32>, tensor<2x3xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_lu_already_batched_wide(%arg0: tensor<5x3x4x6xf64>) -> (tensor<5x3x4x6xf64>, tensor<5x3x4xi64>, tensor<5x3x4xi64>, tensor<5x3xi64>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[PIV:.*]], %[[PERM:.*]], %[[INFO:.*]] = enzymexla.linalg.lu %arg0 : (tensor<5x3x4x6xf64>) -> (tensor<5x3x4x6xf64>, tensor<5x3x4xi64>, tensor<5x3x4xi64>, tensor<5x3xi64>)
// CHECK-NEXT:    return %[[OUT]], %[[PIV]], %[[PERM]], %[[INFO]] : tensor<5x3x4x6xf64>, tensor<5x3x4xi64>, tensor<5x3x4xi64>, tensor<5x3xi64>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_lu_complex(%arg0: tensor<4x2x2xcomplex<f64>>) -> (tensor<4x2x2xcomplex<f64>>, tensor<4x2xi32>, tensor<4x2xi32>, tensor<4xi32>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[PIV:.*]], %[[PERM:.*]], %[[INFO:.*]] = enzymexla.linalg.lu %arg0 : (tensor<4x2x2xcomplex<f64>>) -> (tensor<4x2x2xcomplex<f64>>, tensor<4x2xi32>, tensor<4x2xi32>, tensor<4xi32>)
// CHECK-NEXT:    return %[[OUT]], %[[PIV]], %[[PERM]], %[[INFO]] : tensor<4x2x2xcomplex<f64>>, tensor<4x2xi32>, tensor<4x2xi32>, tensor<4xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_lu_dynamic(%arg0: tensor<4x?x?xf64>) -> (tensor<4x?x?xf64>, tensor<4x?xi32>, tensor<4x?xi32>, tensor<4xi32>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[PIV:.*]], %[[PERM:.*]], %[[INFO:.*]] = enzymexla.linalg.lu %arg0 : (tensor<4x?x?xf64>) -> (tensor<4x?x?xf64>, tensor<4x?xi32>, tensor<4x?xi32>, tensor<4xi32>)
// CHECK-NEXT:    return %[[OUT]], %[[PIV]], %[[PERM]], %[[INFO]] : tensor<4x?x?xf64>, tensor<4x?xi32>, tensor<4x?xi32>, tensor<4xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_lu_square_0(%arg0: tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xi32>, tensor<2xi32>, tensor<i32>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[PIV:.*]], %[[PERM:.*]], %[[INFO:.*]] = enzymexla.linalg.lu %arg0 : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xi32>, tensor<2xi32>, tensor<i32>)
// CHECK-NEXT:    return %[[OUT]], %[[PIV]], %[[PERM]], %[[INFO]] : tensor<2x2xf64>, tensor<2xi32>, tensor<2xi32>, tensor<i32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_lu_square_1(%arg0: tensor<0x2x2xf64>) -> (tensor<0x2x2xf64>, tensor<0x2xi32>, tensor<0x2xi32>, tensor<0xi32>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[PIV:.*]], %[[PERM:.*]], %[[INFO:.*]] = enzymexla.linalg.lu %arg0 : (tensor<0x2x2xf64>) -> (tensor<0x2x2xf64>, tensor<0x2xi32>, tensor<0x2xi32>, tensor<0xi32>)
// CHECK-NEXT:    return %[[OUT]], %[[PIV]], %[[PERM]], %[[INFO]] : tensor<0x2x2xf64>, tensor<0x2xi32>, tensor<0x2xi32>, tensor<0xi32>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_lu_attr(%arg0: tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2xi32>, tensor<4x2xi32>, tensor<4xi32>) {
// CHECK-NEXT:    %[[OUT:.*]], %[[PIV:.*]], %[[PERM:.*]], %[[INFO:.*]] = enzymexla.linalg.lu %arg0 {foo = "bar"} : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2xi32>, tensor<4x2xi32>, tensor<4xi32>)
// CHECK-NEXT:    return %[[OUT]], %[[PIV]], %[[PERM]], %[[INFO]] : tensor<4x2x2xf64>, tensor<4x2xi32>, tensor<4x2xi32>, tensor<4xi32>
// CHECK-NEXT:  }

// LOWER-LABEL: func.func private @batched_lu_square(%arg0: tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2xi32>, tensor<4x2xi32>, tensor<4xi32>) {
// LOWER-NEXT:    %[[OUT:.*]], %[[PIV:.*]], %[[PERM:.*]], %[[INFO:.*]] = enzymexla.lapack.getrf %arg0 : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2xi32>, tensor<4x2xi32>, tensor<4xi32>)
// LOWER-NEXT:    return %[[OUT]], %[[PIV]], %[[PERM]], %[[INFO]] : tensor<4x2x2xf64>, tensor<4x2xi32>, tensor<4x2xi32>, tensor<4xi32>
// LOWER-NEXT:  }

// LOWER-LABEL: func.func private @batched_lu_tall(%arg0: tensor<2x3x6x4xf32>) -> (tensor<2x3x6x4xf32>, tensor<2x3x4xi32>, tensor<2x3x6xi32>, tensor<2x3xi32>) {
// LOWER-NEXT:    %[[OUT:.*]], %[[PIV:.*]], %[[PERM:.*]], %[[INFO:.*]] = enzymexla.lapack.getrf %arg0 : (tensor<2x3x6x4xf32>) -> (tensor<2x3x6x4xf32>, tensor<2x3x4xi32>, tensor<2x3x6xi32>, tensor<2x3xi32>)
// LOWER-NEXT:    return %[[OUT]], %[[PIV]], %[[PERM]], %[[INFO]] : tensor<2x3x6x4xf32>, tensor<2x3x4xi32>, tensor<2x3x6xi32>, tensor<2x3xi32>
// LOWER-NEXT:  }
