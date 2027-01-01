// RUN: enzymexlamlir-opt %s --enzyme-batch | FileCheck %s

func.func private @tridiagonal_solve_single(%arg0: tensor<5xf32>, %arg1: tensor<5xf32>, %arg2: tensor<5xf32>, %arg3: tensor<5x2xf32>) -> (tensor<5x2xf32>, tensor<i32>) {
  %0:2 = enzymexla.linalg.tridiagonal_solve %arg0, %arg1, %arg2, %arg3 : (tensor<5xf32>, tensor<5xf32>, tensor<5xf32>, tensor<5x2xf32>) -> (tensor<5x2xf32>, tensor<i32>)
  return %0#0, %0#1 : tensor<5x2xf32>, tensor<i32>
}

func.func @main_single(%arg0: tensor<4x5xf32>, %arg1: tensor<4x5xf32>, %arg2: tensor<4x5xf32>, %arg3: tensor<4x5x2xf32>) -> (tensor<4x5x2xf32>, tensor<4xi32>) {
  %0:2 = enzyme.batch @tridiagonal_solve_single(%arg0, %arg1, %arg2, %arg3) <{batch_shape = array<i64: 4>}> : (tensor<4x5xf32>, tensor<4x5xf32>, tensor<4x5xf32>, tensor<4x5x2xf32>) -> (tensor<4x5x2xf32>, tensor<4xi32>)
  return %0#0, %0#1 : tensor<4x5x2xf32>, tensor<4xi32>
}

// CHECK-LABEL: func.func private @batched_tridiagonal_solve_single(
// CHECK: enzymexla.linalg.tridiagonal_solve %arg0, %arg1, %arg2, %arg3 : (tensor<4x5xf32>, tensor<4x5xf32>, tensor<4x5xf32>, tensor<4x5x2xf32>) -> (tensor<4x5x2xf32>, tensor<4xi32>)

func.func private @tridiagonal_solve_two_batch_dims(%arg0: tensor<5xf64>, %arg1: tensor<5xf64>, %arg2: tensor<5xf64>, %arg3: tensor<5x1xf64>) -> (tensor<5x1xf64>, tensor<i64>) {
  %0:2 = enzymexla.linalg.tridiagonal_solve %arg0, %arg1, %arg2, %arg3 : (tensor<5xf64>, tensor<5xf64>, tensor<5xf64>, tensor<5x1xf64>) -> (tensor<5x1xf64>, tensor<i64>)
  return %0#0, %0#1 : tensor<5x1xf64>, tensor<i64>
}

func.func @main_two_batch_dims(%arg0: tensor<2x3x5xf64>, %arg1: tensor<2x3x5xf64>, %arg2: tensor<2x3x5xf64>, %arg3: tensor<2x3x5x1xf64>) -> (tensor<2x3x5x1xf64>, tensor<2x3xi64>) {
  %0:2 = enzyme.batch @tridiagonal_solve_two_batch_dims(%arg0, %arg1, %arg2, %arg3) <{batch_shape = array<i64: 2, 3>}> : (tensor<2x3x5xf64>, tensor<2x3x5xf64>, tensor<2x3x5xf64>, tensor<2x3x5x1xf64>) -> (tensor<2x3x5x1xf64>, tensor<2x3xi64>)
  return %0#0, %0#1 : tensor<2x3x5x1xf64>, tensor<2x3xi64>
}

// CHECK-LABEL: func.func private @batched_tridiagonal_solve_two_batch_dims(
// CHECK: enzymexla.linalg.tridiagonal_solve %arg0, %arg1, %arg2, %arg3 : (tensor<2x3x5xf64>, tensor<2x3x5xf64>, tensor<2x3x5xf64>, tensor<2x3x5x1xf64>) -> (tensor<2x3x5x1xf64>, tensor<2x3xi64>)

func.func private @tridiagonal_solve_already_batched(%arg0: tensor<3x5xcomplex<f64>>, %arg1: tensor<3x5xcomplex<f64>>, %arg2: tensor<3x5xcomplex<f64>>, %arg3: tensor<3x5x2xcomplex<f64>>) -> (tensor<3x5x2xcomplex<f64>>, tensor<3xi32>) {
  %0:2 = enzymexla.linalg.tridiagonal_solve %arg0, %arg1, %arg2, %arg3 : (tensor<3x5xcomplex<f64>>, tensor<3x5xcomplex<f64>>, tensor<3x5xcomplex<f64>>, tensor<3x5x2xcomplex<f64>>) -> (tensor<3x5x2xcomplex<f64>>, tensor<3xi32>)
  return %0#0, %0#1 : tensor<3x5x2xcomplex<f64>>, tensor<3xi32>
}

func.func @main_already_batched(%arg0: tensor<6x3x5xcomplex<f64>>, %arg1: tensor<6x3x5xcomplex<f64>>, %arg2: tensor<6x3x5xcomplex<f64>>, %arg3: tensor<6x3x5x2xcomplex<f64>>) -> (tensor<6x3x5x2xcomplex<f64>>, tensor<6x3xi32>) {
  %0:2 = enzyme.batch @tridiagonal_solve_already_batched(%arg0, %arg1, %arg2, %arg3) <{batch_shape = array<i64: 6>}> : (tensor<6x3x5xcomplex<f64>>, tensor<6x3x5xcomplex<f64>>, tensor<6x3x5xcomplex<f64>>, tensor<6x3x5x2xcomplex<f64>>) -> (tensor<6x3x5x2xcomplex<f64>>, tensor<6x3xi32>)
  return %0#0, %0#1 : tensor<6x3x5x2xcomplex<f64>>, tensor<6x3xi32>
}

// CHECK-LABEL: func.func private @batched_tridiagonal_solve_already_batched(
// CHECK: enzymexla.linalg.tridiagonal_solve %arg0, %arg1, %arg2, %arg3 : (tensor<6x3x5xcomplex<f64>>, tensor<6x3x5xcomplex<f64>>, tensor<6x3x5xcomplex<f64>>, tensor<6x3x5x2xcomplex<f64>>) -> (tensor<6x3x5x2xcomplex<f64>>, tensor<6x3xi32>)
