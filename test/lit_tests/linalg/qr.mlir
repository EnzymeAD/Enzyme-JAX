// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-linalg{backend=cpu blas_int_width=64})" %s | FileCheck %s
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-linalg{backend=cpu blas_int_width=64},lower-enzymexla-lapack{backend=cpu blas_int_width=64})" %s | FileCheck %s --check-prefix=CPU
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-linalg{backend=cuda},lower-enzymexla-lapack{backend=cuda})" %s | FileCheck %s --check-prefix=CUDA

// CHECK-LABEL: func.func @square(
// CHECK-DAG:     %[[ZERO:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<4x4xf32>
// CHECK-DAG:     %[[OUT:.+]], %[[TAU:.+]], %[[INFO:.+]] = enzymexla.lapack.geqrf %arg0 : (tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4xf32>, tensor<i32>)
// CHECK:         %[[Q:.+]] = enzymexla.lapack.orgqr %[[OUT]], %[[TAU]] : (tensor<4x4xf32>, tensor<4xf32>) -> tensor<4x4xf32>
// CHECK-DAG:     %[[ROWS:.+]] = stablehlo.iota dim = 0 : tensor<4x4xi32>
// CHECK-DAG:     %[[COLS:.+]] = stablehlo.iota dim = 1 : tensor<4x4xi32>
// CHECK:         %[[UPPER:.+]] = stablehlo.compare LE, %[[ROWS]], %[[COLS]] : (tensor<4x4xi32>, tensor<4x4xi32>) -> tensor<4x4xi1>
// CHECK:         %[[R:.+]] = stablehlo.select %[[UPPER]], %[[OUT]], %[[ZERO]] : tensor<4x4xi1>, tensor<4x4xf32>
// CHECK:         return %[[Q]], %[[R]], %[[INFO]] : tensor<4x4xf32>, tensor<4x4xf32>, tensor<i32>
// CPU-LABEL:   func.func @square(
// CPU:           enzymexla.jit_call @enzymexla_wrapper_lapack_sgeqrf_
// CPU:           enzymexla.jit_call @enzymexla_wrapper_lapack_sorgqr_
// CUDA-LABEL:  func.func @square(
// CUDA:          stablehlo.custom_call @cusolver_geqrf_ffi(%arg0)
// CUDA:          stablehlo.custom_call @cusolver_orgqr_ffi(
func.func @square(%arg0: tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>, tensor<i32>) {
  %0:3 = enzymexla.linalg.qr %arg0 : (tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>, tensor<i32>)
  return %0#0, %0#1, %0#2 : tensor<4x4xf32>, tensor<4x4xf32>, tensor<i32>
}

// CHECK-LABEL: func.func @tall(
// CHECK:         %[[OUT:.+]], %[[TAU:.+]], %[[INFO:.+]] = enzymexla.lapack.geqrf %arg0 : (tensor<8x4xf64>) -> (tensor<8x4xf64>, tensor<4xf64>, tensor<i32>)
// CHECK:         %[[Q:.+]] = enzymexla.lapack.orgqr %[[OUT]], %[[TAU]] : (tensor<8x4xf64>, tensor<4xf64>) -> tensor<8x4xf64>
// CHECK:         %[[TOP:.+]] = stablehlo.slice %[[OUT]] [0:4, 0:4] : (tensor<8x4xf64>) -> tensor<4x4xf64>
// CHECK:         %[[R:.+]] = stablehlo.select %{{.+}}, %[[TOP]], %{{.+}} : tensor<4x4xi1>, tensor<4x4xf64>
// CHECK:         return %[[Q]], %[[R]], %[[INFO]] : tensor<8x4xf64>, tensor<4x4xf64>, tensor<i32>
// CPU-LABEL:   func.func @tall(
// CPU:           enzymexla.jit_call @enzymexla_wrapper_lapack_dgeqrf_
// CPU:           enzymexla.jit_call @enzymexla_wrapper_lapack_dorgqr_
// CUDA-LABEL:  func.func @tall(
// CUDA:          stablehlo.custom_call @cusolver_geqrf_ffi(%arg0)
// CUDA:          stablehlo.custom_call @cusolver_orgqr_ffi(
func.func @tall(%arg0: tensor<8x4xf64>) -> (tensor<8x4xf64>, tensor<4x4xf64>, tensor<i32>) {
  %0:3 = enzymexla.linalg.qr %arg0 : (tensor<8x4xf64>) -> (tensor<8x4xf64>, tensor<4x4xf64>, tensor<i32>)
  return %0#0, %0#1, %0#2 : tensor<8x4xf64>, tensor<4x4xf64>, tensor<i32>
}

// CHECK-LABEL: func.func @wide(
// CHECK:         %[[OUT:.+]], %[[TAU:.+]], %[[INFO:.+]] = enzymexla.lapack.geqrf %arg0 : (tensor<4x8xcomplex<f32>>) -> (tensor<4x8xcomplex<f32>>, tensor<4xcomplex<f32>>, tensor<i32>)
// CHECK:         %[[LEFT:.+]] = stablehlo.slice %[[OUT]] [0:4, 0:4] : (tensor<4x8xcomplex<f32>>) -> tensor<4x4xcomplex<f32>>
// CHECK:         %[[Q:.+]] = enzymexla.lapack.orgqr %[[LEFT]], %[[TAU]] : (tensor<4x4xcomplex<f32>>, tensor<4xcomplex<f32>>) -> tensor<4x4xcomplex<f32>>
// CHECK:         %[[R:.+]] = stablehlo.select %{{.+}}, %[[OUT]], %{{.+}} : tensor<4x8xi1>, tensor<4x8xcomplex<f32>>
// CHECK:         return %[[Q]], %[[R]], %[[INFO]] : tensor<4x4xcomplex<f32>>, tensor<4x8xcomplex<f32>>, tensor<i32>
// CPU-LABEL:   func.func @wide(
// CPU:           enzymexla.jit_call @enzymexla_wrapper_lapack_cgeqrf_
// CPU:           enzymexla.jit_call @enzymexla_wrapper_lapack_cungqr_
// CUDA-LABEL:  func.func @wide(
// CUDA:          stablehlo.custom_call @cusolver_geqrf_ffi(%arg0)
// CUDA:          stablehlo.custom_call @cusolver_orgqr_ffi(
func.func @wide(%arg0: tensor<4x8xcomplex<f32>>) -> (tensor<4x4xcomplex<f32>>, tensor<4x8xcomplex<f32>>, tensor<i32>) {
  %0:3 = enzymexla.linalg.qr %arg0 : (tensor<4x8xcomplex<f32>>) -> (tensor<4x4xcomplex<f32>>, tensor<4x8xcomplex<f32>>, tensor<i32>)
  return %0#0, %0#1, %0#2 : tensor<4x4xcomplex<f32>>, tensor<4x8xcomplex<f32>>, tensor<i32>
}

// CHECK-LABEL: func.func @batched_tall(
// CHECK-DAG:     %[[ZERO:.+]] = stablehlo.constant dense<(0.000000e+00,0.000000e+00)> : tensor<2x4x4xcomplex<f64>>
// CHECK-DAG:     %[[OUT:.+]], %[[TAU:.+]], %[[INFO:.+]] = enzymexla.lapack.geqrf %arg0 : (tensor<2x8x4xcomplex<f64>>) -> (tensor<2x8x4xcomplex<f64>>, tensor<2x4xcomplex<f64>>, tensor<2xi32>)
// CHECK:         %[[Q:.+]] = enzymexla.lapack.orgqr %[[OUT]], %[[TAU]] : (tensor<2x8x4xcomplex<f64>>, tensor<2x4xcomplex<f64>>) -> tensor<2x8x4xcomplex<f64>>
// CHECK:         %[[TOP:.+]] = stablehlo.slice %[[OUT]] [0:2, 0:4, 0:4] : (tensor<2x8x4xcomplex<f64>>) -> tensor<2x4x4xcomplex<f64>>
// CHECK-DAG:     %[[ROWS:.+]] = stablehlo.iota dim = 1 : tensor<2x4x4xi32>
// CHECK-DAG:     %[[COLS:.+]] = stablehlo.iota dim = 2 : tensor<2x4x4xi32>
// CHECK:         %[[UPPER:.+]] = stablehlo.compare LE, %[[ROWS]], %[[COLS]] : (tensor<2x4x4xi32>, tensor<2x4x4xi32>) -> tensor<2x4x4xi1>
// CHECK:         %[[R:.+]] = stablehlo.select %[[UPPER]], %[[TOP]], %[[ZERO]] : tensor<2x4x4xi1>, tensor<2x4x4xcomplex<f64>>
// CHECK:         return %[[Q]], %[[R]], %[[INFO]] : tensor<2x8x4xcomplex<f64>>, tensor<2x4x4xcomplex<f64>>, tensor<2xi32>
// CPU-LABEL:   func.func @batched_tall(
// CPU:           enzymexla.jit_call @enzymexla_wrapper_lapack_zgeqrf__batched
// CPU:           enzymexla.jit_call @enzymexla_wrapper_lapack_zungqr__batched
// CUDA-LABEL:  func.func @batched_tall(
// CUDA:          stablehlo.custom_call @cusolver_geqrf_ffi(%arg0)
// CUDA:          stablehlo.custom_call @cusolver_orgqr_ffi(
func.func @batched_tall(%arg0: tensor<2x8x4xcomplex<f64>>) -> (tensor<2x8x4xcomplex<f64>>, tensor<2x4x4xcomplex<f64>>, tensor<2xi32>) {
  %0:3 = enzymexla.linalg.qr %arg0 : (tensor<2x8x4xcomplex<f64>>) -> (tensor<2x8x4xcomplex<f64>>, tensor<2x4x4xcomplex<f64>>, tensor<2xi32>)
  return %0#0, %0#1, %0#2 : tensor<2x8x4xcomplex<f64>>, tensor<2x4x4xcomplex<f64>>, tensor<2xi32>
}

// CHECK-LABEL: func.func @empty_zero_rows(
// CHECK-NEXT:    %[[Q:.+]] = stablehlo.constant dense<> : tensor<0x0xf32>
// CHECK-NEXT:    %[[R:.+]] = stablehlo.constant dense<> : tensor<0x4xf32>
// CHECK-NEXT:    %[[INFO:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK-NEXT:    return %[[Q]], %[[R]], %[[INFO]] : tensor<0x0xf32>, tensor<0x4xf32>, tensor<i32>
// CPU-LABEL:   func.func @empty_zero_rows(
// CPU-NOT:       enzymexla.jit_call
// CPU:           return
// CUDA-LABEL:  func.func @empty_zero_rows(
// CUDA-NOT:      stablehlo.custom_call
// CUDA:          return
func.func @empty_zero_rows(%arg0: tensor<0x4xf32>) -> (tensor<0x0xf32>, tensor<0x4xf32>, tensor<i32>) {
  %0:3 = enzymexla.linalg.qr %arg0 : (tensor<0x4xf32>) -> (tensor<0x0xf32>, tensor<0x4xf32>, tensor<i32>)
  return %0#0, %0#1, %0#2 : tensor<0x0xf32>, tensor<0x4xf32>, tensor<i32>
}

// CHECK-LABEL: func.func @empty_zero_cols(
// CHECK-NEXT:    %[[Q:.+]] = stablehlo.constant dense<> : tensor<4x0xcomplex<f32>>
// CHECK-NEXT:    %[[R:.+]] = stablehlo.constant dense<> : tensor<0x0xcomplex<f32>>
// CHECK-NEXT:    %[[INFO:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK-NEXT:    return %[[Q]], %[[R]], %[[INFO]] : tensor<4x0xcomplex<f32>>, tensor<0x0xcomplex<f32>>, tensor<i32>
// CPU-LABEL:   func.func @empty_zero_cols(
// CPU-NOT:       enzymexla.jit_call
// CPU:           return
// CUDA-LABEL:  func.func @empty_zero_cols(
// CUDA-NOT:      stablehlo.custom_call
// CUDA:          return
func.func @empty_zero_cols(%arg0: tensor<4x0xcomplex<f32>>) -> (tensor<4x0xcomplex<f32>>, tensor<0x0xcomplex<f32>>, tensor<i32>) {
  %0:3 = enzymexla.linalg.qr %arg0 : (tensor<4x0xcomplex<f32>>) -> (tensor<4x0xcomplex<f32>>, tensor<0x0xcomplex<f32>>, tensor<i32>)
  return %0#0, %0#1, %0#2 : tensor<4x0xcomplex<f32>>, tensor<0x0xcomplex<f32>>, tensor<i32>
}
