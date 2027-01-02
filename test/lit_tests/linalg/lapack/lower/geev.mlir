// RUN: enzymexlamlir-opt --lower-enzymexla-lapack="backend=cpu blas_int_width=64" %s | FileCheck %s --check-prefix=CPU
// RUN: enzymexlamlir-opt --lower-enzymexla-lapack="backend=cuda" %s | FileCheck %s --check-prefix=CUDA

// CPU-DAG: llvm.call @enzymexla_lapack_dgeev_
// CPU-DAG: llvm.call @enzymexla_lapack_cgeev_

func.func @real(%arg0: tensor<8x8xf64>) -> (tensor<8xcomplex<f64>>, tensor<8x8xcomplex<f64>>, tensor<8x8xcomplex<f64>>) {
  %w, %vl, %vr, %info = enzymexla.lapack.geev %arg0 : (tensor<8x8xf64>) -> (tensor<8xcomplex<f64>>, tensor<8x8xcomplex<f64>>, tensor<8x8xcomplex<f64>>, tensor<i64>)
  return %w, %vl, %vr : tensor<8xcomplex<f64>>, tensor<8x8xcomplex<f64>>, tensor<8x8xcomplex<f64>>
}

// CPU-LABEL: func.func @real(
// CPU: %[[CALL:[^ :]+]]:6 = enzymexla.jit_call @enzymexla_wrapper_lapack_dgeev_ ({{.*}} -> (tensor<8x8xf64>, tensor<8xf64>, tensor<8xf64>, tensor<8x8xf64>, tensor<8x8xf64>, tensor<i64>)
// CPU: %[[W:.+]] = stablehlo.complex %[[CALL]]#1, %[[CALL]]#2
// CPU: stablehlo.pad %[[CALL]]#3, %{{.+}}, low = [0, 1], high = [0, -1], interior = [0, 0]
// CPU: %[[LEFT:.+]] = stablehlo.complex
// CPU: stablehlo.pad %[[CALL]]#4, %{{.+}}, low = [0, 1], high = [0, -1], interior = [0, 0]
// CPU: %[[RIGHT:.+]] = stablehlo.complex
// CPU: return %[[W]], %[[LEFT]], %[[RIGHT]] :

// CUDA-LABEL: func.func @real(
// CUDA: %[[CALL:[^ :]+]]:5 = stablehlo.custom_call @cusolver_geev_ffi(%arg0) {{.*}}left = false, right = true{{.*}} -> (tensor<8x8xf64>, tensor<8xcomplex<f64>>, tensor<8x8xf64>, tensor<8x8xf64>, tensor<i32>)
// CUDA: %[[LU:[^ :]+]]:3 = stablehlo.custom_call @cusolver_getrf_ffi(%[[CALL]]#3)
// CUDA: %[[INVERSE:.+]] = "stablehlo.triangular_solve"(%[[LU]]#0, %{{.+}}) <{left_side = true, lower = false,
// CUDA: stablehlo.transpose %[[INVERSE]], dims = [1, 0] : (tensor<8x8xf64>) -> tensor<8x8xf64>
// CUDA: %[[UNPACKED:.+]] = stablehlo.complex
// CUDA: %[[LEFT:.+]] = stablehlo.divide %[[UNPACKED]], %{{.+}}
// CUDA: %[[RIGHT:.+]] = stablehlo.complex
// CUDA: return %[[CALL]]#1, %[[LEFT]], %[[RIGHT]] :

func.func @complex_batched(%arg0: tensor<2x8x8xcomplex<f32>>) -> (tensor<2x8xcomplex<f32>>, tensor<2x8x8xcomplex<f32>>, tensor<2x8x8xcomplex<f32>>) {
  %w, %vl, %vr, %info = enzymexla.lapack.geev %arg0 : (tensor<2x8x8xcomplex<f32>>) -> (tensor<2x8xcomplex<f32>>, tensor<2x8x8xcomplex<f32>>, tensor<2x8x8xcomplex<f32>>, tensor<2xi64>)
  return %w, %vl, %vr : tensor<2x8xcomplex<f32>>, tensor<2x8x8xcomplex<f32>>, tensor<2x8x8xcomplex<f32>>
}

// the eigenvectors of complex matrices are not packed
// CPU-LABEL: func.func @complex_batched(
// CPU: %[[CALL:[^ :]+]]:5 = enzymexla.jit_call @enzymexla_wrapper_lapack_cgeev__batched (
// CPU-NOT: stablehlo.complex
// CPU: return %[[CALL]]#1, %[[CALL]]#2, %[[CALL]]#3 :

// CUDA-LABEL: func.func @complex_batched(
// CUDA: %[[CALL:[^ :]+]]:5 = stablehlo.custom_call @cusolver_geev_ffi(%arg0)
// CUDA: %[[LU:[^ :]+]]:3 = stablehlo.custom_call @cusolver_getrf_ffi(%[[CALL]]#3)
// CUDA: %[[INVERSE:.+]] = "stablehlo.triangular_solve"(%[[LU]]#0, %{{.+}}) <{left_side = true, lower = false,
// CUDA: %[[CONJ:.+]] = chlo.conj %[[INVERSE]]
// CUDA: %[[ADJOINT:.+]] = stablehlo.transpose %[[CONJ]], dims = [0, 2, 1]
// CUDA: %[[LEFT:.+]] = stablehlo.divide %[[ADJOINT]], %{{.+}}
// CUDA: return %[[CALL]]#1, %[[LEFT]], %[[CALL]]#3 :

func.func @no_left(%arg0: tensor<8x8xcomplex<f32>>) -> tensor<8x8xcomplex<f32>> {
  %w, %vl, %vr, %info = enzymexla.lapack.geev %arg0 <{compute_left_eigenvectors = false}> : (tensor<8x8xcomplex<f32>>) -> (tensor<8xcomplex<f32>>, tensor<8x8xcomplex<f32>>, tensor<8x8xcomplex<f32>>, tensor<i64>)
  return %vr : tensor<8x8xcomplex<f32>>
}

// LAPACK gets a 1x1 placeholder for the eigenvectors that are not computed
// CPU-LABEL: func.func @no_left(
// CPU: enzymexla.jit_call @enzymexla_wrapper_lapack_cgeev_ ({{.*}} -> (tensor<8x8xcomplex<f32>>, tensor<8xcomplex<f32>>, tensor<1x1xcomplex<f32>>, tensor<8x8xcomplex<f32>>, tensor<i64>)

// the inverse is not needed
// CUDA-LABEL: func.func @no_left(
// CUDA-NOT: cusolver_getrf_ffi
// CUDA-NOT: stablehlo.triangular_solve
// CUDA: return
