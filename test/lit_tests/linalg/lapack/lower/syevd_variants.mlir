// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=cpu blas_int_width=32},enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=CPU

// `jobz` and `uplo` are operands of the call, so all variants share a wrapper

// CPU: llvm.func private @enzymexla_wrapper_lapack_ssyevd_(
// CPU: llvm.sext %{{.+}} : i32 to i64
// CPU-NOT: llvm.func private

// without eigenvectors, `jobz` is `N` (78) and the overwritten input is not
// returned
// CPU-LABEL: func.func @no_eigenvectors(
// CPU-DAG: %[[JOBZ:.+]] = stablehlo.constant dense<78> : tensor<i8>
// CPU-DAG: %[[UPLO:.+]] = stablehlo.constant dense<85> : tensor<i8>
// CPU-DAG: %[[ZERO:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<8x8xf32>
// CPU: %[[CALL:[^ :]+]]:3 = enzymexla.jit_call @enzymexla_wrapper_lapack_ssyevd_ (%[[JOBZ]], %[[UPLO]], {{.*}} -> (tensor<8x8xf32>, tensor<8xf32>, tensor<i32>)
// CPU: return %[[CALL]]#1, %[[ZERO]] :
func.func @no_eigenvectors(%arg0: tensor<8x8xf32>) -> (tensor<8xf32>, tensor<8x8xf32>) {
  %0:3 = enzymexla.lapack.syevd %arg0 <{uplo = #enzymexla.uplo<U>, compute_eigenvectors = false}> : (tensor<8x8xf32>) -> (tensor<8xf32>, tensor<8x8xf32>, tensor<i64>)
  return %0#0, %0#1 : tensor<8xf32>, tensor<8x8xf32>
}

// `F` reads the lower triangle, so `uplo` is `L` (76)
// CPU-LABEL: func.func @full(
// CPU-DAG: %[[JOBZ:.+]] = stablehlo.constant dense<86> : tensor<i8>
// CPU-DAG: %[[UPLO:.+]] = stablehlo.constant dense<76> : tensor<i8>
// CPU: %[[CALL:[^ :]+]]:3 = enzymexla.jit_call @enzymexla_wrapper_lapack_ssyevd_ (%[[JOBZ]], %[[UPLO]], {{.*}} -> (tensor<8x8xf32>, tensor<8xf32>, tensor<i32>)
// CPU: %[[INFO:.+]] = stablehlo.convert %[[CALL]]#2 : (tensor<i32>) -> tensor<i64>
// CPU: return %[[CALL]]#1, %[[CALL]]#0, %[[INFO]] :
func.func @full(%arg0: tensor<8x8xf32>) -> (tensor<8xf32>, tensor<8x8xf32>, tensor<i64>) {
  %0:3 = enzymexla.lapack.syevd %arg0 <{uplo = #enzymexla.uplo<F>}> : (tensor<8x8xf32>) -> (tensor<8xf32>, tensor<8x8xf32>, tensor<i64>)
  return %0#0, %0#1, %0#2 : tensor<8xf32>, tensor<8x8xf32>, tensor<i64>
}
