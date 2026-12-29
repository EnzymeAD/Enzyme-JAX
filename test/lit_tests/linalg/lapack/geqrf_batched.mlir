// RUN: enzymexlamlir-opt --lower-enzymexla-lapack="backend=cpu blas_int_width=64" %s | FileCheck %s --check-prefix=CPU

func.func @geqrf(%arg0: tensor<4x3x64x32xf32>) -> (tensor<4x3x64x32xf32>, tensor<4x3x32xf32>, tensor<4x3xi32>) {
  %0:3 = enzymexla.lapack.geqrf %arg0 : (tensor<4x3x64x32xf32>) -> (tensor<4x3x64x32xf32>, tensor<4x3x32xf32>, tensor<4x3xi32>)
  return %0#0, %0#1, %0#2 : tensor<4x3x64x32xf32>, tensor<4x3x32xf32>, tensor<4x3xi32>
}

// CPU: llvm.func private @enzymexla_wrapper_lapacke_sgeqrf_[[$ID:[0-9]+]]_batched(
// CPU: affine.for %{{.*}} = 0 to 12 {
// CPU: llvm.getelementptr inbounds %arg0{{.*}} !llvm.array<8192 x i8>
// CPU: llvm.call @enzymexla_wrapper_lapacke_sgeqrf_[[$ID]](

// CPU-LABEL: func.func @geqrf(
// CPU: %[[CALL:.*]]:3 = enzymexla.jit_call @enzymexla_wrapper_lapacke_sgeqrf_[[$ID]]_batched (%arg0, {{.*}}operand_layouts = [dense<[2, 3, 1, 0]> : tensor<4xindex>, dense<[2, 1, 0]> : tensor<3xindex>, dense<[1, 0]> : tensor<2xindex>]{{.*}} -> (tensor<4x3x64x32xf32>, tensor<4x3x32xf32>, tensor<4x3xi64>)
// CPU: %[[INFO:.*]] = stablehlo.convert %[[CALL]]#2 : (tensor<4x3xi64>) -> tensor<4x3xi32>
// CPU: return %[[CALL]]#0, %[[CALL]]#1, %[[INFO]] :
