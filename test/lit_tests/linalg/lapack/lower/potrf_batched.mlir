// RUN: enzymexlamlir-opt --lower-enzymexla-lapack="backend=cpu blas_int_width=64" %s | FileCheck %s --check-prefix=CPU

func.func @potrf(%arg0: tensor<4x3x32x32xf32>) -> (tensor<4x3x32x32xf32>, tensor<4x3xi32>) {
  %0:2 = enzymexla.lapack.potrf %arg0 <{uplo = #enzymexla.uplo<L>}> : (tensor<4x3x32x32xf32>) -> (tensor<4x3x32x32xf32>, tensor<4x3xi32>)
  return %0#0, %0#1 : tensor<4x3x32x32xf32>, tensor<4x3xi32>
}

// only A (32x32) and info are batched: uplo, n and lda are shared by all matrices
// CPU: llvm.func private @enzymexla_wrapper_lapack_spotrf__batched(
// CPU: affine.for %{{.*}} = 0 to 12 {
// CPU: llvm.getelementptr inbounds %arg2[{{.*}} !llvm.array<4096 x i8>
// CPU: llvm.getelementptr inbounds %arg4[{{.*}} !llvm.array<8 x i8>
// CPU: llvm.call @enzymexla_wrapper_lapack_spotrf_(

// CPU-LABEL: func.func @potrf(
// CPU: %[[CALL:.*]]:2 = enzymexla.jit_call @enzymexla_wrapper_lapack_spotrf__batched (%{{.*}}, %{{.*}}, %arg0, %{{.*}}, %{{.*}}) {{.*}}operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<[2, 3, 1, 0]> : tensor<4xindex>, dense<> : tensor<0xindex>, dense<[1, 0]> : tensor<2xindex>]{{.*}} -> (tensor<4x3x32x32xf32>, tensor<4x3xi64>)
// CPU: %[[INFO:.*]] = stablehlo.convert %[[CALL]]#1 : (tensor<4x3xi64>) -> tensor<4x3xi32>
// CPU: return %[[CALL]]#0, %[[INFO]] :
