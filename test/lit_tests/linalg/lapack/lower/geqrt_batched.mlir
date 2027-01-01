// RUN: enzymexlamlir-opt --lower-enzymexla-lapack="backend=cpu blas_int_width=64" %s | FileCheck %s --check-prefix=CPU

func.func @geqrt(%arg0: tensor<4x3x64x32xf32>) -> (tensor<4x3x64x32xf32>, tensor<4x3x8x32xf32>, tensor<4x3xi32>) {
  %0:3 = enzymexla.lapack.geqrt %arg0 <{blocksize = 8 : i64}> : (tensor<4x3x64x32xf32>) -> (tensor<4x3x64x32xf32>, tensor<4x3x8x32xf32>, tensor<4x3xi32>)
  return %0#0, %0#1, %0#2 : tensor<4x3x64x32xf32>, tensor<4x3x8x32xf32>, tensor<4x3xi32>
}

// the strides are the sizes in bytes of A (64x32), T (8x32) and info
// CPU: llvm.func private @enzymexla_wrapper_lapack_sgeqrt__batched(
// CPU: affine.for %{{.*}} = 0 to 12 {
// CPU: llvm.getelementptr inbounds %arg3[{{.*}} !llvm.array<8192 x i8>
// CPU: llvm.getelementptr inbounds %arg5[{{.*}} !llvm.array<1024 x i8>
// CPU: llvm.getelementptr inbounds %arg7[{{.*}} !llvm.array<8 x i8>
// CPU: llvm.call @enzymexla_wrapper_lapack_sgeqrt_(

// CPU-LABEL: func.func @geqrt(
// CPU: %[[CALL:.*]]:3 = enzymexla.jit_call @enzymexla_wrapper_lapack_sgeqrt__batched ({{.*}}, %arg0, {{.*}}) {{.*}}operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<[2, 3, 1, 0]> : tensor<4xindex>, dense<> : tensor<0xindex>, dense<[2, 3, 1, 0]> : tensor<4xindex>, dense<> : tensor<0xindex>, dense<[1, 0]> : tensor<2xindex>, dense<> : tensor<0xindex>]{{.*}} -> (tensor<4x3x64x32xf32>, tensor<4x3x8x32xf32>, tensor<4x3xi64>)
// CPU: %[[INFO:.*]] = stablehlo.convert %[[CALL]]#2 : (tensor<4x3xi64>) -> tensor<4x3xi32>
// CPU: return %[[CALL]]#0, %[[CALL]]#1, %[[INFO]] :
