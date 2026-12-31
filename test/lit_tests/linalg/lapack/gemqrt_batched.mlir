// RUN: enzymexlamlir-opt --lower-enzymexla-lapack="backend=cpu blas_int_width=64" %s | FileCheck %s --check-prefix=CPU

func.func @gemqrt(%arg0: tensor<4x3x64x32xf32>, %arg1: tensor<4x3x8x32xf32>, %arg2: tensor<4x3x64x16xf32>) -> tensor<4x3x64x16xf32> {
  %0 = enzymexla.lapack.gemqrt %arg0, %arg1, %arg2 <{side = #enzymexla.side<left>}> : (tensor<4x3x64x32xf32>, tensor<4x3x8x32xf32>, tensor<4x3x64x16xf32>) -> tensor<4x3x64x16xf32>
  return %0 : tensor<4x3x64x16xf32>
}

// the strides are the sizes in bytes of V (64x32), T (8x32) and C (64x16)
// CPU: llvm.func private @enzymexla_wrapper_lapacke_sgemqrt_[[$ID:[0-9]+]]_batched(
// CPU: affine.for %{{.*}} = 0 to 12 {
// CPU: llvm.getelementptr inbounds %arg0[{{.*}} !llvm.array<8192 x i8>
// CPU: llvm.getelementptr inbounds %arg1[{{.*}} !llvm.array<1024 x i8>
// CPU: llvm.getelementptr inbounds %arg2[{{.*}} !llvm.array<4096 x i8>
// CPU: llvm.call @enzymexla_wrapper_lapacke_sgemqrt_[[$ID]](

// CPU-LABEL: func.func @gemqrt(
// CPU: %[[OUT:.*]] = enzymexla.jit_call @enzymexla_wrapper_lapacke_sgemqrt_[[$ID]]_batched (%arg0, %arg1, %arg2) {{.*}}operand_layouts = [dense<[2, 3, 1, 0]> : tensor<4xindex>, dense<[2, 3, 1, 0]> : tensor<4xindex>, dense<[2, 3, 1, 0]> : tensor<4xindex>]{{.*}} -> tensor<4x3x64x16xf32>
// CPU: return %[[OUT]] :
