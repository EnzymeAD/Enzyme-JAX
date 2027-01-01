// RUN: enzymexlamlir-opt --lower-enzymexla-lapack="backend=cpu blas_int_width=64" %s | FileCheck %s --check-prefix=CPU
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=cuda},enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=CUDA
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=tpu},enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=TPU

func.func @main(%arg0: tensor<4x3x64x64xcomplex<f32>>) -> (tensor<4x3x64xf32>, tensor<4x3x64x64xcomplex<f32>>, tensor<4x3xi64>) {
  %0:3 = enzymexla.lapack.heevd %arg0 <{uplo = #enzymexla.uplo<L>}> : (tensor<4x3x64x64xcomplex<f32>>) -> (tensor<4x3x64xf32>, tensor<4x3x64x64xcomplex<f32>>, tensor<4x3xi64>)
  return %0#0, %0#1, %0#2 : tensor<4x3x64xf32>, tensor<4x3x64x64xcomplex<f32>>, tensor<4x3xi64>
}

// only the matrix, the eigenvalues and `info` are batched
// CPU: llvm.func private @enzymexla_wrapper_lapack_cheevd__batched(
// CPU: affine.for %{{.*}} = 0 to 12 {
// CPU: llvm.getelementptr inbounds %arg3[{{.*}} !llvm.array<32768 x i8>
// CPU: llvm.getelementptr inbounds %arg5[{{.*}} !llvm.array<256 x i8>
// CPU: llvm.getelementptr inbounds %arg6[{{.*}} !llvm.array<8 x i8>
// CPU: llvm.call @enzymexla_wrapper_lapack_cheevd_(

// CPU-LABEL: func.func @main(
// CPU: %[[CALL:.*]]:3 = enzymexla.jit_call @enzymexla_wrapper_lapack_cheevd__batched ({{.*}}, %arg0, {{.*}}operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<[2, 3, 1, 0]> : tensor<4xindex>, dense<> : tensor<0xindex>, dense<[2, 1, 0]> : tensor<3xindex>, dense<[1, 0]> : tensor<2xindex>]{{.*}} -> (tensor<4x3x64x64xcomplex<f32>>, tensor<4x3x64xf32>, tensor<4x3xi64>)
// CPU: %[[INFO:.*]] = stablehlo.convert %[[CALL]]#2 : tensor<4x3xi64>
// CPU: return %[[CALL]]#1, %[[CALL]]#0, %[[INFO]] :

// CUDA-LABEL: func.func @main(
// CUDA: stablehlo.custom_call @cusolver_syevd_ffi(%arg0) {{.*}}lower = true{{.*}}operand_layouts = [dense<[2, 3, 1, 0]> : tensor<4xindex>]{{.*}}result_layouts = [dense<[2, 3, 1, 0]> : tensor<4xindex>, dense<[2, 1, 0]> : tensor<3xindex>, dense<[1, 0]> : tensor<2xindex>]{{.*}} -> (tensor<4x3x64x64xcomplex<f32>>, tensor<4x3x64xf32>, tensor<4x3xi32>)

// TPU-LABEL: func.func @main(
// TPU: %[[CALL:[^ :]+]]:2 = stablehlo.custom_call @Eigh(%arg0) {{.*}} -> (tensor<4x3x64x64xcomplex<f32>>, tensor<4x3x64xf32>)
// TPU: stablehlo.reduce({{.*}} across dimensions = [2, 3] : (tensor<4x3x64x64xi1>, tensor<i1>) -> tensor<4x3xi1>
// TPU: return %[[CALL]]#1, %[[CALL]]#0, %{{.+}} :
