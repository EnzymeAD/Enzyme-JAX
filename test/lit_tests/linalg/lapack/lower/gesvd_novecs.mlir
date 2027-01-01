// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=cpu blas_int_width=64},enzyme-hlo-opt,drop-unsupported-attributes)" %s | FileCheck %s --check-prefix=CPU

func.func @main(%arg0: tensor<64x32xf32>) -> (tensor<32xf32>, tensor<i64>) {
  %0:4 = enzymexla.lapack.gesvd %arg0 <{compute_uv = false}> : (tensor<64x32xf32>) -> (tensor<64x32xf32>, tensor<32xf32>, tensor<32x32xf32>, tensor<i64>)
  return %0#1, %0#3 : tensor<32xf32>, tensor<i64>
}

// the job is `N` (78)
// CPU: func.func private @shlo_enzymexla_wrapper_lapack_sgesvd__novecs_wrapper_[[WRAPPER_ID:[0-9]+]](
// CPU: enzymexla.jit_call @enzymexla_wrapper_lapack_sgesvd__novecs ({{.*}} -> (tensor<64x0xf32>, tensor<32xf32>, tensor<32x0xf32>, tensor<i64>, tensor<64x32xf32>)
// CPU: llvm.func private @enzymexla_wrapper_lapack_sgesvd__novecs(
// CPU: %[[JOB:.*]] = llvm.mlir.constant(78 : i8) : i8
// CPU: llvm.store %[[JOB]], %[[JOBU:.*]] : i8, !llvm.ptr
// CPU: llvm.store %[[JOB]], %[[JOBVT:.*]] : i8, !llvm.ptr
// CPU: llvm.call @enzymexla_lapack_sgesvd_(%[[JOBU]], %[[JOBVT]], %arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %arg6, %arg7, %arg8, %{{.*}}, %{{.*}}, %arg9, {{.*}})
// CPU: llvm.call @enzymexla_lapack_sgesvd_(%[[JOBU]], %[[JOBVT]], %arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %arg6, %arg7, %arg8, %{{.*}}, %{{.*}}, %arg9, {{.*}})
// CPU: call @shlo_enzymexla_wrapper_lapack_sgesvd__novecs_wrapper_[[WRAPPER_ID]](%arg0)
