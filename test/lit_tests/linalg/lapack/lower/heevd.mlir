// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=cpu blas_int_width=64},enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=CPU
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=cuda},enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=CUDA

func.func @main(%arg0: tensor<64x64xcomplex<f64>>) -> (tensor<64xf64>, tensor<64x64xcomplex<f64>>, tensor<i64>) {
  %0:3 = enzymexla.lapack.heevd %arg0 <{uplo = #enzymexla.uplo<L>}> : (tensor<64x64xcomplex<f64>>) -> (tensor<64xf64>, tensor<64x64xcomplex<f64>>, tensor<i64>)
  return %0#0, %0#1, %0#2 : tensor<64xf64>, tensor<64x64xcomplex<f64>>, tensor<i64>
}

// unlike `?syevd`, `?heevd` takes the real workspace `rwork`
// CPU: llvm.func @enzymexla_lapack_zheevd_(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64)
// CPU: llvm.func private @enzymexla_wrapper_lapack_zheevd_(%arg0: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg1: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg2: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg3: !llvm.ptr {llvm.nofree}, %arg4: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg5: !llvm.ptr {llvm.nofree, llvm.writeonly}, %arg6: !llvm.ptr {llvm.nofree, llvm.writeonly}) {
// CPU-DAG: %[[ONE:.+]] = llvm.mlir.constant(1 : i64) : i64
// CPU-DAG: %[[QUERY:.+]] = llvm.mlir.constant(-1 : i64) : i64
// CPU-DAG: %[[COMPLEX_BYTES:.+]] = llvm.mlir.constant(16 : i64) : i64
// CPU-DAG: %[[REAL_BYTES:.+]] = llvm.mlir.constant(8 : i64) : i64
// CPU: llvm.store %[[QUERY]], %[[LWORK:.+]] : i64, !llvm.ptr
// CPU: llvm.store %[[QUERY]], %[[LRWORK:.+]] : i64, !llvm.ptr
// CPU: llvm.store %[[QUERY]], %[[LIWORK:.+]] : i64, !llvm.ptr
// CPU: %[[OPTIMAL_WORK:.+]] = llvm.alloca %[[ONE]] x !llvm.struct<(f64, f64)>
// CPU: %[[OPTIMAL_RWORK:.+]] = llvm.alloca %[[ONE]] x f64
// CPU: llvm.store %{{.+}}, %[[OPTIMAL_IWORK:.+]] : i64, !llvm.ptr
// CPU: llvm.call @enzymexla_lapack_zheevd_(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %[[OPTIMAL_WORK]], %[[LWORK]], %[[OPTIMAL_RWORK]], %[[LRWORK]], %[[OPTIMAL_IWORK]], %[[LIWORK]], %arg6, %[[ONE]], %[[ONE]])
// CPU: %[[WORK_REAL_SIZE:.+]] = llvm.load %[[OPTIMAL_WORK]] : !llvm.ptr -> f64
// CPU: %[[WORK_SIZE:.+]] = llvm.fptosi %[[WORK_REAL_SIZE]] : f64 to i64
// CPU: llvm.store %[[WORK_SIZE]], %[[LWORK]] : i64, !llvm.ptr
// CPU: %[[WORK_BYTES:.+]] = llvm.mul %[[WORK_SIZE]], %[[COMPLEX_BYTES]] : i64
// CPU: %[[WORK:.+]] = llvm.call @malloc(%[[WORK_BYTES]])
// CPU: %[[RWORK_REAL_SIZE:.+]] = llvm.load %[[OPTIMAL_RWORK]] : !llvm.ptr -> f64
// CPU: %[[RWORK_SIZE:.+]] = llvm.fptosi %[[RWORK_REAL_SIZE]] : f64 to i64
// CPU: llvm.store %[[RWORK_SIZE]], %[[LRWORK]] : i64, !llvm.ptr
// CPU: %[[RWORK_BYTES:.+]] = llvm.mul %[[RWORK_SIZE]], %[[REAL_BYTES]] : i64
// CPU: %[[RWORK:.+]] = llvm.call @malloc(%[[RWORK_BYTES]])
// CPU: %[[IWORK_SIZE:.+]] = llvm.load %[[OPTIMAL_IWORK]] : !llvm.ptr -> i64
// CPU: llvm.store %[[IWORK_SIZE]], %[[LIWORK]] : i64, !llvm.ptr
// CPU: %[[IWORK:.+]] = llvm.call @malloc(
// CPU: llvm.call @enzymexla_lapack_zheevd_(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %[[WORK]], %[[LWORK]], %[[RWORK]], %[[LRWORK]], %[[IWORK]], %[[LIWORK]], %arg6, %[[ONE]], %[[ONE]])
// CPU: llvm.call @free(%[[WORK]])
// CPU: llvm.call @free(%[[RWORK]])
// CPU: llvm.call @free(%[[IWORK]])
// CPU-NEXT: llvm.return

// CPU-LABEL: func.func @main(
// CPU: %[[CALL:[^ :]+]]:3 = enzymexla.jit_call @enzymexla_wrapper_lapack_zheevd_ ({{.*}} -> (tensor<64x64xcomplex<f64>>, tensor<64xf64>, tensor<i64>)
// CPU: return %[[CALL]]#1, %[[CALL]]#0, %[[CALL]]#2 :

// CUDA-LABEL: func.func @main(
// CUDA: %[[CALL:[^ :]+]]:3 = stablehlo.custom_call @cusolver_syevd_ffi(%arg0) {{.*}}lower = true{{.*}} -> (tensor<64x64xcomplex<f64>>, tensor<64xf64>, tensor<i32>)
// CUDA: return %[[CALL]]#1, %[[CALL]]#0, %{{.+}} :
