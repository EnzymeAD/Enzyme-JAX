// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=cpu blas_int_width=64},enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=CPU
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=cuda},enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=CUDA
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=rocm},enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=ROCM
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=tpu},enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=TPU

func.func @main(%arg0: tensor<64x64xf64>) -> (tensor<64xf64>, tensor<64x64xf64>, tensor<i64>) {
  %0:3 = enzymexla.lapack.syevd %arg0 <{uplo = #enzymexla.uplo<U>}> : (tensor<64x64xf64>) -> (tensor<64xf64>, tensor<64x64xf64>, tensor<i64>)
  return %0#0, %0#1, %0#2 : tensor<64xf64>, tensor<64x64xf64>, tensor<i64>
}

// CPU: llvm.func @enzymexla_lapack_dsyevd_(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64)
// CPU: llvm.func private @enzymexla_wrapper_lapack_dsyevd_(%arg0: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg1: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg2: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg3: !llvm.ptr {llvm.nofree}, %arg4: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg5: !llvm.ptr {llvm.nofree, llvm.writeonly}, %arg6: !llvm.ptr {llvm.nofree, llvm.writeonly}) {
// CPU-DAG: %[[ONE:.+]] = llvm.mlir.constant(1 : i64) : i64
// CPU-DAG: %[[QUERY:.+]] = llvm.mlir.constant(-1 : i64) : i64
// CPU: llvm.store %[[QUERY]], %[[LWORK:.+]] : i64, !llvm.ptr
// CPU: llvm.store %[[QUERY]], %[[LIWORK:.+]] : i64, !llvm.ptr
// CPU: %[[OPTIMAL_WORK:.+]] = llvm.alloca %[[ONE]] x f64
// CPU: llvm.store %{{.+}}, %[[OPTIMAL_IWORK:.+]] : i64, !llvm.ptr
// CPU: llvm.call @enzymexla_lapack_dsyevd_(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %[[OPTIMAL_WORK]], %[[LWORK]], %[[OPTIMAL_IWORK]], %[[LIWORK]], %arg6, %[[ONE]], %[[ONE]])
// CPU: %[[REAL_SIZE:.+]] = llvm.load %[[OPTIMAL_WORK]] : !llvm.ptr -> f64
// CPU: %[[WORK_SIZE:.+]] = llvm.fptosi %[[REAL_SIZE]] : f64 to i64
// CPU: llvm.store %[[WORK_SIZE]], %[[LWORK]] : i64, !llvm.ptr
// CPU: %[[WORK:.+]] = llvm.call @malloc(
// CPU: %[[IWORK_SIZE:.+]] = llvm.load %[[OPTIMAL_IWORK]] : !llvm.ptr -> i64
// CPU: llvm.store %[[IWORK_SIZE]], %[[LIWORK]] : i64, !llvm.ptr
// CPU: %[[IWORK:.+]] = llvm.call @malloc(
// CPU: llvm.call @enzymexla_lapack_dsyevd_(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %[[WORK]], %[[LWORK]], %[[IWORK]], %[[LIWORK]], %arg6, %[[ONE]], %[[ONE]])
// CPU: llvm.call @free(%[[WORK]])
// CPU: llvm.call @free(%[[IWORK]])
// CPU-NEXT: llvm.return

// `jobz` is `V` (86) and `uplo` is `U` (85)
// CPU-LABEL: func.func @main(
// CPU-DAG: %[[JOBZ:.+]] = stablehlo.constant dense<86> : tensor<i8>
// CPU-DAG: %[[UPLO:.+]] = stablehlo.constant dense<85> : tensor<i8>
// CPU-DAG: %[[N:.+]] = stablehlo.constant dense<64> : tensor<i64>
// CPU-DAG: %[[W:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<64xf64>
// CPU-DAG: %[[INFO:.+]] = stablehlo.constant dense<-1> : tensor<i64>
// CPU: %[[CALL:[^ :]+]]:3 = enzymexla.jit_call @enzymexla_wrapper_lapack_dsyevd_ (%[[JOBZ]], %[[UPLO]], %[[N]], %arg0, %[[N]], %[[W]], %[[INFO]]) <operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>, dense<0> : tensor<1xindex>, dense<> : tensor<0xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 3, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 5, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [2], operand_index = 6, operand_tuple_indices = []>], xla_side_effect_free>
// CPU: return %[[CALL]]#1, %[[CALL]]#0, %[[CALL]]#2 :

// CUDA-LABEL: func.func @main(
// CUDA: %[[CALL:[^ :]+]]:3 = stablehlo.custom_call @cusolver_syevd_ffi(%arg0) {{.*}}backend_config = {algorithm = 0 : ui8, lower = false}{{.*}} -> (tensor<64x64xf64>, tensor<64xf64>, tensor<i32>)
// CUDA: %[[INFO:.+]] = stablehlo.convert %[[CALL]]#2 : (tensor<i32>) -> tensor<i64>
// CUDA: return %[[CALL]]#1, %[[CALL]]#0, %[[INFO]] :

// ROCM-LABEL: func.func @main(
// ROCM: %[[CALL:[^ :]+]]:3 = stablehlo.custom_call @hipsolver_syevd_ffi(%arg0) {{.*}}backend_config = {algorithm = 0 : ui8, lower = false}{{.*}} -> (tensor<64x64xf64>, tensor<64xf64>, tensor<i32>)
// ROCM: %[[INFO:.+]] = stablehlo.convert %[[CALL]]#2 : (tensor<i32>) -> tensor<i64>
// ROCM: return %[[CALL]]#1, %[[CALL]]#0, %[[INFO]] :

// TPU-LABEL: func.func @main(
// TPU: %[[CALL:[^ :]+]]:2 = stablehlo.custom_call @Eigh(%arg0) {{.*}}backend_config = "0,1,100,1e-6"{{.*}} -> (tensor<64x64xf64>, tensor<64xf64>)
// TPU: return %[[CALL]]#1, %[[CALL]]#0, %{{.+}} :
