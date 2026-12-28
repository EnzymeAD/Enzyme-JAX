// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=cpu blas_int_width=64},enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=CPU
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=cuda blas_int_width=32},enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=CUDA
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=rocm blas_int_width=32},enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=ROCM
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=tpu blas_int_width=32},enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=TPU

// `info` has one element per matrix and the type of the op, also on the backends
// that do not report it

func.func @main(%arg0: tensor<4x3x64x32xf32>) -> (tensor<4x3x64x32xf32>, tensor<4x3x32xf32>, tensor<4x3xi64>) {
  %0:3 = enzymexla.lapack.geqrf %arg0 : (tensor<4x3x64x32xf32>) -> (tensor<4x3x64x32xf32>, tensor<4x3x32xf32>, tensor<4x3xi64>)
  return %0#0, %0#1, %0#2 : tensor<4x3x64x32xf32>, tensor<4x3x32xf32>, tensor<4x3xi64>
}

// CPU: llvm.func @enzymexla_lapacke_sgeqrf_(i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
// CPU-NEXT: llvm.func private @enzymexla_wrapper_lapacke_sgeqrf_(%arg0: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg1: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg2: !llvm.ptr {llvm.nofree}, %arg3: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg4: !llvm.ptr {llvm.nofree, llvm.writeonly}, %arg5: !llvm.ptr {llvm.nofree, llvm.writeonly}) {
// CPU-DAG: %[[LAYOUT:.+]] = llvm.mlir.constant(102 : i64) : i64
// CPU-DAG: %[[ARG0:.+]] = llvm.load %arg0 : !llvm.ptr -> i64
// CPU-DAG: %[[ARG1:.+]] = llvm.load %arg1 : !llvm.ptr -> i64
// CPU-DAG: %[[ARG3:.+]] = llvm.load %arg3 : !llvm.ptr -> i64
// CPU: %[[STATUS:.+]] = llvm.call @enzymexla_lapacke_sgeqrf_(%[[LAYOUT]], %[[ARG0]], %[[ARG1]], %arg2, %[[ARG3]], %arg4) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
// CPU-NEXT: llvm.store %[[STATUS]], %arg5 : i64, !llvm.ptr
// CPU-NEXT: llvm.return
// CPU-NEXT: }
// CPU: llvm.func private @enzymexla_wrapper_lapacke_sgeqrf__batched(%arg0: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg1: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg2: !llvm.ptr {llvm.nofree}, %arg3: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg4: !llvm.ptr {llvm.nofree, llvm.writeonly}, %arg5: !llvm.ptr {llvm.nofree, llvm.writeonly}) {
// CPU-NEXT: affine.for %[[IV:.+]] = 0 to 12 {
// CPU-NEXT: %[[INDEX:.+]] = arith.index_cast %[[IV]] : index to i64
// CPU-NEXT: %[[PTR2:.+]] = llvm.getelementptr inbounds %arg2[%[[INDEX]]] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<8192 x i8>
// CPU-NEXT: %[[PTR4:.+]] = llvm.getelementptr inbounds %arg4[%[[INDEX]]] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<128 x i8>
// CPU-NEXT: %[[PTR5:.+]] = llvm.getelementptr inbounds %arg5[%[[INDEX]]] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<8 x i8>
// CPU-NEXT: llvm.call @enzymexla_wrapper_lapacke_sgeqrf_(%arg0, %arg1, %[[PTR2]], %arg3, %[[PTR4]], %[[PTR5]]) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
// CPU-NEXT: }
// CPU-NEXT: llvm.return
// CPU-NEXT: }
// CPU: func.func @main(%arg0: tensor<4x3x64x32xf32>) -> (tensor<4x3x64x32xf32>, tensor<4x3x32xf32>, tensor<4x3xi64>) {
// CPU-DAG: %[[M:.+]] = stablehlo.constant dense<64> : tensor<i64>
// CPU-DAG: %[[N:.+]] = stablehlo.constant dense<32> : tensor<i64>
// CPU-DAG: %[[TAU:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<4x3x32xf32>
// CPU-DAG: %[[INFO:.+]] = stablehlo.constant dense<-1> : tensor<4x3xi64>
// CPU: %[[CALL:[^ :]+]]:3 = enzymexla.jit_call @enzymexla_wrapper_lapacke_sgeqrf__batched (%[[M]], %[[N]], %arg0, %[[M]], %[[TAU]], %[[INFO]]) <operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<[2, 3, 1, 0]> : tensor<4xindex>, dense<> : tensor<0xindex>, dense<[2, 1, 0]> : tensor<3xindex>, dense<[1, 0]> : tensor<2xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 2, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 4, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [2], operand_index = 5, operand_tuple_indices = []>], xla_side_effect_free>
// CPU: return %[[CALL]]#0, %[[CALL]]#1, %[[CALL]]#2 : tensor<4x3x64x32xf32>, tensor<4x3x32xf32>, tensor<4x3xi64>

// CUDA: func.func @main(%arg0: tensor<4x3x64x32xf32>) -> (tensor<4x3x64x32xf32>, tensor<4x3x32xf32>, tensor<4x3xi64>) {
// CUDA: %[[INFO:.+]] = stablehlo.constant dense<0> : tensor<4x3xi64>
// CUDA: %[[QR:[^ :]+]]:2 = stablehlo.custom_call @cusolver_geqrf_ffi(%arg0) {{.*}} -> (tensor<4x3x64x32xf32>, tensor<4x3x32xf32>)
// CUDA: return %[[QR]]#0, %[[QR]]#1, %[[INFO]] : tensor<4x3x64x32xf32>, tensor<4x3x32xf32>, tensor<4x3xi64>

// ROCM: func.func @main(%arg0: tensor<4x3x64x32xf32>) -> (tensor<4x3x64x32xf32>, tensor<4x3x32xf32>, tensor<4x3xi64>) {
// ROCM: %[[INFO:.+]] = stablehlo.constant dense<0> : tensor<4x3xi64>
// ROCM: %[[QR:[^ :]+]]:2 = stablehlo.custom_call @hipsolver_geqrf_ffi(%arg0) {{.*}} -> (tensor<4x3x64x32xf32>, tensor<4x3x32xf32>)
// ROCM: return %[[QR]]#0, %[[QR]]#1, %[[INFO]] : tensor<4x3x64x32xf32>, tensor<4x3x32xf32>, tensor<4x3xi64>

// TPU: func.func @main(%arg0: tensor<4x3x64x32xf32>) -> (tensor<4x3x64x32xf32>, tensor<4x3x32xf32>, tensor<4x3xi64>) {
// TPU: %[[INFO:.+]] = stablehlo.constant dense<0> : tensor<4x3xi64>
// TPU: %[[QR:[^ :]+]]:2 = stablehlo.custom_call @Qr(%arg0) {{.*}} -> (tensor<4x3x64x32xf32>, tensor<4x3x32xf32>)
// TPU: return %[[QR]]#0, %[[QR]]#1, %[[INFO]] : tensor<4x3x64x32xf32>, tensor<4x3x32xf32>, tensor<4x3xi64>
