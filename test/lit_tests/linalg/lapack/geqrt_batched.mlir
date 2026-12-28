// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=cpu blas_int_width=64},enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=CPU

func.func @main(%arg0: tensor<4x3x64x32xf32>) -> (tensor<4x3x64x32xf32>, tensor<4x3x32x32xf32>, tensor<4x3xi64>) {
  %0:3 = enzymexla.lapack.geqrt %arg0 : (tensor<4x3x64x32xf32>) -> (tensor<4x3x64x32xf32>, tensor<4x3x32x32xf32>, tensor<4x3xi64>)
  return %0#0, %0#1, %0#2 : tensor<4x3x64x32xf32>, tensor<4x3x32x32xf32>, tensor<4x3xi64>
}

// CPU: llvm.func @enzymexla_lapacke_sgeqrt_(i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
// CPU-NEXT: llvm.func private @enzymexla_wrapper_lapacke_sgeqrt_(%arg0: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg1: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg2: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg3: !llvm.ptr {llvm.nofree}, %arg4: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg5: !llvm.ptr {llvm.nofree, llvm.writeonly}, %arg6: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg7: !llvm.ptr {llvm.nofree, llvm.writeonly}) {
// CPU-DAG: %[[LAYOUT:.+]] = llvm.mlir.constant(102 : i64) : i64
// CPU-DAG: %[[ARG0:.+]] = llvm.load %arg0 : !llvm.ptr -> i64
// CPU-DAG: %[[ARG1:.+]] = llvm.load %arg1 : !llvm.ptr -> i64
// CPU-DAG: %[[ARG2:.+]] = llvm.load %arg2 : !llvm.ptr -> i64
// CPU-DAG: %[[ARG4:.+]] = llvm.load %arg4 : !llvm.ptr -> i64
// CPU-DAG: %[[ARG6:.+]] = llvm.load %arg6 : !llvm.ptr -> i64
// CPU: %[[STATUS:.+]] = llvm.call @enzymexla_lapacke_sgeqrt_(%[[LAYOUT]], %[[ARG0]], %[[ARG1]], %[[ARG2]], %arg3, %[[ARG4]], %arg5, %[[ARG6]]) : (i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
// CPU-NEXT: llvm.store %[[STATUS]], %arg7 : i64, !llvm.ptr
// CPU-NEXT: llvm.return
// CPU-NEXT: }
// CPU: llvm.func private @enzymexla_wrapper_lapacke_sgeqrt__batched(%arg0: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg1: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg2: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg3: !llvm.ptr {llvm.nofree}, %arg4: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg5: !llvm.ptr {llvm.nofree, llvm.writeonly}, %arg6: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg7: !llvm.ptr {llvm.nofree, llvm.writeonly}) {
// CPU-NEXT: affine.for %[[IV:.+]] = 0 to 12 {
// CPU-NEXT: %[[INDEX:.+]] = arith.index_cast %[[IV]] : index to i64
// CPU-NEXT: %[[PTR3:.+]] = llvm.getelementptr inbounds %arg3[%[[INDEX]]] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<8192 x i8>
// CPU-NEXT: %[[PTR5:.+]] = llvm.getelementptr inbounds %arg5[%[[INDEX]]] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<4096 x i8>
// CPU-NEXT: %[[PTR7:.+]] = llvm.getelementptr inbounds %arg7[%[[INDEX]]] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<8 x i8>
// CPU-NEXT: llvm.call @enzymexla_wrapper_lapacke_sgeqrt_(%arg0, %arg1, %arg2, %[[PTR3]], %arg4, %[[PTR5]], %arg6, %[[PTR7]]) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
// CPU-NEXT: }
// CPU-NEXT: llvm.return
// CPU-NEXT: }
// CPU: func.func @main(%arg0: tensor<4x3x64x32xf32>) -> (tensor<4x3x64x32xf32>, tensor<4x3x32x32xf32>, tensor<4x3xi64>) {
// CPU-DAG: %[[M:.+]] = stablehlo.constant dense<64> : tensor<i64>
// CPU-DAG: %[[N:.+]] = stablehlo.constant dense<32> : tensor<i64>
// CPU-DAG: %[[T:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<4x3x32x32xf32>
// CPU-DAG: %[[INFO:.+]] = stablehlo.constant dense<-1> : tensor<4x3xi64>
// CPU: %[[CALL:[^ :]+]]:3 = enzymexla.jit_call @enzymexla_wrapper_lapacke_sgeqrt__batched (%[[M]], %[[N]], %[[N]], %arg0, %[[M]], %[[T]], %[[N]], %[[INFO]]) <operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<[2, 3, 1, 0]> : tensor<4xindex>, dense<> : tensor<0xindex>, dense<[2, 3, 1, 0]> : tensor<4xindex>, dense<> : tensor<0xindex>, dense<[1, 0]> : tensor<2xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 3, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 5, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [2], operand_index = 7, operand_tuple_indices = []>], xla_side_effect_free>
// CPU: return %[[CALL]]#0, %[[CALL]]#1, %[[CALL]]#2 : tensor<4x3x64x32xf32>, tensor<4x3x32x32xf32>, tensor<4x3xi64>
