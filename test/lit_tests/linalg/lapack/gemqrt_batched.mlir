// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=cpu blas_int_width=64},enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=CPU

func.func @main(%arg0: tensor<4x3x64x32xf32>, %arg1: tensor<4x3x32x32xf32>, %arg2: tensor<4x3x64x48xf32>) -> tensor<4x3x64x48xf32> {
  %0 = enzymexla.lapack.gemqrt %arg0, %arg1, %arg2 <{side = #enzymexla.side<left>}> : (tensor<4x3x64x32xf32>, tensor<4x3x32x32xf32>, tensor<4x3x64x48xf32>) -> tensor<4x3x64x48xf32>
  return %0 : tensor<4x3x64x48xf32>
}

// CPU: llvm.func @enzymexla_lapacke_sgemqrt_(i64, i8, i8, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
// CPU-NEXT: llvm.func private @enzymexla_wrapper_lapacke_sgemqrt_(%arg0: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg1: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg2: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg3: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg4: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg5: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg6: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg7: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg8: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg9: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg10: !llvm.ptr {llvm.nofree}, %arg11: !llvm.ptr {llvm.nofree, llvm.readonly}) {
// CPU-DAG: %[[LAYOUT:.+]] = llvm.mlir.constant(102 : i64) : i64
// CPU-DAG: %[[ARG0:.+]] = llvm.load %arg0 : !llvm.ptr -> i8
// CPU-DAG: %[[ARG1:.+]] = llvm.load %arg1 : !llvm.ptr -> i8
// CPU-DAG: %[[ARG2:.+]] = llvm.load %arg2 : !llvm.ptr -> i64
// CPU-DAG: %[[ARG3:.+]] = llvm.load %arg3 : !llvm.ptr -> i64
// CPU-DAG: %[[ARG4:.+]] = llvm.load %arg4 : !llvm.ptr -> i64
// CPU-DAG: %[[ARG5:.+]] = llvm.load %arg5 : !llvm.ptr -> i64
// CPU-DAG: %[[ARG7:.+]] = llvm.load %arg7 : !llvm.ptr -> i64
// CPU-DAG: %[[ARG9:.+]] = llvm.load %arg9 : !llvm.ptr -> i64
// CPU-DAG: %[[ARG11:.+]] = llvm.load %arg11 : !llvm.ptr -> i64
// CPU: llvm.call @enzymexla_lapacke_sgemqrt_(%[[LAYOUT]], %[[ARG0]], %[[ARG1]], %[[ARG2]], %[[ARG3]], %[[ARG4]], %[[ARG5]], %arg6, %[[ARG7]], %arg8, %[[ARG9]], %arg10, %[[ARG11]]) : (i64, i8, i8, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
// CPU-NEXT: llvm.return
// CPU-NEXT: }
// CPU: llvm.func private @enzymexla_wrapper_lapacke_sgemqrt__batched(%arg0: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg1: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg2: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg3: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg4: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg5: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg6: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg7: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg8: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg9: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg10: !llvm.ptr {llvm.nofree}, %arg11: !llvm.ptr {llvm.nofree, llvm.readonly}) {
// CPU-NEXT: affine.for %[[IV:.+]] = 0 to 12 {
// CPU-NEXT: %[[INDEX:.+]] = arith.index_cast %[[IV]] : index to i64
// CPU-NEXT: %[[PTR6:.+]] = llvm.getelementptr inbounds %arg6[%[[INDEX]]] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<8192 x i8>
// CPU-NEXT: %[[PTR8:.+]] = llvm.getelementptr inbounds %arg8[%[[INDEX]]] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<4096 x i8>
// CPU-NEXT: %[[PTR10:.+]] = llvm.getelementptr inbounds %arg10[%[[INDEX]]] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<12288 x i8>
// CPU-NEXT: llvm.call @enzymexla_wrapper_lapacke_sgemqrt_(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %[[PTR6]], %arg7, %[[PTR8]], %arg9, %[[PTR10]], %arg11) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
// CPU-NEXT: }
// CPU-NEXT: llvm.return
// CPU-NEXT: }
// CPU: func.func @main(%arg0: tensor<4x3x64x32xf32>, %arg1: tensor<4x3x32x32xf32>, %arg2: tensor<4x3x64x48xf32>) -> tensor<4x3x64x48xf32> {
// CPU-DAG: %[[SIDE:.+]] = stablehlo.constant dense<76> : tensor<i8>
// CPU-DAG: %[[TRANS:.+]] = stablehlo.constant dense<78> : tensor<i8>
// CPU-DAG: %[[M:.+]] = stablehlo.constant dense<64> : tensor<i64>
// CPU-DAG: %[[N:.+]] = stablehlo.constant dense<48> : tensor<i64>
// CPU-DAG: %[[K:.+]] = stablehlo.constant dense<32> : tensor<i64>
// CPU: %[[CALL:[^ :]+]] = enzymexla.jit_call @enzymexla_wrapper_lapacke_sgemqrt__batched (%[[SIDE]], %[[TRANS]], %[[M]], %[[N]], %[[K]], %[[K]], %arg0, %[[M]], %arg1, %[[K]], %arg2, %[[M]]) <operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<[2, 3, 1, 0]> : tensor<4xindex>, dense<> : tensor<0xindex>, dense<[2, 3, 1, 0]> : tensor<4xindex>, dense<> : tensor<0xindex>, dense<[2, 3, 1, 0]> : tensor<4xindex>, dense<> : tensor<0xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 10, operand_tuple_indices = []>], xla_side_effect_free>
// CPU: return %[[CALL]] : tensor<4x3x64x48xf32>
