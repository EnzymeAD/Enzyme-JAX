// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=cpu blas_int_width=64},enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=CPU

func.func @main(%arg0: tensor<4x3x64x64xf32>) -> (tensor<4x3x64x64xf32>, tensor<4x3xi64>) {
  %0:2 = enzymexla.lapack.potrf %arg0 <{uplo = #enzymexla.uplo<U>}> : (tensor<4x3x64x64xf32>) -> (tensor<4x3x64x64xf32>, tensor<4x3xi64>)
  return %0#0, %0#1 : tensor<4x3x64x64xf32>, tensor<4x3xi64>
}

// CPU: llvm.func @enzymexla_lapack_spotrf_(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr)
// CPU-NEXT: llvm.func private @enzymexla_wrapper_lapack_spotrf_(%arg0: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg1: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg2: !llvm.ptr {llvm.nofree}, %arg3: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg4: !llvm.ptr {llvm.nofree, llvm.writeonly}) {
// CPU-NEXT: llvm.call @enzymexla_lapack_spotrf_(%arg0, %arg1, %arg2, %arg3, %arg4) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
// CPU-NEXT: llvm.return
// CPU-NEXT: }
// CPU: llvm.func private @enzymexla_wrapper_lapack_spotrf__batched(%arg0: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg1: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg2: !llvm.ptr {llvm.nofree}, %arg3: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg4: !llvm.ptr {llvm.nofree, llvm.writeonly}) {
// CPU-NEXT: affine.for %[[IV:.+]] = 0 to 12 {
// CPU-NEXT: %[[INDEX:.+]] = arith.index_cast %[[IV]] : index to i64
// CPU-NEXT: %[[PTR2:.+]] = llvm.getelementptr inbounds %arg2[%[[INDEX]]] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<16384 x i8>
// CPU-NEXT: %[[PTR4:.+]] = llvm.getelementptr inbounds %arg4[%[[INDEX]]] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<8 x i8>
// CPU-NEXT: llvm.call @enzymexla_wrapper_lapack_spotrf_(%arg0, %arg1, %[[PTR2]], %arg3, %[[PTR4]]) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
// CPU-NEXT: }
// CPU-NEXT: llvm.return
// CPU-NEXT: }
// CPU: func.func @main(%arg0: tensor<4x3x64x64xf32>) -> (tensor<4x3x64x64xf32>, tensor<4x3xi64>) {
// CPU-DAG: %[[UPLO:.+]] = stablehlo.constant dense<85> : tensor<i8>
// CPU-DAG: %[[N:.+]] = stablehlo.constant dense<64> : tensor<i64>
// CPU-DAG: %[[INFO:.+]] = stablehlo.constant dense<-1> : tensor<4x3xi64>
// CPU: %[[CALL:[^ :]+]]:2 = enzymexla.jit_call @enzymexla_wrapper_lapack_spotrf__batched (%[[UPLO]], %[[N]], %arg0, %[[N]], %[[INFO]]) <operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<[2, 3, 1, 0]> : tensor<4xindex>, dense<> : tensor<0xindex>, dense<[1, 0]> : tensor<2xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 2, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 4, operand_tuple_indices = []>], xla_side_effect_free>
// CPU: return %[[CALL]]#0, %[[CALL]]#1 : tensor<4x3x64x64xf32>, tensor<4x3xi64>
