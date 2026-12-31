// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=cpu blas_int_width=64},enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=CPU

module {
  func.func @main(%arg0: tensor<64x32xf32>, %arg1: tensor<32x32xf32>, %arg2: tensor<64x48xf32>) -> tensor<64x48xf32> {
    %0 = enzymexla.lapack.gemqrt %arg0, %arg1, %arg2 <{side = #enzymexla.side<left>}> : (tensor<64x32xf32>, tensor<32x32xf32>, tensor<64x48xf32>) -> tensor<64x48xf32>
    return %0: tensor<64x48xf32>
  }
}

// CPU: llvm.func @enzymexla_lapack_sgemqrt_(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64)
// CPU: llvm.func private @enzymexla_wrapper_lapack_sgemqrt_(%arg0: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg1: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg2: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg3: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg4: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg5: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg6: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg7: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg8: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg9: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg10: !llvm.ptr {llvm.nofree}, %arg11: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg12: !llvm.ptr {llvm.nofree, llvm.readonly}) {
// CPU-DAG: %[[ONE:.+]] = llvm.mlir.constant(1 : i64) : i64
// CPU-DAG: %[[ELEMENT_BYTES:.+]] = llvm.mlir.constant(4 : i64) : i64
// CPU-DAG: %[[ZERO:.+]] = llvm.mlir.constant(0 : i64) : i64
// CPU: llvm.store %[[ZERO]], %[[INFO:.+]] : i64, !llvm.ptr
// CPU: %[[SIZE:.+]] = llvm.load %arg12 : !llvm.ptr -> i64
// CPU: %[[BYTES:.+]] = llvm.mul %[[SIZE]], %[[ELEMENT_BYTES]] : i64
// CPU: %[[WORK:.+]] = llvm.call @malloc(%[[BYTES]])
// CPU: llvm.call @enzymexla_lapack_sgemqrt_(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %arg6, %arg7, %arg8, %arg9, %arg10, %arg11, %[[WORK]], %[[INFO]], %[[ONE]], %[[ONE]])
// CPU: llvm.call @free(%[[WORK]])
// CPU-NEXT: llvm.return
// CPU-NEXT: }
// CPU: func.func @main(%arg0: tensor<64x32xf32>, %arg1: tensor<32x32xf32>, %arg2: tensor<64x48xf32>) -> tensor<64x48xf32> {
// CPU-DAG: %[[SIDE:.+]] = stablehlo.constant dense<76> : tensor<i8>
// CPU-DAG: %[[TRANS:.+]] = stablehlo.constant dense<78> : tensor<i8>
// CPU-DAG: %[[M:.+]] = stablehlo.constant dense<64> : tensor<i64>
// CPU-DAG: %[[N:.+]] = stablehlo.constant dense<48> : tensor<i64>
// CPU-DAG: %[[K:.+]] = stablehlo.constant dense<32> : tensor<i64>
// CPU-DAG: %[[WORK_SIZE:.+]] = stablehlo.constant dense<1536> : tensor<i64>
// CPU: %[[CALL:[^ :]+]] = enzymexla.jit_call @enzymexla_wrapper_lapack_sgemqrt_ (%[[SIDE]], %[[TRANS]], %[[M]], %[[N]], %[[K]], %[[K]], %arg0, %[[M]], %arg1, %[[K]], %arg2, %[[M]], %[[WORK_SIZE]]) <operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 10, operand_tuple_indices = []>], xla_side_effect_free>
// CPU: return %[[CALL]] : tensor<64x48xf32>

module {
  func.func @main(%arg0: tensor<64x32xf32>, %arg1: tensor<32x32xf32>, %arg2: tensor<64x48xf32>) -> tensor<64x48xf32> {
    %0 = enzymexla.lapack.gemqrt %arg0, %arg1, %arg2 <{side = #enzymexla.side<left>, transpose = #enzymexla.transpose<transpose>}> : (tensor<64x32xf32>, tensor<32x32xf32>, tensor<64x48xf32>) -> tensor<64x48xf32>
    return %0: tensor<64x48xf32>
  }
}

// CPU: llvm.func @enzymexla_lapack_sgemqrt_(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64)
// CPU: llvm.func private @enzymexla_wrapper_lapack_sgemqrt_(%arg0: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg1: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg2: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg3: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg4: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg5: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg6: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg7: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg8: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg9: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg10: !llvm.ptr {llvm.nofree}, %arg11: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg12: !llvm.ptr {llvm.nofree, llvm.readonly}) {
// CPU-DAG: %[[ONE:.+]] = llvm.mlir.constant(1 : i64) : i64
// CPU-DAG: %[[ELEMENT_BYTES:.+]] = llvm.mlir.constant(4 : i64) : i64
// CPU-DAG: %[[ZERO:.+]] = llvm.mlir.constant(0 : i64) : i64
// CPU: llvm.store %[[ZERO]], %[[INFO:.+]] : i64, !llvm.ptr
// CPU: %[[SIZE:.+]] = llvm.load %arg12 : !llvm.ptr -> i64
// CPU: %[[BYTES:.+]] = llvm.mul %[[SIZE]], %[[ELEMENT_BYTES]] : i64
// CPU: %[[WORK:.+]] = llvm.call @malloc(%[[BYTES]])
// CPU: llvm.call @enzymexla_lapack_sgemqrt_(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %arg6, %arg7, %arg8, %arg9, %arg10, %arg11, %[[WORK]], %[[INFO]], %[[ONE]], %[[ONE]])
// CPU: llvm.call @free(%[[WORK]])
// CPU-NEXT: llvm.return
// CPU-NEXT: }
// CPU: func.func @main(%arg0: tensor<64x32xf32>, %arg1: tensor<32x32xf32>, %arg2: tensor<64x48xf32>) -> tensor<64x48xf32> {
// CPU-DAG: %[[SIDE:.+]] = stablehlo.constant dense<76> : tensor<i8>
// CPU-DAG: %[[TRANS:.+]] = stablehlo.constant dense<84> : tensor<i8>
// CPU-DAG: %[[M:.+]] = stablehlo.constant dense<64> : tensor<i64>
// CPU-DAG: %[[N:.+]] = stablehlo.constant dense<48> : tensor<i64>
// CPU-DAG: %[[K:.+]] = stablehlo.constant dense<32> : tensor<i64>
// CPU-DAG: %[[WORK_SIZE:.+]] = stablehlo.constant dense<1536> : tensor<i64>
// CPU: %[[CALL:[^ :]+]] = enzymexla.jit_call @enzymexla_wrapper_lapack_sgemqrt_ (%[[SIDE]], %[[TRANS]], %[[M]], %[[N]], %[[K]], %[[K]], %arg0, %[[M]], %arg1, %[[K]], %arg2, %[[M]], %[[WORK_SIZE]]) <operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 10, operand_tuple_indices = []>], xla_side_effect_free>
// CPU: return %[[CALL]] : tensor<64x48xf32>

module {
  func.func @main(%arg0: tensor<64x32xf32>, %arg1: tensor<32x32xf32>, %arg2: tensor<48x64xf32>) -> tensor<48x64xf32> {
    %0 = enzymexla.lapack.gemqrt %arg0, %arg1, %arg2 <{side = #enzymexla.side<right>}> : (tensor<64x32xf32>, tensor<32x32xf32>, tensor<48x64xf32>) -> tensor<48x64xf32>
    return %0: tensor<48x64xf32>
  }
}

// CPU: llvm.func @enzymexla_lapack_sgemqrt_(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64)
// CPU: llvm.func private @enzymexla_wrapper_lapack_sgemqrt_(%arg0: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg1: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg2: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg3: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg4: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg5: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg6: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg7: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg8: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg9: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg10: !llvm.ptr {llvm.nofree}, %arg11: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg12: !llvm.ptr {llvm.nofree, llvm.readonly}) {
// CPU-DAG: %[[ONE:.+]] = llvm.mlir.constant(1 : i64) : i64
// CPU-DAG: %[[ELEMENT_BYTES:.+]] = llvm.mlir.constant(4 : i64) : i64
// CPU-DAG: %[[ZERO:.+]] = llvm.mlir.constant(0 : i64) : i64
// CPU: llvm.store %[[ZERO]], %[[INFO:.+]] : i64, !llvm.ptr
// CPU: %[[SIZE:.+]] = llvm.load %arg12 : !llvm.ptr -> i64
// CPU: %[[BYTES:.+]] = llvm.mul %[[SIZE]], %[[ELEMENT_BYTES]] : i64
// CPU: %[[WORK:.+]] = llvm.call @malloc(%[[BYTES]])
// CPU: llvm.call @enzymexla_lapack_sgemqrt_(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %arg6, %arg7, %arg8, %arg9, %arg10, %arg11, %[[WORK]], %[[INFO]], %[[ONE]], %[[ONE]])
// CPU: llvm.call @free(%[[WORK]])
// CPU-NEXT: llvm.return
// CPU-NEXT: }
// CPU: func.func @main(%arg0: tensor<64x32xf32>, %arg1: tensor<32x32xf32>, %arg2: tensor<48x64xf32>) -> tensor<48x64xf32> {
// CPU-DAG: %[[SIDE:.+]] = stablehlo.constant dense<82> : tensor<i8>
// CPU-DAG: %[[TRANS:.+]] = stablehlo.constant dense<78> : tensor<i8>
// CPU-DAG: %[[M:.+]] = stablehlo.constant dense<48> : tensor<i64>
// CPU-DAG: %[[N:.+]] = stablehlo.constant dense<64> : tensor<i64>
// CPU-DAG: %[[K:.+]] = stablehlo.constant dense<32> : tensor<i64>
// CPU-DAG: %[[WORK_SIZE:.+]] = stablehlo.constant dense<1536> : tensor<i64>
// CPU: %[[CALL:[^ :]+]] = enzymexla.jit_call @enzymexla_wrapper_lapack_sgemqrt_ (%[[SIDE]], %[[TRANS]], %[[M]], %[[N]], %[[K]], %[[K]], %arg0, %[[N]], %arg1, %[[K]], %arg2, %[[M]], %[[WORK_SIZE]]) <operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 10, operand_tuple_indices = []>], xla_side_effect_free>
// CPU: return %[[CALL]] : tensor<48x64xf32>

module {
  func.func @main(%arg0: tensor<64x32xf32>, %arg1: tensor<32x32xf32>, %arg2: tensor<48x64xf32>) -> tensor<48x64xf32> {
    %0 = enzymexla.lapack.gemqrt %arg0, %arg1, %arg2 <{side = #enzymexla.side<right>, transpose = #enzymexla.transpose<transpose>}> : (tensor<64x32xf32>, tensor<32x32xf32>, tensor<48x64xf32>) -> tensor<48x64xf32>
    return %0: tensor<48x64xf32>
  }
}

// CPU: llvm.func @enzymexla_lapack_sgemqrt_(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64)
// CPU: llvm.func private @enzymexla_wrapper_lapack_sgemqrt_(%arg0: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg1: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg2: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg3: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg4: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg5: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg6: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg7: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg8: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg9: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg10: !llvm.ptr {llvm.nofree}, %arg11: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg12: !llvm.ptr {llvm.nofree, llvm.readonly}) {
// CPU-DAG: %[[ONE:.+]] = llvm.mlir.constant(1 : i64) : i64
// CPU-DAG: %[[ELEMENT_BYTES:.+]] = llvm.mlir.constant(4 : i64) : i64
// CPU-DAG: %[[ZERO:.+]] = llvm.mlir.constant(0 : i64) : i64
// CPU: llvm.store %[[ZERO]], %[[INFO:.+]] : i64, !llvm.ptr
// CPU: %[[SIZE:.+]] = llvm.load %arg12 : !llvm.ptr -> i64
// CPU: %[[BYTES:.+]] = llvm.mul %[[SIZE]], %[[ELEMENT_BYTES]] : i64
// CPU: %[[WORK:.+]] = llvm.call @malloc(%[[BYTES]])
// CPU: llvm.call @enzymexla_lapack_sgemqrt_(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %arg6, %arg7, %arg8, %arg9, %arg10, %arg11, %[[WORK]], %[[INFO]], %[[ONE]], %[[ONE]])
// CPU: llvm.call @free(%[[WORK]])
// CPU-NEXT: llvm.return
// CPU-NEXT: }
// CPU: func.func @main(%arg0: tensor<64x32xf32>, %arg1: tensor<32x32xf32>, %arg2: tensor<48x64xf32>) -> tensor<48x64xf32> {
// CPU-DAG: %[[SIDE:.+]] = stablehlo.constant dense<82> : tensor<i8>
// CPU-DAG: %[[TRANS:.+]] = stablehlo.constant dense<84> : tensor<i8>
// CPU-DAG: %[[M:.+]] = stablehlo.constant dense<48> : tensor<i64>
// CPU-DAG: %[[N:.+]] = stablehlo.constant dense<64> : tensor<i64>
// CPU-DAG: %[[K:.+]] = stablehlo.constant dense<32> : tensor<i64>
// CPU-DAG: %[[WORK_SIZE:.+]] = stablehlo.constant dense<1536> : tensor<i64>
// CPU: %[[CALL:[^ :]+]] = enzymexla.jit_call @enzymexla_wrapper_lapack_sgemqrt_ (%[[SIDE]], %[[TRANS]], %[[M]], %[[N]], %[[K]], %[[K]], %arg0, %[[N]], %arg1, %[[K]], %arg2, %[[M]], %[[WORK_SIZE]]) <operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 10, operand_tuple_indices = []>], xla_side_effect_free>
// CPU: return %[[CALL]] : tensor<48x64xf32>

module {
  func.func @main(%arg0: tensor<64x32xf64>, %arg1: tensor<32x32xf64>, %arg2: tensor<64x48xf64>) -> tensor<64x48xf64> {
    // CPU: enzymexla.jit_call @enzymexla_wrapper_lapack_dgemqrt_ (
    %0 = enzymexla.lapack.gemqrt %arg0, %arg1, %arg2 <{side = #enzymexla.side<left>}> : (tensor<64x32xf64>, tensor<32x32xf64>, tensor<64x48xf64>) -> tensor<64x48xf64>
    return %0: tensor<64x48xf64>
  }
}

module {
  func.func @main(%arg0: tensor<64x32xcomplex<f32>>, %arg1: tensor<32x32xcomplex<f32>>, %arg2: tensor<64x48xcomplex<f32>>) -> tensor<64x48xcomplex<f32>> {
    // CPU: enzymexla.jit_call @enzymexla_wrapper_lapack_cgemqrt_ (
    %0 = enzymexla.lapack.gemqrt %arg0, %arg1, %arg2 <{side = #enzymexla.side<left>}> : (tensor<64x32xcomplex<f32>>, tensor<32x32xcomplex<f32>>, tensor<64x48xcomplex<f32>>) -> tensor<64x48xcomplex<f32>>
    return %0: tensor<64x48xcomplex<f32>>
  }
}

module {
  func.func @main(%arg0: tensor<64x32xcomplex<f64>>, %arg1: tensor<32x32xcomplex<f64>>, %arg2: tensor<64x48xcomplex<f64>>) -> tensor<64x48xcomplex<f64>> {
    // CPU: enzymexla.jit_call @enzymexla_wrapper_lapack_zgemqrt_ (
    %0 = enzymexla.lapack.gemqrt %arg0, %arg1, %arg2 <{side = #enzymexla.side<left>}> : (tensor<64x32xcomplex<f64>>, tensor<32x32xcomplex<f64>>, tensor<64x48xcomplex<f64>>) -> tensor<64x48xcomplex<f64>>
    return %0: tensor<64x48xcomplex<f64>>
  }
}
