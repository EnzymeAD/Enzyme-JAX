// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=cpu blas_int_width=64},enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=CPU

module {
  func.func @main(%arg0: tensor<64x64xf32>, %arg1: tensor<64xf32>, %arg2: tensor<64x64xf32>) -> tensor<64x64xf32> {
    %0 = enzymexla.lapack.ormqr %arg0, %arg1, %arg2 <{side = #enzymexla.side<left>}> : (tensor<64x64xf32>, tensor<64xf32>, tensor<64x64xf32>) -> tensor<64x64xf32>
    return %0: tensor<64x64xf32>
  }
}

// CPU: llvm.func @enzymexla_lapacke_sormqr_(i64, i8, i8, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
// CPU-NEXT: llvm.func private @enzymexla_wrapper_lapacke_sormqr_(%arg0: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg1: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg2: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg3: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg4: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg5: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg6: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg7: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg8: !llvm.ptr {llvm.nofree}, %arg9: !llvm.ptr {llvm.nofree, llvm.readonly}) {
// CPU-DAG: %[[LAYOUT:.+]] = llvm.mlir.constant(102 : i64) : i64
// CPU-DAG: %[[ARG0:.+]] = llvm.load %arg0 : !llvm.ptr -> i8
// CPU-DAG: %[[ARG1:.+]] = llvm.load %arg1 : !llvm.ptr -> i8
// CPU-DAG: %[[ARG2:.+]] = llvm.load %arg2 : !llvm.ptr -> i64
// CPU-DAG: %[[ARG3:.+]] = llvm.load %arg3 : !llvm.ptr -> i64
// CPU-DAG: %[[ARG4:.+]] = llvm.load %arg4 : !llvm.ptr -> i64
// CPU-DAG: %[[ARG6:.+]] = llvm.load %arg6 : !llvm.ptr -> i64
// CPU-DAG: %[[ARG9:.+]] = llvm.load %arg9 : !llvm.ptr -> i64
// CPU: llvm.call @enzymexla_lapacke_sormqr_(%[[LAYOUT]], %[[ARG0]], %[[ARG1]], %[[ARG2]], %[[ARG3]], %[[ARG4]], %arg5, %[[ARG6]], %arg7, %arg8, %[[ARG9]]) : (i64, i8, i8, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
// CPU-NEXT: llvm.return
// CPU-NEXT: }
// CPU: func.func @main(%arg0: tensor<64x64xf32>, %arg1: tensor<64xf32>, %arg2: tensor<64x64xf32>) -> tensor<64x64xf32> {
// CPU-DAG: %[[SIDE:.+]] = stablehlo.constant dense<76> : tensor<i8>
// CPU-DAG: %[[TRANS:.+]] = stablehlo.constant dense<78> : tensor<i8>
// CPU-DAG: %[[M:.+]] = stablehlo.constant dense<64> : tensor<i64>
// CPU: %[[CALL:[^ :]+]] = enzymexla.jit_call @enzymexla_wrapper_lapacke_sormqr_ (%[[SIDE]], %[[TRANS]], %[[M]], %[[M]], %[[M]], %arg0, %[[M]], %arg1, %arg2, %[[M]]) <operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>, dense<0> : tensor<1xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 8, operand_tuple_indices = []>], xla_side_effect_free>
// CPU: return %[[CALL]] : tensor<64x64xf32>

module {
  func.func @main(%arg0: tensor<64x64xf32>, %arg1: tensor<64xf32>, %arg2: tensor<64x64xf32>) -> tensor<64x64xf32> {
    %0 = enzymexla.lapack.ormqr %arg0, %arg1, %arg2 <{side = #enzymexla.side<left>, transpose = #enzymexla.transpose<transpose>}> : (tensor<64x64xf32>, tensor<64xf32>, tensor<64x64xf32>) -> tensor<64x64xf32>
    return %0: tensor<64x64xf32>
  }
}

// CPU: llvm.func @enzymexla_lapacke_sormqr_(i64, i8, i8, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
// CPU-NEXT: llvm.func private @enzymexla_wrapper_lapacke_sormqr_(%arg0: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg1: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg2: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg3: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg4: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg5: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg6: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg7: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg8: !llvm.ptr {llvm.nofree}, %arg9: !llvm.ptr {llvm.nofree, llvm.readonly}) {
// CPU-DAG: %[[LAYOUT:.+]] = llvm.mlir.constant(102 : i64) : i64
// CPU-DAG: %[[ARG0:.+]] = llvm.load %arg0 : !llvm.ptr -> i8
// CPU-DAG: %[[ARG1:.+]] = llvm.load %arg1 : !llvm.ptr -> i8
// CPU-DAG: %[[ARG2:.+]] = llvm.load %arg2 : !llvm.ptr -> i64
// CPU-DAG: %[[ARG3:.+]] = llvm.load %arg3 : !llvm.ptr -> i64
// CPU-DAG: %[[ARG4:.+]] = llvm.load %arg4 : !llvm.ptr -> i64
// CPU-DAG: %[[ARG6:.+]] = llvm.load %arg6 : !llvm.ptr -> i64
// CPU-DAG: %[[ARG9:.+]] = llvm.load %arg9 : !llvm.ptr -> i64
// CPU: llvm.call @enzymexla_lapacke_sormqr_(%[[LAYOUT]], %[[ARG0]], %[[ARG1]], %[[ARG2]], %[[ARG3]], %[[ARG4]], %arg5, %[[ARG6]], %arg7, %arg8, %[[ARG9]]) : (i64, i8, i8, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
// CPU-NEXT: llvm.return
// CPU-NEXT: }
// CPU: func.func @main(%arg0: tensor<64x64xf32>, %arg1: tensor<64xf32>, %arg2: tensor<64x64xf32>) -> tensor<64x64xf32> {
// CPU-DAG: %[[SIDE:.+]] = stablehlo.constant dense<76> : tensor<i8>
// CPU-DAG: %[[TRANS:.+]] = stablehlo.constant dense<84> : tensor<i8>
// CPU-DAG: %[[M:.+]] = stablehlo.constant dense<64> : tensor<i64>
// CPU: %[[CALL:[^ :]+]] = enzymexla.jit_call @enzymexla_wrapper_lapacke_sormqr_ (%[[SIDE]], %[[TRANS]], %[[M]], %[[M]], %[[M]], %arg0, %[[M]], %arg1, %arg2, %[[M]]) <operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>, dense<0> : tensor<1xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 8, operand_tuple_indices = []>], xla_side_effect_free>
// CPU: return %[[CALL]] : tensor<64x64xf32>

module {
  func.func @main(%arg0: tensor<64x64xf32>, %arg1: tensor<64xf32>, %arg2: tensor<64x64xf32>) -> tensor<64x64xf32> {
    %0 = enzymexla.lapack.ormqr %arg0, %arg1, %arg2 <{side = #enzymexla.side<right>}> : (tensor<64x64xf32>, tensor<64xf32>, tensor<64x64xf32>) -> tensor<64x64xf32>
    return %0: tensor<64x64xf32>
  }
}

// CPU: llvm.func @enzymexla_lapacke_sormqr_(i64, i8, i8, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
// CPU-NEXT: llvm.func private @enzymexla_wrapper_lapacke_sormqr_(%arg0: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg1: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg2: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg3: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg4: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg5: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg6: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg7: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg8: !llvm.ptr {llvm.nofree}, %arg9: !llvm.ptr {llvm.nofree, llvm.readonly}) {
// CPU-DAG: %[[LAYOUT:.+]] = llvm.mlir.constant(102 : i64) : i64
// CPU-DAG: %[[ARG0:.+]] = llvm.load %arg0 : !llvm.ptr -> i8
// CPU-DAG: %[[ARG1:.+]] = llvm.load %arg1 : !llvm.ptr -> i8
// CPU-DAG: %[[ARG2:.+]] = llvm.load %arg2 : !llvm.ptr -> i64
// CPU-DAG: %[[ARG3:.+]] = llvm.load %arg3 : !llvm.ptr -> i64
// CPU-DAG: %[[ARG4:.+]] = llvm.load %arg4 : !llvm.ptr -> i64
// CPU-DAG: %[[ARG6:.+]] = llvm.load %arg6 : !llvm.ptr -> i64
// CPU-DAG: %[[ARG9:.+]] = llvm.load %arg9 : !llvm.ptr -> i64
// CPU: llvm.call @enzymexla_lapacke_sormqr_(%[[LAYOUT]], %[[ARG0]], %[[ARG1]], %[[ARG2]], %[[ARG3]], %[[ARG4]], %arg5, %[[ARG6]], %arg7, %arg8, %[[ARG9]]) : (i64, i8, i8, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
// CPU-NEXT: llvm.return
// CPU-NEXT: }
// CPU: func.func @main(%arg0: tensor<64x64xf32>, %arg1: tensor<64xf32>, %arg2: tensor<64x64xf32>) -> tensor<64x64xf32> {
// CPU-DAG: %[[SIDE:.+]] = stablehlo.constant dense<82> : tensor<i8>
// CPU-DAG: %[[TRANS:.+]] = stablehlo.constant dense<78> : tensor<i8>
// CPU-DAG: %[[M:.+]] = stablehlo.constant dense<64> : tensor<i64>
// CPU: %[[CALL:[^ :]+]] = enzymexla.jit_call @enzymexla_wrapper_lapacke_sormqr_ (%[[SIDE]], %[[TRANS]], %[[M]], %[[M]], %[[M]], %arg0, %[[M]], %arg1, %arg2, %[[M]]) <operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>, dense<0> : tensor<1xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 8, operand_tuple_indices = []>], xla_side_effect_free>
// CPU: return %[[CALL]] : tensor<64x64xf32>

module {
  func.func @main(%arg0: tensor<64x64xf32>, %arg1: tensor<64xf32>, %arg2: tensor<64x64xf32>) -> tensor<64x64xf32> {
    %0 = enzymexla.lapack.ormqr %arg0, %arg1, %arg2 <{side = #enzymexla.side<right>, transpose = #enzymexla.transpose<transpose>}> : (tensor<64x64xf32>, tensor<64xf32>, tensor<64x64xf32>) -> tensor<64x64xf32>
    return %0: tensor<64x64xf32>
  }
}

// CPU: llvm.func @enzymexla_lapacke_sormqr_(i64, i8, i8, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
// CPU-NEXT: llvm.func private @enzymexla_wrapper_lapacke_sormqr_(%arg0: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg1: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg2: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg3: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg4: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg5: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg6: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg7: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg8: !llvm.ptr {llvm.nofree}, %arg9: !llvm.ptr {llvm.nofree, llvm.readonly}) {
// CPU-DAG: %[[LAYOUT:.+]] = llvm.mlir.constant(102 : i64) : i64
// CPU-DAG: %[[ARG0:.+]] = llvm.load %arg0 : !llvm.ptr -> i8
// CPU-DAG: %[[ARG1:.+]] = llvm.load %arg1 : !llvm.ptr -> i8
// CPU-DAG: %[[ARG2:.+]] = llvm.load %arg2 : !llvm.ptr -> i64
// CPU-DAG: %[[ARG3:.+]] = llvm.load %arg3 : !llvm.ptr -> i64
// CPU-DAG: %[[ARG4:.+]] = llvm.load %arg4 : !llvm.ptr -> i64
// CPU-DAG: %[[ARG6:.+]] = llvm.load %arg6 : !llvm.ptr -> i64
// CPU-DAG: %[[ARG9:.+]] = llvm.load %arg9 : !llvm.ptr -> i64
// CPU: llvm.call @enzymexla_lapacke_sormqr_(%[[LAYOUT]], %[[ARG0]], %[[ARG1]], %[[ARG2]], %[[ARG3]], %[[ARG4]], %arg5, %[[ARG6]], %arg7, %arg8, %[[ARG9]]) : (i64, i8, i8, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
// CPU-NEXT: llvm.return
// CPU-NEXT: }
// CPU: func.func @main(%arg0: tensor<64x64xf32>, %arg1: tensor<64xf32>, %arg2: tensor<64x64xf32>) -> tensor<64x64xf32> {
// CPU-DAG: %[[SIDE:.+]] = stablehlo.constant dense<82> : tensor<i8>
// CPU-DAG: %[[TRANS:.+]] = stablehlo.constant dense<84> : tensor<i8>
// CPU-DAG: %[[M:.+]] = stablehlo.constant dense<64> : tensor<i64>
// CPU: %[[CALL:[^ :]+]] = enzymexla.jit_call @enzymexla_wrapper_lapacke_sormqr_ (%[[SIDE]], %[[TRANS]], %[[M]], %[[M]], %[[M]], %arg0, %[[M]], %arg1, %arg2, %[[M]]) <operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>, dense<0> : tensor<1xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 8, operand_tuple_indices = []>], xla_side_effect_free>
// CPU: return %[[CALL]] : tensor<64x64xf32>

module {
  func.func @main(%arg0: tensor<64x64xf64>, %arg1: tensor<64xf64>, %arg2: tensor<64x64xf64>) -> tensor<64x64xf64> {
    // CPU: enzymexla.jit_call @enzymexla_wrapper_lapacke_dormqr_ (
    %0 = enzymexla.lapack.ormqr %arg0, %arg1, %arg2 <{side = #enzymexla.side<left>}> : (tensor<64x64xf64>, tensor<64xf64>, tensor<64x64xf64>) -> tensor<64x64xf64>
    return %0: tensor<64x64xf64>
  }
}

module {
  func.func @main(%arg0: tensor<64x64xcomplex<f32>>, %arg1: tensor<64xcomplex<f32>>, %arg2: tensor<64x64xcomplex<f32>>) -> tensor<64x64xcomplex<f32>> {
    // CPU: enzymexla.jit_call @enzymexla_wrapper_lapacke_cunmqr_ (
    %0 = enzymexla.lapack.ormqr %arg0, %arg1, %arg2 <{side = #enzymexla.side<left>}> : (tensor<64x64xcomplex<f32>>, tensor<64xcomplex<f32>>, tensor<64x64xcomplex<f32>>) -> tensor<64x64xcomplex<f32>>
    return %0: tensor<64x64xcomplex<f32>>
  }
}

module {
  func.func @main(%arg0: tensor<64x64xcomplex<f64>>, %arg1: tensor<64xcomplex<f64>>, %arg2: tensor<64x64xcomplex<f64>>) -> tensor<64x64xcomplex<f64>> {
    // CPU: enzymexla.jit_call @enzymexla_wrapper_lapacke_zunmqr_ (
    %0 = enzymexla.lapack.ormqr %arg0, %arg1, %arg2 <{side = #enzymexla.side<left>}> : (tensor<64x64xcomplex<f64>>, tensor<64xcomplex<f64>>, tensor<64x64xcomplex<f64>>) -> tensor<64x64xcomplex<f64>>
    return %0: tensor<64x64xcomplex<f64>>
  }
}
