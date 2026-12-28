// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=cpu blas_int_width=64},enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=CPU

// NOTE wide QR (A is m-by-n where m < n) is not yet supported, so we use a square QR (A is m-by-m) instead that models the extraction of the leftmost m columns of A

module {
  func.func @main(%arg0: tensor<32x64xf32>, %arg1: tensor<32xf32>, %arg2: tensor<32x64xf32>) -> tensor<32x64xf32> {
    %0 = "stablehlo.slice"(%arg0) {start_indices = array<i64: 0, 0>, limit_indices = array<i64: 32, 32>, strides = array<i64: 1, 1>} : (tensor<32x64xf32>) -> tensor<32x32xf32>
    %1 = enzymexla.lapack.ormqr %0, %arg1, %arg2 <{side = #enzymexla.side<left>}> : (tensor<32x32xf32>, tensor<32xf32>, tensor<32x64xf32>) -> tensor<32x64xf32>
    return %1: tensor<32x64xf32>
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
// CPU: func.func @main(%arg0: tensor<32x64xf32>, %arg1: tensor<32xf32>, %arg2: tensor<32x64xf32>) -> tensor<32x64xf32> {
// CPU-DAG: %[[SIDE:.+]] = stablehlo.constant dense<76> : tensor<i8>
// CPU-DAG: %[[TRANS:.+]] = stablehlo.constant dense<78> : tensor<i8>
// CPU-DAG: %[[M:.+]] = stablehlo.constant dense<32> : tensor<i64>
// CPU-DAG: %[[N:.+]] = stablehlo.constant dense<64> : tensor<i64>
// CPU: %[[SLICE:.+]] = stablehlo.slice %arg0 [0:32, 0:32]
// CPU: %[[CALL:[^ :]+]] = enzymexla.jit_call @enzymexla_wrapper_lapacke_sormqr_ (%[[SIDE]], %[[TRANS]], %[[M]], %[[N]], %[[M]], %[[SLICE]], %[[M]], %arg1, %arg2, %[[M]]) <operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>, dense<0> : tensor<1xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 8, operand_tuple_indices = []>], xla_side_effect_free>
// CPU: return %[[CALL]] : tensor<32x64xf32>

module {
  func.func @main(%arg0: tensor<32x64xf32>, %arg1: tensor<32xf32>, %arg2: tensor<32x64xf32>) -> tensor<32x64xf32> {
    %0 = "stablehlo.slice"(%arg0) {start_indices = array<i64: 0, 0>, limit_indices = array<i64: 32, 32>, strides = array<i64: 1, 1>} : (tensor<32x64xf32>) -> tensor<32x32xf32>
    %1 = enzymexla.lapack.ormqr %0, %arg1, %arg2 <{side = #enzymexla.side<left>, transpose = #enzymexla.transpose<transpose>}> : (tensor<32x32xf32>, tensor<32xf32>, tensor<32x64xf32>) -> tensor<32x64xf32>
    return %1: tensor<32x64xf32>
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
// CPU: func.func @main(%arg0: tensor<32x64xf32>, %arg1: tensor<32xf32>, %arg2: tensor<32x64xf32>) -> tensor<32x64xf32> {
// CPU-DAG: %[[SIDE:.+]] = stablehlo.constant dense<76> : tensor<i8>
// CPU-DAG: %[[TRANS:.+]] = stablehlo.constant dense<84> : tensor<i8>
// CPU-DAG: %[[M:.+]] = stablehlo.constant dense<32> : tensor<i64>
// CPU-DAG: %[[N:.+]] = stablehlo.constant dense<64> : tensor<i64>
// CPU: %[[SLICE:.+]] = stablehlo.slice %arg0 [0:32, 0:32]
// CPU: %[[CALL:[^ :]+]] = enzymexla.jit_call @enzymexla_wrapper_lapacke_sormqr_ (%[[SIDE]], %[[TRANS]], %[[M]], %[[N]], %[[M]], %[[SLICE]], %[[M]], %arg1, %arg2, %[[M]]) <operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>, dense<0> : tensor<1xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 8, operand_tuple_indices = []>], xla_side_effect_free>
// CPU: return %[[CALL]] : tensor<32x64xf32>

module {
  func.func @main(%arg0: tensor<32x64xf32>, %arg1: tensor<32xf32>, %arg2: tensor<64x32xf32>) -> tensor<64x32xf32> {
    %0 = "stablehlo.slice"(%arg0) {start_indices = array<i64: 0, 0>, limit_indices = array<i64: 32, 32>, strides = array<i64: 1, 1>} : (tensor<32x64xf32>) -> tensor<32x32xf32>
    %1 = enzymexla.lapack.ormqr %0, %arg1, %arg2 <{side = #enzymexla.side<right>}> : (tensor<32x32xf32>, tensor<32xf32>, tensor<64x32xf32>) -> tensor<64x32xf32>
    return %1: tensor<64x32xf32>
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
// CPU: func.func @main(%arg0: tensor<32x64xf32>, %arg1: tensor<32xf32>, %arg2: tensor<64x32xf32>) -> tensor<64x32xf32> {
// CPU-DAG: %[[SIDE:.+]] = stablehlo.constant dense<82> : tensor<i8>
// CPU-DAG: %[[TRANS:.+]] = stablehlo.constant dense<78> : tensor<i8>
// CPU-DAG: %[[M:.+]] = stablehlo.constant dense<64> : tensor<i64>
// CPU-DAG: %[[N:.+]] = stablehlo.constant dense<32> : tensor<i64>
// CPU: %[[SLICE:.+]] = stablehlo.slice %arg0 [0:32, 0:32]
// CPU: %[[CALL:[^ :]+]] = enzymexla.jit_call @enzymexla_wrapper_lapacke_sormqr_ (%[[SIDE]], %[[TRANS]], %[[M]], %[[N]], %[[N]], %[[SLICE]], %[[N]], %arg1, %arg2, %[[M]]) <operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>, dense<0> : tensor<1xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 8, operand_tuple_indices = []>], xla_side_effect_free>
// CPU: return %[[CALL]] : tensor<64x32xf32>

module {
  func.func @main(%arg0: tensor<32x64xf32>, %arg1: tensor<32xf32>, %arg2: tensor<64x32xf32>) -> tensor<64x32xf32> {
    %0 = "stablehlo.slice"(%arg0) {start_indices = array<i64: 0, 0>, limit_indices = array<i64: 32, 32>, strides = array<i64: 1, 1>} : (tensor<32x64xf32>) -> tensor<32x32xf32>
    %1 = enzymexla.lapack.ormqr %0, %arg1, %arg2 <{side = #enzymexla.side<right>, transpose = #enzymexla.transpose<transpose>}> : (tensor<32x32xf32>, tensor<32xf32>, tensor<64x32xf32>) -> tensor<64x32xf32>
    return %1: tensor<64x32xf32>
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
// CPU: func.func @main(%arg0: tensor<32x64xf32>, %arg1: tensor<32xf32>, %arg2: tensor<64x32xf32>) -> tensor<64x32xf32> {
// CPU-DAG: %[[SIDE:.+]] = stablehlo.constant dense<82> : tensor<i8>
// CPU-DAG: %[[TRANS:.+]] = stablehlo.constant dense<84> : tensor<i8>
// CPU-DAG: %[[M:.+]] = stablehlo.constant dense<64> : tensor<i64>
// CPU-DAG: %[[N:.+]] = stablehlo.constant dense<32> : tensor<i64>
// CPU: %[[SLICE:.+]] = stablehlo.slice %arg0 [0:32, 0:32]
// CPU: %[[CALL:[^ :]+]] = enzymexla.jit_call @enzymexla_wrapper_lapacke_sormqr_ (%[[SIDE]], %[[TRANS]], %[[M]], %[[N]], %[[N]], %[[SLICE]], %[[N]], %arg1, %arg2, %[[M]]) <operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>, dense<0> : tensor<1xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 8, operand_tuple_indices = []>], xla_side_effect_free>
// CPU: return %[[CALL]] : tensor<64x32xf32>

module {
  func.func @main(%arg0: tensor<32x64xf64>, %arg1: tensor<32xf64>, %arg2: tensor<32x64xf64>) -> tensor<32x64xf64> {
    %0 = "stablehlo.slice"(%arg0) {start_indices = array<i64: 0, 0>, limit_indices = array<i64: 32, 32>, strides = array<i64: 1, 1>} : (tensor<32x64xf64>) -> tensor<32x32xf64>
    // CPU: enzymexla.jit_call @enzymexla_wrapper_lapacke_dormqr_ (
    %1 = enzymexla.lapack.ormqr %0, %arg1, %arg2 <{side = #enzymexla.side<left>}> : (tensor<32x32xf64>, tensor<32xf64>, tensor<32x64xf64>) -> tensor<32x64xf64>
    return %1: tensor<32x64xf64>
  }
}

module {
  func.func @main(%arg0: tensor<32x64xcomplex<f32>>, %arg1: tensor<32xcomplex<f32>>, %arg2: tensor<32x64xcomplex<f32>>) -> tensor<32x64xcomplex<f32>> {
    %0 = "stablehlo.slice"(%arg0) {start_indices = array<i64: 0, 0>, limit_indices = array<i64: 32, 32>, strides = array<i64: 1, 1>} : (tensor<32x64xcomplex<f32>>) -> tensor<32x32xcomplex<f32>>
    // CPU: enzymexla.jit_call @enzymexla_wrapper_lapacke_cunmqr_ (
    %1 = enzymexla.lapack.ormqr %0, %arg1, %arg2 <{side = #enzymexla.side<left>}> : (tensor<32x32xcomplex<f32>>, tensor<32xcomplex<f32>>, tensor<32x64xcomplex<f32>>) -> tensor<32x64xcomplex<f32>>
    return %1: tensor<32x64xcomplex<f32>>
  }
}

module {
  func.func @main(%arg0: tensor<32x64xcomplex<f64>>, %arg1: tensor<32xcomplex<f64>>, %arg2: tensor<32x64xcomplex<f64>>) -> tensor<32x64xcomplex<f64>> {
    %0 = "stablehlo.slice"(%arg0) {start_indices = array<i64: 0, 0>, limit_indices = array<i64: 32, 32>, strides = array<i64: 1, 1>} : (tensor<32x64xcomplex<f64>>) -> tensor<32x32xcomplex<f64>>
    // CPU: enzymexla.jit_call @enzymexla_wrapper_lapacke_zunmqr_ (
    %1 = enzymexla.lapack.ormqr %0, %arg1, %arg2 <{side = #enzymexla.side<left>}> : (tensor<32x32xcomplex<f64>>, tensor<32xcomplex<f64>>, tensor<32x64xcomplex<f64>>) -> tensor<32x64xcomplex<f64>>
    return %1: tensor<32x64xcomplex<f64>>
  }
}
