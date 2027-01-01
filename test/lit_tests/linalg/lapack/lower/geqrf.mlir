// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=cpu blas_int_width=64},enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=CPU
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=cpu blas_int_width=32},enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=CPU32
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=cuda},enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=CUDA
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=rocm},enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=ROCM
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=tpu},enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=TPU

module {
  func.func @main(%arg0: tensor<64x64xf32>) -> (tensor<64x64xf32>, tensor<64xf32>, tensor<i64>) {
    %0:3 = enzymexla.lapack.geqrf %arg0 : (tensor<64x64xf32>) -> (tensor<64x64xf32>, tensor<64xf32>, tensor<i64>)
    return %0#0, %0#1, %0#2 : tensor<64x64xf32>, tensor<64xf32>, tensor<i64>
  }
}

// CPU: llvm.func @enzymexla_lapack_sgeqrf_(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr)
// CPU: llvm.func private @enzymexla_wrapper_lapack_sgeqrf_(%arg0: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg1: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg2: !llvm.ptr {llvm.nofree}, %arg3: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg4: !llvm.ptr {llvm.nofree, llvm.writeonly}, %arg5: !llvm.ptr {llvm.nofree, llvm.writeonly}) {
// CPU-DAG: %[[ONE:.+]] = llvm.mlir.constant(1 : i64) : i64
// CPU-DAG: %[[ELEMENT_BYTES:.+]] = llvm.mlir.constant(4 : i64) : i64
// CPU-DAG: %[[QUERY:.+]] = llvm.mlir.constant(-1 : i64) : i64
// CPU: llvm.store %[[QUERY]], %[[LWORK:.+]] : i64, !llvm.ptr
// CPU: %[[OPTIMAL:.+]] = llvm.alloca %[[ONE]] x f32
// CPU: llvm.call @enzymexla_lapack_sgeqrf_(%arg0, %arg1, %arg2, %arg3, %arg4, %[[OPTIMAL]], %[[LWORK]], %arg5)
// CPU: %[[REAL_SIZE:.+]] = llvm.load %[[OPTIMAL]] : !llvm.ptr -> f32
// CPU: %[[SIZE:.+]] = llvm.fptosi %[[REAL_SIZE]] : f32 to i64
// CPU: llvm.store %[[SIZE]], %[[LWORK]] : i64, !llvm.ptr
// CPU: %[[BYTES:.+]] = llvm.mul %[[SIZE]], %[[ELEMENT_BYTES]] : i64
// CPU: %[[WORK:.+]] = llvm.call @malloc(%[[BYTES]])
// CPU: llvm.call @enzymexla_lapack_sgeqrf_(%arg0, %arg1, %arg2, %arg3, %arg4, %[[WORK]], %[[LWORK]], %arg5)
// CPU: llvm.call @free(%[[WORK]])
// CPU-NEXT: llvm.return
// CPU-NEXT: }
// CPU: func.func @main(%arg0: tensor<64x64xf32>) -> (tensor<64x64xf32>, tensor<64xf32>, tensor<i64>) {
// CPU-DAG: %[[M:.+]] = stablehlo.constant dense<64> : tensor<i64>
// CPU-DAG: %[[TAU:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<64xf32>
// CPU-DAG: %[[INFO:.+]] = stablehlo.constant dense<-1> : tensor<i64>
// CPU: %[[CALL:[^ :]+]]:3 = enzymexla.jit_call @enzymexla_wrapper_lapack_sgeqrf_ (%[[M]], %[[M]], %arg0, %[[M]], %[[TAU]], %[[INFO]]) <operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>, dense<0> : tensor<1xindex>, dense<> : tensor<0xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 2, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 4, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [2], operand_index = 5, operand_tuple_indices = []>], xla_side_effect_free>
// CPU: return %[[CALL]]#0, %[[CALL]]#1, %[[CALL]]#2 : tensor<64x64xf32>, tensor<64xf32>, tensor<i64>

// CUDA: func.func @main(%arg0: tensor<64x64xf32>) -> (tensor<64x64xf32>, tensor<64xf32>, tensor<i64>) {
// CUDA-NEXT:   %c = stablehlo.constant dense<0> : tensor<i64>
// CUDA-NEXT:   %0:2 = stablehlo.custom_call @cusolver_geqrf_ffi(%arg0) {api_version = 4 : i32, operand_layouts = [dense<[0, 1]> : tensor<2xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>], result_layouts = [dense<[0, 1]> : tensor<2xindex>, dense<0> : tensor<1xindex>]} : (tensor<64x64xf32>) -> (tensor<64x64xf32>, tensor<64xf32>)
// CUDA-NEXT:   return %0#0, %0#1, %c : tensor<64x64xf32>, tensor<64xf32>, tensor<i64>
// CUDA-NEXT: }

// ROCM: func.func @main(%arg0: tensor<64x64xf32>) -> (tensor<64x64xf32>, tensor<64xf32>, tensor<i64>) {
// ROCM-NEXT:   %c = stablehlo.constant dense<0> : tensor<i64>
// ROCM-NEXT:   %0:2 = stablehlo.custom_call @hipsolver_geqrf_ffi(%arg0) {api_version = 4 : i32, operand_layouts = [dense<[0, 1]> : tensor<2xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>], result_layouts = [dense<[0, 1]> : tensor<2xindex>, dense<0> : tensor<1xindex>]} : (tensor<64x64xf32>) -> (tensor<64x64xf32>, tensor<64xf32>)
// ROCM-NEXT:   return %0#0, %0#1, %c : tensor<64x64xf32>, tensor<64xf32>, tensor<i64>
// ROCM-NEXT: }

// TPU: func.func @main(%arg0: tensor<64x64xf32>) -> (tensor<64x64xf32>, tensor<64xf32>, tensor<i64>) {
// TPU-NEXT:   %c = stablehlo.constant dense<0> : tensor<i64>
// TPU-NEXT:   %0:2 = stablehlo.custom_call @Qr(%arg0) : (tensor<64x64xf32>) -> (tensor<64x64xf32>, tensor<64xf32>)
// TPU-NEXT:   return %0#0, %0#1, %c : tensor<64x64xf32>, tensor<64xf32>, tensor<i64>
// TPU-NEXT: }

module {
  // CPU: func.func @main(%arg0: tensor<64x64xf64>) -> (tensor<64x64xf64>, tensor<64xf64>, tensor<i64>) {
  func.func @main(%arg0: tensor<64x64xf64>) -> (tensor<64x64xf64>, tensor<64xf64>, tensor<i64>) {
    // CPU: enzymexla.jit_call @enzymexla_wrapper_lapack_dgeqrf_ (
    %0:3 = enzymexla.lapack.geqrf %arg0 : (tensor<64x64xf64>) -> (tensor<64x64xf64>, tensor<64xf64>, tensor<i64>)
    return %0#0, %0#1, %0#2 : tensor<64x64xf64>, tensor<64xf64>, tensor<i64>
  }
}

module {
  // CPU: func.func @main(%arg0: tensor<64x64xcomplex<f32>>) -> (tensor<64x64xcomplex<f32>>, tensor<64xcomplex<f32>>, tensor<i64>) {
  func.func @main(%arg0: tensor<64x64xcomplex<f32>>) -> (tensor<64x64xcomplex<f32>>, tensor<64xcomplex<f32>>, tensor<i64>) {
    // CPU: enzymexla.jit_call @enzymexla_wrapper_lapack_cgeqrf_ (
    %0:3 = enzymexla.lapack.geqrf %arg0 : (tensor<64x64xcomplex<f32>>) -> (tensor<64x64xcomplex<f32>>, tensor<64xcomplex<f32>>, tensor<i64>)
    return %0#0, %0#1, %0#2 : tensor<64x64xcomplex<f32>>, tensor<64xcomplex<f32>>, tensor<i64>
  }
}

module {
  // CPU: func.func @main(%arg0: tensor<64x64xcomplex<f64>>) -> (tensor<64x64xcomplex<f64>>, tensor<64xcomplex<f64>>, tensor<i64>) {
  func.func @main(%arg0: tensor<64x64xcomplex<f64>>) -> (tensor<64x64xcomplex<f64>>, tensor<64xcomplex<f64>>, tensor<i64>) {
    // CPU: enzymexla.jit_call @enzymexla_wrapper_lapack_zgeqrf_ (
    %0:3 = enzymexla.lapack.geqrf %arg0 : (tensor<64x64xcomplex<f64>>) -> (tensor<64x64xcomplex<f64>>, tensor<64xcomplex<f64>>, tensor<i64>)
    return %0#0, %0#1, %0#2 : tensor<64x64xcomplex<f64>>, tensor<64xcomplex<f64>>, tensor<i64>
  }
}

// CPU32: llvm.func private @enzymexla_wrapper_lapack_zgeqrf_(
// CPU32-DAG: %[[ELEMENT_BYTES:.+]] = llvm.mlir.constant(16 : i64) : i64
// CPU32: %[[OPTIMAL:.+]] = llvm.alloca %{{.+}} x !llvm.struct<(f64, f64)>
// CPU32: %[[REAL_SIZE:.+]] = llvm.load %[[OPTIMAL]] : !llvm.ptr -> f64
// CPU32: %[[LWORK:.+]] = llvm.fptosi %[[REAL_SIZE]] : f64 to i32
// CPU32: llvm.store %[[LWORK]], %{{.+}} : i32, !llvm.ptr
// CPU32: %[[SIZE:.+]] = llvm.sext %[[LWORK]] : i32 to i64
// CPU32: %[[BYTES:.+]] = llvm.mul %[[SIZE]], %[[ELEMENT_BYTES]] : i64
// CPU32: llvm.call @malloc(%[[BYTES]])
