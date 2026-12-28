// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=cpu blas_int_width=64},enzyme-hlo-opt,drop-unsupported-attributes)" %s | FileCheck %s --check-prefix=CPU

// `?gesdd` takes the real workspace `rwork` between `lwork` and `iwork`

module {
  func.func @main(%arg0: tensor<8x6xcomplex<f64>>) -> (tensor<8x6xcomplex<f64>>, tensor<6xf64>, tensor<6x6xcomplex<f64>>, tensor<i64>) {
    %0:4 = enzymexla.lapack.gesdd %arg0 : (tensor<8x6xcomplex<f64>>) -> (tensor<8x6xcomplex<f64>>, tensor<6xf64>, tensor<6x6xcomplex<f64>>, tensor<i64>)
    return %0#0, %0#1, %0#2, %0#3 : tensor<8x6xcomplex<f64>>, tensor<6xf64>, tensor<6x6xcomplex<f64>>, tensor<i64>
  }
}

module {
  func.func @main(%arg0: tensor<8x6xcomplex<f64>>) -> tensor<6xf64> {
    %0:4 = enzymexla.lapack.gesdd %arg0 <{compute_uv = false}> : (tensor<8x6xcomplex<f64>>) -> (tensor<8x6xcomplex<f64>>, tensor<6xf64>, tensor<6x6xcomplex<f64>>, tensor<i64>)
    return %0#1 : tensor<6xf64>
  }
}

// CPU: llvm.func @enzymexla_lapack_zgesdd_(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64)
// CPU-NEXT: llvm.func private @enzymexla_wrapper_lapack_zgesdd_(%arg0: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg1: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg2: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg3: !llvm.ptr {llvm.nofree}, %arg4: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg5: !llvm.ptr {llvm.nofree, llvm.writeonly}, %arg6: !llvm.ptr {llvm.nofree, llvm.writeonly}, %arg7: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg8: !llvm.ptr {llvm.nofree, llvm.writeonly}, %arg9: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg10: !llvm.ptr {llvm.nofree, llvm.writeonly}, %arg11: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg12: !llvm.ptr {llvm.nofree, llvm.readonly}) {
// CPU-DAG: %[[TWO:.+]] = llvm.mlir.constant(2 : i64) : i64
// CPU: %[[LWORK:.+]] = llvm.alloca %{{.+}} x i64 : (i64) -> !llvm.ptr
// CPU-NEXT: llvm.store %{{.+}}, %[[LWORK]] : i64, !llvm.ptr
// CPU-NEXT: %[[RWORKSIZE:.+]] = llvm.load %arg11 : !llvm.ptr -> i64
// CPU-NEXT: %[[RWORK:.+]] = llvm.alloca %[[RWORKSIZE]] x f64 : (i64) -> !llvm.ptr
// CPU-NEXT: %[[IWORKSIZE:.+]] = llvm.load %arg12 : !llvm.ptr -> i64
// CPU-NEXT: %[[IWORK:.+]] = llvm.alloca %[[IWORKSIZE]] x i64 : (i64) -> !llvm.ptr
// CPU-NEXT: %[[QUERY:.+]] = llvm.alloca %[[TWO]] x f64 : (i64) -> !llvm.ptr
// CPU-NEXT: llvm.call @enzymexla_lapack_zgesdd_(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %arg6, %arg7, %arg8, %arg9, %[[QUERY]], %[[LWORK]], %[[RWORK]], %[[IWORK]], %arg10, %{{.+}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
// CPU-NEXT: %[[OPTIMAL:.+]] = llvm.load %[[QUERY]] : !llvm.ptr -> f64
// CPU-NEXT: %[[SIZE:.+]] = llvm.fptosi %[[OPTIMAL]] : f64 to i64
// CPU-NEXT: llvm.store %[[SIZE]], %[[LWORK]] : i64, !llvm.ptr
// CPU-NEXT: %[[REALS:.+]] = llvm.mul %[[SIZE]], %[[TWO]] : i64
// CPU-NEXT: %[[WORK:.+]] = llvm.alloca %[[REALS]] x f64 : (i64) -> !llvm.ptr
// CPU-NEXT: llvm.call @enzymexla_lapack_zgesdd_(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %arg6, %arg7, %arg8, %arg9, %[[WORK]], %[[LWORK]], %[[RWORK]], %[[IWORK]], %arg10, %{{.+}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
// CPU-NEXT: llvm.return
// CPU-NEXT: }
// CPU: func.func @main(%arg0: tensor<8x6xcomplex<f64>>) -> (tensor<8x6xcomplex<f64>>, tensor<6xf64>, tensor<6x6xcomplex<f64>>, tensor<i64>) {
// CPU-DAG: %[[JOB:.+]] = stablehlo.constant dense<83> : tensor<i8>
// CPU-DAG: %[[M:.+]] = stablehlo.constant dense<8> : tensor<i64>
// CPU-DAG: %[[N:.+]] = stablehlo.constant dense<6> : tensor<i64>
// CPU-DAG: %[[S:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<6xf64>
// CPU-DAG: %[[U:.+]] = stablehlo.constant dense<(0.000000e+00,0.000000e+00)> : tensor<8x6xcomplex<f64>>
// CPU-DAG: %[[VT:.+]] = stablehlo.constant dense<(0.000000e+00,0.000000e+00)> : tensor<6x6xcomplex<f64>>
// CPU-DAG: %[[INFO:.+]] = stablehlo.constant dense<0> : tensor<i64>
// CPU-DAG: %[[RWORKSIZE:.+]] = stablehlo.constant dense<210> : tensor<i64>
// CPU-DAG: %[[IWORKSIZE:.+]] = stablehlo.constant dense<48> : tensor<i64>
// CPU: %[[CALL:[^ :]+]]:5 = enzymexla.jit_call @enzymexla_wrapper_lapack_zgesdd_ (%[[JOB]], %[[M]], %[[N]], %arg0, %[[M]], %[[S]], %[[U]], %[[M]], %[[VT]], %[[N]], %[[INFO]], %[[RWORKSIZE]], %[[IWORKSIZE]]) <operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>, dense<0> : tensor<1xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 3, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 5, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [2], operand_index = 6, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [3], operand_index = 8, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [4], operand_index = 10, operand_tuple_indices = []>], xla_side_effect_free>
// CPU: return %[[CALL]]#2, %[[CALL]]#1, %[[CALL]]#3, %[[CALL]]#4 : tensor<8x6xcomplex<f64>>, tensor<6xf64>, tensor<6x6xcomplex<f64>>, tensor<i64>

// CPU: llvm.func @enzymexla_lapack_zgesdd_(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64)
// CPU-NEXT: llvm.func private @enzymexla_wrapper_lapack_zgesdd_(%arg0: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg1: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg2: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg3: !llvm.ptr {llvm.nofree}, %arg4: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg5: !llvm.ptr {llvm.nofree, llvm.writeonly}, %arg6: !llvm.ptr {llvm.nofree, llvm.writeonly}, %arg7: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg8: !llvm.ptr {llvm.nofree, llvm.writeonly}, %arg9: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg10: !llvm.ptr {llvm.nofree, llvm.writeonly}, %arg11: !llvm.ptr {llvm.nofree, llvm.readonly}, %arg12: !llvm.ptr {llvm.nofree, llvm.readonly}) {
// CPU-DAG: %[[TWO:.+]] = llvm.mlir.constant(2 : i64) : i64
// CPU: %[[LWORK:.+]] = llvm.alloca %{{.+}} x i64 : (i64) -> !llvm.ptr
// CPU-NEXT: llvm.store %{{.+}}, %[[LWORK]] : i64, !llvm.ptr
// CPU-NEXT: %[[RWORKSIZE:.+]] = llvm.load %arg11 : !llvm.ptr -> i64
// CPU-NEXT: %[[RWORK:.+]] = llvm.alloca %[[RWORKSIZE]] x f64 : (i64) -> !llvm.ptr
// CPU-NEXT: %[[IWORKSIZE:.+]] = llvm.load %arg12 : !llvm.ptr -> i64
// CPU-NEXT: %[[IWORK:.+]] = llvm.alloca %[[IWORKSIZE]] x i64 : (i64) -> !llvm.ptr
// CPU-NEXT: %[[QUERY:.+]] = llvm.alloca %[[TWO]] x f64 : (i64) -> !llvm.ptr
// CPU-NEXT: llvm.call @enzymexla_lapack_zgesdd_(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %arg6, %arg7, %arg8, %arg9, %[[QUERY]], %[[LWORK]], %[[RWORK]], %[[IWORK]], %arg10, %{{.+}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
// CPU-NEXT: %[[OPTIMAL:.+]] = llvm.load %[[QUERY]] : !llvm.ptr -> f64
// CPU-NEXT: %[[SIZE:.+]] = llvm.fptosi %[[OPTIMAL]] : f64 to i64
// CPU-NEXT: llvm.store %[[SIZE]], %[[LWORK]] : i64, !llvm.ptr
// CPU-NEXT: %[[REALS:.+]] = llvm.mul %[[SIZE]], %[[TWO]] : i64
// CPU-NEXT: %[[WORK:.+]] = llvm.alloca %[[REALS]] x f64 : (i64) -> !llvm.ptr
// CPU-NEXT: llvm.call @enzymexla_lapack_zgesdd_(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %arg6, %arg7, %arg8, %arg9, %[[WORK]], %[[LWORK]], %[[RWORK]], %[[IWORK]], %arg10, %{{.+}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
// CPU-NEXT: llvm.return
// CPU-NEXT: }
// CPU: func.func @main(%arg0: tensor<8x6xcomplex<f64>>) -> tensor<6xf64> {
// CPU-DAG: %[[JOB:.+]] = stablehlo.constant dense<78> : tensor<i8>
// CPU-DAG: %[[M:.+]] = stablehlo.constant dense<8> : tensor<i64>
// CPU-DAG: %[[N:.+]] = stablehlo.constant dense<6> : tensor<i64>
// CPU-DAG: %[[S:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<6xf64>
// CPU-DAG: %[[U:.+]] = stablehlo.constant dense<(0.000000e+00,0.000000e+00)> : tensor<8x0xcomplex<f64>>
// CPU-DAG: %[[VT:.+]] = stablehlo.constant dense<(0.000000e+00,0.000000e+00)> : tensor<6x0xcomplex<f64>>
// CPU-DAG: %[[INFO:.+]] = stablehlo.constant dense<0> : tensor<i64>
// CPU-DAG: %[[RWORKSIZE:.+]] = stablehlo.constant dense<42> : tensor<i64>
// CPU-DAG: %[[IWORKSIZE:.+]] = stablehlo.constant dense<48> : tensor<i64>
// CPU: %[[CALL:[^ :]+]]:5 = enzymexla.jit_call @enzymexla_wrapper_lapack_zgesdd_ (%[[JOB]], %[[M]], %[[N]], %arg0, %[[M]], %[[S]], %[[U]], %[[M]], %[[VT]], %[[N]], %[[INFO]], %[[RWORKSIZE]], %[[IWORKSIZE]]) <operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>, dense<0> : tensor<1xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 3, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 5, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [2], operand_index = 6, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [3], operand_index = 8, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [4], operand_index = 10, operand_tuple_indices = []>], xla_side_effect_free>
// CPU: return %[[CALL]]#1 : tensor<6xf64>
