// RUN: enzymexlamlir-opt %s --jit-region-to-jit-call | FileCheck %s

// A value that is an input of a jit_region several times is passed once to the
// jit_call for the buffers that are only read before any of them is written.

module {
  func.func private @use(memref<4xf32, 1>)

  // %m0 is only read before %m1, holding the same value, is written.
  // CHECK-LABEL: func.func @read_then_write(
  // CHECK-SAME:    %[[A:.+]]: tensor<4xf32>, %[[B:.+]]: tensor<4xf32>)
  // CHECK:         enzymexla.jit_call @read_then_write_jit_region (%[[A]], %[[B]])
  // CHECK-SAME:      operand_layouts = [dense<0> : tensor<1xindex>, dense<0> : tensor<1xindex>]
  // CHECK-SAME:      output_tuple_indices = [0], operand_index = 0,
  // CHECK-SAME:      output_tuple_indices = [1], operand_index = 1,
  func.func @read_then_write(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
    %0:2 = "enzymexla.jit_region"(%arg0, %arg0, %arg1) <{arg_attrs = [{llvm.readonly}, {llvm.noalias, llvm.writeonly}, {}], operand_layouts = [dense<0> : tensor<1xindex>, dense<0> : tensor<1xindex>, dense<0> : tensor<1xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 1, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 2, operand_tuple_indices = []>]}> ({
    ^bb0(%m0: memref<4xf32, 1>, %m1: memref<4xf32, 1>, %m2: memref<4xf32, 1>):
      %c0 = arith.constant 0 : index
      %a = memref.load %m0[%c0] : memref<4xf32, 1>
      memref.store %a, %m2[%c0] : memref<4xf32, 1>
      memref.store %a, %m1[%c0] : memref<4xf32, 1>
      "enzymexla.jit_region_yield"() : () -> ()
    }) : (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>)
    return %0#0, %0#1 : tensor<4xf32>, tensor<4xf32>
  }

  // The result read from %m0 is the input.
  // CHECK-LABEL: func.func @read_only_result(
  // CHECK-SAME:    %[[A:.+]]: tensor<4xf32>)
  // CHECK:         %[[R:.+]] = enzymexla.jit_call @read_only_result_jit_region (%[[A]])
  // CHECK-SAME:      operand_index = 0,
  // CHECK:         return %[[A]], %[[R]]
  func.func @read_only_result(%arg0: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
    %0:2 = "enzymexla.jit_region"(%arg0, %arg0) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 1, operand_tuple_indices = []>]}> ({
    ^bb0(%m0: memref<4xf32, 1>, %m1: memref<4xf32, 1>):
      %a = affine.load %m0[0] : memref<4xf32, 1>
      affine.store %a, %m1[1] : memref<4xf32, 1>
      "enzymexla.jit_region_yield"() : () -> ()
    }) : (tensor<4xf32>, tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>)
    return %0#0, %0#1 : tensor<4xf32>, tensor<4xf32>
  }

  // %m0 is read after %m1 is written.
  // CHECK-LABEL: func.func @write_then_read(
  // CHECK-SAME:    %[[A:.+]]: tensor<4xf32>, %[[B:.+]]: tensor<4xf32>)
  // CHECK:         enzymexla.jit_call @write_then_read_jit_region (%[[A]], %[[A]], %[[B]])
  func.func @write_then_read(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
    %0:2 = "enzymexla.jit_region"(%arg0, %arg0, %arg1) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 1, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 2, operand_tuple_indices = []>]}> ({
    ^bb0(%m0: memref<4xf32, 1>, %m1: memref<4xf32, 1>, %m2: memref<4xf32, 1>):
      %c0 = arith.constant 0 : index
      %b = memref.load %m2[%c0] : memref<4xf32, 1>
      memref.store %b, %m1[%c0] : memref<4xf32, 1>
      %a = memref.load %m0[%c0] : memref<4xf32, 1>
      memref.store %a, %m2[%c0] : memref<4xf32, 1>
      "enzymexla.jit_region_yield"() : () -> ()
    }) : (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>)
    return %0#0, %0#1 : tensor<4xf32>, tensor<4xf32>
  }

  // The loop reads %m0 after writing %m1.
  // CHECK-LABEL: func.func @same_op(
  // CHECK-SAME:    %[[A:.+]]: tensor<4xf32>)
  // CHECK:         enzymexla.jit_call @same_op_jit_region (%[[A]], %[[A]])
  func.func @same_op(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    %0 = "enzymexla.jit_region"(%arg0, %arg0) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 1, operand_tuple_indices = []>]}> ({
    ^bb0(%m0: memref<4xf32, 1>, %m1: memref<4xf32, 1>):
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      scf.for %i = %c0 to %c4 step %c1 {
        %a = memref.load %m0[%c0] : memref<4xf32, 1>
        memref.store %a, %m1[%i] : memref<4xf32, 1>
      }
      "enzymexla.jit_region_yield"() : () -> ()
    }) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    return %0 : tensor<4xf32>
  }

  // Neither %m0 nor %m1 is written.
  // CHECK-LABEL: func.func @only_read(
  // CHECK-SAME:    %[[A:.+]]: tensor<4xf32>, %[[B:.+]]: tensor<4xf32>)
  // CHECK:         enzymexla.jit_call @only_read_jit_region (%[[A]], %[[B]])
  // CHECK-SAME:      operand_index = 1,
  func.func @only_read(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
    %0 = "enzymexla.jit_region"(%arg0, %arg0, %arg1) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 2, operand_tuple_indices = []>]}> ({
    ^bb0(%m0: memref<4xf32, 1>, %m1: memref<4xf32, 1>, %m2: memref<4xf32, 1>):
      %c0 = arith.constant 0 : index
      %a = memref.load %m0[%c0] : memref<4xf32, 1>
      %b = memref.load %m1[%c0] : memref<4xf32, 1>
      %s = arith.addf %a, %b : f32
      memref.store %s, %m2[%c0] : memref<4xf32, 1>
      "enzymexla.jit_region_yield"() : () -> ()
    }) : (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    return %0 : tensor<4xf32>
  }

  // Both buffers are written.
  // CHECK-LABEL: func.func @both_written(
  // CHECK-SAME:    %[[A:.+]]: tensor<4xf32>)
  // CHECK:         enzymexla.jit_call @both_written_jit_region (%[[A]], %[[A]])
  func.func @both_written(%arg0: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
    %0:2 = "enzymexla.jit_region"(%arg0, %arg0) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 1, operand_tuple_indices = []>]}> ({
    ^bb0(%m0: memref<4xf32, 1>, %m1: memref<4xf32, 1>):
      %c0 = arith.constant 0 : index
      %f = arith.constant 1.0 : f32
      memref.store %f, %m0[%c0] : memref<4xf32, 1>
      %a = memref.load %m1[%c0] : memref<4xf32, 1>
      memref.store %a, %m1[%c0] : memref<4xf32, 1>
      "enzymexla.jit_region_yield"() : () -> ()
    }) : (tensor<4xf32>, tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>)
    return %0#0, %0#1 : tensor<4xf32>, tensor<4xf32>
  }

  // %m0 is read, and %m1 written, through views.
  // CHECK-LABEL: func.func @view(
  // CHECK-SAME:    %[[A:.+]]: tensor<4xf32>)
  // CHECK:         enzymexla.jit_call @view_jit_region (%[[A]])
  func.func @view(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    %0 = "enzymexla.jit_region"(%arg0, %arg0) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 1, operand_tuple_indices = []>]}> ({
    ^bb0(%m0: memref<4xf32, 1>, %m1: memref<4xf32, 1>):
      %c0 = arith.constant 0 : index
      %p0 = "enzymexla.memref2pointer"(%m0) : (memref<4xf32, 1>) -> !llvm.ptr<1>
      %a = llvm.load %p0 : !llvm.ptr<1> -> f32
      %p1 = "enzymexla.memref2pointer"(%m1) : (memref<4xf32, 1>) -> !llvm.ptr<1>
      llvm.store %a, %p1 : f32, !llvm.ptr<1>
      "enzymexla.jit_region_yield"() : () -> ()
    }) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    return %0 : tensor<4xf32>
  }

  // %m0 may be written by the call.
  // CHECK-LABEL: func.func @unknown_use(
  // CHECK-SAME:    %[[A:.+]]: tensor<4xf32>)
  // CHECK:         enzymexla.jit_call @unknown_use_jit_region (%[[A]], %[[A]])
  func.func @unknown_use(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    %0 = "enzymexla.jit_region"(%arg0, %arg0) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 1, operand_tuple_indices = []>]}> ({
    ^bb0(%m0: memref<4xf32, 1>, %m1: memref<4xf32, 1>):
      %c0 = arith.constant 0 : index
      func.call @use(%m0) : (memref<4xf32, 1>) -> ()
      %f = arith.constant 1.0 : f32
      memref.store %f, %m1[%c0] : memref<4xf32, 1>
      "enzymexla.jit_region_yield"() : () -> ()
    }) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    return %0 : tensor<4xf32>
  }

  // The buffers have different layouts.
  // CHECK-LABEL: func.func @different_layouts(
  // CHECK-SAME:    %[[A:.+]]: tensor<4xf32>)
  // CHECK:         enzymexla.jit_call @different_layouts_jit_region (%[[A]], %[[A]])
  func.func @different_layouts(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    %0 = "enzymexla.jit_region"(%arg0, %arg0) <{operand_layouts = [dense<0> : tensor<1xindex>, dense<1> : tensor<1xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 1, operand_tuple_indices = []>]}> ({
    ^bb0(%m0: memref<4xf32, 1>, %m1: memref<4xf32, 1>):
      %c0 = arith.constant 0 : index
      %a = memref.load %m0[%c0] : memref<4xf32, 1>
      memref.store %a, %m1[%c0] : memref<4xf32, 1>
      "enzymexla.jit_region_yield"() : () -> ()
    }) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    return %0 : tensor<4xf32>
  }

  // CHECK-LABEL: func.func private @read_then_write_jit_region(
  // CHECK-SAME:    %[[M1:.+]]: memref<4xf32, 1> {llvm.noalias}, %[[M2:.+]]: memref<4xf32, 1>)
  // CHECK:         %[[V:.+]] = memref.load %[[M1]]
  // CHECK:         memref.store %[[V]], %[[M2]]
  // CHECK:         memref.store %[[V]], %[[M1]]
}
