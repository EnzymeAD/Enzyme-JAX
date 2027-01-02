// RUN: enzymexlamlir-opt --canonicalize --split-input-file %s | FileCheck %s

// The result aliasing the read only operand is replaced by it, and the unused
// operand is dropped. The argument of an unaliased result is kept even if the
// callee does not use it.

// CHECK-LABEL: llvm.func @wrap
// CHECK-SAME: (%{{[^:]+}}: !llvm.ptr {llvm.readonly}, %{{[^:]+}}: !llvm.ptr, %{{[^:]+}}: !llvm.ptr)
llvm.func @wrap(%in: !llvm.ptr {llvm.readonly}, %dead: !llvm.ptr, %out: !llvm.ptr, %unused: !llvm.ptr) {
  %v = llvm.load %in : !llvm.ptr -> f32
  llvm.store %v, %out : f32, !llvm.ptr
  llvm.return
}

// CHECK-LABEL: func.func @main
// CHECK-SAME: (%[[A:.+]]: tensor<2x3xf32>, %[[B:.+]]: tensor<f32>)
// CHECK: %[[R:.+]]:2 = enzymexla.jit_call @wrap (%[[A]])
// CHECK-SAME: operand_layouts = [dense<[1, 0]> : tensor<2xindex>]
// CHECK-SAME: result_layouts = [dense<[0, 1]> : tensor<2xindex>, dense<0> : tensor<1xindex>]
// CHECK-SAME: : (tensor<2x3xf32>) -> (tensor<3x2xf32>, tensor<4xf32>)
// CHECK: return %[[R]]#0, %[[A]], %[[R]]#1
func.func @main(%a: tensor<2x3xf32>, %b: tensor<f32>) -> (tensor<3x2xf32>, tensor<2x3xf32>, tensor<4xf32>) {
  %r:3 = enzymexla.jit_call @wrap (%a, %b) <{
    operand_layouts = [dense<[1, 0]> : tensor<2xindex>, dense<> : tensor<0xindex>],
    result_layouts = [dense<[0, 1]> : tensor<2xindex>, dense<[1, 0]> : tensor<2xindex>, dense<0> : tensor<1xindex>],
    output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 0, operand_tuple_indices = []>]
  }> : (tensor<2x3xf32>, tensor<f32>) -> (tensor<3x2xf32>, tensor<2x3xf32>, tensor<4xf32>)
  return %r#0, %r#1, %r#2 : tensor<3x2xf32>, tensor<2x3xf32>, tensor<4xf32>
}
