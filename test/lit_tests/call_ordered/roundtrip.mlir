// RUN: enzymexlamlir-opt %s | enzymexlamlir-opt | FileCheck %s

llvm.func @f(%buf: !llvm.ptr) {
  llvm.return
}

// CHECK-LABEL: func.func @results
// CHECK-SAME: (%[[A:.+]]: tensor<f32>)
// CHECK-NEXT: %[[R:.+]] = enzymexla.call_ordered -> tensor<f32> {
// CHECK-NEXT: ^bb0(%[[TOK:.+]]: !stablehlo.token):
// CHECK-NEXT: %[[C:.+]]:2 = enzymexla.jit_call @f (%[[A]], %[[TOK]])
// CHECK: enzymexla.call_ordered_yield %[[C]]#1, %[[C]]#0 : tensor<f32>
// CHECK-NEXT: }
// CHECK-NEXT: return %[[R]]
func.func @results(%a: tensor<f32>) -> tensor<f32> {
  %r = enzymexla.call_ordered -> tensor<f32> {
  ^bb0(%tok: !stablehlo.token):
    %c:2 = enzymexla.jit_call @f (%a, %tok) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 1, operand_tuple_indices = []>]> : (tensor<f32>, !stablehlo.token) -> (tensor<f32>, !stablehlo.token)
    enzymexla.call_ordered_yield %c#1, %c#0 : tensor<f32>
  }
  return %r : tensor<f32>
}

// CHECK-LABEL: func.func @no_results
// CHECK-NEXT: enzymexla.call_ordered {
// CHECK-NEXT: ^bb0(%[[TOK:.+]]: !stablehlo.token):
// CHECK-NEXT: enzymexla.call_ordered_yield %[[TOK]]
// CHECK-NEXT: }
func.func @no_results() {
  enzymexla.call_ordered {
  ^bb0(%tok: !stablehlo.token):
    enzymexla.call_ordered_yield %tok
  }
  return
}
