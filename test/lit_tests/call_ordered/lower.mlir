// RUN: enzymexlamlir-opt --lower-call-ordered %s | FileCheck %s

llvm.func @f(%buf: !llvm.ptr) {
  llvm.return
}

llvm.func @g() {
  llvm.return
}

// The first body receives a fresh token, each later body the token yielded by
// the previous one; the unordered call is left alone.
// CHECK-LABEL: func.func @chain
// CHECK-SAME: (%[[A:.+]]: tensor<f32>)
// CHECK-NEXT: %[[TOK:.+]] = stablehlo.after_all : !stablehlo.token
// CHECK-NEXT: %[[C0:.+]]:2 = enzymexla.jit_call @f (%[[A]], %[[TOK]])
// CHECK-NEXT: enzymexla.jit_call @g () : () -> ()
// CHECK-NEXT: %[[C1:.+]]:2 = enzymexla.jit_call @f (%[[C0]]#0, %[[C0]]#1)
// CHECK-NEXT: return %[[C1]]#0
func.func @chain(%a: tensor<f32>) -> tensor<f32> {
  %r0 = enzymexla.call_ordered -> tensor<f32> {
  ^bb0(%tok: !stablehlo.token):
    %c:2 = enzymexla.jit_call @f (%a, %tok) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 1, operand_tuple_indices = []>]> : (tensor<f32>, !stablehlo.token) -> (tensor<f32>, !stablehlo.token)
    enzymexla.call_ordered_yield %c#1, %c#0 : tensor<f32>
  }
  enzymexla.jit_call @g () : () -> ()
  %r1 = enzymexla.call_ordered -> tensor<f32> {
  ^bb0(%tok: !stablehlo.token):
    %c:2 = enzymexla.jit_call @f (%r0, %tok) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 1, operand_tuple_indices = []>]> : (tensor<f32>, !stablehlo.token) -> (tensor<f32>, !stablehlo.token)
    enzymexla.call_ordered_yield %c#1, %c#0 : tensor<f32>
  }
  return %r1 : tensor<f32>
}

// A body that only forwards its token disappears.
// CHECK-LABEL: func.func @forward
// CHECK-NEXT: return
func.func @forward() {
  enzymexla.call_ordered {
  ^bb0(%tok: !stablehlo.token):
    enzymexla.call_ordered_yield %tok
  }
  return
}

// Each function threads its own token.
// CHECK-LABEL: func.func @other
// CHECK-NEXT: %[[TOK:.+]] = stablehlo.after_all : !stablehlo.token
// CHECK-NEXT: enzymexla.jit_call @f ({{.+}}, %[[TOK]])
func.func @other(%a: tensor<f32>) -> tensor<f32> {
  %r = enzymexla.call_ordered -> tensor<f32> {
  ^bb0(%tok: !stablehlo.token):
    %c:2 = enzymexla.jit_call @f (%a, %tok) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 1, operand_tuple_indices = []>]> : (tensor<f32>, !stablehlo.token) -> (tensor<f32>, !stablehlo.token)
    enzymexla.call_ordered_yield %c#1, %c#0 : tensor<f32>
  }
  return %r : tensor<f32>
}
