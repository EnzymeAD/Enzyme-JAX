// RUN: enzymexlamlir-opt --distributed-print-grammar-operators %s 2>/dev/null | FileCheck %s

// Reading an op's sharding rule leaves the op as it was: neither Shardy's
// registry rule (add, dot_general) nor a base case's own (reshape) is written
// onto it.
// CHECK-LABEL: func.func @rules_read_not_written
// CHECK-NOT: sdy.sharding_rule
// CHECK: return
func.func @rules_read_not_written(%a: tensor<10x6xf32>, %b: tensor<6x10xf32>) -> tensor<4x25xf32> {
  %0 = stablehlo.add %a, %a : tensor<10x6xf32>
  %1 = stablehlo.dot_general %0, %b, contracting_dims = [1] x [0] : (tensor<10x6xf32>, tensor<6x10xf32>) -> tensor<10x10xf32>
  %2 = stablehlo.reshape %1 : (tensor<10x10xf32>) -> tensor<4x25xf32>
  return %2 : tensor<4x25xf32>
}
