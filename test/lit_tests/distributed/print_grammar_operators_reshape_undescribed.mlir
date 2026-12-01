// RUN: enzymexlamlir-opt --split-input-file --distributed-print-grammar-operators %s 2>&1 >/dev/null | FileCheck %s --allow-empty
// RUN: enzymexlamlir-opt --split-input-file --distributed-print-grammar-operators %s 2>/dev/null | FileCheck %s --check-prefix=IR

// A reshape of dynamic or empty shape has no sharding rule and no grammar
// description, and the pass leaves it in place.

// CHECK-NOT: remark: grammar

// An empty tensor.
// IR-LABEL: func.func @negative_reshape_empty
// IR: stablehlo.reshape
func.func @negative_reshape_empty(%a: tensor<0x6xf32>) -> tensor<4x0xf32> {
  %0 = stablehlo.reshape %a : (tensor<0x6xf32>) -> tensor<4x0xf32>
  return %0 : tensor<4x0xf32>
}

// -----

// A dynamic operand dimension.
// IR-LABEL: func.func @negative_reshape_dynamic_operand
// IR: stablehlo.reshape
func.func @negative_reshape_dynamic_operand(%a: tensor<?x6xf32>) -> tensor<4x15xf32> {
  %0 = stablehlo.reshape %a : (tensor<?x6xf32>) -> tensor<4x15xf32>
  return %0 : tensor<4x15xf32>
}
