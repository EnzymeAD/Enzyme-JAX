// RUN: enzymexlamlir-opt %s --distributed-split-runtime-offset-accesses | FileCheck %s

// Without a limit nothing is split, however large the span.
// CHECK-LABEL: func.func @negative_no_limit
// CHECK-NOT: stablehlo.slice
// CHECK-NOT: stablehlo.concatenate
// CHECK: stablehlo.dynamic_slice %{{.*}}, sizes = [809373, 1, 1, 384]
func.func @negative_no_limit(%a: tensor<809373x2x2x384xf32>, %i: tensor<i64>, %j: tensor<i64>) -> tensor<809373x1x1x384xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %s = stablehlo.dynamic_slice %a, %c0, %i, %j, %c0, sizes = [809373, 1, 1, 384] : (tensor<809373x2x2x384xf32>, tensor<i64>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<809373x1x1x384xf32>
  return %s : tensor<809373x1x1x384xf32>
}
