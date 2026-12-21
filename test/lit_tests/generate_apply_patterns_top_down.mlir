// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=add_simplify top-down=true" %s | FileCheck %s --check-prefixes=GEN,DOWN
// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=add_simplify" %s | FileCheck %s --check-prefixes=GEN,UP
// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=add_simplify top-down=true" --transform-interpreter --enzyme-hlo-remove-transform %s | FileCheck %s --check-prefix=APPLY

// GEN: transform.apply_patterns to %{{.*}} {
// GEN-NEXT: transform.apply_patterns.enzyme_hlo.add_simplify
// DOWN-NEXT: } top_down : !transform.any_op
// UP-NEXT: } : !transform.any_op

// APPLY-LABEL: func.func @add_zero(
// APPLY-SAME: %[[X:.*]]: tensor<4xi32>
// APPLY-NEXT: return %[[X]]
func.func @add_zero(%x: tensor<4xi32>) -> tensor<4xi32> {
  %zero = stablehlo.constant dense<0> : tensor<4xi32>
  %0 = stablehlo.add %x, %zero : tensor<4xi32>
  return %0 : tensor<4xi32>
}
