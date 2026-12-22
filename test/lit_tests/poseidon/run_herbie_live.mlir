// REQUIRES: herbie
// RUN: rm -rf %t && mkdir -p %t
// RUN: enzymexlamlir-opt --poseidon-rewrite="remark-fpcore run-herbie herbie-binary=%herbie herbie-cache=%t/c" %s 2>&1 | FileCheck %s
// RUN: ls %t/c/herbie_default_*.json

// Herbie, run for real. Which candidate is chosen depends on what this Herbie
// returns, so only this is checked: the core it was asked about, that the
// function comes back without a warning, and that the answer is cached.

// CHECK-NOT: warning:
// CHECK:     remark: (FPCore (x0) :name "sqrt_difference/0" :precision binary64 (- (sqrt (+ x0 1)) (sqrt x0)))
// CHECK:     func.func @sqrt_difference
// CHECK:     return
func.func @sqrt_difference(%x: tensor<16xf64>) -> tensor<16xf64> {
  %one = stablehlo.constant dense<1.0> : tensor<16xf64>
  %0 = stablehlo.add %x, %one : tensor<16xf64>
  %1 = stablehlo.sqrt %0 : tensor<16xf64>
  %2 = stablehlo.sqrt %x : tensor<16xf64>
  %3 = stablehlo.subtract %1, %2 : tensor<16xf64>
  return %3 : tensor<16xf64>
}
