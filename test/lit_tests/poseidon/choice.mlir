// RUN: enzymexlamlir-opt --poseidon-rewrite="choice=most-accurate herbie-results=%S/Inputs/choice_results.json" %s | FileCheck %s

// With choice=most-accurate, the rewrite is the candidate that can be built
// with the lowest error Herbie estimates, and of those the lowest cost. A
// literal used twice is one constant, and the splat constants only the
// replaced ops used are erased.

// Herbie's output uses fmax, which no StableHLO op computes; of the two
// alternatives at 0.25 bits, the one at cost 2 is chosen.
// CHECK-LABEL: func.func @sqrt_difference
// CHECK-NEXT:    %[[ONE:.*]] = stablehlo.constant dense<1.000000e+00> : tensor<1024xf64>
// CHECK-NEXT:    %[[S:.*]] = stablehlo.sqrt %arg0
// CHECK-NEXT:    %[[P:.*]] = stablehlo.add %[[ONE]], %arg0
// CHECK-NEXT:    %[[Q:.*]] = stablehlo.sqrt %[[P]]
// CHECK-NEXT:    %[[D:.*]] = stablehlo.add %[[S]], %[[Q]]
// CHECK-NEXT:    %[[R:.*]] = stablehlo.divide %[[ONE]], %[[D]]
// CHECK-NEXT:    return %[[R]]
func.func @sqrt_difference(%x: tensor<1024xf64>) -> tensor<1024xf64> {
  %one = stablehlo.constant dense<1.0> : tensor<1024xf64>
  %0 = stablehlo.add %x, %one : tensor<1024xf64>
  %1 = stablehlo.sqrt %0 : tensor<1024xf64>
  %2 = stablehlo.sqrt %x : tensor<1024xf64>
  %3 = stablehlo.subtract %1, %2 : tensor<1024xf64>
  return %3 : tensor<1024xf64>
}
