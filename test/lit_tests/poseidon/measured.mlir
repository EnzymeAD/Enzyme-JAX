// RUN: rm -rf %t && enzymexlamlir-opt --poseidon-rewrite="choice=measured herbie-results=%S/Inputs/choice_results.json candidates=%t" %s | FileCheck %s --check-prefix=REPORT
// RUN: FileCheck %s --check-prefix=CANDIDATES < %t/sqrt_difference.json
// RUN: enzymexlamlir-opt --poseidon-rewrite="choice=measured choices=%S/Inputs/measured_choices.json" %s | FileCheck %s

// With choice=measured the pass chooses nothing. With candidates it lists the
// candidates of each core that can be built, with Herbie's error and cost;
// Herbie's output, which uses fmax, is not one.
// REPORT-LABEL: func.func @sqrt_difference
// REPORT:         stablehlo.subtract
// CANDIDATES: {"sqrt_difference/0":{"candidates":[{"cost":0.80000000000000004,"error":9,"expr":"(*.f64 #s(literal 1/2 binary64) (pow.f64 x0 #s(literal -1/2 binary64)))"},{"cost":2.5,"error":0.25,"expr":"(/.f64 #s(literal 1 binary64) (+.f64 (sqrt.f64 (+.f64 x0 #s(literal 1 binary64))) (sqrt.f64 x0)))"},{"cost":2,"error":0.25,"expr":"(/.f64 #s(literal 1 binary64) (+.f64 (sqrt.f64 x0) (sqrt.f64 (+.f64 #s(literal 1 binary64) x0))))"}],"start":30}}

// With choices, it builds the candidate choices names, here one that
// most-accurate would not pick.
// CHECK-LABEL: func.func @sqrt_difference
// CHECK-NEXT:    %[[HALF:.*]] = stablehlo.constant dense<5.000000e-01> : tensor<1024xf64>
// CHECK-NEXT:    %[[NHALF:.*]] = stablehlo.constant dense<-5.000000e-01> : tensor<1024xf64>
// CHECK-NEXT:    %[[P:.*]] = stablehlo.power %arg0, %[[NHALF]]
// CHECK-NEXT:    %[[R:.*]] = stablehlo.multiply %[[HALF]], %[[P]]
// CHECK-NEXT:    return %[[R]]
func.func @sqrt_difference(%x: tensor<1024xf64>) -> tensor<1024xf64> {
  %one = stablehlo.constant dense<1.0> : tensor<1024xf64>
  %0 = stablehlo.add %x, %one : tensor<1024xf64>
  %1 = stablehlo.sqrt %0 : tensor<1024xf64>
  %2 = stablehlo.sqrt %x : tensor<1024xf64>
  %3 = stablehlo.subtract %1, %2 : tensor<1024xf64>
  return %3 : tensor<1024xf64>
}
