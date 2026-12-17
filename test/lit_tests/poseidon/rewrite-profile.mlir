// RUN: enzymexlamlir-opt -split-input-file --poseidon-rewrite="remark-fpcore profile=%S/Inputs/rewrite-profile.json" %s --verify-diagnostics -o /dev/null

// With a profile, each core states the range of each input as its :pre, and
// its sensitivity is remarked on next to it. A core whose input takes one
// value, or that no result depends on, is left as is, and an input without a
// range is an error. An output whose every element is not finite sums to no
// sensitivity, but the results depend on it.

func.func @sqrt_difference(%x: tensor<1024xf64>) -> tensor<1024xf64> {
  %one = stablehlo.constant dense<1.0> : tensor<1024xf64>
  %0 = stablehlo.add %x, %one : tensor<1024xf64>
  %1 = stablehlo.sqrt %0 : tensor<1024xf64>
  %2 = stablehlo.sqrt %x : tensor<1024xf64>
  // expected-remark@below {{(FPCore (x0) :name "sqrt_difference/0" :precision binary64 :pre (<= 1.0e+8 x0 1.0e+15) (- (sqrt (+ x0 1)) (sqrt x0)))}}
  // expected-remark@below {{poseidon-rewrite: sqrt_difference/0: SumSens 0.00025, SumGrad -4, SumAbsGrad 4, NonFinite 0}}
  %3 = stablehlo.subtract %1, %2 : tensor<1024xf64>
  return %3 : tensor<1024xf64>
}

func.func @quadratic_root(%a: tensor<8xf32>, %b: tensor<8xf32>, %c: tensor<8xf32>) -> tensor<8xf32> {
  %four = stablehlo.constant dense<4.0> : tensor<8xf32>
  %two = stablehlo.constant dense<2.0> : tensor<8xf32>
  %0 = stablehlo.multiply %b, %b : tensor<8xf32>
  %1 = stablehlo.multiply %four, %a : tensor<8xf32>
  %2 = stablehlo.multiply %1, %c : tensor<8xf32>
  %3 = stablehlo.subtract %0, %2 : tensor<8xf32>
  %4 = stablehlo.sqrt %3 : tensor<8xf32>
  %5 = stablehlo.subtract %4, %b : tensor<8xf32>
  %6 = stablehlo.multiply %two, %a : tensor<8xf32>
  // expected-remark@below {{(FPCore (x0 x1 x2) :name "quadratic_root/0" :precision binary32 :pre (and (<= 100 x0 1.0e+8) (<= 0.00100000005 x1 1) (<= 0.00100000005 x2 1))}}
  // expected-remark@below {{poseidon-rewrite: quadratic_root/0: SumSens 1, SumGrad 1, SumAbsGrad 1, NonFinite 0}}
  %7 = stablehlo.divide %5, %6 : tensor<8xf32>
  return %7 : tensor<8xf32>
}

func.func @one_value(%x: tensor<4xf64>) -> tensor<4xf64> {
  %0 = stablehlo.exponential %x : tensor<4xf64>
  // expected-warning@below {{poseidon-rewrite: one_value/0: x0 ranges over [2, 2]; left as is}}
  %1 = stablehlo.log %0 : tensor<4xf64>
  return %1 : tensor<4xf64>
}

func.func @unobserved(%x: tensor<4xf64>) -> tensor<4xf64> {
  %0 = stablehlo.exponential %x : tensor<4xf64>
  // expected-remark@below {{poseidon-rewrite: unobserved/0: no result depends on it; left as is}}
  %1 = stablehlo.log %0 : tensor<4xf64>
  return %1 : tensor<4xf64>
}

func.func @underflowing(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %0 = stablehlo.exponential %a : tensor<4xf32>
  %1 = stablehlo.exponential %b : tensor<4xf32>
  %2 = stablehlo.add %0, %1 : tensor<4xf32>
  // expected-remark@below {{(FPCore (x0 x1) :name "underflowing/0" :precision binary32 :pre (and (<= -1000 x0 -88) (<= -1000 x1 -88)) (log (+ (exp x0) (exp x1))))}}
  // expected-remark@below {{poseidon-rewrite: underflowing/0: SumSens 0, SumGrad 0, SumAbsGrad 0, NonFinite 4}}
  %3 = stablehlo.log %2 : tensor<4xf32>
  return %3 : tensor<4xf32>
}

// -----

// expected-error-re@below {{poseidon-rewrite: profile {{.*}}rewrite-profile.json: no range for x1 of missing/0}}
func.func @missing(%x: tensor<4xf64>, %y: tensor<4xf64>) -> tensor<4xf64> {
  %0 = stablehlo.multiply %x, %y : tensor<4xf64>
  %1 = stablehlo.sqrt %0 : tensor<4xf64>
  return %1 : tensor<4xf64>
}
