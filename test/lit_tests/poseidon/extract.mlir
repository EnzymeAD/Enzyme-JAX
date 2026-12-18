// RUN: enzymexlamlir-opt --poseidon-rewrite=remark-fpcore %s --verify-diagnostics -o /dev/null

// StableHLO and CHLO chains are found and written as FPCore, one remark on
// each op that computes a chain output.

func.func @axpy(%a: tensor<4xf64>, %x: tensor<4xf64>, %y: tensor<4xf64>) -> tensor<4xf64> {
  %0 = stablehlo.multiply %a, %x : tensor<4xf64>
  // expected-remark@below {{(FPCore (x0 x1 x2) :name "axpy/0" :precision binary64 (+ (* x0 x1) x2))}}
  %1 = stablehlo.add %0, %y : tensor<4xf64>
  return %1 : tensor<4xf64>
}

// A splat constant is a number in the expression, not an input. Scalars are
// 0-d tensors.
func.func @log_one_plus(%x: tensor<f64>) -> tensor<f64> {
  %one = stablehlo.constant dense<1.0> : tensor<f64>
  %0 = stablehlo.add %one, %x : tensor<f64>
  // expected-remark@below {{(FPCore (x0) :name "log_one_plus/0" :precision binary64 (log (+ 1 x0)))}}
  %1 = stablehlo.log %0 : tensor<f64>
  return %1 : tensor<f64>
}

// CHLO ops are part of the same chains.
func.func @one_minus_erf(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %one = stablehlo.constant dense<1.0> : tensor<2x3xf32>
  %0 = chlo.erf %x : tensor<2x3xf32> -> tensor<2x3xf32>
  // expected-remark@below {{(FPCore (x0) :name "one_minus_erf/0" :precision binary32 (- 1 (erf x0)))}}
  %1 = stablehlo.subtract %one, %0 : tensor<2x3xf32>
  return %1 : tensor<2x3xf32>
}

// stablehlo.maximum is not fmax, nor stablehlo.remainder fmod: they are not
// part of chains, and their results are inputs of the chains after them.
func.func @split(%x: tensor<4xf64>, %y: tensor<4xf64>) -> tensor<4xf64> {
  // expected-remark@below {{(FPCore (x0) :name "split/0" :precision binary64 (exp x0))}}
  %0 = stablehlo.exponential %x : tensor<4xf64>
  // expected-remark@below {{(FPCore (x0) :name "split/1" :precision binary64 (sqrt (exp x0)))}}
  %1 = stablehlo.sqrt %0 : tensor<4xf64>
  %2 = stablehlo.maximum %0, %y : tensor<4xf64>
  %3 = stablehlo.remainder %1, %2 : tensor<4xf64>
  %4 = stablehlo.cosine %3 : tensor<4xf64>
  // expected-remark@below {{(FPCore (x0 x1) :name "split/2" :precision binary64 (* (cos x0) x1))}}
  %5 = stablehlo.multiply %4, %2 : tensor<4xf64>
  return %5 : tensor<4xf64>
}

// Negation is FPCore's unary -.
func.func @negation(%x: tensor<4xf64>) -> tensor<4xf64> {
  %0 = stablehlo.negate %x : tensor<4xf64>
  // expected-remark@below {{(FPCore (x0) :name "negation/0" :precision binary64 (exp (- x0)))}}
  %1 = stablehlo.exponential %0 : tensor<4xf64>
  return %1 : tensor<4xf64>
}
