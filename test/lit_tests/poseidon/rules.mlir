// RUN: rm -rf %t && enzymexlamlir-opt --poseidon-rewrite="choice=measured candidates=%t" %s -o /dev/null
// RUN: FileCheck %s --check-prefix=DIFFERENCE < %t/difference.json
// RUN: FileCheck %s --check-prefix=NORM < %t/norm.json
// RUN: FileCheck %s --check-prefix=RESIDUAL < %t/residual.json
// RUN: FileCheck %s --check-prefix=MATMUL < %t/matmul.json
// RUN: not ls %t/unmatched.json
// RUN: enzymexlamlir-opt --poseidon-rewrite="choice=measured choices=%S/Inputs/rules_choices.json" %s | FileCheck %s
// RUN: not enzymexlamlir-opt --poseidon-rewrite="choice=measured choices=%S/Inputs/rules_wrong.json" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=WRONG

// Rules over sum reductions and products propose candidates of their own,
// one unit per match, <function>/r<k>, of which Herbie estimates nothing. An
// f32 sum can accumulate in f64 and be rounded at once (wide-accumulator) or,
// where an add or subtract consumes it, after them (wide-through); a
// difference of two sums over the same dimensions can be one sum (merge-sums),
// also in f64 (merge-sums-wide). A function without a match gets no file.
// DIFFERENCE: {"difference/r0":{"candidates":[{"cost":null,"error":null,"expr":"wide-accumulator"},{"cost":null,"error":null,"expr":"wide-through"}],"start":null},"difference/r1":{"candidates":[{"cost":null,"error":null,"expr":"wide-accumulator"},{"cost":null,"error":null,"expr":"wide-through"}],"start":null},"difference/r2":{"candidates":[{"cost":null,"error":null,"expr":"merge-sums"},{"cost":null,"error":null,"expr":"merge-sums-wide"}],"start":null}}
// A dot_general with free dimensions is a product unit: computed in f64 and
// rounded at once (wide-product) or after the add or subtract ops that
// consume it (wide-product-through).
// RESIDUAL: {"residual/r0":{"candidates":[{"cost":null,"error":null,"expr":"wide-product"},{"cost":null,"error":null,"expr":"wide-product-through"}],"start":null}}
// MATMUL: {"matmul/r0":{"candidates":[{"cost":null,"error":null,"expr":"wide-product"}],"start":null}}
// NORM: {"norm/r0":{"candidates":[{"cost":null,"error":null,"expr":"scaled-norm"}],"start":null}}

// With choices, the rule choices names is built, and the ops it replaces are
// erased.
// CHECK-LABEL: func.func @difference
// CHECK-NEXT:    %[[D:.*]] = stablehlo.subtract %arg0, %arg1 : tensor<8xf32>
// CHECK-NEXT:    %[[ZERO:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:    %[[S:.*]] = stablehlo.reduce(%[[D]] init: %[[ZERO]]) applies stablehlo.add across dimensions = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
// CHECK-NEXT:    return %[[S]]
func.func @difference(%a: tensor<8xf32>, %b: tensor<8xf32>) -> tensor<f32> {
  %zero = stablehlo.constant dense<0.0> : tensor<f32>
  %sa = stablehlo.reduce(%a init: %zero) applies stablehlo.add across dimensions = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
  %sb = stablehlo.reduce(%b init: %zero) applies stablehlo.add across dimensions = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
  %d = stablehlo.subtract %sa, %sb : tensor<f32>
  return %d : tensor<f32>
}

// wide-through on both sums: the subtraction in f64, rounded after it.
// CHECK-LABEL: func.func @through
// CHECK-NEXT:    %[[A:.*]] = stablehlo.convert %arg0 : (tensor<4x8xf32>) -> tensor<4x8xf64>
// CHECK-NEXT:    %[[ZA:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT:    %[[SA:.*]] = stablehlo.reduce(%[[A]] init: %[[ZA]]) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf64>, tensor<f64>) -> tensor<4xf64>
// CHECK-NEXT:    %[[B:.*]] = stablehlo.convert %arg1 : (tensor<4x8xf32>) -> tensor<4x8xf64>
// CHECK-NEXT:    %[[ZB:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT:    %[[SB:.*]] = stablehlo.reduce(%[[B]] init: %[[ZB]]) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf64>, tensor<f64>) -> tensor<4xf64>
// CHECK-NEXT:    %[[D:.*]] = stablehlo.subtract %[[SA]], %[[SB]] : tensor<4xf64>
// CHECK-NEXT:    %[[N:.*]] = stablehlo.convert %[[D]] : (tensor<4xf64>) -> tensor<4xf32>
// CHECK-NEXT:    return %[[N]]
func.func @through(%a: tensor<4x8xf32>, %b: tensor<4x8xf32>) -> tensor<4xf32> {
  %zero = stablehlo.constant dense<0.0> : tensor<f32>
  %sa = stablehlo.reduce(%a init: %zero) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
  %sb = stablehlo.reduce(%b init: %zero) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
  %d = stablehlo.subtract %sa, %sb : tensor<4xf32>
  return %d : tensor<4xf32>
}

// wide-product-through: the batched product and the subtraction that consumes
// it in f64, the other operand widened, rounded after the subtraction.
// CHECK-LABEL: func.func @residual
// CHECK-NEXT:    %[[M:.*]] = stablehlo.convert %arg0 : (tensor<2x8x8xf32>) -> tensor<2x8x8xf64>
// CHECK-NEXT:    %[[V:.*]] = stablehlo.convert %arg1 : (tensor<2x8xf32>) -> tensor<2x8xf64>
// CHECK-NEXT:    %[[P:.*]] = stablehlo.dot_general %[[M]], %[[V]], batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x8x8xf64>, tensor<2x8xf64>) -> tensor<2x8xf64>
// CHECK-NEXT:    %[[W:.*]] = stablehlo.convert %arg2 : (tensor<2x8xf32>) -> tensor<2x8xf64>
// CHECK-NEXT:    %[[R:.*]] = stablehlo.subtract %[[W]], %[[P]] : tensor<2x8xf64>
// CHECK-NEXT:    %[[N:.*]] = stablehlo.convert %[[R]] : (tensor<2x8xf64>) -> tensor<2x8xf32>
// CHECK-NEXT:    return %[[N]]
func.func @residual(%m: tensor<2x8x8xf32>, %v: tensor<2x8xf32>, %w: tensor<2x8xf32>) -> tensor<2x8xf32> {
  %p = stablehlo.dot_general %m, %v, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x8x8xf32>, tensor<2x8xf32>) -> tensor<2x8xf32>
  %r = stablehlo.subtract %w, %p : tensor<2x8xf32>
  return %r : tensor<2x8xf32>
}

// wide-product: bf16 multiplied in f32 and rounded at once; nothing adds or
// subtracts it, so there is no wide-product-through.
// CHECK-LABEL: func.func @matmul
// CHECK-NEXT:    %[[M:.*]] = stablehlo.convert %arg0 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
// CHECK-NEXT:    %[[N:.*]] = stablehlo.convert %arg1 : (tensor<8x4xbf16>) -> tensor<8x4xf32>
// CHECK-NEXT:    %[[P:.*]] = stablehlo.dot_general %[[M]], %[[N]], contracting_dims = [1] x [0] : (tensor<4x8xf32>, tensor<8x4xf32>) -> tensor<4x4xf32>
// CHECK-NEXT:    %[[R:.*]] = stablehlo.convert %[[P]] : (tensor<4x4xf32>) -> tensor<4x4xbf16>
// CHECK-NEXT:    %[[E:.*]] = stablehlo.exponential %[[R]] : tensor<4x4xbf16>
// CHECK-NEXT:    return %[[E]]
func.func @matmul(%m: tensor<4x8xbf16>, %n: tensor<8x4xbf16>) -> tensor<4x4xbf16> {
  %p = stablehlo.dot_general %m, %n, contracting_dims = [1] x [0] : (tensor<4x8xbf16>, tensor<8x4xbf16>) -> tensor<4x4xbf16>
  %q = stablehlo.exponential %p : tensor<4x4xbf16>
  return %q : tensor<4x4xbf16>
}

// bf16 accumulates in f32.
// CHECK-LABEL: func.func @widened
// CHECK-NEXT:    %[[W:.*]] = stablehlo.convert %arg0 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
// CHECK-NEXT:    %[[ZERO:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:    %[[S:.*]] = stablehlo.reduce(%[[W]] init: %[[ZERO]]) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
// CHECK-NEXT:    %[[N:.*]] = stablehlo.convert %[[S]] : (tensor<4xf32>) -> tensor<4xbf16>
// CHECK-NEXT:    return %[[N]]
func.func @widened(%a: tensor<4x8xbf16>) -> tensor<4xbf16> {
  %zero = stablehlo.constant dense<0.0> : tensor<bf16>
  %s = stablehlo.reduce(%a init: %zero) applies stablehlo.add across dimensions = [1] : (tensor<4x8xbf16>, tensor<bf16>) -> tensor<4xbf16>
  return %s : tensor<4xbf16>
}

// A dot_general that contracts every dimension is the sum of a product.
// CHECK-LABEL: func.func @dot_sums
// CHECK-NEXT:    %[[AB:.*]] = stablehlo.multiply %arg0, %arg1 : tensor<16xf64>
// CHECK-NEXT:    %[[CC:.*]] = stablehlo.multiply %arg2, %arg2 : tensor<16xf64>
// CHECK-NEXT:    %[[D:.*]] = stablehlo.subtract %[[AB]], %[[CC]] : tensor<16xf64>
// CHECK-NEXT:    %[[ZERO:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT:    %[[S:.*]] = stablehlo.reduce(%[[D]] init: %[[ZERO]]) applies stablehlo.add across dimensions = [0] : (tensor<16xf64>, tensor<f64>) -> tensor<f64>
// CHECK-NEXT:    return %[[S]]
func.func @dot_sums(%a: tensor<16xf64>, %b: tensor<16xf64>, %c: tensor<16xf64>) -> tensor<f64> {
  %ab = stablehlo.dot_general %a, %b, contracting_dims = [0] x [0] : (tensor<16xf64>, tensor<16xf64>) -> tensor<f64>
  %cc = stablehlo.dot_general %c, %c, contracting_dims = [0] x [0] : (tensor<16xf64>, tensor<16xf64>) -> tensor<f64>
  %d = stablehlo.subtract %ab, %cc : tensor<f64>
  return %d : tensor<f64>
}

// scaled-norm: sqrt(sum(x * x)) as s * sqrt(sum((x / s) * (x / s))), s the
// greatest |x|, and 0 where s is 0; x * x summed as a dot_general of x with
// itself.
// CHECK-LABEL: func.func @norm
// CHECK-NEXT:    %[[A:.*]] = stablehlo.abs %arg0 : tensor<16xf64>
// CHECK-NEXT:    %[[NINF:.*]] = stablehlo.constant dense<0xFFF0000000000000> : tensor<f64>
// CHECK-NEXT:    %[[M:.*]] = stablehlo.reduce(%[[A]] init: %[[NINF]]) applies stablehlo.maximum across dimensions = [0] : (tensor<16xf64>, tensor<f64>) -> tensor<f64>
// CHECK-NEXT:    %[[B:.*]] = stablehlo.broadcast_in_dim %[[M]], dims = [] : (tensor<f64>) -> tensor<16xf64>
// CHECK-NEXT:    %[[Q:.*]] = stablehlo.divide %arg0, %[[B]] : tensor<16xf64>
// CHECK-NEXT:    %[[QQ:.*]] = stablehlo.multiply %[[Q]], %[[Q]] : tensor<16xf64>
// CHECK-NEXT:    %[[ZERO:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT:    %[[S:.*]] = stablehlo.reduce(%[[QQ]] init: %[[ZERO]]) applies stablehlo.add across dimensions = [0] : (tensor<16xf64>, tensor<f64>) -> tensor<f64>
// CHECK-NEXT:    %[[R:.*]] = stablehlo.sqrt %[[S]] : tensor<f64>
// CHECK-NEXT:    %[[N:.*]] = stablehlo.multiply %[[M]], %[[R]] : tensor<f64>
// CHECK-NEXT:    %[[Z:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT:    %[[C:.*]] = stablehlo.compare EQ, %[[M]], %[[Z]], FLOAT : (tensor<f64>, tensor<f64>) -> tensor<i1>
// CHECK-NEXT:    %[[SEL:.*]] = stablehlo.select %[[C]], %[[Z]], %[[N]] : tensor<i1>, tensor<f64>
// CHECK-NEXT:    return %[[SEL]]
func.func @norm(%x: tensor<16xf64>) -> tensor<f64> {
  %d = stablehlo.dot_general %x, %x, contracting_dims = [0] x [0] : (tensor<16xf64>, tensor<16xf64>) -> tensor<f64>
  %n = stablehlo.sqrt %d : tensor<f64>
  return %n : tensor<f64>
}

// Over one of two dimensions, s is broadcast back along it.
// CHECK-LABEL: func.func @row_norms
// CHECK-NEXT:    %[[A:.*]] = stablehlo.abs %arg0 : tensor<4x8xf64>
// CHECK-NEXT:    %[[NINF:.*]] = stablehlo.constant dense<0xFFF0000000000000> : tensor<f64>
// CHECK-NEXT:    %[[M:.*]] = stablehlo.reduce(%[[A]] init: %[[NINF]]) applies stablehlo.maximum across dimensions = [1] : (tensor<4x8xf64>, tensor<f64>) -> tensor<4xf64>
// CHECK-NEXT:    %[[B:.*]] = stablehlo.broadcast_in_dim %[[M]], dims = [0] : (tensor<4xf64>) -> tensor<4x8xf64>
// CHECK-NEXT:    %[[Q:.*]] = stablehlo.divide %arg0, %[[B]] : tensor<4x8xf64>
// CHECK-NEXT:    %[[QQ:.*]] = stablehlo.multiply %[[Q]], %[[Q]] : tensor<4x8xf64>
// CHECK-NEXT:    %[[ZERO:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT:    %[[S:.*]] = stablehlo.reduce(%[[QQ]] init: %[[ZERO]]) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf64>, tensor<f64>) -> tensor<4xf64>
// CHECK-NEXT:    %[[R:.*]] = stablehlo.sqrt %[[S]] : tensor<4xf64>
// CHECK-NEXT:    %[[N:.*]] = stablehlo.multiply %[[M]], %[[R]] : tensor<4xf64>
// CHECK-NEXT:    %[[Z:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<4xf64>
// CHECK-NEXT:    %[[C:.*]] = stablehlo.compare EQ, %[[M]], %[[Z]], FLOAT : (tensor<4xf64>, tensor<4xf64>) -> tensor<4xi1>
// CHECK-NEXT:    %[[SEL:.*]] = stablehlo.select %[[C]], %[[Z]], %[[N]] : tensor<4xi1>, tensor<4xf64>
// CHECK-NEXT:    return %[[SEL]]
func.func @row_norms(%x: tensor<4x8xf64>) -> tensor<4xf64> {
  %zero = stablehlo.constant dense<0.0> : tensor<f64>
  %sq = stablehlo.multiply %x, %x : tensor<4x8xf64>
  %s = stablehlo.reduce(%sq init: %zero) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf64>, tensor<f64>) -> tensor<4xf64>
  %n = stablehlo.sqrt %s : tensor<4xf64>
  return %n : tensor<4xf64>
}

// A rule reads a value a core's rewrite replaced as replaced: the merged sum
// subtracts %y from the core's rewrite 1 / (sqrt(x + 1) + sqrt(x)).
// CHECK-LABEL: func.func @composed
// CHECK-NEXT:    %[[ONE:.*]] = stablehlo.constant dense<1.000000e+00> : tensor<8xf64>
// CHECK-NEXT:    %[[P:.*]] = stablehlo.add %arg0, %[[ONE]]
// CHECK-NEXT:    %[[Q:.*]] = stablehlo.sqrt %[[P]]
// CHECK-NEXT:    %[[R:.*]] = stablehlo.sqrt %arg0
// CHECK-NEXT:    %[[U:.*]] = stablehlo.add %[[Q]], %[[R]]
// CHECK-NEXT:    %[[V:.*]] = stablehlo.divide %[[ONE]], %[[U]]
// CHECK-NEXT:    %[[D:.*]] = stablehlo.subtract %[[V]], %arg1 : tensor<8xf64>
// CHECK-NEXT:    %[[ZERO:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT:    %[[S:.*]] = stablehlo.reduce(%[[D]] init: %[[ZERO]]) applies stablehlo.add across dimensions = [0] : (tensor<8xf64>, tensor<f64>) -> tensor<f64>
// CHECK-NEXT:    return %[[S]]
func.func @composed(%x: tensor<8xf64>, %y: tensor<8xf64>) -> tensor<f64> {
  %one = stablehlo.constant dense<1.0> : tensor<8xf64>
  %zero = stablehlo.constant dense<0.0> : tensor<f64>
  %0 = stablehlo.add %x, %one : tensor<8xf64>
  %1 = stablehlo.sqrt %0 : tensor<8xf64>
  %2 = stablehlo.sqrt %x : tensor<8xf64>
  %3 = stablehlo.subtract %1, %2 : tensor<8xf64>
  %s3 = stablehlo.reduce(%3 init: %zero) applies stablehlo.add across dimensions = [0] : (tensor<8xf64>, tensor<f64>) -> tensor<f64>
  %sy = stablehlo.reduce(%y init: %zero) applies stablehlo.add across dimensions = [0] : (tensor<8xf64>, tensor<f64>) -> tensor<f64>
  %d = stablehlo.subtract %s3, %sy : tensor<f64>
  return %d : tensor<f64>
}

// No match: a dot_general with dimensions it neither contracts nor batches is
// no reduction of a product, and in f64 has no wider type to compute in; a
// reduction from 1 is not a sum.
// CHECK-LABEL: func.func @unmatched
// CHECK:         stablehlo.dot_general %arg0, %arg1
// CHECK:         stablehlo.reduce
// CHECK:         stablehlo.sqrt
func.func @unmatched(%a: tensor<4x8xf64>, %b: tensor<8x4xf64>) -> tensor<4x4xf64> {
  %one = stablehlo.constant dense<1.0> : tensor<f64>
  %m = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] : (tensor<4x8xf64>, tensor<8x4xf64>) -> tensor<4x4xf64>
  %s = stablehlo.reduce(%m init: %one) applies stablehlo.add across dimensions = [0] : (tensor<4x4xf64>, tensor<f64>) -> tensor<4xf64>
  %r = stablehlo.sqrt %s : tensor<4xf64>
  %p = stablehlo.reshape %r : (tensor<4xf64>) -> tensor<1x4xf64>
  %q = stablehlo.broadcast_in_dim %p, dims = [0, 1] : (tensor<1x4xf64>) -> tensor<4x4xf64>
  %t = stablehlo.add %m, %q : tensor<4x4xf64>
  return %t : tensor<4x4xf64>
}

// A rule unit's choice must name its rule.
// WRONG: poseidon-rewrite: choices {{.*}}rules_wrong.json: norm/r0: cannot build merge-sums: the candidates here are scaled-norm
