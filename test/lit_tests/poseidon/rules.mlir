// RUN: rm -rf %t && enzymexlamlir-opt --poseidon-rewrite="choice=measured candidates=%t" %s -o /dev/null
// RUN: FileCheck %s --check-prefix=DIFFERENCE < %t/difference.json
// RUN: FileCheck %s --check-prefix=NORM < %t/norm.json
// RUN: FileCheck %s --check-prefix=RESIDUAL < %t/residual.json
// RUN: FileCheck %s --check-prefix=MATMUL < %t/matmul.json
// RUN: FileCheck %s --check-prefix=PRODUCT < %t/exact_product.json
// RUN: FileCheck %s --check-prefix=FROMONE < %t/from_one.json
// RUN: rm -rf %t.cap && enzymexlamlir-opt --poseidon-rewrite="choice=measured candidates=%t.cap limb-product-max-terms=23" %s -o /dev/null
// RUN: not ls %t.cap/exact_product.json
// RUN: enzymexlamlir-opt --poseidon-rewrite="choice=measured choices=%S/Inputs/rules_choices.json" %s | FileCheck %s
// RUN: not enzymexlamlir-opt --poseidon-rewrite="choice=measured choices=%S/Inputs/rules_wrong.json" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=WRONG

// Rules over sum reductions and products propose candidates of their own,
// one unit per match, <function>/r<k>, of which Herbie estimates nothing. An
// f32 sum can accumulate in f64 and be rounded at once (wide-accumulator) or,
// where an add or subtract consumes it, after them (wide-through); a
// difference of two sums over the same dimensions can be one sum (merge-sums),
// also in f64 (merge-sums-wide). Each wide candidate is also offered in limbs,
// rung by rung: 2 and 3 f32 and 2 f64 for an f32 root, 2 and 3 f64 for an f64
// one. A function without a match gets no file.
// DIFFERENCE: {"difference/r0":{"candidates":[{"cost":null,"error":null,"expr":"wide-accumulator"},{"cost":null,"error":null,"expr":"wide-through"},{"cost":null,"error":null,"expr":"wide-accumulator-2xf32"},{"cost":null,"error":null,"expr":"wide-through-2xf32"},{"cost":null,"error":null,"expr":"wide-accumulator-3xf32"},{"cost":null,"error":null,"expr":"wide-through-3xf32"},{"cost":null,"error":null,"expr":"wide-accumulator-2xf64"},{"cost":null,"error":null,"expr":"wide-through-2xf64"}],"start":null},"difference/r1":{"candidates":[{"cost":null,"error":null,"expr":"wide-accumulator"},{"cost":null,"error":null,"expr":"wide-through"},{"cost":null,"error":null,"expr":"wide-accumulator-2xf32"},{"cost":null,"error":null,"expr":"wide-through-2xf32"},{"cost":null,"error":null,"expr":"wide-accumulator-3xf32"},{"cost":null,"error":null,"expr":"wide-through-3xf32"},{"cost":null,"error":null,"expr":"wide-accumulator-2xf64"},{"cost":null,"error":null,"expr":"wide-through-2xf64"}],"start":null},"difference/r2":{"candidates":[{"cost":null,"error":null,"expr":"merge-sums"},{"cost":null,"error":null,"expr":"merge-sums-wide"},{"cost":null,"error":null,"expr":"merge-sums-wide-2xf32"},{"cost":null,"error":null,"expr":"merge-sums-wide-3xf32"},{"cost":null,"error":null,"expr":"merge-sums-wide-2xf64"}],"start":null}}
// A dot_general with free dimensions is a product unit: computed in f64 and
// rounded at once (wide-product) or after the add or subtract ops that
// consume it (wide-product-through), and in limbs.
// RESIDUAL: {"residual/r0":{"candidates":[{"cost":null,"error":null,"expr":"wide-product"},{"cost":null,"error":null,"expr":"wide-product-through"},{"cost":null,"error":null,"expr":"wide-product-2xf32"},{"cost":null,"error":null,"expr":"wide-product-through-2xf32"},{"cost":null,"error":null,"expr":"wide-product-3xf32"},{"cost":null,"error":null,"expr":"wide-product-through-3xf32"},{"cost":null,"error":null,"expr":"wide-product-2xf64"},{"cost":null,"error":null,"expr":"wide-product-through-2xf64"}],"start":null}}
// bf16 has no limbs.
// MATMUL: {"matmul/r0":{"candidates":[{"cost":null,"error":null,"expr":"wide-product"}],"start":null}}
// An f64 sum of squares has limbs, and is a norm.
// NORM: {"norm/r0":{"candidates":[{"cost":null,"error":null,"expr":"wide-accumulator-2xf64"},{"cost":null,"error":null,"expr":"wide-accumulator-3xf64"}],"start":null},"norm/r1":{"candidates":[{"cost":null,"error":null,"expr":"scaled-norm"}],"start":null}}
// In limbs, a product with free dimensions builds its terms, here 4x2x3; with
// more than limb-product-max-terms of them it has no limbs, and in f64 no
// candidate at all.
// PRODUCT: {"exact_product/r0":{"candidates":[{"cost":null,"error":null,"expr":"wide-product-2xf64"},{"cost":null,"error":null,"expr":"wide-product-3xf64"}],"start":null}}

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

// wide-accumulator-2xf32: each element a pair (x, 0), summed by one variadic
// reduce whose body is the two-limb add, and rounded as hi + lo.
// CHECK-LABEL: func.func @pair
// CHECK-NEXT:    %[[CONSTANT_0:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<8xf32>
// CHECK-NEXT:    %[[CONSTANT_1:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:    %[[CONSTANT_2:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:    %[[REDUCE_0:.*]]:2 = stablehlo.reduce(%arg0 init: %[[CONSTANT_1]]), (%[[CONSTANT_0]] init: %[[CONSTANT_2]]) across dimensions = [0] : (tensor<8xf32>, tensor<8xf32>, tensor<f32>, tensor<f32>) -> (tensor<f32>, tensor<f32>)
// CHECK-NEXT:     reducer(%[[VAL_0:.*]]: tensor<f32>, %[[VAL_1:.*]]: tensor<f32>) (%[[VAL_2:.*]]: tensor<f32>, %[[VAL_3:.*]]: tensor<f32>)  {
// CHECK-NEXT:      %[[ADD_0:.*]] = stablehlo.add %[[VAL_0]], %[[VAL_1]] : tensor<f32>
// CHECK-NEXT:      %[[SUBTRACT_0:.*]] = stablehlo.subtract %[[ADD_0]], %[[VAL_1]] : tensor<f32>
// CHECK-NEXT:      %[[SUBTRACT_1:.*]] = stablehlo.subtract %[[ADD_0]], %[[SUBTRACT_0]] : tensor<f32>
// CHECK-NEXT:      %[[SUBTRACT_2:.*]] = stablehlo.subtract %[[VAL_0]], %[[SUBTRACT_0]] : tensor<f32>
// CHECK-NEXT:      %[[SUBTRACT_3:.*]] = stablehlo.subtract %[[VAL_1]], %[[SUBTRACT_1]] : tensor<f32>
// CHECK-NEXT:      %[[ADD_1:.*]] = stablehlo.add %[[SUBTRACT_2]], %[[SUBTRACT_3]] : tensor<f32>
// CHECK-NEXT:      %[[ADD_2:.*]] = stablehlo.add %[[VAL_2]], %[[VAL_3]] : tensor<f32>
// CHECK-NEXT:      %[[SUBTRACT_4:.*]] = stablehlo.subtract %[[ADD_2]], %[[VAL_3]] : tensor<f32>
// CHECK-NEXT:      %[[SUBTRACT_5:.*]] = stablehlo.subtract %[[ADD_2]], %[[SUBTRACT_4]] : tensor<f32>
// CHECK-NEXT:      %[[SUBTRACT_6:.*]] = stablehlo.subtract %[[VAL_2]], %[[SUBTRACT_4]] : tensor<f32>
// CHECK-NEXT:      %[[SUBTRACT_7:.*]] = stablehlo.subtract %[[VAL_3]], %[[SUBTRACT_5]] : tensor<f32>
// CHECK-NEXT:      %[[ADD_3:.*]] = stablehlo.add %[[SUBTRACT_6]], %[[SUBTRACT_7]] : tensor<f32>
// CHECK-NEXT:      %[[ADD_4:.*]] = stablehlo.add %[[ADD_0]], %[[ADD_2]] : tensor<f32>
// CHECK-NEXT:      %[[SUBTRACT_8:.*]] = stablehlo.subtract %[[ADD_4]], %[[ADD_0]] : tensor<f32>
// CHECK-NEXT:      %[[SUBTRACT_9:.*]] = stablehlo.subtract %[[ADD_2]], %[[SUBTRACT_8]] : tensor<f32>
// CHECK-NEXT:      %[[ADD_5:.*]] = stablehlo.add %[[ADD_1]], %[[ADD_3]] : tensor<f32>
// CHECK-NEXT:      %[[ADD_6:.*]] = stablehlo.add %[[ADD_5]], %[[SUBTRACT_9]] : tensor<f32>
// CHECK-NEXT:      %[[ADD_7:.*]] = stablehlo.add %[[ADD_4]], %[[ADD_6]] : tensor<f32>
// CHECK-NEXT:      %[[SUBTRACT_10:.*]] = stablehlo.subtract %[[ADD_7]], %[[ADD_4]] : tensor<f32>
// CHECK-NEXT:      %[[SUBTRACT_11:.*]] = stablehlo.subtract %[[ADD_6]], %[[SUBTRACT_10]] : tensor<f32>
// CHECK-NEXT:      stablehlo.return %[[ADD_7]], %[[SUBTRACT_11]] : tensor<f32>, tensor<f32>
// CHECK-NEXT:    }
// CHECK-NEXT:    %[[ADD_8:.*]] = stablehlo.add %[[REDUCE_0]]#0, %[[REDUCE_0]]#1 : tensor<f32>
// CHECK-NEXT:    return %[[ADD_8]] : tensor<f32>
func.func @pair(%a: tensor<8xf32>) -> tensor<f32> {
  %zero = stablehlo.constant dense<0.0> : tensor<f32>
  %s = stablehlo.reduce(%a init: %zero) applies stablehlo.add across dimensions = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
  return %s : tensor<f32>
}

// wide-product-2xf64 with free dimensions: the terms m[i, k] n[k, j], with n
// transposed so that its free dimension comes first, broadcast to 4x2x3,
// each product exact by Dekker's two-product (Veltkamp's split by 2^27 + 1),
// and the pairs summed over k.
// CHECK-LABEL: func.func @exact_product
// CHECK-NEXT:    %[[BROADCAST_IN_DIM_0:.*]] = stablehlo.broadcast_in_dim %arg0, dims = [0, 2] : (tensor<4x3xf64>) -> tensor<4x2x3xf64>
// CHECK-NEXT:    %[[TRANSPOSE_0:.*]] = stablehlo.transpose %arg1, dims = [1, 0] : (tensor<3x2xf64>) -> tensor<2x3xf64>
// CHECK-NEXT:    %[[BROADCAST_IN_DIM_1:.*]] = stablehlo.broadcast_in_dim %[[TRANSPOSE_0]], dims = [1, 2] : (tensor<2x3xf64>) -> tensor<4x2x3xf64>
// CHECK-NEXT:    %[[MULTIPLY_0:.*]] = stablehlo.multiply %[[BROADCAST_IN_DIM_0]], %[[BROADCAST_IN_DIM_1]] : tensor<4x2x3xf64>
// CHECK-NEXT:    %[[CONSTANT_0:.*]] = stablehlo.constant dense<0x41A0000002000000> : tensor<4x2x3xf64>
// CHECK-NEXT:    %[[MULTIPLY_1:.*]] = stablehlo.multiply %[[BROADCAST_IN_DIM_0]], %[[CONSTANT_0]] : tensor<4x2x3xf64>
// CHECK-NEXT:    %[[SUBTRACT_0:.*]] = stablehlo.subtract %[[MULTIPLY_1]], %[[BROADCAST_IN_DIM_0]] : tensor<4x2x3xf64>
// CHECK-NEXT:    %[[SUBTRACT_1:.*]] = stablehlo.subtract %[[MULTIPLY_1]], %[[SUBTRACT_0]] : tensor<4x2x3xf64>
// CHECK-NEXT:    %[[SUBTRACT_2:.*]] = stablehlo.subtract %[[BROADCAST_IN_DIM_0]], %[[SUBTRACT_1]] : tensor<4x2x3xf64>
// CHECK-NEXT:    %[[MULTIPLY_2:.*]] = stablehlo.multiply %[[BROADCAST_IN_DIM_1]], %[[CONSTANT_0]] : tensor<4x2x3xf64>
// CHECK-NEXT:    %[[SUBTRACT_3:.*]] = stablehlo.subtract %[[MULTIPLY_2]], %[[BROADCAST_IN_DIM_1]] : tensor<4x2x3xf64>
// CHECK-NEXT:    %[[SUBTRACT_4:.*]] = stablehlo.subtract %[[MULTIPLY_2]], %[[SUBTRACT_3]] : tensor<4x2x3xf64>
// CHECK-NEXT:    %[[SUBTRACT_5:.*]] = stablehlo.subtract %[[BROADCAST_IN_DIM_1]], %[[SUBTRACT_4]] : tensor<4x2x3xf64>
// CHECK-NEXT:    %[[MULTIPLY_3:.*]] = stablehlo.multiply %[[SUBTRACT_1]], %[[SUBTRACT_4]] : tensor<4x2x3xf64>
// CHECK-NEXT:    %[[MULTIPLY_4:.*]] = stablehlo.multiply %[[SUBTRACT_1]], %[[SUBTRACT_5]] : tensor<4x2x3xf64>
// CHECK-NEXT:    %[[MULTIPLY_5:.*]] = stablehlo.multiply %[[SUBTRACT_2]], %[[SUBTRACT_4]] : tensor<4x2x3xf64>
// CHECK-NEXT:    %[[MULTIPLY_6:.*]] = stablehlo.multiply %[[SUBTRACT_2]], %[[SUBTRACT_5]] : tensor<4x2x3xf64>
// CHECK-NEXT:    %[[SUBTRACT_6:.*]] = stablehlo.subtract %[[MULTIPLY_3]], %[[MULTIPLY_0]] : tensor<4x2x3xf64>
// CHECK-NEXT:    %[[ADD_0:.*]] = stablehlo.add %[[MULTIPLY_4]], %[[MULTIPLY_5]] : tensor<4x2x3xf64>
// CHECK-NEXT:    %[[ADD_1:.*]] = stablehlo.add %[[SUBTRACT_6]], %[[ADD_0]] : tensor<4x2x3xf64>
// CHECK-NEXT:    %[[ADD_2:.*]] = stablehlo.add %[[ADD_1]], %[[MULTIPLY_6]] : tensor<4x2x3xf64>
// CHECK-NEXT:    %[[CONSTANT_1:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT:    %[[CONSTANT_2:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT:    %[[REDUCE_0:.*]]:2 = stablehlo.reduce(%[[MULTIPLY_0]] init: %[[CONSTANT_1]]), (%[[ADD_2]] init: %[[CONSTANT_2]]) across dimensions = [2] : (tensor<4x2x3xf64>, tensor<4x2x3xf64>, tensor<f64>, tensor<f64>) -> (tensor<4x2xf64>, tensor<4x2xf64>)
// CHECK-NEXT:     reducer(%[[VAL_0:.*]]: tensor<f64>, %[[VAL_1:.*]]: tensor<f64>) (%[[VAL_2:.*]]: tensor<f64>, %[[VAL_3:.*]]: tensor<f64>)  {
// CHECK-NEXT:      %[[ADD_3:.*]] = stablehlo.add %[[VAL_0]], %[[VAL_1]] : tensor<f64>
// CHECK-NEXT:      %[[SUBTRACT_7:.*]] = stablehlo.subtract %[[ADD_3]], %[[VAL_1]] : tensor<f64>
// CHECK-NEXT:      %[[SUBTRACT_8:.*]] = stablehlo.subtract %[[ADD_3]], %[[SUBTRACT_7]] : tensor<f64>
// CHECK-NEXT:      %[[SUBTRACT_9:.*]] = stablehlo.subtract %[[VAL_0]], %[[SUBTRACT_7]] : tensor<f64>
// CHECK-NEXT:      %[[SUBTRACT_10:.*]] = stablehlo.subtract %[[VAL_1]], %[[SUBTRACT_8]] : tensor<f64>
// CHECK-NEXT:      %[[ADD_4:.*]] = stablehlo.add %[[SUBTRACT_9]], %[[SUBTRACT_10]] : tensor<f64>
// CHECK-NEXT:      %[[ADD_5:.*]] = stablehlo.add %[[VAL_2]], %[[VAL_3]] : tensor<f64>
// CHECK-NEXT:      %[[SUBTRACT_11:.*]] = stablehlo.subtract %[[ADD_5]], %[[VAL_3]] : tensor<f64>
// CHECK-NEXT:      %[[SUBTRACT_12:.*]] = stablehlo.subtract %[[ADD_5]], %[[SUBTRACT_11]] : tensor<f64>
// CHECK-NEXT:      %[[SUBTRACT_13:.*]] = stablehlo.subtract %[[VAL_2]], %[[SUBTRACT_11]] : tensor<f64>
// CHECK-NEXT:      %[[SUBTRACT_14:.*]] = stablehlo.subtract %[[VAL_3]], %[[SUBTRACT_12]] : tensor<f64>
// CHECK-NEXT:      %[[ADD_6:.*]] = stablehlo.add %[[SUBTRACT_13]], %[[SUBTRACT_14]] : tensor<f64>
// CHECK-NEXT:      %[[ADD_7:.*]] = stablehlo.add %[[ADD_3]], %[[ADD_5]] : tensor<f64>
// CHECK-NEXT:      %[[SUBTRACT_15:.*]] = stablehlo.subtract %[[ADD_7]], %[[ADD_3]] : tensor<f64>
// CHECK-NEXT:      %[[SUBTRACT_16:.*]] = stablehlo.subtract %[[ADD_5]], %[[SUBTRACT_15]] : tensor<f64>
// CHECK-NEXT:      %[[ADD_8:.*]] = stablehlo.add %[[ADD_4]], %[[ADD_6]] : tensor<f64>
// CHECK-NEXT:      %[[ADD_9:.*]] = stablehlo.add %[[ADD_8]], %[[SUBTRACT_16]] : tensor<f64>
// CHECK-NEXT:      %[[ADD_10:.*]] = stablehlo.add %[[ADD_7]], %[[ADD_9]] : tensor<f64>
// CHECK-NEXT:      %[[SUBTRACT_17:.*]] = stablehlo.subtract %[[ADD_10]], %[[ADD_7]] : tensor<f64>
// CHECK-NEXT:      %[[SUBTRACT_18:.*]] = stablehlo.subtract %[[ADD_9]], %[[SUBTRACT_17]] : tensor<f64>
// CHECK-NEXT:      stablehlo.return %[[ADD_10]], %[[SUBTRACT_18]] : tensor<f64>, tensor<f64>
// CHECK-NEXT:    }
// CHECK-NEXT:    %[[ADD_11:.*]] = stablehlo.add %[[REDUCE_0]]#0, %[[REDUCE_0]]#1 : tensor<4x2xf64>
// CHECK-NEXT:    return %[[ADD_11]] : tensor<4x2xf64>
func.func @exact_product(%m: tensor<4x3xf64>, %n: tensor<3x2xf64>) -> tensor<4x2xf64> {
  %p = stablehlo.dot_general %m, %n, contracting_dims = [1] x [0] : (tensor<4x3xf64>, tensor<3x2xf64>) -> tensor<4x2xf64>
  return %p : tensor<4x2xf64>
}

// A reduction from 1 is not a sum: only the f64 dot_general is a unit.
// FROMONE: {"from_one/r0":{"candidates":[{"cost":null,"error":null,"expr":"wide-product-2xf64"},{"cost":null,"error":null,"expr":"wide-product-through-2xf64"},{"cost":null,"error":null,"expr":"wide-product-3xf64"},{"cost":null,"error":null,"expr":"wide-product-through-3xf64"}],"start":null}}
// CHECK-LABEL: func.func @from_one
// CHECK:         stablehlo.dot_general %arg0, %arg1
// CHECK:         stablehlo.reduce
// CHECK:         stablehlo.sqrt
func.func @from_one(%a: tensor<4x8xf64>, %b: tensor<8x4xf64>) -> tensor<4x4xf64> {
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
// WRONG: poseidon-rewrite: choices {{.*}}rules_wrong.json: norm/r1: cannot build merge-sums: the candidates here are scaled-norm
