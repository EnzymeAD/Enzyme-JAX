// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --distributed-import-operators %s | FileCheck %s

// Ops that resemble a grammar kind but miss one of the conditions that
// distributed-import-operators matches them on: each is warned about, naming
// the condition, and left untouched. Ops that don't resemble a kind stay
// silent and untouched.

// JAX's float jnp.sort, with its canonicalizing TOTALORDER comparator.
// CHECK-LABEL: func.func @negative_sort_float
// CHECK: stablehlo.sort
// CHECK-NOT: distributed.Term
func.func @negative_sort_float(%arg0: tensor<4x16xf32>) -> tensor<4x16xf32> {
  // expected-warning @+1 {{not imported as a distributed sort: float sorts are not imported until the sort base cases order NaNs and signed zeros as JAX does}}
  %0 = "stablehlo.sort"(%arg0) <{dimension = 1 : i64, is_stable = true}> ({
  ^bb0(%arg1: tensor<f32>, %arg2: tensor<f32>):
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %1 = stablehlo.compare EQ, %arg1, %cst, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
    %2 = stablehlo.select %1, %cst, %arg1 : tensor<i1>, tensor<f32>
    %3 = stablehlo.compare NE, %arg1, %arg1, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
    %cst_1 = stablehlo.constant dense<0x7FC00000> : tensor<f32>
    %4 = stablehlo.select %3, %cst_1, %2 : tensor<i1>, tensor<f32>
    %5 = stablehlo.compare EQ, %arg2, %cst, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
    %6 = stablehlo.select %5, %cst, %arg2 : tensor<i1>, tensor<f32>
    %7 = stablehlo.compare NE, %arg2, %arg2, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
    %8 = stablehlo.select %7, %cst_1, %6 : tensor<i1>, tensor<f32>
    %9 = stablehlo.compare LT, %4, %8, TOTALORDER : (tensor<f32>, tensor<f32>) -> tensor<i1>
    stablehlo.return %9 : tensor<i1>
  }) : (tensor<4x16xf32>) -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}

// -----

// A float sort with a plain LT comparator is declined for the same reason.
// CHECK-LABEL: func.func @negative_sort_float_plain
// CHECK: stablehlo.sort
// CHECK-NOT: distributed.Term
func.func @negative_sort_float_plain(%arg0: tensor<16xf32>) -> tensor<16xf32> {
  // expected-warning @+1 {{float sorts are not imported}}
  %0 = "stablehlo.sort"(%arg0) <{dimension = 0 : i64}> ({
  ^bb0(%arg1: tensor<f32>, %arg2: tensor<f32>):
    %1 = stablehlo.compare LT, %arg1, %arg2 : (tensor<f32>, tensor<f32>) -> tensor<i1>
    stablehlo.return %1 : tensor<i1>
  }) : (tensor<16xf32>) -> tensor<16xf32>
  return %0 : tensor<16xf32>
}

// -----

// A key/value sort, as argsort writes it: payloads are not imported.
// CHECK-LABEL: func.func @negative_sort_payload
// CHECK: stablehlo.sort
// CHECK-NOT: distributed.Term
func.func @negative_sort_payload(%arg0: tensor<16xi32>) -> tensor<16xi32> {
  %iota = stablehlo.iota dim = 0 : tensor<16xi32>
  // expected-warning @+1 {{not imported as a distributed sort: it sorts 2 operands, as a key/value sort does, and the sort kind has one}}
  %0:2 = "stablehlo.sort"(%arg0, %iota) <{dimension = 0 : i64, is_stable = true}> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>, %arg3: tensor<i32>, %arg4: tensor<i32>):
    %1 = stablehlo.compare LT, %arg1, %arg2, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %1 : tensor<i1>
  }) : (tensor<16xi32>, tensor<16xi32>) -> (tensor<16xi32>, tensor<16xi32>)
  return %0#1 : tensor<16xi32>
}

// -----

// A comparator whose arguments are swapped.
// CHECK-LABEL: func.func @negative_sort_swapped_arguments
// CHECK: stablehlo.sort
// CHECK-NOT: distributed.Term
func.func @negative_sort_swapped_arguments(%arg0: tensor<16xi32>) -> tensor<16xi32> {
  // expected-warning @+1 {{not imported as a distributed sort: its comparator is not one LT or GT compare of its two arguments in order}}
  %0 = "stablehlo.sort"(%arg0) <{dimension = 0 : i64}> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %1 = stablehlo.compare LT, %arg2, %arg1, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %1 : tensor<i1>
  }) : (tensor<16xi32>) -> tensor<16xi32>
  return %0 : tensor<16xi32>
}

// -----

// A comparator with another direction.
// CHECK-LABEL: func.func @negative_sort_other_direction
// CHECK: stablehlo.sort
// CHECK-NOT: distributed.Term
func.func @negative_sort_other_direction(%arg0: tensor<16xi32>) -> tensor<16xi32> {
  // expected-warning @+1 {{its comparator is not one LT or GT compare}}
  %0 = "stablehlo.sort"(%arg0) <{dimension = 0 : i64}> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %1 = stablehlo.compare LE, %arg1, %arg2, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %1 : tensor<i1>
  }) : (tensor<16xi32>) -> tensor<16xi32>
  return %0 : tensor<16xi32>
}

// -----

// A signed integer compared as UNSIGNED, which is not the element type's own
// order.
// CHECK-LABEL: func.func @negative_sort_other_compare_type
// CHECK: stablehlo.sort
// CHECK-NOT: distributed.Term
func.func @negative_sort_other_compare_type(%arg0: tensor<16xi32>) -> tensor<16xi32> {
  // expected-warning @+1 {{its comparator is not one LT or GT compare}}
  %0 = "stablehlo.sort"(%arg0) <{dimension = 0 : i64}> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %1 = stablehlo.compare LT, %arg1, %arg2, UNSIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %1 : tensor<i1>
  }) : (tensor<16xi32>) -> tensor<16xi32>
  return %0 : tensor<16xi32>
}

// -----

// A comparator that computes more than the one compare.
// CHECK-LABEL: func.func @negative_sort_composed_comparator
// CHECK: stablehlo.sort
// CHECK-NOT: distributed.Term
func.func @negative_sort_composed_comparator(%arg0: tensor<16xi32>) -> tensor<16xi32> {
  // expected-warning @+1 {{its comparator is not one LT or GT compare}}
  %0 = "stablehlo.sort"(%arg0) <{dimension = 0 : i64}> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %n = stablehlo.negate %arg1 : tensor<i32>
    %1 = stablehlo.compare LT, %n, %arg2, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %1 : tensor<i1>
  }) : (tensor<16xi32>) -> tensor<16xi32>
  return %0 : tensor<16xi32>
}
