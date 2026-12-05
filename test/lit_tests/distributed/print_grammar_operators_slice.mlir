// RUN: enzymexlamlir-opt --split-input-file --distributed-print-grammar-operators %s 2>&1 >/dev/null | FileCheck %s

// A stablehlo.slice's sharding rule makes each narrow sliced dimension (its
// window at most half of it) an operand-only reduction factor and its window a
// result-only factor, so a plan may hold the dimension on the operand and sum
// the result. Wider sliced dimensions keep Shardy's permutation factor, which
// stays local, and so do the slices of an op whose base case can't run.

// A one-row slice: the rows reduce, the window of 1 is a factor of its own.
// CHECK: remark: grammar sdy.stablehlo.slice axes #distributed.operator_axes<([i, k])->([j, k]) {i=8, j=1, k=4}> signature [reduce(add), parallel, parallel]
func.func @narrow_slice_reduces(%a: tensor<8x4xf32>) -> tensor<1x4xf32> {
  %0 = stablehlo.slice %a [3:4, 0:4] : (tensor<8x4xf32>) -> tensor<1x4xf32>
  return %0 : tensor<1x4xf32>
}

// -----

// One element of a matrix: both dimensions reduce.
// CHECK: remark: grammar sdy.stablehlo.slice axes #distributed.operator_axes<([i, k])->([j, l]) {i=8, j=1, k=8, l=1}> signature [reduce(add), parallel, reduce(add), parallel]
func.func @two_narrow_dimensions(%a: tensor<8x8xf32>) -> tensor<1x1xf32> {
  %0 = stablehlo.slice %a [3:4, 5:6] : (tensor<8x8xf32>) -> tensor<1x1xf32>
  return %0 : tensor<1x1xf32>
}

// -----

// A window wider than 1 is a need-replication factor on the result.
// CHECK: remark: grammar sdy.stablehlo.slice axes #distributed.operator_axes<([i, k])->([j, k]) {i=8, j=2, k=4}> signature [reduce(add), local, parallel]
func.func @window_wider_than_one(%a: tensor<8x4xf32>) -> tensor<2x4xf32> {
  %0 = stablehlo.slice %a [2:4, 0:4] : (tensor<8x4xf32>) -> tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}

// -----

// A strided window of exactly half the rows still reduces.
// CHECK: remark: grammar sdy.stablehlo.slice axes #distributed.operator_axes<([i, k])->([j, k]) {i=8, j=4, k=4}> signature [reduce(add), local, parallel]
func.func @half_window_reduces(%a: tensor<8x4xf32>) -> tensor<4x4xf32> {
  %0 = stablehlo.slice %a [1:8:2, 0:4] : (tensor<8x4xf32>) -> tensor<4x4xf32>
  return %0 : tensor<4x4xf32>
}

// -----

// A window above half the rows keeps Shardy's permutation factor.
// CHECK: remark: grammar sdy.stablehlo.slice
// CHECK-SAME: signature [local, parallel, local]
func.func @wide_slice_stays_local(%a: tensor<8x4xf32>) -> tensor<5x4xf32> {
  %0 = stablehlo.slice %a [1:6, 0:4] : (tensor<8x4xf32>) -> tensor<5x4xf32>
  return %0 : tensor<5x4xf32>
}

// -----

// A narrow and a wide sliced dimension in one slice: the narrow rows reduce,
// and the wide columns keep Shardy's permutation factor, which appears as two
// local factors, 8 on the operand and 6 on the result.
// CHECK: remark: grammar sdy.stablehlo.slice axes #distributed.operator_axes<([i, k])->([j, l]) {i=8, j=1, k=8, l=6}> signature [reduce(add), parallel, local, local]
func.func @narrow_and_wide_dimensions(%a: tensor<8x8xf32>) -> tensor<1x6xf32> {
  %0 = stablehlo.slice %a [3:4, 1:7] : (tensor<8x8xf32>) -> tensor<1x6xf32>
  return %0 : tensor<1x6xf32>
}

// -----

// A slice nested in a region of another op, where its base case can't read
// the device coordinates, keeps Shardy's rule.
// CHECK: remark: grammar sdy.stablehlo.slice
// CHECK-SAME: signature [local, parallel, local]
// CHECK: remark: grammar sdy.stablehlo.slice
// CHECK-SAME: signature [local, parallel, local]
func.func @negative_nested_slice_stays_local(%a: tensor<8x4xf32>, %p: tensor<i1>) -> tensor<1x4xf32> {
  %0 = "stablehlo.if"(%p) ({
    %s = stablehlo.slice %a [3:4, 0:4] : (tensor<8x4xf32>) -> tensor<1x4xf32>
    stablehlo.return %s : tensor<1x4xf32>
  }, {
    %s = stablehlo.slice %a [4:5, 0:4] : (tensor<8x4xf32>) -> tensor<1x4xf32>
    stablehlo.return %s : tensor<1x4xf32>
  }) : (tensor<i1>) -> tensor<1x4xf32>
  return %0 : tensor<1x4xf32>
}

// -----

// An element type with no zero (f8E8M0FNU) has nothing to fill the elements a
// device doesn't own, so the slice keeps Shardy's rule.
// CHECK: remark: grammar sdy.stablehlo.slice
// CHECK-SAME: signature [local, parallel, local]
func.func @negative_no_identity_stays_local(%a: tensor<8x4xf8E8M0FNU>) -> tensor<1x4xf8E8M0FNU> {
  %0 = stablehlo.slice %a [3:4, 0:4] : (tensor<8x4xf8E8M0FNU>) -> tensor<1x4xf8E8M0FNU>
  return %0 : tensor<1x4xf8E8M0FNU>
}
