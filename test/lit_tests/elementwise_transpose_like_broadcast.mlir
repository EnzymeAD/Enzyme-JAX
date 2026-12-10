// RUN: enzymexlamlir-opt %s --enzyme-hlo-opt | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-hlo-opt --inline --canonicalize --symbol-dce --drop-unsupported-attributes | stablehlo-translate --interpret
// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=elementwise_all_transpose_operands_simplify;broadcasting_elementwise_all_transpose_operands_simplify;broadcast_compare" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s --check-prefix=TRANSFORM

// Binary elementwise op with transpose-like broadcast and non-splat constant.
// TRANSFORM-LABEL: func.func @add_nonsplat_const(
// TRANSFORM-SAME: %[[X:.*]]: tensor<2x3xi32>) -> tensor<3x1x2xi32>
// TRANSFORM: %[[C:.*]] = stablehlo.constant dense<{{.*}}> : tensor<3x1x2xi32>
// TRANSFORM-NEXT: %[[T:.*]] = stablehlo.transpose %[[C]], dims = [2, 0, 1] : (tensor<3x1x2xi32>) -> tensor<2x3x1xi32>
// TRANSFORM-NEXT: %[[R:.*]] = stablehlo.reshape %[[T]] : (tensor<2x3x1xi32>) -> tensor<2x3xi32>
// TRANSFORM-NEXT: %[[A:.*]] = stablehlo.add %[[X]], %[[R]] : tensor<2x3xi32>
// TRANSFORM-NEXT: %[[B:.*]] = stablehlo.broadcast_in_dim %[[A]], dims = [2, 0] : (tensor<2x3xi32>) -> tensor<3x1x2xi32>
// TRANSFORM-NEXT: return %[[B]]
// CHECK-LABEL: func.func @add_nonsplat_const(
// CHECK-SAME: %[[X:.*]]: tensor<2x3xi32>) -> tensor<3x1x2xi32>
// CHECK-NEXT: %[[C:.*]] = stablehlo.constant dense<{{\[\[}}10, 30, 50], [20, 40, 60]]> : tensor<2x3xi32>
// CHECK-NEXT: %[[A:.*]] = stablehlo.add %[[X]], %[[C]] : tensor<2x3xi32>
// CHECK-NEXT: %[[B:.*]] = stablehlo.broadcast_in_dim %[[A]], dims = [2, 0] : (tensor<2x3xi32>) -> tensor<3x1x2xi32>
// CHECK-NEXT: return %[[B]]
func.func @add_nonsplat_const(%x: tensor<2x3xi32>) -> tensor<3x1x2xi32> {
  %cst = stablehlo.constant dense<[[[10, 20]], [[30, 40]], [[50, 60]]]> : tensor<3x1x2xi32>
  %bx = stablehlo.broadcast_in_dim %x, dims = [2, 0] : (tensor<2x3xi32>) -> tensor<3x1x2xi32>
  %sum = stablehlo.add %bx, %cst : tensor<3x1x2xi32>
  return %sum : tensor<3x1x2xi32>
}

// Select with scalar predicate, transpose-like broadcast, and non-splat
// constant.
// TRANSFORM-LABEL: func.func @scalar_select_bcast(
// TRANSFORM-SAME: %[[P:.*]]: tensor<i1>, %[[X:.*]]: tensor<2x3xi32>) -> tensor<3x1x2xi32>
// TRANSFORM: %[[C:.*]] = stablehlo.constant dense<{{.*}}> : tensor<3x1x2xi32>
// TRANSFORM-NEXT: %[[T:.*]] = stablehlo.transpose %[[C]], dims = [2, 0, 1] : (tensor<3x1x2xi32>) -> tensor<2x3x1xi32>
// TRANSFORM-NEXT: %[[R:.*]] = stablehlo.reshape %[[T]] : (tensor<2x3x1xi32>) -> tensor<2x3xi32>
// TRANSFORM-NEXT: %[[S:.*]] = stablehlo.select %[[P]], %[[X]], %[[R]] : tensor<i1>, tensor<2x3xi32>
// TRANSFORM-NEXT: %[[B:.*]] = stablehlo.broadcast_in_dim %[[S]], dims = [2, 0] : (tensor<2x3xi32>) -> tensor<3x1x2xi32>
// TRANSFORM-NEXT: return %[[B]]
// CHECK-LABEL: func.func @scalar_select_bcast(
// CHECK-SAME: %[[P:.*]]: tensor<i1>, %[[X:.*]]: tensor<2x3xi32>) -> tensor<3x1x2xi32>
// CHECK-NEXT: %[[C:.*]] = stablehlo.constant dense<{{\[\[}}10, 30, 50], [20, 40, 60]]> : tensor<2x3xi32>
// CHECK-NEXT: %[[S:.*]] = stablehlo.select %[[P]], %[[X]], %[[C]] : tensor<i1>, tensor<2x3xi32>
// CHECK-NEXT: %[[B:.*]] = stablehlo.broadcast_in_dim %[[S]], dims = [2, 0] : (tensor<2x3xi32>) -> tensor<3x1x2xi32>
// CHECK-NEXT: return %[[B]]
func.func @scalar_select_bcast(%pred: tensor<i1>, %x: tensor<2x3xi32>) -> tensor<3x1x2xi32> {
  %fallback = stablehlo.constant dense<[[[10, 20]], [[30, 40]], [[50, 60]]]> : tensor<3x1x2xi32>
  %bx = stablehlo.broadcast_in_dim %x, dims = [2, 0] : (tensor<2x3xi32>) -> tensor<3x1x2xi32>
  %sel = stablehlo.select %pred, %bx, %fallback : tensor<i1>, tensor<3x1x2xi32>
  return %sel : tensor<3x1x2xi32>
}

// Select with tensor predicate, splat constant, and transpose-like broadcast.
// TRANSFORM-LABEL: func.func @tensor_select_splat(
// TRANSFORM-SAME: %[[P:.*]]: tensor<2x3xi1>, %[[X:.*]]: tensor<2x3xi32>) -> tensor<3x1x2xi32>
// TRANSFORM-NEXT: %[[C:.*]] = stablehlo.constant dense<7> : tensor<2x3xi32>
// TRANSFORM-NEXT: %[[S:.*]] = stablehlo.select %[[P]], %[[X]], %[[C]] : tensor<2x3xi1>, tensor<2x3xi32>
// TRANSFORM-NEXT: %[[B:.*]] = stablehlo.broadcast_in_dim %[[S]], dims = [2, 0] : (tensor<2x3xi32>) -> tensor<3x1x2xi32>
// TRANSFORM-NEXT: return %[[B]]
func.func @tensor_select_splat(%pred: tensor<2x3xi1>, %x: tensor<2x3xi32>) -> tensor<3x1x2xi32> {
  %seven = stablehlo.constant dense<7> : tensor<3x1x2xi32>
  %bp = stablehlo.broadcast_in_dim %pred, dims = [2, 0] : (tensor<2x3xi1>) -> tensor<3x1x2xi1>
  %bx = stablehlo.broadcast_in_dim %x, dims = [2, 0] : (tensor<2x3xi32>) -> tensor<3x1x2xi32>
  %sel = stablehlo.select %bp, %bx, %seven : tensor<3x1x2xi1>, tensor<3x1x2xi32>
  return %sel : tensor<3x1x2xi32>
}

// Sorted non-iota dims with non-splat constant only need reshape (no transpose).
// TRANSFORM-LABEL: func.func @sorted_dims_const(
// TRANSFORM-SAME: %[[X:.*]]: tensor<2x3xi32>) -> tensor<1x2x3xi32>
// TRANSFORM-NEXT: %[[C:.*]] = stablehlo.constant dense<{{.*}}> : tensor<1x2x3xi32>
// TRANSFORM-NEXT: %[[R:.*]] = stablehlo.reshape %[[C]] : (tensor<1x2x3xi32>) -> tensor<2x3xi32>
// TRANSFORM-NEXT: %[[A:.*]] = stablehlo.add %[[X]], %[[R]] : tensor<2x3xi32>
// TRANSFORM-NEXT: %[[B:.*]] = stablehlo.broadcast_in_dim %[[A]], dims = [1, 2] : (tensor<2x3xi32>) -> tensor<1x2x3xi32>
// TRANSFORM-NEXT: return %[[B]]
func.func @sorted_dims_const(%x: tensor<2x3xi32>) -> tensor<1x2x3xi32> {
  %cst = stablehlo.constant dense<[[[1, 2, 3], [4, 5, 6]]]> : tensor<1x2x3xi32>
  %bx = stablehlo.broadcast_in_dim %x, dims = [1, 2] : (tensor<2x3xi32>) -> tensor<1x2x3xi32>
  %sum = stablehlo.add %bx, %cst : tensor<1x2x3xi32>
  return %sum : tensor<1x2x3xi32>
}

// Constant-only operands must not be factored (prevents constant cycles).
// TRANSFORM-LABEL: func.func @const_only_no_factor(
// TRANSFORM-SAME: %[[P:.*]]: tensor<i1>) -> tensor<3x1x2xi32>
// TRANSFORM-NEXT: %[[A:.*]] = stablehlo.constant dense<2> : tensor<3x1x2xi32>
// TRANSFORM-NEXT: %[[B:.*]] = stablehlo.constant dense<{{\[\[}}1, 2, 3], [4, 5, 6]]> : tensor<2x3xi32>
// TRANSFORM-NEXT: %[[BB:.*]] = stablehlo.broadcast_in_dim %[[B]], dims = [2, 0] : (tensor<2x3xi32>) -> tensor<3x1x2xi32>
// TRANSFORM-NEXT: %[[S:.*]] = stablehlo.select %[[P]], %[[A]], %[[BB]] : tensor<i1>, tensor<3x1x2xi32>
// TRANSFORM-NEXT: return %[[S]]
func.func @const_only_no_factor(%p: tensor<i1>) -> tensor<3x1x2xi32> {
  %a = stablehlo.constant dense<2> : tensor<3x1x2xi32>
  %b = stablehlo.constant dense<[[1, 2, 3], [4, 5, 6]]> : tensor<2x3xi32>
  %bb = stablehlo.broadcast_in_dim %b, dims = [2, 0] : (tensor<2x3xi32>) -> tensor<3x1x2xi32>
  %s = stablehlo.select %p, %a, %bb : tensor<i1>, tensor<3x1x2xi32>
  return %s : tensor<3x1x2xi32>
}

// Zero-extent tensor with expanding unmapped dimension (size 5 != 1) must not
// be treated as a pure permutation + unit-dim insertion.
// TRANSFORM-LABEL: func.func @zero_extent_expanding(
// TRANSFORM-SAME: %[[X:.*]]: tensor<0x2xi32>, %[[Y:.*]]: tensor<0x2xi32>) -> tensor<5x0x2xi32>
// TRANSFORM-NEXT: %[[BX:.*]] = stablehlo.broadcast_in_dim %[[X]], dims = [1, 2] : (tensor<0x2xi32>) -> tensor<5x0x2xi32>
// TRANSFORM-NEXT: %[[BY:.*]] = stablehlo.broadcast_in_dim %[[Y]], dims = [1, 2] : (tensor<0x2xi32>) -> tensor<5x0x2xi32>
// TRANSFORM-NEXT: %[[A:.*]] = stablehlo.add %[[BX]], %[[BY]] : tensor<5x0x2xi32>
// TRANSFORM-NEXT: return %[[A]]
func.func @zero_extent_expanding(%x: tensor<0x2xi32>, %y: tensor<0x2xi32>) -> tensor<5x0x2xi32> {
  %bx = stablehlo.broadcast_in_dim %x, dims = [1, 2] : (tensor<0x2xi32>) -> tensor<5x0x2xi32>
  %by = stablehlo.broadcast_in_dim %y, dims = [1, 2] : (tensor<0x2xi32>) -> tensor<5x0x2xi32>
  %sum = stablehlo.add %bx, %by : tensor<5x0x2xi32>
  return %sum : tensor<5x0x2xi32>
}

// Do not cycle with broadcast_compare when both patterns are active.
// TRANSFORM-LABEL: func.func @no_cycle_with_broadcast_compare() -> tensor<3x1x2xi1>
// TRANSFORM: stablehlo.compare LT,
// TRANSFORM: return
func.func @no_cycle_with_broadcast_compare() -> tensor<3x1x2xi1> {
  %c1 = stablehlo.constant dense<1> : tensor<2x3xi32>
  %c2 = stablehlo.constant dense<2> : tensor<2x3xi32>
  %i0 = stablehlo.iota dim = 0 : tensor<2x3xi32>
  %i1 = stablehlo.iota dim = 1 : tensor<2x3xi32>
  %cmp0 = stablehlo.compare LT, %i0, %c1 : (tensor<2x3xi32>, tensor<2x3xi32>) -> tensor<2x3xi1>
  %cmp1 = stablehlo.compare LT, %i1, %c2 : (tensor<2x3xi32>, tensor<2x3xi32>) -> tensor<2x3xi1>
  %both = stablehlo.and %cmp0, %cmp1 : tensor<2x3xi1>
  %b = stablehlo.broadcast_in_dim %both, dims = [2, 0] : (tensor<2x3xi1>) -> tensor<3x1x2xi1>
  return %b : tensor<3x1x2xi1>
}

func.func @main() {
  %x = stablehlo.constant dense<[[1, 2, 3], [4, 5, 6]]> : tensor<2x3xi32>
  %r0 = func.call @add_nonsplat_const(%x) : (tensor<2x3xi32>) -> tensor<3x1x2xi32>
  %exp0 = stablehlo.constant dense<[[[11, 24]], [[32, 45]], [[53, 66]]]> : tensor<3x1x2xi32>
  check.expect_eq %r0, %exp0 : tensor<3x1x2xi32>

  %yes = stablehlo.constant dense<true> : tensor<i1>
  %no = stablehlo.constant dense<false> : tensor<i1>
  %r1 = func.call @scalar_select_bcast(%yes, %x) : (tensor<i1>, tensor<2x3xi32>) -> tensor<3x1x2xi32>
  %exp1 = stablehlo.constant dense<[[[1, 4]], [[2, 5]], [[3, 6]]]> : tensor<3x1x2xi32>
  check.expect_eq %r1, %exp1 : tensor<3x1x2xi32>
  %r2 = func.call @scalar_select_bcast(%no, %x) : (tensor<i1>, tensor<2x3xi32>) -> tensor<3x1x2xi32>
  %exp2 = stablehlo.constant dense<[[[10, 20]], [[30, 40]], [[50, 60]]]> : tensor<3x1x2xi32>
  check.expect_eq %r2, %exp2 : tensor<3x1x2xi32>

  %p = stablehlo.constant dense<[[true, false, true], [false, true, false]]> : tensor<2x3xi1>
  %r3 = func.call @tensor_select_splat(%p, %x) : (tensor<2x3xi1>, tensor<2x3xi32>) -> tensor<3x1x2xi32>
  %exp3 = stablehlo.constant dense<[[[1, 7]], [[7, 5]], [[3, 7]]]> : tensor<3x1x2xi32>
  check.expect_eq %r3, %exp3 : tensor<3x1x2xi32>

  %r4 = func.call @sorted_dims_const(%x) : (tensor<2x3xi32>) -> tensor<1x2x3xi32>
  %exp4 = stablehlo.constant dense<[[[2, 4, 6], [8, 10, 12]]]> : tensor<1x2x3xi32>
  check.expect_eq %r4, %exp4 : tensor<1x2x3xi32>
  return
}
