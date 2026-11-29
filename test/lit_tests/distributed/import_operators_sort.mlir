// RUN: enzymexlamlir-opt --split-input-file --distributed-import-operators %s | FileCheck %s

// distributed-import-operators reads a single-operand integer stablehlo.sort
// whose comparator is one LT or GT compare of its arguments as the sort
// kind, with the sorted dimension first and batch after.

// JAX's jnp.sort of integers along the last dimension: batch before.
// CHECK-LABEL: func.func @sort_jax_form
// CHECK-SAME: (%[[X:.*]]: tensor<4x16xi32>)
// CHECK: %[[T:.*]] = stablehlo.transpose %[[X]], dims = [1, 0]
// CHECK: %[[S:.*]] = distributed.Term "sort"(%[[T]]) roles <([i, j])->([i, j]) {i=16, j=4}> :
// CHECK: %[[R:.*]] = stablehlo.transpose %[[S]], dims = [1, 0]
// CHECK: return %[[R]]
func.func @sort_jax_form(%arg0: tensor<4x16xi32>) -> tensor<4x16xi32> {
  %0 = "stablehlo.sort"(%arg0) <{dimension = 1 : i64, is_stable = true}> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %1 = stablehlo.compare LT, %arg1, %arg2, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %1 : tensor<i1>
  }) : (tensor<4x16xi32>) -> tensor<4x16xi32>
  return %0 : tensor<4x16xi32>
}

// -----

// A GT comparator with no compare type sorts descending; batch after.
// CHECK-LABEL: func.func @sort_descending_batch_after
// CHECK-SAME: (%[[X:.*]]: tensor<16x4xi32>)
// CHECK-NOT: stablehlo.transpose
// CHECK: %[[S:.*]] = distributed.Term "sort"(%[[X]]) roles <([i, j])->([i, j]) {i=16, j=4}> params {descending = true}
// CHECK: return %[[S]]
func.func @sort_descending_batch_after(%arg0: tensor<16x4xi32>) -> tensor<16x4xi32> {
  %0 = "stablehlo.sort"(%arg0) <{dimension = 0 : i64, is_stable = false}> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %1 = stablehlo.compare GT, %arg1, %arg2 : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %1 : tensor<i1>
  }) : (tensor<16x4xi32>) -> tensor<16x4xi32>
  return %0 : tensor<16x4xi32>
}

// -----

// An unsigned sort with its natural UNSIGNED compare, batch on both sides.
// CHECK-LABEL: func.func @sort_unsigned_batch_around
// CHECK: %[[T:.*]] = stablehlo.transpose %{{.*}}, dims = [1, 0, 2]
// CHECK: distributed.Term "sort"(%[[T]]) roles <([i, j, k])->([i, j, k]) {i=8, j=2, k=4}> :
func.func @sort_unsigned_batch_around(%arg0: tensor<2x8x4xui8>) -> tensor<2x8x4xui8> {
  %0 = "stablehlo.sort"(%arg0) <{dimension = 1 : i64}> ({
  ^bb0(%arg1: tensor<ui8>, %arg2: tensor<ui8>):
    %1 = stablehlo.compare LT, %arg1, %arg2, UNSIGNED : (tensor<ui8>, tensor<ui8>) -> tensor<i1>
    stablehlo.return %1 : tensor<i1>
  }) : (tensor<2x8x4xui8>) -> tensor<2x8x4xui8>
  return %0 : tensor<2x8x4xui8>
}

// -----

// A sort in a private callee, as JAX emits jnp.sort.
// CHECK-LABEL: func.func private @sort
// CHECK-NOT: stablehlo.sort
// CHECK: distributed.Term "sort"
func.func @sort_in_callee(%arg0: tensor<16xi32>) -> tensor<16xi32> {
  %0 = call @sort(%arg0) : (tensor<16xi32>) -> tensor<16xi32>
  return %0 : tensor<16xi32>
}
func.func private @sort(%arg0: tensor<16xi32>) -> tensor<16xi32> {
  %0 = "stablehlo.sort"(%arg0) <{dimension = 0 : i64, is_stable = true}> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %1 = stablehlo.compare LT, %arg1, %arg2, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %1 : tensor<i1>
  }) : (tensor<16xi32>) -> tensor<16xi32>
  return %0 : tensor<16xi32>
}
