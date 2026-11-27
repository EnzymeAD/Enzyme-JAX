// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-grammar-operators=sharding-types %s 2>&1 >/dev/null | FileCheck %s

// The bitonic sort family: sort, merge_bitonic and srt_swap. Dimension 0 is
// the ordered dimension, then come `flip_dimensions` flip dimensions, then
// batch. A sort's and a merge's ordered axes are local (their base case is a
// local sort) and a srt_swap's is custom-terminal (it communicates when held);
// every other axis is parallel.

// A descending sort over dimension 0, batched over dimension 1.
// CHECK: remark: grammar sort axes {{.*}} signature [local, parallel] params {descending = true}
// CHECK-NEXT: sharding types: [localize, free]
func.func @sort_batched(%a: tensor<8x4xf32>) -> tensor<8x4xf32> {
  %0 = distributed.Term "sort"(%a) roles <([i, j])->([i, j]) {i=8, j=4}> params {descending = true} : (tensor<8x4xf32>) -> tensor<8x4xf32>
  return %0 : tensor<8x4xf32>
}

// -----

// A merge with one flip dimension: the flip axis is parallel, like batch.
// CHECK: remark: grammar merge_bitonic axes {{.*}} signature [local, parallel, parallel] params {flip_dimensions = 1 : i64}
// CHECK-NEXT: sharding types: [localize, free, free]
func.func @merge_flipped(%a: tensor<8x2x4xf32>) -> tensor<8x2x4xf32> {
  %0 = distributed.Term "merge_bitonic"(%a) roles <([i, j, k])->([i, j, k]) {i=8, j=2, k=4}> params {flip_dimensions = 1} : (tensor<8x2x4xf32>) -> tensor<8x2x4xf32>
  return %0 : tensor<8x2x4xf32>
}

// -----

// A merge whose ordered dimension is one-sided, as a rule writes the key's
// output after a relayout: both its axes are local.
// CHECK: remark: grammar merge_bitonic axes {{.*}} signature [local, local]
// CHECK-NEXT: sharding types: [localize, localize]
func.func @merge_one_sided(%a: tensor<8xf32>) -> tensor<8xf32> {
  %0 = distributed.Term "merge_bitonic"(%a) roles <([i])->([j]) {i=8, j=8}> : (tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// A compare-exchange across a digit of 2, batched: the digit communicates.
// CHECK: remark: grammar srt_swap axes {{.*}} signature [custom-terminal, parallel]
// CHECK-NEXT: sharding types: [communicate, free]
func.func @srt_swap_batched(%a: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %0 = distributed.Term "srt_swap"(%a) roles <([i, j])->([i, j]) {i=2, j=4}> : (tensor<2x4xf32>) -> tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}
