// RUN: enzymexlamlir-opt --split-input-file --distributed-print-derivations %s 2>&1 >/dev/null | FileCheck %s

// The bitonic rules on the sort family. b1 splits a sort into two sorts of
// opposite directions and a merge, b2 a merge into a srt_swap and a smaller
// merge, b3 a merge of 2 into a srt_swap, whose digit communicates. A sort's
// digits become shardable through them; a merge whose digits stay local is
// its own base case, a local sort.

// An 8-element sort: every digit of 2 shards, through b1.
// CHECK: remark: derivations of sort roles #distributed.operator_axes<([i])->([i]) {i=8}>
// CHECK-NEXT: 0: 0:[c0=2 c1=2 c2=2] overlaps c0/c1, c0/c2, c1/c2 by b1(2 : i64)
// CHECK-NOT: {{^ +1: }}
func.func @sort_eight(%a: tensor<8xf32>) -> tensor<8xf32> {
  %0 = distributed.Term "sort"(%a) roles <([i])->([i]) {i=8}> : (tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// A merge of 4 shards through b2.
// CHECK: remark: derivations of merge_bitonic roles #distributed.operator_axes<([i])->([i]) {i=4}>
// CHECK-NEXT: 0: 0:[c0=2 c1=2] overlaps c0/c1 by b2(2 : i64)
func.func @merge_four(%a: tensor<4xf32>) -> tensor<4xf32> {
  %0 = distributed.Term "merge_bitonic"(%a) roles <([i])->([i]) {i=4}> : (tensor<4xf32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----

// A merge of 2 is a srt_swap, through b3.
// CHECK: remark: derivations of merge_bitonic roles #distributed.operator_axes<([i])->([i]) {i=2}>
// CHECK-NEXT: 0: 0:[c0=2] by b3(unit)
func.func @merge_two(%a: tensor<2xf32>) -> tensor<2xf32> {
  %0 = distributed.Term "merge_bitonic"(%a) roles <([i])->([i]) {i=2}> : (tensor<2xf32>) -> tensor<2xf32>
  return %0 : tensor<2xf32>
}

// -----

// A sort of 6 splits its top 2 off; the 3 left is sorted and merged locally.
// CHECK: remark: derivations of sort roles #distributed.operator_axes<([i])->([i]) {i=6}>
// CHECK-NEXT: 0: 0:[c0=2 L=3] by b1(2 : i64)
func.func @negative_sort_six_keeps_three_local(%a: tensor<6xf32>) -> tensor<6xf32> {
  %0 = distributed.Term "sort"(%a) roles <([i])->([i]) {i=6}> : (tensor<6xf32>) -> tensor<6xf32>
  return %0 : tensor<6xf32>
}

// -----

// A sort of an odd extent has no digit of 2 to split off: no rule applies.
// CHECK: remark: derivations of sort roles #distributed.operator_axes<([i])->([i]) {i=3}>
// CHECK-NEXT: 0: 0:[L=3] by base
func.func @negative_sort_odd(%a: tensor<3xf32>) -> tensor<3xf32> {
  %0 = distributed.Term "sort"(%a) roles <([i])->([i]) {i=3}> : (tensor<3xf32>) -> tensor<3xf32>
  return %0 : tensor<3xf32>
}
