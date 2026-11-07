// RUN: enzymexlamlir-opt --split-input-file --distributed-print-derivations %s 2>&1 >/dev/null | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --distributed-print-derivations=max-set-size=1 %s 2>&1 >/dev/null | FileCheck %s --check-prefix=ONE

// distributed-print-derivations reports each described op's propagation key
// and the strings its derivations achieve, best first, each with the step its
// witness takes. With no rules registered on these kinds, each set is just
// the base step's string: an axis the base case shards gets its own class,
// and axes sharing a tensor overlap.

// A contraction: every axis is base-shardable, and each pair shares a tensor.
// CHECK: remark: derivations of sdy.stablehlo.dot_general
// CHECK-NEXT: 0: 0:[c0=4], 1:[c1=8], 2:[c2=16] overlaps c0/c1, c0/c2, c1/c2 by base
// CHECK-NOT: {{^ +1: }}
// ONE: remark: derivations of sdy.stablehlo.dot_general
// ONE-NOT: (truncated)
// ONE-NEXT: 0: 0:[c0=4], 1:[c1=8], 2:[c2=16] overlaps c0/c1, c0/c2, c1/c2 by base
func.func @dot_general(%a: tensor<4x8xf32>, %b: tensor<8x16xf32>) -> tensor<4x16xf32> {
  %0 = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] : (tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}

// -----

// Elementwise: both axes shard, apart.
// CHECK: remark: derivations of sdy.stablehlo.add
// CHECK-NEXT: 0: 0:[c0=4], 1:[c1=8] overlaps c0/c1 by base
// CHECK-NOT: {{^ +1: }}
func.func @elementwise(%a: tensor<4x8xf32>, %b: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %0 = stablehlo.add %a, %b : tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}

// -----

// A reduce: the reduced axis shards too, and overlaps the kept one on the
// operand. The scalar init and body ops have empty strings.
// CHECK: remark: derivations of sdy.stablehlo.constant
// CHECK-NEXT: 0: [] by base
// CHECK: remark: derivations of sdy.stablehlo.reduce
// CHECK-NEXT: 0: 0:[c0=4], 1:[c1=8] overlaps c0/c1 by base
// CHECK-NOT: {{^ +1: }}
func.func @reduce_max(%a: tensor<4x8xf32>) -> tensor<4xf32> {
  %init = stablehlo.constant dense<0xFF800000> : tensor<f32>
  %0 = stablehlo.reduce(%a init: %init) applies stablehlo.maximum across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----

// An fft is a dft key, which no base case shards.
// CHECK: remark: derivations of dft
// CHECK-NEXT: 0: 0:[L=8], 1:[L=8] by base
func.func @fft(%a: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  return %0 : tensor<4x8xcomplex<f32>>
}
