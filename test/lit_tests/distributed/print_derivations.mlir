// RUN: enzymexlamlir-opt --split-input-file --distributed-print-derivations %s 2>&1 >/dev/null | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --distributed-print-derivations=max-set-size=1 %s 2>&1 >/dev/null | FileCheck %s --check-prefix=ONE
// RUN: enzymexlamlir-opt --split-input-file --pass-pipeline='builtin.module(distributed-print-derivations,distributed-print-derivations)' %s 2>&1 >/dev/null | FileCheck %s --check-prefix=TWICE
// RUN: enzymexlamlir-opt --split-input-file --pass-pipeline='builtin.module(distributed-print-derivations,distributed-print-derivations{max-set-size=1})' %s 2>&1 >/dev/null | FileCheck %s --check-prefix=MIXED
// RUN: enzymexlamlir-opt --split-input-file --distributed-print-derivations --distributed-check-dominance %s 2>&1 >/dev/null | FileCheck %s

// distributed-print-derivations reports each described op's propagation key
// and the strings its derivations achieve, best first, each with the step its
// witness takes. The Shardy-described kinds have no rules, so each of their
// sets is just the base step's string: an axis the base case shards gets its
// own class, and every pair of axes overlaps. A dft derives through the
// block rule. With --distributed-check-dominance every dominance answer the
// strings' structure settles is checked against the meet, and the sets are
// the same.

// A contraction: every axis is base-shardable, and each pair shares a tensor.
// CHECK: remark: derivations of sdy.stablehlo.dot_general
// CHECK-NEXT: 0: 0:[c0=4], 1:[c1=8], 2:[c2=16] overlaps c0/c1, c0/c2, c1/c2 by base
// CHECK-NOT: {{^ +1: }}
// ONE: remark: derivations of sdy.stablehlo.dot_general
// ONE-NOT: (truncated)
// ONE-NEXT: 0: 0:[c0=4], 1:[c1=8], 2:[c2=16] overlaps c0/c1, c0/c2, c1/c2 by base
// A second pass in the same context finds the first pass's set. Only the
// second pass's remark carries (cached), so the sequence is unambiguous.
// TWICE: remark: derivations of sdy.stablehlo.dot_general
// TWICE-NOT: (cached)
// TWICE: remark: derivations of sdy.stablehlo.dot_general {{.*}} (cached)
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

// An 8-point fft is a dft key, whose base case shards nothing. Its block
// splits 4·2 and 2·4 each free the bottom of one side whole and two digits
// of 2 on the other; neither dominates, and both dominate the base. With
// max-set-size=1 the better-ranked one stays, and the set is truncated.
// CHECK: remark: derivations of dft roles #distributed.operator_axes<([i])->([j]) {i=8, j=8}>
// CHECK-NEXT: 0: 0:[L=2 c0=2 c1=2], 1:[L=2 c2=4] overlaps c0/c1 by block(array<i64: 4>)
// CHECK-NEXT: 1: 0:[L=2 c0=4], 1:[L=2 c1=2 c2=2] overlaps c1/c2 by block(array<i64: 2>)
// CHECK-NOT: {{^ +2: }}
// ONE: warning: derivation dropped 1 strings over max-set-size 1 at 1 keys, first at the set of dft
// ONE: remark: derivations of dft {{.*}} (truncated)
// ONE-NEXT: 0: 0:[L=2 c0=2 c1=2], 1:[L=2 c2=4] overlaps c0/c1 by block(array<i64: 4>)
// ONE-NOT: {{^ +1: }}
// A pass at a non-default size derives in its own engine. After a default-size
// pass has derived this key, the size-1 pass still derives its set afresh and
// truncates it. Matching (truncated) straight after the key rules out a
// (cached) marker.
// MIXED: remark: derivations of dft {{.*}}(complex<f32>) (truncated)
func.func @fft(%a: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  return %0 : tensor<4x8xcomplex<f32>>
}

// -----

// A 16-point fft, whose sets have more splits to prune: 16 as 2·8, 4·4 and
// 8·2, with 8 split again inside. Each of the three strings factors the
// sharded 16 differently, so none dominates another.
// CHECK: remark: derivations of dft roles #distributed.operator_axes<([i])->([j]) {i=16, j=16}>
// CHECK-NEXT: 0: 0:[L=2 c0=4 c1=2], 1:[L=2 c2=8] overlaps c0/c1 by block(array<i64: 8>)
// CHECK-NEXT: 1: 0:[L=2 c0=8], 1:[L=2 c1=4 c2=2] overlaps c1/c2 by block(array<i64: 2>)
// CHECK-NEXT: 2: 0:[L=2 c0=2 c1=4], 1:[L=2 c2=2 c3=4] overlaps c0/c1, c2/c3 by block(array<i64: 4>)
// CHECK-NOT: {{^ +3: }}
// A request gives one warning that counts every string its keys dropped.
// ONE: warning: derivation dropped 3 strings over max-set-size 1 at 2 keys, first at
// ONE-NOT: warning: derivation dropped
// ONE: remark: derivations of dft roles {{.*}}{i=16, j=16}>
func.func @fft_16(%a: tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [16] : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
  return %0 : tensor<16xcomplex<f32>>
}

// -----

// A 4x4 2-D fft. Separating whole dimensions frees the input of the dimension
// transformed second and the output of the one transformed first, each whole;
// splitting one dimension 2·2 inside frees the other dimension whole on both
// sides. Vector-radix (2·2 on both) is dominated by the inside splits.
// CHECK: remark: derivations of dft roles #distributed.operator_axes<([i, j])->([k, l]) {i=4, j=4, k=4, l=4}>
// CHECK-NEXT: 0: 0:[L=2 c0=2], 1:[c1=4], 2:[L=2 c2=2], 3:[c3=4] overlaps c0/c1, c2/c3 by block(array<i64: 2, 1>)
// CHECK-NEXT: 1: 0:[L=2 c0=2], 1:[c1=4], 2:[c2=4], 3:[L=2 c3=2] overlaps c0/c1, c2/c3 by block(array<i64: 4, 1>)
// CHECK-NEXT: 2: 0:[c0=4], 1:[L=2 c1=2], 2:[L=2 c2=2], 3:[c3=4] overlaps c0/c1, c2/c3 by block(array<i64: 1, 4>)
// CHECK-NEXT: 3: 0:[c0=4], 1:[L=2 c1=2], 2:[c2=4], 3:[L=2 c3=2] overlaps c0/c1, c2/c3 by block(array<i64: 1, 2>)
// CHECK-NOT: {{^ +4: }}
func.func @fft_2d(%a: tensor<4x4xcomplex<f32>>) -> tensor<4x4xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [4, 4] : (tensor<4x4xcomplex<f32>>) -> tensor<4x4xcomplex<f32>>
  return %0 : tensor<4x4xcomplex<f32>>
}

// -----

// Two ffts of equal key in one function: the second finds the first's set
// already derived. Only the repeat is marked.
// CHECK: remark: derivations of dft
// CHECK-NOT: (cached)
// CHECK: remark: derivations of dft {{.*}} (cached)
func.func @fft_repeated_key(%a: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  %1 = stablehlo.fft %0, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  return %1 : tensor<4x8xcomplex<f32>>
}

// -----

// Only the first request that drops strings warns: the 2-D fft's set is
// truncated too, without a warning of its own.
// ONE: remark: derivations of dft roles {{.*}}{i=32, j=32}>
// ONE-NOT: warning: derivation dropped
// ONE: remark: derivations of dft roles {{.*}}{i=4, j=4, k=4, l=4}> {{.*}}(truncated)
func.func @fft_drops_warn_once(%a: tensor<32xcomplex<f32>>, %b: tensor<4x4xcomplex<f32>>) -> (tensor<32xcomplex<f32>>, tensor<4x4xcomplex<f32>>) {
  %0 = stablehlo.fft %a, type = FFT, length = [32] : (tensor<32xcomplex<f32>>) -> tensor<32xcomplex<f32>>
  %1 = stablehlo.fft %b, type = FFT, length = [4, 4] : (tensor<4x4xcomplex<f32>>) -> tensor<4x4xcomplex<f32>>
  return %0, %1 : tensor<32xcomplex<f32>>, tensor<4x4xcomplex<f32>>
}
