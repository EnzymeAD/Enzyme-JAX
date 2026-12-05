// RUN: enzymexlamlir-opt --split-input-file "--distributed-print-derivations=choices=1 decimation-threshold=0" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=LEVELS
// RUN: enzymexlamlir-opt --split-input-file "--distributed-print-derivations=choices=1 decimation-threshold=10" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=T10
// RUN: enzymexlamlir-opt --split-input-file "--distributed-print-derivations=choices=1 decimation-threshold=3" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=T3
// RUN: enzymexlamlir-opt --split-input-file --pass-pipeline='builtin.module(distributed-print-derivations{choices=1 decimation-threshold=0},distributed-print-derivations{choices=1 decimation-threshold=10})' %s 2>&1 >/dev/null | FileCheck %s --check-prefix=ORDINALS
// RUN: enzymexlamlir-opt --split-input-file --pass-pipeline='builtin.module(distributed-print-derivations{decimation-threshold=0},distributed-print-derivations{decimation-threshold=100})' %s 2>&1 >/dev/null | FileCheck %s --check-prefix=UNDER
// RUN: enzymexlamlir-opt --split-input-file "--distributed-print-derivations=statistics=2 decimation-threshold=10" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=TREE

// Rules list their choices in decimation levels: a choice of level 0 is kept
// at every stride, any other level is the largest stride it is kept at. The
// grid rules cut at prime digits counted from the dimension's major end, a
// cut a digits down having the largest power of two dividing a as its level.
//
// A key with more choices than decimation-threshold roots a tree derived at
// the finest stride keeping at most that many at the key; every key below it
// is derived at the same stride.

// A 16x16 dft (4 digits a side): a block choice cuts each dimension at its
// top. A dimension left whole (top 1 or 16) is level 0, so a choice of whole
// dimensions is level 0, and otherwise the choice takes its smallest nonzero
// dimension level.
// LEVELS-LABEL: remark: derivations of dft
// LEVELS-DAG: choice block:{{[0-9]+}} level 0 array<i64: 1, 16>
// LEVELS-DAG: choice block:{{[0-9]+}} level 0 array<i64: 16, 1>
// LEVELS-DAG: choice block:{{[0-9]+}} level 1 array<i64: 2, 16>
// LEVELS-DAG: choice block:{{[0-9]+}} level 2 array<i64: 4, 16>
// LEVELS-DAG: choice block:{{[0-9]+}} level 1 array<i64: 8, 1>
// LEVELS-DAG: choice block:{{[0-9]+}} level 2 array<i64: 4, 4>
// LEVELS-DAG: choice block:{{[0-9]+}} level 1 array<i64: 4, 8>
//
// At stride 2 the dimensions are cut at tops 1, 4 and 16 only: 3 x 3 splits
// less the two that leave a block empty. At stride 4 only the whole-dimension
// choices are left.
// T10: remark: derivations of dft {{.*}} (stride 2: 7 of 23 choices)
// T3: remark: derivations of dft {{.*}} (stride 4: 2 of 23 choices)
// T3-DAG: choice block:{{[0-9]+}} level 0 array<i64: 1, 16>
// T3-DAG: choice block:{{[0-9]+}} level 0 array<i64: 16, 1>
//
// A kept choice keeps its undecimated ordinal: the second pass lists the
// seven kept choices under the ordinals the first gave them.
// ORDINALS: remark: derivations of dft
// ORDINALS-NOT: (stride
// ORDINALS-DAG: choice block:[[O14:[0-9]+]] level 2 array<i64: 1, 4>
// ORDINALS-DAG: choice block:[[O116:[0-9]+]] level 0 array<i64: 1, 16>
// ORDINALS-DAG: choice block:[[O41:[0-9]+]] level 2 array<i64: 4, 1>
// ORDINALS-DAG: choice block:[[O44:[0-9]+]] level 2 array<i64: 4, 4>
// ORDINALS-DAG: choice block:[[O416:[0-9]+]] level 2 array<i64: 4, 16>
// ORDINALS-DAG: choice block:[[O161:[0-9]+]] level 0 array<i64: 16, 1>
// ORDINALS-DAG: choice block:[[O164:[0-9]+]] level 2 array<i64: 16, 4>
// ORDINALS: remark: derivations of dft {{.*}} (stride 2: 7 of 23 choices)
// ORDINALS-DAG: choice block:[[O14]] level 2 array<i64: 1, 4>
// ORDINALS-DAG: choice block:[[O116]] level 0 array<i64: 1, 16>
// ORDINALS-DAG: choice block:[[O41]] level 2 array<i64: 4, 1>
// ORDINALS-DAG: choice block:[[O44]] level 2 array<i64: 4, 4>
// ORDINALS-DAG: choice block:[[O416]] level 2 array<i64: 4, 16>
// ORDINALS-DAG: choice block:[[O161]] level 0 array<i64: 16, 1>
// ORDINALS-DAG: choice block:[[O164]] level 2 array<i64: 16, 4>
//
// Under the threshold the key isn't decimated: the second pass finds the
// first pass's set.
// UNDER: remark: derivations of dft
// UNDER-NOT: (stride
// UNDER: remark: derivations of dft {{.*}} (complex<f32>) (cached)
//
// Every key below the root is derived at the root's stride: its axes are of
// 4 and 16 points, never of 2 or 8, which only stride 1 cuts.
// TREE-LABEL: remark: derivation statistics:
// TREE-NOT: ={{2|8}}{{[,}]}}
// TREE: dft roles {{.*}} {i=4, j=4, k=4, l=4}> {{.*}} at stride 2:
// TREE-NOT: ={{2|8}}{{[,}]}}
// TREE: dft roles {{.*}} {i=16, j=16, k=16, l=16}> {{.*}} at stride 2:
func.func @dft_block_levels(%a: tensor<16x16xcomplex<f32>>) -> tensor<16x16xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [16, 16] : (tensor<16x16xcomplex<f32>>) -> tensor<16x16xcomplex<f32>>
  return %0 : tensor<16x16xcomplex<f32>>
}

// -----

// A stencil of 32 steps (5 digits): tblock's blocks of 16 steps and of 1 step
// are its ends, level 0; the blocks between are cut at their own digit count.
// LEVELS-LABEL: remark: derivations of stencil
// LEVELS-DAG: choice tblock:0 level 0 16 : i64
// LEVELS-DAG: choice tblock:1 level 1 8 : i64
// LEVELS-DAG: choice tblock:2 level 2 4 : i64
// LEVELS-DAG: choice tblock:3 level 1 2 : i64
// LEVELS-DAG: choice tblock:4 level 0 1 : i64
//
// At stride 2 the blocks of 16, 4 and 1 steps are kept, with their ordinals.
// T3: remark: derivations of stencil {{.*}} (stride 2: 3 of 5 choices)
// T3-NEXT: 0:
// T3: choice tblock:0 level 0 16 : i64
// T3-NEXT: choice tblock:2 level 2 4 : i64
// T3-NEXT: choice tblock:4 level 0 1 : i64
// T10: remark: derivations of stencil
// T10-NOT: (stride
func.func @stencil_tblock_levels(%a: tensor<8x8xf32>, %k: tensor<3x3xf32>) -> tensor<8x8xf32> {
  %0 = distributed.Term "stencil"(%a, %k) roles <([i, j], [k, l])->([i, j]) {i=8, j=8, k=3, l=3}> params {radius = 1, steps = 32} : (tensor<8x8xf32>, tensor<3x3xf32>) -> tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----

// An add scan of 64 (6 digits): block's cuts one digit from either end (tops
// 2 and 32) are level 0, so every scan key keeps a choice at every stride.
// LEVELS-LABEL: remark: derivations of scan
// LEVELS-DAG: choice block:{{[0-9]+}} level 0 2 : i64
// LEVELS-DAG: choice block:{{[0-9]+}} level 2 4 : i64
// LEVELS-DAG: choice block:{{[0-9]+}} level 1 8 : i64
// LEVELS-DAG: choice block:{{[0-9]+}} level 4 16 : i64
// LEVELS-DAG: choice block:{{[0-9]+}} level 0 32 : i64
//
// Stride 2 still keeps 4 choices, so threshold 3 takes stride 4: the ends
// and the cut at 4 digits.
// T3: remark: derivations of scan {{.*}} (stride 4: 3 of 5 choices)
// T3-DAG: choice block:{{[0-9]+}} level 0 2 : i64
// T3-DAG: choice block:{{[0-9]+}} level 4 16 : i64
// T3-DAG: choice block:{{[0-9]+}} level 0 32 : i64
func.func @scan_block_levels(%a: tensor<64xf32>) -> tensor<64xf32> {
  %0 = distributed.Term "scan"(%a) roles <([i])->([i]) {i=64}> params {monoid = "add"} : (tensor<64xf32>) -> tensor<64xf32>
  return %0 : tensor<64xf32>
}

// -----

// The sort rules declare no levels: every choice is level 0.
// LEVELS-LABEL: remark: derivations of sort
// LEVELS: choice b1:0 level 0
// LEVELS-NOT: level {{[1-9]}}
//
// Without levels a key is the same at every stride, so it is never
// decimated, whatever the threshold.
// T3: remark: derivations of sort
// T3-NOT: (stride
func.func @sort_no_levels(%a: tensor<16xf32>) -> tensor<16xf32> {
  %0 = distributed.Term "sort"(%a) roles <([i])->([i]) {i=16}> : (tensor<16xf32>) -> tensor<16xf32>
  return %0 : tensor<16xf32>
}
