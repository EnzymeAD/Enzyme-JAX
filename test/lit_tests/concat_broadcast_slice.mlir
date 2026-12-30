// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=concat_broadcast_slice" --transform-interpreter --enzyme-hlo-remove-transform --split-input-file %s | FileCheck %s

// The sliced dimension maps onto the concat dimension: merging is legal.
func.func @merge(%arg0: tensor<65xf64>) -> tensor<10x1xf64> {
  %0 = stablehlo.slice %arg0 [0:5] : (tensor<65xf64>) -> tensor<5xf64>
  %1 = stablehlo.reshape %0 : (tensor<5xf64>) -> tensor<5x1xf64>
  %2 = stablehlo.slice %arg0 [5:10] : (tensor<65xf64>) -> tensor<5xf64>
  %3 = stablehlo.reshape %2 : (tensor<5xf64>) -> tensor<5x1xf64>
  %4 = stablehlo.concatenate %1, %3, dim = 0 : (tensor<5x1xf64>, tensor<5x1xf64>) -> tensor<10x1xf64>
  return %4 : tensor<10x1xf64>
}

// CHECK-LABEL: func.func @merge
// CHECK-NEXT:    %[[SLICE:.+]] = stablehlo.slice %arg0 [0:10] : (tensor<65xf64>) -> tensor<10xf64>
// CHECK-NEXT:    %[[BCAST:.+]] = stablehlo.broadcast_in_dim %[[SLICE]], dims = [0] : (tensor<10xf64>) -> tensor<10x1xf64>
// CHECK-NEXT:    %[[CONCAT:.+]] = stablehlo.concatenate %[[BCAST]], dim = 0
// CHECK-NEXT:    return %[[CONCAT]]

// -----

// The slice happens on dim 0 while the concat is on dim 1: merging the slices
// would grow the wrong dimension, so this must be left alone.
func.func @wrong_dim(%arg0: tensor<65xf64>) -> tensor<5x3xf64> {
  %0 = stablehlo.reshape %arg0 : (tensor<65xf64>) -> tensor<65x1xf64>
  %1 = stablehlo.slice %0 [0:5, 0:1] : (tensor<65x1xf64>) -> tensor<5x1xf64>
  %2 = stablehlo.slice %0 [5:10, 0:1] : (tensor<65x1xf64>) -> tensor<5x1xf64>
  %3 = stablehlo.slice %0 [10:15, 0:1] : (tensor<65x1xf64>) -> tensor<5x1xf64>
  %4 = stablehlo.concatenate %1, %2, %3, dim = 1 : (tensor<5x1xf64>, tensor<5x1xf64>, tensor<5x1xf64>) -> tensor<5x3xf64>
  return %4 : tensor<5x3xf64>
}

// CHECK-LABEL: func.func @wrong_dim
// CHECK-NEXT:    %[[RESHAPE:.+]] = stablehlo.reshape %arg0
// CHECK-NEXT:    %[[S0:.+]] = stablehlo.slice %[[RESHAPE]] [0:5, 0:1]
// CHECK-NEXT:    %[[S1:.+]] = stablehlo.slice %[[RESHAPE]] [5:10, 0:1]
// CHECK-NEXT:    %[[S2:.+]] = stablehlo.slice %[[RESHAPE]] [10:15, 0:1]
// CHECK-NEXT:    %[[CONCAT:.+]] = stablehlo.concatenate %[[S0]], %[[S1]], %[[S2]], dim = 1
// CHECK-NEXT:    return %[[CONCAT]]

// -----

// Same, but the sliced dim maps onto the concat dim through a reshape.
func.func @merge_through_reshape(%arg0: tensor<65xf64>) -> tensor<1x10xf64> {
  %0 = stablehlo.slice %arg0 [0:5] : (tensor<65xf64>) -> tensor<5xf64>
  %1 = stablehlo.reshape %0 : (tensor<5xf64>) -> tensor<1x5xf64>
  %2 = stablehlo.slice %arg0 [5:10] : (tensor<65xf64>) -> tensor<5xf64>
  %3 = stablehlo.reshape %2 : (tensor<5xf64>) -> tensor<1x5xf64>
  %4 = stablehlo.concatenate %1, %3, dim = 1 : (tensor<1x5xf64>, tensor<1x5xf64>) -> tensor<1x10xf64>
  return %4 : tensor<1x10xf64>
}

// CHECK-LABEL: func.func @merge_through_reshape
// CHECK-NEXT:    %[[SLICE:.+]] = stablehlo.slice %arg0 [0:10] : (tensor<65xf64>) -> tensor<10xf64>
// CHECK-NEXT:    %[[BCAST:.+]] = stablehlo.broadcast_in_dim %[[SLICE]], dims = [1] : (tensor<10xf64>) -> tensor<1x10xf64>
// CHECK-NEXT:    %[[CONCAT:.+]] = stablehlo.concatenate %[[BCAST]], dim = 1
// CHECK-NEXT:    return %[[CONCAT]]

// -----

// Both operands slice dim 0 (the concat dim), but they disagree on where the
// remaining source dims land: %1 keeps them, %2 swaps them. The merged value
// can only carry one of the two layouts, so this must be left alone.
func.func @perm_mismatch(%arg0: tensor<4x5x5xf64>) -> tensor<4x5x5xf64> {
  %0 = stablehlo.broadcast_in_dim %arg0, dims = [0, 1, 2] : (tensor<4x5x5xf64>) -> tensor<4x5x5xf64>
  %1 = stablehlo.broadcast_in_dim %arg0, dims = [0, 2, 1] : (tensor<4x5x5xf64>) -> tensor<4x5x5xf64>
  %2 = stablehlo.slice %0 [0:2, 0:5, 0:5] : (tensor<4x5x5xf64>) -> tensor<2x5x5xf64>
  %3 = stablehlo.slice %1 [2:4, 0:5, 0:5] : (tensor<4x5x5xf64>) -> tensor<2x5x5xf64>
  %4 = stablehlo.concatenate %2, %3, dim = 0 : (tensor<2x5x5xf64>, tensor<2x5x5xf64>) -> tensor<4x5x5xf64>
  return %4 : tensor<4x5x5xf64>
}

// CHECK-LABEL: func.func @perm_mismatch
// CHECK-NEXT:    %[[B0:.+]] = stablehlo.broadcast_in_dim %arg0, dims = [0, 1, 2]
// CHECK-NEXT:    %[[B1:.+]] = stablehlo.broadcast_in_dim %arg0, dims = [0, 2, 1]
// CHECK-NEXT:    %[[S0:.+]] = stablehlo.slice %[[B0]] [0:2, 0:5, 0:5]
// CHECK-NEXT:    %[[S1:.+]] = stablehlo.slice %[[B1]] [2:4, 0:5, 0:5]
// CHECK-NEXT:    %[[CONCAT:.+]] = stablehlo.concatenate %[[S0]], %[[S1]], dim = 0
// CHECK-NEXT:    return %[[CONCAT]]

// -----

// Broadcast repeats the size-1 sliced dimension along the concat dimension
// (https://github.com/EnzymeAD/Enzyme-JAX/issues/4381): merging would drop the
// repeated element and produce the wrong shape (tensor<6x8x11xf32> instead of
// tensor<6x8x12xf32>).
func.func @broadcast_repeats_concat_dim(%x: tensor<6x8x16xf32>) -> tensor<6x8x12xf32> {
  %a = stablehlo.slice %x [0:6, 0:8, 2:3] : (tensor<6x8x16xf32>) -> tensor<6x8x1xf32>
  %b = stablehlo.broadcast_in_dim %a, dims = [0, 1, 2] : (tensor<6x8x1xf32>) -> tensor<6x8x2xf32>
  %c = stablehlo.slice %x [0:6, 0:8, 3:13] : (tensor<6x8x16xf32>) -> tensor<6x8x10xf32>
  %d = stablehlo.concatenate %b, %c, dim = 2 : (tensor<6x8x2xf32>, tensor<6x8x10xf32>) -> tensor<6x8x12xf32>
  return %d : tensor<6x8x12xf32>
}

// CHECK-LABEL: func.func @broadcast_repeats_concat_dim
// CHECK-NEXT:    %[[A:.+]] = stablehlo.slice %arg0 [0:6, 0:8, 2:3] : (tensor<6x8x16xf32>) -> tensor<6x8x1xf32>
// CHECK-NEXT:    %[[B:.+]] = stablehlo.broadcast_in_dim %[[A]], dims = [0, 1, 2] : (tensor<6x8x1xf32>) -> tensor<6x8x2xf32>
// CHECK-NEXT:    %[[C:.+]] = stablehlo.slice %arg0 [0:6, 0:8, 3:13] : (tensor<6x8x16xf32>) -> tensor<6x8x10xf32>
// CHECK-NEXT:    %[[D:.+]] = stablehlo.concatenate %[[B]], %[[C]], dim = 2 : (tensor<6x8x2xf32>, tensor<6x8x10xf32>) -> tensor<6x8x12xf32>
// CHECK-NEXT:    return %[[D]]

// -----

// Broadcast shrinks the size-1 sliced dimension to 0 along the concat dimension:
// merging would produce tensor<11xf32> instead of tensor<10xf32>.
func.func @broadcast_zero_concat_dim(%x: tensor<16xf32>) -> tensor<10xf32> {
  %a = stablehlo.slice %x [2:3] : (tensor<16xf32>) -> tensor<1xf32>
  %b = stablehlo.broadcast_in_dim %a, dims = [0] : (tensor<1xf32>) -> tensor<0xf32>
  %c = stablehlo.slice %x [3:13] : (tensor<16xf32>) -> tensor<10xf32>
  %d = stablehlo.concatenate %b, %c, dim = 0 : (tensor<0xf32>, tensor<10xf32>) -> tensor<10xf32>
  return %d : tensor<10xf32>
}

// CHECK-LABEL: func.func @broadcast_zero_concat_dim
// CHECK-NEXT:    %[[A:.+]] = stablehlo.slice %arg0 [2:3] : (tensor<16xf32>) -> tensor<1xf32>
// CHECK-NEXT:    %[[B:.+]] = stablehlo.broadcast_in_dim %[[A]], dims = [0] : (tensor<1xf32>) -> tensor<0xf32>
// CHECK-NEXT:    %[[C:.+]] = stablehlo.slice %arg0 [3:13] : (tensor<16xf32>) -> tensor<10xf32>
// CHECK-NEXT:    %[[D:.+]] = stablehlo.concatenate %[[B]], %[[C]], dim = 0 : (tensor<0xf32>, tensor<10xf32>) -> tensor<10xf32>
// CHECK-NEXT:    return %[[D]]

// -----

// A slice of an expanding broadcast must not compose through the broadcast onto
// an inner slice (would silently miscompile [%x[2], %x[2], %x[4..14]] into %x[2:14]).
func.func @slice_after_expanding_broadcast(%x: tensor<16xf32>) -> tensor<12xf32> {
  %s1 = stablehlo.slice %x [2:3] : (tensor<16xf32>) -> tensor<1xf32>
  %b1 = stablehlo.broadcast_in_dim %s1, dims = [0] : (tensor<1xf32>) -> tensor<5xf32>
  %s2 = stablehlo.slice %b1 [0:2] : (tensor<5xf32>) -> tensor<2xf32>
  %s3 = stablehlo.slice %x [4:14] : (tensor<16xf32>) -> tensor<10xf32>
  %cat = stablehlo.concatenate %s2, %s3, dim = 0 : (tensor<2xf32>, tensor<10xf32>) -> tensor<12xf32>
  return %cat : tensor<12xf32>
}

// CHECK-LABEL: func.func @slice_after_expanding_broadcast
// CHECK-NEXT:    %[[S1:.+]] = stablehlo.slice %arg0 [2:3] : (tensor<16xf32>) -> tensor<1xf32>
// CHECK-NEXT:    %[[B1:.+]] = stablehlo.broadcast_in_dim %[[S1]], dims = [0] : (tensor<1xf32>) -> tensor<5xf32>
// CHECK-NEXT:    %[[S2:.+]] = stablehlo.slice %[[B1]] [0:2] : (tensor<5xf32>) -> tensor<2xf32>
// CHECK-NEXT:    %[[S3:.+]] = stablehlo.slice %arg0 [4:14] : (tensor<16xf32>) -> tensor<10xf32>
// CHECK-NEXT:    %[[CAT:.+]] = stablehlo.concatenate %[[S2]], %[[S3]], dim = 0 : (tensor<2xf32>, tensor<10xf32>) -> tensor<12xf32>
// CHECK-NEXT:    return %[[CAT]]

// -----

// Two adjacent slices of an expanding broadcast stop at the broadcast rather
// than peeling through it into an out-of-bounds slice of the size-1 source.
func.func @slice_after_expanding_broadcast_arg(%x: tensor<1x4xf32>) -> tensor<7x4xf32> {
  %b = stablehlo.broadcast_in_dim %x, dims = [0, 1] : (tensor<1x4xf32>) -> tensor<10x4xf32>
  %s1 = stablehlo.slice %b [0:3, 0:4] : (tensor<10x4xf32>) -> tensor<3x4xf32>
  %s2 = stablehlo.slice %b [3:7, 0:4] : (tensor<10x4xf32>) -> tensor<4x4xf32>
  %cat = stablehlo.concatenate %s1, %s2, dim = 0 : (tensor<3x4xf32>, tensor<4x4xf32>) -> tensor<7x4xf32>
  return %cat : tensor<7x4xf32>
}

// CHECK-LABEL: func.func @slice_after_expanding_broadcast_arg
// CHECK-NEXT:    %[[B:.+]] = stablehlo.broadcast_in_dim %arg0, dims = [0, 1] : (tensor<1x4xf32>) -> tensor<10x4xf32>
// CHECK-NEXT:    %[[S:.+]] = stablehlo.slice %[[B]] [0:7, 0:4] : (tensor<10x4xf32>) -> tensor<7x4xf32>
// CHECK-NEXT:    %[[CAT:.+]] = stablehlo.concatenate %[[S]], dim = 0 : (tensor<7x4xf32>) -> tensor<7x4xf32>
// CHECK-NEXT:    return %[[CAT]]

// -----

// A broadcast repeating a non-sliced size-1 dimension is valid to merge and
// must preserve the expanded extent in the result broadcast.
func.func @nonslice_dim_expanded(%x: tensor<1x16xf32>) -> tensor<4x12xf32> {
  %a = stablehlo.slice %x [0:1, 2:4] : (tensor<1x16xf32>) -> tensor<1x2xf32>
  %b = stablehlo.broadcast_in_dim %a, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<4x2xf32>
  %c = stablehlo.slice %x [0:1, 4:14] : (tensor<1x16xf32>) -> tensor<1x10xf32>
  %d = stablehlo.broadcast_in_dim %c, dims = [0, 1] : (tensor<1x10xf32>) -> tensor<4x10xf32>
  %e = stablehlo.concatenate %b, %d, dim = 1 : (tensor<4x2xf32>, tensor<4x10xf32>) -> tensor<4x12xf32>
  return %e : tensor<4x12xf32>
}

// CHECK-LABEL: func.func @nonslice_dim_expanded
// CHECK-NEXT:    %[[S:.+]] = stablehlo.slice %arg0 [0:1, 2:14] : (tensor<1x16xf32>) -> tensor<1x12xf32>
// CHECK-NEXT:    %[[B:.+]] = stablehlo.broadcast_in_dim %[[S]], dims = [0, 1] : (tensor<1x12xf32>) -> tensor<4x12xf32>
// CHECK-NEXT:    %[[CAT:.+]] = stablehlo.concatenate %[[B]], dim = 1 : (tensor<4x12xf32>) -> tensor<4x12xf32>
// CHECK-NEXT:    return %[[CAT]]

// -----

// Repeating a size-1 slice onto a non-concat axis while the concat axis has
// size 1 is valid to merge (as in concat_broadcast.mlir).
func.func @repeat_unit_slice_off_concat_axis(%x: tensor<16xf32>) -> tensor<11x4xf32> {
  %s0 = stablehlo.slice %x [2:3] : (tensor<16xf32>) -> tensor<1xf32>
  %b0 = stablehlo.broadcast_in_dim %s0, dims = [1] : (tensor<1xf32>) -> tensor<1x4xf32>
  %s1 = stablehlo.slice %x [3:13] : (tensor<16xf32>) -> tensor<10xf32>
  %b1 = stablehlo.broadcast_in_dim %s1, dims = [0] : (tensor<10xf32>) -> tensor<10x4xf32>
  %cat = stablehlo.concatenate %b0, %b1, dim = 0 : (tensor<1x4xf32>, tensor<10x4xf32>) -> tensor<11x4xf32>
  return %cat : tensor<11x4xf32>
}

// CHECK-LABEL: func.func @repeat_unit_slice_off_concat_axis
// CHECK-NEXT:    %[[S:.+]] = stablehlo.slice %arg0 [2:13] : (tensor<16xf32>) -> tensor<11xf32>
// CHECK-NEXT:    %[[B:.+]] = stablehlo.broadcast_in_dim %[[S]], dims = [0] : (tensor<11xf32>) -> tensor<11x4xf32>
// CHECK-NEXT:    %[[CAT:.+]] = stablehlo.concatenate %[[B]], dim = 0 : (tensor<11x4xf32>) -> tensor<11x4xf32>
// CHECK-NEXT:    return %[[CAT]]

// -----

// Empty slice merged with a size-1 slice broadcast onto a non-concat axis must
// keep the expanded non-concat dimension size.
func.func @empty_slice_with_unit_off_axis(%x: tensor<10x4xf32>) -> tensor<1x4x3xf32> {
  %s0 = stablehlo.slice %x [2:2, 0:4] : (tensor<10x4xf32>) -> tensor<0x4xf32>
  %b0 = stablehlo.broadcast_in_dim %s0, dims = [0, 1] : (tensor<0x4xf32>) -> tensor<0x4x3xf32>
  %s1 = stablehlo.slice %x [2:3, 0:4] : (tensor<10x4xf32>) -> tensor<1x4xf32>
  %b1 = stablehlo.broadcast_in_dim %s1, dims = [2, 1] : (tensor<1x4xf32>) -> tensor<1x4x3xf32>
  %cat = stablehlo.concatenate %b0, %b1, dim = 0 : (tensor<0x4x3xf32>, tensor<1x4x3xf32>) -> tensor<1x4x3xf32>
  return %cat : tensor<1x4x3xf32>
}

// CHECK-LABEL: func.func @empty_slice_with_unit_off_axis
// CHECK-NEXT:    %[[S:.+]] = stablehlo.slice %arg0 [2:3, 0:4] : (tensor<10x4xf32>) -> tensor<1x4xf32>
// CHECK-NEXT:    %[[B:.+]] = stablehlo.broadcast_in_dim %[[S]], dims = [0, 1] : (tensor<1x4xf32>) -> tensor<1x4x3xf32>
// CHECK-NEXT:    %[[CAT:.+]] = stablehlo.concatenate %[[B]], dim = 0 : (tensor<1x4x3xf32>) -> tensor<1x4x3xf32>
// CHECK-NEXT:    return %[[CAT]]

// -----

// Slice on dim 0 with the same extent as concat dim 1 must still be rejected.
func.func @wrong_dim_same_size(%x: tensor<10x5xf32>) -> tensor<5x10xf32> {
  %s0 = stablehlo.slice %x [0:5, 0:5] : (tensor<10x5xf32>) -> tensor<5x5xf32>
  %s1 = stablehlo.slice %x [5:10, 0:5] : (tensor<10x5xf32>) -> tensor<5x5xf32>
  %cat = stablehlo.concatenate %s0, %s1, dim = 1 : (tensor<5x5xf32>, tensor<5x5xf32>) -> tensor<5x10xf32>
  return %cat : tensor<5x10xf32>
}

// CHECK-LABEL: func.func @wrong_dim_same_size
// CHECK-NEXT:    %[[S0:.+]] = stablehlo.slice %arg0 [0:5, 0:5]
// CHECK-NEXT:    %[[S1:.+]] = stablehlo.slice %arg0 [5:10, 0:5]
// CHECK-NEXT:    %[[CAT:.+]] = stablehlo.concatenate %[[S0]], %[[S1]], dim = 1
// CHECK-NEXT:    return %[[CAT]]

// -----

// Dynamic-shaped broadcast input must not be peeled into an invalid slice.
func.func @dynamic_broadcast_input(%x: tensor<10x?xf32>) -> tensor<7x4xf32> {
  %b = stablehlo.broadcast_in_dim %x, dims = [0, 1] : (tensor<10x?xf32>) -> tensor<10x4xf32>
  %s1 = stablehlo.slice %b [0:3, 0:4] : (tensor<10x4xf32>) -> tensor<3x4xf32>
  %s2 = stablehlo.slice %b [3:7, 0:4] : (tensor<10x4xf32>) -> tensor<4x4xf32>
  %c = stablehlo.concatenate %s1, %s2, dim = 0 : (tensor<3x4xf32>, tensor<4x4xf32>) -> tensor<7x4xf32>
  return %c : tensor<7x4xf32>
}

// CHECK-LABEL: func.func @dynamic_broadcast_input
// CHECK-NEXT:    %[[B:.+]] = stablehlo.broadcast_in_dim %arg0, dims = [0, 1] : (tensor<10x?xf32>) -> tensor<10x4xf32>
// CHECK-NEXT:    %[[S:.+]] = stablehlo.slice %[[B]] [0:7, 0:4] : (tensor<10x4xf32>) -> tensor<7x4xf32>
// CHECK-NEXT:    %[[C:.+]] = stablehlo.concatenate %[[S]], dim = 0 : (tensor<7x4xf32>) -> tensor<7x4xf32>
// CHECK-NEXT:    return %[[C]]

// -----

// Strided slice [0:2:2] has size 1, repeated to size 2 == limit - start; must
// not be treated as stride-1 [0:2].
func.func @strided_slice_repeated_concat_dim(%x: tensor<10xf32>) -> tensor<10xf32> {
  %a = stablehlo.slice %x [0:2:2] : (tensor<10xf32>) -> tensor<1xf32>
  %b = stablehlo.broadcast_in_dim %a, dims = [0] : (tensor<1xf32>) -> tensor<2xf32>
  %c = stablehlo.slice %x [2:10] : (tensor<10xf32>) -> tensor<8xf32>
  %d = stablehlo.concatenate %b, %c, dim = 0 : (tensor<2xf32>, tensor<8xf32>) -> tensor<10xf32>
  return %d : tensor<10xf32>
}

// CHECK-LABEL: func.func @strided_slice_repeated_concat_dim
// CHECK-NEXT:    %[[A:.+]] = stablehlo.slice %arg0 [0:2:2] : (tensor<10xf32>) -> tensor<1xf32>
// CHECK-NEXT:    %[[B:.+]] = stablehlo.broadcast_in_dim %[[A]], dims = [0] : (tensor<1xf32>) -> tensor<2xf32>
// CHECK-NEXT:    %[[C:.+]] = stablehlo.slice %arg0 [2:10] : (tensor<10xf32>) -> tensor<8xf32>
// CHECK-NEXT:    %[[D:.+]] = stablehlo.concatenate %[[B]], %[[C]], dim = 0 : (tensor<2xf32>, tensor<8xf32>) -> tensor<10xf32>
// CHECK-NEXT:    return %[[D]]

// -----

// Stride-1 slices of a strided slice stop peeling at the strided slice and merge.
func.func @slice_of_strided_slice(%x: tensor<10xf32>) -> tensor<5xf32> {
  %s0 = stablehlo.slice %x [0:10:2] : (tensor<10xf32>) -> tensor<5xf32>
  %a = stablehlo.slice %s0 [0:2] : (tensor<5xf32>) -> tensor<2xf32>
  %b = stablehlo.slice %s0 [2:5] : (tensor<5xf32>) -> tensor<3xf32>
  %c = stablehlo.concatenate %a, %b, dim = 0 : (tensor<2xf32>, tensor<3xf32>) -> tensor<5xf32>
  return %c : tensor<5xf32>
}

// CHECK-LABEL: func.func @slice_of_strided_slice
// CHECK-NEXT:    %[[S0:.+]] = stablehlo.slice %arg0 [0:10:2] : (tensor<10xf32>) -> tensor<5xf32>
// CHECK-NEXT:    %[[C:.+]] = stablehlo.concatenate %[[S0]], dim = 0 : (tensor<5xf32>) -> tensor<5xf32>
// CHECK-NEXT:    return %[[C]]

// -----

// Unsqueeze reshapes over inputs that already have a unit dimension merge cleanly.
func.func @merge_through_reshape_with_unit_dim(%x: tensor<1x16xf32>) -> tensor<1x1x10xf32> {
  %a = stablehlo.slice %x [0:1, 0:4] : (tensor<1x16xf32>) -> tensor<1x4xf32>
  %ra = stablehlo.reshape %a : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
  %b = stablehlo.slice %x [0:1, 4:10] : (tensor<1x16xf32>) -> tensor<1x6xf32>
  %rb = stablehlo.reshape %b : (tensor<1x6xf32>) -> tensor<1x1x6xf32>
  %c = stablehlo.concatenate %ra, %rb, dim = 2 : (tensor<1x1x4xf32>, tensor<1x1x6xf32>) -> tensor<1x1x10xf32>
  return %c : tensor<1x1x10xf32>
}

// CHECK-LABEL: func.func @merge_through_reshape_with_unit_dim
// CHECK-NEXT:    %[[S:.+]] = stablehlo.slice %arg0 [0:1, 0:10] : (tensor<1x16xf32>) -> tensor<1x10xf32>
// CHECK-NEXT:    %[[B:.+]] = stablehlo.broadcast_in_dim %[[S]], dims = [0, 2] : (tensor<1x10xf32>) -> tensor<1x1x10xf32>
// CHECK-NEXT:    %[[C:.+]] = stablehlo.concatenate %[[B]], dim = 2 : (tensor<1x1x10xf32>) -> tensor<1x1x10xf32>
// CHECK-NEXT:    return %[[C]]

// -----

// Merging a run that covers the full source emits one broadcast with no
// intermediate slice or no-op full slice.
func.func @merge_three_full(%x: tensor<10xf32>) -> tensor<10x4xf32> {
  %s0 = stablehlo.slice %x [0:3] : (tensor<10xf32>) -> tensor<3xf32>
  %b0 = stablehlo.broadcast_in_dim %s0, dims = [0] : (tensor<3xf32>) -> tensor<3x4xf32>
  %s1 = stablehlo.slice %x [3:7] : (tensor<10xf32>) -> tensor<4xf32>
  %b1 = stablehlo.broadcast_in_dim %s1, dims = [0] : (tensor<4xf32>) -> tensor<4x4xf32>
  %s2 = stablehlo.slice %x [7:10] : (tensor<10xf32>) -> tensor<3xf32>
  %b2 = stablehlo.broadcast_in_dim %s2, dims = [0] : (tensor<3xf32>) -> tensor<3x4xf32>
  %c = stablehlo.concatenate %b0, %b1, %b2, dim = 0 : (tensor<3x4xf32>, tensor<4x4xf32>, tensor<3x4xf32>) -> tensor<10x4xf32>
  return %c : tensor<10x4xf32>
}

// CHECK-LABEL: func.func @merge_three_full
// CHECK-NEXT:    %[[B:.+]] = stablehlo.broadcast_in_dim %arg0, dims = [0] : (tensor<10xf32>) -> tensor<10x4xf32>
// CHECK-NEXT:    %[[C:.+]] = stablehlo.concatenate %[[B]], dim = 0 : (tensor<10x4xf32>) -> tensor<10x4xf32>
// CHECK-NEXT:    return %[[C]]
