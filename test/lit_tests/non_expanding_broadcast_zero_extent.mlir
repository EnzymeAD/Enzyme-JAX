// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=broadcast_in_dim_op_canon<16>;transpose_like_broadcast_slice;transpose_like_broadcast_dynamic_slice;transpose_like_broadcast_concat" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s

// Zero-extent broadcasts have 0 elements on both sides even when they expand
// a mapped unit dimension or insert a non-unit dimension. They must not be
// treated as non-expanding reshapes, transposes, or transpose-like views.

// Expanding a mapped unit dimension (1 -> 3) in a zero-extent broadcast is not
// a transpose.
func.func @zero_bcast_expanding_transpose(%arg0: tensor<1x0xi32>) -> tensor<0x3xi32> {
  %0 = stablehlo.broadcast_in_dim %arg0, dims = [1, 0] : (tensor<1x0xi32>) -> tensor<0x3xi32>
  return %0 : tensor<0x3xi32>
}

// CHECK-LABEL: func.func @zero_bcast_expanding_transpose(%arg0: tensor<1x0xi32>) -> tensor<0x3xi32> {
// CHECK-NEXT:    %0 = stablehlo.broadcast_in_dim %arg0, dims = [1, 0] : (tensor<1x0xi32>) -> tensor<0x3xi32>
// CHECK-NEXT:    return %0 : tensor<0x3xi32>
// CHECK-NEXT:  }

// A genuinely non-expanding zero-extent broadcast still folds to transpose.
func.func @zero_bcast_valid_transpose(%arg0: tensor<1x0xi32>) -> tensor<0x1xi32> {
  %0 = stablehlo.broadcast_in_dim %arg0, dims = [1, 0] : (tensor<1x0xi32>) -> tensor<0x1xi32>
  return %0 : tensor<0x1xi32>
}

// CHECK-LABEL: func.func @zero_bcast_valid_transpose(%arg0: tensor<1x0xi32>) -> tensor<0x1xi32> {
// CHECK-NEXT:    %0 = stablehlo.transpose %arg0, dims = [1, 0] : (tensor<1x0xi32>) -> tensor<0x1xi32>
// CHECK-NEXT:    return %0 : tensor<0x1xi32>
// CHECK-NEXT:  }

// A genuinely non-expanding zero-extent broadcast with iota dims still folds to reshape.
func.func @zero_bcast_valid_reshape(%arg0: tensor<0xi32>) -> tensor<0x1xi32> {
  %0 = stablehlo.broadcast_in_dim %arg0, dims = [0] : (tensor<0xi32>) -> tensor<0x1xi32>
  return %0 : tensor<0x1xi32>
}

// CHECK-LABEL: func.func @zero_bcast_valid_reshape(%arg0: tensor<0xi32>) -> tensor<0x1xi32> {
// CHECK-NEXT:    %0 = stablehlo.reshape %arg0 : (tensor<0xi32>) -> tensor<0x1xi32>
// CHECK-NEXT:    return %0 : tensor<0x1xi32>
// CHECK-NEXT:  }

// Mapped expansion (1 -> 3) and unmapped expansion (2) on a zero-extent slice
// must not be treated as transpose-like.
func.func @zero_bcast_slice_expanding_mapped(%arg0: tensor<4x0xi32>) -> tensor<2x0x3xi32> {
  %0 = stablehlo.slice %arg0 [1:2, 0:0] : (tensor<4x0xi32>) -> tensor<1x0xi32>
  %1 = stablehlo.broadcast_in_dim %0, dims = [2, 1] : (tensor<1x0xi32>) -> tensor<2x0x3xi32>
  return %1 : tensor<2x0x3xi32>
}

// CHECK-LABEL: func.func @zero_bcast_slice_expanding_mapped(%arg0: tensor<4x0xi32>) -> tensor<2x0x3xi32> {
// CHECK-NEXT:    %0 = stablehlo.slice %arg0 [1:2, 0:0] : (tensor<4x0xi32>) -> tensor<1x0xi32>
// CHECK-NEXT:    %1 = stablehlo.broadcast_in_dim %0, dims = [2, 1] : (tensor<1x0xi32>) -> tensor<2x0x3xi32>
// CHECK-NEXT:    return %1 : tensor<2x0x3xi32>
// CHECK-NEXT:  }

// Inserting an unmapped non-unit dimension (size 2) on a zero-extent slice is
// not transpose-like.
func.func @zero_bcast_slice_expanding_unmapped(%arg0: tensor<4xi32>) -> tensor<2x0xi32> {
  %0 = stablehlo.slice %arg0 [0:0] : (tensor<4xi32>) -> tensor<0xi32>
  %1 = stablehlo.broadcast_in_dim %0, dims = [1] : (tensor<0xi32>) -> tensor<2x0xi32>
  return %1 : tensor<2x0xi32>
}

// CHECK-LABEL: func.func @zero_bcast_slice_expanding_unmapped(%arg0: tensor<4xi32>) -> tensor<2x0xi32> {
// CHECK-NEXT:    %0 = stablehlo.slice %arg0 [0:0] : (tensor<4xi32>) -> tensor<0xi32>
// CHECK-NEXT:    %1 = stablehlo.broadcast_in_dim %0, dims = [1] : (tensor<0xi32>) -> tensor<2x0xi32>
// CHECK-NEXT:    return %1 : tensor<2x0xi32>
// CHECK-NEXT:  }

// Inserting an unmapped zero-extent dimension (size 0 != 1) is not a unit-dim
// insertion.
func.func @zero_bcast_slice_unmapped_zero(%arg0: tensor<4xi32>) -> tensor<0x0xi32> {
  %0 = stablehlo.slice %arg0 [0:0] : (tensor<4xi32>) -> tensor<0xi32>
  %1 = stablehlo.broadcast_in_dim %0, dims = [1] : (tensor<0xi32>) -> tensor<0x0xi32>
  return %1 : tensor<0x0xi32>
}

// CHECK-LABEL: func.func @zero_bcast_slice_unmapped_zero(%arg0: tensor<4xi32>) -> tensor<0x0xi32> {
// CHECK-NEXT:    %0 = stablehlo.slice %arg0 [0:0] : (tensor<4xi32>) -> tensor<0xi32>
// CHECK-NEXT:    %1 = stablehlo.broadcast_in_dim %0, dims = [1] : (tensor<0xi32>) -> tensor<0x0xi32>
// CHECK-NEXT:    return %1 : tensor<0x0xi32>
// CHECK-NEXT:  }

// Inserting only a unit dimension on a zero-extent slice still pushes up.
func.func @zero_bcast_slice_valid(%arg0: tensor<4xi32>) -> tensor<1x0xi32> {
  %0 = stablehlo.slice %arg0 [0:0] : (tensor<4xi32>) -> tensor<0xi32>
  %1 = stablehlo.broadcast_in_dim %0, dims = [1] : (tensor<0xi32>) -> tensor<1x0xi32>
  return %1 : tensor<1x0xi32>
}

// CHECK-LABEL: func.func @zero_bcast_slice_valid(%arg0: tensor<4xi32>) -> tensor<1x0xi32> {
// CHECK-NEXT:    %0 = stablehlo.broadcast_in_dim %arg0, dims = [1] : (tensor<4xi32>) -> tensor<1x4xi32>
// CHECK-NEXT:    %1 = stablehlo.slice %0 [0:1, 0:0] : (tensor<1x4xi32>) -> tensor<1x0xi32>
// CHECK-NEXT:    return %1 : tensor<1x0xi32>
// CHECK-NEXT:  }

// Same check for dynamic_slice under an expanding zero-extent broadcast.
func.func @zero_bcast_dynamic_slice_expanding(%arg0: tensor<4x0xi32>, %i: tensor<i32>, %j: tensor<i32>) -> tensor<2x0x3xi32> {
  %0 = stablehlo.dynamic_slice %arg0, %i, %j, sizes = [1, 0] : (tensor<4x0xi32>, tensor<i32>, tensor<i32>) -> tensor<1x0xi32>
  %1 = stablehlo.broadcast_in_dim %0, dims = [2, 1] : (tensor<1x0xi32>) -> tensor<2x0x3xi32>
  return %1 : tensor<2x0x3xi32>
}

// CHECK-LABEL: func.func @zero_bcast_dynamic_slice_expanding(%arg0: tensor<4x0xi32>, %arg1: tensor<i32>, %arg2: tensor<i32>) -> tensor<2x0x3xi32> {
// CHECK-NEXT:    %0 = stablehlo.dynamic_slice %arg0, %arg1, %arg2, sizes = [1, 0] : (tensor<4x0xi32>, tensor<i32>, tensor<i32>) -> tensor<1x0xi32>
// CHECK-NEXT:    %1 = stablehlo.broadcast_in_dim %0, dims = [2, 1] : (tensor<1x0xi32>) -> tensor<2x0x3xi32>
// CHECK-NEXT:    return %1 : tensor<2x0x3xi32>
// CHECK-NEXT:  }

// Same check for concatenate under an expanding zero-extent broadcast.
func.func @zero_bcast_concat_expanding(%arg0: tensor<0x1xi32>, %arg1: tensor<0x1xi32>) -> tensor<2x3x0xi32> {
  %0 = stablehlo.concatenate %arg0, %arg1, dim = 0 : (tensor<0x1xi32>, tensor<0x1xi32>) -> tensor<0x1xi32>
  %1 = stablehlo.broadcast_in_dim %0, dims = [2, 1] : (tensor<0x1xi32>) -> tensor<2x3x0xi32>
  return %1 : tensor<2x3x0xi32>
}

// CHECK-LABEL: func.func @zero_bcast_concat_expanding(%arg0: tensor<0x1xi32>, %arg1: tensor<0x1xi32>) -> tensor<2x3x0xi32> {
// CHECK-NEXT:    %0 = stablehlo.concatenate %arg0, %arg1, dim = 0 : (tensor<0x1xi32>, tensor<0x1xi32>) -> tensor<0x1xi32>
// CHECK-NEXT:    %1 = stablehlo.broadcast_in_dim %0, dims = [2, 1] : (tensor<0x1xi32>) -> tensor<2x3x0xi32>
// CHECK-NEXT:    return %1 : tensor<2x3x0xi32>
// CHECK-NEXT:  }

// A genuinely non-expanding zero-extent broadcast over concatenate still pushes up.
func.func @zero_bcast_concat_valid(%arg0: tensor<0x1xi32>, %arg1: tensor<0x1xi32>) -> tensor<1x1x0xi32> {
  %0 = stablehlo.concatenate %arg0, %arg1, dim = 0 : (tensor<0x1xi32>, tensor<0x1xi32>) -> tensor<0x1xi32>
  %1 = stablehlo.broadcast_in_dim %0, dims = [2, 1] : (tensor<0x1xi32>) -> tensor<1x1x0xi32>
  return %1 : tensor<1x1x0xi32>
}

// CHECK-LABEL: func.func @zero_bcast_concat_valid(%arg0: tensor<0x1xi32>, %arg1: tensor<0x1xi32>) -> tensor<1x1x0xi32> {
// CHECK-NEXT:    %0 = stablehlo.broadcast_in_dim %arg0, dims = [2, 1] : (tensor<0x1xi32>) -> tensor<1x1x0xi32>
// CHECK-NEXT:    %1 = stablehlo.broadcast_in_dim %arg1, dims = [2, 1] : (tensor<0x1xi32>) -> tensor<1x1x0xi32>
// CHECK-NEXT:    %2 = stablehlo.concatenate %0, %1, dim = 2 : (tensor<1x1x0xi32>, tensor<1x1x0xi32>) -> tensor<1x1x0xi32>
// CHECK-NEXT:    return %2 : tensor<1x1x0xi32>
// CHECK-NEXT:  }
