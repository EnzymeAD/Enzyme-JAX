// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=slice_reshape" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=slice_reshape_elementwise" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s --check-prefix=ELEM

// Empty inner slice with stride > 1 on a split dimension must not compute
// `start + (taken - 1) * stride + 1 < start`.
func.func @empty_inner_strided(%arg0: tensor<6xf32>) -> tensor<1x0xf32> {
  %0 = stablehlo.reshape %arg0 : (tensor<6xf32>) -> tensor<3x2xf32>
  %1 = stablehlo.slice %0 [1:2, 1:1:2] : (tensor<3x2xf32>) -> tensor<1x0xf32>
  return %1 : tensor<1x0xf32>
}

// CHECK-LABEL: func.func @empty_inner_strided(%arg0: tensor<6xf32>) -> tensor<1x0xf32> {
// CHECK-NEXT:    %0 = stablehlo.reshape %arg0 : (tensor<6xf32>) -> tensor<3x2xf32>
// CHECK-NEXT:    %1 = stablehlo.slice %0 [1:2, 1:1:2] : (tensor<3x2xf32>) -> tensor<1x0xf32>
// CHECK-NEXT:    return %1 : tensor<1x0xf32>
// CHECK-NEXT:  }

// Empty outer slice on a split dimension must not be treated as a single index
// (which would slice non-zero elements and fail reshape verification).
func.func @empty_outer_non_strided(%arg0: tensor<6xf32>) -> tensor<0x2xf32> {
  %0 = stablehlo.reshape %arg0 : (tensor<6xf32>) -> tensor<3x2xf32>
  %1 = stablehlo.slice %0 [1:1, 0:2] : (tensor<3x2xf32>) -> tensor<0x2xf32>
  return %1 : tensor<0x2xf32>
}

// CHECK-LABEL: func.func @empty_outer_non_strided(%arg0: tensor<6xf32>) -> tensor<0x2xf32> {
// CHECK-NEXT:    %0 = stablehlo.reshape %arg0 : (tensor<6xf32>) -> tensor<3x2xf32>
// CHECK-NEXT:    %1 = stablehlo.slice %0 [1:1, 0:2] : (tensor<3x2xf32>) -> tensor<0x2xf32>
// CHECK-NEXT:    return %1 : tensor<0x2xf32>
// CHECK-NEXT:  }

// Same empty outer split-dim slice through slice_reshape_elementwise.
func.func @empty_outer_elementwise(%arg0: tensor<6xf32>) -> tensor<0x2xf32> {
  %0 = stablehlo.negate %arg0 : tensor<6xf32>
  %1 = stablehlo.reshape %0 : (tensor<6xf32>) -> tensor<3x2xf32>
  %2 = stablehlo.slice %1 [1:1, 0:2] : (tensor<3x2xf32>) -> tensor<0x2xf32>
  return %2 : tensor<0x2xf32>
}

// CHECK-LABEL: func.func @empty_outer_elementwise(%arg0: tensor<6xf32>) -> tensor<0x2xf32> {
// CHECK-NEXT:    %0 = stablehlo.negate %arg0 : tensor<6xf32>
// CHECK-NEXT:    %1 = stablehlo.reshape %0 : (tensor<6xf32>) -> tensor<3x2xf32>
// CHECK-NEXT:    %2 = stablehlo.slice %1 [1:1, 0:2] : (tensor<3x2xf32>) -> tensor<0x2xf32>
// CHECK-NEXT:    return %2 : tensor<0x2xf32>
// CHECK-NEXT:  }
// ELEM-LABEL:  func.func @empty_outer_elementwise(%arg0: tensor<6xf32>) -> tensor<0x2xf32> {
// ELEM-NEXT:     %0 = stablehlo.negate %arg0 : tensor<6xf32>
// ELEM-NEXT:     %1 = stablehlo.reshape %0 : (tensor<6xf32>) -> tensor<3x2xf32>
// ELEM-NEXT:     %2 = stablehlo.slice %1 [1:1, 0:2] : (tensor<3x2xf32>) -> tensor<0x2xf32>
// ELEM-NEXT:     return %2 : tensor<0x2xf32>
// ELEM-NEXT:   }

// Empty middle unit dimension inside a split dimension.
func.func @empty_middle_unit_dim(%arg0: tensor<6xf32>) -> tensor<1x0x2xf32> {
  %0 = stablehlo.reshape %arg0 : (tensor<6xf32>) -> tensor<3x1x2xf32>
  %1 = stablehlo.slice %0 [1:2, 0:0, 0:2] : (tensor<3x1x2xf32>) -> tensor<1x0x2xf32>
  return %1 : tensor<1x0x2xf32>
}

// CHECK-LABEL: func.func @empty_middle_unit_dim(%arg0: tensor<6xf32>) -> tensor<1x0x2xf32> {
// CHECK-NEXT:    %0 = stablehlo.reshape %arg0 : (tensor<6xf32>) -> tensor<3x1x2xf32>
// CHECK-NEXT:    %1 = stablehlo.slice %0 [1:2, 0:0, 0:2] : (tensor<3x1x2xf32>) -> tensor<1x0x2xf32>
// CHECK-NEXT:    return %1 : tensor<1x0x2xf32>
// CHECK-NEXT:  }

// Large strides must not overflow `limit - start + stride - 1` or `start + stride`.
func.func @huge_stride_inner_split_dim(%arg0: tensor<6xf32>) -> tensor<1x1xf32> {
  %0 = stablehlo.reshape %arg0 : (tensor<6xf32>) -> tensor<3x2xf32>
  %1 = stablehlo.slice %0 [2:3, 0:2:9223372036854775807] : (tensor<3x2xf32>) -> tensor<1x1xf32>
  return %1 : tensor<1x1xf32>
}

// CHECK-LABEL: func.func @huge_stride_inner_split_dim(%arg0: tensor<6xf32>) -> tensor<1x1xf32> {
// CHECK-NEXT:    %0 = stablehlo.slice %arg0 [4:5] : (tensor<6xf32>) -> tensor<1xf32>
// CHECK-NEXT:    %1 = stablehlo.reshape %0 : (tensor<1xf32>) -> tensor<1x1xf32>
// CHECK-NEXT:    return %1 : tensor<1x1xf32>
// CHECK-NEXT:  }

func.func @huge_stride_outer_split_dim(%arg0: tensor<6xf32>) -> tensor<1x2xf32> {
  %0 = stablehlo.reshape %arg0 : (tensor<6xf32>) -> tensor<3x2xf32>
  %1 = stablehlo.slice %0 [1:3:9223372036854775807, 0:2] : (tensor<3x2xf32>) -> tensor<1x2xf32>
  return %1 : tensor<1x2xf32>
}

// CHECK-LABEL: func.func @huge_stride_outer_split_dim(%arg0: tensor<6xf32>) -> tensor<1x2xf32> {
// CHECK-NEXT:    %0 = stablehlo.slice %arg0 [2:4] : (tensor<6xf32>) -> tensor<2xf32>
// CHECK-NEXT:    %1 = stablehlo.reshape %0 : (tensor<2xf32>) -> tensor<1x2xf32>
// CHECK-NEXT:    return %1 : tensor<1x2xf32>
// CHECK-NEXT:  }

// SliceReshapeElementwise size computation must not overflow on large strides.
func.func @huge_stride_elementwise(%arg0: tensor<4xf32>) -> tensor<1x1xf32> {
  %0 = stablehlo.negate %arg0 : tensor<4xf32>
  %1 = stablehlo.reshape %0 : (tensor<4xf32>) -> tensor<4x1xf32>
  %2 = stablehlo.slice %1 [0:2:9223372036854775807, 0:1] : (tensor<4x1xf32>) -> tensor<1x1xf32>
  return %2 : tensor<1x1xf32>
}

// ELEM-LABEL:  func.func @huge_stride_elementwise(%arg0: tensor<4xf32>) -> tensor<1x1xf32> {
// ELEM-NEXT:     %0 = stablehlo.slice %arg0 [0:2:9223372036854775807] : (tensor<4xf32>) -> tensor<1xf32>
// ELEM-NEXT:     %1 = stablehlo.negate %0 : tensor<1xf32>
// ELEM-NEXT:     %2 = stablehlo.reshape %1 : (tensor<1xf32>) -> tensor<1x1xf32>
// ELEM-NEXT:     return %2 : tensor<1x1xf32>
// ELEM-NEXT:   }

// Valid non-empty split-dim slice still rewrites.
func.func @valid_split_slice(%arg0: tensor<6xf32>) -> tensor<1x2xf32> {
  %0 = stablehlo.reshape %arg0 : (tensor<6xf32>) -> tensor<3x2xf32>
  %1 = stablehlo.slice %0 [1:2, 0:2] : (tensor<3x2xf32>) -> tensor<1x2xf32>
  return %1 : tensor<1x2xf32>
}

// CHECK-LABEL: func.func @valid_split_slice(%arg0: tensor<6xf32>) -> tensor<1x2xf32> {
// CHECK-NEXT:    %0 = stablehlo.slice %arg0 [2:4] : (tensor<6xf32>) -> tensor<2xf32>
// CHECK-NEXT:    %1 = stablehlo.reshape %0 : (tensor<2xf32>) -> tensor<1x2xf32>
// CHECK-NEXT:    return %1 : tensor<1x2xf32>
// CHECK-NEXT:  }
