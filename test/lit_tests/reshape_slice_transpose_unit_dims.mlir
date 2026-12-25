// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(enzyme-hlo-generate-td{patterns=reshape_transpose_to_transpose;slice_transpose_to_reshape;dynamic_slice_transpose_to_reshape},transform-interpreter,enzyme-hlo-remove-transform)" %s | FileCheck %s --check-prefix=PATTERNS
// RUN: enzymexlamlir-opt --enzyme-hlo-opt %s | FileCheck %s --check-prefix=OPT

// PATTERNS-LABEL: func.func @reshape_unit_dim_transpose
// PATTERNS-SAME: (%[[ARG:.+]]: tensor<1x6x2xf32>)
// OPT-LABEL: func.func @reshape_unit_dim_transpose
// OPT-SAME: (%[[ARG:.+]]: tensor<1x6x2xf32>)
func.func @reshape_unit_dim_transpose(%arg0: tensor<1x6x2xf32>) -> tensor<2x6x1xf32> {
  // PATTERNS-NEXT: %[[T:.+]] = stablehlo.transpose %[[ARG]], dims = [2, 1, 0] : (tensor<1x6x2xf32>) -> tensor<2x6x1xf32>
  // PATTERNS-NEXT: return %[[T]]
  // OPT-NEXT: %[[T:.+]] = stablehlo.transpose %[[ARG]], dims = [2, 1, 0] : (tensor<1x6x2xf32>) -> tensor<2x6x1xf32>
  // OPT-NEXT: return %[[T]]
  %0 = stablehlo.transpose %arg0, dims = [2, 0, 1] : (tensor<1x6x2xf32>) -> tensor<2x1x6xf32>
  %1 = stablehlo.reshape %0 : (tensor<2x1x6xf32>) -> tensor<2x6x1xf32>
  return %1 : tensor<2x6x1xf32>
}

// PATTERNS-LABEL: func.func @reshape_unit_dim_transpose_identity
// PATTERNS-SAME: (%[[ARG:.+]]: tensor<1x6x2xf32>)
func.func @reshape_unit_dim_transpose_identity(%arg0: tensor<1x6x2xf32>) -> tensor<1x6x2xf32> {
  // PATTERNS-NEXT: return %[[ARG]]
  %0 = stablehlo.transpose %arg0, dims = [1, 2, 0] : (tensor<1x6x2xf32>) -> tensor<6x2x1xf32>
  %1 = stablehlo.reshape %0 : (tensor<6x2x1xf32>) -> tensor<1x6x2xf32>
  return %1 : tensor<1x6x2xf32>
}

// PATTERNS-LABEL: func.func @reshape_unit_dim_transpose_identity_multi_use
// PATTERNS-SAME: (%[[ARG:.+]]: tensor<1x6x2xcomplex<f32>>)
func.func @reshape_unit_dim_transpose_identity_multi_use(%arg0: tensor<1x6x2xcomplex<f32>>) -> (tensor<6x2x1xcomplex<f32>>, tensor<1x6x2xcomplex<f32>>) {
  // PATTERNS-NEXT: %[[T:.+]] = stablehlo.transpose %[[ARG]], dims = [1, 2, 0] : (tensor<1x6x2xcomplex<f32>>) -> tensor<6x2x1xcomplex<f32>>
  // PATTERNS-NEXT: return %[[T]], %[[ARG]]
  %0 = stablehlo.transpose %arg0, dims = [1, 2, 0] : (tensor<1x6x2xcomplex<f32>>) -> tensor<6x2x1xcomplex<f32>>
  %1 = stablehlo.reshape %0 : (tensor<6x2x1xcomplex<f32>>) -> tensor<1x6x2xcomplex<f32>>
  return %0, %1 : tensor<6x2x1xcomplex<f32>>, tensor<1x6x2xcomplex<f32>>
}

// PATTERNS-LABEL: func.func @reshape_unit_dim_transpose_multi_use
// PATTERNS-SAME: (%[[ARG:.+]]: tensor<1x6x2xf32>)
func.func @reshape_unit_dim_transpose_multi_use(%arg0: tensor<1x6x2xf32>) -> (tensor<2x1x6xf32>, tensor<2x6x1xf32>) {
  // PATTERNS-NEXT: %[[T:.+]] = stablehlo.transpose %[[ARG]], dims = [2, 0, 1] : (tensor<1x6x2xf32>) -> tensor<2x1x6xf32>
  // PATTERNS-NEXT: %[[R:.+]] = stablehlo.reshape %[[T]] : (tensor<2x1x6xf32>) -> tensor<2x6x1xf32>
  // PATTERNS-NEXT: return %[[T]], %[[R]]
  %0 = stablehlo.transpose %arg0, dims = [2, 0, 1] : (tensor<1x6x2xf32>) -> tensor<2x1x6xf32>
  %1 = stablehlo.reshape %0 : (tensor<2x1x6xf32>) -> tensor<2x6x1xf32>
  return %0, %1 : tensor<2x1x6xf32>, tensor<2x6x1xf32>
}

// PATTERNS-LABEL: func.func @slice_transpose_reshape_like_multi_use
// PATTERNS-SAME: (%[[ARG:.+]]: tensor<1x24x2xf32>, %[[I0:.+]]: tensor<i32>, %[[I1:.+]]: tensor<i32>)
func.func @slice_transpose_reshape_like_multi_use(
    %arg0: tensor<1x24x2xf32>, %i0: tensor<i32>, %i1: tensor<i32>)
    -> (tensor<2x1x1xf32>, tensor<1x24x1xf32>, tensor<2x1x1xf32>) {
  // PATTERNS: %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i32>
  // PATTERNS-NOT: stablehlo.transpose
  // PATTERNS: %[[S1:.+]] = stablehlo.slice %[[ARG]] [0:1, 0:1, 0:2] : (tensor<1x24x2xf32>) -> tensor<1x1x2xf32>
  // PATTERNS: %[[R1:.+]] = stablehlo.reshape %[[S1]] : (tensor<1x1x2xf32>) -> tensor<2x1x1xf32>
  // PATTERNS: %[[S2:.+]] = stablehlo.slice %[[ARG]] [0:1, 0:24, 0:1] : (tensor<1x24x2xf32>) -> tensor<1x24x1xf32>
  // PATTERNS: %[[DS:.+]] = stablehlo.dynamic_slice %[[ARG]], %[[C0]], %[[I1]], %[[I0]], sizes = [1, 1, 2] : (tensor<1x24x2xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x1x2xf32>
  // PATTERNS: %[[R3:.+]] = stablehlo.reshape %[[DS]] : (tensor<1x1x2xf32>) -> tensor<2x1x1xf32>
  // PATTERNS: return %[[R1]], %[[S2]], %[[R3]]
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %t = stablehlo.transpose %arg0, dims = [2, 1, 0] : (tensor<1x24x2xf32>) -> tensor<2x24x1xf32>
  %s1 = stablehlo.slice %t [0:2, 0:1, 0:1] : (tensor<2x24x1xf32>) -> tensor<2x1x1xf32>
  %s2 = stablehlo.slice %t [0:1, 0:24, 0:1] : (tensor<2x24x1xf32>) -> tensor<1x24x1xf32>
  %ds = stablehlo.dynamic_slice %t, %i0, %i1, %c0, sizes = [2, 1, 1] : (tensor<2x24x1xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x1x1xf32>
  return %s1, %s2, %ds : tensor<2x1x1xf32>, tensor<1x24x1xf32>, tensor<2x1x1xf32>
}

// PATTERNS-LABEL: func.func @slice_transpose_two_non_unit_dims_ordered
// PATTERNS-SAME: (%[[ARG:.+]]: tensor<2x3x4xf32>)
func.func @slice_transpose_two_non_unit_dims_ordered(%arg0: tensor<2x3x4xf32>) -> tensor<3x4x1xf32> {
  // PATTERNS-NEXT: %[[S:.+]] = stablehlo.slice %[[ARG]] [0:1, 0:3, 0:4] : (tensor<2x3x4xf32>) -> tensor<1x3x4xf32>
  // PATTERNS-NEXT: %[[R:.+]] = stablehlo.reshape %[[S]] : (tensor<1x3x4xf32>) -> tensor<3x4x1xf32>
  // PATTERNS-NEXT: return %[[R]]
  %t = stablehlo.transpose %arg0, dims = [1, 2, 0] : (tensor<2x3x4xf32>) -> tensor<3x4x2xf32>
  %s = stablehlo.slice %t [0:3, 0:4, 0:1] : (tensor<3x4x2xf32>) -> tensor<3x4x1xf32>
  return %s : tensor<3x4x1xf32>
}

// PATTERNS-LABEL: func.func @slice_transpose_strided_complex
// PATTERNS-SAME: (%[[ARG:.+]]: tensor<2x6x4xcomplex<f32>>)
func.func @slice_transpose_strided_complex(%arg0: tensor<2x6x4xcomplex<f32>>) -> tensor<3x2x1xcomplex<f32>> {
  // PATTERNS-NEXT: %[[S:.+]] = stablehlo.slice %[[ARG]] [1:2, 0:6:2, 0:4:2] : (tensor<2x6x4xcomplex<f32>>) -> tensor<1x3x2xcomplex<f32>>
  // PATTERNS-NEXT: %[[R:.+]] = stablehlo.reshape %[[S]] : (tensor<1x3x2xcomplex<f32>>) -> tensor<3x2x1xcomplex<f32>>
  // PATTERNS-NEXT: return %[[R]]
  %t = stablehlo.transpose %arg0, dims = [1, 2, 0] : (tensor<2x6x4xcomplex<f32>>) -> tensor<6x4x2xcomplex<f32>>
  %s = stablehlo.slice %t [0:6:2, 0:4:2, 1:2] : (tensor<6x4x2xcomplex<f32>>) -> tensor<3x2x1xcomplex<f32>>
  return %s : tensor<3x2x1xcomplex<f32>>
}

// PATTERNS-LABEL: func.func @slice_transpose_non_reshape_like_preserved
// PATTERNS-SAME: (%[[ARG:.+]]: tensor<2x3x4xf32>)
func.func @slice_transpose_non_reshape_like_preserved(%arg0: tensor<2x3x4xf32>) -> tensor<1x4x2xf32> {
  // PATTERNS-NEXT: %[[T:.+]] = stablehlo.transpose %[[ARG]], dims = [1, 2, 0] : (tensor<2x3x4xf32>) -> tensor<3x4x2xf32>
  // PATTERNS-NEXT: %[[S:.+]] = stablehlo.slice %[[T]] [0:1, 0:4, 0:2] : (tensor<3x4x2xf32>) -> tensor<1x4x2xf32>
  // PATTERNS-NEXT: return %[[S]]
  %t = stablehlo.transpose %arg0, dims = [1, 2, 0] : (tensor<2x3x4xf32>) -> tensor<3x4x2xf32>
  %s = stablehlo.slice %t [0:1, 0:4, 0:2] : (tensor<3x4x2xf32>) -> tensor<1x4x2xf32>
  return %s : tensor<1x4x2xf32>
}

// OPT-LABEL: func.func @cancel_roundtrip_transpose_and_unit_slice
// OPT-SAME: (%[[ARG:.+]]: tensor<1x38x62xf32>)
func.func @cancel_roundtrip_transpose_and_unit_slice(%arg0: tensor<1x38x62xf32>) -> (tensor<1x24x2xf32>, tensor<2x1x1xf32>) {
  // OPT-NOT: stablehlo.transpose
  // OPT-DAG: %[[A:.+]] = stablehlo.slice %[[ARG]] [0:1, 7:31, 11:13] : (tensor<1x38x62xf32>) -> tensor<1x24x2xf32>
  // OPT-DAG: %[[B:.+]] = stablehlo.slice %[[ARG]] [0:1, 7:8, 11:13] : (tensor<1x38x62xf32>) -> tensor<1x1x2xf32>
  // OPT: %[[R:.+]] = stablehlo.reshape %[[B]] : (tensor<1x1x2xf32>) -> tensor<2x1x1xf32>
  // OPT: return %[[A]], %[[R]]
  %s0 = stablehlo.slice %arg0 [0:1, 7:31, 11:13] : (tensor<1x38x62xf32>) -> tensor<1x24x2xf32>
  %t0 = stablehlo.transpose %s0, dims = [2, 0, 1] : (tensor<1x24x2xf32>) -> tensor<2x1x24xf32>
  %r0 = stablehlo.reshape %t0 : (tensor<2x1x24xf32>) -> tensor<2x24x1xf32>
  %t1 = stablehlo.transpose %r0, dims = [2, 1, 0] : (tensor<2x24x1xf32>) -> tensor<1x24x2xf32>
  %s1 = stablehlo.slice %r0 [0:2, 0:1, 0:1] : (tensor<2x24x1xf32>) -> tensor<2x1x1xf32>
  return %t1, %s1 : tensor<1x24x2xf32>, tensor<2x1x1xf32>
}
