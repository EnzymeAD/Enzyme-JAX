// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(enzyme-hlo-generate-td{patterns=reshape_transpose_to_transpose;slice_transpose_to_reshape;dynamic_slice_transpose_to_reshape},transform-interpreter,enzyme-hlo-remove-transform)" %s | FileCheck %s --check-prefix=PATTERNS
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(enzyme-hlo-generate-td{patterns=transpose_slice;transpose_dynamic_slice;transpose_transpose<16>;transpose_is_reshape<16>;slice_slice<16>;reshape_transpose_to_transpose;slice_transpose_to_reshape;dynamic_slice_transpose_to_reshape},transform-interpreter,enzyme-hlo-remove-transform)" %s | FileCheck %s --check-prefix=UPWARD
// RUN: enzymexlamlir-opt --enzyme-hlo-opt %s | FileCheck %s --check-prefix=OPT

sdy.mesh @mesh = <["x"=2, "y"=2]>
#sparse3 = #sparse_tensor.encoding<{ map = (d0, d1, d2) -> (d0 : dense, d1 : dense, d2 : dense) }>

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

// PATTERNS-LABEL: func.func @reshape_multiple_unit_dims
// PATTERNS-SAME: (%[[ARG:.+]]: tensor<1x2x1x3xf32>)
func.func @reshape_multiple_unit_dims(%arg0: tensor<1x2x1x3xf32>) -> tensor<1x3x1x2xf32> {
  // PATTERNS-NEXT: %[[T:.+]] = stablehlo.transpose %[[ARG]], dims = [0, 3, 2, 1] : (tensor<1x2x1x3xf32>) -> tensor<1x3x1x2xf32>
  // PATTERNS-NEXT: return %[[T]]
  %0 = stablehlo.transpose %arg0, dims = [3, 0, 1, 2] : (tensor<1x2x1x3xf32>) -> tensor<3x1x2x1xf32>
  %1 = stablehlo.reshape %0 : (tensor<3x1x2x1xf32>) -> tensor<1x3x1x2xf32>
  return %1 : tensor<1x3x1x2xf32>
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

// PATTERNS-LABEL: func.func @reshape_non_unit_and_extra_unit_preserved
// PATTERNS-SAME: (%[[A:.+]]: tensor<2x3x4xf32>, %[[B:.+]]: tensor<4x3x2xf32>)
func.func @reshape_non_unit_and_extra_unit_preserved(%arg0: tensor<2x3x4xf32>, %arg1: tensor<4x3x2xf32>) -> (tensor<6x4x1xf32>, tensor<4x1x6xf32>) {
  // PATTERNS-NEXT: %[[T0:.+]] = stablehlo.transpose %[[A]], dims = [1, 0, 2] : (tensor<2x3x4xf32>) -> tensor<3x2x4xf32>
  // PATTERNS-NEXT: %[[R0:.+]] = stablehlo.reshape %[[T0]] : (tensor<3x2x4xf32>) -> tensor<6x4x1xf32>
  // PATTERNS-NEXT: %[[T1:.+]] = stablehlo.transpose %[[B]], dims = [0, 2, 1] : (tensor<4x3x2xf32>) -> tensor<4x2x3xf32>
  // PATTERNS-NEXT: %[[R1:.+]] = stablehlo.reshape %[[T1]] : (tensor<4x2x3xf32>) -> tensor<4x1x6xf32>
  // PATTERNS-NEXT: return %[[R0]], %[[R1]]
  %0 = stablehlo.transpose %arg0, dims = [1, 0, 2] : (tensor<2x3x4xf32>) -> tensor<3x2x4xf32>
  %1 = stablehlo.reshape %0 : (tensor<3x2x4xf32>) -> tensor<6x4x1xf32>
  %2 = stablehlo.transpose %arg1, dims = [0, 2, 1] : (tensor<4x3x2xf32>) -> tensor<4x2x3xf32>
  %3 = stablehlo.reshape %2 : (tensor<4x2x3xf32>) -> tensor<4x1x6xf32>
  return %1, %3 : tensor<6x4x1xf32>, tensor<4x1x6xf32>
}

// PATTERNS-LABEL: func.func @reshape_transpose_preserves_shardings
// PATTERNS-SAME: (%[[A:.+]]: tensor<1x6x2xf32>, %[[B:.+]]: tensor<1x6x2xf32>)
func.func @reshape_transpose_preserves_shardings(%arg0: tensor<1x6x2xf32>, %arg1: tensor<1x6x2xf32>) -> (tensor<2x6x1xf32>, tensor<2x6x1xf32>) {
  // PATTERNS-NEXT: %[[T0:.+]] = stablehlo.transpose %[[A]], dims = [2, 1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}, {}]>]>} : (tensor<1x6x2xf32>) -> tensor<2x6x1xf32>
  // PATTERNS-NEXT: %[[T1:.+]] = stablehlo.transpose %[[B]], dims = [2, 1, 0] {mhlo.sharding = "{replicated}"} : (tensor<1x6x2xf32>) -> tensor<2x6x1xf32>
  // PATTERNS-NEXT: return %[[T0]], %[[T1]]
  %0 = stablehlo.transpose %arg0, dims = [2, 0, 1] : (tensor<1x6x2xf32>) -> tensor<2x1x6xf32>
  %1 = stablehlo.reshape %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}, {}]>]>} : (tensor<2x1x6xf32>) -> tensor<2x6x1xf32>
  %2 = stablehlo.transpose %arg1, dims = [2, 0, 1] : (tensor<1x6x2xf32>) -> tensor<2x1x6xf32>
  %3 = stablehlo.reshape %2 {mhlo.sharding = "{replicated}"} : (tensor<2x1x6xf32>) -> tensor<2x6x1xf32>
  return %1, %3 : tensor<2x6x1xf32>, tensor<2x6x1xf32>
}

// PATTERNS-LABEL: func.func @reshape_transpose_identity_sharding
// PATTERNS-SAME: (%[[A:.+]]: tensor<1x6x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>}, %[[B:.+]]: tensor<1x6x2xf32> {mhlo.sharding = "{replicated}"}, %[[C:.+]]: tensor<1x6x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}, {}]>}, %[[D:.+]]: tensor<1x6x2xf32>)
func.func @reshape_transpose_identity_sharding(
    %arg0: tensor<1x6x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>},
    %arg1: tensor<1x6x2xf32> {mhlo.sharding = "{replicated}"},
    %arg2: tensor<1x6x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}, {}]>},
    %arg3: tensor<1x6x2xf32>)
    -> (tensor<1x6x2xf32>, tensor<1x6x2xf32>, tensor<1x6x2xf32>, tensor<1x6x2xf32>) {
  // PATTERNS-NEXT: %[[T2:.+]] = stablehlo.transpose %[[C]], dims = [1, 2, 0]
  // PATTERNS-NEXT: %[[R2:.+]] = stablehlo.reshape %[[T2]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>}
  // PATTERNS-NEXT: %[[T3:.+]] = stablehlo.transpose %[[D]], dims = [1, 2, 0]
  // PATTERNS-NEXT: %[[R3:.+]] = stablehlo.reshape %[[T3]] {mhlo.sharding = "{replicated}"}
  // PATTERNS-NEXT: return %[[A]], %[[B]], %[[R2]], %[[R3]]
  %0 = stablehlo.transpose %arg0, dims = [1, 2, 0] : (tensor<1x6x2xf32>) -> tensor<6x2x1xf32>
  %1 = stablehlo.reshape %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<6x2x1xf32>) -> tensor<1x6x2xf32>
  %2 = stablehlo.transpose %arg1, dims = [1, 2, 0] : (tensor<1x6x2xf32>) -> tensor<6x2x1xf32>
  %3 = stablehlo.reshape %2 {mhlo.sharding = "{replicated}"} : (tensor<6x2x1xf32>) -> tensor<1x6x2xf32>
  %4 = stablehlo.transpose %arg2, dims = [1, 2, 0] : (tensor<1x6x2xf32>) -> tensor<6x2x1xf32>
  %5 = stablehlo.reshape %4 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<6x2x1xf32>) -> tensor<1x6x2xf32>
  %6 = stablehlo.transpose %arg3, dims = [1, 2, 0] : (tensor<1x6x2xf32>) -> tensor<6x2x1xf32>
  %7 = stablehlo.reshape %6 {mhlo.sharding = "{replicated}"} : (tensor<6x2x1xf32>) -> tensor<1x6x2xf32>
  return %1, %3, %5, %7 : tensor<1x6x2xf32>, tensor<1x6x2xf32>, tensor<1x6x2xf32>, tensor<1x6x2xf32>
}

// PATTERNS-LABEL: func.func @reshape_transpose_identity_non_entry_block_arg
func.func @reshape_transpose_identity_non_entry_block_arg(
    %arg0: tensor<1x6x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>, mhlo.sharding = "{replicated}"},
    %arg1: tensor<1x6x2xf32>,
    %cond: i1) -> (tensor<1x6x2xf32>, tensor<1x6x2xf32>) {
  cf.cond_br %cond, ^bb1(%arg0 : tensor<1x6x2xf32>), ^bb1(%arg1 : tensor<1x6x2xf32>)
// PATTERNS: ^{{.+}}(%[[B0:.+]]: tensor<1x6x2xf32>):
^bb1(%b0: tensor<1x6x2xf32>):
  // PATTERNS-NEXT: %[[T0:.+]] = stablehlo.transpose %[[B0]], dims = [1, 2, 0]
  // PATTERNS-NEXT: %[[R0:.+]] = stablehlo.reshape %[[T0]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>}
  // PATTERNS-NEXT: %[[T1:.+]] = stablehlo.transpose %[[B0]], dims = [1, 2, 0]
  // PATTERNS-NEXT: %[[R1:.+]] = stablehlo.reshape %[[T1]] {mhlo.sharding = "{replicated}"}
  // PATTERNS-NEXT: return %[[R0]], %[[R1]]
  %0 = stablehlo.transpose %b0, dims = [1, 2, 0] : (tensor<1x6x2xf32>) -> tensor<6x2x1xf32>
  %1 = stablehlo.reshape %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<6x2x1xf32>) -> tensor<1x6x2xf32>
  %2 = stablehlo.transpose %b0, dims = [1, 2, 0] : (tensor<1x6x2xf32>) -> tensor<6x2x1xf32>
  %3 = stablehlo.reshape %2 {mhlo.sharding = "{replicated}"} : (tensor<6x2x1xf32>) -> tensor<1x6x2xf32>
  return %1, %3 : tensor<1x6x2xf32>, tensor<1x6x2xf32>
}

// PATTERNS-LABEL: func.func @reshape_transpose_cross_block
// PATTERNS-SAME: (%[[ARG:.+]]: tensor<1x6x2xf32>, %[[COND:.+]]: i1)
func.func @reshape_transpose_cross_block(%arg0: tensor<1x6x2xf32>, %cond: i1) -> (tensor<2x6x1xf32>, tensor<1x6x2xf32>) {
  // PATTERNS: %[[T0:.+]] = stablehlo.transpose %[[ARG]], dims = [2, 0, 1]
  // PATTERNS-NEXT: cf.cond_br %[[COND]], ^{{.+}}, ^{{.+}}
  %0 = stablehlo.transpose %arg0, dims = [2, 0, 1] : (tensor<1x6x2xf32>) -> tensor<2x1x6xf32>
  %1 = stablehlo.transpose %arg0, dims = [1, 2, 0] : (tensor<1x6x2xf32>) -> tensor<6x2x1xf32>
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  // PATTERNS: %[[R0:.+]] = stablehlo.reshape %[[T0]]
  // PATTERNS-NEXT: return %[[R0]], %[[ARG]]
  %2 = stablehlo.reshape %0 : (tensor<2x1x6xf32>) -> tensor<2x6x1xf32>
  %3 = stablehlo.reshape %1 : (tensor<6x2x1xf32>) -> tensor<1x6x2xf32>
  return %2, %3 : tensor<2x6x1xf32>, tensor<1x6x2xf32>
^bb2:
  %4 = stablehlo.constant dense<0.0> : tensor<2x6x1xf32>
  return %4, %arg0 : tensor<2x6x1xf32>, tensor<1x6x2xf32>
}

// PATTERNS-LABEL: func.func @reshape_transpose_per_axis_quant_preserved
// PATTERNS-SAME: (%[[A:.+]]: tensor<1x6x2x!quant.uniform<i8:f32:2, {1.000000e-01,2.000000e-01:1}>>, %[[B:.+]]: tensor<1x1x2x3x!quant.uniform<i8:f32:1, {1.000000e-01:1}>>, %[[C:.+]]: tensor<1x1x2x!quant.uniform<i8:f32:0, {1.000000e-01:1}>>)
func.func @reshape_transpose_per_axis_quant_preserved(
    %arg0: tensor<1x6x2x!quant.uniform<i8:f32:2, {1.000000e-01:0, 2.000000e-01:1}>>,
    %arg1: tensor<1x1x2x3x!quant.uniform<i8:f32:1, {1.000000e-01:1}>>,
    %arg2: tensor<1x1x2x!quant.uniform<i8:f32:0, {1.000000e-01:1}>>)
    -> (tensor<2x6x1x!quant.uniform<i8:f32:0, {1.000000e-01:0, 2.000000e-01:1}>>,
        tensor<3x1x1x2x!quant.uniform<i8:f32:1, {1.000000e-01:1}>>,
        tensor<1x1x2x!quant.uniform<i8:f32:1, {1.000000e-01:1}>>) {
  // PATTERNS-NEXT: %[[T0:.+]] = stablehlo.transpose %[[A]], dims = [2, 0, 1]
  // PATTERNS-NEXT: %[[R0:.+]] = stablehlo.reshape %[[T0]]
  // PATTERNS-NEXT: %[[T1:.+]] = stablehlo.transpose %[[B]], dims = [3, 1, 2, 0]
  // PATTERNS-NEXT: %[[R1:.+]] = stablehlo.reshape %[[T1]]
  // PATTERNS-NEXT: %[[T2:.+]] = stablehlo.transpose %[[C]], dims = [0, 2, 1]
  // PATTERNS-NEXT: %[[R2:.+]] = stablehlo.reshape %[[T2]]
  // PATTERNS-NEXT: return %[[R0]], %[[R1]], %[[R2]]
  %0 = stablehlo.transpose %arg0, dims = [2, 0, 1] : (tensor<1x6x2x!quant.uniform<i8:f32:2, {1.000000e-01:0, 2.000000e-01:1}>>) -> tensor<2x1x6x!quant.uniform<i8:f32:0, {1.000000e-01:0, 2.000000e-01:1}>>
  %1 = stablehlo.reshape %0 : (tensor<2x1x6x!quant.uniform<i8:f32:0, {1.000000e-01:0, 2.000000e-01:1}>>) -> tensor<2x6x1x!quant.uniform<i8:f32:0, {1.000000e-01:0, 2.000000e-01:1}>>
  %2 = stablehlo.transpose %arg1, dims = [3, 1, 2, 0] : (tensor<1x1x2x3x!quant.uniform<i8:f32:1, {1.000000e-01:1}>>) -> tensor<3x1x2x1x!quant.uniform<i8:f32:1, {1.000000e-01:1}>>
  %3 = stablehlo.reshape %2 : (tensor<3x1x2x1x!quant.uniform<i8:f32:1, {1.000000e-01:1}>>) -> tensor<3x1x1x2x!quant.uniform<i8:f32:1, {1.000000e-01:1}>>
  %4 = stablehlo.transpose %arg2, dims = [0, 2, 1] : (tensor<1x1x2x!quant.uniform<i8:f32:0, {1.000000e-01:1}>>) -> tensor<1x2x1x!quant.uniform<i8:f32:0, {1.000000e-01:1}>>
  %5 = stablehlo.reshape %4 : (tensor<1x2x1x!quant.uniform<i8:f32:0, {1.000000e-01:1}>>) -> tensor<1x1x2x!quant.uniform<i8:f32:1, {1.000000e-01:1}>>
  return %1, %3, %5 : tensor<2x6x1x!quant.uniform<i8:f32:0, {1.000000e-01:0, 2.000000e-01:1}>>, tensor<3x1x1x2x!quant.uniform<i8:f32:1, {1.000000e-01:1}>>, tensor<1x1x2x!quant.uniform<i8:f32:1, {1.000000e-01:1}>>
}

// PATTERNS-LABEL: func.func @reshape_transpose_dynamic_input_preserved
// PATTERNS-SAME: (%[[ARG:.+]]: tensor<1x?x2xf32>)
func.func @reshape_transpose_dynamic_input_preserved(%arg0: tensor<1x?x2xf32>) -> (tensor<1x6x2xf32>, tensor<2x6x1xf32>) {
  // PATTERNS-NEXT: %[[T0:.+]] = stablehlo.transpose %[[ARG]], dims = [1, 2, 0] : (tensor<1x?x2xf32>) -> tensor<6x2x1xf32>
  // PATTERNS-NEXT: %[[R0:.+]] = stablehlo.reshape %[[T0]] : (tensor<6x2x1xf32>) -> tensor<1x6x2xf32>
  // PATTERNS-NEXT: %[[T1:.+]] = stablehlo.transpose %[[ARG]], dims = [2, 0, 1] : (tensor<1x?x2xf32>) -> tensor<2x1x6xf32>
  // PATTERNS-NEXT: %[[R1:.+]] = stablehlo.reshape %[[T1]] : (tensor<2x1x6xf32>) -> tensor<2x6x1xf32>
  // PATTERNS-NEXT: return %[[R0]], %[[R1]]
  %0 = stablehlo.transpose %arg0, dims = [1, 2, 0] : (tensor<1x?x2xf32>) -> tensor<6x2x1xf32>
  %1 = stablehlo.reshape %0 : (tensor<6x2x1xf32>) -> tensor<1x6x2xf32>
  %2 = stablehlo.transpose %arg0, dims = [2, 0, 1] : (tensor<1x?x2xf32>) -> tensor<2x1x6xf32>
  %3 = stablehlo.reshape %2 : (tensor<2x1x6xf32>) -> tensor<2x6x1xf32>
  return %1, %3 : tensor<1x6x2xf32>, tensor<2x6x1xf32>
}

// PATTERNS-LABEL: func.func @reshape_transpose_encoding_preserved
// PATTERNS-SAME: (%[[A:.+]]: tensor<1x6x2xf32, #sparse>, %[[B:.+]]: tensor<1x6x2xf32>)
func.func @reshape_transpose_encoding_preserved(%arg0: tensor<1x6x2xf32, #sparse3>, %arg1: tensor<1x6x2xf32>) -> (tensor<1x6x2xf32>, tensor<2x6x1xf32>) {
  // PATTERNS-NEXT: %[[T0:.+]] = stablehlo.transpose %[[A]], dims = [1, 2, 0]
  // PATTERNS-NEXT: %[[R0:.+]] = stablehlo.reshape %[[T0]]
  // PATTERNS-NEXT: %[[T1:.+]] = stablehlo.transpose %[[B]], dims = [2, 0, 1]
  // PATTERNS-NEXT: %[[R1:.+]] = stablehlo.reshape %[[T1]]
  // PATTERNS-NEXT: return %[[R0]], %[[R1]]
  %0 = stablehlo.transpose %arg0, dims = [1, 2, 0] : (tensor<1x6x2xf32, #sparse3>) -> tensor<6x2x1xf32>
  %1 = stablehlo.reshape %0 : (tensor<6x2x1xf32>) -> tensor<1x6x2xf32>
  %2 = stablehlo.transpose %arg1, dims = [2, 0, 1] : (tensor<1x6x2xf32>) -> tensor<2x1x6xf32, #sparse3>
  %3 = stablehlo.reshape %2 : (tensor<2x1x6xf32, #sparse3>) -> tensor<2x6x1xf32>
  return %1, %3 : tensor<1x6x2xf32>, tensor<2x6x1xf32>
}

// PATTERNS-LABEL: func.func @slice_transpose_reshape_like_multi_use
// PATTERNS-SAME: (%[[ARG:.+]]: tensor<1x24x2xf32>, %[[I0:.+]]: tensor<i32>, %[[I1:.+]]: tensor<i32>)
func.func @slice_transpose_reshape_like_multi_use(
    %arg0: tensor<1x24x2xf32>, %i0: tensor<i32>, %i1: tensor<i32>)
    -> (tensor<2x1x1xf32>, tensor<1x24x1xf32>, tensor<2x1x1xf32>) {
  // PATTERNS-NEXT: %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i32>
  // PATTERNS-NEXT: %[[S1:.+]] = stablehlo.slice %[[ARG]] [0:1, 0:1, 0:2] : (tensor<1x24x2xf32>) -> tensor<1x1x2xf32>
  // PATTERNS-NEXT: %[[R1:.+]] = stablehlo.reshape %[[S1]] : (tensor<1x1x2xf32>) -> tensor<2x1x1xf32>
  // PATTERNS-NEXT: %[[S2:.+]] = stablehlo.slice %[[ARG]] [0:1, 0:24, 0:1] : (tensor<1x24x2xf32>) -> tensor<1x24x1xf32>
  // PATTERNS-NEXT: %[[DS:.+]] = stablehlo.dynamic_slice %[[ARG]], %[[C0]], %[[I1]], %[[I0]], sizes = [1, 1, 2] : (tensor<1x24x2xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x1x2xf32>
  // PATTERNS-NEXT: %[[R3:.+]] = stablehlo.reshape %[[DS]] : (tensor<1x1x2xf32>) -> tensor<2x1x1xf32>
  // PATTERNS-NEXT: return %[[R1]], %[[S2]], %[[R3]]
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
// PATTERNS-SAME: (%[[ARG:.+]]: tensor<2x3x4xf32>, %[[I0:.+]]: tensor<i32>)
func.func @slice_transpose_non_reshape_like_preserved(%arg0: tensor<2x3x4xf32>, %i0: tensor<i32>) -> (tensor<1x4x2xf32>, tensor<1x4x2xf32>) {
  // PATTERNS-NEXT: %[[T:.+]] = stablehlo.transpose %[[ARG]], dims = [1, 2, 0] : (tensor<2x3x4xf32>) -> tensor<3x4x2xf32>
  // PATTERNS-NEXT: %[[S:.+]] = stablehlo.slice %[[T]] [0:1, 0:4, 0:2] : (tensor<3x4x2xf32>) -> tensor<1x4x2xf32>
  // PATTERNS-NEXT: %[[DS:.+]] = stablehlo.dynamic_slice %[[T]], %[[I0]], %[[I0]], %[[I0]], sizes = [1, 4, 2]
  // PATTERNS-NEXT: return %[[S]], %[[DS]]
  %t = stablehlo.transpose %arg0, dims = [1, 2, 0] : (tensor<2x3x4xf32>) -> tensor<3x4x2xf32>
  %s = stablehlo.slice %t [0:1, 0:4, 0:2] : (tensor<3x4x2xf32>) -> tensor<1x4x2xf32>
  %ds = stablehlo.dynamic_slice %t, %i0, %i0, %i0, sizes = [1, 4, 2] : (tensor<3x4x2xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x4x2xf32>
  return %s, %ds : tensor<1x4x2xf32>, tensor<1x4x2xf32>
}

// PATTERNS-LABEL: func.func @dynamic_slice_transpose_const_negative_and_unsigned
// PATTERNS-SAME: (%[[ARG:.+]]: tensor<1x4x2xf32>)
func.func @dynamic_slice_transpose_const_negative_and_unsigned(%arg0: tensor<1x4x2xf32>) -> (tensor<2x4x1xf32>, tensor<2x1x1xf32>, tensor<2x1x1xf32>) {
  // PATTERNS-NEXT: %[[CN:.+]] = stablehlo.constant dense<-1> : tensor<i32>
  // PATTERNS-NEXT: %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i32>
  // PATTERNS-NEXT: %[[U2:.+]] = stablehlo.constant dense<2> : tensor<ui2>
  // PATTERNS-NEXT: %[[U0:.+]] = stablehlo.constant dense<0> : tensor<ui2>
  // PATTERNS-NEXT: %[[T:.+]] = stablehlo.transpose %[[ARG]], dims = [2, 1, 0] : (tensor<1x4x2xf32>) -> tensor<2x4x1xf32>
  // PATTERNS-NEXT: %[[DS0:.+]] = stablehlo.dynamic_slice %[[ARG]], %[[C0]], %[[CN]], %[[C0]], sizes = [1, 1, 2]
  // PATTERNS-NEXT: %[[R0:.+]] = stablehlo.reshape %[[DS0]] : (tensor<1x1x2xf32>) -> tensor<2x1x1xf32>
  // PATTERNS-NEXT: %[[DS1:.+]] = stablehlo.dynamic_slice %[[ARG]], %[[U0]], %[[U2]], %[[U0]], sizes = [1, 1, 2]
  // PATTERNS-NEXT: %[[R1:.+]] = stablehlo.reshape %[[DS1]] : (tensor<1x1x2xf32>) -> tensor<2x1x1xf32>
  // PATTERNS-NEXT: return %[[T]], %[[R0]], %[[R1]]
  %c_neg = stablehlo.constant dense<-1> : tensor<i32>
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %u2 = stablehlo.constant dense<2> : tensor<ui2>
  %u0 = stablehlo.constant dense<0> : tensor<ui2>
  %t = stablehlo.transpose %arg0, dims = [2, 1, 0] : (tensor<1x4x2xf32>) -> tensor<2x4x1xf32>
  %ds0 = stablehlo.dynamic_slice %t, %c0, %c_neg, %c0, sizes = [2, 1, 1] : (tensor<2x4x1xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x1x1xf32>
  %ds1 = stablehlo.dynamic_slice %t, %u0, %u2, %u0, sizes = [2, 1, 1] : (tensor<2x4x1xf32>, tensor<ui2>, tensor<ui2>, tensor<ui2>) -> tensor<2x1x1xf32>
  return %t, %ds0, %ds1 : tensor<2x4x1xf32>, tensor<2x1x1xf32>, tensor<2x1x1xf32>
}

// PATTERNS-LABEL: func.func @slice_transpose_preserves_shardings
// PATTERNS-SAME: (%[[A:.+]]: tensor<1x24x2xf32>, %[[B:.+]]: tensor<1x24x2xf32>, %[[C:.+]]: tensor<1x2xf32>, %[[I0:.+]]: tensor<i32>, %[[I1:.+]]: tensor<i32>)
func.func @slice_transpose_preserves_shardings(
    %arg0: tensor<1x24x2xf32>, %arg1: tensor<1x24x2xf32>,
    %arg2: tensor<1x2xf32>, %i0: tensor<i32>, %i1: tensor<i32>)
    -> (tensor<2x1x1xf32>, tensor<1x24x1xf32>, tensor<2x1xf32>, tensor<2x1x1xf32>, tensor<1x24x1xf32>) {
  // PATTERNS-NEXT: %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i32>
  // PATTERNS-NEXT: %[[S0:.+]] = stablehlo.slice %[[A]] [0:1, 0:1, 0:2] : (tensor<1x24x2xf32>) -> tensor<1x1x2xf32>
  // PATTERNS-NEXT: %[[R0:.+]] = stablehlo.reshape %[[S0]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}, {}]>]>} : (tensor<1x1x2xf32>) -> tensor<2x1x1xf32>
  // PATTERNS-NEXT: %[[S1:.+]] = stablehlo.slice %[[B]] [0:1, 0:24, 0:1] {mhlo.sharding = "{replicated}"} : (tensor<1x24x2xf32>) -> tensor<1x24x1xf32>
  // PATTERNS-NEXT: %[[R2:.+]] = stablehlo.reshape %[[C]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<1x2xf32>) -> tensor<2x1xf32>
  // PATTERNS-NEXT: %[[DS0:.+]] = stablehlo.dynamic_slice %[[A]], %[[C0]], %[[I1]], %[[I0]], sizes = [1, 1, 2] : (tensor<1x24x2xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x1x2xf32>
  // PATTERNS-NEXT: %[[R3:.+]] = stablehlo.reshape %[[DS0]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}, {}]>]>} : (tensor<1x1x2xf32>) -> tensor<2x1x1xf32>
  // PATTERNS-NEXT: %[[DS1:.+]] = stablehlo.dynamic_slice %[[B]], %[[C0]], %[[C0]], %[[I0]], sizes = [1, 24, 1] {mhlo.sharding = "{replicated}"} : (tensor<1x24x2xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x24x1xf32>
  // PATTERNS-NEXT: return %[[R0]], %[[S1]], %[[R2]], %[[R3]], %[[DS1]]
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %t0 = stablehlo.transpose %arg0, dims = [2, 1, 0] : (tensor<1x24x2xf32>) -> tensor<2x24x1xf32>
  %s0 = stablehlo.slice %t0 [0:2, 0:1, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}, {}]>]>} : (tensor<2x24x1xf32>) -> tensor<2x1x1xf32>
  %t1 = stablehlo.transpose %arg1, dims = [2, 1, 0] : (tensor<1x24x2xf32>) -> tensor<2x24x1xf32>
  %s1 = stablehlo.slice %t1 [0:1, 0:24, 0:1] {mhlo.sharding = "{replicated}"} : (tensor<2x24x1xf32>) -> tensor<1x24x1xf32>
  %t2 = stablehlo.transpose %arg2, dims = [1, 0] : (tensor<1x2xf32>) -> tensor<2x1xf32>
  %s2 = stablehlo.slice %t2 [0:2, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<2x1xf32>) -> tensor<2x1xf32>
  %ds0 = stablehlo.dynamic_slice %t0, %i0, %i1, %c0, sizes = [2, 1, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}, {}]>]>} : (tensor<2x24x1xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x1x1xf32>
  %ds1 = stablehlo.dynamic_slice %t1, %i0, %c0, %c0, sizes = [1, 24, 1] {mhlo.sharding = "{replicated}"} : (tensor<2x24x1xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x24x1xf32>
  return %s0, %s1, %s2, %ds0, %ds1 : tensor<2x1x1xf32>, tensor<1x24x1xf32>, tensor<2x1xf32>, tensor<2x1x1xf32>, tensor<1x24x1xf32>
}

// PATTERNS-LABEL: func.func @slice_transpose_full_extent_sharding
// PATTERNS-SAME: (%[[A:.+]]: tensor<1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}, %[[B:.+]]: tensor<1x1xf32> {mhlo.sharding = "{replicated}"}, %[[C:.+]]: tensor<1x1xf32>, %[[D:.+]]: tensor<1x1xf32>)
func.func @slice_transpose_full_extent_sharding(
    %arg0: tensor<1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
    %arg1: tensor<1x1xf32> {mhlo.sharding = "{replicated}"},
    %arg2: tensor<1x1xf32>,
    %arg3: tensor<1x1xf32>)
    -> (tensor<1x1xf32>, tensor<1x1xf32>, tensor<1x1xf32>, tensor<1x1xf32>) {
  // PATTERNS-NEXT: %[[T2:.+]] = stablehlo.transpose %[[C]], dims = [1, 0]
  // PATTERNS-NEXT: %[[S2:.+]] = stablehlo.slice %[[T2]] [0:1, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>}
  // PATTERNS-NEXT: %[[T3:.+]] = stablehlo.transpose %[[D]], dims = [1, 0]
  // PATTERNS-NEXT: %[[S3:.+]] = stablehlo.slice %[[T3]] [0:1, 0:1] {mhlo.sharding = "{replicated}"}
  // PATTERNS-NEXT: return %[[A]], %[[B]], %[[S2]], %[[S3]]
  %t0 = stablehlo.transpose %arg0, dims = [1, 0] : (tensor<1x1xf32>) -> tensor<1x1xf32>
  %s0 = stablehlo.slice %t0 [0:1, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<1x1xf32>) -> tensor<1x1xf32>
  %t1 = stablehlo.transpose %arg1, dims = [1, 0] : (tensor<1x1xf32>) -> tensor<1x1xf32>
  %s1 = stablehlo.slice %t1 [0:1, 0:1] {mhlo.sharding = "{replicated}"} : (tensor<1x1xf32>) -> tensor<1x1xf32>
  %t2 = stablehlo.transpose %arg2, dims = [1, 0] : (tensor<1x1xf32>) -> tensor<1x1xf32>
  %s2 = stablehlo.slice %t2 [0:1, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<1x1xf32>) -> tensor<1x1xf32>
  %t3 = stablehlo.transpose %arg3, dims = [1, 0] : (tensor<1x1xf32>) -> tensor<1x1xf32>
  %s3 = stablehlo.slice %t3 [0:1, 0:1] {mhlo.sharding = "{replicated}"} : (tensor<1x1xf32>) -> tensor<1x1xf32>
  return %s0, %s1, %s2, %s3 : tensor<1x1xf32>, tensor<1x1xf32>, tensor<1x1xf32>, tensor<1x1xf32>
}

// PATTERNS-LABEL: func.func @slice_transpose_full_extent_non_entry_block_arg
func.func @slice_transpose_full_extent_non_entry_block_arg(
    %arg0: tensor<1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>, mhlo.sharding = "{replicated}"},
    %arg1: tensor<1x1xf32>,
    %cond: i1) -> (tensor<1x1xf32>, tensor<1x1xf32>) {
  cf.cond_br %cond, ^bb1(%arg0 : tensor<1x1xf32>), ^bb1(%arg1 : tensor<1x1xf32>)
// PATTERNS: ^{{.+}}(%[[B0:.+]]: tensor<1x1xf32>):
^bb1(%b0: tensor<1x1xf32>):
  // PATTERNS-NEXT: %[[T0:.+]] = stablehlo.transpose %[[B0]], dims = [1, 0]
  // PATTERNS-NEXT: %[[S0:.+]] = stablehlo.slice %[[T0]] [0:1, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>}
  // PATTERNS-NEXT: %[[T1:.+]] = stablehlo.transpose %[[B0]], dims = [1, 0]
  // PATTERNS-NEXT: %[[S1:.+]] = stablehlo.slice %[[T1]] [0:1, 0:1] {mhlo.sharding = "{replicated}"}
  // PATTERNS-NEXT: return %[[S0]], %[[S1]]
  %t0 = stablehlo.transpose %b0, dims = [1, 0] : (tensor<1x1xf32>) -> tensor<1x1xf32>
  %s0 = stablehlo.slice %t0 [0:1, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<1x1xf32>) -> tensor<1x1xf32>
  %t1 = stablehlo.transpose %b0, dims = [1, 0] : (tensor<1x1xf32>) -> tensor<1x1xf32>
  %s1 = stablehlo.slice %t1 [0:1, 0:1] {mhlo.sharding = "{replicated}"} : (tensor<1x1xf32>) -> tensor<1x1xf32>
  return %s0, %s1 : tensor<1x1xf32>, tensor<1x1xf32>
}

// PATTERNS-LABEL: func.func @slice_transpose_cross_block_preserved
// PATTERNS-SAME: (%[[ARG:.+]]: tensor<1x24x2xf32>, %[[COND:.+]]: i1)
func.func @slice_transpose_cross_block_preserved(%arg0: tensor<1x24x2xf32>, %cond: i1) -> tensor<2x1x1xf32> {
  // PATTERNS: %[[T:.+]] = stablehlo.transpose %[[ARG]], dims = [2, 1, 0]
  // PATTERNS-NEXT: cf.cond_br %[[COND]], ^{{.+}}, ^{{.+}}
  %t = stablehlo.transpose %arg0, dims = [2, 1, 0] : (tensor<1x24x2xf32>) -> tensor<2x24x1xf32>
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  // PATTERNS: %[[S:.+]] = stablehlo.slice %[[T]] [0:2, 0:1, 0:1]
  // PATTERNS-NEXT: return %[[S]]
  %s = stablehlo.slice %t [0:2, 0:1, 0:1] : (tensor<2x24x1xf32>) -> tensor<2x1x1xf32>
  return %s : tensor<2x1x1xf32>
^bb2:
  %c = stablehlo.constant dense<0.0> : tensor<2x1x1xf32>
  return %c : tensor<2x1x1xf32>
}

// UPWARD-LABEL: func.func @cancel_roundtrip_transpose_and_unit_slice
// UPWARD-SAME: (%[[ARG:.+]]: tensor<1x38x62xf32>)
// OPT-LABEL: func.func @cancel_roundtrip_transpose_and_unit_slice
// OPT-SAME: (%[[ARG:.+]]: tensor<1x38x62xf32>)
func.func @cancel_roundtrip_transpose_and_unit_slice(%arg0: tensor<1x38x62xf32>) -> (tensor<1x24x2xf32>, tensor<2x1x1xf32>) {
  // UPWARD-NEXT: %[[A:.+]] = stablehlo.slice %[[ARG]] [0:1, 7:31, 11:13] : (tensor<1x38x62xf32>) -> tensor<1x24x2xf32>
  // UPWARD-NEXT: %[[B:.+]] = stablehlo.slice %[[ARG]] [0:1, 7:8, 11:13] : (tensor<1x38x62xf32>) -> tensor<1x1x2xf32>
  // UPWARD-NEXT: %[[R:.+]] = stablehlo.reshape %[[B]] : (tensor<1x1x2xf32>) -> tensor<2x1x1xf32>
  // UPWARD-NEXT: return %[[A]], %[[R]]
  // OPT-NEXT: %[[A:.+]] = stablehlo.slice %[[ARG]] [0:1, 7:31, 11:13] : (tensor<1x38x62xf32>) -> tensor<1x24x2xf32>
  // OPT-NEXT: %[[B:.+]] = stablehlo.slice %[[ARG]] [0:1, 7:8, 11:13] : (tensor<1x38x62xf32>) -> tensor<1x1x2xf32>
  // OPT-NEXT: %[[R:.+]] = stablehlo.reshape %[[B]] : (tensor<1x1x2xf32>) -> tensor<2x1x1xf32>
  // OPT-NEXT: return %[[A]], %[[R]]
  %s0 = stablehlo.slice %arg0 [0:1, 7:31, 11:13] : (tensor<1x38x62xf32>) -> tensor<1x24x2xf32>
  %t0 = stablehlo.transpose %s0, dims = [2, 0, 1] : (tensor<1x24x2xf32>) -> tensor<2x1x24xf32>
  %r0 = stablehlo.reshape %t0 : (tensor<2x1x24xf32>) -> tensor<2x24x1xf32>
  %t1 = stablehlo.transpose %r0, dims = [2, 1, 0] : (tensor<2x24x1xf32>) -> tensor<1x24x2xf32>
  %s1 = stablehlo.slice %r0 [0:2, 0:1, 0:1] : (tensor<2x24x1xf32>) -> tensor<2x1x1xf32>
  return %t1, %s1 : tensor<1x24x2xf32>, tensor<2x1x1xf32>
}
