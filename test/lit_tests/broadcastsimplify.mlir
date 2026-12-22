// RUN: enzymexlamlir-opt --enzyme-hlo-opt %s | FileCheck %s --check-prefixes=CHECK,DEFAULT
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(enzyme-hlo-opt{max_constant_expansion=1})" %s | FileCheck %s --check-prefixes=CHECK,NOEXP

func.func @r(%5017: tensor<1xf32>) -> tensor<1x3056xf32> {
  %5028 = stablehlo.broadcast_in_dim %5017, dims = [1] : (tensor<1xf32>) -> tensor<1x3056xf32> 
  return %5028 : tensor<1x3056xf32>
}

// CHECK:  func.func @r(%arg0: tensor<1xf32>) -> tensor<1x3056xf32> {
// CHECK-NEXT:    %0 = stablehlo.broadcast_in_dim %arg0, dims = [0] : (tensor<1xf32>) -> tensor<1x3056xf32>
// CHECK-NEXT:    return %0 : tensor<1x3056xf32>
// CHECK-NEXT:  }

sdy.mesh @mesh = <["x"=2, "y"=2]>

// A broadcast too large to fold into a constant drops the dimension that its
// constant operand does not vary along, and keeps its sdy.sharding.
func.func @invariant_dim() -> tensor<4x2x512xi64> {
  %c = stablehlo.constant dense<[[10, 10], [10, 10], [20, 20], [35, 35]]> : tensor<4x2xi64>
  %b = stablehlo.broadcast_in_dim %c, dims = [0, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}, {"y"}]>]>} : (tensor<4x2xi64>) -> tensor<4x2x512xi64>
  return %b : tensor<4x2x512xi64>
}
// CHECK-LABEL: func.func @invariant_dim()
// CHECK-NEXT:    %[[C:.+]] = stablehlo.constant dense<[10, 10, 20, 35]> : tensor<4xi64>
// CHECK-NEXT:    %[[B:.+]] = stablehlo.broadcast_in_dim %[[C]], dims = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}, {"y"}]>]>} : (tensor<4xi64>) -> tensor<4x2x512xi64>
// CHECK-NEXT:    return %[[B]]

// Dropping an outer invariant dimension with permuted broadcast dimensions.
func.func @invariant_outer_dim_permuted() -> tensor<4x512x2xi64> {
  %c = stablehlo.constant dense<[[10, 10, 20, 35], [10, 10, 20, 35]]> : tensor<2x4xi64>
  %b = stablehlo.broadcast_in_dim %c, dims = [2, 0] : (tensor<2x4xi64>) -> tensor<4x512x2xi64>
  return %b : tensor<4x512x2xi64>
}
// CHECK-LABEL: func.func @invariant_outer_dim_permuted()
// CHECK-NEXT:    %[[C:.+]] = stablehlo.constant dense<[10, 10, 20, 35]> : tensor<4xi64>
// CHECK-NEXT:    %[[B:.+]] = stablehlo.broadcast_in_dim %[[C]], dims = [0] : (tensor<4xi64>) -> tensor<4x512x2xi64>
// CHECK-NEXT:    return %[[B]]

// Negative test: the elements vary along both dimensions.
func.func @no_invariant_dim() -> tensor<4x2x512xi64> {
  %c = stablehlo.constant dense<[[10, 11], [10, 11], [20, 21], [35, 36]]> : tensor<4x2xi64>
  %b = stablehlo.broadcast_in_dim %c, dims = [0, 1] : (tensor<4x2xi64>) -> tensor<4x2x512xi64>
  return %b : tensor<4x2x512xi64>
}
// CHECK-LABEL: func.func @no_invariant_dim()
// CHECK:         stablehlo.broadcast_in_dim %{{.+}}, dims = [0, 1] : (tensor<4x2xi64>) -> tensor<4x2x512xi64>

// Floating-point constants also drop dimensions they do not vary along, using
// bitwise equality so -0.0 and +0.0 remain distinct.
func.func @invariant_dim_float() -> tensor<4x2x512xf32> {
  %c = stablehlo.constant dense<[[1.0, 1.0], [1.0, 1.0], [2.0, 2.0], [3.5, 3.5]]> : tensor<4x2xf32>
  %b = stablehlo.broadcast_in_dim %c, dims = [0, 1] : (tensor<4x2xf32>) -> tensor<4x2x512xf32>
  return %b : tensor<4x2x512xf32>
}
// CHECK-LABEL: func.func @invariant_dim_float()
// CHECK-NEXT:    %[[C:.+]] = stablehlo.constant dense<[1.000000e+00, 1.000000e+00, 2.000000e+00, 3.500000e+00]> : tensor<4xf32>
// CHECK-NEXT:    %[[B:.+]] = stablehlo.broadcast_in_dim %[[C]], dims = [0] : (tensor<4xf32>) -> tensor<4x2x512xf32>
// CHECK-NEXT:    return %[[B]]

// Negative test: -0.0 and +0.0 differ bitwise, so the dimension is kept.
func.func @invariant_dim_float_signed_zero() -> tensor<2x2x512xf32> {
  %c = stablehlo.constant dense<[[0.0, -0.0], [1.0, 1.0]]> : tensor<2x2xf32>
  %b = stablehlo.broadcast_in_dim %c, dims = [0, 1] : (tensor<2x2xf32>) -> tensor<2x2x512xf32>
  return %b : tensor<2x2x512xf32>
}
// CHECK-LABEL: func.func @invariant_dim_float_signed_zero()
// CHECK:         stablehlo.broadcast_in_dim %{{.+}}, dims = [0, 1] : (tensor<2x2xf32>) -> tensor<2x2x512xf32>

// Unsorted broadcast dimensions on a small constant are canonicalized to
// ascending order by transposing the constant.
func.func @sort_constant_broadcast_dims() -> tensor<10x3x2x256xi32> {
  %c = stablehlo.constant dense<[[1, 2, 3], [4, 5, 6]]> : tensor<2x3xi32>
  %b = stablehlo.broadcast_in_dim %c, dims = [2, 1] : (tensor<2x3xi32>) -> tensor<10x3x2x256xi32>
  return %b : tensor<10x3x2x256xi32>
}
// CHECK-LABEL: func.func @sort_constant_broadcast_dims()
// CHECK-NEXT:    %[[C:.+]] = stablehlo.constant dense<[{{\[}}1, 4], [2, 5], [3, 6]]> : tensor<3x2xi32>
// CHECK-NEXT:    %[[B:.+]] = stablehlo.broadcast_in_dim %[[C]], dims = [1, 2] : (tensor<3x2xi32>) -> tensor<10x3x2x256xi32>
// CHECK-NEXT:    return %[[B]]

// Unit (invariant) dimensions are dropped while sorting the remaining
// broadcast dimensions into ascending order.
func.func @drop_unit_and_sort_constant_broadcast_dims() -> tensor<10x3x1x2x256xi32> {
  %c = stablehlo.constant dense<[[[1, 2, 3]], [[4, 5, 6]]]> : tensor<2x1x3xi32>
  %b = stablehlo.broadcast_in_dim %c, dims = [3, 2, 1] : (tensor<2x1x3xi32>) -> tensor<10x3x1x2x256xi32>
  return %b : tensor<10x3x1x2x256xi32>
}
// CHECK-LABEL: func.func @drop_unit_and_sort_constant_broadcast_dims()
// CHECK-NEXT:    %[[C:.+]] = stablehlo.constant dense<[{{\[}}1, 4], [2, 5], [3, 6]]> : tensor<3x2xi32>
// CHECK-NEXT:    %[[B:.+]] = stablehlo.broadcast_in_dim %[[C]], dims = [1, 3] : (tensor<3x2xi32>) -> tensor<10x3x1x2x256xi32>
// CHECK-NEXT:    return %[[B]]

// Negative test: distinct NaN payloads differ bitwise, so the dimension stays.
func.func @invariant_dim_float_distinct_nan() -> tensor<2x2x512xf32> {
  %c = stablehlo.constant dense<[[0x7FC00000, 0x7FC00001], [1.0, 1.0]]> : tensor<2x2xf32>
  %b = stablehlo.broadcast_in_dim %c, dims = [0, 1] : (tensor<2x2xf32>) -> tensor<2x2x512xf32>
  return %b : tensor<2x2x512xf32>
}
// CHECK-LABEL: func.func @invariant_dim_float_distinct_nan()
// CHECK:         stablehlo.broadcast_in_dim %{{.+}}, dims = [0, 1] : (tensor<2x2xf32>) -> tensor<2x2x512xf32>

// Complex constants are handled like the others: an element is the pair of
// its parts.
func.func @drop_unit_and_sort_constant_broadcast_dims_complex() -> tensor<10x3x1x2x256xcomplex<f32>> {
  %c = stablehlo.constant dense<[[[(1.0, -1.0), (2.0, -2.0), (3.0, -3.0)]], [[(4.0, -4.0), (5.0, -5.0), (6.0, -6.0)]]]> : tensor<2x1x3xcomplex<f32>>
  %b = stablehlo.broadcast_in_dim %c, dims = [3, 2, 1] : (tensor<2x1x3xcomplex<f32>>) -> tensor<10x3x1x2x256xcomplex<f32>>
  return %b : tensor<10x3x1x2x256xcomplex<f32>>
}
// CHECK-LABEL: func.func @drop_unit_and_sort_constant_broadcast_dims_complex()
// CHECK-NEXT:    %[[C:.+]] = stablehlo.constant dense<[{{\[}}(1.000000e+00,-1.000000e+00), (4.000000e+00,-4.000000e+00)], [(2.000000e+00,-2.000000e+00), (5.000000e+00,-5.000000e+00)], [(3.000000e+00,-3.000000e+00), (6.000000e+00,-6.000000e+00)]]> : tensor<3x2xcomplex<f32>>
// CHECK-NEXT:    %[[B:.+]] = stablehlo.broadcast_in_dim %[[C]], dims = [1, 3] : (tensor<3x2xcomplex<f32>>) -> tensor<10x3x1x2x256xcomplex<f32>>
// CHECK-NEXT:    return %[[B]]

// Negative test: the imaginary parts 0.0 and -0.0 differ bitwise, so the
// dimension is kept.
func.func @invariant_dim_complex_signed_zero() -> tensor<2x2x512xcomplex<f32>> {
  %c = stablehlo.constant dense<[[(1.0, 0.0), (1.0, -0.0)], [(2.0, 0.0), (2.0, 0.0)]]> : tensor<2x2xcomplex<f32>>
  %b = stablehlo.broadcast_in_dim %c, dims = [0, 1] : (tensor<2x2xcomplex<f32>>) -> tensor<2x2x512xcomplex<f32>>
  return %b : tensor<2x2x512xcomplex<f32>>
}
// CHECK-LABEL: func.func @invariant_dim_complex_signed_zero()
// CHECK:         stablehlo.broadcast_in_dim %{{.+}}, dims = [0, 1] : (tensor<2x2xcomplex<f32>>) -> tensor<2x2x512xcomplex<f32>>

// Non-constant elementwise DAG feeding broadcast_in_dim drops the invariant
// dimension while preserving sdy.sharding on the broadcast.
func.func @invariant_dim_elementwise_dag_sharding() -> tensor<64x30x16xi64> {
  %iota = stablehlo.iota dim = 0 : tensor<64x30xi64>
  %c1 = stablehlo.constant dense<1> : tensor<64x30xi64>
  %c2 = stablehlo.constant dense<2> : tensor<64x30xi64>
  %c472384 = stablehlo.constant dense<472384> : tensor<64x30xi64>
  %max = stablehlo.maximum %iota, %c1 : tensor<64x30xi64>
  %add = stablehlo.add %max, %c2 : tensor<64x30xi64>
  %mul = stablehlo.multiply %add, %c472384 : tensor<64x30xi64>
  %b = stablehlo.broadcast_in_dim %mul, dims = [0, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}, {"y"}]>]>} : (tensor<64x30xi64>) -> tensor<64x30x16xi64>
  return %b : tensor<64x30x16xi64>
}
// CHECK-LABEL: func.func @invariant_dim_elementwise_dag_sharding()
// NOEXP-DAG:     %[[C1:.+]] = stablehlo.constant dense<1> : tensor<64xi64>
// NOEXP-DAG:     %[[C2:.+]] = stablehlo.constant dense<2> : tensor<64xi64>
// NOEXP-DAG:     %[[CS:.+]] = stablehlo.constant dense<472384> : tensor<64xi64>
// NOEXP:         %[[I:.+]] = stablehlo.iota dim = 0 : tensor<64xi64>
// NOEXP:         %[[MAX:.+]] = stablehlo.maximum %[[I]], %[[C1]] : tensor<64xi64>
// NOEXP:         %[[ADD:.+]] = stablehlo.add %[[MAX]], %[[C2]] : tensor<64xi64>
// NOEXP:         %[[MUL:.+]] = stablehlo.multiply %[[ADD]], %[[CS]] : tensor<64xi64>
// NOEXP:         %[[B:.+]] = stablehlo.broadcast_in_dim %[[MUL]], dims = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}, {"y"}]>]>} : (tensor<64xi64>) -> tensor<64x30x16xi64>
// NOEXP:         return %[[B]]
// DEFAULT:       %[[B:.+]] = stablehlo.broadcast_in_dim %{{.+}}, dims = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}, {"y"}]>]>} : (tensor<64xi64>) -> tensor<64x30x16xi64>
// DEFAULT:       return %[[B]]

// Multi-use DAG root: the broadcast shrinks to the varying dimension while the
// other user keeps the original 2D result.
func.func @invariant_dim_elementwise_dag_multi_use() -> (tensor<64x30x16xi64>, tensor<64x30xi64>) {
  %iota = stablehlo.iota dim = 0 : tensor<64x30xi64>
  %c1 = stablehlo.constant dense<1> : tensor<64x30xi64>
  %max = stablehlo.maximum %iota, %c1 : tensor<64x30xi64>
  %b = stablehlo.broadcast_in_dim %max, dims = [0, 1] : (tensor<64x30xi64>) -> tensor<64x30x16xi64>
  return %b, %max : tensor<64x30x16xi64>, tensor<64x30xi64>
}
// CHECK-LABEL: func.func @invariant_dim_elementwise_dag_multi_use()
// NOEXP:         %[[I1D:.+]] = stablehlo.iota dim = 0 : tensor<64xi64>
// NOEXP:         %[[MAX1D:.+]] = stablehlo.maximum %[[I1D]], %{{.+}} : tensor<64xi64>
// NOEXP:         %[[B:.+]] = stablehlo.broadcast_in_dim %[[MAX1D]], dims = [0] : (tensor<64xi64>) -> tensor<64x30x16xi64>
// NOEXP:         return %[[B]], %{{.+}} : tensor<64x30x16xi64>, tensor<64x30xi64>
// DEFAULT:       %[[B:.+]] = stablehlo.broadcast_in_dim %{{.+}}, dims = [0] : (tensor<64xi64>) -> tensor<64x30x16xi64>
// DEFAULT:       return %[[B]], %{{.+}} : tensor<64x30x16xi64>, tensor<64x30xi64>

// The kept dimension becomes the first one, and a shared op is recomputed
// once, with its inherent attributes.
func.func @invariant_leading_dim_elementwise_dag() -> tensor<16x30x64xi64> {
  %iota = stablehlo.iota dim = 1 : tensor<30x64xi64>
  %c1 = stablehlo.constant dense<1> : tensor<30x64xi64>
  %c40 = stablehlo.constant dense<40> : tensor<30x64xi64>
  %inc = stablehlo.add %iota, %c1 : tensor<30x64xi64>
  %sq = stablehlo.multiply %inc, %inc : tensor<30x64xi64>
  %lt = stablehlo.compare LT, %sq, %c40 : (tensor<30x64xi64>, tensor<30x64xi64>) -> tensor<30x64xi1>
  %sel = stablehlo.select %lt, %sq, %inc : tensor<30x64xi1>, tensor<30x64xi64>
  %out = stablehlo.broadcast_in_dim %sel, dims = [1, 2] : (tensor<30x64xi64>) -> tensor<16x30x64xi64>
  return %out : tensor<16x30x64xi64>
}
// CHECK-LABEL: func.func @invariant_leading_dim_elementwise_dag()
// NOEXP:         %[[I:.+]] = stablehlo.iota dim = 0 : tensor<64xi64>
// NOEXP:         %[[INC:.+]] = stablehlo.add %[[I]], %{{.+}} : tensor<64xi64>
// NOEXP:         %[[SQ:.+]] = stablehlo.multiply %[[INC]], %[[INC]]
// NOEXP:         %[[LT:.+]] = stablehlo.compare LT, %[[SQ]], %{{.+}} : (tensor<64xi64>, tensor<64xi64>) -> tensor<64xi1>
// NOEXP:         %[[SEL:.+]] = stablehlo.select %[[LT]], %[[SQ]], %[[INC]] : tensor<64xi1>, tensor<64xi64>
// NOEXP:         %[[OUT:.+]] = stablehlo.broadcast_in_dim %[[SEL]], dims = [2] : (tensor<64xi64>) -> tensor<16x30x64xi64>
// NOEXP:         return %[[OUT]]
// DEFAULT:       %[[OUT:.+]] = stablehlo.broadcast_in_dim %{{.+}}, dims = [2] : (tensor<64xi64>) -> tensor<16x30x64xi64>
// DEFAULT:       return %[[OUT]]

// Results of analyses cached on the ops do not prevent dropping the dimension,
// and the ops recomputed without it do not keep them.
func.func @invariant_dim_elementwise_dag_analysis_attr() -> tensor<64x30x16xi64> {
  %iota = stablehlo.iota dim = 0 : tensor<64x30xi64>
  %c1 = stablehlo.constant {enzymexla.non_negative = [#enzymexla.guaranteed<GUARANTEED>]} dense<1> : tensor<64x30xi64>
  %max = stablehlo.maximum %iota, %c1 {enzymexla.non_negative = [#enzymexla.guaranteed<GUARANTEED>]} : tensor<64x30xi64>
  %b = stablehlo.broadcast_in_dim %max, dims = [0, 1] : (tensor<64x30xi64>) -> tensor<64x30x16xi64>
  return %b : tensor<64x30x16xi64>
}
// CHECK-LABEL: func.func @invariant_dim_elementwise_dag_analysis_attr()
// NOEXP:         %[[C1:.+]] = stablehlo.constant dense<1> : tensor<64xi64>
// NOEXP:         %[[I:.+]] = stablehlo.iota dim = 0 : tensor<64xi64>
// NOEXP:         %[[MAX:.+]] = stablehlo.maximum %[[I]], %[[C1]] : tensor<64xi64>
// NOEXP:         %[[B:.+]] = stablehlo.broadcast_in_dim %[[MAX]], dims = [0] : (tensor<64xi64>) -> tensor<64x30x16xi64>
// NOEXP:         return %[[B]]
// DEFAULT:       %[[B:.+]] = stablehlo.broadcast_in_dim %{{.+}}, dims = [0] : (tensor<64xi64>) -> tensor<64x30x16xi64>
// DEFAULT:       return %[[B]]

// Negative test: interior op with sdy.sharding must not drop dimensions.
func.func @invariant_dim_elementwise_dag_interior_sharding_kept() -> tensor<64x30x16xi64> {
  %iota = stablehlo.iota dim = 0 : tensor<64x30xi64>
  %c1 = stablehlo.constant dense<1> : tensor<64x30xi64>
  %max = stablehlo.maximum %iota, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<64x30xi64>
  %b = stablehlo.broadcast_in_dim %max, dims = [0, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}, {}]>]>} : (tensor<64x30xi64>) -> tensor<64x30x16xi64>
  return %b : tensor<64x30x16xi64>
}
// CHECK-LABEL: func.func @invariant_dim_elementwise_dag_interior_sharding_kept()
// CHECK:         stablehlo.maximum %{{.+}}, %{{.+}} {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<64x30xi64>
// CHECK:         stablehlo.broadcast_in_dim %{{.+}}, dims = [0, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}, {}]>]>} : (tensor<64x30xi64>) -> tensor<64x30x16xi64>

// Negative test: both operand dimensions vary.
func.func @invariant_dim_elementwise_dag_all_dims_vary() -> tensor<64x30x16xi64> {
  %i0 = stablehlo.iota dim = 0 : tensor<64x30xi64>
  %i1 = stablehlo.iota dim = 1 : tensor<64x30xi64>
  %sum = stablehlo.add %i0, %i1 : tensor<64x30xi64>
  %b = stablehlo.broadcast_in_dim %sum, dims = [0, 1] : (tensor<64x30xi64>) -> tensor<64x30x16xi64>
  return %b : tensor<64x30x16xi64>
}
// CHECK-LABEL: func.func @invariant_dim_elementwise_dag_all_dims_vary()
// CHECK:         stablehlo.broadcast_in_dim %{{.+}}, dims = [0, 1] : (tensor<64x30xi64>) -> tensor<64x30x16xi64>

// Negative test: external block argument of full shape varies along all dims.
func.func @invariant_dim_elementwise_dag_block_arg(%arg0: tensor<64x30xi64>) -> tensor<64x30x16xi64> {
  %c1 = stablehlo.constant dense<1> : tensor<64x30xi64>
  %add = stablehlo.add %arg0, %c1 : tensor<64x30xi64>
  %b = stablehlo.broadcast_in_dim %add, dims = [0, 1] : (tensor<64x30xi64>) -> tensor<64x30x16xi64>
  return %b : tensor<64x30x16xi64>
}
// CHECK-LABEL: func.func @invariant_dim_elementwise_dag_block_arg(
// CHECK:         stablehlo.broadcast_in_dim %{{.+}}, dims = [0, 1] : (tensor<64x30xi64>) -> tensor<64x30x16xi64>

// End-to-end 3D clamped-iota gather elimination when the z-axis index is
// computed on a 2D tile above broadcast_in_dim + reshape and delinearized via
// divide/remainder (eliminated even when max_constant_expansion=1).
func.func @invariant_dim_delinearized_clamped_gather(%arg0: tensor<70x488x968xf32>) -> (tensor<64x480x960xf32>, tensor<64x480x960xf32>) {
  %c968 = stablehlo.constant dense<968> : tensor<64x480x960x1xi64>
  %c3873 = stablehlo.constant dense<3873> : tensor<64x480x960x1xi64>
  %c1 = stablehlo.constant dense<1> : tensor<64x30xi64>
  %c2 = stablehlo.constant dense<2> : tensor<64x30xi64>
  %c64 = stablehlo.constant dense<64> : tensor<64x30xi64>
  %c472384_small = stablehlo.constant dense<472384> : tensor<64x30xi64>
  %c3 = stablehlo.constant dense<3> : tensor<64x480x960x1xi64>
  %c488 = stablehlo.constant dense<488> : tensor<64x480x960x1xi64>
  %c472384 = stablehlo.constant dense<472384> : tensor<64x480x960x1xi64>

  %ik = stablehlo.iota dim = 0 : tensor<64x30xi64>
  %ix = stablehlo.iota dim = 2 : tensor<64x480x960x1xi64>
  %iy = stablehlo.iota dim = 1 : tensor<64x480x960x1xi64>
  %y968 = stablehlo.multiply %iy, %c968 : tensor<64x480x960x1xi64>
  %yx = stablehlo.add %y968, %ix : tensor<64x480x960x1xi64>
  %yx_off = stablehlo.add %yx, %c3873 : tensor<64x480x960x1xi64>

  %lo_clamped = stablehlo.maximum %ik, %c1 : tensor<64x30xi64>
  %ka = stablehlo.add %lo_clamped, %c2 : tensor<64x30xi64>
  %ka_mul = stablehlo.multiply %ka, %c472384_small : tensor<64x30xi64>
  %ka_bcast = stablehlo.broadcast_in_dim %ka_mul, dims = [0, 1] : (tensor<64x30xi64>) -> tensor<64x30x16x60x16x1xi64>
  %ka_4d = stablehlo.reshape %ka_bcast : (tensor<64x30x16x60x16x1xi64>) -> tensor<64x480x960x1xi64>
  %lin_a0 = stablehlo.add %ka_4d, %yx_off : tensor<64x480x960x1xi64>
  %lin_a = stablehlo.add %lin_a0, %c3 : tensor<64x480x960x1xi64>
  %az = stablehlo.divide %lin_a, %c472384 : tensor<64x480x960x1xi64>
  %ay0 = stablehlo.divide %lin_a, %c968 : tensor<64x480x960x1xi64>
  %ay = stablehlo.remainder %ay0, %c488 : tensor<64x480x960x1xi64>
  %ax = stablehlo.remainder %lin_a, %c968 : tensor<64x480x960x1xi64>
  %idx_a = stablehlo.concatenate %az, %ay, %ax, dim = 3 : (tensor<64x480x960x1xi64>, tensor<64x480x960x1xi64>, tensor<64x480x960x1xi64>) -> tensor<64x480x960x3xi64>
  %ga = "stablehlo.gather"(%arg0, %idx_a) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0, 1, 2],
      start_index_map = [0, 1, 2],
      index_vector_dim = 3
    >,
    slice_sizes = array<i64: 1, 1, 1>
  }> : (tensor<70x488x968xf32>, tensor<64x480x960x3xi64>) -> tensor<64x480x960xf32>

  %kb0 = stablehlo.add %ik, %c2 : tensor<64x30xi64>
  %hi_clamped = stablehlo.minimum %kb0, %c64 : tensor<64x30xi64>
  %kb = stablehlo.add %hi_clamped, %c2 : tensor<64x30xi64>
  %kb_mul = stablehlo.multiply %kb, %c472384_small : tensor<64x30xi64>
  %kb_bcast = stablehlo.broadcast_in_dim %kb_mul, dims = [0, 1] : (tensor<64x30xi64>) -> tensor<64x30x16x60x16x1xi64>
  %kb_4d = stablehlo.reshape %kb_bcast : (tensor<64x30x16x60x16x1xi64>) -> tensor<64x480x960x1xi64>
  %lin_b0 = stablehlo.add %kb_4d, %yx_off : tensor<64x480x960x1xi64>
  %lin_b = stablehlo.add %lin_b0, %c3 : tensor<64x480x960x1xi64>
  %bz = stablehlo.divide %lin_b, %c472384 : tensor<64x480x960x1xi64>
  %by0 = stablehlo.divide %lin_b, %c968 : tensor<64x480x960x1xi64>
  %by = stablehlo.remainder %by0, %c488 : tensor<64x480x960x1xi64>
  %bx = stablehlo.remainder %lin_b, %c968 : tensor<64x480x960x1xi64>
  %idx_b = stablehlo.concatenate %bz, %by, %bx, dim = 3 : (tensor<64x480x960x1xi64>, tensor<64x480x960x1xi64>, tensor<64x480x960x1xi64>) -> tensor<64x480x960x3xi64>
  %gb = "stablehlo.gather"(%arg0, %idx_b) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0, 1, 2],
      start_index_map = [0, 1, 2],
      index_vector_dim = 3
    >,
    slice_sizes = array<i64: 1, 1, 1>
  }> : (tensor<70x488x968xf32>, tensor<64x480x960x3xi64>) -> tensor<64x480x960xf32>

  return %ga, %gb : tensor<64x480x960xf32>, tensor<64x480x960xf32>
}
// CHECK-LABEL: func.func @invariant_dim_delinearized_clamped_gather(
// CHECK-SAME:    %[[ARG0:.+]]: tensor<70x488x968xf32>)
// CHECK-NOT:     stablehlo.gather
// CHECK-NOT:     stablehlo.divide
// CHECK-NOT:     stablehlo.remainder
// CHECK:         %[[S0:.+]] = stablehlo.slice %[[ARG0]] [3:66, 4:484, 4:964]
// CHECK:         %[[S1:.+]] = stablehlo.slice %[[ARG0]] [3:4, 4:484, 4:964]
// CHECK:         %[[CA:.+]] = stablehlo.concatenate %[[S1]], %[[S0]], dim = 0
// CHECK:         %[[S2:.+]] = stablehlo.slice %[[ARG0]] [4:67, 4:484, 4:964]
// CHECK:         %[[S3:.+]] = stablehlo.slice %[[ARG0]] [66:67, 4:484, 4:964]
// CHECK:         %[[CB:.+]] = stablehlo.concatenate %[[S2]], %[[S3]], dim = 0
// CHECK:         return %[[CA]], %[[CB]]

