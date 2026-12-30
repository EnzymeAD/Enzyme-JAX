// RUN: enzymexlamlir-opt %s --enzyme | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme --arith-raise --enzyme-batch-to-stablehlo | stablehlo-translate - --interpret

// In vector forward mode a shadow has a leading dimension holding one tangent
// per direction, so the dimensions that gather and reverse name move up by one.

func.func private @gather(%x: tensor<4x3xf32>, %i: tensor<2x1xi32>) -> tensor<2x3xf32> {
  %0 = "stablehlo.gather"(%x, %i) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 3>}> : (tensor<4x3xf32>, tensor<2x1xi32>) -> tensor<2x3xf32>
  return %0 : tensor<2x3xf32>
}
func.func private @rev(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %0 = stablehlo.reverse %x, dims = [0] : tensor<2x3xf32>
  return %0 : tensor<2x3xf32>
}
func.func @main() {
  %x = stablehlo.constant dense<1.0> : tensor<4x3xf32>
  %dx = stablehlo.constant dense<[[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0], [10.0, 11.0, 12.0]], [[10.0, 20.0, 30.0], [40.0, 50.0, 60.0], [70.0, 80.0, 90.0], [100.0, 110.0, 120.0]]]> : tensor<2x4x3xf32>
  %i = stablehlo.constant dense<[[2], [0]]> : tensor<2x1xi32>
  %r = enzyme.fwddiff @gather(%x, %dx, %i) <{activity = [#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_const>], ret_activity = [#enzyme.activity<enzyme_dupnoneed>], width = 2 : i64}> : (tensor<4x3xf32>, tensor<2x4x3xf32>, tensor<2x1xi32>) -> tensor<2x2x3xf32>
  check.expect_almost_eq_const %r, dense<[[[7.0, 8.0, 9.0], [1.0, 2.0, 3.0]], [[70.0, 80.0, 90.0], [10.0, 20.0, 30.0]]]> : tensor<2x2x3xf32>
  %y = stablehlo.constant dense<1.0> : tensor<2x3xf32>
  %dy = stablehlo.constant dense<[[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]]]> : tensor<2x2x3xf32>
  %s = enzyme.fwddiff @rev(%y, %dy) <{activity = [#enzyme.activity<enzyme_dup>], ret_activity = [#enzyme.activity<enzyme_dupnoneed>], width = 2 : i64}> : (tensor<2x3xf32>, tensor<2x2x3xf32>) -> tensor<2x2x3xf32>
  check.expect_almost_eq_const %s, dense<[[[4.0, 5.0, 6.0], [1.0, 2.0, 3.0]], [[10.0, 11.0, 12.0], [7.0, 8.0, 9.0]]]> : tensor<2x2x3xf32>
  return
}

// CHECK:  func.func private @fwddiffe2gather(%[[x:.+]]: tensor<4x3xf32>, %[[dx:.+]]: tensor<2x4x3xf32>, %[[i:.+]]: tensor<2x1xi32>) -> tensor<2x2x3xf32> {
// CHECK-NEXT:    %[[bi:.+]] = "enzyme.broadcast"(%[[i]]) <{shape = array<i64: 2>}> : (tensor<2x1xi32>) -> tensor<2x2x1xi32>
// CHECK-NEXT:    %[[r:.+]] = "stablehlo.gather"(%[[dx]], %[[bi]]) <{dimension_numbers = #stablehlo.gather<offset_dims = [2], collapsed_slice_dims = [1], operand_batching_dims = [0], start_indices_batching_dims = [0], start_index_map = [1], index_vector_dim = 2>, slice_sizes = array<i64: 1, 1, 3>}> : (tensor<2x4x3xf32>, tensor<2x2x1xi32>) -> tensor<2x2x3xf32>
// CHECK-NEXT:    %{{.+}} = "stablehlo.gather"(%[[x]], %[[i]]) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 3>}> : (tensor<4x3xf32>, tensor<2x1xi32>) -> tensor<2x3xf32>
// CHECK-NEXT:    return %[[r]] : tensor<2x2x3xf32>
// CHECK-NEXT:  }

// CHECK:  func.func private @fwddiffe2rev(%[[x:.+]]: tensor<2x3xf32>, %[[dx:.+]]: tensor<2x2x3xf32>) -> tensor<2x2x3xf32> {
// CHECK-NEXT:    %[[r:.+]] = stablehlo.reverse %[[dx]], dims = [1] : tensor<2x2x3xf32>
// CHECK-NEXT:    %{{.+}} = stablehlo.reverse %[[x]], dims = [0] : tensor<2x3xf32>
// CHECK-NEXT:    return %[[r]] : tensor<2x2x3xf32>
// CHECK-NEXT:  }
