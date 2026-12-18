// RUN: enzymexlamlir-opt %s --enzyme --canonicalize --remove-unnecessary-enzyme-ops --enzyme-simplify-math | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --enzyme-hlo-opt | stablehlo-translate - --interpret --allow-unregistered-dialect

func.func @sort_1d(%x: tensor<3xf32>) -> tensor<3xf32> {
  %0 = "stablehlo.sort"(%x) <{dimension = 0 : i64, is_stable = true}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %cmp = stablehlo.compare LT, %a, %b : (tensor<f32>, tensor<f32>) -> tensor<i1>
    stablehlo.return %cmp : tensor<i1>
  }) : (tensor<3xf32>) -> tensor<3xf32>
  return %0 : tensor<3xf32>
}

func.func @sort_2d_dim1(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %0 = "stablehlo.sort"(%x) <{dimension = 1 : i64, is_stable = true}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %cmp = stablehlo.compare LT, %a, %b : (tensor<f32>, tensor<f32>) -> tensor<i1>
    stablehlo.return %cmp : tensor<i1>
  }) : (tensor<2x3xf32>) -> tensor<2x3xf32>
  return %0 : tensor<2x3xf32>
}

func.func @sort_multi(%keys: tensor<3xf32>, %vals: tensor<3xf32>, %tags: tensor<3xi32>) -> (tensor<3xf32>, tensor<3xf32>, tensor<3xi32>) {
  %0:3 = "stablehlo.sort"(%keys, %vals, %tags) <{dimension = 0 : i64, is_stable = true}> ({
  ^bb0(%a0: tensor<f32>, %b0: tensor<f32>, %a1: tensor<f32>, %b1: tensor<f32>, %a2: tensor<i32>, %b2: tensor<i32>):
    %cmp = stablehlo.compare LT, %a0, %b0 : (tensor<f32>, tensor<f32>) -> tensor<i1>
    stablehlo.return %cmp : tensor<i1>
  }) : (tensor<3xf32>, tensor<3xf32>, tensor<3xi32>) -> (tensor<3xf32>, tensor<3xf32>, tensor<3xi32>)
  return %0#0, %0#1, %0#2 : tensor<3xf32>, tensor<3xf32>, tensor<3xi32>
}

func.func @sort_multi_use(%x: tensor<3xf32>) -> tensor<3xf32> {
  %s = "stablehlo.sort"(%x) <{dimension = 0 : i64, is_stable = true}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %cmp = stablehlo.compare LT, %a, %b : (tensor<f32>, tensor<f32>) -> tensor<i1>
    stablehlo.return %cmp : tensor<i1>
  }) : (tensor<3xf32>) -> tensor<3xf32>
  %sum = stablehlo.add %x, %s : tensor<3xf32>
  return %sum : tensor<3xf32>
}

func.func @sort_neg_dim(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %0 = "stablehlo.sort"(%x) <{dimension = -1 : i64, is_stable = true}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %cmp = stablehlo.compare LT, %a, %b : (tensor<f32>, tensor<f32>) -> tensor<i1>
    stablehlo.return %cmp : tensor<i1>
  }) : (tensor<2x3xf32>) -> tensor<2x3xf32>
  return %0 : tensor<2x3xf32>
}

func.func @sort_3d_dim1(%x: tensor<2x3x2xf32>) -> tensor<2x3x2xf32> {
  %0 = "stablehlo.sort"(%x) <{dimension = 1 : i64, is_stable = true}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %cmp = stablehlo.compare LT, %a, %b : (tensor<f32>, tensor<f32>) -> tensor<i1>
    stablehlo.return %cmp : tensor<i1>
  }) : (tensor<2x3x2xf32>) -> tensor<2x3x2xf32>
  return %0 : tensor<2x3x2xf32>
}

func.func @sort_const_res(%keys: tensor<?xf32>, %tags: tensor<?xi32>) -> tensor<?xi32> {
  %0:2 = "stablehlo.sort"(%keys, %tags) <{dimension = 0 : i64, is_stable = true}> ({
  ^bb0(%a0: tensor<f32>, %b0: tensor<f32>, %a1: tensor<i32>, %b1: tensor<i32>):
    %cmp = stablehlo.compare LT, %a0, %b0 : (tensor<f32>, tensor<f32>) -> tensor<i1>
    stablehlo.return %cmp : tensor<i1>
  }) : (tensor<?xf32>, tensor<?xi32>) -> (tensor<?xf32>, tensor<?xi32>)
  return %0#1 : tensor<?xi32>
}

func.func @sort_empty(%x: tensor<0xf32>) -> tensor<0xf32> {
  %0 = "stablehlo.sort"(%x) <{dimension = 0 : i64, is_stable = true}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %cmp = stablehlo.compare LT, %a, %b : (tensor<f32>, tensor<f32>) -> tensor<i1>
    stablehlo.return %cmp : tensor<i1>
  }) : (tensor<0xf32>) -> tensor<0xf32>
  return %0 : tensor<0xf32>
}

func.func @main() {
  // 1D sort along dim 0: [3, 1, 2] -> [1, 2, 3], indices [1, 2, 0]
  %x1 = stablehlo.constant dense<[3.0, 1.0, 2.0]> : tensor<3xf32>
  %out1 = stablehlo.constant dense<[1.0, 2.0, 3.0]> : tensor<3xf32>
  %dx1 = stablehlo.constant dense<[[10.0, 20.0, 30.0], [1.0, 2.0, 3.0]]> : tensor<2x3xf32>
  %exp_fwd1 = stablehlo.constant dense<[[20.0, 30.0, 10.0], [2.0, 3.0, 1.0]]> : tensor<2x3xf32>
  %exp_rev1 = stablehlo.constant dense<[[30.0, 10.0, 20.0], [3.0, 1.0, 2.0]]> : tensor<2x3xf32>

  %fwd1:2 = enzyme.fwddiff @sort_1d(%x1, %dx1) <{
    activity = [#enzyme.activity<enzyme_dup>],
    ret_activity = [#enzyme.activity<enzyme_dup>],
    width = 2
  }> : (tensor<3xf32>, tensor<2x3xf32>) -> (tensor<3xf32>, tensor<2x3xf32>)
  check.expect_almost_eq %fwd1#0, %out1 : tensor<3xf32>
  check.expect_almost_eq %fwd1#1, %exp_fwd1 : tensor<2x3xf32>

  %rev1:2 = enzyme.autodiff @sort_1d(%x1, %dx1) <{
    activity = [#enzyme.activity<enzyme_active>],
    ret_activity = [#enzyme.activity<enzyme_active>],
    width = 2
  }> : (tensor<3xf32>, tensor<2x3xf32>) -> (tensor<3xf32>, tensor<2x3xf32>)
  check.expect_almost_eq %rev1#0, %out1 : tensor<3xf32>
  check.expect_almost_eq %rev1#1, %exp_rev1 : tensor<2x3xf32>

  // 2D sort along dim 1 (batching dim 0):
  //   row 0: [3, 1, 2] -> [1, 2, 3] (indices [1, 2, 0])
  //   row 1: [6, 5, 4] -> [4, 5, 6] (indices [2, 1, 0])
  %x2 = stablehlo.constant dense<[[3.0, 1.0, 2.0], [6.0, 5.0, 4.0]]> : tensor<2x3xf32>
  %out2 = stablehlo.constant dense<[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]> : tensor<2x3xf32>
  %dx2 = stablehlo.constant dense<[
    [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
    [[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]]
  ]> : tensor<2x2x3xf32>
  %exp_fwd2 = stablehlo.constant dense<[
    [[2.0, 3.0, 1.0], [6.0, 5.0, 4.0]],
    [[20.0, 30.0, 10.0], [60.0, 50.0, 40.0]]
  ]> : tensor<2x2x3xf32>
  %exp_rev2 = stablehlo.constant dense<[
    [[3.0, 1.0, 2.0], [6.0, 5.0, 4.0]],
    [[30.0, 10.0, 20.0], [60.0, 50.0, 40.0]]
  ]> : tensor<2x2x3xf32>

  %fwd2:2 = enzyme.fwddiff @sort_2d_dim1(%x2, %dx2) <{
    activity = [#enzyme.activity<enzyme_dup>],
    ret_activity = [#enzyme.activity<enzyme_dup>],
    width = 2
  }> : (tensor<2x3xf32>, tensor<2x2x3xf32>) -> (tensor<2x3xf32>, tensor<2x2x3xf32>)
  check.expect_almost_eq %fwd2#0, %out2 : tensor<2x3xf32>
  check.expect_almost_eq %fwd2#1, %exp_fwd2 : tensor<2x2x3xf32>

  %rev2:2 = enzyme.autodiff @sort_2d_dim1(%x2, %dx2) <{
    activity = [#enzyme.activity<enzyme_active>],
    ret_activity = [#enzyme.activity<enzyme_active>],
    width = 2
  }> : (tensor<2x3xf32>, tensor<2x2x3xf32>) -> (tensor<2x3xf32>, tensor<2x2x3xf32>)
  check.expect_almost_eq %rev2#0, %out2 : tensor<2x3xf32>
  check.expect_almost_eq %rev2#1, %exp_rev2 : tensor<2x2x3xf32>

  // Multi-operand sort with mixed active and constant operands:
  // keys (const) sort vals (active) and tags (const).
  %vals = stablehlo.constant dense<[100.0, 200.0, 300.0]> : tensor<3xf32>
  %out_vals = stablehlo.constant dense<[200.0, 300.0, 100.0]> : tensor<3xf32>
  %tags = stablehlo.constant dense<[7, 8, 9]> : tensor<3xi32>
  %out_tags = stablehlo.constant dense<[8, 9, 7]> : tensor<3xi32>

  %fwd_m:4 = enzyme.fwddiff @sort_multi(%x1, %vals, %dx1, %tags) <{
    activity = [#enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_const>],
    ret_activity = [#enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_const>],
    width = 2
  }> : (tensor<3xf32>, tensor<3xf32>, tensor<2x3xf32>, tensor<3xi32>) -> (tensor<3xf32>, tensor<3xf32>, tensor<2x3xf32>, tensor<3xi32>)
  check.expect_almost_eq %fwd_m#0, %out1 : tensor<3xf32>
  check.expect_almost_eq %fwd_m#1, %out_vals : tensor<3xf32>
  check.expect_almost_eq %fwd_m#2, %exp_fwd1 : tensor<2x3xf32>
  check.expect_eq %fwd_m#3, %out_tags : tensor<3xi32>

  %rev_m = enzyme.autodiff @sort_multi(%x1, %vals, %tags, %dx1) <{
    activity = [#enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_const>],
    ret_activity = [#enzyme.activity<enzyme_constnoneed>, #enzyme.activity<enzyme_activenoneed>, #enzyme.activity<enzyme_constnoneed>],
    width = 2
  }> : (tensor<3xf32>, tensor<3xf32>, tensor<3xi32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  check.expect_almost_eq %rev_m, %exp_rev1 : tensor<2x3xf32>

  // Reverse-mode accumulation into an already non-zero operand gradient:
  // d/dx (x + sort(x)) accumulates dx + scatter(dx).
  %exp_acc = stablehlo.constant dense<[[40.0, 30.0, 50.0], [4.0, 3.0, 5.0]]> : tensor<2x3xf32>
  %rev_acc = enzyme.autodiff @sort_multi_use(%x1, %dx1) <{
    activity = [#enzyme.activity<enzyme_active>],
    ret_activity = [#enzyme.activity<enzyme_activenoneed>],
    width = 2
  }> : (tensor<3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  check.expect_almost_eq %rev_acc, %exp_acc : tensor<2x3xf32>

  // Negative dimension (-1 on rank 2 == dim 1):
  %fwd_neg:2 = enzyme.fwddiff @sort_neg_dim(%x2, %dx2) <{
    activity = [#enzyme.activity<enzyme_dup>],
    ret_activity = [#enzyme.activity<enzyme_dup>],
    width = 2
  }> : (tensor<2x3xf32>, tensor<2x2x3xf32>) -> (tensor<2x3xf32>, tensor<2x2x3xf32>)
  check.expect_almost_eq %fwd_neg#0, %out2 : tensor<2x3xf32>
  check.expect_almost_eq %fwd_neg#1, %exp_fwd2 : tensor<2x2x3xf32>

  %rev_neg:2 = enzyme.autodiff @sort_neg_dim(%x2, %dx2) <{
    activity = [#enzyme.activity<enzyme_active>],
    ret_activity = [#enzyme.activity<enzyme_active>],
    width = 2
  }> : (tensor<2x3xf32>, tensor<2x2x3xf32>) -> (tensor<2x3xf32>, tensor<2x2x3xf32>)
  check.expect_almost_eq %rev_neg#0, %out2 : tensor<2x3xf32>
  check.expect_almost_eq %rev_neg#1, %exp_rev2 : tensor<2x2x3xf32>

  // Zero-sized dimension:
  %xe = stablehlo.constant dense<> : tensor<0xf32>
  %dxe = stablehlo.constant dense<> : tensor<2x0xf32>
  %fwd_e:2 = enzyme.fwddiff @sort_empty(%xe, %dxe) <{
    activity = [#enzyme.activity<enzyme_dup>],
    ret_activity = [#enzyme.activity<enzyme_dup>],
    width = 2
  }> : (tensor<0xf32>, tensor<2x0xf32>) -> (tensor<0xf32>, tensor<2x0xf32>)
  check.expect_almost_eq %fwd_e#0, %xe : tensor<0xf32>
  check.expect_almost_eq %fwd_e#1, %dxe : tensor<2x0xf32>

  %rev_e:2 = enzyme.autodiff @sort_empty(%xe, %dxe) <{
    activity = [#enzyme.activity<enzyme_active>],
    ret_activity = [#enzyme.activity<enzyme_active>],
    width = 2
  }> : (tensor<0xf32>, tensor<2x0xf32>) -> (tensor<0xf32>, tensor<2x0xf32>)
  check.expect_almost_eq %rev_e#0, %xe : tensor<0xf32>
  check.expect_almost_eq %rev_e#1, %dxe : tensor<2x0xf32>

  // 3D sort along middle dim 1 (batching dims 0 and 2):
  %x3 = stablehlo.constant dense<[
    [[3.0, 2.0], [1.0, 3.0], [2.0, 1.0]],
    [[6.0, 4.0], [5.0, 6.0], [4.0, 5.0]]
  ]> : tensor<2x3x2xf32>
  %out3 = stablehlo.constant dense<[
    [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]],
    [[4.0, 4.0], [5.0, 5.0], [6.0, 6.0]]
  ]> : tensor<2x3x2xf32>
  %dx3 = stablehlo.constant dense<[
    [
      [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]],
      [[4.0, 40.0], [5.0, 50.0], [6.0, 60.0]]
    ],
    [
      [[10.0, 100.0], [20.0, 200.0], [30.0, 300.0]],
      [[40.0, 400.0], [50.0, 500.0], [60.0, 600.0]]
    ]
  ]> : tensor<2x2x3x2xf32>
  %exp_fwd3 = stablehlo.constant dense<[
    [
      [[2.0, 30.0], [3.0, 10.0], [1.0, 20.0]],
      [[6.0, 40.0], [5.0, 60.0], [4.0, 50.0]]
    ],
    [
      [[20.0, 300.0], [30.0, 100.0], [10.0, 200.0]],
      [[60.0, 400.0], [50.0, 600.0], [40.0, 500.0]]
    ]
  ]> : tensor<2x2x3x2xf32>
  %exp_rev3 = stablehlo.constant dense<[
    [
      [[3.0, 20.0], [1.0, 30.0], [2.0, 10.0]],
      [[6.0, 40.0], [5.0, 60.0], [4.0, 50.0]]
    ],
    [
      [[30.0, 200.0], [10.0, 300.0], [20.0, 100.0]],
      [[60.0, 400.0], [50.0, 600.0], [40.0, 500.0]]
    ]
  ]> : tensor<2x2x3x2xf32>

  %fwd3:2 = enzyme.fwddiff @sort_3d_dim1(%x3, %dx3) <{
    activity = [#enzyme.activity<enzyme_dup>],
    ret_activity = [#enzyme.activity<enzyme_dup>],
    width = 2
  }> : (tensor<2x3x2xf32>, tensor<2x2x3x2xf32>) -> (tensor<2x3x2xf32>, tensor<2x2x3x2xf32>)
  check.expect_almost_eq %fwd3#0, %out3 : tensor<2x3x2xf32>
  check.expect_almost_eq %fwd3#1, %exp_fwd3 : tensor<2x2x3x2xf32>

  %rev3:2 = enzyme.autodiff @sort_3d_dim1(%x3, %dx3) <{
    activity = [#enzyme.activity<enzyme_active>],
    ret_activity = [#enzyme.activity<enzyme_active>],
    width = 2
  }> : (tensor<2x3x2xf32>, tensor<2x2x3x2xf32>) -> (tensor<2x3x2xf32>, tensor<2x2x3x2xf32>)
  check.expect_almost_eq %rev3#0, %out3 : tensor<2x3x2xf32>
  check.expect_almost_eq %rev3#1, %exp_rev3 : tensor<2x2x3x2xf32>

  func.return
}

// An active key whose sorted values are unused, with a dynamic shape. No
// result is active, so the sort is left as it is. Only the IR is checked.
func.func @const_res(%keys: tensor<?xf32>, %dkeys: tensor<2x?xf32>, %tags: tensor<?xi32>) -> tensor<?xi32> {
  %0 = enzyme.fwddiff @sort_const_res(%keys, %dkeys, %tags) <{
    activity = [#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_const>],
    ret_activity = [#enzyme.activity<enzyme_const>],
    width = 2
  }> : (tensor<?xf32>, tensor<2x?xf32>, tensor<?xi32>) -> tensor<?xi32>
  return %0 : tensor<?xi32>
}

// CHECK-LABEL: func.func private @fwddiffe2sort_2d_dim1(
// CHECK-SAME: %[[X:.+]]: tensor<2x3xf32>, %[[DX:.+]]: tensor<2x2x3xf32>) -> (tensor<2x3xf32>, tensor<2x2x3xf32>)
// CHECK: %[[IOTA:.+]] = stablehlo.iota dim = 1 : tensor<2x3xui32>
// CHECK: %[[SORT:.+]]:2 = "stablehlo.sort"(%[[X]], %[[IOTA]]) <{dimension = 1 : i64, is_stable = true}>
// CHECK: %[[IDX:.+]] = stablehlo.reshape %[[SORT]]#1 : (tensor<2x3xui32>) -> tensor<2x3x1xui32>
// CHECK: %[[GATHER:.+]] = "stablehlo.gather"(%[[DX]], %[[IDX]]) <{dimension_numbers = #stablehlo.gather<offset_dims = [0], collapsed_slice_dims = [2], operand_batching_dims = [1], start_indices_batching_dims = [0], start_index_map = [2], index_vector_dim = 2>, indices_are_sorted = false, slice_sizes = array<i64: 2, 1, 1>}> : (tensor<2x2x3xf32>, tensor<2x3x1xui32>) -> tensor<2x2x3xf32>
// CHECK: return %[[SORT]]#0, %[[GATHER]] : tensor<2x3xf32>, tensor<2x2x3xf32>

// CHECK-LABEL: func.func private @fwddiffe2sort_neg_dim(
// CHECK-SAME: %[[NX:.+]]: tensor<2x3xf32>, %[[NDX:.+]]: tensor<2x2x3xf32>) -> (tensor<2x3xf32>, tensor<2x2x3xf32>)
// CHECK: %[[NIOTA:.+]] = stablehlo.iota dim = 1 : tensor<2x3xui32>
// CHECK: %[[NSORT:.+]]:2 = "stablehlo.sort"(%[[NX]], %[[NIOTA]]) <{dimension = -1 : i64, is_stable = true}>
// CHECK: %[[NIDX:.+]] = stablehlo.reshape %[[NSORT]]#1 : (tensor<2x3xui32>) -> tensor<2x3x1xui32>
// CHECK: %[[NGATHER:.+]] = "stablehlo.gather"(%[[NDX]], %[[NIDX]]) <{dimension_numbers = #stablehlo.gather<offset_dims = [0], collapsed_slice_dims = [2], operand_batching_dims = [1], start_indices_batching_dims = [0], start_index_map = [2], index_vector_dim = 2>, indices_are_sorted = false, slice_sizes = array<i64: 2, 1, 1>}> : (tensor<2x2x3xf32>, tensor<2x3x1xui32>) -> tensor<2x2x3xf32>
// CHECK: return %[[NSORT]]#0, %[[NGATHER]] : tensor<2x3xf32>, tensor<2x2x3xf32>

// CHECK-LABEL: func.func private @fwddiffe2sort_empty(
// CHECK-SAME: %[[EX:.+]]: tensor<0xf32>, %[[EDX:.+]]: tensor<2x0xf32>) -> (tensor<0xf32>, tensor<2x0xf32>)
// CHECK: "stablehlo.gather"(%[[EDX]], %{{.+}}) <{dimension_numbers = #stablehlo.gather<offset_dims = [0], collapsed_slice_dims = [1], start_index_map = [1], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 2, 0>}>

// CHECK-LABEL: func.func private @fwddiffe2sort_3d_dim1(
// CHECK-SAME: %[[X3:.+]]: tensor<2x3x2xf32>, %[[DX3:.+]]: tensor<2x2x3x2xf32>) -> (tensor<2x3x2xf32>, tensor<2x2x3x2xf32>)
// CHECK: %[[IOTA3:.+]] = stablehlo.iota dim = 1 : tensor<2x3x2xui32>
// CHECK: %[[SORT3:.+]]:2 = "stablehlo.sort"(%[[X3]], %[[IOTA3]]) <{dimension = 1 : i64, is_stable = true}>
// CHECK: %[[IDX3:.+]] = stablehlo.reshape %[[SORT3]]#1 : (tensor<2x3x2xui32>) -> tensor<2x3x2x1xui32>
// CHECK: %[[GATHER3:.+]] = "stablehlo.gather"(%[[DX3]], %[[IDX3]]) <{dimension_numbers = #stablehlo.gather<offset_dims = [0], collapsed_slice_dims = [2], operand_batching_dims = [1, 3], start_indices_batching_dims = [0, 2], start_index_map = [2], index_vector_dim = 3>, indices_are_sorted = false, slice_sizes = array<i64: 2, 1, 1, 1>}> : (tensor<2x2x3x2xf32>, tensor<2x3x2x1xui32>) -> tensor<2x2x3x2xf32>
// CHECK: return %[[SORT3]]#0, %[[GATHER3]] : tensor<2x3x2xf32>, tensor<2x2x3x2xf32>

// CHECK-LABEL: func.func private @diffe2sort_2d_dim1(
// CHECK-SAME: %[[RX:.+]]: tensor<2x3xf32>, %[[RDY:.+]]: tensor<2x2x3xf32>) -> (tensor<2x3xf32>, tensor<2x2x3xf32>)
// CHECK: %[[RIOTA:.+]] = stablehlo.iota dim = 1 : tensor<2x3xui32>
// CHECK: %[[RSORT:.+]]:2 = "stablehlo.sort"(%[[RX]], %[[RIOTA]]) <{dimension = 1 : i64, is_stable = true}>
// CHECK: %[[RIDX:.+]] = stablehlo.reshape %[[RSORT]]#1 : (tensor<2x3xui32>) -> tensor<2x3x1xui32>
// CHECK: %[[RSCAT:.+]] = "stablehlo.scatter"(%{{.+}}, %[[RIDX]], %[[RDY]]) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [0], inserted_window_dims = [2], input_batching_dims = [1], scatter_indices_batching_dims = [0], scatter_dims_to_operand_dims = [2], index_vector_dim = 2>, unique_indices = true}>
// CHECK: return %[[RSORT]]#0, %[[RSCAT]] : tensor<2x3xf32>, tensor<2x2x3xf32>

// CHECK-LABEL: func.func private @diffe2sort_3d_dim1(
// CHECK-SAME: %[[RX3:.+]]: tensor<2x3x2xf32>, %[[RDY3:.+]]: tensor<2x2x3x2xf32>) -> (tensor<2x3x2xf32>, tensor<2x2x3x2xf32>)
// CHECK: %[[RIOTA3:.+]] = stablehlo.iota dim = 1 : tensor<2x3x2xui32>
// CHECK: %[[RSORT3:.+]]:2 = "stablehlo.sort"(%[[RX3]], %[[RIOTA3]]) <{dimension = 1 : i64, is_stable = true}>
// CHECK: %[[RIDX3:.+]] = stablehlo.reshape %[[RSORT3]]#1 : (tensor<2x3x2xui32>) -> tensor<2x3x2x1xui32>
// CHECK: %[[RSCAT3:.+]] = "stablehlo.scatter"(%{{.+}}, %[[RIDX3]], %[[RDY3]]) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [0], inserted_window_dims = [2], input_batching_dims = [1, 3], scatter_indices_batching_dims = [0, 2], scatter_dims_to_operand_dims = [2], index_vector_dim = 3>, unique_indices = true}>
// CHECK: return %[[RSORT3]]#0, %[[RSCAT3]] : tensor<2x3x2xf32>, tensor<2x2x3x2xf32>

// CHECK-LABEL: func.func private @fwddiffe2sort_const_res(
// CHECK-NOT: stablehlo.iota
// CHECK-NOT: stablehlo.gather
// CHECK: "stablehlo.sort"
// CHECK: return %{{.+}}#1 : tensor<?xi32>
