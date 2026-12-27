// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=gather_select_start_indices" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=gather_of_scatter_simplify;gather_select_start_indices" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s --check-prefix=ORDER
// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=gather_select_start_indices" --transform-interpreter --enzyme-hlo-remove-transform | stablehlo-translate - --interpret --allow-unregistered-dialect
// RUN: stablehlo-translate --interpret --allow-unregistered-dialect %s

// Upwind 3-way neighbor lookup: f[i, j + 1 + ifelse(u > 0, -1, ifelse(u < 0, 1, 0))]
// lowered via select and i1 -> i64 convert into three shifted slices and two selects.
func.func @upwind_three_way(%f: tensor<3x6xf32>, %u: tensor<3x4xf32>) -> tensor<3x4xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<3x4x1xi64>
  %cm1 = stablehlo.constant dense<-1> : tensor<3x4x1xi64>
  %zero = stablehlo.constant dense<0.0> : tensor<3x4x1xf32>
  %ur = stablehlo.reshape %u : (tensor<3x4xf32>) -> tensor<3x4x1xf32>
  %neg = stablehlo.compare LT, %ur, %zero, FLOAT : (tensor<3x4x1xf32>, tensor<3x4x1xf32>) -> tensor<3x4x1xi1>
  %neg_i64 = stablehlo.convert %neg : (tensor<3x4x1xi1>) -> tensor<3x4x1xi64>
  %pos = stablehlo.compare LT, %zero, %ur, FLOAT : (tensor<3x4x1xf32>, tensor<3x4x1xf32>) -> tensor<3x4x1xi1>
  %d = stablehlo.select %pos, %cm1, %neg_i64 : tensor<3x4x1xi1>, tensor<3x4x1xi64>
  %i = stablehlo.iota dim = 0 : tensor<3x4x1xi64>
  %j = stablehlo.iota dim = 1 : tensor<3x4x1xi64>
  %j1 = stablehlo.add %j, %d : tensor<3x4x1xi64>
  %j2 = stablehlo.add %j1, %c1 : tensor<3x4x1xi64>
  %idx = stablehlo.concatenate %i, %j2, dim = 2 : (tensor<3x4x1xi64>, tensor<3x4x1xi64>) -> tensor<3x4x2xi64>
  %g = "stablehlo.gather"(%f, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 2>, slice_sizes = array<i64: 1, 1>}> : (tensor<3x6xf32>, tensor<3x4x2xi64>) -> tensor<3x4xf32>
  return %g : tensor<3x4xf32>
}
// CHECK-LABEL: func.func @upwind_three_way(
// CHECK-SAME: %[[F:.+]]: tensor<3x6xf32>, %[[U:.+]]: tensor<3x4xf32>)
// CHECK-NOT: stablehlo.gather
// CHECK: %[[S0:.+]] = stablehlo.slice %[[F]] [0:3, 0:4] : (tensor<3x6xf32>) -> tensor<3x4xf32>
// CHECK: %[[S2:.+]] = stablehlo.slice %[[F]] [0:3, 2:6] : (tensor<3x6xf32>) -> tensor<3x4xf32>
// CHECK: %[[S1:.+]] = stablehlo.slice %[[F]] [0:3, 1:5] : (tensor<3x6xf32>) -> tensor<3x4xf32>
// CHECK: %[[SEL1:.+]] = stablehlo.select %{{.+}}, %[[S2]], %[[S1]] : tensor<3x4xi1>, tensor<3x4xf32>
// CHECK: %[[SEL0:.+]] = stablehlo.select %{{.+}}, %[[S0]], %[[SEL1]] : tensor<3x4xi1>, tensor<3x4xf32>
// CHECK-NEXT: return %[[SEL0]]

// A branch whose speculated offset falls outside the operand clamps to [0, N-1]
// just as stablehlo.gather does (both lower and upper bounds).
func.func @boundary_clamped_branch(%f: tensor<4xf32>, %cond: tensor<4xi1>) -> tensor<4xf32> {
  %cm1 = stablehlo.constant dense<-1> : tensor<4xi64>
  %c2 = stablehlo.constant dense<2> : tensor<4xi64>
  %d = stablehlo.select %cond, %cm1, %c2 : tensor<4xi1>, tensor<4xi64>
  %i = stablehlo.iota dim = 0 : tensor<4xi64>
  %idx = stablehlo.add %i, %d : tensor<4xi64>
  %g = "stablehlo.gather"(%f, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<4xf32>, tensor<4xi64>) -> tensor<4xf32>
  return %g : tensor<4xf32>
}
// CHECK-LABEL: func.func @boundary_clamped_branch(
// CHECK-NOT: stablehlo.gather
// CHECK: stablehlo.concatenate
// CHECK: stablehlo.concatenate
// CHECK: stablehlo.select
// CHECK-NEXT: return

// The same predicate used across both index components splits once (two slices,
// one select).
func.func @shared_predicate_2d(%f: tensor<4x5xf32>, %p: tensor<3x4x1xi1>) -> tensor<3x4xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<3x4x1xi64>
  %i = stablehlo.iota dim = 0 : tensor<3x4x1xi64>
  %j = stablehlo.iota dim = 1 : tensor<3x4x1xi64>
  %ip1 = stablehlo.add %i, %c1 : tensor<3x4x1xi64>
  %jp1 = stablehlo.add %j, %c1 : tensor<3x4x1xi64>
  %si = stablehlo.select %p, %i, %ip1 : tensor<3x4x1xi1>, tensor<3x4x1xi64>
  %sj = stablehlo.select %p, %j, %jp1 : tensor<3x4x1xi1>, tensor<3x4x1xi64>
  %idx = stablehlo.concatenate %si, %sj, dim = 2 : (tensor<3x4x1xi64>, tensor<3x4x1xi64>) -> tensor<3x4x2xi64>
  %g = "stablehlo.gather"(%f, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 2>, slice_sizes = array<i64: 1, 1>}> : (tensor<4x5xf32>, tensor<3x4x2xi64>) -> tensor<3x4xf32>
  return %g : tensor<3x4xf32>
}
// CHECK-LABEL: func.func @shared_predicate_2d(
// CHECK-SAME: %[[F:.+]]: tensor<4x5xf32>, %[[P:.+]]: tensor<3x4x1xi1>)
// CHECK-NOT: stablehlo.gather
// CHECK: %[[A:.+]] = stablehlo.slice %[[F]] [0:3, 0:4] : (tensor<4x5xf32>) -> tensor<3x4xf32>
// CHECK: %[[B:.+]] = stablehlo.slice %[[F]] [1:4, 1:5] : (tensor<4x5xf32>) -> tensor<3x4xf32>
// CHECK: %[[PR:.+]] = stablehlo.reshape %[[P]] : (tensor<3x4x1xi1>) -> tensor<3x4xi1>
// CHECK: %[[SEL:.+]] = stablehlo.select %[[PR]], %[[A]], %[[B]] : tensor<3x4xi1>, tensor<3x4xf32>
// CHECK-NEXT: return %[[SEL]]

// A single multi-component select whose predicate differs along the index
// vector dimension splits each component on its own slice of the predicate.
func.func @distinct_pred_components(%f: tensor<4x5xf32>, %p: tensor<3x4x2xi1>) -> tensor<3x4xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<3x4x2xi64>
  %i = stablehlo.iota dim = 0 : tensor<3x4x1xi64>
  %j = stablehlo.iota dim = 1 : tensor<3x4x1xi64>
  %base = stablehlo.concatenate %i, %j, dim = 2 : (tensor<3x4x1xi64>, tensor<3x4x1xi64>) -> tensor<3x4x2xi64>
  %shifted = stablehlo.add %base, %c1 : tensor<3x4x2xi64>
  %idx = stablehlo.select %p, %base, %shifted : tensor<3x4x2xi1>, tensor<3x4x2xi64>
  %g = "stablehlo.gather"(%f, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 2>, slice_sizes = array<i64: 1, 1>}> : (tensor<4x5xf32>, tensor<3x4x2xi64>) -> tensor<3x4xf32>
  return %g : tensor<3x4xf32>
}
// CHECK-LABEL: func.func @distinct_pred_components(
// CHECK-NOT: stablehlo.gather
// CHECK: stablehlo.select
// CHECK: stablehlo.select
// CHECK: stablehlo.select
// CHECK-NEXT: return

// 0-D scalar predicate.
func.func @scalar_predicate(%f: tensor<5xf32>, %p: tensor<i1>) -> tensor<4xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<4xi64>
  %i = stablehlo.iota dim = 0 : tensor<4xi64>
  %ip1 = stablehlo.add %i, %c1 : tensor<4xi64>
  %idx = stablehlo.select %p, %i, %ip1 : tensor<i1>, tensor<4xi64>
  %g = "stablehlo.gather"(%f, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<5xf32>, tensor<4xi64>) -> tensor<4xf32>
  return %g : tensor<4xf32>
}
// CHECK-LABEL: func.func @scalar_predicate(
// CHECK-SAME: %[[F:.+]]: tensor<5xf32>, %[[P:.+]]: tensor<i1>)
// CHECK-NOT: stablehlo.gather
// CHECK: %[[A:.+]] = stablehlo.slice %[[F]] [0:4] : (tensor<5xf32>) -> tensor<4xf32>
// CHECK: %[[B:.+]] = stablehlo.slice %[[F]] [1:5] : (tensor<5xf32>) -> tensor<4xf32>
// CHECK: %[[SEL:.+]] = stablehlo.select %[[P]], %[[A]], %[[B]] : tensor<i1>, tensor<4xf32>
// CHECK-NEXT: return %[[SEL]]

// Gather with an offset window dimension: predicate broadcasts along offset_dims.
func.func @offset_dim_window(%f: tensor<5x2xf32>, %p: tensor<4x1xi1>) -> tensor<4x2xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<4x1xi64>
  %i = stablehlo.iota dim = 0 : tensor<4x1xi64>
  %ip1 = stablehlo.add %i, %c1 : tensor<4x1xi64>
  %idx = stablehlo.select %p, %i, %ip1 : tensor<4x1xi1>, tensor<4x1xi64>
  %g = "stablehlo.gather"(%f, %idx) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 2>}> : (tensor<5x2xf32>, tensor<4x1xi64>) -> tensor<4x2xf32>
  return %g : tensor<4x2xf32>
}
// CHECK-LABEL: func.func @offset_dim_window(
// CHECK-NOT: stablehlo.gather
// CHECK: stablehlo.broadcast_in_dim %{{.+}}, dims = [0] : (tensor<4xi1>) -> tensor<4x2xi1>
// CHECK: stablehlo.select %{{.+}}, %{{.+}}, %{{.+}} : tensor<4x2xi1>, tensor<4x2xf32>
// CHECK-NEXT: return

// Branch predicate passed through transpose and slice before the gather.
func.func @transposed_sliced_pred(%f: tensor<5x5xf32>, %p: tensor<4x5xi1>) -> tensor<3x3xf32> {
  %off = stablehlo.convert %p : (tensor<4x5xi1>) -> tensor<4x5xi64>
  %off_t = stablehlo.transpose %off, dims = [1, 0] : (tensor<4x5xi64>) -> tensor<5x4xi64>
  %off_s = stablehlo.slice %off_t [1:4, 0:3] : (tensor<5x4xi64>) -> tensor<3x3xi64>
  %off_r = stablehlo.reshape %off_s : (tensor<3x3xi64>) -> tensor<3x3x1xi64>
  %i = stablehlo.iota dim = 0 : tensor<3x3x1xi64>
  %j = stablehlo.iota dim = 1 : tensor<3x3x1xi64>
  %j2 = stablehlo.add %j, %off_r : tensor<3x3x1xi64>
  %idx = stablehlo.concatenate %i, %j2, dim = 2 : (tensor<3x3x1xi64>, tensor<3x3x1xi64>) -> tensor<3x3x2xi64>
  %g = "stablehlo.gather"(%f, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 2>, slice_sizes = array<i64: 1, 1>}> : (tensor<5x5xf32>, tensor<3x3x2xi64>) -> tensor<3x3xf32>
  return %g : tensor<3x3xf32>
}
// CHECK-LABEL: func.func @transposed_sliced_pred(
// CHECK-NOT: stablehlo.gather
// CHECK: stablehlo.transpose
// CHECK: stablehlo.slice
// CHECK: stablehlo.select
// CHECK-NEXT: return

// Nested static boundary select still folds into a clamped axis on both
// branches (max(i, 1) and max(i, 2)); only the data-dependent predicate splits.
func.func @nested_static_select(%f: tensor<5xf32>, %p: tensor<4xi1>) -> tensor<4xf32> {
  %i = stablehlo.iota dim = 0 : tensor<4xi64>
  %c1 = stablehlo.constant dense<1> : tensor<4xi64>
  %c2 = stablehlo.constant dense<2> : tensor<4xi64>
  %lt2 = stablehlo.compare LT, %i, %c2 : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
  %inner = stablehlo.select %p, %c1, %c2 : tensor<4xi1>, tensor<4xi64>
  %idx = stablehlo.select %lt2, %inner, %i : tensor<4xi1>, tensor<4xi64>
  %g = "stablehlo.gather"(%f, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<5xf32>, tensor<4xi64>) -> tensor<4xf32>
  return %g : tensor<4xf32>
}
// CHECK-LABEL: func.func @nested_static_select(
// CHECK-NOT: stablehlo.gather
// CHECK: stablehlo.select
// CHECK-NOT: stablehlo.select
// CHECK-NEXT: return

// A piecewise-affine static select that cannot fold into one clamped ramp
// ([0, 0, 2, 3]) also splits into slices and a select.
func.func @piecewise_static_select(%f: tensor<5xf32>) -> tensor<4xf32> {
  %i = stablehlo.iota dim = 0 : tensor<4xi64>
  %c0 = stablehlo.constant dense<0> : tensor<4xi64>
  %c2 = stablehlo.constant dense<2> : tensor<4xi64>
  %lt2 = stablehlo.compare LT, %i, %c2 : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
  %idx = stablehlo.select %lt2, %c0, %i : tensor<4xi1>, tensor<4xi64>
  %g = "stablehlo.gather"(%f, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<5xf32>, tensor<4xi64>) -> tensor<4xf32>
  return %g : tensor<4xf32>
}
// CHECK-LABEL: func.func @piecewise_static_select(
// CHECK-NOT: stablehlo.gather
// CHECK: stablehlo.select
// CHECK-NEXT: return

// Pattern order: gather_of_scatter_simplify folds the gather whole before
// gather_select_start_indices splits it.
func.func @order_gather_of_scatter(%x: tensor<5xf32>, %u: tensor<4xf32>, %p: tensor<4xi1>) -> tensor<4xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<4xi64>
  %i = stablehlo.iota dim = 0 : tensor<4xi64>
  %ip1 = stablehlo.add %i, %c1 : tensor<4xi64>
  %idx = stablehlo.select %p, %i, %ip1 : tensor<4xi1>, tensor<4xi64>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, unique_indices = true}> ({
  ^bb0(%arg0: tensor<f32>, %arg1: tensor<f32>):
    stablehlo.return %arg1 : tensor<f32>
  }) : (tensor<5xf32>, tensor<4xi64>, tensor<4xf32>) -> tensor<5xf32>
  %g = "stablehlo.gather"(%s, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<5xf32>, tensor<4xi64>) -> tensor<4xf32>
  return %g : tensor<4xf32>
}
// ORDER-LABEL: func.func @order_gather_of_scatter(
// ORDER-SAME: %{{.+}}: tensor<5xf32>, %[[U:.+]]: tensor<4xf32>, %{{.+}}: tensor<4xi1>)
// ORDER-NEXT: return %[[U]]

// Negative: more than 8 leaves (4 independent predicates -> 16 leaves).
func.func @too_many_leaves(%f: tensor<10xf32>, %p0: tensor<4xi1>, %p1: tensor<4xi1>, %p2: tensor<4xi1>, %p3: tensor<4xi1>) -> tensor<4xf32> {
  %i = stablehlo.iota dim = 0 : tensor<4xi64>
  %a0 = stablehlo.convert %p0 : (tensor<4xi1>) -> tensor<4xi64>
  %a1 = stablehlo.convert %p1 : (tensor<4xi1>) -> tensor<4xi64>
  %a2 = stablehlo.convert %p2 : (tensor<4xi1>) -> tensor<4xi64>
  %a3 = stablehlo.convert %p3 : (tensor<4xi1>) -> tensor<4xi64>
  %s0 = stablehlo.add %i, %a0 : tensor<4xi64>
  %s1 = stablehlo.add %s0, %a1 : tensor<4xi64>
  %s2 = stablehlo.add %s1, %a2 : tensor<4xi64>
  %idx = stablehlo.add %s2, %a3 : tensor<4xi64>
  %g = "stablehlo.gather"(%f, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<10xf32>, tensor<4xi64>) -> tensor<4xf32>
  return %g : tensor<4xf32>
}
// CHECK-LABEL: func.func @too_many_leaves(
// CHECK: "stablehlo.gather"
// CHECK-NEXT: return

// Negative: a branch arm reads a runtime index table.
func.func @runtime_table_branch(%f: tensor<5xf32>, %p: tensor<4xi1>, %rt: tensor<4xi64>) -> tensor<4xf32> {
  %i = stablehlo.iota dim = 0 : tensor<4xi64>
  %idx = stablehlo.select %p, %i, %rt : tensor<4xi1>, tensor<4xi64>
  %g = "stablehlo.gather"(%f, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<5xf32>, tensor<4xi64>) -> tensor<4xf32>
  return %g : tensor<4xf32>
}
// CHECK-LABEL: func.func @runtime_table_branch(
// CHECK: "stablehlo.gather"
// CHECK-NEXT: return

// Negative: a branchless gather is left for gather_op_canon.
func.func @no_branch_left_for_canon(%f: tensor<5xf32>) -> tensor<4xf32> {
  %i = stablehlo.iota dim = 0 : tensor<4xi64>
  %g = "stablehlo.gather"(%f, %i) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<5xf32>, tensor<4xi64>) -> tensor<4xf32>
  return %g : tensor<4xf32>
}
// CHECK-LABEL: func.func @no_branch_left_for_canon(
// CHECK: "stablehlo.gather"
// CHECK-NEXT: return

// Regression: branch-dependent value memoized at top level must not leak into
// the branchless compare analysis inside a transposed select.
func.func @memo_select_transpose(%f: tensor<5xf32>, %p: tensor<3x3xi1>) -> tensor<3x3xf32> {
  %d = stablehlo.convert %p : (tensor<3x3xi1>) -> tensor<3x3xi64>
  %c1 = stablehlo.constant dense<1> : tensor<3x3xi64>
  %c2 = stablehlo.constant dense<2> : tensor<3x3xi64>
  %c3 = stablehlo.constant dense<3> : tensor<3x3xi64>
  %cmp = stablehlo.compare EQ, %d, %c1 : (tensor<3x3xi64>, tensor<3x3xi64>) -> tensor<3x3xi1>
  %sel = stablehlo.select %cmp, %c2, %c3 : tensor<3x3xi1>, tensor<3x3xi64>
  %sel_t = stablehlo.transpose %sel, dims = [1, 0] : (tensor<3x3xi64>) -> tensor<3x3xi64>
  %idx = stablehlo.add %d, %sel_t : tensor<3x3xi64>
  %g = "stablehlo.gather"(%f, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 2>, slice_sizes = array<i64: 1>}> : (tensor<5xf32>, tensor<3x3xi64>) -> tensor<3x3xf32>
  return %g : tensor<3x3xf32>
}
// CHECK-LABEL: func.func @memo_select_transpose(
// CHECK-NOT: stablehlo.gather
// CHECK: stablehlo.transpose %{{.+}}, dims = [1, 0] : (tensor<3x3xi1>) -> tensor<3x3xi1>
// CHECK: stablehlo.select
// CHECK: stablehlo.select
// CHECK: %[[RET:.+]] = stablehlo.select
// CHECK-NEXT: return %[[RET]]

// Regression: branch-dependent value memoized at top level must not leak into
// branchless concatenation along a non-index-vector dim under a slice.
func.func @memo_concat_slice(%f: tensor<5xf32>, %p: tensor<2x2xi1>) -> tensor<2x2xf32> {
  %d = stablehlo.convert %p : (tensor<2x2xi1>) -> tensor<2x2xi64>
  %cat = stablehlo.concatenate %d, %d, dim = 0 : (tensor<2x2xi64>, tensor<2x2xi64>) -> tensor<4x2xi64>
  %sl = stablehlo.slice %cat [1:3, 0:2] : (tensor<4x2xi64>) -> tensor<2x2xi64>
  %idx = stablehlo.add %d, %sl : tensor<2x2xi64>
  %g = "stablehlo.gather"(%f, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 2>, slice_sizes = array<i64: 1>}> : (tensor<5xf32>, tensor<2x2xi64>) -> tensor<2x2xf32>
  return %g : tensor<2x2xf32>
}
// CHECK-LABEL: func.func @memo_concat_slice(
// CHECK: "stablehlo.gather"
// CHECK-NEXT: return

// Regression: scalar clamp bound produced by reshaping a ranked select must
// broadcast the predicate back to the clamp shape (including under an outer slice).
func.func @clamp_scalar_bound_sliced(%f: tensor<5xf32>, %p: tensor<1xi1>) -> tensor<3xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<1xi64>
  %c2 = stablehlo.constant dense<2> : tensor<1xi64>
  %s1 = stablehlo.select %p, %c0, %c2 : tensor<1xi1>, tensor<1xi64>
  %min = stablehlo.reshape %s1 : (tensor<1xi64>) -> tensor<i64>
  %max = stablehlo.constant dense<3> : tensor<i64>
  %i = stablehlo.iota dim = 0 : tensor<4xi64>
  %cl = stablehlo.clamp %min, %i, %max : (tensor<i64>, tensor<4xi64>, tensor<i64>) -> tensor<4xi64>
  %idx = stablehlo.slice %cl [1:4] : (tensor<4xi64>) -> tensor<3xi64>
  %g = "stablehlo.gather"(%f, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<5xf32>, tensor<3xi64>) -> tensor<3xf32>
  return %g : tensor<3xf32>
}
// CHECK-LABEL: func.func @clamp_scalar_bound_sliced(
// CHECK-NOT: stablehlo.gather
// CHECK: stablehlo.broadcast_in_dim
// CHECK: stablehlo.select
// CHECK-NEXT: return

// Predicate broadcast into both a unit and a multi-component index vector dim.
func.func @broadcast_pred_vec_dim(%f: tensor<5x5xf32>, %p: tensor<3x2xi1>) -> tensor<2x3xf32> {
  %d = stablehlo.convert %p : (tensor<3x2xi1>) -> tensor<3x2xi64>
  %db = stablehlo.broadcast_in_dim %d, dims = [1, 2] : (tensor<3x2xi64>) -> tensor<2x3x2xi64>
  %i = stablehlo.iota dim = 0 : tensor<2x3x1xi64>
  %j = stablehlo.iota dim = 1 : tensor<2x3x1xi64>
  %base = stablehlo.concatenate %i, %j, dim = 2 : (tensor<2x3x1xi64>, tensor<2x3x1xi64>) -> tensor<2x3x2xi64>
  %idx = stablehlo.add %base, %db : tensor<2x3x2xi64>
  %g = "stablehlo.gather"(%f, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 2>, slice_sizes = array<i64: 1, 1>}> : (tensor<5x5xf32>, tensor<2x3x2xi64>) -> tensor<2x3xf32>
  return %g : tensor<2x3xf32>
}
// CHECK-LABEL: func.func @broadcast_pred_vec_dim(
// CHECK-NOT: stablehlo.gather
// CHECK: stablehlo.broadcast_in_dim %{{.+}}, dims = [1, 2] : (tensor<3x1xi1>) -> tensor<2x3x1xi1>
// CHECK: stablehlo.select
// CHECK: stablehlo.select
// CHECK: %[[RET:.+]] = stablehlo.select
// CHECK-NEXT: return %[[RET]]

// Non-trailing index_vector_dim = 0 through reshape, strided slice, and transpose.
func.func @non_trailing_ivd_views(%f: tensor<5x5xf32>, %p: tensor<4x2x2xi1>) -> tensor<2x2xf32> {
  %d = stablehlo.convert %p : (tensor<4x2x2xi1>) -> tensor<4x2x2xi64>
  %dr = stablehlo.reshape %d : (tensor<4x2x2xi64>) -> tensor<1x4x2x2xi64>
  %ds = stablehlo.slice %dr [0:1, 0:4:2, 0:2, 0:2] : (tensor<1x4x2x2xi64>) -> tensor<1x2x2x2xi64>
  %dr2 = stablehlo.reshape %ds : (tensor<1x2x2x2xi64>) -> tensor<2x2x2xi64>
  %dt = stablehlo.transpose %dr2, dims = [2, 1, 0] : (tensor<2x2x2xi64>) -> tensor<2x2x2xi64>
  %i = stablehlo.iota dim = 1 : tensor<1x2x2xi64>
  %j = stablehlo.iota dim = 2 : tensor<1x2x2xi64>
  %base = stablehlo.concatenate %i, %j, dim = 0 : (tensor<1x2x2xi64>, tensor<1x2x2xi64>) -> tensor<2x2x2xi64>
  %idx = stablehlo.add %base, %dt : tensor<2x2x2xi64>
  %g = "stablehlo.gather"(%f, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 0>, slice_sizes = array<i64: 1, 1>}> : (tensor<5x5xf32>, tensor<2x2x2xi64>) -> tensor<2x2xf32>
  return %g : tensor<2x2xf32>
}
// CHECK-LABEL: func.func @non_trailing_ivd_views(
// CHECK-NOT: stablehlo.gather
// CHECK: stablehlo.slice %{{.+}} [0:1, 0:4:2, 0:2, 0:1] : (tensor<1x4x2x1xi1>) -> tensor<1x2x2x1xi1>
// CHECK: stablehlo.transpose %{{.+}}, dims = [2, 1, 0] : (tensor<2x2x1xi1>) -> tensor<1x2x2xi1>
// CHECK: stablehlo.select
// CHECK: stablehlo.select
// CHECK: %[[RET:.+]] = stablehlo.select
// CHECK-NEXT: return %[[RET]]

// Exact leaf-budget boundary: 3 independent predicates -> 8 leaves (rewritten).
func.func @eight_leaves_exact(%f: tensor<8xf32>, %p0: tensor<4xi1>, %p1: tensor<4xi1>, %p2: tensor<4xi1>) -> tensor<4xf32> {
  %i = stablehlo.iota dim = 0 : tensor<4xi64>
  %a0 = stablehlo.convert %p0 : (tensor<4xi1>) -> tensor<4xi64>
  %a1 = stablehlo.convert %p1 : (tensor<4xi1>) -> tensor<4xi64>
  %a2 = stablehlo.convert %p2 : (tensor<4xi1>) -> tensor<4xi64>
  %s0 = stablehlo.add %i, %a0 : tensor<4xi64>
  %s1 = stablehlo.add %s0, %a1 : tensor<4xi64>
  %idx = stablehlo.add %s1, %a2 : tensor<4xi64>
  %g = "stablehlo.gather"(%f, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<8xf32>, tensor<4xi64>) -> tensor<4xf32>
  return %g : tensor<4xf32>
}
// CHECK-LABEL: func.func @eight_leaves_exact(
// CHECK-NOT: stablehlo.gather
// CHECK-COUNT-7: stablehlo.select
// CHECK-NEXT: return

// Exact leaf-budget boundary: 9-leaf unbalanced chain is rejected (> 8).
func.func @nine_leaves_rejected(%f: tensor<12xf32>, %p0: tensor<4xi1>, %p1: tensor<4xi1>, %p2: tensor<4xi1>, %p3: tensor<4xi1>, %p4: tensor<4xi1>, %p5: tensor<4xi1>, %p6: tensor<4xi1>, %p7: tensor<4xi1>) -> tensor<4xf32> {
  %i = stablehlo.iota dim = 0 : tensor<4xi64>
  %c0 = stablehlo.constant dense<0> : tensor<4xi64>
  %c1 = stablehlo.constant dense<1> : tensor<4xi64>
  %c2 = stablehlo.constant dense<2> : tensor<4xi64>
  %c3 = stablehlo.constant dense<3> : tensor<4xi64>
  %c4 = stablehlo.constant dense<4> : tensor<4xi64>
  %c5 = stablehlo.constant dense<5> : tensor<4xi64>
  %c6 = stablehlo.constant dense<6> : tensor<4xi64>
  %c7 = stablehlo.constant dense<7> : tensor<4xi64>
  %c8 = stablehlo.constant dense<8> : tensor<4xi64>
  %s7 = stablehlo.select %p7, %c7, %c8 : tensor<4xi1>, tensor<4xi64>
  %s6 = stablehlo.select %p6, %c6, %s7 : tensor<4xi1>, tensor<4xi64>
  %s5 = stablehlo.select %p5, %c5, %s6 : tensor<4xi1>, tensor<4xi64>
  %s4 = stablehlo.select %p4, %c4, %s5 : tensor<4xi1>, tensor<4xi64>
  %s3 = stablehlo.select %p3, %c3, %s4 : tensor<4xi1>, tensor<4xi64>
  %s2 = stablehlo.select %p2, %c2, %s3 : tensor<4xi1>, tensor<4xi64>
  %s1 = stablehlo.select %p1, %c1, %s2 : tensor<4xi1>, tensor<4xi64>
  %s0 = stablehlo.select %p0, %c0, %s1 : tensor<4xi1>, tensor<4xi64>
  %idx = stablehlo.add %i, %s0 : tensor<4xi64>
  %g = "stablehlo.gather"(%f, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<12xf32>, tensor<4xi64>) -> tensor<4xf32>
  return %g : tensor<4xf32>
}
// CHECK-LABEL: func.func @nine_leaves_rejected(
// CHECK: "stablehlo.gather"
// CHECK-NEXT: return

// Branch inside PadOp along index_vector_dim.
func.func @padded_index_vec(%f: tensor<5x5xf32>, %p: tensor<3x3x1xi1>) -> tensor<3x3xf32> {
  %d = stablehlo.convert %p : (tensor<3x3x1xi1>) -> tensor<3x3x1xi64>
  %i = stablehlo.iota dim = 0 : tensor<3x3x1xi64>
  %i1 = stablehlo.add %i, %d : tensor<3x3x1xi64>
  %pv = stablehlo.constant dense<2> : tensor<i64>
  %idx = stablehlo.pad %i1, %pv, low = [0, 0, 0], high = [0, 0, 1], interior = [0, 0, 0] : (tensor<3x3x1xi64>, tensor<i64>) -> tensor<3x3x2xi64>
  %g = "stablehlo.gather"(%f, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 2>, slice_sizes = array<i64: 1, 1>}> : (tensor<5x5xf32>, tensor<3x3x2xi64>) -> tensor<3x3xf32>
  return %g : tensor<3x3xf32>
}
// CHECK-LABEL: func.func @padded_index_vec(
// CHECK-NOT: stablehlo.gather
// CHECK: stablehlo.select
// CHECK-NEXT: return

// Gather with operand_batching_dims and start_indices_batching_dims.
func.func @batching_dims_3d(%f: tensor<2x4x4xf32>, %p: tensor<2x3x3x1xi1>) -> tensor<2x3x3xf32> {
  %d = stablehlo.convert %p : (tensor<2x3x3x1xi1>) -> tensor<2x3x3x1xi64>
  %i = stablehlo.iota dim = 1 : tensor<2x3x3x1xi64>
  %j = stablehlo.iota dim = 2 : tensor<2x3x3x1xi64>
  %j1 = stablehlo.add %j, %d : tensor<2x3x3x1xi64>
  %idx = stablehlo.concatenate %i, %j1, dim = 3 : (tensor<2x3x3x1xi64>, tensor<2x3x3x1xi64>) -> tensor<2x3x3x2xi64>
  %g = "stablehlo.gather"(%f, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [1, 2], operand_batching_dims = [0], start_indices_batching_dims = [0], start_index_map = [1, 2], index_vector_dim = 3>, slice_sizes = array<i64: 1, 1, 1>}> : (tensor<2x4x4xf32>, tensor<2x3x3x2xi64>) -> tensor<2x3x3xf32>
  return %g : tensor<2x3x3xf32>
}
// CHECK-LABEL: func.func @batching_dims_3d(
// CHECK-NOT: stablehlo.gather
// CHECK: stablehlo.select
// CHECK-NEXT: return

// 0-D scalar gather output (tensor<1xi64> start indices -> tensor<f32>).
func.func @scalar_output_gather(%f: tensor<4xf32>, %p: tensor<1xi1>) -> tensor<f32> {
  %c1 = stablehlo.constant dense<1> : tensor<1xi64>
  %c3 = stablehlo.constant dense<3> : tensor<1xi64>
  %idx = stablehlo.select %p, %c1, %c3 : tensor<1xi1>, tensor<1xi64>
  %g = "stablehlo.gather"(%f, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 0>, slice_sizes = array<i64: 1>}> : (tensor<4xf32>, tensor<1xi64>) -> tensor<f32>
  return %g : tensor<f32>
}
// CHECK-LABEL: func.func @scalar_output_gather(
// CHECK-NOT: stablehlo.gather
// CHECK: stablehlo.select %{{.+}}, %{{.+}}, %{{.+}} : tensor<i1>, tensor<f32>
// CHECK-NEXT: return

// Negative: unsigned subtraction underflows at i = 0 (wrapping to 2^32 - 1 ->
// clamps to upper bound, not lower bound), so must not rewrite.
func.func @unsigned_underflow_rejected(%f: tensor<4xf32>, %p: tensor<4xi1>) -> tensor<4xf32> {
  %i = stablehlo.iota dim = 0 : tensor<4xui32>
  %d = stablehlo.convert %p : (tensor<4xi1>) -> tensor<4xui32>
  %idx = stablehlo.subtract %i, %d : tensor<4xui32>
  %g = "stablehlo.gather"(%f, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<4xf32>, tensor<4xui32>) -> tensor<4xf32>
  return %g : tensor<4xf32>
}
// CHECK-LABEL: func.func @unsigned_underflow_rejected(
// CHECK: "stablehlo.gather"
// CHECK-NEXT: return

func.func @main() {
  %f18 = stablehlo.iota dim = 0 : tensor<18xf32>
  %f36 = stablehlo.reshape %f18 : (tensor<18xf32>) -> tensor<3x6xf32>
  %u = stablehlo.constant dense<[[-1.0, 0.0, 1.0, 2.0], [3.0, -2.0, 0.0, -0.5], [0.0, 1.0, -1.0, 0.0]]> : tensor<3x4xf32>
  %r0 = func.call @upwind_three_way(%f36, %u) : (tensor<3x6xf32>, tensor<3x4xf32>) -> tensor<3x4xf32>
  %e0 = stablehlo.constant dense<[[2.0, 2.0, 2.0, 3.0], [6.0, 9.0, 9.0, 11.0], [13.0, 13.0, 16.0, 16.0]]> : tensor<3x4xf32>
  "check.expect_eq"(%r0, %e0) : (tensor<3x4xf32>, tensor<3x4xf32>) -> ()

  // cond[0] = true asks for index -1 (-> 0); cond[1] = false asks for 3;
  // cond[2] = false asks for 4 (-> 3).
  %f4 = stablehlo.constant dense<[10.0, 20.0, 30.0, 40.0]> : tensor<4xf32>
  %c_bnd = stablehlo.constant dense<[true, false, false, true]> : tensor<4xi1>
  %r1 = func.call @boundary_clamped_branch(%f4, %c_bnd) : (tensor<4xf32>, tensor<4xi1>) -> tensor<4xf32>
  %e1 = stablehlo.constant dense<[10.0, 40.0, 40.0, 30.0]> : tensor<4xf32>
  "check.expect_eq"(%r1, %e1) : (tensor<4xf32>, tensor<4xf32>) -> ()

  %f20 = stablehlo.iota dim = 0 : tensor<20xf32>
  %f45 = stablehlo.reshape %f20 : (tensor<20xf32>) -> tensor<4x5xf32>
  %p341 = stablehlo.constant dense<[[[true], [false], [true], [false]], [[false], [true], [false], [true]], [[true], [true], [false], [false]]]> : tensor<3x4x1xi1>
  %r2 = func.call @shared_predicate_2d(%f45, %p341) : (tensor<4x5xf32>, tensor<3x4x1xi1>) -> tensor<3x4xf32>
  %e2 = stablehlo.constant dense<[[0.0, 7.0, 2.0, 9.0], [11.0, 6.0, 13.0, 8.0], [10.0, 11.0, 18.0, 19.0]]> : tensor<3x4xf32>
  "check.expect_eq"(%r2, %e2) : (tensor<3x4xf32>, tensor<3x4xf32>) -> ()

  %p342 = stablehlo.constant dense<[[[true, false], [false, true], [true, true], [false, false]], [[false, true], [true, false], [false, false], [true, true]], [[true, true], [false, false], [true, false], [false, true]]]> : tensor<3x4x2xi1>
  %r3 = func.call @distinct_pred_components(%f45, %p342) : (tensor<4x5xf32>, tensor<3x4x2xi1>) -> tensor<3x4xf32>
  %e3 = stablehlo.constant dense<[[1.0, 6.0, 2.0, 9.0], [10.0, 7.0, 13.0, 8.0], [10.0, 17.0, 13.0, 18.0]]> : tensor<3x4xf32>
  "check.expect_eq"(%r3, %e3) : (tensor<3x4xf32>, tensor<3x4xf32>) -> ()

  %f5 = stablehlo.constant dense<[10.0, 20.0, 30.0, 40.0, 50.0]> : tensor<5xf32>
  %pt = stablehlo.constant dense<true> : tensor<i1>
  %pf = stablehlo.constant dense<false> : tensor<i1>
  %r4t = func.call @scalar_predicate(%f5, %pt) : (tensor<5xf32>, tensor<i1>) -> tensor<4xf32>
  %e4t = stablehlo.constant dense<[10.0, 20.0, 30.0, 40.0]> : tensor<4xf32>
  "check.expect_eq"(%r4t, %e4t) : (tensor<4xf32>, tensor<4xf32>) -> ()
  %r4f = func.call @scalar_predicate(%f5, %pf) : (tensor<5xf32>, tensor<i1>) -> tensor<4xf32>
  %e4f = stablehlo.constant dense<[20.0, 30.0, 40.0, 50.0]> : tensor<4xf32>
  "check.expect_eq"(%r4f, %e4f) : (tensor<4xf32>, tensor<4xf32>) -> ()

  %f10 = stablehlo.iota dim = 0 : tensor<10xf32>
  %f52 = stablehlo.reshape %f10 : (tensor<10xf32>) -> tensor<5x2xf32>
  %p41 = stablehlo.constant dense<[[true], [false], [true], [false]]> : tensor<4x1xi1>
  %r5 = func.call @offset_dim_window(%f52, %p41) : (tensor<5x2xf32>, tensor<4x1xi1>) -> tensor<4x2xf32>
  %e5 = stablehlo.constant dense<[[0.0, 1.0], [4.0, 5.0], [4.0, 5.0], [8.0, 9.0]]> : tensor<4x2xf32>
  "check.expect_eq"(%r5, %e5) : (tensor<4x2xf32>, tensor<4x2xf32>) -> ()

  %f25 = stablehlo.iota dim = 0 : tensor<25xf32>
  %f55 = stablehlo.reshape %f25 : (tensor<25xf32>) -> tensor<5x5xf32>
  %p45 = stablehlo.constant dense<[[false, true, false, true, false], [true, false, true, false, true], [false, true, true, false, false], [true, true, false, true, false]]> : tensor<4x5xi1>
  %r6 = func.call @transposed_sliced_pred(%f55, %p45) : (tensor<5x5xf32>, tensor<4x5xi1>) -> tensor<3x3xf32>
  %e6 = stablehlo.constant dense<[[1.0, 1.0, 3.0], [5.0, 7.0, 8.0], [11.0, 11.0, 12.0]]> : tensor<3x3xf32>
  "check.expect_eq"(%r6, %e6) : (tensor<3x3xf32>, tensor<3x3xf32>) -> ()

  %p4 = stablehlo.constant dense<[true, false, true, false]> : tensor<4xi1>
  %r7 = func.call @nested_static_select(%f5, %p4) : (tensor<5xf32>, tensor<4xi1>) -> tensor<4xf32>
  %e7 = stablehlo.constant dense<[20.0, 30.0, 30.0, 40.0]> : tensor<4xf32>
  "check.expect_eq"(%r7, %e7) : (tensor<4xf32>, tensor<4xf32>) -> ()

  %r8 = func.call @piecewise_static_select(%f5) : (tensor<5xf32>) -> tensor<4xf32>
  %e8 = stablehlo.constant dense<[10.0, 10.0, 30.0, 40.0]> : tensor<4xf32>
  "check.expect_eq"(%r8, %e8) : (tensor<4xf32>, tensor<4xf32>) -> ()

  // Asymmetric p33: p[0,1]=true != p[1,0]=false catches memo leakage across transpose.
  %p33 = stablehlo.constant dense<[[true, true, false], [false, false, true], [true, false, false]]> : tensor<3x3xi1>
  %r9 = func.call @memo_select_transpose(%f5, %p33) : (tensor<5xf32>, tensor<3x3xi1>) -> tensor<3x3xf32>
  %e9 = stablehlo.constant dense<[[40.0, 50.0, 30.0], [30.0, 40.0, 50.0], [50.0, 30.0, 40.0]]> : tensor<3x3xf32>
  "check.expect_eq"(%r9, %e9) : (tensor<3x3xf32>, tensor<3x3xf32>) -> ()

  %p22 = stablehlo.constant dense<[[true, false], [false, true]]> : tensor<2x2xi1>
  %r10 = func.call @memo_concat_slice(%f5, %p22) : (tensor<5xf32>, tensor<2x2xi1>) -> tensor<2x2xf32>
  %e10 = stablehlo.constant dense<[[20.0, 20.0], [20.0, 20.0]]> : tensor<2x2xf32>
  "check.expect_eq"(%r10, %e10) : (tensor<2x2xf32>, tensor<2x2xf32>) -> ()

  %p1t = stablehlo.constant dense<[true]> : tensor<1xi1>
  %p1f = stablehlo.constant dense<[false]> : tensor<1xi1>
  %r11t = func.call @clamp_scalar_bound_sliced(%f5, %p1t) : (tensor<5xf32>, tensor<1xi1>) -> tensor<3xf32>
  %e11t = stablehlo.constant dense<[20.0, 30.0, 40.0]> : tensor<3xf32>
  "check.expect_eq"(%r11t, %e11t) : (tensor<3xf32>, tensor<3xf32>) -> ()
  %r11f = func.call @clamp_scalar_bound_sliced(%f5, %p1f) : (tensor<5xf32>, tensor<1xi1>) -> tensor<3xf32>
  %e11f = stablehlo.constant dense<[30.0, 30.0, 40.0]> : tensor<3xf32>
  "check.expect_eq"(%r11f, %e11f) : (tensor<3xf32>, tensor<3xf32>) -> ()

  %p32 = stablehlo.constant dense<[[true, false], [false, true], [true, true]]> : tensor<3x2xi1>
  %r12 = func.call @broadcast_pred_vec_dim(%f55, %p32) : (tensor<5x5xf32>, tensor<3x2xi1>) -> tensor<2x3xf32>
  %e12 = stablehlo.constant dense<[[5.0, 2.0, 8.0], [10.0, 7.0, 13.0]]> : tensor<2x3xf32>
  "check.expect_eq"(%r12, %e12) : (tensor<2x3xf32>, tensor<2x3xf32>) -> ()

  %p422 = stablehlo.constant dense<[[[true, false], [false, true]], [[false, false], [false, false]], [[false, true], [true, false]], [[true, true], [true, true]]]> : tensor<4x2x2xi1>
  %r13 = func.call @non_trailing_ivd_views(%f55, %p422) : (tensor<5x5xf32>, tensor<4x2x2xi1>) -> tensor<2x2xf32>
  %e13 = stablehlo.constant dense<[[5.0, 2.0], [6.0, 11.0]]> : tensor<2x2xf32>
  "check.expect_eq"(%r13, %e13) : (tensor<2x2xf32>, tensor<2x2xf32>) -> ()

  %f8 = stablehlo.iota dim = 0 : tensor<8xf32>
  %q0 = stablehlo.constant dense<[true, false, true, false]> : tensor<4xi1>
  %q1 = stablehlo.constant dense<[false, true, true, false]> : tensor<4xi1>
  %q2 = stablehlo.constant dense<[true, true, false, true]> : tensor<4xi1>
  %r14 = func.call @eight_leaves_exact(%f8, %q0, %q1, %q2) : (tensor<8xf32>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>) -> tensor<4xf32>
  %e14 = stablehlo.constant dense<[2.0, 3.0, 4.0, 4.0]> : tensor<4xf32>
  "check.expect_eq"(%r14, %e14) : (tensor<4xf32>, tensor<4xf32>) -> ()

  %p331 = stablehlo.reshape %p33 : (tensor<3x3xi1>) -> tensor<3x3x1xi1>
  %r15 = func.call @padded_index_vec(%f55, %p331) : (tensor<5x5xf32>, tensor<3x3x1xi1>) -> tensor<3x3xf32>
  %e15 = stablehlo.constant dense<[[7.0, 7.0, 2.0], [7.0, 7.0, 12.0], [17.0, 12.0, 12.0]]> : tensor<3x3xf32>
  "check.expect_eq"(%r15, %e15) : (tensor<3x3xf32>, tensor<3x3xf32>) -> ()

  %f32 = stablehlo.iota dim = 0 : tensor<32xf32>
  %f244 = stablehlo.reshape %f32 : (tensor<32xf32>) -> tensor<2x4x4xf32>
  %p2331 = stablehlo.constant dense<[[[[true], [false], [true]], [[false], [true], [false]], [[true], [true], [false]]], [[[false], [true], [false]], [[true], [false], [true]], [[false], [false], [true]]]]> : tensor<2x3x3x1xi1>
  %r16 = func.call @batching_dims_3d(%f244, %p2331) : (tensor<2x4x4xf32>, tensor<2x3x3x1xi1>) -> tensor<2x3x3xf32>
  %e16 = stablehlo.constant dense<[[[1.0, 1.0, 3.0], [4.0, 6.0, 6.0], [9.0, 10.0, 10.0]], [[16.0, 18.0, 18.0], [21.0, 21.0, 23.0], [24.0, 25.0, 27.0]]]> : tensor<2x3x3xf32>
  "check.expect_eq"(%r16, %e16) : (tensor<2x3x3xf32>, tensor<2x3x3xf32>) -> ()

  %r17t = func.call @scalar_output_gather(%f4, %p1t) : (tensor<4xf32>, tensor<1xi1>) -> tensor<f32>
  %e17t = stablehlo.constant dense<20.0> : tensor<f32>
  "check.expect_eq"(%r17t, %e17t) : (tensor<f32>, tensor<f32>) -> ()
  %r17f = func.call @scalar_output_gather(%f4, %p1f) : (tensor<4xf32>, tensor<1xi1>) -> tensor<f32>
  %e17f = stablehlo.constant dense<40.0> : tensor<f32>
  "check.expect_eq"(%r17f, %e17f) : (tensor<f32>, tensor<f32>) -> ()

  // Unsigned 0 - 1 wraps to 2^32 - 1, clamping to f4[3] = 40.0 (not f4[0]).
  %r18 = func.call @unsigned_underflow_rejected(%f4, %q0) : (tensor<4xf32>, tensor<4xi1>) -> tensor<4xf32>
  %e18 = stablehlo.constant dense<[40.0, 20.0, 20.0, 40.0]> : tensor<4xf32>
  "check.expect_eq"(%r18, %e18) : (tensor<4xf32>, tensor<4xf32>) -> ()
  return
}
