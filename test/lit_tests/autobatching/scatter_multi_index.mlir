// RUN: enzymexlamlir-opt --enzyme-hlo-opt="enable_auto_batching_passes=true" %s | FileCheck %s

// Reproducer for Reactant.jl#3979 (`pair!`): 2D constant indirect indices
// a = [mod1(3n, 8)], b = [cld(n, 8)] for n in 1..64. Neither a nor b is
// individually unique, but every pair (a[n], b[n]) is distinct.
// CHECK-LABEL: func.func @pair_reactant_64
// CHECK-NOT: stablehlo.while
// CHECK-NOT: stablehlo.clamp
// CHECK: %[[RESULT:.*]] = "stablehlo.scatter"(%arg0, %{{.*}}, %arg1)
// CHECK-SAME: inserted_window_dims = [0, 1]
// CHECK-SAME: scatter_dims_to_operand_dims = [0, 1]
// CHECK-SAME: index_vector_dim = 1
// CHECK-SAME: unique_indices = true
// CHECK: return %[[RESULT]] : tensor<8x8xf64>
func.func @pair_reactant_64(%y: tensor<8x8xf64>, %x: tensor<64xf64>) -> tensor<8x8xf64> {
  %c0_i64 = stablehlo.constant dense<0> : tensor<i64>
  %c1_i64 = stablehlo.constant dense<1> : tensor<i64>
  %c64_i64 = stablehlo.constant dense<64> : tensor<i64>
  %c1_i32 = stablehlo.constant dense<1> : tensor<i32>
  %a = stablehlo.constant dense<[
    3, 6, 1, 4, 7, 2, 5, 8, 3, 6, 1, 4, 7, 2, 5, 8,
    3, 6, 1, 4, 7, 2, 5, 8, 3, 6, 1, 4, 7, 2, 5, 8,
    3, 6, 1, 4, 7, 2, 5, 8, 3, 6, 1, 4, 7, 2, 5, 8,
    3, 6, 1, 4, 7, 2, 5, 8, 3, 6, 1, 4, 7, 2, 5, 8
  ]> : tensor<64xi64>
  %b = stablehlo.constant dense<[
    1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2,
    3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4,
    5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6,
    7, 7, 7, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8, 8
  ]> : tensor<64xi64>
  %res:2 = stablehlo.while(%iv = %c0_i64, %out = %y) : tensor<i64>, tensor<8x8xf64>
    cond {
      %cond = stablehlo.compare LT, %iv, %c64_i64 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %cond : tensor<i1>
    } do {
      %next = stablehlo.add %iv, %c1_i64 : tensor<i64>
      %src_idx = stablehlo.convert %iv : (tensor<i64>) -> tensor<i32>
      %xv = stablehlo.dynamic_slice %x, %src_idx, sizes = [1] : (tensor<64xf64>, tensor<i32>) -> tensor<1xf64>
      %upd = stablehlo.reshape %xv : (tensor<1xf64>) -> tensor<1x1xf64>
      %as = stablehlo.dynamic_slice %a, %src_idx, sizes = [1] : (tensor<64xi64>, tensor<i32>) -> tensor<1xi64>
      %a64 = stablehlo.reshape %as : (tensor<1xi64>) -> tensor<i64>
      %a32 = stablehlo.convert %a64 : (tensor<i64>) -> tensor<i32>
      %ai = stablehlo.subtract %a32, %c1_i32 : tensor<i32>
      %bs = stablehlo.dynamic_slice %b, %src_idx, sizes = [1] : (tensor<64xi64>, tensor<i32>) -> tensor<1xi64>
      %b64 = stablehlo.reshape %bs : (tensor<1xi64>) -> tensor<i64>
      %b32 = stablehlo.convert %b64 : (tensor<i64>) -> tensor<i32>
      %bi = stablehlo.subtract %b32, %c1_i32 : tensor<i32>
      %new_out = stablehlo.dynamic_update_slice %out, %upd, %ai, %bi : (tensor<8x8xf64>, tensor<1x1xf64>, tensor<i32>, tensor<i32>) -> tensor<8x8xf64>
      stablehlo.return %next, %new_out : tensor<i64>, tensor<8x8xf64>
    }
  return %res#1 : tensor<8x8xf64>
}

// Reproducer for Reactant.jl#3979 (`column!` with constant `a`):
// y[a[n], n] = x[n], where the second index is affine and in-bounds.
// CHECK-LABEL: func.func @column_const_reactant_64
// CHECK-NOT: stablehlo.while
// CHECK-NOT: stablehlo.clamp
// CHECK: %[[RESULT:.*]] = "stablehlo.scatter"(%arg0, %{{.*}}, %arg1)
// CHECK-SAME: inserted_window_dims = [0, 1]
// CHECK-SAME: scatter_dims_to_operand_dims = [0, 1]
// CHECK-SAME: index_vector_dim = 1
// CHECK-SAME: unique_indices = true
// CHECK: return %[[RESULT]] : tensor<8x64xf64>
func.func @column_const_reactant_64(%y: tensor<8x64xf64>, %x: tensor<64xf64>) -> tensor<8x64xf64> {
  %c0_i64 = stablehlo.constant dense<0> : tensor<i64>
  %c1_i64 = stablehlo.constant dense<1> : tensor<i64>
  %c64_i64 = stablehlo.constant dense<64> : tensor<i64>
  %c1_i32 = stablehlo.constant dense<1> : tensor<i32>
  %a = stablehlo.constant dense<[
    3, 6, 1, 4, 7, 2, 5, 8, 3, 6, 1, 4, 7, 2, 5, 8,
    3, 6, 1, 4, 7, 2, 5, 8, 3, 6, 1, 4, 7, 2, 5, 8,
    3, 6, 1, 4, 7, 2, 5, 8, 3, 6, 1, 4, 7, 2, 5, 8,
    3, 6, 1, 4, 7, 2, 5, 8, 3, 6, 1, 4, 7, 2, 5, 8
  ]> : tensor<64xi64>
  %res:2 = stablehlo.while(%iv = %c0_i64, %out = %y) : tensor<i64>, tensor<8x64xf64>
    cond {
      %cond = stablehlo.compare LT, %iv, %c64_i64 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %cond : tensor<i1>
    } do {
      %next = stablehlo.add %iv, %c1_i64 : tensor<i64>
      %src_idx = stablehlo.convert %iv : (tensor<i64>) -> tensor<i32>
      %xv = stablehlo.dynamic_slice %x, %src_idx, sizes = [1] : (tensor<64xf64>, tensor<i32>) -> tensor<1xf64>
      %upd = stablehlo.reshape %xv : (tensor<1xf64>) -> tensor<1x1xf64>
      %as = stablehlo.dynamic_slice %a, %src_idx, sizes = [1] : (tensor<64xi64>, tensor<i32>) -> tensor<1xi64>
      %a64 = stablehlo.reshape %as : (tensor<1xi64>) -> tensor<i64>
      %a32 = stablehlo.convert %a64 : (tensor<i64>) -> tensor<i32>
      %ai = stablehlo.subtract %a32, %c1_i32 : tensor<i32>
      %new_out = stablehlo.dynamic_update_slice %out, %upd, %ai, %src_idx : (tensor<8x64xf64>, tensor<1x1xf64>, tensor<i32>, tensor<i32>) -> tensor<8x64xf64>
      stablehlo.return %next, %new_out : tensor<i64>, tensor<8x64xf64>
    }
  return %res#1 : tensor<8x64xf64>
}

// Reproducer for Reactant.jl#3979 (`column!` with traced runtime `a`):
// The affine column index separates all iterations regardless of `a`; the
// runtime indirect index must be clamped to preserve DUS clamping semantics.
// CHECK-LABEL: func.func @column_traced_reactant_64
// CHECK-NOT: stablehlo.while
// CHECK: stablehlo.clamp
// CHECK: %[[RESULT:.*]] = "stablehlo.scatter"(%arg0, %{{.*}}, %arg1)
// CHECK-SAME: inserted_window_dims = [0, 1]
// CHECK-SAME: scatter_dims_to_operand_dims = [0, 1]
// CHECK-SAME: index_vector_dim = 1
// CHECK-SAME: unique_indices = true
// CHECK: return %[[RESULT]] : tensor<8x64xf64>
func.func @column_traced_reactant_64(%y: tensor<8x64xf64>, %x: tensor<64xf64>, %a: tensor<64xi64>) -> tensor<8x64xf64> {
  %c0_i64 = stablehlo.constant dense<0> : tensor<i64>
  %c1_i64 = stablehlo.constant dense<1> : tensor<i64>
  %c64_i64 = stablehlo.constant dense<64> : tensor<i64>
  %c1_i32 = stablehlo.constant dense<1> : tensor<i32>
  %res:2 = stablehlo.while(%iv = %c0_i64, %out = %y) : tensor<i64>, tensor<8x64xf64>
    cond {
      %cond = stablehlo.compare LT, %iv, %c64_i64 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %cond : tensor<i1>
    } do {
      %next = stablehlo.add %iv, %c1_i64 : tensor<i64>
      %src_idx = stablehlo.convert %iv : (tensor<i64>) -> tensor<i32>
      %xv = stablehlo.dynamic_slice %x, %src_idx, sizes = [1] : (tensor<64xf64>, tensor<i32>) -> tensor<1xf64>
      %upd = stablehlo.reshape %xv : (tensor<1xf64>) -> tensor<1x1xf64>
      %as = stablehlo.dynamic_slice %a, %src_idx, sizes = [1] : (tensor<64xi64>, tensor<i32>) -> tensor<1xi64>
      %a64 = stablehlo.reshape %as : (tensor<1xi64>) -> tensor<i64>
      %a32 = stablehlo.convert %a64 : (tensor<i64>) -> tensor<i32>
      %ai = stablehlo.subtract %a32, %c1_i32 : tensor<i32>
      %new_out = stablehlo.dynamic_update_slice %out, %upd, %ai, %src_idx : (tensor<8x64xf64>, tensor<1x1xf64>, tensor<i32>, tensor<i32>) -> tensor<8x64xf64>
      stablehlo.return %next, %new_out : tensor<i64>, tensor<8x64xf64>
    }
  return %res#1 : tensor<8x64xf64>
}

// Reversed dimension order (affine first, runtime indirect second):
// y[n, a[n]] = x[n].
// CHECK-LABEL: func.func @row_traced_reversed_dims
// CHECK-NOT: stablehlo.while
// CHECK: stablehlo.clamp
// CHECK: %[[RESULT:.*]] = "stablehlo.scatter"(%arg0, %{{.*}}, %arg1)
// CHECK-SAME: inserted_window_dims = [0, 1]
// CHECK-SAME: scatter_dims_to_operand_dims = [0, 1]
// CHECK-SAME: index_vector_dim = 1
// CHECK-SAME: unique_indices = true
// CHECK: return %[[RESULT]] : tensor<4x8xf64>
func.func @row_traced_reversed_dims(%y: tensor<4x8xf64>, %x: tensor<4xf64>, %a: tensor<4xi32>) -> tensor<4x8xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c4 = stablehlo.constant dense<4> : tensor<i64>
  %res:2 = stablehlo.while(%iv = %c0, %out = %y) : tensor<i64>, tensor<4x8xf64>
    cond {
      %cond = stablehlo.compare LT, %iv, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %cond : tensor<i1>
    } do {
      %next = stablehlo.add %iv, %c1 : tensor<i64>
      %iv32 = stablehlo.convert %iv : (tensor<i64>) -> tensor<i32>
      %xv = stablehlo.dynamic_slice %x, %iv32, sizes = [1] : (tensor<4xf64>, tensor<i32>) -> tensor<1xf64>
      %upd = stablehlo.reshape %xv : (tensor<1xf64>) -> tensor<1x1xf64>
      %as = stablehlo.dynamic_slice %a, %iv32, sizes = [1] : (tensor<4xi32>, tensor<i32>) -> tensor<1xi32>
      %ai = stablehlo.reshape %as : (tensor<1xi32>) -> tensor<i32>
      %new_out = stablehlo.dynamic_update_slice %out, %upd, %iv32, %ai : (tensor<4x8xf64>, tensor<1x1xf64>, tensor<i32>, tensor<i32>) -> tensor<4x8xf64>
      stablehlo.return %next, %new_out : tensor<i64>, tensor<4x8xf64>
    }
  return %res#1 : tensor<4x8xf64>
}

// Non-zero runtime loop-invariant start index on a second dimension must be
// preserved (clamped and included in scatter_dims_to_operand_dims).
// CHECK-LABEL: func.func @invar_nonzero_runtime
// CHECK-NOT: stablehlo.while
// CHECK: stablehlo.clamp
// CHECK: %[[RESULT:.*]] = "stablehlo.scatter"(%arg0, %{{.*}}, %{{.*}})
// CHECK-SAME: update_window_dims = [1]
// CHECK-SAME: inserted_window_dims = [0]
// CHECK-SAME: scatter_dims_to_operand_dims = [0, 1]
// CHECK-SAME: index_vector_dim = 1
// CHECK-SAME: unique_indices = true
// CHECK: return %[[RESULT]] : tensor<4x4xf64>
func.func @invar_nonzero_runtime(%y: tensor<4x4xf64>, %x: tensor<4xf64>, %k: tensor<i32>) -> tensor<4x4xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c4 = stablehlo.constant dense<4> : tensor<i64>
  %a = stablehlo.constant dense<[2, 0, 3, 1]> : tensor<4xi32>
  %res:2 = stablehlo.while(%iv = %c0, %out = %y) : tensor<i64>, tensor<4x4xf64>
    cond {
      %cond = stablehlo.compare LT, %iv, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %cond : tensor<i1>
    } do {
      %next = stablehlo.add %iv, %c1 : tensor<i64>
      %iv32 = stablehlo.convert %iv : (tensor<i64>) -> tensor<i32>
      %xv = stablehlo.dynamic_slice %x, %iv32, sizes = [1] : (tensor<4xf64>, tensor<i32>) -> tensor<1xf64>
      %upd = stablehlo.reshape %xv : (tensor<1xf64>) -> tensor<1x1xf64>
      %as = stablehlo.dynamic_slice %a, %iv32, sizes = [1] : (tensor<4xi32>, tensor<i32>) -> tensor<1xi32>
      %ai = stablehlo.reshape %as : (tensor<1xi32>) -> tensor<i32>
      %new_out = stablehlo.dynamic_update_slice %out, %upd, %ai, %k : (tensor<4x4xf64>, tensor<1x1xf64>, tensor<i32>, tensor<i32>) -> tensor<4x4xf64>
      stablehlo.return %next, %new_out : tensor<i64>, tensor<4x4xf64>
    }
  return %res#1 : tensor<4x4xf64>
}

// Non-zero constant in-bounds loop-invariant start index requires no clamp.
// CHECK-LABEL: func.func @invar_nonzero_const
// CHECK-NOT: stablehlo.while
// CHECK-NOT: stablehlo.clamp
// CHECK: %[[RESULT:.*]] = "stablehlo.scatter"(%arg0, %{{.*}}, %{{.*}})
// CHECK-SAME: update_window_dims = [1]
// CHECK-SAME: inserted_window_dims = [0]
// CHECK-SAME: scatter_dims_to_operand_dims = [0, 1]
// CHECK-SAME: index_vector_dim = 1
// CHECK-SAME: unique_indices = true
// CHECK: return %[[RESULT]] : tensor<4x4xf64>
func.func @invar_nonzero_const(%y: tensor<4x4xf64>, %x: tensor<4xf64>) -> tensor<4x4xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c4 = stablehlo.constant dense<4> : tensor<i64>
  %k = stablehlo.constant dense<2> : tensor<i32>
  %a = stablehlo.constant dense<[2, 0, 3, 1]> : tensor<4xi32>
  %res:2 = stablehlo.while(%iv = %c0, %out = %y) : tensor<i64>, tensor<4x4xf64>
    cond {
      %cond = stablehlo.compare LT, %iv, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %cond : tensor<i1>
    } do {
      %next = stablehlo.add %iv, %c1 : tensor<i64>
      %iv32 = stablehlo.convert %iv : (tensor<i64>) -> tensor<i32>
      %xv = stablehlo.dynamic_slice %x, %iv32, sizes = [1] : (tensor<4xf64>, tensor<i32>) -> tensor<1xf64>
      %upd = stablehlo.reshape %xv : (tensor<1xf64>) -> tensor<1x1xf64>
      %as = stablehlo.dynamic_slice %a, %iv32, sizes = [1] : (tensor<4xi32>, tensor<i32>) -> tensor<1xi32>
      %ai = stablehlo.reshape %as : (tensor<1xi32>) -> tensor<i32>
      %new_out = stablehlo.dynamic_update_slice %out, %upd, %ai, %k : (tensor<4x4xf64>, tensor<1x1xf64>, tensor<i32>, tensor<i32>) -> tensor<4x4xf64>
      stablehlo.return %next, %new_out : tensor<i64>, tensor<4x4xf64>
    }
  return %res#1 : tensor<4x4xf64>
}

// Reverse-strided tiled window (`updateSize = 2`, `stride = -2`):
// y[a[n], 4 - 2*n : 6 - 2*n] = x[n, :] with traced runtime `a`.
// CHECK-LABEL: func.func @reverse_strided_tiled_window
// CHECK-NOT: stablehlo.while
// CHECK: stablehlo.clamp
// CHECK: %[[RESULT:.*]] = "stablehlo.scatter"(%arg0, %{{.*}}, %arg1)
// CHECK-SAME: update_window_dims = [1]
// CHECK-SAME: inserted_window_dims = [0]
// CHECK-SAME: scatter_dims_to_operand_dims = [0, 1]
// CHECK-SAME: index_vector_dim = 1
// CHECK-SAME: unique_indices = true
// CHECK: return %[[RESULT]] : tensor<4x6xf64>
func.func @reverse_strided_tiled_window(%y: tensor<4x6xf64>, %x: tensor<3x2xf64>, %a: tensor<3xi32>) -> tensor<4x6xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c3 = stablehlo.constant dense<3> : tensor<i64>
  %c0_i32 = stablehlo.constant dense<0> : tensor<i32>
  %c2_i32 = stablehlo.constant dense<2> : tensor<i32>
  %c4_i32 = stablehlo.constant dense<4> : tensor<i32>
  %res:2 = stablehlo.while(%iv = %c0, %out = %y) : tensor<i64>, tensor<4x6xf64>
    cond {
      %cond = stablehlo.compare LT, %iv, %c3 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %cond : tensor<i1>
    } do {
      %next = stablehlo.add %iv, %c1 : tensor<i64>
      %iv32 = stablehlo.convert %iv : (tensor<i64>) -> tensor<i32>
      %upd = stablehlo.dynamic_slice %x, %iv32, %c0_i32, sizes = [1, 2] : (tensor<3x2xf64>, tensor<i32>, tensor<i32>) -> tensor<1x2xf64>
      %as = stablehlo.dynamic_slice %a, %iv32, sizes = [1] : (tensor<3xi32>, tensor<i32>) -> tensor<1xi32>
      %ai = stablehlo.reshape %as : (tensor<1xi32>) -> tensor<i32>
      %two_n = stablehlo.multiply %iv32, %c2_i32 : tensor<i32>
      %col = stablehlo.subtract %c4_i32, %two_n : tensor<i32>
      %new_out = stablehlo.dynamic_update_slice %out, %upd, %ai, %col : (tensor<4x6xf64>, tensor<1x2xf64>, tensor<i32>, tensor<i32>) -> tensor<4x6xf64>
      stablehlo.return %next, %new_out : tensor<i64>, tensor<4x6xf64>
    }
  return %res#1 : tensor<4x6xf64>
}

// Constant index tables larger than the trip count where duplicates exist only
// outside the sliced subrange [2, 5].
// CHECK-LABEL: func.func @sliced_larger_const_table
// CHECK-NOT: stablehlo.while
// CHECK-NOT: stablehlo.clamp
// CHECK: %[[RESULT:.*]] = "stablehlo.scatter"(%arg0, %{{.*}}, %arg1)
// CHECK-SAME: inserted_window_dims = [0, 1]
// CHECK-SAME: scatter_dims_to_operand_dims = [0, 1]
// CHECK-SAME: index_vector_dim = 1
// CHECK-SAME: unique_indices = true
// CHECK: return %[[RESULT]] : tensor<4x4xf64>
func.func @sliced_larger_const_table(%y: tensor<4x4xf64>, %x: tensor<4xf64>) -> tensor<4x4xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c4 = stablehlo.constant dense<4> : tensor<i64>
  %c2_i32 = stablehlo.constant dense<2> : tensor<i32>
  %a = stablehlo.constant dense<[0, 0, 1, 1, 2, 2, 0, 0]> : tensor<8xi32>
  %b = stablehlo.constant dense<[0, 0, 0, 1, 0, 1, 0, 0]> : tensor<8xi32>
  %res:2 = stablehlo.while(%iv = %c0, %out = %y) : tensor<i64>, tensor<4x4xf64>
    cond {
      %cond = stablehlo.compare LT, %iv, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %cond : tensor<i1>
    } do {
      %next = stablehlo.add %iv, %c1 : tensor<i64>
      %iv32 = stablehlo.convert %iv : (tensor<i64>) -> tensor<i32>
      %tidx = stablehlo.add %iv32, %c2_i32 : tensor<i32>
      %xv = stablehlo.dynamic_slice %x, %iv32, sizes = [1] : (tensor<4xf64>, tensor<i32>) -> tensor<1xf64>
      %upd = stablehlo.reshape %xv : (tensor<1xf64>) -> tensor<1x1xf64>
      %as = stablehlo.dynamic_slice %a, %tidx, sizes = [1] : (tensor<8xi32>, tensor<i32>) -> tensor<1xi32>
      %ai = stablehlo.reshape %as : (tensor<1xi32>) -> tensor<i32>
      %bs = stablehlo.dynamic_slice %b, %tidx, sizes = [1] : (tensor<8xi32>, tensor<i32>) -> tensor<1xi32>
      %bi = stablehlo.reshape %bs : (tensor<1xi32>) -> tensor<i32>
      %new_out = stablehlo.dynamic_update_slice %out, %upd, %ai, %bi : (tensor<4x4xf64>, tensor<1x1xf64>, tensor<i32>, tensor<i32>) -> tensor<4x4xf64>
      stablehlo.return %next, %new_out : tensor<i64>, tensor<4x4xf64>
    }
  return %res#1 : tensor<4x4xf64>
}

// Loop-invariant RHS written to y[a[n], n] = 5.0 with traced runtime `a`.
// CHECK-LABEL: func.func @invariant_rhs_column_traced
// CHECK-NOT: stablehlo.while
// CHECK: stablehlo.clamp
// CHECK: %[[RESULT:.*]] = "stablehlo.scatter"(%arg0, %{{.*}}, %{{.*}})
// CHECK-SAME: inserted_window_dims = [0, 1]
// CHECK-SAME: scatter_dims_to_operand_dims = [0, 1]
// CHECK-SAME: index_vector_dim = 1
// CHECK-SAME: unique_indices = true
// CHECK: return %[[RESULT]] : tensor<4x4xf64>
func.func @invariant_rhs_column_traced(%y: tensor<4x4xf64>, %a: tensor<4xi32>) -> tensor<4x4xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c4 = stablehlo.constant dense<4> : tensor<i64>
  %val = stablehlo.constant dense<5.0> : tensor<1x1xf64>
  %res:2 = stablehlo.while(%iv = %c0, %out = %y) : tensor<i64>, tensor<4x4xf64>
    cond {
      %cond = stablehlo.compare LT, %iv, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %cond : tensor<i1>
    } do {
      %next = stablehlo.add %iv, %c1 : tensor<i64>
      %iv32 = stablehlo.convert %iv : (tensor<i64>) -> tensor<i32>
      %as = stablehlo.dynamic_slice %a, %iv32, sizes = [1] : (tensor<4xi32>, tensor<i32>) -> tensor<1xi32>
      %ai = stablehlo.reshape %as : (tensor<1xi32>) -> tensor<i32>
      %new_out = stablehlo.dynamic_update_slice %out, %val, %ai, %iv32 : (tensor<4x4xf64>, tensor<1x1xf64>, tensor<i32>, tensor<i32>) -> tensor<4x4xf64>
      stablehlo.return %next, %new_out : tensor<i64>, tensor<4x4xf64>
    }
  return %res#1 : tensor<4x4xf64>
}

// Forked loop body: y[a[n], n] = sin(x[n]) and sum += cos(x[n]).
// GreedyWhileLoopBatchFission recognizes the carried store chain and hoists
// both branches, allowing WhileIsCopySimplify to lower the store to scatter.
// CHECK-LABEL: func.func @forked_column_traced
// CHECK-NOT: stablehlo.while
// CHECK: stablehlo.sine
// CHECK: stablehlo.cosine
// CHECK: stablehlo.reduce
// CHECK: stablehlo.scatter
// CHECK-SAME: unique_indices = true
func.func @forked_column_traced(%y: tensor<4x8xf64>, %x: tensor<8xf64>, %a: tensor<8xi32>) -> (tensor<4x8xf64>, tensor<f64>) {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c8 = stablehlo.constant dense<8> : tensor<i64>
  %z0 = stablehlo.constant dense<0.0> : tensor<f64>
  %res:3 = stablehlo.while(%iv = %c0, %out = %y, %acc = %z0) : tensor<i64>, tensor<4x8xf64>, tensor<f64>
    cond {
      %cond = stablehlo.compare LT, %iv, %c8 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %cond : tensor<i1>
    } do {
      %next = stablehlo.add %iv, %c1 : tensor<i64>
      %iv32 = stablehlo.convert %iv : (tensor<i64>) -> tensor<i32>
      %xv = stablehlo.dynamic_slice %x, %iv32, sizes = [1] : (tensor<8xf64>, tensor<i32>) -> tensor<1xf64>
      %xs = stablehlo.reshape %xv : (tensor<1xf64>) -> tensor<f64>
      %sx = stablehlo.sine %xs : tensor<f64>
      %cx = stablehlo.cosine %xs : tensor<f64>
      %new_acc = stablehlo.add %acc, %cx : tensor<f64>
      %upd = stablehlo.reshape %sx : (tensor<f64>) -> tensor<1x1xf64>
      %as = stablehlo.dynamic_slice %a, %iv32, sizes = [1] : (tensor<8xi32>, tensor<i32>) -> tensor<1xi32>
      %ai = stablehlo.reshape %as : (tensor<1xi32>) -> tensor<i32>
      %new_out = stablehlo.dynamic_update_slice %out, %upd, %ai, %iv32 : (tensor<4x8xf64>, tensor<1x1xf64>, tensor<i32>, tensor<i32>) -> tensor<4x8xf64>
      stablehlo.return %next, %new_out, %new_acc : tensor<i64>, tensor<4x8xf64>, tensor<f64>
    }
  return %res#1, %res#2 : tensor<4x8xf64>, tensor<f64>
}

// Multi-store DUS chain on one carried buffer with disjoint affine columns and
// traced runtime row indices: y[a[n], 2*n] = x1[n]; y[b[n], 2*n + 1] = x2[n].
// CHECK-LABEL: func.func @multi_store_column_traced
// CHECK-NOT: stablehlo.while
// CHECK: stablehlo.scatter
// CHECK-SAME: unique_indices = true
// CHECK: stablehlo.scatter
// CHECK-SAME: unique_indices = true
func.func @multi_store_column_traced(%y: tensor<4x8xf64>, %x1: tensor<4xf64>, %x2: tensor<4xf64>, %a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<4x8xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c4 = stablehlo.constant dense<4> : tensor<i64>
  %c1_i32 = stablehlo.constant dense<1> : tensor<i32>
  %c2_i32 = stablehlo.constant dense<2> : tensor<i32>
  %res:2 = stablehlo.while(%iv = %c0, %out = %y) : tensor<i64>, tensor<4x8xf64>
    cond {
      %cond = stablehlo.compare LT, %iv, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %cond : tensor<i1>
    } do {
      %next = stablehlo.add %iv, %c1 : tensor<i64>
      %iv32 = stablehlo.convert %iv : (tensor<i64>) -> tensor<i32>
      %even = stablehlo.multiply %iv32, %c2_i32 : tensor<i32>
      %odd = stablehlo.add %even, %c1_i32 : tensor<i32>
      %v1 = stablehlo.dynamic_slice %x1, %iv32, sizes = [1] : (tensor<4xf64>, tensor<i32>) -> tensor<1xf64>
      %u1 = stablehlo.reshape %v1 : (tensor<1xf64>) -> tensor<1x1xf64>
      %as = stablehlo.dynamic_slice %a, %iv32, sizes = [1] : (tensor<4xi32>, tensor<i32>) -> tensor<1xi32>
      %ai = stablehlo.reshape %as : (tensor<1xi32>) -> tensor<i32>
      %out1 = stablehlo.dynamic_update_slice %out, %u1, %ai, %even : (tensor<4x8xf64>, tensor<1x1xf64>, tensor<i32>, tensor<i32>) -> tensor<4x8xf64>
      %v2 = stablehlo.dynamic_slice %x2, %iv32, sizes = [1] : (tensor<4xf64>, tensor<i32>) -> tensor<1xf64>
      %u2 = stablehlo.reshape %v2 : (tensor<1xf64>) -> tensor<1x1xf64>
      %bs = stablehlo.dynamic_slice %b, %iv32, sizes = [1] : (tensor<4xi32>, tensor<i32>) -> tensor<1xi32>
      %bi = stablehlo.reshape %bs : (tensor<1xi32>) -> tensor<i32>
      %out2 = stablehlo.dynamic_update_slice %out1, %u2, %bi, %odd : (tensor<4x8xf64>, tensor<1x1xf64>, tensor<i32>, tensor<i32>) -> tensor<4x8xf64>
      stablehlo.return %next, %out2 : tensor<i64>, tensor<4x8xf64>
    }
  return %res#1 : tensor<4x8xf64>
}

// Negative: repeated constant pair (1, 0) must retain the while loop.
// CHECK-LABEL: func.func @neg_repeated_pair
// CHECK: stablehlo.while
// CHECK-NOT: stablehlo.scatter
func.func @neg_repeated_pair(%y: tensor<4x4xf64>, %x: tensor<4xf64>) -> tensor<4x4xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c4 = stablehlo.constant dense<4> : tensor<i64>
  %a = stablehlo.constant dense<[1, 2, 1, 3]> : tensor<4xi32>
  %b = stablehlo.constant dense<[0, 0, 0, 1]> : tensor<4xi32>
  %res:2 = stablehlo.while(%iv = %c0, %out = %y) : tensor<i64>, tensor<4x4xf64>
    cond {
      %cond = stablehlo.compare LT, %iv, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %cond : tensor<i1>
    } do {
      %next = stablehlo.add %iv, %c1 : tensor<i64>
      %iv32 = stablehlo.convert %iv : (tensor<i64>) -> tensor<i32>
      %xv = stablehlo.dynamic_slice %x, %iv32, sizes = [1] : (tensor<4xf64>, tensor<i32>) -> tensor<1xf64>
      %upd = stablehlo.reshape %xv : (tensor<1xf64>) -> tensor<1x1xf64>
      %as = stablehlo.dynamic_slice %a, %iv32, sizes = [1] : (tensor<4xi32>, tensor<i32>) -> tensor<1xi32>
      %ai = stablehlo.reshape %as : (tensor<1xi32>) -> tensor<i32>
      %bs = stablehlo.dynamic_slice %b, %iv32, sizes = [1] : (tensor<4xi32>, tensor<i32>) -> tensor<1xi32>
      %bi = stablehlo.reshape %bs : (tensor<1xi32>) -> tensor<i32>
      %new_out = stablehlo.dynamic_update_slice %out, %upd, %ai, %bi : (tensor<4x4xf64>, tensor<1x1xf64>, tensor<i32>, tensor<i32>) -> tensor<4x4xf64>
      stablehlo.return %next, %new_out : tensor<i64>, tensor<4x4xf64>
    }
  return %res#1 : tensor<4x4xf64>
}

// Negative: out-of-bounds constant indices (-1, 0) and (0, 0) collide after
// dynamic_update_slice clamping and must retain the while loop.
// CHECK-LABEL: func.func @neg_oob_clamp_collision
// CHECK: stablehlo.while
// CHECK-NOT: stablehlo.scatter
func.func @neg_oob_clamp_collision(%y: tensor<4x4xf64>, %x: tensor<4xf64>) -> tensor<4x4xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c4 = stablehlo.constant dense<4> : tensor<i64>
  %a = stablehlo.constant dense<[-1, 0, 1, 2]> : tensor<4xi32>
  %b = stablehlo.constant dense<[0, 0, 0, 0]> : tensor<4xi32>
  %res:2 = stablehlo.while(%iv = %c0, %out = %y) : tensor<i64>, tensor<4x4xf64>
    cond {
      %cond = stablehlo.compare LT, %iv, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %cond : tensor<i1>
    } do {
      %next = stablehlo.add %iv, %c1 : tensor<i64>
      %iv32 = stablehlo.convert %iv : (tensor<i64>) -> tensor<i32>
      %xv = stablehlo.dynamic_slice %x, %iv32, sizes = [1] : (tensor<4xf64>, tensor<i32>) -> tensor<1xf64>
      %upd = stablehlo.reshape %xv : (tensor<1xf64>) -> tensor<1x1xf64>
      %as = stablehlo.dynamic_slice %a, %iv32, sizes = [1] : (tensor<4xi32>, tensor<i32>) -> tensor<1xi32>
      %ai = stablehlo.reshape %as : (tensor<1xi32>) -> tensor<i32>
      %bs = stablehlo.dynamic_slice %b, %iv32, sizes = [1] : (tensor<4xi32>, tensor<i32>) -> tensor<1xi32>
      %bi = stablehlo.reshape %bs : (tensor<1xi32>) -> tensor<i32>
      %new_out = stablehlo.dynamic_update_slice %out, %upd, %ai, %bi : (tensor<4x4xf64>, tensor<1x1xf64>, tensor<i32>, tensor<i32>) -> tensor<4x4xf64>
      stablehlo.return %next, %new_out : tensor<i64>, tensor<4x4xf64>
    }
  return %res#1 : tensor<4x4xf64>
}

// Negative: affine dim goes out of bounds (dim size 3 < trip count 4), so
// iterations 2 and 3 clamp to column 2 and may collide for traced `a`.
// CHECK-LABEL: func.func @neg_column_oob_affine
// CHECK: stablehlo.while
// CHECK-NOT: stablehlo.scatter
func.func @neg_column_oob_affine(%y: tensor<4x3xf64>, %x: tensor<4xf64>, %a: tensor<4xi32>) -> tensor<4x3xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c4 = stablehlo.constant dense<4> : tensor<i64>
  %res:2 = stablehlo.while(%iv = %c0, %out = %y) : tensor<i64>, tensor<4x3xf64>
    cond {
      %cond = stablehlo.compare LT, %iv, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %cond : tensor<i1>
    } do {
      %next = stablehlo.add %iv, %c1 : tensor<i64>
      %iv32 = stablehlo.convert %iv : (tensor<i64>) -> tensor<i32>
      %xv = stablehlo.dynamic_slice %x, %iv32, sizes = [1] : (tensor<4xf64>, tensor<i32>) -> tensor<1xf64>
      %upd = stablehlo.reshape %xv : (tensor<1xf64>) -> tensor<1x1xf64>
      %as = stablehlo.dynamic_slice %a, %iv32, sizes = [1] : (tensor<4xi32>, tensor<i32>) -> tensor<1xi32>
      %ai = stablehlo.reshape %as : (tensor<1xi32>) -> tensor<i32>
      %new_out = stablehlo.dynamic_update_slice %out, %upd, %ai, %iv32 : (tensor<4x3xf64>, tensor<1x1xf64>, tensor<i32>, tensor<i32>) -> tensor<4x3xf64>
      stablehlo.return %next, %new_out : tensor<i64>, tensor<4x3xf64>
    }
  return %res#1 : tensor<4x3xf64>
}

// Negative: affine dim has updateSize (2) > |stride| (1), so adjacent
// iterations overlap along dim 1 and may collide for traced `a`.
// CHECK-LABEL: func.func @neg_column_overlap_window
// CHECK: stablehlo.while
// CHECK-NOT: stablehlo.scatter
func.func @neg_column_overlap_window(%y: tensor<4x6xf64>, %x: tensor<3x2xf64>, %a: tensor<3xi32>) -> tensor<4x6xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c3 = stablehlo.constant dense<3> : tensor<i64>
  %c0_i32 = stablehlo.constant dense<0> : tensor<i32>
  %res:2 = stablehlo.while(%iv = %c0, %out = %y) : tensor<i64>, tensor<4x6xf64>
    cond {
      %cond = stablehlo.compare LT, %iv, %c3 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %cond : tensor<i1>
    } do {
      %next = stablehlo.add %iv, %c1 : tensor<i64>
      %iv32 = stablehlo.convert %iv : (tensor<i64>) -> tensor<i32>
      %upd = stablehlo.dynamic_slice %x, %iv32, %c0_i32, sizes = [1, 2] : (tensor<3x2xf64>, tensor<i32>, tensor<i32>) -> tensor<1x2xf64>
      %as = stablehlo.dynamic_slice %a, %iv32, sizes = [1] : (tensor<3xi32>, tensor<i32>) -> tensor<1xi32>
      %ai = stablehlo.reshape %as : (tensor<1xi32>) -> tensor<i32>
      %new_out = stablehlo.dynamic_update_slice %out, %upd, %ai, %iv32 : (tensor<4x6xf64>, tensor<1x2xf64>, tensor<i32>, tensor<i32>) -> tensor<4x6xf64>
      stablehlo.return %next, %new_out : tensor<i64>, tensor<4x6xf64>
    }
  return %res#1 : tensor<4x6xf64>
}

// Negative: two runtime traced indirect indices with no separating affine dim
// cannot be proven disjoint at compile time and must retain the while loop.
// CHECK-LABEL: func.func @neg_two_traced_indices
// CHECK: stablehlo.while
// CHECK-NOT: stablehlo.scatter
func.func @neg_two_traced_indices(%y: tensor<4x4xf64>, %x: tensor<4xf64>, %a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<4x4xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c4 = stablehlo.constant dense<4> : tensor<i64>
  %res:2 = stablehlo.while(%iv = %c0, %out = %y) : tensor<i64>, tensor<4x4xf64>
    cond {
      %cond = stablehlo.compare LT, %iv, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %cond : tensor<i1>
    } do {
      %next = stablehlo.add %iv, %c1 : tensor<i64>
      %iv32 = stablehlo.convert %iv : (tensor<i64>) -> tensor<i32>
      %xv = stablehlo.dynamic_slice %x, %iv32, sizes = [1] : (tensor<4xf64>, tensor<i32>) -> tensor<1xf64>
      %upd = stablehlo.reshape %xv : (tensor<1xf64>) -> tensor<1x1xf64>
      %as = stablehlo.dynamic_slice %a, %iv32, sizes = [1] : (tensor<4xi32>, tensor<i32>) -> tensor<1xi32>
      %ai = stablehlo.reshape %as : (tensor<1xi32>) -> tensor<i32>
      %bs = stablehlo.dynamic_slice %b, %iv32, sizes = [1] : (tensor<4xi32>, tensor<i32>) -> tensor<1xi32>
      %bi = stablehlo.reshape %bs : (tensor<1xi32>) -> tensor<i32>
      %new_out = stablehlo.dynamic_update_slice %out, %upd, %ai, %bi : (tensor<4x4xf64>, tensor<1x1xf64>, tensor<i32>, tensor<i32>) -> tensor<4x4xf64>
      stablehlo.return %next, %new_out : tensor<i64>, tensor<4x4xf64>
    }
  return %res#1 : tensor<4x4xf64>
}
