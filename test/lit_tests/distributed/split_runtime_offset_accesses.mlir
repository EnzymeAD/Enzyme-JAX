// RUN: enzymexlamlir-opt %s --split-input-file --distributed-split-runtime-offset-accesses=static-offset-limit=256 | FileCheck %s

// A dynamic_slice over the limit is cut along the dimension it takes whole:
// the operand is sliced statically and each piece is sliced at the same
// runtime starts, with 0 on the cut dimension.
// CHECK-LABEL: func.func @split_dynamic_slice_known_dim
// CHECK-SAME: (%[[A:.*]]: tensor<8x2x2x4xf32>, %[[I:.*]]: tensor<i64>, %[[J:.*]]: tensor<i64>)
// CHECK: %[[P0:.*]] = stablehlo.slice %[[A]] [0:4, 0:2, 0:2, 0:4]
// CHECK: %[[Z0:.*]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK: %[[S0:.*]] = stablehlo.dynamic_slice %[[P0]], %[[Z0]], %[[I]], %[[J]], %{{.*}}, sizes = [4, 1, 1, 4]
// CHECK: %[[P1:.*]] = stablehlo.slice %[[A]] [4:8, 0:2, 0:2, 0:4]
// CHECK: %[[S1:.*]] = stablehlo.dynamic_slice %[[P1]], %{{.*}}, %[[I]], %[[J]], %{{.*}}, sizes = [4, 1, 1, 4]
// CHECK: %[[R:.*]] = stablehlo.concatenate %[[S0]], %[[S1]], dim = 0
// CHECK: return %[[R]]
func.func @split_dynamic_slice_known_dim(%a: tensor<8x2x2x4xf32>, %i: tensor<i64>, %j: tensor<i64>) -> tensor<8x1x1x4xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %s = stablehlo.dynamic_slice %a, %c0, %i, %j, %c0, sizes = [8, 1, 1, 4] : (tensor<8x2x2x4xf32>, tensor<i64>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<8x1x1x4xf32>
  return %s : tensor<8x1x1x4xf32>
}

// -----

// A constant start counts toward the span; the pieces cut out only the
// positions the dynamic_slice covers.
// CHECK-LABEL: func.func @split_dynamic_slice_constant_start
// CHECK: stablehlo.slice %{{.*}} [5:10, 0:8]
// CHECK: stablehlo.dynamic_slice {{.*}} sizes = [5, 2]
// CHECK: stablehlo.slice %{{.*}} [10:15, 0:8]
// CHECK: stablehlo.dynamic_slice {{.*}} sizes = [5, 2]
// CHECK: stablehlo.concatenate {{.*}} dim = 0
func.func @split_dynamic_slice_constant_start(%a: tensor<16x8xf32>, %i: tensor<i32>) -> tensor<10x2xf32> {
  %c5 = stablehlo.constant dense<5> : tensor<i32>
  %s = stablehlo.dynamic_slice %a, %c5, %i, sizes = [10, 2] : (tensor<16x8xf32>, tensor<i32>, tensor<i32>) -> tensor<10x2xf32>
  return %s : tensor<10x2xf32>
}

// -----

// Along a dimension with a runtime start the operand is not cut: the start is
// clamped once, as the dynamic_slice clamps it, and each piece moves it.
// CHECK-LABEL: func.func @split_dynamic_slice_runtime_dim
// CHECK-SAME: (%[[A:.*]]: tensor<64x16xf32>, %[[I:.*]]: tensor<i32>)
// CHECK-NOT: stablehlo.slice
// CHECK: %[[LOW:.*]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK: %[[HIGH:.*]] = stablehlo.constant dense<56> : tensor<i32>
// CHECK: %[[START:.*]] = stablehlo.clamp %[[LOW]], %[[I]], %[[HIGH]]
// CHECK: %[[S0:.*]] = stablehlo.dynamic_slice %[[A]], %[[START]], %{{.*}}, sizes = [4, 1]
// CHECK: %[[FOUR:.*]] = stablehlo.constant dense<4> : tensor<i32>
// CHECK: %[[MOVED:.*]] = stablehlo.add %[[START]], %[[FOUR]]
// CHECK: %[[S1:.*]] = stablehlo.dynamic_slice %[[A]], %[[MOVED]], %{{.*}}, sizes = [4, 1]
// CHECK: stablehlo.concatenate %[[S0]], %[[S1]], dim = 0
func.func @split_dynamic_slice_runtime_dim(%a: tensor<64x16xf32>, %i: tensor<i32>) -> tensor<8x1xf32> {
  %c3 = stablehlo.constant dense<3> : tensor<i32>
  %s = stablehlo.dynamic_slice %a, %i, %c3, sizes = [8, 1] : (tensor<64x16xf32>, tensor<i32>, tensor<i32>) -> tensor<8x1xf32>
  return %s : tensor<8x1xf32>
}

// -----

// A constant start is clamped as the op clamps it before it counts: 100 on a
// dimension of 16 with 10 taken starts at 6.
// CHECK-LABEL: func.func @split_dynamic_slice_clamped_constant_start
// CHECK: stablehlo.slice %{{.*}} [6:11, 0:8]
// CHECK: stablehlo.slice %{{.*}} [11:16, 0:8]
func.func @split_dynamic_slice_clamped_constant_start(%a: tensor<16x8xf32>, %i: tensor<i32>) -> tensor<10x2xf32> {
  %c100 = stablehlo.constant dense<100> : tensor<i32>
  %s = stablehlo.dynamic_slice %a, %c100, %i, sizes = [10, 2] : (tensor<16x8xf32>, tensor<i32>, tensor<i32>) -> tensor<10x2xf32>
  return %s : tensor<10x2xf32>
}

// -----

// An unsigned constant start reads as unsigned: 200 clamps to 6.
// CHECK-LABEL: func.func @split_dynamic_slice_unsigned_constant_start
// CHECK: stablehlo.slice %{{.*}} [6:11, 0:8]
// CHECK: stablehlo.slice %{{.*}} [11:16, 0:8]
func.func @split_dynamic_slice_unsigned_constant_start(%a: tensor<16x8xf32>, %i: tensor<ui8>) -> tensor<10x2xf32> {
  %c200 = stablehlo.constant dense<200> : tensor<ui8>
  %s = stablehlo.dynamic_slice %a, %c200, %i, sizes = [10, 2] : (tensor<16x8xf32>, tensor<ui8>, tensor<ui8>) -> tensor<10x2xf32>
  return %s : tensor<10x2xf32>
}

// -----

// A runtime start whose type cannot reach every position of its dimension
// (i8 on 300 positions) cannot be moved without overflow, so the cut falls on
// the dimension taken whole.
// CHECK-LABEL: func.func @split_dynamic_slice_narrow_start_type
// CHECK-NOT: stablehlo.clamp
// CHECK: stablehlo.slice %{{.*}} [0:300, 0:2]
// CHECK: stablehlo.slice %{{.*}} [0:300, 2:4]
func.func @split_dynamic_slice_narrow_start_type(%a: tensor<300x4xf32>, %i: tensor<i8>) -> tensor<20x4xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i8>
  %s = stablehlo.dynamic_slice %a, %i, %c0, sizes = [20, 4] : (tensor<300x4xf32>, tensor<i8>, tensor<i8>) -> tensor<20x4xf32>
  return %s : tensor<20x4xf32>
}

// -----

// A dynamic_update_slice cut along a known start updates the cut positions
// and keeps those before and after.
// CHECK-LABEL: func.func @split_dynamic_update_slice_known_dim
// CHECK-SAME: (%[[A:.*]]: tensor<16x2x4xf32>, %[[U:.*]]: tensor<6x1x4xf32>, %[[I:.*]]: tensor<i32>)
// CHECK: %[[HEAD:.*]] = stablehlo.slice %[[A]] [0:3, 0:2, 0:4]
// CHECK: %[[TARGET:.*]] = stablehlo.slice %[[A]] [3:9, 0:2, 0:4]
// CHECK: %[[ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK: %[[UPDATED:.*]] = stablehlo.dynamic_update_slice %[[TARGET]], %[[U]], %[[ZERO]], %[[I]], %{{.*}}
// CHECK: %[[TAIL:.*]] = stablehlo.slice %[[A]] [9:16, 0:2, 0:4]
// CHECK: stablehlo.concatenate %[[HEAD]], %[[UPDATED]], %[[TAIL]], dim = 0
func.func @split_dynamic_update_slice_known_dim(%a: tensor<16x2x4xf32>, %u: tensor<6x1x4xf32>, %i: tensor<i32>) -> tensor<16x2x4xf32> {
  %c3 = stablehlo.constant dense<3> : tensor<i32>
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %s = stablehlo.dynamic_update_slice %a, %u, %c3, %i, %c0 : (tensor<16x2x4xf32>, tensor<6x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<16x2x4xf32>
  return %s : tensor<16x2x4xf32>
}

// -----

// Cutting the runtime dimension keeps the operand whole, so it is taken over
// cutting the known one: the update is applied piece by piece at moved,
// clamped starts.
// CHECK-LABEL: func.func @split_dynamic_update_slice_runtime_dim
// CHECK-SAME: (%[[A:.*]]: tensor<64x4xf32>, %[[U:.*]]: tensor<32x4xf32>, %[[I:.*]]: tensor<i32>)
// CHECK: %[[START:.*]] = stablehlo.clamp %{{.*}}, %[[I]], %{{.*}}
// CHECK: %[[U0:.*]] = stablehlo.slice %[[U]] [0:16, 0:4]
// CHECK: %[[R0:.*]] = stablehlo.dynamic_update_slice %[[A]], %[[U0]], %[[START]], %{{.*}}
// CHECK: %[[U1:.*]] = stablehlo.slice %[[U]] [16:32, 0:4]
// CHECK: %[[MOVED:.*]] = stablehlo.add %[[START]], %{{.*}}
// CHECK: %[[R1:.*]] = stablehlo.dynamic_update_slice %[[R0]], %[[U1]], %[[MOVED]], %{{.*}}
// CHECK: return %[[R1]]
func.func @split_dynamic_update_slice_runtime_dim(%a: tensor<64x4xf32>, %u: tensor<32x4xf32>, %i: tensor<i32>) -> tensor<64x4xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %s = stablehlo.dynamic_update_slice %a, %u, %i, %c0 : (tensor<64x4xf32>, tensor<32x4xf32>, tensor<i32>, tensor<i32>) -> tensor<64x4xf32>
  return %s : tensor<64x4xf32>
}

// -----

// A gather is cut along a dimension it does not index; the pieces'
// results are concatenated along that dimension's offset dimension.
// CHECK-LABEL: func.func @split_gather_offset_dim
// CHECK-SAME: (%[[A:.*]]: tensor<4x10x4xf32>, %[[I:.*]]: tensor<5x1xi32>)
// CHECK: %[[P0:.*]] = stablehlo.slice %[[A]] [0:2, 0:10, 0:4]
// CHECK: %[[G0:.*]] = "stablehlo.gather"(%[[P0]], %[[I]]) {{.*}} slice_sizes = array<i64: 2, 1, 4>
// CHECK: %[[P1:.*]] = stablehlo.slice %[[A]] [2:4, 0:10, 0:4]
// CHECK: %[[G1:.*]] = "stablehlo.gather"(%[[P1]], %[[I]]) {{.*}} slice_sizes = array<i64: 2, 1, 4>
// CHECK: stablehlo.concatenate %[[G0]], %[[G1]], dim = 1 : (tensor<5x2x4xf32>, tensor<5x2x4xf32>) -> tensor<5x4x4xf32>
func.func @split_gather_offset_dim(%a: tensor<4x10x4xf32>, %i: tensor<5x1xi32>) -> tensor<5x4x4xf32> {
  %g = "stablehlo.gather"(%a, %i) <{dimension_numbers = #stablehlo.gather<offset_dims = [1, 2], collapsed_slice_dims = [1], start_index_map = [1], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 4, 1, 4>}> : (tensor<4x10x4xf32>, tensor<5x1xi32>) -> tensor<5x4x4xf32>
  return %g : tensor<5x4x4xf32>
}

// -----

// A dimension a gather indexes but takes whole clamps every start to 0, so it
// is cut like one it does not index.
// CHECK-LABEL: func.func @split_gather_whole_indexed_dim
// CHECK: stablehlo.slice %{{.*}} [0:10, 0:64]
// CHECK: "stablehlo.gather"{{.*}}slice_sizes = array<i64: 1, 64>
// CHECK: stablehlo.slice %{{.*}} [0:10, 64:128]
// CHECK: "stablehlo.gather"{{.*}}slice_sizes = array<i64: 1, 64>
// CHECK: stablehlo.concatenate {{.*}} dim = 1
func.func @split_gather_whole_indexed_dim(%a: tensor<10x128xf32>, %i: tensor<5x2xi32>) -> tensor<5x128xf32> {
  %g = "stablehlo.gather"(%a, %i) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0, 1], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 128>}> : (tensor<10x128xf32>, tensor<5x2xi32>) -> tensor<5x128xf32>
  return %g : tensor<5x128xf32>
}

// -----

// A scatter is cut over its window on a dimension it does not index: the
// inputs and updates are sliced alike, and the input past the window is kept.
// CHECK-LABEL: func.func @split_scatter_window
// CHECK-SAME: (%[[A:.*]]: tensor<8x10x4xf32>, %[[I:.*]]: tensor<5x1xi32>, %[[U:.*]]: tensor<4x5x4xf32>)
// CHECK: %[[A0:.*]] = stablehlo.slice %[[A]] [0:2, 0:10, 0:4]
// CHECK: %[[U0:.*]] = stablehlo.slice %[[U]] [0:2, 0:5, 0:4]
// CHECK: %[[S0:.*]] = "stablehlo.scatter"(%[[A0]], %[[I]], %[[U0]])
// CHECK: stablehlo.add
// CHECK: %[[A1:.*]] = stablehlo.slice %[[A]] [2:4, 0:10, 0:4]
// CHECK: %[[U1:.*]] = stablehlo.slice %[[U]] [2:4, 0:5, 0:4]
// CHECK: %[[S1:.*]] = "stablehlo.scatter"(%[[A1]], %[[I]], %[[U1]])
// CHECK: %[[KEPT:.*]] = stablehlo.slice %[[A]] [4:8, 0:10, 0:4]
// CHECK: stablehlo.concatenate %[[S0]], %[[S1]], %[[KEPT]], dim = 0
func.func @split_scatter_window(%a: tensor<8x10x4xf32>, %i: tensor<5x1xi32>, %u: tensor<4x5x4xf32>) -> tensor<8x10x4xf32> {
  %s = "stablehlo.scatter"(%a, %i, %u) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [0, 2], inserted_window_dims = [1], scatter_dims_to_operand_dims = [1], index_vector_dim = 1>}> ({
  ^bb0(%x: tensor<f32>, %y: tensor<f32>):
    %r = stablehlo.add %x, %y : tensor<f32>
    stablehlo.return %r : tensor<f32>
  }) : (tensor<8x10x4xf32>, tensor<5x1xi32>, tensor<4x5x4xf32>) -> tensor<8x10x4xf32>
  return %s : tensor<8x10x4xf32>
}

// -----

// Every input and update of a variadic scatter is cut alike, and each result
// is concatenated on its own.
// CHECK-LABEL: func.func @split_scatter_variadic
// CHECK: %[[S0:.*]]:2 = "stablehlo.scatter"
// CHECK: }) : (tensor<2x10x4xf32>, tensor<2x10x4xf32>, tensor<5x1xi32>, tensor<2x5x4xf32>, tensor<2x5x4xf32>)
// CHECK: %[[S1:.*]]:2 = "stablehlo.scatter"
// CHECK: %[[R0:.*]] = stablehlo.concatenate %[[S0]]#0, %[[S1]]#0, dim = 0
// CHECK: %[[R1:.*]] = stablehlo.concatenate %[[S0]]#1, %[[S1]]#1, dim = 0
// CHECK: return %[[R0]], %[[R1]]
func.func @split_scatter_variadic(%a: tensor<4x10x4xf32>, %b: tensor<4x10x4xf32>, %i: tensor<5x1xi32>, %u: tensor<4x5x4xf32>, %v: tensor<4x5x4xf32>) -> (tensor<4x10x4xf32>, tensor<4x10x4xf32>) {
  %s:2 = "stablehlo.scatter"(%a, %b, %i, %u, %v) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [0, 2], inserted_window_dims = [1], scatter_dims_to_operand_dims = [1], index_vector_dim = 1>}> ({
  ^bb0(%x: tensor<f32>, %x2: tensor<f32>, %y: tensor<f32>, %y2: tensor<f32>):
    %r = stablehlo.add %x, %y : tensor<f32>
    %r2 = stablehlo.maximum %x2, %y2 : tensor<f32>
    stablehlo.return %r, %r2 : tensor<f32>, tensor<f32>
  }) : (tensor<4x10x4xf32>, tensor<4x10x4xf32>, tensor<5x1xi32>, tensor<4x5x4xf32>, tensor<4x5x4xf32>) -> (tensor<4x10x4xf32>, tensor<4x10x4xf32>)
  return %s#0, %s#1 : tensor<4x10x4xf32>, tensor<4x10x4xf32>
}

// -----

// An access with a dynamic shape has no span to bound and is left alone.
// CHECK-LABEL: func.func @negative_dynamic_shape
// CHECK-NOT: stablehlo.slice
// CHECK: stablehlo.dynamic_slice %{{.*}}, sizes = [8, 64]
func.func @negative_dynamic_shape(%a: tensor<?x64xf32>, %i: tensor<i32>) -> tensor<8x64xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %s = stablehlo.dynamic_slice %a, %i, %c0, sizes = [8, 64] : (tensor<?x64xf32>, tensor<i32>, tensor<i32>) -> tensor<8x64xf32>
  return %s : tensor<8x64xf32>
}

// -----

// An access whose span is under the limit is left alone, however large its
// operand: here the runtime-indexed dimension is the major one.
// CHECK-LABEL: func.func @negative_dynamic_slice_under_limit
// CHECK-NEXT: stablehlo.constant
// CHECK-NEXT: stablehlo.dynamic_slice %{{.*}}, sizes = [1, 16]
// CHECK-NEXT: return
func.func @negative_dynamic_slice_under_limit(%a: tensor<64x16xf32>, %i: tensor<i32>) -> tensor<1x16xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %s = stablehlo.dynamic_slice %a, %i, %c0, sizes = [1, 16] : (tensor<64x16xf32>, tensor<i32>, tensor<i32>) -> tensor<1x16xf32>
  return %s : tensor<1x16xf32>
}
