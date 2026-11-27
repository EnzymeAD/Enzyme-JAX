// RUN: enzymexlamlir-opt --verify-each --split-input-file --distributed-lower-grammar-term %s | FileCheck %s

// The per-device lowering of the scan family, all local: a mesh digit may hold
// only batch digits, and scan_combine's blocks, alike on both inputs. A scan
// is a reduce_window over its scanned digits gathered last whose window covers
// each element's prefix; an affine scan reduces the pair's a and b halves
// together by the composition (a1, b1) then (a2, b2) = (a1 a2, a2 b1 + b2). A
// scan_total slices each row's last element, and a scan_combine composes the
// totals, broadcast over l, with the scan.

// An exclusive add scan of 8 with its batch digit held: the batch goes
// first, the window spans the 8 with 7 elements of low padding, and a pad of
// the identity 0 shifts the inclusive result one place up.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[ARG:.*]]: tensor<8x2xf32>)
// CHECK-NOT: distributed.Collective
// CHECK: %[[ROWS:.*]] = stablehlo.transpose %[[ARG]], dims = [1, 0] : (tensor<8x2xf32>) -> tensor<2x8xf32>
// CHECK-NEXT: %[[ZERO:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT: %[[SCAN:.*]] = "stablehlo.reduce_window"(%[[ROWS]], %[[ZERO]]) <{padding = dense<{{\[\[}}0, 0], [7, 0]]> : tensor<2x2xi64>, window_dimensions = array<i64: 1, 8>}>
// CHECK: stablehlo.add
// CHECK: %[[IDENTITY:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT: %[[SHIFTED:.*]] = stablehlo.pad %[[SCAN]], %[[IDENTITY]], low = [0, 1], high = [0, -1]
// CHECK-NEXT: %[[RESULT:.*]] = stablehlo.transpose %[[SHIFTED]], dims = [1, 0]
// CHECK-NEXT: return %[[RESULT]]
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @lower_scan_exclusive_add_held_batch(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a8
  %f = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %p = axis.product(%f : !f8)
  %b = distributed.LogicalMeshAxes 4 : !a4
  %fb = axis.factor %b : !distributed.logical_mesh_axis<4><4, 1>
  %pb = axis.product(%fb : !f4)
  %x = distributed.Tensor axes(%f : !f8, %fb : !f4) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "scan"(%x) axes(%p : !axis.factor_group<8>, %pb : !axis.factor_group<4>) roles <([i, j])->([i, j]) {i=8, j=4}> params {monoid = "add", exclusive = true} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 8>, array<i64: 2, 2>], layout = [array<i64: 1, 0>]}],
      outputs = [{dims = [array<i64: 8>, array<i64: 2, 2>], layout = [array<i64: 1, 0>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f8, %fb : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// An inclusive affine scan of 8: the pair's halves reduce together from the
// identity (1, 0), and are concatenated back.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[ARG:.*]]: tensor<8x2xf32>)
// CHECK: %[[ROWS:.*]] = stablehlo.transpose %[[ARG]], dims = [1, 0]
// CHECK-NEXT: %[[A:.*]] = stablehlo.slice %[[ROWS]] [0:1, 0:8]
// CHECK-NEXT: %[[B:.*]] = stablehlo.slice %[[ROWS]] [1:2, 0:8]
// CHECK-NEXT: %[[ONE:.*]] = stablehlo.constant dense<1.000000e+00> : tensor<f32>
// CHECK-NEXT: %[[ZERO:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT: %[[SCAN:.*]]:2 = "stablehlo.reduce_window"(%[[A]], %[[B]], %[[ONE]], %[[ZERO]])
// CHECK-NEXT: ^bb0(%[[A1:.*]]: tensor<f32>, %[[B1:.*]]: tensor<f32>, %[[A2:.*]]: tensor<f32>, %[[B2:.*]]: tensor<f32>):
// CHECK-NEXT: %[[PRODUCT:.*]] = stablehlo.multiply %[[A1]], %[[A2]]
// CHECK-NEXT: %[[SCALED:.*]] = stablehlo.multiply %[[A2]], %[[B1]]
// CHECK-NEXT: %[[OFFSET:.*]] = stablehlo.add %[[SCALED]], %[[B2]]
// CHECK-NEXT: stablehlo.return %[[PRODUCT]], %[[OFFSET]]
// CHECK: %[[PAIR:.*]] = stablehlo.concatenate %[[SCAN]]#0, %[[SCAN]]#1, dim = 0
// CHECK-NEXT: %[[RESULT:.*]] = stablehlo.transpose %[[PAIR]], dims = [1, 0]
// CHECK-NEXT: return %[[RESULT]]
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
!a2 = !distributed.logical_mesh_axis<2>
!f2 = !axis.axis_factor<!a2, 2, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @lower_scan_affine_local(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a8
  %f = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %p = axis.product(%f : !f8)
  %b = distributed.LogicalMeshAxes 2 : !a2
  %fb = axis.factor %b : !distributed.logical_mesh_axis<2><2, 1>
  %pb = axis.product(%fb : !f2)
  %x = distributed.Tensor axes(%f : !f8, %fb : !f2) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "scan"(%x) axes(%p : !axis.factor_group<8>, %pb : !axis.factor_group<2>) roles <([i, j])->([i, j]) {i=8, j=2}> params {monoid = "affine"} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 8>, array<i64: 2>], layout = [array<i64>]}],
      outputs = [{dims = [array<i64: 8>, array<i64: 2>], layout = [array<i64>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f8, %fb : !f2) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A scan_total of 8 with a batch digit held: the slice keeps each row's last
// element, reshaped to the output's tile.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[ARG:.*]]: tensor<8x2xf32>) -> tensor<2xf32>
// CHECK: %[[LAST:.*]] = stablehlo.slice %[[ARG]] [7:8, 0:2]
// CHECK-NEXT: %[[RESULT:.*]] = stablehlo.reshape %[[LAST]] : (tensor<1x2xf32>) -> tensor<2xf32>
// CHECK-NEXT: return %[[RESULT]]
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @lower_scan_total_held_batch(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a8
  %f = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %p = axis.product(%f : !f8)
  %b = distributed.LogicalMeshAxes 4 : !a4
  %fb = axis.factor %b : !distributed.logical_mesh_axis<4><4, 1>
  %pb = axis.product(%fb : !f4)
  %x = distributed.Tensor axes(%f : !f8, %fb : !f4) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "scan_total"(%x) axes(%p : !axis.factor_group<8>, %pb : !axis.factor_group<4>) roles <([i, j])->([j]) {i=8, j=4}> params {monoid = "add"} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 8>, array<i64: 2, 2>], layout = [array<i64: 1, 0>]}],
      outputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%fb : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// An affine scan_combine of 4 blocks of 8, the blocks' top digit held alike
// on the totals and the scan: the totals (aE, bE), broadcast over l, come
// first, so the result is (aE a, a bE + b).
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[TOTALS:.*]]: tensor<2x2xf32>, %[[SCAN:.*]]: tensor<2x8x2xf32>)
// CHECK-NOT: distributed.Collective
// CHECK: %[[BROADCAST:.*]] = stablehlo.broadcast_in_dim %[[TOTALS]], dims = [0, 2] : (tensor<2x2xf32>) -> tensor<2x8x2xf32>
// CHECK-NEXT: %[[TOTAL_A:.*]] = stablehlo.slice %[[BROADCAST]] [0:2, 0:8, 0:1]
// CHECK-NEXT: %[[TOTAL_B:.*]] = stablehlo.slice %[[BROADCAST]] [0:2, 0:8, 1:2]
// CHECK-NEXT: %[[SCAN_A:.*]] = stablehlo.slice %[[SCAN]] [0:2, 0:8, 0:1]
// CHECK-NEXT: %[[SCAN_B:.*]] = stablehlo.slice %[[SCAN]] [0:2, 0:8, 1:2]
// CHECK-NEXT: %[[A:.*]] = stablehlo.multiply %[[TOTAL_A]], %[[SCAN_A]]
// CHECK-NEXT: %[[SCALED:.*]] = stablehlo.multiply %[[SCAN_A]], %[[TOTAL_B]]
// CHECK-NEXT: %[[B:.*]] = stablehlo.add %[[SCALED]], %[[SCAN_B]]
// CHECK-NEXT: %[[RESULT:.*]] = stablehlo.concatenate %[[A]], %[[B]], dim = 2
// CHECK-NEXT: return %[[RESULT]]
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
!a2 = !distributed.logical_mesh_axis<2>
!f2 = !axis.axis_factor<!a2, 2, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @lower_scan_combine_affine_held(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %e = distributed.LogicalMeshAxes 4 : !a4
  %fe = axis.factor %e : !distributed.logical_mesh_axis<4><4, 1>
  %pe = axis.product(%fe : !f4)
  %h = distributed.LogicalMeshAxes 4 : !a4
  %fh = axis.factor %h : !distributed.logical_mesh_axis<4><4, 1>
  %ph = axis.product(%fh : !f4)
  %l = distributed.LogicalMeshAxes 8 : !a8
  %fl = axis.factor %l : !distributed.logical_mesh_axis<8><8, 1>
  %pl = axis.product(%fl : !f8)
  %q = distributed.LogicalMeshAxes 2 : !a2
  %fq = axis.factor %q : !distributed.logical_mesh_axis<2><2, 1>
  %pq = axis.product(%fq : !f2)
  %totals = distributed.Tensor axes(%fe : !f4, %fq : !f2) : !distributed.tensor<f32>
  %scan = distributed.Tensor axes(%fh : !f4, %fl : !f8, %fq : !f2) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "scan_combine"(%totals, %scan) axes(%pe : !axis.factor_group<4>, %ph : !axis.factor_group<4>, %pl : !axis.factor_group<8>, %pq : !axis.factor_group<2>) roles <([i, l], [j, k, l])->([j, k, l]) {i=4, j=4, k=8, l=2}> params {monoid = "affine"} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 2>], layout = [array<i64: 0, 0>]},
                {dims = [array<i64: 2, 2>, array<i64: 8>, array<i64: 2>], layout = [array<i64: 0, 0>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 8>, array<i64: 2>], layout = [array<i64: 0, 0>]}]}}
      : (!distributed.tensor<f32>, !distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%fh : !f4, %fl : !f8, %fq : !f2) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
