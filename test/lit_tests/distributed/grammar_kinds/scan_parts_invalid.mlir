// RUN: enzymexlamlir-opt --verify-each --split-input-file --verify-diagnostics --distributed-lower-grammar-term=print-parts %s -o /dev/null

// The scan_total and scan_combine base cases read their tiles in natural
// order and need their shared digits laid out alike; other assignments are
// refused.

// A scan_total whose input tile has its dimensions in reverse order.
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @negative_total_local_order(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a8
  %f = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %p = axis.product(%f : !f8)
  %b = distributed.LogicalMeshAxes 4 : !a4
  %fb = axis.factor %b : !distributed.logical_mesh_axis<4><4, 1>
  %pb = axis.product(%fb : !f4)
  %x = distributed.Tensor axes(%f : !f8, %fb : !f4) : !distributed.tensor<f32>
  // expected-error@+1 {{the kind's base case does not admit this assignment}}
  %t = distributed.GrammarTerm "scan_total"(%x) axes(%p : !axis.factor_group<8>, %pb : !axis.factor_group<4>) roles <([i, j])->([j]) {i=8, j=4}> params {monoid = "add"} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 8>, array<i64: 4>], layout = [array<i64>], local = [array<i64: 1, 0>, array<i64: 0, 0>]}],
      outputs = [{dims = [array<i64: 4>], layout = [array<i64>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%fb : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A scan_total whose summed dimension is held: its rows aren't on one device.
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @negative_total_summed_held(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a8
  %f = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %p = axis.product(%f : !f8)
  %b = distributed.LogicalMeshAxes 4 : !a4
  %fb = axis.factor %b : !distributed.logical_mesh_axis<4><4, 1>
  %pb = axis.product(%fb : !f4)
  %x = distributed.Tensor axes(%f : !f8, %fb : !f4) : !distributed.tensor<f32>
  // expected-error@+1 {{the kind's base case does not admit this assignment}}
  %t = distributed.GrammarTerm "scan_total"(%x) axes(%p : !axis.factor_group<8>, %pb : !axis.factor_group<4>) roles <([i, j])->([j]) {i=8, j=4}> params {monoid = "add"} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 2, 4>, array<i64: 4>], layout = [array<i64: 0, 0>]}],
      outputs = [{dims = [array<i64: 4>], layout = [array<i64>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%fb : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A scan_combine whose scan tile, and so its output's, has its dimensions in
// reverse order.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @negative_combine_local_order(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %e = distributed.LogicalMeshAxes 4 : !a4
  %fe = axis.factor %e : !distributed.logical_mesh_axis<4><4, 1>
  %pe = axis.product(%fe : !f4)
  %h = distributed.LogicalMeshAxes 4 : !a4
  %fh = axis.factor %h : !distributed.logical_mesh_axis<4><4, 1>
  %ph = axis.product(%fh : !f4)
  %l = distributed.LogicalMeshAxes 8 : !a8
  %fl = axis.factor %l : !distributed.logical_mesh_axis<8><8, 1>
  %pl = axis.product(%fl : !f8)
  %totals = distributed.Tensor axes(%fe : !f4) : !distributed.tensor<f32>
  %scan = distributed.Tensor axes(%fh : !f4, %fl : !f8) : !distributed.tensor<f32>
  // expected-error@+1 {{the kind's base case does not admit this assignment}}
  %t = distributed.GrammarTerm "scan_combine"(%totals, %scan) axes(%pe : !axis.factor_group<4>, %ph : !axis.factor_group<4>, %pl : !axis.factor_group<8>) roles <([i], [j, k])->([j, k]) {i=4, j=4, k=8}> params {monoid = "add"} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 4>], layout = [array<i64>]},
                {dims = [array<i64: 4>, array<i64: 8>], layout = [array<i64>], local = [array<i64: 1, 0>, array<i64: 0, 0>]}],
      outputs = [{dims = [array<i64: 4>, array<i64: 8>], layout = [array<i64>], local = [array<i64: 1, 0>, array<i64: 0, 0>]}]}}
      : (!distributed.tensor<f32>, !distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%fh : !f4, %fl : !f8) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A scan_combine whose scan holds its blocks' top digit while the totals
// leave theirs local: the two aren't paired on the device.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @negative_combine_held_unlike(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %e = distributed.LogicalMeshAxes 4 : !a4
  %fe = axis.factor %e : !distributed.logical_mesh_axis<4><4, 1>
  %pe = axis.product(%fe : !f4)
  %h = distributed.LogicalMeshAxes 4 : !a4
  %fh = axis.factor %h : !distributed.logical_mesh_axis<4><4, 1>
  %ph = axis.product(%fh : !f4)
  %l = distributed.LogicalMeshAxes 8 : !a8
  %fl = axis.factor %l : !distributed.logical_mesh_axis<8><8, 1>
  %pl = axis.product(%fl : !f8)
  %totals = distributed.Tensor axes(%fe : !f4) : !distributed.tensor<f32>
  %scan = distributed.Tensor axes(%fh : !f4, %fl : !f8) : !distributed.tensor<f32>
  // expected-error@+1 {{the kind's base case does not admit this assignment}}
  %t = distributed.GrammarTerm "scan_combine"(%totals, %scan) axes(%pe : !axis.factor_group<4>, %ph : !axis.factor_group<4>, %pl : !axis.factor_group<8>) roles <([i], [j, k])->([j, k]) {i=4, j=4, k=8}> params {monoid = "add"} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>], layout = [array<i64>]},
                {dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>]}]}}
      : (!distributed.tensor<f32>, !distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%fh : !f4, %fl : !f8) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
