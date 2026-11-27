// RUN: enzymexlamlir-opt --verify-each --split-input-file --verify-diagnostics --distributed-lower-grammar-term=print-parts %s -o /dev/null

// The sort family's base cases keep their layout, a local sort needs its
// ordered digits on the device, and all three order integers or floats.

// A mesh digit holds a digit of the sort's ordered dimension.
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @negative_sort_ordered_digit_held(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a8
  %f = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %p = axis.product(%f : !f8)
  %x = distributed.Tensor axes(%f : !f8) : !distributed.tensor<f32>
  // expected-error@+1 {{the kind's base case does not admit this assignment}}
  %t = distributed.GrammarTerm "sort"(%x) axes(%p : !axis.factor_group<8>) roles <([i])->([i]) {i=8}> {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 2, 4>], layout = [array<i64: 0, 0>]}],
      outputs = [{dims = [array<i64: 2, 4>], layout = [array<i64: 0, 0>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f8) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// The srt_swap's output is laid out unlike its input.
!a2 = !distributed.logical_mesh_axis<2>
!f2 = !axis.axis_factor<!a2, 2, 1>
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @negative_swap_layouts_differ(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 2 : !a2
  %f = axis.factor %a : !distributed.logical_mesh_axis<2><2, 1>
  %p = axis.product(%f : !f2)
  %c = distributed.LogicalMeshAxes 4 : !a4
  %fc = axis.factor %c : !distributed.logical_mesh_axis<4><4, 1>
  %pc = axis.product(%fc : !f4)
  %x = distributed.Tensor axes(%f : !f2, %fc : !f4) : !distributed.tensor<f32>
  // expected-error@+1 {{the kind's base case does not admit this assignment}}
  %t = distributed.GrammarTerm "srt_swap"(%x) axes(%p : !axis.factor_group<2>, %pc : !axis.factor_group<4>) roles <([i, j])->([i, j]) {i=2, j=4}> {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 2>, array<i64: 2, 2>], layout = [array<i64: 0, 0>]}],
      outputs = [{dims = [array<i64: 2>, array<i64: 2, 2>], layout = [array<i64: 1, 0>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f2, %fc : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
