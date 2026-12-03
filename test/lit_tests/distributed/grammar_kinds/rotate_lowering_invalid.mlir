// RUN: enzymexlamlir-opt --verify-each --split-input-file --verify-diagnostics --distributed-lower-grammar-term %s -o /dev/null

// A rotate's base case admits a held rotated dimension only when its held
// digits number consecutive blocks and the strip, min(amount, N - amount)
// elements, fits in a block's run. The search sees either refusal as an
// infeasible plan.

// Amount 5 on runs of 4: the strip would span two blocks, from two devices.
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
func.func @negative_rotate_wider_than_run(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %x = distributed.Tensor axes(%f : !f16) : !distributed.tensor<f32>
  // expected-error@+1 {{the kind's base case does not admit this assignment}}
  %t = distributed.GrammarTerm "rotate"(%x) axes(%p : !axis.factor_group<16>) roles <([i])->([i]) {i=16}> params {amount = 5, dimension = 0} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 4>],
      inputs = [{dims = [array<i64: 4, 4>], layout = [array<i64: 0, 0>]}],
      outputs = [{dims = [array<i64: 4, 4>], layout = [array<i64: 0, 0>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f16) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// Mesh digits hold the dimension's digits 0 and 2 with the local digit 1
// between them, so the held digits don't number consecutive blocks.
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_rotate_interleaved_layout(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %x = distributed.Tensor axes(%f : !f16) : !distributed.tensor<f32>
  // expected-error@+1 {{the kind's base case does not admit this assignment}}
  %t = distributed.GrammarTerm "rotate"(%x) axes(%p : !axis.factor_group<16>) roles <([i])->([i]) {i=16}> params {amount = 1, dimension = 0} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2, 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 2>]}],
      outputs = [{dims = [array<i64: 2, 2, 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 2>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f16) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
