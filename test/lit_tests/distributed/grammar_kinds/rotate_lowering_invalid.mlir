// RUN: enzymexlamlir-opt --verify-each --split-input-file --verify-diagnostics --distributed-lower-grammar-term %s -o /dev/null

// A rotate's base case admits a held rotated dimension only when the strip,
// min(amount, N - amount) elements, fits in a block's run. The search sees
// the refusal as an infeasible plan.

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
