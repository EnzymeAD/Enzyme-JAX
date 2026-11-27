// RUN: enzymexlamlir-opt --verify-each --split-input-file --verify-diagnostics --distributed-lower-grammar-term=print-parts %s -o /dev/null

// A held dimension's chunks must be at least radius times steps long, so that
// each halo lies in one neighbour's chunk.

// The minor digit is held, so the chunks are single elements, shorter than
// the halo of 2.
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @negative_chunk_shorter_than_halo(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %x = distributed.Tensor axes(%f : !f16) : !distributed.tensor<f32>
  // expected-error@+1 {{the kind's base case does not admit this assignment}}
  %t = distributed.GrammarTerm "stencil"(%x) axes(%p : !axis.factor_group<16>) roles <([i])->([i]) {i=16}> params {radius = 1, steps = 2} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 8, 2>], layout = [array<i64: 0, 1>]}],
      outputs = [{dims = [array<i64: 8, 2>], layout = [array<i64: 0, 1>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f16) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
