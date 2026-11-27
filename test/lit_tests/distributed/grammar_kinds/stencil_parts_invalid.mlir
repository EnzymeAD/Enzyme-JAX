// RUN: enzymexlamlir-opt --verify-each --split-input-file --verify-diagnostics --distributed-lower-grammar-term=print-parts %s -o /dev/null

// A stencil's base case admits a held dimension only when its runs (the local
// digits below its least significant held digit) are at least radius times
// steps long, so that each halo lies in one neighbouring block, and admits no
// held kernel.

// The minor digit is held, so the runs are single elements, shorter than the
// halo of 2.
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
!a3 = !distributed.logical_mesh_axis<3>
!f3 = !axis.axis_factor<!a3, 3, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @negative_chunk_shorter_than_halo(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %k = distributed.LogicalMeshAxes 3 : !a3
  %fk = axis.factor %k : !distributed.logical_mesh_axis<3><3, 1>
  %pk = axis.product(%fk : !f3)
  %x = distributed.Tensor axes(%f : !f16) : !distributed.tensor<f32>
  %kernel = distributed.Tensor axes(%fk : !f3) : !distributed.tensor<f32>
  // expected-error@+1 {{the kind's base case does not admit this assignment}}
  %t = distributed.GrammarTerm "stencil"(%x, %kernel) axes(%p : !axis.factor_group<16>, %pk : !axis.factor_group<3>) roles <([i], [j])->([i]) {i=16, j=3}> params {radius = 1, steps = 2} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 8, 2>], layout = [array<i64: 0, 1>]},
                {dims = [array<i64: 3>], layout = [array<i64>]}],
      outputs = [{dims = [array<i64: 8, 2>], layout = [array<i64: 0, 1>]}]}}
      : (!distributed.tensor<f32>, !distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f16) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A mesh digit holds the kernel, which every device needs whole.
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
!a3 = !distributed.logical_mesh_axis<3>
!f3 = !axis.axis_factor<!a3, 3, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<3, 1>]
func.func @negative_kernel_held(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %k = distributed.LogicalMeshAxes 3 : !a3
  %fk = axis.factor %k : !distributed.logical_mesh_axis<3><3, 1>
  %pk = axis.product(%fk : !f3)
  %x = distributed.Tensor axes(%f : !f16) : !distributed.tensor<f32>
  %kernel = distributed.Tensor axes(%fk : !f3) : !distributed.tensor<f32>
  // expected-error@+1 {{the kind's base case does not admit this assignment}}
  %t = distributed.GrammarTerm "stencil"(%x, %kernel) axes(%p : !axis.factor_group<16>, %pk : !axis.factor_group<3>) roles <([i], [j])->([i]) {i=16, j=3}> params {radius = 1, steps = 1} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 3>],
      inputs = [{dims = [array<i64: 16>], layout = [array<i64>]},
                {dims = [array<i64: 3>], layout = [array<i64: 0, 0>]}],
      outputs = [{dims = [array<i64: 16>], layout = [array<i64>]}]}}
      : (!distributed.tensor<f32>, !distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f16) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
