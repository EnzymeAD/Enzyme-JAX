// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --distributed-lower-grammar-term="check-parts mutate=drop-part" %s -o /dev/null

// check-parts reports the kind's parts that disagree with the lowering, and a
// kind that has none. Here the mutation drops the last of the kind's parts.

// A dropped part leaves fewer parts than the lowering emits.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_parts_count_differs(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 4 : !a4
  %f = axis.factor %a : !distributed.logical_mesh_axis<4><4, 1>
  %p = axis.product(%f : !f4)
  %x = distributed.Tensor axes(%f : !f4) : !distributed.tensor<f32>
  // expected-error@+1 {{parts has 0 entries, but lowering emits 1}}
  %t = distributed.GrammarTerm "test_negate"(%x) axes(%p : !axis.factor_group<4>) roles <([i])->([i]) {i=4}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}], outputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A kind without parts has nothing to check.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_kind_without_parts(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 4 : !a4
  %f = axis.factor %a : !distributed.logical_mesh_axis<4><4, 1>
  %p = axis.product(%f : !f4)
  %x = distributed.Tensor axes(%f : !f4) : !distributed.tensor<f32>
  // expected-error@+1 {{the kind has no parts to check}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<4>) roles <([i])->([i]) {i=4}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}], outputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
