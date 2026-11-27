// RUN: enzymexlamlir-opt --verify-each --split-input-file --verify-diagnostics --distributed-lower-grammar-term=print-parts %s -o /dev/null

// A kind with neither a lowering nor parts has none to print.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_unlowered_has_no_parts(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 4 : !a4
  %f = axis.factor %a : !distributed.logical_mesh_axis<4><4, 1>
  %p = axis.product(%f : !f4)
  %x = distributed.Tensor axes(%f : !f4) : !distributed.tensor<f32>
  // expected-error@+1 {{the kind has no parts to print}}
  %t = distributed.GrammarTerm "test_unlowered"(%x) axes(%p : !axis.factor_group<4>) roles <([i])->([i]) {i=4}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}], outputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
