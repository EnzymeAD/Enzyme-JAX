// RUN: enzymexlamlir-opt --verify-each --split-input-file --verify-diagnostics --distributed-lower-grammar-term %s -o /dev/null

// The twiddle base case scales elementwise, so it lowers only a complex tensor
// laid out identically on both sides. The harness reports anything else on the
// term.

// The output holds a different digit than the input.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_layouts_differ(%arg: !distributed.tensor<complex<f32>>) -> !distributed.tensor<complex<f32>> {
  %ai = distributed.LogicalMeshAxes 4 : !a4
  %fi = axis.factor %ai : !distributed.logical_mesh_axis<4><4, 1>
  %pi = axis.product(%fi : !f4)
  %aj = distributed.LogicalMeshAxes 8 : !a8
  %fj = axis.factor %aj : !distributed.logical_mesh_axis<8><8, 1>
  %pj = axis.product(%fj : !f8)
  %x = distributed.Tensor axes(%fi : !f4, %fj : !f8) : !distributed.tensor<complex<f32>>
  // expected-error@+1 {{the kind's base case does not admit this assignment}}
  %t = distributed.GrammarTerm "twiddle"(%x) axes(%pi : !axis.factor_group<4>, %pj : !axis.factor_group<8>) roles <([i, j])->([i, j]) {i=4, j=8}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 1>, array<i64>]}]}}
      : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%fi : !f4, %fj : !f8) : !distributed.tensor<complex<f32>>
  return %y : !distributed.tensor<complex<f32>>
}

// -----

// The element type is real.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_not_complex(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %ai = distributed.LogicalMeshAxes 4 : !a4
  %fi = axis.factor %ai : !distributed.logical_mesh_axis<4><4, 1>
  %pi = axis.product(%fi : !f4)
  %aj = distributed.LogicalMeshAxes 8 : !a8
  %fj = axis.factor %aj : !distributed.logical_mesh_axis<8><8, 1>
  %pj = axis.product(%fj : !f8)
  %x = distributed.Tensor axes(%fi : !f4, %fj : !f8) : !distributed.tensor<f32>
  // expected-error@+1 {{the kind's base case does not admit this assignment}}
  %t = distributed.GrammarTerm "twiddle"(%x) axes(%pi : !axis.factor_group<4>, %pj : !axis.factor_group<8>) roles <([i, j])->([i, j]) {i=4, j=8}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%fi : !f4, %fj : !f8) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
