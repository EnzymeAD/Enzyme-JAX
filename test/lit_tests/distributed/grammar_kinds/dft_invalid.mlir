// RUN: enzymexlamlir-opt --verify-each --split-input-file --verify-diagnostics --distributed-lower-grammar-term %s -o /dev/null

// The dft base case lowers only assignments that need no exchange: no mesh
// digit holds a digit of a transformed dimension, a batch dimension is laid out
// alike on both sides, and the element type is complex with at most three
// transformed dimensions. The harness reports anything else on the term.

// A mesh digit holds a digit of the transformed dimension on the input.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_held_transformed_input(%arg: !distributed.tensor<complex<f32>>) -> !distributed.tensor<complex<f32>> {
  %ai = distributed.LogicalMeshAxes 4 : !a4
  %fi = axis.factor %ai : !distributed.logical_mesh_axis<4><4, 1>
  %pi = axis.product(%fi : !f4)
  %aj = distributed.LogicalMeshAxes 8 : !a8
  %fj = axis.factor %aj : !distributed.logical_mesh_axis<8><8, 1>
  %pj = axis.product(%fj : !f8)
  %ak = distributed.LogicalMeshAxes 8 : !a8
  %fk = axis.factor %ak : !distributed.logical_mesh_axis<8><8, 1>
  %pk = axis.product(%fk : !f8)
  %x = distributed.Tensor axes(%fi : !f4, %fj : !f8) : !distributed.tensor<complex<f32>>
  // expected-error@+1 {{the kind's base case does not admit this assignment}}
  %t = distributed.GrammarTerm "dft"(%x) axes(%pi : !axis.factor_group<4>, %pj : !axis.factor_group<8>, %pk : !axis.factor_group<8>) roles <([i, j])->([i, k]) {i=4, j=8, k=8}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 4>], layout = [array<i64: 0, 0>, array<i64: 1, 0>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64>]}]}}
      : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%fi : !f4, %fk : !f8) : !distributed.tensor<complex<f32>>
  return %y : !distributed.tensor<complex<f32>>
}

// -----

// A mesh digit holds a digit of the transformed dimension on the output.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_held_transformed_output(%arg: !distributed.tensor<complex<f32>>) -> !distributed.tensor<complex<f32>> {
  %ai = distributed.LogicalMeshAxes 4 : !a4
  %fi = axis.factor %ai : !distributed.logical_mesh_axis<4><4, 1>
  %pi = axis.product(%fi : !f4)
  %aj = distributed.LogicalMeshAxes 8 : !a8
  %fj = axis.factor %aj : !distributed.logical_mesh_axis<8><8, 1>
  %pj = axis.product(%fj : !f8)
  %ak = distributed.LogicalMeshAxes 8 : !a8
  %fk = axis.factor %ak : !distributed.logical_mesh_axis<8><8, 1>
  %pk = axis.product(%fk : !f8)
  %x = distributed.Tensor axes(%fi : !f4, %fj : !f8) : !distributed.tensor<complex<f32>>
  // expected-error@+1 {{the kind's base case does not admit this assignment}}
  %t = distributed.GrammarTerm "dft"(%x) axes(%pi : !axis.factor_group<4>, %pj : !axis.factor_group<8>, %pk : !axis.factor_group<8>) roles <([i, j])->([i, k]) {i=4, j=8, k=8}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 4>], layout = [array<i64: 0, 0>, array<i64: 1, 0>]}]}}
      : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%fi : !f4, %fk : !f8) : !distributed.tensor<complex<f32>>
  return %y : !distributed.tensor<complex<f32>>
}

// -----

// The input and the output hold different digits of the batch dimension.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_batch_layouts_differ(%arg: !distributed.tensor<complex<f32>>) -> !distributed.tensor<complex<f32>> {
  %ai = distributed.LogicalMeshAxes 4 : !a4
  %fi = axis.factor %ai : !distributed.logical_mesh_axis<4><4, 1>
  %pi = axis.product(%fi : !f4)
  %aj = distributed.LogicalMeshAxes 8 : !a8
  %fj = axis.factor %aj : !distributed.logical_mesh_axis<8><8, 1>
  %pj = axis.product(%fj : !f8)
  %ak = distributed.LogicalMeshAxes 8 : !a8
  %fk = axis.factor %ak : !distributed.logical_mesh_axis<8><8, 1>
  %pk = axis.product(%fk : !f8)
  %x = distributed.Tensor axes(%fi : !f4, %fj : !f8) : !distributed.tensor<complex<f32>>
  // expected-error@+1 {{the kind's base case does not admit this assignment}}
  %t = distributed.GrammarTerm "dft"(%x) axes(%pi : !axis.factor_group<4>, %pj : !axis.factor_group<8>, %pk : !axis.factor_group<8>) roles <([i, j])->([i, k]) {i=4, j=8, k=8}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 1>, array<i64>]}]}}
      : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%fi : !f4, %fk : !f8) : !distributed.tensor<complex<f32>>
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
  %ak = distributed.LogicalMeshAxes 8 : !a8
  %fk = axis.factor %ak : !distributed.logical_mesh_axis<8><8, 1>
  %pk = axis.product(%fk : !f8)
  %x = distributed.Tensor axes(%fi : !f4, %fj : !f8) : !distributed.tensor<f32>
  // expected-error@+1 {{the kind's base case does not admit this assignment}}
  %t = distributed.GrammarTerm "dft"(%x) axes(%pi : !axis.factor_group<4>, %pj : !axis.factor_group<8>, %pk : !axis.factor_group<8>) roles <([i, j])->([i, k]) {i=4, j=8, k=8}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%fi : !f4, %fk : !f8) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A dft over four transformed dimensions: stablehlo.fft takes at most three.
!a2 = !distributed.logical_mesh_axis<2>
!f2 = !axis.axis_factor<!a2, 2, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_four_transformed_dimensions(%arg: !distributed.tensor<complex<f32>>) -> !distributed.tensor<complex<f32>> {
  %ai = distributed.LogicalMeshAxes 2 : !a2
  %fi = axis.factor %ai : !distributed.logical_mesh_axis<2><2, 1>
  %pi = axis.product(%fi : !f2)
  %aj = distributed.LogicalMeshAxes 2 : !a2
  %fj = axis.factor %aj : !distributed.logical_mesh_axis<2><2, 1>
  %pj = axis.product(%fj : !f2)
  %ak = distributed.LogicalMeshAxes 2 : !a2
  %fk = axis.factor %ak : !distributed.logical_mesh_axis<2><2, 1>
  %pk = axis.product(%fk : !f2)
  %al = distributed.LogicalMeshAxes 2 : !a2
  %fl = axis.factor %al : !distributed.logical_mesh_axis<2><2, 1>
  %pl = axis.product(%fl : !f2)
  %am = distributed.LogicalMeshAxes 2 : !a2
  %fm = axis.factor %am : !distributed.logical_mesh_axis<2><2, 1>
  %pm = axis.product(%fm : !f2)
  %an = distributed.LogicalMeshAxes 2 : !a2
  %fn = axis.factor %an : !distributed.logical_mesh_axis<2><2, 1>
  %pn = axis.product(%fn : !f2)
  %ao = distributed.LogicalMeshAxes 2 : !a2
  %fo = axis.factor %ao : !distributed.logical_mesh_axis<2><2, 1>
  %po = axis.product(%fo : !f2)
  %ap = distributed.LogicalMeshAxes 2 : !a2
  %fp = axis.factor %ap : !distributed.logical_mesh_axis<2><2, 1>
  %pp = axis.product(%fp : !f2)
  %x = distributed.Tensor axes(%fi : !f2, %fj : !f2, %fk : !f2, %fl : !f2) : !distributed.tensor<complex<f32>>
  // expected-error@+1 {{the kind's base case does not admit this assignment}}
  %t = distributed.GrammarTerm "dft"(%x) axes(%pi : !axis.factor_group<2>, %pj : !axis.factor_group<2>, %pk : !axis.factor_group<2>, %pl : !axis.factor_group<2>, %pm : !axis.factor_group<2>, %pn : !axis.factor_group<2>, %po : !axis.factor_group<2>, %pp : !axis.factor_group<2>) roles <([i, j, k, l])->([m, n, o, p]) {i=2, j=2, k=2, l=2, m=2, n=2, o=2, p=2}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2>, array<i64: 2>, array<i64: 2>, array<i64: 2>], layout = [array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 2>, array<i64: 2>, array<i64: 2>, array<i64: 2>], layout = [array<i64>, array<i64>]}]}}
      : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%fm : !f2, %fn : !f2, %fo : !f2, %fp : !f2) : !distributed.tensor<complex<f32>>
  return %y : !distributed.tensor<complex<f32>>
}
