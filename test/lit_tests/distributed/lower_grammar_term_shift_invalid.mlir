// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --distributed-lower-grammar-term=mutate=communication-ids %s -o /dev/null

// The communication-ids mutation retargets the first pair of the lowering's
// first communication op across a mesh digit its summary doesn't declare, and
// the pass's check of the ids against the summary catches it.

// The shift crosses axis 0 only; the first pair is retargeted across axis 1.
!a4 = !distributed.logical_mesh_axis<4>
!b4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
!g4 = !axis.axis_factor<!b4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_pair_crosses_undeclared_digit(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 4 : !a4
  %b = distributed.LogicalMeshAxes 4 : !b4
  %af = axis.factor %a : !distributed.logical_mesh_axis<4><4, 1>
  %bf = axis.factor %b : !distributed.logical_mesh_axis<4><4, 1>
  %ai = axis.product(%af : !f4)
  %bi = axis.product(%bf : !g4)
  %x = distributed.Tensor axes(%af : !f4, %bf : !g4) : !distributed.tensor<f32>
  // expected-error@+1 {{the device ids disagree with the communication summary: the pair (0, 1) crosses a digit of axis 1 that the summary doesn't declare}}
  %t = distributed.GrammarTerm "test_shift"(%x) axes(%ai : !axis.factor_group<4>, %bi : !axis.factor_group<4>) roles <([i, j])->([i, j]) {i=4, j=4}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 1, 0>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 1, 0>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%af : !f4, %bf : !g4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A shift over every mesh digit leaves no undeclared digit to cross.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @negative_no_undeclared_digit(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 4 : !a4
  %af = axis.factor %a : !distributed.logical_mesh_axis<4><4, 1>
  %ai = axis.product(%af : !f4)
  %x = distributed.Tensor axes(%af : !f4) : !distributed.tensor<f32>
  // expected-error@+1 {{mutate=communication-ids found no pair to retarget across an undeclared digit}}
  %t = distributed.GrammarTerm "test_shift"(%x) axes(%ai : !axis.factor_group<4>) roles <([i])->([i]) {i=4}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>]}],
      outputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%af : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A summary not of the attribute's form is rejected when the module is
// verified.
func.func @negative_malformed_summary(%x: tensor<2xf32>) -> tensor<2xf32> {
  // expected-error@+1 {{expects 'distributed.communication' to be {pattern = "permute"}}
  %y = "stablehlo.collective_permute"(%x) <{source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>}> {distributed.communication = {pattern = "permute", digits = [array<i64: 0, 1, 2>], shares = [], bytes_in = 8, bytes_out = 8}} : (tensor<2xf32>) -> tensor<2xf32>
  return %y : tensor<2xf32>
}

// -----

// Digits of one axis must nest as digits of one coordinate: (0, 1, 4) covers
// the strides (0, 2, 2) does.
func.func @negative_summary_overlapping_digits(%x: tensor<2xf32>) -> tensor<2xf32> {
  // expected-error@+1 {{expects 'distributed.communication' to name nested digits, but (0, 1, 4) and (0, 2, 2) don't nest}}
  %y = "stablehlo.collective_permute"(%x) <{source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>}> {distributed.communication = {pattern = "permute", digits = [array<i64: 0, 1, 4>, array<i64: 0, 2, 2>], shares = [1.0, 0.5], bytes_in = 8, bytes_out = 8}} : (tensor<2xf32>) -> tensor<2xf32>
  return %y : tensor<2xf32>
}

// -----

// A summary's bytes are a tile's, so its op must have static shapes.
func.func @negative_summary_dynamic_shape(%x: tensor<?xf32>) -> tensor<?xf32> {
  // expected-error@+1 {{carries 'distributed.communication', which needs static ranked tensor operands and results}}
  %y = "stablehlo.collective_permute"(%x) <{source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>}> {distributed.communication = {pattern = "permute", digits = [array<i64: 0, 1, 2>], shares = [1.0], bytes_in = 8, bytes_out = 8}} : (tensor<?xf32>) -> tensor<?xf32>
  return %y : tensor<?xf32>
}

// -----

// Only a collective_permute may carry a summary.
func.func @negative_summary_on_other_op(%x: tensor<2xf32>) -> tensor<2xf32> {
  // expected-error@+1 {{carries 'distributed.communication', which only a stablehlo.collective_permute may carry}}
  %y = stablehlo.negate %x {distributed.communication = {pattern = "permute", digits = [array<i64: 0, 1, 2>], shares = [1.0], bytes_in = 8, bytes_out = 8}} : tensor<2xf32>
  return %y : tensor<2xf32>
}

// -----

// test_shift moves elements within their places, so its output's roles must
// be its input's.
!a2 = !distributed.logical_mesh_axis<2>
!f2 = !axis.axis_factor<!a2, 2, 1>
func.func @negative_shift_roles_differ(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 2 : !a2
  %b = distributed.LogicalMeshAxes 2 : !a2
  %af = axis.factor %a : !distributed.logical_mesh_axis<2><2, 1>
  %bf = axis.factor %b : !distributed.logical_mesh_axis<2><2, 1>
  %ai = axis.product(%af : !f2)
  %bi = axis.product(%bf : !f2)
  %x = distributed.Tensor axes(%af : !f2, %bf : !f2) : !distributed.tensor<f32>
  // expected-error@+1 {{test_shift needs its output's roles to be its input's}}
  %t = distributed.GrammarTerm "test_shift"(%x) axes(%ai : !axis.factor_group<2>, %bi : !axis.factor_group<2>) roles <([i, j])->([j, i]) {i=2, j=2}> : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%bf : !f2, %af : !f2) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A scalar has no dimension 0 to shift along.
func.func @negative_shift_scalar(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %x = distributed.Tensor axes() : !distributed.tensor<f32>
  // expected-error@+1 {{test_shift shifts along dimension 0, which a scalar doesn't have}}
  %t = distributed.GrammarTerm "test_shift"(%x) axes() roles <([])->([])> : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes() : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A stencil on a pair sends both halo slabs in one permute over axis 0, whose
// summary declares that digit alone; the first pair is retargeted across
// axis 1.
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
!a3 = !distributed.logical_mesh_axis<3>
!f3 = !axis.axis_factor<!a3, 3, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_stencil_pair_crosses_undeclared_digit(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %b = distributed.LogicalMeshAxes 4 : !a4
  %fb = axis.factor %b : !distributed.logical_mesh_axis<4><4, 1>
  %pb = axis.product(%fb : !f4)
  %k = distributed.LogicalMeshAxes 3 : !a3
  %fk = axis.factor %k : !distributed.logical_mesh_axis<3><3, 1>
  %pk = axis.product(%fk : !f3)
  %x = distributed.Tensor axes(%f : !f16, %fb : !f4) : !distributed.tensor<f32>
  %kernel = distributed.Tensor axes(%fk : !f3) : !distributed.tensor<f32>
  // expected-error@+1 {{the device ids disagree with the communication summary: the pair (0, 1) crosses a digit of axis 1 that the summary doesn't declare}}
  %t = distributed.GrammarTerm "stencil"(%x, %kernel) axes(%p : !axis.factor_group<16>, %pb : !axis.factor_group<4>, %pk : !axis.factor_group<3>) roles <([i, j], [k])->([i, j]) {i=16, j=4, k=3}> params {radius = 1, steps = 1} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 8>, array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 1, 0>]},
                {dims = [array<i64: 3>], layout = [array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 8>, array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 1, 0>]}]}}
      : (!distributed.tensor<f32>, !distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f16, %fb : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
