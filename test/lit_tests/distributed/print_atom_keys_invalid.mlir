// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --distributed-print-atom-keys %s -o /dev/null
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-atom-keys=reductions=some" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=REDUCTIONS
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-atom-keys=reductions=off check=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHECK-OFF

// distributed-print-atom-keys reads its terms' assignments from attributes,
// so it reports what it can't key on the term.

// REDUCTIONS: reductions must be `on` or `off`, found `some`
// CHECK-OFF: check needs reductions=on

// A term assignment must be a dictionary.
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>]
func.func @negative_not_dictionary(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %x = distributed.Tensor axes(%f : !f16) : !distributed.tensor<f32>
  // expected-error@+1 {{distributed.term_assignment must be a dictionary}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<16>) roles <([i])->([i]) {i=16}> {distributed.term_assignment = 1 : i64}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f16) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// The kind must be registered to be keyed.
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>]
func.func @negative_unregistered_kind(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %x = distributed.Tensor axes(%f : !f16) : !distributed.tensor<f32>
  // expected-error@+1 {{the kind no_such_kind is not registered}}
  %t = distributed.GrammarTerm "no_such_kind"(%x) axes(%p : !axis.factor_group<16>) roles <([i])->([i]) {i=16}> {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 2, 2>, array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 16>], layout = [array<i64>, array<i64>, array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 16>], layout = [array<i64>, array<i64>, array<i64>, array<i64>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f16) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// The assignment must have the term's number of tensors.
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>]
func.func @negative_input_count(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %x = distributed.Tensor axes(%f : !f16) : !distributed.tensor<f32>
  // expected-error@+1 {{the assignment has 2 inputs and 1 outputs, but the term has 1 and 1}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<16>) roles <([i])->([i]) {i=16}> {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 2, 2>, array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 16>], layout = [array<i64>, array<i64>, array<i64>, array<i64>]}, {dims = [array<i64: 16>], layout = [array<i64>, array<i64>, array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 16>], layout = [array<i64>, array<i64>, array<i64>, array<i64>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f16) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// Each tensor must have the term's rank.
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>]
func.func @negative_rank(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %x = distributed.Tensor axes(%f : !f16) : !distributed.tensor<f32>
  // expected-error@+1 {{input 0 of the assignment has 2 dimensions, but the term's has 1}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<16>) roles <([i])->([i]) {i=16}> {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 2, 2>, array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 4>, array<i64: 4>], layout = [array<i64>, array<i64>, array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 16>], layout = [array<i64>, array<i64>, array<i64>, array<i64>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f16) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// Each dimension must have the term's size.
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>]
func.func @negative_size(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %x = distributed.Tensor axes(%f : !f16) : !distributed.tensor<f32>
  // expected-error@+1 {{input 0 of the assignment has size 8 in dimension 0, but the term's has 16}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<16>) roles <([i])->([i]) {i=16}> {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 2, 2>, array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 8>], layout = [array<i64>, array<i64>, array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 16>], layout = [array<i64>, array<i64>, array<i64>, array<i64>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f16) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A relayout must keep one factoring on both sides.
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>]
func.func @negative_relayout_dims(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %ai = distributed.LogicalMeshAxes 16 : !a16
  %fi = axis.factor %ai : !distributed.logical_mesh_axis<16><16, 1>
  %pi = axis.product(%fi : !f16)
  %ak = distributed.LogicalMeshAxes 16 : !a16
  %fk = axis.factor %ak : !distributed.logical_mesh_axis<16><16, 1>
  %pk = axis.product(%fk : !f16)
  %x = distributed.Tensor axes(%fi : !f16) : !distributed.tensor<f32>
  // expected-error@+1 {{a relayout is keyed only between tensors factored alike, but its input and output dims differ}}
  %t0 = distributed.GrammarTerm "relayout"(%x) axes(%pi : !axis.factor_group<16>, %pk : !axis.factor_group<16>) roles <([i])->([j]) {i=16, j=16}> {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 2, 2>, array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 4, 2, 2>], layout = [array<i64: 0, 1>, array<i64>, array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2, 4>], layout = [array<i64: 0, 1>, array<i64>, array<i64>, array<i64>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y0 = distributed.Tensor of %t0 axes(%fk : !f16) : !distributed.tensor<f32>
  return %y0 : !distributed.tensor<f32>
}
