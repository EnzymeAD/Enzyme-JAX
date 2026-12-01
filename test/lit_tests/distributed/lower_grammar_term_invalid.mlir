// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --distributed-lower-grammar-term %s -o /dev/null

// A term assignment is input at the boundary, parsed from an attribute: what
// the base-case helpers would otherwise assert on is reported on the term.

// The mesh symbol must name a PhysicalMesh.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_unknown_mesh(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 4 : !a4
  %f = axis.factor %a : !distributed.logical_mesh_axis<4><4, 1>
  %p = axis.product(%f : !f4)
  %x = distributed.Tensor axes(%f : !f4) : !distributed.tensor<f32>
  // expected-error@+1 {{unknown physical mesh @missing}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<4>) roles <([i])->([i]) {i=4}> {distributed.term_assignment = {mesh = @missing, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}], outputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// The assignment must say which mesh.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_missing_mesh(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 4 : !a4
  %f = axis.factor %a : !distributed.logical_mesh_axis<4><4, 1>
  %p = axis.product(%f : !f4)
  %x = distributed.Tensor axes(%f : !f4) : !distributed.tensor<f32>
  // expected-error@+1 {{needs a `mesh` symbol}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<4>) roles <([i])->([i]) {i=4}> {distributed.term_assignment = {digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}], outputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// The mesh digits must cover each physical axis whole.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_uncovered_physical_axis(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 4 : !a4
  %f = axis.factor %a : !distributed.logical_mesh_axis<4><4, 1>
  %p = axis.product(%f : !f4)
  %x = distributed.Tensor axes(%f : !f4) : !distributed.tensor<f32>
  // expected-error@+1 {{mesh digits must cover physical axis 1}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<4>) roles <([i])->([i]) {i=4}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>], inputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}], outputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A mesh digit names a physical axis of the mesh.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_digit_names_missing_axis(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 4 : !a4
  %f = axis.factor %a : !distributed.logical_mesh_axis<4><4, 1>
  %p = axis.product(%f : !f4)
  %x = distributed.Tensor axes(%f : !f4) : !distributed.tensor<f32>
  // expected-error@+1 {{naming a physical axis of the mesh}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<4>) roles <([i])->([i]) {i=4}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 5, 1, 2>], inputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}], outputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A mesh digit's stride must follow from the extents.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_stride_not_from_extents(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 4 : !a4
  %f = axis.factor %a : !distributed.logical_mesh_axis<4><4, 1>
  %p = axis.product(%f : !f4)
  %x = distributed.Tensor axes(%f : !f4) : !distributed.tensor<f32>
  // expected-error@+1 {{mesh digits must cover physical axis 0}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<4>) roles <([i])->([i]) {i=4}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 2, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}], outputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// The layout has one entry per mesh digit.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_layout_count(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 4 : !a4
  %f = axis.factor %a : !distributed.logical_mesh_axis<4><4, 1>
  %p = axis.product(%f : !f4)
  %x = distributed.Tensor axes(%f : !f4) : !distributed.tensor<f32>
  // expected-error@+1 {{`layout` has 1 entries, expected one per mesh digit (2)}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<4>) roles <([i])->([i]) {i=4}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>]}], outputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A held place must exist in `dims`.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_place_missing_digit(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 4 : !a4
  %f = axis.factor %a : !distributed.logical_mesh_axis<4><4, 1>
  %p = axis.product(%f : !f4)
  %x = distributed.Tensor axes(%f : !f4) : !distributed.tensor<f32>
  // expected-error@+1 {{must be (dimension, digit) naming a digit of `dims`}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<4>) roles <([i])->([i]) {i=4}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 5>, array<i64: 0, 1>]}], outputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A held mesh digit's extent must match the place that holds it.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_held_extent_mismatch(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 4 : !a4
  %f = axis.factor %a : !distributed.logical_mesh_axis<4><4, 1>
  %p = axis.product(%f : !f4)
  %x = distributed.Tensor axes(%f : !f4) : !distributed.tensor<f32>
  // expected-error@+1 {{holds a mesh digit at a place whose extent differs}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<4>) roles <([i])->([i]) {i=4}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2, 4>], layout = [array<i64: 0, 1>, array<i64: 0, 0>]}], outputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// Each digit must be placed exactly once: here digit 1 is held twice.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_held_digit_repeated(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 4 : !a4
  %f = axis.factor %a : !distributed.logical_mesh_axis<4><4, 1>
  %p = axis.product(%f : !f4)
  %x = distributed.Tensor axes(%f : !f4) : !distributed.tensor<f32>
  // expected-error@+1 {{must place each digit of `dims` exactly once}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<4>) roles <([i])->([i]) {i=4}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 0>]}], outputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// Each digit must be placed exactly once: here a local order repeats a held digit.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_local_repeats_held_digit(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 4 : !a4
  %f = axis.factor %a : !distributed.logical_mesh_axis<4><4, 1>
  %p = axis.product(%f : !f4)
  %x = distributed.Tensor axes(%f : !f4) : !distributed.tensor<f32>
  // expected-error@+1 {{must place each digit of `dims` exactly once}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<4>) roles <([i])->([i]) {i=4}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>], local = [array<i64: 0, 0>]}], outputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A local entry is (dimension, digit) pairs.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_local_odd_entries(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 4 : !a4
  %f = axis.factor %a : !distributed.logical_mesh_axis<4><4, 1>
  %p = axis.product(%f : !f4)
  %x = distributed.Tensor axes(%f : !f4) : !distributed.tensor<f32>
  // expected-error@+1 {{`local` entries must be (dimension, digit) pairs}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<4>) roles <([i])->([i]) {i=4}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>], local = [array<i64: 0>]}], outputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A digit extent must be at least 2.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_digit_extent_below_two(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 4 : !a4
  %f = axis.factor %a : !distributed.logical_mesh_axis<4><4, 1>
  %p = axis.product(%f : !f4)
  %x = distributed.Tensor axes(%f : !f4) : !distributed.tensor<f32>
  // expected-error@+1 {{has a digit extent below 2}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<4>) roles <([i])->([i]) {i=4}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 1, 4>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}], outputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// The assignment must list the term's inputs.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_missing_inputs(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 4 : !a4
  %f = axis.factor %a : !distributed.logical_mesh_axis<4><4, 1>
  %p = axis.product(%f : !f4)
  %x = distributed.Tensor axes(%f : !f4) : !distributed.tensor<f32>
  // expected-error@+1 {{needs an array `inputs`}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<4>) roles <([i])->([i]) {i=4}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], outputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// The assignment's tensors must match the term's.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_tensor_count(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 4 : !a4
  %f = axis.factor %a : !distributed.logical_mesh_axis<4><4, 1>
  %p = axis.product(%f : !f4)
  %x = distributed.Tensor axes(%f : !f4) : !distributed.tensor<f32>
  // expected-error@+1 {{the assignment has 2 inputs and 1 outputs, but the term has 1 and 1}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<4>) roles <([i])->([i]) {i=4}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}, {dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}], outputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// The kind's own admission condition is checked: test_scale needs equal layouts.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_kind_rejects_assignment(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 4 : !a4
  %f = axis.factor %a : !distributed.logical_mesh_axis<4><4, 1>
  %p = axis.product(%f : !f4)
  %x = distributed.Tensor axes(%f : !f4) : !distributed.tensor<f32>
  // expected-error@+1 {{does not admit this assignment}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<4>) roles <([i])->([i]) {i=4}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}], outputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 1>, array<i64: 0, 0>]}]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A term of an unregistered kind has no base case to lower it with.
!a2 = !distributed.logical_mesh_axis<2>
!f2 = !axis.axis_factor<!a2, 2, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_unregistered_kind(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 2 : !a2
  %b = distributed.LogicalMeshAxes 2 : !a2
  %af = axis.factor %a : !distributed.logical_mesh_axis<2><2, 1>
  %bf = axis.factor %b : !distributed.logical_mesh_axis<2><2, 1>
  %ap = axis.product(%af : !f2)
  %bp = axis.product(%bf : !f2)
  %x = distributed.Tensor axes(%af : !f2) : !distributed.tensor<f32>
  // expected-error@+1 {{the kind test_unregistered is not registered}}
  %t = distributed.GrammarTerm "test_unregistered"(%x) axes(%ap : !axis.factor_group<2>, %bp : !axis.factor_group<2>) roles <([i])->([j]) {i=2, j=2}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2>], layout = [array<i64: 0, 0>, array<i64>]}], outputs = [{dims = [array<i64: 2>], layout = [array<i64: 0, 0>, array<i64>]}]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%bf : !f2) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----
// The dims entries must be array<i64: ...> attributes.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_dims_entry_not_array(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 4 : !a4
  %f = axis.factor %a : !distributed.logical_mesh_axis<4><4, 1>
  %p = axis.product(%f : !f4)
  %x = distributed.Tensor axes(%f : !f4) : !distributed.tensor<f32>
  // expected-error@+1 {{`dims` must hold array<i64: ...> entries}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<4>) roles <([i])->([i]) {i=4}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [4], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}], outputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
// -----
// The assignment's tensors must say their dims.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_missing_dims(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 4 : !a4
  %f = axis.factor %a : !distributed.logical_mesh_axis<4><4, 1>
  %p = axis.product(%f : !f4)
  %x = distributed.Tensor axes(%f : !f4) : !distributed.tensor<f32>
  // expected-error@+1 {{needs an array `dims`}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<4>) roles <([i])->([i]) {i=4}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{layout = [array<i64: 0, 0>, array<i64: 0, 1>]}], outputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
// -----
// The assignment's tensors must say their layout.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_missing_layout(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 4 : !a4
  %f = axis.factor %a : !distributed.logical_mesh_axis<4><4, 1>
  %p = axis.product(%f : !f4)
  %x = distributed.Tensor axes(%f : !f4) : !distributed.tensor<f32>
  // expected-error@+1 {{needs an array `layout`}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<4>) roles <([i])->([i]) {i=4}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2, 2>]}], outputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
// -----
// The assignment must list the mesh digits.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_missing_digits(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 4 : !a4
  %f = axis.factor %a : !distributed.logical_mesh_axis<4><4, 1>
  %p = axis.product(%f : !f4)
  %x = distributed.Tensor axes(%f : !f4) : !distributed.tensor<f32>
  // expected-error@+1 {{the term assignment needs an array `digits`}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<4>) roles <([i])->([i]) {i=4}> {distributed.term_assignment = {mesh = @physical_mesh, inputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}], outputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
// -----
// The mesh digits must not go beyond the physical axes.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_digits_beyond_axes(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 4 : !a4
  %f = axis.factor %a : !distributed.logical_mesh_axis<4><4, 1>
  %p = axis.product(%f : !f4)
  %x = distributed.Tensor axes(%f : !f4) : !distributed.tensor<f32>
  // expected-error@+1 {{mesh digits has digits beyond the physical axes}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<4>) roles <([i])->([i]) {i=4}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}], outputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
// -----
// The assignment's tensors must be dictionaries.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_tensor_not_dictionary(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 4 : !a4
  %f = axis.factor %a : !distributed.logical_mesh_axis<4><4, 1>
  %p = axis.product(%f : !f4)
  %x = distributed.Tensor axes(%f : !f4) : !distributed.tensor<f32>
  // expected-error@+1 {{inputs entries must be dictionaries}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<4>) roles <([i])->([i]) {i=4}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [4 : i64], outputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
// -----
// The assignment attribute must be a dictionary.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_assignment_not_dictionary(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 4 : !a4
  %f = axis.factor %a : !distributed.logical_mesh_axis<4><4, 1>
  %p = axis.product(%f : !f4)
  %x = distributed.Tensor axes(%f : !f4) : !distributed.tensor<f32>
  // expected-error@+1 {{distributed.term_assignment must be a dictionary}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<4>) roles <([i])->([i]) {i=4}> {distributed.term_assignment = 4 : i64} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
// -----
// The assignment's dims must have the term's rank.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_dims_rank(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 4 : !a4
  %f = axis.factor %a : !distributed.logical_mesh_axis<4><4, 1>
  %p = axis.product(%f : !f4)
  %x = distributed.Tensor axes(%f : !f4) : !distributed.tensor<f32>
  // expected-error@+1 {{input 0 of the assignment has 2 dimensions, but the term's has 1}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<4>) roles <([i])->([i]) {i=4}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2>, array<i64: 2>], layout = [array<i64: 0, 0>, array<i64: 1, 0>]}], outputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
// -----
// The assignment's dims must multiply to the term's dimension size.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_dims_size(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 4 : !a4
  %f = axis.factor %a : !distributed.logical_mesh_axis<4><4, 1>
  %p = axis.product(%f : !f4)
  %x = distributed.Tensor axes(%f : !f4) : !distributed.tensor<f32>
  // expected-error@+1 {{output 0 of the assignment has size 8 in dimension 0, but the term's has 4}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<4>) roles <([i])->([i]) {i=4}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}], outputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
// -----
// test_scale takes one input and one output.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_scale_no_input(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 4 : !a4
  %f = axis.factor %a : !distributed.logical_mesh_axis<4><4, 1>
  %p = axis.product(%f : !f4)
  // expected-error@+1 {{test_scale takes one input and one output, found 0 and 1}}
  %t = distributed.GrammarTerm "test_scale"() axes(%p : !axis.factor_group<4>) roles <()->([i]) {i=4}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [], outputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}]}} : () -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
// -----
// test_scale needs the same element type on its output.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_scale_element_type(%arg: !distributed.tensor<f32>) -> !distributed.tensor<i32> {
  %a = distributed.LogicalMeshAxes 4 : !a4
  %f = axis.factor %a : !distributed.logical_mesh_axis<4><4, 1>
  %p = axis.product(%f : !f4)
  %x = distributed.Tensor axes(%f : !f4) : !distributed.tensor<f32>
  // expected-error@+1 {{test_scale needs an output of the input's element type 'f32', found 'i32'}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<4>) roles <([i])->([i]) {i=4}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}], outputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f4) : !distributed.tensor<i32>
  return %y : !distributed.tensor<i32>
}
// -----

// A module without an assigned term can't be lowered.
// expected-error@below {{expected exactly one grammar term with a distributed.term_assignment attribute, found 0}}
module {
}

// -----

// A tridiagonal solves whole systems, so its base case doesn't admit a mesh
// digit holding the system dimension.
!a8 = !distributed.logical_mesh_axis<8>
!a4 = !distributed.logical_mesh_axis<4>
!f8 = !axis.axis_factor<!a8, 8, 1>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_tridiagonal_system_held(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a8
  %b = distributed.LogicalMeshAxes 4 : !a4
  %af = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %bf = axis.factor %b : !distributed.logical_mesh_axis<4><4, 1>
  %ai = axis.product(%af : !f8)
  %bi = axis.product(%bf : !f4)
  %x = distributed.Tensor axes(%af : !f8, %bf : !f4) : !distributed.tensor<f32>
  // expected-error@+1 {{the kind's base case does not admit this assignment}}
  %t = distributed.GrammarTerm "tridiagonal"(%x, %x, %x, %x) axes(%ai : !axis.factor_group<8>, %bi : !axis.factor_group<4>) roles <([i, j], [i, j], [i, j], [i, j])->([i, j]) {i=8, j=4}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 4>, array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 1, 0>]},
                {dims = [array<i64: 2, 4>, array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 1, 0>]},
                {dims = [array<i64: 2, 4>, array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 1, 0>]},
                {dims = [array<i64: 2, 4>, array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 1, 0>]}],
      outputs = [{dims = [array<i64: 2, 4>, array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 1, 0>]}]}}
      : (!distributed.tensor<f32>, !distributed.tensor<f32>, !distributed.tensor<f32>, !distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%af : !f8, %bf : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A tridiagonal's diagonal held on another mesh digit than the right-hand
// side along their shared batch dimension doesn't line up with its tile.
!a8 = !distributed.logical_mesh_axis<8>
!a4 = !distributed.logical_mesh_axis<4>
!f8 = !axis.axis_factor<!a8, 8, 1>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_tridiagonal_diagonal_held_apart(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a8
  %b = distributed.LogicalMeshAxes 4 : !a4
  %af = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %bf = axis.factor %b : !distributed.logical_mesh_axis<4><4, 1>
  %ai = axis.product(%af : !f8)
  %bi = axis.product(%bf : !f4)
  %x = distributed.Tensor axes(%af : !f8, %bf : !f4) : !distributed.tensor<f32>
  // expected-error@+1 {{the kind's base case does not admit this assignment}}
  %t = distributed.GrammarTerm "tridiagonal"(%x, %x, %x, %x) axes(%ai : !axis.factor_group<8>, %bi : !axis.factor_group<4>) roles <([i, j], [i, j], [i, j], [i, j])->([i, j]) {i=8, j=4}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 8>, array<i64: 2, 2>], layout = [array<i64: 1, 0>, array<i64>]},
                {dims = [array<i64: 8>, array<i64: 2, 2>], layout = [array<i64>, array<i64: 1, 0>]},
                {dims = [array<i64: 8>, array<i64: 2, 2>], layout = [array<i64: 1, 0>, array<i64>]},
                {dims = [array<i64: 8>, array<i64: 2, 2>], layout = [array<i64: 1, 0>, array<i64>]}],
      outputs = [{dims = [array<i64: 8>, array<i64: 2, 2>], layout = [array<i64: 1, 0>, array<i64>]}]}}
      : (!distributed.tensor<f32>, !distributed.tensor<f32>, !distributed.tensor<f32>, !distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%af : !f8, %bf : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
