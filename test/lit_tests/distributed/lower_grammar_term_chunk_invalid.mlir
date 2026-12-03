// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --distributed-lower-grammar-term %s -o /dev/null

// A term's chunk (distributed.term_chunk) is input at the boundary, parsed from
// an attribute. Its count must be reached exactly by the unheld digits from
// the major end it names on each tensor, in the same extents on each, and the
// term must be independent along each digit taken (termChunkRejection): free
// on it, the same digit of its class on every tensor that has it.

// The chunk attribute must be a dictionary.
!a = !distributed.logical_mesh_axis<8>
!f = !axis.axis_factor<!a, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_chunk_not_dictionary(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a
  %f = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %p = axis.product(%f : !f)
  %x = distributed.Tensor axes(%f : !f) : !distributed.tensor<f32>
  // expected-error@+1 {{distributed.term_chunk must be a dictionary}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<8>) roles <([i])->([i]) {i=8}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64: 0, 0>, array<i64>]}], outputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64: 0, 0>, array<i64>]}]}, distributed.term_chunk = 1} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A chunk count of 1 is no chunking.
!a = !distributed.logical_mesh_axis<8>
!f = !axis.axis_factor<!a, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_chunk_extent_below_two(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a
  %f = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %p = axis.product(%f : !f)
  %x = distributed.Tensor axes(%f : !f) : !distributed.tensor<f32>
  // expected-error@+1 {{the chunk's `extents` must be a non-empty array<i64> of extents of at least 2}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<8>) roles <([i])->([i]) {i=8}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64: 0, 0>, array<i64>]}], outputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64: 0, 0>, array<i64>]}]}, distributed.term_chunk = {extents = array<i64: 1>, index = 0, inputs = [array<i64: 0, 1>], outputs = [array<i64: 0, 1>]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A chunk count whose `extents` multiply past 64 bits is refused when the
// attribute is read.
!a = !distributed.logical_mesh_axis<8>
!f = !axis.axis_factor<!a, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_chunk_extents_overflow(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a
  %f = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %p = axis.product(%f : !f)
  %x = distributed.Tensor axes(%f : !f) : !distributed.tensor<f32>
  // expected-error@+1 {{the chunk's `extents` multiply past 64 bits}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<8>) roles <([i])->([i]) {i=8}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64: 0, 0>, array<i64>]}], outputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64: 0, 0>, array<i64>]}]}, distributed.term_chunk = {extents = array<i64: 4611686018427387904, 4>, index = 0, inputs = [array<i64: 0, 1>], outputs = [array<i64: 0, 1>]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// The chunk lowered is one of the chunks.
!a = !distributed.logical_mesh_axis<8>
!f = !axis.axis_factor<!a, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_chunk_index_past_extent(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a
  %f = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %p = axis.product(%f : !f)
  %x = distributed.Tensor axes(%f : !f) : !distributed.tensor<f32>
  // expected-error@+1 {{needs an integer `index` below its count}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<8>) roles <([i])->([i]) {i=8}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64: 0, 0>, array<i64>]}], outputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64: 0, 0>, array<i64>]}]}, distributed.term_chunk = {extents = array<i64: 2>, index = 2, inputs = [array<i64: 0, 1>], outputs = [array<i64: 0, 1>]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// The chunk names one entry per tensor.
!a = !distributed.logical_mesh_axis<8>
!f = !axis.axis_factor<!a, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_chunk_entry_per_tensor(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a
  %f = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %p = axis.product(%f : !f)
  %x = distributed.Tensor axes(%f : !f) : !distributed.tensor<f32>
  // expected-error@+1 {{needs `inputs`, one entry per tensor}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<8>) roles <([i])->([i]) {i=8}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64: 0, 0>, array<i64>]}], outputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64: 0, 0>, array<i64>]}]}, distributed.term_chunk = {extents = array<i64: 2>, index = 0, inputs = [], outputs = [array<i64: 0, 1>]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// Each entry names a digit of its tensor.
!a = !distributed.logical_mesh_axis<8>
!f = !axis.axis_factor<!a, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_chunk_place_out_of_range(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a
  %f = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %p = axis.product(%f : !f)
  %x = distributed.Tensor axes(%f : !f) : !distributed.tensor<f32>
  // expected-error@+1 {{the chunk's entry for output 0 must be empty or (dimension, digit) naming a digit of its tensor}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<8>) roles <([i])->([i]) {i=8}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64: 0, 0>, array<i64>]}], outputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64: 0, 0>, array<i64>]}]}, distributed.term_chunk = {extents = array<i64: 2>, index = 0, inputs = [array<i64: 0, 1>], outputs = [array<i64: 0, 3>]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// The count must be reached exactly: a digit of 4 gives no 3 chunks.
!a = !distributed.logical_mesh_axis<8>
!f = !axis.axis_factor<!a, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_chunk_digit_doesnt_fit(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a
  %f = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %p = axis.product(%f : !f)
  %x = distributed.Tensor axes(%f : !f) : !distributed.tensor<f32>
  // expected-error@+1 {{the chunk doesn't reach 3 chunks on input 0: a digit of extent 4 doesn't fit 3 chunks}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<8>) roles <([i])->([i]) {i=8}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2, 4>], layout = [array<i64: 0, 0>, array<i64>]}], outputs = [{dims = [array<i64: 2, 4>], layout = [array<i64: 0, 0>, array<i64>]}]}, distributed.term_chunk = {extents = array<i64: 3>, index = 0, inputs = [array<i64: 0, 1>], outputs = [array<i64: 0, 1>]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// No digit is recut: a digit of 6 gives no 4 chunks.
!a = !distributed.logical_mesh_axis<12>
!f = !axis.axis_factor<!a, 12, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_chunk_digit_not_recut(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 12 : !a
  %f = axis.factor %a : !distributed.logical_mesh_axis<12><12, 1>
  %p = axis.product(%f : !f)
  %x = distributed.Tensor axes(%f : !f) : !distributed.tensor<f32>
  // expected-error@+1 {{the chunk doesn't reach 4 chunks on input 0: a digit of extent 6 doesn't fit 4 chunks}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<12>) roles <([i])->([i]) {i=12}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2, 6>], layout = [array<i64: 0, 0>, array<i64>]}], outputs = [{dims = [array<i64: 2, 6>], layout = [array<i64: 0, 0>, array<i64>]}]}, distributed.term_chunk = {extents = array<i64: 4>, index = 0, inputs = [array<i64: 0, 1>], outputs = [array<i64: 0, 1>]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// No digit is recut: 2·3 gives no 4 chunks.
!a = !distributed.logical_mesh_axis<12>
!f = !axis.axis_factor<!a, 12, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_chunk_digits_not_recut(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 12 : !a
  %f = axis.factor %a : !distributed.logical_mesh_axis<12><12, 1>
  %p = axis.product(%f : !f)
  %x = distributed.Tensor axes(%f : !f) : !distributed.tensor<f32>
  // expected-error@+1 {{the chunk doesn't reach 4 chunks on input 0: a digit of extent 3 doesn't fit the 2 of 4 chunks left}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<12>) roles <([i])->([i]) {i=12}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2, 2, 3>], layout = [array<i64: 0, 0>, array<i64>]}], outputs = [{dims = [array<i64: 2, 2, 3>], layout = [array<i64: 0, 0>, array<i64>]}]}, distributed.term_chunk = {extents = array<i64: 4>, index = 0, inputs = [array<i64: 0, 1>], outputs = [array<i64: 0, 1>]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// The digits from the major end on must reach the count.
!a = !distributed.logical_mesh_axis<8>
!f = !axis.axis_factor<!a, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_chunk_digits_run_out(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a
  %f = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %p = axis.product(%f : !f)
  %x = distributed.Tensor axes(%f : !f) : !distributed.tensor<f32>
  // expected-error@+1 {{the chunk doesn't reach 16 chunks on input 0: the digits give only 4 of 16 chunks}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<8>) roles <([i])->([i]) {i=8}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2, 4>], layout = [array<i64: 0, 0>, array<i64>]}], outputs = [{dims = [array<i64: 2, 4>], layout = [array<i64: 0, 0>, array<i64>]}]}, distributed.term_chunk = {extents = array<i64: 4, 4>, index = 0, inputs = [array<i64: 0, 1>], outputs = [array<i64: 0, 1>]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// Every tensor takes the chunk in digits of the same extents.
!a = !distributed.logical_mesh_axis<8>
!f = !axis.axis_factor<!a, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_chunk_extents_differ(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a
  %f = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %p = axis.product(%f : !f)
  %x = distributed.Tensor axes(%f : !f) : !distributed.tensor<f32>
  // expected-error@+1 {{input 0 and output 0 take the chunk in digits of different extents}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<8>) roles <([i])->([i]) {i=8}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64: 0, 0>, array<i64>]}], outputs = [{dims = [array<i64: 2, 4>], layout = [array<i64: 0, 0>, array<i64>]}]}, distributed.term_chunk = {extents = array<i64: 4>, index = 0, inputs = [array<i64: 0, 1>], outputs = [array<i64: 0, 1>]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A digit a mesh digit holds is no chunk digit.
!a = !distributed.logical_mesh_axis<8>
!f = !axis.axis_factor<!a, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_chunk_mesh_held(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a
  %f = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %p = axis.product(%f : !f)
  %x = distributed.Tensor axes(%f : !f) : !distributed.tensor<f32>
  // expected-error@+1 {{the chunk's entry for input 0 must name an unheld digit of extent at least 2}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<8>) roles <([i])->([i]) {i=8}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64: 0, 0>, array<i64>]}], outputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64: 0, 0>, array<i64>]}]}, distributed.term_chunk = {extents = array<i64: 2>, index = 0, inputs = [array<i64: 0, 0>], outputs = [array<i64: 0, 0>]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A chunk digit lies inside one operator axis.
!a2 = !distributed.logical_mesh_axis<2>
!f2 = !axis.axis_factor<!a2, 2, 1>
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_chunk_across_operator_axes(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %ai = distributed.LogicalMeshAxes 2 : !a2
  %fi = axis.factor %ai : !distributed.logical_mesh_axis<2><2, 1>
  %pi = axis.product(%fi : !f2)
  %aj = distributed.LogicalMeshAxes 4 : !a4
  %fj = axis.factor %aj : !distributed.logical_mesh_axis<4><4, 1>
  %pj = axis.product(%fj : !f4)
  %x = distributed.Tensor axes(%fi : !f2, %fj : !f4) : !distributed.tensor<f32>
  // expected-error@+1 {{the chunk is not independent: the chunk digit of input 0 lies across operator axes 0 and 1}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%pi : !axis.factor_group<2>, %pj : !axis.factor_group<4>) roles <([ij])->([ij]) {i=2, j=4}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 4, 2>], layout = [array<i64>, array<i64>]}], outputs = [{dims = [array<i64: 4, 2>], layout = [array<i64>, array<i64>]}]}, distributed.term_chunk = {extents = array<i64: 4>, index = 0, inputs = [array<i64: 0, 0>], outputs = [array<i64: 0, 0>]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%fi : !f2, %fj : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// The chunk holds the same digit of its class on every tensor.
!a = !distributed.logical_mesh_axis<8>
!f = !axis.axis_factor<!a, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_chunk_different_digits(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a
  %f = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %p = axis.product(%f : !f)
  %x = distributed.Tensor axes(%f : !f) : !distributed.tensor<f32>
  // expected-error@+1 {{the chunk is not independent: input 0 and output 0 hold different digits: operator axis 0 at stride 2 against operator axis 0 at stride 1}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<8>) roles <([i])->([i]) {i=8}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64: 0, 0>, array<i64>]}], outputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64: 0, 0>, array<i64>]}]}, distributed.term_chunk = {extents = array<i64: 2>, index = 0, inputs = [array<i64: 0, 1>], outputs = [array<i64: 0, 2>]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// Every tensor that has the chunk's digit carries it.
!a = !distributed.logical_mesh_axis<8>
!f = !axis.axis_factor<!a, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_chunk_tensor_not_carrying(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a
  %f = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %p = axis.product(%f : !f)
  %x = distributed.Tensor axes(%f : !f) : !distributed.tensor<f32>
  // expected-error@+1 {{the chunk is not independent: output 0 has operator axis 0 at stride 2 but doesn't carry the chunk}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<8>) roles <([i])->([i]) {i=8}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64: 0, 0>, array<i64>]}], outputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64: 0, 0>, array<i64>]}]}, distributed.term_chunk = {extents = array<i64: 2>, index = 0, inputs = [array<i64: 0, 1>], outputs = [array<i64>]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// Some tensor carries the chunk.
!a = !distributed.logical_mesh_axis<8>
!f = !axis.axis_factor<!a, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_chunk_carried_by_none(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a
  %f = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %p = axis.product(%f : !f)
  %x = distributed.Tensor axes(%f : !f) : !distributed.tensor<f32>
  // expected-error@+1 {{the chunk is not independent: no tensor carries the chunk}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<8>) roles <([i])->([i]) {i=8}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64: 0, 0>, array<i64>]}], outputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64: 0, 0>, array<i64>]}]}, distributed.term_chunk = {extents = array<i64: 2>, index = 0, inputs = [array<i64>], outputs = [array<i64>]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A dft's transformed digit is Localize: every output element reads every
// input element along it. The dft's alignedDimensions pair that dimension,
// but chunking reads only pairedDimensions, so it is still refused.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_chunk_localize(%arg: !distributed.tensor<complex<f32>>) -> !distributed.tensor<complex<f32>> {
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
  // expected-error@+1 {{the chunk is not independent: the chunk digit of input 0 lies on operator axis 1, which is localize}}
  %t = distributed.GrammarTerm "dft"(%x) axes(%pi : !axis.factor_group<4>, %pj : !axis.factor_group<8>, %pk : !axis.factor_group<8>) roles <([i, j])->([i, k]) {i=4, j=8, k=8}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 4>], layout = [array<i64: 0, 0>, array<i64>]}], outputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 4>], layout = [array<i64: 0, 0>, array<i64>]}]}, distributed.term_chunk = {extents = array<i64: 2>, index = 0, inputs = [array<i64: 1, 0>], outputs = [array<i64: 1, 0>]}} : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%fi : !f4, %fk : !f8) : !distributed.tensor<complex<f32>>
  return %y : !distributed.tensor<complex<f32>>
}

// -----

// A srt_swap's swapped digit is Communicate: each element is compared with
// its partner across the digit. No registered kind has a Reduce axis, so this
// is the rule's case for both.
!a2 = !distributed.logical_mesh_axis<2>
!f2 = !axis.axis_factor<!a2, 2, 1>
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @negative_chunk_communicate(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 2 : !a2
  %f = axis.factor %a : !distributed.logical_mesh_axis<2><2, 1>
  %p = axis.product(%f : !f2)
  %c = distributed.LogicalMeshAxes 4 : !a4
  %fc = axis.factor %c : !distributed.logical_mesh_axis<4><4, 1>
  %pc = axis.product(%fc : !f4)
  %x = distributed.Tensor axes(%f : !f2, %fc : !f4) : !distributed.tensor<f32>
  // expected-error@+1 {{the chunk is not independent: the chunk digit of input 0 lies on operator axis 0, which is communicate}}
  %t = distributed.GrammarTerm "srt_swap"(%x) axes(%p : !axis.factor_group<2>, %pc : !axis.factor_group<4>) roles <([i, j])->([i, j]) {i=2, j=4}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>], inputs = [{dims = [array<i64: 2>, array<i64: 2, 2>], layout = [array<i64: 1, 0>]}], outputs = [{dims = [array<i64: 2>, array<i64: 2, 2>], layout = [array<i64: 1, 0>]}]}, distributed.term_chunk = {extents = array<i64: 2>, index = 0, inputs = [array<i64: 0, 0>], outputs = [array<i64: 0, 0>]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f2, %fc : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// The chunk mesh numbers the mesh's devices times the chunk count, which must
// stay within a mesh's device count.
!a = !distributed.logical_mesh_axis<2147483648>
!f = !axis.axis_factor<!a, 2147483648, 1>
// expected-error@+1 {{a chunk axis of extent 2 would give the mesh more than 2147483647 devices}}
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<1073741824, 1>]
func.func @negative_chunk_mesh_too_large(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 2147483648 : !a
  %f = axis.factor %a : !distributed.logical_mesh_axis<2147483648><2147483648, 1>
  %p = axis.product(%f : !f)
  %x = distributed.Tensor axes(%f : !f) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<2147483648>) roles <([i])->([i]) {i=2147483648}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 1073741824>], inputs = [{dims = [array<i64: 1073741824, 2>], layout = [array<i64: 0, 0>]}], outputs = [{dims = [array<i64: 1073741824, 2>], layout = [array<i64: 0, 0>]}]}, distributed.term_chunk = {extents = array<i64: 2>, index = 0, inputs = [array<i64: 0, 1>], outputs = [array<i64: 0, 1>]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A chunk count whose product with the device count passes 64 bits is still
// too many devices.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
!a8 = !distributed.logical_mesh_axis<4611686018427387904>
!f8 = !axis.axis_factor<!a8, 4611686018427387904, 1>
// expected-error@+1 {{a chunk axis of extent 4611686018427387904 would give the mesh more than 2147483647 devices}}
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
func.func @negative_chunk_count_overflow(%arg: !distributed.tensor<complex<f32>>) -> !distributed.tensor<complex<f32>> {
  %ai = distributed.LogicalMeshAxes 4 : !a4
  %fi = axis.factor %ai : !distributed.logical_mesh_axis<4><4, 1>
  %pi = axis.product(%fi : !f4)
  %aj = distributed.LogicalMeshAxes 4611686018427387904 : !a8
  %fj = axis.factor %aj : !distributed.logical_mesh_axis<4611686018427387904><4611686018427387904, 1>
  %pj = axis.product(%fj : !f8)
  %x = distributed.Tensor axes(%fi : !f4, %fj : !f8) : !distributed.tensor<complex<f32>>
  %t = distributed.GrammarTerm "twiddle"(%x) axes(%pi : !axis.factor_group<4>, %pj : !axis.factor_group<4611686018427387904>) roles <([i, j])->([i, j]) {i=4, j=4611686018427387904}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 4>],
      inputs = [{dims = [array<i64: 4>, array<i64: 4611686018427387904>], layout = [array<i64: 0, 0>]}],
      outputs = [{dims = [array<i64: 4>, array<i64: 4611686018427387904>], layout = [array<i64: 0, 0>]}]},
      distributed.term_chunk = {extents = array<i64: 4611686018427387904>, index = 1, inputs = [array<i64: 1, 0>], outputs = [array<i64: 1, 0>]}}
      : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%fi : !f4, %fj : !f8) : !distributed.tensor<complex<f32>>
  return %y : !distributed.tensor<complex<f32>>
}

// -----

// A relayout carries a digit only at the same range of a paired dimension on
// both sides: the minor digit of dimension 0 against the major one.
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_chunk_relayout_different_digits(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a0 = distributed.LogicalMeshAxes 4 : !distributed.logical_mesh_axis<4>
  %f0 = axis.factor %a0 : !distributed.logical_mesh_axis<4><4, 1>
  %p0 = axis.product(%f0 : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>)
  %a1 = distributed.LogicalMeshAxes 8 : !distributed.logical_mesh_axis<8>
  %f1 = axis.factor %a1 : !distributed.logical_mesh_axis<8><8, 1>
  %p1 = axis.product(%f1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>)
  %b0 = distributed.LogicalMeshAxes 4 : !distributed.logical_mesh_axis<4>
  %g0 = axis.factor %b0 : !distributed.logical_mesh_axis<4><4, 1>
  %q0 = axis.product(%g0 : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>)
  %b1 = distributed.LogicalMeshAxes 8 : !distributed.logical_mesh_axis<8>
  %g1 = axis.factor %b1 : !distributed.logical_mesh_axis<8><8, 1>
  %q1 = axis.product(%g1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>)
  %x = distributed.Tensor axes(%f0 : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>, %f1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>) : !distributed.tensor<f32>
  // expected-error@+1 {{the chunk is not independent: input 0 and output 0 hold different digits: paired dimension 0 at stride 1 against paired dimension 0 at stride 2}}
  %t = distributed.GrammarTerm "relayout"(%x) axes(%p0 : !axis.factor_group<4>, %p1 : !axis.factor_group<8>, %q0 : !axis.factor_group<4>, %q1 : !axis.factor_group<8>) roles <([i, j])->([k, l]) {i=4, j=8, k=4, l=8}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 4>], layout = [array<i64: 0, 0>, array<i64: 1, 0>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 4>], layout = [array<i64: 1, 0>, array<i64: 0, 1>]}]},
      distributed.term_chunk = {extents = array<i64: 2>, index = 1, inputs = [array<i64: 0, 1>], outputs = [array<i64: 0, 0>]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%g0 : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>, %g1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A chunk digit nests in its operator axis: in a dimension of 12 over i = 4 (at
// stride 3) and j = 3, the digit of extent 3 at stride 4 lies inside i but
// cuts it at no digit boundary of i.
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
!a3 = !distributed.logical_mesh_axis<3>
!f3 = !axis.axis_factor<!a3, 3, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @negative_chunk_not_nested_in_axis(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %ai = distributed.LogicalMeshAxes 4 : !a4
  %fi = axis.factor %ai : !distributed.logical_mesh_axis<4><4, 1>
  %pi = axis.product(%fi : !f4)
  %aj = distributed.LogicalMeshAxes 3 : !a3
  %fj = axis.factor %aj : !distributed.logical_mesh_axis<3><3, 1>
  %pj = axis.product(%fj : !f3)
  %x = distributed.Tensor axes(%fi : !f4, %fj : !f3) : !distributed.tensor<f32>
  // expected-error@+1 {{the chunk is not independent: the chunk digit of input 0 doesn't nest in operator axis 0}}
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%pi : !axis.factor_group<4>, %pj : !axis.factor_group<3>) roles <([ij])->([ij]) {i=4, j=3}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 3, 4>], layout = [array<i64>, array<i64>]}], outputs = [{dims = [array<i64: 3, 4>], layout = [array<i64>, array<i64>]}]}, distributed.term_chunk = {extents = array<i64: 3>, index = 0, inputs = [array<i64: 0, 0>], outputs = [array<i64: 0, 0>]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%fi : !f4, %fj : !f3) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// The chunk axis marker belongs to the mesh copies a chunk is lowered on; a
// program's mesh carrying it is refused.
!a = !distributed.logical_mesh_axis<8>
!f = !axis.axis_factor<!a, 8, 1>
// expected-error@+1 {{a program's mesh can't carry distributed.chunk_axis, which marks a kernel's chunk mesh}}
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {distributed.chunk_axis}
func.func @negative_chunk_axis_marker_on_program_mesh(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a
  %f = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %p = axis.product(%f : !f)
  %x = distributed.Tensor axes(%f : !f) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<8>) roles <([i])->([i]) {i=8}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64: 0, 0>, array<i64>]}], outputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64: 0, 0>, array<i64>]}]}, distributed.term_chunk = {extents = array<i64: 2>, index = 0, inputs = [array<i64: 0, 0>], outputs = [array<i64: 0, 0>]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
