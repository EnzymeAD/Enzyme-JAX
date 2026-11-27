// RUN: enzymexlamlir-opt --split-input-file --mlir-print-op-on-diagnostic=false --distributed-print-atom-keys %s -o /dev/null 2>&1 | grep 'remark: atom key' | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --mlir-print-op-on-diagnostic=false --distributed-print-atom-keys=reductions=off %s -o /dev/null 2>&1 | grep 'remark: atom key' | FileCheck %s --check-prefix=OFF

// distributed-print-atom-keys groups the terms carrying a test-harness
// assignment by their canonical atom keys (AtomKeys.h). Each case lists
// assignments of one term and says which share a key; OFF keys them
// positionally, so the groups it splits are the ones the reductions merge.
// The 16-device meshes have two physical axes of two extent-2 digits each.

// One dft holding its two batch digits at five arrangements over the four
// mesh digits: the local tile is the same at each, so one key.
// CHECK: remark: atom key: group 0
// CHECK-NEXT: remark: atom key: group 0
// CHECK-NEXT: remark: atom key: group 0
// CHECK-NEXT: remark: atom key: group 0
// CHECK-NEXT: remark: atom key: group 0
// OFF: remark: atom key: group 0
// OFF-NEXT: remark: atom key: group 1
// OFF-NEXT: remark: atom key: group 2
// OFF-NEXT: remark: atom key: group 3
// OFF-NEXT: remark: atom key: group 4
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}
func.func @same_key_batch_arrangements(%arg: !distributed.tensor<complex<f32>>) -> !distributed.tensor<complex<f32>> {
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
  %t0 = distributed.GrammarTerm "dft"(%x) axes(%pi : !axis.factor_group<4>, %pj : !axis.factor_group<8>, %pk : !axis.factor_group<8>) roles <([i, j])->([i, k]) {i=4, j=8, k=8}> {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 2, 2>, array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64: 0, 1>, array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64: 0, 1>, array<i64>, array<i64>]}]}}
      : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
  %y0 = distributed.Tensor of %t0 axes(%fi : !f4, %fk : !f8) : !distributed.tensor<complex<f32>>
  %t1 = distributed.GrammarTerm "dft"(%x) axes(%pi : !axis.factor_group<4>, %pj : !axis.factor_group<8>, %pk : !axis.factor_group<8>) roles <([i, j])->([i, k]) {i=4, j=8, k=8}> {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 2, 2>, array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 1>, array<i64: 0, 0>, array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 1>, array<i64: 0, 0>, array<i64>, array<i64>]}]}}
      : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
  %y1 = distributed.Tensor of %t1 axes(%fi : !f4, %fk : !f8) : !distributed.tensor<complex<f32>>
  %t2 = distributed.GrammarTerm "dft"(%x) axes(%pi : !axis.factor_group<4>, %pj : !axis.factor_group<8>, %pk : !axis.factor_group<8>) roles <([i, j])->([i, k]) {i=4, j=8, k=8}> {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 2, 2>, array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64>, array<i64: 0, 1>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64>, array<i64: 0, 1>, array<i64>]}]}}
      : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
  %y2 = distributed.Tensor of %t2 axes(%fi : !f4, %fk : !f8) : !distributed.tensor<complex<f32>>
  %t3 = distributed.GrammarTerm "dft"(%x) axes(%pi : !axis.factor_group<4>, %pj : !axis.factor_group<8>, %pk : !axis.factor_group<8>) roles <([i, j])->([i, k]) {i=4, j=8, k=8}> {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 2, 2>, array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64>, array<i64>, array<i64: 0, 0>, array<i64: 0, 1>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64>, array<i64>, array<i64: 0, 0>, array<i64: 0, 1>]}]}}
      : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
  %y3 = distributed.Tensor of %t3 axes(%fi : !f4, %fk : !f8) : !distributed.tensor<complex<f32>>
  %t4 = distributed.GrammarTerm "dft"(%x) axes(%pi : !axis.factor_group<4>, %pj : !axis.factor_group<8>, %pk : !axis.factor_group<8>) roles <([i, j])->([i, k]) {i=4, j=8, k=8}> {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 2, 2>, array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64>, array<i64: 0, 1>, array<i64>, array<i64: 0, 0>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64>, array<i64: 0, 1>, array<i64>, array<i64: 0, 0>]}]}}
      : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
  %y4 = distributed.Tensor of %t4 axes(%fi : !f4, %fk : !f8) : !distributed.tensor<complex<f32>>
  return %y0 : !distributed.tensor<complex<f32>>
}

// -----

// A relayout moving one digit between dimensions on mesh digit 0, and the
// same on mesh digit 1 of the same physical axis: one key.
// CHECK: remark: atom key: group 0 form 0 payload 32
// CHECK-NEXT: remark: atom key: group 0 form 0 payload 32
// OFF: remark: atom key: group 0
// OFF-NEXT: remark: atom key: group 1
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}
func.func @same_key_same_axis_swap(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %ai = distributed.LogicalMeshAxes 4 : !a4
  %fi = axis.factor %ai : !distributed.logical_mesh_axis<4><4, 1>
  %pi = axis.product(%fi : !f4)
  %aj = distributed.LogicalMeshAxes 4 : !a4
  %fj = axis.factor %aj : !distributed.logical_mesh_axis<4><4, 1>
  %pj = axis.product(%fj : !f4)
  %ak = distributed.LogicalMeshAxes 4 : !a4
  %fk = axis.factor %ak : !distributed.logical_mesh_axis<4><4, 1>
  %pk = axis.product(%fk : !f4)
  %al = distributed.LogicalMeshAxes 4 : !a4
  %fl = axis.factor %al : !distributed.logical_mesh_axis<4><4, 1>
  %pl = axis.product(%fl : !f4)
  %x = distributed.Tensor axes(%fi : !f4, %fj : !f4) : !distributed.tensor<f32>
  %t0 = distributed.GrammarTerm "relayout"(%x) axes(%pi : !axis.factor_group<4>, %pj : !axis.factor_group<4>, %pk : !axis.factor_group<4>, %pl : !axis.factor_group<4>) roles <([i, j])->([k, l]) {i=4, j=4, k=4, l=4}> {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 2, 2>, array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64>, array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 2>], layout = [array<i64: 1, 0>, array<i64>, array<i64>, array<i64>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y0 = distributed.Tensor of %t0 axes(%fk : !f4, %fl : !f4) : !distributed.tensor<f32>
  %t1 = distributed.GrammarTerm "relayout"(%x) axes(%pi : !axis.factor_group<4>, %pj : !axis.factor_group<4>, %pk : !axis.factor_group<4>, %pl : !axis.factor_group<4>) roles <([i, j])->([k, l]) {i=4, j=4, k=4, l=4}> {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 2, 2>, array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 2>], layout = [array<i64>, array<i64: 0, 0>, array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 2>], layout = [array<i64>, array<i64: 1, 0>, array<i64>, array<i64>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y1 = distributed.Tensor of %t1 axes(%fk : !f4, %fl : !f4) : !distributed.tensor<f32>
  return %y0 : !distributed.tensor<f32>
}

// -----

// The same move on mesh digit 0 and on mesh digit 2, of the other physical
// axis, whose links differ: two keys.
// CHECK: remark: atom key: group 0 form 0 payload 32
// CHECK-NEXT: remark: atom key: group 1 form 1 payload 32
// OFF: remark: atom key: group 0
// OFF-NEXT: remark: atom key: group 1
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}
func.func @different_key_axis_swap_skewed(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %ai = distributed.LogicalMeshAxes 4 : !a4
  %fi = axis.factor %ai : !distributed.logical_mesh_axis<4><4, 1>
  %pi = axis.product(%fi : !f4)
  %aj = distributed.LogicalMeshAxes 4 : !a4
  %fj = axis.factor %aj : !distributed.logical_mesh_axis<4><4, 1>
  %pj = axis.product(%fj : !f4)
  %ak = distributed.LogicalMeshAxes 4 : !a4
  %fk = axis.factor %ak : !distributed.logical_mesh_axis<4><4, 1>
  %pk = axis.product(%fk : !f4)
  %al = distributed.LogicalMeshAxes 4 : !a4
  %fl = axis.factor %al : !distributed.logical_mesh_axis<4><4, 1>
  %pl = axis.product(%fl : !f4)
  %x = distributed.Tensor axes(%fi : !f4, %fj : !f4) : !distributed.tensor<f32>
  %t0 = distributed.GrammarTerm "relayout"(%x) axes(%pi : !axis.factor_group<4>, %pj : !axis.factor_group<4>, %pk : !axis.factor_group<4>, %pl : !axis.factor_group<4>) roles <([i, j])->([k, l]) {i=4, j=4, k=4, l=4}> {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 2, 2>, array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64>, array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 2>], layout = [array<i64: 1, 0>, array<i64>, array<i64>, array<i64>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y0 = distributed.Tensor of %t0 axes(%fk : !f4, %fl : !f4) : !distributed.tensor<f32>
  %t1 = distributed.GrammarTerm "relayout"(%x) axes(%pi : !axis.factor_group<4>, %pj : !axis.factor_group<4>, %pk : !axis.factor_group<4>, %pl : !axis.factor_group<4>) roles <([i, j])->([k, l]) {i=4, j=4, k=4, l=4}> {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 2, 2>, array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 2>], layout = [array<i64>, array<i64>, array<i64: 0, 0>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 2>], layout = [array<i64>, array<i64>, array<i64: 1, 0>, array<i64>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y1 = distributed.Tensor of %t1 axes(%fk : !f4, %fl : !f4) : !distributed.tensor<f32>
  return %y0 : !distributed.tensor<f32>
}

// -----

// The same move across the two axes of a mesh with uniform links: one key.
// CHECK: remark: atom key: group 0 form 0 payload 32
// CHECK-NEXT: remark: atom key: group 0 form 0 payload 32
// OFF: remark: atom key: group 0
// OFF-NEXT: remark: atom key: group 1
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>]
func.func @same_key_axis_swap_uniform(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %ai = distributed.LogicalMeshAxes 4 : !a4
  %fi = axis.factor %ai : !distributed.logical_mesh_axis<4><4, 1>
  %pi = axis.product(%fi : !f4)
  %aj = distributed.LogicalMeshAxes 4 : !a4
  %fj = axis.factor %aj : !distributed.logical_mesh_axis<4><4, 1>
  %pj = axis.product(%fj : !f4)
  %ak = distributed.LogicalMeshAxes 4 : !a4
  %fk = axis.factor %ak : !distributed.logical_mesh_axis<4><4, 1>
  %pk = axis.product(%fk : !f4)
  %al = distributed.LogicalMeshAxes 4 : !a4
  %fl = axis.factor %al : !distributed.logical_mesh_axis<4><4, 1>
  %pl = axis.product(%fl : !f4)
  %x = distributed.Tensor axes(%fi : !f4, %fj : !f4) : !distributed.tensor<f32>
  %t0 = distributed.GrammarTerm "relayout"(%x) axes(%pi : !axis.factor_group<4>, %pj : !axis.factor_group<4>, %pk : !axis.factor_group<4>, %pl : !axis.factor_group<4>) roles <([i, j])->([k, l]) {i=4, j=4, k=4, l=4}> {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 2, 2>, array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64>, array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 2>], layout = [array<i64: 1, 0>, array<i64>, array<i64>, array<i64>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y0 = distributed.Tensor of %t0 axes(%fk : !f4, %fl : !f4) : !distributed.tensor<f32>
  %t1 = distributed.GrammarTerm "relayout"(%x) axes(%pi : !axis.factor_group<4>, %pj : !axis.factor_group<4>, %pk : !axis.factor_group<4>, %pl : !axis.factor_group<4>) roles <([i, j])->([k, l]) {i=4, j=4, k=4, l=4}> {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 2, 2>, array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 2>], layout = [array<i64>, array<i64>, array<i64: 0, 0>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 2>], layout = [array<i64>, array<i64>, array<i64: 1, 0>, array<i64>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y1 = distributed.Tensor of %t1 axes(%fk : !f4, %fl : !f4) : !distributed.tensor<f32>
  return %y0 : !distributed.tensor<f32>
}

// -----

// The same move, then the same move with mesh digit 2 also slicing a digit
// its input keeps local: a slice moves no data, but it shrinks what the move
// carries, so the two keep apart.
// CHECK: remark: atom key: group 0 form 0 payload 32
// CHECK-NEXT: remark: atom key: group 1 form 1 payload 32
// OFF: remark: atom key: group 0
// OFF-NEXT: remark: atom key: group 1

!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}
func.func @different_key_relayout_slice(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %ai = distributed.LogicalMeshAxes 4 : !a4
  %fi = axis.factor %ai : !distributed.logical_mesh_axis<4><4, 1>
  %pi = axis.product(%fi : !f4)
  %aj = distributed.LogicalMeshAxes 4 : !a4
  %fj = axis.factor %aj : !distributed.logical_mesh_axis<4><4, 1>
  %pj = axis.product(%fj : !f4)
  %ak = distributed.LogicalMeshAxes 4 : !a4
  %fk = axis.factor %ak : !distributed.logical_mesh_axis<4><4, 1>
  %pk = axis.product(%fk : !f4)
  %al = distributed.LogicalMeshAxes 4 : !a4
  %fl = axis.factor %al : !distributed.logical_mesh_axis<4><4, 1>
  %pl = axis.product(%fl : !f4)
  %x = distributed.Tensor axes(%fi : !f4, %fj : !f4) : !distributed.tensor<f32>
  %t0 = distributed.GrammarTerm "relayout"(%x) axes(%pi : !axis.factor_group<4>, %pj : !axis.factor_group<4>, %pk : !axis.factor_group<4>, %pl : !axis.factor_group<4>) roles <([i, j])->([k, l]) {i=4, j=4, k=4, l=4}> {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 2, 2>, array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64>, array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 2>], layout = [array<i64: 1, 0>, array<i64>, array<i64>, array<i64>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y0 = distributed.Tensor of %t0 axes(%fk : !f4, %fl : !f4) : !distributed.tensor<f32>
  %t1 = distributed.GrammarTerm "relayout"(%x) axes(%pi : !axis.factor_group<4>, %pj : !axis.factor_group<4>, %pk : !axis.factor_group<4>, %pl : !axis.factor_group<4>) roles <([i, j])->([k, l]) {i=4, j=4, k=4, l=4}> {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 2, 2>, array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64>, array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 2>], layout = [array<i64: 1, 0>, array<i64>, array<i64: 0, 1>, array<i64>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y1 = distributed.Tensor of %t1 axes(%fk : !f4, %fl : !f4) : !distributed.tensor<f32>
  return %y0 : !distributed.tensor<f32>
}

// -----

// A stencil, whose axes communicate, holding its data's major digit on mesh
// digit 0, then the middle digit on the same mesh digit, then the major
// digit on mesh digit 2 (the other axis, other links), then on mesh digit 1
// (the same axis): the role digit and the link class are kept, the mesh
// digit within its axis is not.
// CHECK: remark: atom key: group 0
// CHECK-NEXT: remark: atom key: group 1
// CHECK-NEXT: remark: atom key: group 2
// CHECK-NEXT: remark: atom key: group 0
// OFF: remark: atom key: group 0
// OFF-NEXT: remark: atom key: group 1
// OFF-NEXT: remark: atom key: group 2
// OFF-NEXT: remark: atom key: group 3
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
!a3 = !distributed.logical_mesh_axis<3>
!f3 = !axis.axis_factor<!a3, 3, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}
func.func @different_key_role_digit(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %k = distributed.LogicalMeshAxes 3 : !a3
  %fk = axis.factor %k : !distributed.logical_mesh_axis<3><3, 1>
  %pk = axis.product(%fk : !f3)
  %x = distributed.Tensor axes(%f : !f16) : !distributed.tensor<f32>
  %kernel = distributed.Tensor axes(%fk : !f3) : !distributed.tensor<f32>
  %t0 = distributed.GrammarTerm "stencil"(%x, %kernel) axes(%p : !axis.factor_group<16>, %pk : !axis.factor_group<3>) roles <([i], [j])->([i]) {i=16, j=3}> params {radius = 1, steps = 1} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 2, 2>, array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2, 4>], layout = [array<i64: 0, 0>, array<i64>, array<i64>, array<i64>]},
                {dims = [array<i64: 3>], layout = [array<i64>, array<i64>, array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2, 4>], layout = [array<i64: 0, 0>, array<i64>, array<i64>, array<i64>]}]}}
      : (!distributed.tensor<f32>, !distributed.tensor<f32>) -> !distributed.term_output
  %y0 = distributed.Tensor of %t0 axes(%f : !f16) : !distributed.tensor<f32>
  %t1 = distributed.GrammarTerm "stencil"(%x, %kernel) axes(%p : !axis.factor_group<16>, %pk : !axis.factor_group<3>) roles <([i], [j])->([i]) {i=16, j=3}> params {radius = 1, steps = 1} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 2, 2>, array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2, 4>], layout = [array<i64: 0, 1>, array<i64>, array<i64>, array<i64>]},
                {dims = [array<i64: 3>], layout = [array<i64>, array<i64>, array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2, 4>], layout = [array<i64: 0, 1>, array<i64>, array<i64>, array<i64>]}]}}
      : (!distributed.tensor<f32>, !distributed.tensor<f32>) -> !distributed.term_output
  %y1 = distributed.Tensor of %t1 axes(%f : !f16) : !distributed.tensor<f32>
  %t2 = distributed.GrammarTerm "stencil"(%x, %kernel) axes(%p : !axis.factor_group<16>, %pk : !axis.factor_group<3>) roles <([i], [j])->([i]) {i=16, j=3}> params {radius = 1, steps = 1} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 2, 2>, array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2, 4>], layout = [array<i64>, array<i64>, array<i64: 0, 0>, array<i64>]},
                {dims = [array<i64: 3>], layout = [array<i64>, array<i64>, array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2, 4>], layout = [array<i64>, array<i64>, array<i64: 0, 0>, array<i64>]}]}}
      : (!distributed.tensor<f32>, !distributed.tensor<f32>) -> !distributed.term_output
  %y2 = distributed.Tensor of %t2 axes(%f : !f16) : !distributed.tensor<f32>
  %t3 = distributed.GrammarTerm "stencil"(%x, %kernel) axes(%p : !axis.factor_group<16>, %pk : !axis.factor_group<3>) roles <([i], [j])->([i]) {i=16, j=3}> params {radius = 1, steps = 1} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 2, 2>, array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2, 4>], layout = [array<i64>, array<i64: 0, 0>, array<i64>, array<i64>]},
                {dims = [array<i64: 3>], layout = [array<i64>, array<i64>, array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2, 4>], layout = [array<i64>, array<i64: 0, 0>, array<i64>, array<i64>]}]}}
      : (!distributed.tensor<f32>, !distributed.tensor<f32>) -> !distributed.term_output
  %y3 = distributed.Tensor of %t3 axes(%f : !f16) : !distributed.tensor<f32>
  return %y0 : !distributed.tensor<f32>
}

// -----

// A stencil on uniform links holding two communicating digits, first on two
// digits of one physical axis, then on one digit of each axis: one axis
// gathers both in one step, two axes take two, so the keys keep apart.
// CHECK: remark: atom key: group 0
// CHECK-NEXT: remark: atom key: group 1
// OFF: remark: atom key: group 0
// OFF-NEXT: remark: atom key: group 1

!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
!a3 = !distributed.logical_mesh_axis<3>
!f3 = !axis.axis_factor<!a3, 3, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>]
func.func @different_key_communicating_axes(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %k = distributed.LogicalMeshAxes 3 : !a3
  %fk = axis.factor %k : !distributed.logical_mesh_axis<3><3, 1>
  %pk = axis.product(%fk : !f3)
  %x = distributed.Tensor axes(%f : !f16) : !distributed.tensor<f32>
  %kernel = distributed.Tensor axes(%fk : !f3) : !distributed.tensor<f32>
  %t0 = distributed.GrammarTerm "stencil"(%x, %kernel) axes(%p : !axis.factor_group<16>, %pk : !axis.factor_group<3>) roles <([i], [j])->([i]) {i=16, j=3}> params {radius = 1, steps = 1} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 2, 2>, array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2, 4>], layout = [array<i64: 0, 0>, array<i64: 0, 1>, array<i64>, array<i64>]},
                {dims = [array<i64: 3>], layout = [array<i64>, array<i64>, array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2, 4>], layout = [array<i64: 0, 0>, array<i64: 0, 1>, array<i64>, array<i64>]}]}}
      : (!distributed.tensor<f32>, !distributed.tensor<f32>) -> !distributed.term_output
  %y0 = distributed.Tensor of %t0 axes(%f : !f16) : !distributed.tensor<f32>
  %t1 = distributed.GrammarTerm "stencil"(%x, %kernel) axes(%p : !axis.factor_group<16>, %pk : !axis.factor_group<3>) roles <([i], [j])->([i]) {i=16, j=3}> params {radius = 1, steps = 1} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 2, 2>, array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2, 4>], layout = [array<i64: 0, 0>, array<i64>, array<i64: 0, 1>, array<i64>]},
                {dims = [array<i64: 3>], layout = [array<i64>, array<i64>, array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2, 4>], layout = [array<i64: 0, 0>, array<i64>, array<i64: 0, 1>, array<i64>]}]}}
      : (!distributed.tensor<f32>, !distributed.tensor<f32>) -> !distributed.term_output
  %y1 = distributed.Tensor of %t1 axes(%f : !f16) : !distributed.tensor<f32>
  return %y0 : !distributed.tensor<f32>
}

// -----

// A local dft with its input in the natural local order, then transposed:
// the transposed order costs transposes, so the keys keep apart.
// CHECK: remark: atom key: group 0
// CHECK-NEXT: remark: atom key: group 1
// OFF: remark: atom key: group 0
// OFF-NEXT: remark: atom key: group 1

!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>]
func.func @different_key_local_order(%arg: !distributed.tensor<complex<f32>>) -> !distributed.tensor<complex<f32>> {
  %ai = distributed.LogicalMeshAxes 8 : !a8
  %fi = axis.factor %ai : !distributed.logical_mesh_axis<8><8, 1>
  %pi = axis.product(%fi : !f8)
  %aj = distributed.LogicalMeshAxes 8 : !a8
  %fj = axis.factor %aj : !distributed.logical_mesh_axis<8><8, 1>
  %pj = axis.product(%fj : !f8)
  %ak = distributed.LogicalMeshAxes 8 : !a8
  %fk = axis.factor %ak : !distributed.logical_mesh_axis<8><8, 1>
  %pk = axis.product(%fk : !f8)
  %x = distributed.Tensor axes(%fi : !f8, %fj : !f8) : !distributed.tensor<complex<f32>>
  %t0 = distributed.GrammarTerm "dft"(%x) axes(%pi : !axis.factor_group<8>, %pj : !axis.factor_group<8>, %pk : !axis.factor_group<8>) roles <([i, j])->([i, k]) {i=8, j=8, k=8}> {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 2, 2>, array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 8>, array<i64: 8>], layout = [array<i64>, array<i64>, array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 8>, array<i64: 8>], layout = [array<i64>, array<i64>, array<i64>, array<i64>]}]}}
      : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
  %y0 = distributed.Tensor of %t0 axes(%fi : !f8, %fk : !f8) : !distributed.tensor<complex<f32>>
  %t1 = distributed.GrammarTerm "dft"(%x) axes(%pi : !axis.factor_group<8>, %pj : !axis.factor_group<8>, %pk : !axis.factor_group<8>) roles <([i, j])->([i, k]) {i=8, j=8, k=8}> {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 2, 2>, array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 8>, array<i64: 8>], layout = [array<i64>, array<i64>, array<i64>, array<i64>], local = [array<i64: 1, 0>, array<i64: 0, 0>]}],
      outputs = [{dims = [array<i64: 8>, array<i64: 8>], layout = [array<i64>, array<i64>, array<i64>, array<i64>]}]}}
      : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
  %y1 = distributed.Tensor of %t1 axes(%fi : !f8, %fk : !f8) : !distributed.tensor<complex<f32>>
  return %y0 : !distributed.tensor<complex<f32>>
}
