// RUN: enzymexlamlir-opt --split-input-file --mlir-print-op-on-diagnostic=false --distributed-print-atom-keys %s -o /dev/null 2>&1 | grep 'remark: atom key' | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --mlir-print-op-on-diagnostic=false --distributed-print-atom-keys=reductions=off %s -o /dev/null 2>&1 | grep 'remark: atom key' | FileCheck %s --check-prefix=OFF
// RUN: enzymexlamlir-opt --split-input-file --mlir-print-op-on-diagnostic=false --distributed-print-atom-keys=check=true %s -o /dev/null 2>&1 | grep -E 'remark: atom (key: group [0-9]+:|ledger)' | FileCheck %s --check-prefix=CHECKED

// distributed-print-atom-keys groups the terms carrying a test-harness
// assignment by their canonical atom keys (AtomKeys.h). Each case lists
// assignments of one term and says which share a key; OFF keys them
// positionally, so the groups it splits are the ones the reductions merge.
// The 16-device meshes have two physical axes of two extent-2 digits each.
// CHECKED prices every term through an AtomLedger in check mode, which fails
// unless each merged assignment prices as its own positional key does.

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
// CHECKED: remark: atom key: group 0: 5 assignments, one price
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
// CHECKED: remark: atom key: group 0: 2 assignments, one price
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

// On one switch axis of three mesh digits, a relayout in which mesh digit P
// holds tensor digit a and Q holds b on the input and neither holds anything
// on the output, while S holds c on the input and a on the output; then the
// same with P and Q exchanged: one key. An order starting at P and one
// starting at Q have equal records until S's, which names a, shows the first
// is least.
// CHECK: remark: atom key: group 0 form 0 payload 8
// CHECK-NEXT: remark: atom key: group 0 form 0 payload 8
// OFF: remark: atom key: group 0
// OFF-NEXT: remark: atom key: group 1
// CHECKED: remark: atom key: group 0: 2 assignments, one price
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<8, 1>]
func.func @same_key_tied_first_records(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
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
      mesh = @physical_mesh, digits = [array<i64: 0, 4, 2>, array<i64: 0, 2, 2>, array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 1, 0>, array<i64: 0, 1>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 2>], layout = [array<i64>, array<i64>, array<i64: 0, 0>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y0 = distributed.Tensor of %t0 axes(%fk : !f4, %fl : !f4) : !distributed.tensor<f32>
  %t1 = distributed.GrammarTerm "relayout"(%x) axes(%pi : !axis.factor_group<4>, %pj : !axis.factor_group<4>, %pk : !axis.factor_group<4>, %pl : !axis.factor_group<4>) roles <([i, j])->([k, l]) {i=4, j=4, k=4, l=4}> {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 4, 2>, array<i64: 0, 2, 2>, array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 2>], layout = [array<i64: 1, 0>, array<i64: 0, 0>, array<i64: 0, 1>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 2>], layout = [array<i64>, array<i64>, array<i64: 0, 0>]}]}}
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
// CHECKED: remark: atom key: group 0: 2 assignments, one price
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

// On an 8-device mesh of three axes, one digit each: two gathers over the two
// slow axes, with the fast axis's mesh digit holding the same digit on both
// sides, then holding nothing on both sides. Only an empty mesh digit can
// carry a slower axis's gather after a swap, so the second prices below the
// first's form re-priced at its payload, and the two keep apart.
// CHECK: remark: atom key: group 0 form 0 payload 1048576
// CHECK-NEXT: remark: atom key: group 1 form 1 payload 2097152
// OFF: remark: atom key: group 0
// OFF-NEXT: remark: atom key: group 1
// CHECKED: remark: atom ledger: term misses 0 relayout form misses 2 relayout size misses 0 hits 0 checks 2

!a = !distributed.logical_mesh_axis<1024>
!f = !axis.axis_factor<!a, 1024, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 1.0e10, 1.0e11], axis_latencies = [1.0e-6, 1.0e-6, 1.0e-6]}
func.func @different_key_relayout_free_empty(%arg: !distributed.tensor<complex<f32>>) -> !distributed.tensor<complex<f32>> {
  %ai = distributed.LogicalMeshAxes 1024 : !a
  %fi = axis.factor %ai : !distributed.logical_mesh_axis<1024><1024, 1>
  %pi = axis.product(%fi : !f)
  %aj = distributed.LogicalMeshAxes 1024 : !a
  %fj = axis.factor %aj : !distributed.logical_mesh_axis<1024><1024, 1>
  %pj = axis.product(%fj : !f)
  %ak = distributed.LogicalMeshAxes 1024 : !a
  %fk = axis.factor %ak : !distributed.logical_mesh_axis<1024><1024, 1>
  %pk = axis.product(%fk : !f)
  %al = distributed.LogicalMeshAxes 1024 : !a
  %fl = axis.factor %al : !distributed.logical_mesh_axis<1024><1024, 1>
  %pl = axis.product(%fl : !f)
  %x = distributed.Tensor axes(%fi : !f, %fj : !f) : !distributed.tensor<complex<f32>>
  %t0 = distributed.GrammarTerm "relayout"(%x) axes(%pi : !axis.factor_group<1024>, %pj : !axis.factor_group<1024>, %pk : !axis.factor_group<1024>, %pl : !axis.factor_group<1024>) roles <([i, j])->([k, l]) {i=1024, j=1024, k=1024, l=1024}> {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>, array<i64: 2, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2, 256>, array<i64: 2, 2, 256>], layout = [array<i64: 0, 0>, array<i64: 0, 1>, array<i64: 1, 0>]}],
      outputs = [{dims = [array<i64: 2, 2, 256>, array<i64: 2, 2, 256>], layout = [array<i64>, array<i64>, array<i64: 1, 0>]}]}}
      : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
  %y0 = distributed.Tensor of %t0 axes(%fk : !f, %fl : !f) : !distributed.tensor<complex<f32>>
  %t1 = distributed.GrammarTerm "relayout"(%x) axes(%pi : !axis.factor_group<1024>, %pj : !axis.factor_group<1024>, %pk : !axis.factor_group<1024>, %pl : !axis.factor_group<1024>) roles <([i, j])->([k, l]) {i=1024, j=1024, k=1024, l=1024}> {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>, array<i64: 2, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2, 256>, array<i64: 2, 2, 256>], layout = [array<i64: 0, 0>, array<i64: 0, 1>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2, 256>, array<i64: 2, 2, 256>], layout = [array<i64>, array<i64>, array<i64>]}]}}
      : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
  %y1 = distributed.Tensor of %t1 axes(%fk : !f, %fl : !f) : !distributed.tensor<complex<f32>>
  return %y0 : !distributed.tensor<complex<f32>>
}

// -----

// As above with three slow gathers on a 16-device mesh of four axes, one digit
// each, whose fast axis is only 1.5 times faster: the earlier gathers grow the
// payload, so carrying the last on the fast axis already pays.
// CHECK: remark: atom key: group 0 form 0
// CHECK-NEXT: remark: atom key: group 1 form 1
// OFF: remark: atom key: group 0
// OFF-NEXT: remark: atom key: group 1
// CHECKED: remark: atom ledger: term misses 0 relayout form misses 2 relayout size misses 0 hits 0 checks 2

!a = !distributed.logical_mesh_axis<1024>
!f = !axis.axis_factor<!a, 1024, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 8>, !distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 1.0e10, 1.0e10, 1.5e10], axis_latencies = [1.0e-6, 1.0e-6, 1.0e-6, 1.0e-6]}
func.func @different_key_relayout_free_empty_small_gap(%arg: !distributed.tensor<complex<f32>>) -> !distributed.tensor<complex<f32>> {
  %ai = distributed.LogicalMeshAxes 1024 : !a
  %fi = axis.factor %ai : !distributed.logical_mesh_axis<1024><1024, 1>
  %pi = axis.product(%fi : !f)
  %aj = distributed.LogicalMeshAxes 1024 : !a
  %fj = axis.factor %aj : !distributed.logical_mesh_axis<1024><1024, 1>
  %pj = axis.product(%fj : !f)
  %ak = distributed.LogicalMeshAxes 1024 : !a
  %fk = axis.factor %ak : !distributed.logical_mesh_axis<1024><1024, 1>
  %pk = axis.product(%fk : !f)
  %al = distributed.LogicalMeshAxes 1024 : !a
  %fl = axis.factor %al : !distributed.logical_mesh_axis<1024><1024, 1>
  %pl = axis.product(%fl : !f)
  %x = distributed.Tensor axes(%fi : !f, %fj : !f) : !distributed.tensor<complex<f32>>
  %t0 = distributed.GrammarTerm "relayout"(%x) axes(%pi : !axis.factor_group<1024>, %pj : !axis.factor_group<1024>, %pk : !axis.factor_group<1024>, %pl : !axis.factor_group<1024>) roles <([i, j])->([k, l]) {i=1024, j=1024, k=1024, l=1024}> {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>, array<i64: 2, 1, 2>, array<i64: 3, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2, 256>, array<i64: 2, 2, 256>], layout = [array<i64: 0, 0>, array<i64: 0, 1>, array<i64: 1, 0>, array<i64: 1, 1>]}],
      outputs = [{dims = [array<i64: 2, 2, 256>, array<i64: 2, 2, 256>], layout = [array<i64>, array<i64>, array<i64>, array<i64: 1, 1>]}]}}
      : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
  %y0 = distributed.Tensor of %t0 axes(%fk : !f, %fl : !f) : !distributed.tensor<complex<f32>>
  %t1 = distributed.GrammarTerm "relayout"(%x) axes(%pi : !axis.factor_group<1024>, %pj : !axis.factor_group<1024>, %pk : !axis.factor_group<1024>, %pl : !axis.factor_group<1024>) roles <([i, j])->([k, l]) {i=1024, j=1024, k=1024, l=1024}> {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>, array<i64: 2, 1, 2>, array<i64: 3, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2, 256>, array<i64: 2, 2, 256>], layout = [array<i64: 0, 0>, array<i64: 0, 1>, array<i64: 1, 0>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2, 256>, array<i64: 2, 2, 256>], layout = [array<i64>, array<i64>, array<i64>, array<i64>]}]}}
      : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
  %y1 = distributed.Tensor of %t1 axes(%fk : !f, %fl : !f) : !distributed.tensor<complex<f32>>
  return %y0 : !distributed.tensor<complex<f32>>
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
// CHECKED: remark: atom key: group 0: 2 assignments, one price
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

// -----

// The same move on a 4x4 and on an 8x4 tensor: one form at two payloads.
// Under check the second is a size miss, priced from the first's form with
// no form built, and agrees with its own form; the first's kept form is
// checked against the form it was kept from.
// CHECK: remark: atom key: group 0 form 0 payload 32
// CHECK-NEXT: remark: atom key: group 1 form 0 payload 64
// OFF: remark: atom key: group 0
// OFF-NEXT: remark: atom key: group 1
// CHECKED: remark: atom ledger: term misses 0 relayout form misses 1 relayout size misses 1 hits 0 checks 2

!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>]
func.func @payload_parameter(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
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
  %bi = distributed.LogicalMeshAxes 8 : !a8
  %gi = axis.factor %bi : !distributed.logical_mesh_axis<8><8, 1>
  %qi = axis.product(%gi : !f8)
  %bk = distributed.LogicalMeshAxes 8 : !a8
  %gk = axis.factor %bk : !distributed.logical_mesh_axis<8><8, 1>
  %qk = axis.product(%gk : !f8)
  %bl = distributed.LogicalMeshAxes 4 : !a4
  %gl = axis.factor %bl : !distributed.logical_mesh_axis<4><4, 1>
  %ql = axis.product(%gl : !f4)
  %bj = distributed.LogicalMeshAxes 4 : !a4
  %gj = axis.factor %bj : !distributed.logical_mesh_axis<4><4, 1>
  %qj = axis.product(%gj : !f4)
  %x = distributed.Tensor axes(%fi : !f4, %fj : !f4) : !distributed.tensor<f32>
  %t0 = distributed.GrammarTerm "relayout"(%x) axes(%pi : !axis.factor_group<4>, %pj : !axis.factor_group<4>, %pk : !axis.factor_group<4>, %pl : !axis.factor_group<4>) roles <([i, j])->([k, l]) {i=4, j=4, k=4, l=4}> {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 2, 2>, array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64>, array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 2>], layout = [array<i64: 1, 0>, array<i64>, array<i64>, array<i64>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y0 = distributed.Tensor of %t0 axes(%fk : !f4, %fl : !f4) : !distributed.tensor<f32>
  %w = distributed.Tensor axes(%gi : !f8, %gj : !f4) : !distributed.tensor<f32>
  %t1 = distributed.GrammarTerm "relayout"(%w) axes(%qi : !axis.factor_group<8>, %qj : !axis.factor_group<4>, %qk : !axis.factor_group<8>, %ql : !axis.factor_group<4>) roles <([i, j])->([k, l]) {i=8, j=4, k=8, l=4}> {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 2, 2>, array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2, 2>, array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64>, array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2, 2>, array<i64: 2, 2>], layout = [array<i64: 1, 0>, array<i64>, array<i64>, array<i64>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y1 = distributed.Tensor of %t1 axes(%gk : !f8, %gl : !f4) : !distributed.tensor<f32>
  return %y0 : !distributed.tensor<f32>
}

// -----

// The same move on a 16x4 tensor, then on a 4x2 one: the second is a size
// miss on the first's form at a payload of 16 bytes, which isn't a multiple
// of the first tensor's other digits (32 elements). The kept form leaves
// those relabelled digits out, so the second prices from it and agrees with
// its own form.
// CHECK: remark: atom key: group 0 form 0 payload 128
// CHECK-NEXT: remark: atom key: group 1 form 0 payload 16
// OFF: remark: atom key: group 0
// OFF-NEXT: remark: atom key: group 1
// CHECKED: remark: atom ledger: term misses 0 relayout form misses 1 relayout size misses 1 hits 0 checks 2

!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
!a2 = !distributed.logical_mesh_axis<2>
!f2 = !axis.axis_factor<!a2, 2, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>]
func.func @payload_parameter_smaller_tile(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %ai = distributed.LogicalMeshAxes 16 : !a16
  %fi = axis.factor %ai : !distributed.logical_mesh_axis<16><16, 1>
  %pi = axis.product(%fi : !f16)
  %aj = distributed.LogicalMeshAxes 4 : !a4
  %fj = axis.factor %aj : !distributed.logical_mesh_axis<4><4, 1>
  %pj = axis.product(%fj : !f4)
  %ak = distributed.LogicalMeshAxes 16 : !a16
  %fk = axis.factor %ak : !distributed.logical_mesh_axis<16><16, 1>
  %pk = axis.product(%fk : !f16)
  %al = distributed.LogicalMeshAxes 4 : !a4
  %fl = axis.factor %al : !distributed.logical_mesh_axis<4><4, 1>
  %pl = axis.product(%fl : !f4)
  %bi = distributed.LogicalMeshAxes 4 : !a4
  %gi = axis.factor %bi : !distributed.logical_mesh_axis<4><4, 1>
  %qi = axis.product(%gi : !f4)
  %bj = distributed.LogicalMeshAxes 2 : !a2
  %gj = axis.factor %bj : !distributed.logical_mesh_axis<2><2, 1>
  %qj = axis.product(%gj : !f2)
  %bk = distributed.LogicalMeshAxes 4 : !a4
  %gk = axis.factor %bk : !distributed.logical_mesh_axis<4><4, 1>
  %qk = axis.product(%gk : !f4)
  %bl = distributed.LogicalMeshAxes 2 : !a2
  %gl = axis.factor %bl : !distributed.logical_mesh_axis<2><2, 1>
  %ql = axis.product(%gl : !f2)
  %x = distributed.Tensor axes(%fi : !f16, %fj : !f4) : !distributed.tensor<f32>
  %t0 = distributed.GrammarTerm "relayout"(%x) axes(%pi : !axis.factor_group<16>, %pj : !axis.factor_group<4>, %pk : !axis.factor_group<16>, %pl : !axis.factor_group<4>) roles <([i, j])->([k, l]) {i=16, j=4, k=16, l=4}> {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 2, 2>, array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2, 2, 2>, array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64>, array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2, 2, 2>, array<i64: 2, 2>], layout = [array<i64: 1, 0>, array<i64>, array<i64>, array<i64>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y0 = distributed.Tensor of %t0 axes(%fk : !f16, %fl : !f4) : !distributed.tensor<f32>
  %w = distributed.Tensor axes(%gi : !f4, %gj : !f2) : !distributed.tensor<f32>
  %t1 = distributed.GrammarTerm "relayout"(%w) axes(%qi : !axis.factor_group<4>, %qj : !axis.factor_group<2>, %qk : !axis.factor_group<4>, %ql : !axis.factor_group<2>) roles <([i, j])->([k, l]) {i=4, j=2, k=4, l=2}> {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 2, 2>, array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 2>], layout = [array<i64: 0, 0>, array<i64>, array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 2>], layout = [array<i64: 1, 0>, array<i64>, array<i64>, array<i64>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y1 = distributed.Tensor of %t1 axes(%gk : !f4, %gl : !f2) : !distributed.tensor<f32>
  return %y0 : !distributed.tensor<f32>
}

// -----

// A srt_swap holding its two flip digits on mesh digits 0 and 3, then on
// mesh digits 1 and 2. Its parity reads both held digits off the device
// coordinate, and the two placements decode alike up to constants: one key,
// one price.
// CHECK: remark: atom key: group 0
// CHECK-NEXT: remark: atom key: group 0
// OFF: remark: atom key: group 0
// OFF-NEXT: remark: atom key: group 1
// CHECKED: remark: atom key: group 0: 2 assignments, one price
// CHECKED-NEXT: remark: atom ledger: term misses 1 relayout form misses 0 relayout size misses 0 hits 1 checks 1
!a2 = !distributed.logical_mesh_axis<2>
!f2 = !axis.axis_factor<!a2, 2, 1>
!a64 = !distributed.logical_mesh_axis<64>
!f64 = !axis.axis_factor<!a64, 64, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_bandwidths = [1.0e10, 2.0e10], axis_latencies = [1.0e-6, 2.0e-6]}
func.func @same_key_swap_flip_holders(%arg: !distributed.tensor<f32>) {
  %ai = distributed.LogicalMeshAxes 2 : !a2
  %fi = axis.factor %ai : !distributed.logical_mesh_axis<2><2, 1>
  %pi = axis.product(%fi : !f2)
  %aj = distributed.LogicalMeshAxes 2 : !a2
  %fj = axis.factor %aj : !distributed.logical_mesh_axis<2><2, 1>
  %pj = axis.product(%fj : !f2)
  %al = distributed.LogicalMeshAxes 2 : !a2
  %fl = axis.factor %al : !distributed.logical_mesh_axis<2><2, 1>
  %pl = axis.product(%fl : !f2)
  %ak = distributed.LogicalMeshAxes 64 : !a64
  %fk = axis.factor %ak : !distributed.logical_mesh_axis<64><64, 1>
  %pk = axis.product(%fk : !f64)
  %x = distributed.Tensor axes(%fi : !f2, %fj : !f2, %fl : !f2, %fk : !f64) : !distributed.tensor<f32>
  %t03 = distributed.GrammarTerm "srt_swap"(%x) axes(%pi : !axis.factor_group<2>, %pj : !axis.factor_group<2>, %pl : !axis.factor_group<2>, %pk : !axis.factor_group<64>) roles <([i, j, k, l])->([i, j, k, l]) {i=2, j=2, k=2, l=64}> params {flip_dimensions = 2 : i64} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 2, 2>, array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2>, array<i64: 2>, array<i64: 2>, array<i64: 64>], layout = [array<i64: 1, 0>, array<i64>, array<i64>, array<i64: 2, 0>]}],
      outputs = [{dims = [array<i64: 2>, array<i64: 2>, array<i64: 2>, array<i64: 64>], layout = [array<i64: 1, 0>, array<i64>, array<i64>, array<i64: 2, 0>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %yt03 = distributed.Tensor of %t03 axes(%fi : !f2, %fj : !f2, %fl : !f2, %fk : !f64) : !distributed.tensor<f32>
  %t12 = distributed.GrammarTerm "srt_swap"(%x) axes(%pi : !axis.factor_group<2>, %pj : !axis.factor_group<2>, %pl : !axis.factor_group<2>, %pk : !axis.factor_group<64>) roles <([i, j, k, l])->([i, j, k, l]) {i=2, j=2, k=2, l=64}> params {flip_dimensions = 2 : i64} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 2, 2>, array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2>, array<i64: 2>, array<i64: 2>, array<i64: 64>], layout = [array<i64>, array<i64: 1, 0>, array<i64: 2, 0>, array<i64>]}],
      outputs = [{dims = [array<i64: 2>, array<i64: 2>, array<i64: 2>, array<i64: 64>], layout = [array<i64>, array<i64: 1, 0>, array<i64: 2, 0>, array<i64>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %yt12 = distributed.Tensor of %t12 axes(%fi : !f2, %fj : !f2, %fl : !f2, %fk : !f64) : !distributed.tensor<f32>
  return
}

// -----

// A stencil communicating over its data's major digit, held on mesh digit 0,
// then on mesh digit 1, the stride-2 and stride-1 digits of a ring: a hop on
// the ring differs by stride, so two keys.
// CHECK: remark: atom key: group 0
// CHECK-NEXT: remark: atom key: group 1
// OFF: remark: atom key: group 0
// OFF-NEXT: remark: atom key: group 1
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
!a3 = !distributed.logical_mesh_axis<3>
!f3 = !axis.axis_factor<!a3, 3, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "switch"]}
func.func @ring_term_one_digit_by_stride(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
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
      inputs = [{dims = [array<i64: 2, 2, 4>], layout = [array<i64>, array<i64: 0, 0>, array<i64>, array<i64>]},
                {dims = [array<i64: 3>], layout = [array<i64>, array<i64>, array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2, 4>], layout = [array<i64>, array<i64: 0, 0>, array<i64>, array<i64>]}]}}
      : (!distributed.tensor<f32>, !distributed.tensor<f32>) -> !distributed.term_output
  %y1 = distributed.Tensor of %t1 axes(%f : !f16) : !distributed.tensor<f32>
  return %y0 : !distributed.tensor<f32>
}

// -----

// The same two stencils on a mesh declaring both axes switches: one key.
// CHECK: remark: atom key: group 0
// CHECK-NEXT: remark: atom key: group 0
// OFF: remark: atom key: group 0
// OFF-NEXT: remark: atom key: group 1
// CHECKED: remark: atom key: group 0: 2 assignments, one price
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
!a3 = !distributed.logical_mesh_axis<3>
!f3 = !axis.axis_factor<!a3, 3, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["switch", "switch"]}
func.func @negative_switch_term_one_digit(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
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
      inputs = [{dims = [array<i64: 2, 2, 4>], layout = [array<i64>, array<i64: 0, 0>, array<i64>, array<i64>]},
                {dims = [array<i64: 3>], layout = [array<i64>, array<i64>, array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2, 4>], layout = [array<i64>, array<i64: 0, 0>, array<i64>, array<i64>]}]}}
      : (!distributed.tensor<f32>, !distributed.tensor<f32>) -> !distributed.term_output
  %y1 = distributed.Tensor of %t1 axes(%f : !f16) : !distributed.tensor<f32>
  return %y0 : !distributed.tensor<f32>
}

// -----

// A relayout moving one digit between dimensions on mesh digit 0, and the
// same on mesh digit 1, the stride-2 and stride-1 digits of a ring: two
// forms, where a switch axis gives one (@same_key_same_axis_swap).
// CHECK: remark: atom key: group 0 form 0 payload 32
// CHECK-NEXT: remark: atom key: group 1 form 1 payload 32
// OFF: remark: atom key: group 0
// OFF-NEXT: remark: atom key: group 1
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "switch"]}
func.func @ring_relayout_by_stride(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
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
