// RUN: enzymexlamlir-opt --verify-each --split-input-file --distributed-lower-grammar-term=print-parts %s -o /dev/null 2>&1 | FileCheck %s

// print-parts prints the sort family's parts, read off its lowering
// (sort_lowering.mlir checks the lowering itself). A sort's base case is a
// local stablehlo.sort along the ordered digits gathered last; flip dimensions
// reverse the rows of odd flip parity. A srt_swap compares each element with
// its partner across its digit of 2: by a reverse when the digit is local, and
// by an all-gather over the pair of devices when a mesh digit holds it.

// A sort of a local tile is one sort, with no reshape or transpose around it.
// CHECK-NOT: part stablehlo.reshape
// CHECK: part stablehlo.sort (tensor<8xf32>) -> (tensor<8xf32>) {dimension = 0 : i64, is_stable = false}
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @sort_local(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a8
  %f = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %p = axis.product(%f : !f8)
  %x = distributed.Tensor axes(%f : !f8) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "sort"(%x) axes(%p : !axis.factor_group<8>) roles <([i])->([i]) {i=8}> {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 8>], layout = [array<i64>]}],
      outputs = [{dims = [array<i64: 8>], layout = [array<i64>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f8) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A sort with one flip dimension, held by the mesh digit, and a batch of 4:
// the ordered digits go last, and the parity of the held flip digit, read
// off the device coordinate (a scalar broadcast, no iota), selects the
// reversed rows.
// CHECK: part stablehlo.transpose (tensor<8x4xf32>) -> (tensor<4x8xf32>) {permutation = array<i64: 1, 0>}
// CHECK-NEXT: part stablehlo.sort (tensor<4x8xf32>) -> (tensor<4x8xf32>) {dimension = 1 : i64, is_stable = false}
// CHECK-NOT: stablehlo.iota
// CHECK: part stablehlo.broadcast_in_dim (tensor<i64>) -> (tensor<4x8xi64>)
// CHECK: part stablehlo.compare (tensor<4x8xi64>, tensor<4x8xi64>) -> (tensor<4x8xi1>)
// CHECK-NEXT: part stablehlo.reverse (tensor<4x8xf32>) -> (tensor<4x8xf32>) {dimensions = array<i64: 1>}
// CHECK-NEXT: part stablehlo.select (tensor<4x8xi1>, tensor<4x8xf32>, tensor<4x8xf32>) -> (tensor<4x8xf32>)
// CHECK-NEXT: part stablehlo.transpose (tensor<4x8xf32>) -> (tensor<8x4xf32>)
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
!a2 = !distributed.logical_mesh_axis<2>
!f2 = !axis.axis_factor<!a2, 2, 1>
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @sort_flip_held_batch_local(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a8
  %f = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %p = axis.product(%f : !f8)
  %b = distributed.LogicalMeshAxes 2 : !a2
  %fb = axis.factor %b : !distributed.logical_mesh_axis<2><2, 1>
  %pb = axis.product(%fb : !f2)
  %c = distributed.LogicalMeshAxes 4 : !a4
  %fc = axis.factor %c : !distributed.logical_mesh_axis<4><4, 1>
  %pc = axis.product(%fc : !f4)
  %x = distributed.Tensor axes(%f : !f8, %fb : !f2, %fc : !f4) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "sort"(%x) axes(%p : !axis.factor_group<8>, %pb : !axis.factor_group<2>, %pc : !axis.factor_group<4>) roles <([i, j, k])->([i, j, k]) {i=8, j=2, k=4}> params {flip_dimensions = 1} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 8>, array<i64: 2>, array<i64: 4>], layout = [array<i64: 1, 0>]}],
      outputs = [{dims = [array<i64: 8>, array<i64: 2>, array<i64: 4>], layout = [array<i64: 1, 0>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f8, %fb : !f2, %fc : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A srt_swap with its digit local: the partner is the tile reversed along
// the digit, and the position along it (an iota) selects minimum or maximum.
// No collective.
// CHECK-NOT: part collective
// CHECK: part stablehlo.reverse (tensor<2x2xf32>) -> (tensor<2x2xf32>) {dimensions = array<i64: 0>}
// CHECK-NEXT: part stablehlo.minimum (tensor<2x2xf32>, tensor<2x2xf32>) -> (tensor<2x2xf32>)
// CHECK-NEXT: part stablehlo.maximum (tensor<2x2xf32>, tensor<2x2xf32>) -> (tensor<2x2xf32>)
// CHECK: part stablehlo.iota () -> (tensor<2x2xi64>) {iota_dimension = 0 : i64}
// CHECK: part stablehlo.select (tensor<2x2xi1>, tensor<2x2xf32>, tensor<2x2xf32>) -> (tensor<2x2xf32>)
!a2 = !distributed.logical_mesh_axis<2>
!f2 = !axis.axis_factor<!a2, 2, 1>
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @swap_local(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 2 : !a2
  %f = axis.factor %a : !distributed.logical_mesh_axis<2><2, 1>
  %p = axis.product(%f : !f2)
  %c = distributed.LogicalMeshAxes 4 : !a4
  %fc = axis.factor %c : !distributed.logical_mesh_axis<4><4, 1>
  %pc = axis.product(%fc : !f4)
  %x = distributed.Tensor axes(%f : !f2, %fc : !f4) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "srt_swap"(%x) axes(%p : !axis.factor_group<2>, %pc : !axis.factor_group<4>) roles <([i, j])->([i, j]) {i=2, j=4}> {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 2>, array<i64: 2, 2>], layout = [array<i64: 1, 0>]}],
      outputs = [{dims = [array<i64: 2>, array<i64: 2, 2>], layout = [array<i64: 1, 0>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f2, %fc : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A descending srt_swap with its digit held: an all-gather of the 16-byte
// tile over the mesh digit's pair, two slices of the gathered halves, and a
// select on the device's coordinate, the minimum kept where it is odd.
// CHECK: part collective, element bytes 4
// CHECK-NEXT: mesh0.0: extent 2 stride 1 in tile(out2.0) out replicate => all-gather
// CHECK: payload bytes: 16
// CHECK: part stablehlo.slice (tensor<1x4x2xf32>) -> (tensor<1x4x1xf32>)
// CHECK: part stablehlo.slice (tensor<1x4x2xf32>) -> (tensor<1x4x1xf32>)
// CHECK: part stablehlo.minimum (tensor<1x4xf32>, tensor<1x4xf32>) -> (tensor<1x4xf32>)
// CHECK-NEXT: part stablehlo.maximum (tensor<1x4xf32>, tensor<1x4xf32>) -> (tensor<1x4xf32>)
// CHECK-NOT: stablehlo.iota
// CHECK: part stablehlo.constant () -> (tensor<1x4xi64>) {value = dense<1> : tensor<1x4xi64>}
// CHECK-NEXT: part stablehlo.compare
// CHECK-NEXT: part stablehlo.select (tensor<1x4xi1>, tensor<1x4xf32>, tensor<1x4xf32>) -> (tensor<1x4xf32>)
// CHECK-NOT: part
!a2 = !distributed.logical_mesh_axis<2>
!f2 = !axis.axis_factor<!a2, 2, 1>
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @swap_held(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 2 : !a2
  %f = axis.factor %a : !distributed.logical_mesh_axis<2><2, 1>
  %p = axis.product(%f : !f2)
  %c = distributed.LogicalMeshAxes 4 : !a4
  %fc = axis.factor %c : !distributed.logical_mesh_axis<4><4, 1>
  %pc = axis.product(%fc : !f4)
  %x = distributed.Tensor axes(%f : !f2, %fc : !f4) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "srt_swap"(%x) axes(%p : !axis.factor_group<2>, %pc : !axis.factor_group<4>) roles <([i, j])->([i, j]) {i=2, j=4}> params {descending = true} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 2>, array<i64: 4>], layout = [array<i64: 0, 0>]}],
      outputs = [{dims = [array<i64: 2>, array<i64: 4>], layout = [array<i64: 0, 0>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f2, %fc : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
