// RUN: enzymexlamlir-opt --verify-each --split-input-file --distributed-lower-grammar-term %s | FileCheck %s

// The per-device lowering of the bitonic sort family. A sort (and a
// merge_bitonic, which lowers alike) is a local stablehlo.sort of its ordered
// digits in the term's direction; rows of odd flip parity take the sorted row
// reversed. A srt_swap keeps the minimum or the maximum of each element and its
// partner across its digit of 2: the partner is the tile reversed along the
// digit when it is local, and the other half of an all-gather over the pair of
// devices when a mesh digit holds it.

// A descending sort with a held flip digit and a local batch: the ordered
// digits go last, the sort compares by GT, and the flip digit's parity, read
// off the device coordinate, selects the reversed rows.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[ARG:.*]]: tensor<8x1x4xf32>)
// CHECK: %[[COORDINATE:.*]] = stablehlo.remainder %{{.*}} : tensor<i64>
// CHECK: %[[TILE:.*]] = stablehlo.reshape %[[ARG]] : (tensor<8x1x4xf32>) -> tensor<8x4xf32>
// CHECK-NEXT: %[[ROWS:.*]] = stablehlo.transpose %[[TILE]], dims = [1, 0]
// CHECK-NEXT: %[[SORTED:.*]] = "stablehlo.sort"(%[[ROWS]]) <{dimension = 1 : i64
// CHECK: stablehlo.compare GT
// CHECK: stablehlo.multiply %[[COORDINATE]]
// CHECK: %[[ODD:.*]] = stablehlo.compare EQ
// CHECK-NEXT: %[[REVERSED:.*]] = stablehlo.reverse %[[SORTED]], dims = [1]
// CHECK-NEXT: %[[FLIPPED:.*]] = stablehlo.select %[[ODD]], %[[REVERSED]], %[[SORTED]]
// CHECK-NEXT: %[[BACK:.*]] = stablehlo.transpose %[[FLIPPED]], dims = [1, 0]
// CHECK-NEXT: %[[RESULT:.*]] = stablehlo.reshape %[[BACK]] : (tensor<8x4xf32>) -> tensor<8x1x4xf32>
// CHECK-NEXT: return %[[RESULT]]
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
!a2 = !distributed.logical_mesh_axis<2>
!f2 = !axis.axis_factor<!a2, 2, 1>
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @lower_sort_descending_flip_held(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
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
  %t = distributed.GrammarTerm "sort"(%x) axes(%p : !axis.factor_group<8>, %pb : !axis.factor_group<2>, %pc : !axis.factor_group<4>) roles <([i, j, k])->([i, j, k]) {i=8, j=2, k=4}> params {descending = true, flip_dimensions = 1} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 8>, array<i64: 2>, array<i64: 4>], layout = [array<i64: 1, 0>]}],
      outputs = [{dims = [array<i64: 8>, array<i64: 2>, array<i64: 4>], layout = [array<i64: 1, 0>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f8, %fb : !f2, %fc : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A srt_swap with its digit local: the partner is the tile reversed along the
// digit, and the digit's position (an iota) selects the minimum where even.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[ARG:.*]]: tensor<2x2xf32>)
// CHECK-NOT: distributed.Collective
// CHECK: %[[PARTNER:.*]] = stablehlo.reverse %[[ARG]], dims = [0]
// CHECK-NEXT: %[[MINIMUM:.*]] = stablehlo.minimum %[[ARG]], %[[PARTNER]]
// CHECK-NEXT: %[[MAXIMUM:.*]] = stablehlo.maximum %[[ARG]], %[[PARTNER]]
// CHECK: stablehlo.iota dim = 0 : tensor<2x2xi64>
// CHECK: %[[ZERO:.*]] = stablehlo.constant dense<0> : tensor<2x2xi64>
// CHECK-NEXT: %[[EVEN:.*]] = stablehlo.compare EQ, %{{.*}}, %[[ZERO]]
// CHECK-NEXT: %[[RESULT:.*]] = stablehlo.select %[[EVEN]], %[[MINIMUM]], %[[MAXIMUM]]
// CHECK-NEXT: return %[[RESULT]]
!a2 = !distributed.logical_mesh_axis<2>
!f2 = !axis.axis_factor<!a2, 2, 1>
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @lower_swap_local(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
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

// A descending srt_swap with its digit held: the pair of devices all-gather
// their halves, each slices both out of the gathered tile, and the device
// coordinate's parity selects the minimum where it is odd.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[ARG:.*]]: tensor<1x4xf32>)
// CHECK: %[[COORDINATE:.*]] = stablehlo.remainder %{{.*}} : tensor<i64>
// CHECK: %[[TOKEN:.*]] = distributed.Collective %[[ARG]] : tensor<1x4xf32> on {{.*}} to tensor<1x4x2xf32>
// CHECK-NEXT: %[[PAIR:.*]] = distributed.Await %[[TOKEN]]
// CHECK-NEXT: %[[LOW:.*]] = stablehlo.slice %[[PAIR]] [0:1, 0:4, 0:1]
// CHECK-NEXT: %[[FIRST:.*]] = stablehlo.reshape %[[LOW]] : (tensor<1x4x1xf32>) -> tensor<1x4xf32>
// CHECK-NEXT: %[[HIGH:.*]] = stablehlo.slice %[[PAIR]] [0:1, 0:4, 1:2]
// CHECK-NEXT: %[[SECOND:.*]] = stablehlo.reshape %[[HIGH]] : (tensor<1x4x1xf32>) -> tensor<1x4xf32>
// CHECK-NEXT: %[[MINIMUM:.*]] = stablehlo.minimum %[[FIRST]], %[[SECOND]]
// CHECK-NEXT: %[[MAXIMUM:.*]] = stablehlo.maximum %[[FIRST]], %[[SECOND]]
// CHECK: stablehlo.multiply %[[COORDINATE]]
// CHECK: %[[ONE:.*]] = stablehlo.constant dense<1> : tensor<1x4xi64>
// CHECK-NEXT: %[[ODD:.*]] = stablehlo.compare EQ, %{{.*}}, %[[ONE]]
// CHECK-NEXT: %[[RESULT:.*]] = stablehlo.select %[[ODD]], %[[MINIMUM]], %[[MAXIMUM]]
// CHECK-NEXT: return %[[RESULT]]
!a2 = !distributed.logical_mesh_axis<2>
!f2 = !axis.axis_factor<!a2, 2, 1>
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @lower_swap_held_descending(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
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
