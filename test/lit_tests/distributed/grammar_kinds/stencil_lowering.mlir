// RUN: enzymexlamlir-opt --verify-each --split-input-file --distributed-lower-grammar-term %s | FileCheck %s

// The per-device lowering of the stencil kind: one convolution with the
// kernel per step, zero padded along local dimensions. A held dimension
// first gathers every block's halo slabs over its mesh digits, picks each
// local block's neighbours' slabs out of them (zero past the tensor's ends),
// and concatenates them around the block; its convolutions are then unpadded
// and consume the halo, which is zeroed past the tensor's ends between steps.

// A local tile of 16, two steps: two padded convolutions with the kernel, no
// collective.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[DATA:.*]]: tensor<16xf32>, %[[KERNEL:.*]]: tensor<3xf32>)
// CHECK-NOT: distributed.Collective
// CHECK: %[[TILE:.*]] = stablehlo.reshape %[[DATA]] : (tensor<16xf32>) -> tensor<1x16x1xf32>
// CHECK-NEXT: %[[FILTER:.*]] = stablehlo.reshape %[[KERNEL]] : (tensor<3xf32>) -> tensor<3x1x1xf32>
// CHECK-NEXT: %[[FIRST:.*]] = stablehlo.convolution(%[[TILE]], %[[FILTER]]) {{.*}}pad = {{\[\[}}1, 1]]
// CHECK-NEXT: %[[SECOND:.*]] = stablehlo.convolution(%[[FIRST]], %[[FILTER]]) {{.*}}pad = {{\[\[}}1, 1]]
// CHECK-NEXT: %[[RESULT:.*]] = stablehlo.reshape %[[SECOND]] : (tensor<1x16x1xf32>) -> tensor<16xf32>
// CHECK-NEXT: return %[[RESULT]]
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
!a3 = !distributed.logical_mesh_axis<3>
!f3 = !axis.axis_factor<!a3, 3, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @lower_stencil_local(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %k = distributed.LogicalMeshAxes 3 : !a3
  %fk = axis.factor %k : !distributed.logical_mesh_axis<3><3, 1>
  %pk = axis.product(%fk : !f3)
  %x = distributed.Tensor axes(%f : !f16) : !distributed.tensor<f32>
  %kernel = distributed.Tensor axes(%fk : !f3) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "stencil"(%x, %kernel) axes(%p : !axis.factor_group<16>, %pk : !axis.factor_group<3>) roles <([i], [j])->([i]) {i=16, j=3}> params {radius = 1, steps = 2} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 16>], layout = [array<i64>]},
                {dims = [array<i64: 3>], layout = [array<i64>]}],
      outputs = [{dims = [array<i64: 16>], layout = [array<i64>]}]}}
      : (!distributed.tensor<f32>, !distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f16) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// The top digit held, two steps of radius 1: each device's 8 is one block
// whose first and last 2 are its slabs. The pair gathers its slabs into the
// table of both blocks, padded by a zero block each side; the device's block
// number b, its coordinate, picks rows b and b + 2 for the halos before and
// after it. Two unpadded convolutions consume the 12 down to 8, the global
// index b * 8 + offset - 1 masking the halo past the ends between them.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[DATA:.*]]: tensor<8xf32>, %[[KERNEL:.*]]: tensor<3xf32>)
// CHECK: %[[COORDINATE:.*]] = stablehlo.remainder %{{.*}} : tensor<i64>
// CHECK: %[[BLOCK:.*]] = stablehlo.reshape %[[DATA]] : (tensor<8xf32>) -> tensor<1x8xf32>
// CHECK-NEXT: %[[HEAD:.*]] = stablehlo.slice %[[BLOCK]] [0:1, 0:2]
// CHECK-NEXT: %[[TAIL:.*]] = stablehlo.slice %[[BLOCK]] [0:1, 6:8]
// CHECK-NEXT: %[[SLABS:.*]] = stablehlo.concatenate %[[HEAD]], %[[TAIL]], dim = 1
// CHECK-NEXT: %[[OWN:.*]] = stablehlo.reshape %[[SLABS]] : (tensor<1x4xf32>) -> tensor<1x4x1xf32>
// CHECK: %[[TOKEN:.*]] = distributed.Collective %[[OWN]] : tensor<1x4x1xf32> on {{.*}} to tensor<2x4x1xf32>
// CHECK-NEXT: %[[EVERY:.*]] = distributed.Await %[[TOKEN]]
// CHECK-NEXT: %[[ZERO:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT: %[[TABLE:.*]] = stablehlo.pad %[[EVERY]], %[[ZERO]], low = [1, 0, 0], high = [1, 0, 0]
// CHECK: stablehlo.multiply %[[COORDINATE]]
// CHECK: %[[NUMBER:.*]] = stablehlo.broadcast_in_dim %{{.*}}, dims = [] : (tensor<i64>) -> tensor<1xi64>
// CHECK-NEXT: %[[TWO:.*]] = stablehlo.constant dense<2> : tensor<1xi64>
// CHECK-NEXT: %[[NEXT:.*]] = stablehlo.add %[[NUMBER]], %[[TWO]]
// CHECK-NEXT: %[[BEFORE_ROW:.*]] = stablehlo.reshape %[[NUMBER]] : (tensor<1xi64>) -> tensor<1x1xi64>
// CHECK-NEXT: %[[BEFORE:.*]] = "stablehlo.gather"(%[[TABLE]], %[[BEFORE_ROW]])
// CHECK-NEXT: %[[AFTER_ROW:.*]] = stablehlo.reshape %[[NEXT]] : (tensor<1xi64>) -> tensor<1x1xi64>
// CHECK-NEXT: %[[AFTER:.*]] = "stablehlo.gather"(%[[TABLE]], %[[AFTER_ROW]])
// CHECK-NEXT: %[[LEFT_SLAB:.*]] = stablehlo.slice %[[BEFORE]] [0:1, 2:4, 0:1]
// CHECK-NEXT: %[[LEFT:.*]] = stablehlo.reshape %[[LEFT_SLAB]]
// CHECK-NEXT: %[[RIGHT_SLAB:.*]] = stablehlo.slice %[[AFTER]] [0:1, 0:2, 0:1]
// CHECK-NEXT: %[[RIGHT:.*]] = stablehlo.reshape %[[RIGHT_SLAB]]
// CHECK-NEXT: %[[EXTENDED:.*]] = stablehlo.concatenate %[[LEFT]], %[[BLOCK]], %[[RIGHT]], dim = 1 : {{.*}} -> tensor<1x12xf32>
// CHECK-NEXT: %[[TILE:.*]] = stablehlo.reshape %[[EXTENDED]] : (tensor<1x12xf32>) -> tensor<1x12x1xf32>
// CHECK-NEXT: %[[FILTER:.*]] = stablehlo.reshape %[[KERNEL]]
// CHECK-NEXT: %[[FIRST:.*]] = stablehlo.convolution(%[[TILE]], %[[FILTER]]) {{.*}}pad = {{\[\[}}0, 0]]
// CHECK-NEXT: %[[NUMBERS:.*]] = stablehlo.broadcast_in_dim %[[NUMBER]], dims = [0] : (tensor<1xi64>) -> tensor<1x10xi64>
// CHECK-NEXT: %[[RUN_LENGTH:.*]] = stablehlo.constant dense<8> : tensor<1x10xi64>
// CHECK-NEXT: %[[START:.*]] = stablehlo.multiply %[[NUMBERS]], %[[RUN_LENGTH]]
// CHECK-NEXT: %[[OFFSET:.*]] = stablehlo.iota dim = 1 : tensor<1x10xi64>
// CHECK-NEXT: %[[LEFT_HALO:.*]] = stablehlo.constant dense<1> : tensor<1x10xi64>
// CHECK-NEXT: %[[SHIFTED:.*]] = stablehlo.subtract %[[OFFSET]], %[[LEFT_HALO]]
// CHECK-NEXT: %[[GLOBAL:.*]] = stablehlo.add %[[START]], %[[SHIFTED]]
// CHECK-NEXT: %[[LOW:.*]] = stablehlo.constant dense<0> : tensor<1x10xi64>
// CHECK-NEXT: %[[SIZE:.*]] = stablehlo.constant dense<16> : tensor<1x10xi64>
// CHECK-NEXT: %[[ABOVE:.*]] = stablehlo.compare GE, %[[GLOBAL]], %[[LOW]]
// CHECK-NEXT: %[[BELOW:.*]] = stablehlo.compare LT, %[[GLOBAL]], %[[SIZE]]
// CHECK-NEXT: %[[INSIDE:.*]] = stablehlo.and %[[ABOVE]], %[[BELOW]]
// CHECK-NEXT: %[[MASK:.*]] = stablehlo.reshape %[[INSIDE]]
// CHECK-NEXT: %[[ZEROS:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<1x10x1xf32>
// CHECK-NEXT: %[[MASKED:.*]] = stablehlo.select %[[MASK]], %[[FIRST]], %[[ZEROS]]
// CHECK-NEXT: %[[SECOND:.*]] = stablehlo.convolution(%[[MASKED]], %[[FILTER]]) {{.*}} -> tensor<1x8x1xf32>
// CHECK-NEXT: %[[RESULT:.*]] = stablehlo.reshape %[[SECOND]] : (tensor<1x8x1xf32>) -> tensor<8xf32>
// CHECK-NEXT: return %[[RESULT]]
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
!a3 = !distributed.logical_mesh_axis<3>
!f3 = !axis.axis_factor<!a3, 3, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @lower_stencil_held_top(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %k = distributed.LogicalMeshAxes 3 : !a3
  %fk = axis.factor %k : !distributed.logical_mesh_axis<3><3, 1>
  %pk = axis.product(%fk : !f3)
  %x = distributed.Tensor axes(%f : !f16) : !distributed.tensor<f32>
  %kernel = distributed.Tensor axes(%fk : !f3) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "stencil"(%x, %kernel) axes(%p : !axis.factor_group<16>, %pk : !axis.factor_group<3>) roles <([i], [j])->([i]) {i=16, j=3}> params {radius = 1, steps = 2} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 2, 8>], layout = [array<i64: 0, 0>]},
                {dims = [array<i64: 3>], layout = [array<i64>]}],
      outputs = [{dims = [array<i64: 2, 8>], layout = [array<i64: 0, 0>]}]}}
      : (!distributed.tensor<f32>, !distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f16) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A batched stencil, one step, with its spatial top digit held by mesh digit 0
// and its batch digit by mesh digit 1: the batch rides along with the block,
// so the slabs carry it, the halo gather runs over mesh digit 0 alone, and
// the convolution's batch dimension holds the batch. The gather's map sends
// mesh digit 0 (the physical axis of stride 2) to the gathered dimension.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[DATA:.*]]: tensor<8x2xf32>, %[[KERNEL:.*]]: tensor<3xf32>)
// CHECK: %[[DIGIT0:.*]] = axis.product (%{{.*}} : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
// CHECK: %[[GATHERED:.*]] = axis.product (%{{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<2x2x2xf32>, 0>, 2, 1>)
// CHECK: %[[MAP:.*]] = axis.map %[[DIGIT0]], {{.*}} to %[[GATHERED]],
// CHECK: distributed.Collective %{{.*}} : tensor<1x2x2xf32> on {{.*}} to tensor<2x2x2xf32> on {{.*}} maps %[[MAP]]
// CHECK: stablehlo.convolution({{.*}}) {{.*}}pad = {{\[\[}}0, 0]]{{.*}} -> tensor<2x8x1xf32>
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
!a3 = !distributed.logical_mesh_axis<3>
!f3 = !axis.axis_factor<!a3, 3, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @lower_stencil_batch_held(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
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
  %t = distributed.GrammarTerm "stencil"(%x, %kernel) axes(%p : !axis.factor_group<16>, %pb : !axis.factor_group<4>, %pk : !axis.factor_group<3>) roles <([i, j], [k])->([i, j]) {i=16, j=4, k=3}> params {radius = 1, steps = 1} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 8>, array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 1, 0>]},
                {dims = [array<i64: 3>], layout = [array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 8>, array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 1, 0>]}]}}
      : (!distributed.tensor<f32>, !distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f16, %fb : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
