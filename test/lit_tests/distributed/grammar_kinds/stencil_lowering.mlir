// RUN: enzymexlamlir-opt --verify-each --split-input-file --distributed-lower-grammar-term %s | FileCheck %s

// The per-device lowering of the stencil kind: one convolution with the
// kernel per step, zero padded along local dimensions. A held dimension first
// fetches each local block's neighbours' halo slabs (zero past the tensor's
// ends) and concatenates them around the block: by a shift each way over its
// mesh digits when its local block digits sit above its held ones, else by
// gathering every block's slabs. Its convolutions are then unpadded and
// consume the halo, which is zeroed past the tensor's ends between steps.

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
// whose first and last 2 are its slabs. Its left halo is the last slab of the
// device before it and its right halo the first slab of the device after it.
// On a pair the two are the other device, so both slabs travel in one permute,
// stacked; the device at the tensor's start or end takes a zero slab on that
// side instead. Two unpadded convolutions consume the 12 down to 8. Between
// them, only the outer halo element of the first and the last block can lie
// past the tensor's ends, so the mask is that element of block 0 and of
// block 1, from the block number and a run offset.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[DATA:.*]]: tensor<8xf32>, %[[KERNEL:.*]]: tensor<3xf32>)
// CHECK: %[[COORDINATE:.*]] = stablehlo.remainder %{{.*}} : tensor<i64>
// CHECK: %[[BLOCK:.*]] = stablehlo.reshape %[[DATA]] : (tensor<8xf32>) -> tensor<1x8xf32>
// CHECK-NEXT: %[[HEAD:.*]] = stablehlo.slice %[[BLOCK]] [0:1, 0:2]
// CHECK-NEXT: %[[FIRST_SLAB:.*]] = stablehlo.reshape %[[HEAD]]
// CHECK-NEXT: %[[TAIL:.*]] = stablehlo.slice %[[BLOCK]] [0:1, 6:8]
// CHECK-NEXT: %[[LAST_SLAB:.*]] = stablehlo.reshape %[[TAIL]]
// CHECK-NEXT: %[[STACKED:.*]] = stablehlo.concatenate %[[FIRST_SLAB]], %[[LAST_SLAB]], dim = 0
// CHECK-NEXT: %[[RECEIVED:.*]] = "stablehlo.collective_permute"(%[[STACKED]])
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 1], [1, 0]]>
// CHECK-NEXT: %[[FROM_AFTER:.*]] = stablehlo.slice %[[RECEIVED]] [0:1, 0:2, 0:1]
// CHECK-NEXT: %[[FROM_BEFORE:.*]] = stablehlo.slice %[[RECEIVED]] [1:2, 0:2, 0:1]
// CHECK-NOT: collective_permute
// CHECK: %[[AT_START:.*]] = stablehlo.compare EQ, %[[COORDINATE]]
// CHECK: %[[MOVED_BEFORE:.*]] = stablehlo.slice
// CHECK-NEXT: %[[LEFT:.*]] = stablehlo.select %[[AT_START]], %[[MOVED_BEFORE]], %[[FROM_BEFORE]]
// CHECK: %[[AT_END:.*]] = stablehlo.compare EQ, %[[COORDINATE]]
// CHECK: %[[MOVED_AFTER:.*]] = stablehlo.slice
// CHECK-NEXT: %[[RIGHT:.*]] = stablehlo.select %[[AT_END]], %[[MOVED_AFTER]], %[[FROM_AFTER]]
// CHECK: %[[EXTENDED:.*]] = stablehlo.concatenate %{{.*}}, %[[BLOCK]], %{{.*}}, dim = 1 : {{.*}} -> tensor<1x12xf32>
// CHECK-NEXT: %[[TILE:.*]] = stablehlo.reshape %[[EXTENDED]] : (tensor<1x12xf32>) -> tensor<1x12x1xf32>
// CHECK-NEXT: %[[FILTER:.*]] = stablehlo.reshape %[[KERNEL]]
// CHECK-NEXT: %[[FIRST:.*]] = stablehlo.convolution(%[[TILE]], %[[FILTER]]) {{.*}}pad = {{\[\[}}0, 0]]
// CHECK: %[[NUMBER:.*]] = stablehlo.broadcast_in_dim %{{.*}}, dims = [] : (tensor<i64>) -> tensor<1xi64>
// CHECK-NEXT: %[[OFFSET:.*]] = stablehlo.iota dim = 0 : tensor<10xi32>
// CHECK-NEXT: %[[ZERO:.*]] = stablehlo.constant dense<0> : tensor<1xi64>
// CHECK-NEXT: %[[IS_FIRST:.*]] = stablehlo.compare EQ, %[[NUMBER]], %[[ZERO]]
// CHECK-NEXT: %[[FIRST_BLOCK:.*]] = stablehlo.broadcast_in_dim %[[IS_FIRST]], dims = [0] : (tensor<1xi1>) -> tensor<1x10xi1>
// CHECK-NEXT: %[[LEFT_HALO:.*]] = stablehlo.constant dense<1> : tensor<10xi32>
// CHECK-NEXT: %[[IN_LEFT:.*]] = stablehlo.compare LT, %[[OFFSET]], %[[LEFT_HALO]]
// CHECK-NEXT: %[[LEFT_STRIP:.*]] = stablehlo.broadcast_in_dim %[[IN_LEFT]], dims = [1]
// CHECK-NEXT: %[[PAST_START:.*]] = stablehlo.and %[[FIRST_BLOCK]], %[[LEFT_STRIP]]
// CHECK-NEXT: %[[ONE:.*]] = stablehlo.constant dense<1> : tensor<1xi64>
// CHECK-NEXT: %[[IS_LAST:.*]] = stablehlo.compare EQ, %[[NUMBER]], %[[ONE]]
// CHECK-NEXT: %[[LAST_BLOCK:.*]] = stablehlo.broadcast_in_dim %[[IS_LAST]], dims = [0]
// CHECK-NEXT: %[[RIGHT_EDGE:.*]] = stablehlo.constant dense<9> : tensor<10xi32>
// CHECK-NEXT: %[[IN_RIGHT:.*]] = stablehlo.compare GE, %[[OFFSET]], %[[RIGHT_EDGE]]
// CHECK-NEXT: %[[RIGHT_STRIP:.*]] = stablehlo.broadcast_in_dim %[[IN_RIGHT]], dims = [1]
// CHECK-NEXT: %[[PAST_END:.*]] = stablehlo.and %[[LAST_BLOCK]], %[[RIGHT_STRIP]]
// CHECK-NEXT: %[[PAST:.*]] = stablehlo.or %[[PAST_START]], %[[PAST_END]]
// CHECK-NEXT: %[[MASK:.*]] = stablehlo.reshape %[[PAST]]
// CHECK-NEXT: %[[ZEROS:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<1x10x1xf32>
// CHECK-NEXT: %[[MASKED:.*]] = stablehlo.select %[[MASK]], %[[ZEROS]], %[[FIRST]]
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
// so the slabs carry it, the halo exchange runs over mesh digit 0 alone (axis
// 0, id stride 2), one permute of both slabs on that pair, and leaves mesh
// digit 1 alone, and the convolution's batch dimension holds the batch.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[DATA:.*]]: tensor<8x2xf32>, %[[KERNEL:.*]]: tensor<3xf32>)
// CHECK: "stablehlo.collective_permute"({{.*}}source_target_pairs = dense<{{\[}}[0, 2], [1, 3], [2, 0], [3, 1]]>{{.*}}digits = [array<i64: 0, 1, 2>]
// CHECK-NOT: collective_permute
// CHECK: stablehlo.concatenate {{.*}} -> tensor<2x1x10xf32>
// CHECK: stablehlo.convolution({{.*}}) {{.*}}pad = {{\[\[}}0, 0]]{{.*}} -> tensor<2x8x1xf32>
// CHECK-NOT: distributed.Collective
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

// -----

// Dimension 0's two top digits held by the mesh's two axes, axis 0 major: the
// shifts run over the four blocks in order, crossing axis 1's digit on every
// device and axis 0's on the carries, half of them. The ends of the group are
// devices 0 and 3.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK: "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 1], [1, 2], [2, 3], [3, 0]]>
// CHECK-SAME: digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>]
// CHECK: "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 3], [1, 0], [2, 1], [3, 2]]>
// CHECK: stablehlo.constant dense<3> : tensor<i64>
// CHECK: stablehlo.concatenate {{.*}} -> tensor<1x8xf32>
// CHECK-NOT: distributed.Collective
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
!a3 = !distributed.logical_mesh_axis<3>
!f3 = !axis.axis_factor<!a3, 3, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @lower_stencil_two_axes(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %k = distributed.LogicalMeshAxes 3 : !a3
  %fk = axis.factor %k : !distributed.logical_mesh_axis<3><3, 1>
  %pk = axis.product(%fk : !f3)
  %x = distributed.Tensor axes(%f : !f16) : !distributed.tensor<f32>
  %kernel = distributed.Tensor axes(%fk : !f3) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "stencil"(%x, %kernel) axes(%p : !axis.factor_group<16>, %pk : !axis.factor_group<3>) roles <([i], [j])->([i]) {i=16, j=3}> params {radius = 1, steps = 2} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2, 4>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]},
                {dims = [array<i64: 3>], layout = [array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2, 4>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}]}}
      : (!distributed.tensor<f32>, !distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f16) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A strided layout: dimension 0's top digit local and the next held by mesh
// digit 0, so a device holds two blocks, b and b + 2. Both sides' slabs of
// both blocks travel in one permute over mesh digit 0, and the device at
// either end of the pair moves what it received one local block along, a
// zero slab entering at the tensor's ends.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK: %[[RECEIVED:.*]] = "stablehlo.collective_permute"({{.*}} : (tensor<4x2x1xf32>) -> tensor<4x2x1xf32>
// CHECK-NEXT: %[[FROM_AFTER:.*]] = stablehlo.slice %[[RECEIVED]] [0:2, 0:2, 0:1]
// CHECK-NEXT: %[[FROM_BEFORE:.*]] = stablehlo.slice %[[RECEIVED]] [2:4, 0:2, 0:1]
// CHECK: %[[START:.*]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK-NEXT: %[[AT_START:.*]] = stablehlo.compare EQ, %{{.*}}, %[[START]]
// CHECK: %[[PADDED_BEFORE:.*]] = stablehlo.pad %[[FROM_BEFORE]], %{{.*}}, low = [1, 0, 0], high = [0, 0, 0]
// CHECK-NEXT: %[[MOVED_BEFORE:.*]] = stablehlo.slice %[[PADDED_BEFORE]] [0:2, 0:2, 0:1]
// CHECK-NEXT: stablehlo.select %[[AT_START]], %[[MOVED_BEFORE]], %[[FROM_BEFORE]]
// CHECK: %[[END:.*]] = stablehlo.constant dense<1> : tensor<i64>
// CHECK-NEXT: %[[AT_END:.*]] = stablehlo.compare EQ, %{{.*}}, %[[END]]
// CHECK: %[[PADDED_AFTER:.*]] = stablehlo.pad %[[FROM_AFTER]], %{{.*}}, low = [0, 0, 0], high = [1, 0, 0]
// CHECK-NEXT: %[[MOVED_AFTER:.*]] = stablehlo.slice %[[PADDED_AFTER]] [1:3, 0:2, 0:1]
// CHECK-NEXT: stablehlo.select %[[AT_END]], %[[MOVED_AFTER]], %[[FROM_AFTER]]
// CHECK: stablehlo.concatenate {{.*}} -> tensor<2x8xf32>
// CHECK-NOT: distributed.Collective
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
!a3 = !distributed.logical_mesh_axis<3>
!f3 = !axis.axis_factor<!a3, 3, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @lower_stencil_strided(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %k = distributed.LogicalMeshAxes 3 : !a3
  %fk = axis.factor %k : !distributed.logical_mesh_axis<3><3, 1>
  %pk = axis.product(%fk : !f3)
  %x = distributed.Tensor axes(%f : !f16) : !distributed.tensor<f32>
  %kernel = distributed.Tensor axes(%fk : !f3) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "stencil"(%x, %kernel) axes(%p : !axis.factor_group<16>, %pk : !axis.factor_group<3>) roles <([i], [j])->([i]) {i=16, j=3}> params {radius = 1, steps = 2} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2, 4>], layout = [array<i64: 0, 1>, array<i64>]},
                {dims = [array<i64: 3>], layout = [array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2, 4>], layout = [array<i64: 0, 1>, array<i64>]}]}}
      : (!distributed.tensor<f32>, !distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f16) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A local digit between two held ones: the held digits don't number
// consecutive blocks, so the halos come from gathering every block's slabs.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-NOT: collective_permute
// CHECK: distributed.Collective %{{.*}} : tensor<2x4x1xf32> on {{.*}} to tensor<8x4x1xf32>
// CHECK-NOT: collective_permute
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
!a3 = !distributed.logical_mesh_axis<3>
!f3 = !axis.axis_factor<!a3, 3, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>]
func.func @lower_stencil_interleaved(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %k = distributed.LogicalMeshAxes 3 : !a3
  %fk = axis.factor %k : !distributed.logical_mesh_axis<3><3, 1>
  %pk = axis.product(%fk : !f3)
  %x = distributed.Tensor axes(%f : !f16) : !distributed.tensor<f32>
  %kernel = distributed.Tensor axes(%fk : !f3) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "stencil"(%x, %kernel) axes(%p : !axis.factor_group<16>, %pk : !axis.factor_group<3>) roles <([i], [j])->([i]) {i=16, j=3}> params {radius = 1, steps = 2} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2, 2, 2>], layout = [array<i64: 0, 0>, array<i64>, array<i64: 0, 2>]},
                {dims = [array<i64: 3>], layout = [array<i64>, array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2, 2, 2>], layout = [array<i64: 0, 0>, array<i64>, array<i64: 0, 2>]}]}}
      : (!distributed.tensor<f32>, !distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f16) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// Two held dimensions: dimension 0's halos travel over mesh digit 0, then
// dimension 1's over mesh digit 1, one permute each. Dimension 1's slabs span
// dimension 0's halos too, which fills the corners.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK: "stablehlo.collective_permute"({{.*}}source_target_pairs = dense<{{\[}}[0, 2], [1, 3], [2, 0], [3, 1]]>
// CHECK-NOT: collective_permute
// CHECK: stablehlo.concatenate {{.*}}, dim = 2 : {{.*}} -> tensor<1x1x8x4xf32>
// CHECK: "stablehlo.collective_permute"({{.*}} : (tensor<2x2x8xf32>) -> tensor<2x2x8xf32>
// CHECK-NOT: collective_permute
// CHECK: stablehlo.concatenate {{.*}}, dim = 3 : {{.*}} -> tensor<1x1x8x8xf32>
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
!a3 = !distributed.logical_mesh_axis<3>
!f3 = !axis.axis_factor<!a3, 3, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @lower_stencil_two_held_dimensions(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a8
  %f = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %p = axis.product(%f : !f8)
  %b = distributed.LogicalMeshAxes 8 : !a8
  %g = axis.factor %b : !distributed.logical_mesh_axis<8><8, 1>
  %q = axis.product(%g : !f8)
  %k = distributed.LogicalMeshAxes 3 : !a3
  %fk = axis.factor %k : !distributed.logical_mesh_axis<3><3, 1>
  %pk = axis.product(%fk : !f3)
  %l = distributed.LogicalMeshAxes 3 : !a3
  %gk = axis.factor %l : !distributed.logical_mesh_axis<3><3, 1>
  %qk = axis.product(%gk : !f3)
  %x = distributed.Tensor axes(%f : !f8, %g : !f8) : !distributed.tensor<f32>
  %kernel = distributed.Tensor axes(%fk : !f3, %gk : !f3) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "stencil"(%x, %kernel) axes(%p : !axis.factor_group<8>, %q : !axis.factor_group<8>, %pk : !axis.factor_group<3>, %qk : !axis.factor_group<3>) roles <([i, j], [k, l])->([i, j]) {i=8, j=8, k=3, l=3}> params {radius = 1, steps = 2} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 4>, array<i64: 2, 4>], layout = [array<i64: 0, 0>, array<i64: 1, 0>]},
                {dims = [array<i64: 3>, array<i64: 3>], layout = [array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 4>, array<i64: 2, 4>], layout = [array<i64: 0, 0>, array<i64: 1, 0>]}]}}
      : (!distributed.tensor<f32>, !distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f8, %g : !f8) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// Dimension 0's two top digits held by the axes in reverse: the major digit
// by axis 1, the next by axis 0. The group is ordered by the dimension's
// digits, so the blocks run over devices 0, 2, 1, 3, and so do the shifts.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK: "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 2], [1, 3], [2, 1], [3, 0]]>
// CHECK-SAME: digits = [array<i64: 1, 1, 2>, array<i64: 0, 1, 2>]
// CHECK: "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 3], [1, 2], [2, 0], [3, 1]]>
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
!a3 = !distributed.logical_mesh_axis<3>
!f3 = !axis.axis_factor<!a3, 3, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @lower_stencil_two_axes_reversed(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %k = distributed.LogicalMeshAxes 3 : !a3
  %fk = axis.factor %k : !distributed.logical_mesh_axis<3><3, 1>
  %pk = axis.product(%fk : !f3)
  %x = distributed.Tensor axes(%f : !f16) : !distributed.tensor<f32>
  %kernel = distributed.Tensor axes(%fk : !f3) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "stencil"(%x, %kernel) axes(%p : !axis.factor_group<16>, %pk : !axis.factor_group<3>) roles <([i], [j])->([i]) {i=16, j=3}> params {radius = 1, steps = 2} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2, 4>], layout = [array<i64: 0, 1>, array<i64: 0, 0>]},
                {dims = [array<i64: 3>], layout = [array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2, 4>], layout = [array<i64: 0, 1>, array<i64: 0, 0>]}]}}
      : (!distributed.tensor<f32>, !distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f16) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
