// RUN: enzymexlamlir-opt --verify-each --split-input-file --distributed-lower-grammar-term %s | FileCheck %s

// The per-device lowering of the stencil kind: one convolution with the
// kernel per step, zero padded along local dimensions. A held dimension first
// fetches each local block's neighbours' halo slabs (zero past the tensor's
// ends) and concatenates them around the block: by a shift each way over its
// mesh digits when its local block digits sit above its held ones, and one
// shift each way per run of held digits when local digits sit between them.
// Its convolutions are then unpadded and consume the halo, which is zeroed
// past the tensor's ends between steps.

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
// past the tensor's ends. Whether the device holds block 0 and whether it
// holds block 1 are scalars from its block number, and each end element is
// sliced, zeroed where its predicate holds and written back.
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
// CHECK: %[[MOVED_BEFORE:.*]] = stablehlo.slice
// CHECK: %[[AT_START:.*]] = stablehlo.compare EQ, %[[COORDINATE]]
// CHECK-NEXT: %[[LEFT:.*]] = stablehlo.select %[[AT_START]], %[[MOVED_BEFORE]], %[[FROM_BEFORE]]
// CHECK: %[[MOVED_AFTER:.*]] = stablehlo.slice
// CHECK: %[[AT_END:.*]] = stablehlo.compare EQ, %[[COORDINATE]]
// CHECK-NEXT: %[[RIGHT:.*]] = stablehlo.select %[[AT_END]], %[[MOVED_AFTER]], %[[FROM_AFTER]]
// CHECK: %[[EXTENDED:.*]] = stablehlo.concatenate %{{.*}}, %[[BLOCK]], %{{.*}}, dim = 1 : {{.*}} -> tensor<1x12xf32>
// CHECK-NEXT: %[[TILE:.*]] = stablehlo.reshape %[[EXTENDED]] : (tensor<1x12xf32>) -> tensor<1x12x1xf32>
// CHECK-NEXT: %[[FILTER:.*]] = stablehlo.reshape %[[KERNEL]]
// CHECK: %[[SLICE:.*]] = stablehlo.slice %{{.*}} [0:1] : (tensor<1xi64>)
// CHECK-NEXT: %[[NUMBER:.*]] = stablehlo.reshape %[[SLICE]] : (tensor<1xi64>) -> tensor<i64>
// CHECK-NEXT: %[[ZERO:.*]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK-NEXT: %[[HOLDS_FIRST:.*]] = stablehlo.compare EQ, %[[NUMBER]], %[[ZERO]]
// CHECK-NEXT: %[[ONE:.*]] = stablehlo.constant dense<1> : tensor<i64>
// CHECK-NEXT: %[[HOLDS_LAST:.*]] = stablehlo.compare EQ, %[[NUMBER]], %[[ONE]]
// CHECK-NEXT: %[[FIRST:.*]] = stablehlo.convolution(%[[TILE]], %[[FILTER]]) {{.*}}pad = {{\[\[}}0, 0]]
// CHECK-NEXT: %[[BLOCKED:.*]] = stablehlo.reshape %[[FIRST]] : (tensor<1x10x1xf32>) -> tensor<1x10xf32>
// CHECK-NEXT: %[[START_STRIP:.*]] = stablehlo.slice %[[BLOCKED]] [0:1, 0:1]
// CHECK-NEXT: %[[START_ZEROS:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<1x1xf32>
// CHECK-NEXT: %[[START_ZEROED:.*]] = stablehlo.select %[[HOLDS_FIRST]], %[[START_ZEROS]], %[[START_STRIP]] : tensor<i1>, tensor<1x1xf32>
// CHECK: %[[AT_START_ZEROED:.*]] = stablehlo.dynamic_update_slice %[[BLOCKED]], %[[START_ZEROED]]
// CHECK-NEXT: %[[END_STRIP:.*]] = stablehlo.slice %[[AT_START_ZEROED]] [0:1, 9:10]
// CHECK-NEXT: %[[END_ZEROS:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<1x1xf32>
// CHECK-NEXT: %[[END_ZEROED:.*]] = stablehlo.select %[[HOLDS_LAST]], %[[END_ZEROS]], %[[END_STRIP]] : tensor<i1>, tensor<1x1xf32>
// CHECK-NEXT: %[[BLOCK_OFFSET:.*]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK-NEXT: %[[END_OFFSET:.*]] = stablehlo.constant dense<9> : tensor<i64>
// CHECK-NEXT: %[[ZEROED:.*]] = stablehlo.dynamic_update_slice %[[AT_START_ZEROED]], %[[END_ZEROED]], %[[BLOCK_OFFSET]], %[[END_OFFSET]]
// CHECK-NEXT: %[[MASKED:.*]] = stablehlo.reshape %[[ZEROED]] : (tensor<1x10xf32>) -> tensor<1x10x1xf32>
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
// CHECK: %[[PADDED_BEFORE:.*]] = stablehlo.pad %[[FROM_BEFORE]], %{{.*}}, low = [1, 0, 0], high = [0, 0, 0]
// CHECK-NEXT: %[[MOVED_BEFORE:.*]] = stablehlo.slice %[[PADDED_BEFORE]] [0:2, 0:2, 0:1]
// CHECK: %[[START:.*]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK-NEXT: %[[AT_START:.*]] = stablehlo.compare EQ, %{{.*}}, %[[START]]
// CHECK-NEXT: stablehlo.select %[[AT_START]], %[[MOVED_BEFORE]], %[[FROM_BEFORE]]
// CHECK: %[[PADDED_AFTER:.*]] = stablehlo.pad %[[FROM_AFTER]], %{{.*}}, low = [0, 0, 0], high = [1, 0, 0]
// CHECK-NEXT: %[[MOVED_AFTER:.*]] = stablehlo.slice %[[PADDED_AFTER]] [1:3, 0:2, 0:1]
// CHECK: %[[END:.*]] = stablehlo.constant dense<1> : tensor<i64>
// CHECK-NEXT: %[[AT_END:.*]] = stablehlo.compare EQ, %{{.*}}, %[[END]]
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

// A hole, digits [held m0, local, held m2, run 2]: level 1's one-slab shifts
// carried from m2, level 0's pair swap, and level 1's slab entering the move.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-NOT: distributed.Collective
// Level 1 sends the last slab of the block below the hole (local block 1)
// before, and the first slab of the block above it (local block 0) after.
// CHECK: %[[LAST_ROWS:.*]] = stablehlo.reshape %{{.*}} : (tensor<2x2x1xf32>) -> tensor<1x2x2xf32>
// CHECK-NEXT: stablehlo.slice %[[LAST_ROWS]] [0:1, 1:2, 0:2]
// CHECK: %[[FIRST_ROWS:.*]] = stablehlo.reshape %{{.*}} : (tensor<2x2x1xf32>) -> tensor<1x2x2xf32>
// CHECK-NEXT: stablehlo.slice %[[FIRST_ROWS]] [0:1, 0:1, 0:2]
// CHECK: %[[BEFORE_ONE:.*]] = "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[1, 4], [3, 6], [5, 0], [7, 2]]>
// CHECK-SAME: bytes_in = 8 : i64, bytes_out = 8 : i64, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], pattern = "permute", shares = [5.000000e-01, 5.000000e-01]
// CHECK-NEXT: %[[AFTER_ONE:.*]] = "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 5], [2, 7], [4, 1], [6, 3]]>
// CHECK-SAME: bytes_in = 8 : i64
// CHECK: %[[BEFORE_TOP:.*]] = stablehlo.select %{{.*}}, %{{.*}}, %[[BEFORE_ONE]]
// CHECK: %[[AFTER_TOP:.*]] = stablehlo.select %{{.*}}, %{{.*}}, %[[AFTER_ONE]]
// CHECK: %[[RECEIVED:.*]] = "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 1], [1, 0], [2, 3], [3, 2], [4, 5], [5, 4], [6, 7], [7, 6]]>
// CHECK-SAME: bytes_in = 32 : i64
// CHECK-NOT: collective_permute
// CHECK: %[[FROM_BEFORE:.*]] = stablehlo.slice %[[RECEIVED]] [2:4, 0:2, 0:1]
// CHECK-NEXT: %[[KEPT_BEFORE:.*]] = stablehlo.slice %[[FROM_BEFORE]] [0:1, 0:2, 0:1]
// CHECK-NEXT: %[[MOVED_BEFORE:.*]] = stablehlo.concatenate %[[BEFORE_TOP]], %[[KEPT_BEFORE]], dim = 0
// CHECK: %[[START:.*]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK-NEXT: %[[AT_START:.*]] = stablehlo.compare EQ, %{{.*}}, %[[START]]
// CHECK-NEXT: stablehlo.select %[[AT_START]], %[[MOVED_BEFORE]], %[[FROM_BEFORE]]
// CHECK: %[[MOVED_AFTER:.*]] = stablehlo.concatenate %{{.*}}, %[[AFTER_TOP]], dim = 0
// CHECK: %[[END:.*]] = stablehlo.constant dense<1> : tensor<i64>
// CHECK-NEXT: %[[AT_END:.*]] = stablehlo.compare EQ, %{{.*}}, %[[END]]
// CHECK-NEXT: stablehlo.select %[[AT_END]], %[[MOVED_AFTER]], %{{.*}}
// CHECK-NOT: distributed.Collective
// CHECK: return
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
!a3 = !distributed.logical_mesh_axis<3>
!f3 = !axis.axis_factor<!a3, 3, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>]
func.func @lower_stencil_hole(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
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

// Two holes, digits [held m0, local, held m1, local, held m2, run 2]: one
// shift each way per run of held digits, each carried from the runs below.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-NOT: distributed.Collective
// CHECK: "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[3, 4], [7, 0]]>
// CHECK-SAME: bytes_in = 8 : i64, bytes_out = 8 : i64, digits = [array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>], pattern = "permute", shares = [2.500000e-01, 2.500000e-01, 2.500000e-01]
// CHECK-NEXT: "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 7], [4, 3]]>
// CHECK: "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[1, 2], [3, 0], [5, 6], [7, 4]]>
// CHECK-SAME: bytes_in = 16 : i64
// CHECK-NEXT: "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 3], [2, 1], [4, 7], [6, 5]]>
// CHECK: "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 1], [1, 0], [2, 3], [3, 2], [4, 5], [5, 4], [6, 7], [7, 6]]>
// CHECK-SAME: bytes_in = 64 : i64
// CHECK-NOT: collective_permute
// CHECK-NOT: distributed.Collective
// CHECK: return
!a64 = !distributed.logical_mesh_axis<64>
!f64 = !axis.axis_factor<!a64, 64, 1>
!a3 = !distributed.logical_mesh_axis<3>
!f3 = !axis.axis_factor<!a3, 3, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>]
func.func @lower_stencil_two_holes(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 64 : !a64
  %f = axis.factor %a : !distributed.logical_mesh_axis<64><64, 1>
  %p = axis.product(%f : !f64)
  %k = distributed.LogicalMeshAxes 3 : !a3
  %fk = axis.factor %k : !distributed.logical_mesh_axis<3><3, 1>
  %pk = axis.product(%fk : !f3)
  %x = distributed.Tensor axes(%f : !f64) : !distributed.tensor<f32>
  %kernel = distributed.Tensor axes(%fk : !f3) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "stencil"(%x, %kernel) axes(%p : !axis.factor_group<64>, %pk : !axis.factor_group<3>) roles <([i], [j])->([i]) {i=64, j=3}> params {radius = 1, steps = 2} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2, 2, 2, 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 2>, array<i64: 0, 4>]},
                {dims = [array<i64: 3>], layout = [array<i64>, array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2, 2, 2, 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 2>, array<i64: 0, 4>]}]}}
      : (!distributed.tensor<f32>, !distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f64) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A local digit above the top held one, digits [local, held m0, local,
// held m1, run 4]: the zero boundary enters past the top local digit.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-NOT: distributed.Collective
// CHECK: "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[2, 4], [3, 5], [6, 0], [7, 1]]>
// CHECK-SAME: bytes_in = 16 : i64
// CHECK-NEXT: "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 6], [1, 7], [4, 2], [5, 3]]>
// CHECK: stablehlo.pad
// CHECK: stablehlo.pad
// CHECK: "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 2], [1, 3], [2, 0], [3, 1], [4, 6], [5, 7], [6, 4], [7, 5]]>
// CHECK-SAME: bytes_in = 64 : i64
// CHECK-NOT: collective_permute
// CHECK-NOT: distributed.Collective
// CHECK: return
!a64 = !distributed.logical_mesh_axis<64>
!f64 = !axis.axis_factor<!a64, 64, 1>
!a3 = !distributed.logical_mesh_axis<3>
!f3 = !axis.axis_factor<!a3, 3, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>]
func.func @lower_stencil_hole_local_top(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 64 : !a64
  %f = axis.factor %a : !distributed.logical_mesh_axis<64><64, 1>
  %p = axis.product(%f : !f64)
  %k = distributed.LogicalMeshAxes 3 : !a3
  %fk = axis.factor %k : !distributed.logical_mesh_axis<3><3, 1>
  %pk = axis.product(%fk : !f3)
  %x = distributed.Tensor axes(%f : !f64) : !distributed.tensor<f32>
  %kernel = distributed.Tensor axes(%fk : !f3) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "stencil"(%x, %kernel) axes(%p : !axis.factor_group<64>, %pk : !axis.factor_group<3>) roles <([i], [j])->([i]) {i=64, j=3}> params {radius = 1, steps = 2} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2, 2, 2, 4>], layout = [array<i64: 0, 1>, array<i64: 0, 3>, array<i64>]},
                {dims = [array<i64: 3>], layout = [array<i64>, array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2, 2, 2, 4>], layout = [array<i64: 0, 1>, array<i64: 0, 3>, array<i64>]}]}}
      : (!distributed.tensor<f32>, !distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f64) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// Two held digits above the hole: level 1 shifts over m0 m1, carried from m2.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-NOT: distributed.Collective
// CHECK: "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[1, 2], [3, 4], [5, 6], [7, 0]]>
// CHECK-SAME: shares = [2.500000e-01, 5.000000e-01, 5.000000e-01]
// CHECK-NEXT: "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 7], [2, 1], [4, 3], [6, 5]]>
// CHECK: "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 1], [1, 0], [2, 3], [3, 2], [4, 5], [5, 4], [6, 7], [7, 6]]>
// CHECK-NOT: collective_permute
// CHECK-NOT: distributed.Collective
// CHECK: return
!a64 = !distributed.logical_mesh_axis<64>
!f64 = !axis.axis_factor<!a64, 64, 1>
!a3 = !distributed.logical_mesh_axis<3>
!f3 = !axis.axis_factor<!a3, 3, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>]
func.func @lower_stencil_hole_minor_end(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 64 : !a64
  %f = axis.factor %a : !distributed.logical_mesh_axis<64><64, 1>
  %p = axis.product(%f : !f64)
  %k = distributed.LogicalMeshAxes 3 : !a3
  %fk = axis.factor %k : !distributed.logical_mesh_axis<3><3, 1>
  %pk = axis.product(%fk : !f3)
  %x = distributed.Tensor axes(%f : !f64) : !distributed.tensor<f32>
  %kernel = distributed.Tensor axes(%fk : !f3) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "stencil"(%x, %kernel) axes(%p : !axis.factor_group<64>, %pk : !axis.factor_group<3>) roles <([i], [j])->([i]) {i=64, j=3}> params {radius = 1, steps = 2} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2, 2, 2, 4>], layout = [array<i64: 0, 0>, array<i64: 0, 1>, array<i64: 0, 3>]},
                {dims = [array<i64: 3>], layout = [array<i64>, array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2, 2, 2, 4>], layout = [array<i64: 0, 0>, array<i64: 0, 1>, array<i64: 0, 3>]}]}}
      : (!distributed.tensor<f32>, !distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f64) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// Two held digits below the hole: level 1 is carried from m1 m2, level 0
// shifts over m1 m2, a group of four.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-NOT: distributed.Collective
// CHECK: "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[3, 4], [7, 0]]>
// CHECK-NEXT: "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 7], [4, 3]]>
// CHECK: "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4]]>
// CHECK: "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 3], [1, 0], [2, 1], [3, 2], [4, 7], [5, 4], [6, 5], [7, 6]]>
// CHECK-NOT: collective_permute
// CHECK-NOT: distributed.Collective
// CHECK: return
!a64 = !distributed.logical_mesh_axis<64>
!f64 = !axis.axis_factor<!a64, 64, 1>
!a3 = !distributed.logical_mesh_axis<3>
!f3 = !axis.axis_factor<!a3, 3, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>]
func.func @lower_stencil_hole_major_end(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 64 : !a64
  %f = axis.factor %a : !distributed.logical_mesh_axis<64><64, 1>
  %p = axis.product(%f : !f64)
  %k = distributed.LogicalMeshAxes 3 : !a3
  %fk = axis.factor %k : !distributed.logical_mesh_axis<3><3, 1>
  %pk = axis.product(%fk : !f3)
  %x = distributed.Tensor axes(%f : !f64) : !distributed.tensor<f32>
  %kernel = distributed.Tensor axes(%fk : !f3) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "stencil"(%x, %kernel) axes(%p : !axis.factor_group<64>, %pk : !axis.factor_group<3>) roles <([i], [j])->([i]) {i=64, j=3}> params {radius = 1, steps = 2} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2, 2, 2, 4>], layout = [array<i64: 0, 0>, array<i64: 0, 2>, array<i64: 0, 3>]},
                {dims = [array<i64: 3>], layout = [array<i64>, array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2, 2, 2, 4>], layout = [array<i64: 0, 0>, array<i64: 0, 2>, array<i64: 0, 3>]}]}}
      : (!distributed.tensor<f32>, !distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f64) : !distributed.tensor<f32>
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

// -----

// Two held dimensions with a batch of 3 and two local blocks along dimension
// 0 (its top digit local, the next held), three steps. The end-block
// predicates are i1 scalars built once, before the first step: local block 0
// against block 0 and local block 1 against block 3 for dimension 0, the one
// local block against blocks 0 and 1 for dimension 1. Between steps each held
// dimension zeroes two strips of the tile, whole along the batch and the other
// dimension, in place. No i1 tensor is built apart from the scalar
// predicates.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK: stablehlo.slice %[[NUMBERS_0:.*]] [0:1] : (tensor<2xi64>)
// CHECK: %[[FIRST_0:.*]] = stablehlo.compare EQ
// CHECK-NEXT: stablehlo.slice %[[NUMBERS_0]] [1:2]
// CHECK-NEXT: stablehlo.reshape
// CHECK-NEXT: stablehlo.constant dense<3> : tensor<i64>
// CHECK-NEXT: %[[LAST_0:.*]] = stablehlo.compare EQ
// CHECK: %[[FIRST_1:.*]] = stablehlo.compare EQ
// CHECK: %[[LAST_1:.*]] = stablehlo.compare EQ
// CHECK-NOT: xi1>
// CHECK: %[[STEP_1:.*]] = stablehlo.convolution
// CHECK-NEXT: %[[TILE_1:.*]] = stablehlo.reshape %[[STEP_1]] : (tensor<6x8x8x1xf32>) -> tensor<3x2x1x8x8xf32>
// CHECK-NEXT: %[[START_0:.*]] = stablehlo.slice %[[TILE_1]] [0:3, 0:1, 0:1, 0:2, 0:8]
// CHECK: stablehlo.select %[[FIRST_0]], %{{.*}}, %[[START_0]] : tensor<i1>, tensor<3x1x1x2x8xf32>
// CHECK: %[[ZEROED_START_0:.*]] = stablehlo.dynamic_update_slice %[[TILE_1]]
// CHECK-NEXT: %[[END_0:.*]] = stablehlo.slice %[[ZEROED_START_0]] [0:3, 1:2, 0:1, 6:8, 0:8]
// CHECK: stablehlo.select %[[LAST_0]], %{{.*}}, %[[END_0]] : tensor<i1>, tensor<3x1x1x2x8xf32>
// CHECK: %[[ZEROED_END_0:.*]] = stablehlo.dynamic_update_slice %[[ZEROED_START_0]]
// CHECK-NEXT: %[[START_1:.*]] = stablehlo.slice %[[ZEROED_END_0]] [0:3, 0:2, 0:1, 0:8, 0:2]
// CHECK: stablehlo.select %[[FIRST_1]], %{{.*}}, %[[START_1]] : tensor<i1>, tensor<3x2x1x8x2xf32>
// CHECK: %[[ZEROED_START_1:.*]] = stablehlo.dynamic_update_slice %[[ZEROED_END_0]]
// CHECK-NEXT: %[[END_1:.*]] = stablehlo.slice %[[ZEROED_START_1]] [0:3, 0:2, 0:1, 0:8, 6:8]
// CHECK: stablehlo.select %[[LAST_1]], %{{.*}}, %[[END_1]] : tensor<i1>, tensor<3x2x1x8x2xf32>
// CHECK-NOT: xi1>
// CHECK: %[[ZEROED_1:.*]] = stablehlo.dynamic_update_slice %[[ZEROED_START_1]]
// CHECK-NEXT: %[[INPUT_2:.*]] = stablehlo.reshape %[[ZEROED_1]] : (tensor<3x2x1x8x8xf32>) -> tensor<6x8x8x1xf32>
// CHECK-NEXT: stablehlo.convolution(%[[INPUT_2]]
// CHECK: stablehlo.select %[[FIRST_0]], {{.*}} : tensor<i1>, tensor<3x1x1x1x6xf32>
// CHECK: stablehlo.select %[[LAST_0]], {{.*}} : tensor<i1>, tensor<3x1x1x1x6xf32>
// CHECK: stablehlo.select %[[FIRST_1]], {{.*}} : tensor<i1>, tensor<3x2x1x6x1xf32>
// CHECK: stablehlo.select %[[LAST_1]], {{.*}} : tensor<i1>, tensor<3x2x1x6x1xf32>
// CHECK-NOT: xi1>
// CHECK: stablehlo.convolution
// CHECK-NOT: stablehlo.select
// CHECK: return
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
!a3 = !distributed.logical_mesh_axis<3>
!f3 = !axis.axis_factor<!a3, 3, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @lower_stencil_zero_strips(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %b = distributed.LogicalMeshAxes 8 : !a8
  %g = axis.factor %b : !distributed.logical_mesh_axis<8><8, 1>
  %q = axis.product(%g : !f8)
  %n = distributed.LogicalMeshAxes 3 : !a3
  %fn = axis.factor %n : !distributed.logical_mesh_axis<3><3, 1>
  %pn = axis.product(%fn : !f3)
  %k = distributed.LogicalMeshAxes 3 : !a3
  %fk = axis.factor %k : !distributed.logical_mesh_axis<3><3, 1>
  %pk = axis.product(%fk : !f3)
  %l = distributed.LogicalMeshAxes 3 : !a3
  %gk = axis.factor %l : !distributed.logical_mesh_axis<3><3, 1>
  %qk = axis.product(%gk : !f3)
  %x = distributed.Tensor axes(%f : !f16, %g : !f8, %fn : !f3) : !distributed.tensor<f32>
  %kernel = distributed.Tensor axes(%fk : !f3, %gk : !f3) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "stencil"(%x, %kernel) axes(%p : !axis.factor_group<16>, %q : !axis.factor_group<8>, %pn : !axis.factor_group<3>, %pk : !axis.factor_group<3>, %qk : !axis.factor_group<3>) roles <([i, j, k], [l, m])->([i, j, k]) {i=16, j=8, k=3, l=3, m=3}> params {radius = 1, steps = 3} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2, 4>, array<i64: 2, 4>, array<i64: 3>], layout = [array<i64: 0, 1>, array<i64: 1, 0>]},
                {dims = [array<i64: 3>, array<i64: 3>], layout = [array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2, 4>, array<i64: 2, 4>, array<i64: 3>], layout = [array<i64: 0, 1>, array<i64: 1, 0>]}]}}
      : (!distributed.tensor<f32>, !distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f16, %g : !f8, %fn : !f3) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
