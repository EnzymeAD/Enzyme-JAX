// RUN: enzymexlamlir-opt --verify-each --split-input-file --distributed-lower-grammar-term %s | FileCheck %s
// RUN: enzymexlamlir-opt --verify-each --split-input-file --distributed-lower-grammar-term=print-parts %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PARTS

// The per-device lowering of the rotate kind. Unheld, the rotated dimension's
// run is sliced and concatenated in place. Held, each block needs the first
// (or last) w = min(amount, N - amount) elements of the block after (or
// before) it, which one shift over the holding mesh digits brings,
// cyclically, or one shift per run of held digits when local digits sit
// between them.

// The permute is priced through its summary, beside the local slices and
// concatenates (here the wide strip's 12 bytes).
// PARTS: part communication stablehlo.collective_permute (tensor<1x3x1xf32>) -> (tensor<1x3x1xf32>) permute over (0, 1, 4) share 1.000000e+00, bytes 12 -> 12

// No mesh digit holds the dimension: the run's [3, 16) and then its [0, 3),
// with no communication.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[DATA:.*]]: tensor<16xf32>)
// CHECK-NOT: collective_permute
// CHECK: %[[TILE:.*]] = stablehlo.reshape %[[DATA]] : (tensor<16xf32>) -> tensor<1x16xf32>
// CHECK-DAG: %[[HEAD:.*]] = stablehlo.slice %[[TILE]] [0:1, 0:3]
// CHECK-DAG: %[[REST:.*]] = stablehlo.slice %[[TILE]] [0:1, 3:16]
// CHECK: stablehlo.concatenate %[[REST]], %[[HEAD]], dim = 1
// CHECK-NOT: collective_permute
// CHECK: return
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @rotate_local_dimension(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %x = distributed.Tensor axes(%f : !f16) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "rotate"(%x) axes(%p : !axis.factor_group<16>) roles <([i])->([i]) {i=16}> params {amount = 3, dimension = 0} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 16>], layout = [array<i64>]}],
      outputs = [{dims = [array<i64: 16>], layout = [array<i64>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f16) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// The top digit held on a group of 4, amount 1: each device's block is its
// run's [1, 4) and then the first element of the next block, which every
// device sends to the device before it (device 0 takes device 1's), wrapping
// from device 0 to device 3. One permute of one element.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[DATA:.*]]: tensor<4xf32>)
// CHECK: %[[TILE:.*]] = stablehlo.reshape %[[DATA]] : (tensor<4xf32>) -> tensor<1x4xf32>
// CHECK-NEXT: %[[FIRST:.*]] = stablehlo.slice %[[TILE]] [0:1, 0:1]
// CHECK-NEXT: %[[SENT:.*]] = stablehlo.reshape %[[FIRST]]
// CHECK-NEXT: %[[RECEIVED:.*]] = "stablehlo.collective_permute"(%[[SENT]])
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 3], [1, 0], [2, 1], [3, 2]]>
// CHECK-SAME: distributed.communication = {bytes_in = 4 : i64, bytes_out = 4 : i64, digits = [array<i64: 0, 1, 4>], pattern = "permute", shares = [1.000000e+00]}
// CHECK-NEXT: %[[STRIP:.*]] = stablehlo.reshape %[[RECEIVED]]
// CHECK-NEXT: %[[REST:.*]] = stablehlo.slice %[[TILE]] [0:1, 1:4]
// CHECK-NEXT: %[[ROTATED:.*]] = stablehlo.concatenate %[[REST]], %[[STRIP]], dim = 1
// CHECK-NEXT: %[[RESULT:.*]] = stablehlo.reshape %[[ROTATED]] : (tensor<1x4xf32>) -> tensor<4xf32>
// CHECK-NEXT: return %[[RESULT]]
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
func.func @rotate_held_forward(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %x = distributed.Tensor axes(%f : !f16) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "rotate"(%x) axes(%p : !axis.factor_group<16>) roles <([i])->([i]) {i=16}> params {amount = 1, dimension = 0} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 4>],
      inputs = [{dims = [array<i64: 4, 4>], layout = [array<i64: 0, 0>]}],
      outputs = [{dims = [array<i64: 4, 4>], layout = [array<i64: 0, 0>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f16) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// Amount 15 of 16 is a rotation by 1 the other way: each block is the last
// element of the block before and then its run's [0, 3), so every device
// sends its last element to the device after it, wrapping from device 3 to
// device 0.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK: %[[TILE:.*]] = stablehlo.reshape %{{.*}} : (tensor<4xf32>) -> tensor<1x4xf32>
// CHECK-NEXT: %[[LAST:.*]] = stablehlo.slice %[[TILE]] [0:1, 3:4]
// CHECK-NEXT: %[[SENT:.*]] = stablehlo.reshape %[[LAST]]
// CHECK-NEXT: %[[RECEIVED:.*]] = "stablehlo.collective_permute"(%[[SENT]])
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 1], [1, 2], [2, 3], [3, 0]]>
// CHECK-NEXT: %[[STRIP:.*]] = stablehlo.reshape %[[RECEIVED]]
// CHECK-NEXT: %[[REST:.*]] = stablehlo.slice %[[TILE]] [0:1, 0:3]
// CHECK-NEXT: stablehlo.concatenate %[[STRIP]], %[[REST]], dim = 1
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
func.func @rotate_held_backward(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %x = distributed.Tensor axes(%f : !f16) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "rotate"(%x) axes(%p : !axis.factor_group<16>) roles <([i])->([i]) {i=16}> params {amount = 15, dimension = 0} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 4>],
      inputs = [{dims = [array<i64: 4, 4>], layout = [array<i64: 0, 0>]}],
      outputs = [{dims = [array<i64: 4, 4>], layout = [array<i64: 0, 0>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f16) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// Amount 3 on runs of 4: a strip of 3 elements, still from the next device
// only, and the run's last element before it.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK: %[[TILE:.*]] = stablehlo.reshape %{{.*}} : (tensor<4xf32>) -> tensor<1x4xf32>
// CHECK-NEXT: stablehlo.slice %[[TILE]] [0:1, 0:3]
// CHECK: %[[RECEIVED:.*]] = "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 3], [1, 0], [2, 1], [3, 2]]>
// CHECK-SAME: bytes_in = 12 : i64, bytes_out = 12 : i64
// CHECK-NEXT: %[[STRIP:.*]] = stablehlo.reshape %[[RECEIVED]]
// CHECK-NEXT: %[[REST:.*]] = stablehlo.slice %[[TILE]] [0:1, 3:4]
// CHECK-NEXT: stablehlo.concatenate %[[REST]], %[[STRIP]], dim = 1
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
func.func @rotate_held_wide_strip(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %x = distributed.Tensor axes(%f : !f16) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "rotate"(%x) axes(%p : !axis.factor_group<16>) roles <([i])->([i]) {i=16}> params {amount = 3, dimension = 0} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 4>],
      inputs = [{dims = [array<i64: 4, 4>], layout = [array<i64: 0, 0>]}],
      outputs = [{dims = [array<i64: 4, 4>], layout = [array<i64: 0, 0>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f16) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// An amount of a whole run: each block is the next block, the received strip
// alone.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK: %[[RECEIVED:.*]] = "stablehlo.collective_permute"
// CHECK-SAME: bytes_in = 16 : i64, bytes_out = 16 : i64
// CHECK-NEXT: %[[RESULT:.*]] = stablehlo.reshape %[[RECEIVED]] : (tensor<1x4x1xf32>) -> tensor<4xf32>
// CHECK-NEXT: return %[[RESULT]]
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
func.func @rotate_held_whole_run(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %x = distributed.Tensor axes(%f : !f16) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "rotate"(%x) axes(%p : !axis.factor_group<16>) roles <([i])->([i]) {i=16}> params {amount = 4, dimension = 0} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 4>],
      inputs = [{dims = [array<i64: 4, 4>], layout = [array<i64: 0, 0>]}],
      outputs = [{dims = [array<i64: 4, 4>], layout = [array<i64: 0, 0>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f16) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// Two mesh digits hold the dimension's top two digits: one shift over both,
// in which every device crosses the minor digit and half of them, on a
// carry, the major one.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK: "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 3], [1, 0], [2, 1], [3, 2]]>
// CHECK-SAME: digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], pattern = "permute", shares = [5.000000e-01, 1.000000e+00]
// CHECK-NOT: collective_permute
// CHECK: return
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @rotate_held_two_digits(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %x = distributed.Tensor axes(%f : !f16) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "rotate"(%x) axes(%p : !axis.factor_group<16>) roles <([i])->([i]) {i=16}> params {amount = 1, dimension = 0} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2, 4>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}],
      outputs = [{dims = [array<i64: 2, 2, 4>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f16) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// Digits [local 2, held 4, run 2]: each device holds blocks p and p + 4. The
// strips received from the next device are the right ones except on the
// group's last device, whose blocks' next blocks are the first device's next
// local blocks: it moves the received strips one local block earlier, block 0's
// strip wrapping around to its last block.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK: %[[COORDINATE:.*]] = stablehlo.remainder %{{.*}} : tensor<i64>
// CHECK: %[[BLOCKS:.*]] = stablehlo.reshape %{{.*}} : (tensor<4xf32>) -> tensor<2x2xf32>
// CHECK-NEXT: %[[FIRST:.*]] = stablehlo.slice %[[BLOCKS]] [0:2, 0:1]
// CHECK-NEXT: %[[SENT:.*]] = stablehlo.reshape %[[FIRST]]
// CHECK-NEXT: %[[RECEIVED:.*]] = "stablehlo.collective_permute"(%[[SENT]])
// CHECK-NEXT: %[[LATER:.*]] = stablehlo.slice %[[RECEIVED]] [1:2, 0:1, 0:1]
// CHECK-NEXT: %[[WRAPPED:.*]] = stablehlo.slice %[[RECEIVED]] [0:1, 0:1, 0:1]
// CHECK-NEXT: %[[MOVED:.*]] = stablehlo.concatenate %[[LATER]], %[[WRAPPED]], dim = 0
// CHECK-NEXT: %[[LAST_DEVICE:.*]] = stablehlo.constant dense<3> : tensor<i64>
// CHECK-NEXT: %[[AT_END:.*]] = stablehlo.compare EQ, %[[COORDINATE]], %[[LAST_DEVICE]]
// CHECK-NEXT: %[[STRIPS:.*]] = stablehlo.select %[[AT_END]], %[[MOVED]], %[[RECEIVED]]
// CHECK-NEXT: %[[STRIP:.*]] = stablehlo.reshape %[[STRIPS]]
// CHECK-NEXT: %[[REST:.*]] = stablehlo.slice %[[BLOCKS]] [0:2, 1:2]
// CHECK-NEXT: stablehlo.concatenate %[[REST]], %[[STRIP]], dim = 1
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
func.func @rotate_strided_blocks(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %x = distributed.Tensor axes(%f : !f16) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "rotate"(%x) axes(%p : !axis.factor_group<16>) roles <([i])->([i]) {i=16}> params {amount = 1, dimension = 0} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 4>],
      inputs = [{dims = [array<i64: 2, 4, 2>], layout = [array<i64: 0, 1>]}],
      outputs = [{dims = [array<i64: 2, 4, 2>], layout = [array<i64: 0, 1>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f16) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A batch dimension held by mesh digit 1 rides along after the run, without
// a transpose: the strip carries it, and the permute crosses mesh digit 0
// alone.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-NOT: stablehlo.transpose
// CHECK: "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 2], [1, 3], [2, 0], [3, 1]]>
// CHECK-SAME: digits = [array<i64: 0, 1, 2>]
// CHECK-NOT: stablehlo.transpose
// CHECK: return
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
!b4 = !distributed.logical_mesh_axis<4>
!g4 = !axis.axis_factor<!b4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @rotate_batch_held(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %b = distributed.LogicalMeshAxes 4 : !b4
  %fb = axis.factor %b : !distributed.logical_mesh_axis<4><4, 1>
  %pb = axis.product(%fb : !g4)
  %x = distributed.Tensor axes(%f : !f16, %fb : !g4) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "rotate"(%x) axes(%p : !axis.factor_group<16>, %pb : !axis.factor_group<4>) roles <([i, j])->([i, j]) {i=16, j=4}> params {amount = 1, dimension = 0} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 8>, array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 1, 0>]}],
      outputs = [{dims = [array<i64: 2, 8>, array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 1, 0>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f16, %fb : !g4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}


// -----

// Digits [local 4, held 2, run 2]: each device holds blocks 2 l + p, so device
// 0's next blocks are device 1's, and device 1's next blocks are device 0's
// next local blocks. Device 1 moves the received strips one local block
// earlier: blocks [1, 4) and then block 0, wrapping.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK: %[[COORDINATE:.*]] = stablehlo.remainder %{{.*}} : tensor<i64>
// CHECK: %[[RECEIVED:.*]] = "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 1], [1, 0]]>
// CHECK-NEXT: %[[LATER:.*]] = stablehlo.slice %[[RECEIVED]] [1:4, 0:1, 0:1]
// CHECK-NEXT: %[[WRAPPED:.*]] = stablehlo.slice %[[RECEIVED]] [0:1, 0:1, 0:1]
// CHECK-NEXT: %[[MOVED:.*]] = stablehlo.concatenate %[[LATER]], %[[WRAPPED]], dim = 0
// CHECK-NEXT: %[[LAST_DEVICE:.*]] = stablehlo.constant dense<1> : tensor<i64>
// CHECK-NEXT: %[[AT_END:.*]] = stablehlo.compare EQ, %[[COORDINATE]], %[[LAST_DEVICE]]
// CHECK-NEXT: stablehlo.select %[[AT_END]], %[[MOVED]], %[[RECEIVED]]
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @rotate_pair_four_local_blocks(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %x = distributed.Tensor axes(%f : !f16) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "rotate"(%x) axes(%p : !axis.factor_group<16>) roles <([i])->([i]) {i=16}> params {amount = 1, dimension = 0} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 4, 2, 2>], layout = [array<i64: 0, 1>]}],
      outputs = [{dims = [array<i64: 4, 2, 2>], layout = [array<i64: 0, 1>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f16) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// The same layout rotated by N - 1: device 1's previous blocks are device 0's,
// and device 0 moves the strips it received from device 1 one local block
// later: block 3 and then blocks [0, 3).
// CHECK-LABEL: func.func private @main_per_device(
// CHECK: %[[COORDINATE:.*]] = stablehlo.remainder %{{.*}} : tensor<i64>
// CHECK: %[[RECEIVED:.*]] = "stablehlo.collective_permute"
// CHECK-NEXT: %[[WRAPPED:.*]] = stablehlo.slice %[[RECEIVED]] [3:4, 0:1, 0:1]
// CHECK-NEXT: %[[EARLIER:.*]] = stablehlo.slice %[[RECEIVED]] [0:3, 0:1, 0:1]
// CHECK-NEXT: %[[MOVED:.*]] = stablehlo.concatenate %[[WRAPPED]], %[[EARLIER]], dim = 0
// CHECK-NEXT: %[[FIRST_DEVICE:.*]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK-NEXT: %[[AT_START:.*]] = stablehlo.compare EQ, %[[COORDINATE]], %[[FIRST_DEVICE]]
// CHECK-NEXT: stablehlo.select %[[AT_START]], %[[MOVED]], %[[RECEIVED]]
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @rotate_pair_four_local_blocks_backward(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %x = distributed.Tensor axes(%f : !f16) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "rotate"(%x) axes(%p : !axis.factor_group<16>) roles <([i])->([i]) {i=16}> params {amount = 15, dimension = 0} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 4, 2, 2>], layout = [array<i64: 0, 1>]}],
      outputs = [{dims = [array<i64: 4, 2, 2>], layout = [array<i64: 0, 1>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f16) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// Digits [local 2, held 4, run 2] rotated by N - 1: the group's first device,
// not its last, moves the strips it received from the device before one local
// block later.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK: %[[COORDINATE:.*]] = stablehlo.remainder %{{.*}} : tensor<i64>
// CHECK: %[[RECEIVED:.*]] = "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 1], [1, 2], [2, 3], [3, 0]]>
// CHECK-NEXT: %[[WRAPPED:.*]] = stablehlo.slice %[[RECEIVED]] [1:2, 0:1, 0:1]
// CHECK-NEXT: %[[EARLIER:.*]] = stablehlo.slice %[[RECEIVED]] [0:1, 0:1, 0:1]
// CHECK-NEXT: %[[MOVED:.*]] = stablehlo.concatenate %[[WRAPPED]], %[[EARLIER]], dim = 0
// CHECK-NEXT: %[[FIRST_DEVICE:.*]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK-NEXT: %[[AT_START:.*]] = stablehlo.compare EQ, %[[COORDINATE]], %[[FIRST_DEVICE]]
// CHECK-NEXT: stablehlo.select %[[AT_START]], %[[MOVED]], %[[RECEIVED]]
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
func.func @rotate_strided_blocks_backward(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %x = distributed.Tensor axes(%f : !f16) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "rotate"(%x) axes(%p : !axis.factor_group<16>) roles <([i])->([i]) {i=16}> params {amount = 15, dimension = 0} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 4>],
      inputs = [{dims = [array<i64: 2, 4, 2>], layout = [array<i64: 0, 1>]}],
      outputs = [{dims = [array<i64: 2, 4, 2>], layout = [array<i64: 0, 1>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f16) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// The rotated dimension in place between batch dimensions on both sides
// (dimension 1 of [2, 16, 4], its top digit held on a group of 4): the tile is
// already in blocked form [batch before, blocks, run, batch after], so only
// the strip is transposed, and the run is sliced and concatenated along
// dimension 2.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[DATA:.*]]: tensor<2x4x4xf32>)
// CHECK: %[[TILE:.*]] = stablehlo.reshape %[[DATA]] : (tensor<2x4x4xf32>) -> tensor<2x1x4x4xf32>
// CHECK-NEXT: stablehlo.slice %[[TILE]] [0:2, 0:1, 0:1, 0:4]
// CHECK: "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 3], [1, 0], [2, 1], [3, 2]]>
// CHECK: %[[STRIP:.*]] = stablehlo.transpose
// CHECK-NEXT: %[[REST:.*]] = stablehlo.slice %[[TILE]] [0:2, 0:1, 1:4, 0:4]
// CHECK-NEXT: %[[ROTATED:.*]] = stablehlo.concatenate %[[REST]], %[[STRIP]], dim = 2
// CHECK-NEXT: %[[RESULT:.*]] = stablehlo.reshape %[[ROTATED]] : (tensor<2x1x4x4xf32>) -> tensor<2x4x4xf32>
// CHECK-NEXT: return %[[RESULT]]
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
!b2 = !distributed.logical_mesh_axis<2>
!g2 = !axis.axis_factor<!b2, 2, 1>
!c4 = !distributed.logical_mesh_axis<4>
!h4 = !axis.axis_factor<!c4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
func.func @rotate_inner_dimension_held(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %b = distributed.LogicalMeshAxes 2 : !b2
  %fb = axis.factor %b : !distributed.logical_mesh_axis<2><2, 1>
  %pb = axis.product(%fb : !g2)
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %c = distributed.LogicalMeshAxes 4 : !c4
  %fc = axis.factor %c : !distributed.logical_mesh_axis<4><4, 1>
  %pc = axis.product(%fc : !h4)
  %x = distributed.Tensor axes(%fb : !g2, %f : !f16, %fc : !h4) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "rotate"(%x) axes(%pb : !axis.factor_group<2>, %p : !axis.factor_group<16>, %pc : !axis.factor_group<4>) roles <([i, j, k])->([i, j, k]) {i=2, j=16, k=4}> params {amount = 1, dimension = 1} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 4>],
      inputs = [{dims = [array<i64: 2>, array<i64: 4, 4>, array<i64: 4>], layout = [array<i64: 1, 0>]}],
      outputs = [{dims = [array<i64: 2>, array<i64: 4, 4>, array<i64: 4>], layout = [array<i64: 1, 0>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%fb : !g2, %f : !f16, %fc : !h4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// Mesh digit 1 holds the rotated dimension's major digit and mesh digit 0
// its minor one, against the mesh's order: block 2 * m1 + m0 is on device
// 2 * m0 + m1, so blocks 0..3 are on devices 0, 2, 1, 3. Each block's first
// element goes to the block before it: block 1 (device 2) to block 0 (device
// 0), block 2 (device 1) to block 1 (device 2), block 3 (device 3) to block 2
// (device 1) and block 0 (device 0) to block 3 (device 3).
// CHECK-LABEL: func.func private @main_per_device(
// CHECK: "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 3], [1, 2], [2, 0], [3, 1]]>
// CHECK-NOT: collective_permute
// CHECK: return
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
!b3 = !distributed.logical_mesh_axis<3>
!g3 = !axis.axis_factor<!b3, 3, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @rotate_held_digits_swapped(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %b = distributed.LogicalMeshAxes 3 : !b3
  %fb = axis.factor %b : !distributed.logical_mesh_axis<3><3, 1>
  %pb = axis.product(%fb : !g3)
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %x = distributed.Tensor axes(%fb : !g3, %f : !f16) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "rotate"(%x) axes(%pb : !axis.factor_group<3>, %p : !axis.factor_group<16>) roles <([i, j])->([i, j]) {i=3, j=16}> params {amount = 1, dimension = 1} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 3>, array<i64: 2, 2, 4>], layout = [array<i64: 1, 1>, array<i64: 1, 0>]}],
      outputs = [{dims = [array<i64: 3>, array<i64: 2, 2, 4>], layout = [array<i64: 1, 1>, array<i64: 1, 0>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%fb : !g3, %f : !f16) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// Digits [local 4, held 2, held 2, run 2] with a batch dimension of 5 after
// the rotated one, which the strips carry in place: device d holds blocks
// 4 * l + d. Device d < 3 takes its strips from device d + 1; device 3 takes
// device 0's, whose local block l + 1 is its block l's next, block 0's
// wrapping around to its last.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[DATA:.*]]: tensor<8x5xf32>)
// CHECK-NOT: stablehlo.transpose
// CHECK: %[[BLOCKS:.*]] = stablehlo.reshape %[[DATA]] : (tensor<8x5xf32>) -> tensor<4x2x5xf32>
// CHECK-NOT: stablehlo.transpose
// CHECK: %[[FIRST:.*]] = stablehlo.slice %[[BLOCKS]] [0:4, 0:1, 0:5]
// CHECK-NEXT: %[[RECEIVED:.*]] = "stablehlo.collective_permute"(%[[FIRST]])
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 3], [1, 0], [2, 1], [3, 2]]>
// CHECK-NEXT: %[[LATER:.*]] = stablehlo.slice %[[RECEIVED]] [1:4, 0:1, 0:5]
// CHECK-NEXT: %[[WRAPPED:.*]] = stablehlo.slice %[[RECEIVED]] [0:1, 0:1, 0:5]
// CHECK-NEXT: %[[MOVED:.*]] = stablehlo.concatenate %[[LATER]], %[[WRAPPED]], dim = 0
// CHECK: %[[COORDINATE:.*]] = stablehlo.add
// CHECK-NEXT: %[[LAST_DEVICE:.*]] = stablehlo.constant dense<3> : tensor<i64>
// CHECK-NEXT: %[[AT_END:.*]] = stablehlo.compare EQ, %[[COORDINATE]], %[[LAST_DEVICE]]
// CHECK-NEXT: %[[STRIPS:.*]] = stablehlo.select %[[AT_END]], %[[MOVED]], %[[RECEIVED]]
// CHECK-NEXT: %[[REST:.*]] = stablehlo.slice %[[BLOCKS]] [0:4, 1:2, 0:5]
// CHECK-NEXT: stablehlo.concatenate %[[REST]], %[[STRIPS]], dim = 1
// CHECK-NOT: stablehlo.transpose
// CHECK: return
!a32 = !distributed.logical_mesh_axis<32>
!f32a = !axis.axis_factor<!a32, 32, 1>
!c5 = !distributed.logical_mesh_axis<5>
!h5 = !axis.axis_factor<!c5, 5, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @rotate_batch_after_local_blocks(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 32 : !a32
  %f = axis.factor %a : !distributed.logical_mesh_axis<32><32, 1>
  %p = axis.product(%f : !f32a)
  %c = distributed.LogicalMeshAxes 5 : !c5
  %fc = axis.factor %c : !distributed.logical_mesh_axis<5><5, 1>
  %pc = axis.product(%fc : !h5)
  %x = distributed.Tensor axes(%f : !f32a, %fc : !h5) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "rotate"(%x) axes(%p : !axis.factor_group<32>, %pc : !axis.factor_group<5>) roles <([i, j])->([i, j]) {i=32, j=5}> params {amount = 1, dimension = 0} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 4, 2, 2, 2>, array<i64: 5>], layout = [array<i64: 0, 1>, array<i64: 0, 2>]}],
      outputs = [{dims = [array<i64: 4, 2, 2, 2>, array<i64: 5>], layout = [array<i64: 0, 1>, array<i64: 0, 2>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f32a, %fc : !h5) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A hole, digits [held m0, local, held m2, run 4], amount 1: level 1's strip
// enters where level 0's strips move one local block earlier.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-NOT: distributed.Collective
// CHECK: %[[TOP:.*]] = "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 5], [2, 7], [4, 1], [6, 3]]>
// CHECK-SAME: bytes_in = 4 : i64, bytes_out = 4 : i64, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], pattern = "permute", shares = [5.000000e-01, 5.000000e-01]
// CHECK-NEXT: %[[RECEIVED:.*]] = "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 1], [1, 0], [2, 3], [3, 2], [4, 5], [5, 4], [6, 7], [7, 6]]>
// CHECK-SAME: bytes_in = 8 : i64
// CHECK-NEXT: %[[LATER:.*]] = stablehlo.slice %[[RECEIVED]] [1:2, 0:1, 0:1]
// CHECK-NEXT: %[[MOVED:.*]] = stablehlo.concatenate %[[LATER]], %[[TOP]], dim = 0
// CHECK: stablehlo.select %{{.*}}, %[[MOVED]], %[[RECEIVED]]
// CHECK-NOT: collective_permute
// CHECK-NOT: distributed.Collective
// CHECK: return
!a32 = !distributed.logical_mesh_axis<32>
!f32 = !axis.axis_factor<!a32, 32, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>]
func.func @rotate_hole(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 32 : !a32
  %f = axis.factor %a : !distributed.logical_mesh_axis<32><32, 1>
  %p = axis.product(%f : !f32)
  %x = distributed.Tensor axes(%f : !f32) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "rotate"(%x) axes(%p : !axis.factor_group<32>) roles <([i])->([i]) {i=32}> params {amount = 1, dimension = 0} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2, 2, 4>], layout = [array<i64: 0, 0>, array<i64>, array<i64: 0, 2>]}],
      outputs = [{dims = [array<i64: 2, 2, 2, 4>], layout = [array<i64: 0, 0>, array<i64>, array<i64: 0, 2>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f32) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// Two holes, amount 63 of 64: one forward shift per run of held digits.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-NOT: distributed.Collective
// CHECK: "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[3, 4], [7, 0]]>
// CHECK-SAME: bytes_in = 4 : i64
// CHECK: "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[1, 2], [3, 0], [5, 6], [7, 4]]>
// CHECK-SAME: bytes_in = 8 : i64
// CHECK: "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 1], [1, 0], [2, 3], [3, 2], [4, 5], [5, 4], [6, 7], [7, 6]]>
// CHECK-SAME: bytes_in = 16 : i64
// CHECK-NOT: collective_permute
// CHECK-NOT: distributed.Collective
// CHECK: return
!a64 = !distributed.logical_mesh_axis<64>
!f64 = !axis.axis_factor<!a64, 64, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>]
func.func @rotate_two_holes_backward(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 64 : !a64
  %f = axis.factor %a : !distributed.logical_mesh_axis<64><64, 1>
  %p = axis.product(%f : !f64)
  %x = distributed.Tensor axes(%f : !f64) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "rotate"(%x) axes(%p : !axis.factor_group<64>) roles <([i])->([i]) {i=64}> params {amount = 63, dimension = 0} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2, 2, 2, 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 2>, array<i64: 0, 4>]}],
      outputs = [{dims = [array<i64: 2, 2, 2, 2, 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 2>, array<i64: 0, 4>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f64) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A local digit above the top held one: the top level's strips wrap along it.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-NOT: distributed.Collective
// CHECK: %[[TOP:.*]] = "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 6], [1, 7], [4, 2], [5, 3]]>
// CHECK-SAME: bytes_in = 16 : i64
// CHECK-NEXT: %[[LATER:.*]] = stablehlo.slice %[[TOP]] [1:2, 0:2, 0:1]
// CHECK-NEXT: %[[WRAPPED:.*]] = stablehlo.slice %[[TOP]] [0:1, 0:2, 0:1]
// CHECK-NEXT: stablehlo.concatenate %[[LATER]], %[[WRAPPED]], dim = 0
// CHECK: "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 2], [1, 3], [2, 0], [3, 1], [4, 6], [5, 7], [6, 4], [7, 5]]>
// CHECK-SAME: bytes_in = 32 : i64
// CHECK-NOT: collective_permute
// CHECK-NOT: distributed.Collective
// CHECK: return
!a64 = !distributed.logical_mesh_axis<64>
!f64 = !axis.axis_factor<!a64, 64, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>]
func.func @rotate_hole_local_top(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 64 : !a64
  %f = axis.factor %a : !distributed.logical_mesh_axis<64><64, 1>
  %p = axis.product(%f : !f64)
  %x = distributed.Tensor axes(%f : !f64) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "rotate"(%x) axes(%p : !axis.factor_group<64>) roles <([i])->([i]) {i=64}> params {amount = 2, dimension = 0} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2, 2, 2, 4>], layout = [array<i64: 0, 1>, array<i64: 0, 3>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2, 2, 2, 4>], layout = [array<i64: 0, 1>, array<i64: 0, 3>, array<i64>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f64) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// Two held digits below the hole: level 1 is carried from m1 m2.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-NOT: distributed.Collective
// CHECK: "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 7], [4, 3]]>
// CHECK-SAME: shares = [2.500000e-01, 2.500000e-01, 2.500000e-01]
// CHECK: "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 3], [1, 0], [2, 1], [3, 2], [4, 7], [5, 4], [6, 5], [7, 6]]>
// CHECK-NOT: collective_permute
// CHECK-NOT: distributed.Collective
// CHECK: return
!a64 = !distributed.logical_mesh_axis<64>
!f64 = !axis.axis_factor<!a64, 64, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>]
func.func @rotate_hole_major_end(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 64 : !a64
  %f = axis.factor %a : !distributed.logical_mesh_axis<64><64, 1>
  %p = axis.product(%f : !f64)
  %x = distributed.Tensor axes(%f : !f64) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "rotate"(%x) axes(%p : !axis.factor_group<64>) roles <([i])->([i]) {i=64}> params {amount = 1, dimension = 0} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2, 2, 2, 4>], layout = [array<i64: 0, 0>, array<i64: 0, 2>, array<i64: 0, 3>]}],
      outputs = [{dims = [array<i64: 2, 2, 2, 2, 4>], layout = [array<i64: 0, 0>, array<i64: 0, 2>, array<i64: 0, 3>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f64) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
