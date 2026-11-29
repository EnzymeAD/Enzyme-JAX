// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-lower-grammar-term %s | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --distributed-lower-grammar-term=print-parts %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PARTS

// test_shift shifts its tensor cyclically by one along dimension 0. A device
// whose dimension 0 is held receives the last row of the previous block from
// the previous device of the digits holding it: a collective_permute whose
// pairs the pass checks against its distributed.communication summary.

// One axis of 2 holding the major digit of dimension 0: the two devices swap
// their last rows, crossing the one digit on every device.
// CHECK-LABEL: func.func private @main_per_device
// CHECK-SAME: (%[[LOCAL:.*]]: tensor<2x2xf32>)
// CHECK: %[[LAST:.*]] = stablehlo.slice %[[LOCAL]] [1:2, 0:2]
// CHECK: %[[RECEIVED:.*]] = "stablehlo.collective_permute"(%[[LAST]])
// CHECK-SAME: channel_handle = #stablehlo.channel_handle<handle = {{[0-9]+}}, type = 0>
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 1], [1, 0]]> : tensor<2x2xi64>
// CHECK-SAME: distributed.communication = {bytes_in = 8 : i64, bytes_out = 8 : i64, digits = [array<i64: 0, 1, 2>], pattern = "permute", shares = [1.000000e+00]}
// CHECK: %[[FIRST:.*]] = stablehlo.slice %[[LOCAL]] [0:1, 0:2]
// CHECK: stablehlo.concatenate %[[RECEIVED]], %[[FIRST]], dim = 0
// PARTS: part stablehlo.slice
// PARTS-NEXT: part communication stablehlo.collective_permute (tensor<1x2xf32>) -> (tensor<1x2xf32>) permute over (0, 1, 2) share 1.000000e+00, bytes 8 -> 8
// PARTS-NEXT: part stablehlo.slice
// PARTS-NEXT: part stablehlo.concatenate
!a4 = !distributed.logical_mesh_axis<4>
!a2 = !distributed.logical_mesh_axis<2>
!f4 = !axis.axis_factor<!a4, 4, 1>
!f2 = !axis.axis_factor<!a2, 2, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @shift_one_axis(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 4 : !a4
  %b = distributed.LogicalMeshAxes 2 : !a2
  %af = axis.factor %a : !distributed.logical_mesh_axis<4><4, 1>
  %bf = axis.factor %b : !distributed.logical_mesh_axis<2><2, 1>
  %ai = axis.product(%af : !f4)
  %bi = axis.product(%bf : !f2)
  %x = distributed.Tensor axes(%af : !f4, %bf : !f2) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "test_shift"(%x) axes(%ai : !axis.factor_group<4>, %bi : !axis.factor_group<2>) roles <([i, j])->([i, j]) {i=4, j=2}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 2>], layout = [array<i64: 0, 0>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 2>], layout = [array<i64: 0, 0>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%af : !f4, %bf : !f2) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// Dimension 0 held by two digits on two axes, axis 0 major: the shift runs
// over the four blocks in order, so every device crosses axis 1's digit and
// only the carries (from blocks 1 and 3) cross axis 0's, half the devices.
// CHECK-LABEL: func.func private @main_per_device
// CHECK: "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 1], [1, 2], [2, 3], [3, 0]]> : tensor<4x2xi64>
// CHECK-SAME: distributed.communication = {bytes_in = 32 : i64, bytes_out = 32 : i64, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], pattern = "permute", shares = [5.000000e-01, 1.000000e+00]}
// PARTS: part communication stablehlo.collective_permute (tensor<1x8xf32>) -> (tensor<1x8xf32>) permute over (0, 1, 2) share 5.000000e-01, (1, 1, 2) share 1.000000e+00, bytes 32 -> 32
!a8 = !distributed.logical_mesh_axis<8>
!b8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
!g8 = !axis.axis_factor<!b8, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @shift_two_axes_carry(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a8
  %b = distributed.LogicalMeshAxes 8 : !b8
  %af = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %bf = axis.factor %b : !distributed.logical_mesh_axis<8><8, 1>
  %ai = axis.product(%af : !f8)
  %bi = axis.product(%bf : !g8)
  %x = distributed.Tensor axes(%af : !f8, %bf : !g8) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "test_shift"(%x) axes(%ai : !axis.factor_group<8>, %bi : !axis.factor_group<8>) roles <([i, j])->([i, j]) {i=8, j=8}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}],
      outputs = [{dims = [array<i64: 2, 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%af : !f8, %bf : !g8) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// Dimension 0 local, dimension 1 held: the shift is a local rotate, with no
// communication.
// CHECK-LABEL: func.func private @main_per_device
// CHECK-SAME: (%[[LOCAL:.*]]: tensor<4x1xf32>)
// CHECK-NOT: collective_permute
// CHECK: %[[LAST:.*]] = stablehlo.slice %[[LOCAL]] [3:4, 0:1]
// CHECK: %[[FIRST:.*]] = stablehlo.slice %[[LOCAL]] [0:3, 0:1]
// CHECK: stablehlo.concatenate %[[LAST]], %[[FIRST]], dim = 0
// CHECK-NOT: collective_permute
// CHECK-LABEL: func.func @main
// PARTS-NOT: part communication
!a4 = !distributed.logical_mesh_axis<4>
!a2 = !distributed.logical_mesh_axis<2>
!f4 = !axis.axis_factor<!a4, 4, 1>
!f2 = !axis.axis_factor<!a2, 2, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @shift_local(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 4 : !a4
  %b = distributed.LogicalMeshAxes 2 : !a2
  %af = axis.factor %a : !distributed.logical_mesh_axis<4><4, 1>
  %bf = axis.factor %b : !distributed.logical_mesh_axis<2><2, 1>
  %ai = axis.product(%af : !f4)
  %bi = axis.product(%bf : !f2)
  %x = distributed.Tensor axes(%af : !f4, %bf : !f2) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "test_shift"(%x) axes(%ai : !axis.factor_group<4>, %bi : !axis.factor_group<2>) roles <([i, j])->([i, j]) {i=4, j=2}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 4>, array<i64: 2>], layout = [array<i64: 1, 0>]}],
      outputs = [{dims = [array<i64: 4>, array<i64: 2>], layout = [array<i64: 1, 0>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%af : !f4, %bf : !f2) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
