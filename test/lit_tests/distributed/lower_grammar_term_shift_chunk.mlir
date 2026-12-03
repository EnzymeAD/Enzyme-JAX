// RUN: enzymexlamlir-opt --verify-each --split-input-file --distributed-lower-grammar-term %s | FileCheck %s

// test_shift lowered as one chunk of 2 along dimension 1, on a chunk mesh that
// numbers its 8 devices id·2 + j over the real mesh's 4. The permute's pairs
// name the real devices, and the pass checks them against its summary on the
// real mesh: dimension 0 held by both axes, so the shift runs over the four
// real blocks in order.
// CHECK-LABEL: func.func private @main_per_device
// CHECK: "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 1], [1, 2], [2, 3], [3, 0]]> : tensor<4x2xi64>
// CHECK-SAME: bytes_in = 8 : i64
!a8 = !distributed.logical_mesh_axis<8>
!a4 = !distributed.logical_mesh_axis<4>
!f8 = !axis.axis_factor<!a8, 8, 1>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @shift_chunk(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a8
  %b = distributed.LogicalMeshAxes 4 : !a4
  %af = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %bf = axis.factor %b : !distributed.logical_mesh_axis<4><4, 1>
  %ai = axis.product(%af : !f8)
  %bi = axis.product(%bf : !f4)
  %x = distributed.Tensor axes(%af : !f8, %bf : !f4) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "test_shift"(%x) axes(%ai : !axis.factor_group<8>, %bi : !axis.factor_group<4>) roles <([i, j])->([i, j]) {i=8, j=4}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2, 2>, array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}],
      outputs = [{dims = [array<i64: 2, 2, 2>, array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}]},
    distributed.term_chunk = {extents = array<i64: 2>, index = 1, inputs = [array<i64: 1, 0>], outputs = [array<i64: 1, 0>]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%af : !f8, %bf : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// test_shift lowered as chunk 3 of 4 along dimension 1's two digits of 2,
// taken from the major end at extents [2, 2]: the chunk axis is cut 2·2, the
// minor part of the partition id `id·4 + 3`: the two real axes decode at id
// strides 8 and 4, the chunk digits at 2 and 1. The shift moves a quarter of
// the tile.
// CHECK-LABEL: func.func private @main_per_device
// CHECK: stablehlo.partition_id
// CHECK-NEXT: %[[FOUR_CHUNKS:.*]] = stablehlo.constant dense<4> : tensor<ui32>
// CHECK-NEXT: %[[SCALED4:.*]] = stablehlo.multiply %{{.*}}, %[[FOUR_CHUNKS]]
// CHECK-NEXT: %[[INDEX3:.*]] = stablehlo.constant dense<3> : tensor<ui32>
// CHECK-NEXT: stablehlo.add %[[SCALED4]], %[[INDEX3]]
// CHECK: %[[FOUR_ID:.*]] = stablehlo.convert
// CHECK: %[[FOUR_STRIDE0:.*]] = stablehlo.constant dense<8> : tensor<i64>
// CHECK-NEXT: %[[FOUR_EXTENT0:.*]] = stablehlo.constant dense<2> : tensor<i64>
// CHECK-NEXT: %[[FOUR_QUOTIENT0:.*]] = stablehlo.divide %[[FOUR_ID]], %[[FOUR_STRIDE0]]
// CHECK-NEXT: stablehlo.remainder %[[FOUR_QUOTIENT0]], %[[FOUR_EXTENT0]]
// CHECK-NEXT: %[[FOUR_STRIDE1:.*]] = stablehlo.constant dense<4> : tensor<i64>
// CHECK-NEXT: %[[FOUR_EXTENT1:.*]] = stablehlo.constant dense<2> : tensor<i64>
// CHECK-NEXT: %[[FOUR_QUOTIENT1:.*]] = stablehlo.divide %[[FOUR_ID]], %[[FOUR_STRIDE1]]
// CHECK-NEXT: stablehlo.remainder %[[FOUR_QUOTIENT1]], %[[FOUR_EXTENT1]]
// CHECK-NEXT: %[[FOUR_STRIDE2:.*]] = stablehlo.constant dense<2> : tensor<i64>
// CHECK-NEXT: %[[FOUR_EXTENT2:.*]] = stablehlo.constant dense<2> : tensor<i64>
// CHECK-NEXT: %[[FOUR_QUOTIENT2:.*]] = stablehlo.divide %[[FOUR_ID]], %[[FOUR_STRIDE2]]
// CHECK-NEXT: stablehlo.remainder %[[FOUR_QUOTIENT2]], %[[FOUR_EXTENT2]]
// CHECK-NEXT: %[[FOUR_STRIDE3:.*]] = stablehlo.constant dense<1> : tensor<i64>
// CHECK-NEXT: %[[FOUR_EXTENT3:.*]] = stablehlo.constant dense<2> : tensor<i64>
// CHECK-NEXT: %[[FOUR_QUOTIENT3:.*]] = stablehlo.divide %[[FOUR_ID]], %[[FOUR_STRIDE3]]
// CHECK-NEXT: stablehlo.remainder %[[FOUR_QUOTIENT3]], %[[FOUR_EXTENT3]]
// CHECK: "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 1], [1, 2], [2, 3], [3, 0]]> : tensor<4x2xi64>
// CHECK-SAME: bytes_in = 4 : i64
!a8 = !distributed.logical_mesh_axis<8>
!a4 = !distributed.logical_mesh_axis<4>
!f8 = !axis.axis_factor<!a8, 8, 1>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @shift_chunk_two_digits(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a8
  %b = distributed.LogicalMeshAxes 4 : !a4
  %af = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %bf = axis.factor %b : !distributed.logical_mesh_axis<4><4, 1>
  %ai = axis.product(%af : !f8)
  %bi = axis.product(%bf : !f4)
  %x = distributed.Tensor axes(%af : !f8, %bf : !f4) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "test_shift"(%x) axes(%ai : !axis.factor_group<8>, %bi : !axis.factor_group<4>) roles <([i, j])->([i, j]) {i=8, j=4}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2, 2>, array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}],
      outputs = [{dims = [array<i64: 2, 2, 2>, array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}]},
    distributed.term_chunk = {extents = array<i64: 2, 2>, index = 3, inputs = [array<i64: 1, 0>], outputs = [array<i64: 1, 0>]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%af : !f8, %bf : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// test_shift lowered as chunk 5 of 6 along dimension 1's digits 3 and 2, at
// extents [3, 2]: the chunk axis is cut 3·2, the digit of 3 at id stride 2,
// the real axes at 12 and 6.
// CHECK-LABEL: func.func private @main_per_device
// CHECK: stablehlo.partition_id
// CHECK-NEXT: %[[SIX_CHUNKS:.*]] = stablehlo.constant dense<6> : tensor<ui32>
// CHECK-NEXT: %[[SCALED6:.*]] = stablehlo.multiply %{{.*}}, %[[SIX_CHUNKS]]
// CHECK-NEXT: %[[INDEX5:.*]] = stablehlo.constant dense<5> : tensor<ui32>
// CHECK-NEXT: stablehlo.add %[[SCALED6]], %[[INDEX5]]
// CHECK: %[[SIX_ID:.*]] = stablehlo.convert
// CHECK: %[[SIX_STRIDE0:.*]] = stablehlo.constant dense<12> : tensor<i64>
// CHECK-NEXT: %[[SIX_EXTENT0:.*]] = stablehlo.constant dense<2> : tensor<i64>
// CHECK-NEXT: %[[SIX_QUOTIENT0:.*]] = stablehlo.divide %[[SIX_ID]], %[[SIX_STRIDE0]]
// CHECK-NEXT: stablehlo.remainder %[[SIX_QUOTIENT0]], %[[SIX_EXTENT0]]
// CHECK-NEXT: %[[SIX_STRIDE1:.*]] = stablehlo.constant dense<6> : tensor<i64>
// CHECK-NEXT: %[[SIX_EXTENT1:.*]] = stablehlo.constant dense<2> : tensor<i64>
// CHECK-NEXT: %[[SIX_QUOTIENT1:.*]] = stablehlo.divide %[[SIX_ID]], %[[SIX_STRIDE1]]
// CHECK-NEXT: stablehlo.remainder %[[SIX_QUOTIENT1]], %[[SIX_EXTENT1]]
// CHECK-NEXT: %[[SIX_STRIDE2:.*]] = stablehlo.constant dense<2> : tensor<i64>
// CHECK-NEXT: %[[SIX_EXTENT2:.*]] = stablehlo.constant dense<3> : tensor<i64>
// CHECK-NEXT: %[[SIX_QUOTIENT2:.*]] = stablehlo.divide %[[SIX_ID]], %[[SIX_STRIDE2]]
// CHECK-NEXT: stablehlo.remainder %[[SIX_QUOTIENT2]], %[[SIX_EXTENT2]]
// CHECK-NEXT: %[[SIX_STRIDE3:.*]] = stablehlo.constant dense<1> : tensor<i64>
// CHECK-NEXT: %[[SIX_EXTENT3:.*]] = stablehlo.constant dense<2> : tensor<i64>
// CHECK-NEXT: %[[SIX_QUOTIENT3:.*]] = stablehlo.divide %[[SIX_ID]], %[[SIX_STRIDE3]]
// CHECK-NEXT: stablehlo.remainder %[[SIX_QUOTIENT3]], %[[SIX_EXTENT3]]
// CHECK: "stablehlo.collective_permute"
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 1], [1, 2], [2, 3], [3, 0]]> : tensor<4x2xi64>
!a8 = !distributed.logical_mesh_axis<8>
!a6 = !distributed.logical_mesh_axis<6>
!f8 = !axis.axis_factor<!a8, 8, 1>
!f6 = !axis.axis_factor<!a6, 6, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @shift_chunk_digits_3_2(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a8
  %b = distributed.LogicalMeshAxes 6 : !a6
  %af = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %bf = axis.factor %b : !distributed.logical_mesh_axis<6><6, 1>
  %ai = axis.product(%af : !f8)
  %bi = axis.product(%bf : !f6)
  %x = distributed.Tensor axes(%af : !f8, %bf : !f6) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "test_shift"(%x) axes(%ai : !axis.factor_group<8>, %bi : !axis.factor_group<6>) roles <([i, j])->([i, j]) {i=8, j=6}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2, 2>, array<i64: 3, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}],
      outputs = [{dims = [array<i64: 2, 2, 2>, array<i64: 3, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}]},
    distributed.term_chunk = {extents = array<i64: 3, 2>, index = 5, inputs = [array<i64: 1, 0>], outputs = [array<i64: 1, 0>]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%af : !f8, %bf : !f6) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
