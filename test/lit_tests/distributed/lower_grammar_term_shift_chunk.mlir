// RUN: enzymexlamlir-opt --verify-each --distributed-lower-grammar-term %s | FileCheck %s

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
    distributed.term_chunk = {extent = 2, index = 1, inputs = [array<i64: 1, 0>], outputs = [array<i64: 1, 0>]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%af : !f8, %bf : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
