// RUN: enzymexlamlir-opt --verify-each --split-input-file --distributed-lower-grammar-term %s | FileCheck %s

// distributed-lower-grammar-term lowers a chunk whose last digit gives only
// its major part: that digit is split, the major part held on the chunk axis
// and the rest left in the local tile after it. test_scale reads its global
// index, which shows each digit at its stride in the dimension: the real
// axis's coordinate, the chunk axis's digits, then the local position.

// Dimension of 16 cut 2·2·4, the 2 major held: K = 4 from the first unheld
// digit takes the 2 whole and the major 2 of the 4. The index is
// 8 * held + 4 * major chunk + 2 * minor chunk + the local 2.
// CHECK-LABEL: func.func private @main_per_device
// CHECK-SAME: (%{{.*}}: tensor<2xf32>) -> tensor<2xf32>
// CHECK: %[[HELD:.*]] = stablehlo.remainder %{{.*}} : tensor<i64>
// CHECK: stablehlo.remainder %{{.*}} : tensor<i64>
// CHECK: %[[MAJOR:.*]] = stablehlo.remainder %{{.*}} : tensor<i64>
// CHECK: %[[MINOR:.*]] = stablehlo.remainder %{{.*}} : tensor<i64>
// CHECK: %[[EIGHT:.*]] = stablehlo.constant dense<8> : tensor<i64>
// CHECK-NEXT: stablehlo.multiply %[[HELD]], %[[EIGHT]]
// CHECK: %[[FOUR:.*]] = stablehlo.constant dense<4> : tensor<i64>
// CHECK-NEXT: stablehlo.multiply %[[MAJOR]], %[[FOUR]]
// CHECK: %[[TWO:.*]] = stablehlo.constant dense<2> : tensor<i64>
// CHECK-NEXT: stablehlo.multiply %[[MINOR]], %[[TWO]]
// CHECK: stablehlo.remainder %{{.*}} : tensor<2xi64>
// CHECK-NEXT: %[[LOCAL:.*]] = stablehlo.constant dense<1> : tensor<2xi64>
// CHECK-NEXT: stablehlo.multiply %{{.*}}, %[[LOCAL]]
!a = !distributed.logical_mesh_axis<16>
!f = !axis.axis_factor<!a, 16, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @chunk_split_after_whole(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 16 : !a
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f)
  %x = distributed.Tensor axes(%f : !f) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<16>) roles <([i])->([i]) {i=16}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2, 2, 4>], layout = [array<i64: 0, 0>, array<i64>]}], outputs = [{dims = [array<i64: 2, 2, 4>], layout = [array<i64: 0, 0>, array<i64>]}]}, distributed.term_chunk = {extents = array<i64: 4>, index = 3, inputs = [array<i64: 0, 1>], outputs = [array<i64: 0, 1>]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A local order that lists the digit of 2 before the digit of 4 it follows in
// the dimension (dims 4·2, local order (0, 1) then (0, 0)): K = 4 takes the 2
// whole, then the major 2 of the 4. The split moves the 2 to place (0, 2), and
// the chunk's major digit follows it there: the index is 1 * major chunk +
// 4 * minor chunk + 2 * the local rest.
// CHECK-LABEL: func.func private @main_per_device
// CHECK: stablehlo.remainder %{{.*}} : tensor<i64>
// CHECK: stablehlo.remainder %{{.*}} : tensor<i64>
// CHECK: %[[MAJOR:.*]] = stablehlo.remainder %{{.*}} : tensor<i64>
// CHECK: %[[MINOR:.*]] = stablehlo.remainder %{{.*}} : tensor<i64>
// CHECK: %[[ONE:.*]] = stablehlo.constant dense<1> : tensor<i64>
// CHECK-NEXT: stablehlo.multiply %[[MAJOR]], %[[ONE]]
// CHECK: %[[FOUR:.*]] = stablehlo.constant dense<4> : tensor<i64>
// CHECK-NEXT: stablehlo.multiply %[[MINOR]], %[[FOUR]]
// CHECK: stablehlo.remainder %{{.*}} : tensor<2xi64>
// CHECK-NEXT: %[[LOCAL:.*]] = stablehlo.constant dense<2> : tensor<2xi64>
// CHECK-NEXT: stablehlo.multiply %{{.*}}, %[[LOCAL]]
!a = !distributed.logical_mesh_axis<8>
!f = !axis.axis_factor<!a, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @chunk_split_permuted_local_order(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a
  %f = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %p = axis.product(%f : !f)
  %x = distributed.Tensor axes(%f : !f) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<8>) roles <([i])->([i]) {i=8}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 4, 2>], layout = [array<i64>, array<i64>], local = [array<i64: 0, 1, 0, 0>]}], outputs = [{dims = [array<i64: 4, 2>], layout = [array<i64>, array<i64>], local = [array<i64: 0, 1, 0, 0>]}]}, distributed.term_chunk = {extents = array<i64: 4>, index = 1, inputs = [array<i64: 0, 1>], outputs = [array<i64: 0, 1>]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// One digit split: a digit of 4 at K = 2 gives its major 2. The index is
// 4 * held + 2 * chunk + the local rest of 2.
// CHECK-LABEL: func.func private @main_per_device
// CHECK-SAME: (%{{.*}}: tensor<2xf32>) -> tensor<2xf32>
// CHECK: %[[HELD:.*]] = stablehlo.remainder %{{.*}} : tensor<i64>
// CHECK: stablehlo.remainder %{{.*}} : tensor<i64>
// CHECK: %[[CHUNK:.*]] = stablehlo.remainder %{{.*}} : tensor<i64>
// CHECK: %[[FOUR:.*]] = stablehlo.constant dense<4> : tensor<i64>
// CHECK-NEXT: stablehlo.multiply %[[HELD]], %[[FOUR]]
// CHECK: %[[TWO:.*]] = stablehlo.constant dense<2> : tensor<i64>
// CHECK-NEXT: stablehlo.multiply %[[CHUNK]], %[[TWO]]
// CHECK: stablehlo.remainder %{{.*}} : tensor<2xi64>
// CHECK-NEXT: %[[LOCAL:.*]] = stablehlo.constant dense<1> : tensor<2xi64>
// CHECK-NEXT: stablehlo.multiply %{{.*}}, %[[LOCAL]]
!a = !distributed.logical_mesh_axis<8>
!f = !axis.axis_factor<!a, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @chunk_split_one_digit(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a
  %f = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %p = axis.product(%f : !f)
  %x = distributed.Tensor axes(%f : !f) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%p : !axis.factor_group<8>) roles <([i])->([i]) {i=8}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>], inputs = [{dims = [array<i64: 2, 4>], layout = [array<i64: 0, 0>, array<i64>]}], outputs = [{dims = [array<i64: 2, 4>], layout = [array<i64: 0, 0>, array<i64>]}]}, distributed.term_chunk = {extents = array<i64: 2>, index = 1, inputs = [array<i64: 0, 1>], outputs = [array<i64: 0, 1>]}} : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
