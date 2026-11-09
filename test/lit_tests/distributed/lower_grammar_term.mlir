// RUN: enzymexlamlir-opt --verify-each --distributed-lower-grammar-term %s | FileCheck %s

// distributed-lower-grammar-term lowers the one term carrying a
// distributed.term_assignment attribute to a per-device @main_per_device and a
// global-shaped @main around it. The test_scale kind it registers multiplies
// each element by one plus its global flat index.

// A 4-device mesh. The 8x4 tensor holds mesh digit 0 on the major digit (2) of
// dimension 0 and mesh digit 1 on the major digit (2) of dimension 1, leaving a
// local 4x2 tile. The per-device program decodes the device's coordinates from
// the partition id, and builds the factor from the held coordinate and the
// local iota.
// CHECK-LABEL: module attributes
// CHECK-SAME: mhlo.num_partitions = 4 : i32
// CHECK-NOT: distributed.PhysicalMesh
// CHECK: func.func private @main_per_device(%[[LOCAL:.*]]: tensor<4x2xf32>) -> tensor<4x2xf32>
// CHECK: stablehlo.partition_id
// CHECK: %[[IOTA:.*]] = stablehlo.iota dim = 0 : tensor<4x2xi64>
// CHECK: stablehlo.multiply %[[LOCAL]], %{{.*}} : tensor<4x2xf32>
// The global entry tiles the boundary tensor (2 x 2 held, 4 x 2 local) and
// enters the manual program on the tile.
// CHECK: func.func @main(%[[GLOBAL:.*]]: tensor<8x4xf32> {mhlo.sharding = "{replicated}"}) -> (tensor<8x4xf32> {mhlo.sharding = "{replicated}"})
// CHECK: stablehlo.reshape %[[GLOBAL]] : (tensor<8x4xf32>) -> tensor<2x4x2x2xf32>
// CHECK: stablehlo.transpose %{{.*}}, dims = [0, 2, 1, 3] : (tensor<2x4x2x2xf32>) -> tensor<2x2x4x2xf32>
// CHECK: custom_call @Sharding(%{{.*}}) {{.*}}mhlo.sharding = "{devices=[2,2,1,1]<=[4]}"
// CHECK: custom_call @SPMDFullToShardShape{{.*}}-> tensor<1x1x4x2xf32>
// CHECK: call @main_per_device(%{{.*}}) : (tensor<4x2xf32>) -> tensor<4x2xf32>
// CHECK: custom_call @SPMDShardToFullShape{{.*}}-> tensor<2x2x4x2xf32>
!a8 = !distributed.logical_mesh_axis<8>
!a4 = !distributed.logical_mesh_axis<4>
!f8 = !axis.axis_factor<!a8, 8, 1>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @term(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a8
  %b = distributed.LogicalMeshAxes 4 : !a4
  %af = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %bf = axis.factor %b : !distributed.logical_mesh_axis<4><4, 1>
  %ai = axis.product(%af : !f8)
  %bi = axis.product(%bf : !f4)
  %x = distributed.Tensor axes(%af : !f8, %bf : !f4) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%ai : !axis.factor_group<8>, %bi : !axis.factor_group<4>) roles <([i, j])->([i, j]) {i=8, j=4}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 4>, array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 1, 0>]}],
      outputs = [{dims = [array<i64: 2, 4>, array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 1, 0>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%af : !f8, %bf : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
