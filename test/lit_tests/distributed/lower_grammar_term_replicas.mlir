// RUN: enzymexlamlir-opt --verify-each --distributed-lower-grammar-term=expose-replicas %s | FileCheck %s
// RUN: enzymexlamlir-opt --verify-each --distributed-lower-grammar-term %s | FileCheck %s --check-prefix=DEFAULT

// A tensor that doesn't hold a mesh digit is replicated over it. XLA returns
// a replicated result from one device per replica group, so expose-replicas
// gives each output one more leading dimension, tiled over the unheld digits,
// to return every device's copy.

// The 8x8 tensor holds mesh digit 0 (extent 2) on the major digit of
// dimension 0 and leaves mesh digit 1 (extent 2) unheld.
// CHECK: func.func @main(%{{.*}}: tensor<8x8xf32> {mhlo.sharding = "{replicated}"}) -> (tensor<2x8x8xf32> {mhlo.sharding = "{replicated}"})
// CHECK: reshape %{{.*}} : (tensor<4x8xf32>) -> tensor<1x1x1x4x8xf32>
// CHECK: custom_call @SPMDShardToFullShape{{.*}}mhlo.sharding = "{devices=[2,2,1,1,1]<=[2,2]T(1,0)}"{{.*}}-> tensor<2x2x1x4x8xf32>
// DEFAULT: func.func @main(%{{.*}}: tensor<8x8xf32> {mhlo.sharding = "{replicated}"}) -> (tensor<8x8xf32> {mhlo.sharding = "{replicated}"})
// DEFAULT: custom_call @SPMDShardToFullShape{{.*}}last_tile_dim_replicate{{.*}}-> tensor<2x1x4x8xf32>
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @term(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a8
  %b = distributed.LogicalMeshAxes 8 : !a8
  %af = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %bf = axis.factor %b : !distributed.logical_mesh_axis<8><8, 1>
  %ai = axis.product(%af : !f8)
  %bi = axis.product(%bf : !f8)
  %x = distributed.Tensor axes(%af : !f8, %bf : !f8) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "test_scale"(%x) axes(%ai : !axis.factor_group<8>, %bi : !axis.factor_group<8>) roles <([i, j])->([i, j]) {i=8, j=8}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 4>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 4>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%af : !f8, %bf : !f8) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
