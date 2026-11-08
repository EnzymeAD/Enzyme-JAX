// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --split-input-file --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline %s | FileCheck %s

// Shardy has no rule for stablehlo.iota, so the compiler synthesizes one: the
// iota dimension needs replication and every other dimension is pointwise. The
// iota dimension is device-local only in the iota's own kernel: the local edge
// rule keeps its consumer's dimension shardable, and a collective connects the
// two.

// The iota dimension, hinted sharded on the other operand, is device-local in
// the iota's kernel and shardable in the multiply's.
// CHECK-LABEL: module @iota_dimension_sharded_operand
// CHECK-DAG: distributed.DeviceLocalAxis 144
// CHECK-DAG: distributed.LogicalMeshAxes 144
// CHECK: distributed.DistributedKernel ()
// CHECK: stablehlo.iota dim = 1
// CHECK: distributed.Collective
// CHECK: distributed.DistributedKernel
// CHECK: stablehlo.multiply
module @iota_dimension_sharded_operand {
  sdy.mesh @mesh = <["tp"=4]>
  func.func public @main(%x: tensor<8x144xf32>) -> tensor<8x144xf32> {
    %0 = sdy.sharding_constraint %x <@mesh, [{}, {"tp"}]> : tensor<8x144xf32>
    %1 = stablehlo.iota dim = 1 : tensor<8x144xf32>
    %2 = stablehlo.multiply %0, %1 : tensor<8x144xf32>
    return %2 : tensor<8x144xf32>
  }
}

// -----

// The iota's pointwise dimension 0 stays a shardable logical axis.
// CHECK-LABEL: module @iota_pointwise_dimension_sharded_operand
// CHECK-NOT: device_local_axis<8>
// CHECK: distributed.LogicalMeshAxes 8
// CHECK-NOT: device_local_axis<8>
// CHECK: distributed.DistributedKernel
// CHECK: stablehlo.iota dim = 1
module @iota_pointwise_dimension_sharded_operand {
  sdy.mesh @mesh = <["tp"=4]>
  func.func public @main(%x: tensor<8x144xf32>) -> tensor<8x144xf32> {
    %0 = sdy.sharding_constraint %x <@mesh, [{"tp"}, {}]> : tensor<8x144xf32>
    %1 = stablehlo.iota dim = 1 : tensor<8x144xf32>
    %2 = stablehlo.multiply %0, %1 : tensor<8x144xf32>
    return %2 : tensor<8x144xf32>
  }
}

// -----

// A 1-D iota broadcast into a sharded consumer dimension is device-local in the
// iota's kernel and shardable from the broadcast on.
// CHECK-LABEL: module @iota_broadcast_into_sharded_consumer
// CHECK-DAG: distributed.DeviceLocalAxis 144
// CHECK-DAG: distributed.LogicalMeshAxes 144
// CHECK: distributed.DistributedKernel ()
// CHECK: stablehlo.iota dim = 0
// CHECK: distributed.Collective
// CHECK: distributed.DistributedKernel
// CHECK: stablehlo.broadcast_in_dim
// CHECK: stablehlo.multiply
module @iota_broadcast_into_sharded_consumer {
  sdy.mesh @mesh = <["tp"=4]>
  func.func public @main(%x: tensor<8x144xf32>) -> tensor<8x144xf32> {
    %0 = sdy.sharding_constraint %x <@mesh, [{}, {"tp"}]> : tensor<8x144xf32>
    %1 = stablehlo.iota dim = 0 : tensor<144xf32>
    %2 = stablehlo.broadcast_in_dim %1, dims = [1] : (tensor<144xf32>) -> tensor<8x144xf32>
    %3 = stablehlo.multiply %0, %2 : tensor<8x144xf32>
    return %3 : tensor<8x144xf32>
  }
}
