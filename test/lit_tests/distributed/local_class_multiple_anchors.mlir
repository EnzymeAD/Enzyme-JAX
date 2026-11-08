// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --split-input-file --cluster-distributed-kernels --cse %s | FileCheck %s

// A sort's dimension is local, and one symbol covers it on every operand and
// result. Two operands anchored to distinct device-local axes therefore merge
// into one local class with two anchors. The class is the axis anchored first
// in the IR, which the casts and the sort kernel share.
// CHECK-LABEL: module @first_anchor_wins
// CHECK-DAG: %[[GROUP:[0-9]+]] = axis.product (%[[FACTOR:[0-9]+]] : !axis.axis_factor<!distributed.device_local_axis<8>, 4, 2>)
// CHECK-DAG: %[[FACTOR]] = axis.factor %[[AXIS:[0-9]+]] : !distributed.device_local_axis<8><4, 2>
// CHECK-DAG: %[[AXIS]] = distributed.DeviceLocalAxis 8 : <8>
// CHECK: distributed.CastGlobalToLocal %{{.*}} axes (%[[GROUP]] : !axis.factor_group<4>)
// CHECK: distributed.CastGlobalToLocal %{{.*}} axes (%[[GROUP]] : !axis.factor_group<4>)
// CHECK: distributed.DistributedKernel
// CHECK: axes (%[[GROUP]] : !axis.factor_group<4>)
// CHECK: stablehlo.sort
module @first_anchor_wins {
  %first_axis = distributed.DeviceLocalAxis 8 : !distributed.device_local_axis<8>
  %first = axis.factor %first_axis : !distributed.device_local_axis<8><4, 2>
  %first_group = axis.product (%first : !axis.axis_factor<!distributed.device_local_axis<8>, 4, 2>)
  %second_axis = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
  %second = axis.factor %second_axis : !distributed.device_local_axis<4><4, 1>
  %second_group = axis.product (%second : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  "distributed.DistributedFunction"() <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, function_type = () -> (tensor<4xi32>, tensor<4xi32>), output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>, sym_name = "main"}> ({
    %a = stablehlo.iota dim = 0 : tensor<4xi32>
    %b = stablehlo.iota dim = 0 : tensor<4xi32>
    %anchored_a = distributed.AnchorPartitioning %a axes (%first_group : !axis.factor_group<4>) : tensor<4xi32>
    %anchored_b = distributed.AnchorPartitioning %b axes (%second_group : !axis.factor_group<4>) : tensor<4xi32>
    %sorted:2 = "stablehlo.sort"(%anchored_a, %anchored_b) <{dimension = 0 : i64}> ({
    ^bb0(%x: tensor<i32>, %y: tensor<i32>, %z: tensor<i32>, %w: tensor<i32>):
      %less = stablehlo.compare LT, %x, %y : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %less : tensor<i1>
    }) : (tensor<4xi32>, tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>)
    distributed.DistributedYield (%sorted#0 : tensor<4xi32>, %sorted#1 : tensor<4xi32>)
  }) : () -> ()
}

// -----

// The same with the anchors in the other order: the axis anchored first in the
// IR still wins.
// CHECK-LABEL: module @first_anchor_wins_swapped
// CHECK-DAG: %[[GROUP:[0-9]+]] = axis.product (%[[FACTOR:[0-9]+]] : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
// CHECK-DAG: %[[FACTOR]] = axis.factor %[[AXIS:[0-9]+]] : !distributed.device_local_axis<4><4, 1>
// CHECK-DAG: %[[AXIS]] = distributed.DeviceLocalAxis 4 : <4>
// CHECK: distributed.CastGlobalToLocal %{{.*}} axes (%[[GROUP]] : !axis.factor_group<4>)
// CHECK: distributed.CastGlobalToLocal %{{.*}} axes (%[[GROUP]] : !axis.factor_group<4>)
// CHECK: distributed.DistributedKernel
// CHECK: axes (%[[GROUP]] : !axis.factor_group<4>)
// CHECK: stablehlo.sort
module @first_anchor_wins_swapped {
  %first_axis = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
  %first = axis.factor %first_axis : !distributed.device_local_axis<4><4, 1>
  %first_group = axis.product (%first : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %second_axis = distributed.DeviceLocalAxis 8 : !distributed.device_local_axis<8>
  %second = axis.factor %second_axis : !distributed.device_local_axis<8><4, 2>
  %second_group = axis.product (%second : !axis.axis_factor<!distributed.device_local_axis<8>, 4, 2>)
  "distributed.DistributedFunction"() <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, function_type = () -> (tensor<4xi32>, tensor<4xi32>), output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>, sym_name = "main"}> ({
    %a = stablehlo.iota dim = 0 : tensor<4xi32>
    %b = stablehlo.iota dim = 0 : tensor<4xi32>
    %anchored_a = distributed.AnchorPartitioning %a axes (%first_group : !axis.factor_group<4>) : tensor<4xi32>
    %anchored_b = distributed.AnchorPartitioning %b axes (%second_group : !axis.factor_group<4>) : tensor<4xi32>
    %sorted:2 = "stablehlo.sort"(%anchored_a, %anchored_b) <{dimension = 0 : i64}> ({
    ^bb0(%x: tensor<i32>, %y: tensor<i32>, %z: tensor<i32>, %w: tensor<i32>):
      %less = stablehlo.compare LT, %x, %y : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %less : tensor<i1>
    }) : (tensor<4xi32>, tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>)
    distributed.DistributedYield (%sorted#0 : tensor<4xi32>, %sorted#1 : tensor<4xi32>)
  }) : () -> ()
}
