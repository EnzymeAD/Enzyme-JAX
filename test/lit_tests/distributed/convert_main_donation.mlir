// RUN: enzymexlamlir-opt --split-input-file --convert-main-to-distributed-function %s | FileCheck %s

// A result an argument is donated to (tf.aliasing_output) takes the argument's
// partitioning, so the two have one per-device shape under every plan, which
// XLA needs to alias them.

// donated_resharded: the exponential's second dimension has axes apart from
// w's, so the result passes through a reshard point breaking that dimension
// alone and is anchored on w's axes. Its output sharding is w's.
// CHECK-LABEL: module @donated_resharded
// CHECK: "distributed.DistributedFunction"(%[[G0:[0-9]+]], %[[G1:[0-9]+]])
// CHECK-SAME: argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<{{[^>]*}}>, <[[W:[^>]*]]>]>
// CHECK-SAME: output_shardings = #distributed.indexed_tensor_sharding_per_value<[<[[W]]>]>
// CHECK: %[[EXP:[0-9]+]] = stablehlo.exponential
// CHECK-NEXT: %[[RESHARD:[0-9]+]] = stablehlo.custom_call @enzymexla_reshard_point(%[[EXP]]) {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, k])
// CHECK-NEXT: %[[ANCHOR:[0-9]+]] = distributed.AnchorPartitioning %[[RESHARD]] axes (%[[G0]] : {{[^,]*}}, %[[G1]] :
// CHECK-NEXT: distributed.DistributedYield (%[[ANCHOR]]
module @donated_resharded {
  distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  func.func @main(%a: tensor<8x16xf32>, %w: tensor<8x16xf32> {tf.aliasing_output = 0 : i32}) -> tensor<8x16xf32> {
    %x = stablehlo.add %a, %w : tensor<8x16xf32>
    %y = stablehlo.custom_call @enzymexla_reshard_point(%x) {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, k]) {i=8, j=16, k=16}, custom>} : (tensor<8x16xf32>) -> tensor<8x16xf32>
    %z = stablehlo.exponential %y : tensor<8x16xf32>
    return %z : tensor<8x16xf32>
  }
}

// -----

// donated_same_axes: the add already shares w's axes, so the result needs no reshard point.
// CHECK-LABEL: module @donated_same_axes
// CHECK: argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<{{[^>]*}}>, <[[W:[^>]*]]>]>
// CHECK-SAME: output_shardings = #distributed.indexed_tensor_sharding_per_value<[<[[W]]>]>
// CHECK-NOT: enzymexla_reshard_point
// CHECK: distributed.DistributedYield
module @donated_same_axes {
  distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  func.func @main(%a: tensor<8x16xf32>, %w: tensor<8x16xf32> {tf.aliasing_output = 0 : i32}) -> tensor<8x16xf32> {
    %z = stablehlo.add %a, %w : tensor<8x16xf32>
    return %z : tensor<8x16xf32>
  }
}

// -----

// negative_not_donated: without donation the result keeps the exponential's
// own axes and no reshard point is added.
// CHECK-LABEL: module @negative_not_donated
// CHECK: argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<{{[^>]*}}>, <[[W:[^>]*]]>]>
// CHECK-NOT: output_shardings = #distributed.indexed_tensor_sharding_per_value<[<[[W]]>]>
// CHECK: stablehlo.exponential
// CHECK-NOT: enzymexla_reshard_point
// CHECK: distributed.DistributedYield
module @negative_not_donated {
  distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  func.func @main(%a: tensor<8x16xf32>, %w: tensor<8x16xf32>) -> tensor<8x16xf32> {
    %x = stablehlo.add %a, %w : tensor<8x16xf32>
    %y = stablehlo.custom_call @enzymexla_reshard_point(%x) {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, k]) {i=8, j=16, k=16}, custom>} : (tensor<8x16xf32>) -> tensor<8x16xf32>
    %z = stablehlo.exponential %y : tensor<8x16xf32>
    return %z : tensor<8x16xf32>
  }
}
