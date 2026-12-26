// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(enzyme-hlo-generate-td{patterns=elementwise_reshape_like},transform-interpreter,enzyme-hlo-remove-transform)" %s | FileCheck %s

func.func @main(%arg0: tensor<3x2xf32>, %arg1: tensor<3x2xf32>) -> tensor<3x1x2xf32> {
    %0 = stablehlo.reshape %arg0 : (tensor<3x2xf32>) -> tensor<3x1x2xf32>
    %1 = stablehlo.reshape %arg1 : (tensor<3x2xf32>) -> tensor<3x1x2xf32>
    %2 = stablehlo.add %0, %1 : tensor<3x1x2xf32>
    return %2 : tensor<3x1x2xf32>
}

// CHECK: func.func @main(%arg0: tensor<3x2xf32>, %arg1: tensor<3x2xf32>) -> tensor<3x1x2xf32> {
// CHECK-NEXT:     %0 = stablehlo.add %arg0, %arg1 : tensor<3x2xf32>
// CHECK-NEXT:     %1 = stablehlo.reshape %0 : (tensor<3x2xf32>) -> tensor<3x1x2xf32>
// CHECK-NEXT:     return %1 : tensor<3x1x2xf32>
// CHECK-NEXT: }

func.func @main2(%arg0: tensor<3x2xf32>, %arg1: tensor<3x2xf32>) -> tensor<3x1x4x2xf32> {
    %0 = stablehlo.broadcast_in_dim %arg0, dims = [0, 3] : (tensor<3x2xf32>) -> tensor<3x1x4x2xf32>
    %1 = stablehlo.broadcast_in_dim %arg1, dims = [0, 3] : (tensor<3x2xf32>) -> tensor<3x1x4x2xf32>
    %2 = stablehlo.add %0, %1 : tensor<3x1x4x2xf32>
    return %2 : tensor<3x1x4x2xf32>
}

// CHECK: func.func @main2(%arg0: tensor<3x2xf32>, %arg1: tensor<3x2xf32>) -> tensor<3x1x4x2xf32> {
// CHECK-NEXT:     %0 = stablehlo.add %arg0, %arg1 : tensor<3x2xf32>
// CHECK-NEXT:     %1 = stablehlo.broadcast_in_dim %0, dims = [0, 3] : (tensor<3x2xf32>) -> tensor<3x1x4x2xf32>
// CHECK-NEXT:     return %1 : tensor<3x1x4x2xf32>
// CHECK-NEXT: }

func.func @main3(%arg0: tensor<3x2xf32>) -> tensor<3x1x2xf64> {
    %0 = stablehlo.reshape %arg0 : (tensor<3x2xf32>) -> tensor<3x1x2xf32>
    %1 = stablehlo.convert %0 : (tensor<3x1x2xf32>) -> tensor<3x1x2xf64>
    return %1 : tensor<3x1x2xf64>
}

// CHECK: func.func @main3(%arg0: tensor<3x2xf32>) -> tensor<3x1x2xf64> {
// CHECK-NEXT:     %0 = stablehlo.convert %arg0 : (tensor<3x2xf32>) -> tensor<3x2xf64>
// CHECK-NEXT:     %1 = stablehlo.reshape %0 : (tensor<3x2xf64>) -> tensor<3x1x2xf64>
// CHECK-NEXT:     return %1 : tensor<3x1x2xf64>
// CHECK-NEXT: }

func.func @dynamic_bcast_bails(%arg0: tensor<?xf32>, %arg1: tensor<?xf32>) -> tensor<4x8xf32> {
    %0 = stablehlo.broadcast_in_dim %arg0, dims = [0] : (tensor<?xf32>) -> tensor<4x8xf32>
    %1 = stablehlo.broadcast_in_dim %arg1, dims = [0] : (tensor<?xf32>) -> tensor<4x8xf32>
    %2 = stablehlo.add %0, %1 : tensor<4x8xf32>
    return %2 : tensor<4x8xf32>
}

// CHECK-LABEL: func.func @dynamic_bcast_bails
// CHECK-NEXT:     %0 = stablehlo.broadcast_in_dim %arg0, dims = [0] : (tensor<?xf32>) -> tensor<4x8xf32>
// CHECK-NEXT:     %1 = stablehlo.broadcast_in_dim %arg1, dims = [0] : (tensor<?xf32>) -> tensor<4x8xf32>
// CHECK-NEXT:     %2 = stablehlo.add %0, %1 : tensor<4x8xf32>
// CHECK-NEXT:     return %2 : tensor<4x8xf32>

func.func @zero_extent_bcast_bails(%arg0: tensor<4xi32>, %arg1: tensor<4xi32>) -> tensor<4x0xi32> {
    %0 = stablehlo.broadcast_in_dim %arg0, dims = [0] : (tensor<4xi32>) -> tensor<4x0xi32>
    %1 = stablehlo.broadcast_in_dim %arg1, dims = [0] : (tensor<4xi32>) -> tensor<4x0xi32>
    %2 = arith.divsi %0, %1 : tensor<4x0xi32>
    return %2 : tensor<4x0xi32>
}

// CHECK-LABEL: func.func @zero_extent_bcast_bails
// CHECK-NEXT:     %0 = stablehlo.broadcast_in_dim %arg0, dims = [0] : (tensor<4xi32>) -> tensor<4x0xi32>
// CHECK-NEXT:     %1 = stablehlo.broadcast_in_dim %arg1, dims = [0] : (tensor<4xi32>) -> tensor<4x0xi32>
// CHECK-NEXT:     %2 = arith.divsi %0, %1 : tensor<4x0xi32>
// CHECK-NEXT:     return %2 : tensor<4x0xi32>

sdy.mesh @mesh = <["x"=2, "y"=2]>

func.func @unreduced_axes_bails(
    %arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}], unreduced={"x"}>},
    %arg1: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}], unreduced={"x"}>})
    -> (tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}], unreduced={"x"}>}) {
  %0 = stablehlo.broadcast_in_dim %arg0, dims = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}], unreduced={"x"}>]>} : (tensor<4xf32>) -> tensor<4x8xf32>
  %1 = stablehlo.broadcast_in_dim %arg1, dims = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}], unreduced={"x"}>]>} : (tensor<4xf32>) -> tensor<4x8xf32>
  %2 = stablehlo.multiply %0, %1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}], unreduced={"x"}>]>} : tensor<4x8xf32>
  return %2 : tensor<4x8xf32>
}

// CHECK-LABEL: func.func @unreduced_axes_bails
// CHECK-NEXT:    %0 = stablehlo.broadcast_in_dim %arg0, dims = [0]
// CHECK-NEXT:    %1 = stablehlo.broadcast_in_dim %arg1, dims = [0]
// CHECK-NEXT:    %2 = stablehlo.multiply %0, %1

// Non-entry CFG block has more block args than the function (and entry arg 0
// carries a sharding), so unguarded sdy::getSharding would assert OOB or read
// the wrong arg's sharding.
func.func @non_entry_block_arg(%cond: i1 {sdy.sharding = #sdy.sharding<@mesh, []>})
    -> (tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) {
  %c1 = stablehlo.constant dense<1.0> : tensor<4xf32>
  %c2 = stablehlo.constant dense<2.0> : tensor<4xf32>
  cf.cond_br %cond, ^bb1(%c1, %c2 : tensor<4xf32>, tensor<4xf32>), ^bb1(%c2, %c1 : tensor<4xf32>, tensor<4xf32>)
^bb1(%x: tensor<4xf32>, %y: tensor<4xf32>):
  %0 = stablehlo.broadcast_in_dim %x, dims = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<4xf32>) -> tensor<4x8xf32>
  %1 = stablehlo.broadcast_in_dim %y, dims = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<4xf32>) -> tensor<4x8xf32>
  %2 = stablehlo.add %0, %1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<4x8xf32>
  return %2 : tensor<4x8xf32>
}

// CHECK-LABEL: func.func @non_entry_block_arg
// CHECK:       ^bb1(%[[X:.+]]: tensor<4xf32>, %[[Y:.+]]: tensor<4xf32>):
// CHECK-NEXT:    %[[ADD:.+]] = stablehlo.add %[[X]], %[[Y]] : tensor<4xf32>
// CHECK-NEXT:    %[[BCAST:.+]] = stablehlo.broadcast_in_dim %[[ADD]], dims = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<4xf32>) -> tensor<4x8xf32>
// CHECK-NEXT:    return %[[BCAST]]
