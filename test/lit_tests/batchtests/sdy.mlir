// RUN: enzymexlamlir-opt --enzyme-batch %s | FileCheck %s

module {
  sdy.mesh @mesh = <["d"=4]>
  sdy.mesh @single = <[], device_ids=[0]>

  func.func @f(%x: tensor<8xf64>) -> tensor<8xf64> {
    %0 = sdy.sharding_constraint %x <@mesh, [{"d"}]> : tensor<8xf64>
    %1 = sdy.sharding_constraint %0 <@single, []> : tensor<8xf64>
    %2 = sdy.reshard %1 <@mesh, [{}]> : tensor<8xf64>
    %3 = sdy.propagation_barrier %2 allowed_direction=FORWARD : tensor<8xf64>
    sdy.sharding_group %3 group_id=7 : tensor<8xf64>
    %c = sdy.constant dense<2.0> : tensor<8xf64>
    %c2 = sdy.constant dense<[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]> : tensor<8xf64>
    %4 = stablehlo.add %3, %c : tensor<8xf64>
    %5 = stablehlo.add %4, %c2 : tensor<8xf64>
    return %5 : tensor<8xf64>
  }

  func.func @main(%x: tensor<2x3x8xf64>) -> tensor<2x3x8xf64> {
    %r = enzyme.batch @f(%x) <{batch_shape = array<i64: 2, 3>}> : (tensor<2x3x8xf64>) -> tensor<2x3x8xf64>
    return %r : tensor<2x3x8xf64>
  }
}

// CHECK-LABEL: func.func private @batched_f(%arg0: tensor<2x3x8xf64>) -> tensor<2x3x8xf64>
// CHECK-NEXT:    %[[SC0:.+]] = sdy.sharding_constraint %arg0 <@mesh, [{?}, {?}, {"d"}]> : tensor<2x3x8xf64>
// CHECK-NEXT:    %[[SC1:.+]] = sdy.sharding_constraint %[[SC0]] <@single, []> : tensor<2x3x8xf64>
// CHECK-NEXT:    %[[RS:.+]] = sdy.reshard %[[SC1]] <@mesh, [{?}, {?}, {}]> : tensor<2x3x8xf64>
// CHECK-NEXT:    %[[PB:.+]] = sdy.propagation_barrier %[[RS]] allowed_direction=FORWARD : tensor<2x3x8xf64>
// CHECK-NEXT:    sdy.sharding_group %[[PB]] group_id=7 : tensor<2x3x8xf64>
// CHECK-NEXT:    %[[C:.+]] = sdy.constant dense<2.000000e+00> : tensor<2x3x8xf64>
// CHECK-NEXT:    %[[C2:.+]] = sdy.constant dense<[1.000000e+00, 2.000000e+00, 3.000000e+00, 4.000000e+00, 5.000000e+00, 6.000000e+00, 7.000000e+00, 8.000000e+00]> : tensor<8xf64>
// CHECK-NEXT:    %[[BC2:.+]] = stablehlo.broadcast_in_dim %[[C2]], dims = [2] : (tensor<8xf64>) -> tensor<2x3x8xf64>
// CHECK-NEXT:    %[[ADD0:.+]] = stablehlo.add %[[PB]], %[[C]] : tensor<2x3x8xf64>
// CHECK-NEXT:    %[[ADD1:.+]] = stablehlo.add %[[ADD0]], %[[BC2]] : tensor<2x3x8xf64>
// CHECK-NEXT:    return %[[ADD1]] : tensor<2x3x8xf64>
