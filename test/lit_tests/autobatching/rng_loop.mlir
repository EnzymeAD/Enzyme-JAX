// RUN: enzymexlamlir-opt --auto-batching --enzyme-batch --inline --enzyme-hlo-opt %s | FileCheck %s

// Auto-batching must not hoist `stablehlo.rng_bit_generator` out of a loop
// over distinct per-iteration seeds (batching it lowers back to a while loop).

module {
  func.func @loop_rng(%seeds: tensor<4x2xui64>) -> (tensor<4x2xui64>, tensor<4x3xui64>) {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c4 = stablehlo.constant dense<4> : tensor<i64>
    %z_st = stablehlo.constant dense<0> : tensor<4x2xui64>
    %z_out = stablehlo.constant dense<0> : tensor<4x3xui64>
    %res:3 = stablehlo.while(%i = %c0, %st = %z_st, %out = %z_out) : tensor<i64>, tensor<4x2xui64>, tensor<4x3xui64>
    cond {
      %cond = stablehlo.compare LT, %i, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %cond : tensor<i1>
    } do {
      %s = stablehlo.dynamic_slice %seeds, %i, %c0, sizes = [1, 2] : (tensor<4x2xui64>, tensor<i64>, tensor<i64>) -> tensor<1x2xui64>
      %sr = stablehlo.reshape %s : (tensor<1x2xui64>) -> tensor<2xui64>
      %ns, %no = stablehlo.rng_bit_generator %sr, algorithm = DEFAULT : (tensor<2xui64>) -> (tensor<2xui64>, tensor<3xui64>)
      %nsr = stablehlo.reshape %ns : (tensor<2xui64>) -> tensor<1x2xui64>
      %nor = stablehlo.reshape %no : (tensor<3xui64>) -> tensor<1x3xui64>
      %st2 = stablehlo.dynamic_update_slice %st, %nsr, %i, %c0 : (tensor<4x2xui64>, tensor<1x2xui64>, tensor<i64>, tensor<i64>) -> tensor<4x2xui64>
      %out2 = stablehlo.dynamic_update_slice %out, %nor, %i, %c0 : (tensor<4x3xui64>, tensor<1x3xui64>, tensor<i64>, tensor<i64>) -> tensor<4x3xui64>
      %ni = stablehlo.add %i, %c1 : tensor<i64>
      stablehlo.return %ni, %st2, %out2 : tensor<i64>, tensor<4x2xui64>, tensor<4x3xui64>
    }
    return %res#1, %res#2 : tensor<4x2xui64>, tensor<4x3xui64>
  }
}

// CHECK-LABEL: func.func @loop_rng(%arg0: tensor<4x2xui64>) -> (tensor<4x2xui64>, tensor<4x3xui64>)
// CHECK-NOT:     stablehlo.broadcast_in_dim
// CHECK:         %[[WHILE:.*]]:3 = stablehlo.while(%iterArg = %{{.*}}, %iterArg_[[S:.*]] = %{{.*}}, %iterArg_[[O:.*]] = %{{.*}}) : tensor<i64>, tensor<4x2xui64>, tensor<4x3xui64>
// CHECK:         do {
// CHECK:           %[[DS:.*]] = stablehlo.dynamic_slice %arg0, %iterArg, %{{.*}}, sizes = [1, 2] : (tensor<4x2xui64>, tensor<i64>, tensor<i64>) -> tensor<1x2xui64>
// CHECK-NEXT:      %[[SR:.*]] = stablehlo.reshape %[[DS]] : (tensor<1x2xui64>) -> tensor<2xui64>
// CHECK-NEXT:      %[[NS:.*]], %[[NO:.*]] = stablehlo.rng_bit_generator %[[SR]], algorithm = DEFAULT : (tensor<2xui64>) -> (tensor<2xui64>, tensor<3xui64>)
// CHECK:           stablehlo.return %{{.*}}, %{{.*}}, %{{.*}} : tensor<i64>, tensor<4x2xui64>, tensor<4x3xui64>
// CHECK-NEXT:    }
// CHECK-NEXT:    return %[[WHILE]]#1, %[[WHILE]]#2 : tensor<4x2xui64>, tensor<4x3xui64>
