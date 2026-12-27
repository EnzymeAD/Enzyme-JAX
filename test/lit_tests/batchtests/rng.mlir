// RUN: enzymexlamlir-opt --enzyme-batch %s | FileCheck %s
// RUN: enzymexlamlir-opt --enzyme-batch --inline --enzyme-hlo-unroll --enzyme-hlo-opt %s | FileCheck %s --check-prefix=UNROLL

func.func @main(%seed: tensor<10x2xui64>) -> (tensor<10x2xui64>, tensor<10xf64>) {
    %state, %output = enzyme.batch @rng(%seed) <{batch_shape = array<i64: 10>}> : (tensor<10x2xui64>) -> (tensor<10x2xui64>, tensor<10xf64>)
    return %state, %output : tensor<10x2xui64>, tensor<10xf64>
}

func.func @rng(%seed: tensor<2xui64>) -> (tensor<2xui64>, tensor<f64>) {
    %state, %output = stablehlo.rng_bit_generator %seed, algorithm = THREE_FRY : (tensor<2xui64>) -> (tensor<2xui64>, tensor<f64>)
    return %state, %output : tensor<2xui64>, tensor<f64>
}

func.func @main_small(%seed: tensor<4x2xui64>) -> (tensor<4x2xui64>, tensor<4x3xui64>) {
    %state, %output = enzyme.batch @rng_vec(%seed) <{batch_shape = array<i64: 4>}> : (tensor<4x2xui64>) -> (tensor<4x2xui64>, tensor<4x3xui64>)
    return %state, %output : tensor<4x2xui64>, tensor<4x3xui64>
}

func.func @rng_vec(%seed: tensor<2xui64>) -> (tensor<2xui64>, tensor<3xui64>) {
    %state, %output = stablehlo.rng_bit_generator %seed, algorithm = DEFAULT : (tensor<2xui64>) -> (tensor<2xui64>, tensor<3xui64>)
    return %state, %output : tensor<2xui64>, tensor<3xui64>
}

func.func @main_2d(%seed: tensor<2x3x2xui64>) -> (tensor<2x3x2xui64>, tensor<2x3x4xui64>) {
    %state, %output = enzyme.batch @rng_2d(%seed) <{batch_shape = array<i64: 2, 3>}> : (tensor<2x3x2xui64>) -> (tensor<2x3x2xui64>, tensor<2x3x4xui64>)
    return %state, %output : tensor<2x3x2xui64>, tensor<2x3x4xui64>
}

func.func @rng_2d(%seed: tensor<2xui64>) -> (tensor<2xui64>, tensor<4xui64>) {
    %state, %output = stablehlo.rng_bit_generator %seed, algorithm = PHILOX : (tensor<2xui64>) -> (tensor<2xui64>, tensor<4xui64>)
    return %state, %output : tensor<2xui64>, tensor<4xui64>
}

func.func @main_const() -> (tensor<10x2xui64>, tensor<10x3xui64>, tensor<10xf64>) {
    %state, %out1, %out2 = enzyme.batch @rng_const() <{batch_shape = array<i64: 10>}> : () -> (tensor<10x2xui64>, tensor<10x3xui64>, tensor<10xf64>)
    return %state, %out1, %out2 : tensor<10x2xui64>, tensor<10x3xui64>, tensor<10xf64>
}

func.func @rng_const() -> (tensor<2xui64>, tensor<3xui64>, tensor<f64>) {
    %seed = stablehlo.constant dense<[1, 2]> : tensor<2xui64>
    %s1, %o1 = stablehlo.rng_bit_generator %seed, algorithm = THREE_FRY : (tensor<2xui64>) -> (tensor<2xui64>, tensor<3xui64>)
    %s2, %o2 = stablehlo.rng_bit_generator %s1, algorithm = THREE_FRY : (tensor<2xui64>) -> (tensor<2xui64>, tensor<f64>)
    return %s2, %o1, %o2 : tensor<2xui64>, tensor<3xui64>, tensor<f64>
}

func.func @main_2d_state() -> (tensor<5x2x4xui32>, tensor<5x3xui32>) {
    %state, %output = enzyme.batch @rng_2d_state() <{batch_shape = array<i64: 5>}> : () -> (tensor<5x2x4xui32>, tensor<5x3xui32>)
    return %state, %output : tensor<5x2x4xui32>, tensor<5x3xui32>
}

func.func @rng_2d_state() -> (tensor<2x4xui32>, tensor<3xui32>) {
    %seed = stablehlo.constant dense<1> : tensor<2x4xui32>
    %state, %output = stablehlo.rng_bit_generator %seed, algorithm = DEFAULT : (tensor<2x4xui32>) -> (tensor<2x4xui32>, tensor<3xui32>)
    return %state, %output : tensor<2x4xui32>, tensor<3xui32>
}

func.func @main_zero(%seed: tensor<0x2xui64>) -> (tensor<0x2xui64>, tensor<0x3xui64>) {
    %state, %output = enzyme.batch @rng_vec(%seed) <{batch_shape = array<i64: 0>}> : (tensor<0x2xui64>) -> (tensor<0x2xui64>, tensor<0x3xui64>)
    return %state, %output : tensor<0x2xui64>, tensor<0x3xui64>
}

// CHECK-LABEL: func.func private @batched_rng(%arg0: tensor<10x2xui64>) -> (tensor<10x2xui64>, tensor<10xf64>)
// CHECK:         %[[WHILE:.*]]:3 = stablehlo.while(%iterArg = %{{.*}}, %iterArg_[[S:.*]] = %{{.*}}, %iterArg_[[O:.*]] = %{{.*}}) : tensor<i64>, tensor<10x2xui64>, tensor<10xf64>
// CHECK-NEXT:    cond {
// CHECK-NEXT:      %[[LIMIT:.*]] = stablehlo.constant dense<10> : tensor<i64>
// CHECK-NEXT:      %[[CMP:.*]] = stablehlo.compare LT, %iterArg, %[[LIMIT]] : (tensor<i64>, tensor<i64>) -> tensor<i1>
// CHECK-NEXT:      stablehlo.return %[[CMP]] : tensor<i1>
// CHECK-NEXT:    } do {
// CHECK:           %[[DS:.*]] = stablehlo.dynamic_slice %arg0, %[[IDX:.*]], %[[ZERO:.*]], sizes = [1, 2] : (tensor<10x2xui64>, tensor<i64>, tensor<i64>) -> tensor<1x2xui64>
// CHECK-NEXT:      %[[SEED:.*]] = stablehlo.reshape %[[DS]] : (tensor<1x2xui64>) -> tensor<2xui64>
// CHECK-NEXT:      %[[NEW_STATE:.*]], %[[NEW_OUT:.*]] = stablehlo.rng_bit_generator %[[SEED]], algorithm = THREE_FRY : (tensor<2xui64>) -> (tensor<2xui64>, tensor<f64>)
// CHECK-NEXT:      %[[RS:.*]] = stablehlo.reshape %[[NEW_STATE]] : (tensor<2xui64>) -> tensor<1x2xui64>
// CHECK-NEXT:      %[[US:.*]] = stablehlo.dynamic_update_slice %iterArg_[[S]], %[[RS]], %[[IDX]], %[[ZERO]] : (tensor<10x2xui64>, tensor<1x2xui64>, tensor<i64>, tensor<i64>) -> tensor<10x2xui64>
// CHECK-NEXT:      %[[RO:.*]] = stablehlo.reshape %[[NEW_OUT]] : (tensor<f64>) -> tensor<1xf64>
// CHECK-NEXT:      %[[UO:.*]] = stablehlo.dynamic_update_slice %iterArg_[[O]], %[[RO]], %[[IDX]] : (tensor<10xf64>, tensor<1xf64>, tensor<i64>) -> tensor<10xf64>
// CHECK-NEXT:      stablehlo.return %{{.*}}, %[[US]], %[[UO]] : tensor<i64>, tensor<10x2xui64>, tensor<10xf64>
// CHECK-NEXT:    }
// CHECK-NEXT:    return %[[WHILE]]#1, %[[WHILE]]#2 : tensor<10x2xui64>, tensor<10xf64>

// CHECK-LABEL: func.func private @batched_rng_vec(%arg0: tensor<4x2xui64>) -> (tensor<4x2xui64>, tensor<4x3xui64>)
// CHECK:         stablehlo.while
// CHECK:         stablehlo.rng_bit_generator %{{.*}}, algorithm = DEFAULT : (tensor<2xui64>) -> (tensor<2xui64>, tensor<3xui64>)

// CHECK-LABEL: func.func private @batched_rng_2d(%arg0: tensor<2x3x2xui64>) -> (tensor<2x3x2xui64>, tensor<2x3x4xui64>)
// CHECK:         stablehlo.while
// CHECK:         %[[LIMIT2:.*]] = stablehlo.constant dense<6> : tensor<i64>
// CHECK:         stablehlo.dynamic_slice %arg0, %[[I0:.*]], %[[I1:.*]], %[[Z2:.*]], sizes = [1, 1, 2] : (tensor<2x3x2xui64>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<1x1x2xui64>
// CHECK:         stablehlo.rng_bit_generator %{{.*}}, algorithm = PHILOX : (tensor<2xui64>) -> (tensor<2xui64>, tensor<4xui64>)

// CHECK-LABEL: func.func private @batched_rng_const() -> (tensor<10x2xui64>, tensor<10x3xui64>, tensor<10xf64>)
// CHECK-NOT:     stablehlo.while
// CHECK:         %[[S1:.*]], %[[O1:.*]] = stablehlo.rng_bit_generator %{{.*}}, algorithm = THREE_FRY : (tensor<2xui64>) -> (tensor<2xui64>, tensor<3xui64>)
// CHECK-NEXT:    %[[BS1:.*]] = stablehlo.broadcast_in_dim %[[S1]], dims = [1] : (tensor<2xui64>) -> tensor<10x2xui64>
// CHECK-NEXT:    %[[BO1:.*]] = stablehlo.broadcast_in_dim %[[O1]], dims = [1] : (tensor<3xui64>) -> tensor<10x3xui64>
// CHECK-NEXT:    %[[SL2:.*]] = stablehlo.slice %[[BS1]] [0:1, 0:2] : (tensor<10x2xui64>) -> tensor<1x2xui64>
// CHECK-NEXT:    %[[R2:.*]] = stablehlo.reshape %[[SL2]] : (tensor<1x2xui64>) -> tensor<2xui64>
// CHECK-NEXT:    %[[S2:.*]], %[[O2:.*]] = stablehlo.rng_bit_generator %[[R2]], algorithm = THREE_FRY : (tensor<2xui64>) -> (tensor<2xui64>, tensor<f64>)
// CHECK-NEXT:    %[[BS2:.*]] = stablehlo.broadcast_in_dim %[[S2]], dims = [1] : (tensor<2xui64>) -> tensor<10x2xui64>
// CHECK-NEXT:    %[[BO2:.*]] = stablehlo.broadcast_in_dim %[[O2]], dims = [] : (tensor<f64>) -> tensor<10xf64>
// CHECK-NEXT:    return %[[BS2]], %[[BO1]], %[[BO2]] : tensor<10x2xui64>, tensor<10x3xui64>, tensor<10xf64>

// CHECK-LABEL: func.func private @batched_rng_2d_state() -> (tensor<5x2x4xui32>, tensor<5x3xui32>)
// CHECK-NOT:     stablehlo.while
// CHECK:         %[[S2D:.*]], %[[O2D:.*]] = stablehlo.rng_bit_generator %{{.*}}, algorithm = DEFAULT : (tensor<2x4xui32>) -> (tensor<2x4xui32>, tensor<3xui32>)
// CHECK-NEXT:    %[[BS2D:.*]] = stablehlo.broadcast_in_dim %[[S2D]], dims = [1, 2] : (tensor<2x4xui32>) -> tensor<5x2x4xui32>
// CHECK-NEXT:    %[[BO2D:.*]] = stablehlo.broadcast_in_dim %[[O2D]], dims = [1] : (tensor<3xui32>) -> tensor<5x3xui32>
// CHECK-NEXT:    return %[[BS2D]], %[[BO2D]] : tensor<5x2x4xui32>, tensor<5x3xui32>

// CHECK-LABEL: func.func private @batched_rng_vec_0(%arg0: tensor<0x2xui64>) -> (tensor<0x2xui64>, tensor<0x3xui64>)
// CHECK-NEXT:    %[[ZS:.*]] = stablehlo.constant dense<0> : tensor<0x2xui64>
// CHECK-NEXT:    %[[ZO:.*]] = stablehlo.constant dense<0> : tensor<0x3xui64>
// CHECK-NEXT:    return %[[ZS]], %[[ZO]] : tensor<0x2xui64>, tensor<0x3xui64>

// UNROLL-LABEL: func.func @main_small(%arg0: tensor<4x2xui64>) -> (tensor<4x2xui64>, tensor<4x3xui64>)
// UNROLL-NOT:     stablehlo.while
// UNROLL:         stablehlo.slice %arg0 [0:1, 0:2]
// UNROLL:         stablehlo.rng_bit_generator %{{.*}}, algorithm = DEFAULT : (tensor<2xui64>) -> (tensor<2xui64>, tensor<3xui64>)
// UNROLL:         stablehlo.slice %arg0 [1:2, 0:2]
// UNROLL:         stablehlo.rng_bit_generator %{{.*}}, algorithm = DEFAULT : (tensor<2xui64>) -> (tensor<2xui64>, tensor<3xui64>)
// UNROLL:         stablehlo.slice %arg0 [2:3, 0:2]
// UNROLL:         stablehlo.rng_bit_generator %{{.*}}, algorithm = DEFAULT : (tensor<2xui64>) -> (tensor<2xui64>, tensor<3xui64>)
// UNROLL:         stablehlo.slice %arg0 [3:4, 0:2]
// UNROLL:         stablehlo.rng_bit_generator %{{.*}}, algorithm = DEFAULT : (tensor<2xui64>) -> (tensor<2xui64>, tensor<3xui64>)
// UNROLL:         stablehlo.concatenate {{.*}}, dim = 0 : (tensor<1x2xui64>, tensor<1x2xui64>, tensor<1x2xui64>, tensor<1x2xui64>) -> tensor<4x2xui64>
// UNROLL:         stablehlo.concatenate {{.*}}, dim = 0 : (tensor<1x3xui64>, tensor<1x3xui64>, tensor<1x3xui64>, tensor<1x3xui64>) -> tensor<4x3xui64>

// UNROLL-LABEL: func.func @main_const() -> (tensor<10x2xui64>, tensor<10x3xui64>, tensor<10xf64>)
// UNROLL-NEXT:    %[[C:.*]] = stablehlo.constant dense<[1, 2]> : tensor<2xui64>
// UNROLL-NEXT:    %[[US1:.*]], %[[UO1:.*]] = stablehlo.rng_bit_generator %[[C]], algorithm = THREE_FRY : (tensor<2xui64>) -> (tensor<2xui64>, tensor<3xui64>)
// UNROLL-NEXT:    %[[UBO1:.*]] = stablehlo.broadcast_in_dim %[[UO1]], dims = [1] : (tensor<3xui64>) -> tensor<10x3xui64>
// UNROLL-NEXT:    %[[US2:.*]], %[[UO2:.*]] = stablehlo.rng_bit_generator %[[US1]], algorithm = THREE_FRY : (tensor<2xui64>) -> (tensor<2xui64>, tensor<f64>)
// UNROLL-NEXT:    %[[UBS2:.*]] = stablehlo.broadcast_in_dim %[[US2]], dims = [1] : (tensor<2xui64>) -> tensor<10x2xui64>
// UNROLL-NEXT:    %[[UBO2:.*]] = stablehlo.broadcast_in_dim %[[UO2]], dims = [] : (tensor<f64>) -> tensor<10xf64>
// UNROLL-NEXT:    return %[[UBS2]], %[[UBO1]], %[[UBO2]] : tensor<10x2xui64>, tensor<10x3xui64>, tensor<10xf64>
