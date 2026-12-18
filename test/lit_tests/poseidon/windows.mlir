// RUN: rm -rf %t && enzymexlamlir-opt --poseidon-rewrite="choice=measured candidates=%t" %s -o /dev/null
// RUN: FileCheck %s --check-prefix=CUMSUM < %t/cumsum.json
// RUN: FileCheck %s --check-prefix=SLIDING < %t/sliding.json
// RUN: FileCheck %s --check-prefix=FROMONE < %t/from_one.json
// RUN: enzymexlamlir-opt --poseidon-rewrite="choice=measured choices=%S/Inputs/windows_choices.json" %s | FileCheck %s

// A reduce_window that adds, from 0, is a sum unit of its own: accumulated
// in f64 and rounded at once (wide-accumulator) or, where an add or subtract
// consumes it, after them (wide-through), and both in limbs.
// CUMSUM: {"cumsum/r0":{"candidates":[{"cost":null,"error":null,"expr":"wide-accumulator"},{"cost":null,"error":null,"expr":"wide-accumulator-2xf32"},{"cost":null,"error":null,"expr":"wide-accumulator-3xf32"},{"cost":null,"error":null,"expr":"wide-accumulator-2xf64"}],"start":null}}
// SLIDING: {"sliding/r0":{"candidates":[{"cost":null,"error":null,"expr":"wide-accumulator"},{"cost":null,"error":null,"expr":"wide-through"},{"cost":null,"error":null,"expr":"wide-accumulator-2xf32"},{"cost":null,"error":null,"expr":"wide-through-2xf32"},{"cost":null,"error":null,"expr":"wide-accumulator-3xf32"},{"cost":null,"error":null,"expr":"wide-through-3xf32"},{"cost":null,"error":null,"expr":"wide-accumulator-2xf64"},{"cost":null,"error":null,"expr":"wide-through-2xf64"}],"start":null}}

// A cumulative sum along the first dimension: the same window, strides,
// dilations and padding, in f64, from an f64 0.
// CHECK-LABEL: func.func @cumsum
// CHECK-NEXT:    %[[W:.*]] = stablehlo.convert %arg0 : (tensor<4x3xf32>) -> tensor<4x3xf64>
// CHECK-NEXT:    %[[ZERO:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT:    %[[S:.*]] = "stablehlo.reduce_window"(%[[W]], %[[ZERO]]) <{padding = dense<{{\[\[}}3, 0], [0, 0]]> : tensor<2x2xi64>, window_dimensions = array<i64: 4, 1>}> ({
// CHECK-NEXT:    ^bb0(%[[A:.*]]: tensor<f64>, %[[B:.*]]: tensor<f64>):
// CHECK-NEXT:      %[[T:.*]] = stablehlo.add %[[A]], %[[B]] : tensor<f64>
// CHECK-NEXT:      stablehlo.return %[[T]] : tensor<f64>
// CHECK-NEXT:    }) : (tensor<4x3xf64>, tensor<f64>) -> tensor<4x3xf64>
// CHECK-NEXT:    %[[N:.*]] = stablehlo.convert %[[S]] : (tensor<4x3xf64>) -> tensor<4x3xf32>
// CHECK-NEXT:    return %[[N]]
func.func @cumsum(%x: tensor<4x3xf32>) -> tensor<4x3xf32> {
  %zero = stablehlo.constant dense<0.0> : tensor<f32>
  %s = "stablehlo.reduce_window"(%x, %zero) <{padding = dense<[[3, 0], [0, 0]]> : tensor<2x2xi64>, window_dimensions = array<i64: 4, 1>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %t = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %t : tensor<f32>
  }) : (tensor<4x3xf32>, tensor<f32>) -> tensor<4x3xf32>
  return %s : tensor<4x3xf32>
}

// wide-through: sums of windows of 3 with stride 2, and the subtraction
// that consumes them, in f64, rounded after it.
// CHECK-LABEL: func.func @sliding
// CHECK-NEXT:    %[[W:.*]] = stablehlo.convert %arg0 : (tensor<9xf32>) -> tensor<9xf64>
// CHECK-NEXT:    %[[ZERO:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT:    %[[S:.*]] = "stablehlo.reduce_window"(%[[W]], %[[ZERO]]) <{window_dimensions = array<i64: 3>, window_strides = array<i64: 2>}> ({
// CHECK-NEXT:    ^bb0(%[[A:.*]]: tensor<f64>, %[[B:.*]]: tensor<f64>):
// CHECK-NEXT:      %[[T:.*]] = stablehlo.add %[[A]], %[[B]] : tensor<f64>
// CHECK-NEXT:      stablehlo.return %[[T]] : tensor<f64>
// CHECK-NEXT:    }) : (tensor<9xf64>, tensor<f64>) -> tensor<4xf64>
// CHECK-NEXT:    %[[Y:.*]] = stablehlo.convert %arg1 : (tensor<4xf32>) -> tensor<4xf64>
// CHECK-NEXT:    %[[D:.*]] = stablehlo.subtract %[[S]], %[[Y]] : tensor<4xf64>
// CHECK-NEXT:    %[[N:.*]] = stablehlo.convert %[[D]] : (tensor<4xf64>) -> tensor<4xf32>
// CHECK-NEXT:    return %[[N]]
func.func @sliding(%x: tensor<9xf32>, %y: tensor<4xf32>) -> tensor<4xf32> {
  %zero = stablehlo.constant dense<0.0> : tensor<f32>
  %s = "stablehlo.reduce_window"(%x, %zero) <{window_dimensions = array<i64: 3>, window_strides = array<i64: 2>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %t = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %t : tensor<f32>
  }) : (tensor<9xf32>, tensor<f32>) -> tensor<4xf32>
  %d = stablehlo.subtract %s, %y : tensor<4xf32>
  return %d : tensor<4xf32>
}

// wide-accumulator-2xf32: a variadic reduce_window over (x, 0) with the
// window of the original, whose body is the two-limb add.
// CHECK-LABEL: func.func @pair_window
// CHECK-NEXT:    %[[CONSTANT_0:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<8xf32>
// CHECK-NEXT:    %[[CONSTANT_1:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:    %[[CONSTANT_2:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:    %[[VAL_0:.*]]:2 = "stablehlo.reduce_window"(%arg0, %[[CONSTANT_0]], %[[CONSTANT_1]], %[[CONSTANT_2]]) <{padding = dense<{{\[\[}}7, 0]]> : tensor<1x2xi64>, window_dimensions = array<i64: 8>}> ({
// CHECK-NEXT:    ^bb0(%[[VAL_1:.*]]: tensor<f32>, %[[VAL_2:.*]]: tensor<f32>, %[[VAL_3:.*]]: tensor<f32>, %[[VAL_4:.*]]: tensor<f32>):
// CHECK-NEXT:      %[[ADD_0:.*]] = stablehlo.add %[[VAL_1]], %[[VAL_3]] : tensor<f32>
// CHECK-NEXT:      %[[SUBTRACT_0:.*]] = stablehlo.subtract %[[ADD_0]], %[[VAL_3]] : tensor<f32>
// CHECK-NEXT:      %[[SUBTRACT_1:.*]] = stablehlo.subtract %[[ADD_0]], %[[SUBTRACT_0]] : tensor<f32>
// CHECK-NEXT:      %[[SUBTRACT_2:.*]] = stablehlo.subtract %[[VAL_1]], %[[SUBTRACT_0]] : tensor<f32>
// CHECK-NEXT:      %[[SUBTRACT_3:.*]] = stablehlo.subtract %[[VAL_3]], %[[SUBTRACT_1]] : tensor<f32>
// CHECK-NEXT:      %[[ADD_1:.*]] = stablehlo.add %[[SUBTRACT_2]], %[[SUBTRACT_3]] : tensor<f32>
// CHECK-NEXT:      %[[ADD_2:.*]] = stablehlo.add %[[VAL_2]], %[[VAL_4]] : tensor<f32>
// CHECK-NEXT:      %[[SUBTRACT_4:.*]] = stablehlo.subtract %[[ADD_2]], %[[VAL_4]] : tensor<f32>
// CHECK-NEXT:      %[[SUBTRACT_5:.*]] = stablehlo.subtract %[[ADD_2]], %[[SUBTRACT_4]] : tensor<f32>
// CHECK-NEXT:      %[[SUBTRACT_6:.*]] = stablehlo.subtract %[[VAL_2]], %[[SUBTRACT_4]] : tensor<f32>
// CHECK-NEXT:      %[[SUBTRACT_7:.*]] = stablehlo.subtract %[[VAL_4]], %[[SUBTRACT_5]] : tensor<f32>
// CHECK-NEXT:      %[[ADD_3:.*]] = stablehlo.add %[[SUBTRACT_6]], %[[SUBTRACT_7]] : tensor<f32>
// CHECK-NEXT:      %[[ADD_4:.*]] = stablehlo.add %[[ADD_0]], %[[ADD_2]] : tensor<f32>
// CHECK-NEXT:      %[[SUBTRACT_8:.*]] = stablehlo.subtract %[[ADD_4]], %[[ADD_0]] : tensor<f32>
// CHECK-NEXT:      %[[SUBTRACT_9:.*]] = stablehlo.subtract %[[ADD_2]], %[[SUBTRACT_8]] : tensor<f32>
// CHECK-NEXT:      %[[ADD_5:.*]] = stablehlo.add %[[ADD_1]], %[[ADD_3]] : tensor<f32>
// CHECK-NEXT:      %[[ADD_6:.*]] = stablehlo.add %[[ADD_5]], %[[SUBTRACT_9]] : tensor<f32>
// CHECK-NEXT:      %[[ADD_7:.*]] = stablehlo.add %[[ADD_4]], %[[ADD_6]] : tensor<f32>
// CHECK-NEXT:      %[[SUBTRACT_10:.*]] = stablehlo.subtract %[[ADD_7]], %[[ADD_4]] : tensor<f32>
// CHECK-NEXT:      %[[SUBTRACT_11:.*]] = stablehlo.subtract %[[ADD_6]], %[[SUBTRACT_10]] : tensor<f32>
// CHECK-NEXT:      stablehlo.return %[[ADD_7]], %[[SUBTRACT_11]] : tensor<f32>, tensor<f32>
// CHECK-NEXT:    }) : (tensor<8xf32>, tensor<8xf32>, tensor<f32>, tensor<f32>) -> (tensor<8xf32>, tensor<8xf32>)
// CHECK-NEXT:    %[[ADD_8:.*]] = stablehlo.add %[[VAL_0]]#0, %[[VAL_0]]#1 : tensor<8xf32>
// CHECK-NEXT:    return %[[ADD_8]] : tensor<8xf32>
func.func @pair_window(%x: tensor<8xf32>) -> tensor<8xf32> {
  %zero = stablehlo.constant dense<0.0> : tensor<f32>
  %s = "stablehlo.reduce_window"(%x, %zero) <{padding = dense<[[7, 0]]> : tensor<1x2xi64>, window_dimensions = array<i64: 8>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %t = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %t : tensor<f32>
  }) : (tensor<8xf32>, tensor<f32>) -> tensor<8xf32>
  return %s : tensor<8xf32>
}

// An f64 window sum has limbs only; a window of maxima is no sum; a window
// sum from 1 is not a sum alone.
// FROMONE: {"from_one/r0":{"candidates":[{"cost":null,"error":null,"expr":"wide-accumulator-2xf64"},{"cost":null,"error":null,"expr":"wide-accumulator-3xf64"}],"start":null}}
// CHECK-LABEL: func.func @from_one
// CHECK:         "stablehlo.reduce_window"(%arg0, %cst)
// CHECK:           stablehlo.add {{.*}} : tensor<f64>
// CHECK:         "stablehlo.reduce_window"(%arg1, %cst_1)
// CHECK:           stablehlo.maximum
// CHECK:         "stablehlo.reduce_window"(%arg1, %cst_0)
// CHECK:           stablehlo.add {{.*}} : tensor<f32>
func.func @from_one(%x: tensor<8xf64>, %y: tensor<8xf32>) -> (tensor<8xf64>, tensor<8xf32>, tensor<8xf32>) {
  %zero = stablehlo.constant dense<0.0> : tensor<f64>
  %one = stablehlo.constant dense<1.0> : tensor<f32>
  %ninf = stablehlo.constant dense<0xFF800000> : tensor<f32>
  %s = "stablehlo.reduce_window"(%x, %zero) <{padding = dense<[[7, 0]]> : tensor<1x2xi64>, window_dimensions = array<i64: 8>}> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    %t = stablehlo.add %a, %b : tensor<f64>
    stablehlo.return %t : tensor<f64>
  }) : (tensor<8xf64>, tensor<f64>) -> tensor<8xf64>
  %m = "stablehlo.reduce_window"(%y, %ninf) <{padding = dense<[[7, 0]]> : tensor<1x2xi64>, window_dimensions = array<i64: 8>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %t = stablehlo.maximum %a, %b : tensor<f32>
    stablehlo.return %t : tensor<f32>
  }) : (tensor<8xf32>, tensor<f32>) -> tensor<8xf32>
  %p = "stablehlo.reduce_window"(%y, %one) <{padding = dense<[[7, 0]]> : tensor<1x2xi64>, window_dimensions = array<i64: 8>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %t = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %t : tensor<f32>
  }) : (tensor<8xf32>, tensor<f32>) -> tensor<8xf32>
  return %s, %m, %p : tensor<8xf64>, tensor<8xf32>, tensor<8xf32>
}
