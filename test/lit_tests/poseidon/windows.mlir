// RUN: rm -rf %t && enzymexlamlir-opt --poseidon-rewrite="choice=measured candidates=%t" %s -o /dev/null
// RUN: FileCheck %s --check-prefix=CUMSUM < %t/cumsum.json
// RUN: FileCheck %s --check-prefix=SLIDING < %t/sliding.json
// RUN: not ls %t/unmatched.json
// RUN: enzymexlamlir-opt --poseidon-rewrite="choice=measured choices=%S/Inputs/windows_choices.json" %s | FileCheck %s

// A reduce_window that adds, from 0, is a sum unit of its own: accumulated
// in f64 and rounded at once (wide-accumulator) or, where an add or subtract
// consumes it, after them (wide-through).
// CUMSUM: {"cumsum/r0":{"candidates":[{"cost":null,"error":null,"expr":"wide-accumulator"}],"start":null}}
// SLIDING: {"sliding/r0":{"candidates":[{"cost":null,"error":null,"expr":"wide-accumulator"},{"cost":null,"error":null,"expr":"wide-through"}],"start":null}}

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

// No unit: f64 has no wider type; a window of maxima is no sum; a window
// sum from 1 is not a sum alone.
// CHECK-LABEL: func.func @unmatched
// CHECK:         "stablehlo.reduce_window"(%arg0, %cst)
// CHECK:           stablehlo.add {{.*}} : tensor<f64>
// CHECK:         "stablehlo.reduce_window"(%arg1, %cst_1)
// CHECK:           stablehlo.maximum
// CHECK:         "stablehlo.reduce_window"(%arg1, %cst_0)
// CHECK:           stablehlo.add {{.*}} : tensor<f32>
func.func @unmatched(%x: tensor<8xf64>, %y: tensor<8xf32>) -> (tensor<8xf64>, tensor<8xf32>, tensor<8xf32>) {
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
