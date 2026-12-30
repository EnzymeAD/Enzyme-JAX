// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=no_nan_compare_abs(1)" --transform-interpreter --enzyme-hlo-remove-transform %s | FileCheck %s

// The abs of a complex value is real, so the fold compares x against a
// complex zero rather than the real zero abs(x) was compared against.
func.func @abs_eq_zero(%arg0: tensor<2xcomplex<f32>>) -> tensor<2xi1> {
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<2xf32>
  %0 = stablehlo.abs %arg0 : (tensor<2xcomplex<f32>>) -> tensor<2xf32>
  %1 = stablehlo.compare EQ, %0, %cst : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xi1>
  return %1 : tensor<2xi1>
}

// CHECK-LABEL: func.func @abs_eq_zero
// CHECK-SAME:    (%[[ARG0:.+]]: tensor<2xcomplex<f32>>)
// CHECK:         %[[ZERO:.+]] = stablehlo.constant dense<(0.000000e+00,0.000000e+00)> : tensor<2xcomplex<f32>>
// CHECK:         %[[CMP:.+]] = stablehlo.compare EQ, %[[ARG0]], %[[ZERO]] : (tensor<2xcomplex<f32>>, tensor<2xcomplex<f32>>) -> tensor<2xi1>
// CHECK:         return %[[CMP]]

func.func @zero_ne_abs(%arg0: tensor<2xcomplex<f32>>) -> tensor<2xi1> {
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<2xf32>
  %0 = stablehlo.abs %arg0 : (tensor<2xcomplex<f32>>) -> tensor<2xf32>
  %1 = stablehlo.compare NE, %cst, %0 : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xi1>
  return %1 : tensor<2xi1>
}

// CHECK-LABEL: func.func @zero_ne_abs
// CHECK-SAME:    (%[[ARG0:.+]]: tensor<2xcomplex<f32>>)
// CHECK:         %[[ZERO:.+]] = stablehlo.constant dense<(0.000000e+00,0.000000e+00)> : tensor<2xcomplex<f32>>
// CHECK:         %[[CMP:.+]] = stablehlo.compare NE, %[[ARG0]], %[[ZERO]] : (tensor<2xcomplex<f32>>, tensor<2xcomplex<f32>>) -> tensor<2xi1>
// CHECK:         return %[[CMP]]
