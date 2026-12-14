// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=pad_simplify<1>(1024)" --transform-interpreter --enzyme-hlo-remove-transform --split-input-file | FileCheck %s

// CHECK-LABEL: func.func @both_negative_zero
// CHECK: stablehlo.constant dense<-0.000000e+00> : tensor<3xf32>
func.func @both_negative_zero() -> tensor<3xf32> {
  %x = stablehlo.constant dense<-0.0> : tensor<2xf32>
  %pv = stablehlo.constant dense<-0.0> : tensor<f32>
  %p = stablehlo.pad %x, %pv, low = [1], high = [0], interior = [0] : (tensor<2xf32>, tensor<f32>) -> tensor<3xf32>
  return %p : tensor<3xf32>
}

// -----

// CHECK-LABEL: func.func @both_positive_zero
// CHECK: stablehlo.constant dense<0.000000e+00> : tensor<3xf32>
func.func @both_positive_zero() -> tensor<3xf32> {
  %x = stablehlo.constant dense<0.0> : tensor<2xf32>
  %pv = stablehlo.constant dense<0.0> : tensor<f32>
  %p = stablehlo.pad %x, %pv, low = [1], high = [0], interior = [0] : (tensor<2xf32>, tensor<f32>) -> tensor<3xf32>
  return %p : tensor<3xf32>
}

// -----

// The zeros differ in sign, so the result is not a splat of either.
// CHECK-LABEL: func.func @mixed_zero
// CHECK: stablehlo.constant dense<[0.000000e+00, -0.000000e+00, -0.000000e+00]> : tensor<3xf32>
func.func @mixed_zero() -> tensor<3xf32> {
  %x = stablehlo.constant dense<-0.0> : tensor<2xf32>
  %pv = stablehlo.constant dense<0.0> : tensor<f32>
  %p = stablehlo.pad %x, %pv, low = [1], high = [0], interior = [0] : (tensor<2xf32>, tensor<f32>) -> tensor<3xf32>
  return %p : tensor<3xf32>
}

// -----

// CHECK-LABEL: func.func @f64_both_negative_zero
// CHECK: stablehlo.constant dense<-0.000000e+00> : tensor<2x5xf64>
func.func @f64_both_negative_zero() -> tensor<2x5xf64> {
  %x = stablehlo.constant dense<-0.0> : tensor<2x2xf64>
  %pv = stablehlo.constant dense<-0.0> : tensor<f64>
  %p = stablehlo.pad %x, %pv, low = [0, 1], high = [0, 2], interior = [0, 0] : (tensor<2x2xf64>, tensor<f64>) -> tensor<2x5xf64>
  return %p : tensor<2x5xf64>
}

// -----

// CHECK-LABEL: func.func @f64_both_positive_zero
// CHECK: stablehlo.constant dense<0.000000e+00> : tensor<2x5xf64>
func.func @f64_both_positive_zero() -> tensor<2x5xf64> {
  %x = stablehlo.constant dense<0.0> : tensor<2x2xf64>
  %pv = stablehlo.constant dense<0.0> : tensor<f64>
  %p = stablehlo.pad %x, %pv, low = [0, 1], high = [0, 2], interior = [0, 0] : (tensor<2x2xf64>, tensor<f64>) -> tensor<2x5xf64>
  return %p : tensor<2x5xf64>
}

// -----

// Interior padding takes the padding value too.
// CHECK-LABEL: func.func @interior_mixed_zero
// CHECK: stablehlo.constant dense<[-0.000000e+00, 0.000000e+00, -0.000000e+00]> : tensor<3xf32>
func.func @interior_mixed_zero() -> tensor<3xf32> {
  %x = stablehlo.constant dense<-0.0> : tensor<2xf32>
  %pv = stablehlo.constant dense<0.0> : tensor<f32>
  %p = stablehlo.pad %x, %pv, low = [0], high = [0], interior = [1] : (tensor<2xf32>, tensor<f32>) -> tensor<3xf32>
  return %p : tensor<3xf32>
}

// -----

// A positive zero operand padded with a negative zero.
// CHECK-LABEL: func.func @positive_operand_negative_pad
// CHECK: stablehlo.constant dense<[-0.000000e+00, 0.000000e+00, 0.000000e+00, -0.000000e+00]> : tensor<4xf32>
func.func @positive_operand_negative_pad() -> tensor<4xf32> {
  %x = stablehlo.constant dense<0.0> : tensor<2xf32>
  %pv = stablehlo.constant dense<-0.0> : tensor<f32>
  %p = stablehlo.pad %x, %pv, low = [1], high = [1], interior = [0] : (tensor<2xf32>, tensor<f32>) -> tensor<4xf32>
  return %p : tensor<4xf32>
}

// -----

// A non-zero operand is not a splat zero.
// CHECK-LABEL: func.func @nonzero_operand
// CHECK: stablehlo.constant dense<[0.000000e+00, 1.000000e+00, 1.000000e+00]> : tensor<3xf32>
func.func @nonzero_operand() -> tensor<3xf32> {
  %x = stablehlo.constant dense<1.0> : tensor<2xf32>
  %pv = stablehlo.constant dense<0.0> : tensor<f32>
  %p = stablehlo.pad %x, %pv, low = [1], high = [0], interior = [0] : (tensor<2xf32>, tensor<f32>) -> tensor<3xf32>
  return %p : tensor<3xf32>
}
