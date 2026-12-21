// RUN: enzymexlamlir-opt %s --lower-enzymexla-math | FileCheck %s

// In tensor form the op becomes a plain division: subnormals are left to
// XLA's floating-point mode, as for the rest of the program.

func.func @rcp(%x: tensor<4xf32>) -> tensor<4xf32> {
  %r = enzymexla.math.rcp_approx_ftz %x : tensor<4xf32>
  return %r : tensor<4xf32>
}

// CHECK-LABEL: func.func @rcp
// CHECK-NEXT:    %[[ONE:.+]] = stablehlo.constant dense<1.000000e+00> : tensor<4xf32>
// CHECK-NEXT:    %[[DIV:.+]] = stablehlo.divide %[[ONE]], %arg0 : tensor<4xf32>
// CHECK-NEXT:    return %[[DIV]] : tensor<4xf32>
