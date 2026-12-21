// RUN: enzymexlamlir-opt %s --lower-enzymexla-math | FileCheck %s

// stablehlo has no flush-to-zero mode: the flushing of a subnormal input and
// result is spelled out around a division, with the sign of the zero taken
// from a comparison.

func.func @rcp(%x: tensor<4xf32>) -> tensor<4xf32> {
  %r = enzymexla.math.rcp_approx_ftz %x : tensor<4xf32>
  return %r : tensor<4xf32>
}

// CHECK-LABEL: func.func @rcp
// CHECK-DAG:     %[[ZERO:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<4xf32>
// CHECK-DAG:     %[[NEGZERO:.+]] = stablehlo.constant dense<-0.000000e+00> : tensor<4xf32>
// CHECK-DAG:     %[[ONE:.+]] = stablehlo.constant dense<1.000000e+00> : tensor<4xf32>
// CHECK-DAG:     %[[MIN:.+]] = stablehlo.constant dense<1.17549435E-38> : tensor<4xf32>
// CHECK:         %[[ABS:.+]] = stablehlo.abs %arg0
// CHECK-NEXT:    %[[SMALL:.+]] = stablehlo.compare LT, %[[ABS]], %[[MIN]]
// CHECK-NEXT:    %[[NZ:.+]] = stablehlo.compare NE, %arg0, %[[ZERO]]
// CHECK-NEXT:    %[[SUB:.+]] = stablehlo.and %[[SMALL]], %[[NZ]]
// CHECK-NEXT:    %[[NEG:.+]] = stablehlo.compare LT, %arg0, %[[ZERO]]
// CHECK-NEXT:    %[[SZ:.+]] = stablehlo.select %[[NEG]], %[[NEGZERO]], %[[ZERO]]
// CHECK-NEXT:    %[[IN:.+]] = stablehlo.select %[[SUB]], %[[SZ]], %arg0
// CHECK-NEXT:    %[[DIV:.+]] = stablehlo.divide %[[ONE]], %[[IN]]
// CHECK-NEXT:    %[[ABS2:.+]] = stablehlo.abs %[[DIV]]
// CHECK-NEXT:    %[[SMALL2:.+]] = stablehlo.compare LT, %[[ABS2]], %[[MIN]]
// CHECK-NEXT:    %[[NZ2:.+]] = stablehlo.compare NE, %[[DIV]], %[[ZERO]]
// CHECK-NEXT:    %[[SUB2:.+]] = stablehlo.and %[[SMALL2]], %[[NZ2]]
// CHECK-NEXT:    %[[NEG2:.+]] = stablehlo.compare LT, %[[DIV]], %[[ZERO]]
// CHECK-NEXT:    %[[SZ2:.+]] = stablehlo.select %[[NEG2]], %[[NEGZERO]], %[[ZERO]]
// CHECK-NEXT:    %[[OUT:.+]] = stablehlo.select %[[SUB2]], %[[SZ2]], %[[DIV]]
// CHECK-NEXT:    return %[[OUT]]
