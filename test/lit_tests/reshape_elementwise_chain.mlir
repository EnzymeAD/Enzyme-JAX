// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=reshape_elementwise(1);cse_reshape max-iterations=2" --transform-interpreter --enzyme-hlo-remove-transform %s | FileCheck %s

// Every level is read by the next one and, reshaped, by the concatenate. The
// reshapes move up the whole chain in one iteration over the function; the second
// iteration only finds that nothing is left to do.

// CHECK-LABEL: func.func @chain(
// CHECK-COUNT-5: stablehlo.multiply %{{.*}} : tensor<1x4xf64>
// CHECK-NOT: stablehlo.multiply
// CHECK: stablehlo.concatenate
func.func @chain(%x0: tensor<4xf64>, %c: tensor<4xf64>) -> tensor<6x4xf64> {
  %x1 = stablehlo.multiply %x0, %c : tensor<4xf64>
  %x2 = stablehlo.multiply %x1, %c : tensor<4xf64>
  %x3 = stablehlo.multiply %x2, %c : tensor<4xf64>
  %x4 = stablehlo.multiply %x3, %c : tensor<4xf64>
  %x5 = stablehlo.multiply %x4, %c : tensor<4xf64>
  %r0 = stablehlo.reshape %x0 : (tensor<4xf64>) -> tensor<1x4xf64>
  %r1 = stablehlo.reshape %x1 : (tensor<4xf64>) -> tensor<1x4xf64>
  %r2 = stablehlo.reshape %x2 : (tensor<4xf64>) -> tensor<1x4xf64>
  %r3 = stablehlo.reshape %x3 : (tensor<4xf64>) -> tensor<1x4xf64>
  %r4 = stablehlo.reshape %x4 : (tensor<4xf64>) -> tensor<1x4xf64>
  %r5 = stablehlo.reshape %x5 : (tensor<4xf64>) -> tensor<1x4xf64>
  %res = stablehlo.concatenate %r0, %r1, %r2, %r3, %r4, %r5, dim = 0 : (tensor<1x4xf64>, tensor<1x4xf64>, tensor<1x4xf64>, tensor<1x4xf64>, tensor<1x4xf64>, tensor<1x4xf64>) -> tensor<6x4xf64>
  return %res : tensor<6x4xf64>
}
