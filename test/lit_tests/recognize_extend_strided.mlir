// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=recognize_extend<1>" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s

// The border slice steps by 3 along the second dimension while the middle one
// steps by 2, so the border is not a row of the middle.
func.func @main(%x: tensor<8x4xf32>) -> tensor<9x2xf32> {
  %l = stablehlo.slice %x [0:1, 0:4:3] : (tensor<8x4xf32>) -> tensor<1x2xf32>
  %m = stablehlo.slice %x [0:8, 0:4:2] : (tensor<8x4xf32>) -> tensor<8x2xf32>
  %c = stablehlo.concatenate %l, %m, dim = 0 : (tensor<1x2xf32>, tensor<8x2xf32>) -> tensor<9x2xf32>
  return %c : tensor<9x2xf32>
}

// CHECK-NOT: enzymexla.extend
// CHECK: stablehlo.concatenate
