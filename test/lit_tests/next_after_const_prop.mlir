// RUN: enzymexlamlir-opt %s --enzyme-hlo-opt | FileCheck %s

// CHECK-LABEL: func.func @up
// CHECK-NEXT:    %[[R:.+]] = stablehlo.constant dense<[1.401300e-45, 1.00000012, -0.99999994, -0.000000e+00, 0x7F800000, 0x7F800000]> : tensor<6xf32>
// CHECK-NEXT:    return %[[R]]
func.func @up() -> tensor<6xf32> {
  %x = stablehlo.constant dense<[-0.0, 1.0, -1.0, -1.401300e-45, 3.40282347E+38, 0x7F800000]> : tensor<6xf32>
  %inf = stablehlo.constant dense<0x7F800000> : tensor<6xf32>
  %r = chlo.next_after %x, %inf : tensor<6xf32>, tensor<6xf32> -> tensor<6xf32>
  return %r : tensor<6xf32>
}

// CHECK-LABEL: func.func @down
// CHECK-NEXT:    %[[R:.+]] = stablehlo.constant dense<[-1.401300e-45, 0.99999994, -1.00000012, 0.000000e+00]> : tensor<4xf32>
// CHECK-NEXT:    return %[[R]]
func.func @down() -> tensor<4xf32> {
  %x = stablehlo.constant dense<[0.0, 1.0, -1.0, 1.401300e-45]> : tensor<4xf32>
  %inf = stablehlo.constant dense<0xFF800000> : tensor<4xf32>
  %r = enzymexla.math.next_after %x, %inf : tensor<4xf32>
  return %r : tensor<4xf32>
}

// The second operand is returned if the operands are equal.
// CHECK-LABEL: func.func @equal
// CHECK-NEXT:    %[[R:.+]] = stablehlo.constant dense<-0.000000e+00> : tensor<4xf64>
// CHECK-NEXT:    return %[[R]]
func.func @equal() -> tensor<4xf64> {
  %x = stablehlo.constant dense<0.0> : tensor<4xf64>
  %y = stablehlo.constant dense<-0.0> : tensor<4xf64>
  %r = chlo.next_after %x, %y : tensor<4xf64>, tensor<4xf64> -> tensor<4xf64>
  return %r : tensor<4xf64>
}
