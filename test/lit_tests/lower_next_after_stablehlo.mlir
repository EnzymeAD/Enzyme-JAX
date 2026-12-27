// RUN: enzymexlamlir-opt %s --lower-enzymexla-math | FileCheck %s

func.func @next_after(%x: tensor<4xf32>, %y: tensor<4xf32>) -> tensor<4xf32> {
  %r = enzymexla.math.next_after %x, %y : tensor<4xf32>
  return %r : tensor<4xf32>
}

// CHECK-LABEL: func.func @next_after
// CHECK-NEXT:    %[[R:.+]] = chlo.next_after %arg0, %arg1 : tensor<4xf32>, tensor<4xf32> -> tensor<4xf32>
// CHECK-NEXT:    return %[[R]] : tensor<4xf32>
