// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=dus_to_i32" --transform-interpreter --enzyme-hlo-remove-transform --split-input-file | FileCheck %s

module {
  func.func @main(%arg0: tensor<144x1024x1008xf64>, %arg1: tensor<128x1x1008xf64>, %arg2: tensor<128x1x1008xf64>) -> tensor<144x1024x1008xf64> {
    %c = stablehlo.constant dense<2147483648> : tensor<i64>
    %c_0 = stablehlo.constant dense<1016> : tensor<i64>
    %c_1 = stablehlo.constant dense<8> : tensor<i64>
    %c_2 = stablehlo.constant dense<0> : tensor<i64>
    %0 = stablehlo.dynamic_update_slice %arg0, %arg1, %c_1, %c, %c_2 : (tensor<144x1024x1008xf64>, tensor<128x1x1008xf64>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<144x1024x1008xf64>
    %1 = stablehlo.dynamic_update_slice %0, %arg2, %c_1, %c_0, %c_2 : (tensor<144x1024x1008xf64>, tensor<128x1x1008xf64>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<144x1024x1008xf64>
    return %1 : tensor<144x1024x1008xf64>
  }
}

// CHECK:  func.func @main(%arg0: tensor<144x1024x1008xf64>, %arg1: tensor<128x1x1008xf64>, %arg2: tensor<128x1x1008xf64>) -> tensor<144x1024x1008xf64> {
// CHECK-NEXT:    %c = stablehlo.constant dense<0> : tensor<i32>
// CHECK-NEXT:    %c_0 = stablehlo.constant dense<1016> : tensor<i32>
// CHECK-NEXT:    %c_1 = stablehlo.constant dense<8> : tensor<i32>
// CHECK-NEXT:    %c_2 = stablehlo.constant dense<2147483648> : tensor<i64>
// CHECK-NEXT:    %c_3 = stablehlo.constant dense<8> : tensor<i64>
// CHECK-NEXT:    %c_4 = stablehlo.constant dense<0> : tensor<i64>
// CHECK-NEXT:    %0 = stablehlo.dynamic_update_slice %arg0, %arg1, %c_3, %c_2, %c_4 : (tensor<144x1024x1008xf64>, tensor<128x1x1008xf64>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<144x1024x1008xf64>
// CHECK-NEXT:    %1 = stablehlo.dynamic_update_slice %0, %arg2, %c_1, %c_0, %c : (tensor<144x1024x1008xf64>, tensor<128x1x1008xf64>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<144x1024x1008xf64>
// CHECK-NEXT:    return %1 : tensor<144x1024x1008xf64>
// CHECK-NEXT:  }

// -----

// A negative start stays negative when narrowed (and then clamps to zero).
// CHECK-LABEL: func.func @negative_start
// CHECK: %[[C:.+]] = stablehlo.constant dense<-1> : tensor<i32>
// CHECK: stablehlo.dynamic_update_slice %arg0, %arg1, %[[C]]
func.func @negative_start(%x: tensor<4xf32>, %u: tensor<1xf32>) -> tensor<4xf32> {
  %c = stablehlo.constant dense<-1> : tensor<i16>
  %d = stablehlo.dynamic_update_slice %x, %u, %c : (tensor<4xf32>, tensor<1xf32>, tensor<i16>) -> tensor<4xf32>
  return %d : tensor<4xf32>
}

// -----

// An unsigned start of 2^32 - 1 is not representable as an i32.
// CHECK-LABEL: func.func @unsigned_start
// CHECK: stablehlo.dynamic_update_slice %arg0, %arg1, %c : (tensor<4xf32>, tensor<1xf32>, tensor<ui32>)
func.func @unsigned_start(%x: tensor<4xf32>, %u: tensor<1xf32>) -> tensor<4xf32> {
  %c = stablehlo.constant dense<4294967295> : tensor<ui32>
  %d = stablehlo.dynamic_update_slice %x, %u, %c : (tensor<4xf32>, tensor<1xf32>, tensor<ui32>) -> tensor<4xf32>
  return %d : tensor<4xf32>
}
