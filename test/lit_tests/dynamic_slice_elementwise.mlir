// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(enzyme-hlo-generate-td{patterns=dynamic_slice_elementwise<1>},transform-interpreter,enzyme-hlo-remove-transform)" %s | FileCheck %s

func.func @main1(%arg0: tensor<16xf64>, %arg1: tensor<i32>) -> (tensor<5xf32>) {
  %0 = stablehlo.convert %arg0 : (tensor<16xf64>) -> tensor<16xf32>
  %1 = stablehlo.dynamic_slice %0, %arg1, sizes = [5] : (tensor<16xf32>, tensor<i32>) -> tensor<5xf32>
  return %1 : tensor<5xf32>
}

// CHECK: func.func @main1(%arg0: tensor<16xf64>, %arg1: tensor<i32>) -> tensor<5xf32> {
// CHECK-NEXT:   %0 = stablehlo.dynamic_slice %arg0, %arg1, sizes = [5] : (tensor<16xf64>, tensor<i32>) -> tensor<5xf64>
// CHECK-NEXT:   %1 = stablehlo.convert %0 : (tensor<5xf64>) -> tensor<5xf32>
// CHECK-NEXT:   return %1 : tensor<5xf32>
// CHECK-NEXT: }


func.func @main2(%arg0: tensor<16xf64>, %arg1: tensor<i32>, %arg2: tensor<16xf64>) -> (tensor<5xf64>) {
  %0 = stablehlo.add %arg0, %arg2 : tensor<16xf64>
  %1 = stablehlo.dynamic_slice %0, %arg1, sizes = [5] : (tensor<16xf64>, tensor<i32>) -> tensor<5xf64>
  return %1 : tensor<5xf64>
}

// CHECK: func.func @main2(%arg0: tensor<16xf64>, %arg1: tensor<i32>, %arg2: tensor<16xf64>) -> tensor<5xf64> {
// CHECK-NEXT:   %0 = stablehlo.dynamic_slice %arg0, %arg1, sizes = [5] : (tensor<16xf64>, tensor<i32>) -> tensor<5xf64>
// CHECK-NEXT:   %1 = stablehlo.dynamic_slice %arg2, %arg1, sizes = [5] : (tensor<16xf64>, tensor<i32>) -> tensor<5xf64>
// CHECK-NEXT:   %2 = stablehlo.add %0, %1 : tensor<5xf64>
// CHECK-NEXT:   return %2 : tensor<5xf64>
// CHECK-NEXT: }

func.func @main3(%arg0: tensor<16x32xf64>, %arg1: tensor<i32>, %arg2: tensor<16x32xf64>) -> (tensor<5x18xf64>, tensor<10x20xf64>) {
  %c5 = stablehlo.constant dense<5> : tensor<i32>
  %c7 = stablehlo.constant dense<7> : tensor<i32>
  %0 = stablehlo.add %arg0, %arg2 : tensor<16x32xf64>
  %1 = stablehlo.dynamic_slice %0, %arg1, %c5, sizes = [5, 18] : (tensor<16x32xf64>, tensor<i32>, tensor<i32>) -> tensor<5x18xf64>
  %2 = stablehlo.dynamic_slice %0, %arg1, %c7, sizes = [10, 20] : (tensor<16x32xf64>, tensor<i32>, tensor<i32>) -> tensor<10x20xf64>
  return %1, %2 : tensor<5x18xf64>, tensor<10x20xf64>
}

// CHECK: func.func @main3(%arg0: tensor<16x32xf64>, %arg1: tensor<i32>, %arg2: tensor<16x32xf64>) -> (tensor<5x18xf64>, tensor<10x20xf64>) {
// CHECK-NEXT:   %c = stablehlo.constant dense<5> : tensor<i32>
// CHECK-NEXT:   %0 = stablehlo.dynamic_slice %arg0, %arg1, %c, sizes = [10, 22] : (tensor<16x32xf64>, tensor<i32>, tensor<i32>) -> tensor<10x22xf64>
// CHECK-NEXT:   %1 = stablehlo.dynamic_slice %arg2, %arg1, %c, sizes = [10, 22] : (tensor<16x32xf64>, tensor<i32>, tensor<i32>) -> tensor<10x22xf64>
// CHECK-NEXT:   %2 = stablehlo.add %0, %1 : tensor<10x22xf64>
// CHECK-NEXT:   %3 = stablehlo.slice %2 [0:10, 2:22] : (tensor<10x22xf64>) -> tensor<10x20xf64>
// CHECK-NEXT:   %4 = stablehlo.slice %2 [0:5, 0:18] : (tensor<10x22xf64>) -> tensor<5x18xf64>
// CHECK-NEXT:   return %4, %3 : tensor<5x18xf64>, tensor<10x20xf64>
// CHECK-NEXT: }

func.func @main4_fail(%arg0: tensor<16x32xf64>, %arg1: tensor<i32>, %arg2: tensor<16x32xf64>) -> (tensor<5x18xf64>, tensor<10x20xf64>) {
  %c5 = stablehlo.constant dense<5> : tensor<i32>
  %c7 = stablehlo.constant dense<7> : tensor<i32>
  %0 = stablehlo.add %arg0, %arg2 : tensor<16x32xf64>
  // CHECK: stablehlo.dynamic_slice %0, %arg1, %c, sizes = [5, 18]
  %1 = stablehlo.dynamic_slice %0, %arg1, %c5, sizes = [5, 18] : (tensor<16x32xf64>, tensor<i32>, tensor<i32>) -> tensor<5x18xf64>
  // CHECK: stablehlo.dynamic_slice %0, %c_0, %arg1, sizes = [10, 20]
  %2 = stablehlo.dynamic_slice %0, %c7, %arg1, sizes = [10, 20] : (tensor<16x32xf64>, tensor<i32>, tensor<i32>) -> tensor<10x20xf64>
  return %1, %2 : tensor<5x18xf64>, tensor<10x20xf64>
}

// Clamped upper-OOB constant starts: both start 6 and start 7 with size 3 on
// dim 8 clamp to start 5, so the merged slice is [5:8] (size 3), not [4:8].
func.func @clamped_oob_starts(%arg0: tensor<8xf64>) -> (tensor<3xf64>, tensor<3xf64>) {
  %c6 = stablehlo.constant dense<6> : tensor<i32>
  %c7 = stablehlo.constant dense<7> : tensor<i32>
  %0 = stablehlo.negate %arg0 : tensor<8xf64>
  %1 = stablehlo.dynamic_slice %0, %c6, sizes = [3] : (tensor<8xf64>, tensor<i32>) -> tensor<3xf64>
  %2 = stablehlo.dynamic_slice %0, %c7, sizes = [3] : (tensor<8xf64>, tensor<i32>) -> tensor<3xf64>
  return %1, %2 : tensor<3xf64>, tensor<3xf64>
}

// CHECK-LABEL: func.func @clamped_oob_starts(
// CHECK-SAME: %[[A0:[^ ,:)]+]]: tensor<8xf64>) -> (tensor<3xf64>, tensor<3xf64>) {
// CHECK-NEXT: %[[S:[^ ,:)]+]] = stablehlo.slice %[[A0]] [5:8] : (tensor<8xf64>) -> tensor<3xf64>
// CHECK-NEXT: %[[N:[^ ,:)]+]] = stablehlo.negate %[[S]] : tensor<3xf64>
// CHECK-NEXT: return %[[N]], %[[N]] : tensor<3xf64>, tensor<3xf64>
// CHECK-NEXT: }

// Negative constant start (-1 clamps to 0, must not collide with any sentinel
// or abort in DynamicSliceOpCreate).
func.func @negative_and_positive_starts(%arg0: tensor<8xf64>) -> (tensor<3xf64>, tensor<3xf64>) {
  %cm1 = stablehlo.constant dense<-1> : tensor<i32>
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %0 = stablehlo.negate %arg0 : tensor<8xf64>
  %1 = stablehlo.dynamic_slice %0, %c2, sizes = [3] : (tensor<8xf64>, tensor<i32>) -> tensor<3xf64>
  %2 = stablehlo.dynamic_slice %0, %cm1, sizes = [3] : (tensor<8xf64>, tensor<i32>) -> tensor<3xf64>
  return %1, %2 : tensor<3xf64>, tensor<3xf64>
}

// CHECK-LABEL: func.func @negative_and_positive_starts(
// CHECK-SAME: %[[A0:[^ ,:)]+]]: tensor<8xf64>) -> (tensor<3xf64>, tensor<3xf64>) {
// CHECK-NEXT: %[[S:[^ ,:)]+]] = stablehlo.slice %[[A0]] [0:5] : (tensor<8xf64>) -> tensor<5xf64>
// CHECK-NEXT: %[[N:[^ ,:)]+]] = stablehlo.negate %[[S]] : tensor<5xf64>
// CHECK-NEXT: %[[R2:[^ ,:)]+]] = stablehlo.slice %[[N]] [0:3] : (tensor<5xf64>) -> tensor<3xf64>
// CHECK-NEXT: %[[R1:[^ ,:)]+]] = stablehlo.slice %[[N]] [2:5] : (tensor<5xf64>) -> tensor<3xf64>
// CHECK-NEXT: return %[[R1]], %[[R2]] : tensor<3xf64>, tensor<3xf64>
// CHECK-NEXT: }

// Unsigned starts with MSB set (150 and 255 in ui8: 150 stays 150, 255 clamps
// to 197; neither is sign-extended negative).
func.func @unsigned_msb_starts(%arg0: tensor<200xf64>) -> (tensor<3xf64>, tensor<3xf64>) {
  %c150 = stablehlo.constant dense<150> : tensor<ui8>
  %c255 = stablehlo.constant dense<255> : tensor<ui8>
  %0 = stablehlo.negate %arg0 : tensor<200xf64>
  %1 = stablehlo.dynamic_slice %0, %c150, sizes = [3] : (tensor<200xf64>, tensor<ui8>) -> tensor<3xf64>
  %2 = stablehlo.dynamic_slice %0, %c255, sizes = [3] : (tensor<200xf64>, tensor<ui8>) -> tensor<3xf64>
  return %1, %2 : tensor<3xf64>, tensor<3xf64>
}

// CHECK-LABEL: func.func @unsigned_msb_starts(
// CHECK-SAME: %[[A0:[^ ,:)]+]]: tensor<200xf64>) -> (tensor<3xf64>, tensor<3xf64>) {
// CHECK-NEXT: %[[S:[^ ,:)]+]] = stablehlo.slice %[[A0]] [150:200] : (tensor<200xf64>) -> tensor<50xf64>
// CHECK-NEXT: %[[N:[^ ,:)]+]] = stablehlo.negate %[[S]] : tensor<50xf64>
// CHECK-NEXT: %[[R2:[^ ,:)]+]] = stablehlo.slice %[[N]] [47:50] : (tensor<50xf64>) -> tensor<3xf64>
// CHECK-NEXT: %[[R1:[^ ,:)]+]] = stablehlo.slice %[[N]] [0:3] : (tensor<50xf64>) -> tensor<3xf64>
// CHECK-NEXT: return %[[R1]], %[[R2]] : tensor<3xf64>, tensor<3xf64>
// CHECK-NEXT: }

// 0-D tensors have empty start_indices (previously crashed indexing [0]).
func.func @zero_dim_starts(%arg0: tensor<f64>) -> (tensor<f64>, tensor<f64>) {
  %0 = stablehlo.negate %arg0 : tensor<f64>
  %1 = stablehlo.dynamic_slice %0, sizes = [] : (tensor<f64>) -> tensor<f64>
  %2 = stablehlo.dynamic_slice %0, sizes = [] : (tensor<f64>) -> tensor<f64>
  return %1, %2 : tensor<f64>, tensor<f64>
}

// CHECK-LABEL: func.func @zero_dim_starts(
// CHECK-SAME: %[[A0:[^ ,:)]+]]: tensor<f64>) -> (tensor<f64>, tensor<f64>) {
// CHECK-NEXT: %[[N:[^ ,:)]+]] = stablehlo.negate %[[A0]] : tensor<f64>
// CHECK-NEXT: return %[[N]], %[[N]] : tensor<f64>, tensor<f64>
// CHECK-NEXT: }

