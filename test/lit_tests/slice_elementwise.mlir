// RUN: enzymexlamlir-opt --split-input-file --pass-pipeline="builtin.module(enzyme-hlo-generate-td{patterns=slice_elementwise<1>},transform-interpreter,enzyme-hlo-remove-transform)" %s | FileCheck %s

func.func @main(%arg0: tensor<16xf64>) -> (tensor<3xf64>, tensor<3xf64>, tensor<3xf64>) {
  %27 = stablehlo.convert %arg0 : tensor<16xf64>
  %28 = stablehlo.slice %27 [1:12:5] : (tensor<16xf64>) -> tensor<3xf64>
  %31 = stablehlo.slice %27 [2:13:5] : (tensor<16xf64>) -> tensor<3xf64>
  %34 = stablehlo.slice %27 [4:15:5] : (tensor<16xf64>) -> tensor<3xf64>
  return %28, %31, %34 : tensor<3xf64>, tensor<3xf64>, tensor<3xf64>
}

// CHECK: func.func @main(%arg0: tensor<16xf64>) -> (tensor<3xf64>, tensor<3xf64>, tensor<3xf64>) {
// CHECK-NEXT:    %0 = stablehlo.slice %arg0 [1:15] : (tensor<16xf64>) -> tensor<14xf64>
// CHECK-NEXT:    %1 = stablehlo.convert %0 : tensor<14xf64>
// CHECK-NEXT:    %2 = stablehlo.slice %1 [3:14:5] : (tensor<14xf64>) -> tensor<3xf64>
// CHECK-NEXT:    %3 = stablehlo.slice %1 [1:12:5] : (tensor<14xf64>) -> tensor<3xf64>
// CHECK-NEXT:    %4 = stablehlo.slice %1 [0:11:5] : (tensor<14xf64>) -> tensor<3xf64>
// CHECK-NEXT:    return %4, %3, %2 : tensor<3xf64>, tensor<3xf64>, tensor<3xf64>
// CHECK-NEXT:  }

// -----

func.func @strided_aligned_odd_span(%arg0: tensor<16xf64>) -> (tensor<5xf64>, tensor<5xf64>) {
  %0 = stablehlo.negate %arg0 : tensor<16xf64>
  %1 = stablehlo.slice %0 [1:10:2] : (tensor<16xf64>) -> tensor<5xf64>
  %2 = stablehlo.slice %0 [3:12:2] : (tensor<16xf64>) -> tensor<5xf64>
  return %1, %2 : tensor<5xf64>, tensor<5xf64>
}

// CHECK-LABEL: func.func @strided_aligned_odd_span(
// CHECK-SAME:    %[[ARG0:.*]]: tensor<16xf64>) -> (tensor<5xf64>, tensor<5xf64>) {
// CHECK-NEXT:    %[[SL:.*]] = stablehlo.slice %[[ARG0]] [1:12:2] : (tensor<16xf64>) -> tensor<6xf64>
// CHECK-NEXT:    %[[NEG:.*]] = stablehlo.negate %[[SL]] : tensor<6xf64>
// CHECK-DAG:     %[[R2:.*]] = stablehlo.slice %[[NEG]] [1:6] : (tensor<6xf64>) -> tensor<5xf64>
// CHECK-DAG:     %[[R1:.*]] = stablehlo.slice %[[NEG]] [0:5] : (tensor<6xf64>) -> tensor<5xf64>
// CHECK:         return %[[R1]], %[[R2]] : tensor<5xf64>, tensor<5xf64>
// CHECK-NEXT:  }

// -----

func.func @strided_aligned_even_span(%arg0: tensor<16xf64>) -> (tensor<4xf64>, tensor<4xf64>) {
  %0 = stablehlo.negate %arg0 : tensor<16xf64>
  %1 = stablehlo.slice %0 [2:10:2] : (tensor<16xf64>) -> tensor<4xf64>
  %2 = stablehlo.slice %0 [6:14:2] : (tensor<16xf64>) -> tensor<4xf64>
  return %1, %2 : tensor<4xf64>, tensor<4xf64>
}

// CHECK-LABEL: func.func @strided_aligned_even_span(
// CHECK-SAME:    %[[ARG0:.*]]: tensor<16xf64>) -> (tensor<4xf64>, tensor<4xf64>) {
// CHECK-NEXT:    %[[SL:.*]] = stablehlo.slice %[[ARG0]] [2:14:2] : (tensor<16xf64>) -> tensor<6xf64>
// CHECK-NEXT:    %[[NEG:.*]] = stablehlo.negate %[[SL]] : tensor<6xf64>
// CHECK-DAG:     %[[R2:.*]] = stablehlo.slice %[[NEG]] [2:6] : (tensor<6xf64>) -> tensor<4xf64>
// CHECK-DAG:     %[[R1:.*]] = stablehlo.slice %[[NEG]] [0:4] : (tensor<6xf64>) -> tensor<4xf64>
// CHECK:         return %[[R1]], %[[R2]] : tensor<4xf64>, tensor<4xf64>
// CHECK-NEXT:  }
