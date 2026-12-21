// RUN: enzymexlamlir-opt --enzyme-hlo-opt %s | FileCheck %s

func.func @max_i1(%arg0: tensor<8xi1>) -> tensor<i1> {
  %0 = stablehlo.slice %arg0 [0:1] : (tensor<8xi1>) -> tensor<1xi1>
  %1 = stablehlo.reshape %0 : (tensor<1xi1>) -> tensor<i1>
  %2 = stablehlo.slice %arg0 [1:2] : (tensor<8xi1>) -> tensor<1xi1>
  %3 = stablehlo.reshape %2 : (tensor<1xi1>) -> tensor<i1>
  %4 = stablehlo.maximum %1, %3 : tensor<i1>
  return %4 : tensor<i1>
}

// CHECK-LABEL: func.func @max_i1
// CHECK: stablehlo.constant dense<false> : tensor<i1>
// CHECK: stablehlo.reduce

func.func @max_ui8(%arg0: tensor<8xui8>) -> tensor<ui8> {
  %0 = stablehlo.slice %arg0 [0:1] : (tensor<8xui8>) -> tensor<1xui8>
  %1 = stablehlo.reshape %0 : (tensor<1xui8>) -> tensor<ui8>
  %2 = stablehlo.slice %arg0 [1:2] : (tensor<8xui8>) -> tensor<1xui8>
  %3 = stablehlo.reshape %2 : (tensor<1xui8>) -> tensor<ui8>
  %4 = stablehlo.maximum %1, %3 : tensor<ui8>
  return %4 : tensor<ui8>
}

// CHECK-LABEL: func.func @max_ui8
// CHECK: stablehlo.constant dense<0> : tensor<ui8>
// CHECK: stablehlo.reduce
