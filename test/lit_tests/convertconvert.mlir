// RUN: enzymexlamlir-opt --enzyme-hlo-opt %s | FileCheck %s

module {

  func.func @main(%a : tensor<4xf32>) -> tensor<4xf32> {
    %conv0 = stablehlo.convert %a : (tensor<4xf32>) -> tensor<4xbf16>
    %conv = stablehlo.convert %conv0 : (tensor<4xbf16>) -> tensor<4xf32>
    return %conv : tensor<4xf32>
  }

  func.func @main2(%a : tensor<4xf64>) -> tensor<4xbf16> {
    %conv0 = stablehlo.convert %a : (tensor<4xf64>) -> tensor<4xf32>
    %conv = stablehlo.convert %conv0 : (tensor<4xf32>) -> tensor<4xbf16>
    return %conv : tensor<4xbf16>
  }

  func.func @main3(%arg0: tensor<1x2x3x20xi32>) -> tensor<1x2x3x20xi16> {
    %0 = stablehlo.convert %arg0 : (tensor<1x2x3x20xi32>) -> tensor<1x2x3x20xi64>
    %1 = stablehlo.convert %0 : (tensor<1x2x3x20xi64>) -> tensor<1x2x3x20xi16>
    return %1 : tensor<1x2x3x20xi16>
  }

  func.func @fail1(%arg0: tensor<1x2x3x20xi32>) -> tensor<1x2x3x20xi64> {
    %0 = stablehlo.convert %arg0 : (tensor<1x2x3x20xi32>) -> tensor<1x2x3x20xi4>
    %1 = stablehlo.convert %0 : (tensor<1x2x3x20xi4>) -> tensor<1x2x3x20xi64>
    return %1 : tensor<1x2x3x20xi64>
  }

  func.func @f64_f32_f64(%a : tensor<4xf64>) -> (tensor<4xf32>, tensor<4xf64>) {
    %conv0 = stablehlo.convert %a : (tensor<4xf64>) -> tensor<4xf32>
    %conv = stablehlo.convert %conv0 : (tensor<4xf32>) -> tensor<4xf64>
    return %conv0, %conv : tensor<4xf32>, tensor<4xf64>
  }

  func.func @f16_bf16_f16(%a : tensor<4xf16>) -> tensor<4xf16> {
    %conv0 = stablehlo.convert %a : (tensor<4xf16>) -> tensor<4xbf16>
    %conv = stablehlo.convert %conv0 : (tensor<4xbf16>) -> tensor<4xf16>
    return %conv : tensor<4xf16>
  }

  func.func @bf16_f16_bf16(%a : tensor<4xbf16>) -> tensor<4xbf16> {
    %conv0 = stablehlo.convert %a : (tensor<4xbf16>) -> tensor<4xf16>
    %conv = stablehlo.convert %conv0 : (tensor<4xf16>) -> tensor<4xbf16>
    return %conv : tensor<4xbf16>
  }

  func.func @f32_f64_f32(%a : tensor<4xf32>) -> tensor<4xf32> {
    %conv0 = stablehlo.convert %a : (tensor<4xf32>) -> tensor<4xf64>
    %conv = stablehlo.convert %conv0 : (tensor<4xf64>) -> tensor<4xf32>
    return %conv : tensor<4xf32>
  }

  func.func @f16_f32_f64(%a : tensor<4xf16>) -> tensor<4xf64> {
    %conv0 = stablehlo.convert %a : (tensor<4xf16>) -> tensor<4xf32>
    %conv = stablehlo.convert %conv0 : (tensor<4xf32>) -> tensor<4xf64>
    return %conv : tensor<4xf64>
  }

  func.func @f16_f32_bf16(%a : tensor<4xf16>) -> tensor<4xbf16> {
    %conv0 = stablehlo.convert %a : (tensor<4xf16>) -> tensor<4xf32>
    %conv = stablehlo.convert %conv0 : (tensor<4xf32>) -> tensor<4xbf16>
    return %conv : tensor<4xbf16>
  }

  func.func @f8_f16_f8(%a : tensor<4xf8E4M3FN>) -> tensor<4xf8E4M3FN> {
    %conv0 = stablehlo.convert %a : (tensor<4xf8E4M3FN>) -> tensor<4xf16>
    %conv = stablehlo.convert %conv0 : (tensor<4xf16>) -> tensor<4xf8E4M3FN>
    return %conv : tensor<4xf8E4M3FN>
  }

  func.func @f8_inf_loss(%a : tensor<4xf8E5M2>) -> tensor<4xf8E5M2> {
    %conv0 = stablehlo.convert %a : (tensor<4xf8E5M2>) -> tensor<4xf8E4M3FN>
    %conv = stablehlo.convert %conv0 : (tensor<4xf8E4M3FN>) -> tensor<4xf8E5M2>
    return %conv : tensor<4xf8E5M2>
  }
}

// CHECK-LABEL: func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
// CHECK-NEXT:    %[[V0:.+]] = stablehlo.convert %arg0 : (tensor<4xf32>) -> tensor<4xbf16>
// CHECK-NEXT:    %[[V1:.+]] = stablehlo.convert %[[V0]] : (tensor<4xbf16>) -> tensor<4xf32>
// CHECK-NEXT:    return %[[V1]] : tensor<4xf32>
// CHECK-NEXT:  }
// CHECK-LABEL: func.func @main2(%arg0: tensor<4xf64>) -> tensor<4xbf16> {
// CHECK-NEXT:    %[[V0:.+]] = stablehlo.convert %arg0 : (tensor<4xf64>) -> tensor<4xf32>
// CHECK-NEXT:    %[[V1:.+]] = stablehlo.convert %[[V0]] : (tensor<4xf32>) -> tensor<4xbf16>
// CHECK-NEXT:    return %[[V1]] : tensor<4xbf16>
// CHECK-NEXT:  }
// CHECK: func.func @main3(%arg0: tensor<1x2x3x20xi32>) -> tensor<1x2x3x20xi16> {
// CHECK-NEXT:     %0 = stablehlo.convert %arg0 : (tensor<1x2x3x20xi32>) -> tensor<1x2x3x20xi16>
// CHECK-NEXT:     return %0 : tensor<1x2x3x20xi16>
// CHECK-NEXT: }
// CHECK: func.func @fail1(%arg0: tensor<1x2x3x20xi32>) -> tensor<1x2x3x20xi64> {
// CHECK-NEXT:     %0 = stablehlo.convert %arg0 : (tensor<1x2x3x20xi32>) -> tensor<1x2x3x20xi4>
// CHECK-NEXT:     %1 = stablehlo.convert %0 : (tensor<1x2x3x20xi4>) -> tensor<1x2x3x20xi64>
// CHECK-NEXT:     return %1 : tensor<1x2x3x20xi64>
// CHECK-NEXT: }
// CHECK-LABEL: func.func @f64_f32_f64(%arg0: tensor<4xf64>) -> (tensor<4xf32>, tensor<4xf64>) {
// CHECK-NEXT:    %[[V0:.+]] = stablehlo.convert %arg0 : (tensor<4xf64>) -> tensor<4xf32>
// CHECK-NEXT:    %[[V1:.+]] = stablehlo.convert %[[V0]] : (tensor<4xf32>) -> tensor<4xf64>
// CHECK-NEXT:    return %[[V0]], %[[V1]] : tensor<4xf32>, tensor<4xf64>
// CHECK-NEXT:  }
// CHECK-LABEL: func.func @f16_bf16_f16(%arg0: tensor<4xf16>) -> tensor<4xf16> {
// CHECK-NEXT:    %[[V0:.+]] = stablehlo.convert %arg0 : (tensor<4xf16>) -> tensor<4xbf16>
// CHECK-NEXT:    %[[V1:.+]] = stablehlo.convert %[[V0]] : (tensor<4xbf16>) -> tensor<4xf16>
// CHECK-NEXT:    return %[[V1]] : tensor<4xf16>
// CHECK-NEXT:  }
// CHECK-LABEL: func.func @bf16_f16_bf16(%arg0: tensor<4xbf16>) -> tensor<4xbf16> {
// CHECK-NEXT:    %[[V0:.+]] = stablehlo.convert %arg0 : (tensor<4xbf16>) -> tensor<4xf16>
// CHECK-NEXT:    %[[V1:.+]] = stablehlo.convert %[[V0]] : (tensor<4xf16>) -> tensor<4xbf16>
// CHECK-NEXT:    return %[[V1]] : tensor<4xbf16>
// CHECK-NEXT:  }
// CHECK-LABEL: func.func @f32_f64_f32(%arg0: tensor<4xf32>) -> tensor<4xf32> {
// CHECK-NEXT:    return %arg0 : tensor<4xf32>
// CHECK-NEXT:  }
// CHECK-LABEL: func.func @f16_f32_f64(%arg0: tensor<4xf16>) -> tensor<4xf64> {
// CHECK-NEXT:    %[[V0:.+]] = stablehlo.convert %arg0 : (tensor<4xf16>) -> tensor<4xf64>
// CHECK-NEXT:    return %[[V0]] : tensor<4xf64>
// CHECK-NEXT:  }
// CHECK-LABEL: func.func @f16_f32_bf16(%arg0: tensor<4xf16>) -> tensor<4xbf16> {
// CHECK-NEXT:    %[[V0:.+]] = stablehlo.convert %arg0 : (tensor<4xf16>) -> tensor<4xbf16>
// CHECK-NEXT:    return %[[V0]] : tensor<4xbf16>
// CHECK-NEXT:  }
// CHECK-LABEL: func.func @f8_f16_f8(%arg0: tensor<4xf8E4M3FN>) -> tensor<4xf8E4M3FN> {
// CHECK-NEXT:    return %arg0 : tensor<4xf8E4M3FN>
// CHECK-NEXT:  }
// CHECK-LABEL: func.func @f8_inf_loss(%arg0: tensor<4xf8E5M2>) -> tensor<4xf8E5M2> {
// CHECK-NEXT:    %[[V0:.+]] = stablehlo.convert %arg0 : (tensor<4xf8E5M2>) -> tensor<4xf8E4M3FN>
// CHECK-NEXT:    %[[V1:.+]] = stablehlo.convert %[[V0]] : (tensor<4xf8E4M3FN>) -> tensor<4xf8E5M2>
// CHECK-NEXT:    return %[[V1]] : tensor<4xf8E5M2>
// CHECK-NEXT:  }
