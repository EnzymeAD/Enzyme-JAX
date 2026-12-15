// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(enzyme-hlo-opt{max_constant_expansion=1})" %s | FileCheck %s
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(enzyme-hlo-generate-td{patterns=reduce_pad},transform-interpreter,enzyme-hlo-remove-transform)" %s | FileCheck %s --check-prefix=REDUCEPAD

module {
  func.func @main(%a : tensor<2x3x1xf32>, %b : tensor<f32>) -> tensor<6x1xf32> {
    %pv = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %pad = stablehlo.pad %a, %pv, low = [1, 2, 0], high = [3, 4, 0], interior = [0, 1, 0] : (tensor<2x3x1xf32>, tensor<f32>) -> tensor<6x11x1xf32>
    %conv = stablehlo.reduce(%pad init: %b) applies stablehlo.add across dimensions = [1] : (tensor<6x11x1xf32>, tensor<f32>) -> tensor<6x1xf32>
    return %conv : tensor<6x1xf32>
  }
}

// CHECK:  func.func @main(%arg0: tensor<2x3x1xf32>, %arg1: tensor<f32>) -> tensor<6x1xf32> {
// CHECK-NEXT:    %[[i1:.+]] = stablehlo.reduce(%arg0 init: %arg1) applies stablehlo.add across dimensions = [1] : (tensor<2x3x1xf32>, tensor<f32>) -> tensor<2x1xf32>
// CHECK-NEXT:    %[[i2:.+]] = stablehlo.pad %[[i1]], %arg1, low = [1, 0], high = [3, 0], interior = [0, 0] : (tensor<2x1xf32>, tensor<f32>) -> tensor<6x1xf32>
// CHECK-NEXT:    return %[[i2]] : tensor<6x1xf32>
// CHECK-NEXT:  }

module {
  func.func @main(%a : tensor<2x3x1xf32>, %b : tensor<f32>) -> tensor<6x1xf32> {
    %pv = stablehlo.constant dense<3.000000e+00> : tensor<f32>
    %pad = stablehlo.pad %a, %pv, low = [1, 2, 0], high = [3, 4, 0], interior = [0, 1, 0] : (tensor<2x3x1xf32>, tensor<f32>) -> tensor<6x11x1xf32>
    %conv = stablehlo.reduce(%pad init: %b) applies stablehlo.add across dimensions = [1] : (tensor<6x11x1xf32>, tensor<f32>) -> tensor<6x1xf32>
    return %conv : tensor<6x1xf32>
  }
}

// CHECK: func.func @main(%arg0: tensor<2x3x1xf32>, %arg1: tensor<f32>) -> tensor<6x1xf32> {
// CHECK-NEXT:     %cst = stablehlo.constant dense<3.300000e+01> : tensor<f32>
// CHECK-NEXT:     %cst_0 = stablehlo.constant dense<2.400000e+01> : tensor<2x1xf32>
// CHECK-NEXT:     %0 = stablehlo.reduce(%arg0 init: %arg1) applies stablehlo.add across dimensions = [1] : (tensor<2x3x1xf32>, tensor<f32>) -> tensor<2x1xf32>
// CHECK-NEXT:     %1 = stablehlo.add %0, %cst_0 : tensor<2x1xf32>
// CHECK-NEXT:     %2 = stablehlo.add %arg1, %cst : tensor<f32>
// CHECK-NEXT:     %3 = stablehlo.pad %1, %2, low = [1, 0], high = [3, 0], interior = [0, 0] : (tensor<2x1xf32>, tensor<f32>) -> tensor<6x1xf32>
// CHECK-NEXT:     return %3 : tensor<6x1xf32>
// CHECK-NEXT: }

module {
  func.func @main(%arg0: tensor<3xf32>) -> tensor<27xf32> {
    %cst = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %cst_0 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %0 = stablehlo.reshape %arg0 : (tensor<3xf32>) -> tensor<1x3xf32>
    %1 = stablehlo.pad %0, %cst_0, low = [2, 3], high = [24, 26], interior = [0, 0] : (tensor<1x3xf32>, tensor<f32>) -> tensor<27x32xf32>
    %2 = stablehlo.reduce(%1 init: %cst) applies stablehlo.maximum across dimensions = [1] : (tensor<27x32xf32>, tensor<f32>) -> tensor<27xf32>
    return %2 : tensor<27xf32>
  }
}

// CHECK: func.func @main(%arg0: tensor<3xf32>) -> tensor<27xf32> {
// CHECK-NEXT:     %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:     %cst_0 = stablehlo.constant dense<0.000000e+00> : tensor<1xf32>
// CHECK-NEXT:     %cst_1 = stablehlo.constant dense<0xFF800000> : tensor<f32>
// CHECK-NEXT:     %0 = stablehlo.reshape %arg0 : (tensor<3xf32>) -> tensor<1x3xf32>
// CHECK-NEXT:     %1 = stablehlo.reduce(%0 init: %cst_1) applies stablehlo.maximum across dimensions = [1] : (tensor<1x3xf32>, tensor<f32>) -> tensor<1xf32>
// CHECK-NEXT:     %2 = stablehlo.maximum %1, %cst_0 : tensor<1xf32>
// CHECK-NEXT:     %3 = stablehlo.pad %2, %cst, low = [2], high = [24], interior = [0] : (tensor<1xf32>, tensor<f32>) -> tensor<27xf32>
// CHECK-NEXT:     return %3 : tensor<27xf32>
// CHECK-NEXT: }

module {
  func.func @main(%arg0: tensor<3xf32>) -> tensor<27xf32> {
    %cst = stablehlo.constant dense<0x7F800000> : tensor<f32>
    %cst_0 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %0 = stablehlo.reshape %arg0 : (tensor<3xf32>) -> tensor<1x3xf32>
    %1 = stablehlo.pad %0, %cst_0, low = [2, 3], high = [24, 26], interior = [0, 0] : (tensor<1x3xf32>, tensor<f32>) -> tensor<27x32xf32>
    %2 = stablehlo.reduce(%1 init: %cst) applies stablehlo.minimum across dimensions = [1] : (tensor<27x32xf32>, tensor<f32>) -> tensor<27xf32>
    return %2 : tensor<27xf32>
  }
}

// CHECK: func.func @main(%arg0: tensor<3xf32>) -> tensor<27xf32> {
// CHECK-NEXT:     %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:     %cst_0 = stablehlo.constant dense<0.000000e+00> : tensor<1xf32>
// CHECK-NEXT:     %cst_1 = stablehlo.constant dense<0x7F800000> : tensor<f32>
// CHECK-NEXT:     %0 = stablehlo.reshape %arg0 : (tensor<3xf32>) -> tensor<1x3xf32>
// CHECK-NEXT:     %1 = stablehlo.reduce(%0 init: %cst_1) applies stablehlo.minimum across dimensions = [1] : (tensor<1x3xf32>, tensor<f32>) -> tensor<1xf32>
// CHECK-NEXT:     %2 = stablehlo.minimum %1, %cst_0 : tensor<1xf32>
// CHECK-NEXT:     %3 = stablehlo.pad %2, %cst, low = [2], high = [24], interior = [0] : (tensor<1xf32>, tensor<f32>) -> tensor<27xf32>
// CHECK-NEXT:     return %3 : tensor<27xf32>
// CHECK-NEXT: }

module {
  func.func @main(%arg0: tensor<3xf32>) -> tensor<27xf32> {
    %cst = stablehlo.constant dense<1.000000e+00> : tensor<f32>
    %0 = stablehlo.reshape %arg0 : (tensor<3xf32>) -> tensor<1x3xf32>
    %1 = stablehlo.pad %0, %cst, low = [2, 3], high = [24, 26], interior = [0, 0] : (tensor<1x3xf32>, tensor<f32>) -> tensor<27x32xf32>
    %2 = stablehlo.reduce(%1 init: %cst) applies stablehlo.multiply across dimensions = [1] : (tensor<27x32xf32>, tensor<f32>) -> tensor<27xf32>
    return %2 : tensor<27xf32>
  }
}

// CHECK: func.func @main(%arg0: tensor<3xf32>) -> tensor<27xf32> {
// CHECK-NEXT:     %cst = stablehlo.constant dense<1.000000e+00> : tensor<f32>
// CHECK-NEXT:     %0 = stablehlo.reshape %arg0 : (tensor<3xf32>) -> tensor<1x3xf32>
// CHECK-NEXT:     %1 = stablehlo.reduce(%0 init: %cst) applies stablehlo.multiply across dimensions = [1] : (tensor<1x3xf32>, tensor<f32>) -> tensor<1xf32>
// CHECK-NEXT:     %2 = stablehlo.pad %1, %cst, low = [2], high = [24], interior = [0] : (tensor<1xf32>, tensor<f32>) -> tensor<27xf32>
// CHECK-NEXT:     return %2 : tensor<27xf32>
// CHECK-NEXT: }

module {
  func.func @main(%arg0: tensor<3xf32>) -> tensor<27xf32> {
    %cst = stablehlo.constant dense<1.000000e+00> : tensor<f32>
    %cst_0 = stablehlo.constant dense<1.100000e+00> : tensor<f32>
    %0 = stablehlo.reshape %arg0 : (tensor<3xf32>) -> tensor<1x3xf32>
    %1 = stablehlo.pad %0, %cst_0, low = [2, 3], high = [24, 26], interior = [0, 0] : (tensor<1x3xf32>, tensor<f32>) -> tensor<27x32xf32>
    %2 = stablehlo.reduce(%1 init: %cst) applies stablehlo.multiply across dimensions = [1] : (tensor<27x32xf32>, tensor<f32>) -> tensor<27xf32>
    return %2 : tensor<27xf32>
  }
}

// CHECK: func.func @main(%arg0: tensor<3xf32>) -> tensor<27xf32> {
// CHECK-NEXT:     %cst = stablehlo.constant dense<21.1137905> : tensor<f32>
// CHECK-NEXT:     %cst_0 = stablehlo.constant dense<15.8631029> : tensor<1xf32>
// CHECK-NEXT:     %cst_1 = stablehlo.constant dense<1.000000e+00> : tensor<f32>
// CHECK-NEXT:     %0 = stablehlo.reshape %arg0 : (tensor<3xf32>) -> tensor<1x3xf32>
// CHECK-NEXT:     %1 = stablehlo.reduce(%0 init: %cst_1) applies stablehlo.multiply across dimensions = [1] : (tensor<1x3xf32>, tensor<f32>) -> tensor<1xf32>
// CHECK-NEXT:     %2 = stablehlo.multiply %1, %cst_0 : tensor<1xf32>
// CHECK-NEXT:     %3 = stablehlo.pad %2, %cst, low = [2], high = [24], interior = [0] : (tensor<1xf32>, tensor<f32>) -> tensor<27xf32>
// CHECK-NEXT:     return %3 : tensor<27xf32>
// CHECK-NEXT: }

module {
  func.func @main(%a : tensor<2x3xf32>, %b : tensor<f32>) -> tensor<f32> {
    %pv = stablehlo.constant dense<1.000000e+00> : tensor<f32>
    %pad = stablehlo.pad %a, %pv, low = [1, 1], high = [1, 1], interior = [0, 0] : (tensor<2x3xf32>, tensor<f32>) -> tensor<4x5xf32>
    %conv = stablehlo.reduce(%pad init: %b) applies stablehlo.add across dimensions = [0, 1] : (tensor<4x5xf32>, tensor<f32>) -> tensor<f32>
    return %conv : tensor<f32>
  }
}

// CHECK: func.func @main(%arg0: tensor<2x3xf32>, %arg1: tensor<f32>) -> tensor<f32> {
// CHECK-NEXT:     %cst = stablehlo.constant dense<1.400000e+01> : tensor<f32>
// CHECK-NEXT:     %0 = stablehlo.reduce(%arg0 init: %arg1) applies stablehlo.add across dimensions = [0, 1] : (tensor<2x3xf32>, tensor<f32>) -> tensor<f32>
// CHECK-NEXT:     %1 = stablehlo.add %0, %cst : tensor<f32>
// CHECK-NEXT:     return %1 : tensor<f32>
// CHECK-NEXT: }

module {
  func.func @main(%a : tensor<2x3xf32>, %b : tensor<f32>) -> tensor<4xf32> {
    %pv = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %pad = stablehlo.pad %a, %pv, low = [1, 0], high = [1, 0], interior = [0, 0] : (tensor<2x3xf32>, tensor<f32>) -> tensor<4x3xf32>
    %conv = stablehlo.reduce(%pad init: %b) applies stablehlo.maximum across dimensions = [1] : (tensor<4x3xf32>, tensor<f32>) -> tensor<4xf32>
    return %conv : tensor<4xf32>
  }
}

// CHECK: func.func @main(%arg0: tensor<2x3xf32>, %arg1: tensor<f32>) -> tensor<4xf32> {
// CHECK-NEXT:     %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:     %0 = stablehlo.reduce(%arg0 init: %arg1) applies stablehlo.maximum across dimensions = [1] : (tensor<2x3xf32>, tensor<f32>) -> tensor<2xf32>
// CHECK-NEXT:     %1 = stablehlo.maximum %arg1, %cst : tensor<f32>
// CHECK-NEXT:     %2 = stablehlo.pad %0, %1, low = [1], high = [1], interior = [0] : (tensor<2xf32>, tensor<f32>) -> tensor<4xf32>
// CHECK-NEXT:     return %2 : tensor<4xf32>
// CHECK-NEXT: }

module {
  func.func @mul_zero_reduced_pad(%arg0: tensor<1x3xf32>, %padVal: tensor<f32>) -> tensor<5xf32> {
    %init = stablehlo.constant dense<1.000000e+00> : tensor<f32>
    %pad = stablehlo.pad %arg0, %padVal, low = [2, 0], high = [2, 0], interior = [0, 0] : (tensor<1x3xf32>, tensor<f32>) -> tensor<5x3xf32>
    %red = stablehlo.reduce(%pad init: %init) applies stablehlo.multiply across dimensions = [1] : (tensor<5x3xf32>, tensor<f32>) -> tensor<5xf32>
    return %red : tensor<5xf32>
  }
}

// CHECK-LABEL: func.func @mul_zero_reduced_pad(
// CHECK-SAME:    %[[ARG0:.+]]: tensor<1x3xf32>, %[[PADVAL:.+]]: tensor<f32>) -> tensor<5xf32> {
// CHECK:         %[[RED:.+]] = stablehlo.reduce(%[[ARG0]] init: %{{.+}}) applies stablehlo.multiply across dimensions = [1] : (tensor<1x3xf32>, tensor<f32>) -> tensor<1xf32>
// CHECK-NEXT:    %[[ROW:.+]] = stablehlo.power %[[PADVAL]], %{{.+}} : tensor<f32>
// CHECK-NEXT:    %[[PAD:.+]] = stablehlo.pad %[[RED]], %[[ROW]], low = [2], high = [2], interior = [0] : (tensor<1xf32>, tensor<f32>) -> tensor<5xf32>
// CHECK-NEXT:    return %[[PAD]] : tensor<5xf32>
// CHECK-NEXT:  }

// REDUCEPAD-LABEL: func.func @mul_zero_reduced_pad(
// REDUCEPAD-SAME:    %[[ARG0:.+]]: tensor<1x3xf32>, %[[PADVAL:.+]]: tensor<f32>) -> tensor<5xf32> {
// REDUCEPAD:         %[[RED:.+]] = stablehlo.reduce(%[[ARG0]] init: %{{.+}}) applies stablehlo.multiply across dimensions = [1] : (tensor<1x3xf32>, tensor<f32>) -> tensor<1xf32>
// REDUCEPAD-NOT:     stablehlo.multiply %[[RED]]
// REDUCEPAD:         %[[ROW:.+]] = stablehlo.power %[[PADVAL]], %{{.+}} : tensor<f32>
// REDUCEPAD:         %[[PAD:.+]] = stablehlo.pad %[[RED]], %{{.+}}, low = [2], high = [2], interior = [0] : (tensor<1xf32>, tensor<f32>) -> tensor<5xf32>
// REDUCEPAD-NEXT:    return %[[PAD]] : tensor<5xf32>
// REDUCEPAD-NEXT:  }

module {
  func.func @add_zero_reduced_pad(%arg0: tensor<1x3xf32>, %padVal: tensor<f32>) -> tensor<5xf32> {
    %init = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %pad = stablehlo.pad %arg0, %padVal, low = [2, 0], high = [2, 0], interior = [0, 0] : (tensor<1x3xf32>, tensor<f32>) -> tensor<5x3xf32>
    %red = stablehlo.reduce(%pad init: %init) applies stablehlo.add across dimensions = [1] : (tensor<5x3xf32>, tensor<f32>) -> tensor<5xf32>
    return %red : tensor<5xf32>
  }
}

// CHECK-LABEL: func.func @add_zero_reduced_pad(
// CHECK-SAME:    %[[ARG0:.+]]: tensor<1x3xf32>, %[[PADVAL:.+]]: tensor<f32>) -> tensor<5xf32> {
// CHECK:         %[[RED:.+]] = stablehlo.reduce(%[[ARG0]] init: %{{.+}}) applies stablehlo.add across dimensions = [1] : (tensor<1x3xf32>, tensor<f32>) -> tensor<1xf32>
// CHECK-NEXT:    %[[ROW:.+]] = stablehlo.multiply %[[PADVAL]], %{{.+}} : tensor<f32>
// CHECK-NEXT:    %[[PAD:.+]] = stablehlo.pad %[[RED]], %[[ROW]], low = [2], high = [2], interior = [0] : (tensor<1xf32>, tensor<f32>) -> tensor<5xf32>
// CHECK-NEXT:    return %[[PAD]] : tensor<5xf32>
// CHECK-NEXT:  }

// REDUCEPAD-LABEL: func.func @add_zero_reduced_pad(
// REDUCEPAD-SAME:    %[[ARG0:.+]]: tensor<1x3xf32>, %[[PADVAL:.+]]: tensor<f32>) -> tensor<5xf32> {
// REDUCEPAD:         %[[RED:.+]] = stablehlo.reduce(%[[ARG0]] init: %{{.+}}) applies stablehlo.add across dimensions = [1] : (tensor<1x3xf32>, tensor<f32>) -> tensor<1xf32>
// REDUCEPAD-NOT:     stablehlo.add %[[RED]]
// REDUCEPAD:         %[[ROW:.+]] = stablehlo.multiply %[[PADVAL]], %{{.+}} : tensor<f32>
// REDUCEPAD:         %[[PAD:.+]] = stablehlo.pad %[[RED]], %{{.+}}, low = [2], high = [2], interior = [0] : (tensor<1xf32>, tensor<f32>) -> tensor<5xf32>
// REDUCEPAD-NEXT:    return %[[PAD]] : tensor<5xf32>
// REDUCEPAD-NEXT:  }

module {
  func.func @no_post_pad_when_unreduced_dim_unpadded(%arg0: tensor<2x3xf32>, %init: tensor<f32>) -> tensor<2xf32> {
    %pv = stablehlo.constant dense<1.000000e+00> : tensor<f32>
    %pad = stablehlo.pad %arg0, %pv, low = [0, 1], high = [0, 1], interior = [0, 0] : (tensor<2x3xf32>, tensor<f32>) -> tensor<2x5xf32>
    %red = stablehlo.reduce(%pad init: %init) applies stablehlo.add across dimensions = [1] : (tensor<2x5xf32>, tensor<f32>) -> tensor<2xf32>
    return %red : tensor<2xf32>
  }
}

// CHECK-LABEL: func.func @no_post_pad_when_unreduced_dim_unpadded(
// CHECK-SAME:    %[[ARG0:.+]]: tensor<2x3xf32>, %[[INIT:.+]]: tensor<f32>) -> tensor<2xf32> {
// CHECK-NOT:     stablehlo.pad
// CHECK:         %[[RED:.+]] = stablehlo.reduce(%[[ARG0]] init: %[[INIT]]) applies stablehlo.add across dimensions = [1] : (tensor<2x3xf32>, tensor<f32>) -> tensor<2xf32>
// CHECK:         %[[ADJ:.+]] = stablehlo.add %[[RED]], %{{.+}} : tensor<2xf32>
// CHECK-NOT:     stablehlo.pad
// CHECK:         return %[[ADJ]] : tensor<2xf32>
// CHECK-NEXT:  }

// REDUCEPAD-LABEL: func.func @no_post_pad_when_unreduced_dim_unpadded(
// REDUCEPAD-SAME:    %[[ARG0:.+]]: tensor<2x3xf32>, %[[INIT:.+]]: tensor<f32>) -> tensor<2xf32> {
// REDUCEPAD-NOT:     stablehlo.pad
// REDUCEPAD:         %[[RED:.+]] = stablehlo.reduce(%[[ARG0]] init: %[[INIT]]) applies stablehlo.add across dimensions = [1] : (tensor<2x3xf32>, tensor<f32>) -> tensor<2xf32>
// REDUCEPAD:         %[[ADJ:.+]] = stablehlo.add %[[RED]], %{{.+}} : tensor<2xf32>
// REDUCEPAD-NOT:     stablehlo.pad
// REDUCEPAD:         return %[[ADJ]] : tensor<2xf32>
// REDUCEPAD-NEXT:  }
