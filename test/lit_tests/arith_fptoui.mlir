// RUN: enzymexlamlir-opt %s --arith-raise | FileCheck %s

// stablehlo.convert treats signless integer result types as signed, so fptoui
// converts to an unsigned integer tensor first and converts back to signless.
// i1 truncates toward zero through ui8 first so fractional inputs in (0, 1)
// become false rather than non-zero true.

// CHECK-LABEL: @fptoui_wide
// CHECK: %[[U:.+]] = stablehlo.convert %arg0 : (tensor<4x6xf64>) -> tensor<4x6xui64>
// CHECK: %[[C:.+]] = stablehlo.convert %[[U]] : (tensor<4x6xui64>) -> tensor<4x6xi64>
// CHECK: return %[[C]]

// CHECK-LABEL: @fptoui_i32
// CHECK: %[[U:.+]] = stablehlo.convert %arg0 : (tensor<4xf32>) -> tensor<4xui32>
// CHECK: %[[C:.+]] = stablehlo.convert %[[U]] : (tensor<4xui32>) -> tensor<4xi32>
// CHECK: return %[[C]]

// CHECK-LABEL: @fptoui_bool
// CHECK: %[[T:.+]] = stablehlo.convert %arg0 : (tensor<4x6xf64>) -> tensor<4x6xui8>
// CHECK: %[[C:.+]] = stablehlo.convert %[[T]] : (tensor<4x6xui8>) -> tensor<4x6xi1>
// CHECK: return %[[C]]

// CHECK-LABEL: @fptoui_unsupported_i128
// CHECK: %[[R:.+]] = arith.fptoui %arg0 : tensor<4xf64> to tensor<4xi128>
// CHECK: return %[[R]]

// CHECK-LABEL: @fptoui_unsupported_f128
// CHECK: %[[R:.+]] = arith.fptoui %arg0 : tensor<4xf128> to tensor<4xi32>
// CHECK: return %[[R]]

module {
  func.func @fptoui_wide(%arg0: tensor<4x6xf64>) -> tensor<4x6xi64> {
    %0 = arith.fptoui %arg0 : tensor<4x6xf64> to tensor<4x6xi64>
    return %0 : tensor<4x6xi64>
  }
  func.func @fptoui_i32(%arg0: tensor<4xf32>) -> tensor<4xi32> {
    %0 = arith.fptoui %arg0 : tensor<4xf32> to tensor<4xi32>
    return %0 : tensor<4xi32>
  }
  func.func @fptoui_bool(%arg0: tensor<4x6xf64>) -> tensor<4x6xi1> {
    %0 = arith.fptoui %arg0 : tensor<4x6xf64> to tensor<4x6xi1>
    return %0 : tensor<4x6xi1>
  }
  func.func @fptoui_unsupported_i128(%arg0: tensor<4xf64>) -> tensor<4xi128> {
    %0 = arith.fptoui %arg0 : tensor<4xf64> to tensor<4xi128>
    return %0 : tensor<4xi128>
  }
  func.func @fptoui_unsupported_f128(%arg0: tensor<4xf128>) -> tensor<4xi32> {
    %0 = arith.fptoui %arg0 : tensor<4xf128> to tensor<4xi32>
    return %0 : tensor<4xi32>
  }
}
