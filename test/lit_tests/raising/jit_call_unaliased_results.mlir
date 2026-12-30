// RUN: enzymexlamlir-opt %s --raise-affine-to-stablehlo --enzyme-hlo-opt | FileCheck %s

module {
  func.func private @transpose_kernel(%in: memref<4x8xf32, 1>, %out: memref<8x4xf32, 1>) {
    affine.parallel (%i, %j) = (0, 0) to (8, 4) {
      %0 = affine.load %in[%j, %i] : memref<4x8xf32, 1>
      affine.store %0, %out[%i, %j] : memref<8x4xf32, 1>
    }
    return
  }

  func.func @main(%arg0: tensor<4x8xf32>) -> tensor<8x4xf32> {
    %0 = enzymexla.jit_call @transpose_kernel (%arg0) : (tensor<4x8xf32>) -> tensor<8x4xf32>
    return %0 : tensor<8x4xf32>
  }
}

// CHECK-LABEL: func.func @main
// CHECK-SAME: (%[[A:.+]]: tensor<4x8xf32>)
// CHECK: %[[INIT:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<8x4xf32>
// CHECK: %[[R:.+]]:2 = call @transpose_kernel_raised(%[[A]], %[[INIT]])
// CHECK: return %[[R]]#1 : tensor<8x4xf32>

// CHECK-LABEL: func.func private @transpose_kernel_raised
// CHECK: stablehlo.transpose %{{.+}}, dims = [1, 0]
