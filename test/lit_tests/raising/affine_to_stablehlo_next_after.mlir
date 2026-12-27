// RUN: enzymexlamlir-opt %s --raise-affine-to-stablehlo --canonicalize --arith-raise --enzyme-hlo-opt | FileCheck %s

module {
  func.func @next_after(%out: memref<8xf64>, %a: memref<8xf64>, %b: memref<8xf64>) {
    affine.parallel (%i) = (0) to (8) {
      %va = affine.load %a[%i] : memref<8xf64>
      %vb = affine.load %b[%i] : memref<8xf64>
      %r = enzymexla.math.next_after %va, %vb : f64
      affine.store %r, %out[%i] : memref<8xf64>
    }
    return
  }
}

// CHECK:  func.func private @next_after_raised(%arg0: tensor<8xf64>, %arg1: tensor<8xf64>, %arg2: tensor<8xf64>) -> (tensor<8xf64>, tensor<8xf64>, tensor<8xf64>) {
// CHECK-NEXT:    %0 = chlo.next_after %arg1, %arg2 : tensor<8xf64>, tensor<8xf64> -> tensor<8xf64>
// CHECK-NEXT:    return %0, %arg1, %arg2 : tensor<8xf64>, tensor<8xf64>, tensor<8xf64>
