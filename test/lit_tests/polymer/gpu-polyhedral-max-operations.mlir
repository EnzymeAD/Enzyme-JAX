// RUN: enzymexlamlir-opt %s --gpu-polyhedral-opt="block-size-x=16 block-size-y=16 max-isl-operations=1" | FileCheck %s

// With too few ISL operations to schedule it, the region is left unchanged.

module {
  func.func @transpose(%in: memref<64x64xf32>, %out: memref<64x64xf32>) {
    %c1 = arith.constant 1 : index
    %0 = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c1, %c1, %c1) ({
      affine.for %i = 0 to 64 {
        affine.for %j = 0 to 64 {
          %v = affine.load %in[%i, %j] : memref<64x64xf32>
          affine.store %v, %out[%j, %i] : memref<64x64xf32>
        }
      }
      "enzymexla.polygeist_yield"() : () -> ()
    }) : (index, index, index, index, index, index) -> index
    return
  }
}

// CHECK-LABEL: func.func @transpose
// CHECK-NOT: affine.parallel
// CHECK: affine.for %{{.+}} = 0 to 64 {
// CHECK-NEXT: affine.for %{{.+}} = 0 to 64 {
// CHECK-NEXT: affine.load
// CHECK-NEXT: affine.store
// CHECK-NOT: gpu.par
