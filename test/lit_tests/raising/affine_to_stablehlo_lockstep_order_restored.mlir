// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(raise-affine-to-stablehlo{err_if_not_fully_raised=false})" | FileCheck %s

// Raising this loop in lock step takes its load ahead of its first store (see
// affine_to_stablehlo_lockstep_read_ahead.mlir). The operations are only put
// in that order for the raising: the function is not raised in the end, as
// nothing raises a load of a pointer, and its loop is as it was written.

func.func @not_raised_after_all(%out: memref<8xf64>, %m: memref<8xf64>) {
  %c = arith.constant 77.0 : f64
  affine.for %i = 1 to 6 {
    affine.store %c, %m[%i - 1] : memref<8xf64>
    %v = affine.load %m[%i + 1] : memref<8xf64>
    affine.store %v, %out[%i] : memref<8xf64>
  }
  %ptrs = memref.alloca() : memref<2x!llvm.ptr>
  %p = affine.load %ptrs[0] : memref<2x!llvm.ptr>
  affine.store %p, %ptrs[1] : memref<2x!llvm.ptr>
  return
}

// CHECK-LABEL: func.func @not_raised_after_all(
// CHECK: affine.for %[[I:.+]] = 1 to 6 {
// CHECK-NEXT: affine.store %{{.+}}, %arg1[%[[I]] - 1]
// CHECK-NEXT: %[[V:.+]] = affine.load %arg1[%[[I]] + 1]
// CHECK-NEXT: affine.store %[[V]], %arg0[%[[I]]]
