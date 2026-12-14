// RUN: enzymexlamlir-opt %s --gpu-polyhedral-opt="process-funcs=true block-size-x=8" | FileCheck %s

#first = affine_set<(d0) : (d0 == 0)>

func.func @split(%out: memref<8xf32>, %other: memref<8xf32>, %in: memref<8xf32>) {
  affine.parallel (%i) = (0) to (8) {
    affine.if #first(%i) {
      %e = affine.load %in[%i] : memref<8xf32>
      affine.store %e, %other[%i] : memref<8xf32>
    } else {
      %v = affine.load %in[%i - 1] : memref<8xf32>
      affine.store %v, %out[%i] : memref<8xf32>
    }
  }
  return
}

// CHECK: #[[$FIRST:.+]] = affine_set<(d0) : (d0 == 0)>
// CHECK-LABEL: func.func @split
// CHECK: affine.parallel (%[[I:.+]]) = (0) to (8)
// CHECK-NEXT: affine.if #[[$FIRST]](%[[I]]) {
// CHECK-NEXT: } else {
// CHECK-NEXT: affine.load %{{.+}}[%[[I]] - 1]
// CHECK-NEXT: affine.store
