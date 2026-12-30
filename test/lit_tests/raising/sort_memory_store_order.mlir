// RUN: enzymexlamlir-opt --sort-memory --split-input-file %s | FileCheck %s

// The store of zero is overwritten, where the condition holds, by the store
// under it. Moved to the end of the body it would be the one that stays.

module {
  func.func @zero_then_conditional(%a: memref<8xf64>, %b: memref<8xf64>) {
    %zero = arith.constant 0.000000e+00 : f64
    affine.parallel (%i) = (0) to (8) {
      %x = affine.load %b[%i] : memref<8xf64>
      affine.store %zero, %a[%i] : memref<8xf64>
      affine.if affine_set<(d0) : (d0 - 1 >= 0)>(%i) {
        affine.store %x, %a[%i] : memref<8xf64>
      }
    }
    return
  }
}

// CHECK-LABEL: func.func @zero_then_conditional(
// CHECK:         affine.store %{{.+}}, %arg0[%[[I:.+]]] : memref<8xf64>
// CHECK-NEXT:    affine.if #set(%[[I]]) {
// CHECK-NEXT:      affine.store %{{.+}}, %arg0[%[[I]]] : memref<8xf64>
// CHECK-NEXT:    }

// -----

// In the first iteration both stores write element [0, 0], which keeps what
// the second one stores. Sorted by their subscripts they would trade places.

module {
  func.func @two_stores_one_element(%a: memref<8x8xf64>, %b: memref<8xf64>) {
    %zero = arith.constant 0.000000e+00 : f64
    affine.parallel (%i) = (0) to (8) {
      %x = affine.load %b[%i] : memref<8xf64>
      affine.store %zero, %a[%i, %i] : memref<8x8xf64>
      affine.store %x, %a[%i, 0] : memref<8x8xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @two_stores_one_element(
// CHECK:         affine.store %{{.+}}, %arg0[%[[I:.+]], %[[I]]] : memref<8x8xf64>
// CHECK-NEXT:    affine.store %{{.+}}, %arg0[%[[I]], 0] : memref<8x8xf64>

// -----

// The store under the else branch writes, in the last iteration, the element
// the store of zero wrote before it.

module {
  func.func @zero_then_else(%a: memref<8xf64>, %b: memref<8xf64>) {
    %zero = arith.constant 0.000000e+00 : f64
    affine.parallel (%i) = (0) to (8) {
      %x = affine.load %b[%i] : memref<8xf64>
      affine.store %zero, %a[%i] : memref<8xf64>
      affine.if affine_set<(d0) : (-d0 + 6 >= 0)>(%i) {
      } else {
        affine.store %x, %a[7] : memref<8xf64>
      }
    }
    return
  }
}

// CHECK-LABEL: func.func @zero_then_else(
// CHECK:         affine.store %{{.+}}, %arg0[%[[I:.+]]] : memref<8xf64>
// CHECK-NEXT:    affine.if #set(%[[I]]) {
// CHECK-NEXT:    } else {
// CHECK-NEXT:      affine.store %{{.+}}, %arg0[7] : memref<8xf64>
// CHECK-NEXT:    }

// -----

// Stores to different elements still go to the end, after the loads.

module {
  func.func @still_sorted(%a: memref<8xf64>, %b: memref<8xf64>, %c: memref<8xf64>) {
    affine.parallel (%i) = (0) to (8) {
      %x = affine.load %b[%i] : memref<8xf64>
      affine.store %x, %a[%i] : memref<8xf64>
      %y = affine.load %c[%i] : memref<8xf64>
      affine.store %y, %b[%i] : memref<8xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @still_sorted(
// CHECK:         affine.load
// CHECK-NEXT:    affine.load
// CHECK-NEXT:    affine.store
// CHECK-NEXT:    affine.store
