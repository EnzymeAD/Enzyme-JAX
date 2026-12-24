// RUN: enzymexlamlir-opt --affine-cfg --split-input-file %s | FileCheck %s

// A running sum with its first element set apart: every iteration but the
// first reads what the one before it wrote, under the else branch. The
// accesses there run where the condition fails, not where it holds, and that
// is where their dependences have to be looked for.

module {
  func.func @recurrence_under_else(%a: memref<16xf64>, %b: memref<16xf64>) {
    affine.for %i = 0 to 16 {
      %x = affine.load %b[%i] : memref<16xf64>
      affine.if affine_set<(d0) : (d0 == 0)>(%i) {
        affine.store %x, %a[0] : memref<16xf64>
      } else {
        %p = affine.load %a[%i - 1] : memref<16xf64>
        %s = arith.addf %p, %x : f64
        affine.store %s, %a[%i] : memref<16xf64>
      }
    }
    return
  }
}

// CHECK-LABEL: func.func @recurrence_under_else(
// CHECK-NEXT:    affine.for %{{.+}} = 0 to 16 {

// -----

// An index clamped from below: the first iteration writes element 1 under
// the then branch, and the second writes it again under the else branch. The
// element keeps what the second wrote, so the loop is not parallel.

module {
  func.func @clamped_from_below(%a: memref<8xf64>, %b: memref<8xf64>) {
    affine.for %k = 0 to 8 {
      %x = affine.load %b[%k] : memref<8xf64>
      affine.if affine_set<(d0) : (-d0 >= 0)>(%k) {
        affine.store %x, %a[1] : memref<8xf64>
      } else {
        affine.store %x, %a[%k] : memref<8xf64>
      }
    }
    return
  }
}

// CHECK-LABEL: func.func @clamped_from_below(
// CHECK-NEXT:    affine.for %{{.+}} = 0 to 8 {
