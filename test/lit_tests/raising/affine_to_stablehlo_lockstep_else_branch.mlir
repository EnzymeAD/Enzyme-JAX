// RUN: enzymexlamlir-opt %s --raise-affine-to-stablehlo | FileCheck %s

// A running sum with its first element set apart, the sum under the else
// branch: each iteration reads what the one before it wrote, so the loop
// cannot run in lock step and is raised as a while.

module {
  func.func private @running_sum(%a: memref<16xf64, 1>, %b: memref<16xf64, 1>) {
    affine.for %i = 0 to 16 {
      %x = affine.load %b[%i] : memref<16xf64, 1>
      affine.if affine_set<(d0) : (d0 == 0)>(%i) {
        affine.store %x, %a[0] : memref<16xf64, 1>
      } else {
        %p = affine.load %a[%i - 1] : memref<16xf64, 1>
        %s = arith.addf %p, %x : f64
        affine.store %s, %a[%i] : memref<16xf64, 1>
      }
    }
    return
  }
}

// CHECK-LABEL: func.func private @running_sum_raised(
// CHECK:         stablehlo.while
