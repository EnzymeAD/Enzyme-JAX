// RUN: enzymexlamlir-opt %s --raise-affine-to-stablehlo --canonicalize --arith-raise --lower-enzymexla-math | FileCheck %s

// enzymexla.math.rcp_approx_ftz is tensorized by the affine raising like any
// elementwise op, then lowered with its flushing spelled out.

module {
  func.func @rcp(%out: memref<8xf32>, %a: memref<8xf32>) {
    affine.parallel (%i) = (0) to (8) {
      %va = affine.load %a[%i] : memref<8xf32>
      %r = enzymexla.math.rcp_approx_ftz %va : f32
      affine.store %r, %out[%i] : memref<8xf32>
    }
    return
  }
}

// CHECK-LABEL: func.func private @rcp_raised
// CHECK-NOT:     enzymexla.math.rcp_approx_ftz
// CHECK:         stablehlo.divide
// CHECK-NOT:     enzymexla.math.rcp_approx_ftz
