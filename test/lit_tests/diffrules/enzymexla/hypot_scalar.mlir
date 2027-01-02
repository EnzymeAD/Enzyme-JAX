// RUN: enzymexlamlir-opt %s --enzyme --canonicalize --remove-unnecessary-enzyme-ops | FileCheck %s

// Scalar enzymexla.math.hypot differentiates with arith ops rather than
// StableHLO tensor ops.

module {
  func.func @hypot_f64(%x: f64, %y: f64) -> f64 {
    %r = enzymexla.math.hypot %x, %y : (f64, f64) -> f64
    return %r : f64
  }

  func.func @rev_f64(%x: f64, %y: f64, %dr: f64) -> (f64, f64, f64) {
    %0:3 = enzyme.autodiff @hypot_f64(%x, %y, %dr) <{
      activity = [#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_active>],
      ret_activity = [#enzyme.activity<enzyme_active>]
    }> : (f64, f64, f64) -> (f64, f64, f64)
    return %0#0, %0#1, %0#2 : f64, f64, f64
  }

  func.func @fwd_f64(%x: f64, %dx: f64, %y: f64, %dy: f64) -> (f64, f64) {
    %0:2 = enzyme.fwddiff @hypot_f64(%x, %dx, %y, %dy) <{
      activity = [#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_dup>],
      ret_activity = [#enzyme.activity<enzyme_dup>]
    }> : (f64, f64, f64, f64) -> (f64, f64)
    return %0#0, %0#1 : f64, f64
  }
}

// CHECK-LABEL: func.func private @diffehypot_f64(%arg0: f64, %arg1: f64, %arg2: f64) -> (f64, f64, f64)
// CHECK-NOT:     stablehlo.
// CHECK:         %[[P:.+]] = enzymexla.math.hypot %arg0, %arg1 : (f64, f64) -> f64
// CHECK:         %[[H0:.+]] = enzymexla.math.hypot %arg0, %arg1 : (f64, f64) -> f64
// CHECK:         %[[DX0:.+]] = arith.divf %arg0, %[[H0]] {{.*}}: f64
// CHECK:         %[[DX:.+]] = arith.mulf %arg2, %[[DX0]] {{.*}}: f64
// CHECK:         %[[H1:.+]] = enzymexla.math.hypot %arg0, %arg1 : (f64, f64) -> f64
// CHECK:         %[[DY0:.+]] = arith.divf %arg1, %[[H1]] {{.*}}: f64
// CHECK:         %[[DY:.+]] = arith.mulf %arg2, %[[DY0]] {{.*}}: f64
// CHECK:         return %[[P]], %[[DX]], %[[DY]] : f64, f64, f64

// CHECK-LABEL: func.func private @fwddiffehypot_f64(%arg0: f64, %arg1: f64, %arg2: f64, %arg3: f64) -> (f64, f64)
// CHECK-NOT:     stablehlo.
// CHECK:         %[[H0:.+]] = enzymexla.math.hypot %arg0, %arg2 : (f64, f64) -> f64
// CHECK:         %[[DX0:.+]] = arith.divf %arg0, %[[H0]] {{.*}}: f64
// CHECK:         %[[DX:.+]] = arith.mulf %arg1, %[[DX0]] {{.*}}: f64
// CHECK:         %[[H1:.+]] = enzymexla.math.hypot %arg0, %arg2 : (f64, f64) -> f64
// CHECK:         %[[DY0:.+]] = arith.divf %arg2, %[[H1]] {{.*}}: f64
// CHECK:         %[[DY:.+]] = arith.mulf %arg3, %[[DY0]] {{.*}}: f64
// CHECK:         %[[DT:.+]] = arith.addf %[[DX]], %[[DY]] {{.*}}: f64
// CHECK:         %[[P:.+]] = enzymexla.math.hypot %arg0, %arg2 : (f64, f64) -> f64
// CHECK:         return %[[P]], %[[DT]] : f64, f64
