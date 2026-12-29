// RUN: enzymexlamlir-opt --affine-cfg --split-input-file %s | FileCheck %s

// scf.for unsigned bounds are unsigned; UB = 200 (signed -56) must not be
// treated as signed < 10 by valueCmp.
module {
  func.func private @get_step() -> i8
  func.func private @sink(i8)

  func.func @remui_scf_for_unsigned_i8() {
    %c0 = arith.constant 0 : i8
    %c200 = arith.constant 200 : i8
    %step = func.call @get_step() : () -> i8
    %c10 = arith.constant 10 : i8
    scf.for unsigned %i = %c0 to %c200 step %step : i8 {
      %r = arith.remui %i, %c10 : i8
      func.call @sink(%r) : (i8) -> ()
    }
    return
  }
}

// CHECK-LABEL: func.func @remui_scf_for_unsigned_i8()
// CHECK:         scf.for unsigned %[[I:.+]] = %c0_i8 to %c-56_i8 step %{{.+}} : i8 {
// CHECK:           %[[R:.+]] = arith.remui %[[I]], %c10_i8 : i8
// CHECK:           func.call @sink(%[[R]]) : (i8) -> ()

// -----

// ValueOrInt comparisons against >64-bit APInts must widen both operands
// rather than calling getSExtValue(): 2^64 >= 0 holds, so
// (2^64 + (extui(a) *nuw 3)) urem 3 folds to 2^64 urem 3 = 1.
module {
  func.func @remui_i128_wide_pos_const(%a: i64) -> i128 {
    %ext = arith.extui %a : i64 to i128
    %big = arith.constant 18446744073709551616 : i128
    %c3 = arith.constant 3 : i128
    %m = arith.muli %ext, %c3 overflow<nuw> : i128
    %s = arith.addi %big, %m : i128
    %r = arith.remui %s, %c3 : i128
    return %r : i128
  }
}

// CHECK-LABEL: func.func @remui_i128_wide_pos_const(
// CHECK-NEXT:    %[[C1:.+]] = arith.constant 1 : i128
// CHECK-NEXT:    return %[[C1]] : i128

// -----

// Negative >64-bit APInt (-2^64) is < 0, so the sum may wrap unsigned and
// OptimizeRem must keep the remainder without crashing.
module {
  func.func @remui_i128_wide_neg_const(%a: i64) -> i128 {
    %ext = arith.extui %a : i64 to i128
    %neg = arith.constant -18446744073709551616 : i128
    %c3 = arith.constant 3 : i128
    %m = arith.muli %ext, %c3 overflow<nuw> : i128
    %s = arith.addi %neg, %m : i128
    %r = arith.remui %s, %c3 : i128
    return %r : i128
  }
}

// CHECK-LABEL: func.func @remui_i128_wide_neg_const(
// CHECK:         arith.remui %{{.+}}, %c3_i128 : i128
