// RUN: enzymexlamlir-opt %s --libdevice-funcs-raise --canonicalize --split-input-file | FileCheck %s

llvm.func @__nv_nextafterf(f32, f32) -> f32
llvm.func @__nv_nextafter(f64, f64) -> f64

// CHECK-LABEL: llvm.func @calls
// CHECK:         enzymexla.math.next_after %arg0, %arg1 : f32
// CHECK:         enzymexla.math.next_after %arg2, %arg3 : f64
llvm.func @calls(%a: f32, %b: f32, %c: f64, %d: f64, %p: !llvm.ptr) {
  %0 = llvm.call @__nv_nextafterf(%a, %b) : (f32, f32) -> f32
  %1 = llvm.call @__nv_nextafter(%c, %d) : (f64, f64) -> f64
  llvm.store %0, %p : f32, !llvm.ptr
  llvm.store %1, %p : f64, !llvm.ptr
  llvm.return
}

// -----

// Julia's nextfloat(::Float32), after lifting its control flow to scf.
// CHECK-LABEL: llvm.func @nextfloat
// CHECK-DAG:     %[[INF:.+]] = arith.constant 0x7F800000 : f32
// CHECK-NOT:     arith.bitcast
// CHECK:         enzymexla.math.next_after %arg0, %[[INF]] : f32
// CHECK-NOT:     arith.bitcast
llvm.func @nextfloat(%x: f32) -> f32 {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %f0 = llvm.mlir.constant(0.0 : f32) : f32
  %c1 = llvm.mlir.constant(1 : i32) : i32
  %cm1 = llvm.mlir.constant(-1 : i32) : i32
  %inf = llvm.mlir.constant(2139095040 : i32) : i32
  %sign = llvm.mlir.constant(-2147483648 : i32) : i32
  %false = llvm.mlir.constant(false) : i1
  %ord = llvm.fcmp "ord" %x, %f0 : f32
  %res = scf.if %ord -> (f32) {
    %bits = llvm.bitcast %x : f32 to i32
    %abs = llvm.intr.fabs(%x) : (f32) -> f32
    %mag = llvm.bitcast %abs : f32 to i32
    %pos = llvm.icmp "sgt" %bits, %cm1 : i32
    %parts:4 = scf.if %pos -> (i1, i32, i32, i1) {
      %is_inf = llvm.icmp "eq" %mag, %inf : i32
      %inc = llvm.add %mag, %c1 overflow<nuw> : i32
      scf.yield %is_inf, %inf, %inc, %false : i1, i32, i32, i1
    } else {
      %nonzero = llvm.icmp "ne" %mag, %c0 : i32
      %dec = llvm.add %mag, %cm1 overflow<nsw> : i32
      scf.yield %nonzero, %dec, %c1, %nonzero : i1, i32, i32, i1
    }
    %new_mag = llvm.select %parts#0, %parts#1, %parts#2 : i1, i32
    %signed = llvm.or %new_mag, %sign : i32
    %new_bits = llvm.select %parts#3, %signed, %new_mag : i1, i32
    %next = llvm.bitcast %new_bits : i32 to f32
    scf.yield %next : f32
  } else {
    scf.yield %x : f32
  }
  llvm.return %res : f32
}

// -----

// Julia's prevfloat(::Float64), with its control flow turned into selects.
// CHECK-LABEL: llvm.func @prevfloat
// CHECK-DAG:     %[[INF:.+]] = arith.constant 0xFFF0000000000000 : f64
// CHECK-NOT:     arith.bitcast
// CHECK:         enzymexla.math.next_after %arg0, %[[INF]] : f64
// CHECK-NOT:     arith.bitcast
llvm.func @prevfloat(%x: f64) -> f64 {
  %c0 = llvm.mlir.constant(0 : i64) : i64
  %f0 = llvm.mlir.constant(0.0 : f64) : f64
  %c1 = llvm.mlir.constant(1 : i64) : i64
  %cm1 = llvm.mlir.constant(-1 : i64) : i64
  %inf = llvm.mlir.constant(9218868437227405312 : i64) : i64
  %neg_inf = llvm.mlir.constant(-4503599627370496 : i64) : i64
  %sign = llvm.mlir.constant(-9223372036854775808 : i64) : i64
  %neg_tiny = llvm.mlir.constant(-9223372036854775807 : i64) : i64
  %ord = llvm.fcmp "ord" %x, %f0 : f64
  %bits = llvm.bitcast %x : f64 to i64
  %neg = llvm.icmp "slt" %bits, %c0 : i64
  %abs = llvm.intr.fabs(%x) : (f64) -> f64
  %mag = llvm.bitcast %abs : f64 to i64
  %is_zero = llvm.icmp "eq" %mag, %c0 : i64
  %dec = llvm.add %mag, %cm1 : i64
  %from_pos = llvm.select %is_zero, %neg_tiny, %dec : i1, i64
  %is_inf = llvm.icmp "eq" %mag, %inf : i64
  %inc = llvm.add %mag, %c1 : i64
  %signed = llvm.or %inc, %sign : i64
  %from_neg = llvm.select %is_inf, %neg_inf, %signed : i1, i64
  %new_bits = llvm.select %neg, %from_neg, %from_pos : i1, i64
  %prev = llvm.bitcast %new_bits : i64 to f64
  %res = llvm.select %ord, %prev, %x : i1, f64
  llvm.return %res : f64
}

// -----

// Steps away from zero: only nextfloat for a positive input.
// CHECK-LABEL: llvm.func @increment_bits
// CHECK-NOT:     next_after
// CHECK:         llvm.return
llvm.func @increment_bits(%x: f32) -> f32 {
  %c1 = llvm.mlir.constant(1 : i32) : i32
  %bits = llvm.bitcast %x : f32 to i32
  %inc = llvm.add %bits, %c1 : i32
  %res = llvm.bitcast %inc : i32 to f32
  llvm.return %res : f32
}

// -----

// nextfloat, except that -0.0 is returned as is.
// CHECK-LABEL: llvm.func @wrong_at_negative_zero
// CHECK-NOT:     next_after
// CHECK:         llvm.return
llvm.func @wrong_at_negative_zero(%x: f32) -> f32 {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %c1 = llvm.mlir.constant(1 : i32) : i32
  %cm1 = llvm.mlir.constant(-1 : i32) : i32
  %inf = llvm.mlir.constant(2139095040 : i32) : i32
  %neg_zero = llvm.mlir.constant(-2147483648 : i32) : i32
  %bits = llvm.bitcast %x : f32 to i32
  %inc = llvm.add %bits, %c1 : i32
  %dec = llvm.add %bits, %cm1 : i32
  %is_neg_zero = llvm.icmp "eq" %bits, %neg_zero : i32
  %from_neg = llvm.select %is_neg_zero, %neg_zero, %dec : i1, i32
  %is_inf = llvm.icmp "eq" %bits, %inf : i32
  %from_pos = llvm.select %is_inf, %inf, %inc : i1, i32
  %neg = llvm.icmp "slt" %bits, %c0 : i32
  %new_bits = llvm.select %neg, %from_neg, %from_pos : i1, i32
  %res = llvm.bitcast %new_bits : i32 to f32
  llvm.return %res : f32
}
