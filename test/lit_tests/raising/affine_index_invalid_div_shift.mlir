// RUN: enzymexlamlir-opt --llvm-to-affine-access --split-input-file %s | FileCheck %s

// Invalid affine divisors (`divsi` by 0) and out-of-range shifts (`shrui` 63)
// must be rejected by `isValidIndex` without crashing or emitting `floordiv 0`.
func.func @load_invalid_div_zero_and_shr63(%p: !llvm.ptr) -> f64 {
  %c0_i64 = arith.constant 0 : i64
  %c63_i64 = arith.constant 63 : i64
  %cst = arith.constant 0.0 : f64
  %m = "enzymexla.pointer2memref"(%p) : (!llvm.ptr) -> memref<?xf64>
  %res = affine.for %i = 0 to 16 iter_args(%acc = %cst) -> (f64) {
    %iv = arith.index_cast %i : index to i64
    %d0 = arith.divsi %iv, %c0_i64 : i64
    %d0i = arith.index_cast %d0 : i64 to index
    %v0 = memref.load %m[%d0i] : memref<?xf64>
    %s63 = arith.shrui %iv, %c63_i64 : i64
    %s63i = arith.index_cast %s63 : i64 to index
    %v1 = memref.load %m[%s63i] : memref<?xf64>
    %sum = arith.addf %v0, %v1 : f64
    %next = arith.addf %acc, %sum : f64
    affine.yield %next : f64
  }
  return %res : f64
}

// CHECK-LABEL: func.func @load_invalid_div_zero_and_shr63
// CHECK-NOT:     floordiv 0
// CHECK:         arith.divsi %{{.+}}, %c0_i64 : i64
// CHECK:         memref.load
// CHECK:         arith.shrui %{{.+}}, %c63_i64 : i64
// CHECK:         memref.load

// -----

// `divsi` by a zero divisor hidden behind an integer cast (`extsi(0)`) must
// also be rejected without crashing or emitting `floordiv 0`.
func.func @load_div_cast_zero(%p: !llvm.ptr) -> f64 {
  %c0_i32 = arith.constant 0 : i32
  %cst = arith.constant 0.0 : f64
  %m = "enzymexla.pointer2memref"(%p) : (!llvm.ptr) -> memref<?xf64>
  %res = affine.for %i = 0 to 16 iter_args(%acc = %cst) -> (f64) {
    %iv = arith.index_cast %i : index to i64
    %z = arith.extsi %c0_i32 : i32 to i64
    %d0 = arith.divsi %iv, %z : i64
    %d0i = arith.index_cast %d0 : i64 to index
    %v0 = memref.load %m[%d0i] : memref<?xf64>
    %next = arith.addf %acc, %v0 : f64
    affine.yield %next : f64
  }
  return %res : f64
}

// CHECK-LABEL: func.func @load_div_cast_zero
// CHECK-NOT:     floordiv 0
// CHECK:         arith.divsi
// CHECK:         memref.load

// -----

// Signed `index_cast` of `i1` sign-extends `true` to `-1` (unlike unsigned
// `0`/`1`), so `peelCasts`/`isValidIndex` must preserve signed `index_cast`
// rather than peeling it and re-emitting `index_castui`.
func.func @load_i1_index_cast_signed_preserved(%p: !llvm.ptr, %b: i1) -> f64 {
  %m = "enzymexla.pointer2memref"(%p) : (!llvm.ptr) -> memref<?xf64>
  %cst = arith.constant 0.0 : f64
  %res = affine.for %i = 0 to 8 iter_args(%acc = %cst) -> (f64) {
    %bi = arith.index_cast %b : i1 to index
    %idx = arith.addi %i, %bi : index
    %v = memref.load %m[%idx] : memref<?xf64>
    %next = arith.addf %acc, %v : f64
    affine.yield %next : f64
  }
  return %res : f64
}

// CHECK-LABEL: func.func @load_i1_index_cast_signed_preserved
// CHECK-NOT:     arith.index_castui
// CHECK:         %[[BI:.+]] = arith.index_cast %arg1 : i1 to index
// CHECK:         affine.for
// CHECK:           affine.apply #{{.+}}(%{{.+}})[%[[BI]]]

// -----

// `divsi %n, 0` on a symbol inside a branch must NOT fold into an invalid
// `s0 floordiv 0` affine map.
func.func @load_symbol_div_zero_not_floordiv0(%p: !llvm.ptr, %n: i64, %c: i1) -> f64 {
  %c0 = arith.constant 0 : i64
  %cst = arith.constant 0.0 : f64
  %m = "enzymexla.pointer2memref"(%p) : (!llvm.ptr) -> memref<?xf64>
  %r = scf.if %c -> (f64) {
    %d = arith.divsi %n, %c0 : i64
    %di = arith.index_cast %d : i64 to index
    %v = memref.load %m[%di] : memref<?xf64>
    scf.yield %v : f64
  } else {
    scf.yield %cst : f64
  }
  return %r : f64
}

// CHECK-LABEL: func.func @load_symbol_div_zero_not_floordiv0
// CHECK-NOT:     floordiv 0
// CHECK:         arith.divsi %arg1, %c0_i64 : i64
// CHECK:         memref.load
