// RUN: enzymexlamlir-opt --llvm-to-affine-access --split-input-file %s | FileCheck %s

// Equal-alloc-size byte-array GEP (`!llvm.array<8 x i8>` for `f64`) folds into
// a 1-D `memref.load` index instead of remaining on `pointer2memref(gep)`.
func.func @gep_array_i8_load(%p: !llvm.ptr, %idx: i64) -> f64 {
  %c0 = arith.constant 0 : index
  %g = llvm.getelementptr inbounds %p[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<8 x i8>
  %m = "enzymexla.pointer2memref"(%g) : (!llvm.ptr) -> memref<?xf64>
  %v = memref.load %m[%c0] : memref<?xf64>
  return %v : f64
}

// CHECK-LABEL: func.func @gep_array_i8_load(%arg0: !llvm.ptr, %arg1: i64) -> f64
// CHECK-NOT:     llvm.getelementptr
// CHECK:         %[[IDX:.+]] = arith.index_cast %arg1 : i64 to index
// CHECK:         %[[M:.+]] = "enzymexla.pointer2memref"(%arg0) : (!llvm.ptr) -> memref<?xf64>
// CHECK:         %[[V:.+]] = memref.load %[[M]][%[[IDX]]] : memref<?xf64>
// CHECK:         return %[[V]] : f64

// -----

// Equal-alloc-size byte-array GEP folds into a 1-D `memref.store` index.
func.func @gep_array_i8_store(%p: !llvm.ptr, %idx: i64, %v: f64) {
  %c0 = arith.constant 0 : index
  %g = llvm.getelementptr inbounds %p[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<8 x i8>
  %m = "enzymexla.pointer2memref"(%g) : (!llvm.ptr) -> memref<?xf64>
  memref.store %v, %m[%c0] : memref<?xf64>
  return
}

// CHECK-LABEL: func.func @gep_array_i8_store(%arg0: !llvm.ptr, %arg1: i64, %arg2: f64)
// CHECK-NOT:     llvm.getelementptr
// CHECK:         %[[IDX:.+]] = arith.index_cast %arg1 : i64 to index
// CHECK:         %[[M:.+]] = "enzymexla.pointer2memref"(%arg0) : (!llvm.ptr) -> memref<?xf64>
// CHECK:         memref.store %arg2, %[[M]][%[[IDX]]] : memref<?xf64>

// -----

// Complex elements (`complex<f64>`, alloc size 16) match `!llvm.array<16 x i8>`.
func.func @gep_array_i8_complex_store(%p: !llvm.ptr, %idx: i64, %v: complex<f64>) {
  %c0 = arith.constant 0 : index
  %g = llvm.getelementptr inbounds %p[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<16 x i8>
  %m = "enzymexla.pointer2memref"(%g) : (!llvm.ptr) -> memref<?xcomplex<f64>>
  memref.store %v, %m[%c0] : memref<?xcomplex<f64>>
  return
}

// CHECK-LABEL: func.func @gep_array_i8_complex_store(%arg0: !llvm.ptr, %arg1: i64, %arg2: complex<f64>)
// CHECK-NOT:     llvm.getelementptr
// CHECK:         %[[IDX:.+]] = arith.index_cast %arg1 : i64 to index
// CHECK:         %[[M:.+]] = "enzymexla.pointer2memref"(%arg0) : (!llvm.ptr) -> memref<?xcomplex<f64>>
// CHECK:         memref.store %arg2, %[[M]][%[[IDX]]] : memref<?xcomplex<f64>>

// -----

// Complex elements (`complex<f64>`, alloc size 16) match `!llvm.array<16 x i8>`.
func.func @gep_array_i8_complex_load(%p: !llvm.ptr, %idx: i64) -> complex<f64> {
  %c0 = arith.constant 0 : index
  %g = llvm.getelementptr inbounds %p[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<16 x i8>
  %m = "enzymexla.pointer2memref"(%g) : (!llvm.ptr) -> memref<?xcomplex<f64>>
  %v = memref.load %m[%c0] : memref<?xcomplex<f64>>
  return %v : complex<f64>
}

// CHECK-LABEL: func.func @gep_array_i8_complex_load(%arg0: !llvm.ptr, %arg1: i64) -> complex<f64>
// CHECK-NOT:     llvm.getelementptr
// CHECK:         %[[IDX:.+]] = arith.index_cast %arg1 : i64 to index
// CHECK:         %[[M:.+]] = "enzymexla.pointer2memref"(%arg0) : (!llvm.ptr) -> memref<?xcomplex<f64>>
// CHECK:         %[[V:.+]] = memref.load %[[M]][%[[IDX]]] : memref<?xcomplex<f64>>
// CHECK:         return %[[V]] : complex<f64>

// -----

// Mismatched GEP element size (`!llvm.array<4 x i8>` vs `f64`) must not fold.
func.func @gep_mismatched_size_not_folded(%p: !llvm.ptr, %idx: i64) -> f64 {
  %c0 = arith.constant 0 : index
  %g = llvm.getelementptr inbounds %p[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<4 x i8>
  %m = "enzymexla.pointer2memref"(%g) : (!llvm.ptr) -> memref<?xf64>
  %v = memref.load %m[%c0] : memref<?xf64>
  return %v : f64
}

// CHECK-LABEL: func.func @gep_mismatched_size_not_folded
// CHECK:         %[[G:.+]] = llvm.getelementptr inbounds %arg0[%arg1] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<4 x i8>
// CHECK:         %[[M:.+]] = "enzymexla.pointer2memref"(%[[G]]) : (!llvm.ptr) -> memref<?xf64>
// CHECK:         memref.load %[[M]][%c0] : memref<?xf64>

// -----

// `i24` has store size 3 bytes but alloc size 4 bytes; `!llvm.array<3 x i8>`
// has alloc size 3 bytes and must not fold into `memref<?xi24>`.
func.func @gep_alloc_size_mismatch_not_folded(%p: !llvm.ptr, %idx: i64) -> i24 {
  %c0 = arith.constant 0 : index
  %g = llvm.getelementptr inbounds %p[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<3 x i8>
  %m = "enzymexla.pointer2memref"(%g) : (!llvm.ptr) -> memref<?xi24>
  %v = memref.load %m[%c0] : memref<?xi24>
  return %v : i24
}

// CHECK-LABEL: func.func @gep_alloc_size_mismatch_not_folded
// CHECK:         %[[G:.+]] = llvm.getelementptr inbounds %arg0[%arg1] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<3 x i8>
// CHECK:         %[[M:.+]] = "enzymexla.pointer2memref"(%[[G]]) : (!llvm.ptr) -> memref<?xi24>
// CHECK:         memref.load %[[M]][%c0] : memref<?xi24>

// -----

// A struct containing an opaque sub-struct has no fixed size and must not fold
// or crash `DataLayout`.
func.func @gep_nested_opaque_struct_not_folded(%p: !llvm.ptr, %idx: i64) -> f64 {
  %c0 = arith.constant 0 : index
  %g = llvm.getelementptr inbounds %p[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<(i64, !llvm.struct<"O", opaque>)>
  %m = "enzymexla.pointer2memref"(%g) : (!llvm.ptr) -> memref<?xf64>
  %v = memref.load %m[%c0] : memref<?xf64>
  return %v : f64
}

// CHECK-LABEL: func.func @gep_nested_opaque_struct_not_folded
// CHECK:         llvm.getelementptr inbounds %arg0[%arg1]
// CHECK:         memref.load
