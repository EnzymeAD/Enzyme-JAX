// RUN: enzymexlamlir-opt --llvm-to-affine-access --split-input-file %s | FileCheck %s

// 1-D GEP with matching element type folds into `memref.store` index instead
// of remaining on `pointer2memref(gep)`.
func.func @gep_store_f64(%p: !llvm.ptr, %idx: i64, %v: f64) {
  %c0 = arith.constant 0 : index
  %g = llvm.getelementptr inbounds %p[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, f64
  %m = "enzymexla.pointer2memref"(%g) : (!llvm.ptr) -> memref<?xf64>
  memref.store %v, %m[%c0] : memref<?xf64>
  return
}

// CHECK-LABEL: func.func @gep_store_f64(%arg0: !llvm.ptr, %arg1: i64, %arg2: f64)
// CHECK-NOT:     llvm.getelementptr
// CHECK:         %[[IDX:.+]] = arith.index_cast %arg1 : i64 to index
// CHECK:         %[[M:.+]] = "enzymexla.pointer2memref"(%arg0) : (!llvm.ptr) -> memref<?xf64>
// CHECK:         memref.store %arg2, %[[M]][%[[IDX]]] : memref<?xf64>

// -----

// Constant GEP index folds into `memref.store` index.
func.func @gep_store_const_idx(%p: !llvm.ptr, %v: f64) {
  %c1 = arith.constant 1 : index
  %g = llvm.getelementptr inbounds %p[3] : (!llvm.ptr) -> !llvm.ptr, f64
  %m = "enzymexla.pointer2memref"(%g) : (!llvm.ptr) -> memref<?xf64>
  memref.store %v, %m[%c1] : memref<?xf64>
  return
}

// CHECK-LABEL: func.func @gep_store_const_idx(%arg0: !llvm.ptr, %arg1: f64)
// CHECK-NOT:     llvm.getelementptr
// CHECK:         %[[C4:.+]] = arith.constant 4 : index
// CHECK:         %[[M:.+]] = "enzymexla.pointer2memref"(%arg0) : (!llvm.ptr) -> memref<?xf64>
// CHECK:         memref.store %arg1, %[[M]][%[[C4]]] : memref<?xf64>

// -----

// Strided and static-shape `pointer2memref` views must NOT fold GEPs into
// unit-stride 1-D memref indices.
func.func @gep_strided_and_static_not_folded(%p: !llvm.ptr, %idx: i64, %v: f64) -> f64 {
  %c0 = arith.constant 0 : index
  %g = llvm.getelementptr inbounds %p[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, f64
  %ms = "enzymexla.pointer2memref"(%g) : (!llvm.ptr) -> memref<?xf64, strided<[2]>>
  memref.store %v, %ms[%c0] : memref<?xf64, strided<[2]>>
  %mf = "enzymexla.pointer2memref"(%g) : (!llvm.ptr) -> memref<4xf64>
  %r = memref.load %mf[%c0] : memref<4xf64>
  return %r : f64
}

// CHECK-LABEL: func.func @gep_strided_and_static_not_folded
// CHECK:         %[[G:.+]] = llvm.getelementptr inbounds %arg0[%arg1]
// CHECK:         "enzymexla.pointer2memref"(%[[G]]) : (!llvm.ptr) -> memref<?xf64, strided<[2]>>
// CHECK:         "enzymexla.pointer2memref"(%[[G]]) : (!llvm.ptr) -> memref<4xf64>
