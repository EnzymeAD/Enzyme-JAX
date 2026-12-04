// RUN: enzymexlamlir-opt --convert-polygeist-to-llvm %s | FileCheck %s

// Differentiating through a fixed-size local array caches it in a
// memref.alloc that carries the array's alignment. malloc already provides
// the alignment of any fundamental type; anything stricter is an
// aligned_alloc of a size rounded up to the alignment.

// CHECK-LABEL: llvm.func @fundamental(
// CHECK:         %[[P:.+]] = llvm.call @malloc(
// CHECK-NOT:     unrealized_conversion_cast
// CHECK:         llvm.call @free(%[[P]])
func.func @fundamental(%i: index) -> f64 {
  %a = memref.alloc() alignment = 16 : memref<5xf64>
  %v = memref.load %a[%i] : memref<5xf64>
  memref.dealloc %a : memref<5xf64>
  return %v : f64
}

// CHECK-LABEL: llvm.func @over_aligned(
// CHECK-DAG:     %[[ALIGN:.+]] = llvm.mlir.constant(64 : i64) : i64
// CHECK:         %[[P:.+]] = llvm.call @aligned_alloc(%[[ALIGN]], %{{.+}})
// CHECK-NOT:     unrealized_conversion_cast
// CHECK:         llvm.call @free(%[[P]])
func.func @over_aligned(%i: index) -> f64 {
  %a = memref.alloc() alignment = 64 : memref<5xf64>
  %v = memref.load %a[%i] : memref<5xf64>
  memref.dealloc %a : memref<5xf64>
  return %v : f64
}
