// RUN: enzymexlamlir-opt %s --libdevice-funcs-raise --canonicalize | FileCheck %s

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
