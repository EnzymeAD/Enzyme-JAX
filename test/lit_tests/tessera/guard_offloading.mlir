// RUN: enzymexlamlir-opt %s -tessera-gpu-offloading | FileCheck %s

module {
  tessera.define @lib.foo(%arg0: f32) -> f32 attributes {argModes = [unit], pure = true} {
    tessera.return %arg0 : f32
  }

  tessera.define @lib.symmetric_foo(%arg0: f32) -> f32 attributes {argModes = [unit], pure = true} {
    tessera.return %arg0 : f32
  }

  // CHECK-LABEL: llvm.func @single_result
  llvm.func @single_result(%x: f32) -> f32 {
    // CHECK: %[[R:.*]] = tessera.guard "gpu.available()" args(%arg0) {argNames = ["x"]} : (f32) -> f32 {
    // CHECK-NEXT: %[[S:.*]] = tessera.call @lib.symmetric_foo(%arg0)
    // CHECK-NEXT: tessera.yield %[[S]] : f32
    // CHECK-NEXT: } else {
    // CHECK-NEXT: %[[O:.*]] = tessera.call @lib.foo(%arg0)
    // CHECK-NEXT: tessera.yield %[[O]] : f32
    // CHECK-NEXT: }
    %0 = tessera.guard "gpu.available()" args(%x) {argNames = ["x"]} : (f32) -> f32 {
      %1 = tessera.call @lib.symmetric_foo(%x) : (f32) -> f32
      tessera.yield %1 : f32
    } else {
      %2 = tessera.call @lib.foo(%x) : (f32) -> f32
      tessera.yield %2 : f32
    }
    %3 = tessera.guard "gpu.available()" args(%x) {argNames = ["x"]} : (f32) -> f32 {
      %4 = tessera.call @lib.symmetric_foo(%x) : (f32) -> f32
      tessera.yield %4 : f32
    } else {
      %5 = tessera.call @lib.foo(%x) : (f32) -> f32
      tessera.yield %5 : f32
    }
    // CHECK: llvm.return %[[R]]
    llvm.return %0 : f32
  }
}
