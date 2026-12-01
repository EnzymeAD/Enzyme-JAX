// RUN: enzymexlamlir-opt %s -tessera-gpu-offloading | FileCheck %s

// Each call's copies are sized by its C wrapper's <name>_bytes function, which
// is declared once at the start of the module.
// CHECK: llvm.func @gpu_mm_bytes(i32, !llvm.ptr, !llvm.ptr, i32) -> i64
module {
  tessera.define private @gpu.available() -> i32 attributes {argModes = [], pure = true}
  tessera.define private @lib.f(!llvm.ptr) attributes {argModes = [unit], pure = false}
  // With no C name there is no _bytes function to size copies with, so calls
  // to @gpu.f get none and the merge tests below see only the merging.
  tessera.define private @gpu.f(!llvm.ptr) attributes {argModes = [unit], devModes = [#tessera.dir<inout>], pure = false}
  tessera.define private @lib.mm(!llvm.ptr, !llvm.ptr, i32) attributes {argModes = [unit, unit, unit], pure = false}
  tessera.define private @gpu.mm(!llvm.ptr, !llvm.ptr, i32) attributes {argModes = [unit, unit, unit], devModes = [#tessera.dir<in>, #tessera.dir<out>, unit], pure = false, tessera.original_name = "gpu_mm"}
  tessera.define private @lib.g(!llvm.ptr, i64) attributes {argModes = [unit, unit], pure = false}
  tessera.define private @big.g(!llvm.ptr, i64) attributes {argModes = [unit, unit], pure = false}
  tessera.define private @lib.foo(f32) -> f32 attributes {argModes = [unit], pure = false}
  tessera.define private @lib.symmetric_foo(f32) -> f32 attributes {argModes = [unit], pure = false}

  // Each region keeps the calls in their original order. The guards bind "a"
  // to different values, as guards on different calls do, but the condition
  // doesn't use "a" (the "a" in "gpu.available" is part of another name).
  // CHECK-LABEL: llvm.func @two_guards
  // CHECK: tessera.guard "gpu.available() != 0"
  // CHECK-NEXT: tessera.call @gpu.f(%arg0)
  // CHECK-NEXT: tessera.call @gpu.f(%arg1)
  // CHECK-NEXT: tessera.yield
  // CHECK-NEXT: } else {
  // CHECK-NEXT: tessera.call @lib.f(%arg0)
  // CHECK-NEXT: tessera.call @lib.f(%arg1)
  // CHECK-NEXT: tessera.yield
  // CHECK-NEXT: }
  // CHECK-NEXT: llvm.return
  llvm.func @two_guards(%a: !llvm.ptr, %b: !llvm.ptr) {
    tessera.guard "gpu.available() != 0" args(%a) {argNames = ["a"]} : (!llvm.ptr) -> () {
      tessera.call @gpu.f(%a) : (!llvm.ptr) -> ()
      tessera.yield
    } else {
      tessera.call @lib.f(%a) : (!llvm.ptr) -> ()
      tessera.yield
    }
    tessera.guard "gpu.available() != 0" args(%b) {argNames = ["a"]} : (!llvm.ptr) -> () {
      tessera.call @gpu.f(%b) : (!llvm.ptr) -> ()
      tessera.yield
    } else {
      tessera.call @lib.f(%b) : (!llvm.ptr) -> ()
      tessera.yield
    }
    llvm.return
  }

  // An op with no memory effects between two guards moves above them, since
  // the second guard's calls use it; one after the last guard stays put.
  // CHECK-LABEL: llvm.func @gep_between
  // CHECK: %[[P:.*]] = llvm.getelementptr
  // CHECK-NEXT: tessera.guard "gpu.available() != 0"
  // CHECK-NEXT: tessera.call @gpu.f(%arg0)
  // CHECK-NEXT: tessera.call @gpu.f(%[[P]])
  // CHECK-NEXT: tessera.call @gpu.f(%arg0)
  // CHECK-NEXT: tessera.yield
  // CHECK-NEXT: } else {
  // CHECK-NEXT: tessera.call @lib.f(%arg0)
  // CHECK-NEXT: tessera.call @lib.f(%[[P]])
  // CHECK-NEXT: tessera.call @lib.f(%arg0)
  // CHECK-NEXT: tessera.yield
  // CHECK-NEXT: }
  // CHECK-NEXT: llvm.getelementptr
  // CHECK-NEXT: llvm.return
  llvm.func @gep_between(%a: !llvm.ptr, %off: i64) {
    tessera.guard "gpu.available() != 0" args(%a) {argNames = ["a"]} : (!llvm.ptr) -> () {
      tessera.call @gpu.f(%a) : (!llvm.ptr) -> ()
      tessera.yield
    } else {
      tessera.call @lib.f(%a) : (!llvm.ptr) -> ()
      tessera.yield
    }
    %p = llvm.getelementptr %a[%off] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    tessera.guard "gpu.available() != 0" args(%p) {argNames = ["a"]} : (!llvm.ptr) -> () {
      tessera.call @gpu.f(%p) : (!llvm.ptr) -> ()
      tessera.yield
    } else {
      tessera.call @lib.f(%p) : (!llvm.ptr) -> ()
      tessera.yield
    }
    tessera.guard "gpu.available() != 0" args(%a) {argNames = ["a"]} : (!llvm.ptr) -> () {
      tessera.call @gpu.f(%a) : (!llvm.ptr) -> ()
      tessera.yield
    } else {
      tessera.call @lib.f(%a) : (!llvm.ptr) -> ()
      tessera.yield
    }
    %q = llvm.getelementptr %a[%off] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    llvm.return
  }

  // A store between the guards writes memory, so neither guard's calls may
  // move across it.
  // CHECK-LABEL: llvm.func @store_between
  // CHECK-COUNT-2: tessera.guard
  llvm.func @store_between(%a: !llvm.ptr, %v: f64) {
    tessera.guard "gpu.available() != 0" args(%a) {argNames = ["a"]} : (!llvm.ptr) -> () {
      tessera.call @gpu.f(%a) : (!llvm.ptr) -> ()
      tessera.yield
    } else {
      tessera.call @lib.f(%a) : (!llvm.ptr) -> ()
      tessera.yield
    }
    llvm.store %v, %a : f64, !llvm.ptr
    tessera.guard "gpu.available() != 0" args(%a) {argNames = ["a"]} : (!llvm.ptr) -> () {
      tessera.call @gpu.f(%a) : (!llvm.ptr) -> ()
      tessera.yield
    } else {
      tessera.call @lib.f(%a) : (!llvm.ptr) -> ()
      tessera.yield
    }
    llvm.return
  }

  // Guards on different conditions stay apart: merged, one call's rewrite
  // would be lost whenever the other's condition fails.
  // CHECK-LABEL: llvm.func @different_conditions
  // CHECK-COUNT-2: tessera.guard
  llvm.func @different_conditions(%a: !llvm.ptr, %n: i64) {
    tessera.guard "gpu.available() != 0" args(%a) {argNames = ["a"]} : (!llvm.ptr) -> () {
      tessera.call @gpu.f(%a) : (!llvm.ptr) -> ()
      tessera.yield
    } else {
      tessera.call @lib.f(%a) : (!llvm.ptr) -> ()
      tessera.yield
    }
    tessera.guard "n > 64" args(%a, %n) {argNames = ["a", "n"]} : (!llvm.ptr, i64) -> () {
      tessera.call @big.g(%a, %n) : (!llvm.ptr, i64) -> ()
      tessera.yield
    } else {
      tessera.call @lib.g(%a, %n) : (!llvm.ptr, i64) -> ()
      tessera.yield
    }
    llvm.return
  }

  // The same text is a different condition when the name it uses is bound to
  // a different value.
  // CHECK-LABEL: llvm.func @same_text_different_values
  // CHECK-COUNT-2: tessera.guard "n > 64"
  llvm.func @same_text_different_values(%a: !llvm.ptr, %n: i64, %m: i64) {
    tessera.guard "n > 64" args(%a, %n) {argNames = ["a", "n"]} : (!llvm.ptr, i64) -> () {
      tessera.call @big.g(%a, %n) : (!llvm.ptr, i64) -> ()
      tessera.yield
    } else {
      tessera.call @lib.g(%a, %n) : (!llvm.ptr, i64) -> ()
      tessera.yield
    }
    tessera.guard "n > 64" args(%a, %m) {argNames = ["a", "n"]} : (!llvm.ptr, i64) -> () {
      tessera.call @big.g(%a, %m) : (!llvm.ptr, i64) -> ()
      tessera.yield
    } else {
      tessera.call @lib.g(%a, %m) : (!llvm.ptr, i64) -> ()
      tessera.yield
    }
    llvm.return
  }

  // Guards with results are not merged (yet).
  // CHECK-LABEL: llvm.func @results_not_merged
  // CHECK-COUNT-2: tessera.guard
  llvm.func @results_not_merged(%x: f32) -> f32 {
    %0 = tessera.guard "gpu.available() != 0" args(%x) {argNames = ["x"]} : (f32) -> f32 {
      %1 = tessera.call @lib.symmetric_foo(%x) : (f32) -> f32
      tessera.yield %1 : f32
    } else {
      %2 = tessera.call @lib.foo(%x) : (f32) -> f32
      tessera.yield %2 : f32
    }
    %3 = tessera.guard "gpu.available() != 0" args(%x) {argNames = ["x"]} : (f32) -> f32 {
      %4 = tessera.call @lib.symmetric_foo(%x) : (f32) -> f32
      tessera.yield %4 : f32
    } else {
      %5 = tessera.call @lib.foo(%x) : (f32) -> f32
      tessera.yield %5 : f32
    }
    %6 = llvm.fadd %0, %3 : f32
    llvm.return %6 : f32
  }

  // Each device argument is sized and copied to the device before the call,
  // which then takes the device pointer. After the call, a dev=out (or inout)
  // argument is copied back, and every copy is freed. dev=out copies in too,
  // since the copy back covers the gaps between lines. The non-device argument
  // and the CPU branch are left alone.
  // CHECK-LABEL: llvm.func @copies
  // CHECK: tessera.guard "gpu.available() != 0"
  // CHECK-NEXT: %[[I0:.*]] = llvm.mlir.constant(0 : i32) : i32
  // CHECK-NEXT: %[[BA:.*]] = llvm.call @gpu_mm_bytes(%[[I0]], %arg0, %arg1, %arg2) : (i32, !llvm.ptr, !llvm.ptr, i32) -> i64
  // CHECK-NEXT: %[[DA:.*]] = tessera.to_device %arg0, %[[BA]] : (!llvm.ptr, i64) -> !llvm.ptr
  // CHECK-NEXT: %[[I1:.*]] = llvm.mlir.constant(1 : i32) : i32
  // CHECK-NEXT: %[[BC:.*]] = llvm.call @gpu_mm_bytes(%[[I1]], %arg0, %arg1, %arg2) : (i32, !llvm.ptr, !llvm.ptr, i32) -> i64
  // CHECK-NEXT: %[[DC:.*]] = tessera.to_device %arg1, %[[BC]] : (!llvm.ptr, i64) -> !llvm.ptr
  // CHECK-NEXT: tessera.call @gpu.mm(%[[DA]], %[[DC]], %arg2)
  // CHECK-NEXT: tessera.from_device %arg1, %[[DC]], %[[BC]] : !llvm.ptr, !llvm.ptr, i64
  // CHECK-NEXT: tessera.free_device %[[DC]] : !llvm.ptr
  // CHECK-NEXT: tessera.free_device %[[DA]] : !llvm.ptr
  // CHECK-NEXT: tessera.yield
  // CHECK-NEXT: } else {
  // CHECK-NEXT: tessera.call @lib.mm(%arg0, %arg1, %arg2)
  // CHECK-NEXT: tessera.yield
  llvm.func @copies(%a: !llvm.ptr, %c: !llvm.ptr, %n: i32) {
    tessera.guard "gpu.available() != 0" args(%a, %c, %n) {argNames = ["a", "c", "n"]} : (!llvm.ptr, !llvm.ptr, i32) -> () {
      tessera.call @gpu.mm(%a, %c, %n) : (!llvm.ptr, !llvm.ptr, i32) -> ()
      tessera.yield
    } else {
      tessera.call @lib.mm(%a, %c, %n) : (!llvm.ptr, !llvm.ptr, i32) -> ()
      tessera.yield
    }
    llvm.return
  }

  // Copies are inserted after merging, and each call still makes its own round
  // trip: the second call copies %c back in rather than reusing the first
  // call's device copy.
  // CHECK-LABEL: llvm.func @merged_copies
  // CHECK: tessera.guard "gpu.available() != 0"
  // CHECK-NOT: tessera.guard
  // CHECK: tessera.call @gpu.mm
  // CHECK-NEXT: tessera.from_device %arg1
  // CHECK: tessera.to_device %arg1
  // CHECK: tessera.call @gpu.mm
  // CHECK-NEXT: tessera.from_device %arg1
  // CHECK: } else {
  // CHECK-NEXT: tessera.call @lib.mm(%arg0, %arg1, %arg2)
  // CHECK-NEXT: tessera.call @lib.mm(%arg0, %arg1, %arg2)
  // CHECK-NEXT: tessera.yield
  llvm.func @merged_copies(%a: !llvm.ptr, %c: !llvm.ptr, %n: i32) {
    tessera.guard "gpu.available() != 0" args(%a, %c, %n) {argNames = ["a", "c", "n"]} : (!llvm.ptr, !llvm.ptr, i32) -> () {
      tessera.call @gpu.mm(%a, %c, %n) : (!llvm.ptr, !llvm.ptr, i32) -> ()
      tessera.yield
    } else {
      tessera.call @lib.mm(%a, %c, %n) : (!llvm.ptr, !llvm.ptr, i32) -> ()
      tessera.yield
    }
    tessera.guard "gpu.available() != 0" args(%a, %c, %n) {argNames = ["a", "c", "n"]} : (!llvm.ptr, !llvm.ptr, i32) -> () {
      tessera.call @gpu.mm(%a, %c, %n) : (!llvm.ptr, !llvm.ptr, i32) -> ()
      tessera.yield
    } else {
      tessera.call @lib.mm(%a, %c, %n) : (!llvm.ptr, !llvm.ptr, i32) -> ()
      tessera.yield
    }
    llvm.return
  }
}