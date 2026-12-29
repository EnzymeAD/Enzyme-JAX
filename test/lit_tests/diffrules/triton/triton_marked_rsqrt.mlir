// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --split-input-file --enzyme-triton-opt="function=rev noalias-args=1 lower-saved-values=true reuse-saved-rsqrt=true" | FileCheck %s --implicit-check-not=memref --implicit-check-not=math.rsqrt --implicit-check-not=arith.divf
// RUN: enzymexlamlir-opt %s --split-input-file --enzyme-triton-opt="function=rev noalias-args=1 lower-saved-values=true" | FileCheck %s --check-prefix=STRICT
// RUN: sed 's/memref.load %%stats\[%%slot\]/memref.load %%stats[%%different]/' %s | enzymexlamlir-opt --split-input-file --enzyme-triton-opt="function=rev noalias-args=1 lower-saved-values=true reuse-saved-rsqrt=true" | FileCheck %s --check-prefix=OTHER

// CHECK-LABEL: tt.func @rev(
// CHECK: %[[R:.*]] = tt.load %arg1
// CHECK: arith.mulf {{.*}}%[[R]]
// CHECK: tt.return %[[R]],
// STRICT-LABEL: tt.func @rev(
// STRICT: math.rsqrt
// STRICT: arith.divf
// OTHER-LABEL: tt.func @rev(
tt.func @rev(%z: f32, %rstd_ptr: !tt.ptr<f32>, %dy: f32) -> (f32, f32) {
  %rstd = tt.load %rstd_ptr : !tt.ptr<f32>
  %r = math.rsqrt %z : f32
  %s = tt.extern_elementwise %r, %rstd {libname = "", libpath = "", pure = true, symbol = "__enzyme_triton_saved_value"} : (f32, f32) -> f32
  %copy = math.rsqrt %z fastmath<fast> : f32
  %n = arith.negf %copy fastmath<fast> : f32
  %two = arith.constant 2.0 : f32
  %twice = arith.mulf %z, %two fastmath<fast> : f32
  %slope = arith.divf %n, %twice fastmath<fast> : f32
  %v = arith.mulf %dy, %slope fastmath<fast> : f32
  tt.return %s, %v : f32, f32
}

// -----

// A matched saved scalar already loaded in reverse makes the private
// variance history unnecessary. A different iteration must keep it.
// CHECK-LABEL: tt.func @rev(
// CHECK: scf.for
// CHECK: arith.mulf
// CHECK: tt.return
// STRICT-LABEL: tt.func @rev(
// STRICT: memref.load
// STRICT: math.rsqrt
// STRICT: arith.divf
// OTHER-LABEL: tt.func @rev(
// OTHER: memref.load
// OTHER: math.rsqrt
// OTHER: arith.divf
tt.func @rev(%x: f32, %stats_ptr: !tt.ptr<f32>, %dy: f32) -> f32 {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %c3 = arith.constant 3 : i32
  %init = arith.constant 0.0 : f32
  %two = arith.constant 2.0 : f32
  %vars = memref.alloc() : memref<3xf32>
  %stats = memref.alloc() : memref<3xf32>
  scf.for %i = %c0 to %c3 step %c1 : i32 {
    %slot = arith.index_castui %i : i32 to index
    %v = arith.sitofp %i : i32 to f32
    %z = arith.addf %v, %x : f32
    memref.store %z, %vars[%slot] : memref<3xf32>
    %ptr = tt.addptr %stats_ptr, %i : !tt.ptr<f32>, i32
    %rstd = tt.load %ptr : !tt.ptr<f32>
    %r = math.rsqrt %z : f32
    %s = tt.extern_elementwise %r, %rstd {libname = "", libpath = "", pure = true, symbol = "__enzyme_triton_saved_value"} : (f32, f32) -> f32
    memref.store %s, %stats[%slot] : memref<3xf32>
  }
  %out = scf.for %j = %c0 to %c3 step %c1 iter_args(%acc = %init) -> (f32) : i32 {
    %r = arith.subi %c2, %j : i32
    %slot = arith.index_castui %r : i32 to index
    %different = arith.index_castui %j : i32 to index
    %s = memref.load %stats[%slot] : memref<3xf32>
    %z = memref.load %vars[%slot] : memref<3xf32>
    %copy = math.rsqrt %z fastmath<fast> : f32
    %n = arith.negf %copy fastmath<fast> : f32
    %twice = arith.mulf %z, %two fastmath<fast> : f32
    %slope = arith.divf %n, %twice fastmath<fast> : f32
    %grad = arith.mulf %dy, %slope fastmath<fast> : f32
    %both = arith.addf %s, %grad : f32
    %v = arith.addf %acc, %both : f32
    scf.yield %v : f32
  }
  memref.dealloc %vars : memref<3xf32>
  memref.dealloc %stats : memref<3xf32>
  tt.return %out : f32
}
