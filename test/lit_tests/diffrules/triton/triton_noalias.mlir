// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=write noalias-args=0" --enzyme-triton-opt="function=indirect noalias-args=0" | FileCheck %s

// A launcher's disjointness proof doesn't make an atomic destination immutable.
// CHECK-LABEL: tt.func @write(
// CHECK: memref.alloc
// CHECK: tt.atomic_rmw
// CHECK: memref.load
tt.func @write(%p: !tt.ptr<f32>, %init: f32) -> f32 {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %a = memref.alloc() : memref<2xf32>
  scf.for %i = %c0 to %c2 step %c1 : i32 {
    %slot = arith.index_castui %i : i32 to index
    %ptr = tt.addptr %p, %i : !tt.ptr<f32>, i32
    %x = tt.load %ptr : !tt.ptr<f32>
    memref.store %x, %a[%slot] : memref<2xf32>
  }
  %old = tt.atomic_rmw fadd, relaxed, gpu, %p, %init : (!tt.ptr<f32>, f32) -> f32
  %r = scf.for %j = %c0 to %c2 step %c1 iter_args(%s = %init) -> (f32) : i32 {
    %rev = arith.subi %c1, %j : i32
    %slot = arith.index_castui %rev : i32 to index
    %x = memref.load %a[%slot] : memref<2xf32>
    %sum = arith.addf %s, %x : f32
    scf.yield %sum : f32
  }
  memref.dealloc %a : memref<2xf32>
  tt.return %r : f32
}

// The destination could be %p even when all uses of %p are reads.
// CHECK-LABEL: tt.func @indirect(
// CHECK: memref.alloc
// CHECK: tt.store
// CHECK: memref.load
tt.func @indirect(%p: !tt.ptr<f32>, %init: f32, %addr: i64) -> f32 {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %a = memref.alloc() : memref<2xf32>
  scf.for %i = %c0 to %c2 step %c1 : i32 {
    %slot = arith.index_castui %i : i32 to index
    %ptr = tt.addptr %p, %i : !tt.ptr<f32>, i32
    %x = tt.load %ptr : !tt.ptr<f32>
    memref.store %x, %a[%slot] : memref<2xf32>
  }
  %q = tt.int_to_ptr %addr : i64 -> !tt.ptr<f32>
  tt.store %q, %init : !tt.ptr<f32>
  %r = scf.for %j = %c0 to %c2 step %c1 iter_args(%s = %init) -> (f32) : i32 {
    %rev = arith.subi %c1, %j : i32
    %slot = arith.index_castui %rev : i32 to index
    %x = memref.load %a[%slot] : memref<2xf32>
    %sum = arith.addf %s, %x : f32
    scf.yield %sum : f32
  }
  memref.dealloc %a : memref<2xf32>
  tt.return %r : f32
}
