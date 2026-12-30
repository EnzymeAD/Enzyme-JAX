// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=bounded readonly-args=0" | FileCheck %s --implicit-check-not=memref
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=bounded" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/tt.load %%ptr :/tt.load %%ptr {isVolatile = true} :/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=bounded readonly-args=0" | FileCheck %s --check-prefix=KEEP

// CHECK-LABEL: tt.func @bounded(
// CHECK: scf.for
// CHECK: %[[VAL:.*]] = tt.load
// CHECK: %[[PRED:.*]] = arith.cmpf oeq, %[[VAL]]
// CHECK: arith.select %[[PRED]]
// KEEP-LABEL: tt.func @bounded(
// KEEP: memref.alloc
// KEEP: memref.store
// KEEP: memref.load
// KEEP: memref.dealloc
tt.func @bounded(%p: !tt.ptr<f32>, %n: i32, %init: f32) -> f32 {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c8 = arith.constant 8 : i32
  %upper = arith.minsi %n, %c8 : i32
  %count = arith.maxsi %upper, %c0 : i32
  %size = arith.index_castui %count : i32 to index
  %a = memref.alloc(%size) : memref<?xi1>
  scf.for %i = %c0 to %upper step %c1 : i32 {
    %slot = arith.index_castui %i : i32 to index
    %ptr = tt.addptr %p, %i : !tt.ptr<f32>, i32
    %x = tt.load %ptr : !tt.ptr<f32>
    %cmp = arith.cmpf oeq, %x, %init : f32
    memref.store %cmp, %a[%slot] : memref<?xi1>
  }
  %rCount = arith.maxsi %upper, %c0 : i32
  %rSize = arith.index_castui %rCount : i32 to index
  %r = scf.for %j = %c0 to %upper step %c1 iter_args(%s = %init) -> (f32) : i32 {
    %last = arith.subi %rCount, %c1 : i32
    %rev = arith.subi %last, %j : i32
    %slot = arith.index_castui %rev : i32 to index
    %x = memref.load %a[%slot] : memref<?xi1>
    %sum = arith.select %x, %s, %init : f32
    scf.yield %sum : f32
  }
  memref.dealloc %a : memref<?xi1>
  tt.return %r : f32
}
