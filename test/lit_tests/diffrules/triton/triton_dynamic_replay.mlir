// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=bounded readonly-args=0" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=mismatch readonly-args=0" | FileCheck %s --check-prefix=KEEP

// A clipped upper bound with different SSA values for the two clamped
// trip counts, as emitted by Enzyme. The address must use the reversed IV.
tt.func @bounded(%p: !tt.ptr<f32>, %n: i32, %init: f32) -> f32 {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c8 = arith.constant 8 : i32
  %upper = arith.minsi %n, %c8 : i32
  %count = arith.maxsi %upper, %c0 : i32
  %size = arith.index_castui %count : i32 to index
  %a = memref.alloc(%size) : memref<?xf32>
  scf.for %i = %c0 to %upper step %c1 : i32 {
    %slot = arith.index_castui %i : i32 to index
    %ptr = tt.addptr %p, %i : !tt.ptr<f32>, i32
    %x = tt.load %ptr : !tt.ptr<f32>
    enzyme.store %x, %a[%slot] ([%size]) : memref<?xf32>
  }
  %rCount = arith.maxsi %upper, %c0 : i32
  %rSize = arith.index_castui %rCount : i32 to index
  %r = scf.for %j = %c0 to %upper step %c1 iter_args(%s = %init) -> (f32) : i32 {
    %last = arith.subi %rCount, %c1 : i32
    %rev = arith.subi %last, %j : i32
    %slot = arith.index_castui %rev : i32 to index
    %x = enzyme.load %a[%slot] ([%rSize]) : memref<?xf32>
    %sum = arith.addf %s, %x : f32
    scf.yield %sum : f32
  }
  memref.dealloc %a : memref<?xf32>
  tt.return %r : f32
}
// CHECK-LABEL: tt.func @bounded(
// CHECK-NOT: memref.alloc
// CHECK: scf.for %[[J:.*]] = {{.*}} iter_args
// CHECK: %[[LAST:.*]] = arith.subi
// CHECK: %[[REV:.*]] = arith.subi %[[LAST]], %[[J]]
// CHECK: %[[PTR:.*]] = tt.addptr %arg0, %[[REV]]
// CHECK: %[[X:.*]] = tt.load %[[PTR]]
// CHECK: arith.addf {{.*}}, %[[X]]
// CHECK-NOT: memref.dealloc
// CHECK: tt.return

// Reject unrelated allocation extents, last slots and reverse loop bounds.
tt.func @mismatch(%p: !tt.ptr<f32>, %n: i32, %m: i32, %init: f32) -> f32 {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %size = arith.index_castui %n : i32 to index
  %other = arith.index_castui %m : i32 to index
  %a = memref.alloc(%other) : memref<?xf32>
  %b = memref.alloc(%size) : memref<?xf32>
  %c = memref.alloc(%size) : memref<?xf32>
  scf.for %i = %c0 to %n step %c1 : i32 {
    %slot = arith.index_castui %i : i32 to index
    %ptr = tt.addptr %p, %i : !tt.ptr<f32>, i32
    %x = tt.load %ptr : !tt.ptr<f32>
    memref.store %x, %a[%slot] : memref<?xf32>
    memref.store %x, %b[%slot] : memref<?xf32>
    memref.store %x, %c[%slot] : memref<?xf32>
  }
  %last = arith.subi %n, %c1 : i32
  %otherLast = arith.subi %m, %c1 : i32
  %r = scf.for %j = %c0 to %n step %c1 iter_args(%s = %init) -> (f32) : i32 {
    %rev = arith.subi %last, %j : i32
    %slot = arith.index_castui %rev : i32 to index
    %otherRev = arith.subi %otherLast, %j : i32
    %otherSlot = arith.index_castui %otherRev : i32 to index
    %x = memref.load %a[%slot] : memref<?xf32>
    %y = memref.load %b[%otherSlot] : memref<?xf32>
    %tmp = arith.addf %s, %x : f32
    %sum = arith.addf %tmp, %y : f32
    scf.yield %sum : f32
  }
  %res = scf.for %j = %c0 to %m step %c1 iter_args(%s = %r) -> (f32) : i32 {
    %rev = arith.subi %last, %j : i32
    %slot = arith.index_castui %rev : i32 to index
    %x = memref.load %c[%slot] : memref<?xf32>
    %sum = arith.addf %s, %x : f32
    scf.yield %sum : f32
  }
  tt.return %res : f32
}
// KEEP-LABEL: tt.func @mismatch(
// KEEP-COUNT-3: memref.alloc
// KEEP-COUNT-3: memref.load
// KEEP: tt.return
