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

// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=strided readonly-args=0" | FileCheck %s --check-prefix=STRIDE
// Based steps by tiles of 32 tokens. Only the first tape is indexed by
// the correct iteration ordinal. The second reads a different slot.
tt.func @strided(%p: !tt.ptr<f16>, %n: i64, %init: f16) -> f16 {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c32 = arith.constant 32 : i64
  %c64 = arith.constant 64 : i64
  %end = arith.maxsi %n, %c0 : i64
  %count = arith.ceildivui %end, %c32 : i64
  %size = arith.index_castui %count : i64 to index
  %a = memref.alloc(%size) : memref<?xf16>
  %b = memref.alloc(%size) : memref<?xf16>
  scf.for %i = %c0 to %n step %c32 : i64 {
    %idx = arith.divui %i, %c32 : i64
    %slot = arith.index_castui %idx : i64 to index
    %ptr = tt.addptr %p, %i : !tt.ptr<f16>, i64
    %x = tt.load %ptr : !tt.ptr<f16>
    memref.store %x, %a[%slot] : memref<?xf16>
    memref.store %x, %b[%slot] : memref<?xf16>
  }
  %last = arith.subi %count, %c1 : i64
  %r = scf.for %j = %c0 to %n step %c32 iter_args(%s = %init) -> (f16) : i64 {
    %idx = arith.divui %j, %c32 : i64
    %rev = arith.subi %last, %idx : i64
    %slot = arith.index_castui %rev : i64 to index
    %bad = arith.divui %j, %c64 : i64
    %other = arith.subi %last, %bad : i64
    %wrong = arith.index_castui %other : i64 to index
    %x = memref.load %a[%slot] : memref<?xf16>
    %y = memref.load %b[%wrong] : memref<?xf16>
    %tmp = arith.addf %x, %y : f16
    %sum = arith.addf %s, %tmp : f16
    scf.yield %sum : f16
  }
  tt.return %r : f16
}
// STRIDE-LABEL: tt.func @strided(
// STRIDE: %[[STEP:.*]] = arith.constant 32 : i64
// STRIDE: %[[TAPE:.*]] = memref.alloc
// STRIDE-NOT: memref.alloc
// STRIDE: scf.for %[[J:.*]] = {{.*}} iter_args
// STRIDE: %[[IDX:.*]] = arith.divui %[[J]], %[[STEP]]
// STRIDE: %[[REV:.*]] = arith.subi {{.*}}, %[[IDX]]
// STRIDE: %[[IV:.*]] = arith.muli %[[REV]], %[[STEP]]
// STRIDE: %[[PTR:.*]] = tt.addptr %arg0, %[[IV]]
// STRIDE: tt.load %[[PTR]]
// STRIDE: memref.load %[[TAPE]]
// STRIDE: tt.return

// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=scaled noalias-args=0" | FileCheck %s --check-prefix=SCALED

// The query scale is loop-invariant. The product of two varying tiles
// must stay on the tape even when it uses the same underlying pointer.
tt.func @scaled(%p: !tt.ptr<f32>, %scale: tensor<4xf32>,
                %init: tensor<4x1xf32>) -> tensor<4x1xf32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %lane = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %a = memref.alloc() : memref<2xtensor<4x1xf32>>
  %b = memref.alloc() : memref<2xtensor<4x1xf32>>
  scf.for %i = %c0 to %c2 step %c1 : i32 {
    %idx = arith.index_castui %i : i32 to index
    %base = tt.addptr %p, %i : !tt.ptr<f32>, i32
    %addr = tt.splat %base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %ptr = tt.addptr %addr, %lane : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %x = tt.load %ptr : tensor<4x!tt.ptr<f32>>
    %q = arith.mulf %x, %scale : tensor<4xf32>
    %v = tt.expand_dims %q {axis = 1 : i32} : tensor<4xf32> -> tensor<4x1xf32>
    memref.store %v, %a[%idx] : memref<2xtensor<4x1xf32>>
    %xx = arith.mulf %x, %x : tensor<4xf32>
    %w = tt.expand_dims %xx {axis = 1 : i32} : tensor<4xf32> -> tensor<4x1xf32>
    memref.store %w, %b[%idx] : memref<2xtensor<4x1xf32>>
  }
  %r = scf.for %j = %c0 to %c2 step %c1 iter_args(%s = %init) -> (tensor<4x1xf32>) : i32 {
    %rev = arith.subi %c1, %j : i32
    %idx = arith.index_castui %rev : i32 to index
    %q = memref.load %a[%idx] : memref<2xtensor<4x1xf32>>
    %w = memref.load %b[%idx] : memref<2xtensor<4x1xf32>>
    %part = arith.addf %s, %q : tensor<4x1xf32>
    %sum = arith.addf %part, %w : tensor<4x1xf32>
    scf.yield %sum : tensor<4x1xf32>
  }
  memref.dealloc %a : memref<2xtensor<4x1xf32>>
  memref.dealloc %b : memref<2xtensor<4x1xf32>>
  tt.return %r : tensor<4x1xf32>
}
// SCALED-LABEL: tt.func @scaled(
// SCALED: %[[TAPE:.*]] = memref.alloc
// SCALED-NOT: memref.alloc
// SCALED: scf.for
// SCALED: memref.store {{.*}}, %[[TAPE]]
// SCALED: scf.for
// SCALED: %[[REV:.*]] = arith.subi
// SCALED: tt.addptr %arg0, %[[REV]]
// SCALED: %[[X:.*]] = tt.load
// SCALED: %[[Q:.*]] = arith.mulf %[[X]], %arg1
// SCALED: tt.expand_dims %[[Q]]
// SCALED: memref.load %[[TAPE]]
// SCALED: tt.return
