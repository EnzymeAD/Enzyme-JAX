// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=shifted noalias-args=0" | FileCheck %s --implicit-check-not='memref<3xtensor'
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=shifted readonly-args=0" | FileCheck %s --implicit-check-not='memref<3xtensor'
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=shifted" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/tt.load %%q :/tt.load %%q {isVolatile = true} :/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=shifted noalias-args=0" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/memref.load %%shifts\[%%slot\]/memref.load %%shifts[%%wrong]/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=shifted noalias-args=0" | FileCheck %s --check-prefix=KEEP
// RUN: sed -e '/^    %%current = memref.load/{h;d;}' -e '/^    %%centered = memref.load/G' %s | enzymexlamlir-opt --enzyme-triton-opt="function=shifted noalias-args=0" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/tt.splat %%safe/tt.splat %%prev/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=shifted noalias-args=0" | FileCheck %s --check-prefix=KEEP

// The matching scalar reload is available before the tile reload. Rebuild
// the shift from the right iteration without saving another copy of the row.
// CHECK-LABEL: tt.func @shifted(
// CHECK: %[[T:.*]] = memref.alloc() : memref<3xf32>
// CHECK: scf.for
// CHECK: memref.store {{.*}}, %[[T]]
// CHECK: scf.for
// CHECK: %[[S:.*]] = memref.load %[[T]]
// CHECK: %[[V:.*]] = tt.load
// CHECK: %[[C:.*]] = arith.cmpf oeq, %[[S]],
// CHECK: %[[SAFE:.*]] = arith.select %[[C]], {{.*}}, %[[S]]
// CHECK: %[[ROW:.*]] = tt.splat %[[SAFE]]
// CHECK: arith.subf %[[V]], %[[ROW]]
// CHECK: tt.return
// KEEP-LABEL: tt.func @shifted(
// KEEP: memref.alloc() : memref<3xtensor<4xf32>>
// KEEP: memref.load {{.*}} : memref<3xtensor<4xf32>>
tt.func @shifted(%p: !tt.ptr<f32>, %start: f32) -> tensor<4xf32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %c3 = arith.constant 3 : i32
  %c4 = arith.constant 4 : i32
  %zero = arith.constant 0.0 : f32
  %one = arith.constant 1.0 : f32
  %init = arith.constant dense<0.0> : tensor<4xf32>
  %lane = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %shifts = memref.alloc() : memref<3xf32>
  %rows = memref.alloc() : memref<3xtensor<4xf32>>
  %last = scf.for %i = %c0 to %c3 step %c1 iter_args(%prev = %start) -> (f32) : i32 {
    %slot = arith.index_castui %i : i32 to index
    %offset = arith.muli %i, %c4 : i32
    %ptr = tt.addptr %p, %offset : !tt.ptr<f32>, i32
    %tile = tt.splat %ptr : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %q = tt.addptr %tile, %lane : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %x = tt.load %q : tensor<4x!tt.ptr<f32>>
    %m = arith.addf %prev, %one : f32
    memref.store %m, %shifts[%slot] : memref<3xf32>
    %empty = arith.cmpf oeq, %m, %zero : f32
    %safe = arith.select %empty, %one, %m : f32
    %shift = tt.splat %safe : f32 -> tensor<4xf32>
    %diff = arith.subf %x, %shift : tensor<4xf32>
    memref.store %diff, %rows[%slot] : memref<3xtensor<4xf32>>
    scf.yield %m : f32
  }
  %out = scf.for %j = %c0 to %c3 step %c1 iter_args(%acc = %init) -> (tensor<4xf32>) : i32 {
    %r = arith.subi %c2, %j : i32
    %slot = arith.index_castui %r : i32 to index
    %wrong = arith.index_castui %j : i32 to index
    %current = memref.load %shifts[%slot] : memref<3xf32>
    %centered = memref.load %rows[%slot] : memref<3xtensor<4xf32>>
    %prior = tt.splat %current : f32 -> tensor<4xf32>
    %scale = arith.mulf %prior, %centered : tensor<4xf32>
    %next = arith.addf %acc, %scale : tensor<4xf32>
    scf.yield %next : tensor<4xf32>
  }
  memref.dealloc %rows : memref<3xtensor<4xf32>>
  memref.dealloc %shifts : memref<3xf32>
  tt.return %out : tensor<4xf32>
}
