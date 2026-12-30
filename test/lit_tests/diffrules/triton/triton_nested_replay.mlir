// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=nested noalias-args=0" | FileCheck %s --implicit-check-not=memref
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=nested" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/arith.index_castui %%r :/arith.index_castui %%ii :/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=nested noalias-args=0" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/arith.index_castui %%s :/arith.index_castui %%step :/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=nested noalias-args=0" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/tt.load %%ptr :/tt.load %%ptr {isVolatile = true} :/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=nested noalias-args=0" | FileCheck %s --check-prefix=KEEP

// The outer loop chooses a batch, the inner loop visits a tile at a
// time. Reconstruct both coordinates and keep the original load shape.
// CHECK-LABEL: tt.func @nested(
// CHECK: scf.for %[[I:[a-z0-9]+]] =
// CHECK: %[[ROW:.*]] = arith.subi {{.*}}, %[[I]]
// CHECK: scf.for %[[J:[a-z0-9]+]] =
// CHECK: %[[STEP:.*]] = arith.divui %[[J]],
// CHECK: %[[COL:.*]] = arith.subi {{.*}}, %[[STEP]]
// CHECK-DAG: %[[BASE:.*]] = arith.muli %[[ROW]],
// CHECK-DAG: %[[BATCH:.*]] = tt.addptr %arg0, %[[BASE]]
// CHECK-DAG: %[[IV:.*]] = arith.muli %[[COL]],
// CHECK: tt.addptr %[[BATCH]], %[[IV]]
// CHECK: tt.load
// CHECK: arith.addf
// KEEP-LABEL: tt.func @nested(
// KEEP: memref.alloc()
// KEEP: memref.store
// KEEP: memref.load
// KEEP: memref.dealloc
tt.func @nested(%p: !tt.ptr<f32>, %stride: i32) -> tensor<4xf32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %c3 = arith.constant 3 : i32
  %c4 = arith.constant 4 : i32
  %c8 = arith.constant 8 : i32
  %zero = arith.constant dense<0.0> : tensor<4xf32>
  %lane = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %tape = memref.alloc() : memref<3x2xtensor<4xf32>>
  scf.for %i = %c0 to %c3 step %c1 : i32 {
    %row = arith.index_castui %i : i32 to index
    %buf = memref.subview %tape[%row, 0] [1, 2] [1, 1] : memref<3x2xtensor<4xf32>> to memref<2xtensor<4xf32>, strided<[1], offset: ?>>
    %off = arith.muli %i, %stride : i32
    %batch = tt.addptr %p, %off : !tt.ptr<f32>, i32
    scf.for %j = %c0 to %c8 step %c4 : i32 {
      %step = arith.divui %j, %c4 : i32
      %col = arith.index_castui %step : i32 to index
      %base = tt.addptr %batch, %j : !tt.ptr<f32>, i32
      %splat = tt.splat %base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
      %ptr = tt.addptr %splat, %lane : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
      %v = tt.load %ptr : tensor<4x!tt.ptr<f32>>
      memref.store %v, %buf[%col] : memref<2xtensor<4xf32>, strided<[1], offset: ?>>
    }
  }
  %out = scf.for %ii = %c0 to %c3 step %c1 iter_args(%acc = %zero) -> (tensor<4xf32>) : i32 {
    %r = arith.subi %c2, %ii : i32
    %row = arith.index_castui %r : i32 to index
    %buf = memref.subview %tape[%row, 0] [1, 2] [1, 1] : memref<3x2xtensor<4xf32>> to memref<2xtensor<4xf32>, strided<[1], offset: ?>>
    %val = scf.for %jj = %c0 to %c8 step %c4 iter_args(%z = %acc) -> (tensor<4xf32>) : i32 {
      %step = arith.divui %jj, %c4 : i32
      %s = arith.subi %c1, %step : i32
      %col = arith.index_castui %s : i32 to index
      %x = memref.load %buf[%col] : memref<2xtensor<4xf32>, strided<[1], offset: ?>>
      %next = arith.addf %z, %x : tensor<4xf32>
      scf.yield %next : tensor<4xf32>
    }
    scf.yield %val : tensor<4xf32>
  }
  memref.dealloc %tape : memref<3x2xtensor<4xf32>>
  tt.return %out : tensor<4xf32>
}
