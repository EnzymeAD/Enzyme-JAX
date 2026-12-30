// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=nested noalias-args=0,4" | FileCheck %s --implicit-check-not=memref
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=nested noalias-args=0" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=nested noalias-args=4" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/tt.load %%idxptr :/tt.load %%idxptr {isVolatile = true} :/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=nested noalias-args=0,4" | FileCheck %s --check-prefix=KEEP

// A nested gather may be replayed only if both the data and the
// indirection table are immutable. Preserve the trailing subtraction.
// CHECK-LABEL: tt.func @nested(
// CHECK: scf.for
// CHECK: arith.subi
// CHECK: scf.for
// CHECK: arith.subi
// CHECK: %[[IDX:.*]] = tt.load
// CHECK: %[[ADDR:.*]] = tt.addptr {{.*}}, %[[IDX]]
// CHECK: %[[VALUE:.*]] = tt.load %[[ADDR]]
// CHECK: %[[DIFF:.*]] = arith.subf {{.*}}, %[[VALUE]]
// CHECK: arith.addf {{.*}}, %[[DIFF]]
// KEEP-LABEL: tt.func @nested(
// KEEP: memref.alloc
// KEEP: memref.store
// KEEP: memref.load
// KEEP: memref.dealloc
tt.func @nested(%p: !tt.ptr<f32>, %stride: i32, %rows: i32, %cols: i32, %indices: !tt.ptr<i32>) -> tensor<4xf32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  %zero = arith.constant dense<0.0> : tensor<4xf32>
  %lane = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %m = arith.maxsi %rows, %c0 : i32
  %u = arith.maxsi %cols, %c0 : i32
  %n = arith.ceildivui %u, %c4 : i32
  %height = arith.index_castui %m : i32 to index
  %width = arith.index_castui %n : i32 to index
  %im = arith.subi %m, %c1 : i32
  %jn = arith.subi %n, %c1 : i32
  %tape = memref.alloc(%height, %width) : memref<?x?xtensor<4xf32>>
  scf.for %i = %c0 to %rows step %c1 : i32 {
    %row = arith.index_castui %i : i32 to index
    %buf = memref.subview %tape[%row, 0] [1, %width] [1, 1] : memref<?x?xtensor<4xf32>> to memref<?xtensor<4xf32>, strided<[1], offset: ?>>
    %off = arith.muli %i, %stride : i32
    %batch = tt.addptr %p, %off : !tt.ptr<f32>, i32
    scf.for %j = %c0 to %cols step %c4 : i32 {
      %step = arith.divui %j, %c4 : i32
      %col = arith.index_castui %step : i32 to index
      %base = tt.addptr %batch, %j : !tt.ptr<f32>, i32
      %splat = tt.splat %base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
      %ip = tt.addptr %indices, %j : !tt.ptr<i32>, i32
      %ix = tt.splat %ip : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
      %idxptr = tt.addptr %ix, %lane : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
      %idx = tt.load %idxptr : tensor<4x!tt.ptr<i32>>
      %ptr = tt.addptr %splat, %idx : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
      %v = tt.load %ptr : tensor<4x!tt.ptr<f32>>
      %diff = arith.subf %zero, %v : tensor<4xf32>
      memref.store %diff, %buf[%col] : memref<?xtensor<4xf32>, strided<[1], offset: ?>>
    }
  }
  %out = scf.for %ii = %c0 to %rows step %c1 iter_args(%acc = %zero) -> (tensor<4xf32>) : i32 {
    %r = arith.subi %im, %ii : i32
    %row = arith.index_castui %r : i32 to index
    %buf = memref.subview %tape[%row, 0] [1, %width] [1, 1] : memref<?x?xtensor<4xf32>> to memref<?xtensor<4xf32>, strided<[1], offset: ?>>
    %val = scf.for %jj = %c0 to %cols step %c4 iter_args(%z = %acc) -> (tensor<4xf32>) : i32 {
      %step = arith.divui %jj, %c4 : i32
      %s = arith.subi %jn, %step : i32
      %col = arith.index_castui %s : i32 to index
      %x = memref.load %buf[%col] : memref<?xtensor<4xf32>, strided<[1], offset: ?>>
      %next = arith.addf %z, %x : tensor<4xf32>
      scf.yield %next : tensor<4xf32>
    }
    scf.yield %val : tensor<4xf32>
  }
  memref.dealloc %tape : memref<?x?xtensor<4xf32>>
  tt.return %out : tensor<4xf32>
}
