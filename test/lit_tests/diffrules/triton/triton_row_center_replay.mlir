// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=centering noalias-args=0" | FileCheck %s --implicit-check-not=memref
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=centering" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/tt.load %%row :/tt.load %%row {isVolatile = true} :/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=centering noalias-args=0" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/arith.subf %%v, %%center/arith.subf %%v, %%v/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=centering noalias-args=0" | FileCheck %s --check-prefix=KEEP

// The loop-invariant vector holds one shift per independent reduction.
// Replay the original conversion and subtraction in the reverse sweep.
// CHECK-LABEL: tt.func @centering(
// CHECK: scf.for
// CHECK: %[[I:.*]] = arith.subi
// CHECK: %[[BASE:.*]] = arith.muli %[[I]],
// CHECK: %[[P:.*]] = tt.addptr %arg0, %[[BASE]]
// CHECK: %[[T:.*]] = tt.splat %[[P]]
// CHECK: %[[ROW:.*]] = tt.addptr %[[T]],
// CHECK: %[[W:.*]] = tt.load %[[ROW]]
// CHECK: %[[V:.*]] = arith.extf %[[W]]
// CHECK: %[[C:.*]] = arith.subf %[[V]], %arg1
// CHECK: arith.addf {{.*}}, %[[C]]
// KEEP-LABEL: tt.func @centering(
// KEEP: memref.alloc
// KEEP: memref.store
// KEEP: memref.load
tt.func @centering(%w: !tt.ptr<f16>, %center: tensor<4xf32>) -> tensor<4xf32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %c3 = arith.constant 3 : i32
  %c4 = arith.constant 4 : i32
  %zero = arith.constant dense<0.0> : tensor<4xf32>
  %lane = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %tape = memref.alloc() : memref<3xtensor<4xf32>>
  scf.for %i = %c0 to %c3 step %c1 : i32 {
    %idx = arith.index_castui %i : i32 to index
    %base = arith.muli %i, %c4 : i32
    %p = tt.addptr %w, %base : !tt.ptr<f16>, i32
    %t = tt.splat %p : !tt.ptr<f16> -> tensor<4x!tt.ptr<f16>>
    %row = tt.addptr %t, %lane : tensor<4x!tt.ptr<f16>>, tensor<4xi32>
    %x = tt.load %row : tensor<4x!tt.ptr<f16>>
    %v = arith.extf %x : tensor<4xf16> to tensor<4xf32>
    %delta = arith.subf %v, %center : tensor<4xf32>
    memref.store %delta, %tape[%idx] : memref<3xtensor<4xf32>>
  }
  %out = scf.for %j = %c0 to %c3 step %c1 iter_args(%s = %zero) -> (tensor<4xf32>) : i32 {
    %i = arith.subi %c2, %j : i32
    %idx = arith.index_castui %i : i32 to index
    %delta = memref.load %tape[%idx] : memref<3xtensor<4xf32>>
    %sum = arith.addf %s, %delta : tensor<4xf32>
    scf.yield %sum : tensor<4xf32>
  }
  memref.dealloc %tape : memref<3xtensor<4xf32>>
  tt.return %out : tensor<4xf32>
}
