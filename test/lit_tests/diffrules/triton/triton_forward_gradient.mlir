// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=pullback gradient-args=0,1 gradient-grid=1,1,1 gradient-constants=2,8,3,4,4,4" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=pullback gradient-args=0,1 gradient-grid=1,1,1 gradient-constants=2,8,3,0,4,4" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=pullback gradient-args=0,1 gradient-grid=1,1,1 gradient-constants=2,8,3,4,4,0" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=pullback gradient-args=0 gradient-grid=1,1,1 gradient-constants=2,8,3,4,4,4" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=carried gradient-args=0,1 gradient-grid=1,1,1" | FileCheck %s --check-prefix=CARRY

// A combined recurrent pullback. Only dQ depends on the saved matrix.
// Reversing the order of overlapping stores would change the last writer.
// Replaying an overlapping seed would miss the reverse sweep's first clear.
tt.func @pullback(%dq: !tt.ptr<f32>, %do: !tt.ptr<f32>, %t: i32,
                  %dqStep: i32, %doStep: i32, %init: tensor<4x4xf32>,
                  %delta: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %zero = arith.constant dense<0.0> : tensor<4xf32>
  %lane = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %count = arith.maxsi %t, %c0 : i32
  %size = arith.index_castui %count : i32 to index
  %tape = memref.alloc(%size) : memref<?xtensor<4x4xf32>>
  %h = scf.for %i = %c0 to %t step %c1 iter_args(%s = %init) -> (tensor<4x4xf32>) : i32 {
    %idx = arith.index_castui %i : i32 to index
    %next = arith.addf %s, %delta : tensor<4x4xf32>
    enzyme.store %next, %tape[%idx] ([%size]) : memref<?xtensor<4x4xf32>>
    scf.yield %next : tensor<4x4xf32>
  }
  %dh = scf.for %j = %c0 to %t step %c1 iter_args(%adj = %init) -> (tensor<4x4xf32>) : i32 {
    %last = arith.subi %count, %c1 : i32
    %rev = arith.subi %last, %j : i32
    %idx = arith.index_castui %rev : i32 to index
    %saved = enzyme.load %tape[%idx] ([%size]) : memref<?xtensor<4x4xf32>>
    %inOff = arith.muli %rev, %doStep : i32
    %in = tt.addptr %do, %inOff : !tt.ptr<f32>, i32
    %inBase = tt.splat %in : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %p = tt.addptr %inBase, %lane : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %dy = tt.load %p : tensor<4x!tt.ptr<f32>>
    gpu.barrier
    tt.store %p, %zero : tensor<4x!tt.ptr<f32>>
    %row = tt.expand_dims %dy {axis = 0 : i32} : tensor<4xf32> -> tensor<1x4xf32>
    %seed = tt.broadcast %row : tensor<1x4xf32> -> tensor<4x4xf32>
    %product = arith.mulf %saved, %seed : tensor<4x4xf32>
    %sum = "tt.reduce"(%product) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %ab = arith.addf %a, %b : f32
      tt.reduce.return %ab : f32
    }) : (tensor<4x4xf32>) -> tensor<4xf32>
    %outOff = arith.muli %rev, %dqStep : i32
    %out = tt.addptr %dq, %outOff : !tt.ptr<f32>, i32
    %outBase = tt.splat %out : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %q = tt.addptr %outBase, %lane : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.store %q, %sum : tensor<4x!tt.ptr<f32>>
    %next = arith.addf %adj, %seed : tensor<4x4xf32>
    scf.yield %next : tensor<4x4xf32>
  }
  memref.dealloc %tape : memref<?xtensor<4x4xf32>>
  tt.return %dh : tensor<4x4xf32>
}

// CHECK-LABEL: tt.func @pullback(
// CHECK-NOT: memref.alloc
// CHECK: scf.for %[[IV:.*]] = {{.*}} iter_args
// CHECK: %[[H:.*]] = arith.addf
// CHECK-DAG: arith.muli %[[IV]], %arg3
// CHECK-DAG: arith.muli %[[IV]], %arg4
// CHECK: tt.load
// CHECK: arith.mulf %[[H]],
// CHECK: %[[DQ:.*]] = "tt.reduce"
// CHECK: tt.store {{.*}}, %[[DQ]]
// CHECK: scf.yield %[[H]]
// CHECK: gpu.barrier
// CHECK: scf.for
// CHECK: %[[DY:.*]] = tt.load %[[P:[a-zA-Z0-9_]+]]
// CHECK: gpu.barrier
// CHECK: tt.store %[[P]],
// CHECK: tt.expand_dims %[[DY]]
// CHECK-NOT: tt.store
// CHECK: scf.yield
// CHECK: tt.return

// KEEP-LABEL: tt.func @pullback(
// KEEP: memref.alloc
// KEEP: scf.for
// KEEP: enzyme.store
// KEEP: scf.for
// KEEP: enzyme.load
// KEEP: tt.store
// KEEP: "tt.reduce"
// KEEP: tt.store

// A reduction that also needs the carried adjoint must stay in reverse.
// CARRY-LABEL: tt.func @carried(
// CARRY: memref.store
// CARRY: scf.for
// CARRY: memref.load
// CARRY: "tt.reduce"
// CARRY: tt.store
tt.func @carried(%dq: !tt.ptr<f32>, %do: !tt.ptr<f32>,
                 %init: tensor<2x2xf32>, %delta: tensor<2x2xf32>) -> tensor<2x2xf32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %lane = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
  %tape = memref.alloc() : memref<2xtensor<2x2xf32>>
  %h = scf.for %i = %c0 to %c2 step %c1 iter_args(%s = %init) -> (tensor<2x2xf32>) : i32 {
    %idx = arith.index_castui %i : i32 to index
    %next = arith.addf %s, %delta : tensor<2x2xf32>
    memref.store %next, %tape[%idx] : memref<2xtensor<2x2xf32>>
    scf.yield %next : tensor<2x2xf32>
  }
  %dh = scf.for %j = %c0 to %c2 step %c1 iter_args(%adj = %init) -> (tensor<2x2xf32>) : i32 {
    %rev = arith.subi %c1, %j : i32
    %idx = arith.index_castui %rev : i32 to index
    %saved = memref.load %tape[%idx] : memref<2xtensor<2x2xf32>>
    %dy = tt.load %do : !tt.ptr<f32>
    %seed = tt.splat %dy : f32 -> tensor<2x2xf32>
    %next = arith.addf %adj, %seed : tensor<2x2xf32>
    %product = arith.mulf %saved, %next : tensor<2x2xf32>
    %sum = "tt.reduce"(%product) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %ab = arith.addf %a, %b : f32
      tt.reduce.return %ab : f32
    }) : (tensor<2x2xf32>) -> tensor<2xf32>
    %off = arith.muli %rev, %c2 : i32
    %out = tt.addptr %dq, %off : !tt.ptr<f32>, i32
    %base = tt.splat %out : !tt.ptr<f32> -> tensor<2x!tt.ptr<f32>>
    %q = tt.addptr %base, %lane : tensor<2x!tt.ptr<f32>>, tensor<2xi32>
    tt.store %q, %sum : tensor<2x!tt.ptr<f32>>
    scf.yield %next : tensor<2x2xf32>
  }
  memref.dealloc %tape : memref<2xtensor<2x2xf32>>
  tt.return %dh : tensor<2x2xf32>
}
