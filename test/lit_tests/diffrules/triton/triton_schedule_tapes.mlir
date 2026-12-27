// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=save noalias-args=0,1 gradient-args=2 gradient-grid=1,1,1 gradient-constants=3,13 schedule-loop-loads=2" | FileCheck %s
// RUN: sed 's/%%right\[/%%left[/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=save noalias-args=0,1 gradient-args=2 gradient-grid=1,1,1 gradient-constants=3,13 schedule-loop-loads=2" | FileCheck %s --check-prefix=SKIP
// RUN: sed 's/4x/8192x/g;s/constant 4/constant 8192/;s/end = 4/end = 8192/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=save noalias-args=0,1 gradient-args=2 gradient-grid=1,1,1 gradient-constants=3,13 schedule-loop-loads=2" | FileCheck %s --check-prefix=BIG

// Only the reverse sweep writes a global output. The forward sweep saves
// two independent tapes, both of which are read at the next sweep.
// CHECK-LABEL: tt.func @save(
// CHECK: scf.for
// CHECK-COUNT-4: tt.load
// CHECK: arith.mulf
// CHECK-COUNT-4: enzyme.store
// CHECK: scf.yield
// CHECK-NEXT: } {tt.num_stages = 1 : i32}
// CHECK: scf.for
// CHECK-COUNT-2: enzyme.store
// CHECK: scf.yield
// CHECK: scf.for
// CHECK-COUNT-4: enzyme.load
// CHECK: arith.mulf
// CHECK: tt.store
// CHECK: arith.mulf
// CHECK: tt.store
// CHECK: scf.yield
// CHECK-NEXT: } {tt.num_stages = 1 : i32}
// CHECK: scf.for
// CHECK-COUNT-2: enzyme.load
// CHECK: tt.store
// CHECK: tt.return

// Two accesses to one allocation must not be treated as independent.
// SKIP-LABEL: tt.func @save(
// SKIP-NOT: tt.num_stages
// SKIP: tt.return

// Do not hoist multiple iterations of large tape loads.
// BIG-LABEL: tt.func @save(
// BIG: tt.num_stages
// BIG: tt.num_stages
// BIG: enzyme.load
// BIG-NOT: tt.num_stages
// BIG: tt.return
tt.func @save(%x: !tt.ptr<f32>, %y: !tt.ptr<f32>, %z: !tt.ptr<f32>, %n: i32) {
  %zero = arith.constant dense<0.0> : tensor<4xf32>
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  %lane = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %a = tt.splat %x : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
  %b = tt.splat %y : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
  %c = tt.splat %z : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
  %size = arith.index_castui %n : i32 to index
  %left = memref.alloc(%size) : memref<?xtensor<4xf32>>
  %right = memref.alloc(%size) : memref<?xtensor<4xf32>>
  %h = scf.for %t = %c0 to %n step %c1 iter_args(%state = %zero) -> tensor<4xf32> : i32 {
    %base = arith.muli %t, %c4 : i32
    %offset = tt.splat %base : i32 -> tensor<4xi32>
    %i = arith.addi %offset, %lane : tensor<4xi32>
    %pa = tt.addptr %a, %i : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %pb = tt.addptr %b, %i : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %pc = tt.addptr %c, %i : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %index = arith.index_castui %t : i32 to index
    %scale = tt.load %pa : tensor<4x!tt.ptr<f32>>
    %scaled = arith.mulf %state, %scale : tensor<4xf32>
    enzyme.store %state, %left[%index] ([%size]) : memref<?xtensor<4xf32>>
    %value = tt.load %pb : tensor<4x!tt.ptr<f32>>
    %next = arith.addf %scaled, %value : tensor<4xf32>
    enzyme.store %scaled, %right[%index] ([%size]) : memref<?xtensor<4xf32>>
    scf.yield %next : tensor<4xf32>
  }
  %r = scf.for %t = %c0 to %n step %c1 iter_args(%state = %h) -> tensor<4xf32> : i32 {
    %base = arith.muli %t, %c4 : i32
    %offset = tt.splat %base : i32 -> tensor<4xi32>
    %i = arith.addi %offset, %lane : tensor<4xi32>
    %pa = tt.addptr %a, %i : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %pb = tt.addptr %b, %i : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %pc = tt.addptr %c, %i : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %index = arith.index_castui %t : i32 to index
    %scale = tt.load %pa : tensor<4x!tt.ptr<f32>>
    %prev = enzyme.load %left[%index] ([%size]) : memref<?xtensor<4xf32>>
    %scaled = arith.mulf %state, %scale : tensor<4xf32>
    %saved = enzyme.load %right[%index] ([%size]) : memref<?xtensor<4xf32>>
    %value = tt.load %pb : tensor<4x!tt.ptr<f32>>
    %diff = arith.subf %prev, %saved : tensor<4xf32>
    %inc = arith.addf %diff, %value : tensor<4xf32>
    %next = arith.addf %scaled, %inc : tensor<4xf32>
    tt.store %pc, %next : tensor<4x!tt.ptr<f32>>
    scf.yield %next : tensor<4xf32>
  }
  tt.return
}
