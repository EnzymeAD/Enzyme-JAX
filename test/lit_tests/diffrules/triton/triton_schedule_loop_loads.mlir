// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=scan noalias-args=0,1 gradient-args=2 gradient-grid=1,1,1 gradient-constants=3,13 schedule-loop-loads=5" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=scan noalias-args=0,1 gradient-args=2 gradient-grid=1,1,1 gradient-constants=3,13 schedule-loop-loads=1" | FileCheck %s --check-prefix=SKIP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=scan noalias-args=0,1 gradient-args=2 gradient-grid=1,1,1 gradient-constants=3,13" | FileCheck %s --check-prefix=SKIP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=scan noalias-args=0 gradient-args=2 gradient-grid=1,1,1 gradient-constants=3,13 schedule-loop-loads=5" | FileCheck %s --check-prefix=SKIP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=scan noalias-args=0,1 gradient-args=2 gradient-grid=2,1,1 gradient-constants=3,13 schedule-loop-loads=5" | FileCheck %s --check-prefix=SKIP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=scan noalias-args=0,1 gradient-args=2 gradient-grid=1,1,1 gradient-constants=3,4 schedule-loop-loads=5" | FileCheck %s --check-prefix=SKIP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=unsafe noalias-args=0,1 gradient-args=2 gradient-grid=1,1,1 gradient-constants=3,13 schedule-loop-loads=5" | FileCheck %s --check-prefix=UNSAFE

// Two groups of five and three remaining steps. Both vector loads for each step
// must precede the first update, which consumes the original state.
// CHECK-LABEL: tt.func @scan(
// CHECK: %[[MAIN:.*]] = scf.for {{.*}}iter_args(%[[STATE:[^ ]+]] =
// CHECK-COUNT-10: tt.load
// CHECK: arith.mulf %[[STATE]],
// CHECK: scf.yield
// CHECK-NEXT: } {tt.num_stages = 1 : i32}
// CHECK: scf.for {{.*}}iter_args(%{{[^ ]+}} = %[[MAIN]])
// CHECK: tt.load
// CHECK: arith.mulf
// CHECK: tt.load
// CHECK: tt.store
// CHECK: scf.yield

// Default-off, one stage, missing disjointness, overlapping programs and short loops.
// SKIP-LABEL: tt.func @scan(
// SKIP: scf.for
// SKIP: tt.load
// SKIP-NOT: tt.load
// SKIP: arith.mulf
// SKIP: tt.load
// SKIP: scf.yield
// SKIP-NOT: scf.for
// SKIP: tt.return
tt.func @scan(%x: !tt.ptr<f32>, %y: !tt.ptr<f32>, %z: !tt.ptr<f32>, %n: i32) {
  %zero = arith.constant dense<0.0> : tensor<4xf32>
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  %lane = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %a = tt.splat %x : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
  %b = tt.splat %y : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
  %c = tt.splat %z : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
  %h = scf.for %t = %c0 to %n step %c1 iter_args(%state = %zero) -> tensor<4xf32> : i32 {
    %base = arith.muli %t, %c4 : i32
    %offset = tt.splat %base : i32 -> tensor<4xi32>
    %i = arith.addi %offset, %lane : tensor<4xi32>
    %pa = tt.addptr %a, %i : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %pb = tt.addptr %b, %i : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %pc = tt.addptr %c, %i : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %scale = tt.load %pa : tensor<4x!tt.ptr<f32>>
    %scaled = arith.mulf %state, %scale : tensor<4xf32>
    %value = tt.load %pb : tensor<4x!tt.ptr<f32>>
    %next = arith.addf %scaled, %value : tensor<4xf32>
    tt.store %pc, %next : tensor<4x!tt.ptr<f32>>
    scf.yield %next : tensor<4xf32>
  }
  tt.return
}

// Each loop would otherwise qualify. The first load depends on the state
// through its mask. The second loop reads the previous iteration's write.
// The last loop contains a barrier unrelated to a seed clear.
// UNSAFE-LABEL: tt.func @unsafe(
// UNSAFE: scf.for
// UNSAFE-COUNT-2: tt.load
// UNSAFE-NOT: tt.load
// UNSAFE: scf.yield
// UNSAFE: scf.for
// UNSAFE-COUNT-2: tt.load
// UNSAFE-NOT: tt.load
// UNSAFE: scf.yield
// UNSAFE: scf.for
// UNSAFE: tt.load
// UNSAFE-NEXT: gpu.barrier
// UNSAFE-NEXT: tt.load
// UNSAFE: scf.yield
// UNSAFE-NOT: scf.for
// UNSAFE: tt.return
tt.func @unsafe(%x: !tt.ptr<f32>, %y: !tt.ptr<f32>, %z: !tt.ptr<f32>, %n: i32) {
  %zero = arith.constant dense<0.0> : tensor<4xf32>
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  %lane = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %a = tt.splat %x : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
  %b = tt.splat %y : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
  %c = tt.splat %z : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
  %h = scf.for %t = %c0 to %n step %c1 iter_args(%state = %zero) -> tensor<4xf32> : i32 {
    %base = arith.muli %t, %c4 : i32
    %offset = tt.splat %base : i32 -> tensor<4xi32>
    %i = arith.addi %offset, %lane : tensor<4xi32>
    %pa = tt.addptr %a, %i : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %pb = tt.addptr %b, %i : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %pc = tt.addptr %c, %i : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %mask = arith.cmpf oge, %state, %zero : tensor<4xf32>
    %scale = tt.load %pa, %mask, %zero : tensor<4x!tt.ptr<f32>>
    %value = tt.load %pb : tensor<4x!tt.ptr<f32>>
    %scaled = arith.mulf %state, %scale : tensor<4xf32>
    %next = arith.addf %scaled, %value : tensor<4xf32>
    tt.store %pc, %next : tensor<4x!tt.ptr<f32>>
    scf.yield %next : tensor<4xf32>
  }
  %j = scf.for %t = %c0 to %n step %c1 iter_args(%state = %h) -> tensor<4xf32> : i32 {
    %base = arith.muli %t, %c4 : i32
    %offset = tt.splat %base : i32 -> tensor<4xi32>
    %i = arith.addi %offset, %lane : tensor<4xi32>
    %pa = tt.addptr %a, %i : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %pc = tt.addptr %c, %i : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %four = arith.constant dense<4> : tensor<4xi32>
    %next_ptr = tt.addptr %pc, %four : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %scale = tt.load %pa : tensor<4x!tt.ptr<f32>>
    %value = tt.load %pc : tensor<4x!tt.ptr<f32>>
    %scaled = arith.mulf %state, %scale : tensor<4xf32>
    %next = arith.addf %scaled, %value : tensor<4xf32>
    tt.store %next_ptr, %next : tensor<4x!tt.ptr<f32>>
    scf.yield %next : tensor<4xf32>
  }
  %k = scf.for %t = %c0 to %n step %c1 iter_args(%state = %j) -> tensor<4xf32> : i32 {
    %base = arith.muli %t, %c4 : i32
    %offset = tt.splat %base : i32 -> tensor<4xi32>
    %i = arith.addi %offset, %lane : tensor<4xi32>
    %pa = tt.addptr %a, %i : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %pb = tt.addptr %b, %i : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %pc = tt.addptr %c, %i : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %scale = tt.load %pa : tensor<4x!tt.ptr<f32>>
    gpu.barrier
    %value = tt.load %pb : tensor<4x!tt.ptr<f32>>
    %scaled = arith.mulf %state, %scale : tensor<4xf32>
    %next = arith.addf %scaled, %value : tensor<4xf32>
    tt.store %pc, %next : tensor<4x!tt.ptr<f32>>
    scf.yield %next : tensor<4xf32>
  }
  tt.return
}
