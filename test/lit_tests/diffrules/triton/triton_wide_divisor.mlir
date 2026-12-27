// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=address gradient-args=0 gradient-grid=3,1,1 gradient-constants=1,13" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=address gradient-args=0 gradient-grid=3,1,1" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=address gradient-args=0 gradient-grid=3,1,1 gradient-constants=1,-1" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=address gradient-args=0 gradient-grid=3,1,1 gradient-constants=1,1073741825" | FileCheck %s --check-prefix=KEEP

// The product must fit in i32 before sign-extension. A runtime program id
// or a lane-varying divisor is not known just from the grid bounds.
// CHECK-LABEL: tt.func @address(
// CHECK-DAG: %[[S:.*]] = arith.constant 52 : i64
// CHECK-DAG: %[[D:.*]] = arith.constant dense<52> : tensor<8xi64>
// CHECK: arith.divui {{.*}}, %[[S]] : i64
// CHECK: arith.divsi {{.*}}, %[[D]] : tensor<8xi64>
// CHECK: arith.remui {{.*}}, %[[D]] : tensor<8xi64>
// CHECK: arith.muli {{.*}}, %[[D]] : tensor<8xi64>
// CHECK: %[[V:.*]] = tt.splat
// CHECK: arith.remsi {{.*}}, %[[V]] : tensor<8xi64>
// CHECK: %[[LANES:.*]] = arith.extsi
// CHECK: arith.divui {{.*}}, %[[LANES]] : tensor<8xi64>
// KEEP-LABEL: tt.func @address(
// KEEP: %[[S:.*]] = arith.extsi {{.*}} : i32 to i64
// KEEP: %[[D:.*]] = tt.splat %[[S]]
// KEEP: arith.divui {{.*}}, %[[S]] : i64
// KEEP: arith.divsi {{.*}}, %[[D]] : tensor<8xi64>
// KEEP: arith.remui {{.*}}, %[[D]] : tensor<8xi64>
tt.func @address(%dx: !tt.ptr<f32>, %n: i32, %x: i64, %tile: tensor<8xi64>) -> (i64, tensor<8xi64>, tensor<8xi64>, tensor<8xi64>, tensor<8xi64>) {
  %four = arith.constant 4 : i32
  %width = arith.muli %n, %four : i32
  %stride = arith.extsi %width : i32 to i64
  %block = tt.splat %stride : i64 -> tensor<8xi64>
  %row = arith.divui %x, %stride : i64
  %q = arith.divsi %tile, %block : tensor<8xi64>
  %r = arith.remui %tile, %block : tensor<8xi64>
  %start = arith.muli %q, %block : tensor<8xi64>
  %pid = tt.get_program_id x : i32
  %size = arith.addi %pid, %width : i32
  %large = arith.extsi %size : i32 to i64
  %v = tt.splat %large : i64 -> tensor<8xi64>
  %other = arith.remsi %tile, %v : tensor<8xi64>
  %range = tt.make_range {start = 1 : i32, end = 9 : i32} : tensor<8xi32>
  %lanes = arith.extsi %range : tensor<8xi32> to tensor<8xi64>
  %dynamic = arith.divui %tile, %lanes : tensor<8xi64>
  tt.return %row, %start, %r, %other, %dynamic : i64, tensor<8xi64>, tensor<8xi64>, tensor<8xi64>, tensor<8xi64>
}

// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=recurrence gradient-args=0 gradient-grid=3,1,1 gradient-constants=1,13" | FileCheck %s --check-prefix=LOOP
// LOOP-LABEL: tt.func @recurrence(
// LOOP: %[[EXT:.*]] = arith.extsi
// LOOP: scf.for
// LOOP: arith.remsi {{.*}}, %[[EXT]] : i64
// LOOP: arith.divsi {{.*}}, %arg1 : i32
tt.func @recurrence(%dx: !tt.ptr<f32>, %n: i32, %x: i64, %y: i32) -> (i64, i32) {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %d = arith.extsi %n : i32 to i64
  %res:2 = scf.for %i = %zero to %n step %one iter_args(%a = %x, %b = %y) -> (i64, i32) : i32 {
    %r = arith.remsi %a, %d : i64
    %q = arith.divsi %b, %n : i32
    scf.yield %r, %q : i64, i32
  }
  tt.return %res#0, %res#1 : i64, i32
}
