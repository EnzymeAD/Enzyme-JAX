// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=tiles gradient-args=0 gradient-grid=2,1,1 gradient-constants=1,128" | FileCheck %s --check-prefix=FULL
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=tiles gradient-args=0 gradient-grid=2,1,1 gradient-constants=1,127" | FileCheck %s --check-prefix=TAIL
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=tiles gradient-args=0 gradient-grid=2,1,1" | FileCheck %s --check-prefix=UNKNOWN

// A reverse sweep over 64-row tiles. The program start is in bounds
// even when the last tile is partial, but the last lane may be masked.
// FULL-LABEL: tt.func @tiles(
// FULL-DAG: arith.constant dense<true> : tensor<64xi1>
// FULL-DAG: arith.constant false
// FULL-NOT: arith.cmpi
// FULL: tt.return
// TAIL-LABEL: tt.func @tiles(
// TAIL: arith.constant false
// TAIL: arith.cmpi slt
// UNKNOWN-LABEL: tt.func @tiles(
// UNKNOWN: arith.cmpi sge
// UNKNOWN: arith.cmpi slt
tt.func @tiles(%base: !tt.ptr<f32>, %t: i32) -> (i1, tensor<64xi1>) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c64 = arith.constant 64 : i32
  %c63 = arith.constant 63 : i32
  %init = arith.constant dense<false> : tensor<64xi1>
  %p = tt.get_program_id x : i32
  %start = arith.muli %p, %c64 : i32
  %past = arith.cmpi sge, %start, %t : i32
  %round = arith.addi %t, %c63 : i32
  %n = arith.divsi %round, %c64 : i32
  %last = arith.subi %n, %c1 : i32
  %lane = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
  %limit = tt.splat %t : i32 -> tensor<64xi32>
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%mask = %init) -> tensor<64xi1> : i32 {
    %j = arith.subi %last, %i : i32
    %row = arith.muli %j, %c64 : i32
    %rows = tt.splat %row : i32 -> tensor<64xi32>
    %index = arith.addi %rows, %lane : tensor<64xi32>
    %valid = arith.cmpi slt, %index, %limit : tensor<64xi32>
    scf.yield %valid : tensor<64xi1>
  }
  tt.return %past, %r : i1, tensor<64xi1>
}
