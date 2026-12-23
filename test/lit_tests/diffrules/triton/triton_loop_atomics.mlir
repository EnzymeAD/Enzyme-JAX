// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=conflicts gradient-args=0,1,2 gradient-grid=1,1,1 zeroed-args=0,1,2" | FileCheck %s --check-prefix=RACE

// Repeating an address, revisiting the second site on the next iteration,
// or having an unknown trip count prevents the rewrite.
// RACE-LABEL: tt.func @conflicts(
// RACE-COUNT-4: tt.atomic_rmw
// RACE-NOT: tt.store
// RACE: tt.return
tt.func @conflicts(%p: !tt.ptr<bf16>, %q: !tt.ptr<bf16>, %r: !tt.ptr<bf16>, %n: i32, %v: tensor<4xbf16>) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %c4 = arith.constant 4 : i32
  %lane = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %a = tt.splat %p : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
  %b = tt.splat %q : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
  %c = tt.splat %r : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
  scf.for %i = %c0 to %c2 step %c1 : i32 {
    %x = tt.addptr %a, %lane : tensor<4x!tt.ptr<bf16>>, tensor<4xi32>
    %start = arith.muli %i, %c4 : i32
    %next = arith.addi %start, %c4 : i32
    %j = tt.splat %start : i32 -> tensor<4xi32>
    %k = tt.splat %next : i32 -> tensor<4xi32>
    %v0 = arith.addi %j, %lane : tensor<4xi32>
    %v1 = arith.addi %k, %lane : tensor<4xi32>
    %y = tt.addptr %b, %v0 : tensor<4x!tt.ptr<bf16>>, tensor<4xi32>
    %z = tt.addptr %b, %v1 : tensor<4x!tt.ptr<bf16>>, tensor<4xi32>
    %ap = tt.atomic_rmw fadd, relaxed, gpu, %x, %v : (tensor<4x!tt.ptr<bf16>>, tensor<4xbf16>) -> tensor<4xbf16>
    %aq = tt.atomic_rmw fadd, relaxed, gpu, %y, %v : (tensor<4x!tt.ptr<bf16>>, tensor<4xbf16>) -> tensor<4xbf16>
    %ar = tt.atomic_rmw fadd, relaxed, gpu, %z, %v : (tensor<4x!tt.ptr<bf16>>, tensor<4xbf16>) -> tensor<4xbf16>
  }
  scf.for %i = %c0 to %n step %c1 : i32 {
    %start = arith.muli %i, %c4 : i32
    %j = tt.splat %start : i32 -> tensor<4xi32>
    %v0 = arith.addi %j, %lane : tensor<4xi32>
    %w = tt.addptr %c, %v0 : tensor<4x!tt.ptr<bf16>>, tensor<4xi32>
    %as = tt.atomic_rmw fadd, relaxed, gpu, %w, %v : (tensor<4x!tt.ptr<bf16>>, tensor<4xbf16>) -> tensor<4xbf16>
  }
  tt.return
}
