// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=tiles gradient-args=0 gradient-grid=4,1,1 gradient-constants=1,2,2,14,3,4 zeroed-args=0" | FileCheck %s --check-prefix=STORE
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=tiles gradient-args=0 gradient-grid=4,1,1 gradient-constants=1,2,2,14,3,4 cuda-atomic-add=true" | FileCheck %s --check-prefix=ADD
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=tiles gradient-args=0 gradient-grid=4,1,1 gradient-constants=1,2,2,14,3,3 zeroed-args=0" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=tiles gradient-args=0 gradient-grid=4,1,1 gradient-constants=1,2,2,14 zeroed-args=0" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=tiles gradient-args=0 gradient-grid=4,2,1 gradient-constants=1,2,2,14,3,4 zeroed-args=0" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=conflicts gradient-args=0,1,2 gradient-grid=1,1,1 zeroed-args=0,1,2" | FileCheck %s --check-prefix=RACE
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=guarded gradient-args=0 gradient-grid=4,1,1 zeroed-args=0" | FileCheck %s --check-prefix=GUARD
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=guarded gradient-args=0 gradient-grid=4,2,1 zeroed-args=0" | FileCheck %s --check-prefix=SHARED

// RUN: not enzymexlamlir-opt %s --enzyme-triton-opt="function=tiles gradient-args=0 gradient-grid=4,1,1 gradient-constants=1" 2>&1 | FileCheck %s --check-prefix=ODD
// RUN: not enzymexlamlir-opt %s --enzyme-triton-opt="function=tiles gradient-args=0 gradient-grid=4,1,1 gradient-constants=1,2,1,4" 2>&1 | FileCheck %s --check-prefix=DUP
// ODD: gradient-constants requires index/value pairs
// DUP: expected a unique i32 gradient constant at index 1

// A skipped row is disjoint from every other row, but its gradient
// still needs initialization. Two Y programs can share the same row.
// GUARD-LABEL: tt.func @guarded(
// GUARD-NOT: enzyme.written_elements
// GUARD: scf.if
// GUARD: scf.for
// GUARD-NOT: tt.atomic_rmw
// GUARD: tt.store
// GUARD: tt.return
// SHARED-LABEL: tt.func @guarded(
// SHARED: tt.atomic_rmw
// SHARED-NOT: tt.store
// SHARED: tt.return
tt.func @guarded(%p: !tt.ptr<bf16>, %take: i1, %v: tensor<4xbf16>) {
  %c0 = arith.constant 0 : i32
  %c4 = arith.constant 4 : i32
  %c8 = arith.constant 8 : i32
  %pid = tt.get_program_id x : i32
  scf.if %take {
    %row = arith.muli %pid, %c8 : i32
    scf.for %i = %c0 to %c8 step %c4 : i32 {
      %start = arith.addi %row, %i : i32
      %base = tt.addptr %p, %start : !tt.ptr<bf16>, i32
      %ptr = tt.splat %base : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
      %lane = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
      %tile = tt.addptr %ptr, %lane : tensor<4x!tt.ptr<bf16>>, tensor<4xi32>
      %a = tt.atomic_rmw fadd, relaxed, gpu, %tile, %v : (tensor<4x!tt.ptr<bf16>>, tensor<4xbf16>) -> tensor<4xbf16>
    }
  }
  tt.return
}

// Two halves of an 8x8 tile, each visited in two reverse iterations.
// Only the second half of the last chunk needs a mask (14 rows).
// A gap of three would overlap a row.
// STORE-LABEL: tt.func @tiles(
// STORE: scf.for
// STORE-NOT: tt.load
// STORE-NOT: tt.atomic_rmw
// STORE: tt.store %{{[0-9]+}}, %{{[0-9]+}} :
// STORE: tt.store %{{[0-9]+}}, %{{[0-9]+}}, %{{[0-9]+}} :
// STORE-NOT: tt.atomic_rmw
// STORE: tt.return
// ADD-LABEL: tt.func @tiles(
// ADD: tt.load %[[FIRST:[0-9]+]] :
// ADD: tt.elementwise_inline_asm
// ADD-SAME: add.rn.f16
// ADD: tt.store %[[FIRST]], %{{[0-9]+}} :
// ADD: tt.load %[[PTR:[0-9]+]], %[[MASK:[0-9]+]],
// ADD: tt.store %[[PTR]], %{{[0-9]+}}, %[[MASK]]
// ADD: tt.return
// KEEP-LABEL: tt.func @tiles(
// KEEP-COUNT-2: tt.atomic_rmw
// KEEP-NOT: tt.store
// KEEP: tt.return
tt.func @tiles(%p: !tt.ptr<f16>, %batch: i32, %length: i32, %gap: i32, %grad: tensor<4x4xf16>) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %c4 = arith.constant 4 : i32
  %c8 = arith.constant 8 : i32
  %stride = arith.constant dense<8> : tensor<4x1xi32>
  ttg.barrier all
  %pid = tt.get_program_id x : i32
  %b = arith.remsi %pid, %batch : i32
  %chunk = arith.divsi %pid, %batch : i32
  %batchstart = arith.muli %b, %length : i32
  %first = arith.muli %batchstart, %c8 : i32
  %ptr = tt.addptr %p, %first : !tt.ptr<f16>, i32
  %t = arith.muli %chunk, %c8 : i32
  %s = arith.addi %t, %gap : i32
  %lane = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %row = tt.expand_dims %lane {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
  %lo = tt.splat %t : i32 -> tensor<4x1xi32>
  %hi = tt.splat %s : i32 -> tensor<4x1xi32>
  %rows0 = arith.addi %lo, %row : tensor<4x1xi32>
  %rows1 = arith.addi %hi, %row : tensor<4x1xi32>
  %limit = tt.splat %length : i32 -> tensor<4x1xi32>
  %valid0 = arith.cmpi slt, %rows0, %limit : tensor<4x1xi32>
  %valid1 = arith.cmpi slt, %rows1, %limit : tensor<4x1xi32>
  %mask0 = tt.broadcast %valid0 : tensor<4x1xi1> -> tensor<4x4xi1>
  %mask1 = tt.broadcast %valid1 : tensor<4x1xi1> -> tensor<4x4xi1>
  %off0 = arith.muli %rows0, %stride : tensor<4x1xi32>
  %off1 = arith.muli %rows1, %stride : tensor<4x1xi32>
  %base = tt.splat %ptr : !tt.ptr<f16> -> tensor<4x1x!tt.ptr<f16>>
  %p0 = tt.addptr %base, %off0 : tensor<4x1x!tt.ptr<f16>>, tensor<4x1xi32>
  %p1 = tt.addptr %base, %off1 : tensor<4x1x!tt.ptr<f16>>, tensor<4x1xi32>
  %a = tt.broadcast %p0 : tensor<4x1x!tt.ptr<f16>> -> tensor<4x4x!tt.ptr<f16>>
  %b0 = tt.broadcast %p1 : tensor<4x1x!tt.ptr<f16>> -> tensor<4x4x!tt.ptr<f16>>
  scf.for %i = %c0 to %c2 step %c1 : i32 {
    %j = arith.subi %c1, %i : i32
    %start = arith.muli %j, %c4 : i32
    %v = tt.splat %start : i32 -> tensor<4xi32>
    %col = arith.addi %v, %lane : tensor<4xi32>
    %c = tt.expand_dims %col {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %cs = tt.broadcast %c : tensor<1x4xi32> -> tensor<4x4xi32>
    %x = tt.addptr %a, %cs : tensor<4x4x!tt.ptr<f16>>, tensor<4x4xi32>
    %y = tt.addptr %b0, %cs : tensor<4x4x!tt.ptr<f16>>, tensor<4x4xi32>
    %r = tt.atomic_rmw fadd, relaxed, gpu, %x, %grad, %mask0 : (tensor<4x4x!tt.ptr<f16>>, tensor<4x4xf16>, tensor<4x4xi1>) -> tensor<4x4xf16>
    %q = tt.atomic_rmw fadd, relaxed, gpu, %y, %grad, %mask1 : (tensor<4x4x!tt.ptr<f16>>, tensor<4x4xf16>, tensor<4x4xi1>) -> tensor<4x4xf16>
  }
  tt.return
}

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

// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=scan gradient-args=0 gradient-grid=1,1,1 gradient-constants=1,15 zeroed-args=0" | FileCheck %s --check-prefix=BOUND
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=scan gradient-args=0 gradient-grid=1,1,1 zeroed-args=0" | FileCheck %s --check-prefix=UNKNOWN
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=scan gradient-args=0 gradient-grid=2,1,1 gradient-constants=1,15 zeroed-args=0" | FileCheck %s --check-prefix=UNKNOWN
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=scan gradient-args=0 gradient-grid=1,1,1 gradient-constants=1,2147483647 zeroed-args=0" | FileCheck %s --check-prefix=UNKNOWN
// A reverse scan covers a partial final tile. The launch supplies T, and
// the loop visits min(ceil(T / 4), 8) tiles in descending address order.
// BOUND-LABEL: tt.func @scan(
// BOUND-SAME: %arg0: !tt.ptr<bf16> {enzyme.written_elements = 15 : i64}
// BOUND: scf.for
// BOUND-NOT: tt.atomic_rmw
// BOUND: tt.store
// UNKNOWN-LABEL: tt.func @scan(
// UNKNOWN-NOT: enzyme.written_elements
// UNKNOWN: tt.atomic_rmw
tt.func @scan(%p: !tt.ptr<bf16>, %t: i32, %grad: tensor<4xbf16>) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c3 = arith.constant 3 : i32
  %c4 = arith.constant 4 : i32
  %c8 = arith.constant 8 : i32
  %rounded = arith.addi %t, %c3 : i32
  %nt = arith.divsi %rounded, %c4 : i32
  %end = arith.minsi %nt, %c8 : i32
  %last = arith.subi %end, %c1 : i32
  %lane = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %base = tt.splat %p : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
  %len = tt.splat %t : i32 -> tensor<4xi32>
  scf.for %i = %c0 to %end step %c1 : i32 {
    %j = arith.subi %last, %i : i32
    %off = arith.muli %j, %c4 : i32
    %x = tt.splat %off : i32 -> tensor<4xi32>
    %position = arith.addi %x, %lane : tensor<4xi32>
    %mask = arith.cmpi slt, %position, %len : tensor<4xi32>
    %ptr = tt.addptr %base, %position : tensor<4x!tt.ptr<bf16>>, tensor<4xi32>
    %a = tt.atomic_rmw fadd, relaxed, gpu, %ptr, %grad, %mask : (tensor<4x!tt.ptr<bf16>>, tensor<4xbf16>, tensor<4xi1>) -> tensor<4xbf16>
  }
  tt.return
}
