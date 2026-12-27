// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=guarded gradient-args=0 gradient-grid=2,1,1 gradient-constants=1,16 zeroed-args=0" | FileCheck %s --check-prefix=UNIQUE
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=guarded gradient-args=0 gradient-grid=2,2,1 gradient-constants=1,16 zeroed-args=0" | FileCheck %s --check-prefix=SHARED
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=guarded gradient-args=0 gradient-grid=2,1,1 zeroed-args=0" | FileCheck %s --check-prefix=DYNAMIC

// Rotary backward has a program-wide early return before two disjoint
// updates. A known length makes the return unreachable, but a second
// program along y would still race on both addresses.
// UNIQUE-LABEL: tt.func @guarded(
// UNIQUE-NOT: cf.
// UNIQUE-NOT: tt.atomic_rmw
// UNIQUE-COUNT-2: tt.store
// UNIQUE-NEXT: tt.return
// SHARED-LABEL: tt.func @guarded(
// SHARED-NOT: cf.
// SHARED-COUNT-2: tt.atomic_rmw
// SHARED-NEXT: tt.return
// DYNAMIC-LABEL: tt.func @guarded(
// DYNAMIC: cf.cond_br
// DYNAMIC-COUNT-2: tt.atomic_rmw
tt.func @guarded(%dx: !tt.ptr<bf16>, %length: i32, %grad: tensor<4xbf16>) {
  %eight = arith.constant 8 : i32
  %four = arith.constant dense<4> : tensor<4xi32>
  %pid = tt.get_program_id x : i32
  %start = arith.muli %pid, %eight : i32
  %past = arith.cmpi sge, %start, %length : i32
  cf.cond_br %past, ^exit, ^update
^update:
  %base = tt.addptr %dx, %start : !tt.ptr<bf16>, i32
  %ptr = tt.splat %base : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
  %lane = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %lo = tt.addptr %ptr, %lane : tensor<4x!tt.ptr<bf16>>, tensor<4xi32>
  %hi = tt.addptr %lo, %four : tensor<4x!tt.ptr<bf16>>, tensor<4xi32>
  %a = tt.atomic_rmw fadd, relaxed, gpu, %lo, %grad : (tensor<4x!tt.ptr<bf16>>, tensor<4xbf16>) -> tensor<4xbf16>
  %b = tt.atomic_rmw fadd, relaxed, gpu, %hi, %grad : (tensor<4x!tt.ptr<bf16>>, tensor<4xbf16>) -> tensor<4xbf16>
  cf.br ^exit
^exit:
  tt.return
}
