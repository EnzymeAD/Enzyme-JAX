// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --split-input-file --enzyme-triton-opt="function=reverse zeroed-args=0 width-args=1 row-width=4 column-tiles=1" | FileCheck %s
// RUN: enzymexlamlir-opt %s --split-input-file --enzyme-triton-opt="function=reverse gradient-args=0 gradient-grid=8,1,1 zeroed-args=0 gradient-constants=1,4" | FileCheck %s
// RUN: enzymexlamlir-opt %s --split-input-file --enzyme-triton-opt="function=reverse zeroed-args=0 width-args=1 row-width=5 column-tiles=1" | FileCheck %s --check-prefix=MISMATCH

// The block following an early return is entered at most once. Skipped
// rows stay zero, and the taking path owns its entire row.
// CHECK-LABEL: tt.func @reverse(
// CHECK-NOT: enzyme.written_elements
// CHECK: cf.cond_br
// CHECK-NOT: tt.atomic_rmw
// CHECK: tt.store
// CHECK-NOT: tt.atomic_rmw
// CHECK: tt.return
// MISMATCH-LABEL: tt.func @reverse(
// MISMATCH: tt.atomic_rmw
tt.func @reverse(%dx: !tt.ptr<bf16>, %stride: i32, %g: tensor<4xbf16>, %keep: i1) {
  cf.cond_br %keep, ^active, ^done
^active:
  %pid = tt.get_program_id x : i32
  %r = arith.extsi %pid : i32 to i64
  %s = arith.extsi %stride : i32 to i64
  %off = arith.muli %s, %r : i64
  %row = tt.addptr %dx, %off : !tt.ptr<bf16>, i64
  %base = tt.splat %row : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
  %lane = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %ptr = tt.addptr %base, %lane : tensor<4x!tt.ptr<bf16>>, tensor<4xi32>
  %unused = tt.atomic_rmw fadd, relaxed, gpu, %ptr, %g : (tensor<4x!tt.ptr<bf16>>, tensor<4xbf16>) -> tensor<4xbf16>
  cf.br ^done
^done:
  tt.return
}

// -----

// Here the first execution owns the row too, but repeating it must
// accumulate the earlier contribution.
// CHECK-LABEL: tt.func @reverse(
// CHECK-NOT: tt.store
// CHECK: tt.atomic_rmw
// CHECK: cf.cond_br
tt.func @reverse(%dx: !tt.ptr<bf16>, %stride: i32, %g: tensor<4xbf16>, %n: i32) {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  cf.br ^loop(%zero : i32)
^loop(%i: i32):
  %pid = tt.get_program_id x : i32
  %r = arith.extsi %pid : i32 to i64
  %s = arith.extsi %stride : i32 to i64
  %off = arith.muli %s, %r : i64
  %row = tt.addptr %dx, %off : !tt.ptr<bf16>, i64
  %base = tt.splat %row : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
  %lane = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %ptr = tt.addptr %base, %lane : tensor<4x!tt.ptr<bf16>>, tensor<4xi32>
  %unused = tt.atomic_rmw fadd, relaxed, gpu, %ptr, %g : (tensor<4x!tt.ptr<bf16>>, tensor<4xbf16>) -> tensor<4xbf16>
  %next = arith.addi %i, %one : i32
  %again = arith.cmpi slt, %next, %n : i32
  cf.cond_br %again, ^loop(%next : i32), ^done
^done:
  tt.return
}
