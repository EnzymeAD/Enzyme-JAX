// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=terminal gradient-args=0,1 gradient-grid=3,1,1" | FileCheck %s --implicit-check-not=tt.store
// RUN: sed 's/f32/bf16/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=terminal gradient-args=0,1 gradient-grid=3,1,1" | FileCheck %s --implicit-check-not=tt.store
// RUN: sed 's/slt, %%rev, %%last/slt, %%rev, %%one/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=terminal gradient-args=0,1 gradient-grid=3,1,1" | FileCheck %s --check-prefix=FINAL
// RUN: sed 's/%%rev, %%one :/%%rev, %%zero :/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=terminal gradient-args=0,1 gradient-grid=3,1,1" | FileCheck %s --check-prefix=ROWS
// RUN: sed 's/%%pid, %%size/%%pid, %%last/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=terminal gradient-args=0,1 gradient-grid=3,1,1" | FileCheck %s --check-prefix=ROWS
// RUN: sed 's/scf.if %%cond/scf.if %%flag/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=terminal gradient-args=0,1 gradient-grid=3,1,1" | FileCheck %s --check-prefix=FINAL
// RUN: sed '/^    %%step =/i\    %%partial = arith.andi %%cond, %%flag : i1' %s | sed 's/scf.if %%cond/scf.if %%partial/' | enzymexlamlir-opt --enzyme-triton-opt="function=terminal gradient-args=0,1 gradient-grid=3,1,1" | FileCheck %s --check-prefix=FINAL
// RUN: sed 's/slt, %%rev, %%last/sgt, %%rev, %%zero/; /^      %%a = tt.load/i\      tt.store %%fp, %%z {enzyme.dead_seed_clear} : !tt.ptr<f32>' %s | enzymexlamlir-opt --enzyme-triton-opt="function=terminal gradient-args=0,1 gradient-grid=3,1,1" | FileCheck %s --check-prefix=FINAL
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=terminal gradient-args=0,1 gradient-grid=3,2,1" | FileCheck %s --check-prefixes=ROWS,FINAL

// The final seed is read only on the first iteration. The shifted row
// pointer would enter the next program's rows on exactly that iteration.
// With no other effects, the barriers are also redundant. A clear on the
// opposite arm can still zero a later seed load and must be conservative.
// CHECK-LABEL: tt.func @terminal(
// CHECK: scf.for
// CHECK: scf.if
// CHECK: tt.load
// CHECK-NOT: gpu.barrier
// CHECK: tt.load
// CHECK-NOT: gpu.barrier
// CHECK: tt.load
// CHECK-NOT: gpu.barrier
// ROWS-DAG: %[[ROW:.*]] = tt.addptr %arg0,
// FINAL-DAG: %[[END:.*]] = tt.addptr %arg1,
// FINAL: tt.load %[[END]]
// FINAL-NEXT: gpu.barrier
// FINAL-NEXT: tt.store %[[END]], {{.*}}enzyme.dead_seed_clear
// ROWS: tt.load %[[ROW]]
// ROWS-NEXT: gpu.barrier
// ROWS-NEXT: tt.store %[[ROW]], {{.*}}enzyme.dead_seed_clear
tt.func @terminal(%seed: !tt.ptr<f32>, %final: !tt.ptr<f32>, %flag: i1) -> f32 {
  %size = arith.constant 4 : i32
  %last = arith.constant 3 : i32
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %z = arith.constant 0.0 : f32
  %pid = tt.get_program_id x : i32
  %base = arith.muli %pid, %size : i32
  %p = tt.addptr %seed, %base : !tt.ptr<f32>, i32
  %fp = tt.addptr %final, %pid : !tt.ptr<f32>, i32
  %r = scf.for %i = %zero to %size step %one iter_args(%carry = %z) -> (f32) : i32 {
    %rev = arith.subi %last, %i : i32
    %next = arith.addi %rev, %one : i32
    %ptr = tt.addptr %p, %next : !tt.ptr<f32>, i32
    %cond = arith.cmpi slt, %rev, %last : i32
    %step = scf.if %cond -> (f32) {
      %a = tt.load %ptr : !tt.ptr<f32>
      gpu.barrier {enzyme.seed_barrier}
      tt.store %ptr, %z {enzyme.dead_seed_clear} : !tt.ptr<f32>
      scf.yield %a : f32
    } else {
      %b = tt.load %fp : !tt.ptr<f32>
      gpu.barrier {enzyme.seed_barrier}
      tt.store %fp, %z {enzyme.dead_seed_clear} : !tt.ptr<f32>
      scf.yield %b : f32
    }
    %sum = arith.addf %carry, %step : f32
    scf.yield %sum : f32
  }
  %init = tt.load %p : !tt.ptr<f32>
  gpu.barrier {enzyme.seed_barrier}
  tt.store %p, %z {enzyme.dead_seed_clear} : !tt.ptr<f32>
  %result = arith.addf %r, %init : f32
  tt.return %result : f32
}
