// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=step gradient-args=0,1 gradient-grid=3,1,1" | FileCheck %s --implicit-check-not=gpu.barrier --implicit-check-not=tt.store
// RUN: sed 's/%%grad, %%i/%%grad, %%zero/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=step gradient-args=0,1 gradient-grid=3,1,1" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/relaxed/acq_rel/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=step gradient-args=0,1 gradient-grid=3,1,1" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/ {enzyme.seed_barrier}//' %s | enzymexlamlir-opt --enzyme-triton-opt="function=step gradient-args=0,1 gradient-grid=3,1,1" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^    %%old =/i\    %%x = tt.load %%dst : !tt.ptr<f32>' %s | sed 's/%%dst, %%value/%%dst, %%x/' | enzymexlamlir-opt --enzyme-triton-opt="function=step gradient-args=0,1 gradient-grid=3,1,1" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%old = tt.atomic_rmw fadd, relaxed, gpu, %%dst, %%value : (!tt.ptr<f32>, f32) -> f32/tt.store %%dst, %%value : !tt.ptr<f32>/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=step gradient-args=0,1 gradient-grid=3,1,1" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^    %%value =/i\    %%other = tt.load %%dst : !tt.ptr<f32>' %s | sed 's/scf.yield %%z/scf.yield %%other/' | enzymexlamlir-opt --enzyme-triton-opt="function=step gradient-args=0,1 gradient-grid=3,1,1" | FileCheck %s --check-prefix=KEEP

// All programs update the same decay array, using one element per iteration.
// A CTA barrier cannot order the programs. Reusing an element across loop
// iterations, reading it back, or sharing plain stores must keep the barrier.
// CHECK-LABEL: tt.func @step(
// CHECK: scf.for
// CHECK: tt.load
// CHECK: tt.atomic_rmw
// KEEP-LABEL: tt.func @step(
// KEEP: tt.load
// KEEP: gpu.barrier
// KEEP-NOT: enzyme.dead_seed_clear
// KEEP: tt.return
tt.func @step(%seed: !tt.ptr<f32>, %grad: !tt.ptr<f32>, %flag: i1) {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %size = arith.constant 4 : i32
  %z = arith.constant 0.0 : f32
  %pid = tt.get_program_id x : i32
  %base = arith.muli %pid, %size : i32
  %p = tt.addptr %seed, %base : !tt.ptr<f32>, i32
  scf.for %i = %zero to %size step %one : i32 {
    %ptr = tt.addptr %p, %i : !tt.ptr<f32>, i32
    %dst = tt.addptr %grad, %i : !tt.ptr<f32>, i32
    %value = scf.if %flag -> (f32) {
      %a = tt.load %ptr : !tt.ptr<f32>
      gpu.barrier {enzyme.seed_barrier}
      tt.store %ptr, %z {enzyme.dead_seed_clear} : !tt.ptr<f32>
      scf.yield %a : f32
    } else {
      scf.yield %z : f32
    }
    %old = tt.atomic_rmw fadd, relaxed, gpu, %dst, %value : (!tt.ptr<f32>, f32) -> f32
  }
  tt.return
}
