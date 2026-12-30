// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=gradient gradient-args=0,1 gradient-grid=2,1,1" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=gradient gradient-args=0 gradient-grid=2,1,1" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/ {enzyme.seed_barrier}//' %s | enzymexlamlir-opt --enzyme-triton-opt="function=gradient gradient-args=0,1 gradient-grid=2,1,1" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  %%g =/i\  %%prev = tt.load %%dx : !tt.ptr<f32>' %s | sed 's/tt.return %%g/tt.return %%prev/' | enzymexlamlir-opt --enzyme-triton-opt="function=gradient gradient-args=0,1 gradient-grid=2,1,1" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  tt.store %%dx/a\  tt.store %%dx, %%zero : !tt.ptr<f32>' %s | enzymexlamlir-opt --enzyme-triton-opt="function=gradient gradient-args=0,1 gradient-grid=2,1,1" | FileCheck %s --check-prefix=KEEP

// The read/clear synchronization can disappear only when the clear is
// dead and there is no other dependence. Keep user barriers, a possibly
// aliased destination and ordered accesses to the same gradient.
// CHECK-LABEL: tt.func @gradient(
// CHECK: tt.load
// CHECK-NOT: gpu.barrier
// CHECK-NOT: enzyme.dead_seed_clear
// CHECK: tt.store
// CHECK: tt.return
// KEEP-LABEL: tt.func @gradient(
// KEEP: tt.load
// KEEP: gpu.barrier
// KEEP-NOT: enzyme.dead_seed_clear
// KEEP: tt.return
tt.func @gradient(%seed: !tt.ptr<f32>, %out: !tt.ptr<f32>) -> f32 {
  %zero = arith.constant 0.0 : f32
  %pid = tt.get_program_id x : i32
  %p = tt.addptr %seed, %pid : !tt.ptr<f32>, i32
  %dx = tt.addptr %out, %pid : !tt.ptr<f32>, i32
  %g = tt.load %p : !tt.ptr<f32>
  gpu.barrier {enzyme.seed_barrier}
  tt.store %p, %zero {enzyme.dead_seed_clear} : !tt.ptr<f32>
  tt.store %dx, %g : !tt.ptr<f32>
  tt.return %g : f32
}
