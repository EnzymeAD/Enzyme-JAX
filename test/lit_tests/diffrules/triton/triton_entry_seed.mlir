// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=early gradient-args=0 gradient-grid=4,1,1" | FileCheck %s
// RUN: sed 's/f32/f64/g;s/%%invalid: i1)/%%invalid: i1, %%other: !tt.ptr<f64>)/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=early gradient-args=2 noalias-args=0 gradient-grid=4,1,1" | FileCheck %s
// RUN: sed 's/f32/f64/g;s/%%invalid: i1)/%%invalid: i1, %%other: !tt.ptr<f64>)/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=early gradient-args=2 gradient-grid=4,1,1" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=early gradient-args=0 gradient-grid=4,2,1" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%q = tt.addptr %%seed, %%pid/%%q = tt.addptr %%seed, %%one/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=early gradient-args=0 gradient-grid=4,1,1" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/{enzyme.dead_seed_clear}//g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=early gradient-args=0 gradient-grid=4,1,1" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/tt.load %%p :/tt.load %%p {isVolatile = true} :/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=early gradient-args=0 gradient-grid=4,1,1" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/cf.br \^done(%%zero : f32)/cf.br ^work/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=early gradient-args=0 gradient-grid=4,1,1" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/%%g = tt.load %%p/i\  tt.store %%p, %%zero {enzyme.dead_seed_clear} : !tt.ptr<f32>' %s | enzymexlamlir-opt --enzyme-triton-opt="function=early gradient-args=0 gradient-grid=4,1,1" | FileCheck %s --check-prefix=KEEP

// An invalid example has a constant output. Its reverse drops the seed.
// Only the other arm reads it. The addresses in both arms use the same
// offset and programs own distinct seeds along the x axis.
// CHECK-LABEL: tt.func @early(
// CHECK: cf.cond_br
// CHECK-NOT: tt.store
// CHECK: tt.load
// CHECK-NEXT: gpu.barrier
// CHECK-NOT: tt.store
// CHECK: tt.return
// KEEP-LABEL: tt.func @early(
// KEEP-COUNT-2: tt.store
// KEEP: tt.return
tt.func @early(%seed: !tt.ptr<f32>, %invalid: i1) -> f32 {
  %pid = tt.get_program_id x : i32
  %zero = arith.constant 0.0 : f32
  %one = arith.constant 1 : i32
  cf.cond_br %invalid, ^skip, ^work
^skip:
  %q = tt.addptr %seed, %pid : !tt.ptr<f32>, i32
  tt.store %q, %zero {enzyme.dead_seed_clear} : !tt.ptr<f32>
  cf.br ^done(%zero : f32)
^work:
  %p = tt.addptr %seed, %pid : !tt.ptr<f32>, i32
  %g = tt.load %p : !tt.ptr<f32>
  gpu.barrier
  tt.store %p, %zero {enzyme.dead_seed_clear} : !tt.ptr<f32>
  cf.br ^done(%g : f32)
^done(%out: f32):
  tt.return %out : f32
}

// A nested condition can also guard the only load and clear.
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=nested gradient-args=0 gradient-grid=3,1,1" | FileCheck %s --check-prefix=NESTED
// NESTED-LABEL: tt.func @nested(
// NESTED: scf.if
// NESTED: tt.load
// NESTED-NEXT: gpu.barrier
// NESTED-NOT: tt.store
// NESTED: tt.return
tt.func @nested(%seed: !tt.ptr<f32>, %invalid: i1, %hasTarget: i1) -> f32 {
  %zero = arith.constant 0.0 : f32
  cf.cond_br %invalid, ^done(%zero : f32), ^work
^work:
  %pid = tt.get_program_id x : i32
  %value = scf.if %hasTarget -> f32 {
    %src = tt.addptr %seed, %pid : !tt.ptr<f32>, i32
    %d = tt.load %src : !tt.ptr<f32>
    gpu.barrier
    tt.store %src, %zero {enzyme.dead_seed_clear} : !tt.ptr<f32>
    scf.yield %d : f32
  } else {
    scf.yield %zero : f32
  }
  cf.br ^done(%value : f32)
^done(%out: f32):
  tt.return %out : f32
}
