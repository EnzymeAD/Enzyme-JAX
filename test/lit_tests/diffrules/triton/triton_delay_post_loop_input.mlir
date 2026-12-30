// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=reverse gradient-args=0 gradient-grid=1,1,1 noalias-args=1,2 schedule-loop-loads=1 cuda-atomic-add=true" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=reverse gradient-args=0 gradient-grid=1,1,1 noalias-args=1,2 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=reverse gradient-args=0 gradient-grid=1,1,1 schedule-loop-loads=1 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/tt.load %%p :/tt.load %%p {isVolatile = true} :/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=reverse gradient-args=0 gradient-grid=1,1,1 noalias-args=1,2 schedule-loop-loads=1 cuda-atomic-add=true" | FileCheck %s --check-prefix=PIN
// RUN: sed '/^  %%loop = scf.for/i\  tt.store %%p, %%a : tensor<16x16x!tt.ptr<f16>>' %s | enzymexlamlir-opt --enzyme-triton-opt="function=reverse gradient-args=0 gradient-grid=1,1,1 noalias-args=1,2 schedule-loop-loads=1 cuda-atomic-add=true" | FileCheck %s --check-prefix=PIN
// RUN: sed 's/tt.dot %%carry, %%rhs/tt.dot %%carry, %%wide/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=reverse gradient-args=0 gradient-grid=1,1,1 noalias-args=1,2 schedule-loop-loads=1 cuda-atomic-add=true" | FileCheck %s --check-prefix=PIN
// RUN: sed '/^  %%loop = scf.for/i\  gpu.barrier' %s | enzymexlamlir-opt --enzyme-triton-opt="function=reverse gradient-args=0 gradient-grid=1,1,1 noalias-args=1,2 schedule-loop-loads=1 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP

// A history product precedes a sweep in the forward kernel. Its pullback
// follows the reverse sweep. Avoid keeping either tile in registers across
// the loop, including the cast of the first argument.
// CHECK-LABEL: tt.func @reverse(
// CHECK-NOT: tt.load
// CHECK: scf.for
// CHECK: scf.yield
// CHECK: %[[A:.*]] = tt.load
// CHECK: %[[B:.*]] = tt.load
// CHECK: %[[W:.*]] = arith.extf %[[A]]
// CHECK: tt.dot %[[W]], %[[B]]
// KEEP-LABEL: tt.func @reverse(
// KEEP: tt.load
// KEEP: tt.load
// KEEP: arith.extf
// KEEP: scf.for
// PIN-LABEL: tt.func @reverse(
// PIN: tt.load
// PIN: arith.extf
// PIN: scf.for
// PIN: tt.load
tt.func @reverse(%out: !tt.ptr<f32>, %x: !tt.ptr<f16>, %y: !tt.ptr<f32>, %n: i32,
                 %seed: tensor<16x16xf32>, %rhs: tensor<16x16xf32>) {
  %zero = arith.constant dense<0.0> : tensor<16x16xf32>
  %lo = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %p = tt.splat %x : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>>
  %q = tt.splat %y : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>>
  %dest = tt.splat %out : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>>
  %a = tt.load %p : tensor<16x16x!tt.ptr<f16>>
  %b = tt.load %q : tensor<16x16x!tt.ptr<f32>>
  %wide = arith.extf %a : tensor<16x16xf16> to tensor<16x16xf32>
  %loop = scf.for %i = %lo to %n step %one iter_args(%carry = %seed) -> tensor<16x16xf32> : i32 {
    %next = tt.dot %carry, %rhs, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
    scf.yield %next : tensor<16x16xf32>
  }
  %value = tt.dot %wide, %b, %loop : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
  tt.store %dest, %value : tensor<16x16x!tt.ptr<f32>>
  tt.return
}
