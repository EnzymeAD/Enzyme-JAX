// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=reverse gradient-args=0 gradient-grid=1,1,1 schedule-loop-loads=1 cuda-atomic-add=true" | FileCheck %s
// RUN: sed 's/bf16/f16/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=reverse gradient-args=0 gradient-grid=1,1,1 schedule-loop-loads=1 cuda-atomic-add=true" | FileCheck %s
// RUN: sed '/^  %%x =/d; /^    %%b = tt.dot/i\    %%x = arith.truncf %%s : tensor<16x16xf32> to tensor<16x16xbf16>\n    %%y = arith.truncf %%s : tensor<16x16xf32> to tensor<16x16xbf16> ' %s | sed 's/tt.dot %%x, %%rhs/tt.dot %%x, %%y/' | enzymexlamlir-opt --enzyme-triton-opt="function=reverse gradient-args=0 gradient-grid=1,1,1 schedule-loop-loads=1 cuda-atomic-add=true" | FileCheck %s --check-prefix=PAIR
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=reverse gradient-args=0 gradient-grid=1,1,1 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/arith.mulf %%seed, %%scale/arith.mulf %%prev, %%scale/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=reverse gradient-args=0 gradient-grid=1,1,1 schedule-loop-loads=1 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/arith.mulf %%seed, %%history/arith.mulf %%prev, %%history/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=reverse gradient-args=0 gradient-grid=1,1,1 schedule-loop-loads=1 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/arith.addf/arith.mulf/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=reverse gradient-args=0 gradient-grid=1,1,1 schedule-loop-loads=1 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP

// Replace the live seed and unscaled history matrices across the first
// loop by a narrow dot operand and a row vector. If either product uses
// the first loop's result, preserve the original order.
// CHECK-LABEL: tt.func @reverse(
// CHECK: %[[S:.*]] = arith.mulf
// CHECK: %[[P:.*]] = arith.mulf
// CHECK: "tt.reduce"(%[[P]])
// CHECK: %[[X:.*]] = arith.truncf %[[S]]
// CHECK: scf.for
// CHECK: scf.for
// CHECK: tt.dot %[[X]],
// PAIR-LABEL: tt.func @reverse(
// PAIR: arith.mulf
// PAIR: "tt.reduce"
// PAIR: arith.truncf
// PAIR: scf.for
// PAIR: scf.for
// PAIR-NOT: arith.truncf
// PAIR: tt.dot
// KEEP-LABEL: tt.func @reverse(
// KEEP: scf.for
// KEEP: arith.mulf
// KEEP: "tt.reduce"
// KEEP: arith.truncf
// KEEP: scf.for
tt.func @reverse(%out: !tt.ptr<f32>, %seed: tensor<16x16xf32>, %scale: tensor<16x16xf32>,
                 %history: tensor<16x16xf32>, %rhs: tensor<16x16xbf16>, %n: i32) -> tensor<16xf32> {
  %lo = arith.constant 0 : i32
  %step = arith.constant 1 : i32
  %zero = arith.constant dense<0.0> : tensor<16x16xf32>
  %dest = tt.splat %out : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>>
  %v = arith.truncf %seed : tensor<16x16xf32> to tensor<16x16xbf16>
  %prev = scf.for %i = %lo to %n step %step iter_args(%acc = %zero) -> tensor<16x16xf32> : i32 {
    %a = tt.dot %v, %rhs, %acc : tensor<16x16xbf16> * tensor<16x16xbf16> -> tensor<16x16xf32>
    scf.yield %a : tensor<16x16xf32>
  }
  %s = arith.mulf %seed, %scale : tensor<16x16xf32>
  %p = arith.mulf %seed, %history : tensor<16x16xf32>
  %r = "tt.reduce"(%p) <{axis = 1 : i32}> ({
  ^bb0(%l: f32, %r: f32):
    %sum = arith.addf %l, %r : f32
    tt.reduce.return %sum : f32
  }) : (tensor<16x16xf32>) -> tensor<16xf32>
  %x = arith.truncf %s : tensor<16x16xf32> to tensor<16x16xbf16>
  %next = scf.for %j = %lo to %n step %step iter_args(%acc = %prev) -> tensor<16x16xf32> : i32 {
    %b = tt.dot %x, %rhs, %acc : tensor<16x16xbf16> * tensor<16x16xbf16> -> tensor<16x16xf32>
    scf.yield %b : tensor<16x16xf32>
  }
  tt.store %dest, %next : tensor<16x16x!tt.ptr<f32>>
  tt.return %r : tensor<16xf32>
}
