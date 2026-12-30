// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=rows gradient-args=1 gradient-grid=1,1,1 noalias-args=0 schedule-loop-loads=1 cuda-atomic-add=true" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=rows gradient-args=1 gradient-grid=1,1,1 noalias-args=0 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=rows gradient-args=1 gradient-grid=1,1,1 schedule-loop-loads=1 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/tt.load %%p0 :/tt.load %%p0 {isVolatile = true} :/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=rows gradient-args=1 gradient-grid=1,1,1 noalias-args=0 schedule-loop-loads=1 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/arith.addf/arith.mulf/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=rows gradient-args=1 gradient-grid=1,1,1 noalias-args=0 schedule-loop-loads=1 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  %%dy1 =/a\  gpu.barrier' %s | enzymexlamlir-opt --enzyme-triton-opt="function=rows gradient-args=1 gradient-grid=1,1,1 noalias-args=0 schedule-loop-loads=1 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  %%dy1 =/a\  tt.store %%p1, %%dy1 : tensor<2048x!tt.ptr<f32>>' %s | enzymexlamlir-opt --enzyme-triton-opt="function=rows gradient-args=1 gradient-grid=1,1,1 noalias-args=0 schedule-loop-loads=1 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP

// Only the last row needs to be live during the first reduction.
// CHECK-LABEL: tt.func @rows(
// CHECK-COUNT-2: tt.load
// CHECK-NOT: tt.load
// CHECK: "tt.reduce"
// CHECK: tt.load
// CHECK: tt.load
// CHECK: "tt.reduce"
// KEEP-LABEL: tt.func @rows(
// KEEP-COUNT-3: tt.load
// KEEP: "tt.reduce"
// KEEP: tt.load
// KEEP: "tt.reduce"
tt.func @rows(%x: !tt.ptr<f32>, %seed: !tt.ptr<f32>) -> f32 {
  %step = arith.constant 2048 : i32
  %first = tt.make_range {start = 0 : i32, end = 2048 : i32} : tensor<2048xi32>
  %n = tt.splat %step : i32 -> tensor<2048xi32>
  %last = arith.addi %first, %n : tensor<2048xi32>
  %p = tt.splat %x : !tt.ptr<f32> -> tensor<2048x!tt.ptr<f32>>
  %q = tt.splat %seed : !tt.ptr<f32> -> tensor<2048x!tt.ptr<f32>>
  %p0 = tt.addptr %p, %first : tensor<2048x!tt.ptr<f32>>, tensor<2048xi32>
  %x0 = tt.load %p0 : tensor<2048x!tt.ptr<f32>>
  %sq0 = arith.mulf %x0, %x0 : tensor<2048xf32>
  %p1 = tt.addptr %p, %last : tensor<2048x!tt.ptr<f32>>, tensor<2048xi32>
  %x1 = tt.load %p1 : tensor<2048x!tt.ptr<f32>>
  %sq1 = arith.mulf %x1, %x1 : tensor<2048xf32>
  %q1 = tt.addptr %q, %last : tensor<2048x!tt.ptr<f32>>, tensor<2048xi32>
  %dy1 = tt.load %q1 : tensor<2048x!tt.ptr<f32>>
  %a = arith.mulf %dy1, %sq1 : tensor<2048xf32>
  %r1 = "tt.reduce"(%a) <{axis = 0 : i32}> ({
  ^bb0(%l: f32, %r: f32):
    %sum = arith.addf %l, %r : f32
    tt.reduce.return %sum : f32
  }) : (tensor<2048xf32>) -> f32
  %q0 = tt.addptr %q, %first : tensor<2048x!tt.ptr<f32>>, tensor<2048xi32>
  %dy0 = tt.load %q0 : tensor<2048x!tt.ptr<f32>>
  %b = arith.mulf %dy0, %sq0 : tensor<2048xf32>
  %r0 = "tt.reduce"(%b) <{axis = 0 : i32}> ({
  ^bb0(%l: f32, %r: f32):
    %sum = arith.addf %l, %r : f32
    tt.reduce.return %sum : f32
  }) : (tensor<2048xf32>) -> f32
  %out = arith.addf %r1, %r0 : f32
  tt.return %out : f32
}
