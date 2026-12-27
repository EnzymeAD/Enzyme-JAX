// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=reverse gradient-args=0 gradient-grid=1,1,1 schedule-loop-loads=1" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=reverse gradient-args=0 gradient-grid=1,1,1" | FileCheck %s --check-prefix=OFF
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=dependent gradient-args=0 gradient-grid=1,1,1 schedule-loop-loads=1" | FileCheck %s --check-prefix=DEP

// The independent product can precede the masked seed read. The next
// store must stay after the clear even though the seed is still unused.
// CHECK-LABEL: tt.func @reverse(
// CHECK: scf.for
// CHECK-NOT: tt.load
// CHECK: %[[DW:.*]] = tt.dot
// CHECK-NEXT: %[[DY:.*]] = tt.load %[[P:.*]], %arg3,
// CHECK-NEXT: gpu.barrier
// CHECK-NEXT: tt.store %[[P]], %{{.*}}, %arg3
// CHECK-NEXT: %[[WIDE:.*]] = arith.extf %[[DY]]
// CHECK-NEXT: tt.store %{{.*}}, %[[DW]]
// CHECK-NEXT: %[[UPDATE:.*]] = tt.dot
// CHECK-NEXT: arith.addf %[[UPDATE]], %[[WIDE]]
// OFF-LABEL: tt.func @reverse(
// OFF: scf.for
// OFF: tt.load
// OFF-NEXT: gpu.barrier
// OFF-NEXT: tt.store
// OFF-NEXT: arith.extf
// OFF-NEXT: tt.dot
tt.func @reverse(%dy: !tt.ptr<bf16>, %dw: !tt.ptr<f32>, %x: tensor<16x16xbf16>, %mask: tensor<16x16xi1>, %n: i64) -> tensor<16x16xf32> {
  %z = arith.constant dense<0.0> : tensor<16x16xbf16>
  %init = arith.constant dense<0.0> : tensor<16x16xf32>
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%h = %init) -> (tensor<16x16xf32>) : i64 {
    %a = tt.addptr %dy, %i : !tt.ptr<bf16>, i64
    %p = tt.splat %a : !tt.ptr<bf16> -> tensor<16x16x!tt.ptr<bf16>>
    %q = tt.splat %dw : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>>
    %g = tt.load %p, %mask, %z : tensor<16x16x!tt.ptr<bf16>>
    gpu.barrier
    tt.store %p, %z, %mask : tensor<16x16x!tt.ptr<bf16>>
    %e = arith.extf %g : tensor<16x16xbf16> to tensor<16x16xf32>
    %w = tt.dot %x, %x, %h : tensor<16x16xbf16> * tensor<16x16xbf16> -> tensor<16x16xf32>
    tt.store %q, %w : tensor<16x16x!tt.ptr<f32>>
    %u = tt.dot %x, %x, %w : tensor<16x16xbf16> * tensor<16x16xbf16> -> tensor<16x16xf32>
    %next = arith.addf %u, %e : tensor<16x16xf32>
    scf.yield %next : tensor<16x16xf32>
  }
  tt.return %r : tensor<16x16xf32>
}

// A dot that consumes the widened seed must stay after the entire group.
// DEP-LABEL: tt.func @dependent(
// DEP: scf.for
// DEP: %[[SEED:.*]] = tt.load
// DEP-NEXT: gpu.barrier
// DEP-NEXT: tt.store
// DEP-NEXT: %[[ACC:.*]] = arith.extf %[[SEED]]
// DEP-NEXT: tt.dot %{{.*}}, %{{.*}}, %[[ACC]]
tt.func @dependent(%dy: !tt.ptr<f16>, %x: tensor<16x16xf16>, %n: i32) -> tensor<16x16xf32> {
  %z = arith.constant dense<0.0> : tensor<16x16xf16>
  %init = arith.constant dense<0.0> : tensor<16x16xf32>
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%h = %init) -> (tensor<16x16xf32>) : i32 {
    %a = tt.addptr %dy, %i : !tt.ptr<f16>, i32
    %p = tt.splat %a : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>>
    %g = tt.load %p : tensor<16x16x!tt.ptr<f16>>
    gpu.barrier
    tt.store %p, %z : tensor<16x16x!tt.ptr<f16>>
    %e = arith.extf %g : tensor<16x16xf16> to tensor<16x16xf32>
    %d = tt.dot %x, %x, %e : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
    %next = arith.addf %d, %h : tensor<16x16xf32>
    scf.yield %next : tensor<16x16xf32>
  }
  tt.return %r : tensor<16x16xf32>
}
