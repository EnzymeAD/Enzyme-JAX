// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt | FileCheck %s

module {
  // This is the runtime H*K increment from IPLR. Keep i32 multiplication
  // before extending. Only the distance from the initial base is i64.
  // CHECK-LABEL: tt.func @uniform(
  // CHECK: %[[STEP:.+]] = arith.muli {{.*}} : i32
  // CHECK: scf.for %[[I:.+]] = {{.*}} step {{[^ ]+}} {{ *}}: i32 {
  // CHECK-DAG: %[[ITER:.+]] = arith.extsi %[[I]] : i32 to i64
  // CHECK-DAG: %[[WIDE:.+]] = arith.extsi %[[STEP]] : i32 to i64
  // CHECK: %[[OFF:.+]] = arith.muli %[[ITER]], %[[WIDE]] : i64
  // CHECK: %[[S:.+]] = tt.splat %[[OFF]] : i64 -> tensor<32xi64>
  // CHECK: %[[Q:.+]] = tt.addptr {{.*}}, %[[S]]
  // CHECK: tt.store %[[Q]],
  tt.func @uniform(%p: tensor<32x!tt.ptr<f32>>, %h: i32, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c32 = arith.constant 32 : i32
    %d = arith.muli %h, %c32 : i32
    %step = tt.splat %d : i32 -> tensor<32xi32>
    %z = arith.constant dense<0.0> : tensor<32xf32>
    %r = scf.for %t = %c0 to %n step %c1 iter_args(%a = %p) -> (tensor<32x!tt.ptr<f32>>) : i32 {
      tt.store %a, %z : tensor<32x!tt.ptr<f32>>
      %q = tt.addptr %a, %step : tensor<32x!tt.ptr<f32>>, tensor<32xi32>
      scf.yield %q : tensor<32x!tt.ptr<f32>>
    }
    tt.return
  }

  // Sign extend the runtime stride so a scalar pointer can walk backwards.
  // CHECK-LABEL: tt.func @scalar_runtime(
  // CHECK: scf.for
  // CHECK-NOT: iter_args
  // CHECK: arith.extsi {{.*}} : i32 to i64
  // CHECK: arith.extsi {{.*}} : i32 to i64
  // CHECK: arith.muli {{.*}} : i64
  // CHECK: tt.addptr {{.*}} : !tt.ptr<f32>, i64
  tt.func @scalar_runtime(%p: !tt.ptr<f32>, %s: i32, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %z = arith.constant 0.0 : f32
    %r = scf.for %t = %c0 to %n step %c1 iter_args(%a = %p) -> (!tt.ptr<f32>) : i32 {
      tt.store %a, %z : !tt.ptr<f32>
      %q = tt.addptr %a, %s : !tt.ptr<f32>, i32
      scf.yield %q : !tt.ptr<f32>
    }
    tt.return
  }

  // A wide stride times an i32 iteration count can overflow i64.
  // CHECK-LABEL: tt.func @wide_stride(
  // CHECK: scf.for {{.*}} iter_args(
  // CHECK: tt.addptr {{.*}} : !tt.ptr<f32>, i64
  tt.func @wide_stride(%p: !tt.ptr<f32>, %s: i64, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %z = arith.constant 0.0 : f32
    %r = scf.for %t = %c0 to %n step %c1 iter_args(%a = %p) -> (!tt.ptr<f32>) : i32 {
      tt.store %a, %z : !tt.ptr<f32>
      %q = tt.addptr %a, %s : !tt.ptr<f32>, i64
      scf.yield %q : !tt.ptr<f32>
    }
    tt.return
  }

  // Neither a changing splat nor an externally used final pointer can fold.
  // CHECK-LABEL: tt.func @unchanged(
  // CHECK: %[[LOOP:.*]]:2 = scf.for {{.*}} -> (tensor<32x!tt.ptr<f32>>, !tt.ptr<f32>)
  // CHECK: tt.splat {{.*}} : i32 -> tensor<32xi32>
  // CHECK: scf.yield
  // CHECK: tt.store %[[LOOP]]#1,
  tt.func @unchanged(%p: tensor<32x!tt.ptr<f32>>, %r: !tt.ptr<f32>, %s: i32, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %z = arith.constant dense<0.0> : tensor<32xf32>
    %zero = arith.constant 0.0 : f32
    %k:2 = scf.for %t = %c0 to %n step %c1 iter_args(%a = %p, %b = %r) -> (tensor<32x!tt.ptr<f32>>, !tt.ptr<f32>) : i32 {
      tt.store %a, %z : tensor<32x!tt.ptr<f32>>
      %step = tt.splat %t : i32 -> tensor<32xi32>
      %q = tt.addptr %a, %step : tensor<32x!tt.ptr<f32>>, tensor<32xi32>
      %u = tt.addptr %b, %s : !tt.ptr<f32>, i32
      scf.yield %q, %u : tensor<32x!tt.ptr<f32>>, !tt.ptr<f32>
    }
    tt.store %k#1, %zero : !tt.ptr<f32>
    tt.return
  }
}
