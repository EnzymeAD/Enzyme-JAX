// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op) {
    %kernels = transform.structured.match ops{["tt.func"]} in %root : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %kernels {
      transform.apply_patterns.enzyme_triton.fold_expanded_sum <benefit = 2>
      transform.apply_patterns.enzyme_triton.detach_softmax_shift
      transform.apply_patterns.enzyme_triton.replay_immutable_load <function = "rev", noalias_args = [0]>
      transform.apply_patterns.enzyme_triton.tensor_core_reduce <function = "promoted">
    } : !transform.any_op
    transform.yield
  }

  // CHECK-LABEL: tt.func @rev(
  // CHECK-NOT: memref.alloc
  // CHECK: tt.store
  // CHECK: scf.for {{.*}} iter_args
  // CHECK: tt.load
  // CHECK-NOT: tt.store
  // CHECK: tt.return
  tt.func @rev(%p: !tt.ptr<f32>, %out: !tt.ptr<f32>, %init: f32) -> f32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %a = memref.alloc() : memref<2xf32>
    scf.for %i = %c0 to %c2 step %c1 : i32 {
      %slot = arith.index_castui %i : i32 to index
      %ptr = tt.addptr %p, %i : !tt.ptr<f32>, i32
      %x = tt.load %ptr : !tt.ptr<f32>
      memref.store %x, %a[%slot] : memref<2xf32>
    }
    tt.store %out, %init : !tt.ptr<f32>
    %r = scf.for %j = %c0 to %c2 step %c1 iter_args(%s = %init) -> (f32) : i32 {
      %rev = arith.subi %c1, %j : i32
      %slot = arith.index_castui %rev : i32 to index
      %x = memref.load %a[%slot] : memref<2xf32>
      %sum = arith.addf %s, %x : f32
      scf.yield %sum : f32
    }
    memref.dealloc %a : memref<2xf32>
    tt.return %r : f32
  }

  // CHECK-LABEL: tt.func @sum(
  // CHECK: tt.return %arg0
  tt.func @sum(%x: tensor<4xf32>) -> tensor<4xf32> {
    %a = tt.expand_dims %x {axis = 1 : i32} : tensor<4xf32> -> tensor<4x1xf32>
    %b = "tt.reduce"(%a) <{axis = 1 : i32}> ({
    ^bb0(%l: f32, %r: f32):
      %sum = arith.addf %l, %r : f32
      tt.reduce.return %sum : f32
    }) : (tensor<4x1xf32>) -> tensor<4xf32>
    tt.return %b : tensor<4xf32>
  }

  // CHECK-LABEL: tt.func @promoted(
  // CHECK: scf.for {{.*}} -> (tensor<16x64xf32>)
  // CHECK: tt.dot {{.*}} : tensor<16x32xf16> * tensor<32x64xf16>
  // CHECK: scf.yield {{.*}} : tensor<16x64xf32>
  // CHECK: arith.truncf {{.*}} : tensor<16x64xf32> to tensor<16x64xf16>
  tt.func @promoted(%a: tensor<16x32xf16>, %b: tensor<32x64xf32>, %acc: tensor<16x64xf16>, %n: index) -> tensor<16x64xf16> {
    %lo = arith.constant 0 : index
    %step = arith.constant 1 : index
    %zero = arith.constant dense<0.0> : tensor<16x64xf32>
    %r = scf.for %i = %lo to %n step %step iter_args(%s = %acc) -> (tensor<16x64xf16>) {
      %x = arith.extf %a : tensor<16x32xf16> to tensor<16x32xf32>
      %y = tt.dot %x, %b, %zero : tensor<16x32xf32> * tensor<32x64xf32> -> tensor<16x64xf32>
      %z = arith.truncf %y : tensor<16x64xf32> to tensor<16x64xf16>
      %next = arith.addf %s, %z : tensor<16x64xf16>
      scf.yield %next : tensor<16x64xf16>
    }
    tt.return %r : tensor<16x64xf16>
  }

  // CHECK-LABEL: tt.func @softmax(
  // CHECK: enzyme.ignore_derivatives
  tt.func @softmax(%x: tensor<8xf32>) -> tensor<8xf32> {
    %max = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %v = arith.maxnumf %a, %b : f32
      tt.reduce.return %v : f32
    }) : (tensor<8xf32>) -> f32
    %shift = tt.splat %max : f32 -> tensor<8xf32>
    %center = arith.subf %x, %shift : tensor<8xf32>
    %e = math.exp %center : tensor<8xf32>
    %sum = "tt.reduce"(%e) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %v = arith.addf %a, %b : f32
      tt.reduce.return %v : f32
    }) : (tensor<8xf32>) -> f32
    %den = tt.splat %sum : f32 -> tensor<8xf32>
    %p = arith.divf %e, %den : tensor<8xf32>
    tt.return %p : tensor<8xf32>
  }
}
