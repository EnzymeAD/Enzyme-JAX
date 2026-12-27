// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=signed_dots gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true narrow-negated-dot-inputs=true" --cse | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=signed_dots gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true narrow-carried-dot-inputs=true" --cse | FileCheck %s --check-prefix=OFF

// One dot feeds a gradient now, another via a transpose on the next
// iteration. Preserve the existing FP32 state update and leave the
// independent second iter_arg alone.
// CHECK-LABEL: tt.func @signed_dots(
// CHECK: %[[SUB:.*]] = arith.subf
// CHECK: %[[NEG:.*]] = arith.negf
// CHECK: %[[L:.*]] = arith.truncf %[[SUB]] : tensor<16x16xf32> to tensor<16x16xf16>
// CHECK: %[[D:.*]] = tt.dot %[[L]], %arg2, {{.*}} : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
// CHECK: arith.truncf %[[D]]
// CHECK: tt.atomic_rmw fadd
// CHECK: %[[R:.*]] = arith.truncf %[[NEG]] : tensor<16x16xf32> to tensor<16x16xf16>
// CHECK: tt.dot %arg1, %[[R]], {{.*}} : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
// CHECK: %[[U:.*]] = tt.dot %[[L]], %arg1, {{.*}} : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
// CHECK: arith.addf {{.*}}, %[[U]] : tensor<16x16xf32>
// CHECK: tt.dot {{.*}} : tensor<16x16xf32> * tensor<16x16xf32>
// CHECK: scf.yield
// OFF-LABEL: tt.func @signed_dots(
// OFF-COUNT-3: tt.dot {{.*}} : tensor<16x16xf32> * tensor<16x16xf32>
tt.func @signed_dots(%p: !tt.ptr<f16>, %a: tensor<16x16xf16>, %b: tensor<16x16xf16>, %n: i32) -> tensor<16x16xf16> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %ptr = tt.splat %p : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>>
  %zero = arith.constant dense<0.0> : tensor<16x16xf32>
  %x = arith.extf %a : tensor<16x16xf16> to tensor<16x16xf32>
  %y = arith.extf %b : tensor<16x16xf16> to tensor<16x16xf32>
  %sub = arith.subf %zero, %x : tensor<16x16xf32>
  %neg = arith.negf %y : tensor<16x16xf32>
  %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%state = %x, %other = %b) -> (tensor<16x16xf32>, tensor<16x16xf16>) : i32 {
    %d = tt.dot %sub, %y, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
    %dl = arith.truncf %d : tensor<16x16xf32> to tensor<16x16xf16>
    %sl = arith.truncf %state : tensor<16x16xf32> to tensor<16x16xf16>
    %sum = arith.addf %sl, %dl : tensor<16x16xf16>
    %old = tt.atomic_rmw fadd, relaxed, gpu, %ptr, %sum : (tensor<16x16x!tt.ptr<f16>>, tensor<16x16xf16>) -> tensor<16x16xf16>
    %h = tt.dot %x, %neg, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
    %hl = arith.truncf %h : tensor<16x16xf32> to tensor<16x16xf16>
    %ht = tt.trans %hl {order = array<i32: 1, 0>} : tensor<16x16xf16> -> tensor<16x16xf16>
    %hw = arith.extf %ht : tensor<16x16xf16> to tensor<16x16xf32>
    %u = tt.dot %sub, %x, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
    %ul = arith.truncf %u : tensor<16x16xf32> to tensor<16x16xf16>
    %uw = arith.extf %ul : tensor<16x16xf16> to tensor<16x16xf32>
    %update = arith.addf %state, %uw : tensor<16x16xf32>
    %ns = arith.addf %update, %hw : tensor<16x16xf32>
    %out = tt.dot %y, %sub, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
    %ol = arith.truncf %out : tensor<16x16xf32> to tensor<16x16xf16>
    %next = arith.mulf %other, %ol : tensor<16x16xf16>
    scf.yield %ns, %next : tensor<16x16xf32>, tensor<16x16xf16>
  }
  tt.return %r#1 : tensor<16x16xf16>
}
