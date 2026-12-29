// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --split-input-file --enzyme-triton-opt="function=reverse gradient-args=0 gradient-grid=8,1,1 widen-gradient-sums=true" | FileCheck %s
// RUN: enzymexlamlir-opt %s --split-input-file --enzyme-triton-opt="function=reverse gradient-args=0 gradient-grid=8,1,1" | FileCheck %s --check-prefix=STRICT
// RUN: enzymexlamlir-opt %s --split-input-file --enzyme-triton-opt="function=reverse gradient-args=1 gradient-grid=8,1,1 widen-gradient-sums=true" | FileCheck %s --check-prefix=STRICT

// A broadcast in the primal becomes a local sum followed by an update
// shared by several programs. Use the gradient buffer's precision.
// CHECK-LABEL: tt.func @reverse(
// CHECK: %[[TERMS:.*]] = arith.extf %arg2 : tensor<4x8xbf16> to tensor<4x8xf32>
// CHECK: %[[TOTAL:.*]] = "tt.reduce"(%[[TERMS]])
// CHECK: arith.addf {{.*}} : f32
// CHECK: tt.atomic_rmw fadd, relaxed, gpu, %{{.*}}, %[[TOTAL]]
// STRICT-LABEL: tt.func @reverse(
// STRICT: arith.addf {{.*}} : bf16
// STRICT: arith.extf {{.*}} : tensor<8xbf16> to tensor<8xf32>
tt.func @reverse(%base: !tt.ptr<f32>, %other: !tt.ptr<f32>, %dy: tensor<4x8xbf16>) {
  %col = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %p = tt.splat %base : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %dx = tt.addptr %p, %col : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %s = "tt.reduce"(%dy) <{axis = 0 : i32}> ({
  ^bb0(%a: bf16, %b: bf16):
    %x = arith.addf %a, %b : bf16
    tt.reduce.return %x : bf16
  }) : (tensor<4x8xbf16>) -> tensor<8xbf16>
  %e = tt.expand_dims %s {axis = 0 : i32} : tensor<8xbf16> -> tensor<1x8xbf16>
  %s2 = "tt.reduce"(%e) <{axis = 0 : i32}> ({
  ^bb0(%a: bf16, %b: bf16):
    %x = arith.addf %a, %b : bf16
    tt.reduce.return %x : bf16
  }) : (tensor<1x8xbf16>) -> tensor<8xbf16>
  %d = arith.extf %s2 fastmath<fast> : tensor<8xbf16> to tensor<8xf32>
  %old = tt.atomic_rmw fadd, relaxed, gpu, %dx, %d : (tensor<8x!tt.ptr<f32>>, tensor<8xf32>) -> tensor<8xf32>
  tt.return
}

// -----

// Do not change an observed sum, a non-add reduction or a strict cast.
// CHECK-LABEL: tt.func @reverse(
// CHECK: "tt.reduce"
// CHECK: arith.addf {{.*}} : f16
// CHECK: "tt.reduce"
// CHECK: arith.maximumf {{.*}} : f16
// CHECK: "tt.reduce"
// CHECK: arith.addf {{.*}} : f16
// CHECK-COUNT-3: arith.extf {{.*}} : f16 to f32
// CHECK: tt.return
tt.func @reverse(%dx: !tt.ptr<f32>, %other: !tt.ptr<f32>, %a: tensor<8xf16>, %b: tensor<8xf16>) -> f16 {
  %sum = "tt.reduce"(%a) <{axis = 0 : i32}> ({
  ^bb0(%x: f16, %y: f16):
    %r = arith.addf %x, %y : f16
    tt.reduce.return %r : f16
  }) : (tensor<8xf16>) -> f16
  %max = "tt.reduce"(%a) <{axis = 0 : i32}> ({
  ^bb0(%x: f16, %y: f16):
    %r = arith.maximumf %x, %y : f16
    tt.reduce.return %r : f16
  }) : (tensor<8xf16>) -> f16
  %strict = "tt.reduce"(%b) <{axis = 0 : i32}> ({
  ^bb0(%x: f16, %y: f16):
    %r = arith.addf %x, %y : f16
    tt.reduce.return %r : f16
  }) : (tensor<8xf16>) -> f16
  %d0 = arith.extf %sum fastmath<fast> : f16 to f32
  %d1 = arith.extf %max fastmath<fast> : f16 to f32
  %d2 = arith.extf %strict : f16 to f32
  %old0 = tt.atomic_rmw fadd, relaxed, gpu, %dx, %d0 : (!tt.ptr<f32>, f32) -> f32
  %old1 = tt.atomic_rmw fadd, relaxed, gpu, %dx, %d1 : (!tt.ptr<f32>, f32) -> f32
  %old2 = tt.atomic_rmw fadd, relaxed, gpu, %dx, %d2 : (!tt.ptr<f32>, f32) -> f32
  tt.return %sum : f16
}
