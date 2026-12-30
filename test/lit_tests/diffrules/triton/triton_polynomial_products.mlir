// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="polynomial-output-args=2,3" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="polynomial-output-args=2" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="polynomial-output-args=0,2,3" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/tt.load %%px :/tt.load %%px {isVolatile = true} :/' %s | enzymexlamlir-opt --enzyme-triton-opt="polynomial-output-args=2,3" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/tt.store %%pt, %%right/tt.store %%pt, %%b/' %s | enzymexlamlir-opt --enzyme-triton-opt="polynomial-output-args=2,3" | FileCheck %s --check-prefix=KEEP

// Both columns contain x^2 y^2. The pullback will accumulate the
// scaled seeds before it differentiates this shared product.
// CHECK-LABEL: tt.func @project(
// CHECK: %[[X:.*]] = tt.load
// CHECK: %[[Y:.*]] = tt.load
// CHECK: %[[XY:.*]] = arith.mulf %[[X]], %[[Y]]
// CHECK: %[[TERM:.*]] = arith.mulf %[[XY]], %[[XY]]
// CHECK: %[[S:.*]] = arith.mulf %[[TERM]],
// CHECK: %[[T:.*]] = arith.mulf %[[TERM]],
// CHECK-NOT: arith.mulf
// CHECK: tt.store {{.*}}, %[[S]]
// CHECK: tt.store {{.*}}, %[[T]]
// KEEP-LABEL: tt.func @project(
// KEEP: %[[X:.*]] = tt.load
// KEEP: %[[Y:.*]] = tt.load
// KEEP: %[[CX:.*]] = arith.mulf %[[X]], %cst
// KEEP: arith.mulf %[[CX]], %[[Y]]
tt.func @project(%xp: !tt.ptr<f32>, %yp: !tt.ptr<f32>,
                 %s: !tt.ptr<f32>, %t: !tt.ptr<f32>) {
  %two = arith.constant dense<2.0> : tensor<16xf32>
  %three = arith.constant dense<3.0> : tensor<16xf32>
  %px = tt.splat %xp : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %py = tt.splat %yp : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %ps = tt.splat %s : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %pt = tt.splat %t : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %x = tt.load %px : tensor<16x!tt.ptr<f32>>
  %y = tt.load %py : tensor<16x!tt.ptr<f32>>
  %cx = arith.mulf %x, %two : tensor<16xf32>
  %a = arith.mulf %cx, %y : tensor<16xf32>
  %b = arith.mulf %a, %x : tensor<16xf32>
  %left = arith.mulf %b, %y : tensor<16xf32>
  %cy = arith.mulf %y, %three : tensor<16xf32>
  %d = arith.mulf %cy, %x : tensor<16xf32>
  %e = arith.mulf %d, %y : tensor<16xf32>
  %right = arith.mulf %e, %x : tensor<16xf32>
  tt.store %ps, %left : tensor<16x!tt.ptr<f32>>
  tt.store %pt, %right : tensor<16x!tt.ptr<f32>>
  tt.return
}
