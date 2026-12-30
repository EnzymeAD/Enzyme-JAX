// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="polynomial-output-args=2,3" | FileCheck %s
// RUN: sed 's/f32/f64/g' %s | enzymexlamlir-opt --enzyme-triton-opt="polynomial-output-args=2,3" | FileCheck %s
// RUN: sed 's/arith.subf/arith.addf/g; s/arith.addf %%y3/arith.subf %%y3/' %s | enzymexlamlir-opt --enzyme-triton-opt="polynomial-output-args=2,3" | FileCheck %s --check-prefix=SUM
// RUN: sed 's/<-3.0>/<-3.000001>/' %s | enzymexlamlir-opt --enzyme-triton-opt="polynomial-output-args=2,3" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/arith.subf/arith.addf/g' %s | enzymexlamlir-opt --enzyme-triton-opt="polynomial-output-args=2,3" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="polynomial-output-args=2" | FileCheck %s --check-prefix=KEEP

// Share the difference of two monomials across projections with different
// scales. The second column reverses term order and uses a signed literal.
// CHECK-LABEL: tt.func @project(
// CHECK: %[[DIFF:.*]] = arith.subf
// CHECK: %[[S:.*]] = arith.mulf %[[DIFF]],
// CHECK: %[[T:.*]] = arith.mulf %[[DIFF]],
// CHECK: tt.store {{.*}}, %[[S]]
// CHECK: tt.store {{.*}}, %[[T]]
// SUM-LABEL: tt.func @project(
// SUM: %[[BOTH:.*]] = arith.addf
// SUM: arith.mulf %[[BOTH]],
// SUM: arith.mulf %[[BOTH]],
// KEEP-LABEL: tt.func @project(
// KEEP: arith.{{addf|subf}}
// KEEP: arith.{{addf|subf}}
// KEEP: tt.store
tt.func @project(%xp: !tt.ptr<f32>, %yp: !tt.ptr<f32>, %s: !tt.ptr<f32>, %t: !tt.ptr<f32>) {
  %two = arith.constant dense<2.0> : tensor<16xf32>
  %three = arith.constant dense<3.0> : tensor<16xf32>
  %minus = arith.constant dense<-3.0> : tensor<16xf32>
  %px = tt.splat %xp : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %py = tt.splat %yp : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %ps = tt.splat %s : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %pt = tt.splat %t : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %x = tt.load %px : tensor<16x!tt.ptr<f32>>
  %y = tt.load %py : tensor<16x!tt.ptr<f32>>
  %xx = arith.mulf %x, %x : tensor<16xf32>
  %yy = arith.mulf %y, %y : tensor<16xf32>
  %a = arith.mulf %xx, %two : tensor<16xf32>
  %b = arith.mulf %yy, %two : tensor<16xf32>
  %c = arith.mulf %xx, %three : tensor<16xf32>
  %d = arith.mulf %yy, %minus : tensor<16xf32>
  %x2 = arith.mulf %a, %xx : tensor<16xf32>
  %y2 = arith.mulf %b, %yy : tensor<16xf32>
  %x3 = arith.mulf %c, %xx : tensor<16xf32>
  %y3 = arith.mulf %d, %yy : tensor<16xf32>
  %left = arith.subf %x2, %y2 : tensor<16xf32>
  %right = arith.addf %y3, %x3 : tensor<16xf32>
  tt.store %ps, %left : tensor<16x!tt.ptr<f32>>
  tt.store %pt, %right : tensor<16x!tt.ptr<f32>>
  tt.return
}
