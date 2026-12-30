// REQUIRES: triton
// RUN: enzymexlamlir-opt --split-input-file %s --enzyme-triton-opt="polynomial-output-args=2,3" | FileCheck %s
// RUN: sed 's/f32/f64/g' %s | enzymexlamlir-opt --split-input-file --enzyme-triton-opt="polynomial-output-args=2,3" | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file %s --enzyme-triton-opt | FileCheck %s --check-prefix=KEEP

// The pure fourth powers already need both squares. Build x*x*y*y
// from those values instead of introducing another product x*y.
// CHECK-LABEL: tt.func @quartics(
// CHECK: %[[X:.*]] = tt.load
// CHECK: %[[Y:.*]] = tt.load
// CHECK: %[[XX:.*]] = arith.mulf %[[X]], %[[X]]
// CHECK: %[[X4:.*]] = arith.mulf %[[XX]], %[[XX]]
// CHECK: %[[YY:.*]] = arith.mulf %[[Y]], %[[Y]]
// CHECK: %[[BOTH:.*]] = arith.mulf %[[XX]], %[[YY]]
// CHECK: arith.mulf %[[BOTH]],
// CHECK: arith.mulf %[[YY]], %[[YY]]
// CHECK: arith.mulf %[[BOTH]],
// CHECK: tt.store
// CHECK: tt.store
// KEEP-LABEL: tt.func @quartics(
// KEEP: %[[X:.*]] = tt.load
// KEEP: %[[Y:.*]] = tt.load
// KEEP: arith.mulf %[[X]], %[[Y]]
tt.func @quartics(%xp: !tt.ptr<f32>, %yp: !tt.ptr<f32>, %s: !tt.ptr<f32>, %t: !tt.ptr<f32>) {
  %two = arith.constant dense<2.0> : tensor<16xf32>
  %three = arith.constant dense<3.0> : tensor<16xf32>
  %px = tt.splat %xp : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %py = tt.splat %yp : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %ps = tt.splat %s : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %pt = tt.splat %t : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %x = tt.load %px : tensor<16x!tt.ptr<f32>>
  %y = tt.load %py : tensor<16x!tt.ptr<f32>>
  %xx = arith.mulf %x, %x : tensor<16xf32>
  %yy = arith.mulf %y, %y : tensor<16xf32>
  %xy = arith.mulf %x, %y : tensor<16xf32>
  %a = arith.mulf %xx, %two : tensor<16xf32>
  %b = arith.mulf %xy, %three : tensor<16xf32>
  %c = arith.mulf %yy, %three : tensor<16xf32>
  %d = arith.mulf %xy, %two : tensor<16xf32>
  %x4 = arith.mulf %a, %xx : tensor<16xf32>
  %x2y2 = arith.mulf %b, %xy : tensor<16xf32>
  %y4 = arith.mulf %c, %yy : tensor<16xf32>
  %y2x2 = arith.mulf %d, %xy : tensor<16xf32>
  %left = arith.subf %x4, %x2y2 : tensor<16xf32>
  %right = arith.addf %y4, %y2x2 : tensor<16xf32>
  tt.store %ps, %left : tensor<16x!tt.ptr<f32>>
  tt.store %pt, %right : tensor<16x!tt.ptr<f32>>
  tt.return
}

// -----

// All nine degree-eight monomials use 17 products in the initial
// plan. Removing one would save only 2 of the estimated 43 reverse
// multiplications. Keep (x*y)^2 and its uses in the higher powers.
// CHECK-LABEL: tt.func @small_saving(
// CHECK: %[[X:.*]] = tt.load
// CHECK: %[[Y:.*]] = tt.load
// CHECK: %[[XY:.*]] = arith.mulf %[[X]], %[[Y]]
// CHECK: arith.mulf %[[XY]], %[[XY]]
tt.func @small_saving(%xp: !tt.ptr<f32>, %yp: !tt.ptr<f32>, %s: !tt.ptr<f32>, %t: !tt.ptr<f32>) {
  %two = arith.constant dense<2.0> : tensor<16xf32>
  %three = arith.constant dense<3.0> : tensor<16xf32>
  %px = tt.splat %xp : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %py = tt.splat %yp : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %ps = tt.splat %s : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %pt = tt.splat %t : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %x = tt.load %px : tensor<16x!tt.ptr<f32>>
  %y = tt.load %py : tensor<16x!tt.ptr<f32>>
  %x2 = arith.mulf %x, %x : tensor<16xf32>
  %x3 = arith.mulf %x2, %x : tensor<16xf32>
  %x4 = arith.mulf %x3, %x : tensor<16xf32>
  %x5 = arith.mulf %x4, %x : tensor<16xf32>
  %x6 = arith.mulf %x5, %x : tensor<16xf32>
  %x7 = arith.mulf %x6, %x : tensor<16xf32>
  %x8 = arith.mulf %x7, %x : tensor<16xf32>
  %y2 = arith.mulf %y, %y : tensor<16xf32>
  %y3 = arith.mulf %y2, %y : tensor<16xf32>
  %y4 = arith.mulf %y3, %y : tensor<16xf32>
  %y5 = arith.mulf %y4, %y : tensor<16xf32>
  %y6 = arith.mulf %y5, %y : tensor<16xf32>
  %y7 = arith.mulf %y6, %y : tensor<16xf32>
  %y8 = arith.mulf %y7, %y : tensor<16xf32>
  %term0 = arith.mulf %y8, %two : tensor<16xf32>
  %p1 = arith.mulf %x, %y7 : tensor<16xf32>
  %term1 = arith.mulf %p1, %three : tensor<16xf32>
  %p2 = arith.mulf %x2, %y6 : tensor<16xf32>
  %term2 = arith.mulf %p2, %two : tensor<16xf32>
  %p3 = arith.mulf %x3, %y5 : tensor<16xf32>
  %term3 = arith.mulf %p3, %three : tensor<16xf32>
  %p4 = arith.mulf %x4, %y4 : tensor<16xf32>
  %term4 = arith.mulf %p4, %two : tensor<16xf32>
  %p5 = arith.mulf %x5, %y3 : tensor<16xf32>
  %term5 = arith.mulf %p5, %three : tensor<16xf32>
  %p6 = arith.mulf %x6, %y2 : tensor<16xf32>
  %term6 = arith.mulf %p6, %two : tensor<16xf32>
  %p7 = arith.mulf %x7, %y : tensor<16xf32>
  %term7 = arith.mulf %p7, %three : tensor<16xf32>
  %term8 = arith.mulf %x8, %two : tensor<16xf32>
  %sum2 = arith.addf %term0, %term2 : tensor<16xf32>
  %sum3 = arith.addf %term1, %term3 : tensor<16xf32>
  %sum4 = arith.addf %sum2, %term4 : tensor<16xf32>
  %sum5 = arith.addf %sum3, %term5 : tensor<16xf32>
  %sum6 = arith.addf %sum4, %term6 : tensor<16xf32>
  %sum7 = arith.addf %sum5, %term7 : tensor<16xf32>
  %sum8 = arith.addf %sum6, %term8 : tensor<16xf32>
  tt.store %ps, %sum8 : tensor<16x!tt.ptr<f32>>
  tt.store %pt, %sum7 : tensor<16x!tt.ptr<f32>>
  tt.return
}
