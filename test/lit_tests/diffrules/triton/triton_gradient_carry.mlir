// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=norm gradient-args=0 gradient-grid=8,1,1 widen-gradient-sums=true" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=norm gradient-args=0 gradient-grid=8,1,1" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/arith.addf %%p, %%dw fastmath<fast>/arith.addf %%p, %%dw/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=norm gradient-args=0 gradient-grid=8,1,1 widen-gradient-sums=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/dense<0.0>/dense<1.0>/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=norm gradient-args=0 gradient-grid=8,1,1 widen-gradient-sums=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/arith.mulf %%a, %%b/arith.mulf %%a, %%dw/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=norm gradient-args=0 gradient-grid=8,1,1 widen-gradient-sums=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  %%wide =/i\  tt.store %%out, %%result#1 : tensor<8x!tt.ptr<bf16>>' %s | enzymexlamlir-opt --enzyme-triton-opt="function=norm gradient-args=0 gradient-grid=8,1,1 widen-gradient-sums=true" | FileCheck %s --check-prefix=KEEP

// Keep the narrow multiply. Sum independent row contributions in the
// destination precision without changing the other loop carry.
// CHECK-LABEL: tt.func @norm(
// CHECK: %[[LOOP:.*]]:2 = scf.for {{.*}} -> (i32, tensor<8xf32>)
// CHECK: %[[P:.*]] = arith.mulf {{.*}} : tensor<8xbf16>
// CHECK: %[[V:.*]] = arith.extf %[[P]] : tensor<8xbf16> to tensor<8xf32>
// CHECK: arith.addf %[[V]], {{.*}} : tensor<8xf32>
// CHECK: scf.yield {{.*}} : i32, tensor<8xf32>
// CHECK: tt.atomic_rmw fadd, relaxed, gpu, %{{.*}}, %[[LOOP]]#1
// CHECK: tt.return %[[LOOP]]#0
// KEEP-LABEL: tt.func @norm(
// KEEP: scf.for {{.*}} -> (i32, tensor<8xbf16>)
// KEEP: arith.addf {{.*}} : tensor<8xbf16>
// KEEP: scf.yield {{.*}} : i32, tensor<8xbf16>
// KEEP: arith.extf {{.*}} : tensor<8xbf16> to tensor<8xf32>
tt.func @norm(%base: !tt.ptr<f32>, %out: tensor<8x!tt.ptr<bf16>>, %a: tensor<8xbf16>, %b: tensor<8xbf16>) -> i32 {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c8 = arith.constant 8 : i32
  %zero = arith.constant dense<0.0> : tensor<8xbf16>
  %col = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %ptr = tt.splat %base : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %dx = tt.addptr %ptr, %col : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %result:2 = scf.for %i = %c0 to %c8 step %c1 iter_args(%n = %c0, %dw = %zero) -> (i32, tensor<8xbf16>) : i32 {
    %p = arith.mulf %a, %b fastmath<fast> : tensor<8xbf16>
    %next = arith.addf %p, %dw fastmath<fast> : tensor<8xbf16>
    %count = arith.addi %n, %c1 : i32
    scf.yield %count, %next : i32, tensor<8xbf16>
  }
  %wide = arith.extf %result#1 fastmath<fast> : tensor<8xbf16> to tensor<8xf32>
  %old = tt.atomic_rmw fadd, relaxed, gpu, %dx, %wide : (tensor<8x!tt.ptr<f32>>, tensor<8xf32>) -> tensor<8xf32>
  tt.return %result#0 : i32
}
