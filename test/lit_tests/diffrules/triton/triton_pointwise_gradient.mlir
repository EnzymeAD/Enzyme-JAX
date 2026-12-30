// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=reverse gradient-args=0 gradient-grid=8,1,1 widen-gradient-sums=true" | FileCheck %s
// RUN: sed 's/bf16/f16/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=reverse gradient-args=0 gradient-grid=8,1,1 widen-gradient-sums=true" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=reverse gradient-args=0 gradient-grid=8,1,1" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=reverse gradient-args=1 gradient-grid=8,1,1 widen-gradient-sums=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  %%p =/s/ fastmath<fast>//' %s | enzymexlamlir-opt --enzyme-triton-opt="function=reverse gradient-args=0 gradient-grid=8,1,1 widen-gradient-sums=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  %%b =/s/ fastmath<fast>//' %s | enzymexlamlir-opt --enzyme-triton-opt="function=reverse gradient-args=0 gradient-grid=8,1,1 widen-gradient-sums=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  %%sum =/s/ fastmath<fast>//' %s | enzymexlamlir-opt --enzyme-triton-opt="function=reverse gradient-args=0 gradient-grid=8,1,1 widen-gradient-sums=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  %%old =/i\  tt.store %%obs, %%p : tensor<8x!tt.ptr<bf16>>' %s | enzymexlamlir-opt --enzyme-triton-opt="function=reverse gradient-args=0 gradient-grid=8,1,1 widen-gradient-sums=true" | FileCheck %s --check-prefix=KEEP

// Keep the strict primal square narrow. Reuse the same product twice,
// with a single rounding immediately before the gradient update.
// CHECK-LABEL: tt.func @reverse(
// CHECK: %[[X2:.*]] = arith.mulf %arg2, %arg2 : tensor<8x{{b?}}f16>
// CHECK-NOT: arith.truncf
// CHECK: %[[X:.*]] = arith.extf %[[X2]] : tensor<8x{{b?}}f16> to tensor<8xf32>
// CHECK: %[[P:.*]] = arith.mulf %arg3, %[[X]] fastmath<fast> : tensor<8xf32>
// CHECK: %[[A:.*]] = arith.addf %arg4, %[[P]] fastmath<fast> : tensor<8xf32>
// CHECK: %[[SUM:.*]] = arith.addf %[[A]], %[[P]] fastmath<fast> : tensor<8xf32>
// CHECK: %[[G:.*]] = arith.truncf %[[SUM]] : tensor<8xf32> to tensor<8x{{b?}}f16>
// CHECK: tt.atomic_rmw fadd, relaxed, gpu, %{{.*}}, %[[G]]
// KEEP-LABEL: tt.func @reverse(
// KEEP-COUNT-2: arith.truncf
// KEEP: arith.mulf {{.*}} : tensor<8xbf16>
// KEEP: arith.addf {{.*}} : tensor<8xbf16>
// KEEP: tt.atomic_rmw fadd, relaxed, gpu
tt.func @reverse(%base: !tt.ptr<bf16>, %other: !tt.ptr<bf16>, %x: tensor<8xbf16>, %u: tensor<8xf32>, %v: tensor<8xf32>) {
  %col = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %ptr = tt.splat %base : !tt.ptr<bf16> -> tensor<8x!tt.ptr<bf16>>
  %dx = tt.addptr %ptr, %col : tensor<8x!tt.ptr<bf16>>, tensor<8xi32>
  %obs = tt.splat %other : !tt.ptr<bf16> -> tensor<8x!tt.ptr<bf16>>
  %x2 = arith.mulf %x, %x : tensor<8xbf16>
  %a = arith.truncf %u fastmath<fast> : tensor<8xf32> to tensor<8xbf16>
  %b = arith.truncf %v fastmath<fast> : tensor<8xf32> to tensor<8xbf16>
  %p = arith.mulf %a, %x2 fastmath<fast> : tensor<8xbf16>
  %partial = arith.addf %b, %p fastmath<fast> : tensor<8xbf16>
  %sum = arith.addf %partial, %p fastmath<fast> : tensor<8xbf16>
  %old = tt.atomic_rmw fadd, relaxed, gpu, %dx, %sum : (tensor<8x!tt.ptr<bf16>>, tensor<8xbf16>) -> tensor<8xbf16>
  tt.return
}
