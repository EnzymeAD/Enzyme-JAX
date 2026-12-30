// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=paired gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true narrow-paired-dot-inputs=true" | FileCheck %s
// RUN: sed 's/f16/bf16/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=paired gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true narrow-paired-dot-inputs=true" | FileCheck %s
// RUN: sed 's/ fastmath<fast>//g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=paired gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true narrow-paired-dot-inputs=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/%%low =/s/%%seed/%%scale/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=paired gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true narrow-paired-dot-inputs=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/%%db =/s/ fastmath<fast>//' %s | enzymexlamlir-opt --enzyme-triton-opt="function=paired gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true narrow-paired-dot-inputs=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/%%a0 = tt.atomic/d' %s | enzymexlamlir-opt --enzyme-triton-opt="function=paired gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true narrow-paired-dot-inputs=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/%%s = tt.atomic/d' %s | enzymexlamlir-opt --enzyme-triton-opt="function=paired gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true narrow-paired-dot-inputs=true" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=paired tensor-core-reduce=true narrow-paired-dot-inputs=true" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=paired gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true" | FileCheck %s --check-prefix=KEEP

// The adjoint of A @ (B * scale) already multiplies the rounded seed
// into the transpose of the scaled B. Both product-rule terms can use
// the FP32 result of A.T @ rounded_seed.
// CHECK-LABEL: tt.func @paired(
// CHECK: tt.dot {{.*}} : tensor<16x16x{{b?}}f16> * tensor<16x16x{{b?}}f16>
// CHECK: %[[G:.*]] = tt.dot %arg1, {{.*}} : tensor<16x16x{{b?}}f16> * tensor<16x16x{{b?}}f16> -> tensor<16x16xf32>
// CHECK-NOT: arith.truncf %[[G]]
// CHECK: arith.mulf %[[G]], %arg4
// CHECK: arith.mulf %[[G]], %arg5
// KEEP-LABEL: tt.func @paired(
// KEEP: tt.dot {{.*}} : tensor<16x16xf32> * tensor<16x16xf32>
// KEEP: arith.truncf
// KEEP: arith.extf
tt.func @paired(%p: !tt.ptr<f32>, %a: tensor<16x16xf16>, %b: tensor<16x16xf16>, %seed: tensor<16x16xf32>, %scale: tensor<16x16xf32>, %raw: tensor<16x16xf32>) {
  %ptr = tt.splat %p : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>>
  %zero = arith.constant dense<0.0> : tensor<16x16xf32>
  %low = arith.truncf %seed : tensor<16x16xf32> to tensor<16x16xf16>
  %da = tt.dot %low, %b, %zero : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
  %x = arith.extf %a : tensor<16x16xf16> to tensor<16x16xf32>
  %dot = tt.dot %x, %seed, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
  %lo = arith.truncf %dot : tensor<16x16xf32> to tensor<16x16xf16>
  %wide = arith.extf %lo fastmath<fast> : tensor<16x16xf16> to tensor<16x16xf32>
  %db = arith.mulf %wide, %scale fastmath<fast> : tensor<16x16xf32>
  %ds = arith.mulf %wide, %raw fastmath<fast> : tensor<16x16xf32>
  %a0 = tt.atomic_rmw fadd, relaxed, gpu, %ptr, %da : (tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>) -> tensor<16x16xf32>
  %b0 = tt.atomic_rmw fadd, relaxed, gpu, %ptr, %db : (tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>) -> tensor<16x16xf32>
  %s = tt.atomic_rmw fadd, relaxed, gpu, %ptr, %ds : (tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>) -> tensor<16x16xf32>
  tt.return
}
