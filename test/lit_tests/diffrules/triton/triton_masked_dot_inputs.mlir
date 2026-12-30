// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=masked gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true" | FileCheck %s
// RUN: sed 's/f16/bf16/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=masked gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true" | FileCheck %s
// RUN: sed 's/ fastmath<fast>//g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=masked gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%mask, %%wide, %%zero/%%mask, %%wide, %%x/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=masked gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%x, %%y, %%zero/%%x, %%full, %%zero/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=masked gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=masked tensor-core-reduce=true" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=masked gradient-args=0 gradient-grid=2,1,1" | FileCheck %s --check-prefix=KEEP

// A causal score pullback masks a product of promoted inputs before
// scaling it. Keep the explicit rounding of the masked contribution.
// CHECK-LABEL: tt.func @masked(
// CHECK: %[[D:.*]] = tt.dot %arg1, %arg2, {{.*}} : tensor<16x16x{{b?}}f16> * tensor<16x16x{{b?}}f16> -> tensor<16x16xf32>
// CHECK: %[[N:.*]] = arith.truncf %[[D]]
// CHECK: %[[E:.*]] = arith.extf %[[N]]
// CHECK: %[[M:.*]] = arith.select %arg3, %[[E]],
// CHECK: arith.mulf %[[M]], %arg4
// CHECK: tt.atomic_rmw fadd
// KEEP-LABEL: tt.func @masked(
// KEEP: tt.dot {{.*}} : tensor<16x16xf32> * tensor<16x16xf32>
// KEEP: arith.truncf
// KEEP: arith.extf
// KEEP: arith.select
tt.func @masked(%p: !tt.ptr<f32>, %a: tensor<16x16xf16>, %b: tensor<16x16xf16>, %mask: tensor<16x16xi1>, %full: tensor<16x16xf32>) {
  %ptr = tt.splat %p : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>>
  %zero = arith.constant dense<0.0> : tensor<16x16xf32>
  %x = arith.extf %a : tensor<16x16xf16> to tensor<16x16xf32>
  %y = arith.extf %b : tensor<16x16xf16> to tensor<16x16xf32>
  %dot = tt.dot %x, %y, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
  %lo = arith.truncf %dot : tensor<16x16xf32> to tensor<16x16xf16>
  %wide = arith.extf %lo fastmath<fast> : tensor<16x16xf16> to tensor<16x16xf32>
  %tile = arith.select %mask, %wide, %zero : tensor<16x16xi1>, tensor<16x16xf32>
  %grad = arith.mulf %tile, %full : tensor<16x16xf32>
  %old = tt.atomic_rmw fadd, relaxed, gpu, %ptr, %grad : (tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>) -> tensor<16x16xf32>
  tt.return
}
