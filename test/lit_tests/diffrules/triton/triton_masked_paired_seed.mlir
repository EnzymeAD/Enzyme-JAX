// REQUIRES: triton
// RUN: sed '/%%narrow =/s/ fastmath<fast>//' %s | enzymexlamlir-opt --enzyme-triton-opt="function=masked gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true narrow-paired-dot-inputs=true" --cse | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=masked gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true narrow-paired-dot-inputs=true" --cse | FileCheck %s
// RUN: sed 's/f16/bf16/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=masked gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true narrow-paired-dot-inputs=true" --cse | FileCheck %s
// RUN: sed '/%%masked =/s/%%zero/%%scale/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=masked gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true narrow-paired-dot-inputs=true" --cse | FileCheck %s --check-prefix=KEEP
// RUN: sed '/%%other =/s/ fastmath<fast>//' %s | enzymexlamlir-opt --enzyme-triton-opt="function=masked gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true narrow-paired-dot-inputs=true" --cse | FileCheck %s --check-prefix=KEEP
// RUN: sed '/%%low =/s/%%seed/%%raw/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=masked gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true narrow-paired-dot-inputs=true" --cse | FileCheck %s --check-prefix=KEEP
// RUN: sed '/%%dy =/s/%%zero/%%scale/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=masked gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true narrow-paired-dot-inputs=true" --cse | FileCheck %s --check-prefix=KEEP
// RUN: sed '/%%ds = tt.atomic/d' %s | enzymexlamlir-opt --enzyme-triton-opt="function=masked gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true narrow-paired-dot-inputs=true" --cse | FileCheck %s --check-prefix=KEEP
// RUN: sed '/%%update =/s/%%carry/%%raw/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=masked gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true narrow-paired-dot-inputs=true" --cse | FileCheck %s --check-prefix=KEEP
// RUN: sed '/%%c = tt.atomic/s/relaxed/acq_rel/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=masked gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true narrow-paired-dot-inputs=true" --cse | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^    %%d = tt.atomic/c\    tt.store %%ptr, %%other : tensor<16x16x!tt.ptr<f32>>' %s | enzymexlamlir-opt --enzyme-triton-opt="function=masked gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true narrow-paired-dot-inputs=true" --cse | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=masked gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true" | FileCheck %s --check-prefix=KEEP

// The seed also feeds dY. Keep the mask on the FP32 product while
// differentiating the two scales, including the row sum across tiles.
// CHECK-LABEL: tt.func @masked(
// CHECK: %[[S:.*]] = arith.truncf %arg3
// CHECK: scf.for
// CHECK: %[[G:.*]] = tt.dot %[[S]], %arg1, {{.*}} : tensor<16x16x{{b?}}f16> * tensor<16x16x{{b?}}f16>
// CHECK-NOT: arith.truncf %[[G]]
// CHECK: %[[MASKED:.*]] = arith.select %arg6, %[[G]],
// CHECK: arith.mulf %[[MASKED]], %arg4
// CHECK: arith.mulf %[[MASKED]], %arg5
// KEEP-LABEL: tt.func @masked(
// KEEP: tt.dot {{.*}} : tensor<16x16xf32> * tensor<16x16xf32>
// KEEP: arith.truncf
// KEEP: arith.extf
tt.func @masked(%p: !tt.ptr<f32>, %a: tensor<16x16xf16>, %b: tensor<16x16xf16>, %seed: tensor<16x16xf32>, %scale: tensor<16x16xf32>, %raw: tensor<16x16xf32>, %valid: tensor<16x16xi1>, %end: i32) {
  %ptr = tt.splat %p : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>>
  %vec = tt.splat %p : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %zero = arith.constant dense<0.0> : tensor<16x16xf32>
  %start = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %low = arith.truncf %seed : tensor<16x16xf32> to tensor<16x16xf16>
  %out = scf.for %i = %start to %end step %one iter_args(%carry = %zero) -> (tensor<16x16xf32>) : i32 {
    %x = arith.extf %a : tensor<16x16xf16> to tensor<16x16xf32>
    %dot = tt.dot %seed, %x, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
    %lo = arith.truncf %dot : tensor<16x16xf32> to tensor<16x16xf16>
    %dy = tt.dot %b, %low, %zero : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
    %a0 = tt.atomic_rmw fadd, relaxed, gpu, %ptr, %dy : (tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>) -> tensor<16x16xf32>
    %wide = arith.extf %lo fastmath<fast> : tensor<16x16xf16> to tensor<16x16xf32>
    %masked = arith.select %valid, %wide, %zero : tensor<16x16xi1>, tensor<16x16xf32>
    %partial = arith.mulf %masked, %scale fastmath<fast> : tensor<16x16xf32>
    %other = arith.mulf %masked, %raw fastmath<fast> : tensor<16x16xf32>
    %db = arith.mulf %partial, %raw fastmath<fast> : tensor<16x16xf32>
    %total = arith.mulf %partial, %scale fastmath<fast> : tensor<16x16xf32>
    %update = arith.addf %carry, %total fastmath<fast> : tensor<16x16xf32>
    %narrow = arith.truncf %db fastmath<fast> : tensor<16x16xf32> to tensor<16x16xf16>
    %back = arith.extf %narrow : tensor<16x16xf16> to tensor<16x16xf32>
    %c = tt.atomic_rmw fadd, relaxed, gpu, %ptr, %back : (tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>) -> tensor<16x16xf32>
    %d = tt.atomic_rmw fadd, relaxed, gpu, %ptr, %other : (tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>) -> tensor<16x16xf32>
    scf.yield %update : tensor<16x16xf32>
  }
  %sum = "tt.reduce"(%out) <{axis = 1 : i32}> ({
  ^bb0(%l: f32, %r: f32):
    %s = arith.addf %l, %r : f32
    tt.reduce.return %s : f32
  }) : (tensor<16x16xf32>) -> tensor<16xf32>
  %ds = tt.atomic_rmw fadd, relaxed, gpu, %vec, %sum : (tensor<16x!tt.ptr<f32>>, tensor<16xf32>) -> tensor<16xf32>
  tt.return
}
