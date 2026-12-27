// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=vector gradient-args=0,1,2 zeroed-args=0,1,2 gradient-grid=1,1,1 cuda-atomic-add=true" | FileCheck %s
// RUN: sed 's/f16/bf16/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=vector gradient-args=0,1,2 zeroed-args=0,1,2 gradient-grid=1,1,1 cuda-atomic-add=true" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=vector gradient-args=0,1,2 zeroed-args=0,1,2 gradient-grid=1,1,1" | FileCheck %s --check-prefix=PORTABLE
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=vector gradient-args=0,1,2 gradient-grid=1,1,1 cuda-atomic-add=true" | FileCheck %s --check-prefix=ACCUM

// Add positive zero only to already rounded values. The product might
// contract with an add and must keep the explicit zero normalization.
// CHECK-LABEL: tt.func public @vector(
// CHECK: %[[X:.*]] = arith.truncf
// CHECK: %[[Y:.*]] = arith.truncf
// CHECK: %[[Z:.*]] = arith.addf %[[X]], %[[Y]]
// CHECK: %[[P:.*]] = arith.mulf %[[X]], %[[Y]]
// CHECK: %[[A:.*]] = arith.addf %[[X]], %{{.*}} :
// CHECK: tt.store {{.*}}, %[[A]]
// CHECK: %[[B:.*]] = arith.addf %[[Z]], %{{.*}} :
// CHECK: tt.store {{.*}}, %[[B]]
// CHECK: arith.cmpf oeq, %[[P]]
// CHECK: arith.select
// CHECK: tt.store
// PORTABLE-LABEL: tt.func public @vector(
// PORTABLE-COUNT-3: arith.cmpf oeq
// ACCUM-LABEL: tt.func public @vector(
// ACCUM-COUNT-3: tt.elementwise_inline_asm
tt.func public @vector(%a: !tt.ptr<f16>, %b: !tt.ptr<f16>, %c: !tt.ptr<f16>, %x: !tt.ptr<f32>, %y: !tt.ptr<f32>) {
  %index = tt.make_range {start = 0 : i32, end = 1024 : i32} : tensor<1024xi32>
  %xa = tt.splat %x : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
  %ya = tt.splat %y : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
  %xp = tt.addptr %xa, %index : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
  %yp = tt.addptr %ya, %index : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
  %xf = tt.load %xp : tensor<1024x!tt.ptr<f32>>
  %yf = tt.load %yp : tensor<1024x!tt.ptr<f32>>
  %u = arith.truncf %xf : tensor<1024xf32> to tensor<1024xf16>
  %v = arith.truncf %yf : tensor<1024xf32> to tensor<1024xf16>
  %sum = arith.addf %u, %v : tensor<1024xf16>
  %prod = arith.mulf %u, %v : tensor<1024xf16>
  %aa = tt.splat %a : !tt.ptr<f16> -> tensor<1024x!tt.ptr<f16>>
  %ba = tt.splat %b : !tt.ptr<f16> -> tensor<1024x!tt.ptr<f16>>
  %ca = tt.splat %c : !tt.ptr<f16> -> tensor<1024x!tt.ptr<f16>>
  %ap = tt.addptr %aa, %index : tensor<1024x!tt.ptr<f16>>, tensor<1024xi32>
  %bp = tt.addptr %ba, %index : tensor<1024x!tt.ptr<f16>>, tensor<1024xi32>
  %cp = tt.addptr %ca, %index : tensor<1024x!tt.ptr<f16>>, tensor<1024xi32>
  %ga = tt.atomic_rmw fadd, relaxed, gpu, %ap, %u : (tensor<1024x!tt.ptr<f16>>, tensor<1024xf16>) -> tensor<1024xf16>
  %gb = tt.atomic_rmw fadd, relaxed, gpu, %bp, %sum : (tensor<1024x!tt.ptr<f16>>, tensor<1024xf16>) -> tensor<1024xf16>
  %gc = tt.atomic_rmw fadd, relaxed, gpu, %cp, %prod : (tensor<1024x!tt.ptr<f16>>, tensor<1024xf16>) -> tensor<1024xf16>
  tt.return
}
