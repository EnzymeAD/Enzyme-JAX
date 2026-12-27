// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=tiles gradient-args=0,1,2 zeroed-args=0,1,2 gradient-grid=1,1,1 cuda-atomic-add=true" | FileCheck %s
// RUN: sed 's/f16/bf16/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=tiles gradient-args=0,1,2 zeroed-args=0,1,2 gradient-grid=1,1,1 cuda-atomic-add=true" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=tiles gradient-args=0,1,2 zeroed-args=0,1,2 gradient-grid=1,1,1" | FileCheck %s --check-prefix=PORTABLE
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=tiles gradient-args=0,1,2 gradient-grid=1,1,1 cuda-atomic-add=true" | FileCheck %s --check-prefix=ACCUM
// RUN: sed 's/32x32/64x64/g;s/1x32/1x64/g;s/32x1/64x1/g;s/32xi32/64xi32/g;s/dense<32>/dense<64>/;s/end = 32/end = 64/;s/constant 1024/constant 4096/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=tiles gradient-args=0,1,2 zeroed-args=0,1,2 gradient-grid=1,1,1 cuda-atomic-add=true" | FileCheck %s --check-prefix=PORTABLE

// Add positive zero only to already rounded values. The product might
// contract with an add and must keep the explicit zero normalization.
// CHECK-LABEL: tt.func public @tiles(
// CHECK: scf.for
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
// PORTABLE-LABEL: tt.func public @tiles(
// PORTABLE-COUNT-3: arith.cmpf oeq
// ACCUM-LABEL: tt.func public @tiles(
// ACCUM-COUNT-3: tt.elementwise_inline_asm
tt.func public @tiles(%a: !tt.ptr<f16>, %b: !tt.ptr<f16>, %c: !tt.ptr<f16>, %x: !tt.ptr<f32>, %y: !tt.ptr<f32>) {
  %scale = arith.constant dense<32> : tensor<32x1xi32>
  %r = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
  %rx = tt.expand_dims %r {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
  %ry = tt.expand_dims %r {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
  %s = arith.muli %rx, %scale : tensor<32x1xi32>
  %i = tt.broadcast %s : tensor<32x1xi32> -> tensor<32x32xi32>
  %j = tt.broadcast %ry : tensor<1x32xi32> -> tensor<32x32xi32>
  %lane = arith.addi %i, %j : tensor<32x32xi32>
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %stride = arith.constant 1024 : i32
  scf.for %iv = %c0 to %c2 step %c1 : i32 {
    %block = arith.muli %iv, %stride : i32
    %base = tt.splat %block : i32 -> tensor<32x32xi32>
    %index = arith.addi %base, %lane : tensor<32x32xi32>
    %xa = tt.splat %x : !tt.ptr<f32> -> tensor<32x32x!tt.ptr<f32>>
    %ya = tt.splat %y : !tt.ptr<f32> -> tensor<32x32x!tt.ptr<f32>>
    %xp = tt.addptr %xa, %index : tensor<32x32x!tt.ptr<f32>>, tensor<32x32xi32>
    %yp = tt.addptr %ya, %index : tensor<32x32x!tt.ptr<f32>>, tensor<32x32xi32>
    %xf = tt.load %xp : tensor<32x32x!tt.ptr<f32>>
    %yf = tt.load %yp : tensor<32x32x!tt.ptr<f32>>
    %u = arith.truncf %xf : tensor<32x32xf32> to tensor<32x32xf16>
    %v = arith.truncf %yf : tensor<32x32xf32> to tensor<32x32xf16>
    %sum = arith.addf %u, %v : tensor<32x32xf16>
    %prod = arith.mulf %u, %v : tensor<32x32xf16>
    %aa = tt.splat %a : !tt.ptr<f16> -> tensor<32x32x!tt.ptr<f16>>
    %ba = tt.splat %b : !tt.ptr<f16> -> tensor<32x32x!tt.ptr<f16>>
    %ca = tt.splat %c : !tt.ptr<f16> -> tensor<32x32x!tt.ptr<f16>>
    %ap = tt.addptr %aa, %index : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xi32>
    %bp = tt.addptr %ba, %index : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xi32>
    %cp = tt.addptr %ca, %index : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xi32>
    %ga = tt.atomic_rmw fadd, relaxed, gpu, %ap, %u : (tensor<32x32x!tt.ptr<f16>>, tensor<32x32xf16>) -> tensor<32x32xf16>
    %gb = tt.atomic_rmw fadd, relaxed, gpu, %bp, %sum : (tensor<32x32x!tt.ptr<f16>>, tensor<32x32xf16>) -> tensor<32x32xf16>
    %gc = tt.atomic_rmw fadd, relaxed, gpu, %cp, %prod : (tensor<32x32x!tt.ptr<f16>>, tensor<32x32xf16>) -> tensor<32x32xf16>
  }
  tt.return
}
