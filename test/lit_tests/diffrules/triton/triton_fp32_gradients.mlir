// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=gradients gradient-grid=2,1,1 gradient-args=1,2 fp32-gradient-args=1,2" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=gradients gradient-grid=2,1,1 gradient-args=1,2" | FileCheck %s --check-prefix=OFF
// RUN: not enzymexlamlir-opt %s --enzyme-triton-opt="function=gradients gradient-grid=2,1,1 gradient-args=1,2 fp32-gradient-args=0" 2>&1 | FileCheck %s --check-prefix=INDEX
// RUN: not enzymexlamlir-opt %s --enzyme-triton-opt="function=gradients gradient-grid=2,1,1 gradient-args=1,2 fp32-gradient-args=2,2" 2>&1 | FileCheck %s --check-prefix=INDEX
// RUN: not enzymexlamlir-opt %s --enzyme-triton-opt="function=seed gradient-grid=2,1,1 gradient-args=0 fp32-gradient-args=0" 2>&1 | FileCheck %s --check-prefix=SEED
// RUN: sed 's/tt.descriptor_reduce add/tt.descriptor_reduce min/' %s | not enzymexlamlir-opt --enzyme-triton-opt="function=gradients gradient-grid=2,1,1 gradient-args=2 fp32-gradient-args=2" 2>&1 | FileCheck %s --check-prefix=SEED
// RUN: not enzymexlamlir-opt %s --enzyme-triton-opt="function=used gradient-grid=2,1,1 gradient-args=0 fp32-gradient-args=0" 2>&1 | FileCheck %s --check-prefix=SEED
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=broadcast gradient-args=0 fp32-gradient-args=0 gradient-grid=8,1,1 widen-gradient-sums=true" | FileCheck %s --check-prefix=SUM
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=broadcast gradient-args=0 fp32-gradient-args=0 gradient-grid=8,1,1" | FileCheck %s --check-prefix=STRICT

// Preserve the input type and the value of a second use of the truncation.
// CHECK-LABEL: tt.func @gradients(%arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>
// CHECK: tt.make_tensor_descriptor %arg2, {{.*}} : <f32>, <16x16xf32>
// CHECK: %[[LOW:.*]] = arith.truncf %arg3
// CHECK: %[[P:.*]] = tt.splat %arg1 : !tt.ptr<f32>
// CHECK: tt.atomic_rmw fadd, relaxed, gpu, %[[P]], %arg3
// CHECK: tt.descriptor_reduce add, {{.*}}, %arg3 : !tt.tensordesc<16x16xf32>
// CHECK: tt.return %[[LOW]]
// OFF-LABEL: tt.func @gradients(%arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<f16>, %arg2: !tt.ptr<bf16>
// OFF: tt.atomic_rmw fadd, relaxed, gpu, {{.*}}tensor<16x16xf16>
// OFF: tt.descriptor_reduce add, {{.*}} : !tt.tensordesc<16x16xbf16>
// INDEX: expected a unique gradient argument for fp32-gradient-args
// SEED: FP32 gradient storage requires additive input gradients
tt.func @gradients(%x: !tt.ptr<bf16>, %dw: !tt.ptr<f16>, %dx: !tt.ptr<bf16>, %value: tensor<16x16xf32>) -> tensor<16x16xf16> {
  %c0 = arith.constant 0 : i32
  %c16 = arith.constant 16 : i32
  %unit = arith.constant 1 : i64
  %stride = arith.constant 16 : i64
  %desc = tt.make_tensor_descriptor %dx, [%c16, %c16], [%stride, %unit] : <bf16>, <16x16xbf16>
  %low = arith.truncf %value : tensor<16x16xf32> to tensor<16x16xf16>
  %p = tt.splat %dw : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>>
  %old = tt.atomic_rmw fadd, relaxed, gpu, %p, %low : (tensor<16x16x!tt.ptr<f16>>, tensor<16x16xf16>) -> tensor<16x16xf16>
  %tile = arith.truncf %value : tensor<16x16xf32> to tensor<16x16xbf16>
  tt.descriptor_reduce add, %desc[%c0, %c0], %tile : !tt.tensordesc<16x16xbf16>, tensor<16x16xbf16>
  tt.return %low : tensor<16x16xf16>
}

tt.func @seed(%d: !tt.ptr<bf16>) -> bf16 {
  %old = tt.load %d : !tt.ptr<bf16>
  tt.return %old : bf16
}

tt.func @used(%d: !tt.ptr<f16>, %v: f16) -> f16 {
  %old = tt.atomic_rmw fadd, relaxed, gpu, %d, %v : (!tt.ptr<f16>, f16) -> f16
  tt.return %old : f16
}

// Use the same local-sum policy as an explicit FP32 extension.
// SUM-LABEL: tt.func @broadcast
// SUM: %[[TERMS:.*]] = arith.extf %arg1 : tensor<4x8xbf16> to tensor<4x8xf32>
// SUM: %[[TOTAL:.*]] = "tt.reduce"(%[[TERMS]])
// SUM: arith.addf {{.*}} : f32
// SUM: tt.atomic_rmw fadd, relaxed, gpu, %{{.*}}, %[[TOTAL]]
// STRICT-LABEL: tt.func @broadcast
// STRICT: arith.addf {{.*}} : bf16
// STRICT: arith.extf {{.*}} : tensor<8xbf16> to tensor<8xf32>
tt.func @broadcast(%base: !tt.ptr<bf16>, %dy: tensor<4x8xbf16>) {
  %col = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %p = tt.splat %base : !tt.ptr<bf16> -> tensor<8x!tt.ptr<bf16>>
  %dx = tt.addptr %p, %col : tensor<8x!tt.ptr<bf16>>, tensor<8xi32>
  %s = "tt.reduce"(%dy) <{axis = 0 : i32}> ({
  ^bb0(%a: bf16, %b: bf16):
    %x = arith.addf %a, %b : bf16
    tt.reduce.return %x : bf16
  }) : (tensor<4x8xbf16>) -> tensor<8xbf16>
  %old = tt.atomic_rmw fadd, relaxed, gpu, %dx, %s : (tensor<8x!tt.ptr<bf16>>, tensor<8xbf16>) -> tensor<8xbf16>
  tt.return
}
