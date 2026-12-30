// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=broadcast gradient-args=0 gradient-grid=32,1,1 gradient-constants=1,0 fp32-atomic-ftz=true cuda-atomic-add=true reduce-uniform-atomics=true" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=broadcast gradient-args=0 gradient-grid=32,1,1 gradient-constants=1,16 fp32-atomic-ftz=true cuda-atomic-add=true reduce-uniform-atomics=true" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=broadcast gradient-args=0 gradient-grid=32,1,1 fp32-atomic-ftz=true cuda-atomic-add=true reduce-uniform-atomics=true" | FileCheck %s --check-prefix=KEEP

// Multiplied after extension to i64. The stride argument remains in the ABI.
tt.func @broadcast(%grad: !tt.ptr<f32>, %stride: i32, %v: tensor<256xf32>) {
  %lane = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32>
  %i = arith.extsi %lane : tensor<256xi32> to tensor<256xi64>
  %wide = arith.extsi %stride : i32 to i64
  %s = tt.splat %wide : i64 -> tensor<256xi64>
  %offset = arith.muli %i, %s : tensor<256xi64>
  %b = tt.splat %grad : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
  %p = tt.addptr %b, %offset : tensor<256x!tt.ptr<f32>>, tensor<256xi64>
  %out = tt.atomic_rmw fadd, relaxed, gpu, %p, %v : (tensor<256x!tt.ptr<f32>>, tensor<256xf32>) -> tensor<256xf32>
  tt.return
}
// CHECK-LABEL: tt.func @broadcast(%arg0: !tt.ptr<f32>, %arg1: i32
// CHECK: %[[SUM:.*]] = "tt.reduce"(%arg2)
// CHECK: tt.atomic_rmw fadd, relaxed, gpu, %arg0, %[[SUM]] : (!tt.ptr<f32>, f32)
// CHECK-NEXT: tt.return
// KEEP-LABEL: tt.func @broadcast(
// KEEP-NOT: tt.reduce
// KEEP: tt.atomic_rmw fadd, relaxed, gpu, {{.*}} : (tensor<256x!tt.ptr<f32>>, tensor<256xf32>)
// KEEP-NEXT: tt.return
