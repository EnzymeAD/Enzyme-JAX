// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=rows gradient-args=0 gradient-grid=16,1,1 fp32-atomic-ftz=true cuda-atomic-add=true reduce-uniform-atomics=true" | FileCheck %s
// RUN: sed 's/dense<197>/dense<391>/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=rows gradient-args=0 gradient-grid=16,1,1 fp32-atomic-ftz=true cuda-atomic-add=true reduce-uniform-atomics=true" | FileCheck %s --check-prefix=TWO
// RUN: sed 's/dense<197>/dense<61>/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=rows gradient-args=0 gradient-grid=16,1,1 fp32-atomic-ftz=true cuda-atomic-add=true reduce-uniform-atomics=true" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=rows gradient-args=0 gradient-grid=16777216,1,1 fp32-atomic-ftz=true cuda-atomic-add=true reduce-uniform-atomics=true" | FileCheck %s --check-prefix=KEEP

// Some programs cover two rows, others cover three. Leaders at the
// endpoints and midpoint see them all. An inactive first lane does not
// deactivate the group. Repeated keys must not count contributions twice.
tt.func @rows(%grad: !tt.ptr<f32>, %v: tensor<256xf32>, %mask: tensor<256xi1>) {
  %w = arith.constant 256 : i32
  %row = arith.constant dense<197> : tensor<256xi32>
  %n = arith.constant dense<5> : tensor<256xi32>
  %pid = tt.get_program_id x : i32
  %base = arith.muli %pid, %w : i32
  %a = tt.splat %base : i32 -> tensor<256xi32>
  %i = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32>
  %coord = arith.addi %a, %i : tensor<256xi32>
  %q = arith.divsi %coord, %row : tensor<256xi32>
  %key = arith.remsi %q, %n : tensor<256xi32>
  %b = tt.splat %grad : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
  %p = tt.addptr %b, %key : tensor<256x!tt.ptr<f32>>, tensor<256xi32>
  %out = tt.atomic_rmw fadd, relaxed, gpu, %p, %v, %mask : (tensor<256x!tt.ptr<f32>>, tensor<256xf32>, tensor<256xi1>) -> tensor<256xf32>
  tt.return
}
// CHECK-LABEL: tt.func @rows(
// CHECK: %[[MATCH:.*]] = arith.cmpi eq
// CHECK: %[[FIRST:.*]] = arith.andi %arg2, %[[MATCH]]
// CHECK: %[[EXCLUDE:.*]] = arith.cmpi ne
// CHECK: %[[REST:.*]] = arith.andi %arg2, %[[EXCLUDE]]
// CHECK: %[[A:.*]]:2 = "tt.reduce"({{.*}}, %[[FIRST]])
// CHECK: tt.atomic_rmw fadd, relaxed, gpu, {{.*}}, %[[A]]#0, %[[A]]#1 : (!tt.ptr<f32>, f32, i1)
// CHECK: %[[SECOND:.*]] = arith.andi %[[REST]],
// CHECK: %[[LAST:.*]] = arith.andi %[[REST]],
// CHECK: %[[B:.*]]:2 = "tt.reduce"({{.*}}, %[[SECOND]])
// CHECK: tt.atomic_rmw fadd, relaxed, gpu, {{.*}}, %[[B]]#0, %[[B]]#1 : (!tt.ptr<f32>, f32, i1)
// CHECK: %[[C:.*]]:2 = "tt.reduce"({{.*}}, %[[LAST]])
// CHECK: tt.atomic_rmw fadd, relaxed, gpu, {{.*}}, %[[C]]#0, %[[C]]#1 : (!tt.ptr<f32>, f32, i1)
// CHECK-NEXT: tt.return
// TWO-LABEL: tt.func @rows(
// TWO-COUNT-2: tt.atomic_rmw fadd, relaxed, gpu, {{.*}} : (!tt.ptr<f32>, f32, i1)
// TWO-NEXT: tt.return
// KEEP-LABEL: tt.func @rows(
// KEEP-NOT: tt.reduce
// KEEP: tt.atomic_rmw fadd, relaxed, gpu, {{.*}} : (tensor<256x!tt.ptr<f32>>, tensor<256xf32>, tensor<256xi1>)
// KEEP-NEXT: tt.return
