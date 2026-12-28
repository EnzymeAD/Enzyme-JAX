// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=row gradient-args=1 gradient-grid=32,1,1 noalias-args=0 cuda-atomic-add=true" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=row gradient-args=1 gradient-grid=32,1,1 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=inexact gradient-args=1 gradient-grid=32,1,1 noalias-args=0 cuda-atomic-add=true" | FileCheck %s --check-prefix=INEXACT

// Only mask the load. The gradient store must still cover inactive rows.
// CHECK-LABEL: tt.func @row(
// CHECK: %[[INF:.*]] = arith.constant dense<0xFF80> : tensor<16xbf16>
// CHECK: %[[MASK:.*]] = tt.splat %arg2 : i1 -> tensor<16xi1>
// CHECK: %[[X:.*]] = tt.load %{{.*}}, %[[MASK]], %[[INF]]
// CHECK: %[[Y:.*]] = arith.extf %[[X]]
// CHECK-NOT: arith.select
// CHECK: tt.store %{{.*}}, %[[Y]] :
// KEEP-LABEL: tt.func @row(
// KEEP: arith.select
tt.func @row(%p: !tt.ptr<bf16>, %grad: !tt.ptr<f32>, %valid: i1) {
  %s = tt.splat %p : !tt.ptr<bf16> -> tensor<16x!tt.ptr<bf16>>
  %r = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
  %base = tt.splat %grad : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %g = tt.addptr %base, %r : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
  %x = tt.load %s : tensor<16x!tt.ptr<bf16>>
  %v = arith.extf %x : tensor<16xbf16> to tensor<16xf32>
  %inf = arith.constant dense<0xFF800000> : tensor<16xf32>
  %m = tt.splat %valid : i1 -> tensor<16xi1>
  %selected = arith.select %m, %v, %inf : tensor<16xi1>, tensor<16xf32>
  tt.store %g, %selected : tensor<16x!tt.ptr<f32>>
  tt.return
}

// INEXACT-LABEL: tt.func @inexact(
// INEXACT: arith.select
tt.func @inexact(%p: !tt.ptr<bf16>, %grad: !tt.ptr<f32>, %valid: i1) -> tensor<16xf32> {
  %s = tt.splat %p : !tt.ptr<bf16> -> tensor<16x!tt.ptr<bf16>>
  %x = tt.load %s : tensor<16x!tt.ptr<bf16>>
  %v = arith.extf %x : tensor<16xbf16> to tensor<16xf32>
  %fill = arith.constant dense<1.0001> : tensor<16xf32>
  %m = tt.splat %valid : i1 -> tensor<16xi1>
  %selected = arith.select %m, %v, %fill : tensor<16xi1>, tensor<16xf32>
  tt.return %selected : tensor<16xf32>
}

