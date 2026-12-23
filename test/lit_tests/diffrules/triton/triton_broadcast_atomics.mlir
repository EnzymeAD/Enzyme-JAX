// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=norm gradient-args=0,1 gradient-grid=2048,1,1 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --check-prefix=NORM
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=norm gradient-args=0 gradient-grid=2048,1,1 zeroed-args=0 fp32-atomic-ftz=true" | FileCheck %s --check-prefix=WEIGHT
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=norm gradient-args=0,1 gradient-grid=1,1,1 zeroed-args=0,1 fp32-atomic-ftz=true" | FileCheck %s --check-prefix=SINGLE
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=keep gradient-args=0,1,2,3 gradient-grid=2,1,1 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP

// The 32 rows of a normalization tile share one weight and one bias per
// feature. Other programs still contribute to both gradients.
// NORM-LABEL: tt.func @norm(
// NORM: %[[DW:.*]] = tt.addptr
// NORM: %[[DB:.*]] = tt.addptr
// NORM: %[[SUM:.*]] = "tt.reduce"(%arg2) <{axis = 0 : i32}>
// NORM: arith.addf
// NORM: tt.reduce.return
// NORM: %[[ROW:.*]] = tt.expand_dims %[[SUM]] {axis = 0 : i32}
// NORM: tt.atomic_rmw fadd, relaxed, gpu, %[[DW]], %[[ROW]] : (tensor<1x64x!tt.ptr<f32>>, tensor<1x64xf32>)
// NORM: %[[SUM:.*]] = "tt.reduce"(%arg3) <{axis = 0 : i32}>
// NORM: %[[ROW:.*]] = tt.expand_dims %[[SUM]] {axis = 0 : i32}
// NORM: tt.atomic_rmw fadd, relaxed, gpu, %[[DB]], %[[ROW]], %arg4 : (tensor<1x64x!tt.ptr<f32>>, tensor<1x64xf32>, tensor<1x64xi1>)
// NORM-NEXT: tt.return
// WEIGHT-LABEL: tt.func @norm(
// WEIGHT: tt.atomic_rmw fadd, relaxed, gpu, {{.*}} : (tensor<1x64x!tt.ptr<f32>>
// WEIGHT: tt.atomic_rmw fadd, relaxed, gpu, {{.*}} : (tensor<32x64x!tt.ptr<f32>>
// SINGLE-LABEL: tt.func @norm(
// SINGLE-SAME: %arg0: !tt.ptr<f32> {enzyme.written_elements = 64 : i64}, %arg1: !tt.ptr<f32>,
// SINGLE-NOT: tt.atomic_rmw
// SINGLE: tt.store {{.*}} : tensor<1x64x!tt.ptr<f32>>
// SINGLE: tt.store {{.*}}, %arg4 : tensor<1x64x!tt.ptr<f32>>
// SINGLE-NEXT: tt.return
tt.func @norm(%dw: !tt.ptr<f32>, %db: !tt.ptr<f32>, %gw: tensor<32x64xf32>, %gb: tensor<32x64xf32>, %valid: tensor<1x64xi1>) {
  %cols = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
  %idx = tt.expand_dims %cols {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
  %w = tt.splat %dw : !tt.ptr<f32> -> tensor<1x64x!tt.ptr<f32>>
  %b = tt.splat %db : !tt.ptr<f32> -> tensor<1x64x!tt.ptr<f32>>
  %pw = tt.addptr %w, %idx : tensor<1x64x!tt.ptr<f32>>, tensor<1x64xi32>
  %pb = tt.addptr %b, %idx : tensor<1x64x!tt.ptr<f32>>, tensor<1x64xi32>
  %wi = tt.broadcast %pw : tensor<1x64x!tt.ptr<f32>> -> tensor<32x64x!tt.ptr<f32>>
  %bi = tt.broadcast %pb : tensor<1x64x!tt.ptr<f32>> -> tensor<32x64x!tt.ptr<f32>>
  %mask = tt.broadcast %valid : tensor<1x64xi1> -> tensor<32x64xi1>
  %a = tt.atomic_rmw fadd, relaxed, gpu, %wi, %gw : (tensor<32x64x!tt.ptr<f32>>, tensor<32x64xf32>) -> tensor<32x64xf32>
  %c = tt.atomic_rmw fadd, relaxed, gpu, %bi, %gb, %mask : (tensor<32x64x!tt.ptr<f32>>, tensor<32x64xf32>, tensor<32x64xi1>) -> tensor<32x64xf32>
  tt.return
}

// A row-dependent mask, an observed old value, a synchronizing atomic and a
// low-precision gradient each prevent the local FP32 sum.
// KEEP-LABEL: tt.func @keep(
// KEEP-NOT: "tt.reduce"
// KEEP-COUNT-3: tt.atomic_rmw {{.*}} : (tensor<4x8x!tt.ptr<f32>>
// KEEP: tt.atomic_rmw {{.*}} : (tensor<4x8x!tt.ptr<f16>>
// KEEP: tt.return
tt.func @keep(%a: !tt.ptr<f32>, %b: !tt.ptr<f32>, %c: !tt.ptr<f32>, %d: !tt.ptr<f16>, %rows: tensor<4x1xi1>, %g: tensor<4x8xf32>, %h: tensor<4x8xf16>) -> tensor<4x8xf32> {
  %pa = tt.splat %a : !tt.ptr<f32> -> tensor<1x8x!tt.ptr<f32>>
  %pb = tt.splat %b : !tt.ptr<f32> -> tensor<1x8x!tt.ptr<f32>>
  %pc = tt.splat %c : !tt.ptr<f32> -> tensor<1x8x!tt.ptr<f32>>
  %pd = tt.splat %d : !tt.ptr<f16> -> tensor<1x8x!tt.ptr<f16>>
  %ta = tt.broadcast %pa : tensor<1x8x!tt.ptr<f32>> -> tensor<4x8x!tt.ptr<f32>>
  %tb = tt.broadcast %pb : tensor<1x8x!tt.ptr<f32>> -> tensor<4x8x!tt.ptr<f32>>
  %tc = tt.broadcast %pc : tensor<1x8x!tt.ptr<f32>> -> tensor<4x8x!tt.ptr<f32>>
  %td = tt.broadcast %pd : tensor<1x8x!tt.ptr<f16>> -> tensor<4x8x!tt.ptr<f16>>
  %m = tt.broadcast %rows : tensor<4x1xi1> -> tensor<4x8xi1>
  %x = tt.atomic_rmw fadd, relaxed, gpu, %ta, %g, %m : (tensor<4x8x!tt.ptr<f32>>, tensor<4x8xf32>, tensor<4x8xi1>) -> tensor<4x8xf32>
  %old = tt.atomic_rmw fadd, relaxed, gpu, %tb, %g : (tensor<4x8x!tt.ptr<f32>>, tensor<4x8xf32>) -> tensor<4x8xf32>
  %y = tt.atomic_rmw fadd, acq_rel, gpu, %tc, %g : (tensor<4x8x!tt.ptr<f32>>, tensor<4x8xf32>) -> tensor<4x8xf32>
  %z = tt.atomic_rmw fadd, relaxed, gpu, %td, %h : (tensor<4x8x!tt.ptr<f16>>, tensor<4x8xf16>) -> tensor<4x8xf16>
  tt.return %old : tensor<4x8xf32>
}
