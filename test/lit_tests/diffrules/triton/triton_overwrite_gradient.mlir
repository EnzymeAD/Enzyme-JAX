// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=overwrite gradient-args=0 gradient-grid=4,1,1 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s
// RUN: sed 's/f32/f64/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=overwrite gradient-args=0 gradient-grid=4,1,1 cuda-atomic-add=true" | FileCheck %s --check-prefix=WIDE
// RUN: sed 's/constant 128 :/constant 64 :/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=overwrite gradient-args=0 gradient-grid=4,1,1 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/tt.store %%addr, %%zero, %%mask/tt.store %%addr, %%zero, %%other/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=overwrite gradient-args=0 gradient-grid=4,1,1 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/tt.store %%addr, %%zero, %%mask/tt.store %%addr, %%dy, %%mask/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=overwrite gradient-args=0 gradient-grid=4,1,1 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/fadd, relaxed/fadd, acq_rel/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=overwrite gradient-args=0 gradient-grid=4,1,1 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=overwrite gradient-args=0 gradient-grid=4,1,1 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=observed gradient-args=0 gradient-grid=1,1,1 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --check-prefix=OBSERVED

// The shadow holds a nonzero input seed. A unique pullback paired with a
// positive-zero clear can use the normal fresh-gradient store epilogue.
// CHECK-LABEL: tt.func @overwrite(
// CHECK: %[[P:.*]] = tt.addptr {{.*}} : tensor<128x!tt.ptr<f32>>
// CHECK: %[[SEED:.*]] = tt.load %[[P]], %arg2
// CHECK-NOT: tt.store
// CHECK: %[[DX:.*]] = arith.mulf %[[SEED]], %arg1
// CHECK: math.absf %[[DX]]
// CHECK: arith.cmpf olt
// CHECK: %[[FTZ:.*]] = arith.select
// CHECK-NEXT: tt.store %[[P]], %[[FTZ]], %arg2
// CHECK-NEXT: tt.return
// WIDE-LABEL: tt.func @overwrite(
// WIDE: tt.load
// WIDE-NOT: tt.store
// WIDE: arith.mulf
// WIDE: tt.bitcast
// WIDE: arith.select
// WIDE-NEXT: tt.store
// WIDE-NEXT: tt.return
// KEEP-LABEL: tt.func @overwrite(
// KEEP: tt.load
// KEEP: tt.store
// KEEP: tt.atomic_rmw
tt.func @overwrite(%grad: !tt.ptr<f32>, %coeff: tensor<128xf32>, %mask: tensor<128xi1>, %other: tensor<128xi1>) {
  %zero = arith.constant dense<0.0> : tensor<128xf32>
  %size = arith.constant 128 : i32
  %pid = tt.get_program_id x : i32
  %base = arith.muli %pid, %size : i32
  %start = tt.addptr %grad, %base : !tt.ptr<f32>, i32
  %ptr = tt.splat %start : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
  %i = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32>
  %addr = tt.addptr %ptr, %i : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
  %dy = tt.load %addr, %mask, %zero : tensor<128x!tt.ptr<f32>>
  tt.store %addr, %zero, %mask : tensor<128x!tt.ptr<f32>>
  %v = arith.mulf %dy, %coeff : tensor<128xf32>
  %a = tt.atomic_rmw fadd, relaxed, gpu, %addr, %v, %mask : (tensor<128x!tt.ptr<f32>>, tensor<128xf32>, tensor<128xi1>) -> tensor<128xf32>
  tt.return
}

// An intervening read of the cleared value precludes the fold.
// OBSERVED-LABEL: tt.func @observed(
// OBSERVED: tt.load
// OBSERVED: tt.store
// OBSERVED: tt.load
// OBSERVED: tt.atomic_rmw
tt.func @observed(%grad: !tt.ptr<f32>) -> tensor<128xf32> {
  %zero = arith.constant dense<0.0> : tensor<128xf32>
  %ptr = tt.splat %grad : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
  %i = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32>
  %addr = tt.addptr %ptr, %i : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
  %dy = tt.load %addr : tensor<128x!tt.ptr<f32>>
  tt.store %addr, %zero : tensor<128x!tt.ptr<f32>>
  %cleared = tt.load %addr : tensor<128x!tt.ptr<f32>>
  %a = tt.atomic_rmw fadd, relaxed, gpu, %addr, %dy : (tensor<128x!tt.ptr<f32>>, tensor<128xf32>) -> tensor<128xf32>
  tt.return %cleared : tensor<128xf32>
}
