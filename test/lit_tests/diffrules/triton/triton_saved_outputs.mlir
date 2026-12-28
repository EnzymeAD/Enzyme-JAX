// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --split-input-file --enzyme-triton-opt="function=reverse gradient-args=1 gradient-grid=8,1,1 noalias-args=2 saved-output-args=2" | FileCheck %s
// RUN: enzymexlamlir-opt %s --split-input-file --enzyme-triton-opt="function=reverse noalias-args=2 saved-output-args=2" | FileCheck %s --check-prefix=NO-GRID
// RUN: enzymexlamlir-opt %s --split-input-file --enzyme-triton-opt="function=reverse noalias-args=2" | FileCheck %s --check-prefix=ORDINARY
// RUN: not enzymexlamlir-opt %s --split-input-file --enzyme-triton-opt="function=reverse saved-output-args=2" 2>&1 | FileCheck %s --check-prefix=ALIASED
// ALIASED: expected a unique disjoint saved output at index 2

// The incoming seed is still applied. The adjoint's relaxed exponential
// can use the exact value stored by the original forward.
// CHECK-LABEL: tt.func @reverse(
// CHECK-NOT: math.exp
// CHECK: %[[Y:.*]] = tt.addptr %arg2,
// CHECK: %[[V:.*]] = tt.load %[[Y]]
// CHECK-NOT: tt.store
// CHECK: %[[D:.*]] = tt.load
// CHECK-NOT: math.exp
// CHECK: %[[P:.*]] = arith.mulf %[[D]], %[[V]]
// CHECK: tt.store %{{.*}}, %[[P]]
// NO-GRID-LABEL: tt.func @reverse(
// NO-GRID-NOT: tt.store
// NO-GRID: math.exp
// NO-GRID: tt.store
// ORDINARY-LABEL: tt.func @reverse(
// ORDINARY: math.exp
// ORDINARY: tt.store
// ORDINARY: tt.store
tt.func @reverse(%x: !tt.ptr<f32>, %dx: !tt.ptr<f32>, %y: !tt.ptr<f32>, %dy: !tt.ptr<f32>) {
  %i = tt.get_program_id x : i32
  %xp = tt.addptr %x, %i : !tt.ptr<f32>, i32
  %a = tt.load %xp : !tt.ptr<f32>
  %exp = math.exp %a : f32
  %yp = tt.addptr %y, %i : !tt.ptr<f32>, i32
  tt.store %yp, %exp : !tt.ptr<f32>
  %dyp = tt.addptr %dy, %i : !tt.ptr<f32>, i32
  %seed = tt.load %dyp : !tt.ptr<f32>
  %again = math.exp %a fastmath<fast> : f32
  %dxp = tt.addptr %dx, %i : !tt.ptr<f32>, i32
  %d = arith.mulf %seed, %again : f32
  tt.store %dxp, %d : !tt.ptr<f32>
  tt.return
}

// -----

// A narrow saved result must not stand in for a wide intermediate.
// CHECK-LABEL: tt.func @reverse(
// CHECK: %[[E:.*]] = math.exp
// CHECK-NOT: arith.truncf
// CHECK-NOT: tt.store
// CHECK: tt.return %[[E]]
tt.func @reverse(%x: f32, %dx: !tt.ptr<f32>, %y: !tt.ptr<bf16>) -> f32 {
  %i = tt.get_program_id x : i32
  %p = tt.addptr %y, %i : !tt.ptr<bf16>, i32
  %e = math.exp %x : f32
  %n = arith.truncf %e : f32 to bf16
  tt.store %p, %n : !tt.ptr<bf16>
  tt.return %e : f32
}

// -----

// No unique writer. Suppress the store but keep the live primal.
// CHECK-LABEL: tt.func @reverse(
// CHECK: %[[LIVE:.*]] = math.exp
// CHECK-NOT: tt.load
// CHECK-NOT: tt.store
// CHECK: tt.return %[[LIVE]]
tt.func @reverse(%x: f32, %dx: !tt.ptr<f32>, %y: !tt.ptr<f32>) -> f32 {
  %e = math.exp %x : f32
  tt.store %y, %e : !tt.ptr<f32>
  tt.return %e : f32
}

// -----

// Only the masked lanes are written, so reloading all lanes is unsafe.
// CHECK-LABEL: tt.func @reverse(
// CHECK: %[[LIVE:.*]] = math.exp
// CHECK-NOT: tt.load
// CHECK-NOT: tt.store
// CHECK: tt.return %[[LIVE]]
tt.func @reverse(%x: f32, %dx: !tt.ptr<f32>, %y: !tt.ptr<f32>, %valid: i1) -> f32 {
  %i = tt.get_program_id x : i32
  %p = tt.addptr %y, %i : !tt.ptr<f32>, i32
  %e = math.exp %x : f32
  tt.store %p, %e, %valid : !tt.ptr<f32>
  tt.return %e : f32
}
