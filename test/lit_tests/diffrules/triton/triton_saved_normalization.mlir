// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --split-input-file --enzyme-triton-opt="function=reverse reuse-saved-rsqrt=true gradient-args=1 gradient-grid=8,1,1 noalias-args=2,3 saved-output-args=2,3" | FileCheck %s
// RUN: enzymexlamlir-opt %s --split-input-file --enzyme-triton-opt="function=reverse reuse-saved-rsqrt=true noalias-args=2,3 saved-output-args=2,3" | FileCheck %s --check-prefix=NO-GRID
// RUN: enzymexlamlir-opt %s --split-input-file --enzyme-triton-opt="function=reverse gradient-args=1 gradient-grid=8,1,1 noalias-args=2,3 saved-output-args=2,3" | FileCheck %s --check-prefix=STRICT

// The forward stores the mean after using it to center the data. Its address
// is already available. The adjoint rematerializes a relaxed rsqrt.
// CHECK-LABEL: tt.func @reverse(
// CHECK-NOT: tt.reduce
// CHECK: %[[P:.*]] = tt.addptr %arg2,
// CHECK: %[[Q:.*]] = tt.addptr %arg3,
// CHECK: %[[M:.*]] = tt.load %[[P]]
// CHECK: %[[C:.*]] = arith.subf %arg4, %[[M]]
// CHECK: %[[R:.*]] = tt.load %[[Q]]
// CHECK-NOT: math.rsqrt
// CHECK-NOT: arith.divf
// CHECK: %[[S:.*]] = arith.mulf %arg5, %[[R]]
// CHECK: %[[T:.*]] = arith.mulf %[[S]],
// CHECK: %[[U:.*]] = arith.mulf %[[T]], %[[R]]
// CHECK: %[[D:.*]] = arith.mulf %[[U]], %[[R]]
// CHECK: tt.return %[[C]], %[[D]]
// STRICT-LABEL: tt.func @reverse(
// STRICT-NOT: tt.reduce
// STRICT: arith.divf
// NO-GRID-LABEL: tt.func @reverse(
// NO-GRID: "tt.reduce"
// NO-GRID: math.rsqrt
// NO-GRID: arith.divf
tt.func @reverse(%x: tensor<8xf32>, %dx: !tt.ptr<f32>, %mean: !tt.ptr<f32>, %rstd: !tt.ptr<f32>, %v: f32, %dy: f32) -> (f32, f32) {
  %i = tt.get_program_id x : i32
  %m = tt.addptr %mean, %i : !tt.ptr<f32>, i32
  %p = tt.addptr %rstd, %i : !tt.ptr<f32>, i32
  %sum = "tt.reduce"(%x) <{axis = 0 : i32}> ({
  ^bb0(%a: f32, %b: f32):
    %s = arith.addf %a, %b : f32
    tt.reduce.return %s : f32
  }) : (tensor<8xf32>) -> f32
  %n = arith.constant 8.0 : f32
  %mu = arith.divf %sum, %n : f32
  %c = arith.subf %v, %mu : f32
  %z = arith.mulf %c, %c : f32
  %r = math.rsqrt %z : f32
  tt.store %m, %mu : !tt.ptr<f32>
  tt.store %p, %r : !tt.ptr<f32>
  %again = math.rsqrt %z fastmath<fast> : f32
  %neg = arith.negf %again fastmath<fast> : f32
  %two = arith.constant 2.0 : f32
  %twice = arith.mulf %z, %two fastmath<fast> : f32
  %slope = arith.divf %neg, %twice fastmath<fast> : f32
  %result = arith.mulf %dy, %slope fastmath<fast> : f32
  tt.return %c, %result : f32, f32
}


// -----

// A strict division still needs its exact denominator.
// CHECK-LABEL: tt.func @reverse(
// CHECK: %[[R:.*]] = tt.load
// CHECK-NOT: math.rsqrt
// CHECK: arith.divf
// CHECK: tt.return
tt.func @reverse(%x: f32, %dx: !tt.ptr<f32>, %rstd: !tt.ptr<f32>, %other: !tt.ptr<f32>, %z: f32, %dy: f32) -> f32 {
  %i = tt.get_program_id x : i32
  %p = tt.addptr %rstd, %i : !tt.ptr<f32>, i32
  %q = tt.addptr %other, %i : !tt.ptr<f32>, i32
  %r = math.rsqrt %x : f32
  tt.store %p, %r : !tt.ptr<f32>
  tt.store %q, %x : !tt.ptr<f32>
  %neg = arith.negf %r fastmath<fast> : f32
  %two = arith.constant 2.0 : f32
  %twice = arith.mulf %x, %two fastmath<fast> : f32
  %slope = arith.divf %neg, %twice : f32
  %result = arith.mulf %dy, %slope fastmath<fast> : f32
  tt.return %result : f32
}

// -----

// The saved root and denominator must have the same input.
// CHECK-LABEL: tt.func @reverse(
// CHECK: %[[R:.*]] = tt.load
// CHECK-NOT: math.rsqrt
// CHECK: arith.divf
// CHECK: tt.return
tt.func @reverse(%x: f32, %dx: !tt.ptr<f32>, %rstd: !tt.ptr<f32>, %other: !tt.ptr<f32>, %z: f32, %dy: f32) -> f32 {
  %i = tt.get_program_id x : i32
  %p = tt.addptr %rstd, %i : !tt.ptr<f32>, i32
  %q = tt.addptr %other, %i : !tt.ptr<f32>, i32
  %r = math.rsqrt %x : f32
  tt.store %p, %r : !tt.ptr<f32>
  tt.store %q, %x : !tt.ptr<f32>
  %neg = arith.negf %r fastmath<fast> : f32
  %two = arith.constant 2.0 : f32
  %twice = arith.mulf %z, %two fastmath<fast> : f32
  %slope = arith.divf %neg, %twice fastmath<fast> : f32
  %result = arith.mulf %dy, %slope fastmath<fast> : f32
  tt.return %result : f32
}

// -----

// The incoming seed can itself use the saved result.
// CHECK-LABEL: tt.func @reverse(
// CHECK: %[[R:.*]] = tt.load
// CHECK-NOT: math.rsqrt
// CHECK-NOT: arith.divf
// CHECK: arith.mulf %[[R]], %[[R]]
// CHECK: tt.return
tt.func @reverse(%x: f32, %dx: !tt.ptr<f32>, %rstd: !tt.ptr<f32>, %other: !tt.ptr<f32>, %z: f32, %dy: f32) -> f32 {
  %i = tt.get_program_id x : i32
  %p = tt.addptr %rstd, %i : !tt.ptr<f32>, i32
  %q = tt.addptr %other, %i : !tt.ptr<f32>, i32
  %r = math.rsqrt %x : f32
  tt.store %p, %r : !tt.ptr<f32>
  tt.store %q, %x : !tt.ptr<f32>
  %neg = arith.negf %r fastmath<fast> : f32
  %two = arith.constant 2.0 : f32
  %twice = arith.mulf %x, %two fastmath<fast> : f32
  %slope = arith.divf %neg, %twice fastmath<fast> : f32
  %result = arith.mulf %r, %slope fastmath<fast> : f32
  tt.return %result : f32
}
