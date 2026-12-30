// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=reverse reuse-saved-rsqrt=true gradient-args=1 gradient-grid=8,1,1 noalias-args=2 saved-output-args=2" | FileCheck %s --implicit-check-not=math.sqrt --implicit-check-not=arith.divf
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=reverse gradient-args=1 gradient-grid=8,1,1 noalias-args=2 saved-output-args=2" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=reverse reuse-saved-rsqrt=true noalias-args=2 saved-output-args=2" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/arith.constant 1.0/arith.constant 3.0/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=reverse reuse-saved-rsqrt=true gradient-args=1 gradient-grid=8,1,1 noalias-args=2 saved-output-args=2" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  %%slope =/s/ fastmath<fast>//' %s | enzymexlamlir-opt --enzyme-triton-opt="function=reverse reuse-saved-rsqrt=true gradient-args=1 gradient-grid=8,1,1 noalias-args=2 saved-output-args=2" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  %%again =/s/%%z/%%dy/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=reverse reuse-saved-rsqrt=true gradient-args=1 gradient-grid=8,1,1 noalias-args=2 saved-output-args=2" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  %%r =/s/ : f32/ fastmath<fast> : f32/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=reverse reuse-saved-rsqrt=true gradient-args=1 gradient-grid=8,1,1 noalias-args=2 saved-output-args=2" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/f32/f64/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=reverse reuse-saved-rsqrt=true gradient-args=1 gradient-grid=8,1,1 noalias-args=2 saved-output-args=2" | FileCheck %s --check-prefix=KEEP

// This is the guarded adjoint of 1 / sqrt(z). A nonzero FP32 z cannot
// produce an infinite reciprocal square root. Test both uses of r.
// CHECK-LABEL: tt.func @reverse(
// CHECK-DAG: %[[INF:.*]] = arith.constant 0x7F800000 : f32
// CHECK-DAG: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
// CHECK: %[[R:.*]] = tt.load
// CHECK: %[[A:.*]] = arith.mulf %arg3, %[[R]]
// CHECK: %[[B:.*]] = arith.mulf %[[A]],
// CHECK: %[[C:.*]] = arith.mulf %[[B]], %[[R]]
// CHECK: %[[G:.*]] = arith.mulf %[[C]], %[[R]]
// CHECK: %[[ABS:.*]] = math.absf %[[R]]
// CHECK: %[[TEST:.*]] = arith.cmpf oeq, %[[ABS]], %[[INF]]
// CHECK: %[[GUARD:.*]] = arith.select %[[TEST]], %[[ZERO]], %[[G]]
// CHECK: tt.return %[[R]], %[[GUARD]]
// KEEP-LABEL: tt.func @reverse(
// KEEP: math.sqrt
// KEEP: arith.divf
// KEEP: arith.select
tt.func @reverse(%z: f32, %dx: !tt.ptr<f32>, %rstd: !tt.ptr<f32>, %dy: f32) -> (f32, f32) {
  %pid = tt.get_program_id x : i32
  %p = tt.addptr %rstd, %pid : !tt.ptr<f32>, i32
  %zero = arith.constant 0.0 : f32
  %one = arith.constant 1.0 : f32
  %two = arith.constant 2.0 : f32
  %root = math.sqrt %z : f32
  %r = arith.divf %one, %root : f32
  tt.store %p, %r : !tt.ptr<f32>
  %a = arith.divf %dy, %root fastmath<fast> : f32
  %b = arith.divf %one, %root fastmath<fast> : f32
  %prod = arith.mulf %a, %b fastmath<fast> : f32
  %neg = arith.subf %zero, %prod fastmath<fast> : f32
  %test = arith.cmpf oeq, %z, %zero fastmath<fast> : f32
  %again = math.sqrt %z fastmath<fast> : f32
  %twice = arith.mulf %again, %two fastmath<fast> : f32
  %slope = arith.divf %neg, %twice fastmath<fast> : f32
  %grad = arith.select %test, %zero, %slope : f32
  tt.return %r, %grad : f32, f32
}
