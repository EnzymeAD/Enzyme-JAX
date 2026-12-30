// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=batched gradient-args=0 zeroed-args=0 gradient-grid=24,1,1 cuda-atomic-add=true reduce-uniform-atomics=true" | FileCheck %s --implicit-check-not=tt.reduce
// RUN: sed '/%%b = tt.atomic_rmw/d' %s | enzymexlamlir-opt --enzyme-triton-opt="function=batched gradient-args=0 zeroed-args=0 gradient-grid=24,1,1 cuda-atomic-add=true reduce-uniform-atomics=true" | FileCheck %s --check-prefix=SINGLE

// A small loop with multiple independent updates does not benefit from
// one full-block reduction and synchronization per update.
// CHECK-LABEL: tt.func @batched(
// CHECK: scf.for
// CHECK-COUNT-2: tt.atomic_rmw {{.*}} : (tensor<128x!tt.ptr<f64>>, tensor<128xf64>)
// SINGLE-LABEL: tt.func @batched(
// SINGLE: "tt.reduce"
// SINGLE: tt.atomic_rmw {{.*}} : (!tt.ptr<f64>, f64)
tt.func @batched(%grad: !tt.ptr<f64>, %v: tensor<128xf64>, %w: tensor<128xf64>) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c8 = arith.constant 8 : i32
  %c = arith.constant 128 : i32
  %width = arith.constant dense<256> : tensor<128xi32>
  %pid = tt.get_program_id x : i32
  %base = arith.muli %pid, %c : i32
  %lo = tt.splat %base : i32 -> tensor<128xi32>
  %i = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32>
  %off = arith.addi %lo, %i : tensor<128xi32>
  %row = arith.divsi %off, %width : tensor<128xi32>
  %ptr = tt.splat %grad : !tt.ptr<f64> -> tensor<128x!tt.ptr<f64>>
  scf.for %j = %c0 to %c8 step %c1 : i32 {
    %col = tt.splat %j : i32 -> tensor<128xi32>
    %slot = arith.addi %row, %col : tensor<128xi32>
    %p = tt.addptr %ptr, %slot : tensor<128x!tt.ptr<f64>>, tensor<128xi32>
    %q = tt.addptr %p, %width : tensor<128x!tt.ptr<f64>>, tensor<128xi32>
    %a = tt.atomic_rmw fadd, relaxed, gpu, %p, %v : (tensor<128x!tt.ptr<f64>>, tensor<128xf64>) -> tensor<128xf64>
    %b = tt.atomic_rmw fadd, relaxed, gpu, %q, %w : (tensor<128x!tt.ptr<f64>>, tensor<128xf64>) -> tensor<128xf64>
  }
  tt.return
}
