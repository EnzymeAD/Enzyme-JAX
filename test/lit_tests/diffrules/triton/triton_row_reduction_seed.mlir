// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=reduce_rows gradient-args=0 gradient-grid=2,1,1 cuda-atomic-add=true schedule-loop-loads=1" | FileCheck %s --implicit-check-not=tt.store
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=reduce_rows gradient-args=0 gradient-grid=2,1,1 cuda-atomic-add=true schedule-loop-loads=2" | FileCheck %s --check-prefix=PIN --implicit-check-not=tt.store
// RUN: sed 's/^!state = tensor<32xf32>/!state = tensor<32x32xf32>/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=reduce_rows gradient-args=0 gradient-grid=2,1,1 cuda-atomic-add=true schedule-loop-loads=1" | FileCheck %s --check-prefix=PIN --implicit-check-not=tt.store
// RUN: sed 's/tt.load %%ptr :/tt.load %%ptr {isVolatile = true} :/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=reduce_rows gradient-args=0 gradient-grid=2,1,1 cuda-atomic-add=true schedule-loop-loads=1" | FileCheck %s --check-prefix=KEEP

// Borrowing a disjoint seed in a single-stage row reduction needs neither
// a clear nor a volatile load. Preserve the barrier in every case.
// CHECK-LABEL: tt.func @reduce_rows(
// CHECK: scf.for
// CHECK: tt.load %{{[^ ]+}} : tensor<32x!tt.ptr<bf16>>
// CHECK-NEXT: gpu.barrier
// CHECK: "tt.reduce"
// PIN-LABEL: tt.func @reduce_rows(
// PIN: tt.load {{.*}}isVolatile = true
// PIN-NEXT: gpu.barrier
// KEEP-LABEL: tt.func @reduce_rows(
// KEEP: tt.load {{.*}}isVolatile = true
// KEEP-NEXT: gpu.barrier
// KEEP-NEXT: tt.store {{.*}}enzyme.dead_seed_clear
!state = tensor<32xf32>
tt.func @reduce_rows(%seed: !tt.ptr<bf16>, %init: !state) -> !state {
  %zero = arith.constant 0 : i32
  %tile = arith.constant 32 : i32
  %length = arith.constant 128 : i32
  %zeroes = arith.constant dense<0.0> : tensor<32xbf16>
  %pid = tt.get_program_id x : i32
  %base = arith.muli %pid, %length : i32
  %lanes = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
  %src = tt.splat %seed : !tt.ptr<bf16> -> tensor<32x!tt.ptr<bf16>>
  %result = scf.for %i = %zero to %length step %tile iter_args(%acc = %init) -> (!state) : i32 {
    %index = arith.addi %base, %i : i32
    %offset = tt.splat %index : i32 -> tensor<32xi32>
    %cols = arith.addi %offset, %lanes : tensor<32xi32>
    %ptr = tt.addptr %src, %cols : tensor<32x!tt.ptr<bf16>>, tensor<32xi32>
    %val = tt.load %ptr : tensor<32x!tt.ptr<bf16>>
    gpu.barrier
    tt.store %ptr, %zeroes {enzyme.dead_seed_clear} : tensor<32x!tt.ptr<bf16>>
    %row = arith.extf %val : tensor<32xbf16> to tensor<32xf32>
    %sum = "tt.reduce"(%row) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %add = arith.addf %a, %b : f32
      tt.reduce.return %add : f32
    }) : (tensor<32xf32>) -> f32
    %update = tt.splat %sum : f32 -> !state
    %next = arith.addf %acc, %update : !state
    scf.yield %next : !state
  }
  tt.return %result : !state
}
