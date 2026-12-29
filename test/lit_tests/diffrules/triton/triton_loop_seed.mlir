// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=read_rows gradient-args=0 gradient-grid=2,1,1 cuda-atomic-add=true" | FileCheck %s --implicit-check-not='tt.store {{.*}}enzyme.dead_seed_clear'
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=read_rows gradient-args=0 gradient-grid=2,1,1 cuda-atomic-add=true schedule-loop-loads=1" | FileCheck %s --implicit-check-not='tt.store {{.*}}enzyme.dead_seed_clear'
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=read_rows gradient-args=0 gradient-grid=2,1,1" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/ {enzyme.dead_seed_clear}//' %s | enzymexlamlir-opt --enzyme-triton-opt="function=read_rows gradient-args=0 gradient-grid=2,1,1 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%base, %%i :/%%base, %%zero :/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=read_rows gradient-args=0 gradient-grid=2,1,1 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%pid, %%length/%%pid, %%tile/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=read_rows gradient-args=0 gradient-grid=2,1,1 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/tt.load %%ptr :/tt.load %%ptr {isVolatile = true} :/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=read_rows gradient-args=0 gradient-grid=2,1,1 cuda-atomic-add=true" | FileCheck %s --check-prefix=VOLATILE
// RUN: sed '/^    gpu.barrier/d' %s | enzymexlamlir-opt --enzyme-triton-opt="function=read_rows gradient-args=0 gradient-grid=2,1,1 cuda-atomic-add=true" | FileCheck %s --check-prefix=PLAIN

// Each seed lane is consumed once. Leave the synchronization in place
// and keep the new read-only access on its original side of the barrier.
// CHECK-LABEL: tt.func @read_rows(
// CHECK: scf.for
// CHECK: tt.load {{.*}}isVolatile = true
// CHECK-NEXT: gpu.barrier
// CHECK-NEXT: tt.store {{.*}} : tensor<32x!tt.ptr<bf16>>
// CHECK-NEXT: }
// KEEP-LABEL: tt.func @read_rows(
// KEEP: %[[V:.*]] = tt.load %[[PTR:.*]] : tensor
// KEEP-NEXT: gpu.barrier
// KEEP-NEXT: tt.store %[[PTR]],
// KEEP: tt.store {{.*}}, %[[V]]
// VOLATILE-LABEL: tt.func @read_rows(
// VOLATILE: tt.load {{.*}}isVolatile = true
// VOLATILE-NEXT: gpu.barrier
// VOLATILE-NEXT: tt.store {{.*}}enzyme.dead_seed_clear
// PLAIN-LABEL: tt.func @read_rows(
// PLAIN: tt.load
// PLAIN-NEXT: tt.store {{.*}}enzyme.dead_seed_clear
tt.func @read_rows(%seed: !tt.ptr<bf16>, %out: !tt.ptr<bf16>) {
  %zero = arith.constant 0 : i32
  %tile = arith.constant 32 : i32
  %length = arith.constant 128 : i32
  %zeroes = arith.constant dense<0.0> : tensor<32xbf16>
  %pid = tt.get_program_id x : i32
  %base = arith.muli %pid, %length : i32
  %lanes = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
  %src = tt.splat %seed : !tt.ptr<bf16> -> tensor<32x!tt.ptr<bf16>>
  %dst = tt.splat %out : !tt.ptr<bf16> -> tensor<32x!tt.ptr<bf16>>
  scf.for %i = %zero to %length step %tile : i32 {
    %index = arith.addi %base, %i : i32
    %offset = tt.splat %index : i32 -> tensor<32xi32>
    %cols = arith.addi %offset, %lanes : tensor<32xi32>
    %ptr = tt.addptr %src, %cols : tensor<32x!tt.ptr<bf16>>, tensor<32xi32>
    %target = tt.addptr %dst, %cols : tensor<32x!tt.ptr<bf16>>, tensor<32xi32>
    %val = tt.load %ptr : tensor<32x!tt.ptr<bf16>>
    gpu.barrier
    tt.store %ptr, %zeroes {enzyme.dead_seed_clear} : tensor<32x!tt.ptr<bf16>>
    tt.store %target, %val : tensor<32x!tt.ptr<bf16>>
  }
  tt.return
}
