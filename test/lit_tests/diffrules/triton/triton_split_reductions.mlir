// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=triangle noalias-args=2 gradient-args=0,1 gradient-grid=8,1,1 zeroed-args=1 cuda-atomic-add=true tensor-core-reduce=true" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=triangle noalias-args=2 gradient-args=0,1 gradient-grid=8,2,1 zeroed-args=0,1 tensor-core-reduce=true" | FileCheck %s --check-prefix=RACE
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=triangle gradient-args=0,1 gradient-grid=8,1,1 zeroed-args=0,1 tensor-core-reduce=true" | FileCheck %s --check-prefix=RACE
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=clear noalias-args=1 gradient-args=0 gradient-grid=8,1,1 zeroed-args=0 tensor-core-reduce=true" | FileCheck %s --check-prefix=CLEAR

// q visits j <= q. Program j now accumulates both gradients over q >= j.
// The two updates share a single seed load. Only dK needs an initial load.
// CHECK-LABEL: tt.func @triangle(
// CHECK-SAME: %arg0: !tt.ptr<f16>, %arg1: !tt.ptr<f16> {enzyme.written_elements = 32 : i64}
// CHECK: %[[P:.*]] = tt.get_program_id x
// CHECK: %[[N:.*]] = tt.get_num_programs x
// CHECK: %[[OLD:.*]] = tt.load %[[K:.*]] :
// CHECK-NOT: tt.load
// CHECK: %[[BOTH:.*]]:2 = scf.for %[[Q:.*]] = %[[P]] to %[[N]] step {{.*}} iter_args({{.*}} = %[[OLD]],
// CHECK: tt.addptr %arg2, %[[Q]]
// CHECK: tt.load
// CHECK-NOT: tt.load
// CHECK: arith.addf
// CHECK: arith.addf
// CHECK-NOT: tt.atomic_rmw
// CHECK: scf.yield
// CHECK: tt.store %[[K]], %[[BOTH]]#0
// CHECK: tt.store {{.*}}, %[[BOTH]]#1
// CHECK: tt.return
// RACE-LABEL: tt.func @triangle(
// RACE-NOT: enzyme.written_elements
// RACE-NOT: tt.get_num_programs
// RACE-COUNT-2: tt.atomic_rmw
// RACE: tt.return
tt.func @triangle(%dk: !tt.ptr<f16>, %dv: !tt.ptr<f16>, %seed: !tt.ptr<f16>) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  %q = tt.get_program_id x : i32
  %end = arith.addi %q, %c1 : i32
  %lane = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
  %s = tt.addptr %seed, %q : !tt.ptr<f16>, i32
  %x = tt.load %s : !tt.ptr<f16>
  %a = tt.splat %x : f16 -> tensor<4xf16>
  scf.for %j = %c0 to %end step %c1 : i32 {
    %offset = arith.muli %j, %c4 : i32
    %k = tt.addptr %dk, %offset : !tt.ptr<f16>, i32
    %v = tt.addptr %dv, %offset : !tt.ptr<f16>, i32
    %ks = tt.splat %k : !tt.ptr<f16> -> tensor<4x!tt.ptr<f16>>
    %vs = tt.splat %v : !tt.ptr<f16> -> tensor<4x!tt.ptr<f16>>
    %pk = tt.addptr %ks, %lane : tensor<4x!tt.ptr<f16>>, tensor<4xi32>
    %pv = tt.addptr %vs, %lane : tensor<4x!tt.ptr<f16>>, tensor<4xi32>
    %b = arith.negf %a : tensor<4xf16>
    %u = tt.atomic_rmw fadd, relaxed, gpu, %pk, %a : (tensor<4x!tt.ptr<f16>>, tensor<4xf16>) -> tensor<4xf16>
    %w = tt.atomic_rmw fadd, relaxed, gpu, %pv, %b : (tensor<4x!tt.ptr<f16>>, tensor<4xf16>) -> tensor<4xf16>
  }
  tt.return
}

// A seed cleared in the original sweep would race with cross-program reads.
// CLEAR-LABEL: tt.func @clear(
// CLEAR: tt.load
// CLEAR: tt.store
// CLEAR-NOT: tt.get_num_programs
// CLEAR: tt.atomic_rmw
// CLEAR: tt.return
tt.func @clear(%dk: !tt.ptr<f16>, %seed: !tt.ptr<f16>) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %zero = arith.constant 0.0 : f16
  %q = tt.get_program_id x : i32
  %end = arith.addi %q, %c1 : i32
  %s = tt.addptr %seed, %q : !tt.ptr<f16>, i32
  %x = tt.load %s : !tt.ptr<f16>
  tt.store %s, %zero : !tt.ptr<f16>
  %a = tt.splat %x : f16 -> tensor<1xf16>
  scf.for %j = %c0 to %end step %c1 : i32 {
    %k = tt.addptr %dk, %j : !tt.ptr<f16>, i32
    %pk = tt.splat %k : !tt.ptr<f16> -> tensor<1x!tt.ptr<f16>>
    %u = tt.atomic_rmw fadd, relaxed, gpu, %pk, %a : (tensor<1x!tt.ptr<f16>>, tensor<1xf16>) -> tensor<1xf16>
  }
  tt.return
}

// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=reverse gradient-args=0 gradient-grid=8,1,1 gradient-constants=1,32 zeroed-args=0 tensor-core-reduce=true" | FileCheck %s --check-prefix=PAIR
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=reverse gradient-args=0 gradient-grid=8,1,1 gradient-constants=1,24 zeroed-args=0 tensor-core-reduce=true" | FileCheck %s --check-prefix=CLIP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=reverse gradient-args=0 gradient-grid=8,1,1 zeroed-args=0 tensor-core-reduce=true" | FileCheck %s --check-prefix=CLIP

// Each program owns four elements in two reversed subtiles. The second
// loop traverses the preceding tiles in reverse. A shorter clipped prefix
// invalidates this schedule even when the addresses themselves are affine.
// PAIR-LABEL: tt.func @reverse(
// PAIR-SAME: enzyme.written_elements = 31 : i64
// PAIR: scf.for %[[R:.*]] =
// PAIR-NOT: tt.atomic_rmw
// PAIR: %[[P:.*]] = tt.get_program_id x
// PAIR: %[[N:.*]] = tt.get_num_programs x
// PAIR: %[[FIRST:.*]] = arith.addi %[[P]],
// PAIR: %[[RES:.*]] = scf.for %[[Q:.*]] = %[[FIRST]] to %[[N]]
// PAIR: %[[BLOCK:.*]] = arith.subi %[[Q]], %[[FIRST]]
// PAIR: %[[START:.*]] = arith.muli %[[BLOCK]],
// PAIR: arith.addi %[[START]], %[[R]]
// PAIR: arith.extsi
// PAIR: arith.addf
// PAIR: scf.yield
// PAIR: tt.store {{.*}}, %[[RES]],
// PAIR-NOT: tt.atomic_rmw
// PAIR: tt.return
// CLIP-LABEL: tt.func @reverse(
// CLIP-NOT: enzyme.written_elements
// CLIP-NOT: tt.get_num_programs
// CLIP-COUNT-2: tt.atomic_rmw
// CLIP: tt.return
tt.func @reverse(%dst: !tt.ptr<bf16>, %n: i32, %x: tensor<2xbf16>) {
  %c0 = arith.constant 0 : i32
  %c2 = arith.constant 2 : i32
  %c4 = arith.constant 4 : i32
  %zero = arith.constant 0 : i64
  %two = arith.constant 2 : i64
  %q = tt.get_program_id x : i32
  %base = arith.muli %q, %c4 : i32
  %end = arith.minsi %base, %n : i32
  %bound = arith.extsi %end : i32 to i64
  %lane = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
  %limit = arith.constant dense<31> : tensor<2xi32>
  %d = tt.splat %dst : !tt.ptr<bf16> -> tensor<2x!tt.ptr<bf16>>
  scf.for %r = %c0 to %c4 step %c2 : i32 {
    %last = arith.addi %base, %c2 : i32
    %j = arith.subi %last, %r : i32
    %start = tt.splat %j : i32 -> tensor<2xi32>
    %off = arith.addi %start, %lane : tensor<2xi32>
    %mask = arith.cmpi slt, %off, %limit : tensor<2xi32>
    %ptr = tt.addptr %d, %off : tensor<2x!tt.ptr<bf16>>, tensor<2xi32>
    %u = tt.atomic_rmw fadd, relaxed, gpu, %ptr, %x, %mask : (tensor<2x!tt.ptr<bf16>>, tensor<2xbf16>, tensor<2xi1>) -> tensor<2xbf16>
  }
  %lanes = arith.extsi %lane : tensor<2xi32> to tensor<2xi64>
  %tail = arith.extsi %limit : tensor<2xi32> to tensor<2xi64>
  scf.for %i = %zero to %bound step %two : i64 {
    %last = arith.subi %bound, %two : i64
    %j = arith.subi %last, %i : i64
    %start = tt.splat %j : i64 -> tensor<2xi64>
    %off = arith.addi %start, %lanes : tensor<2xi64>
    %mask = arith.cmpi slt, %off, %tail : tensor<2xi64>
    %ptr = tt.addptr %d, %off : tensor<2x!tt.ptr<bf16>>, tensor<2xi64>
    %v = arith.sitofp %off : tensor<2xi64> to tensor<2xbf16>
    %u = tt.atomic_rmw fadd, relaxed, gpu, %ptr, %v, %mask : (tensor<2x!tt.ptr<bf16>>, tensor<2xbf16>, tensor<2xi1>) -> tensor<2xbf16>
  }
  tt.return
}

// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=folded gradient-args=0 gradient-grid=8,1,1 cuda-atomic-add=true tensor-core-reduce=true" | FileCheck %s --check-prefix=FOLDED
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=shifted gradient-args=0 gradient-grid=8,1,1 cuda-atomic-add=true tensor-core-reduce=true" | FileCheck %s --check-prefix=SHIFTED

// Equal tile sizes leave the diagonal outside the loop. Include it once,
// even on the last program where the suffix is empty.
// FOLDED-LABEL: tt.func @folded(
// FOLDED-NOT: tt.atomic_rmw
// FOLDED: %[[N:.*]] = tt.get_num_programs x
// FOLDED: %[[FIRST:.*]] = arith.addi
// FOLDED: %[[OLD:.*]] = tt.load %[[PTR:.*]] :
// FOLDED: %[[INIT:.*]] = arith.addf %[[OLD]], %arg1
// FOLDED: %[[R:.*]] = scf.for {{.*}} = %[[FIRST]] to %[[N]] step {{.*}} iter_args({{.*}} = %[[INIT]])
// FOLDED-NOT: tt.atomic_rmw
// FOLDED: tt.store %[[PTR]], %[[R]]
// FOLDED: tt.return
tt.func @folded(%dst: !tt.ptr<f16>, %x: tensor<1xf16>, %y: tensor<1xf16>) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %q = tt.get_program_id x : i32
  %base = tt.addptr %dst, %q : !tt.ptr<f16>, i32
  %diag = tt.splat %base : !tt.ptr<f16> -> tensor<1x!tt.ptr<f16>>
  %d = tt.atomic_rmw fadd, relaxed, gpu, %diag, %x : (tensor<1x!tt.ptr<f16>>, tensor<1xf16>) -> tensor<1xf16>
  scf.for %j = %c0 to %q step %c1 : i32 {
    %p = tt.addptr %dst, %j : !tt.ptr<f16>, i32
    %ptr = tt.splat %p : !tt.ptr<f16> -> tensor<1x!tt.ptr<f16>>
    %v = tt.atomic_rmw fadd, relaxed, gpu, %ptr, %y : (tensor<1x!tt.ptr<f16>>, tensor<1xf16>) -> tensor<1xf16>
  }
  tt.return
}

// SHIFTED-LABEL: tt.func @shifted(
// SHIFTED: tt.atomic_rmw
// SHIFTED: scf.for
// SHIFTED: tt.atomic_rmw
// SHIFTED: tt.return
tt.func @shifted(%dst: !tt.ptr<f16>, %x: tensor<1xf16>) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %q = tt.get_program_id x : i32
  %next = arith.addi %q, %c1 : i32
  %base = tt.addptr %dst, %next : !tt.ptr<f16>, i32
  %diag = tt.splat %base : !tt.ptr<f16> -> tensor<1x!tt.ptr<f16>>
  %d = tt.atomic_rmw fadd, relaxed, gpu, %diag, %x : (tensor<1x!tt.ptr<f16>>, tensor<1xf16>) -> tensor<1xf16>
  scf.for %j = %c0 to %q step %c1 : i32 {
    %p = tt.addptr %dst, %j : !tt.ptr<f16>, i32
    %ptr = tt.splat %p : !tt.ptr<f16> -> tensor<1x!tt.ptr<f16>>
    %v = tt.atomic_rmw fadd, relaxed, gpu, %ptr, %x : (tensor<1x!tt.ptr<f16>>, tensor<1xf16>) -> tensor<1xf16>
  }
  tt.return
}
