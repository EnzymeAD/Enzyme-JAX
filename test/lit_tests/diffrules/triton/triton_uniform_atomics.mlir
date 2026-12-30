// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=uniform gradient-args=0 gradient-grid=32,1,1 fp32-atomic-ftz=true cuda-atomic-add=true reduce-uniform-atomics=true" | FileCheck %s --check-prefix=UNIFORM
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=uniform gradient-args=0 gradient-grid=32,1,1 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=uniform gradient-args=0 gradient-grid=16777217,1,1 fp32-atomic-ftz=true cuda-atomic-add=true reduce-uniform-atomics=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/dense<128>/dense<127>/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=uniform gradient-args=0 gradient-grid=32,1,1 fp32-atomic-ftz=true cuda-atomic-add=true reduce-uniform-atomics=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/fadd, relaxed/fadd, acq_rel/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=uniform gradient-args=0 gradient-grid=32,1,1 fp32-atomic-ftz=true cuda-atomic-add=true reduce-uniform-atomics=true" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=wide gradient-args=0 zeroed-args=0 gradient-grid=12,1,1 cuda-atomic-add=true reduce-uniform-atomics=true" | FileCheck %s --check-prefix=WIDE
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=wide gradient-args=0 gradient-grid=12,1,1 cuda-atomic-add=true reduce-uniform-atomics=true" | FileCheck %s --check-prefix=ACCUM
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=scatter gradient-args=0,1 gradient-grid=12,1,1 fp32-atomic-ftz=true cuda-atomic-add=true reduce-uniform-atomics=true" | FileCheck %s --check-prefix=SCATTER
// RUN: sed 's/dense<128>/dense<16>/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=uniform gradient-args=0 gradient-grid=32,1,1 fp32-atomic-ftz=true cuda-atomic-add=true reduce-uniform-atomics=true" | FileCheck %s --check-prefix=GROUP
// RUN: sed 's/dense<128>/dense<16>/;s/dense<2>/dense<1>/;s/start = 0 : i32, end = 128/start = 1 : i32, end = 129/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=uniform gradient-args=0 gradient-grid=32,1,1 fp32-atomic-ftz=true cuda-atomic-add=true reduce-uniform-atomics=true" | FileCheck %s --check-prefix=KEEP

// Four distinct rows in a tile. The start of each 32-lane group
// determines its address. An unaligned 16-lane row must not fold.
// GROUP-LABEL: tt.func @uniform(
// GROUP: tt.make_range {{.*}} : tensor<4xi32>
// GROUP: %[[ADDR:.*]] = tt.addptr {{.*}} : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
// GROUP: %[[V:.*]] = arith.select %arg3, %arg2,
// GROUP: %[[T:.*]] = tt.reshape %[[V]] : tensor<128xf32> -> tensor<4x32xf32>
// GROUP: %[[M:.*]] = tt.reshape %arg3 : tensor<128xi1> -> tensor<4x32xi1>
// GROUP: %[[SUM:.*]]:2 = "tt.reduce"(%[[T]], %[[M]])
// GROUP-SAME: axis = 1
// GROUP: add.rn.ftz.f32
// GROUP: arith.ori
// GROUP: tt.reduce.return
// GROUP: tt.atomic_rmw fadd, relaxed, gpu, %[[ADDR]], %[[SUM]]#0, %[[SUM]]#1 : (tensor<4x!tt.ptr<f32>>, tensor<4xf32>, tensor<4xi1>)
// GROUP-NEXT: tt.return

// Each pair of programs shares a row. The runtime stride and arbitrary
// mask do not affect this proof. Keep a single guarded update, even if the
// first lane is inactive. Do not assume wrapping i32 arithmetic is affine.
// UNIFORM-LABEL: tt.func @uniform(
// UNIFORM-NOT: tt.make_range
// UNIFORM: arith.muli {{.*}}, %arg1 : i32
// UNIFORM: %[[P:.*]] = tt.addptr %arg0, {{.*}} : !tt.ptr<f32>, i32
// UNIFORM: %[[V:.*]] = arith.select %arg3, %arg2,
// UNIFORM: %[[SUM:.*]]:2 = "tt.reduce"(%[[V]], %arg3)
// UNIFORM: add.rn.ftz.f32
// UNIFORM: arith.ori
// UNIFORM: tt.reduce.return
// UNIFORM: tt.atomic_rmw fadd, relaxed, gpu, %[[P]], %[[SUM]]#0, %[[SUM]]#1 : (!tt.ptr<f32>, f32, i1)
// UNIFORM-NEXT: tt.return
// KEEP-LABEL: tt.func @uniform(
// KEEP-NOT: tt.reduce
// KEEP: tt.atomic_rmw {{.*}} : (tensor<128x!tt.ptr<f32>>, tensor<128xf32>, tensor<128xi1>)
// KEEP-NEXT: tt.return
tt.func @uniform(%grad: !tt.ptr<f32>, %stride: i32, %v: tensor<128xf32>, %valid: tensor<128xi1>) {
  %c = arith.constant 128 : i32
  %pair = arith.constant dense<2> : tensor<128xi32>
  %width = arith.constant dense<128> : tensor<128xi32>
  %pid = tt.get_program_id x : i32
  %base = arith.muli %pid, %c : i32
  %lo = tt.splat %base : i32 -> tensor<128xi32>
  %i = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32>
  %offset = arith.addi %lo, %i : tensor<128xi32>
  %pixel = arith.divsi %offset, %pair : tensor<128xi32>
  %row = arith.divsi %pixel, %width : tensor<128xi32>
  %s = tt.splat %stride : i32 -> tensor<128xi32>
  %idx = arith.muli %row, %s : tensor<128xi32>
  %ptr = tt.splat %grad : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
  %p = tt.addptr %ptr, %idx : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
  %a = tt.atomic_rmw fadd, relaxed, gpu, %p, %v, %valid : (tensor<128x!tt.ptr<f32>>, tensor<128xf32>, tensor<128xi1>) -> tensor<128xf32>
  tt.return
}

// A non-power-of-two row size, 64-bit indexing and repeated destinations.
// WIDE-LABEL: tt.func @wide(
// WIDE: %[[S:.*]] = "tt.reduce"(%arg1)
// WIDE: arith.addf {{.*}} : f64
// WIDE: tt.atomic_rmw fadd, relaxed, gpu, {{.*}}, %[[S]] : (!tt.ptr<f64>, f64)
// WIDE-NEXT: cf.br
// ACCUM-LABEL: tt.func @wide(
// ACCUM-NOT: tt.reduce
// ACCUM: tt.atomic_rmw {{.*}} : (tensor<64x!tt.ptr<f64>>, tensor<64xf64>)
tt.func @wide(%grad: !tt.ptr<f64>, %v: tensor<64xf64>, %skip: i1) {
  cf.cond_br %skip, ^exit, ^work
^work:
  %c = arith.constant 64 : i64
  %width = arith.constant dense<192> : tensor<64xi64>
  %groups = arith.constant dense<2> : tensor<64xi64>
  %pid = tt.get_program_id x : i32
  %pid64 = arith.extsi %pid : i32 to i64
  %base = arith.muli %pid64, %c : i64
  %lo = tt.splat %base : i64 -> tensor<64xi64>
  %i = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
  %j = arith.extsi %i : tensor<64xi32> to tensor<64xi64>
  %offset = arith.addi %lo, %j : tensor<64xi64>
  %row = arith.divui %offset, %width : tensor<64xi64>
  %idx = arith.remsi %row, %groups : tensor<64xi64>
  %ptr = tt.splat %grad : !tt.ptr<f64> -> tensor<64x!tt.ptr<f64>>
  %p = tt.addptr %ptr, %idx : tensor<64x!tt.ptr<f64>>, tensor<64xi64>
  %a = tt.atomic_rmw fadd, relaxed, gpu, %p, %v : (tensor<64x!tt.ptr<f64>>, tensor<64xf64>) -> tensor<64xf64>
  cf.br ^exit
^exit:
  tt.return
}

// An arbitrary index and an observed old value both preclude aggregation.
// SCATTER-LABEL: tt.func @scatter(
// SCATTER-NOT: tt.reduce
// SCATTER: tt.atomic_rmw {{.*}} : (tensor<64x!tt.ptr<f32>>, tensor<64xf32>)
// SCATTER-NOT: tt.reduce
// SCATTER: tt.atomic_rmw {{.*}} : (tensor<64x!tt.ptr<f32>>, tensor<64xf32>)
// SCATTER-NEXT: tt.return
tt.func @scatter(%dst: !tt.ptr<f32>, %acc: !tt.ptr<f32>, %v: tensor<64xf32>, %index: tensor<64xi32>) -> tensor<64xf32> {
  %ptr = tt.splat %dst : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
  %p = tt.addptr %ptr, %index : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
  %a = tt.atomic_rmw fadd, relaxed, gpu, %p, %v : (tensor<64x!tt.ptr<f32>>, tensor<64xf32>) -> tensor<64xf32>
  %q = tt.splat %acc : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
  %b = tt.atomic_rmw fadd, relaxed, gpu, %q, %v : (tensor<64x!tt.ptr<f32>>, tensor<64xf32>) -> tensor<64xf32>
  tt.return %b : tensor<64xf32>
}
