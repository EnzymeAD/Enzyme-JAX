// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --lower-enzyme-triton --canonicalize | FileCheck %s --implicit-check-not=memref. --implicit-check-not=enzyme.load --implicit-check-not=enzyme.store --implicit-check-not=arith.index_cast
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=sine outfn=rev argTys=enzyme_dup,enzyme_dup,enzyme_const mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --lower-enzyme-triton --canonicalize | FileCheck %s --check-prefix=AD --implicit-check-not=memref. --implicit-check-not=enzyme.load --implicit-check-not=enzyme.store

// Four rows of eight floats. A second consumer reads a different slot.
tt.func @tiles(%input: tensor<2x4xf32>, %i: i64) -> (tensor<2x4xf32>, tensor<2x4xf32>) {
  %zero = arith.constant 0 : index
  %slot = arith.index_cast %i : i64 to index
  %tape = memref.alloc() : memref<4xtensor<2x4xf32>>
  memref.store %input, %tape[%zero] : memref<4xtensor<2x4xf32>>
  memref.store %input, %tape[%slot] : memref<4xtensor<2x4xf32>>
  %a = memref.load %tape[%slot] : memref<4xtensor<2x4xf32>>
  %b = memref.load %tape[%zero] : memref<4xtensor<2x4xf32>>
  memref.dealloc %tape : memref<4xtensor<2x4xf32>>
  tt.return %a, %b : tensor<2x4xf32>, tensor<2x4xf32>
}

// CHECK-LABEL: tt.func @tiles
// CHECK: %[[T:.*]] = ttg.global_scratch_alloc {alignment = 16 : i32, nbytes = 128 : i32} : !tt.ptr<f32>
// CHECK: tt.make_range
// CHECK: tt.reshape
// CHECK: tt.store {{.*}} : tensor<2x4x!tt.ptr<f32>>
// CHECK: %[[SLOT:.*]] = arith.trunci %arg1 : i64 to i32
// CHECK: %[[OFF:.*]] = arith.muli %[[SLOT]], %c8_i32
// CHECK: tt.addptr %[[T]], %[[OFF]]
// CHECK: tt.store
// CHECK: gpu.barrier
// CHECK: tt.load
// CHECK: tt.load
// CHECK: tt.return

// Tape slots may be cast to index with either sign or zero extension.
tt.func @cast_slots(%input: f32, %is: i32, %iu: i32, %ls: i64, %lu: i64) -> (f32, f32) {
  %si = arith.index_cast %is : i32 to index
  %ui = arith.index_castui %iu : i32 to index
  %sl = arith.index_cast %ls : i64 to index
  %ul = arith.index_castui %lu : i64 to index
  %tape = memref.alloc() : memref<4xf32>
  memref.store %input, %tape[%si] : memref<4xf32>
  memref.store %input, %tape[%ui] : memref<4xf32>
  %a = memref.load %tape[%sl] : memref<4xf32>
  %b = memref.load %tape[%ul] : memref<4xf32>
  memref.dealloc %tape : memref<4xf32>
  tt.return %a, %b : f32, f32
}

// CHECK-LABEL: tt.func @cast_slots
// CHECK: %[[BASE:.*]] = ttg.global_scratch_alloc
// CHECK: tt.addptr %[[BASE]], %arg1
// CHECK: tt.addptr %[[BASE]], %arg2
// CHECK: %[[S:.*]] = arith.trunci %arg3 : i64 to i32
// CHECK: tt.addptr %[[BASE]], %[[S]]
// CHECK: %[[U:.*]] = arith.trunci %arg4 : i64 to i32
// CHECK: tt.addptr %[[BASE]], %[[U]]

tt.func @metadata(%p: tensor<8x!tt.ptr<f32>>, %flag: i1) -> (tensor<8x!tt.ptr<f32>>, i1) {
  %zero = arith.constant 0 : index
  %ptrs = memref.alloc() : memref<2xtensor<8x!tt.ptr<f32>>>
  %bits = memref.alloc() : memref<2xi1>
  memref.store %p, %ptrs[%zero] : memref<2xtensor<8x!tt.ptr<f32>>>
  memref.store %flag, %bits[%zero] : memref<2xi1>
  %a = memref.load %ptrs[%zero] : memref<2xtensor<8x!tt.ptr<f32>>>
  %b = memref.load %bits[%zero] : memref<2xi1>
  memref.dealloc %ptrs : memref<2xtensor<8x!tt.ptr<f32>>>
  memref.dealloc %bits : memref<2xi1>
  tt.return %a, %b : tensor<8x!tt.ptr<f32>>, i1
}

// CHECK-LABEL: tt.func @metadata
// CHECK: ttg.global_scratch_alloc {{.*}}nbytes = 128 : i32} : !tt.ptr<i64>
// CHECK: ttg.global_scratch_alloc {{.*}}nbytes = 2 : i32} : !tt.ptr<i8>
// CHECK: tt.ptr_to_int
// CHECK: tt.store
// CHECK: arith.extui
// CHECK: tt.store
// CHECK: tt.load
// CHECK: tt.int_to_ptr
// CHECK: tt.load
// CHECK: arith.trunci

// The allocation uses the bound but both loops retain the runtime trip count.
tt.func @sine(%x: !tt.ptr<f32>, %out: !tt.ptr<f32>, %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  %idx = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
  %xs = tt.splat %x : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
  %in = tt.addptr %xs, %idx : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
  %v = tt.load %in : tensor<64x!tt.ptr<f32>>
  %end = arith.minsi %n, %c4 : i32
  %r = scf.for %i = %c0 to %end step %c1 iter_args(%y = %v) -> tensor<64xf32> : i32 {
    %s = math.sin %y : tensor<64xf32>
    scf.yield %s : tensor<64xf32>
  }
  %os = tt.splat %out : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
  %dst = tt.addptr %os, %idx : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
  tt.store %dst, %r : tensor<64x!tt.ptr<f32>>
  tt.return
}

// AD-LABEL: tt.func private @rev(
// AD: %[[END:.*]] = arith.minsi
// AD: %[[CACHE:.*]] = ttg.global_scratch_alloc {{.*}}nbytes = 1024 : i32} : !tt.ptr<f32>
// AD: scf.for {{.*}} to %[[END]] step
// AD: tt.addptr %[[CACHE]],
// AD: tt.store
// AD: math.sin
// AD: gpu.barrier
// AD: scf.for {{.*}} to %[[END]] step
// AD: arith.subi
// AD: tt.addptr %[[CACHE]],
// AD: tt.load
// AD: math.cos
// AD: tt.atomic_rmw
