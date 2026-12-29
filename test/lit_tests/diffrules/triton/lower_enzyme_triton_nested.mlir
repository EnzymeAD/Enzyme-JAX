// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --lower-enzyme-triton --canonicalize | FileCheck %s --implicit-check-not=memref. --implicit-check-not=arith.index_cast
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=nested outfn=rev argTys=enzyme_dup,enzyme_dup,enzyme_const,enzyme_const mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --lower-enzyme-triton --canonicalize | FileCheck %s --check-prefix=AD --implicit-check-not=memref. --implicit-check-not=enzyme.load --implicit-check-not=enzyme.store --implicit-check-not=arith.index_cast
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=nested outfn=rev argTys=enzyme_dup,enzyme_dup,enzyme_const,enzyme_const mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --enzyme-triton-opt="function=rev noalias-args=2 saved-output-args=2" | FileCheck %s --check-prefix=SAVED

// The two views select (1, 2, 1 + 2*j). A direct access to the same
// coordinates must produce the same address, including the slot stride.
tt.func @views(%x: f32) -> f32 {
  %one = arith.constant 1 : index
  %two = arith.constant 2 : index
  %five = arith.constant 5 : index
  %tape = memref.alloc() : memref<2x3x8xf32>
  %plane = memref.subview %tape[1, 0, 0] [1, 3, 8] [1, 1, 1] : memref<2x3x8xf32> to memref<3x8xf32, strided<[8, 1], offset: 24>>
  %row = memref.subview %plane[2, 1] [1, 4] [1, 2] : memref<3x8xf32, strided<[8, 1], offset: 24>> to memref<4xf32, strided<[2], offset: 41>>
  memref.store %x, %row[%two] : memref<4xf32, strided<[2], offset: 41>>
  %y = memref.load %tape[%one, %two, %five] : memref<2x3x8xf32>
  memref.dealloc %tape : memref<2x3x8xf32>
  tt.return %y : f32
}

// CHECK-LABEL: tt.func @views
// CHECK: %[[BASE:.*]] = ttg.global_scratch_alloc {{.*}}nbytes = 192 : i32}
// CHECK: tt.addptr %[[BASE]], %c45_i32
// CHECK: tt.store
// CHECK: gpu.barrier
// CHECK: tt.addptr %[[BASE]], %c45_i32
// CHECK: tt.load

// Reserve at most 4*3 tiles. The inner runtime length is the leading
// dimension's stride, even when fewer than three columns are used.
tt.func @nested(%x: !tt.ptr<f32>, %out: !tt.ptr<f32>, %m: i32, %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c3 = arith.constant 3 : i32
  %c4 = arith.constant 4 : i32
  %idx = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
  %xs = tt.splat %x : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
  %in = tt.addptr %xs, %idx : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
  %v = tt.load %in : tensor<64x!tt.ptr<f32>>
  %rows = arith.minsi %m, %c4 : i32
  %cols = arith.minsi %n, %c3 : i32
  %r = scf.for %i = %c0 to %rows step %c1 iter_args(%a = %v) -> tensor<64xf32> : i32 {
    %s = scf.for %j = %c0 to %cols step %c1 iter_args(%b = %a) -> tensor<64xf32> : i32 {
      %y = math.sin %b : tensor<64xf32>
      scf.yield %y : tensor<64xf32>
    }
    scf.yield %s : tensor<64xf32>
  }
  %os = tt.splat %out : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
  %dst = tt.addptr %os, %idx : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
  tt.store %dst, %r : tensor<64x!tt.ptr<f32>>
  tt.return
}

// AD-LABEL: tt.func private @rev(
// AD: %[[COLS:.*]] = arith.minsi %arg5, %c3_i32
// AD: %[[T:.*]] = ttg.global_scratch_alloc {{.*}}nbytes = 3072 : i32}
// AD: scf.for %[[I:arg[0-9]+]] =
// AD: scf.for %[[J:arg[0-9]+]] = {{.*}} to %[[COLS]] step
// AD: %[[START:.*]] = arith.muli %[[I]], %[[STRIDE:[0-9]+]]
// AD: %[[SLOT:.*]] = arith.addi %[[START]], %[[J]]
// AD: %[[OFF:.*]] = arith.muli %[[SLOT]], %c64_i32
// AD: tt.addptr %[[T]], %[[OFF]]
// AD: tt.store
// AD: gpu.barrier
// AD: scf.for
// AD: scf.for
// AD: arith.muli {{.*}}, %[[STRIDE]]
// AD: arith.addi
// AD: arith.muli {{.*}}, %c64_i32
// AD: tt.addptr %[[T]],
// AD: tt.load
// AD: math.cos

// The write through a view of a private cache cannot alias the saved
// primal. Keep the cache and the seed clear, drop the primal store.
// SAVED-LABEL: tt.func private @rev(
// SAVED: %[[VIEW:.*]] = memref.subview
// SAVED: enzyme.store {{.*}}, %[[VIEW]]
// SAVED-NOT: tt.splat %arg2
// SAVED: tt.splat %arg3
// SAVED-NOT: tt.store
// SAVED: tt.load
// SAVED: tt.store
// SAVED-NOT: tt.store
// SAVED: tt.return
