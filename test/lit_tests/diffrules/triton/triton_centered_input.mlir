// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=norm noalias-args=0,1" | FileCheck %s --implicit-check-not=memref
// RUN: sed 's/arith.subf %%wide, %%shift/arith.subf %%shift, %%wide/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=norm noalias-args=0,1" | FileCheck %s --check-prefix=LEFT --implicit-check-not=memref
// RUN: sed 's/arith.subf %%wide, %%shift/arith.subf %%shift, %%wide/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=norm noalias-args=0" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/arith.subf %%wide, %%shift/arith.subf %%shift, %%wide/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=norm noalias-args=1" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/memref.store %%diff/memref.store %%wide/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=norm noalias-args=0" | FileCheck %s --check-prefix=WIDE --implicit-check-not=memref
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=norm noalias-args=0" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=norm noalias-args=1" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/tt.load %%ptr :/tt.load %%ptr {isVolatile = true} :/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=norm noalias-args=0,1" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  %%out = scf.for/i\  tt.store %%means, %%zero : !tt.ptr<f32>' %s | enzymexlamlir-opt --enzyme-triton-opt="function=norm noalias-args=0,1" | FileCheck %s --check-prefix=KEEP

// Both the BF16 activation and its FP32 mean must come from the
// current reverse iteration. Each input needs its own replay proof.
// CHECK-LABEL: tt.func @norm(
// CHECK: scf.for
// CHECK: %[[R:.*]] = arith.subi
// CHECK: %[[X:.*]] = tt.load
// CHECK: %[[W:.*]] = arith.extf %[[X]]
// CHECK: %[[P:.*]] = tt.addptr %arg1, %[[R]]
// CHECK: %[[M:.*]] = tt.load %[[P]]
// CHECK: %[[S:.*]] = tt.splat %[[M]]
// CHECK: arith.subf %[[W]], %[[S]]
// LEFT-LABEL: tt.func @norm(
// LEFT: scf.for
// LEFT: arith.subi
// LEFT-DAG: %[[M:.*]] = tt.load {{.*}} : !tt.ptr<f32>
// LEFT-DAG: %[[S:.*]] = tt.splat %[[M]]
// LEFT-DAG: %[[X:.*]] = tt.load {{.*}} : tensor<4x!tt.ptr<bf16>>
// LEFT-DAG: %[[W:.*]] = arith.extf %[[X]]
// LEFT: arith.subf %[[S]], %[[W]]
// WIDE-LABEL: tt.func @norm(
// WIDE: scf.for
// WIDE: arith.subi
// WIDE: %[[X:.*]] = tt.load
// WIDE: arith.extf %[[X]]
// KEEP-LABEL: tt.func @norm(
// KEEP: memref.alloc() : memref<3xtensor<4xf32>>
// KEEP: memref.load {{.*}} : memref<3xtensor<4xf32>>
tt.func @norm(%p: !tt.ptr<bf16>, %means: !tt.ptr<f32>) -> tensor<4xf32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %c3 = arith.constant 3 : i32
  %c4 = arith.constant 4 : i32
  %zero = arith.constant 0.0 : f32
  %init = arith.constant dense<0.0> : tensor<4xf32>
  %lane = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %rows = memref.alloc() : memref<3xtensor<4xf32>>
  scf.for %i = %c0 to %c3 step %c1 : i32 {
    %slot = arith.index_castui %i : i32 to index
    %offset = arith.muli %i, %c4 : i32
    %base = tt.addptr %p, %offset : !tt.ptr<bf16>, i32
    %tile = tt.splat %base : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
    %q = tt.addptr %tile, %lane : tensor<4x!tt.ptr<bf16>>, tensor<4xi32>
    %x = tt.load %q : tensor<4x!tt.ptr<bf16>>
    %wide = arith.extf %x : tensor<4xbf16> to tensor<4xf32>
    %ptr = tt.addptr %means, %i : !tt.ptr<f32>, i32
    %m = tt.load %ptr : !tt.ptr<f32>
    %shift = tt.splat %m : f32 -> tensor<4xf32>
    %diff = arith.subf %wide, %shift : tensor<4xf32>
    memref.store %diff, %rows[%slot] : memref<3xtensor<4xf32>>
  }
  %out = scf.for %j = %c0 to %c3 step %c1 iter_args(%acc = %init) -> (tensor<4xf32>) : i32 {
    %r = arith.subi %c2, %j : i32
    %slot = arith.index_castui %r : i32 to index
    %row = memref.load %rows[%slot] : memref<3xtensor<4xf32>>
    %next = arith.addf %acc, %row : tensor<4xf32>
    scf.yield %next : tensor<4xf32>
  }
  memref.dealloc %rows : memref<3xtensor<4xf32>>
  tt.return %out : tensor<4xf32>
}
