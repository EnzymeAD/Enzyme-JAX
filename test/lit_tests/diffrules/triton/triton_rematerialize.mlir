// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt | FileCheck %s --check-prefix=DEFAULT
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=rev readonly-args=0,1" --canonicalize --cse | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="top_down=true function=rev readonly-args=0,1" --canonicalize --cse | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=rev noalias-args=0,1,2" --canonicalize --cse | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=rev noalias-args=1,2" | FileCheck %s --check-prefix=DEFAULT
// RUN: not enzymexlamlir-opt %s --enzyme-triton-opt="noalias-args=0" 2>&1 | FileCheck %s --check-prefix=NOALIAS
// RUN: not enzymexlamlir-opt %s --enzyme-triton-opt="function=rev noalias-args=3" 2>&1 | FileCheck %s --check-prefix=SCALAR
// RUN: not enzymexlamlir-opt %s --enzyme-triton-opt="readonly-args=0" 2>&1 | FileCheck %s --check-prefix=NOFUNC
// RUN: not enzymexlamlir-opt %s --enzyme-triton-opt="function=rev readonly-args=2" 2>&1 | FileCheck %s --check-prefix=WRITTEN
// RUN: not enzymexlamlir-opt %s --enzyme-triton-opt="function=rev readonly-args=5" 2>&1 | FileCheck %s --check-prefix=MISSING

// NOALIAS: noalias-args requires a function name
// SCALAR: expected a pointer argument at index 3
// NOFUNC: readonly-args requires a function name
// WRITTEN: expected a read-only pointer argument at index 2
// MISSING: expected a read-only pointer argument at index 5

// The first tape stores a masked, transposed input. The second records
// loop-carried state, including a load from the same immutable buffer.
tt.func @rev(%k: !tt.ptr<f16>, %v: !tt.ptr<f16>, %out: !tt.ptr<f16>, %mask: tensor<2x4xi1>) -> tensor<4x2xf16> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c3 = arith.constant 3 : i32
  %c4 = arith.constant 4 : i32
  %zero = arith.constant dense<0.0> : tensor<2x4xf16>
  %init = arith.constant dense<0.0> : tensor<4x2xf16>
  %z = arith.constant 0.0 : f16
  %base = tt.splat %k : !tt.ptr<f16> -> tensor<2x4x!tt.ptr<f16>>
  %a = memref.alloc() : memref<4xtensor<4x2xf16>>
  %b = memref.alloc() : memref<4xf16>
  %f = scf.for %i = %c0 to %c4 step %c1 iter_args(%prev = %z) -> (f16) : i32 {
    %slot = arith.index_castui %i : i32 to index
    %d = tt.splat %i : i32 -> tensor<2x4xi32>
    %p = tt.addptr %base, %d : tensor<2x4x!tt.ptr<f16>>, tensor<2x4xi32>
    %x = tt.load %p, %mask, %zero : tensor<2x4x!tt.ptr<f16>>
    %t = tt.trans %x {order = array<i32: 1, 0>} : tensor<2x4xf16> -> tensor<4x2xf16>
    memref.store %t, %a[%slot] : memref<4xtensor<4x2xf16>>
    %vp = tt.addptr %v, %i : !tt.ptr<f16>, i32
    %val = tt.load %vp : !tt.ptr<f16>
    memref.store %prev, %b[%slot] : memref<4xf16>
    scf.yield %val : f16
  }
  gpu.barrier
  %r = scf.for %j = %c0 to %c4 step %c1 iter_args(%acc = %init) -> (tensor<4x2xf16>) : i32 {
    %rev = arith.subi %c3, %j : i32
    %slot = arith.index_castui %rev : i32 to index
    %tile = memref.load %a[%slot] : memref<4xtensor<4x2xf16>>
    %prev = memref.load %b[%slot] : memref<4xf16>
    %op = tt.addptr %out, %rev : !tt.ptr<f16>, i32
    tt.store %op, %prev : !tt.ptr<f16>
    %sum = arith.addf %acc, %tile : tensor<4x2xf16>
    scf.yield %sum : tensor<4x2xf16>
  }
  memref.dealloc %a : memref<4xtensor<4x2xf16>>
  memref.dealloc %b : memref<4xf16>
  tt.return %r : tensor<4x2xf16>
}
// DEFAULT: memref.alloc() : memref<4xtensor<4x2xf16>>
// CHECK-LABEL: tt.func @rev(
// CHECK-NOT: memref<4xtensor
// CHECK: memref.alloc() : memref<4xf16>
// CHECK: scf.for
// CHECK: memref.store
// CHECK: scf.for
// CHECK: %[[IV:.*]] = arith.subi
// CHECK: tt.splat %[[IV]] : i32 -> tensor<2x4xi32>
// CHECK: %[[PTR:.*]] = tt.addptr
// CHECK: %[[LOAD:.*]] = tt.load %[[PTR]], %arg3,
// CHECK: tt.trans %[[LOAD]]
// CHECK: memref.load {{.*}} : memref<4xf16>
// CHECK: memref.dealloc {{.*}} : memref<4xf16>

// The allocation escapes as a value, not as the destination of the store.
// The enclosing memref has rank zero, so the store has no indices.
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=escape readonly-args=0" | FileCheck %s --check-prefix=ESCAPE
tt.func @escape(%x: !tt.ptr<f16>, %box: memref<memref<4xf16>>) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c3 = arith.constant 3 : i32
  %c4 = arith.constant 4 : i32
  %a = memref.alloc() : memref<4xf16>
  scf.for %i = %c0 to %c4 step %c1 : i32 {
    memref.store %a, %box[] : memref<memref<4xf16>>
  }
  scf.for %j = %c0 to %c4 step %c1 : i32 {
    %rev = arith.subi %c3, %j : i32
    %slot = arith.index_castui %rev : i32 to index
    %val = memref.load %a[%slot] : memref<4xf16>
  }
  tt.return
}
// ESCAPE-LABEL: tt.func @escape(
// ESCAPE: memref.store
// ESCAPE: memref.load

// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=keep_tapes readonly-args=0" | FileCheck %s --check-prefix=TAPES
// Two tapes capture the same ordinary load. Only the one read in reverse
// order can be replayed. The other two loads must retain their original values.
tt.func @keep_tapes(%p: !tt.ptr<f32>, %mask: i1, %init: f32) -> f32 {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %a = memref.alloc() : memref<2xf32>
  %b = memref.alloc() : memref<2xf32>
  %c = memref.alloc() : memref<2xf32>
  %d = memref.alloc() : memref<2xf32>
  scf.for %i = %c0 to %c2 step %c1 : i32 {
    %slot = arith.index_castui %i : i32 to index
    %ptr = tt.addptr %p, %i : !tt.ptr<f32>, i32
    %v = tt.load %ptr {isVolatile = true} : !tt.ptr<f32>
    %m = tt.load %ptr, %mask : !tt.ptr<f32>
    %x = tt.load %ptr : !tt.ptr<f32>
    memref.store %v, %a[%slot] : memref<2xf32>
    memref.store %m, %b[%slot] : memref<2xf32>
    memref.store %x, %c[%slot] : memref<2xf32>
    memref.store %x, %d[%slot] : memref<2xf32>
  }
  %r = scf.for %j = %c0 to %c2 step %c1 iter_args(%s = %init) -> (f32) : i32 {
    %rev = arith.subi %c1, %j : i32
    %slot = arith.index_castui %rev : i32 to index
    %other = arith.index_castui %j : i32 to index
    %v = memref.load %a[%slot] : memref<2xf32>
    %m = memref.load %b[%slot] : memref<2xf32>
    %x = memref.load %c[%other] : memref<2xf32>
    %y = memref.load %d[%slot] : memref<2xf32>
    %filled = arith.select %mask, %m, %init : f32
    %u = arith.addf %v, %filled : f32
    %w = arith.addf %x, %y : f32
    %t = arith.addf %u, %w : f32
    %sum = arith.addf %s, %t : f32
    scf.yield %sum : f32
  }
  tt.return %r : f32
}
// TAPES-LABEL: tt.func @keep_tapes(
// TAPES-COUNT-3: memref.alloc
// TAPES-NOT: memref.alloc
// TAPES: scf.for
// TAPES: scf.for
// TAPES-COUNT-3: memref.load
// TAPES: tt.load
// TAPES: tt.return

// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=rounded noalias-args=0" | FileCheck %s --check-prefix=ROUND
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=rounded" | FileCheck %s --check-prefix=ALIAS

// Simple GLA reads FP32 inputs and saves the BF16 values used by the dot.
// Replay the same cast after loading from the reversed address.
// ROUND-LABEL: tt.func @rounded(
// ROUND-NOT: memref.alloc
// ROUND: scf.for %[[J:.*]] = {{.*}} iter_args
// ROUND: %[[REV:.*]] = arith.subi {{.*}}, %[[J]]
// ROUND: %[[P:.*]] = tt.addptr %arg0, %[[REV]]
// ROUND: %[[X:.*]] = tt.load %[[P]], %arg1,
// ROUND: %[[Y:.*]] = arith.truncf %[[X]] : f32 to bf16
// ROUND: arith.addf {{.*}}, %[[Y]]
// ALIAS-LABEL: tt.func @rounded(
// ALIAS: memref.alloc
// ALIAS: arith.truncf
// ALIAS: memref.store
// ALIAS: memref.load
tt.func @rounded(%p: !tt.ptr<f32>, %mask: i1, %init: bf16) -> bf16 {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %zero = arith.constant 0.0 : f32
  %a = memref.alloc() : memref<2xbf16>
  scf.for %i = %c0 to %c2 step %c1 : i32 {
    %slot = arith.index_castui %i : i32 to index
    %ptr = tt.addptr %p, %i : !tt.ptr<f32>, i32
    %x = tt.load %ptr, %mask, %zero : !tt.ptr<f32>
    %y = arith.truncf %x : f32 to bf16
    memref.store %y, %a[%slot] : memref<2xbf16>
  }
  %r = scf.for %j = %c0 to %c2 step %c1 iter_args(%s = %init) -> (bf16) : i32 {
    %rev = arith.subi %c1, %j : i32
    %slot = arith.index_castui %rev : i32 to index
    %x = memref.load %a[%slot] : memref<2xbf16>
    %sum = arith.addf %s, %x : bf16
    scf.yield %sum : bf16
  }
  tt.return %r : bf16
}
