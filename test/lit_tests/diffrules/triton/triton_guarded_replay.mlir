// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=guarded noalias-args=0" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=guarded" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%sum = scf.if %%outer/%%sum = scf.if %%inner/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=guarded noalias-args=0" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%val = scf.if %%inner/%%val = scf.if %%outer/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=guarded noalias-args=0" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  %%result = scf.for/i\  tt.store %%p, %%zero : !tt.ptr<f32>' %s | enzymexlamlir-opt --enzyme-triton-opt="function=guarded noalias-args=0" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^      scf.if %%inner {/,+1{ /} else {/d; }' %s | enzymexlamlir-opt --enzyme-triton-opt="function=guarded noalias-args=0" | FileCheck %s --check-prefix=KEEP

// The original read is valid only in the inner else arm. Keep it there
// in reverse and reconstruct its address using the strided reverse slot.
// CHECK-LABEL: tt.func @guarded(
// CHECK-NOT: memref.alloc
// CHECK-NOT: tt.load
// CHECK: scf.for
// CHECK: %[[INDEX:.*]] = arith.subi
// CHECK-NOT: tt.load
// CHECK: scf.if %arg1
// CHECK-NOT: tt.load
// CHECK: scf.if %arg2
// CHECK-NOT: tt.load
// CHECK: } else {
// CHECK: %[[I:.*]] = arith.muli %[[INDEX]],
// CHECK: %[[PTR:.*]] = tt.addptr %arg0, %[[I]]
// CHECK: %[[X:.*]] = tt.load %[[PTR]]
// CHECK: arith.addf {{.*}}, %[[X]]
// CHECK-NOT: memref.dealloc
// CHECK: tt.return
// KEEP-LABEL: tt.func @guarded(
// KEEP: memref.alloc
// KEEP: memref.store
// KEEP: memref.load
// KEEP: memref.dealloc
tt.func @guarded(%p: !tt.ptr<f32>, %outer: i1, %inner: i1) -> f32 {
  %zero = arith.constant 0.0 : f32
  %c0 = arith.constant 0 : i32
  %c2 = arith.constant 2 : i32
  %c3 = arith.constant 3 : i32
  %c8 = arith.constant 8 : i32
  %tape = memref.alloc() : memref<4xf32>
  scf.for %i = %c0 to %c8 step %c2 : i32 {
    %idx = arith.divui %i, %c2 : i32
    %slot = arith.index_castui %idx : i32 to index
    scf.if %outer {
      scf.if %inner {
      } else {
        %ptr = tt.addptr %p, %i : !tt.ptr<f32>, i32
        %x = tt.load %ptr : !tt.ptr<f32>
        memref.store %x, %tape[%slot] : memref<4xf32>
      }
    }
  }
  %result = scf.for %i = %c0 to %c8 step %c2 iter_args(%acc = %zero) -> (f32) : i32 {
    %idx = arith.divui %i, %c2 : i32
    %rev = arith.subi %c3, %idx : i32
    %slot = arith.index_castui %rev : i32 to index
    %sum = scf.if %outer -> (f32) {
      %val = scf.if %inner -> (f32) {
        scf.yield %acc : f32
      } else {
        %x = memref.load %tape[%slot] : memref<4xf32>
        %y = arith.addf %acc, %x : f32
        scf.yield %y : f32
      }
      scf.yield %val : f32
    } else {
      scf.yield %acc : f32
    }
    scf.yield %sum : f32
  }
  memref.dealloc %tape : memref<4xf32>
  tt.return %result : f32
}
