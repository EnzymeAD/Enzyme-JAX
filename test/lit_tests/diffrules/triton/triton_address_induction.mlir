// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt | FileCheck %s
// RUN: sed 's/arith.addi %idx, %%step/arith.addi %idx, %%step overflow<nsw>/' %s | enzymexlamlir-opt --enzyme-triton-opt | FileCheck %s --check-prefix=SIGNED
// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(enzyme-triton-opt,enzyme-wrap{infn=move outfn=bwd argTys=enzyme_dup,enzyme_dup,enzyme_const,enzyme_const mode=ReverseModeCombined},canonicalize,remove-unnecessary-enzyme-ops,canonicalize,enzyme-triton-opt{function=bwd noalias-args=0,2 gradient-args=1,3 gradient-grid=1,1,1 cuda-atomic-add=true},lower-enzyme-triton,canonicalize)" | FileCheck %s --check-prefix=AD

// A bounded dynamic plane count. Only the index moves. Reconstruct it
// using arithmetic of the same width as the original wrapping add.
// CHECK-LABEL: tt.func @move(
// CHECK: scf.for %[[IV:.*]] =
// CHECK-NOT: iter_args
// CHECK: arith.muli %[[IV]], %arg3 : i32
// CHECK: tt.addptr
// SIGNED-LABEL: tt.func @move(
// SIGNED: scf.for {{.*}} iter_args
// SIGNED: arith.addi {{.*}} overflow<nsw>
// AD-LABEL: tt.func {{.*}}@bwd(
// AD-NOT: memref.alloc
// AD: scf.for
// AD: tt.load
// AD: tt.return
tt.func @move(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>, %n: i32, %pitch: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  %count = arith.minsi %n, %c4 : i32
  %base = tt.make_range {end=32 : i32, start=0 : i32} : tensor<32xi32>
  %step = tt.splat %pitch : i32 -> tensor<32xi32>
  %srcs = tt.splat %src : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>>
  %dsts = tt.splat %dst : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>>
  %end = scf.for %i = %c0 to %count step %c1 iter_args(%idx = %base) -> (tensor<32xi32>) : i32 {
    %read = tt.addptr %srcs, %idx : tensor<32x!tt.ptr<f32>>, tensor<32xi32>
    %write = tt.addptr %dsts, %idx : tensor<32x!tt.ptr<f32>>, tensor<32xi32>
    %x = tt.load %read : tensor<32x!tt.ptr<f32>>
    tt.store %write, %x : tensor<32x!tt.ptr<f32>>
    %next = arith.addi %idx, %step : tensor<32xi32>
    scf.yield %next : tensor<32xi32>
  }
  tt.return
}
