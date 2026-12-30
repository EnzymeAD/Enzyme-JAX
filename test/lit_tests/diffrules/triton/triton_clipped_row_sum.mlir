// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt | FileCheck %s
// RUN: sed 's/%%limit, %%cap/%%cap, %%limit/' %s | enzymexlamlir-opt --enzyme-triton-opt | FileCheck %s
// RUN: sed 's/511/512/' %s | enzymexlamlir-opt --enzyme-triton-opt | FileCheck %s
// RUN: sed 's/511/513/' %s | enzymexlamlir-opt --enzyme-triton-opt | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/ fastmath<reassoc>//' %s | enzymexlamlir-opt --enzyme-triton-opt | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/arith.minsi/arith.maxsi/' %s | enzymexlamlir-opt --enzyme-triton-opt | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/arith.minsi/arith.minui/' %s | enzymexlamlir-opt --enzyme-triton-opt | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/step %%step/step %%stride/' %s | enzymexlamlir-opt --enzyme-triton-opt | FileCheck %s --check-prefix=KEEP

// The row sum is the only observation of a zero-initialized tile. Retain
// the signed dynamic bound even when its cap allows exactly 16 iterations.
// CHECK-LABEL: tt.func @clip(
// CHECK: %[[UPPER:.*]] = arith.minsi
// CHECK: %[[LOOP:.*]] = scf.for {{.*}} to %[[UPPER]] step {{.*}} iter_args(%[[ACC:.*]] = {{.*}}) -> (tensor<64xf32>)
// CHECK: %[[ROW:.*]] = "tt.reduce"(%arg0) <{axis = 1 : i32}>
// CHECK: arith.addf %[[ROW]], %[[ACC]] fastmath<reassoc> : tensor<64xf32>
// CHECK: scf.yield
// CHECK: tt.return %[[LOOP]]
// KEEP-LABEL: tt.func @clip(
// KEEP: %[[CARRY:.*]] = scf.for {{.*}} -> (tensor<64x32xf32>)
// KEEP: scf.yield
// KEEP: "tt.reduce"(%[[CARRY]])
tt.func @clip(%x: tensor<64x32xf32>, %limit: i32, %stride: i32) -> tensor<64xf32> {
  %cap = arith.constant 511 : i32
  %step = arith.constant 32 : i32
  %base = arith.constant 0 : i32
  %init = arith.constant dense<0.0> : tensor<64x32xf32>
  %n = arith.minsi %limit, %cap : i32
  %v = scf.for %i = %base to %n step %step iter_args(%acc = %init) -> (tensor<64x32xf32>) : i32 {
    %a = arith.addf %x, %acc fastmath<reassoc> : tensor<64x32xf32>
    scf.yield %a : tensor<64x32xf32>
  }
  %r = "tt.reduce"(%v) <{axis = 1 : i32}> ({
  ^bb0(%l: f32, %r: f32):
    %s = arith.addf %l, %r : f32
    tt.reduce.return %s : f32
  }) : (tensor<64x32xf32>) -> tensor<64xf32>
  tt.return %r : tensor<64xf32>
}
