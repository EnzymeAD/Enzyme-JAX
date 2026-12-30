// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="pack-wide-column-sums=true" | FileCheck %s --implicit-check-not=scf.for
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/constant 17 : i32/constant 65 : i32/' %s | enzymexlamlir-opt --enzyme-triton-opt="pack-wide-column-sums=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/arith.mulf %d, %d/arith.mulf %d, %v/' %s | enzymexlamlir-opt --enzyme-triton-opt="pack-wide-column-sums=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/constant dense<17.0>/constant dense<16.0>/' %s | enzymexlamlir-opt --enzyme-triton-opt="pack-wide-column-sums=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/tt.load %addr/tt.load %addr {isVolatile = true}/' %s | enzymexlamlir-opt --enzyme-triton-opt="pack-wide-column-sums=true" | FileCheck %s --check-prefix=KEEP

// The tail of the packed reduction must use valid addresses even when
// the source loads are unmasked, and contribute zero after centering.
// CHECK-LABEL: tt.func @moments(
// CHECK: tt.make_range {{.*}}tensor<32xi32>
// CHECK: arith.cmpi slt
// CHECK: arith.select {{.*}}tensor<32xi32>
// CHECK: tt.load {{.*}}tensor<32x8x!tt.ptr<f32>>
// CHECK: arith.extf {{.*}}tensor<32x8xf64>
// CHECK: arith.select {{.*}}tensor<32x8xf64>
// CHECK: "tt.reduce"
// CHECK: arith.divf
// CHECK: arith.subf
// CHECK: arith.mulf
// CHECK: arith.select {{.*}}tensor<32x8xf64>
// CHECK: "tt.reduce"
// KEEP-LABEL: tt.func @moments(
// KEEP-COUNT-2: scf.for
tt.func @moments(%p: tensor<8x!tt.ptr<f32>>, %pitch: i32) -> (tensor<8xf64>, tensor<8xf64>) {
  %i0 = arith.constant 0 : i32
  %i1 = arith.constant 1 : i32
  %n = arith.constant 17 : i32
  %zero = arith.constant dense<0.0> : tensor<8xf64>
  %count = arith.constant dense<17.0> : tensor<8xf64>
  %sum = scf.for %i = %i0 to %n step %i1 iter_args(%acc = %zero) -> (tensor<8xf64>) : i32 {
    %j = arith.muli %i, %pitch : i32
    %off = tt.splat %j : i32 -> tensor<8xi32>
    %addr = tt.addptr %p, %off : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    %x = tt.load %addr : tensor<8x!tt.ptr<f32>>
    %v = arith.extf %x : tensor<8xf32> to tensor<8xf64>
    %next = arith.addf %acc, %v : tensor<8xf64>
    scf.yield %next : tensor<8xf64>
  }
  %mean = arith.divf %sum, %count : tensor<8xf64>
  %m2 = scf.for %i = %i0 to %n step %i1 iter_args(%acc = %zero) -> (tensor<8xf64>) : i32 {
    %j = arith.muli %i, %pitch : i32
    %off = tt.splat %j : i32 -> tensor<8xi32>
    %addr = tt.addptr %p, %off : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    %x = tt.load %addr : tensor<8x!tt.ptr<f32>>
    %v = arith.extf %x : tensor<8xf32> to tensor<8xf64>
    %d = arith.subf %v, %mean : tensor<8xf64>
    %sq = arith.mulf %d, %d : tensor<8xf64>
    %next = arith.addf %acc, %sq : tensor<8xf64>
    scf.yield %next : tensor<8xf64>
  }
  tt.return %mean, %m2 : tensor<8xf64>, tensor<8xf64>
}
