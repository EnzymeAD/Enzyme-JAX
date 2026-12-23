// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="top_down=true fold-expanded-sum=false" | FileCheck %s

// Two eight-tile contributions to one gradient. Keep the unrelated carry, loop
// attributes and order of the operands in the two reassociable additions.
// CHECK-LABEL: tt.func @chain(
// CHECK: %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : tensor<16xf32>
// CHECK: %[[FIRST:.*]]:2 = scf.for {{.*}} iter_args(%[[ACC:.*]] = %[[ZERO]], {{.*}}) -> (tensor<16xf32>, i32)
// CHECK: %[[A:.*]] = "tt.reduce"(%arg0) <{axis = 1 : i32}>
// CHECK: %[[NEXT:.*]] = arith.addf %[[ACC]], %[[A]] fastmath<reassoc> : tensor<16xf32>
// CHECK: scf.yield %[[NEXT]], {{.*}} : tensor<16xf32>, i32
// CHECK: tt.num_stages = 2
// CHECK: %[[SECOND:.*]] = scf.for {{.*}} iter_args(%[[CARRY:.*]] = %[[FIRST]]#0) -> (tensor<16xf32>)
// CHECK: %[[B:.*]] = "tt.reduce"(%arg1)
// CHECK: arith.addf %[[B]], %[[CARRY]] fastmath<fast> : tensor<16xf32>
// CHECK: scf.yield
// CHECK-NOT: "tt.reduce"
// CHECK: tt.return %[[SECOND]], %[[FIRST]]#1
tt.func @chain(%x: tensor<16x32xf32>, %y: tensor<16x32xf32>, %n: i32) -> (tensor<16xf32>, i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c8 = arith.constant 8 : i32
  %zero = arith.constant dense<0.0> : tensor<16x32xf32>
  %v:2 = scf.for %i = %c0 to %c8 step %c1 iter_args(%acc = %zero, %a = %n) -> (tensor<16x32xf32>, i32) : i32 {
    %tile = arith.addf %acc, %x fastmath<reassoc> : tensor<16x32xf32>
    %count = arith.addi %i, %a : i32
    scf.yield %tile, %count : tensor<16x32xf32>, i32
  } {tt.num_stages = 2 : i32}
  %k = scf.for %i = %c0 to %c8 step %c1 iter_args(%acc = %v#0) -> (tensor<16x32xf32>) : i32 {
    %tile = arith.addf %y, %acc fastmath<fast> : tensor<16x32xf32>
    scf.yield %tile : tensor<16x32xf32>
  }
  %r = "tt.reduce"(%k) <{axis = 1 : i32}> ({
  ^bb0(%l: f32, %r: f32):
    %sum = arith.addf %l, %r : f32
    tt.reduce.return %sum : f32
  }) : (tensor<16x32xf32>) -> tensor<16xf32>
  tt.return %r, %v#1 : tensor<16xf32>, i32
}

// Leave strict additions and a matrix observed outside the sum alone.
// CHECK-LABEL: tt.func @keep(
// CHECK: %[[LOOP:.*]]:2 = scf.for {{.*}} -> (tensor<16x32xf32>, tensor<16x32xf32>)
// CHECK: scf.yield
// CHECK: "tt.reduce"(%[[LOOP]]#0)
// CHECK: "tt.reduce"(%[[LOOP]]#1)
// CHECK: tt.return {{.*}}, %[[LOOP]]#1
tt.func @keep(%x: tensor<16x32xf32>) -> (tensor<16xf32>, tensor<16xf32>, tensor<16x32xf32>) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %zero = arith.constant dense<0.0> : tensor<16x32xf32>
  %v:2 = scf.for %i = %c0 to %c2 step %c1 iter_args(%a = %zero, %b = %zero) -> (tensor<16x32xf32>, tensor<16x32xf32>) : i32 {
    %s = arith.addf %a, %x : tensor<16x32xf32>
    %t = arith.addf %b, %x fastmath<fast> : tensor<16x32xf32>
    scf.yield %s, %t : tensor<16x32xf32>, tensor<16x32xf32>
  }
  %r0 = "tt.reduce"(%v#0) <{axis = 1 : i32}> ({
  ^bb0(%l: f32, %r: f32):
    %sum = arith.addf %l, %r : f32
    tt.reduce.return %sum : f32
  }) : (tensor<16x32xf32>) -> tensor<16xf32>
  %r1 = "tt.reduce"(%v#1) <{axis = 1 : i32}> ({
  ^bb0(%l: f32, %r: f32):
    %sum = arith.addf %l, %r : f32
    tt.reduce.return %sum : f32
  }) : (tensor<16x32xf32>) -> tensor<16xf32>
  tt.return %r0, %r1, %v#1 : tensor<16xf32>, tensor<16xf32>, tensor<16x32xf32>
}

// The budget applies across both loops. Eight plus nine exceeds the limit.
// CHECK-LABEL: tt.func @long_chain(
// CHECK: scf.for {{.*}} -> (tensor<16x32xf32>)
// CHECK: %[[FINAL:.*]] = scf.for {{.*}} -> (tensor<16x32xf32>)
// CHECK: "tt.reduce"(%[[FINAL]])
tt.func @long_chain(%x: tensor<16x32xf32>) -> tensor<16xf32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c8 = arith.constant 8 : i32
  %c9 = arith.constant 9 : i32
  %zero = arith.constant dense<0.0> : tensor<16x32xf32>
  %v = scf.for %i = %c0 to %c8 step %c1 iter_args(%acc = %zero) -> (tensor<16x32xf32>) : i32 {
    %a = arith.addf %acc, %x fastmath<fast> : tensor<16x32xf32>
    scf.yield %a : tensor<16x32xf32>
  }
  %k = scf.for %i = %c0 to %c9 step %c1 iter_args(%acc = %v) -> (tensor<16x32xf32>) : i32 {
    %b = arith.addf %acc, %x fastmath<fast> : tensor<16x32xf32>
    scf.yield %b : tensor<16x32xf32>
  }
  %r = "tt.reduce"(%k) <{axis = 1 : i32}> ({
  ^bb0(%l: f32, %r: f32):
    %sum = arith.addf %l, %r : f32
    tt.reduce.return %sum : f32
  }) : (tensor<16x32xf32>) -> tensor<16xf32>
  tt.return %r : tensor<16xf32>
}
