// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=mixed tensor-core-reduce=true" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=keep_full tensor-core-reduce=true" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt | FileCheck %s --check-prefix=OFF

// Both stores must round the same FP32 state independently. Retain the
// dynamic extents and use the original reversed index for both reads.
// CHECK-LABEL: tt.func @mixed(
// CHECK: %[[B:.*]] = memref.alloc(%[[SIZE:.*]]) : memref<?xtensor<16x16xbf16>>
// CHECK: %[[F:.*]] = memref.alloc(%[[SIZE]]) : memref<?xtensor<16x16xf16>>
// CHECK-NOT: memref.alloc
// CHECK: scf.for {{.*}} iter_args(%[[H:.*]] = %arg0) -> (tensor<16x16xf32>)
// CHECK: %[[HB:.*]] = arith.truncf %[[H]] : tensor<16x16xf32> to tensor<16x16xbf16>
// CHECK: enzyme.store %[[HB]], %[[B]][%[[W:.*]]] ([%[[SIZE]]])
// CHECK: %[[HF:.*]] = arith.truncf %[[H]] : tensor<16x16xf32> to tensor<16x16xf16>
// CHECK: enzyme.store %[[HF]], %[[F]][%[[W]]] ([%[[SIZE]]])
// CHECK: arith.addf %[[H]], %arg0 : tensor<16x16xf32>
// CHECK: scf.for
// CHECK: %[[REV:.*]] = arith.subi
// CHECK: %[[R:.*]] = arith.index_castui %[[REV]]
// CHECK-NOT: arith.truncf
// CHECK: %[[X:.*]] = enzyme.load %[[F]][%[[R]]] ([%[[SIZE]]])
// CHECK-NEXT: arith.extf %[[X]]
// CHECK-NEXT: %[[Y:.*]] = enzyme.load %[[B]][%[[R]]] ([%[[SIZE]]])
// CHECK-NEXT: arith.extf %[[Y]]
// CHECK-NOT: arith.truncf
// CHECK: memref.dealloc %[[B]]
// CHECK: memref.dealloc %[[F]]
// OFF-LABEL: tt.func @mixed(
// OFF: memref.alloc({{.*}}) : memref<?xtensor<16x16xf32>>
// OFF: enzyme.load {{.*}} : memref<?xtensor<16x16xf32>>
tt.func @mixed(%init: tensor<16x16xf32>, %n: i32) -> tensor<16x16xf32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %count = arith.maxsi %n, %c0 : i32
  %size = arith.index_castui %count : i32 to index
  %tape = memref.alloc(%size) : memref<?xtensor<16x16xf32>>
  %end = scf.for %i = %c0 to %n step %c1 iter_args(%h = %init) -> (tensor<16x16xf32>) : i32 {
    %slot = arith.index_castui %i : i32 to index
    enzyme.store %h, %tape[%slot] ([%size]) : memref<?xtensor<16x16xf32>>
    %next = arith.addf %h, %init : tensor<16x16xf32>
    scf.yield %next : tensor<16x16xf32>
  }
  %last = arith.subi %count, %c1 : i32
  %result = scf.for %j = %c0 to %n step %c1 iter_args(%s = %end) -> (tensor<16x16xf32>) : i32 {
    %rev = arith.subi %last, %j : i32
    %slot = arith.index_castui %rev : i32 to index
    %h = enzyme.load %tape[%slot] ([%size]) : memref<?xtensor<16x16xf32>>
    %b = arith.truncf %h : tensor<16x16xf32> to tensor<16x16xbf16>
    %f = arith.truncf %h : tensor<16x16xf32> to tensor<16x16xf16>
    %x = arith.extf %f : tensor<16x16xf16> to tensor<16x16xf32>
    %y = arith.extf %b : tensor<16x16xbf16> to tensor<16x16xf32>
    %a = arith.addf %s, %x : tensor<16x16xf32>
    %next = arith.addf %a, %y : tensor<16x16xf32>
    scf.yield %next : tensor<16x16xf32>
  }
  memref.dealloc %tape : memref<?xtensor<16x16xf32>>
  tt.return %result : tensor<16x16xf32>
}

// The FP32 reader must keep its original tape, even with both casts.
// KEEP-LABEL: tt.func @keep_full(
// KEEP: %[[T:.*]] = memref.alloc() : memref<2xtensor<16x16xf32>>
// KEEP-NOT: memref.alloc
// KEEP: %[[FULL:.*]] = memref.load %[[T]]
// KEEP: arith.truncf %[[FULL]]
// KEEP: arith.truncf %[[FULL]]
// KEEP: arith.addf %[[FULL]],
tt.func @keep_full(%init: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %tape = memref.alloc() : memref<2xtensor<16x16xf32>>
  scf.for %i = %c0 to %c2 step %c1 : i32 {
    %slot = arith.index_castui %i : i32 to index
    memref.store %init, %tape[%slot] : memref<2xtensor<16x16xf32>>
  }
  %result = scf.for %j = %c0 to %c2 step %c1 iter_args(%s = %init) -> (tensor<16x16xf32>) : i32 {
    %rev = arith.subi %c1, %j : i32
    %slot = arith.index_castui %rev : i32 to index
    %h = memref.load %tape[%slot] : memref<2xtensor<16x16xf32>>
    %f = arith.truncf %h : tensor<16x16xf32> to tensor<16x16xf16>
    %b = arith.truncf %h : tensor<16x16xf32> to tensor<16x16xbf16>
    %x = arith.extf %f : tensor<16x16xf16> to tensor<16x16xf32>
    %y = arith.extf %b : tensor<16x16xbf16> to tensor<16x16xf32>
    %a = arith.addf %h, %x : tensor<16x16xf32>
    %b2 = arith.addf %a, %y : tensor<16x16xf32>
    %next = arith.addf %s, %b2 : tensor<16x16xf32>
    scf.yield %next : tensor<16x16xf32>
  }
  memref.dealloc %tape : memref<2xtensor<16x16xf32>>
  tt.return %result : tensor<16x16xf32>
}
