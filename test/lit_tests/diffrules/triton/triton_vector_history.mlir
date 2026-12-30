// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=recurrence gradient-args=0 gradient-grid=1,1,1 cuda-atomic-add=true schedule-loop-loads=3" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=recurrence gradient-args=0 gradient-grid=1,1,1 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=recurrence gradient-args=0 gradient-grid=1,1,1 cuda-atomic-add=true schedule-loop-loads=1" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/arith.subi %c2, %i/arith.subi %c2, %c0/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=recurrence gradient-args=0 gradient-grid=1,1,1 cuda-atomic-add=true schedule-loop-loads=3" | FileCheck %s --check-prefix=KEEP
// RUN: sed -e 's/3xtensor/17xtensor/g' -e 's/ constant 3 : i32/ constant 17 : i32/' -e 's/ constant 2 : i32/ constant 16 : i32/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=recurrence gradient-args=0 gradient-grid=1,1,1 cuda-atomic-add=true schedule-loop-loads=3" | FileCheck %s --check-prefix=KEEP

// Two histories share a pair of sweeps. Slot 2 is consumed first, and
// both loop results feed the final value. Keep a mismatched index, a
// long loop or a launch without scheduling enabled.
tt.func @recurrence(%dx: !tt.ptr<f32>, %x: tensor<32xf32>, %s: tensor<32xf32>) -> tensor<32xf32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %c3 = arith.constant 3 : i32
  %hist = memref.alloc() : memref<3xtensor<32xf32>>
  %flags = memref.alloc() : memref<3xtensor<32xi1>>
  %y = scf.for %i = %c0 to %c3 step %c1 iter_args(%a = %x) -> tensor<32xf32> : i32 {
    %j = arith.index_castui %i : i32 to index
    %cond = arith.cmpf olt, %a, %s : tensor<32xf32>
    memref.store %a, %hist[%j] : memref<3xtensor<32xf32>>
    memref.store %cond, %flags[%j] : memref<3xtensor<32xi1>>
    %next = arith.addf %a, %s : tensor<32xf32>
    scf.yield %next : tensor<32xf32>
  }
  %z = scf.for %i = %c0 to %c3 step %c1 iter_args(%b = %y) -> tensor<32xf32> : i32 {
    %r = arith.subi %c2, %i : i32
    %j = arith.index_castui %r : i32 to index
    %v = memref.load %hist[%j] : memref<3xtensor<32xf32>>
    %cond = memref.load %flags[%j] : memref<3xtensor<32xi1>>
    %w = arith.mulf %b, %v : tensor<32xf32>
    %next = arith.select %cond, %b, %w : tensor<32xi1>, tensor<32xf32>
    scf.yield %next : tensor<32xf32>
  }
  memref.dealloc %hist : memref<3xtensor<32xf32>>
  memref.dealloc %flags : memref<3xtensor<32xi1>>
  tt.return %z : tensor<32xf32>
}
// CHECK-LABEL: tt.func @recurrence(
// CHECK-NOT: memref
// CHECK-NOT: scf.for
// CHECK: %[[P0:.*]] = arith.cmpf olt, %arg1, %arg2
// CHECK: %[[A:.*]] = arith.addf %arg1, %arg2
// CHECK: %[[P1:.*]] = arith.cmpf olt, %[[A]], %arg2
// CHECK: %[[B:.*]] = arith.addf %[[A]], %arg2
// CHECK: %[[P2:.*]] = arith.cmpf olt, %[[B]], %arg2
// CHECK: %[[C:.*]] = arith.addf %[[B]], %arg2
// CHECK: %[[M2:.*]] = arith.mulf %[[C]], %[[B]]
// CHECK: %[[S2:.*]] = arith.select %[[P2]], %[[C]], %[[M2]]
// CHECK: %[[M1:.*]] = arith.mulf %[[S2]], %[[A]]
// CHECK: %[[S1:.*]] = arith.select %[[P1]], %[[S2]], %[[M1]]
// CHECK: %[[M0:.*]] = arith.mulf %[[S1]], %arg1
// CHECK: %[[S0:.*]] = arith.select %[[P0]], %[[S1]], %[[M0]]
// CHECK-NEXT: tt.return %[[S0]]
// KEEP-LABEL: tt.func @recurrence(
// KEEP: memref.alloc
// KEEP: scf.for
// KEEP: memref.store
// KEEP: scf.for
// KEEP: memref.load
