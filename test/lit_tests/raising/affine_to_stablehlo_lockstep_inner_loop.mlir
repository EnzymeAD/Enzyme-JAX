// RUN: enzymexlamlir-opt %s --raise-affine-to-stablehlo --split-input-file | FileCheck %s

// A loop inside the body of a loop raised in lock step is one operation of
// that body like any other: it runs for all the iterations at once, behind
// the operations written ahead of it and ahead of those written behind it.
// Here the first loop over j stores to row i + 1 and the second loads row
// i - 1, which the iteration two before stored to: with all of the first
// ahead of all of the second, the loads see those stores.

func.func @two_loops(%out: memref<8x4xf64>, %m: memref<8x4xf64>) {
  %c = arith.constant 77.0 : f64
  affine.for %i = 1 to 6 {
    affine.for %j = 0 to 4 {
      affine.store %c, %m[%i + 1, %j] : memref<8x4xf64>
    }
    affine.for %j = 0 to 4 {
      %v = affine.load %m[%i - 1, %j] : memref<8x4xf64>
      affine.store %v, %out[%i, %j] : memref<8x4xf64>
    }
  }
  return
}

// CHECK-LABEL: func.func private @two_loops_raised(
// CHECK-NOT: stablehlo.while
// CHECK: %[[M:.+]] = stablehlo.dynamic_update_slice %arg1,
// CHECK: %[[V:.+]] = stablehlo.slice %[[M]] [0:5, 0:4]
// CHECK: stablehlo.dynamic_update_slice %arg0, %[[V]],

// -----

// The loop over j stores to row i - 1, and the load written behind it reads
// row i + 1, which iteration i + 2 stores to: the load goes ahead of the loop.

func.func @loop_then_load_ahead(%out: memref<8xf64>, %m: memref<8x4xf64>) {
  %c = arith.constant 77.0 : f64
  affine.for %i = 1 to 6 {
    affine.for %j = 0 to 4 {
      affine.store %c, %m[%i - 1, %j] : memref<8x4xf64>
    }
    %v = affine.load %m[%i + 1, 0] : memref<8x4xf64>
    affine.store %v, %out[%i] : memref<8xf64>
  }
  return
}

// CHECK-LABEL: func.func private @loop_then_load_ahead_raised(
// CHECK-NOT: stablehlo.while
// CHECK: %[[V:.+]] = stablehlo.slice %arg1 [2:7, 0:1]
// CHECK: %[[R:.+]] = stablehlo.reshape %[[V]]
// CHECK: stablehlo.dynamic_update_slice %arg1,
// CHECK: stablehlo.dynamic_update_slice %arg0, %[[R]],

// -----

// The store to m and the load of m are in one loop inside the body, and the
// load reads what the iteration before stored one column further on. The
// store is written first, and with the loop over j raised in lock step in
// turn, all its stores would run ahead of all its loads. But this loop over j
// carries s from column to column and is raised as a loop, which loads column
// j + 1 of the row above before it has stored to it. How a loop inside the
// body runs two of its own accesses is not known when the loop around it is
// looked at, which stays a loop.

func.func @in_one_loop(%out: memref<8x8xf64>, %m: memref<8x8xf64>, %s: memref<8x8xf64>) {
  %c = arith.constant 77.0 : f64
  affine.for %i = 1 to 6 {
    affine.for %j = 0 to 4 {
      affine.store %c, %m[%i, %j] : memref<8x8xf64>
      %v = affine.load %m[%i - 1, %j + 1] : memref<8x8xf64>
      affine.store %v, %out[%i, %j] : memref<8x8xf64>
      %p = affine.load %s[%i, %j] : memref<8x8xf64>
      affine.store %p, %s[%i, %j + 1] : memref<8x8xf64>
    }
  }
  return
}

// CHECK-LABEL: func.func private @in_one_loop_raised(
// CHECK: stablehlo.while
// CHECK: stablehlo.while
