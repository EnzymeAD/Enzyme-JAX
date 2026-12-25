// RUN: enzymexlamlir-opt %s --raise-affine-to-stablehlo --split-input-file | FileCheck %s

// A loop raised in lock step runs each operation of its body for all the
// iterations at once, one operation after the other. Here the store is
// written first, and iteration i loads an element, m[i + 1], that iteration
// i + 2 stores to: with all the stores ahead of all the loads, the load would
// see what the later iteration stores. Within an iteration the two touch
// different elements, so the load can go ahead of the store, and in that order
// lock step keeps the dependence.

func.func @store_then_load_ahead(%out: memref<8xf64>, %m: memref<8xf64>) {
  %c = arith.constant 77.0 : f64
  affine.for %i = 1 to 6 {
    affine.store %c, %m[%i - 1] : memref<8xf64>
    %v = affine.load %m[%i + 1] : memref<8xf64>
    affine.store %v, %out[%i] : memref<8xf64>
  }
  return
}

// CHECK-LABEL: func.func private @store_then_load_ahead_raised(
// CHECK-NOT: stablehlo.while
// CHECK: %[[V:.+]] = stablehlo.slice %arg1 [2:7]
// CHECK: stablehlo.dynamic_update_slice %arg1,
// CHECK: stablehlo.dynamic_update_slice %arg0, %[[V]],

// -----

// The same two accesses with the load written first: nothing moves.

func.func @load_ahead_then_store(%out: memref<8xf64>, %m: memref<8xf64>) {
  %c = arith.constant 77.0 : f64
  affine.for %i = 1 to 6 {
    %v = affine.load %m[%i + 1] : memref<8xf64>
    affine.store %c, %m[%i - 1] : memref<8xf64>
    affine.store %v, %out[%i] : memref<8xf64>
  }
  return
}

// CHECK-LABEL: func.func private @load_ahead_then_store_raised(
// CHECK-NOT: stablehlo.while
// CHECK: %[[V:.+]] = stablehlo.slice %arg1 [2:7]
// CHECK: stablehlo.dynamic_update_slice %arg1,
// CHECK: stablehlo.dynamic_update_slice %arg0, %[[V]],

// -----

// The store written first, and iteration i loads what iteration i - 2 stored:
// all the stores are ahead of all the loads, as the earlier iteration's store
// was ahead of the load. Nothing moves.

func.func @store_then_load_behind(%out: memref<8xf64>, %m: memref<8xf64>) {
  %c = arith.constant 77.0 : f64
  affine.for %i = 1 to 6 {
    affine.store %c, %m[%i + 1] : memref<8xf64>
    %v = affine.load %m[%i - 1] : memref<8xf64>
    affine.store %v, %out[%i] : memref<8xf64>
  }
  return
}

// CHECK-LABEL: func.func private @store_then_load_behind_raised(
// CHECK-NOT: stablehlo.while
// CHECK: %[[M:.+]] = stablehlo.dynamic_update_slice %arg1,
// CHECK: %[[V:.+]] = stablehlo.slice %[[M]] [0:5]
// CHECK: stablehlo.dynamic_update_slice %arg0, %[[V]],

// -----

// That load written first: now the store has to go ahead of it, and the store
// that uses what it loads stays behind it.

func.func @load_behind_then_store(%out: memref<8xf64>, %m: memref<8xf64>) {
  %c = arith.constant 77.0 : f64
  affine.for %i = 1 to 6 {
    %v = affine.load %m[%i - 1] : memref<8xf64>
    affine.store %v, %out[%i] : memref<8xf64>
    affine.store %c, %m[%i + 1] : memref<8xf64>
  }
  return
}

// CHECK-LABEL: func.func private @load_behind_then_store_raised(
// CHECK-NOT: stablehlo.while
// CHECK: %[[M:.+]] = stablehlo.dynamic_update_slice %arg1,
// CHECK: %[[V:.+]] = stablehlo.slice %[[M]] [0:5]
// CHECK: stablehlo.dynamic_update_slice %arg0, %[[V]],

// -----

// The second load reads an element the next iteration stores to, and goes
// ahead of the store. The first reads what its own iteration stored, and stays
// behind it.

func.func @load_of_what_the_iteration_stored(%out: memref<8xf64>, %m: memref<8xf64>) {
  %c = arith.constant 77.0 : f64
  affine.for %i = 1 to 6 {
    affine.store %c, %m[%i] : memref<8xf64>
    %v = affine.load %m[%i] : memref<8xf64>
    %w = affine.load %m[%i + 1] : memref<8xf64>
    %s = arith.addf %v, %w : f64
    affine.store %s, %out[%i] : memref<8xf64>
  }
  return
}

// CHECK-LABEL: func.func private @load_of_what_the_iteration_stored_raised(
// CHECK-NOT: stablehlo.while
// CHECK: %[[W:.+]] = stablehlo.slice %arg1 [2:7]
// CHECK: %[[M:.+]] = stablehlo.dynamic_update_slice %arg1,
// CHECK: %[[V:.+]] = stablehlo.slice %[[M]] [1:6]
// CHECK: arith.addf %[[V]], %[[W]]

// -----

// Each iteration stores what it computes from the element the one before it
// stored: no order of the two keeps that, and the loop stays a loop.

func.func @recurrence(%m: memref<8xf64>) {
  %c = arith.constant 2.0 : f64
  affine.for %i = 1 to 6 {
    %v = affine.load %m[%i - 1] : memref<8xf64>
    %d = arith.mulf %v, %c : f64
    affine.store %d, %m[%i] : memref<8xf64>
  }
  return
}

// CHECK-LABEL: func.func private @recurrence_raised(
// CHECK: stablehlo.while

// -----

// Iteration 1 loads m[4], which iteration 2 stores to, so the load would have
// to go ahead of the store; iteration 3 stores to m[6] and then loads it, so
// it has to stay behind. The loop stays a loop.

func.func @store_and_load_that_cross(%out: memref<8xf64>, %m: memref<8xf64>) {
  %c = arith.constant 77.0 : f64
  affine.for %i = 1 to 4 {
    affine.store %c, %m[2 * %i] : memref<8xf64>
    %v = affine.load %m[%i + 3] : memref<8xf64>
    affine.store %v, %out[%i] : memref<8xf64>
  }
  return
}

// CHECK-LABEL: func.func private @store_and_load_that_cross_raised(
// CHECK: stablehlo.while

// -----

// Two stores: iteration i + 1 stores 77 to the element iteration i stored 88
// to, so the store of 88 goes first.

func.func @two_stores(%m: memref<8xf64>) {
  %c = arith.constant 77.0 : f64
  %d = arith.constant 88.0 : f64
  affine.for %i = 1 to 6 {
    affine.store %c, %m[%i + 1] : memref<8xf64>
    affine.store %d, %m[%i + 2] : memref<8xf64>
  }
  return
}

// CHECK-LABEL: func.func private @two_stores_raised(
// CHECK-NOT: stablehlo.while
// CHECK-DAG: %[[C:.+]] = stablehlo.constant dense<7.700000e+01>
// CHECK-DAG: %[[D:.+]] = stablehlo.constant dense<8.800000e+01>
// CHECK: %[[BD:.+]] = stablehlo.broadcast_in_dim %[[D]]
// CHECK: %[[M:.+]] = stablehlo.dynamic_update_slice %arg0, %[[BD]],
// CHECK: %[[BC:.+]] = stablehlo.broadcast_in_dim %[[C]]
// CHECK: stablehlo.dynamic_update_slice %[[M]], %[[BC]],

// -----

// The operations that move are conditionals: the store to m goes ahead of the
// load, and the store of what was loaded stays behind it.

#set = affine_set<(d0) : (d0 - 2 >= 0)>
func.func @stores_under_conditions(%out: memref<8xf64>, %m: memref<8xf64>) {
  %c = arith.constant 77.0 : f64
  affine.for %i = 1 to 6 {
    %v = affine.load %m[%i - 1] : memref<8xf64>
    affine.if #set(%i) {
      affine.store %v, %out[%i] : memref<8xf64>
    }
    affine.if #set(%i) {
      affine.store %c, %m[%i + 1] : memref<8xf64>
    }
  }
  return
}

// CHECK-LABEL: func.func private @stores_under_conditions_raised(
// CHECK-NOT: stablehlo.while
// CHECK: %[[M:.+]] = stablehlo.dynamic_update_slice %arg1,
// CHECK: %[[V:.+]] = stablehlo.slice %[[M]] [0:5]
// CHECK: %[[S:.+]] = stablehlo.select %{{.+}}, %[[V]],
// CHECK: stablehlo.dynamic_update_slice %arg0, %[[S]],

// -----

// The loop above summing what it loads.

func.func @sum(%out: memref<8xf64>, %m: memref<8xf64>) {
  %c = arith.constant 77.0 : f64
  %zero = arith.constant 0.0 : f64
  %s = affine.for %i = 1 to 6 iter_args(%acc = %zero) -> f64 {
    affine.store %c, %m[%i - 1] : memref<8xf64>
    %v = affine.load %m[%i + 1] : memref<8xf64>
    %n = arith.addf %acc, %v : f64
    affine.yield %n : f64
  }
  affine.store %s, %out[0] : memref<8xf64>
  return
}

// CHECK-LABEL: func.func private @sum_raised(
// CHECK-NOT: stablehlo.while
// CHECK: %[[V:.+]] = stablehlo.slice %arg1 [2:7]
// CHECK: stablehlo.dynamic_update_slice %arg1,
// CHECK: "stablehlo.reduce_window"(%[[V]],

// -----

// With a product in place of the sum the loop is not raised in lock step
// after all, and what is raised is the loop as it is written: the store, then
// the load.

func.func @product(%out: memref<8xf64>, %m: memref<8xf64>) {
  %c = arith.constant 77.0 : f64
  %one = arith.constant 1.0 : f64
  %s = affine.for %i = 1 to 6 iter_args(%acc = %one) -> f64 {
    affine.store %c, %m[%i - 1] : memref<8xf64>
    %v = affine.load %m[%i + 1] : memref<8xf64>
    %n = arith.mulf %acc, %v : f64
    affine.yield %n : f64
  }
  affine.store %s, %out[0] : memref<8xf64>
  return
}

// CHECK-LABEL: func.func private @product_raised(
// CHECK: stablehlo.while
// CHECK: %[[M:.+]] = stablehlo.dynamic_update_slice %iterArg
// CHECK: stablehlo.dynamic_slice %[[M]],

// -----

// The store and the load in the two branches of one conditional, the store in
// the first: iterations 1 and 2 load m[2] and m[3], which iterations 3 and 4
// store to. The two are one operation of the body, which nothing takes apart.

#set = affine_set<(d0) : (d0 - 3 >= 0)>
func.func @store_in_then_load_ahead_in_else(%out: memref<8xf64>, %m: memref<8xf64>) {
  %c = arith.constant 77.0 : f64
  affine.for %i = 1 to 6 {
    affine.if #set(%i) {
      affine.store %c, %m[%i - 1] : memref<8xf64>
    } else {
      %v = affine.load %m[%i + 1] : memref<8xf64>
      affine.store %v, %out[%i] : memref<8xf64>
    }
  }
  return
}

// CHECK-LABEL: func.func private @store_in_then_load_ahead_in_else_raised(
// CHECK: stablehlo.while

// -----

// A body that also keeps a value in a buffer of its own is left in the order
// it is in, and stays a loop.

func.func @buffer_of_its_own(%out: memref<8xf64>, %m: memref<8xf64>) {
  %c = arith.constant 77.0 : f64
  affine.for %i = 1 to 6 {
    %t = memref.alloca() : memref<1xf64>
    affine.store %c, %m[%i - 1] : memref<8xf64>
    %v = affine.load %m[%i + 1] : memref<8xf64>
    affine.store %v, %t[0] : memref<1xf64>
    %w = affine.load %t[0] : memref<1xf64>
    affine.store %w, %out[%i] : memref<8xf64>
  }
  return
}

// CHECK-LABEL: func.func private @buffer_of_its_own_raised(
// CHECK: stablehlo.while
// CHECK: %[[M:.+]] = stablehlo.dynamic_update_slice %iterArg
// CHECK: stablehlo.dynamic_slice %[[M]],
