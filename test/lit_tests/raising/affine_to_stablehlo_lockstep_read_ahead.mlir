// RUN: enzymexlamlir-opt %s --raise-affine-to-stablehlo --split-input-file | FileCheck %s

// A loop raised in lock step runs each of its operations for all the
// iterations at once, in the order they are written in. Here the store is
// written first, and iteration i loads an element, m[i + 1], that iteration
// i + 2 stores to: with all the stores ahead of all the loads, the load would
// see what the later iteration stores. The loop stays a loop.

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
// CHECK: stablehlo.while
// CHECK: %[[M:.+]] = stablehlo.dynamic_update_slice %iterArg
// CHECK: stablehlo.dynamic_slice %[[M]],

// -----

// The same two accesses with the load written first: all the loads are ahead
// of all the stores, as each was ahead of the later iteration's store.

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
// was ahead of the load.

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

// The store and the load in the two branches of a conditional, the store in
// the first: iterations 1 and 2 load m[2] and m[3], which iterations 3 and 4
// store to.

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
