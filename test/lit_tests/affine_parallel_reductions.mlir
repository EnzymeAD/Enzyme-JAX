// RUN: enzymexlamlir-opt %s --affine-parallel-reductions | FileCheck %s

#map = affine_map<() -> ()>
#map1 = affine_map<(d0) -> (d0)>
module {
// Every iteration adds into the one element of a 0-d memref.

// CHECK-LABEL:   func.func @scalar_accumulation(
// CHECK-SAME:      %[[ARR:.*]]: memref<128xf32>, %[[ACC:.*]]: memref<f32>)
// CHECK:           %[[RED:.*]] = affine.parallel (%[[I:.*]]) = (0) to (128) reduce ("addf") -> (f32) {
// CHECK:             %[[V:.*]] = affine.load %[[ARR]][%[[I]]] : memref<128xf32>
// CHECK-NOT:         enzyme.affine_atomic_rmw
// CHECK:             affine.yield %[[V]] : f32
// CHECK:           }
// CHECK:           enzyme.affine_atomic_rmw addf %[[RED]], %[[ACC]], ({{.*}}) [] monotonic fastmath<fast> : (f32, memref<f32>) -> f32
  func.func @scalar_accumulation(%arr: memref<128xf32>, %acc: memref<f32>) {
    affine.parallel (%i) = (0) to (128) {
      %v = affine.load %arr[%i] : memref<128xf32>
      %r = enzyme.affine_atomic_rmw addf %v, %acc, (#map) [] monotonic fastmath<fast> : (f32, memref<f32>) -> f32
    }
    return
  }

// Two accumulations of different kinds into two memrefs.

// CHECK-LABEL:   func.func @two_accumulations(
// CHECK-SAME:      %[[ARR:.*]]: memref<128xi32>, %[[SUM:.*]]: memref<i32>, %[[MAX:.*]]: memref<i32>)
// CHECK:           %[[RED:.*]]:2 = affine.parallel (%[[I:.*]]) = (0) to (128) reduce ("addi", "maxs") -> (i32, i32) {
// CHECK:             %[[V:.*]] = affine.load %[[ARR]][%[[I]]] : memref<128xi32>
// CHECK:             affine.yield %[[V]], %[[V]] : i32, i32
// CHECK:           }
// CHECK:           enzyme.affine_atomic_rmw addi %[[RED]]#0, %[[SUM]], ({{.*}}) [] monotonic
// CHECK:           enzyme.affine_atomic_rmw maxs %[[RED]]#1, %[[MAX]], ({{.*}}) [] monotonic
  func.func @two_accumulations(%arr: memref<128xi32>, %sum: memref<i32>, %max: memref<i32>) {
    affine.parallel (%i) = (0) to (128) {
      %v = affine.load %arr[%i] : memref<128xi32>
      %r0 = enzyme.affine_atomic_rmw addi %v, %sum, (#map) [] monotonic : (i32, memref<i32>) -> i32
      %r1 = enzyme.affine_atomic_rmw maxs %v, %max, (#map) [] monotonic : (i32, memref<i32>) -> i32
    }
    return
  }

// The value the memref held before the accumulation is used.

// CHECK-LABEL:   func.func @result_used(
// CHECK:           affine.parallel (%{{.*}}) = (0) to (128) {
// CHECK:             enzyme.affine_atomic_rmw addf
  func.func @result_used(%arr: memref<128xf32>, %acc: memref<f32>) {
    affine.parallel (%i) = (0) to (128) {
      %v = affine.load %arr[%i] : memref<128xf32>
      %r = enzyme.affine_atomic_rmw addf %v, %acc, (#map) [] monotonic : (f32, memref<f32>) -> f32
      affine.store %r, %arr[%i] : memref<128xf32>
    }
    return
  }

// The memref is read in the loop.

// CHECK-LABEL:   func.func @memref_read(
// CHECK:           affine.parallel (%{{.*}}) = (0) to (128) {
// CHECK:             enzyme.affine_atomic_rmw addf
  func.func @memref_read(%arr: memref<128xf32>, %acc: memref<f32>) {
    affine.parallel (%i) = (0) to (128) {
      %v = affine.load %acc[] : memref<f32>
      %r = enzyme.affine_atomic_rmw addf %v, %acc, (#map) [] monotonic : (f32, memref<f32>) -> f32
    }
    return
  }

// The ordering orders the other accesses of the loop.

// CHECK-LABEL:   func.func @acq_rel(
// CHECK:           affine.parallel (%{{.*}}) = (0) to (128) {
// CHECK:             enzyme.affine_atomic_rmw addf
  func.func @acq_rel(%arr: memref<128xf32>, %acc: memref<f32>) {
    affine.parallel (%i) = (0) to (128) {
      %v = affine.load %arr[%i] : memref<128xf32>
      %r = enzyme.affine_atomic_rmw addf %v, %acc, (#map) [] acq_rel : (f32, memref<f32>) -> f32
    }
    return
  }

// TODO: The accumulation is in a loop nested in the body.

// CHECK-LABEL:   func.func @nested_for(
// CHECK:           affine.parallel (%{{.*}}) = (0) to (128) {
// CHECK:             affine.for
// CHECK:               enzyme.affine_atomic_rmw addf
  func.func @nested_for(%arr: memref<128x16xf32>, %acc: memref<f32>) {
    affine.parallel (%i) = (0) to (128) {
      affine.for %j = 0 to 16 {
        %v = affine.load %arr[%i, %j] : memref<128x16xf32>
        %r = enzyme.affine_atomic_rmw addf %v, %acc, (#map) [] monotonic : (f32, memref<f32>) -> f32
      }
    }
    return
  }

// The accumulation into the 0-d memref is raised, the one into the 1-d memref
// stays in the loop.

// CHECK-LABEL:   func.func @mixed_ranks(
// CHECK-SAME:      %[[ARR:.*]]: memref<128xf32>, %[[ACC:.*]]: memref<f32>, %[[OUT:.*]]: memref<128xf32>)
// CHECK:           %[[RED:.*]] = affine.parallel (%[[I:.*]]) = (0) to (128) reduce ("addf") -> (f32) {
// CHECK:             %[[V:.*]] = affine.load %[[ARR]][%[[I]]] : memref<128xf32>
// CHECK:             enzyme.affine_atomic_rmw addf %[[V]], %[[OUT]], ({{.*}}) [%[[I]]] monotonic
// CHECK:             affine.yield %[[V]] : f32
// CHECK:           }
// CHECK:           enzyme.affine_atomic_rmw addf %[[RED]], %[[ACC]], ({{.*}}) [] monotonic
  func.func @mixed_ranks(%arr: memref<128xf32>, %acc: memref<f32>, %out: memref<128xf32>) {
    affine.parallel (%i) = (0) to (128) {
      %v = affine.load %arr[%i] : memref<128xf32>
      %r0 = enzyme.affine_atomic_rmw addf %v, %acc, (#map) [] monotonic : (f32, memref<f32>) -> f32
      %r1 = enzyme.affine_atomic_rmw addf %v, %out, (#map1) [%i] monotonic : (f32, memref<128xf32>) -> f32
    }
    return
  }

// The accumulation into %b is raised; those into %a are not, as one of them
// has its result used.

// CHECK-LABEL:   func.func @one_memref_blocked(
// CHECK-SAME:      %[[ARR:.*]]: memref<128xf32>, %[[A:.*]]: memref<f32>, %[[B:.*]]: memref<f32>)
// CHECK:           %[[RED:.*]] = affine.parallel (%{{.*}}) = (0) to (128) reduce ("addf") -> (f32) {
// CHECK:             enzyme.affine_atomic_rmw addf %{{.*}}, %[[A]]
// CHECK:             enzyme.affine_atomic_rmw addf %{{.*}}, %[[A]]
// CHECK-NOT:         enzyme.affine_atomic_rmw
// CHECK:             affine.yield
// CHECK:           }
// CHECK:           enzyme.affine_atomic_rmw addf %[[RED]], %[[B]], ({{.*}}) [] monotonic
  func.func @one_memref_blocked(%arr: memref<128xf32>, %a: memref<f32>, %b: memref<f32>) {
    affine.parallel (%i) = (0) to (128) {
      %v = affine.load %arr[%i] : memref<128xf32>
      %r0 = enzyme.affine_atomic_rmw addf %v, %a, (#map) [] monotonic : (f32, memref<f32>) -> f32
      %r1 = enzyme.affine_atomic_rmw addf %r0, %a, (#map) [] monotonic : (f32, memref<f32>) -> f32
      %r2 = enzyme.affine_atomic_rmw addf %v, %b, (#map) [] monotonic : (f32, memref<f32>) -> f32
    }
    return
  }

// The accumulation after the loop keeps ignore_denormal_mode, without which
// an f32 addf lowers to a compare-and-swap loop instead of a native atomic.

// CHECK-LABEL:   func.func @ignore_denormal_mode(
// CHECK:           %[[RED:.*]] = affine.parallel (%{{.*}}) = (0) to (128) reduce ("addf") -> (f32) {
// CHECK:           enzyme.affine_atomic_rmw addf %[[RED]], %{{.*}}, ({{.*}}) [] monotonic ignore_denormal_mode : (f32, memref<f32>) -> f32
  func.func @ignore_denormal_mode(%arr: memref<128xf32>, %acc: memref<f32>) {
    affine.parallel (%i) = (0) to (128) {
      %v = affine.load %arr[%i] : memref<128xf32>
      %r = enzyme.affine_atomic_rmw addf %v, %acc, (#map) [] monotonic ignore_denormal_mode : (f32, memref<f32>) -> f32
    }
    return
  }
}
