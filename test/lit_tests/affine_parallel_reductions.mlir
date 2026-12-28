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

// The address depends on %j only: an inner loop over the other dimensions
// reduces the values, and the scatter into %out moves into it.

// CHECK-LABEL:   func.func @partial_accumulation(
// CHECK-SAME:      %[[ARR:.*]]: memref<32x64x128xf32>, %[[ROWS:.*]]: memref<70xf32>, %[[ACC:.*]]: memref<f32>, %[[OUT:.*]]: memref<32x64x128xf32>)
// CHECK:           affine.parallel (%[[J:.*]]) = (0) to (64) {
// CHECK:             %[[RED:.*]]:2 = affine.parallel (%[[I:.*]], %[[K:.*]]) = (0, 0) to (32, 128) reduce ("addf", "addf") -> (f32, f32) {
// CHECK:               %[[V:.*]] = affine.load %[[ARR]][%[[I]], %[[J]], %[[K]]]
// CHECK:               enzyme.affine_atomic_rmw addf %[[V]], %[[OUT]], ({{.*}}) [%[[I]], %[[J]], %[[K]]]
// CHECK-NOT:           enzyme.affine_atomic_rmw
// CHECK:               affine.yield %[[V]], %[[V]] : f32, f32
// CHECK:             }
// CHECK-DAG:         enzyme.affine_atomic_rmw addf %[[RED]]#0, %[[ROWS]], ({{.*}}) [%[[J]]] monotonic
// CHECK-DAG:         enzyme.affine_atomic_rmw addf %[[RED]]#1, %[[ACC]], ({{.*}}) [] monotonic
// CHECK:           }
  func.func @partial_accumulation(%arr: memref<32x64x128xf32>, %rows: memref<70xf32>, %acc: memref<f32>, %out: memref<32x64x128xf32>) {
    affine.parallel (%i, %j, %k) = (0, 0, 0) to (32, 64, 128) {
      %v = affine.load %arr[%i, %j, %k] : memref<32x64x128xf32>
      %r0 = enzyme.affine_atomic_rmw addf %v, %rows, (affine_map<(d0) -> (d0 + 5)>) [%j] monotonic : (f32, memref<70xf32>) -> f32
      %r1 = enzyme.affine_atomic_rmw addf %v, %acc, (#map) [] monotonic : (f32, memref<f32>) -> f32
      %r2 = enzyme.affine_atomic_rmw addf %v, %out, (affine_map<(d0, d1, d2) -> (d0, d1, d2)>) [%i, %j, %k] monotonic : (f32, memref<32x64x128xf32>) -> f32
    }
    return
  }

// Together the addresses depend on all dimensions: the loop reduces for the
// fewer addresses, those of %a.

// CHECK-LABEL:   func.func @partial_accumulations_all_dims(
// CHECK-SAME:      %{{.*}}: memref<32x64xf32>, %[[A:.*]]: memref<32xf32>, %[[B:.*]]: memref<64xf32>)
// CHECK:           affine.parallel (%[[I:.*]]) = (0) to (32) {
// CHECK:             %[[RED:.*]] = affine.parallel (%[[J:.*]]) = (0) to (64) reduce ("addf") -> (f32) {
// CHECK:               enzyme.affine_atomic_rmw addf %{{.*}}, %[[B]], ({{.*}}) [%[[J]]]
// CHECK:             enzyme.affine_atomic_rmw addf %[[RED]], %[[A]], ({{.*}}) [%[[I]]]
  func.func @partial_accumulations_all_dims(%arr: memref<32x64xf32>, %a: memref<32xf32>, %b: memref<64xf32>) {
    affine.parallel (%i, %j) = (0, 0) to (32, 64) {
      %v = affine.load %arr[%i, %j] : memref<32x64xf32>
      %r0 = enzyme.affine_atomic_rmw addf %v, %a, (#map1) [%i] monotonic : (f32, memref<32xf32>) -> f32
      %r1 = enzyme.affine_atomic_rmw addf %v, %b, (#map1) [%j] monotonic : (f32, memref<64xf32>) -> f32
    }
    return
  }

// The barrier synchronizes the iterations of the whole loop.

// CHECK-LABEL:   func.func @partial_accumulation_barrier(
// CHECK:           affine.parallel (%{{.*}}, %{{.*}}) = (0, 0) to (32, 64) {
// CHECK-NOT:         affine.parallel
// CHECK:             enzyme.affine_atomic_rmw addf
  func.func @partial_accumulation_barrier(%arr: memref<32x64xf32>, %a: memref<32xf32>) {
    affine.parallel (%i, %j) = (0, 0) to (32, 64) {
      %v = affine.load %arr[%i, %j] : memref<32x64xf32>
      "enzymexla.barrier"(%i, %j) : (index, index) -> ()
      %r = enzyme.affine_atomic_rmw addf %v, %a, (#map1) [%i] monotonic : (f32, memref<32xf32>) -> f32
    }
    return
  }

// Both loops reduce, which leaves one accumulation.

// CHECK-LABEL:   func.func @nested_parallel(
// CHECK:           %[[OUT:.*]] = affine.parallel (%{{.*}}) = (0) to (32) reduce ("addf") -> (f32) {
// CHECK:             %[[IN:.*]] = affine.parallel (%{{.*}}) = (0) to (64) reduce ("addf") -> (f32) {
// CHECK:             affine.yield %[[IN]] : f32
// CHECK:           enzyme.affine_atomic_rmw addf %[[OUT]]
  func.func @nested_parallel(%arr: memref<32x64xf32>, %acc: memref<f32>) {
    affine.parallel (%i) = (0) to (32) {
      affine.parallel (%j) = (0) to (64) {
        %v = affine.load %arr[%i, %j] : memref<32x64xf32>
        %r = enzyme.affine_atomic_rmw addf %v, %acc, (#map) [] monotonic : (f32, memref<f32>) -> f32
      }
    }
    return
  }

// The inner loop stays directly in the one it is nested in.

// CHECK-LABEL:   func.func @partial_accumulation_nested_parallel(
// CHECK:           affine.parallel (%[[I:.*]], %{{.*}}) = (0, 0) to (32, 64) {
// CHECK:             affine.parallel (%{{.*}}) = (0) to (16) {
// CHECK:             enzyme.affine_atomic_rmw addf %{{.*}}, %{{.*}}, ({{.*}}) [%[[I]]]
  func.func @partial_accumulation_nested_parallel(%arr: memref<32x64xf32>, %out: memref<16xf32>, %a: memref<32xf32>) {
    affine.parallel (%i, %j) = (0, 0) to (32, 64) {
      %v = affine.load %arr[%i, %j] : memref<32x64xf32>
      affine.parallel (%k) = (0) to (16) {
        affine.store %v, %out[%k] : memref<16xf32>
      }
      %r = enzyme.affine_atomic_rmw addf %v, %a, (#map1) [%i] monotonic : (f32, memref<32xf32>) -> f32
    }
    return
  }

// affine.parallel does not reduce index values.

// CHECK-LABEL:   func.func @index_accumulation(
// CHECK:           affine.parallel (%{{.*}}) = (0) to (128) {
// CHECK:             enzyme.affine_atomic_rmw addi
  func.func @index_accumulation(%arr: memref<128xindex>, %acc: memref<index>) {
    affine.parallel (%i) = (0) to (128) {
      %v = affine.load %arr[%i] : memref<128xindex>
      %r = enzyme.affine_atomic_rmw addi %v, %acc, (#map) [] monotonic : (index, memref<index>) -> index
    }
    return
  }

// An inner loop that reduces for %a too would have 8 iterations. The one for
// %b only has 512.

// CHECK-LABEL:   func.func @partial_accumulations_small_inner(
// CHECK-SAME:      %{{.*}}: memref<32x64x8xf32>, %[[A:.*]]: memref<32x64xf32>, %[[B:.*]]: memref<32xf32>)
// CHECK:           affine.parallel (%[[I:.*]]) = (0) to (32) {
// CHECK:             %[[RED:.*]] = affine.parallel (%[[J:.*]], %{{.*}}) = (0, 0) to (64, 8) reduce ("addf") -> (f32) {
// CHECK:               enzyme.affine_atomic_rmw addf %{{.*}}, %[[A]], ({{.*}}) [%[[I]], %[[J]]]
// CHECK:             enzyme.affine_atomic_rmw addf %[[RED]], %[[B]], ({{.*}}) [%[[I]]]
  func.func @partial_accumulations_small_inner(%arr: memref<32x64x8xf32>, %a: memref<32x64xf32>, %b: memref<32xf32>) {
    affine.parallel (%i, %j, %k) = (0, 0, 0) to (32, 64, 8) {
      %v = affine.load %arr[%i, %j, %k] : memref<32x64x8xf32>
      %r0 = enzyme.affine_atomic_rmw addf %v, %a, (affine_map<(d0, d1) -> (d0, d1)>) [%i, %j] monotonic : (f32, memref<32x64xf32>) -> f32
      %r1 = enzyme.affine_atomic_rmw addf %v, %b, (#map1) [%i] monotonic : (f32, memref<32xf32>) -> f32
    }
    return
  }

// A small inner loop is still better than none.

// CHECK-LABEL:   func.func @partial_accumulation_only_small_inner(
// CHECK:           affine.parallel (%{{.*}}, %{{.*}}) = (0, 0) to (32, 64) {
// CHECK:             affine.parallel (%{{.*}}) = (0) to (8) reduce ("addf") -> (f32) {
  func.func @partial_accumulation_only_small_inner(%arr: memref<32x64x8xf32>, %a: memref<32x64xf32>) {
    affine.parallel (%i, %j, %k) = (0, 0, 0) to (32, 64, 8) {
      %v = affine.load %arr[%i, %j, %k] : memref<32x64x8xf32>
      %r = enzyme.affine_atomic_rmw addf %v, %a, (affine_map<(d0, d1) -> (d0, d1)>) [%i, %j] monotonic : (f32, memref<32x64xf32>) -> f32
    }
    return
  }
}
