// RUN: enzymexlamlir-opt %s --affine-cfg --split-input-file | FileCheck %s

module {
  func.func private @use(%arg0: f32)
  func.func @affine2(%arg0: f32, %arg1: memref<?xf32>) {
    affine.parallel (%arg2) = (0) to (4) {
      %0 = memref.atomic_rmw addf %arg0, %arg1[%arg2] : (f32, memref<?xf32>) -> f32
      func.call @use(%0) : (f32) -> ()
    }
    return
  }
}

// CHECK: #[[$ATTR_0:.+]] = affine_map<(d0) -> (d0)>
// CHECK-LABEL:   func.func private @use(f32)

// CHECK-LABEL:   func.func @affine2(
// CHECK-SAME:      %[[ARG0:.*]]: f32,
// CHECK-SAME:      %[[ARG1:.*]]: memref<?xf32>) {
// CHECK:           affine.parallel (%[[VAL_0:.*]]) = (0) to (4) {
// CHECK:             %[[AFFINE_ATOMIC_RMW_0:.*]] = enzyme.affine_atomic_rmw addf %[[ARG0]], %[[ARG1]], (#[[$ATTR_0]]) {{\[}}%[[VAL_0]]] acq_rel : (f32, memref<?xf32>) -> f32
// CHECK:             func.call @use(%[[AFFINE_ATOMIC_RMW_0]]) : (f32) -> ()
// CHECK:           }
// CHECK:           return
// CHECK:         }

// -----

module {
  func.func private @use(%arg0: f32)
  // CHECK: #[[$ATTR_0:.+]] = affine_map<(d0) -> (d0)
  // CHECK-LABEL:   func.func @affine3(
  // CHECK-SAME:      %[[ARG0:.*]]: f32,
  // CHECK-SAME:      %[[ARG1:.*]]: memref<?xf32>) {
  func.func @affine3(%arg0: f32, %arg1: memref<?xf32>) {
    // CHECK:           affine.parallel (%[[VAL_0:.*]]) = (0) to (4) {
    affine.parallel (%arg2) = (0) to (4) {
      // CHECK: %[[AFFINE_ATOMIC_RMW_0:.*]] = enzyme.affine_atomic_rmw addf %[[ARG0]], %[[ARG1]], (#[[$ATTR_0]]) {{\[}}%[[VAL_0]]] monotonic <alignment = 4> : (f32, memref<?xf32>) -> f32
      %0 = enzyme.atomic_rmw addf %arg0, %arg1[%arg2] monotonic <{alignment = 4}> : (f32, memref<?xf32>) -> f32
      func.call @use(%0) : (f32) -> ()
    }
    return
  }
}

// -----

module {
  // CHECK-LABEL:   func.func @affine_fastmath(
  func.func @affine_fastmath(%arg0: f32, %arg1: memref<f32>) {
    affine.parallel (%arg2) = (0) to (4) {
      // CHECK: enzyme.affine_atomic_rmw addf %{{.*}}, %{{.*}}, (#{{.*}}) [] monotonic fastmath<fast> <alignment = 128> : (f32, memref<f32>) -> f32
      %0 = enzyme.atomic_rmw addf %arg0, %arg1[] monotonic fastmath<fast> <{alignment = 128}> : (f32, memref<f32>) -> f32
    }
    return
  }
}

// -----

module {
  // CHECK-LABEL:   func.func @affine_denormal(
  func.func @affine_denormal(%arg0: f32, %arg1: memref<f32>) {
    affine.parallel (%arg2) = (0) to (4) {
      // CHECK: enzyme.affine_atomic_rmw addf %{{.*}}, %{{.*}}, (#{{.*}}) [] monotonic ignore_denormal_mode : (f32, memref<f32>) -> f32
      %0 = enzyme.atomic_rmw addf %arg0, %arg1[] monotonic ignore_denormal_mode : (f32, memref<f32>) -> f32
    }
    return
  }
}
