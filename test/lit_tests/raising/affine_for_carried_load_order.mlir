// RUN: enzymexlamlir-opt %s --split-input-file "--pass-pipeline=builtin.module(raise-affine-to-stablehlo{enable_lockstep_for=false})" | FileCheck %s
// RUN: enzymexlamlir-opt %s --split-input-file "--pass-pipeline=builtin.module(raise-affine-to-stablehlo{enable_lockstep_for=false prefer_while_raising=false})" | FileCheck %s --check-prefix=UNROLL

// A carried plain load is aligned by the results of its access map, not by the
// order of the map's operands, which the affine.apply changes. The axes are
// already in lane order, so the load is carried as it is.
func.func private @carried_load_unequal(%y: memref<3x4x4x5xf32>, %x: memref<3x5x4x5xf32>, %c: memref<4x5xf32>) {
  affine.parallel (%m, %j, %i) = (0, 0, 0) to (4, 4, 5) {
    %init = affine.load %c[%j, %i] : memref<4x5xf32>
    %r = affine.for %k = 0 to 3 iter_args(%a = %init) -> (f32) {
      %n = affine.apply affine_map<(d0) -> (d0 + 1)>(%m)
      %v = affine.load %x[%k, %n, %j, %i] : memref<3x5x4x5xf32>
      %p = arith.mulf %a, %v : f32
      affine.store %p, %y[%k, %m, %j, %i] : memref<3x4x4x5xf32>
      affine.yield %v : f32
    }
  }
  return
}

// CHECK-LABEL: func.func private @carried_load_unequal_raised(
// CHECK:         stablehlo.while
// CHECK:         } do {
// CHECK:           %[[SLICE:.+]] = stablehlo.dynamic_slice %{{.+}}, sizes = [1, 4, 4, 5]
// CHECK-NEXT:      %[[LOAD:.+]] = stablehlo.reshape %[[SLICE]] : (tensor<1x4x4x5xf32>) -> tensor<4x4x5xf32>
// CHECK:           stablehlo.return %{{.+}}, %[[LOAD]],

// The second iteration multiplies by the first one's load.
// UNROLL-LABEL: func.func private @carried_load_unequal_raised(
// UNROLL-NOT:    stablehlo.while
// UNROLL:        %[[LOAD:.+]] = stablehlo.reshape %{{.+}} : (tensor<1x4x4x5xf32>) -> tensor<4x4x5xf32>
// UNROLL:        arith.mulf %[[LOAD]], %{{.+}} : tensor<4x4x5xf32>

// -----

// The same with equal extents, where a wrong axis order still verifies.
func.func private @carried_load_equal(%y: memref<3x4x4x4xf32>, %x: memref<3x5x4x4xf32>, %c: memref<4x4xf32>) {
  affine.parallel (%m, %j, %i) = (0, 0, 0) to (4, 4, 4) {
    %init = affine.load %c[%j, %i] : memref<4x4xf32>
    %r = affine.for %k = 0 to 3 iter_args(%a = %init) -> (f32) {
      %n = affine.apply affine_map<(d0) -> (d0 + 1)>(%m)
      %v = affine.load %x[%k, %n, %j, %i] : memref<3x5x4x4xf32>
      %p = arith.mulf %a, %v : f32
      affine.store %p, %y[%k, %m, %j, %i] : memref<3x4x4x4xf32>
      affine.yield %v : f32
    }
  }
  return
}

// CHECK-LABEL: func.func private @carried_load_equal_raised(
// CHECK:         stablehlo.while
// CHECK:         } do {
// CHECK:           %[[SLICE:.+]] = stablehlo.dynamic_slice %{{.+}}, sizes = [1, 4, 4, 4]
// CHECK-NEXT:      %[[LOAD:.+]] = stablehlo.reshape %[[SLICE]] : (tensor<1x4x4x4xf32>) -> tensor<4x4x4xf32>
// CHECK:           stablehlo.return %{{.+}}, %[[LOAD]],

// UNROLL-LABEL: func.func private @carried_load_equal_raised(
// UNROLL-NOT:    stablehlo.while
// UNROLL:        %[[LOAD:.+]] = stablehlo.reshape %{{.+}} : (tensor<1x4x4x4xf32>) -> tensor<4x4x4xf32>
// UNROLL:        arith.mulf %[[LOAD]], %{{.+}} : tensor<4x4x4xf32>

// -----

// Genuinely transposed equal-extent carried load with an affine.apply in the
// middle: result axes are (%j, %m, %i) -> lane axes (%m, %j, %i) via [1, 0, 2].
func.func private @carried_load_transposed_equal(%y: memref<3x4x4x4xf32>, %x: memref<3x4x5x4xf32>, %c: memref<4x4x4xf32>) {
  affine.parallel (%m, %j, %i) = (0, 0, 0) to (4, 4, 4) {
    %init = affine.load %c[%m, %j, %i] : memref<4x4x4xf32>
    %r = affine.for %k = 0 to 3 iter_args(%a = %init) -> (f32) {
      %n = affine.apply affine_map<(d0) -> (d0 + 1)>(%m)
      %v = affine.load %x[%k, %j, %n, %i] : memref<3x4x5x4xf32>
      %p = arith.mulf %a, %v : f32
      affine.store %p, %y[%k, %m, %j, %i] : memref<3x4x4x4xf32>
      affine.yield %v : f32
    }
  }
  return
}

// CHECK-LABEL: func.func private @carried_load_transposed_equal_raised(
// CHECK:         stablehlo.while
// CHECK:         } do {
// CHECK:           %[[SLICE:.+]] = stablehlo.dynamic_slice %{{.+}}, sizes = [1, 4, 4, 4]
// CHECK-NEXT:      %[[LOAD:.+]] = stablehlo.reshape %[[SLICE]] : (tensor<1x4x4x4xf32>) -> tensor<4x4x4xf32>
// CHECK:           stablehlo.add
// CHECK-NEXT:      %[[ALIGN:.+]] = stablehlo.broadcast_in_dim %[[LOAD]], dims = [1, 0, 2] : (tensor<4x4x4xf32>) -> tensor<4x4x4xf32>
// CHECK-NEXT:      stablehlo.return %{{.+}}, %[[ALIGN]],

// The first iteration's load is aligned once for its own product and once to
// be carried; the second iteration multiplies by the carried one.
// UNROLL-LABEL: func.func private @carried_load_transposed_equal_raised(
// UNROLL-NOT:    stablehlo.while
// UNROLL:        %[[LOAD:.+]] = stablehlo.reshape %{{.+}} : (tensor<1x4x4x4xf32>) -> tensor<4x4x4xf32>
// UNROLL:        arith.mulf
// UNROLL:        %[[ALIGN:.+]] = stablehlo.broadcast_in_dim %[[LOAD]], dims = [1, 0, 2] : (tensor<4x4x4xf32>) -> tensor<4x4x4xf32>
// UNROLL:        arith.mulf %[[ALIGN]], %{{.+}} : tensor<4x4x4xf32>

// -----

// Negative-stride (reversed) carried load: AffineLoadOp already reverses the
// axis into IV order, so expandAndBroadcast accepts it directly.
func.func private @carried_load_reversed(%y: memref<3x4x4xf32>, %x: memref<3x4x4xf32>, %c: memref<4x4xf32>) {
  affine.parallel (%m, %j) = (0, 0) to (4, 4) {
    %init = affine.load %c[%m, %j] : memref<4x4xf32>
    %r = affine.for %k = 0 to 3 iter_args(%a = %init) -> (f32) {
      %rev = affine.apply affine_map<(d0) -> (3 - d0)>(%m)
      %v = affine.load %x[%k, %rev, %j] : memref<3x4x4xf32>
      %p = arith.mulf %a, %v : f32
      affine.store %p, %y[%k, %m, %j] : memref<3x4x4xf32>
      affine.yield %v : f32
    }
  }
  return
}

// CHECK-LABEL: func.func private @carried_load_reversed_raised(
// CHECK:         stablehlo.while
// CHECK:         } do {
// CHECK:           %[[REV:.+]] = stablehlo.reverse %{{.+}}, dims = [1] : tensor<1x4x4xf32>
// CHECK-NEXT:      %[[LOAD:.+]] = stablehlo.reshape %[[REV]] : (tensor<1x4x4xf32>) -> tensor<4x4xf32>
// CHECK:           stablehlo.return %{{.+}}, %[[LOAD]],

// UNROLL-LABEL: func.func private @carried_load_reversed_raised(
// UNROLL-NOT:    stablehlo.while
// UNROLL:        %[[REV:.+]] = stablehlo.reverse %{{.+}}, dims = [1] : tensor<1x4x4xf32>
// UNROLL-NEXT:   %[[LOAD:.+]] = stablehlo.reshape %[[REV]] : (tensor<1x4x4xf32>) -> tensor<4x4xf32>
// UNROLL:        arith.mulf %[[LOAD]], %{{.+}} : tensor<4x4xf32>

// -----

// Strided carried load: AffineLoadOp slices with stride 2 into IV order.
func.func private @carried_load_strided(%y: memref<3x4x4xf32>, %x: memref<8x4xf32>, %c: memref<4x4xf32>) {
  affine.parallel (%m, %j) = (0, 0) to (4, 4) {
    %init = affine.load %c[%m, %j] : memref<4x4xf32>
    %r = affine.for %k = 0 to 3 iter_args(%a = %init) -> (f32) {
      %v = affine.load %x[%m * 2, %j] : memref<8x4xf32>
      %p = arith.mulf %a, %v : f32
      affine.store %p, %y[%k, %m, %j] : memref<3x4x4xf32>
      affine.yield %v : f32
    }
  }
  return
}

// CHECK-LABEL: func.func private @carried_load_strided_raised(
// CHECK:         stablehlo.while
// CHECK:         } do {
// CHECK:           %[[LOAD:.+]] = stablehlo.slice %{{.+}} [0:8:2, 0:4] : (tensor<8x4xf32>) -> tensor<4x4xf32>
// CHECK:           stablehlo.return %{{.+}}, %[[LOAD]],

// UNROLL-LABEL: func.func private @carried_load_strided_raised(
// UNROLL-NOT:    stablehlo.while
// UNROLL:        %[[LOAD:.+]] = stablehlo.slice %{{.+}} [0:8:2, 0:4] : (tensor<8x4xf32>) -> tensor<4x4xf32>
// UNROLL:        arith.mulf %[[LOAD]], %{{.+}} : tensor<4x4xf32>

// -----

// scf.for carrying an affine.load with reordered operands and equal extents.
func.func private @scf_for_carried_load_equal(%y: memref<3x4x4x4xf32>, %x: memref<5x4x4xf32>, %c: memref<4x4xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  affine.parallel (%m, %j, %i) = (0, 0, 0) to (4, 4, 4) {
    %init = affine.load %c[%j, %i] : memref<4x4xf32>
    %r = scf.for %k = %c0 to %c3 step %c1 iter_args(%a = %init) -> (f32) {
      %n = affine.apply affine_map<(d0) -> (d0 + 1)>(%m)
      %v = affine.load %x[%n, %j, %i] : memref<5x4x4xf32>
      %p = arith.mulf %a, %v : f32
      memref.store %p, %y[%k, %m, %j, %i] : memref<3x4x4x4xf32>
      scf.yield %v : f32
    }
  }
  return
}

// CHECK-LABEL: func.func private @scf_for_carried_load_equal_raised(
// CHECK:         stablehlo.while
// CHECK:         } do {
// CHECK:           %[[LOAD:.+]] = stablehlo.slice %{{.+}} [1:5, 0:4, 0:4] : (tensor<5x4x4xf32>) -> tensor<4x4x4xf32>
// CHECK:           stablehlo.return %{{.+}}, %[[LOAD]],

// -----

// Masked while whose mask depends only on the second parallel IV (%j):
// expanding the mask and yield directly into lane space avoids transposing the
// carried iterArg into the mask's layout and back.
func.func private @masked_while_transposed_mask(%y: memref<4x4xf32>, %x: memref<8x5x4xf32>, %c: memref<4x4xf32>) {
  affine.parallel (%m, %j) = (0, 0) to (4, 4) {
    %init = affine.load %c[%m, %j] : memref<4x4xf32>
    %r = affine.for %k = affine_map<(d0) -> (d0)>(%j) to 8 step 2 iter_args(%a = %init) -> (f32) {
      %n = affine.apply affine_map<(d0) -> (d0 + 1)>(%m)
      %v = affine.load %x[%k, %n, %j] : memref<8x5x4xf32>
      %s = arith.addf %a, %v : f32
      affine.yield %s : f32
    }
    affine.store %r, %y[%m, %j] : memref<4x4xf32>
  }
  return
}

// CHECK-LABEL: func.func private @masked_while_transposed_mask_raised(
// CHECK:         stablehlo.while(%{{[^ ]+}} = %{{[^,]+}}, %[[ITERARG:[^ ]+]] = %{{[^,]+}},
// CHECK:         } do {
// CHECK:           %[[SUM:.+]] = arith.addf %[[ITERARG]], %{{.+}} : tensor<4x4xf32>
// CHECK:           %[[MASK:.+]] = stablehlo.broadcast_in_dim %{{.+}}, dims = [1] : (tensor<4xi1>) -> tensor<4x4xi1>
// CHECK-NEXT:      %[[SEL:.+]] = stablehlo.select %[[MASK]], %[[SUM]], %[[ITERARG]] : tensor<4x4xi1>, tensor<4x4xf32>
// CHECK-NEXT:      stablehlo.return %{{.+}}, %[[SEL]],
