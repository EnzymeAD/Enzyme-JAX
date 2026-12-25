// RUN: enzymexlamlir-opt %s --split-input-file --raise-affine-to-stablehlo | FileCheck %s

// Uniform-condition scf.while carrying a 2D value whose axes are swapped on
// yield with equal extents: the yielded tensor must be permuted into the
// carried layout instead of returned directly.
func.func private @scf_while_transposed_equal(%y: memref<3x4x4xf32>, %x: memref<3x4x4xf32>, %c: memref<4x4xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  affine.parallel (%m, %j) = (0, 0) to (4, 4) {
    %init = affine.load %c[%m, %j] : memref<4x4xf32>
    %r:2 = scf.while (%k = %c0, %a = %init) : (index, f32) -> (index, f32) {
      %cond = arith.cmpi slt, %k, %c3 : index
      scf.condition(%cond) %k, %a : index, f32
    } do {
    ^bb0(%k2: index, %a2: f32):
      %v = memref.load %x[%k2, %j, %m] : memref<3x4x4xf32>
      %p = arith.mulf %a2, %v : f32
      memref.store %p, %y[%k2, %m, %j] : memref<3x4x4xf32>
      %kn = arith.addi %k2, %c1 : index
      scf.yield %kn, %v : index, f32
    }
  }
  return
}

// CHECK-LABEL: func.func private @scf_while_transposed_equal_raised(
// CHECK:         stablehlo.while({{.+}}) : tensor<i1>, tensor<i64>, tensor<4x4xf32>,
// CHECK:         } do {
// CHECK:           %[[LOAD:.+]] = "stablehlo.gather"({{.+}}) <{{.+}}> : (tensor<3x4x4xf32>, tensor<4x4x3xi64>) -> tensor<4x4xf32>
// CHECK:           %[[COND:.+]] = arith.cmpi slt, %[[KN:.+]], %{{.+}} : tensor<i64>
// CHECK-NEXT:      %[[ALIGN:.+]] = stablehlo.broadcast_in_dim %[[LOAD]], dims = [1, 0] : (tensor<4x4xf32>) -> tensor<4x4xf32>
// CHECK-NEXT:      stablehlo.return %[[COND]], %[[KN]], %[[ALIGN]],

// -----

// Uniform-condition scf.while carrying a 1D slice indexed by %m whose yield
// is a 1D slice indexed by %j (same extent 4): promoting lane-varying carried
// values to the full lane space keeps the two axes distinct.
func.func private @scf_while_different_iv_equal(%y: memref<3x4x4xf32>, %c: memref<4xf32>, %d: memref<4xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  affine.parallel (%m, %j) = (0, 0) to (4, 4) {
    %init = affine.load %c[%m] : memref<4xf32>
    %r:2 = scf.while (%k = %c0, %a = %init) : (index, f32) -> (index, f32) {
      %cond = arith.cmpi slt, %k, %c3 : index
      scf.condition(%cond) %k, %a : index, f32
    } do {
    ^bb0(%k2: index, %a2: f32):
      %v = affine.load %d[%j] : memref<4xf32>
      %p = arith.mulf %a2, %v : f32
      memref.store %p, %y[%k2, %m, %j] : memref<3x4x4xf32>
      %kn = arith.addi %k2, %c1 : index
      scf.yield %kn, %v : index, f32
    }
  }
  return
}

// CHECK-LABEL: func.func private @scf_while_different_iv_equal_raised(
// CHECK:         %[[INIT:.+]] = stablehlo.broadcast_in_dim %{{.+}}, dims = [0] : (tensor<4xf32>) -> tensor<4x4xf32>
// CHECK:         stablehlo.while(%{{.+}} = %{{.+}}, %{{.+}} = %{{.+}}, %{{.+}} = %[[INIT]], {{.+}}) : tensor<i1>, tensor<i64>, tensor<4x4xf32>,
// CHECK:         } do {
// CHECK:           %[[COND:.+]] = arith.cmpi slt, %[[KN:.+]], %{{.+}} : tensor<i64>
// CHECK-NEXT:      %[[ALIGN:.+]] = stablehlo.broadcast_in_dim %{{.+}}, dims = [1] : (tensor<4xf32>) -> tensor<4x4xf32>
// CHECK-NEXT:      stablehlo.return %[[COND]], %[[KN]], %[[ALIGN]],

// -----

// Unequal-extent transposed yield in a uniform-condition scf.while stays on
// the uniform while path (tensor<i1> condition) instead of falling back to a
// masked while.
func.func private @scf_while_transposed_unequal(%y: memref<3x4x5xf32>, %x: memref<3x5x4xf32>, %c: memref<4x5xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  affine.parallel (%m, %j) = (0, 0) to (4, 5) {
    %init = affine.load %c[%m, %j] : memref<4x5xf32>
    %r:2 = scf.while (%k = %c0, %a = %init) : (index, f32) -> (index, f32) {
      %cond = arith.cmpi slt, %k, %c3 : index
      scf.condition(%cond) %k, %a : index, f32
    } do {
    ^bb0(%k2: index, %a2: f32):
      %v = memref.load %x[%k2, %j, %m] : memref<3x5x4xf32>
      %p = arith.mulf %a2, %v : f32
      memref.store %p, %y[%k2, %m, %j] : memref<3x4x5xf32>
      %kn = arith.addi %k2, %c1 : index
      scf.yield %kn, %v : index, f32
    }
  }
  return
}

// CHECK-LABEL: func.func private @scf_while_transposed_unequal_raised(
// CHECK-NOT:     stablehlo.reduce
// CHECK:         stablehlo.while({{.+}}) : tensor<i1>, tensor<i64>, tensor<4x5xf32>,
// CHECK:         } do {
// CHECK:           %[[LOAD:.+]] = "stablehlo.gather"({{.+}}) <{{.+}}> : (tensor<3x5x4xf32>, tensor<5x4x3xi64>) -> tensor<5x4xf32>
// CHECK:           %[[COND:.+]] = arith.cmpi slt, %[[KN:.+]], %{{.+}} : tensor<i64>
// CHECK-NEXT:      %[[ALIGN:.+]] = stablehlo.broadcast_in_dim %[[LOAD]], dims = [1, 0] : (tensor<5x4xf32>) -> tensor<4x5xf32>
// CHECK-NEXT:      stablehlo.return %[[COND]], %[[KN]], %[[ALIGN]],

// -----

// Flattened multi-IV init (%m * 4 + %j) and swapped flattened yield
// (%j * 4 + %m) expand to tensor<4x4xf32> and permute instead of conflating
// the two tensor<16xf32> layouts.
func.func private @scf_while_flattened_swapped(%y: memref<3x4x4xf32>, %x: memref<16xf32>, %c: memref<16xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  affine.parallel (%m, %j) = (0, 0) to (4, 4) {
    %init = affine.load %c[%m * 4 + %j] : memref<16xf32>
    %r:2 = scf.while (%k = %c0, %a = %init) : (index, f32) -> (index, f32) {
      %cond = arith.cmpi slt, %k, %c3 : index
      scf.condition(%cond) %k, %a : index, f32
    } do {
    ^bb0(%k2: index, %a2: f32):
      %v = affine.load %x[%j * 4 + %m] : memref<16xf32>
      %p = arith.mulf %a2, %v : f32
      memref.store %p, %y[%k2, %m, %j] : memref<3x4x4xf32>
      %kn = arith.addi %k2, %c1 : index
      scf.yield %kn, %v : index, f32
    }
  }
  return
}

// CHECK-LABEL: func.func private @scf_while_flattened_swapped_raised(
// CHECK:         %[[INIT:.+]] = stablehlo.reshape %{{.+}} : (tensor<16xf32>) -> tensor<4x4xf32>
// CHECK:         stablehlo.while(%{{.+}} = %{{.+}}, %{{.+}} = %{{.+}}, %{{.+}} = %[[INIT]], {{.+}}) : tensor<i1>, tensor<i64>, tensor<4x4xf32>,
// CHECK:         } do {
// CHECK:           %[[COND:.+]] = arith.cmpi slt, %[[KN:.+]], %{{.+}} : tensor<i64>
// CHECK-NEXT:      %[[RESH:.+]] = stablehlo.reshape %{{.+}} : (tensor<16xf32>) -> tensor<4x4xf32>
// CHECK-NEXT:      %[[ALIGN:.+]] = stablehlo.broadcast_in_dim %[[RESH]], dims = [1, 0] : (tensor<4x4xf32>) -> tensor<4x4xf32>
// CHECK-NEXT:      stablehlo.return %[[COND]], %[[KN]], %[[ALIGN]],
