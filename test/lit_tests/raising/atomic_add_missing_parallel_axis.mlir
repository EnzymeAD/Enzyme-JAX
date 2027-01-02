// RUN: enzymexlamlir-opt %s --raise-affine-to-stablehlo --split-input-file --verify-diagnostics | FileCheck %s
// RUN: enzymexlamlir-opt %s --raise-affine-to-stablehlo --canonicalize --arith-raise="stablehlo=true" --enzyme-hlo-opt --split-input-file --verify-diagnostics | FileCheck %s --check-prefix=OPT

// Atomic add into a single element across a parallel loop: sum over the
// missing parallel axis instead of dropping lanes as a racy store.
func.func private @one_cell(%y: memref<1xf32, 1>, %x: memref<8xf32, 1>) {
  affine.parallel (%i) = (0) to (8) {
    %v = affine.load %x[%i] : memref<8xf32, 1>
    %old = enzyme.affine_atomic_rmw addf %v, %y, (affine_map<() -> (0)>)[] monotonic : (f32, memref<1xf32, 1>) -> f32
  }
  return
}

// CHECK-LABEL: func.func private @one_cell_raised(%arg0: tensor<1xf32>, %arg1: tensor<8xf32>)
// CHECK-NOT:   stablehlo.slice
// CHECK:       %[[SUM:.+]] = stablehlo.reduce(%arg1 init: %{{.+}}) applies stablehlo.add across dimensions = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
// CHECK:       "stablehlo.scatter"(%arg0, %{{.+}}, %[[SUM]])

// OPT-LABEL: func.func private @one_cell_raised(%arg0: tensor<1xf32>, %arg1: tensor<8xf32>)
// OPT:       %[[SUM:.+]] = stablehlo.reduce(%arg1 init: %{{.+}}) applies stablehlo.add across dimensions = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
// OPT:       %[[R:.+]] = stablehlo.reshape %[[SUM]] : (tensor<f32>) -> tensor<1xf32>
// OPT:       %[[ADD:.+]] = stablehlo.add %arg0, %[[R]] : tensor<1xf32>
// OPT:       return %[[ADD]], %arg1

// -----

// Constant value added in every iteration of a parallel loop: replicate across
// the missing parallel axis and sum.
func.func private @const_one(%y: memref<1xf32, 1>) {
  %c1 = arith.constant 1.0 : f32
  affine.parallel (%i) = (0) to (8) {
    %old = enzyme.affine_atomic_rmw addf %c1, %y, (affine_map<() -> (0)>)[] monotonic : (f32, memref<1xf32, 1>) -> f32
  }
  return
}

// CHECK-LABEL: func.func private @const_one_raised(%arg0: tensor<1xf32>)
// CHECK:       %[[B:.+]] = stablehlo.broadcast_in_dim %{{.+}}, dims = [] : (tensor<f32>) -> tensor<8xf32>
// CHECK:       %[[SUM:.+]] = stablehlo.reduce(%[[B]] init: %{{.+}}) applies stablehlo.add across dimensions = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
// CHECK:       "stablehlo.scatter"(%arg0, %{{.+}}, %[[SUM]])

// OPT-LABEL: func.func private @const_one_raised(%arg0: tensor<1xf32>)
// OPT:       %[[C8:.+]] = stablehlo.constant dense<8.000000e+00> : tensor<1xf32>
// OPT:       %[[ADD:.+]] = stablehlo.add %arg0, %[[C8]] : tensor<1xf32>
// OPT:       return %[[ADD]]

// -----

// Destination indexed by one of two parallel axes (e.g. after splitting a
// modulo-indexed loop): reduce only the absent axis %q.
func.func private @partial_axis(%y: memref<4xf32, 1>, %x: memref<8xf32, 1>) {
  affine.parallel (%q, %r) = (0, 0) to (2, 4) {
    %v = affine.load %x[%q * 4 + %r] : memref<8xf32, 1>
    %old = enzyme.affine_atomic_rmw addf %v, %y, (affine_map<(d0) -> (d0)>)[%r] monotonic : (f32, memref<4xf32, 1>) -> f32
  }
  return
}

// CHECK-LABEL: func.func private @partial_axis_raised(%arg0: tensor<4xf32>, %arg1: tensor<8xf32>)
// CHECK:       %[[R2:.+]] = stablehlo.reshape %arg1 : (tensor<8xf32>) -> tensor<2x4xf32>
// CHECK:       %[[SUM:.+]] = stablehlo.reduce(%[[R2]] init: %{{.+}}) applies stablehlo.add across dimensions = [0] : (tensor<2x4xf32>, tensor<f32>) -> tensor<4xf32>
// CHECK:       "stablehlo.scatter"(%arg0, %{{.+}}, %[[SUM]])

// OPT-LABEL: func.func private @partial_axis_raised(%arg0: tensor<4xf32>, %arg1: tensor<8xf32>)
// OPT:       %[[R2:.+]] = stablehlo.reshape %arg1 : (tensor<8xf32>) -> tensor<2x4xf32>
// OPT:       %[[SUM:.+]] = stablehlo.reduce(%[[R2]] init: %{{.+}}) applies stablehlo.add across dimensions = [0] : (tensor<2x4xf32>, tensor<f32>) -> tensor<4xf32>
// OPT:       %[[ADD:.+]] = stablehlo.add %arg0, %[[SUM]] : tensor<4xf32>
// OPT:       return %[[ADD]], %arg1

// -----

// Masked varying update along a missing axis: zero masked-out lanes before
// summing, and guard the scatter with the OR-reduced mask.
func.func private @masked_varying(%y: memref<1xf32, 1>, %x: memref<8xf32, 1>) {
  %c4 = arith.constant 4.0 : f32
  affine.parallel (%i) = (0) to (8) {
    %v = affine.load %x[%i] : memref<8xf32, 1>
    %cond = arith.cmpf ogt, %v, %c4 : f32
    scf.if %cond {
      %old = enzyme.affine_atomic_rmw addf %v, %y, (affine_map<() -> (0)>)[] monotonic : (f32, memref<1xf32, 1>) -> f32
    }
  }
  return
}

// CHECK-LABEL: func.func private @masked_varying_raised(%arg0: tensor<1xf32>, %arg1: tensor<8xf32>)
// CHECK:       %[[COND:.+]] = arith.cmpf ogt, %arg1, %{{.+}} : tensor<8xf32>
// CHECK:       %[[Z:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<8xf32>
// CHECK:       %[[SEL:.+]] = stablehlo.select %[[COND]], %arg1, %[[Z]] : tensor<8xi1>, tensor<8xf32>
// CHECK:       %[[SUM:.+]] = stablehlo.reduce(%[[SEL]] init: %{{.+}}) applies stablehlo.add across dimensions = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
// CHECK:       %[[ANY:.+]] = stablehlo.reduce(%[[COND]] init: %{{.+}}) applies stablehlo.or across dimensions = [0] : (tensor<8xi1>, tensor<i1>) -> tensor<i1>
// CHECK:       "stablehlo.scatter"(%arg0, %{{.+}}, %[[SUM]])

// OPT-LABEL: func.func private @masked_varying_raised(%arg0: tensor<1xf32>, %arg1: tensor<8xf32>)
// OPT:       %[[COND:.+]] = stablehlo.compare GT, %arg1, %{{.+}}, FLOAT
// OPT:       %[[SEL:.+]] = stablehlo.select %[[COND]], %arg1, %{{.+}} : tensor<8xi1>, tensor<8xf32>
// OPT:       %[[SUM:.+]] = stablehlo.reduce(%[[SEL]] init: %{{.+}}) applies stablehlo.add across dimensions = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
// OPT:       "stablehlo.scatter"(%arg0, %{{.+}}, %[[SUM]])

// -----

// Masked constant update along a missing axis: align the constant to the mask
// so each live lane contributes once.
func.func private @masked_const(%y: memref<1xf32, 1>, %x: memref<8xf32, 1>) {
  %c1 = arith.constant 1.0 : f32
  %c4 = arith.constant 4.0 : f32
  affine.parallel (%i) = (0) to (8) {
    %v = affine.load %x[%i] : memref<8xf32, 1>
    %cond = arith.cmpf ogt, %v, %c4 : f32
    scf.if %cond {
      %old = enzyme.affine_atomic_rmw addf %c1, %y, (affine_map<() -> (0)>)[] monotonic : (f32, memref<1xf32, 1>) -> f32
    }
  }
  return
}

// CHECK-LABEL: func.func private @masked_const_raised(%arg0: tensor<1xf32>, %arg1: tensor<8xf32>)
// CHECK:       %[[COND:.+]] = arith.cmpf ogt, %arg1, %{{.+}} : tensor<8xf32>
// CHECK:       %[[ONES:.+]] = stablehlo.broadcast_in_dim %{{.+}}, dims = [] : (tensor<f32>) -> tensor<8xf32>
// CHECK:       %[[SEL:.+]] = stablehlo.select %[[COND]], %[[ONES]], %{{.+}} : tensor<8xi1>, tensor<8xf32>
// CHECK:       %[[SUM:.+]] = stablehlo.reduce(%[[SEL]] init: %{{.+}}) applies stablehlo.add across dimensions = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
// CHECK:       "stablehlo.scatter"(%arg0, %{{.+}}, %[[SUM]])

// OPT-LABEL: func.func private @masked_const_raised(%arg0: tensor<1xf32>, %arg1: tensor<8xf32>)
// OPT:       %[[COND:.+]] = stablehlo.compare GT, %arg1, %{{.+}}, FLOAT
// OPT:       %[[SEL:.+]] = stablehlo.select %[[COND]], %{{.+}}, %{{.+}} : tensor<8xi1>, tensor<8xf32>
// OPT:       %[[SUM:.+]] = stablehlo.reduce(%[[SEL]] init: %{{.+}}) applies stablehlo.add across dimensions = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
// OPT:       "stablehlo.scatter"(%arg0, %{{.+}}, %[[SUM]])

// -----

// Invariant outer parallel axis (e.g. multiple blocks writing y[threadIdx.x]):
// every block contributes, so the update is replicated across %b and summed.
func.func private @multiblock_invariant(%y: memref<4xf32, 1>, %x: memref<4xf32, 1>) {
  affine.parallel (%b, %t) = (0, 0) to (3, 4) {
    %v = affine.load %x[%t] : memref<4xf32, 1>
    %old = enzyme.affine_atomic_rmw addf %v, %y, (affine_map<(d0) -> (d0)>)[%t] monotonic : (f32, memref<4xf32, 1>) -> f32
  }
  return
}

// CHECK-LABEL: func.func private @multiblock_invariant_raised(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>)
// CHECK:       %[[B:.+]] = stablehlo.broadcast_in_dim %arg1, dims = [0] : (tensor<4xf32>) -> tensor<4x3xf32>
// CHECK:       %[[SUM:.+]] = stablehlo.reduce(%[[B]] init: %{{.+}}) applies stablehlo.add across dimensions = [1] : (tensor<4x3xf32>, tensor<f32>) -> tensor<4xf32>
// CHECK:       "stablehlo.scatter"(%arg0, %{{.+}}, %[[SUM]])

// OPT-LABEL: func.func private @multiblock_invariant_raised(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>)
// OPT:       %[[C3:.+]] = stablehlo.constant dense<3.000000e+00> : tensor<4xf32>
// OPT:       %[[MUL:.+]] = stablehlo.multiply %arg1, %[[C3]] : tensor<4xf32>
// OPT:       %[[ADD:.+]] = stablehlo.add %arg0, %[[MUL]] : tensor<4xf32>
// OPT:       return %[[ADD]], %arg1

// -----

// Both a masked missing axis (%j) and an invariant missing axis (%b).
func.func private @multiblock_masked_missing(%y: memref<2xf32, 1>, %x: memref<2x4xf32, 1>) {
  %c2 = arith.constant 2.0 : f32
  affine.parallel (%b, %i, %j) = (0, 0, 0) to (3, 2, 4) {
    %v = affine.load %x[%i, %j] : memref<2x4xf32, 1>
    %cond = arith.cmpf ogt, %v, %c2 : f32
    scf.if %cond {
      %old = enzyme.affine_atomic_rmw addf %v, %y, (affine_map<(d0) -> (d0)>)[%i] monotonic : (f32, memref<2xf32, 1>) -> f32
    }
  }
  return
}

// CHECK-LABEL: func.func private @multiblock_masked_missing_raised(%arg0: tensor<2xf32>, %arg1: tensor<2x4xf32>)
// CHECK:       %[[SEL:.+]] = stablehlo.select %{{.+}}, %arg1, %{{.+}} : tensor<2x4xi1>, tensor<2x4xf32>
// CHECK:       %[[B:.+]] = stablehlo.broadcast_in_dim %[[SEL]], dims = [0, 1] : (tensor<2x4xf32>) -> tensor<2x4x3xf32>
// CHECK:       %[[SUM:.+]] = stablehlo.reduce(%[[B]] init: %{{.+}}) applies stablehlo.add across dimensions = [1, 2] : (tensor<2x4x3xf32>, tensor<f32>) -> tensor<2xf32>
// CHECK:       "stablehlo.scatter"(%arg0, %{{.+}}, %[[SUM]])

// OPT-LABEL: func.func private @multiblock_masked_missing_raised(%arg0: tensor<2xf32>, %arg1: tensor<2x4xf32>)
// OPT:       %[[C3:.+]] = stablehlo.constant dense<3.000000e+00> : tensor<2xf32>
// OPT:       %[[SEL:.+]] = stablehlo.select %{{.+}}, %arg1, %{{.+}} : tensor<2x4xi1>, tensor<2x4xf32>
// OPT:       %[[SUM:.+]] = stablehlo.reduce(%[[SEL]] init: %{{.+}}) applies stablehlo.add across dimensions = [1] : (tensor<2x4xf32>, tensor<f32>) -> tensor<2xf32>
// OPT:       %[[MUL:.+]] = stablehlo.multiply %[[SUM]], %[[C3]] : tensor<2xf32>
// OPT:       "stablehlo.scatter"(%arg0, %{{.+}}, %[[MUL]])

// -----

// Mask varies only on the grid axis %t, not on the missing axis %b: no need to
// align the mask with %b; %b replicates the update and %t masks scatter indices.
func.func private @multiblock_masked_grid_only(%y: memref<4xf32, 1>, %x: memref<4xf32, 1>, %m: memref<4xi1, 1>) {
  affine.parallel (%b, %t) = (0, 0) to (3, 4) {
    %cond = affine.load %m[%t] : memref<4xi1, 1>
    scf.if %cond {
      %v = affine.load %x[%t] : memref<4xf32, 1>
      %old = enzyme.affine_atomic_rmw addf %v, %y, (affine_map<(d0) -> (d0)>)[%t] monotonic : (f32, memref<4xf32, 1>) -> f32
    }
  }
  return
}

// CHECK-LABEL: func.func private @multiblock_masked_grid_only_raised(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>, %arg2: tensor<4xi1>)
// CHECK-NOT:   stablehlo.select %arg2, %arg1
// CHECK:       %[[B:.+]] = stablehlo.broadcast_in_dim %arg1, dims = [0] : (tensor<4xf32>) -> tensor<4x3xf32>
// CHECK:       %[[SUM:.+]] = stablehlo.reduce(%[[B]] init: %{{.+}}) applies stablehlo.add across dimensions = [1] : (tensor<4x3xf32>, tensor<f32>) -> tensor<4xf32>
// CHECK:       "stablehlo.scatter"(%arg0, %{{.+}}, %[[SUM]])

// OPT-LABEL: func.func private @multiblock_masked_grid_only_raised(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>, %arg2: tensor<4xi1>)
// OPT:       %[[C3:.+]] = stablehlo.constant dense<3.000000e+00> : tensor<4xf32>
// OPT:       %[[MUL:.+]] = stablehlo.multiply %arg1, %[[C3]] : tensor<4xf32>
// OPT:       "stablehlo.scatter"(%arg0, %{{.+}}, %[[MUL]])

// -----

// Flattened multi-axis mask (%e * 4 + %u) must be expanded before inspecting
// whether it varies along the missing axis %u.
func.func private @flattened_mask(%out: memref<2xf64, 1>, %in: memref<2xf64, 1>, %mask: memref<8xi1, 1>) {
  affine.parallel (%e, %u) = (0, 0) to (2, 4) {
    %cond = affine.load %mask[%e * 4 + %u] : memref<8xi1, 1>
    scf.if %cond {
      %v = affine.load %in[%e] : memref<2xf64, 1>
      %old = enzyme.affine_atomic_rmw addf %v, %out, (affine_map<(d0) -> (d0)>)[%e] monotonic : (f64, memref<2xf64, 1>) -> f64
    }
  }
  return
}

// CHECK-LABEL: func.func private @flattened_mask_raised(%arg0: tensor<2xf64>, %arg1: tensor<2xf64>, %arg2: tensor<8xi1>)
// CHECK:       %[[M2:.+]] = stablehlo.reshape %arg2 : (tensor<8xi1>) -> tensor<2x4xi1>
// CHECK:       %[[SEL:.+]] = stablehlo.select %[[M2]], %{{.+}}, %{{.+}} : tensor<2x4xi1>, tensor<2x4xf64>
// CHECK:       %[[SUM:.+]] = stablehlo.reduce(%[[SEL]] init: %{{.+}}) applies stablehlo.add across dimensions = [1] : (tensor<2x4xf64>, tensor<f64>) -> tensor<2xf64>
// CHECK:       %[[ANY:.+]] = stablehlo.reduce(%[[M2]] init: %{{.+}}) applies stablehlo.or across dimensions = [1] : (tensor<2x4xi1>, tensor<i1>) -> tensor<2xi1>
// CHECK:       "stablehlo.scatter"(%arg0, %{{.+}}, %[[SUM]])

// OPT-LABEL: func.func private @flattened_mask_raised(%arg0: tensor<2xf64>, %arg1: tensor<2xf64>, %arg2: tensor<8xi1>)
// OPT:       %[[M2:.+]] = stablehlo.reshape %arg2 : (tensor<8xi1>) -> tensor<2x4xi1>
// OPT:       stablehlo.reduce(%{{.+}} init: %{{.+}}) applies stablehlo.add across dimensions = [1] : (tensor<2x4xf64>, tensor<f64>) -> tensor<2xf64>
// OPT:       "stablehlo.scatter"

// -----

// Zero-trip parallel loop executes zero atomic adds: leave destination unchanged.
func.func private @zero_trip(%y: memref<1xf32, 1>) {
  %c1 = arith.constant 1.0 : f32
  affine.parallel (%i) = (0) to (0) {
    %old = enzyme.affine_atomic_rmw addf %c1, %y, (affine_map<() -> (0)>)[] monotonic : (f32, memref<1xf32, 1>) -> f32
  }
  return
}

// CHECK-LABEL: func.func private @zero_trip_raised(%arg0: tensor<1xf32>) -> tensor<1xf32>
// CHECK-NOT:   stablehlo.scatter
// CHECK:       return %arg0 : tensor<1xf32>

// OPT-LABEL: func.func private @zero_trip_raised(%arg0: tensor<1xf32>) -> tensor<1xf32>
// OPT-NEXT:  return %arg0 : tensor<1xf32>

// -----

// Integer memref.atomic_rmw addi into a constant index.
func.func private @memref_atomic_addi(%y: memref<2xi32, 1>, %x: memref<6xi32, 1>) {
  %c1 = arith.constant 1 : index
  affine.parallel (%i) = (0) to (6) {
    %v = affine.load %x[%i] : memref<6xi32, 1>
    %old = memref.atomic_rmw addi %v, %y[%c1] : (i32, memref<2xi32, 1>) -> i32
  }
  return
}

// CHECK-LABEL: func.func private @memref_atomic_addi_raised(%arg0: tensor<2xi32>, %arg1: tensor<6xi32>)
// CHECK:       %[[SUM:.+]] = stablehlo.reduce(%arg1 init: %{{.+}}) applies stablehlo.add across dimensions = [0] : (tensor<6xi32>, tensor<i32>) -> tensor<i32>
// CHECK:       "stablehlo.scatter"(%arg0, %{{.+}}, %[[SUM]])

// OPT-LABEL: func.func private @memref_atomic_addi_raised(%arg0: tensor<2xi32>, %arg1: tensor<6xi32>)
// OPT:       %[[SUM:.+]] = stablehlo.reduce(%arg1 init: %{{.+}}) applies stablehlo.add across dimensions = [0] : (tensor<6xi32>, tensor<i32>) -> tensor<i32>
// OPT:       %[[S1:.+]] = stablehlo.slice %arg0 [1:2] : (tensor<2xi32>) -> tensor<1xi32>
// OPT:       %[[R:.+]] = stablehlo.reshape %[[SUM]] : (tensor<i32>) -> tensor<1xi32>
// OPT:       %[[ADD:.+]] = stablehlo.add %[[S1]], %[[R]] : tensor<1xi32>
// OPT:       %[[S0:.+]] = stablehlo.slice %arg0 [0:1] : (tensor<2xi32>) -> tensor<1xi32>
// OPT:       %[[CAT:.+]] = stablehlo.concatenate %[[S0]], %[[ADD]], dim = 0 : (tensor<1xi32>, tensor<1xi32>) -> tensor<2xi32>
// OPT:       return %[[CAT]], %arg1

// -----

// Indirect index with an outer missing parallel axis (%b) via enzyme.atomic_rmw.
func.func private @enzyme_atomic_indirect_multiblock(%y: memref<4xf32, 1>, %idx: memref<4xi32, 1>, %x: memref<3x4xf32, 1>) {
  affine.parallel (%b, %t) = (0, 0) to (3, 4) {
    %k = affine.load %idx[%t] : memref<4xi32, 1>
    %ki = arith.index_cast %k : i32 to index
    %v = affine.load %x[%b, %t] : memref<3x4xf32, 1>
    %old = enzyme.atomic_rmw addf %v, %y[%ki] monotonic : (f32, memref<4xf32, 1>) -> f32
  }
  return
}

// CHECK-LABEL: func.func private @enzyme_atomic_indirect_multiblock_raised(%arg0: tensor<4xf32>, %arg1: tensor<4xi32>, %arg2: tensor<3x4xf32>)
// CHECK:       %[[SUM:.+]] = stablehlo.reduce(%arg2 init: %{{.+}}) applies stablehlo.add across dimensions = [0] : (tensor<3x4xf32>, tensor<f32>) -> tensor<4xf32>
// CHECK:       "stablehlo.scatter"(%arg0, %{{.+}}, %[[SUM]])

// OPT-LABEL: func.func private @enzyme_atomic_indirect_multiblock_raised(%arg0: tensor<4xf32>, %arg1: tensor<4xi32>, %arg2: tensor<3x4xf32>)
// OPT:       %[[SUM:.+]] = stablehlo.reduce(%arg2 init: %{{.+}}) applies stablehlo.add across dimensions = [0] : (tensor<3x4xf32>, tensor<f32>) -> tensor<4xf32>
// OPT:       "stablehlo.scatter"(%arg0, %{{.+}}, %[[SUM]])

// -----

// Unit-extent missing parallel axis needs no broadcast or reduction.
func.func private @unit_missing_axis(%y: memref<4xf32, 1>, %x: memref<4xf32, 1>) {
  affine.parallel (%b, %t) = (0, 0) to (1, 4) {
    %v = affine.load %x[%t] : memref<4xf32, 1>
    %old = enzyme.affine_atomic_rmw addf %v, %y, (affine_map<(d0) -> (d0)>)[%t] monotonic : (f32, memref<4xf32, 1>) -> f32
  }
  return
}

// CHECK-LABEL: func.func private @unit_missing_axis_raised(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>)
// CHECK-NOT:   stablehlo.reduce
// CHECK:       "stablehlo.scatter"(%arg0, %{{.+}}, %arg1)

// OPT-LABEL: func.func private @unit_missing_axis_raised(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>)
// OPT:       %[[ADD:.+]] = stablehlo.add %arg0, %arg1 : tensor<4xf32>
// OPT:       return %[[ADD]], %arg1
