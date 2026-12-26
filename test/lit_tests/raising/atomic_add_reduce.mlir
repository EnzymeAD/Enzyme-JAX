// RUN: enzymexlamlir-opt %s --raise-affine-to-stablehlo --split-input-file --verify-diagnostics | FileCheck %s

// Atomic adds across parallel axes not indexed by the destination must sum
// every active lane's contribution rather than refining to one lane like a
// racy store, and must not emit a racy-store warning.

// 1. All lanes accumulate into one cell: sum across the parallel axis before
// scattering a scalar update.
module {
  func.func private @one_cell_x(%y: memref<8xf32, 1>, %x: memref<8xf32, 1>) {
    affine.parallel (%i) = (0) to (8) {
      %v = affine.load %x[%i] : memref<8xf32, 1>
      %old = enzyme.affine_atomic_rmw addf %v, %y, (affine_map<() -> (0)>)[] monotonic : (f32, memref<8xf32, 1>) -> f32
    }
    return
  }
}

// CHECK-LABEL: func.func private @one_cell_x_raised(
// CHECK-SAME: %[[Y:[^ ,:)]+]]: tensor<8xf32>, %[[X:[^ ,:)]+]]: tensor<8xf32>)
// CHECK-NOT: stablehlo.slice
// CHECK: %[[ZERO:.*]] = stablehlo.constant dense<-0.000000e+00> : tensor<f32>
// CHECK: %[[SUM:.*]] = stablehlo.reduce(%[[X]] init: %[[ZERO]]) applies stablehlo.add across dimensions = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
// CHECK: %[[RES:.*]] = "stablehlo.scatter"(%[[Y]], %{{.+}}, %[[SUM]]) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0]>, unique_indices = false}> ({
// CHECK:   stablehlo.add
// CHECK: }) : (tensor<8xf32>, tensor<1xi64>, tensor<f32>) -> tensor<8xf32>
// CHECK: return %[[RES]], %[[X]]

// -----

// 2. Constant update invariant along the parallel axis: broadcast across the
// parallel extent and sum-reduce so every lane contributes once.
module {
  func.func private @one_cell_const(%y: memref<1xf32, 1>) {
    %c = arith.constant 1.0 : f32
    affine.parallel (%i) = (0) to (8) {
      %old = enzyme.affine_atomic_rmw addf %c, %y, (affine_map<() -> (0)>)[] monotonic : (f32, memref<1xf32, 1>) -> f32
    }
    return
  }
}

// CHECK-LABEL: func.func private @one_cell_const_raised(
// CHECK-SAME: %[[Y:[^ ,:)]+]]: tensor<1xf32>)
// CHECK: %[[ONE:.*]] = stablehlo.constant dense<1.000000e+00> : tensor<f32>
// CHECK: %[[ZERO:.*]] = stablehlo.constant dense<-0.000000e+00> : tensor<f32>
// CHECK: %[[BCAST:.*]] = stablehlo.broadcast_in_dim %[[ONE]], dims = [] : (tensor<f32>) -> tensor<8xf32>
// CHECK: %[[SUM:.*]] = stablehlo.reduce(%[[BCAST]] init: %[[ZERO]]) applies stablehlo.add across dimensions = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
// CHECK: "stablehlo.scatter"(%[[Y]], %{{.+}}, %[[SUM]])

// -----

// 3. Partial destination indexing with a flattened update (as after splitting
// `i mod 4` into `(%q, %r)`): expand update to 2x4 and reduce along `%q`.
module {
  func.func private @mod4_split(%y: memref<4xf32, 1>, %x: memref<8xf32, 1>) {
    affine.parallel (%q, %r) = (0, 0) to (2, 4) {
      %v = affine.load %x[%q * 4 + %r] : memref<8xf32, 1>
      %old = enzyme.affine_atomic_rmw addf %v, %y, (affine_map<(d0) -> (d0)>)[%r] monotonic : (f32, memref<4xf32, 1>) -> f32
    }
    return
  }
}

// CHECK-LABEL: func.func private @mod4_split_raised(
// CHECK-SAME: %[[Y:[^ ,:)]+]]: tensor<4xf32>, %[[X:[^ ,:)]+]]: tensor<8xf32>)
// CHECK: %[[EXP:.*]] = stablehlo.reshape %[[X]] : (tensor<8xf32>) -> tensor<2x4xf32>
// CHECK: %[[SUM:.*]] = stablehlo.reduce(%[[EXP]] init: %{{.+}}) applies stablehlo.add across dimensions = [0] : (tensor<2x4xf32>, tensor<f32>) -> tensor<4xf32>
// CHECK: "stablehlo.scatter"(%[[Y]], %{{.+}}, %[[SUM]]) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, unique_indices = false}>

// -----

// 4. Masked atomic add into one cell: zero out inactive lanes before summing,
// and OR-reduce the mask to guard the scatter index.
module {
  func.func private @masked_one_cell_x(%y: memref<1xf32, 1>, %x: memref<8xf32, 1>) {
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
}

// CHECK-LABEL: func.func private @masked_one_cell_x_raised(
// CHECK-SAME: %[[Y:[^ ,:)]+]]: tensor<1xf32>, %[[X:[^ ,:)]+]]: tensor<8xf32>)
// CHECK: %[[COND:.*]] = arith.cmpf ogt, %[[X]], %{{.+}} : tensor<8xf32>
// CHECK: %[[ZERO:.*]] = stablehlo.constant dense<-0.000000e+00> : tensor<f32>
// CHECK: %[[ZEROT:.*]] = stablehlo.broadcast_in_dim %[[ZERO]], dims = [] : (tensor<f32>) -> tensor<8xf32>
// CHECK: %[[MASKED:.*]] = stablehlo.select %[[COND]], %[[X]], %[[ZEROT]] : tensor<8xi1>, tensor<8xf32>
// CHECK: %[[SUM:.*]] = stablehlo.reduce(%[[MASKED]] init: %[[ZERO]]) applies stablehlo.add across dimensions = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
// CHECK: %[[ANY:.*]] = stablehlo.reduce(%[[COND]] init: %{{.+}}) applies stablehlo.or across dimensions = [0] : (tensor<8xi1>, tensor<i1>) -> tensor<i1>
// CHECK: %[[IDXM:.*]] = stablehlo.broadcast_in_dim %[[ANY]], dims = [] : (tensor<i1>) -> tensor<1xi1>
// CHECK: %[[IDX:.*]] = stablehlo.select %[[IDXM]], %{{.+}}, %{{.+}} : tensor<1xi1>, tensor<1xi64>
// CHECK: "stablehlo.scatter"(%[[Y]], %[[IDX]], %[[SUM]])

// -----

// 5. Masked constant update: each active lane contributes 1.0.
module {
  func.func private @masked_one_cell_const(%y: memref<1xf32, 1>, %x: memref<8xf32, 1>) {
    %c4 = arith.constant 4.0 : f32
    %c1 = arith.constant 1.0 : f32
    affine.parallel (%i) = (0) to (8) {
      %v = affine.load %x[%i] : memref<8xf32, 1>
      %cond = arith.cmpf ogt, %v, %c4 : f32
      scf.if %cond {
        %old = enzyme.affine_atomic_rmw addf %c1, %y, (affine_map<() -> (0)>)[] monotonic : (f32, memref<1xf32, 1>) -> f32
      }
    }
    return
  }
}

// CHECK-LABEL: func.func private @masked_one_cell_const_raised(
// CHECK-SAME: %[[Y:[^ ,:)]+]]: tensor<1xf32>, %[[X:[^ ,:)]+]]: tensor<8xf32>)
// CHECK: %[[COND:.*]] = arith.cmpf ogt, %[[X]], %{{.+}} : tensor<8xf32>
// CHECK: %[[ONES:.*]] = stablehlo.broadcast_in_dim %{{.+}}, dims = [] : (tensor<f32>) -> tensor<8xf32>
// CHECK: %[[MASKED:.*]] = stablehlo.select %[[COND]], %[[ONES]], %{{.+}} : tensor<8xi1>, tensor<8xf32>
// CHECK: %[[SUM:.*]] = stablehlo.reduce(%[[MASKED]] init: %{{.+}}) applies stablehlo.add across dimensions = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
// CHECK: "stablehlo.scatter"(%[[Y]], %{{.+}}, %[[SUM]])

// -----

// 6. Multiple blocks writing `y[i] += x[i]`: broadcast across the unindexed
// block axis and sum-reduce so every block counts.
module {
  func.func private @multiblock_yi_xi(%y: memref<4xf32, 1>, %x: memref<4xf32, 1>) {
    affine.parallel (%b, %i) = (0, 0) to (3, 4) {
      %v = affine.load %x[%i] : memref<4xf32, 1>
      %old = enzyme.affine_atomic_rmw addf %v, %y, (affine_map<(d0) -> (d0)>)[%i] monotonic : (f32, memref<4xf32, 1>) -> f32
    }
    return
  }
}

// CHECK-LABEL: func.func private @multiblock_yi_xi_raised(
// CHECK-SAME: %[[Y:[^ ,:)]+]]: tensor<4xf32>, %[[X:[^ ,:)]+]]: tensor<4xf32>)
// CHECK: %[[BCAST:.*]] = stablehlo.broadcast_in_dim %[[X]], dims = [0] : (tensor<4xf32>) -> tensor<4x3xf32>
// CHECK: %[[SUM:.*]] = stablehlo.reduce(%[[BCAST]] init: %{{.+}}) applies stablehlo.add across dimensions = [1] : (tensor<4x3xf32>, tensor<f32>) -> tensor<4xf32>
// CHECK: "stablehlo.scatter"(%[[Y]], %{{.+}}, %[[SUM]])

// -----

// 7. Flattened multi-axis mask with flattened update: both expand to 2x4
// before selecting and reducing over `%q`.
module {
  func.func private @flattened_mask(%y: memref<4xf32, 1>, %x: memref<8xf32, 1>, %m: memref<8xi1, 1>) {
    affine.parallel (%q, %r) = (0, 0) to (2, 4) {
      %cond = affine.load %m[%q * 4 + %r] : memref<8xi1, 1>
      scf.if %cond {
        %v = affine.load %x[%q * 4 + %r] : memref<8xf32, 1>
        %old = enzyme.affine_atomic_rmw addf %v, %y, (affine_map<(d0) -> (d0)>)[%r] monotonic : (f32, memref<4xf32, 1>) -> f32
      }
    }
    return
  }
}

// CHECK-LABEL: func.func private @flattened_mask_raised(
// CHECK-SAME: %[[Y:[^ ,:)]+]]: tensor<4xf32>, %[[X:[^ ,:)]+]]: tensor<8xf32>, %[[M:[^ ,:)]+]]: tensor<8xi1>)
// CHECK-DAG: %[[XE:.*]] = stablehlo.reshape %[[X]] : (tensor<8xf32>) -> tensor<2x4xf32>
// CHECK-DAG: %[[ME:.*]] = stablehlo.reshape %[[M]] : (tensor<8xi1>) -> tensor<2x4xi1>
// CHECK: %[[MASKED:.*]] = stablehlo.select %[[ME]], %[[XE]], %{{.+}} : tensor<2x4xi1>, tensor<2x4xf32>
// CHECK: %[[SUM:.*]] = stablehlo.reduce(%[[MASKED]] init: %{{.+}}) applies stablehlo.add across dimensions = [0] : (tensor<2x4xf32>, tensor<f32>) -> tensor<4xf32>
// CHECK: %[[ANY:.*]] = stablehlo.reduce(%[[ME]] init: %{{.+}}) applies stablehlo.or across dimensions = [0] : (tensor<2x4xi1>, tensor<i1>) -> tensor<4xi1>
// CHECK: "stablehlo.scatter"(%[[Y]], %{{.+}}, %[[SUM]])

// -----

// 8. Integer atomic add with disjoint axes for destination (`%a`), mask (`%b`),
// update (`%c`), and an invariant axis (`%d`): aligns update+mask, broadcasts
// across `%d`, and reduces all three non-grid axes with integer 0 init.
module {
  func.func private @disjoint_axes_int(%y: memref<2xi32, 1>, %x: memref<5xi32, 1>, %m: memref<3xi1, 1>) {
    affine.parallel (%a, %b, %c, %d) = (0, 0, 0, 0) to (2, 3, 5, 7) {
      %cond = affine.load %m[%b] : memref<3xi1, 1>
      scf.if %cond {
        %v = affine.load %x[%c] : memref<5xi32, 1>
        %old = enzyme.affine_atomic_rmw addi %v, %y, (affine_map<(d0) -> (d0)>)[%a] monotonic : (i32, memref<2xi32, 1>) -> i32
      }
    }
    return
  }
}

// CHECK-LABEL: func.func private @disjoint_axes_int_raised(
// CHECK-SAME: %[[Y:[^ ,:)]+]]: tensor<2xi32>, %[[X:[^ ,:)]+]]: tensor<5xi32>, %[[M:[^ ,:)]+]]: tensor<3xi1>)
// CHECK: %[[ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK: %[[XB:.*]] = stablehlo.broadcast_in_dim %[[X]], dims = [0] : (tensor<5xi32>) -> tensor<5x3xi32>
// CHECK: %[[MB:.*]] = stablehlo.broadcast_in_dim %[[M]], dims = [1] : (tensor<3xi1>) -> tensor<5x3xi1>
// CHECK: %[[SEL:.*]] = stablehlo.select %[[MB]], %[[XB]], %{{.+}} : tensor<5x3xi1>, tensor<5x3xi32>
// CHECK: %[[WITHD:.*]] = stablehlo.broadcast_in_dim %[[SEL]], dims = [0, 1] : (tensor<5x3xi32>) -> tensor<5x3x7xi32>
// CHECK: %[[SUM:.*]] = stablehlo.reduce(%[[WITHD]] init: %[[ZERO]]) applies stablehlo.add across dimensions = [0, 1, 2] : (tensor<5x3x7xi32>, tensor<i32>) -> tensor<i32>
// CHECK: %[[UPD:.*]] = stablehlo.broadcast_in_dim %[[SUM]], dims = [] : (tensor<i32>) -> tensor<2xi32>
// CHECK: "stablehlo.scatter"(%[[Y]], %{{.+}}, %[[UPD]])

// -----

// 9. Strided parallel loop `(2) to (10) step (2)` has 4 iterations, not 8.
module {
  func.func private @strided_parallel(%y: memref<1xi32, 1>) {
    %c = arith.constant 3 : i32
    affine.parallel (%i) = (2) to (10) step (2) {
      %old = enzyme.affine_atomic_rmw addi %c, %y, (affine_map<() -> (0)>)[] monotonic : (i32, memref<1xi32, 1>) -> i32
    }
    return
  }
}

// CHECK-LABEL: func.func private @strided_parallel_raised(
// CHECK-SAME: %[[Y:[^ ,:)]+]]: tensor<1xi32>)
// CHECK: %[[BCAST:.*]] = stablehlo.broadcast_in_dim %{{.+}}, dims = [] : (tensor<i32>) -> tensor<4xi32>
// CHECK: %[[SUM:.*]] = stablehlo.reduce(%[[BCAST]] init: %{{.+}}) applies stablehlo.add across dimensions = [0] : (tensor<4xi32>, tensor<i32>) -> tensor<i32>
// CHECK: "stablehlo.scatter"(%[[Y]], %{{.+}}, %[[SUM]])

// -----

// 10. Zero-trip parallel loop leaves the buffer untouched.
module {
  func.func private @zero_trip_parallel(%y: memref<1xf32, 1>) {
    %c = arith.constant 5.0 : f32
    affine.parallel (%i) = (0) to (0) {
      %old = enzyme.affine_atomic_rmw addf %c, %y, (affine_map<() -> (0)>)[] monotonic : (f32, memref<1xf32, 1>) -> f32
    }
    return
  }
}

// CHECK-LABEL: func.func private @zero_trip_parallel_raised(
// CHECK-SAME: %[[Y:[^ ,:)]+]]: tensor<1xf32>) -> tensor<1xf32>
// CHECK-NOT: stablehlo.reduce
// CHECK-NOT: stablehlo.scatter
// CHECK: return %[[Y]] : tensor<1xf32>

// -----

// 11. Rank-0 destination with masked memref.atomic_rmw: raises directly to
// reduce + add + select without a scatter.
module {
  func.func private @rank0_masked(%y: memref<f32, 1>, %x: memref<4xf32, 1>, %m: memref<4xi1, 1>) {
    affine.parallel (%i) = (0) to (4) {
      %cond = affine.load %m[%i] : memref<4xi1, 1>
      scf.if %cond {
        %v = affine.load %x[%i] : memref<4xf32, 1>
        %old = memref.atomic_rmw addf %v, %y[] : (f32, memref<f32, 1>) -> f32
      }
    }
    return
  }
}

// CHECK-LABEL: func.func private @rank0_masked_raised(
// CHECK-SAME: %[[Y:[^ ,:)]+]]: tensor<f32>, %[[X:[^ ,:)]+]]: tensor<4xf32>, %[[M:[^ ,:)]+]]: tensor<4xi1>)
// CHECK-NOT: stablehlo.scatter
// CHECK: %[[MASKED:.*]] = stablehlo.select %[[M]], %[[X]], %{{.+}} : tensor<4xi1>, tensor<4xf32>
// CHECK: %[[SUM:.*]] = stablehlo.reduce(%[[MASKED]] init: %{{.+}}) applies stablehlo.add across dimensions = [0] : (tensor<4xf32>, tensor<f32>) -> tensor<f32>
// CHECK: %[[ADD:.*]] = stablehlo.add %[[Y]], %[[SUM]] : tensor<f32>
// CHECK: %[[ANY:.*]] = stablehlo.reduce(%[[M]] init: %{{.+}}) applies stablehlo.or across dimensions = [0] : (tensor<4xi1>, tensor<i1>) -> tensor<i1>
// CHECK: %[[RES:.*]] = stablehlo.select %[[ANY]], %[[ADD]], %[[Y]] : tensor<i1>, tensor<f32>
// CHECK: return %[[RES]], %[[X]], %[[M]]

// -----

// 12. Block-shared scratch allocation with enzyme.affine_atomic_rmw: prepends
// the enclosing block lane dimension so each block reduces into its own copy.
module {
  func.func private @shmem_block_alloca(%out: memref<4xf32, 1>, %x: memref<4x8xf32, 1>) {
    affine.parallel (%b) = (0) to (4) {
      %sh = memref.alloca() : memref<1xf32>
      affine.parallel (%t) = (0) to (8) {
        %v = affine.load %x[%b, %t] : memref<4x8xf32, 1>
        %old = enzyme.affine_atomic_rmw addf %v, %sh, (affine_map<() -> (0)>)[] monotonic : (f32, memref<1xf32>) -> f32
      }
      %s = affine.load %sh[0] : memref<1xf32>
      affine.store %s, %out[%b] : memref<4xf32, 1>
    }
    return
  }
}

// CHECK-LABEL: func.func private @shmem_block_alloca_raised(
// CHECK-SAME: %[[OUT:[^ ,:)]+]]: tensor<4xf32>, %[[X:[^ ,:)]+]]: tensor<4x8xf32>)
// CHECK: %[[SUM:.*]] = stablehlo.reduce(%[[X]] init: %{{.+}}) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
// CHECK: "stablehlo.scatter"(%{{.+}}, %{{.+}}, %[[SUM]]) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0, 1], scatter_dims_to_operand_dims = [0, 1], index_vector_dim = 1>, unique_indices = false}>

// -----

// 13. Mask depending only on the grid axis (not on the non-grid reduction
// axis): reduce update directly without pre-masking, and apply the mask only
// at the scatter indices.
module {
  func.func private @mask_grid_only(%y: memref<4xf32, 1>, %x: memref<4x3xf32, 1>, %m: memref<4xi1, 1>) {
    affine.parallel (%g, %u) = (0, 0) to (4, 3) {
      %cond = affine.load %m[%g] : memref<4xi1, 1>
      scf.if %cond {
        %v = affine.load %x[%g, %u] : memref<4x3xf32, 1>
        %old = enzyme.affine_atomic_rmw addf %v, %y, (affine_map<(d0) -> (d0)>)[%g] monotonic : (f32, memref<4xf32, 1>) -> f32
      }
    }
    return
  }
}

// CHECK-LABEL: func.func private @mask_grid_only_raised(
// CHECK-SAME: %[[Y:[^ ,:)]+]]: tensor<4xf32>, %[[X:[^ ,:)]+]]: tensor<4x3xf32>, %[[M:[^ ,:)]+]]: tensor<4xi1>)
// CHECK-NOT: stablehlo.select {{.*}}tensor<4x3
// CHECK: %[[SUM:.*]] = stablehlo.reduce(%[[X]] init: %{{.+}}) applies stablehlo.add across dimensions = [1] : (tensor<4x3xf32>, tensor<f32>) -> tensor<4xf32>
// CHECK-NOT: applies stablehlo.or
// CHECK: %[[IDXM:.*]] = stablehlo.broadcast_in_dim %[[M]], dims = [0] : (tensor<4xi1>) -> tensor<4x1xi1>
// CHECK: %[[IDX:.*]] = stablehlo.select %[[IDXM]], %{{.+}}, %{{.+}} : tensor<4x1xi1>, tensor<4x1xi64>
// CHECK: "stablehlo.scatter"(%[[Y]], %[[IDX]], %[[SUM]])
