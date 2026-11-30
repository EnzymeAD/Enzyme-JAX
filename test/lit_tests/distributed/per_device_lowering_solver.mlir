// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-per-device-lowering %s | FileCheck %s

// distributed-per-device-lowering lowers a solver custom call held along its
// batch dimension as the same call on each device's block of whole problems.

// A held solver directly in the kernel's body is lowered by its base case,
// which keeps only the attributes that don't describe the global op.
// CHECK-LABEL: module @solver_batch_held
// CHECK: stablehlo.custom_call @lapack_ssyevd_ffi(%{{.*}}) {mhlo.backend_config = {{.*}}, mhlo.frontend_attributes = {num_batch_dims = "1"}} : (tensor<2x4x4xf32>) -> (tensor<2x4x4xf32>, tensor<2x4xf32>, tensor<2xi32>)
module @solver_batch_held {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %f4 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %slot = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %none = axis.product ()
  %g_in = stablehlo.constant dense<1.0> : tensor<8x4x4xf32>
  %in = distributed.CastGlobalToLocal %g_in axes (%slot : !axis.factor_group<4>, %none : !axis.factor_group<1>, %none : !axis.factor_group<1>) : tensor<8x4x4xf32> -> tensor<2x4x4xf32>
  %r = distributed.DistributedKernel (%in : tensor<2x4x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [], []] : unreduced_axes = []>]>
    -> (tensor<2x4x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [], []] : unreduced_axes = []>]>
    axes (%slot : !axis.factor_group<4>) {
  ^bb0(%arg0: tensor<8x4x4xf32>):
    %e:3 = stablehlo.custom_call @lapack_ssyevd_ffi(%arg0) {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, mhlo.backend_config = {mode = 86 : ui8, uplo = 76 : ui8}, mhlo.frontend_attributes = {num_batch_dims = "1"}, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j, k])->([i, l, m], [i, n], [i]) {i=8, j=4, k=4, l=4, m=4, n=4}, custom>} : (tensor<8x4x4xf32>) -> (tensor<8x4x4xf32>, tensor<8x4xf32>, tensor<8xi32>)
    distributed.DistributedYield (%e#0 : tensor<8x4x4xf32>)
  }
}

// -----

// A held solver nested in a while loop reads no device coordinates, so
// Shardy's retype lowers it there. The retyped call keeps no Shardy rule,
// whose factor sizes are the global op's (attributes print sorted, so an
// sdy.sharding_rule would follow the frontend attributes).
// CHECK-LABEL: module @solver_batch_held_nested
// CHECK: stablehlo.while
// CHECK: stablehlo.custom_call @lapack_ssyevd_ffi({{.*}}mhlo.frontend_attributes = {num_batch_dims = "1"}} : (tensor<2x4x4xf32>) -> (tensor<2x4x4xf32>, tensor<2x4xf32>, tensor<2xi32>)
module @solver_batch_held_nested {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %f4 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %slot = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %none = axis.product ()
  %g_in = stablehlo.constant dense<1.0> : tensor<8x4x4xf32>
  %in = distributed.CastGlobalToLocal %g_in axes (%slot : !axis.factor_group<4>, %none : !axis.factor_group<1>, %none : !axis.factor_group<1>) : tensor<8x4x4xf32> -> tensor<2x4x4xf32>
  %r = distributed.DistributedKernel (%in : tensor<2x4x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [], []] : unreduced_axes = []>]>
    -> (tensor<i32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>
    axes (%slot : !axis.factor_group<4>) {
  ^bb0(%arg0: tensor<8x4x4xf32>):
    %init = stablehlo.constant dense<0> : tensor<i32>
    %w = stablehlo.while(%i = %init) : tensor<i32>
    cond {
      %t = stablehlo.constant dense<true> : tensor<i1>
      stablehlo.return %t : tensor<i1>
    } do {
      %e:3 = stablehlo.custom_call @lapack_ssyevd_ffi(%arg0) {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, mhlo.backend_config = {mode = 86 : ui8, uplo = 76 : ui8}, mhlo.frontend_attributes = {num_batch_dims = "1"}, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j, k])->([i, l, m], [i, n], [i]) {i=8, j=4, k=4, l=4, m=4, n=4}, custom>} : (tensor<8x4x4xf32>) -> (tensor<8x4x4xf32>, tensor<8x4xf32>, tensor<8xi32>)
      stablehlo.return %i : tensor<i32>
    }
    distributed.DistributedYield (%w : tensor<i32>)
  }
}

// -----

// A held solver nested in a while loop whose batch is held strided, by the
// high and low digits of one physical axis around a device-local one, is
// lowered by Shardy's retype too: the solver reads no device coordinates in
// any layout, and it is relabel-invariant, so each device gets its 4 whole
// problems.
// CHECK-LABEL: module @solver_batch_held_nested_strided
// CHECK: stablehlo.while
// CHECK: stablehlo.custom_call @lapack_ssyevd_ffi({{.*}}mhlo.frontend_attributes = {num_batch_dims = "1"}} : (tensor<4x4x4xf32>) -> (tensor<4x4x4xf32>, tensor<4x4xf32>, tensor<4xi32>)
module @solver_batch_held_nested_strided {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %high = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %low = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %local_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %local = axis.factor %local_axis : !distributed.device_local_axis<2> <2, 1>
  %slot_high = axis.product (%high : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %slot_local = axis.product (%local : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %slot_low = axis.product (%low : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %group_all = axis.product (%high : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %local : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %low : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %none = axis.product ()
  %g_in = stablehlo.constant dense<1.0> : tensor<16x4x4xf32>
  %in = distributed.CastGlobalToLocal %g_in axes (%group_all : !axis.factor_group<8>, %none : !axis.factor_group<1>, %none : !axis.factor_group<1>) : tensor<16x4x4xf32> -> tensor<2x4x4xf32>
  %r = distributed.DistributedKernel (%in : tensor<2x4x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2], [], []] : unreduced_axes = []>]>
    -> (tensor<i32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>
    axes (%slot_high : !axis.factor_group<2>, %slot_local : !axis.factor_group<2>, %slot_low : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<16x4x4xf32>):
    %init = stablehlo.constant dense<0> : tensor<i32>
    %w = stablehlo.while(%i = %init) : tensor<i32>
    cond {
      %t = stablehlo.constant dense<true> : tensor<i1>
      stablehlo.return %t : tensor<i1>
    } do {
      %e:3 = stablehlo.custom_call @lapack_ssyevd_ffi(%arg0) {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2], [], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2], [], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0, 1, 2], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>, mhlo.backend_config = {mode = 86 : ui8, uplo = 76 : ui8}, mhlo.frontend_attributes = {num_batch_dims = "1"}, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j, k])->([i, l, m], [i, n], [i]) {i=16, j=4, k=4, l=4, m=4, n=4}, custom>} : (tensor<16x4x4xf32>) -> (tensor<16x4x4xf32>, tensor<16x4xf32>, tensor<16xi32>)
      stablehlo.return %i : tensor<i32>
    }
    distributed.DistributedYield (%w : tensor<i32>)
  }
}

// -----

// A held tridiagonal solve, whose diagonals and right-hand sides have
// different ranks, is lowered by its base case when every operand and result
// holds the batch the same way.
// CHECK-LABEL: module @solver_batch_held_mixed_ranks
// CHECK: stablehlo.custom_call @lapack_sgtsv_ffi({{.*}}) {mhlo.frontend_attributes = {num_batch_dims = "1"}} : (tensor<2x5xf32>, tensor<2x5xf32>, tensor<2x5xf32>, tensor<2x5x3xf32>) -> (tensor<2x5xf32>, tensor<2x5xf32>, tensor<2x5xf32>, tensor<2x5x3xf32>, tensor<2xi32>)
module @solver_batch_held_mixed_ranks {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %f4 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %slot = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %none = axis.product ()
  %g_d = stablehlo.constant dense<1.0> : tensor<8x5xf32>
  %g_b = stablehlo.constant dense<1.0> : tensor<8x5x3xf32>
  %d = distributed.CastGlobalToLocal %g_d axes (%slot : !axis.factor_group<4>, %none : !axis.factor_group<1>) : tensor<8x5xf32> -> tensor<2x5xf32>
  %b = distributed.CastGlobalToLocal %g_b axes (%slot : !axis.factor_group<4>, %none : !axis.factor_group<1>, %none : !axis.factor_group<1>) : tensor<8x5x3xf32> -> tensor<2x5x3xf32>
  %r = distributed.DistributedKernel (%d : tensor<2x5xf32>, %b : tensor<2x5x3xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [], []] : unreduced_axes = []>]>
    -> (tensor<2x5x3xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [], []] : unreduced_axes = []>]>
    axes (%slot : !axis.factor_group<4>) {
  ^bb0(%xd: tensor<8x5xf32>, %xb: tensor<8x5x3xf32>):
    %s:5 = stablehlo.custom_call @lapack_sgtsv_ffi(%xd, %xd, %xd, %xb) {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, mhlo.frontend_attributes = {num_batch_dims = "1"}, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j], [i, k], [i, l], [i, m, n])->([i, o], [i, p], [i, q], [i, r, s], [i]) {i=8, j=5, k=5, l=5, m=5, n=3, o=5, p=5, q=5, r=5, s=3}, custom>} : (tensor<8x5xf32>, tensor<8x5xf32>, tensor<8x5xf32>, tensor<8x5x3xf32>) -> (tensor<8x5xf32>, tensor<8x5xf32>, tensor<8x5xf32>, tensor<8x5x3xf32>, tensor<8xi32>)
    distributed.DistributedYield (%s#3 : tensor<8x5x3xf32>)
  }
}
