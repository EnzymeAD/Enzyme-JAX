// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --distributed-per-device-lowering %s

// distributed-per-device-lowering rejects a batched custom call held along
// anything but its batch, since the call computes each problem whole on one
// device.

// negative_matrix_dimension_held: an eigensolver whose matrix rows are held.
module @negative_matrix_dimension_held {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %f4 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %slot = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %none = axis.product ()
  %g_in = stablehlo.constant dense<1.0> : tensor<2x8x4xf32>
  %in = distributed.CastGlobalToLocal %g_in axes (%none : !axis.factor_group<1>, %slot : !axis.factor_group<4>, %none : !axis.factor_group<1>) : tensor<2x8x4xf32> -> tensor<2x2x4xf32>
  %r = distributed.DistributedKernel (%in : tensor<2x2x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0], []] : unreduced_axes = []>]>
    -> (tensor<2x2x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0], []] : unreduced_axes = []>]>
    axes (%slot : !axis.factor_group<4>) {
  ^bb0(%arg0: tensor<2x8x4xf32>):
    // expected-error @below {{this batched custom call holds one of its problem dimensions, or a batch dimension differently on its operands and results, but it computes each problem whole on one device; the search must keep its non-batch dimensions local}}
    %e:3 = stablehlo.custom_call @lapack_ssyevd_ffi(%arg0) {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>, mhlo.backend_config = {mode = 86 : ui8, uplo = 76 : ui8}, mhlo.frontend_attributes = {num_batch_dims = "1"}, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j, k])->([i, l, m], [i, n], [i]) {i=2, j=8, k=4, l=8, m=4, n=4}, custom>} : (tensor<2x8x4xf32>) -> (tensor<2x8x4xf32>, tensor<2x4xf32>, tensor<2xi32>)
    distributed.DistributedYield (%e#0 : tensor<2x8x4xf32>)
  }
}

// -----

// negative_right_hand_side_column_held: a tridiagonal solve whose diagonals
// hold only the batch but whose right-hand sides also hold their columns.
module @negative_right_hand_side_column_held {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
  %p:2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %f0 = axis.factor %p#0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f1 = axis.factor %p#1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %slot0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %slot1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %g_d = stablehlo.constant dense<1.0> : tensor<4x5xf32>
  %g_b = stablehlo.constant dense<1.0> : tensor<4x5x4xf32>
  %d = distributed.CastGlobalToLocal %g_d axes (%slot0 : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<4x5xf32> -> tensor<2x5xf32>
  %b = distributed.CastGlobalToLocal %g_b axes (%slot0 : !axis.factor_group<2>, %none : !axis.factor_group<1>, %slot1 : !axis.factor_group<2>) : tensor<4x5x4xf32> -> tensor<2x5x2xf32>
  %r = distributed.DistributedKernel (%d : tensor<2x5xf32>, %b : tensor<2x5x2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [], [1]] : unreduced_axes = []>]>
    -> (tensor<2x5x2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [], [1]] : unreduced_axes = []>]>
    axes (%slot0 : !axis.factor_group<2>, %slot1 : !axis.factor_group<2>) {
  ^bb0(%xd: tensor<4x5xf32>, %xb: tensor<4x5x4xf32>):
    // expected-error @below {{this batched custom call holds one of its problem dimensions}}
    %s:5 = stablehlo.custom_call @lapack_sgtsv_ffi(%xd, %xd, %xd, %xb) {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, mhlo.frontend_attributes = {num_batch_dims = "1"}, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j], [i, k], [i, l], [i, m, n])->([i, o], [i, p], [i, q], [i, r, s], [i]) {i=4, j=5, k=5, l=5, m=5, n=4, o=5, p=5, q=5, r=5, s=4}, custom>} : (tensor<4x5xf32>, tensor<4x5xf32>, tensor<4x5xf32>, tensor<4x5x4xf32>) -> (tensor<4x5xf32>, tensor<4x5xf32>, tensor<4x5xf32>, tensor<4x5x4xf32>, tensor<4xi32>)
    distributed.DistributedYield (%s#3 : tensor<4x5x4xf32>)
  }
}
