// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-per-device-lowering %s | FileCheck %s

// distributed-per-device-lowering lowers a gather or scatter whose held digits
// are on dimensions that need no device position (whole offset or update
// window dimensions, index batch and explicit batch dimensions) through
// Shardy: each device runs the op on its tiles as they are, with no index
// shift, mask or identity fill, so nothing reads the partition id. The cases
// use i32 indices; all but the last hold one digit on a 2-device mesh.

// A gather whose index batch dimension (the edges) is held: each device looks
// up its own block of indices in the whole table, with no mask.
// CHECK-LABEL: module @gather_index_batch_held
// CHECK: ^bb0(%[[TABLE:.*]]: tensor<8x4xf32>, %[[IDS:.*]]: tensor<3x1xi32>):
// CHECK-NOT: partition_id
// CHECK: %[[G:.*]] = "stablehlo.gather"(%[[TABLE]], %[[IDS]]) {{.*}} : (tensor<8x4xf32>, tensor<3x1xi32>) -> tensor<3x4xf32>
// CHECK-NOT: partition_id
// CHECK: distributed.DistributedYield (%[[G]] : tensor<3x4xf32>)
module @gather_index_batch_held {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %split = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %table = stablehlo.constant dense<1.0> : tensor<8x4xf32>
  %g_ids = stablehlo.constant dense<3> : tensor<6x1xi32>
  %ids = distributed.CastGlobalToLocal %g_ids axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<6x1xi32> -> tensor<3x1xi32>
  %r = distributed.DistributedKernel (%table : tensor<8x4xf32>, %ids : tensor<3x1xi32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
    -> (tensor<3x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
    axes (%split : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf32>, %arg1: tensor<6x1xi32>):
    %g = "stablehlo.gather"(%arg0, %arg1) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 4>}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>} : (tensor<8x4xf32>, tensor<6x1xi32>) -> tensor<6x4xf32>
    distributed.DistributedYield (%g : tensor<6x4xf32>)
  }
}

// -----

// A gather whose offset (latent) dimension is held: each device gathers its
// own columns of every row, with no mask.
// CHECK-LABEL: module @gather_offset_held
// CHECK: ^bb0(%[[TABLE:.*]]: tensor<8x2xf32>, %[[IDS:.*]]: tensor<6x1xi32>):
// CHECK-NOT: partition_id
// CHECK: %[[G:.*]] = "stablehlo.gather"(%[[TABLE]], %[[IDS]]) {{.*}}slice_sizes = array<i64: 1, 2>{{.*}} : (tensor<8x2xf32>, tensor<6x1xi32>) -> tensor<6x2xf32>
// CHECK-NOT: partition_id
// CHECK: distributed.DistributedYield (%[[G]] : tensor<6x2xf32>)
module @gather_offset_held {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %split = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %g_table = stablehlo.constant dense<1.0> : tensor<8x4xf32>
  %table = distributed.CastGlobalToLocal %g_table axes (%none : !axis.factor_group<1>, %split : !axis.factor_group<2>) : tensor<8x4xf32> -> tensor<8x2xf32>
  %ids = stablehlo.constant dense<3> : tensor<6x1xi32>
  %r = distributed.DistributedKernel (%table : tensor<8x2xf32>, %ids : tensor<6x1xi32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<6x2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = []>]>
    axes (%split : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf32>, %arg1: tensor<6x1xi32>):
    %g = "stablehlo.gather"(%arg0, %arg1) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 4>}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = []>]>} : (tensor<8x4xf32>, tensor<6x1xi32>) -> tensor<6x4xf32>
    distributed.DistributedYield (%g : tensor<6x4xf32>)
  }
}

// -----

// A gather with an explicit batch dimension held: each device gathers from
// its own batches of the table with its own batches of indices.
// CHECK-LABEL: module @gather_explicit_batch_held
// CHECK: ^bb0(%[[TABLE:.*]]: tensor<2x8x4xf32>, %[[IDS:.*]]: tensor<2x6x1xi32>):
// CHECK-NOT: partition_id
// CHECK: %[[G:.*]] = "stablehlo.gather"(%[[TABLE]], %[[IDS]]) {{.*}} : (tensor<2x8x4xf32>, tensor<2x6x1xi32>) -> tensor<2x6x4xf32>
// CHECK-NOT: partition_id
// CHECK: distributed.DistributedYield (%[[G]] : tensor<2x6x4xf32>)
module @gather_explicit_batch_held {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %split = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %g_table = stablehlo.constant dense<1.0> : tensor<4x8x4xf32>
  %table = distributed.CastGlobalToLocal %g_table axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>, %none : !axis.factor_group<1>) : tensor<4x8x4xf32> -> tensor<2x8x4xf32>
  %g_ids = stablehlo.constant dense<3> : tensor<4x6x1xi32>
  %ids = distributed.CastGlobalToLocal %g_ids axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>, %none : !axis.factor_group<1>) : tensor<4x6x1xi32> -> tensor<2x6x1xi32>
  %r = distributed.DistributedKernel (%table : tensor<2x8x4xf32>, %ids : tensor<2x6x1xi32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [], []] : unreduced_axes = []>]>
    -> (tensor<2x6x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [], []] : unreduced_axes = []>]>
    axes (%split : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<4x8x4xf32>, %arg1: tensor<4x6x1xi32>):
    %g = "stablehlo.gather"(%arg0, %arg1) <{dimension_numbers = #stablehlo.gather<offset_dims = [2], collapsed_slice_dims = [1], operand_batching_dims = [0], start_indices_batching_dims = [0], start_index_map = [1], index_vector_dim = 2>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1, 4>}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [], []] : unreduced_axes = []>]>} : (tensor<4x8x4xf32>, tensor<4x6x1xi32>) -> tensor<4x6x4xf32>
    distributed.DistributedYield (%g : tensor<4x6x4xf32>)
  }
}

// -----

// A scatter-add whose offset (latent) dimension is held: each device adds its
// own columns of the updates into its own columns of the table.
// CHECK-LABEL: module @scatter_add_offset_held
// CHECK: ^bb0(%[[TABLE:.*]]: tensor<8x2xf32>, %[[IDS:.*]]: tensor<6x1xi32>, %[[UPD:.*]]: tensor<6x2xf32>):
// CHECK-NOT: partition_id
// CHECK: %[[S:.*]] = "stablehlo.scatter"(%[[TABLE]], %[[IDS]], %[[UPD]])
// CHECK: (tensor<8x2xf32>, tensor<6x1xi32>, tensor<6x2xf32>) -> tensor<8x2xf32>
// CHECK: distributed.DistributedYield (%[[S]] : tensor<8x2xf32>)
module @scatter_add_offset_held {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %split = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %g_table = stablehlo.constant dense<1.0> : tensor<8x4xf32>
  %table = distributed.CastGlobalToLocal %g_table axes (%none : !axis.factor_group<1>, %split : !axis.factor_group<2>) : tensor<8x4xf32> -> tensor<8x2xf32>
  %ids = stablehlo.constant dense<3> : tensor<6x1xi32>
  %g_upd = stablehlo.constant dense<2.0> : tensor<6x4xf32>
  %upd = distributed.CastGlobalToLocal %g_upd axes (%none : !axis.factor_group<1>, %split : !axis.factor_group<2>) : tensor<6x4xf32> -> tensor<6x2xf32>
  %r = distributed.DistributedKernel (%table : tensor<8x2xf32>, %ids : tensor<6x1xi32>, %upd : tensor<6x2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], [0]] : unreduced_axes = []>]>
    -> (tensor<8x2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = []>]>
    axes (%split : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf32>, %arg1: tensor<6x1xi32>, %arg2: tensor<6x4xf32>):
    %s = "stablehlo.scatter"(%arg0, %arg1, %arg2) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}> ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %sum = stablehlo.add %a, %b : tensor<f32>
      stablehlo.return %sum : tensor<f32>
    }) {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], [0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = []>]>} : (tensor<8x4xf32>, tensor<6x1xi32>, tensor<6x4xf32>) -> tensor<8x4xf32>
    distributed.DistributedYield (%s : tensor<8x4xf32>)
  }
}

// -----

// A scatter-add with an explicit batch dimension held: each device adds its
// own batches of updates into its own batches of the table.
// CHECK-LABEL: module @scatter_add_explicit_batch_held
// CHECK: ^bb0(%[[TABLE:.*]]: tensor<2x8x4xf32>, %[[IDS:.*]]: tensor<2x6x1xi32>, %[[UPD:.*]]: tensor<2x6x4xf32>):
// CHECK-NOT: partition_id
// CHECK: %[[S:.*]] = "stablehlo.scatter"(%[[TABLE]], %[[IDS]], %[[UPD]])
// CHECK: (tensor<2x8x4xf32>, tensor<2x6x1xi32>, tensor<2x6x4xf32>) -> tensor<2x8x4xf32>
// CHECK: distributed.DistributedYield (%[[S]] : tensor<2x8x4xf32>)
module @scatter_add_explicit_batch_held {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %split = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %g_table = stablehlo.constant dense<1.0> : tensor<4x8x4xf32>
  %table = distributed.CastGlobalToLocal %g_table axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>, %none : !axis.factor_group<1>) : tensor<4x8x4xf32> -> tensor<2x8x4xf32>
  %g_ids = stablehlo.constant dense<3> : tensor<4x6x1xi32>
  %ids = distributed.CastGlobalToLocal %g_ids axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>, %none : !axis.factor_group<1>) : tensor<4x6x1xi32> -> tensor<2x6x1xi32>
  %g_upd = stablehlo.constant dense<2.0> : tensor<4x6x4xf32>
  %upd = distributed.CastGlobalToLocal %g_upd axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>, %none : !axis.factor_group<1>) : tensor<4x6x4xf32> -> tensor<2x6x4xf32>
  %r = distributed.DistributedKernel (%table : tensor<2x8x4xf32>, %ids : tensor<2x6x1xi32>, %upd : tensor<2x6x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [], []] : unreduced_axes = []>]>
    -> (tensor<2x8x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [], []] : unreduced_axes = []>]>
    axes (%split : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<4x8x4xf32>, %arg1: tensor<4x6x1xi32>, %arg2: tensor<4x6x4xf32>):
    %s = "stablehlo.scatter"(%arg0, %arg1, %arg2) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [2], inserted_window_dims = [1], input_batching_dims = [0], scatter_indices_batching_dims = [0], scatter_dims_to_operand_dims = [1], index_vector_dim = 2>, indices_are_sorted = false, unique_indices = false}> ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %sum = stablehlo.add %a, %b : tensor<f32>
      stablehlo.return %sum : tensor<f32>
    }) {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [], []] : unreduced_axes = []>]>} : (tensor<4x8x4xf32>, tensor<4x6x1xi32>, tensor<4x6x4xf32>) -> tensor<4x8x4xf32>
    distributed.DistributedYield (%s : tensor<4x8x4xf32>)
  }
}

// -----

// A strided gather whose index batch dimension holds the digits of a 4-device
// mesh around a device-local digit: the op is relabel-invariant, so Shardy
// lowers it on the contiguous view with no device position.
// CHECK-LABEL: module @gather_index_batch_strided
// CHECK: ^bb0(%[[TABLE:.*]]: tensor<8x4xf32>, %[[IDS:.*]]: tensor<8x1xi32>):
// CHECK-NOT: partition_id
// CHECK: %[[G:.*]] = "stablehlo.gather"(%[[TABLE]], %[[IDS]]) {{.*}} : (tensor<8x4xf32>, tensor<8x1xi32>) -> tensor<8x4xf32>
// CHECK-NOT: partition_id
// CHECK: distributed.DistributedYield (%[[G]] : tensor<8x4xf32>)
module @gather_index_batch_strided {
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
  %table = stablehlo.constant dense<1.0> : tensor<8x4xf32>
  %g_ids = stablehlo.constant dense<3> : tensor<32x1xi32>
  %ids = distributed.CastGlobalToLocal %g_ids axes (%group_all : !axis.factor_group<8>, %none : !axis.factor_group<1>) : tensor<32x1xi32> -> tensor<4x1xi32>
  %r = distributed.DistributedKernel (%table : tensor<8x4xf32>, %ids : tensor<4x1xi32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0, 1, 2], []] : unreduced_axes = []>]>
    -> (tensor<4x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2], []] : unreduced_axes = []>]>
    axes (%slot_high : !axis.factor_group<2>, %slot_local : !axis.factor_group<2>, %slot_low : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf32>, %arg1: tensor<32x1xi32>):
    %g = "stablehlo.gather"(%arg0, %arg1) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 4>}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0, 1, 2], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2], []] : unreduced_axes = []>]>} : (tensor<8x4xf32>, tensor<32x1xi32>) -> tensor<32x4xf32>
    distributed.DistributedYield (%g : tensor<32x4xf32>)
  }
}
