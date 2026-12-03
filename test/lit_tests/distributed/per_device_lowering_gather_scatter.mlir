// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-per-device-lowering %s | FileCheck %s

// distributed-per-device-lowering lowers a gather or scatter whose held digits
// are on dimensions that need no device position (whole offset or update
// window dimensions, index batch and explicit batch dimensions) through
// Shardy: each device runs the op on its tiles as they are, with no index
// shift, mask or identity fill, so nothing reads the partition id. A gather
// that reduces over the digits holding its collapsed table dimension is
// lowered by its base case instead (the @gather_collapsed_held cases),
// which reads each index's owner from the layout.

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

// -----

// A gather whose collapsed table dimension (the rows) is held by the mesh axis,
// with i32 indices, a result declared unreduced over that axis and the axis
// also a manual slot of the base case: the base case clamps each index, splits
// it into the owning device and the local row, gathers from the device's rows
// and selects -0.0 where another device owns the row. The arithmetic stays
// in i32, the clamp's bound is the last global row, and no all_reduce is
// emitted.
// CHECK-LABEL: module @gather_collapsed_held_i32
// CHECK: ^bb0(%[[TABLE:.*]]: tensor<4x4xf32>, %[[IDS:.*]]: tensor<6x1xi32>):
// CHECK: stablehlo.partition_id
// CHECK: %[[LAST:.*]] = stablehlo.constant dense<7> : tensor<i32>
// CHECK: %[[CLAMPED:.*]] = stablehlo.clamp %{{.*}}, %[[IDS]], %[[LAST]] : (tensor<i32>, tensor<6x1xi32>, tensor<i32>) -> tensor<6x1xi32>
// CHECK: %[[DEVICE:.*]] = stablehlo.divide %[[CLAMPED]], %{{.*}} : tensor<6x1xi32>
// CHECK: %[[COORDINATE:.*]] = stablehlo.broadcast_in_dim %{{.*}}, dims = [] : (tensor<i32>) -> tensor<6x1xi32>
// CHECK: %[[OWNED:.*]] = stablehlo.compare EQ, %[[DEVICE]], %[[COORDINATE]]
// CHECK: %[[ROW:.*]] = stablehlo.remainder %[[CLAMPED]], %{{.*}} : tensor<6x1xi32>
// CHECK: %[[OWNED_EDGES:.*]] = stablehlo.reshape %[[OWNED]]
// CHECK: %[[MASK:.*]] = stablehlo.broadcast_in_dim %[[OWNED_EDGES]], dims = [0] : (tensor<6xi1>) -> tensor<6x4xi1>
// CHECK: %[[G:.*]] = "stablehlo.gather"(%[[TABLE]], %[[ROW]]) {{.*}} : (tensor<4x4xf32>, tensor<6x1xi32>) -> tensor<6x4xf32>
// CHECK: %[[FILL:.*]] = stablehlo.constant dense<-0.000000e+00> : tensor<6x4xf32>
// CHECK: stablehlo.select %[[MASK]], %[[G]], %[[FILL]] : tensor<6x4xi1>, tensor<6x4xf32>
// CHECK-NOT: stablehlo.all_reduce
// CHECK: distributed.DistributedYield
module @gather_collapsed_held_i32 {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %split = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %g_table = stablehlo.constant dense<1.0> : tensor<8x4xf32>
  %table = distributed.CastGlobalToLocal %g_table axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<8x4xf32> -> tensor<4x4xf32>
  %ids = stablehlo.constant dense<3> : tensor<6x1xi32>
  %r = distributed.DistributedKernel (%table : tensor<4x4xf32>, %ids : tensor<6x1xi32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<6x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = [0]>]>
    axes (%split : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf32>, %arg1: tensor<6x1xi32>):
    %g = "stablehlo.gather"(%arg0, %arg1) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 4>}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = [0]>]>} : (tensor<8x4xf32>, tensor<6x1xi32>) -> tensor<6x4xf32>
    distributed.DistributedYield (%g : tensor<6x4xf32>)
  }
}

// -----

// The same gather with sorted i64 indices and an implicit index vector
// dimension, in the form the search leaves it: the result lists the held axis
// nowhere, so the gather reduces over it. The arithmetic stays in i64, and the
// local indices aren't sorted, since each device's local rows wrap around.
// CHECK-LABEL: module @gather_collapsed_held_i64
// CHECK: ^bb0(%[[TABLE:.*]]: tensor<4x4xf32>, %[[IDS:.*]]: tensor<6xi64>):
// CHECK: %[[CLAMPED:.*]] = stablehlo.clamp %{{.*}}, %[[IDS]], %{{.*}} : (tensor<i64>, tensor<6xi64>, tensor<i64>) -> tensor<6xi64>
// CHECK: stablehlo.compare EQ
// CHECK: %[[ROW:.*]] = stablehlo.remainder %[[CLAMPED]], %{{.*}} : tensor<6xi64>
// CHECK: %[[G:.*]] = "stablehlo.gather"(%[[TABLE]], %[[ROW]]) {{.*}}indices_are_sorted = false{{.*}} : (tensor<4x4xf32>, tensor<6xi64>) -> tensor<6x4xf32>
// CHECK: stablehlo.select %{{.*}}, %[[G]], %{{.*}} : tensor<6x4xi1>, tensor<6x4xf32>
module @gather_collapsed_held_i64 {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %split = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %g_table = stablehlo.constant dense<1.0> : tensor<8x4xf32>
  %table = distributed.CastGlobalToLocal %g_table axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<8x4xf32> -> tensor<4x4xf32>
  %ids = stablehlo.constant dense<3> : tensor<6xi64>
  %r = distributed.DistributedKernel (%table : tensor<4x4xf32>, %ids : tensor<6xi64>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>
    -> (tensor<6x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes (%split : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf32>, %arg1: tensor<6xi64>):
    %g = "stablehlo.gather"(%arg0, %arg1) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = true, slice_sizes = array<i64: 1, 4>}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>} : (tensor<8x4xf32>, tensor<6xi64>) -> tensor<6x4xf32>
    distributed.DistributedYield (%g : tensor<6x4xf32>)
  }
}

// -----

// A gather whose i8 indices can't hold its table's 256 rows: the indices are
// widened to i64 before the clamp, and the index arithmetic is in i64.
// CHECK-LABEL: module @gather_collapsed_held_i8_widened
// CHECK: ^bb0(%[[TABLE:.*]]: tensor<128x4xf32>, %[[IDS:.*]]: tensor<6x1xi8>):
// CHECK: %[[WIDE:.*]] = stablehlo.convert %[[IDS]] : (tensor<6x1xi8>) -> tensor<6x1xi64>
// CHECK: %[[LAST:.*]] = stablehlo.constant dense<255> : tensor<i64>
// CHECK: stablehlo.clamp %{{.*}}, %[[WIDE]], %[[LAST]] : (tensor<i64>, tensor<6x1xi64>, tensor<i64>) -> tensor<6x1xi64>
// CHECK: %[[ROW:.*]] = stablehlo.remainder %{{.*}} : tensor<6x1xi64>
// CHECK: "stablehlo.gather"(%[[TABLE]], %[[ROW]]) {{.*}} : (tensor<128x4xf32>, tensor<6x1xi64>) -> tensor<6x4xf32>
module @gather_collapsed_held_i8_widened {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %split = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %g_table = stablehlo.constant dense<1.0> : tensor<256x4xf32>
  %table = distributed.CastGlobalToLocal %g_table axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<256x4xf32> -> tensor<128x4xf32>
  %ids = stablehlo.constant dense<3> : tensor<6x1xi8>
  %r = distributed.DistributedKernel (%table : tensor<128x4xf32>, %ids : tensor<6x1xi8>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<6x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes (%split : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<256x4xf32>, %arg1: tensor<6x1xi8>):
    %g = "stablehlo.gather"(%arg0, %arg1) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 4>}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>} : (tensor<256x4xf32>, tensor<6x1xi8>) -> tensor<6x4xf32>
    distributed.DistributedYield (%g : tensor<6x4xf32>)
  }
}

// -----

// A gather that carries its table's partial value through and holds only its
// latent dimension: its base case takes it (its result is partial), splits no
// index into device positions and keeps the indices sorted.
// CHECK-LABEL: module @gather_carried_partial_keeps_sorted
// CHECK: stablehlo.dot_general
// CHECK-NOT: stablehlo.clamp
// CHECK: "stablehlo.gather"{{.*}}indices_are_sorted = true, slice_sizes = array<i64: 1, 2>
// CHECK-NOT: stablehlo.select
// CHECK: distributed.DistributedYield
module @gather_carried_partial_keeps_sorted {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
  %p:2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %fa = axis.factor %p#0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %fb = axis.factor %p#1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %slot_a = axis.product (%fa : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %slot_b = axis.product (%fb : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %g_x = stablehlo.constant dense<1.0> : tensor<8x4xf32>
  %x = distributed.CastGlobalToLocal %g_x axes (%none : !axis.factor_group<1>, %slot_a : !axis.factor_group<2>) : tensor<8x4xf32> -> tensor<8x2xf32>
  %g_w = stablehlo.constant dense<1.0> : tensor<4x4xf32>
  %w = distributed.CastGlobalToLocal %g_w axes (%slot_a : !axis.factor_group<2>, %slot_b : !axis.factor_group<2>) : tensor<4x4xf32> -> tensor<2x2xf32>
  %ids = stablehlo.constant dense<3> : tensor<6x1xi32>
  %r = distributed.DistributedKernel (%x : tensor<8x2xf32>, %w : tensor<2x2xf32>, %ids : tensor<6x1xi32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<6x2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [1]] : unreduced_axes = [0]>]>
    axes (%slot_a : !axis.factor_group<2>, %slot_b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf32>, %arg1: tensor<4x4xf32>, %arg2: tensor<6x1xi32>):
    %t = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [1]] : unreduced_axes = [0]>]>} : (tensor<8x4xf32>, tensor<4x4xf32>) -> tensor<8x4xf32>
    %g = "stablehlo.gather"(%t, %arg2) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = true, slice_sizes = array<i64: 1, 4>}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [1]] : unreduced_axes = [0]>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [1]] : unreduced_axes = [0]>]>} : (tensor<8x4xf32>, tensor<6x1xi32>) -> tensor<6x4xf32>
    distributed.DistributedYield (%g : tensor<6x4xf32>)
  }
}

// -----

// A strided gather whose rows hold the digits of a 4-device mesh around a
// device-local digit (rows = 2 high x 2 local x 2 low x 4 remainder): each
// index is owned where both held digits match the device's, and its local row
// recomposes the local digit and the remainder.
// CHECK-LABEL: module @gather_collapsed_held_strided
// CHECK: ^bb0(%[[TABLE:.*]]: tensor<8x4xf32>, %[[IDS:.*]]: tensor<6x1xi32>):
// CHECK: %[[CLAMPED:.*]] = stablehlo.clamp %{{.*}}, %[[IDS]], %{{.*}}
// CHECK: %[[HIGH:.*]] = stablehlo.compare EQ
// CHECK: %[[LOCAL:.*]] = stablehlo.multiply
// CHECK: %[[LOW:.*]] = stablehlo.compare EQ
// CHECK: stablehlo.and %[[HIGH]], %[[LOW]]
// CHECK: %[[REST:.*]] = stablehlo.remainder %[[CLAMPED]], %{{.*}} : tensor<6x1xi32>
// CHECK: %[[ROW:.*]] = stablehlo.add %[[LOCAL]], %[[REST]]
// CHECK: %[[G:.*]] = "stablehlo.gather"(%[[TABLE]], %[[ROW]]) {{.*}} : (tensor<8x4xf32>, tensor<6x1xi32>) -> tensor<6x4xf32>
// CHECK: stablehlo.select %{{.*}}, %[[G]], %{{.*}} : tensor<6x4xi1>, tensor<6x4xf32>
module @gather_collapsed_held_strided {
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
  %g_table = stablehlo.constant dense<1.0> : tensor<32x4xf32>
  %table = distributed.CastGlobalToLocal %g_table axes (%group_all : !axis.factor_group<8>, %none : !axis.factor_group<1>) : tensor<32x4xf32> -> tensor<4x4xf32>
  %ids = stablehlo.constant dense<3> : tensor<6x1xi32>
  %r = distributed.DistributedKernel (%table : tensor<4x4xf32>, %ids : tensor<6x1xi32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<6x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes (%slot_high : !axis.factor_group<2>, %slot_local : !axis.factor_group<2>, %slot_low : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<32x4xf32>, %arg1: tensor<6x1xi32>):
    %g = "stablehlo.gather"(%arg0, %arg1) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 4>}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>} : (tensor<32x4xf32>, tensor<6x1xi32>) -> tensor<6x4xf32>
    distributed.DistributedYield (%g : tensor<6x4xf32>)
  }
}

// -----

// A gather whose index vector also indexes its whole latent dimension, held on
// a second mesh axis next to the held rows: only the rows' position is split
// and masked, the latent's start clamps to 0 on every device, and the two
// positions are joined back into the index vector.
// CHECK-LABEL: module @gather_collapsed_held_indexed_offset
// CHECK: ^bb0(%[[TABLE:.*]]: tensor<4x2xf32>, %[[IDS:.*]]: tensor<6x2xi32>):
// CHECK: %[[ROWS:.*]] = stablehlo.slice %[[IDS]] [0:6, 0:1]
// CHECK: %[[LATENT:.*]] = stablehlo.slice %[[IDS]] [0:6, 1:2]
// CHECK: stablehlo.clamp %{{.*}}, %[[ROWS]], %{{.*}}
// CHECK: stablehlo.compare EQ
// CHECK-NOT: stablehlo.compare
// CHECK: %[[ROW:.*]] = stablehlo.remainder
// CHECK: %[[STARTS:.*]] = stablehlo.concatenate %[[ROW]], %[[LATENT]], dim = 1
// CHECK: %[[G:.*]] = "stablehlo.gather"(%[[TABLE]], %[[STARTS]]) {{.*}}slice_sizes = array<i64: 1, 2>{{.*}} : (tensor<4x2xf32>, tensor<6x2xi32>) -> tensor<6x2xf32>
// CHECK: stablehlo.select %{{.*}}, %[[G]], %{{.*}} : tensor<6x2xi1>, tensor<6x2xf32>
module @gather_collapsed_held_indexed_offset {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
  %p:2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %fa = axis.factor %p#0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %fb = axis.factor %p#1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %slot_a = axis.product (%fa : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %slot_b = axis.product (%fb : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %g_table = stablehlo.constant dense<1.0> : tensor<8x4xf32>
  %table = distributed.CastGlobalToLocal %g_table axes (%slot_a : !axis.factor_group<2>, %slot_b : !axis.factor_group<2>) : tensor<8x4xf32> -> tensor<4x2xf32>
  %ids = stablehlo.constant dense<3> : tensor<6x2xi32>
  %r = distributed.DistributedKernel (%table : tensor<4x2xf32>, %ids : tensor<6x2xi32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<6x2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [1]] : unreduced_axes = []>]>
    axes (%slot_a : !axis.factor_group<2>, %slot_b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf32>, %arg1: tensor<6x2xi32>):
    %g = "stablehlo.gather"(%arg0, %arg1) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0, 1], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 4>}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [1]] : unreduced_axes = []>]>} : (tensor<8x4xf32>, tensor<6x2xi32>) -> tensor<6x4xf32>
    distributed.DistributedYield (%g : tensor<6x4xf32>)
  }
}

// -----

// A gather that holds only dimensions every device reads the same way (the
// edges on one mesh axis, the latent on the other) has full results, so its
// base case doesn't take it: Shardy gathers each device's tiles as they are.
// CHECK-LABEL: module @negative_gather_pass_through_two_axes
// CHECK-NOT: partition_id
// CHECK: "stablehlo.gather"(%{{.*}}, %{{.*}}) {{.*}} : (tensor<8x2xf32>, tensor<3x1xi32>) -> tensor<3x2xf32>
// CHECK-NOT: stablehlo.select
// CHECK: distributed.DistributedYield
module @negative_gather_pass_through_two_axes {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
  %p:2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %fa = axis.factor %p#0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %fb = axis.factor %p#1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %slot_a = axis.product (%fa : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %slot_b = axis.product (%fb : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %g_table = stablehlo.constant dense<1.0> : tensor<8x4xf32>
  %table = distributed.CastGlobalToLocal %g_table axes (%none : !axis.factor_group<1>, %slot_b : !axis.factor_group<2>) : tensor<8x4xf32> -> tensor<8x2xf32>
  %g_ids = stablehlo.constant dense<3> : tensor<6x1xi32>
  %ids = distributed.CastGlobalToLocal %g_ids axes (%slot_a : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<6x1xi32> -> tensor<3x1xi32>
  %r = distributed.DistributedKernel (%table : tensor<8x2xf32>, %ids : tensor<3x1xi32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
    -> (tensor<3x2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%slot_a : !axis.factor_group<2>, %slot_b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf32>, %arg1: tensor<6x1xi32>):
    %g = "stablehlo.gather"(%arg0, %arg1) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 4>}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : (tensor<8x4xf32>, tensor<6x1xi32>) -> tensor<6x4xf32>
    distributed.DistributedYield (%g : tensor<6x4xf32>)
  }
}
