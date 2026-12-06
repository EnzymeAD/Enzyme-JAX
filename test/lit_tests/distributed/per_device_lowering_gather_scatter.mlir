// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-per-device-lowering %s | FileCheck %s

// distributed-per-device-lowering lowers a gather or scatter whose held digits
// are on dimensions that need no device position (whole offset or update
// window dimensions, index batch and explicit batch dimensions) as the same op
// on each device's tiles, with no index shift, mask or identity fill. A
// gather is its kernel's term, lowered directly: one that holds its collapsed
// table dimension N moves the table, or its indices and result, over the mesh
// digits its indices share, whichever is fewer bytes (the @gather_rows
// cases), and masks and all-reduces over the others (the
// @gather_collapsed_held cases), reading each index's owner from the layout.
// A scatter is its kernel's term too: one that holds its inserted table
// dimension (the @scatter_inserted_held cases) scatters only the updates of
// the rows the device owns, and one that holds its index batch dimension (the
// cases holding the edges) scatters into the combiner's identity, combines
// the devices' contributions with one collective and combines the table in
// after it. On a digit holding both, the indices and updates are all-gathered
// instead when they are fewer bytes than the table.

// A gather whose index batch dimension (the edges) is held: each device looks
// up its own block of indices in the whole table, with no mask.
// CHECK-LABEL: module @gather_index_batch_held
// CHECK: ^bb0(%[[TABLE:.*]]: tensor<8x4xf32>, %[[IDS:.*]]: tensor<3x1xi32>):
// CHECK: %[[G:.*]] = "stablehlo.gather"(%[[TABLE]], %[[IDS]]) {{.*}} : (tensor<8x4xf32>, tensor<3x1xi32>) -> tensor<3x4xf32>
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
// CHECK: %[[G:.*]] = "stablehlo.gather"(%[[TABLE]], %[[IDS]]) {{.*}}slice_sizes = array<i64: 1, 2>{{.*}} : (tensor<8x2xf32>, tensor<6x1xi32>) -> tensor<6x2xf32>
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
// CHECK: %[[G:.*]] = "stablehlo.gather"(%[[TABLE]], %[[IDS]]) {{.*}} : (tensor<2x8x4xf32>, tensor<2x6x1xi32>) -> tensor<2x6x4xf32>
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
// mesh around a device-local digit: each device gathers by its own indices,
// with no device position.
// CHECK-LABEL: module @gather_index_batch_strided
// CHECK: ^bb0(%[[TABLE:.*]]: tensor<8x4xf32>, %[[IDS:.*]]: tensor<8x1xi32>):
// CHECK: %[[G:.*]] = "stablehlo.gather"(%[[TABLE]], %[[IDS]]) {{.*}} : (tensor<8x4xf32>, tensor<8x1xi32>) -> tensor<8x4xf32>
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
// with i32 indices: the base case clamps each index, splits it into the
// owning device and the local row, gathers from the device's rows and selects
// -0.0 where another device owns the row, and an all-reduce over the axis
// after the kernel sums the result. The arithmetic stays in i32, and the
// clamp's bound is the last global row.
// CHECK-LABEL: module @gather_collapsed_held_i32
// CHECK: ^bb0(%[[IDS:.*]]: tensor<6x1xi32>, %[[TABLE:.*]]: tensor<4x4xf32>):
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
// CHECK: distributed.DistributedYield
// CHECK: %[[SUM:.*]] = distributed.Collective %{{.*}} reduces (%{{.*}} : !axis.factor_group<2>)
// CHECK: stablehlo.add
// CHECK: distributed.Await %[[SUM]]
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
    -> (tensor<6x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes (%split : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf32>, %arg1: tensor<6x1xi32>):
    %g = "stablehlo.gather"(%arg0, %arg1) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 4>}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>} : (tensor<8x4xf32>, tensor<6x1xi32>) -> tensor<6x4xf32>
    distributed.DistributedYield (%g : tensor<6x4xf32>)
  }
}

// -----

// The same gather with sorted i64 indices and an implicit index vector
// dimension, in the form the search leaves it: the result lists the held axis
// nowhere, so the gather reduces over it. The arithmetic stays in i64, and the
// local indices aren't sorted, since each device's local rows wrap around.
// CHECK-LABEL: module @gather_collapsed_held_i64
// CHECK: ^bb0(%[[IDS:.*]]: tensor<6xi64>, %[[TABLE:.*]]: tensor<4x4xf32>):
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
// CHECK: ^bb0(%[[IDS:.*]]: tensor<6x1xi8>, %[[TABLE:.*]]: tensor<128x4xf32>):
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

// A strided gather whose rows hold the digits of a 4-device mesh around a
// device-local digit (rows = 2 high x 2 local x 2 low x 4 remainder): each
// index is owned where both held digits match the device's, and its local row
// recomposes the local digit and the remainder.
// CHECK-LABEL: module @gather_collapsed_held_strided
// CHECK: ^bb0(%[[IDS:.*]]: tensor<6x1xi32>, %[[TABLE:.*]]: tensor<8x4xf32>):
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
// CHECK: ^bb0(%[[IDS:.*]]: tensor<6x2xi32>, %[[TABLE:.*]]: tensor<4x2xf32>):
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
// edges on one mesh axis, the latent on the other) neither masks nor
// communicates: each device gathers from its tiles as they are.
// CHECK-LABEL: module @negative_gather_pass_through_two_axes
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

// -----

// A gather whose rows and edges are held on the same mesh digit, with more
// bytes in the device's edges and their gathered rows than in its rows of the
// table: the table is all-gathered over the digit before the kernel, and each
// device gathers its own edges' rows from the whole table, with no mask, no
// reduction and the indices still sorted.
// CHECK-LABEL: module @gather_rows_and_edges_on_one_digit
// CHECK: %[[TABLE:.*]] = distributed.Collective %{{.*}} : tensor<4x4xf32> on %{{.*}} to tensor<8x4xf32> on %{{.*}} reduces ()
// CHECK: %[[WHOLE:.*]] = distributed.Await %[[TABLE]]
// CHECK: distributed.DistributedKernel (%[[WHOLE]] : tensor<8x4xf32>
// CHECK-NOT: stablehlo.select
// CHECK: "stablehlo.gather"{{.*}}indices_are_sorted = true{{.*}} : (tensor<8x4xf32>, tensor<6x1xi32>) -> tensor<6x4xf32>
// CHECK-NOT: distributed.Collective
module @gather_rows_and_edges_on_one_digit {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %rows = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %edges = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %g_table = stablehlo.constant dense<1.0> : tensor<8x4xf32>
  %table = distributed.CastGlobalToLocal %g_table axes (%rows : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<8x4xf32> -> tensor<4x4xf32>
  %g_ids = stablehlo.constant dense<3> : tensor<12x1xi32>
  %ids = distributed.CastGlobalToLocal %g_ids axes (%edges : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<12x1xi32> -> tensor<6x1xi32>
  %r = distributed.DistributedKernel (%table : tensor<4x4xf32>, %ids : tensor<6x1xi32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[1], []] : unreduced_axes = []>]>
    -> (tensor<6x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], []] : unreduced_axes = []>]>
    axes (%rows : !axis.factor_group<2>, %edges : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf32>, %arg1: tensor<12x1xi32>):
    %g = "stablehlo.gather"(%arg0, %arg1) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = true, slice_sizes = array<i64: 1, 4>}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[1], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], []] : unreduced_axes = []>]>} : (tensor<8x4xf32>, tensor<12x1xi32>) -> tensor<12x4xf32>
    distributed.DistributedYield (%g : tensor<12x4xf32>)
  } {distributed.slot_conflicts = []}
}

// -----

// The same gather with twice the rows and half the edges: the device's edges
// and their gathered rows are fewer bytes than its rows of the table, so the
// indices are all-gathered over the digit instead, each device gathers the
// rows it owns for every edge, masked, and a reduce-scatter sums the result
// and returns each device its own edges.
// CHECK-LABEL: module @gather_rows_and_edges_on_one_digit_index_side
// CHECK: %[[IDS:.*]] = distributed.Collective %{{.*}} : tensor<3x1xi32> on %{{.*}} to tensor<6x1xi32> on %{{.*}} reduces ()
// CHECK: %[[ALL_IDS:.*]] = distributed.Await %[[IDS]]
// CHECK: distributed.DistributedKernel (%[[ALL_IDS]] : tensor<6x1xi32>, %{{.*}} : tensor<8x4xf32>)
// CHECK: stablehlo.compare EQ
// CHECK: "stablehlo.gather"{{.*}} : (tensor<8x4xf32>, tensor<6x1xi32>) -> tensor<6x4xf32>
// CHECK: stablehlo.select
// CHECK: distributed.Collective %{{.*}} : tensor<6x4xf32> on %{{.*}} to tensor<3x4xf32> on %{{.*}} reduces (%{{.*}} : !axis.factor_group<2>)
module @gather_rows_and_edges_on_one_digit_index_side {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %rows = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %edges = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %g_table = stablehlo.constant dense<1.0> : tensor<16x4xf32>
  %table = distributed.CastGlobalToLocal %g_table axes (%rows : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<16x4xf32> -> tensor<8x4xf32>
  %g_ids = stablehlo.constant dense<3> : tensor<6x1xi32>
  %ids = distributed.CastGlobalToLocal %g_ids axes (%edges : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<6x1xi32> -> tensor<3x1xi32>
  %r = distributed.DistributedKernel (%table : tensor<8x4xf32>, %ids : tensor<3x1xi32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[1], []] : unreduced_axes = []>]>
    -> (tensor<3x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], []] : unreduced_axes = []>]>
    axes (%rows : !axis.factor_group<2>, %edges : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<16x4xf32>, %arg1: tensor<6x1xi32>):
    %g = "stablehlo.gather"(%arg0, %arg1) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = true, slice_sizes = array<i64: 1, 4>}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[1], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], []] : unreduced_axes = []>]>} : (tensor<16x4xf32>, tensor<6x1xi32>) -> tensor<6x4xf32>
    distributed.DistributedYield (%g : tensor<6x4xf32>)
  } {distributed.slot_conflicts = []}
}

// -----

// A gather whose rows are held on two mesh axes, the first of which also
// holds its edges: the table is all-gathered over the first axis, the gather
// masks the rows the device doesn't own on the second, and an all-reduce over
// the second sums the result.
// CHECK-LABEL: module @gather_rows_shared_and_masked
// CHECK: %[[TABLE:.*]] = distributed.Collective %{{.*}} : tensor<2x4xf32> on %{{.*}} to tensor<4x4xf32> on %{{.*}} reduces ()
// CHECK: %[[HALF:.*]] = distributed.Await %[[TABLE]]
// CHECK: distributed.DistributedKernel ({{.*}}%[[HALF]] : tensor<4x4xf32>)
// CHECK: stablehlo.compare EQ
// CHECK: "stablehlo.gather"{{.*}} : (tensor<4x4xf32>, tensor<3x1xi32>) -> tensor<3x4xf32>
// CHECK: stablehlo.select
// CHECK: distributed.Collective %{{.*}} : tensor<3x4xf32> on %{{.*}} to tensor<3x4xf32> on %{{.*}} reduces (%{{.*}} : !axis.factor_group<2>)
module @gather_rows_shared_and_masked {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
  %p:2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %fa = axis.factor %p#0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %fb = axis.factor %p#1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %rows = axis.product (%fa : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %fb : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %edges = axis.product (%fa : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %none = axis.product ()
  %g_table = stablehlo.constant dense<1.0> : tensor<8x4xf32>
  %table = distributed.CastGlobalToLocal %g_table axes (%rows : !axis.factor_group<4>, %none : !axis.factor_group<1>) : tensor<8x4xf32> -> tensor<2x4xf32>
  %g_ids = stablehlo.constant dense<3> : tensor<6x1xi32>
  %ids = distributed.CastGlobalToLocal %g_ids axes (%edges : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<6x1xi32> -> tensor<3x1xi32>
  %r = distributed.DistributedKernel (%table : tensor<2x4xf32>, %ids : tensor<3x1xi32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[1], []] : unreduced_axes = []>]>
    -> (tensor<3x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], []] : unreduced_axes = []>]>
    axes (%rows : !axis.factor_group<4>, %edges : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf32>, %arg1: tensor<6x1xi32>):
    %g = "stablehlo.gather"(%arg0, %arg1) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 4>}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[1], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], []] : unreduced_axes = []>]>} : (tensor<8x4xf32>, tensor<6x1xi32>) -> tensor<6x4xf32>
    distributed.DistributedYield (%g : tensor<6x4xf32>)
  } {distributed.slot_conflicts = []}
}

// -----

// A gather whose rows are held on two mesh axes, the first of which also
// holds its edges, with more rows than edges: the indices are all-gathered
// over the first axis, the gather masks the rows the device doesn't own on
// both, and one collective sums the result over both, reduce-scattering it
// over the first.
// CHECK-LABEL: module @gather_rows_shared_index_side_and_masked
// CHECK: %[[IDS:.*]] = distributed.Collective %{{.*}} : tensor<3x1xi32> on %{{.*}} to tensor<6x1xi32> on %{{.*}} reduces ()
// CHECK: distributed.DistributedKernel
// CHECK: stablehlo.and
// CHECK: "stablehlo.gather"{{.*}} : (tensor<8x4xf32>, tensor<6x1xi32>) -> tensor<6x4xf32>
// CHECK: stablehlo.select
// CHECK: distributed.Collective %{{.*}} : tensor<6x4xf32> on %{{.*}} to tensor<3x4xf32> on %{{.*}} reduces (%{{.*}} : !axis.factor_group<4>)
module @gather_rows_shared_index_side_and_masked {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
  %p:2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %fa = axis.factor %p#0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %fb = axis.factor %p#1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %rows = axis.product (%fa : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %fb : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %edges = axis.product (%fa : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %none = axis.product ()
  %g_table = stablehlo.constant dense<1.0> : tensor<32x4xf32>
  %table = distributed.CastGlobalToLocal %g_table axes (%rows : !axis.factor_group<4>, %none : !axis.factor_group<1>) : tensor<32x4xf32> -> tensor<8x4xf32>
  %g_ids = stablehlo.constant dense<3> : tensor<6x1xi32>
  %ids = distributed.CastGlobalToLocal %g_ids axes (%edges : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<6x1xi32> -> tensor<3x1xi32>
  %r = distributed.DistributedKernel (%table : tensor<8x4xf32>, %ids : tensor<3x1xi32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[1], []] : unreduced_axes = []>]>
    -> (tensor<3x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], []] : unreduced_axes = []>]>
    axes (%rows : !axis.factor_group<4>, %edges : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<32x4xf32>, %arg1: tensor<6x1xi32>):
    %g = "stablehlo.gather"(%arg0, %arg1) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 4>}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[1], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], []] : unreduced_axes = []>]>} : (tensor<32x4xf32>, tensor<6x1xi32>) -> tensor<6x4xf32>
    distributed.DistributedYield (%g : tensor<6x4xf32>)
  } {distributed.slot_conflicts = []}
}

// -----

// A scatter-add whose inserted table dimension (the rows) is held by the mesh
// axis, with i32 indices and updates replicated over it: the base case clamps
// each index to find its owner, and a device that doesn't own the row, or an
// index outside the table that the global scatter skips, gets the start 4,
// one past its tile, so its local scatter skips the update. The result is
// whole.
// CHECK-LABEL: module @scatter_inserted_held_i32
// CHECK: ^bb0(%[[TABLE:.*]]: tensor<4x4xf32>, %[[IDS:.*]]: tensor<6x1xi32>, %[[UPD:.*]]: tensor<6x4xf32>):
// CHECK: stablehlo.partition_id
// CHECK: %[[LAST:.*]] = stablehlo.constant dense<7> : tensor<i32>
// CHECK: %[[CLAMPED:.*]] = stablehlo.clamp %{{.*}}, %[[IDS]], %[[LAST]] : (tensor<i32>, tensor<6x1xi32>, tensor<i32>) -> tensor<6x1xi32>
// CHECK: %[[IN_RANGE:.*]] = stablehlo.compare EQ, %[[IDS]], %[[CLAMPED]]
// CHECK: %[[DEVICE:.*]] = stablehlo.divide %[[CLAMPED]], %{{.*}} : tensor<6x1xi32>
// CHECK: %[[MINE:.*]] = stablehlo.compare EQ, %[[DEVICE]], %{{.*}}
// CHECK: %[[ROW:.*]] = stablehlo.remainder %[[CLAMPED]], %{{.*}} : tensor<6x1xi32>
// CHECK: %[[OWNED:.*]] = stablehlo.and %[[IN_RANGE]], %[[MINE]]
// CHECK: %[[PAST:.*]] = stablehlo.constant dense<4> : tensor<6x1xi32>
// CHECK: %[[START:.*]] = stablehlo.select %[[OWNED]], %[[ROW]], %[[PAST]] : tensor<6x1xi1>, tensor<6x1xi32>
// CHECK: %[[S:.*]] = "stablehlo.scatter"(%[[TABLE]], %[[START]], %[[UPD]]) {{.*}}indices_are_sorted = false{{.*}}unique_indices = false
// CHECK: stablehlo.add
// CHECK: (tensor<4x4xf32>, tensor<6x1xi32>, tensor<6x4xf32>) -> tensor<4x4xf32>
// CHECK-NOT: stablehlo.all_reduce
// CHECK: distributed.DistributedYield (%[[S]] : tensor<4x4xf32>)
module @scatter_inserted_held_i32 {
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
  %upd = stablehlo.constant dense<2.0> : tensor<6x4xf32>
  %r = distributed.DistributedKernel (%table : tensor<4x4xf32>, %ids : tensor<6x1xi32>, %upd : tensor<6x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<4x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
    axes (%split : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf32>, %arg1: tensor<6x1xi32>, %arg2: tensor<6x4xf32>):
    %s = "stablehlo.scatter"(%arg0, %arg1, %arg2) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = true, unique_indices = true}> ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %sum = stablehlo.add %a, %b : tensor<f32>
      stablehlo.return %sum : tensor<f32>
    }) {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>} : (tensor<8x4xf32>, tensor<6x1xi32>, tensor<6x4xf32>) -> tensor<8x4xf32>
    distributed.DistributedYield (%s : tensor<8x4xf32>)
  }
}

// -----

// An overwrite scatter whose rows hold the digits of a 4-device mesh around a
// device-local digit (rows = 2 high x 2 local x 2 low x 4 remainder), with i64
// indices: the owner compares both held digits, and the start past a device's
// tile is its 8 rows.
// CHECK-LABEL: module @scatter_inserted_held_strided_overwrite
// CHECK: ^bb0(%[[TABLE:.*]]: tensor<8x4xf32>, %[[IDS:.*]]: tensor<6x1xi64>, %[[UPD:.*]]: tensor<6x4xf32>):
// CHECK: %[[CLAMPED:.*]] = stablehlo.clamp %{{.*}}, %[[IDS]], %{{.*}}
// CHECK: stablehlo.compare EQ, %[[IDS]], %[[CLAMPED]]
// CHECK: stablehlo.compare EQ
// CHECK: stablehlo.compare EQ
// CHECK: %[[ROW:.*]] = stablehlo.add
// CHECK: %[[PAST:.*]] = stablehlo.constant dense<8> : tensor<6x1xi64>
// CHECK: %[[START:.*]] = stablehlo.select %{{.*}}, %[[ROW]], %[[PAST]] : tensor<6x1xi1>, tensor<6x1xi64>
// CHECK: "stablehlo.scatter"(%[[TABLE]], %[[START]], %[[UPD]])
// CHECK-NEXT: ^bb0(%[[OLD:.*]]: tensor<f32>, %[[NEW:.*]]: tensor<f32>):
// CHECK-NEXT: stablehlo.return %[[NEW]] : tensor<f32>
module @scatter_inserted_held_strided_overwrite {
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
  %ids = stablehlo.constant dense<3> : tensor<6x1xi64>
  %upd = stablehlo.constant dense<2.0> : tensor<6x4xf32>
  %r = distributed.DistributedKernel (%table : tensor<4x4xf32>, %ids : tensor<6x1xi64>, %upd : tensor<6x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<4x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2], []] : unreduced_axes = []>]>
    axes (%slot_high : !axis.factor_group<2>, %slot_local : !axis.factor_group<2>, %slot_low : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<32x4xf32>, %arg1: tensor<6x1xi64>, %arg2: tensor<6x4xf32>):
    %s = "stablehlo.scatter"(%arg0, %arg1, %arg2) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = true}> ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      stablehlo.return %b : tensor<f32>
    }) {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2], []] : unreduced_axes = []>]>} : (tensor<32x4xf32>, tensor<6x1xi64>, tensor<6x4xf32>) -> tensor<32x4xf32>
    distributed.DistributedYield (%s : tensor<32x4xf32>)
  }
}

// -----

// An overwrite scatter over three inserted dimensions, the second and third
// held on different mesh axes, with unique indices built by padding a Z x 1
// column (the spelling Oceananigans' exports use): the owner conjoins both held
// positions' range and owner tests, and a row another device owns is sent past
// the tile.
// CHECK-LABEL: module @scatter_inserted_held_two_axes_padded_overwrite
// CHECK: ^bb0(%[[FIELD:.*]]: tensor<4x4x4xf32>, %[[COLUMN:.*]]: tensor<4x1xi64>, %[[UPD:.*]]: tensor<4xf32>):
// CHECK: %[[IDS:.*]] = stablehlo.pad %[[COLUMN]]
// CHECK: %[[A:.*]] = stablehlo.remainder
// CHECK: %[[B:.*]] = stablehlo.remainder
// CHECK: %[[Z:.*]] = stablehlo.slice %[[IDS]] [0:4, 0:1]
// CHECK: %[[Y:.*]] = stablehlo.slice %[[IDS]] [0:4, 1:2]
// CHECK: %[[X:.*]] = stablehlo.slice %[[IDS]] [0:4, 2:3]
// CHECK: %[[Y_CLAMPED:.*]] = stablehlo.clamp %{{.*}}, %[[Y]], %{{.*}}
// CHECK: %[[Y_IN:.*]] = stablehlo.compare EQ, %[[Y]], %[[Y_CLAMPED]]
// CHECK: %[[Y_BLOCK:.*]] = stablehlo.divide %[[Y_CLAMPED]]
// CHECK: %[[Y_DEVICE:.*]] = stablehlo.broadcast_in_dim %[[A]]
// CHECK: %[[Y_OWNER:.*]] = stablehlo.compare EQ, %[[Y_BLOCK]], %[[Y_DEVICE]]
// CHECK: %[[Y_LOCAL:.*]] = stablehlo.remainder %[[Y_CLAMPED]]
// CHECK: %[[Y_OWNED:.*]] = stablehlo.and %[[Y_IN]], %[[Y_OWNER]]
// CHECK: %[[X_CLAMPED:.*]] = stablehlo.clamp %{{.*}}, %[[X]], %{{.*}}
// CHECK: %[[X_IN:.*]] = stablehlo.compare EQ, %[[X]], %[[X_CLAMPED]]
// CHECK: %[[X_IN_TOO:.*]] = stablehlo.and %[[Y_OWNED]], %[[X_IN]]
// CHECK: %[[X_BLOCK:.*]] = stablehlo.divide %[[X_CLAMPED]]
// CHECK: %[[X_DEVICE:.*]] = stablehlo.broadcast_in_dim %[[B]]
// CHECK: %[[X_OWNER:.*]] = stablehlo.compare EQ, %[[X_BLOCK]], %[[X_DEVICE]]
// CHECK: %[[X_LOCAL:.*]] = stablehlo.remainder %[[X_CLAMPED]]
// CHECK: %[[OWNED:.*]] = stablehlo.and %[[X_IN_TOO]], %[[X_OWNER]]
// CHECK: %[[PAST:.*]] = stablehlo.constant dense<4> : tensor<4x1xi64>
// CHECK: %[[Y_START:.*]] = stablehlo.select %[[OWNED]], %[[Y_LOCAL]], %[[PAST]]
// CHECK: %[[STARTS:.*]] = stablehlo.concatenate %[[Z]], %[[Y_START]], %[[X_LOCAL]], dim = 1
// CHECK: "stablehlo.scatter"(%[[FIELD]], %[[STARTS]], %[[UPD]])
// CHECK-SAME: unique_indices = false
// CHECK-NEXT: ^bb0(%[[OLD:.*]]: tensor<f32>, %[[NEW:.*]]: tensor<f32>):
// CHECK-NEXT: stablehlo.return %[[NEW]] : tensor<f32>
module @scatter_inserted_held_two_axes_padded_overwrite {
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
  %g_field = stablehlo.constant dense<1.0> : tensor<4x8x8xf32>
  %field = distributed.CastGlobalToLocal %g_field axes (%none : !axis.factor_group<1>, %slot_a : !axis.factor_group<2>, %slot_b : !axis.factor_group<2>) : tensor<4x8x8xf32> -> tensor<4x4x4xf32>
  %column = stablehlo.constant dense<[[0], [1], [2], [3]]> : tensor<4x1xi64>
  %upd = stablehlo.constant dense<0.0> : tensor<4xf32>
  %r = distributed.DistributedKernel (%field : tensor<4x4x4xf32>, %column : tensor<4x1xi64>, %upd : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>
    -> (tensor<4x4x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0], [1]] : unreduced_axes = []>]>
    axes (%slot_a : !axis.factor_group<2>, %slot_b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<4x8x8xf32>, %arg1: tensor<4x1xi64>, %arg2: tensor<4xf32>):
    %zero = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>} dense<0> : tensor<i64>
    %ids = stablehlo.pad %arg1, %zero, low = [0, 0], high = [0, 2], interior = [0, 0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>} : (tensor<4x1xi64>, tensor<i64>) -> tensor<4x3xi64>
    %s = "stablehlo.scatter"(%arg0, %ids, %arg2) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0, 1, 2], scatter_dims_to_operand_dims = [0, 1, 2], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = true}> ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      stablehlo.return %b : tensor<f32>
    }) {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0], [1]] : unreduced_axes = []>]>} : (tensor<4x8x8xf32>, tensor<4x3xi64>, tensor<4xf32>) -> tensor<4x8x8xf32>
    distributed.DistributedYield (%s : tensor<4x8x8xf32>)
  }
}

// -----

// A scatter-add whose index batch dimension (the edges) is held by the mesh
// axis, in the form the search leaves it: the result lists the axis nowhere,
// so the scatter reduces over it. Each device scatters its edges into -0.0,
// an all-reduce after the kernel sums the devices' contributions, and the
// table is added in after it.
// CHECK-LABEL: module @scatter_add_edges_held
// CHECK: ^bb0(%[[IDS:.*]]: tensor<3x1xi32>, %[[UPD:.*]]: tensor<3x4xf32>):
// CHECK: %[[FILL:.*]] = stablehlo.constant dense<-0.000000e+00> : tensor<8x4xf32>
// CHECK: %[[S:.*]] = "stablehlo.scatter"(%[[FILL]], %[[IDS]], %[[UPD]])
// CHECK: stablehlo.add
// CHECK: (tensor<8x4xf32>, tensor<3x1xi32>, tensor<3x4xf32>) -> tensor<8x4xf32>
// CHECK: distributed.DistributedYield (%[[S]] : tensor<8x4xf32>)
// CHECK: %[[SUM:.*]] = distributed.Collective %{{.*}} : tensor<8x4xf32> on %{{.*}} to tensor<8x4xf32> on %{{.*}} reduces (%{{.*}} : !axis.factor_group<2>)
// CHECK: %[[EDGES:.*]] = distributed.Await %[[SUM]]
// CHECK: distributed.DistributedKernel (%{{.*}} : tensor<8x4xf32>, %[[EDGES]] : tensor<8x4xf32>)
// CHECK: stablehlo.add %{{.*}}, %{{.*}} : tensor<8x4xf32>
module @scatter_add_edges_held {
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
  %g_upd = stablehlo.constant dense<2.0> : tensor<6x4xf32>
  %upd = distributed.CastGlobalToLocal %g_upd axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<6x4xf32> -> tensor<3x4xf32>
  %r = distributed.DistributedKernel (%table : tensor<8x4xf32>, %ids : tensor<3x1xi32>, %upd : tensor<3x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
    -> (tensor<8x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes (%split : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf32>, %arg1: tensor<6x1xi32>, %arg2: tensor<6x4xf32>):
    %s = "stablehlo.scatter"(%arg0, %arg1, %arg2) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}> ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %sum = stablehlo.add %a, %b : tensor<f32>
      stablehlo.return %sum : tensor<f32>
    }) {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>} : (tensor<8x4xf32>, tensor<6x1xi32>, tensor<6x4xf32>) -> tensor<8x4xf32>
    distributed.DistributedYield (%s : tensor<8x4xf32>)
  }
}

// -----

// A scatter-max with its edges held on both mesh axes: each device scatters
// into -inf, the identity of max, one collective reduces over both axes, and
// the table is combined in with max.
// CHECK-LABEL: module @scatter_max_edges_held_two_axes
// CHECK: %[[FILL:.*]] = stablehlo.constant dense<0xFF800000> : tensor<8x4xf32>
// CHECK: "stablehlo.scatter"(%[[FILL]],
// CHECK: stablehlo.maximum
// CHECK: distributed.Collective %{{.*}} reduces (%{{.*}} : !axis.factor_group<4>)
// CHECK: stablehlo.maximum %{{.*}}, %{{.*}} : tensor<8x4xf32>
module @scatter_max_edges_held_two_axes {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
  %p:2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %fa = axis.factor %p#0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %fb = axis.factor %p#1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %slot_a = axis.product (%fa : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %slot_b = axis.product (%fb : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %both = axis.product (%fa : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %fb : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %table = stablehlo.constant dense<1.0> : tensor<8x4xf32>
  %g_ids = stablehlo.constant dense<3> : tensor<8x1xi32>
  %ids = distributed.CastGlobalToLocal %g_ids axes (%both : !axis.factor_group<4>, %none : !axis.factor_group<1>) : tensor<8x1xi32> -> tensor<2x1xi32>
  %g_upd = stablehlo.constant dense<2.0> : tensor<8x4xf32>
  %upd = distributed.CastGlobalToLocal %g_upd axes (%both : !axis.factor_group<4>, %none : !axis.factor_group<1>) : tensor<8x4xf32> -> tensor<2x4xf32>
  %r = distributed.DistributedKernel (%table : tensor<8x4xf32>, %ids : tensor<2x1xi32>, %upd : tensor<2x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0, 1], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0, 1], []] : unreduced_axes = []>]>
    -> (tensor<8x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes (%slot_a : !axis.factor_group<2>, %slot_b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf32>, %arg1: tensor<8x1xi32>, %arg2: tensor<8x4xf32>):
    %s = "stablehlo.scatter"(%arg0, %arg1, %arg2) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}> ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %m = stablehlo.maximum %a, %b : tensor<f32>
      stablehlo.return %m : tensor<f32>
    }) {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0, 1], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0, 1], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>} : (tensor<8x4xf32>, tensor<8x1xi32>, tensor<8x4xf32>) -> tensor<8x4xf32>
    distributed.DistributedYield (%s : tensor<8x4xf32>)
  }
}

// -----

// A scatter-add with its rows held on one mesh axis and its edges on the
// other: each device scatters the edges it holds into -0.0 at the rows it owns,
// an all-reduce over the edges' axis sums them, and the device's rows of the
// table are added in after it.
// CHECK-LABEL: module @scatter_add_rows_and_edges_held
// CHECK: ^bb0(%[[IDS:.*]]: tensor<3x1xi32>, %[[UPD:.*]]: tensor<3x4xf32>):
// CHECK: %[[ROWS_AXIS:.*]] = stablehlo.remainder %{{.*}} : tensor<i64>
// CHECK: stablehlo.convert %[[ROWS_AXIS]] : (tensor<i64>) -> tensor<i32>
// CHECK: %[[OWNED:.*]] = stablehlo.and
// CHECK: %[[PAST:.*]] = stablehlo.constant dense<4> : tensor<3x1xi32>
// CHECK: %[[START:.*]] = stablehlo.select %[[OWNED]], %{{.*}}, %[[PAST]]
// CHECK: %[[FILL:.*]] = stablehlo.constant dense<-0.000000e+00> : tensor<4x4xf32>
// CHECK: "stablehlo.scatter"(%[[FILL]], %[[START]], %[[UPD]])
// CHECK: distributed.Collective %{{.*}} : tensor<4x4xf32> on %{{.*}} to tensor<4x4xf32> on %{{.*}} reduces (%{{.*}} : !axis.factor_group<2>)
// CHECK: stablehlo.add %{{.*}}, %{{.*}} : tensor<4x4xf32>
module @scatter_add_rows_and_edges_held {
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
  %table = distributed.CastGlobalToLocal %g_table axes (%slot_a : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<8x4xf32> -> tensor<4x4xf32>
  %g_ids = stablehlo.constant dense<3> : tensor<6x1xi32>
  %ids = distributed.CastGlobalToLocal %g_ids axes (%slot_b : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<6x1xi32> -> tensor<3x1xi32>
  %g_upd = stablehlo.constant dense<2.0> : tensor<6x4xf32>
  %upd = distributed.CastGlobalToLocal %g_upd axes (%slot_b : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<6x4xf32> -> tensor<3x4xf32>
  %r = distributed.DistributedKernel (%table : tensor<4x4xf32>, %ids : tensor<3x1xi32>, %upd : tensor<3x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[1], []] : unreduced_axes = []>, <dim_partitioning_axes = [[1], []] : unreduced_axes = []>]>
    -> (tensor<4x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
    axes (%slot_a : !axis.factor_group<2>, %slot_b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf32>, %arg1: tensor<6x1xi32>, %arg2: tensor<6x4xf32>):
    %s = "stablehlo.scatter"(%arg0, %arg1, %arg2) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}> ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %sum = stablehlo.add %a, %b : tensor<f32>
      stablehlo.return %sum : tensor<f32>
    }) {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[1], []] : unreduced_axes = []>, <dim_partitioning_axes = [[1], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>} : (tensor<8x4xf32>, tensor<6x1xi32>, tensor<6x4xf32>) -> tensor<8x4xf32>
    distributed.DistributedYield (%s : tensor<8x4xf32>)
  }
}

// -----

// A scatter-add holding its rows and its edges on the same mesh digit, with
// more bytes in the device's edges and updates than in its rows of the table:
// each device scatters its own edges into -0.0 widened to every row, a
// reduce-scatter returns each device its rows of the sum, and the device's
// rows of the table are added in after it.
// CHECK-LABEL: module @scatter_add_rows_and_edges_one_digit
// CHECK: %[[FILL:.*]] = stablehlo.constant dense<-0.000000e+00> : tensor<8x4xf32>
// CHECK-NOT: stablehlo.select
// CHECK: "stablehlo.scatter"(%[[FILL]],
// CHECK: -> tensor<8x4xf32>
// CHECK: %[[SUM:.*]] = distributed.Collective %{{.*}} : tensor<8x4xf32> on %{{.*}} to tensor<4x4xf32> on %{{.*}} reduces (%{{.*}} : !axis.factor_group<2>)
// CHECK: %[[ROWS:.*]] = distributed.Await %[[SUM]]
// CHECK: distributed.DistributedKernel (%{{.*}} : tensor<4x4xf32>, %[[ROWS]] : tensor<4x4xf32>)
// CHECK: stablehlo.add %{{.*}}, %{{.*}} : tensor<4x4xf32>
module @scatter_add_rows_and_edges_one_digit {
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
  %g_ids = stablehlo.constant dense<3> : tensor<12x1xi32>
  %ids = distributed.CastGlobalToLocal %g_ids axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<12x1xi32> -> tensor<6x1xi32>
  %g_upd = stablehlo.constant dense<2.0> : tensor<12x4xf32>
  %upd = distributed.CastGlobalToLocal %g_upd axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<12x4xf32> -> tensor<6x4xf32>
  %r = distributed.DistributedKernel (%table : tensor<4x4xf32>, %ids : tensor<6x1xi32>, %upd : tensor<6x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
    -> (tensor<4x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
    axes (%split : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf32>, %arg1: tensor<12x1xi32>, %arg2: tensor<12x4xf32>):
    %s = "stablehlo.scatter"(%arg0, %arg1, %arg2) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}> ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %sum = stablehlo.add %a, %b : tensor<f32>
      stablehlo.return %sum : tensor<f32>
    }) {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>} : (tensor<8x4xf32>, tensor<12x1xi32>, tensor<12x4xf32>) -> tensor<8x4xf32>
    distributed.DistributedYield (%s : tensor<8x4xf32>)
  }
}

// -----

// The same scatter-add with twice the rows and half the edges: the device's
// edges and updates are fewer bytes than its rows of the table, so the
// indices and updates are all-gathered over the digit instead, and each
// device scatters the updates that land in its own rows, with no identity
// fill and no reduction.
// CHECK-LABEL: module @scatter_add_rows_and_edges_one_digit_index_side
// CHECK: distributed.Collective %{{.*}} : tensor<3x1xi32> on %{{.*}} to tensor<6x1xi32> on %{{.*}} reduces ()
// CHECK: distributed.Collective %{{.*}} : tensor<3x4xf32> on %{{.*}} to tensor<6x4xf32> on %{{.*}} reduces ()
// CHECK-NOT: dense<-0.000000e+00>
// CHECK: "stablehlo.scatter"
// CHECK: (tensor<8x4xf32>, tensor<6x1xi32>, tensor<6x4xf32>) -> tensor<8x4xf32>
// CHECK-NOT: distributed.Collective
module @scatter_add_rows_and_edges_one_digit_index_side {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %split = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %g_table = stablehlo.constant dense<1.0> : tensor<16x4xf32>
  %table = distributed.CastGlobalToLocal %g_table axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<16x4xf32> -> tensor<8x4xf32>
  %g_ids = stablehlo.constant dense<3> : tensor<6x1xi32>
  %ids = distributed.CastGlobalToLocal %g_ids axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<6x1xi32> -> tensor<3x1xi32>
  %g_upd = stablehlo.constant dense<2.0> : tensor<6x4xf32>
  %upd = distributed.CastGlobalToLocal %g_upd axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<6x4xf32> -> tensor<3x4xf32>
  %r = distributed.DistributedKernel (%table : tensor<8x4xf32>, %ids : tensor<3x1xi32>, %upd : tensor<3x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
    -> (tensor<8x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
    axes (%split : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<16x4xf32>, %arg1: tensor<6x1xi32>, %arg2: tensor<6x4xf32>):
    %s = "stablehlo.scatter"(%arg0, %arg1, %arg2) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}> ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %sum = stablehlo.add %a, %b : tensor<f32>
      stablehlo.return %sum : tensor<f32>
    }) {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>} : (tensor<16x4xf32>, tensor<6x1xi32>, tensor<6x4xf32>) -> tensor<16x4xf32>
    distributed.DistributedYield (%s : tensor<16x4xf32>)
  }
}

// -----

// A scatter-add whose rows are held on the first mesh axis and its edges on
// both, with more rows than edges: the indices and updates are all-gathered
// over the first axis, where each device then scatters only into its own
// rows, while the second, holding the edges alone, still takes the identity
// fill, an all-reduce over it and the table added in after.
// CHECK-LABEL: module @scatter_add_index_side_and_edges_held
// CHECK: distributed.Collective %{{.*}} : tensor<2x1xi32> on %{{.*}} to tensor<4x1xi32> on %{{.*}} reduces ()
// CHECK: distributed.Collective %{{.*}} : tensor<2x4xf32> on %{{.*}} to tensor<4x4xf32> on %{{.*}} reduces ()
// CHECK: %[[FILL:.*]] = stablehlo.constant dense<-0.000000e+00> : tensor<16x4xf32>
// CHECK: "stablehlo.scatter"(%[[FILL]],
// CHECK: distributed.Collective %{{.*}} : tensor<16x4xf32> on %{{.*}} to tensor<16x4xf32> on %{{.*}} reduces (%{{.*}} : !axis.factor_group<2>)
// CHECK: stablehlo.add %{{.*}}, %{{.*}} : tensor<16x4xf32>
module @scatter_add_index_side_and_edges_held {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
  %p:2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %fa = axis.factor %p#0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %fb = axis.factor %p#1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %rows = axis.product (%fa : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %edges = axis.product (%fa : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %fb : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %g_table = stablehlo.constant dense<1.0> : tensor<32x4xf32>
  %table = distributed.CastGlobalToLocal %g_table axes (%rows : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<32x4xf32> -> tensor<16x4xf32>
  %g_ids = stablehlo.constant dense<3> : tensor<8x1xi32>
  %ids = distributed.CastGlobalToLocal %g_ids axes (%edges : !axis.factor_group<4>, %none : !axis.factor_group<1>) : tensor<8x1xi32> -> tensor<2x1xi32>
  %g_upd = stablehlo.constant dense<2.0> : tensor<8x4xf32>
  %upd = distributed.CastGlobalToLocal %g_upd axes (%edges : !axis.factor_group<4>, %none : !axis.factor_group<1>) : tensor<8x4xf32> -> tensor<2x4xf32>
  %r = distributed.DistributedKernel (%table : tensor<16x4xf32>, %ids : tensor<2x1xi32>, %upd : tensor<2x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[1], []] : unreduced_axes = []>, <dim_partitioning_axes = [[1], []] : unreduced_axes = []>]>
    -> (tensor<16x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
    axes (%rows : !axis.factor_group<2>, %edges : !axis.factor_group<4>) {
  ^bb0(%arg0: tensor<32x4xf32>, %arg1: tensor<8x1xi32>, %arg2: tensor<8x4xf32>):
    %s = "stablehlo.scatter"(%arg0, %arg1, %arg2) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}> ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %sum = stablehlo.add %a, %b : tensor<f32>
      stablehlo.return %sum : tensor<f32>
    }) {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[1], []] : unreduced_axes = []>, <dim_partitioning_axes = [[1], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>} : (tensor<32x4xf32>, tensor<8x1xi32>, tensor<8x4xf32>) -> tensor<32x4xf32>
    distributed.DistributedYield (%s : tensor<32x4xf32>)
  } {distributed.slot_conflicts = []}
}

// -----

// A scatter-add with its latent dimension held on one mesh axis and its edges
// on the other: the all-reduce is over the edges' axis alone, since every
// device along the latent's axis holds its own columns of the table.
// CHECK-LABEL: module @scatter_add_edges_and_latent_held
// CHECK: %[[FILL:.*]] = stablehlo.constant dense<-0.000000e+00> : tensor<8x2xf32>
// CHECK: "stablehlo.scatter"(%[[FILL]],
// CHECK: distributed.Collective %{{.*}} : tensor<8x2xf32> on %{{.*}} to tensor<8x2xf32> on %{{.*}} reduces (%{{.*}} : !axis.factor_group<2>)
// CHECK: stablehlo.add %{{.*}}, %{{.*}} : tensor<8x2xf32>
module @scatter_add_edges_and_latent_held {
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
  %table = distributed.CastGlobalToLocal %g_table axes (%none : !axis.factor_group<1>, %slot_a : !axis.factor_group<2>) : tensor<8x4xf32> -> tensor<8x2xf32>
  %g_ids = stablehlo.constant dense<3> : tensor<6x1xi32>
  %ids = distributed.CastGlobalToLocal %g_ids axes (%slot_b : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<6x1xi32> -> tensor<3x1xi32>
  %g_upd = stablehlo.constant dense<2.0> : tensor<6x4xf32>
  %upd = distributed.CastGlobalToLocal %g_upd axes (%slot_b : !axis.factor_group<2>, %slot_a : !axis.factor_group<2>) : tensor<6x4xf32> -> tensor<3x2xf32>
  %r = distributed.DistributedKernel (%table : tensor<8x2xf32>, %ids : tensor<3x1xi32>, %upd : tensor<3x2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = []>, <dim_partitioning_axes = [[1], []] : unreduced_axes = []>, <dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>]>
    -> (tensor<8x2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = []>]>
    axes (%slot_a : !axis.factor_group<2>, %slot_b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf32>, %arg1: tensor<6x1xi32>, %arg2: tensor<6x4xf32>):
    %s = "stablehlo.scatter"(%arg0, %arg1, %arg2) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}> ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %sum = stablehlo.add %a, %b : tensor<f32>
      stablehlo.return %sum : tensor<f32>
    }) {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = []>, <dim_partitioning_axes = [[1], []] : unreduced_axes = []>, <dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = []>]>} : (tensor<8x4xf32>, tensor<6x1xi32>, tensor<6x4xf32>) -> tensor<8x4xf32>
    distributed.DistributedYield (%s : tensor<8x4xf32>)
  }
}

// -----

// A scatter-max over f8E4M3FN, which has NaN but no infinities, with its
// edges held: the identity it scatters into is the most negative finite value, -448, not -inf.
// CHECK-LABEL: module @scatter_max_edges_held_f8E4M3FN
// CHECK: %[[FILL:.*]] = stablehlo.constant dense<-4.480000e+02> : tensor<8x4xf8E4M3FN>
// CHECK: "stablehlo.scatter"(%[[FILL]],
// CHECK: distributed.Collective {{.*}} reduces (%{{.*}} : !axis.factor_group<2>)
// CHECK: stablehlo.maximum %{{.*}}, %{{.*}} : tensor<8x4xf8E4M3FN>
module @scatter_max_edges_held_f8E4M3FN {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %split = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %table = stablehlo.constant dense<1.0> : tensor<8x4xf8E4M3FN>
  %g_ids = stablehlo.constant dense<3> : tensor<6x1xi32>
  %ids = distributed.CastGlobalToLocal %g_ids axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<6x1xi32> -> tensor<3x1xi32>
  %g_upd = stablehlo.constant dense<2.0> : tensor<6x4xf8E4M3FN>
  %upd = distributed.CastGlobalToLocal %g_upd axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<6x4xf8E4M3FN> -> tensor<3x4xf8E4M3FN>
  %r = distributed.DistributedKernel (%table : tensor<8x4xf8E4M3FN>, %ids : tensor<3x1xi32>, %upd : tensor<3x4xf8E4M3FN>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
    -> (tensor<8x4xf8E4M3FN>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes (%split : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf8E4M3FN>, %arg1: tensor<6x1xi32>, %arg2: tensor<6x4xf8E4M3FN>):
    %s = "stablehlo.scatter"(%arg0, %arg1, %arg2) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}> ({
    ^bb0(%a: tensor<f8E4M3FN>, %b: tensor<f8E4M3FN>):
      %combined = stablehlo.maximum %a, %b : tensor<f8E4M3FN>
      stablehlo.return %combined : tensor<f8E4M3FN>
    }) {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>} : (tensor<8x4xf8E4M3FN>, tensor<6x1xi32>, tensor<6x4xf8E4M3FN>) -> tensor<8x4xf8E4M3FN>
    distributed.DistributedYield (%s : tensor<8x4xf8E4M3FN>)
  }
}

// -----

// A scatter-max over f8E8M0FNU, which is unsigned and has no zero, with its
// edges held: the identity it scatters into is its least value, 2^-127.
// CHECK-LABEL: module @scatter_max_edges_held_f8E8M0FNU
// CHECK: %[[FILL:.*]] = stablehlo.constant dense<5.877470e-39> : tensor<8x4xf8E8M0FNU>
// CHECK: "stablehlo.scatter"(%[[FILL]],
// CHECK: distributed.Collective {{.*}} reduces (%{{.*}} : !axis.factor_group<2>)
// CHECK: stablehlo.maximum %{{.*}}, %{{.*}} : tensor<8x4xf8E8M0FNU>
module @scatter_max_edges_held_f8E8M0FNU {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %split = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %table = stablehlo.constant dense<1.0> : tensor<8x4xf8E8M0FNU>
  %g_ids = stablehlo.constant dense<3> : tensor<6x1xi32>
  %ids = distributed.CastGlobalToLocal %g_ids axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<6x1xi32> -> tensor<3x1xi32>
  %g_upd = stablehlo.constant dense<2.0> : tensor<6x4xf8E8M0FNU>
  %upd = distributed.CastGlobalToLocal %g_upd axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<6x4xf8E8M0FNU> -> tensor<3x4xf8E8M0FNU>
  %r = distributed.DistributedKernel (%table : tensor<8x4xf8E8M0FNU>, %ids : tensor<3x1xi32>, %upd : tensor<3x4xf8E8M0FNU>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
    -> (tensor<8x4xf8E8M0FNU>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes (%split : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf8E8M0FNU>, %arg1: tensor<6x1xi32>, %arg2: tensor<6x4xf8E8M0FNU>):
    %s = "stablehlo.scatter"(%arg0, %arg1, %arg2) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}> ({
    ^bb0(%a: tensor<f8E8M0FNU>, %b: tensor<f8E8M0FNU>):
      %combined = stablehlo.maximum %a, %b : tensor<f8E8M0FNU>
      stablehlo.return %combined : tensor<f8E8M0FNU>
    }) {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>} : (tensor<8x4xf8E8M0FNU>, tensor<6x1xi32>, tensor<6x4xf8E8M0FNU>) -> tensor<8x4xf8E8M0FNU>
    distributed.DistributedYield (%s : tensor<8x4xf8E8M0FNU>)
  }
}

// -----

// A scatter-max over f8E5M3FNU, which is unsigned but has a zero, with its
// edges held: the identity it scatters into is its least value, zero.
// CHECK-LABEL: module @scatter_max_edges_held_f8E5M3FNU
// CHECK: %[[FILL:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<8x4xf8E5M3FNU>
// CHECK: "stablehlo.scatter"(%[[FILL]],
// CHECK: distributed.Collective {{.*}} reduces (%{{.*}} : !axis.factor_group<2>)
// CHECK: stablehlo.maximum %{{.*}}, %{{.*}} : tensor<8x4xf8E5M3FNU>
module @scatter_max_edges_held_f8E5M3FNU {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %split = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %table = stablehlo.constant dense<1.0> : tensor<8x4xf8E5M3FNU>
  %g_ids = stablehlo.constant dense<3> : tensor<6x1xi32>
  %ids = distributed.CastGlobalToLocal %g_ids axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<6x1xi32> -> tensor<3x1xi32>
  %g_upd = stablehlo.constant dense<2.0> : tensor<6x4xf8E5M3FNU>
  %upd = distributed.CastGlobalToLocal %g_upd axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<6x4xf8E5M3FNU> -> tensor<3x4xf8E5M3FNU>
  %r = distributed.DistributedKernel (%table : tensor<8x4xf8E5M3FNU>, %ids : tensor<3x1xi32>, %upd : tensor<3x4xf8E5M3FNU>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
    -> (tensor<8x4xf8E5M3FNU>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes (%split : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf8E5M3FNU>, %arg1: tensor<6x1xi32>, %arg2: tensor<6x4xf8E5M3FNU>):
    %s = "stablehlo.scatter"(%arg0, %arg1, %arg2) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}> ({
    ^bb0(%a: tensor<f8E5M3FNU>, %b: tensor<f8E5M3FNU>):
      %combined = stablehlo.maximum %a, %b : tensor<f8E5M3FNU>
      stablehlo.return %combined : tensor<f8E5M3FNU>
    }) {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>} : (tensor<8x4xf8E5M3FNU>, tensor<6x1xi32>, tensor<6x4xf8E5M3FNU>) -> tensor<8x4xf8E5M3FNU>
    distributed.DistributedYield (%s : tensor<8x4xf8E5M3FNU>)
  }
}

// -----

// A scatter-max over f4E2M1FN, which has neither NaN nor infinities, with its
// edges held: the identity it scatters into is the most negative finite value, -6.
// CHECK-LABEL: module @scatter_max_edges_held_f4E2M1FN
// CHECK: %[[FILL:.*]] = stablehlo.constant dense<-6.000000e+00> : tensor<8x4xf4E2M1FN>
// CHECK: "stablehlo.scatter"(%[[FILL]],
// CHECK: distributed.Collective {{.*}} reduces (%{{.*}} : !axis.factor_group<2>)
// CHECK: stablehlo.maximum %{{.*}}, %{{.*}} : tensor<8x4xf4E2M1FN>
module @scatter_max_edges_held_f4E2M1FN {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %split = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %table = stablehlo.constant dense<1.0> : tensor<8x4xf4E2M1FN>
  %g_ids = stablehlo.constant dense<3> : tensor<6x1xi32>
  %ids = distributed.CastGlobalToLocal %g_ids axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<6x1xi32> -> tensor<3x1xi32>
  %g_upd = stablehlo.constant dense<2.0> : tensor<6x4xf4E2M1FN>
  %upd = distributed.CastGlobalToLocal %g_upd axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<6x4xf4E2M1FN> -> tensor<3x4xf4E2M1FN>
  %r = distributed.DistributedKernel (%table : tensor<8x4xf4E2M1FN>, %ids : tensor<3x1xi32>, %upd : tensor<3x4xf4E2M1FN>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
    -> (tensor<8x4xf4E2M1FN>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes (%split : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf4E2M1FN>, %arg1: tensor<6x1xi32>, %arg2: tensor<6x4xf4E2M1FN>):
    %s = "stablehlo.scatter"(%arg0, %arg1, %arg2) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}> ({
    ^bb0(%a: tensor<f4E2M1FN>, %b: tensor<f4E2M1FN>):
      %combined = stablehlo.maximum %a, %b : tensor<f4E2M1FN>
      stablehlo.return %combined : tensor<f4E2M1FN>
    }) {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>} : (tensor<8x4xf4E2M1FN>, tensor<6x1xi32>, tensor<6x4xf4E2M1FN>) -> tensor<8x4xf4E2M1FN>
    distributed.DistributedYield (%s : tensor<8x4xf4E2M1FN>)
  }
}

// -----

// A scatter-min over ui32 with its edges held: the identity it scatters into is the largest
// unsigned value.
// CHECK-LABEL: module @scatter_min_edges_held_ui32
// CHECK: %[[FILL:.*]] = stablehlo.constant dense<4294967295> : tensor<8x4xui32>
// CHECK: "stablehlo.scatter"(%[[FILL]],
// CHECK: distributed.Collective {{.*}} reduces (%{{.*}} : !axis.factor_group<2>)
// CHECK: stablehlo.minimum %{{.*}}, %{{.*}} : tensor<8x4xui32>
module @scatter_min_edges_held_ui32 {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %split = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %table = stablehlo.constant dense<1> : tensor<8x4xui32>
  %g_ids = stablehlo.constant dense<3> : tensor<6x1xi32>
  %ids = distributed.CastGlobalToLocal %g_ids axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<6x1xi32> -> tensor<3x1xi32>
  %g_upd = stablehlo.constant dense<2> : tensor<6x4xui32>
  %upd = distributed.CastGlobalToLocal %g_upd axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<6x4xui32> -> tensor<3x4xui32>
  %r = distributed.DistributedKernel (%table : tensor<8x4xui32>, %ids : tensor<3x1xi32>, %upd : tensor<3x4xui32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
    -> (tensor<8x4xui32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes (%split : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xui32>, %arg1: tensor<6x1xi32>, %arg2: tensor<6x4xui32>):
    %s = "stablehlo.scatter"(%arg0, %arg1, %arg2) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}> ({
    ^bb0(%a: tensor<ui32>, %b: tensor<ui32>):
      %combined = stablehlo.minimum %a, %b : tensor<ui32>
      stablehlo.return %combined : tensor<ui32>
    }) {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>} : (tensor<8x4xui32>, tensor<6x1xi32>, tensor<6x4xui32>) -> tensor<8x4xui32>
    distributed.DistributedYield (%s : tensor<8x4xui32>)
  }
}

// -----

// A scatter-max over signless i32, which StableHLO orders as signed, with its
// edges held: the identity it scatters into is the most negative signed value.
// CHECK-LABEL: module @scatter_max_edges_held_i32
// CHECK: %[[FILL:.*]] = stablehlo.constant dense<-2147483648> : tensor<8x4xi32>
// CHECK: "stablehlo.scatter"(%[[FILL]],
// CHECK: distributed.Collective {{.*}} reduces (%{{.*}} : !axis.factor_group<2>)
// CHECK: stablehlo.maximum %{{.*}}, %{{.*}} : tensor<8x4xi32>
module @scatter_max_edges_held_i32 {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %split = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %table = stablehlo.constant dense<1> : tensor<8x4xi32>
  %g_ids = stablehlo.constant dense<3> : tensor<6x1xi32>
  %ids = distributed.CastGlobalToLocal %g_ids axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<6x1xi32> -> tensor<3x1xi32>
  %g_upd = stablehlo.constant dense<2> : tensor<6x4xi32>
  %upd = distributed.CastGlobalToLocal %g_upd axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<6x4xi32> -> tensor<3x4xi32>
  %r = distributed.DistributedKernel (%table : tensor<8x4xi32>, %ids : tensor<3x1xi32>, %upd : tensor<3x4xi32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
    -> (tensor<8x4xi32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes (%split : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xi32>, %arg1: tensor<6x1xi32>, %arg2: tensor<6x4xi32>):
    %s = "stablehlo.scatter"(%arg0, %arg1, %arg2) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}> ({
    ^bb0(%a: tensor<i32>, %b: tensor<i32>):
      %combined = stablehlo.maximum %a, %b : tensor<i32>
      stablehlo.return %combined : tensor<i32>
    }) {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>} : (tensor<8x4xi32>, tensor<6x1xi32>, tensor<6x4xi32>) -> tensor<8x4xi32>
    distributed.DistributedYield (%s : tensor<8x4xi32>)
  }
}

