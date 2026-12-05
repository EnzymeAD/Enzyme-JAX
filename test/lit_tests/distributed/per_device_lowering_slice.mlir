// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-per-device-lowering %s | FileCheck %s

// distributed-per-device-lowering lowers a slice that reduces over the mesh
// digits holding a narrow sliced dimension through its base case: each device
// slices its own tile, keeps what it owns and selects the additive identity
// elsewhere, leaving a partial result for the edge to sum.

// A one-row slice of rows held on the mesh axis, beside a narrow column slice
// that stays unheld: the window lies in device 1's block, so each device
// slices its tile at the window's offset in the block, keeps it where its
// coordinate is 1 (a scalar mask) and selects -0.0 elsewhere.
// CHECK-LABEL: module @held_slice_one_block
// CHECK: ^bb0(%[[TILE:.*]]: tensor<4x4xf32>):
// CHECK: %[[COORDINATE:.*]] = stablehlo.remainder
// CHECK: %[[OWNER:.*]] = stablehlo.constant dense<1> : tensor<i64>
// CHECK: %[[OWNED:.*]] = stablehlo.compare EQ, %[[COORDINATE]], %[[OWNER]] : (tensor<i64>, tensor<i64>) -> tensor<i1>
// CHECK: %[[SLICED:.*]] = stablehlo.slice %[[TILE]] [1:2, 1:3] : (tensor<4x4xf32>) -> tensor<1x2xf32>
// CHECK: %[[FILL:.*]] = stablehlo.constant dense<-0.000000e+00> : tensor<1x2xf32>
// CHECK: %[[R:.*]] = stablehlo.select %[[OWNED]], %[[SLICED]], %[[FILL]] : tensor<i1>, tensor<1x2xf32>
// CHECK: distributed.DistributedYield (%[[R]] : tensor<1x2xf32>)
module @held_slice_one_block {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %split = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %g_x = stablehlo.constant dense<1.0> : tensor<8x4xf32>
  %x = distributed.CastGlobalToLocal %g_x axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<8x4xf32> -> tensor<4x4xf32>
  %r = distributed.DistributedKernel (%x : tensor<4x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
    -> (tensor<1x2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes (%split : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf32>):
    %s = stablehlo.slice %arg0 [5:6, 1:3] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>} : (tensor<8x4xf32>) -> tensor<1x2xf32>
    distributed.DistributedYield (%s : tensor<1x2xf32>)
  }
}

// -----

// Rows held on both mesh axes: row 9 lies in block 2, owned by the device at
// coordinate 1 on the major axis and 0 on the minor one.
// CHECK-LABEL: module @held_slice_two_digits
// CHECK: ^bb0(%[[TILE:.*]]: tensor<4x4xf32>):
// CHECK: %[[MAJOR:.*]] = stablehlo.remainder
// CHECK: %[[MINOR:.*]] = stablehlo.remainder
// CHECK: %[[ONE:.*]] = stablehlo.constant dense<1> : tensor<i64>
// CHECK: %[[ON_MAJOR:.*]] = stablehlo.compare EQ, %[[MAJOR]], %[[ONE]]
// CHECK: %[[ZERO:.*]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK: %[[ON_MINOR:.*]] = stablehlo.compare EQ, %[[MINOR]], %[[ZERO]]
// CHECK: %[[OWNED:.*]] = stablehlo.and %[[ON_MAJOR]], %[[ON_MINOR]] : tensor<i1>
// CHECK: %[[SLICED:.*]] = stablehlo.slice %[[TILE]] [1:2, 0:4]
// CHECK: stablehlo.select %[[OWNED]], %[[SLICED]], %{{.*}} : tensor<i1>, tensor<1x4xf32>
module @held_slice_two_digits {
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
  %g_x = stablehlo.constant dense<1.0> : tensor<16x4xf32>
  %x = distributed.CastGlobalToLocal %g_x axes (%both : !axis.factor_group<4>, %none : !axis.factor_group<1>) : tensor<16x4xf32> -> tensor<4x4xf32>
  %r = distributed.DistributedKernel (%x : tensor<4x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], []] : unreduced_axes = []>]>
    -> (tensor<1x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes (%slot_a : !axis.factor_group<2>, %slot_b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<16x4xf32>):
    %s = stablehlo.slice %arg0 [9:10, 0:4] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>} : (tensor<16x4xf32>) -> tensor<1x4xf32>
    distributed.DistributedYield (%s : tensor<1x4xf32>)
  }
}

// -----

// Both dimensions held and sliced to one element: the device owns the
// element where its coordinate matches on both axes.
// CHECK-LABEL: module @held_slice_column
// CHECK: ^bb0(%[[TILE:.*]]: tensor<4x4xf32>):
// CHECK: %[[ROWS_AXIS:.*]] = stablehlo.remainder
// CHECK: %[[COLUMNS_AXIS:.*]] = stablehlo.remainder
// CHECK: %[[ZERO:.*]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK: %[[ON_ROWS:.*]] = stablehlo.compare EQ, %[[ROWS_AXIS]], %[[ZERO]]
// CHECK: %[[ONE:.*]] = stablehlo.constant dense<1> : tensor<i64>
// CHECK: %[[ON_COLUMNS:.*]] = stablehlo.compare EQ, %[[COLUMNS_AXIS]], %[[ONE]]
// CHECK: %[[OWNED:.*]] = stablehlo.and %[[ON_ROWS]], %[[ON_COLUMNS]] : tensor<i1>
// CHECK: %[[SLICED:.*]] = stablehlo.slice %[[TILE]] [2:3, 1:2]
// CHECK: stablehlo.select %[[OWNED]], %[[SLICED]], %{{.*}} : tensor<i1>, tensor<1x1xf32>
module @held_slice_column {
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
  %g_x = stablehlo.constant dense<1.0> : tensor<8x8xf32>
  %x = distributed.CastGlobalToLocal %g_x axes (%slot_a : !axis.factor_group<2>, %slot_b : !axis.factor_group<2>) : tensor<8x8xf32> -> tensor<4x4xf32>
  %r = distributed.DistributedKernel (%x : tensor<4x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes (%slot_a : !axis.factor_group<2>, %slot_b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x8xf32>):
    %s = stablehlo.slice %arg0 [2:3, 5:6] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>} : (tensor<8x8xf32>) -> tensor<1x1xf32>
    distributed.DistributedYield (%s : tensor<1x1xf32>)
  }
}

// -----

// A window across the boundary of two blocks takes the general form: its
// positions are split into owner and local row, the device takes those rows
// from its tile and keeps the ones it owns.
// CHECK-LABEL: module @held_slice_spans_blocks
// CHECK: ^bb0(%[[TILE:.*]]: tensor<4x4xf32>):
// CHECK-NOT: stablehlo.slice
// CHECK: %[[IOTA:.*]] = stablehlo.iota dim = 0 : tensor<2xi64>
// CHECK: %[[START:.*]] = stablehlo.constant dense<3> : tensor<2xi64>
// CHECK: %[[ROWS:.*]] = stablehlo.add %[[IOTA]], %[[START]] : tensor<2xi64>
// CHECK: %[[OWNED:.*]] = stablehlo.compare EQ, %{{.*}} -> tensor<2xi1>
// CHECK: %[[LOCAL:.*]] = stablehlo.remainder %[[ROWS]], %{{.*}} : tensor<2xi64>
// CHECK: %[[TAKEN:.*]] = "stablehlo.gather"(%[[TILE]], %[[LOCAL]]) {{.*}}collapsed_slice_dims = [0], start_index_map = [0]{{.*}} : (tensor<4x4xf32>, tensor<2xi64>) -> tensor<2x4xf32>
// CHECK: %[[MASK:.*]] = stablehlo.broadcast_in_dim %[[OWNED]], dims = [0] : (tensor<2xi1>) -> tensor<2x4xi1>
// CHECK: %[[FILL:.*]] = stablehlo.constant dense<-0.000000e+00> : tensor<2x4xf32>
// CHECK: stablehlo.select %[[MASK]], %[[TAKEN]], %[[FILL]] : tensor<2x4xi1>, tensor<2x4xf32>
module @held_slice_spans_blocks {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %split = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %g_x = stablehlo.constant dense<1.0> : tensor<8x4xf32>
  %x = distributed.CastGlobalToLocal %g_x axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<8x4xf32> -> tensor<4x4xf32>
  %r = distributed.DistributedKernel (%x : tensor<4x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
    -> (tensor<2x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes (%split : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf32>):
    %s = stablehlo.slice %arg0 [3:5, 0:4] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>} : (tensor<8x4xf32>) -> tensor<2x4xf32>
    distributed.DistributedYield (%s : tensor<2x4xf32>)
  }
}

// -----

// Rows whose held digit is minor to a device-local one (rows = 4 local x 2
// held), so each tile is every other row: row 4 is owned by the device at
// coordinate 0 and is its local row 2, read in the general form.
// CHECK-LABEL: module @held_slice_strided_layout
// CHECK: ^bb0(%[[TILE:.*]]: tensor<4x4xf32>):
// CHECK: %[[IOTA:.*]] = stablehlo.iota dim = 0 : tensor<1xi64>
// CHECK: %[[ROWS:.*]] = stablehlo.add %[[IOTA]], %{{.*}} : tensor<1xi64>
// CHECK: %[[LOCAL:.*]] = stablehlo.divide %[[ROWS]], %{{.*}} : tensor<1xi64>
// CHECK: %[[HELD:.*]] = stablehlo.remainder %[[ROWS]], %{{.*}} : tensor<1xi64>
// CHECK: %[[OWNED:.*]] = stablehlo.compare EQ, %[[HELD]], %{{.*}} -> tensor<1xi1>
// CHECK: %[[TAKEN:.*]] = "stablehlo.gather"(%[[TILE]], %[[LOCAL]])
// CHECK: %[[MASK:.*]] = stablehlo.broadcast_in_dim %[[OWNED]], dims = [0] : (tensor<1xi1>) -> tensor<1x4xi1>
// CHECK: stablehlo.select %[[MASK]], %[[TAKEN]], %{{.*}} : tensor<1x4xi1>, tensor<1x4xf32>
module @held_slice_strided_layout {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %local_axis = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
  %f4 = axis.factor %local_axis : !distributed.device_local_axis<4> <4, 1>
  %slot_local = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %split = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %rows = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %g_x = stablehlo.constant dense<1.0> : tensor<8x4xf32>
  %x = distributed.CastGlobalToLocal %g_x axes (%rows : !axis.factor_group<8>, %none : !axis.factor_group<1>) : tensor<8x4xf32> -> tensor<1x4xf32>
  %r = distributed.DistributedKernel (%x : tensor<1x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], []] : unreduced_axes = []>]>
    -> (tensor<1x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes (%slot_local : !axis.factor_group<4>, %split : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf32>):
    %s = stablehlo.slice %arg0 [4:5, 0:4] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>} : (tensor<8x4xf32>) -> tensor<1x4xf32>
    distributed.DistributedYield (%s : tensor<1x4xf32>)
  }
}

// -----

// A strided window takes the general form even inside one block.
// CHECK-LABEL: module @held_slice_stride_two
// CHECK: ^bb0(%[[TILE:.*]]: tensor<4x4xf32>):
// CHECK: %[[IOTA:.*]] = stablehlo.iota dim = 0 : tensor<2xi64>
// CHECK: %[[STRIDE:.*]] = stablehlo.constant dense<2> : tensor<2xi64>
// CHECK: %[[ROWS:.*]] = stablehlo.multiply %[[IOTA]], %[[STRIDE]] : tensor<2xi64>
// CHECK-NOT: stablehlo.add
// CHECK: %[[LOCAL:.*]] = stablehlo.remainder %[[ROWS]], %{{.*}} : tensor<2xi64>
// CHECK: %[[TAKEN:.*]] = "stablehlo.gather"(%[[TILE]], %[[LOCAL]])
// CHECK: stablehlo.select %{{.*}}, %[[TAKEN]], %{{.*}} : tensor<2x4xi1>, tensor<2x4xf32>
module @held_slice_stride_two {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %split = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %g_x = stablehlo.constant dense<1.0> : tensor<8x4xf32>
  %x = distributed.CastGlobalToLocal %g_x axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<8x4xf32> -> tensor<4x4xf32>
  %r = distributed.DistributedKernel (%x : tensor<4x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
    -> (tensor<2x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes (%split : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf32>):
    %s = stablehlo.slice %arg0 [0:4:2, 0:4] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>} : (tensor<8x4xf32>) -> tensor<2x4xf32>
    distributed.DistributedYield (%s : tensor<2x4xf32>)
  }
}

// -----

// A mesh numbered with its first axis minor: the rows, held on that axis, are
// owned where its coordinate (the partition id divided by 1, modulo 2) is 1.
// CHECK-LABEL: module @held_slice_synthetic_mesh
// CHECK: %[[ID:.*]] = stablehlo.convert %{{.*}} : (tensor<ui32>) -> tensor<i64>
// CHECK: %[[STRIDE:.*]] = stablehlo.constant dense<1> : tensor<i64>
// CHECK: %[[SHIFTED:.*]] = stablehlo.divide %[[ID]], %[[STRIDE]] : tensor<i64>
// CHECK: %[[ROWS_AXIS:.*]] = stablehlo.remainder %[[SHIFTED]], %{{.*}} : tensor<i64>
// CHECK: %[[ONE:.*]] = stablehlo.constant dense<1> : tensor<i64>
// CHECK: %[[OWNED:.*]] = stablehlo.compare EQ, %[[ROWS_AXIS]], %[[ONE]]
// CHECK: %[[SLICED:.*]] = stablehlo.slice %{{.*}} [2:3, 0:4]
// CHECK: stablehlo.select %[[OWNED]], %[[SLICED]], %{{.*}} : tensor<i1>, tensor<1x4xf32>
module @held_slice_synthetic_mesh {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>, !distributed.physical_comm_axis<2, 2>]
  %p:2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>, !distributed.physical_comm_axis<2, 2>
  %fa = axis.factor %p#0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %fb = axis.factor %p#1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %slot_a = axis.product (%fa : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %slot_b = axis.product (%fb : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %both = axis.product (%fa : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %fb : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %none = axis.product ()
  %g_x = stablehlo.constant dense<1.0> : tensor<8x4xf32>
  %x = distributed.CastGlobalToLocal %g_x axes (%slot_a : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<8x4xf32> -> tensor<4x4xf32>
  %r = distributed.DistributedKernel (%x : tensor<4x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
    -> (tensor<1x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes (%slot_a : !axis.factor_group<2>, %slot_b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf32>):
    %s = stablehlo.slice %arg0 [6:7, 0:4] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>} : (tensor<8x4xf32>) -> tensor<1x4xf32>
    distributed.DistributedYield (%s : tensor<1x4xf32>)
  }
}

// -----

// A slice that holds only its whole rows, the same way on its operand and
// result, is left to Shardy: each device slices its own rows, reading no
// device position.
// CHECK-LABEL: module @negative_whole_dimensions_left_to_shardy
// CHECK: ^bb0(%[[TILE:.*]]: tensor<4x4xf32>):
// CHECK-NOT: partition_id
// CHECK: %[[SLICED:.*]] = stablehlo.slice %[[TILE]] [0:4, 1:3] : (tensor<4x4xf32>) -> tensor<4x2xf32>
// CHECK-NOT: stablehlo.select
// CHECK: distributed.DistributedYield (%[[SLICED]] : tensor<4x2xf32>)
module @negative_whole_dimensions_left_to_shardy {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %split = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %g_x = stablehlo.constant dense<1.0> : tensor<8x4xf32>
  %x = distributed.CastGlobalToLocal %g_x axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<8x4xf32> -> tensor<4x4xf32>
  %r = distributed.DistributedKernel (%x : tensor<4x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
    -> (tensor<4x2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
    axes (%split : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf32>):
    %s = stablehlo.slice %arg0 [0:8, 1:3] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>} : (tensor<8x4xf32>) -> tensor<8x2xf32>
    distributed.DistributedYield (%s : tensor<8x2xf32>)
  }
}

// -----

// A slice nested in a region that only carries its operand's partial value
// (unreduced over the contracted axis) reduces over no mesh digit, so Shardy
// lowers it: each device slices its own columns, with no mask.
// CHECK-LABEL: module @nested_slice_carries_partial
// CHECK-NOT: partition_id
// CHECK: "stablehlo.if"
// CHECK: stablehlo.slice %{{.*}} [3:4, 0:2] : (tensor<8x2xf32>) -> tensor<1x2xf32>
// CHECK-NOT: stablehlo.select
// CHECK: distributed.DistributedYield
module @nested_slice_carries_partial {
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
  %g_y = stablehlo.constant dense<1.0> : tensor<4x4xf32>
  %y = distributed.CastGlobalToLocal %g_y axes (%slot_a : !axis.factor_group<2>, %slot_b : !axis.factor_group<2>) : tensor<4x4xf32> -> tensor<2x2xf32>
  %r = distributed.DistributedKernel (%x : tensor<8x2xf32>, %y : tensor<2x2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [1]] : unreduced_axes = [0]>]>
    axes (%slot_a : !axis.factor_group<2>, %slot_b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf32>, %arg1: tensor<4x4xf32>):
    %t = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [1]] : unreduced_axes = [0]>]>} : (tensor<8x4xf32>, tensor<4x4xf32>) -> tensor<8x4xf32>
    %pred = stablehlo.constant dense<true> : tensor<i1>
    %w = "stablehlo.if"(%pred) ({
      %s = stablehlo.slice %t [3:4, 0:4] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [1]] : unreduced_axes = [0]>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [1]] : unreduced_axes = [0]>]>} : (tensor<8x4xf32>) -> tensor<1x4xf32>
      stablehlo.return %s : tensor<1x4xf32>
    }, {
      %s = stablehlo.slice %t [4:5, 0:4] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [1]] : unreduced_axes = [0]>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [1]] : unreduced_axes = [0]>]>} : (tensor<8x4xf32>) -> tensor<1x4xf32>
      stablehlo.return %s : tensor<1x4xf32>
    }) {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [1]] : unreduced_axes = [0]>]>} : (tensor<i1>) -> tensor<1x4xf32>
    distributed.DistributedYield (%w : tensor<1x4xf32>)
  }
}
