// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --distributed-print-op-assignments %s

// A reading that cannot produce an assignment fails with the reason.

// A logical mesh axis has no physical digits.
module @negative_logical_axis {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  %logical = distributed.LogicalMeshAxes 4 : !distributed.logical_mesh_axis<4>
  // expected-error@below {{a logical mesh axis has no physical digits}}
  %f = axis.factor %logical : !distributed.logical_mesh_axis<4> <4, 1>
  %slot = axis.product (%f : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>)
  %in = stablehlo.constant dense<1.0> : tensor<2xf32>
  %r = distributed.DistributedKernel (%in : tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    -> (tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    axes (%slot : !axis.factor_group<4>) {
  ^bb0(%arg0: tensor<8xf32>):
    distributed.DistributedYield (%arg0 : tensor<8xf32>)
  }
}

// -----

// A partitioning slot holds only physical, device-local and replication
// factors; a shape-axis factor is none of them.
module @negative_shape_axis_in_slot {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  %shape = axis.getaxis tensor<8xf32> 0
  // expected-error@below {{a partitioning slot may hold only physical, device-local and replication factors, not a shape axis}}
  %f = axis.factor %shape : !axis.shape_axis<tensor<8xf32>, 0> <8, 1>
  %slot = axis.product (%f : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 8, 1>)
  %in = stablehlo.constant dense<1.0> : tensor<1xf32>
  %r = distributed.DistributedKernel (%in : tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    axes (%slot : !axis.factor_group<8>) {
  ^bb0(%arg0: tensor<8xf32>):
    distributed.DistributedYield (%arg0 : tensor<8xf32>)
  }
}

// -----

// A kernel's physical factors are on one mesh.
module @negative_two_meshes {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  distributed.PhysicalMesh @mesh1 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %p1 = distributed.GetPhysicalMeshAxes @mesh1 : !distributed.physical_comm_axis<2, 1>
  %f0 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %f1 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %slot0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %slot1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %in = stablehlo.constant dense<1.0> : tensor<2x2xf32>
  // expected-error@below {{a term has one physical mesh}}
  %r = distributed.DistributedKernel (%in : tensor<2x2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<2x2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%slot0 : !axis.factor_group<2>, %slot1 : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<4x4xf32>):
    distributed.DistributedYield (%arg0 : tensor<4x4xf32>)
  }
}

// -----

// With no physical factor, the module must have exactly one physical mesh.
// expected-error@below {{expected exactly one distributed physical mesh in module, found 0}}
module @negative_no_mesh {
  func.func @main() {
    return
  }
  %local_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %local = axis.factor %local_axis : !distributed.device_local_axis<2> <2, 1>
  %slot = axis.product (%local : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %in = stablehlo.constant dense<1.0> : tensor<1xf32>
  %r = distributed.DistributedKernel (%in : tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    axes (%slot : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<2xf32>):
    distributed.DistributedYield (%arg0 : tensor<2xf32>)
  }
}

// -----

// A collective's operand must come from an op that declares its partitioning;
// an operand with no such producer has no input layout.
module @negative_unanchored_operand {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %group = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %tile_in = axis.getaxis tensor<2xf32> 0
  %tile_out = axis.getaxis tensor<4xf32> 0
  %lhs_tile = axis.factor %tile_in : !axis.shape_axis<tensor<2xf32>, 0> <2, 1>
  %rhs_tile = axis.factor %tile_out : !axis.shape_axis<tensor<4xf32>, 0> <4, 1>
  %lhs = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %lhs_tile : !axis.axis_factor<!axis.shape_axis<tensor<2xf32>, 0>, 2, 1>)
  %rhs = axis.product (%rhs_tile : !axis.axis_factor<!axis.shape_axis<tensor<4xf32>, 0>, 4, 1>)
  %map = axis.map %lhs to %rhs : [!axis.factor_group<4>] [!axis.factor_group<4>]
  %in = tensor.empty() : tensor<2xf32>
  // expected-error@below {{the collective's operand isn't produced by an op that declares its partitioning}}
  %h = distributed.Collective %in : tensor<2xf32> on %group : <2> to tensor<4xf32> on %none : <1> reduces () maps %map : !axis.map
  %out = distributed.Await %h : <tensor<4xf32>> -> tensor<4xf32>
  %result = distributed.CastLocalToGlobal %out axes (%none : !axis.factor_group<1>) : tensor<4xf32> -> tensor<4xf32>
}

// -----

// Likewise for a result consumed by an op that declares no partitioning.
module @negative_unanchored_result {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %group = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %tile_in = axis.getaxis tensor<2xf32> 0
  %tile_out = axis.getaxis tensor<4xf32> 0
  %lhs_tile = axis.factor %tile_in : !axis.shape_axis<tensor<2xf32>, 0> <2, 1>
  %rhs_tile = axis.factor %tile_out : !axis.shape_axis<tensor<4xf32>, 0> <4, 1>
  %lhs = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %lhs_tile : !axis.axis_factor<!axis.shape_axis<tensor<2xf32>, 0>, 2, 1>)
  %rhs = axis.product (%rhs_tile : !axis.axis_factor<!axis.shape_axis<tensor<4xf32>, 0>, 4, 1>)
  %map = axis.map %lhs to %rhs : [!axis.factor_group<4>] [!axis.factor_group<4>]
  %global = stablehlo.constant dense<1.0> : tensor<4xf32>
  %in = distributed.CastGlobalToLocal %global axes (%group : !axis.factor_group<2>) : tensor<4xf32> -> tensor<2xf32>
  // expected-error@below {{a consumer of the collective's result doesn't declare its partitioning}}
  %h = distributed.Collective %in : tensor<2xf32> on %group : <2> to tensor<4xf32> on %none : <1> reduces () maps %map : !axis.map
  %out = distributed.Await %h : <tensor<4xf32>> -> tensor<4xf32>
  %result = stablehlo.negate %out : tensor<4xf32>
}

// -----

// The consumers of a result must declare one layout.
module @negative_conflicting_consumers {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %group = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %tile_in = axis.getaxis tensor<2xf32> 0
  %tile_out = axis.getaxis tensor<4xf32> 0
  %lhs_tile = axis.factor %tile_in : !axis.shape_axis<tensor<2xf32>, 0> <2, 1>
  %rhs_tile = axis.factor %tile_out : !axis.shape_axis<tensor<4xf32>, 0> <4, 1>
  %lhs = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %lhs_tile : !axis.axis_factor<!axis.shape_axis<tensor<2xf32>, 0>, 2, 1>)
  %rhs = axis.product (%rhs_tile : !axis.axis_factor<!axis.shape_axis<tensor<4xf32>, 0>, 4, 1>)
  %map = axis.map %lhs to %rhs : [!axis.factor_group<4>] [!axis.factor_group<4>]
  %global = stablehlo.constant dense<1.0> : tensor<4xf32>
  %in = distributed.CastGlobalToLocal %global axes (%group : !axis.factor_group<2>) : tensor<4xf32> -> tensor<2xf32>
  // expected-error@below {{the consumers of the collective's result declare different partitionings}}
  %h = distributed.Collective %in : tensor<2xf32> on %group : <2> to tensor<4xf32> on %none : <1> reduces () maps %map : !axis.map
  %out = distributed.Await %h : <tensor<4xf32>> -> tensor<4xf32>
  %whole = distributed.AnchorPartitioning %out axes (%none : !axis.factor_group<1>) : tensor<4xf32>
  %split = distributed.AnchorPartitioning %out axes (%group : !axis.factor_group<2>) : tensor<4xf32>
}

// -----

// Factors of one physical axis whose borders don't nest (2 and 3 on an axis of
// 6) leave no common digits.
module @negative_non_nesting_factors {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<6, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<6, 1>
  %f_two = axis.factor %p : !distributed.physical_comm_axis<6, 1> <2, 1>
  %f_three = axis.factor %p : !distributed.physical_comm_axis<6, 1> <3, 1>
  %group_two = axis.product (%f_two : !axis.axis_factor<!distributed.physical_comm_axis<6, 1>, 2, 1>)
  %group_three = axis.product (%f_three : !axis.axis_factor<!distributed.physical_comm_axis<6, 1>, 3, 1>)
  %tile_in = axis.getaxis tensor<3xf32> 0
  %tile_out = axis.getaxis tensor<2xf32> 0
  %lhs_tile = axis.factor %tile_in : !axis.shape_axis<tensor<3xf32>, 0> <3, 1>
  %rhs_tile = axis.factor %tile_out : !axis.shape_axis<tensor<2xf32>, 0> <2, 1>
  %lhs = axis.product (%f_two : !axis.axis_factor<!distributed.physical_comm_axis<6, 1>, 2, 1>, %lhs_tile : !axis.axis_factor<!axis.shape_axis<tensor<3xf32>, 0>, 3, 1>)
  %rhs = axis.product (%f_three : !axis.axis_factor<!distributed.physical_comm_axis<6, 1>, 3, 1>, %rhs_tile : !axis.axis_factor<!axis.shape_axis<tensor<2xf32>, 0>, 2, 1>)
  %map = axis.map %lhs to %rhs : [!axis.factor_group<6>] [!axis.factor_group<6>]
  %global = stablehlo.constant dense<1.0> : tensor<6xf32>
  %in = distributed.CastGlobalToLocal %global axes (%group_two : !axis.factor_group<2>) : tensor<6xf32> -> tensor<3xf32>
  // expected-error@below {{the factors on a physical axis don't nest}}
  %h = distributed.Collective %in : tensor<3xf32> on %group_two : <2> to tensor<2xf32> on %group_three : <3> reduces () maps %map : !axis.map
  %out = distributed.Await %h : <tensor<2xf32>> -> tensor<2xf32>
  %result = distributed.CastLocalToGlobal %out axes (%group_three : !axis.factor_group<3>) : tensor<2xf32> -> tensor<6xf32>
}

// -----

// A collective whose Await result is unused has no output layout.
module @negative_unused_result {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %group = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %tile_in = axis.getaxis tensor<2xf32> 0
  %tile_out = axis.getaxis tensor<4xf32> 0
  %lhs_tile = axis.factor %tile_in : !axis.shape_axis<tensor<2xf32>, 0> <2, 1>
  %rhs_tile = axis.factor %tile_out : !axis.shape_axis<tensor<4xf32>, 0> <4, 1>
  %lhs = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %lhs_tile : !axis.axis_factor<!axis.shape_axis<tensor<2xf32>, 0>, 2, 1>)
  %rhs = axis.product (%rhs_tile : !axis.axis_factor<!axis.shape_axis<tensor<4xf32>, 0>, 4, 1>)
  %map = axis.map %lhs to %rhs : [!axis.factor_group<4>] [!axis.factor_group<4>]
  %global = stablehlo.constant dense<1.0> : tensor<4xf32>
  %in = distributed.CastGlobalToLocal %global axes (%group : !axis.factor_group<2>) : tensor<4xf32> -> tensor<2xf32>
  // expected-error@below {{the collective's result is unused}}
  %h = distributed.Collective %in : tensor<2xf32> on %group : <2> to tensor<4xf32> on %none : <1> reduces () maps %map : !axis.map
  %out = distributed.Await %h : <tensor<4xf32>> -> tensor<4xf32>
}

// -----

// A collective whose handle is never awaited has no consumer to read.
module @negative_missing_await {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %group = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %tile_in = axis.getaxis tensor<2xf32> 0
  %tile_out = axis.getaxis tensor<4xf32> 0
  %lhs_tile = axis.factor %tile_in : !axis.shape_axis<tensor<2xf32>, 0> <2, 1>
  %rhs_tile = axis.factor %tile_out : !axis.shape_axis<tensor<4xf32>, 0> <4, 1>
  %lhs = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %lhs_tile : !axis.axis_factor<!axis.shape_axis<tensor<2xf32>, 0>, 2, 1>)
  %rhs = axis.product (%rhs_tile : !axis.axis_factor<!axis.shape_axis<tensor<4xf32>, 0>, 4, 1>)
  %map = axis.map %lhs to %rhs : [!axis.factor_group<4>] [!axis.factor_group<4>]
  %global = stablehlo.constant dense<1.0> : tensor<4xf32>
  %in = distributed.CastGlobalToLocal %global axes (%group : !axis.factor_group<2>) : tensor<4xf32> -> tensor<2xf32>
  // expected-error@below {{the collective's handle must have exactly one use, an Await}}
  %h = distributed.Collective %in : tensor<2xf32> on %group : <2> to tensor<4xf32> on %none : <1> reduces () maps %map : !axis.map
}

// -----

// A handle awaited twice has two uses, and materialization gives each handle
// exactly one Await.
module @negative_two_awaits {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %group = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %tile_in = axis.getaxis tensor<2xf32> 0
  %tile_out = axis.getaxis tensor<4xf32> 0
  %lhs_tile = axis.factor %tile_in : !axis.shape_axis<tensor<2xf32>, 0> <2, 1>
  %rhs_tile = axis.factor %tile_out : !axis.shape_axis<tensor<4xf32>, 0> <4, 1>
  %lhs = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %lhs_tile : !axis.axis_factor<!axis.shape_axis<tensor<2xf32>, 0>, 2, 1>)
  %rhs = axis.product (%rhs_tile : !axis.axis_factor<!axis.shape_axis<tensor<4xf32>, 0>, 4, 1>)
  %map = axis.map %lhs to %rhs : [!axis.factor_group<4>] [!axis.factor_group<4>]
  %global = stablehlo.constant dense<1.0> : tensor<4xf32>
  %in = distributed.CastGlobalToLocal %global axes (%group : !axis.factor_group<2>) : tensor<4xf32> -> tensor<2xf32>
  // expected-error@below {{the collective's handle must have exactly one use, an Await}}
  %h = distributed.Collective %in : tensor<2xf32> on %group : <2> to tensor<4xf32> on %none : <1> reduces () maps %map : !axis.map
  %first = distributed.Await %h : <tensor<4xf32>> -> tensor<4xf32>
  %second = distributed.Await %h : <tensor<4xf32>> -> tensor<4xf32>
  %result = distributed.CastLocalToGlobal %first axes (%none : !axis.factor_group<1>) : tensor<4xf32> -> tensor<4xf32>
}

// -----

// A reduction over a replication factor has no mesh digit to record.
module @negative_replication_reduction {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %group = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %tile_in = axis.getaxis tensor<2xf32> 0
  %tile_out = axis.getaxis tensor<4xf32> 0
  %lhs_tile = axis.factor %tile_in : !axis.shape_axis<tensor<2xf32>, 0> <2, 1>
  %rhs_tile = axis.factor %tile_out : !axis.shape_axis<tensor<4xf32>, 0> <4, 1>
  %lhs = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %lhs_tile : !axis.axis_factor<!axis.shape_axis<tensor<2xf32>, 0>, 2, 1>)
  %rhs = axis.product (%rhs_tile : !axis.axis_factor<!axis.shape_axis<tensor<4xf32>, 0>, 4, 1>)
  %map = axis.map %lhs to %rhs : [!axis.factor_group<4>] [!axis.factor_group<4>]
  %local_axis = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %fl = axis.factor %local_axis : !distributed.replication_axis<2> <2, 1>
  %local_group = axis.product (%fl : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %mesh_in = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %fl : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %global = stablehlo.constant dense<1.0> : tensor<4xf32>
  %in = distributed.CastGlobalToLocal %global axes (%group : !axis.factor_group<2>) : tensor<4xf32> -> tensor<2xf32>
  // expected-error@below {{a reduction over a replication factor has no mesh digit to record}}
  %h = distributed.Collective %in : tensor<2xf32> on %mesh_in : <4> to tensor<4xf32> on %none : <1> reduces (%local_group : !axis.factor_group<2>) maps %map : !axis.map {
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }
  %out = distributed.Await %h : <tensor<4xf32>> -> tensor<4xf32>
  %result = distributed.CastLocalToGlobal %out axes (%none : !axis.factor_group<1>) : tensor<4xf32> -> tensor<4xf32>
}

// -----

// A reduction over a device-local factor needs a kernel to have reduced it; an
// operand produced by a cast has not been reduced.
module @negative_device_local_reduction_from_cast {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %group = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %tile_in = axis.getaxis tensor<2xf32> 0
  %tile_out = axis.getaxis tensor<4xf32> 0
  %lhs_tile = axis.factor %tile_in : !axis.shape_axis<tensor<2xf32>, 0> <2, 1>
  %rhs_tile = axis.factor %tile_out : !axis.shape_axis<tensor<4xf32>, 0> <4, 1>
  %lhs = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %lhs_tile : !axis.axis_factor<!axis.shape_axis<tensor<2xf32>, 0>, 2, 1>)
  %rhs = axis.product (%rhs_tile : !axis.axis_factor<!axis.shape_axis<tensor<4xf32>, 0>, 4, 1>)
  %map = axis.map %lhs to %rhs : [!axis.factor_group<4>] [!axis.factor_group<4>]
  %local_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %fl = axis.factor %local_axis : !distributed.device_local_axis<2> <2, 1>
  %local_group = axis.product (%fl : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %mesh_in = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %fl : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %global = stablehlo.constant dense<1.0> : tensor<4xf32>
  %in = distributed.CastGlobalToLocal %global axes (%group : !axis.factor_group<2>) : tensor<4xf32> -> tensor<2xf32>
  // expected-error@below {{a reduction over a device-local factor must follow the kernel that reduced it locally}}
  %h = distributed.Collective %in : tensor<2xf32> on %mesh_in : <4> to tensor<4xf32> on %none : <1> reduces (%local_group : !axis.factor_group<2>) maps %map : !axis.map {
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }
  %out = distributed.Await %h : <tensor<4xf32>> -> tensor<4xf32>
  %result = distributed.CastLocalToGlobal %out axes (%none : !axis.factor_group<1>) : tensor<4xf32> -> tensor<4xf32>
}

// -----

// A cast partitioning the input by an axis the collective also reduces over: the
// input can't both hold the digit and have partial sums over it.
module @negative_reduction_over_partitioned_digit {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %group = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %tile = axis.getaxis tensor<2xf32> 0
  %tile_factor = axis.factor %tile : !axis.shape_axis<tensor<2xf32>, 0> <2, 1>
  %tile_group = axis.product (%tile_factor : !axis.axis_factor<!axis.shape_axis<tensor<2xf32>, 0>, 2, 1>)
  %map = axis.map %tile_group to %tile_group : [!axis.factor_group<2>] [!axis.factor_group<2>]
  %global = stablehlo.constant dense<1.0> : tensor<4xf32>
  %in = distributed.CastGlobalToLocal %global axes (%group : !axis.factor_group<2>) : tensor<4xf32> -> tensor<2xf32>
  // expected-error@below {{the collective reduces over a mesh digit that its input is partitioned by}}
  %h = distributed.Collective %in : tensor<2xf32> on %group : <2> to tensor<2xf32> on %none : <1> reduces (%group : !axis.factor_group<2>) maps %map : !axis.map {
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }
  %out = distributed.Await %h : <tensor<2xf32>> -> tensor<2xf32>
  %result = distributed.CastLocalToGlobal %out axes (%none : !axis.factor_group<1>) : tensor<2xf32> -> tensor<2xf32>
}
