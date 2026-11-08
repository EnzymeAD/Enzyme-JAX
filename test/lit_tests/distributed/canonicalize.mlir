// RUN: enzymexlamlir-opt --canonicalize --cse %s | FileCheck %s

// General home for testing --canonicalize/--cse behavior on the distributed
// dialect's own ops (as opposed to a specific pass like
// canonicalize-sharded-factor-order.mlir).

// LogicalMeshAxesOp and DeviceLocalAxisOp share the exact same
// canonicalization story (see PruneUnusedMetadataAxis in AxisOps.cpp):
// DeclarativeMetadataTrait opts each op out of Pure, and so out of MLIR's
// generic DCE/CSE too, since both key off the same memory-effect-free check.
// An unused declaration is pruned by a dedicated canonicalizer instead.
// CHECK-LABEL: module @unused_logical_mesh_axis_pruned
// CHECK-NOT: distributed.LogicalMeshAxes
module @unused_logical_mesh_axis_pruned {
  func.func @main() {
    return
  }
  %l = distributed.LogicalMeshAxes 4 : !distributed.logical_mesh_axis<4>
}

// -----

// CHECK-LABEL: module @unused_device_local_axis_pruned
// CHECK-NOT: distributed.DeviceLocalAxis
module @unused_device_local_axis_pruned {
  func.func @main() {
    return
  }
  %d = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
}

// -----

// Two textually-identical declarations of either op must NOT be CSE'd
// together: each denotes a distinct axis, and identity is the SSA value
// itself, not the extent -- an extent-only equivalence can't tell "the same
// axis reused" apart from "two unrelated axes that happen to have the same
// size" (see LogicalMeshAxisType::equivalent/DeviceLocalAxisType::equivalent).
// Each axis.map is used as a distributed.Collective's own mapping, giving
// --cse a real (non-Pure) consumer to keep the whole chain from being pruned.
// CHECK-LABEL: module @two_distinct_logical_mesh_axes_not_cse
// CHECK: %[[L1:.*]] = distributed.LogicalMeshAxes 4
// CHECK: %[[L2:.*]] = distributed.LogicalMeshAxes 4
// CHECK: axis.factor %[[L1]]
// CHECK: axis.factor %[[L2]]
module @two_distinct_logical_mesh_axes_not_cse {
  func.func @main() {
    return
  }
  %l1 = distributed.LogicalMeshAxes 4 : !distributed.logical_mesh_axis<4>
  %l2 = distributed.LogicalMeshAxes 4 : !distributed.logical_mesh_axis<4>
  %f1 = axis.factor %l1 : !distributed.logical_mesh_axis<4><4, 1>
  %f2 = axis.factor %l2 : !distributed.logical_mesh_axis<4><4, 1>
  %p1 = axis.product (%f1 : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>)
  %p2 = axis.product (%f2 : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>)
  %m = axis.map %p1 to %p2 : [!axis.factor_group<4>] [!axis.factor_group<4>]

  %input = tensor.empty() : tensor<1xf32>
  %h = distributed.Collective %input : tensor<1xf32> on %p1 : !axis.factor_group<4> to tensor<1xf32> on %p2 : !axis.factor_group<4> reduces () maps %m : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<1xf32>> -> tensor<1xf32>
}

// -----

// CHECK-LABEL: module @two_distinct_device_local_axes_not_cse
// CHECK: %[[D1:.*]] = distributed.DeviceLocalAxis 4
// CHECK: %[[D2:.*]] = distributed.DeviceLocalAxis 4
// CHECK: axis.factor %[[D1]]
// CHECK: axis.factor %[[D2]]
module @two_distinct_device_local_axes_not_cse {
  func.func @main() {
    return
  }
  %d1 = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
  %d2 = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
  %f1 = axis.factor %d1 : !distributed.device_local_axis<4><4, 1>
  %f2 = axis.factor %d2 : !distributed.device_local_axis<4><4, 1>
  %p1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %p2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %m = axis.map %p1 to %p2 : [!axis.factor_group<4>] [!axis.factor_group<4>]

  %input = tensor.empty() : tensor<1xf32>
  %h = distributed.Collective %input : tensor<1xf32> on %p1 : !axis.factor_group<4> to tensor<1xf32> on %p2 : !axis.factor_group<4> reduces () maps %m : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<1xf32>> -> tensor<1xf32>
}

// -----

// The folder behind --canonicalize keeps each constant in the
// DistributedFunction or DistributedKernel body that holds it, instead of
// hoisting it to the module (neither op is IsolatedFromAbove).
// CHECK-LABEL: module @constants_stay_in_function_and_kernel_bodies
// CHECK-NOT: stablehlo.constant
// CHECK: "distributed.DistributedFunction"
// CHECK: stablehlo.constant dense<2.000000e+00>
// CHECK: distributed.DistributedKernel
// CHECK-NOT: distributed.DistributedYield
// CHECK: stablehlo.constant dense<1.000000e+00>
module @constants_stay_in_function_and_kernel_bodies {
  "distributed.DistributedFunction"() <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>, function_type = (tensor<8xf32>) -> tensor<8xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<8xf32>):
    %k = distributed.DistributedKernel (%arg0 : tensor<8xf32>) <[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
        -> (tensor<8xf32>) <[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
        axes () {
    ^bb0(%a: tensor<8xf32>):
      %one = stablehlo.constant dense<1.0> : tensor<8xf32>
      %s = stablehlo.add %a, %one : tensor<8xf32>
      distributed.DistributedYield (%s : tensor<8xf32>)
    }
    %two = stablehlo.constant dense<2.0> : tensor<8xf32>
    %r = stablehlo.multiply %k, %two : tensor<8xf32>
    distributed.DistributedYield (%r : tensor<8xf32>)
  }) : () -> ()
}
