// RUN: enzymexlamlir-opt --verify-each --distributed-per-device-lowering %s | FileCheck %s

// A reshape that regroups its middle digits (10x6 -> 4x15, 5*2 against 2*5)
// shares its leading 2 between the shapes. With that digit held by the mesh on
// both sides, each device reshapes its own tile in place.
// CHECK-LABEL: module @reshape_regrouped_leading_digit_held
// CHECK: distributed.DistributedKernel
// CHECK: ^bb0(%[[TILE:.*]]: tensor<5x6xf32>):
// CHECK: %[[RESHAPED:.*]] = stablehlo.reshape %[[TILE]] : (tensor<5x6xf32>) -> tensor<2x15xf32>
// CHECK-NEXT: distributed.DistributedYield (%[[RESHAPED]] : tensor<2x15xf32>)
module @reshape_regrouped_leading_digit_held {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<2, 1>
  %p2 = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %held = axis.product (%p2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %global = stablehlo.constant dense<1.0> : tensor<10x6xf32>
  %local = distributed.CastGlobalToLocal %global axes (%held : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<10x6xf32> -> tensor<5x6xf32>
  %r = distributed.DistributedKernel (%local : tensor<5x6xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
    -> (tensor<2x15xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<10x6xf32>):
    %d = stablehlo.reshape %arg0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>} : (tensor<10x6xf32>) -> tensor<4x15xf32>
    distributed.DistributedYield (%d : tensor<4x15xf32>)
  }
}
