// RUN: enzymexlamlir-opt --verify-diagnostics --distributed-per-device-lowering=check-lowered-units=true %s -o /dev/null

// check-lowered-units doesn't compare chunked items with what was priced,
// so it refuses a module holding one.
// expected-error @+1 {{distributed-per-device-lowering: check-lowered-units doesn't check chunked items yet}}
module @check_units_chunked {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %fp = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %held = axis.product (%fp : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l8 = distributed.DeviceLocalAxis 8 : <8>
  %f8 = axis.factor %l8 : !distributed.device_local_axis<8><8, 1>
  %local8 = axis.product (%f8 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %g = stablehlo.constant dense<1.0> : tensor<2x8xf32>
  %x = distributed.CastGlobalToLocal %g axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<2x8xf32> -> tensor<1x1xf32>
  %a = distributed.DistributedKernel (%x : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<2x8xf32>):
    %s = stablehlo.add %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<2x8xf32>
    distributed.DistributedYield (%s : tensor<2x8xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
  %r = distributed.CastLocalToGlobal %a axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<2x8xf32>
}
