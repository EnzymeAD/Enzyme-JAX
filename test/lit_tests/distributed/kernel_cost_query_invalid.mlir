// RUN: enzymexlamlir-opt --verify-diagnostics --distributed-print-kernel-costs -mlir-pass-statistics %s 2>&1 | FileCheck %s

// distributed-print-kernel-costs reports a kernel that the per-device lowering
// rejects as an error at the kernel, carrying the lowering's own reason. The
// rejection is cached, so a second identical kernel is a hit that reports the
// same reason without lowering again.
// CHECK: (S) 1 kernel-query-hits
// CHECK: (S) 1 kernel-query-misses

distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
func.func @main() {
  return
}
%p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
%high = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
%low = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
%local_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
%local = axis.factor %local_axis : !distributed.device_local_axis<2> <2, 1>
%slot_high = axis.product (%high : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
%slot_local = axis.product (%local : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
%slot_low = axis.product (%low : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
%group_all = axis.product (%high : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %local : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %low : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)

// A reverse along a dimension that holds a mesh digit is position-dependent.
%first_g = stablehlo.constant dense<1.0> : tensor<32xf32>
%first_in = distributed.CastGlobalToLocal %first_g axes (%group_all : !axis.factor_group<8>) : tensor<32xf32> -> tensor<4xf32>
// expected-error@below {{this operator's dimension 0 is position-dependent and holds a mesh digit; the per-device lowering has no base case for it}}
%first = distributed.DistributedKernel (%first_in : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>
  -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>
  axes (%slot_high : !axis.factor_group<2>, %slot_local : !axis.factor_group<2>, %slot_low : !axis.factor_group<2>) {
^bb0(%arg0: tensor<32xf32>):
  %v = stablehlo.reverse %arg0, dims = [0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>} : tensor<32xf32>
  distributed.DistributedYield (%v : tensor<32xf32>)
}

// The same kernel again.
%second_g = stablehlo.constant dense<1.0> : tensor<32xf32>
%second_in = distributed.CastGlobalToLocal %second_g axes (%group_all : !axis.factor_group<8>) : tensor<32xf32> -> tensor<4xf32>
// expected-error@below {{this operator's dimension 0 is position-dependent and holds a mesh digit; the per-device lowering has no base case for it}}
%second = distributed.DistributedKernel (%second_in : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>
  -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>
  axes (%slot_high : !axis.factor_group<2>, %slot_local : !axis.factor_group<2>, %slot_low : !axis.factor_group<2>) {
^bb0(%arg0: tensor<32xf32>):
  %v = stablehlo.reverse %arg0, dims = [0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>} : tensor<32xf32>
  distributed.DistributedYield (%v : tensor<32xf32>)
}
