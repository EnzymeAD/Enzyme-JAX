// RUN: enzymexlamlir-opt --verify-each "--distributed-manifest-units=segment-plan=base|-" %s | FileCheck %s --implicit-check-not=distributed.derivation_unit --implicit-check-not=distributed.Collective --implicit-check-not=distributed.DistributedKernel

// The base step of an affine scan of 16 on a mesh of one two-way axis, held
// nowhere as its local contract is: a chain of one scan term, one kernel with
// no edge.
// CHECK-LABEL: func.func @scan_base_chain
// CHECK: %[[KERNEL:.*]] = distributed.DistributedKernel
// CHECK: distributed.Term "scan"
// CHECK: return %[[KERNEL]]

distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @scan_base_chain(%x: tensor<1x1xf32>) -> tensor<1x1xf32> {
  %l0 = distributed.DeviceLocalAxis 16 : <16>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<16><16, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<16>, 16, 1>)
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %r = distributed.DistributedKernel (%x : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<16>, %s1 : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<16x2xf32>):
    %t = distributed.Term "scan"(%arg0) roles <([i, j])->([i, j]) {i=16, j=2}> params {monoid = "affine"} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : (tensor<16x2xf32>) -> tensor<16x2xf32>
    distributed.DistributedYield (%t : tensor<16x2xf32>)
  } {distributed.derivation_unit}
  return %r : tensor<1x1xf32>
}
