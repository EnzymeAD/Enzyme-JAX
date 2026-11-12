// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-explore="opinion=true" %s 2>&1 >/dev/null | FileCheck %s

// A dimension's local remainder, what its slot factors leave, is no symbol: it
// has no opinion and is cut at the operator-axis borders, so an axis that only
// the remainder covers reads canonically.

// An unsharded reshape of 12 into 3x4: both axes are cut from the remainder.
// CHECK: remark: explore key of sdy.stablehlo.reshape {{.*}}{i=3, j=4}
// CHECK: opinion axis 0: [3]
// CHECK-NEXT: opinion axis 1: [2^2]
!p0 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!p0]
func.func @reshape_12(%x: tensor<12xf32>) -> tensor<3x4xf32> {
  %y = distributed.DistributedKernel (%x : tensor<12xf32>) <[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
    -> (tensor<3x4xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%arg: tensor<12xf32>):
    %f = stablehlo.reshape %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>} : (tensor<12xf32>) -> tensor<3x4xf32>
    distributed.DistributedYield (%f : tensor<3x4xf32>)
  } {distributed.derivation_unit}
  return %y : tensor<3x4xf32>
}

// -----

// The output's dimension of 6 is on the symbols [3][2], while the input has
// no symbols on the same axis: the axis takes the output's reading, [3][2], not
// the canonical [2][3].
// CHECK: remark: explore key of sdy.stablehlo.reshape {{.*}}{i=2, j=6}
// CHECK: opinion axis 0: [2]
// CHECK-NEXT: opinion axis 1: [3][2]
!p0 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!p0]
func.func @reshape_12_2x6(%x: tensor<12xf32>) -> tensor<2x1xf32> {
  %l1 = distributed.DeviceLocalAxis 3 : <3>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<3><3, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<12xf32>) <[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
    -> (tensor<2x1xf32>) <[<dim_partitioning_axes = [[], [0, 1]] : unreduced_axes = []>]>
    axes (%s1 : !axis.factor_group<3>, %s2 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<12xf32>):
    %f = stablehlo.reshape %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0, 1]] : unreduced_axes = []>]>} : (tensor<12xf32>) -> tensor<2x6xf32>
    distributed.DistributedYield (%f : tensor<2x6xf32>)
  } {distributed.derivation_unit}
  return %y : tensor<2x1xf32>
}
