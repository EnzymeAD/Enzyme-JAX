// distributed-print-kernel-costs under unit-plans=sparse widens a unit's byte
// budget while its deriver has no plan within it. The unit is a 16-point fft
// on a 4x2 mesh whose output moves the major mesh digit to another position,
// so at its unreplicated tile (unit-budget-doublings=0) no plan fits and the
// budget is doubled until one does. No price or plan is pinned.
// RUN: enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --distributed-print-kernel-costs="unit-plans=sparse unit-budget-doublings=0 check-unit-prices=true" %s -o /dev/null 2>&1 | FileCheck %s
// CHECK-NOT: error
// CHECK: remark: kernel cost {{[0-9.]+}} slots {{.*}} plan sparse {{[^ ]+}}{{$}}
// CHECK-NOT: error

!p0 = !distributed.physical_comm_axis<4, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1] {axis_bandwidths = [1.0e10, 2.0e10], axis_latencies = [1.0e-6, 2.0e-6]}
func.func @major_moved(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<4, 2><2, 2>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 2>, 2, 2>)
  %f2 = axis.factor %mesh#0 : !distributed.physical_comm_axis<4, 2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 2>, 2, 1>)
  %f3 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[1, 4, 2, 3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<16xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [16] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1, 4, 2, 3]] : unreduced_axes = []>]>} : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<16xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
}
