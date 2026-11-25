// RUN: enzymexlamlir-opt --distributed-print-guide-store="stage=pool" --verify-diagnostics %s

// A 256-point fft on a 2^7-device mesh, all seven mesh digits in its mask: a
// top degree above 6 is refused before the first solve, since later rounds
// rank the pool over every placement (7! per member).

!p0 = !distributed.physical_comm_axis<2, 64>
!p1 = !distributed.physical_comm_axis<2, 32>
!p2 = !distributed.physical_comm_axis<2, 16>
!p3 = !distributed.physical_comm_axis<2, 8>
!p4 = !distributed.physical_comm_axis<2, 4>
!p5 = !distributed.physical_comm_axis<2, 2>
!p6 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1, !p2, !p3, !p4, !p5, !p6]
func.func @d7(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:7 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1, !p2, !p3, !p4, !p5, !p6
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 64><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 64>, 2, 1>)
  %f2 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 32><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 32>, 2, 1>)
  %f3 = axis.factor %mesh#2 : !distributed.physical_comm_axis<2, 16><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 16>, 2, 1>)
  %f4 = axis.factor %mesh#3 : !distributed.physical_comm_axis<2, 8><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<2, 8>, 2, 1>)
  %f5 = axis.factor %mesh#4 : !distributed.physical_comm_axis<2, 4><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>)
  %f6 = axis.factor %mesh#5 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s6 = axis.product (%f6 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %f7 = axis.factor %mesh#6 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s7 = axis.product (%f7 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l8 = distributed.DeviceLocalAxis 2 : <2>
  %f8 = axis.factor %l8 : !distributed.device_local_axis<2><2, 1>
  %s8 = axis.product (%f8 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3, 4, 5, 6, 7]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[8, 1, 2, 3, 4, 5, 6, 7]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>, %s7 : !axis.factor_group<2>, %s8 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<256xcomplex<f32>>):
    // expected-error @+1 {{a guide store ranks its members over at most 6 mask digits; the unit has 7}}
    %f = stablehlo.fft %arg, type = FFT, length = [256] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3, 4, 5, 6, 7]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[8, 1, 2, 3, 4, 5, 6, 7]] : unreduced_axes = []>]>} : (tensor<256xcomplex<f32>>) -> tensor<256xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<256xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
}
