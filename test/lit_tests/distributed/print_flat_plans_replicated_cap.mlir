// RUN: not enzymexlamlir-opt --verify-each --distributed-print-flat-plans="replicated=true max-replicated=0 brute-force=true" %s -o /dev/null 2>&1 | FileCheck --check-prefix=WITHIN %s
// RUN: not enzymexlamlir-opt --verify-each --distributed-print-flat-plans="replicated=true brute-force=true" %s -o /dev/null 2>&1 | FileCheck --check-prefix=EVERY %s

// The default alphabet's 4096-layout cap counts only the layouts within
// `max-replicated`. A 512-point fft on a 2x2x2x2 mesh, both ends with its
// four minor digits held, has 9 positions for 4 mask digits: 9*8*7*6 = 3024
// injective layouts, under the cap, and 5040 with one digit replicated, over
// it. Brute force refuses the alphabet before any solve, which keeps both
// cases cheap: its refusal shows the layouts were enumerated.

// Within `max-replicated=0` the enumeration fits.
// WITHIN-NOT: layouts: give `layouts`
// WITHIN: error: brute force over more than 2000 flat plans: give a smaller `layouts`
// With no replication cap it doesn't.
// EVERY: error: the unit has more than 4096 layouts: give `layouts`

!p0 = !distributed.physical_comm_axis<2, 8>
!p1 = !distributed.physical_comm_axis<2, 4>
!p2 = !distributed.physical_comm_axis<2, 2>
!p3 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1, !p2, !p3]
func.func @k512(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:4 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1, !p2, !p3
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l3 = distributed.DeviceLocalAxis 2 : <2>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f5 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 8><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!distributed.physical_comm_axis<2, 8>, 2, 1>)
  %f6 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 4><2, 1>
  %s6 = axis.product (%f6 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>)
  %f7 = axis.factor %mesh#2 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s7 = axis.product (%f7 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %f8 = axis.factor %mesh#3 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s8 = axis.product (%f8 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l9 = distributed.DeviceLocalAxis 2 : <2>
  %f9 = axis.factor %l9 : !distributed.device_local_axis<2><2, 1>
  %s9 = axis.product (%f9 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l10 = distributed.DeviceLocalAxis 2 : <2>
  %f10 = axis.factor %l10 : !distributed.device_local_axis<2><2, 1>
  %s10 = axis.product (%f10 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l11 = distributed.DeviceLocalAxis 2 : <2>
  %f11 = axis.factor %l11 : !distributed.device_local_axis<2><2, 1>
  %s11 = axis.product (%f11 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l12 = distributed.DeviceLocalAxis 2 : <2>
  %f12 = axis.factor %l12 : !distributed.device_local_axis<2><2, 1>
  %s12 = axis.product (%f12 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l13 = distributed.DeviceLocalAxis 2 : <2>
  %f13 = axis.factor %l13 : !distributed.device_local_axis<2><2, 1>
  %s13 = axis.product (%f13 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3, 4, 5, 6, 7, 8]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[9, 10, 11, 12, 13, 5, 6, 7, 8]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>, %s7 : !axis.factor_group<2>, %s8 : !axis.factor_group<2>, %s9 : !axis.factor_group<2>, %s10 : !axis.factor_group<2>, %s11 : !axis.factor_group<2>, %s12 : !axis.factor_group<2>, %s13 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<512xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [512] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3, 4, 5, 6, 7, 8]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[9, 10, 11, 12, 13, 5, 6, 7, 8]] : unreduced_axes = []>]>} : (tensor<512xcomplex<f32>>) -> tensor<512xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<512xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
}
