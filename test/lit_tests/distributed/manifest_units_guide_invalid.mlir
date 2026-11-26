// A unit the guide can't solve is an error at the unit carrying the solve's
// errors: here a 6-point fft, whose digit of 3 no flat plan takes.
// RUN: enzymexlamlir-opt --distributed-manifest-units="unit-plans=guide" --verify-diagnostics %s

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @odd_prime(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 3 : <3>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<3><3, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l3 = distributed.DeviceLocalAxis 3 : <3>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<3><3, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
  // expected-error-re @+1 {{distributed-manifest-units: the unit's guide plan can't be solved: {{.*}}not yet implemented: flat plans over odd primes}}
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[2, 3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<3>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<3>) {
  ^bb0(%arg: tensor<6xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [6] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2, 3]] : unreduced_axes = []>]>} : (tensor<6xcomplex<f32>>) -> tensor<6xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<6xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
}
