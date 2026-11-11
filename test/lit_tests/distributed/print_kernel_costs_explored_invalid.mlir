// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --distributed-print-kernel-costs="unit-plans=explored" %s -o /dev/null

// A unit whose contract no derivation admits is an error naming the key and
// the contract, with no fallback to the fixed plan. The failure is cached with
// the unit entry, so an identical second unit reports the same error without
// exploring again.

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @inadmissible_ends(%x: tensor<1xcomplex<f32>>, %z: tensor<1xcomplex<f32>>) -> (tensor<1xcomplex<f32>>, tensor<1xcomplex<f32>>) {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh4 : !p0, !p1
  %f0 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f2 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!p1, 2, 1>)
  // expected-error @+1 {{unit query: no derivation admits the ends of dft roles}}
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[2, 1, 0]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<8xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2, 1, 0]] : unreduced_axes = []>]>} : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<8xcomplex<f32>>)
  } {distributed.derivation_unit}
  // The same unit again is a unit-cache hit that reports the same error.
  // expected-error @+1 {{unit query: no derivation admits the ends of dft roles}}
  %w = distributed.DistributedKernel (%z : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[2, 1, 0]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<8xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2, 1, 0]] : unreduced_axes = []>]>} : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<8xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y, %w : tensor<1xcomplex<f32>>, tensor<1xcomplex<f32>>
}
