// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-flat-plans="plan=2:" --verify-diagnostics %s -o /dev/null

// Units flat plans don't cover, refused before the plan is read.

// A unit whose operator isn't a dft.
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @e3(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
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
  %f4 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %f5 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l6 = distributed.DeviceLocalAxis 2 : <2>
  %f6 = axis.factor %l6 : !distributed.device_local_axis<2><2, 1>
  %s6 = axis.product (%f6 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l7 = distributed.DeviceLocalAxis 2 : <2>
  %f7 = axis.factor %l7 : !distributed.device_local_axis<2><2, 1>
  %s7 = axis.product (%f7 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l8 = distributed.DeviceLocalAxis 2 : <2>
  %f8 = axis.factor %l8 : !distributed.device_local_axis<2><2, 1>
  %s8 = axis.product (%f8 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l9 = distributed.DeviceLocalAxis 2 : <2>
  %f9 = axis.factor %l9 : !distributed.device_local_axis<2><2, 1>
  %s9 = axis.product (%f9 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3, 4, 5]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[6, 7, 8, 9, 4, 5]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>, %s7 : !axis.factor_group<2>, %s8 : !axis.factor_group<2>, %s9 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<64xcomplex<f32>>):
    // expected-error @+1 {{flat plans are only for dft units, not sdy.stablehlo.negate}}
    %f = stablehlo.negate %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3, 4, 5]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[6, 7, 8, 9, 4, 5]] : unreduced_axes = []>]>} : tensor<64xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<64xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
}

// -----

// A mesh axis of extent 3: flat plans are over powers of two only.
!p0 = !distributed.physical_comm_axis<3, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @o3(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<3, 2><3, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<3, 2>, 3, 1>)
  %f2 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l3 = distributed.DeviceLocalAxis 2 : <2>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[3, 1, 2]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<3>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<12xcomplex<f32>>):
    // expected-error @+1 {{not yet implemented: flat plans over odd primes}}
    %f = stablehlo.fft %arg, type = FFT, length = [12] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[3, 1, 2]] : unreduced_axes = []>]>} : (tensor<12xcomplex<f32>>) -> tensor<12xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<12xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
}

// -----

// A mesh digit on the batch of the input but on a transformed digit of the
// output.
!p0 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0]
func.func @bd(%x: tensor<1x1xcomplex<f32>>) -> tensor<1x1xcomplex<f32>> {
  %mesh:1 = distributed.GetPhysicalMeshAxes @mesh : !p0
  %f0 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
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
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[3], [0, 4]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<2x4xcomplex<f32>>):
    // expected-error @+1 {{not yet implemented: a flat plan over a unit whose mesh digit 0 doesn't hold the same batch digit on both ends}}
    %f = stablehlo.fft %arg, type = FFT, length = [4] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[3], [0, 4]] : unreduced_axes = []>]>} : (tensor<2x4xcomplex<f32>>) -> tensor<2x4xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<2x4xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1x1xcomplex<f32>>
}
}

// -----

// A 12-point fft on local digits: odd primes are refused on a transformed
// dimension as on the mesh.
!p0 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0]
func.func @odd_transformed(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:1 = distributed.GetPhysicalMeshAxes @mesh : !p0
  %l0 = distributed.DeviceLocalAxis 6 : <6>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<6><6, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<6>, 6, 1>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 6 : <6>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<6><6, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<6>, 6, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[2, 1]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<6>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<6>) {
  ^bb0(%arg: tensor<12xcomplex<f32>>):
    // expected-error @+1 {{not yet implemented: flat plans over odd primes on the mesh or a transformed dimension}}
    %f = stablehlo.fft %arg, type = FFT, length = [12] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2, 1]] : unreduced_axes = []>]>} : (tensor<12xcomplex<f32>>) -> tensor<12xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<12xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
}

// -----

// A batch of 6 cut (2@0)(3) on the input and (3)(2@0) on the output: the two
// cuts don't nest, so no refinement of the operator's batch axis has both.
!p0 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0]
func.func @batch_cuts_dont_nest(%x: tensor<1x1xcomplex<f32>>) -> tensor<1x1xcomplex<f32>> {
  %mesh:1 = distributed.GetPhysicalMeshAxes @mesh : !p0
  %f0 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 3 : <3>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<3><3, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
  %l2 = distributed.DeviceLocalAxis 4 : <4>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<4><4, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %l3 = distributed.DeviceLocalAxis 4 : <4>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<4><4, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[1, 0], [3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<3>, %s2 : !axis.factor_group<4>, %s3 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<6x4xcomplex<f32>>):
    // expected-error @+1 {{the unit's contract doesn't refine its operator's axes}}
    %f = stablehlo.fft %arg, type = FFT, length = [4] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1, 0], [3]] : unreduced_axes = []>]>} : (tensor<6x4xcomplex<f32>>) -> tensor<6x4xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<6x4xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1x1xcomplex<f32>>
}
}
