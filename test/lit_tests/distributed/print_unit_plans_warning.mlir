// RUN: enzymexlamlir-opt --split-input-file --verify-each --verify-diagnostics --distributed-print-unit-plans %s -o /dev/null

// A unit's plan is placed on prime mesh digits, and only power-of-two digits
// are supported. A mesh digit of extent 3 warns, naming the digit, and the
// plan goes on with it as a prime; the radix-2 derivations of an fft have no
// atom for it, so this contract has no derivation.
!p0 = !distributed.physical_comm_axis<3, 1>
distributed.PhysicalMesh @mesh3 device_target "cpu" axes [!p0]
func.func @fft12_mesh3(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh = distributed.GetPhysicalMeshAxes @mesh3 : !p0
  %f0 = axis.factor %mesh : !distributed.physical_comm_axis<3, 1><3, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!p0, 3, 1>)
  %l1 = distributed.DeviceLocalAxis 4 : <4>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<4><4, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %l2 = distributed.DeviceLocalAxis 12 : <12>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<12><12, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<12>, 12, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[2]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<3>, %s1 : !axis.factor_group<4>, %s2 : !axis.factor_group<12>) {
  ^bb0(%arg: tensor<12xcomplex<f32>>):
    // expected-warning@+2 {{a unit's mesh digit of extent 3 (axis 0, stride 1) is not a power of two}}
    // expected-error@+1 {{no derivation of dft admits this contract: 0:[c0=3], 1:[L=4], 2:[L=12]}}
    %f = stablehlo.fft %arg, type = FFT, length = [12] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2]] : unreduced_axes = []>]>} : (tensor<12xcomplex<f32>>) -> tensor<12xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<12xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}

// -----

// A batched fft whose batch digit of extent 3 is held and never transformed has
// a plan, so the warning accompanies a successful plan. It is emitted once
// however many times the plan is chosen (the printer chooses it for the print
// and again for the price).
!p0 = !distributed.physical_comm_axis<3, 1>
distributed.PhysicalMesh @mesh3 device_target "cpu" axes [!p0]
func.func @fft4_batch3_mesh3(%x: tensor<1x4xcomplex<f32>>) -> tensor<1x4xcomplex<f32>> {
  %mesh = distributed.GetPhysicalMeshAxes @mesh3 : !p0
  %f0 = axis.factor %mesh : !distributed.physical_comm_axis<3, 1><3, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!p0, 3, 1>)
  // expected-remark@+1 {{unit plan: contract}}
  %y = distributed.DistributedKernel (%x : tensor<1x4xcomplex<f32>>) <[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
    -> (tensor<1x4xcomplex<f32>>) <[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<3>) {
  ^bb0(%arg: tensor<3x4xcomplex<f32>>):
    // expected-warning@+1 {{a unit's mesh digit of extent 3 (axis 0, stride 1) is not a power of two}}
    %f = stablehlo.fft %arg, type = FFT, length = [4] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>} : (tensor<3x4xcomplex<f32>>) -> tensor<3x4xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<3x4xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1x4xcomplex<f32>>
}
